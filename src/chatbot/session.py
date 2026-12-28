"""Conversation session management with multi-turn memory.

Each ChatSession maintains a history of user/assistant messages and feeds
relevant context from prior turns into the RAG pipeline so the agent can
resolve follow-up questions (e.g. "tell me more about that decree").
"""

import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ..rag.main import run as rag_run
from ..rag.ai_chat import _call_chat
from ..rag.language import (
    DEFAULT_LANGUAGE,
    detect_explicit_language_switch,
    detect_language_llm,
    normalize_lang,
    should_auto_detect_language,
)
from ..rag.prompts import query_rewriter_system
from .user_store import get_user_settings, get_user_settings_by_email

#remove once the frontend sends data
_FALLBACK_USER_EMAIL = os.environ.get("FALLBACK_USER_EMAIL", "admin@studiorossi.it")

from langchain_core.messages import HumanMessage, SystemMessage

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


class SessionNotFoundError(LookupError):
    """The session does not exist, or does not belong to the caller.

    One error for both cases on purpose, so a caller cannot probe which
    session ids exist.
    """


class SessionExpiredError(LookupError):
    """The session exists and belongs to the caller, but its TTL has passed.

    Raised instead of silently returning None so the API layer can tell an
    expired document session apart from a session that was never there and
    answer with a clearer detail message. Distinct from SessionNotFoundError
    because the caller is entitled to know this one *did* exist.
    """


from .. import state_paths
from ..rag import context_budget

# v77: the runtime state folder (src/state_paths.py: /opt/chatbot/state/sessions.json on the server)
SESSIONS_FILE = os.environ.get("SESSIONS_FILE", state_paths.sessions_file())

MAX_HISTORY_TURNS = 20  # Max conversation turns to keep in memory
MAX_CONTEXT_TURNS = 6   # Max recent turns to feed into query rewriting

# ~22k tokens at ~4 chars/token. No tokenizer exists in this codebase (see
# ai_chat.py's reactive context-overflow handling), so char count approximates it.
SUMMARIZATION_CHAR_THRESHOLD = 88000

# The message metadata a session keeps through a save and a reload (Message.to_dict, ChatSession.from_dict).
MESSAGE_KEYS = ("citations", "document_id", "document_name", "documents",
                "document_role",
                "generated_document_id", "generated_document_name",
                "awaiting_clarification", "pending_sections",
                "pending_calculation", "calculation_conversions",
                "awaiting_summary_confirmation", "pending_summary",
                "type", "answer_id", "answer_kind",          # v79.19.22: the export's answer
                "answer_client")                             # 79.19.38 (C3): its title line's client
# 79.19.40.73 (E, SESSION_METADATA_KEPT, default off): the interactive flow's open questions survive a reload from
# Postgres too -- the act's variants (act_pending), the request confirmation (request_confirm), the reply's kind and its
# interaction field (questions, choices)
MESSAGE_KEYS_73 = ("act_pending", "request_confirm", "kind", "interaction")


# 79.19.40.76 (LINE_OPTIONS): the card (the reply's kind and interaction) and the lawyer's selection on the user's message
MESSAGE_KEYS_76 = ("kind", "interaction", "choice")


def message_keys() -> tuple:
    from ..rag import feature_flags, line_options
    from ..rag.interactive_flow import SESSION_METADATA_FLAG
    keys = MESSAGE_KEYS + (MESSAGE_KEYS_73 if feature_flags.enabled(SESSION_METADATA_FLAG, False) else ())
    if line_options.enabled():
        keys += tuple(k for k in MESSAGE_KEYS_76 if k not in keys)
    return keys


def _past(when: Optional[datetime]) -> bool:
    """79.19.40.74 (6): a stored expiry already gone (a naive one read as UTC)."""
    if when is None:
        return False
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when < datetime.now(timezone.utc)


def resume_on() -> bool:
    """79.19.40.74 (6, SESSION_RESUME): an anonymous conversation read back from the stored copy after a cache miss."""
    from ..rag import feature_flags
    from ..rag.interactive_flow import SESSION_RESUME_FLAG
    return feature_flags.enabled(SESSION_RESUME_FLAG, False)


@dataclass
class Message:
    role: str  # "user" or "assistant"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {"role": self.role, "content": self.content, "timestamp": self.timestamp}
        if self.metadata:
            for key in message_keys():
                if key in self.metadata:
                    d[key] = self.metadata[key]
        return d


@dataclass
class ChatSession:
    """A single conversation session with history tracking."""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    messages: List[Message] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    session_language: str = field(default=DEFAULT_LANGUAGE)
    title: str = field(default="Nuova conversazione")
    _language_fixed_from_first_turn: bool = field(default=False)
    _last_active: float = field(default_factory=time.monotonic)
    user_id: Optional[str] = None
    tenant_id: Optional[str] = None
    # rag / calculation / document. Sticky once upgraded past "rag" — see
    # mark_document_session() and the calc_route check in ChatBot.chat().
    session_type: str = field(default="rag")
    # TTL for document sessions (refreshed on every document turn). NULL for
    # rag/calculation sessions, which are never swept.
    expires_at: Optional[datetime] = field(default=None)
    # Deduplicated references accumulated across turns (documents cited,
    # articles, law hints, CCNL sector, calculator types) — see
    # update_anchors(). Additive and never cleared, so a follow-up question
    # can still be grounded after older turns are summarized away.
    anchors: dict = field(default_factory=dict)
    # Rolling recap of the oldest messages, produced once the session passes
    # SUMMARIZATION_CHAR_THRESHOLD — see _summarize_if_needed().
    summary: str = ""
    # How many original messages `summary` has absorbed so far. Grows each
    # time _summarize_if_needed() runs; used only for observability today.
    summary_covers_turns: int = 0
    # Set whenever the session changes, cleared once it has been written to
    # Postgres. Without it every save re-upserted every session in memory.
    _dirty: bool = field(default=True)
    # Candidate summary generated by _summarize_if_needed() but not yet
    # confirmed by the user — guards against regenerating (and re-asking) a
    # confirmation on every subsequent turn while one is already in flight.
    # Not persisted: the authoritative record of an in-flight confirmation is
    # the awaiting_summary_confirmation/pending_summary metadata on the last
    # assistant message (see ChatBot.chat()).
    _pending_summary: Optional[str] = field(default=None)
    _pending_summary_covers: int = field(default=0)

    def add_message(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> Message:
        self._last_active = time.monotonic()
        self._dirty = True
        msg = Message(role=role, content=content, metadata=metadata)
        self.messages.append(msg)
        # Trim old messages to prevent unbounded growth
        if len(self.messages) > MAX_HISTORY_TURNS * 2:
            self.messages = self.messages[-(MAX_HISTORY_TURNS * 2):]
        return msg

    def get_recent_context(self, n_turns: int = MAX_CONTEXT_TURNS) -> List[Message]:
        return self.messages[-(n_turns * 2):]

    def update_anchors(self, result: Dict[str, Any]) -> None:
        """Merge anchor-worthy references from a RAG turn's result into self.anchors.

        Deduplicated and additive — never cleared — so a follow-up question
        late in a long session can still be grounded against a document or
        article mentioned many turns ago, even after those turns are
        summarized away by _summarize_if_needed().
        """
        anchors = self.anchors or {}

        for citation in result.get("citations") or []:
            doc_id = citation.get("document_id") if isinstance(citation, dict) else None
            if doc_id:
                anchors.setdefault("documents", [])
                if doc_id not in anchors["documents"]:
                    anchors["documents"].append(doc_id)

        for art in result.get("article_refs_found") or []:
            anchors.setdefault("articles", [])
            if art not in anchors["articles"]:
                anchors["articles"].append(art)

        law_hint = result.get("law_hint_doc_id")
        if law_hint:
            anchors.setdefault("law_hints", [])
            if law_hint not in anchors["law_hints"]:
                anchors["law_hints"].append(law_hint)

        # Not yet exposed by the RAG graph: calculation.py resolves a CCNL
        # sector internally but never surfaces it on the result dict. Kept
        # for forward compatibility — this bucket stays empty until that's
        # wired through AgentState.
        if result.get("ccnl_sector"):
            anchors["ccnl_sector"] = result["ccnl_sector"]

        calc_match = result.get("calculation_match")
        if calc_match:
            calc_id = calc_match.get("calculator_id")
            if calc_id:
                anchors.setdefault("calc_types", [])
                if calc_id not in anchors["calc_types"]:
                    anchors["calc_types"].append(calc_id)

        self.anchors = anchors
        self._dirty = True

    def _summarize_if_needed(self) -> Optional[str]:
        """Check whether accumulated content has passed SUMMARIZATION_CHAR_THRESHOLD
        and, if so, draft a candidate summary and return a confirmation question
        for the user. Returns None when nothing is pending.

        Unlike the old fire-and-forget version, this does NOT compress anything
        itself — it only stashes the draft on self._pending_summary/
        self._pending_summary_covers and hands back a question for the caller
        to surface. Actual compression happens once the user confirms, via the
        RAG graph's apply_summary_confirmation node and ChatBot.chat() (see
        that node's docstring for why routing through the graph at all).

        Guarded by _pending_summary so a confirmation already in flight is
        never regenerated — and re-asked — on a later turn before the user
        has answered it.

        No tokenizer exists anywhere in this codebase (ai_chat.py's context-
        overflow handling is reactive, parsing the provider's error message
        after the fact — see build_history_messages' docstring), so character
        count stands in as the token estimate here, consistent with that.
        """
        if self._pending_summary is not None:
            return None

        live_msgs = [
            m for m in self.messages
            if (m.metadata or {}).get("type") != "system_compression"
        ]
        total_chars = sum(len(m.content) for m in live_msgs)
        if total_chars <= SUMMARIZATION_CHAR_THRESHOLD:
            return None

        half = len(live_msgs) // 2
        if half == 0:
            return None
        to_summarize = live_msgs[:half]

        history_text = "\n".join(
            f"{m.role.upper()}: {m.content[:500]}"
            for m in to_summarize
        )

        system_prompt = (
            "Sei un assistente legale. Riassumi in modo conciso (max 300 parole) "
            "la seguente conversazione, preservando: articoli di legge citati, "
            "argomenti legali discussi, calcoli effettuati, decisioni prese. "
            "Scrivi in italiano in forma di elenco puntato."
        )

        try:
            summary = _call_chat(
                [SystemMessage(content=system_prompt), HumanMessage(content=history_text)],
                max_tokens=400,
            )
        except Exception:
            logger.exception(
                "Session summarization failed for session %s; skipping confirmation",
                self.session_id,
            )
            return None

        summary_text = summary.strip()
        # Compounds into any prior summary rather than overwriting it: without
        # that, a second compression pass would only cover the newly-exceeded
        # messages and silently discard whatever the first pass had already
        # captured, which loses the very context this exists to keep.
        if self.summary:
            summary_text = f"{self.summary}\n\n{summary_text}"

        self._pending_summary = summary_text
        self._pending_summary_covers = half

        return (
            "Ho raccolto le seguenti informazioni dalla nostra conversazione fino ad ora:\n\n"
            f"{summary_text}\n\n"
            "È tutto corretto? Se qualcosa non è accurato o manca qualcosa di importante, "
            "puoi correggermi."
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "title": self.title,
            "session_language": self.session_language,
            "_language_fixed_from_first_turn": self._language_fixed_from_first_turn,
            "last_active_at": datetime.now(timezone.utc).isoformat(),
            "message_count": len(self.messages),
            "messages": [m.to_dict() for m in self.messages],
            "user_id": self.user_id,
            "tenant_id": self.tenant_id,
            "session_type": self.session_type,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "anchors": self.anchors,
            "summary": self.summary,
            "summary_covers_turns": self.summary_covers_turns,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatSession":
        try:
            stored_wall = datetime.fromisoformat(data["last_active_at"]).timestamp()
            elapsed = max(0.0, time.time() - stored_wall)
            last_active = time.monotonic() - elapsed
        except (KeyError, ValueError):
            last_active = time.monotonic()
        session = cls(
            session_id=data["session_id"],
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
            title=data.get("title", "Nuova conversazione"),
            session_language=data.get("session_language", DEFAULT_LANGUAGE),
            _language_fixed_from_first_turn=data.get("_language_fixed_from_first_turn", False),
            _last_active=last_active,
            user_id=data.get("user_id"),
            tenant_id=data.get("tenant_id"),
            session_type=data.get("session_type", "rag"),
            expires_at=(
                datetime.fromisoformat(data["expires_at"])
                if data.get("expires_at") else None
            ),
            anchors=data.get("anchors") or {},
            summary=data.get("summary") or "",
            summary_covers_turns=data.get("summary_covers_turns") or 0,
        )
        session.messages = [
            Message(
                role=m["role"],
                content=m["content"],
                timestamp=m.get("timestamp", datetime.now(timezone.utc).isoformat()),
                metadata={
                    k: m[k]
                    for k in message_keys()                          # 79.19.40.73 (E)
                    if k in m
                } or None,
            )
            for m in data.get("messages", [])
        ]
        # Loaded from disk, so already persisted.
        session._dirty = False

        return session


def last_pending_calculation(session: "ChatSession") -> Optional[Dict[str, Any]]:
    """Calculation still collecting inputs, as carried on the last assistant turn.

    Shared with the document-generation branch in api.py, which returns before
    the RAG graph runs: without carrying this forward, a generation reply lands
    as the newest assistant message with no pending state and the in-progress
    calculation is orphaned rather than resumed.
    """
    last_assistant = next(
        (m for m in reversed(session.messages) if m.role == "assistant"), None
    )
    if not last_assistant:
        return None
    return (last_assistant.metadata or {}).get("pending_calculation")


def _generate_session_title(first_message: str) -> str:
    try:
        raw = _call_chat(
            [
                SystemMessage(
                    content=(
                        "Generate a concise 4-6 word title for a legal conversation "
                        "that starts with this message. Reply with only the title, no punctuation. "
                        "Always generate the title in the same language as the user message."
                    )
                ),
                HumanMessage(content=first_message[:200]),
            ],
            max_tokens=10,
        )
        return re.sub(r'["""\'\.\,\:\;\!\?]', "", raw).strip()
    except Exception:
        return first_message[:50]


def _strip_embeddings(records: list) -> list:
    cleaned = []
    for record in records:
        clean_record = {}
        for key, value in record.items():
            if isinstance(value, dict):
                clean_record[key] = {k: v for k, v in value.items() if k != "embedding"}
            else:
                clean_record[key] = value
        cleaned.append(clean_record)
    return cleaned


def _rewrite_query_with_context(
    query: str, history: List[Message], session_language: str
) -> str:
    """Use the LLM to resolve references in the user query given conversation history.

    For example: "tell me more about that" → "tell me more about Decree No. 46/2025"
    """
    if not history:
        return query

    lang = normalize_lang(session_language)
    # Use more content from recent turns and less from older ones.
    # Recent turns get 500 chars; older turns get 150 chars.
    # This keeps the rewriter focused on the current topic without
    # losing the thread of the conversation.
    total = len(history)
    history_text = "\n".join(
        f"{'User' if m.role == 'user' else 'Assistant'}: "
        f"{m.content[:500 if i >= total - 4 else 150]}"
        for i, m in enumerate(history)
    )

    rewritten = _call_chat(
        [
            SystemMessage(content=query_rewriter_system(lang)),
            HumanMessage(
                content=(
                    "Conversation history:\n{history}\n\n"
                    "Latest user message: {query}\n\n"
                    "Rewritten question:"
                ).format(history=history_text, query=query)
            ),
        ]
    )
    logger.info("Query rewritten: '%s' → '%s'", query, rewritten)
    return rewritten


def detect_topic_drift(current_query: str, history: List[Message], lang: str) -> bool:
    """Return True if the current query is clearly about a different legal topic than recent history."""
    try:
        recent = history[-6:]  # up to 3 turns
        history_text = "\n".join(
            f"{'User' if m.role == 'user' else 'Assistant'}: {m.content[:300]}"
            for m in recent
        )
        response = _call_chat(
            [
                SystemMessage(
                    content=(
                        "You are a conversation topic analyzer. Given a conversation history and a new question, "
                        "return only YES if the new question is about a completely different legal topic than the "
                        "conversation so far, or NO if it is related or a natural continuation. "
                        "Be conservative — only return YES for clear topic changes, not for follow-up questions "
                        "or related subtopics."
                    )
                ),
                HumanMessage(
                    content=(
                        "Conversation history:\n{history}\n\n"
                        "New question: {query}\n\n"
                        "Answer YES or NO:"
                    ).format(history=history_text, query=current_query)
                ),
            ],
            max_tokens=5,
        )
        return response.strip().upper().startswith("YES")
    except Exception:
        return False


DOCUMENT_SESSION_HISTORY_LIMIT = 5

# Characters of history one answer may carry: ~7k tokens at the 3.5 chars/token
# measured for Italian. Sized for the 20k-token serving context, where the
# answering step's system prompt (~3k), retrieved data (~2k) and a level-4
# answer (2.4k) already take ~7.5k. Without it, stored history reaches
# SUMMARIZATION_CHAR_THRESHOLD (~25k tokens) before anything shrinks it, so long
# conversations overflowed first. Set HISTORY_CHAR_BUDGET when the context changes.
# v79.19.24: unset, sized from CONTEXT_BUDGET (context_budget.scaled, the ~7.5k
# above fixed): 53,184 at 32,768; 24,000 at 20,000.
HISTORY_CHAR_BUDGET = int(os.environ.get("HISTORY_CHAR_BUDGET") or context_budget.scaled(24000, fixed=7500))
# When older turns are dropped, the opening message is kept (it usually states
# the case), capped so it cannot crowd out the recent exchange.
OPENING_MESSAGE_CHARS = 1500


def _format_anchors(anchors: Dict[str, Any]) -> str:
    """Render accumulated session anchors as one line of grounding context."""
    if not anchors:
        return ""
    parts = []
    if anchors.get("articles"):
        parts.append(f"Articoli: {', '.join(anchors['articles'])}")
    if anchors.get("law_hints"):
        parts.append(f"Codici: {', '.join(anchors['law_hints'])}")
    if anchors.get("ccnl_sector"):
        parts.append(f"CCNL: {anchors['ccnl_sector']}")
    if anchors.get("calc_types"):
        parts.append(f"Calcoli: {', '.join(anchors['calc_types'])}")
    return " | ".join(parts)


def _fit_history(turns: List[Dict[str, Any]], budget: int) -> List[Dict[str, Any]]:
    """The newest turns whose content fits in `budget` characters.

    Drops from the oldest end. The newest turn is always kept, cut to the
    budget if it alone exceeds it, so a follow-up never loses the answer it
    refers to. When turns were dropped, the kept run does not open on an
    assistant reply whose question is gone.
    """
    kept: List[Dict[str, Any]] = []
    used = 0
    for turn in reversed(turns):
        if used + len(turn["content"]) > budget:
            if not kept:
                kept.append({**turn, "content": turn["content"][:budget] + " […]"})
            break
        kept.append(turn)
        used += len(turn["content"])
    kept.reverse()
    if 1 < len(kept) < len(turns) and kept[0]["role"] == "assistant":
        kept = kept[1:]
    return kept


def conversation_rito_of(session: "ChatSession") -> str:
    """79.19.40.26 (part 3a, BARE_ARTICLE_CONTEXT_LAW): the rito of the case the session holds open
    (article_answer.conversation_rito) -- "" with the switch off, no open case or any failure (the turn as before)."""
    try:
        from ..rag import article_answer
        if not article_answer.context_enabled():
            return ""
        return article_answer.conversation_rito(getattr(session, "anchors", None) or {})
    except Exception as exc:            # noqa: BLE001 -- no matter: the request answered as before
        logger.warning("conversation rito not read: %s", exc)
        return ""


def build_history_messages(session: "ChatSession") -> List[Dict[str, Any]]:
    """Slice this turn's stored history down to what the LLM call should see.

    Excludes the message just added for the current turn. Document sessions
    are first capped to the last few messages, since a document-scoped turn
    only needs the recent exchange about that file. Every session is then held
    to HISTORY_CHAR_BUDGET, newest turns first: a conversation under the budget
    goes through whole, exactly as before. The compression stub
    _summarize_if_needed() leaves behind is excluded — it's a human-facing
    notice, not conversation content the LLM should read as a turn.

    Context from turns the model no longer sees arrives as system-role entries
    ahead of the history (synthesis.py's _with_history, the only consumer of
    this list, threads them in): the rolling summary when one exists, the
    accumulated anchors whenever older turns are missing (summarized or over
    the budget), and the conversation's opening message when turns were
    dropped that no summary covers yet. This only affects what goes to the
    LLM — Postgres and session.messages always keep the full history (up to
    the MAX_HISTORY_TURNS cap and whatever _summarize_if_needed folds into
    summary).
    """
    history = session.messages[:-1]
    if session.session_type == "document":
        history = history[-DOCUMENT_SESSION_HISTORY_LIMIT:]
    turns = [
        {"role": m.role, "content": m.content}
        for m in history
        if (m.metadata or {}).get("type") != "system_compression"
    ]

    prefix: List[Dict[str, Any]] = []
    if session.summary:
        prefix.append({
            "role": "system",
            "content": f"Riepilogo conversazione precedente:\n{session.summary}",
        })
    over_budget = (
        sum(len(t["content"]) for t in turns + prefix) > HISTORY_CHAR_BUDGET
    )
    if session.summary or over_budget:
        anchor_text = _format_anchors(session.anchors)
        if anchor_text:
            prefix.append({
                "role": "system",
                "content": f"Argomenti discussi in questa sessione: {anchor_text}",
            })
    opening = None
    if over_budget and not session.summary:
        opening = next((t for t in turns if t["role"] == "user"), None)
    if opening:
        text = opening["content"]
        if len(text) > OPENING_MESSAGE_CHARS:
            text = text[:OPENING_MESSAGE_CHARS] + " […]"
        prefix.append({
            "role": "system",
            "content": f"Primo messaggio dell'utente in questa conversazione:\n{text}",
        })

    budget = max(
        HISTORY_CHAR_BUDGET - sum(len(p["content"]) for p in prefix),
        HISTORY_CHAR_BUDGET // 2,
    )
    kept = _fit_history(turns, budget)
    if opening and any(t is opening for t in kept):
        prefix.pop()  # the opening message survived the budget on its own

    return prefix + kept


def mark_document_session(session: "ChatSession") -> None:
    """Promote a session to "document" and refresh its TTL when the most
    recent user turn was answered from an uploaded file.

    Checked off the last user message's metadata (stamped with document_role
    by the document-aware branch in api.py) rather than scanning the whole
    history — the signal only ever needs to reflect this turn. session_type
    is sticky once past "rag": a document turn never un-marks a session that
    is already "calculation", and once "document" it stays "document".
    """
    last_user = next((m for m in reversed(session.messages) if m.role == "user"), None)
    if not last_user or not (last_user.metadata or {}).get("document_role"):
        return
    if session.session_type == "rag":
        session.session_type = "document"
    session.expires_at = datetime.now(timezone.utc) + timedelta(hours=24)
    session._dirty = True


class ChatBot:
    """Stateful chatbot that wraps the RAG pipeline with conversation memory."""

    def __init__(self):
        self._sessions: Dict[str, ChatSession] = {}
        self._lock = threading.Lock()
        self._sessions_file = SESSIONS_FILE
        self._load_sessions()

    def _load_sessions(self) -> None:
        """Start with an empty cache.

        Postgres is the primary read store: get_session() loads a conversation
        on demand the first time it is asked for. sessions.json is still
        written by _save_sessions() but is never read back -- 79.19.40.74 (6, SESSION_RESUME): with the switch on, its
        anonymous conversations are taken back here, before the first save rewrites the file with the cache alone.
        """
        self._sessions = {}
        if resume_on():
            self._read_back()

    def _save_sessions(self) -> None:
        with self._lock:
            snapshot = [s.to_dict() for s in self._sessions.values()]
            # Only sessions that actually changed. This used to be every session
            # in memory, so one chat message issued hundreds of SELECT + UPDATE +
            # COMMIT cycles, rewriting every conversation's full message history.
            db_sessions = [
                s for s in self._sessions.values()
                if s.user_id and s.tenant_id and s._dirty
            ]

        # Write to JSON file
        try:
            dir_ = os.path.dirname(self._sessions_file) or "."
            os.makedirs(dir_, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(dir=dir_, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump({"sessions": snapshot}, f, ensure_ascii=False, indent=2)
                os.replace(tmp_path, self._sessions_file)
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
        except Exception as e:
            logger.error("Failed to save sessions to %s: %s", self._sessions_file, e)

        # Persist to PostgreSQL (failures are logged but never break the JSON save)
        if db_sessions:
            try:
                from ..db.base import SessionLocal
                from ..db.crud import upsert_conversation_from_session
                db = SessionLocal()
                try:
                    failed = 0
                    for s in db_sessions:
                        # Isolated per session: this loop used to share a single
                        # try/except, so one malformed id aborted the whole sync
                        # and every session after it never reached Postgres.
                        try:
                            upsert_conversation_from_session(
                                db,
                                session_id=s.session_id,
                                user_id=s.user_id,
                                tenant_id=s.tenant_id,
                                title=s.title,
                                messages=[m.to_dict() for m in s.messages],
                                session_language=s.session_language,
                                session_type=s.session_type,
                                expires_at=s.expires_at,
                                anchors=s.anchors,
                                summary=s.summary,
                                summary_covers_turns=s.summary_covers_turns,
                            )
                            s._dirty = False
                        except Exception as exc:
                            db.rollback()
                            failed += 1
                            logger.debug(
                                "Skipping session %s during Postgres sync: %s",
                                s.session_id, exc,
                            )
                    if failed:
                        logger.warning(
                            "Postgres sync: %d of %d session(s) could not be persisted",
                            failed, len(db_sessions),
                        )
                finally:
                    db.close()
            except Exception as e:
                logger.warning("Failed to persist sessions to PostgreSQL: %s", e)

    def create_session(self, user_id: Optional[str] = None, tenant_id: Optional[str] = None) -> ChatSession:
        session = ChatSession(user_id=user_id, tenant_id=tenant_id)
        with self._lock:
            self._sessions[session.session_id] = session
        logger.info("Created session %s", session.session_id)
        self._save_sessions()
        return session

    def get_session(
        self,
        session_id: str,
        user_id: Optional[str] = None,
        db: Optional["Session"] = None,
    ) -> Optional[ChatSession]:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is not None:
            if user_id is not None and session.user_id != user_id:
                return None
            return session

        # Cache miss — Postgres is the primary store. Anonymous callers
        # (user_id=None) never read it: anonymous sessions live in memory only.
        if user_id is None and resume_on():     # 79.19.40.74 (6): the stored copy, read back once
            return self._anonymous_from_file(session_id)
        if db is None or user_id is None:
            return None
        return self._load_session_from_postgres(session_id, user_id, db)

    def _read_back(self) -> int:
        """79.19.40.74 (6, SESSION_RESUME): every anonymous conversation of the stored copy (sessions.json) not in memory
        taken back into the cache (the next save writes the whole cache, so they are kept); one past its TTL never
        taken back, its id kept as expired. The number taken back (0 when the file cannot be read)."""
        try:
            with open(self._sessions_file, encoding="utf-8") as f:
                stored = (json.load(f) or {}).get("sessions") or []
        except (OSError, ValueError) as e:
            logger.info("SESSION_RESUME: stored sessions not read (%s)", e)
            return 0
        back = 0
        for d in stored:
            if not isinstance(d, dict) or d.get("user_id") or not d.get("session_id"):
                continue
            try:
                loaded = ChatSession.from_dict(d)
            except Exception as e:      # noqa: BLE001 -- one unreadable entry skipped
                logger.info("SESSION_RESUME: stored session %s not read (%s)", d.get("session_id"), e)
                continue
            with self._lock:
                if _past(loaded.expires_at):
                    self._expired_back = getattr(self, "_expired_back", set()) | {loaded.session_id}
                elif loaded.session_id not in self._sessions:
                    self._sessions[loaded.session_id] = loaded
                    back += 1
        logger.info("SESSION_RESUME: %d anonymous conversation(s) read back from %s", back, self._sessions_file)
        return back

    def _anonymous_from_file(self, session_id: str) -> Optional[ChatSession]:
        """79.19.40.74 (6, SESSION_RESUME): an anonymous id not in memory -- the stored copy read again (another worker
        may have written it since this one started, _read_back), then the conversation from the cache; one past its TTL
        raises SessionExpiredError; None when the file does not hold it."""
        self._read_back()
        with self._lock:
            session = self._sessions.get(session_id)
            expired = session_id in getattr(self, "_expired_back", set())
        if session is None and expired:
            raise SessionExpiredError(f"Session {session_id} has expired")
        return session if session is not None and session.user_id is None else None

    def _load_session_from_postgres(
        self, session_id: str, user_id: str, db: "Session"
    ) -> Optional[ChatSession]:
        try:
            conv_id = uuid.UUID(session_id)
            owner_id = uuid.UUID(user_id)
        except (ValueError, TypeError, AttributeError):
            return None  # not a UUID, so it cannot be a stored conversation

        from ..db.crud import get_conversation_by_id
        row = get_conversation_by_id(db, conv_id, owner_id)
        if row is None:
            return None

        # Ownership is already enforced by get_conversation_by_id's WHERE
        # clause, so this can't be used to probe another user's session ids.
        if row.expires_at is not None and row.expires_at < datetime.now(timezone.utc):
            raise SessionExpiredError(f"Session {session_id} has expired")

        messages = row.messages if isinstance(row.messages, list) else []
        loaded = ChatSession.from_dict({
            "session_id": str(row.id),
            "user_id": str(row.user_id),
            "tenant_id": str(row.tenant_id),
            "title": row.title or "Nuova conversazione",
            "messages": messages,
            "session_language": row.session_language or DEFAULT_LANGUAGE,
            "session_type": row.session_type or "rag",
            "expires_at": row.expires_at.isoformat() if row.expires_at else None,
            "anchors": row.anchors or {},
            "summary": row.summary or "",
            "summary_covers_turns": row.summary_covers_turns or 0,
            "created_at": (
                row.created_at.isoformat()
                if row.created_at else datetime.now(timezone.utc).isoformat()
            ),
            # Not stored in Postgres. A conversation that already has messages
            # has had its first turn; without this the language would be
            # re-detected on the next message.
            "_language_fixed_from_first_turn": bool(messages),
        })
        # Two requests can miss the cache for the same id at once: keep the first
        # object so both end up mutating the same session.
        with self._lock:
            session = self._sessions.setdefault(loaded.session_id, loaded)
        if session.user_id != user_id:
            return None
        return session

    def _find_session(
        self, session_id: str, user_id: Optional[str]
    ) -> Optional[ChatSession]:
        """get_session() with a Postgres fallback on a private connection.

        For callers that run outside a request's own database session — chat()
        runs in a worker thread, and delete_session() opens its own connection.
        """
        session = self.get_session(session_id, user_id=user_id)
        if session is not None or user_id is None:
            return session
        from ..db.base import SessionLocal
        db = SessionLocal()
        try:
            return self.get_session(session_id, user_id=user_id, db=db)
        finally:
            db.close()

    def delete_session(self, session_id: str, user_id: Optional[str] = None) -> bool:
        # Not cached (after a restart, say)? Load it from Postgres first so the
        # ownership check covers it and the row can actually be deleted.
        session = self._find_session(session_id, user_id)
        if session is None:
            return False
        with self._lock:
            deleted = self._sessions.pop(session.session_id, None) is not None
        if deleted:
            self._save_sessions()
            try:
                from ..db.base import SessionLocal
                from ..db.crud import delete_conversation_by_session_id
                db = SessionLocal()
                try:
                    delete_conversation_by_session_id(db, session_id)
                finally:
                    db.close()
            except Exception as e:
                logger.warning("Failed to delete session from PostgreSQL: %s", e)
        return deleted

    def list_sessions(
        self, user_id: Optional[str] = None, db: Optional["Session"] = None
    ) -> List[Dict[str, Any]]:
        if db is not None and user_id is not None:
            try:
                owner_id = uuid.UUID(user_id)
            except (ValueError, TypeError, AttributeError):
                return []
            from ..db.crud import list_user_conversations
            return [
                {
                    "session_id": c["id"],
                    "created_at": c["created_at"],
                    "title": c["title"] or "Nuova conversazione",
                    "message_count": c["message_count"],
                }
                for c in list_user_conversations(db, owner_id)
            ]

        # No database, or no user: all there is to list is what is cached in
        # memory (anonymous sessions never reach Postgres).
        with self._lock:
            sessions = sorted(self._sessions.values(), key=lambda s: s.created_at, reverse=True)
            if user_id is not None:
                sessions = [s for s in sessions if s.user_id == user_id]
        return [
            {
                "session_id": s.session_id,
                "created_at": s.created_at,
                "title": s.title,
                "message_count": len(s.messages),
            }
            for s in sessions
        ]

    def chat(self, session_id: str, user_message: str,
             user_id: Optional[str] = None,
             tenant_id: Optional[str] = None,
             intake: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Process a user message within a session and return the response.

        intake (v61): the request's intake (src/rag/intake.py), kept on the user's message.

        Returns:
            {
                "session_id": str,
                "answer": str,
                "original_query": str,
                "resolved_query": str,
            }
        """
        # An unknown id is an error, not a new session: creating one here would
        # let a caller overwrite another user's conversation.
        session = self._find_session(session_id, user_id)
        if session is None:
            raise SessionNotFoundError(f"Session {session_id} not found")

        if session.user_id is not None and session.user_id != user_id:
            raise PermissionError(f"Session {session_id} does not belong to this user")

        if user_id and session.user_id is None:
            session.user_id = user_id
            session.tenant_id = tenant_id

        # Record the user message
        session.add_message("user", user_message, **({"metadata": {"intake": intake}} if intake else {}))

        # Generate title on the first message
        if len(session.messages) == 1:
            session.title = _generate_session_title(user_message)

        # Session language: explicit switch, or auto-detect on first long message (default Italian)
        switch = detect_explicit_language_switch(
            user_message, normalize_lang(session.session_language)
        )
        if switch:
            session.session_language = switch
        if not session._language_fixed_from_first_turn:
            if not switch and should_auto_detect_language(user_message):
                session.session_language = detect_language_llm(user_message)
            session._language_fixed_from_first_turn = True

        # Rewrite query with conversation context for follow-ups
        # Skip rewrite entirely on first message (no prior context to resolve against)
        if len(session.messages) <= 1:
            resolved_query = user_message
        else:
            recent_history = session.get_recent_context()
            # Exclude the message we just added (last one) from rewrite context
            context_for_rewrite = recent_history[:-1] if len(recent_history) > 1 else []
            resolved_query = _rewrite_query_with_context(
                user_message, context_for_rewrite, session.session_language
            )

        # Fetch AI behaviour settings from DB; fall back to test user when unauthenticated
        if session.user_id:
            settings = get_user_settings(session.user_id)
        else:
            settings = get_user_settings_by_email(_FALLBACK_USER_EMAIL)

        # If the previous assistant turn asked a clarifying question, this message is
        # the user's answer — seed the graph so it re-ranks the stashed sections
        # instead of re-running retrieval from scratch.
        last_assistant_msg = next((m for m in reversed(session.messages) if m.role == "assistant"), None)
        awaiting_clarification_in = bool(
            (last_assistant_msg.metadata or {}).get("awaiting_clarification")
        ) if last_assistant_msg else False
        pending_sections_in = (
            (last_assistant_msg.metadata or {}).get("pending_sections") or []
            if awaiting_clarification_in else []
        )
        pending_calculation_in = last_pending_calculation(session)

        # Same contract for a pending summary confirmation: the previous
        # assistant turn asked the user to confirm/correct a draft summary, so
        # this message is that answer — route it to apply_summary_confirmation
        # instead of running retrieval.
        awaiting_summary_in = bool(
            (last_assistant_msg.metadata or {}).get("awaiting_summary_confirmation")
        ) if last_assistant_msg else False
        pending_summary_in = (
            (last_assistant_msg.metadata or {}).get("pending_summary")
            if awaiting_summary_in else None
        )

        # Run through the RAG pipeline
        # History sent to the synthesis LLM (excludes the current user message),
        # sized per session_type — see build_history_messages().
        prior_messages = build_history_messages(session)
        conversation = conversation_rito_of(session)       # 79.19.40.26 (part 3a): "" with the switch off
        try:
            result = rag_run(
                resolved_query,
                raw_query=user_message,
                session_language=session.session_language,
                user_id=session.user_id,
                tenant_id=session.tenant_id,
                tone=settings["tone"],
                standing=settings["standing"],
                response_length=settings["response_length"],
                awaiting_clarification=awaiting_clarification_in,
                pending_sections=pending_sections_in,
                chat_history=prior_messages,
                pending_calculation=pending_calculation_in,
                awaiting_summary_confirmation=awaiting_summary_in,
                pending_summary=pending_summary_in,
                # v68: a cenni or a quesito -- the plain answer's grounding (plain_grounding)
                **({"deliverable": str(intake["deliverable"])} if (intake or {}).get("deliverable") else {}),
                **({"conversation_rito": conversation} if conversation else {}),
            )
            answer = result.get("answer", "I couldn't find an answer to your question.")
            references = _strip_embeddings(result.get("references", []))
            status_messages = result.get("status_messages") or []
            citations = result.get("citations") or []
            awaiting_clarification_out = bool(result.get("awaiting_clarification"))
            pending_sections_out = result.get("pending_sections") or []
            pending_calculation_out = result.get("pending_calculation")
            conversions_out = result.get("calculation_conversions") or []
            # Set only by apply_summary_confirmation, when this turn resolved a
            # pending summary confirmation — see the compression step below.
            confirmed_summary = result.get("confirmed_summary")
            confirmed_summary_covers = result.get("confirmed_summary_covers_turns") or 0
            # session_type is sticky once past "rag" — never reassigned here
            # if it's already "calculation" or "document".
            if session.session_type == "rag" and result.get("calc_route") == "calculate":
                session.session_type = "calculation"
        except Exception as e:
            _e_str = str(e)
            if "maximum context length" in _e_str or "input_tokens" in _e_str:
                logger.warning("RAG pipeline context overflow: %s", e)
                answer = (
                    "La domanda ha generato troppo contesto per essere elaborata. "
                    "Si prega di riformulare la domanda in modo più specifico."
                )
            else:
                logger.error("RAG pipeline error: %s", e, exc_info=True)
                answer = (
                    "Si è verificato un errore durante l'elaborazione della domanda. "
                    "Riprova tra qualche istante."
                )
            result = {}
            references = []
            status_messages = []
            citations = []
            awaiting_clarification_out = False
            pending_sections_out = []
            pending_calculation_out = None
            conversions_out = []
            confirmed_summary = None
            confirmed_summary_covers = 0

        # Detect topic drift and append a note when the user switches topics mid-session
        _DRIFT_NOTES = {
            "it": "\n\n---\n💡 Questo argomento sembra diverso dalla conversazione precedente. Considera di aprire una nuova chat per mantenere il contesto separato.",
            "es": "\n\n---\n💡 Este tema parece diferente a la conversación anterior. Considera abrir un nuevo chat para mantener el contexto separado.",
        }
        _drift_note = _DRIFT_NOTES.get(session.session_language, "\n\n---\n💡 This topic seems different from your previous conversation. Consider opening a new chat to keep the context separate.")
        if result.get("off_topic"):
            # off_topic: query classified as outside legal/professional domain
            _generic_fallback = {
                "it": "La domanda sembra esulare dall'ambito legale e professionale. Sono qui per assistere su questioni giuridiche, contrattuali o normative.",
                "es": "La pregunta parece estar fuera del ámbito legal y profesional. Estoy aquí para ayudar con cuestiones jurídicas, contractuales o normativas.",
                "en": "The question seems to fall outside the legal and professional domain. I am here to assist with legal, contractual, or regulatory matters.",
            }
            answer = _generic_fallback.get(session.session_language, _generic_fallback["it"])
        elif not result.get("retrieval_quality_ok") and not answer.strip():
            # retrieval_quality_ok=False — query too broad or no quality results.
            # Extract document titles from references to show the user what topics exist.
            _references = result.get("references", [])
            _doc_titles = []
            for ref in _references:
                sources = ref.get("sources", []) if isinstance(ref, dict) else []
                for src in sources:
                    title = src.get("document_title") if isinstance(src, dict) else None
                    if title and title not in _doc_titles:
                        _doc_titles.append(title)
                if len(_doc_titles) >= 3:
                    break
            if _doc_titles:
                _topics = ", ".join(_doc_titles[:3])
                _broad_msg = {
                    "it": f"Avrei bisogno di una domanda più precisa perché nella base dati trovo notizie in {_topics}. Cosa ti interessa in particolare?",
                    "es": f"Necesitaría una pregunta más precisa porque en la base de datos encuentro información sobre {_topics}. ¿Qué le interesa en particular?",
                    "en": f"I would need a more precise question because in the knowledge base I find information on {_topics}. What are you specifically interested in?",
                }
                answer = _broad_msg.get(session.session_language, _broad_msg["it"])
            else:
                _no_data_fallback = {
                    "it": "Non ho trovato informazioni sufficienti nel database per rispondere a questa domanda. Prova a specificare meglio l'argomento o a citare un articolo o una norma specifica.",
                    "es": "No he encontrado información suficiente en la base de datos para responder a esta pregunta. Intenta especificar mejor el tema o citar un artículo o norma específica.",
                    "en": "I could not find sufficient information in the knowledge base to answer this question. Try specifying the topic further or referencing a specific article or regulation.",
                }
                answer = _no_data_fallback.get(session.session_language, _no_data_fallback["it"])
                # Replacing the answer with a "not found" fallback without
                # clearing citations leaves the original RAG-generated
                # citations attached to a message that explicitly says
                # nothing was found — actively misleading. Clear them here.
                citations = []
        elif len(session.messages) > 4:
            drift_context = session.get_recent_context()
            drift_context = drift_context[:-1] if len(drift_context) > 1 else []
            if detect_topic_drift(user_message, drift_context, session.session_language) and not result.get("answer", "").startswith("💡"):
                answer += _drift_note

        # This turn resolved a pending summary confirmation (apply_summary_confirmation
        # ran in the graph) — apply the compression now that the text is confirmed.
        # Sliced against confirmed_summary_covers rather than recomputed: no messages
        # were removed since that count was taken, only appended, so the same prefix
        # of live_msgs is still exactly what was summarized.
        if confirmed_summary:
            session.summary = confirmed_summary
            session.summary_covers_turns += confirmed_summary_covers
            live_msgs = [
                m for m in session.messages
                if (m.metadata or {}).get("type") != "system_compression"
            ]
            keep = live_msgs[confirmed_summary_covers:]
            compression_msg = Message(
                role="assistant",
                content=(
                    "📝 La conversazione è stata compressa per ottimizzare la memoria. "
                    "Il contesto essenziale è stato preservato."
                ),
                metadata={"type": "system_compression"},
            )
            session.messages = [compression_msg] + keep
            session._pending_summary = None
            session._pending_summary_covers = 0
            session._dirty = True

        # Check whether this turn just crossed the summarization threshold and, if
        # so, append a confirmation question to the real answer above — same
        # append-don't-replace contract as the clarifying question and drift note,
        # so a housekeeping check never swallows the answer to what was actually asked.
        confirmation_question = session._summarize_if_needed()
        if confirmation_question:
            answer = answer.rstrip() + "\n\n" + confirmation_question

        # Record the assistant response
        session.add_message("assistant", answer, metadata={
            "references": references,
            "citations": citations,
            "awaiting_clarification": awaiting_clarification_out,
            **({"pending_sections": pending_sections_out} if awaiting_clarification_out else {}),
            **({"pending_calculation": pending_calculation_out} if pending_calculation_out else {}),
            # The audit trail for any deterministic input conversion (e.g. a
            # monthly rent annualized). Persisted because the number in the
            # answer cannot be checked without it; omitted entirely when
            # nothing was converted, which is the ordinary case.
            **({"calculation_conversions": conversions_out} if conversions_out else {}),
            "awaiting_summary_confirmation": bool(confirmation_question),
            **({
                "pending_summary": {
                    "text": session._pending_summary,
                    "covers_turns": session._pending_summary_covers,
                },
                "type": "summary_confirmation",
            } if confirmation_question else {}),
        })

        # Accumulate anchor references from this turn's RAG result before the
        # session is persisted.
        session.update_anchors(result)

        self._save_sessions()

        return {
            "session_id": session.session_id,
            "answer": answer,
            "original_query": user_message,
            "resolved_query": resolved_query,
            "session_language": session.session_language,
            "title": session.title,
            "status_messages": status_messages,
            "citations": citations,
            "awaiting_clarification": awaiting_clarification_out,
            "awaiting_summary_confirmation": bool(confirmation_question),
            "is_comparison": bool(result.get("is_comparison")),
        }
