"""79.19.40.68 (RUN_RECORD on): the full messages sent to the writer and to the legal check, one entry per answer, in a
file beside the article trace -- <STATE_DIR>/logs/answer_messages/<sid>.json {"sid", "answers": [{"answer", "writer":
[{call, messages, sha256, chars}], "legal_check": [...]}]}; scripts/repeat_run.py copies an answer's two parts into the
case folder as writer_prompt_run<i>.json and legal_check_run<i>.json. The answer's record keeps each call's sha256 and
size (state «answer_messages»). Off (RUN_RECORD off): nothing written. Never fails the answer."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

FOLDER = "answer_messages"
KEY = "answer_messages"             # state: {answer, writer: [{call, sha256, chars}], legal_check: [...]}
KINDS = ("writer", "legal_check")
FILE_NAMES = {"writer": "writer_prompt", "legal_check": "legal_check"}     # repeat_run: <name>_run<i>.json


def enabled() -> bool:
    from .feature_flags import recording
    return recording()


def path_of(sid: str) -> str:
    from .. import state_paths
    return os.path.join(state_paths.logs_dir(), FOLDER, f"{sid}.json")


def _role(m: Any) -> str:
    kind = type(m).__name__
    return {"SystemMessage": "system", "HumanMessage": "user", "AIMessage": "assistant"}.get(kind, kind)


def as_json(messages: Sequence[Any]) -> List[Dict[str, str]]:
    return [{"role": _role(m), "content": str(getattr(m, "content", m) or "")} for m in messages or []]


def sha256(messages: Sequence[Dict[str, str]]) -> str:
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def begin(state: Dict[str, Any]) -> None:
    """The writer's first call of an answer: a new entry (the answer's number as the article trace counts it)."""
    if enabled() and isinstance(state, dict):
        state[KEY] = {"answer": len(state.get("history") or []), "writer": [], "legal_check": []}


def add(state: Dict[str, Any], kind: str, messages: Sequence[Any], call: str = "main",
        model: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """One call's messages saved (kind «writer» or «legal_check»); its {call, sha256, chars} in the state's summary.
    79.19.40.79 (WRITER_MODEL_SEPARATE): model -- the model the call goes to, kept as «model» (None: no key)."""
    if not enabled() or not isinstance(state, dict) or kind not in KINDS:
        return None
    try:
        msgs = as_json(messages)
        entry = {"call": call, "sha256": sha256(msgs), "chars": sum(len(m["content"]) for m in msgs)}
        if model is not None:
            entry["model"] = model
        summary = state.get(KEY) if isinstance(state.get(KEY), dict) else None
        if summary is None:
            begin(state)
            summary = state[KEY]
        summary.setdefault(kind, []).append(entry)
        from .article_trace import session_id
        sid = session_id(state)
        path = path_of(sid)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(path, encoding="utf-8") as f:
                held = json.load(f)
        except (OSError, ValueError):
            held = {}
        answers = list(held.get("answers") or []) if isinstance(held, dict) else []
        n = summary.get("answer")
        mine = next((a for a in answers if isinstance(a, dict) and a.get("answer") == n), None)
        if mine is None:
            mine = {"answer": n, "writer": [], "legal_check": []}
            answers.append(mine)
        mine.setdefault(kind, []).append({**entry, "messages": msgs})
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"sid": sid, "answers": answers}, f, ensure_ascii=False, indent=1)
        return entry
    except Exception:           # noqa: BLE001 -- the answer never fails for its log
        logger.warning("answer_messages: not saved", exc_info=True)
        return None


def summary(state: Dict[str, Any]) -> Dict[str, Any]:
    got = (state or {}).get(KEY)
    return dict(got) if isinstance(got, dict) else {}


def parts(sid: str) -> Dict[str, Any]:
    """For scripts/repeat_run.py: the last answer's {writer: {...}, legal_check: {...}} of the session's file."""
    try:
        with open(path_of(sid), encoding="utf-8") as f:
            held = json.load(f)
    except (OSError, ValueError):
        return {}
    answers = [a for a in (held.get("answers") or []) if isinstance(a, dict)] if isinstance(held, dict) else []
    if not answers:
        return {}
    last = answers[-1]
    return {kind: {"sid": sid, "answer": last.get("answer"), "calls": list(last.get(kind) or [])} for kind in KINDS}
