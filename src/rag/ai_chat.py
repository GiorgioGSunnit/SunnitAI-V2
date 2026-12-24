"""LLM and embedding model initialization.

Supports:
  - Chat: OpenAI, or any OpenAI-compatible endpoint (vLLM, Ollama, RunPod)
  - Embeddings: OpenAI, or local HuggingFace models (no API key needed)

Configuration via environment variables (see .env.example).
"""

import logging
import re
import sys
import threading
import time
import os
from typing import List, Optional, Union

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .llm_reply import parse_json_reply, strip_think  # noqa: F401  (parse_json_reply: imported from here by the pipeline)
from .models import DocumentEntities
from .verbose_logger import vlog

load_dotenv()

from . import embedding_config  # noqa: E402
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Chat model
# ---------------------------------------------------------------------------

from langchain_openai import ChatOpenAI

# Qwen3 (the production model since 2 Nov) reasons before it answers, and the reasoning counts against max_tokens:
# vLLM strips it from the reply, so a section can come back cut with no reasoning in sight. Prod, 2-4 Nov: 3 writer
# sections, 1 rewrite, 1 chat answer and 4 session titles cut in 8 chat requests. LLM_THINKING=false asks the chat
# template not to reason (enable_thinking=False, as scripts/exp_ruling_cards.py does for the cards: 20/20 complete,
# other models' templates ignore it). Unset keeps the model's default: the field is vLLM's, OpenAI's API rejects it.
_NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
_OFF = {"false", "0", "no", "off"}


# v70 (3): LLM_THINKING=per_call -- reasoning off by default (the no-reasoning body, as «false»), on only for the calls
# that ask for it (_call_chat(thinking=True): the thesis selection and the writer), each with THINKING_EXTRA_TOKENS more
# max_tokens, since the reasoning counts against them. Under any other setting thinking= is ignored: unset must send
# nothing (OpenAI's API rejects the field).
_PER_CALL = {"per_call", "per-call", "call"}
_THINKING = {"chat_template_kwargs": {"enable_thinking": True}}
# v78.1.1: LLM_REASONING_EFFORT (unset by default) -- when set, a call with thinking on sends it as
# chat_template_kwargs["reasoning_effort"] beside enable_thinking (a model whose template ignores the key: no change);
# read at call time, so a script's --reasoning-effort (thesis_replay, nightly_sim) overrides it for its run
REASONING_EFFORT_ENV = "LLM_REASONING_EFFORT"
THINKING_EXTRA_TOKENS = int(os.getenv("LLM_THINKING_EXTRA_TOKENS", "2000") or 2000)


def _thinking_kwargs(setting: Optional[str]) -> dict:
    """ChatOpenAI kwargs for the LLM_THINKING setting: the no-reasoning body when it says no (or per_call: off unless a
    call asks), else nothing."""
    if (setting or "").strip().lower() in _OFF | _PER_CALL:
        return {"extra_body": _NO_THINKING}
    return {}


def per_call(setting: Optional[str] = None) -> bool:
    """v70 (3): LLM_THINKING=per_call -- the calls choose (thinking_bind)."""
    value = os.getenv("LLM_THINKING") if setting is None else setting
    return (value or "").strip().lower() in _PER_CALL


def reasoning_effort() -> str:
    """v78.1.1: LLM_REASONING_EFFORT, stripped; "" when unset."""
    return (os.getenv(REASONING_EFFORT_ENV) or "").strip()


def thinking_body() -> dict:
    """The body of a call with thinking on: enable_thinking, and reasoning_effort when LLM_REASONING_EFFORT is set."""
    effort = reasoning_effort()
    if not effort:
        return _THINKING
    return {"chat_template_kwargs": {**_THINKING["chat_template_kwargs"], "reasoning_effort": effort}}


def thinking_bind(thinking: Optional[bool], max_tokens: Optional[int], setting: Optional[str] = None) -> dict:
    """v70 (3): the bind kwargs a call's thinking choice adds -- under per_call only: thinking=True the reasoning body and
    THINKING_EXTRA_TOKENS more max_tokens; anything else nothing (the model's global body stands). v78.1.1: the body
    carries reasoning_effort when LLM_REASONING_EFFORT is set (thinking_body)."""
    if not thinking or not per_call(setting):
        return {}
    out: dict = {"extra_body": thinking_body()}
    if max_tokens is not None:
        out["max_tokens"] = max_tokens + THINKING_EXTRA_TOKENS
    return out


_chat_kwargs = {
    "model": os.getenv("LLM_MODEL", os.getenv("OPENAI_MODEL", "nemotron-2-30B-A3B")),
    "temperature": 0,
    "api_key": os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY")),
    "request_timeout": 240,
    "max_tokens": 1500,
    **_thinking_kwargs(os.getenv("LLM_THINKING")),
}


def _announce_thinking(setting: Optional[str]) -> Optional[str]:
    """The startup notice for a thinking switch that is off, printed as well as logged: the service runs under
    uvicorn, which leaves the root logger unconfigured, so an INFO line never reaches the journal (4 Nov: the deploy
    check counted 0). The verbose logger prints for the same reason."""
    if not _thinking_kwargs(setting):
        return None
    notice = (f"LLM_THINKING={setting.strip()}: the chat model reasons only where a call asks (thesis selection, the "
              "writer)" if per_call(setting) else
              f"LLM_THINKING={setting.strip()}: the chat model is asked not to reason before answering")
    logger.info(notice)
    print(notice, flush=True)
    return notice


_announce_thinking(os.getenv("LLM_THINKING"))

_llm_base_url = os.getenv("LLM_BASE_URL")
if _llm_base_url:
    _chat_kwargs["base_url"] = _llm_base_url

chat_model = ChatOpenAI(**_chat_kwargs)

# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------

_embedding_provider = os.getenv("EMBEDDING_PROVIDER", "auto").lower()
_embed_base_url = os.getenv("EMBEDDING_BASE_URL")
_embed_api_key = os.getenv(
    "EMBEDDING_API_KEY",
    os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY")),
)

def _init_embedding_model():
    """Initialize the embedding model based on config.

    Priority:
      1. EMBEDDING_PROVIDER=local  → always use HuggingFace
      2. EMBEDDING_PROVIDER=openai → always use OpenAI
      3. EMBEDDING_PROVIDER=auto (default):
         - If EMBEDDING_BASE_URL is set → use OpenAI client with custom base
         - If OPENAI_API_KEY is set → use OpenAI
         - Otherwise → use local HuggingFace model
    """
    if _embedding_provider == "local":
        return _init_local_embeddings()

    if _embedding_provider == "openai":
        return _init_openai_embeddings()

    # Auto-detect
    if _embed_base_url:
        return _init_openai_embeddings()

    if os.getenv("OPENAI_API_KEY"):
        return _init_openai_embeddings()

    return _init_local_embeddings()


def _init_openai_embeddings():
    from langchain_openai import OpenAIEmbeddings
    kwargs = {
        "model": os.getenv("EMBEDDING_MODEL", os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")),
        "api_key": _embed_api_key,
        **embedding_config.openai_embedding_kwargs(),
    }
    if _embed_base_url:
        kwargs["base_url"] = _embed_base_url
    logger.info("Using OpenAI embeddings: model=%s, query mode=%s", kwargs["model"], embedding_config.QUERY_MODE)
    return OpenAIEmbeddings(**kwargs)


def _init_local_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
    logger.info("Using local HuggingFace embeddings: model=%s", model_name)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


embedding_model = _init_embedding_model()


def _embed_query_with_prefix(text: str) -> list:
    """Embed a search query: in text mode, with Qwen's query instruction."""
    if embedding_config.text_mode():
        return embedding_model.embed_query(embedding_config.QUERY_INSTRUCTION + text)
    return embedding_model.embed_query(text)

# ---------------------------------------------------------------------------
# Structured output model (entity extraction)
# ---------------------------------------------------------------------------

structured_entities_model = chat_model.bind(max_tokens=2500).with_structured_output(
    DocumentEntities, method="json_mode"
)


_CONTEXT_LIMIT_RE = re.compile(
    r"maximum context length is (\d+) tokens.*?prompt contains at least (\d+) input tokens",
    re.IGNORECASE | re.DOTALL,
)
_MIN_ANSWER_TOKENS = 400
# The server reports the prompt as "at least N" tokens, a lower bound. Prod,
# 19 Oct (held-out h9): the first error counted 15,018 prompt tokens, the retry
# was sized on "at least 15,001" with a 16-token margin, asked for one token
# more than fit, and failed again.
_RETRY_MARGIN_TOKENS = 300
# The same overflow in its other wordings (prod logs, 20-23 Oct): checked on characters before
# tokenizing ("your prompt contains 65396 characters (more than 53760 characters ...)"), and an
# answer length over the whole context ("max_completion_tokens=19580 ..."). Neither was retried.
_CONTEXT_CHARS_RE = re.compile(r"maximum context length is (\d+) tokens.*?prompt contains (\d+) characters",
                               re.IGNORECASE | re.DOTALL)
_CONTEXT_SIZE_RE = re.compile(r"max_model_len\D{0,3}(\d+)|maximum context length is (\d+)", re.IGNORECASE)
# Our own prompt estimate, used when the server gives only a lower bound: Italian legal text
# runs about 3 characters per token, 2.5 errs towards a shorter answer that fits.
_RETRY_CHARS_PER_TOKEN = 2.5


def _overflow_sizes(error_text: str, messages) -> Optional[tuple]:
    """(context limit, prompt tokens) from a context-overflow error, or None if it isn't one.

    The prompt size is the larger of what the server reports and our own estimate from the
    prompt's characters: "at least N input tokens" is only a lower bound -- the server stops
    counting at the room left after the requested answer. Prod, 23 Oct (applicability check):
    a 19,140-token request was told "at least 861", the retry asked for 18,839, was told "at
    least 1,162", and failed again; the prompt was some 20,000 tokens."""
    estimate = int(sum(len(getattr(m, "content", "") or "") for m in messages or []) / _RETRY_CHARS_PER_TOKEN)
    m = _CONTEXT_LIMIT_RE.search(error_text)
    if m:
        return int(m.group(1)), max(int(m.group(2)), estimate)
    m = _CONTEXT_CHARS_RE.search(error_text)
    if m:
        return int(m.group(1)), max(int(int(m.group(2)) / _RETRY_CHARS_PER_TOKEN), estimate)
    if "max_completion_tokens" in error_text:
        m = _CONTEXT_SIZE_RE.search(error_text)
        if m:
            return int(m.group(1) or m.group(2)), estimate
    return None


_PLUMBING = {"_caller", "_reply_text", "_call_chat", "_chat", "_chat_json", "_cut_json", "call_chat", "once"}
# The last reply on this thread as it arrived, for diagnose_long's dumps: _call_chat returns it cleaned.
last_reply = threading.local()


def _caller() -> str:
    """The function that asked for this reply, past the plumbing, for the logs."""
    return _caller_from(sys._getframe(1))


def _caller_from(frame) -> str:
    """79.19.40.48.1: _caller's walk from a given frame (the «llm_call» line's name, for the stage meter's session)."""
    while frame is not None and frame.f_code.co_name in _PLUMBING:
        frame = frame.f_back
    return frame.f_code.co_name if frame is not None else "?"


def _reply_text(response, max_tokens: Optional[int] = None) -> str:
    """The reply without its reasoning. A reply that held some is logged, and so is one that came back empty. max_tokens:
    what the call really had, which an overflow may have lowered below what its caller asked."""
    raw = response.content or ""
    finish = (getattr(response, "response_metadata", None) or {}).get("finish_reason")
    last_reply.raw, last_reply.finish_reason, last_reply.max_tokens = raw, finish, max_tokens
    try:                    # v79.19.36: the reply's tokens as the server counted them (the line step logs them)
        last_reply.tokens_in, last_reply.tokens_out = _usage(response)
    except Exception:       # noqa: BLE001
        last_reply.tokens_in = last_reply.tokens_out = None
    call = _caller()
    vlog("llm_call", {"call": call, "finish_reason": finish, "chars": len(raw), "max_tokens": max_tokens})
    if finish == "length":
        logger.warning("model reply cut at its token limit: %s (%d characters, max_tokens %s)", call, len(raw), max_tokens)
    text = strip_think(raw)
    if text != raw.strip():
        logger.info("model reply: reasoning removed (%d characters of %d)", len(raw) - len(text), len(raw))
        vlog("llm_reply_think_stripped", {"removed": len(raw) - len(text), "kept": len(text)})
    if not text:
        logger.warning("model reply empty after removing its reasoning (finish_reason=%s, %d characters raw)",
                       finish, len(raw))
    return text


def _stage_count() -> None:
    """v60: a chat call counted on the request's stage meter (stage_meter), if one is active; never fails the call."""
    try:
        from .stage_meter import count
        count("llm")
    except Exception:
        pass


def _usage(response) -> tuple:
    """(input tokens, output tokens) the server reported for a reply, (None, None) when it reported none."""
    usage = getattr(response, "usage_metadata", None) or {}
    if usage.get("input_tokens") is not None:
        return usage.get("input_tokens"), usage.get("output_tokens")
    token_usage = ((getattr(response, "response_metadata", None) or {}).get("token_usage") or {})
    return token_usage.get("prompt_tokens"), token_usage.get("completion_tokens")


def _stage_call(name: str, started: float, response) -> None:
    """v60h (11): the call's seconds and tokens on the request's stage meter (stage_meter.call); never fails the call."""
    try:
        from .stage_meter import call
        tokens_in, tokens_out = _usage(response) if response is not None else (None, None)
        # 79.19.40.48.1: the session keeps the name the call's «llm_call» line gives it (the asking function past the
        # plumbing, walked from the caller of this function as _reply_text walks from its own)
        call(name, time.time() - started, tokens_in, tokens_out, started, llm_name=_caller_from(sys._getframe(1)))
    except Exception:
        pass


def _call_chat(
    messages: List[Union[SystemMessage, HumanMessage]],
    max_tokens: Optional[int] = None,
    stop: Optional[List[str]] = None,
    temperature: Optional[float] = None,
    thinking: Optional[bool] = None,
    seed: Optional[int] = None,
    reasoning: Optional[bool] = None,
) -> str:
    """Call the chat model and trim whitespace from the response.

    thinking (v70, 3): True asks this call to reason -- under LLM_THINKING=per_call only (thinking_bind), with
    THINKING_EXTRA_TOKENS more max_tokens; ignored under any other setting.

    reasoning (79.19.40.65, NOTE_FACTS_CONFIRM): True asks this call to reason whatever LLM_THINKING says -- the body
    thinking_body() gives, max_tokens as asked (no THINKING_EXTRA_TOKENS); None: nothing changes.

    seed (v79.19.24): the request's «seed» (deterministic_calls.sampling: the decision calls under
    DETERMINISTIC_CALLS); None sends none.

    A long prompt plus a fixed answer budget can exceed the serving context: a
    25k-character template asked for 4000 output tokens against a 10000-token
    limit failed by a single token, and the user got a 500. Rather than fail,
    ask for a shorter answer that fits.

    temperature: chat_model is already constructed with temperature=0 (see
    _chat_kwargs above), so every call is already deterministic by default
    without passing this. Pass it explicitly only where a caller wants that
    guaranteed regardless of chat_model's own construction ever changing —
    not to lower it further, since 0 is already the floor.
    """
    _stage_count()
    # 79.19.40.17 (part B2): every call that leaves its sampling to chat_model (temperature none or 0, no seed) goes as
    # the graders do under DETERMINISTIC_CALLS -- temperature 0 and the fixed seed; a call that asks a temperature above
    # 0 (the n-sample theses, GRADER_VOTE off) keeps its own
    if seed is None and (temperature is None or temperature == 0):
        from . import deterministic_calls
        if deterministic_calls.enabled():
            temperature, seed = 0, deterministic_calls.SEED
    from . import judging_fixed         # 79.19.40.60 (part 2, JUDGING_FIXED): a judging call at 0 and the seed, whatever
    if judging_fixed.enabled():         # it asks; the writer's as it is -- and observed
        kind = judging_fixed.call_type(sys._getframe(1))
        if not judging_fixed.is_writer(kind):
            from .deterministic_calls import SEED as _seed
            temperature, seed = 0, _seed
    bind_kwargs = {}
    if max_tokens is not None:
        bind_kwargs["max_tokens"] = max_tokens
    if stop is not None:
        bind_kwargs["stop"] = stop
    if temperature is not None:
        bind_kwargs["temperature"] = temperature
    if seed is not None:
        bind_kwargs["seed"] = seed
    bind_kwargs.update(thinking_bind(thinking, max_tokens))
    if reasoning:
        bind_kwargs["extra_body"] = thinking_body()
    if judging_fixed.enabled():
        judging_fixed.observe(bind_kwargs, kind)
    model = chat_model.bind(**bind_kwargs) if bind_kwargs else chat_model
    name, started = _caller(), time.time()
    try:
        response = model.invoke(messages)
    except Exception as exc:
        sizes = _overflow_sizes(str(exc), messages)
        if not sizes:
            raise
        limit, prompt_tokens = sizes
        room = limit - prompt_tokens - _RETRY_MARGIN_TOKENS
        if bind_kwargs.get("max_tokens") is not None:
            room = min(room, bind_kwargs["max_tokens"])     # never ask for a longer answer than the caller did
        if room < _MIN_ANSWER_TOKENS:
            logger.error(
                "prompt of %d tokens leaves only %d of the %d-token context for the "
                "answer: too little to retry", prompt_tokens, room, limit,
            )
            raise
        logger.warning(
            "prompt of %d tokens against a %d-token context: retrying with "
            "max_tokens=%d instead of %s", prompt_tokens, limit, room, max_tokens,
        )
        bind_kwargs["max_tokens"] = room
        response = chat_model.bind(**bind_kwargs).invoke(messages)
    _stage_call(name, started, response)
    return _reply_text(response, bind_kwargs.get("max_tokens"))


def call_chat_n(messages: List[Union[SystemMessage, HumanMessage]], n: int, max_tokens: Optional[int] = None,
                temperature: float = 0.7, thinking: Optional[bool] = None) -> List[str]:
    """v72: n replies to the same messages in one request (the OpenAI «n»; temperature above 0, or the n replies are
    one), each cleaned like _call_chat's; a server that returns fewer is asked again one at a time for the rest.
    thinking as _call_chat's (thinking_bind)."""
    _stage_count()
    extra = thinking_bind(thinking, max_tokens)
    kwargs = {**_chat_kwargs, "n": n, "temperature": temperature,
              **({"max_tokens": extra.get("max_tokens", max_tokens)} if max_tokens is not None else {})}
    if extra.get("extra_body"):
        kwargs["extra_body"] = extra["extra_body"]
    name, started = _caller(), time.time()
    texts: List[str] = []
    try:
        result = ChatOpenAI(**kwargs).generate([list(messages)])
        texts = [_reply_text(g.message, kwargs.get("max_tokens")) for g in result.generations[0]]
    except Exception as exc:          # noqa: BLE001 -- one at a time below
        logger.warning("call_chat_n: %d replies in one request failed (%s): one at a time", n, exc)
    _stage_call(name, started, None)
    while len(texts) < n:
        texts.append(_call_chat(messages, max_tokens=max_tokens, temperature=temperature, thinking=thinking))
    return texts[:n]


def _call_chat_with_tools(
    messages: List[Union[SystemMessage, HumanMessage]],
    tools: List[dict],
    tool_choice=None,
    max_tokens: Optional[int] = None,
) -> AIMessage:
    """Call the chat model with tools and return the full AI message."""
    _stage_count()
    try:
        model = chat_model.bind_tools(
            tools,
            tool_choice=tool_choice,
            parallel_tool_calls=False,
        )
    except TypeError:
        # Compatibility with older langchain-openai versions that do not expose
        # the parallel_tool_calls keyword on bind_tools.
        model = chat_model.bind_tools(tools, tool_choice=tool_choice)
    if max_tokens is not None:
        model = model.bind(max_tokens=max_tokens)
    name, started = _caller(), time.time()
    response = model.invoke(messages)
    _stage_call(name, started, response)
    if isinstance(response.content, str):
        response.content = strip_think(response.content)
    return response
