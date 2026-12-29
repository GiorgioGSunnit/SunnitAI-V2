"""79.19.40.79 (WRITER_MODEL_SEPARATE, default off): the opinion writer's main call and its re-ask on a second,
OpenAI-compatible endpoint (WRITER_LLM_BASE_URL / WRITER_LLM_MODEL / WRITER_LLM_API_KEY); every other call on the default
model. The body (model, messages, temperature 0, max_tokens; WRITER_LLM_EXTRA_BODY merged; WRITER_LLM_THINKING), the
allowed hosts, one retry then the default model, the writer_model / writer_fallback events, the model in the saved
prompt. Synthetic fixtures only (invented names and facts); no model, no network.
"""

import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import pytest  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

import test_v79_19_33 as R33  # noqa: E402
from src.rag import answer_messages, defensive_generation as dg, legal_check, must_use  # noqa: E402
from src.rag import opinion_writer as O, run_record, verbose_logger, writer_model as W  # noqa: E402
from src.rag.ai_chat import last_reply  # noqa: E402

REAL_POST = W.post                  # conftest refuses W.post in every test: the real one, read at import
KEY = "sk-test-segreta-9100"
MSGS = [SystemMessage(content="Sei il redattore."), HumanMessage(content="Il caso di Lia Verdi.")]
VERIFIED = {"analysis": {"linea_principale": {"articolo": "1062 c.c.", "stato": "verificata"}}}


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(W.FLAG, "true")
    monkeypatch.setenv("LLM_BASE_URL", "http://10.0.0.5:8000/v1")
    monkeypatch.setenv(W.BASE_URL, "http://10.0.0.5:8020/v1/")
    monkeypatch.setenv(W.MODEL, "secondo-modello-31b")
    monkeypatch.setenv(W.API_KEY, KEY)
    for name in (W.EXTRA_BODY, W.THINKING, W.ALLOWED_HOSTS, W.TIMEOUT, "WRITER_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(W, "_SAID", set())


def completion(content="Il parere (art. 1062 c.c.).", finish="stop", tokens=(1200, 340), **message):
    return {"choices": [{"message": {"role": "assistant", "content": content, **message}, "finish_reason": finish}],
            "usage": {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}}


class Poster:
    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def __call__(self, url, payload, key, timeout):
        self.sent.append({"url": url, "payload": payload, "key": key, "timeout": timeout})
        got = self.replies.pop(0)
        if isinstance(got, Exception):
            raise got
        return got


@pytest.fixture
def default_model(monkeypatch):
    calls = []

    def fake(messages, max_tokens=None, **kw):
        calls.append({"max_tokens": max_tokens, **kw})
        last_reply.finish_reason, last_reply.tokens_in, last_reply.tokens_out = "stop", 900, 200
        return "Dal modello di base."
    monkeypatch.setattr(dg, "_call_chat", fake)
    return calls


# --- off: nothing ---------------------------------------------------------------------------------------------------------

def test_off_nothing_is_routed_and_no_record(monkeypatch, default_model, logged):
    monkeypatch.setenv(W.BASE_URL, "http://10.0.0.5:8020/v1")
    monkeypatch.setenv(W.MODEL, "secondo")
    monkeypatch.setenv(W.API_KEY, KEY)
    state = {}
    assert W.begin(state) is None and state == {}
    assert W.route(W.MAIN) is None and not W.routed() and W.prompt_model() == {}
    monkeypatch.setattr(W, "post", lambda *a, **k: pytest.fail("the second endpoint reached with the switch off"))
    assert O._default_call(MSGS, 3000) == "Dal modello di base." and len(default_model) == 1
    assert not [e for e, _ in logged if e in (W.EVENT, W.FALLBACK_EVENT)]


def test_off_the_writer_s_answer_has_no_writer_model_and_the_saved_prompt_no_model(monkeypatch, default_model):
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1062 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": [], "grade2_why": {}, "grade2_withheld": []})
    state = R33._state()
    out = O.write(state, VERIFIED, R33.ROWS, "Il caso di Lia Verdi.", "")
    assert "writer_model" not in out and "writer_model" not in state and default_model
    assert "writer_model" not in run_record.build(state, "x")


# --- the settings and the guard -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("missing", [W.BASE_URL, W.MODEL, W.API_KEY])
def test_a_missing_value_leaves_the_writer_on_the_default_model_said_once(monkeypatch, on, missing, default_model,
                                                                         capsys):
    monkeypatch.delenv(missing)
    st = W.status()
    assert not st["usable"] and missing in st["why"] and KEY not in st["why"]
    state = {}
    W.begin(state)
    W.begin({})
    assert W.route(W.MAIN) is None and not W.routed()
    assert state["writer_model"]["used"] is False and missing in state["writer_model"]["why"]
    assert capsys.readouterr().out.count("writer endpoint incomplete") == 1
    assert O._default_call(MSGS, 3000) == "Dal modello di base."


def test_allowed_hosts_default_to_the_host_of_llm_base_url(monkeypatch, on):
    assert W.allowed_hosts() == ["10.0.0.5"] and W.status()["usable"]
    monkeypatch.setenv(W.BASE_URL, "https://api.esterno.example/v1")
    st = W.status()
    assert not st["usable"] and st["why"].startswith("writer endpoint not allowed") and "api.esterno.example" in st["why"]
    monkeypatch.setenv(W.ALLOWED_HOSTS, " 10.0.0.5 , API.Esterno.Example ")
    assert W.allowed_hosts() == ["10.0.0.5", "api.esterno.example"] and W.status()["usable"]
    monkeypatch.delenv(W.ALLOWED_HOSTS)
    monkeypatch.delenv("LLM_BASE_URL")
    assert W.allowed_hosts() == [] and not W.status()["usable"]


def test_a_host_not_allowed_is_said_at_start_up_once_and_in_each_answer_s_record(monkeypatch, on, logged, capsys,
                                                                                default_model):
    monkeypatch.setenv(W.BASE_URL, "https://api.esterno.example/v1")
    assert W.announce().startswith("writer endpoint not allowed")
    first, second = {}, {}
    W.begin(first)
    W.begin(second)
    assert capsys.readouterr().out.count("writer endpoint not allowed") == 1
    said = [d for e, d in logged if e == W.EVENT]
    assert len(said) == 2 and all(d["used"] is False and "not allowed" in d["why"] for d in said)
    assert first["writer_model"]["why"].startswith("writer endpoint not allowed")
    assert "writer endpoint not allowed" in run_record.build(first, "x")["writer_model"]["why"]
    monkeypatch.setattr(W, "post", lambda *a, **k: pytest.fail("a host not allowed reached"))
    W.route(W.MAIN)
    assert O._default_call(MSGS, 3000) == "Dal modello di base."


# --- the body ---------------------------------------------------------------------------------------------------------------

def test_the_body_is_model_messages_temperature_0_and_max_tokens_only(monkeypatch, on, logged):
    monkeypatch.setenv("DETERMINISTIC_CALLS", "true")
    monkeypatch.setenv("LLM_THINKING", "per_call")
    poster = Poster(completion())
    W.begin({})
    W.route(W.MAIN)
    assert W.call(MSGS, 3000, fallback=lambda m, t: pytest.fail("fell back"), poster=poster) == \
        "Il parere (art. 1062 c.c.)."
    sent = poster.sent[0]
    assert sent["url"] == "http://10.0.0.5:8020/v1/chat/completions" and sent["key"] == KEY
    assert sent["payload"] == {"model": "secondo-modello-31b", "temperature": 0, "max_tokens": 3000,
                               "messages": [{"role": "system", "content": "Sei il redattore."},
                                            {"role": "user", "content": "Il caso di Lia Verdi."}]}


def test_max_tokens_is_writer_max_tokens_and_thinking_adds_its_budget(monkeypatch, on):
    monkeypatch.setenv("WRITER_MAX_TOKENS", "4000")
    assert W.sent_tokens(4000) == 4000 and W.sent_tokens(6000) == 4000      # no thinking allowance when off
    monkeypatch.setenv(W.THINKING, "true")
    monkeypatch.setenv("WRITER_THINKING_TOKENS", "1500")
    assert W.sent_tokens(4000) == 5500


def test_the_extra_body_is_merged_and_a_bad_one_ignored(monkeypatch, on, capsys):
    monkeypatch.setenv(W.EXTRA_BODY, json.dumps({"top_p": 0.9, "chat_template_kwargs": {"enable_thinking": False},
                                                 "model": "non-questo"}))
    b = W.body(MSGS, 3000)
    assert b["top_p"] == 0.9 and b["chat_template_kwargs"] == {"enable_thinking": False}
    assert b["model"] == "secondo-modello-31b"
    monkeypatch.setenv(W.EXTRA_BODY, "[1, 2]")
    assert set(W.body(MSGS, 3000)) == {"model", "messages", "temperature", "max_tokens"}
    assert "WRITER_LLM_EXTRA_BODY is not a JSON object" in capsys.readouterr().out


def test_the_reasoning_is_dropped_and_the_reply_s_finish_and_tokens_are_the_writer_s(monkeypatch, on, logged):
    poster = Poster(completion("<think>Ragiono sul caso.</think>\nIl parere finale.", finish="length",
                               reasoning_content="Un lungo ragionamento."))
    W.begin({})
    W.route(W.MAIN)
    O.reply_reset()
    assert W.call(MSGS, 3000, fallback=lambda m, t: "", poster=poster) == "Il parere finale."
    assert O.reply_seen() == {"finish_reason": "length", "max_tokens": 3000, "tokens_in": 1200, "tokens_out": 340}


# --- the calls routed -------------------------------------------------------------------------------------------------------

def test_the_main_call_and_the_re_ask_go_to_the_second_model_and_are_logged(monkeypatch, on, logged, default_model):
    poster = Poster(completion("Prima stesura."), completion("Seconda stesura."))
    monkeypatch.setattr(W, "post", poster)
    state = {}
    W.begin(state)
    W.route(W.MAIN)
    assert O._default_call(MSGS, 3000) == "Prima stesura."
    W.route(W.REASK, "plan")
    assert O._default_call(MSGS, 3000) == "Seconda stesura."
    W.unroute()
    assert O._default_call(MSGS, 3000) == "Dal modello di base." and len(default_model) == 1
    events = [d for e, d in logged if e == W.EVENT]
    assert [(d["call"], d["step"]) for d in events] == [("main", "main"), ("re-ask", "plan")]
    for d in events:
        assert d["model"] == "secondo-modello-31b" and d["host"] == "10.0.0.5" and d["fallback"] is False
        assert d["tokens_in"] == 1200 and d["tokens_out"] == 340 and d["finish_reason"] == "stop"
        assert isinstance(d["seconds"], float) and d["attempts"] == 1
    assert state["writer_model"]["calls"] == events
    assert KEY not in json.dumps(logged, default=str) and "Authorization" not in json.dumps(logged, default=str)


def test_other_calls_stay_on_the_default_model_while_the_writer_is_routed(monkeypatch, on, default_model):
    from src.rag import ai_chat
    monkeypatch.setattr(ai_chat, "_call_chat", dg._call_chat)       # legal_check calls ai_chat's own
    monkeypatch.setattr(W, "post", lambda *a, **k: pytest.fail("a call other than the writer's reached the endpoint"))
    W.begin({})
    W.route(W.MAIN)
    assert legal_check._default_call(MSGS, 500) == "Dal modello di base."
    W.unroute()
    # the rewrites that reuse the writer's own call (must_use, secondary_argued) run after the writer's window
    assert must_use._default_call(MSGS, 500) == "Dal modello di base." and len(default_model) == 2


def test_the_rewrites_after_the_writer_run_after_its_window():
    import inspect
    src = inspect.getsource(O.write)
    closed = src.index("writer_model.unroute()")
    assert closed < src.index("must_use.apply(") and closed < src.index("secondary_argued.apply(")


def test_the_writer_end_to_end_main_on_the_second_model_and_the_answer_s_record(monkeypatch, on, logged, tmp_path,
                                                                                 default_model):
    monkeypatch.setenv("RUN_RECORD", "true")
    from src import state_paths
    monkeypatch.setattr(state_paths, "logs_dir", lambda: str(tmp_path))
    poster = Poster(completion("La servitù è sorta per destinazione (art. 1062 c.c.)."))
    monkeypatch.setattr(W, "post", poster)
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1062 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": [], "grade2_why": {}, "grade2_withheld": []})
    state = R33._state()
    out = O.write(state, VERIFIED, R33.ROWS, "Il caso di Lia Verdi.", "")
    assert len(poster.sent) == 1 and not default_model
    assert out["writer_model"]["used"] and [c["call"] for c in out["writer_model"]["calls"]] == ["main"]
    assert run_record.build(state, "x")["writer_model"]["calls"][0]["model"] == "secondo-modello-31b"
    from src.rag.article_trace import session_id
    saved = json.load(open(answer_messages.path_of(session_id(state)), encoding="utf-8"))
    entry = saved["answers"][-1]["writer"][0]
    assert entry["model"] == "secondo-modello-31b" and entry["call"] == "main" and entry["messages"]
    assert not W.routed()               # nothing routed after the writer


# --- failure ----------------------------------------------------------------------------------------------------------------

def test_one_failure_is_retried_on_the_second_model(monkeypatch, on, logged, default_model):
    poster = Poster(W.EndpointError("timeout after 240s (ReadTimeout)"), completion("Alla seconda."))
    W.begin({})
    W.route(W.MAIN)
    assert W.call(MSGS, 3000, fallback=O._default_call, poster=poster) == "Alla seconda."
    assert not default_model and [d["attempts"] for e, d in logged if e == W.EVENT] == [2]
    assert not [e for e, _ in logged if e == W.FALLBACK_EVENT]


def test_two_failures_fall_back_to_the_default_model_for_the_rest_of_the_answer(monkeypatch, on, logged,
                                                                               default_model):
    poster = Poster(W.EndpointError("HTTP 503: occupato"), W.EndpointError("HTTP 503: occupato"))
    monkeypatch.setattr(W, "post", poster)
    state = {}
    W.begin(state)
    W.route(W.MAIN)
    assert O._default_call(MSGS, 3000) == "Dal modello di base." and len(default_model) == 1
    fb = [d for e, d in logged if e == W.FALLBACK_EVENT]
    assert len(fb) == 1 and fb[0]["reason"] == "HTTP 503: occupato" and fb[0]["call"] == "main"
    ev = [d for e, d in logged if e == W.EVENT]
    assert ev[-1]["fallback"] is True and ev[-1]["model"] == W.default_model()
    assert state["writer_model"]["fell_back"] is True
    assert W.route(W.REASK, "plan") is None and not W.routed()      # the re-ask on the default model too
    assert O._default_call(MSGS, 3000) == "Dal modello di base." and len(poster.sent) == 2
    assert W.prompt_model() == {"model": W.default_model()}


def test_http_errors_and_timeouts_are_endpoint_errors_without_the_key(monkeypatch):
    def refused(*a, **k):
        return httpx.Response(401, text=f"chiave {KEY} rifiutata", request=httpx.Request("POST", "http://x"))
    monkeypatch.setattr(httpx, "post", refused)
    with pytest.raises(W.EndpointError) as got:
        REAL_POST("http://x/v1/chat/completions", {}, KEY, 5)
    assert "HTTP 401" in str(got.value) and KEY not in str(got.value)

    def slow(*a, **k):
        raise httpx.ReadTimeout("lento")
    monkeypatch.setattr(httpx, "post", slow)
    with pytest.raises(W.EndpointError, match="timeout"):
        REAL_POST("http://x/v1/chat/completions", {}, KEY, 5)
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(200, json={"oggetto": 1},
                                                                       request=httpx.Request("POST", "http://x")))
    with pytest.raises(W.EndpointError, match="not a chat completion"):
        REAL_POST("http://x/v1/chat/completions", {}, KEY, 5)
    seen = {}

    def ok(url, json=None, headers=None, timeout=None):
        seen.update(url=url, json=json, headers=headers, timeout=timeout)
        return httpx.Response(200, json=completion(), request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", ok)
    assert REAL_POST("http://x/v1/chat/completions", {"model": "m"}, KEY, 7)["choices"]
    assert seen["headers"] == {"Authorization": f"Bearer {KEY}"} and seen["timeout"] == 7 and seen["json"] == {"model": "m"}


# --- the wiring and the copy -------------------------------------------------------------------------------------------------

def test_the_saved_prompt_keeps_its_form_and_adds_the_model_only_when_given(monkeypatch, tmp_path):
    monkeypatch.setenv("RUN_RECORD", "true")
    from src import state_paths
    monkeypatch.setattr(state_paths, "logs_dir", lambda: str(tmp_path))
    state = {"history": []}
    plain = answer_messages.add(state, "writer", MSGS, "main")
    named = answer_messages.add(state, "writer", MSGS, "main", model="secondo")
    assert set(plain) == {"call", "sha256", "chars"} and named == {**plain, "model": "secondo"}


def test_the_writer_routes_the_main_call_the_line_match_and_the_plan_re_ask_only():
    import inspect
    src = inspect.getsource(O.write)
    assert src.count("writer_model.route(") == 3 and "writer_model.unroute()" in src
    assert 'writer_model.route(writer_model.REASK, "plan")' in src and "writer_model.begin(state)" in src
    assert "writer_model.routed()" in inspect.getsource(O._default_call)
    assert "writer_model" not in inspect.getsource(O.other_side_section)
    assert "writer_model" not in inspect.getsource(O.claims_path)


def test_the_reasons_have_their_copy_rows():
    rows = (ROOT / "scripts" / "copy_export.py").read_text(encoding="utf-8")
    for name in ("WHY_MISSING", "WHY_NOT_ALLOWED", "WHY_EXTRA_BODY", "WHY_FALLBACK"):
        assert f'("writer_model", "{name}"' in rows
