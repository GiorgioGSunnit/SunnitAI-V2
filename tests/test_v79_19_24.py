"""v79.19.24 (deterministic calls): the five decision calls -- the grader, the grade-3 re-ask, the fit, the analysis step,
the opinion writer -- sent at temperature 0 with deterministic_calls.SEED under DETERMINISTIC_CALLS (default true),
their thinking as before; with the flag off, the bodies of 79.19.23. The request body is read where langchain builds it
(ChatOpenAI._get_request_payload), before anything is sent. Synthetic fixtures only; no model, no graph.
"""

import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

from src.rag import analysis_step, applicability, deterministic_calls  # noqa: E402
from src.rag import defensive_generation as dg  # noqa: E402
from src.rag import opinion_writer  # noqa: E402

MSGS = [SystemMessage(content="Sistema."), HumanMessage(content="Un caso inventato.")]
ANALYSIS_CALL = analysis_step._default_call         # the real call, taken before conftest's autouse refusal replaces it
SAMPLING = ("temperature", "seed")


class Captured(Exception):
    pass


@pytest.fixture
def bodies(monkeypatch):
    """The request bodies the calls build, in order; each call stopped before the network."""
    seen = []
    build = ChatOpenAI._get_request_payload

    def grab(self, input_, *, stop=None, **kwargs):
        seen.append(build(self, input_, stop=stop, **kwargs))
        raise Captured()
    monkeypatch.setattr(ChatOpenAI, "_get_request_payload", grab)
    return seen


def _send(name, seen):
    seen.clear()
    calls = {
        "grader": lambda: dg._graded_batch("Mario Rossi ha venduto un'auto usata.", {"art. 1490 c.c.": "Testo."}),
        "grade3": lambda: dg._cited_threes("Mario Rossi ha venduto un'auto usata. Il motore era guasto.", "",
                                           {"k": {"article": "art. 1490 c.c.", "grade": 3}},
                                           {"art. 1490 c.c.": "Testo."}),
        "fit": lambda: applicability._default_call(MSGS, applicability.request_kwargs()),
        "analysis": lambda: ANALYSIS_CALL(MSGS, analysis_step.request_kwargs()),
        "writer": lambda: opinion_writer._default_call(MSGS, opinion_writer.MAX_TOKENS),
    }
    try:
        calls[name]()
    except Captured:
        pass
    assert len(seen) == 1, name
    return dict(seen[0])


FIVE = ("grader", "grade3", "fit", "analysis", "writer")


@pytest.mark.parametrize("name", FIVE)
def test_each_call_at_temperature_0_with_the_seed_and_its_thinking_unchanged(name, bodies, monkeypatch):
    monkeypatch.setenv("LLM_THINKING", "per_call")              # the server's setting: the writer thinks, the others not
    monkeypatch.setenv(deterministic_calls.FLAG, "false")
    before = _send(name, bodies)
    monkeypatch.delenv(deterministic_calls.FLAG)                 # the default: on
    after = _send(name, bodies)
    assert after["temperature"] == 0 and after["seed"] == deterministic_calls.SEED
    assert "seed" not in before and float(before["temperature"]) == 0.0      # 79.19.23: already 0, no seed
    assert "top_p" not in after and "top_p" not in before
    assert {k: v for k, v in after.items() if k not in SAMPLING} == \
        {k: v for k, v in before.items() if k not in SAMPLING}              # thinking, max tokens, messages: as before
    thinking = ((after.get("extra_body") or {}).get("chat_template_kwargs") or {}).get("enable_thinking")
    if name == "writer":
        assert thinking is True
    elif name in ("fit", "analysis"):
        assert thinking is False


def test_the_flag_reads_true_by_default_and_false_turns_it_off(monkeypatch):
    assert deterministic_calls.enabled()
    assert deterministic_calls.sampling() == {"temperature": 0, "seed": deterministic_calls.SEED}
    assert deterministic_calls.sampling(0.7) == {"temperature": 0, "seed": deterministic_calls.SEED}
    monkeypatch.setenv(deterministic_calls.FLAG, "false")
    assert deterministic_calls.sampling() == {} and deterministic_calls.sampling(0.7) == {"temperature": 0.7}


def test_a_voted_grader_call_at_a_temperature_goes_at_0_under_the_flag(bodies, monkeypatch):
    """GRADER_VOTE's votes are the grader's calls: GRADER_VOTE_TEMPERATURE is not read under DETERMINISTIC_CALLS."""
    for setting, want in (("false", 0.7), ("true", 0)):
        monkeypatch.setenv(deterministic_calls.FLAG, setting)
        bodies.clear()
        try:
            dg._graded_batch("Un caso inventato.", {"art. 1 c.c.": "Testo."}, temperature=0.7)
        except Captured:
            pass
        assert bodies[-1]["temperature"] == want and ("seed" in bodies[-1]) is (setting == "true")


def test_other_calls_send_the_seed_too(bodies, monkeypatch):
    """79.19.40.17 (part B2): every call at temperature 0 (here a plain _call_chat) sends the seed; none off."""
    try:
        dg._chat(MSGS, max_tokens=50, temperature=0)
    except Captured:
        pass
    assert bodies[-1]["seed"] == deterministic_calls.SEED and bodies[-1]["temperature"] == 0
    monkeypatch.setenv(deterministic_calls.FLAG, "false")
    try:
        dg._chat(MSGS, max_tokens=50, temperature=0)
    except Captured:
        pass
    assert "seed" not in bodies[-1]
