"""Every test starts with every feature flag unset (v48): the suite passes whatever flags the environment sets -- a
server's .env.v45 with them all on included -- and a test that needs a flag sets it (monkeypatch.setenv). The flags are
the names src/rag reads with feature_flags.enabled() or keeps in a *_FLAG constant."""
import os
import pathlib
import re
import tempfile

import pytest

_SRC = pathlib.Path(__file__).resolve().parent.parent / "src" / "rag"
_READ = re.compile(r"""(?:enabled|_enabled)\(\s*["']([A-Z][A-Z0-9_]+)["']|^[A-Z_]*FLAG[A-Z_]*\s*=\s*["']([A-Z][A-Z0-9_]+)["']""",
                   re.MULTILINE)


def _flags() -> set:
    names = set()
    for path in _SRC.rglob("*.py"):
        for m in _READ.finditer(path.read_text(encoding="utf-8", errors="replace")):
            names.add(m.group(1) or m.group(2))
    return names


FLAGS = frozenset(_flags())

# v77: no test writes the server's runtime state or held-out set (/opt/chatbot/state, /opt/chatbot/heldout) -- set before
# any module computes its paths at import
os.environ.setdefault("STATE_DIR", tempfile.mkdtemp(prefix="sunnit_state_"))
os.environ.setdefault("HELDOUT_DIR", tempfile.mkdtemp(prefix="sunnit_heldout_"))


@pytest.fixture(autouse=True)
def _flags_unset(monkeypatch):
    for name in FLAGS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_plan_protected():
    """79.19.40.48: no test reads another's protected plan -- citation_ledger keeps it in a thread-local
    (citation_ledger.protect) that the plan_then_write tests set and never clear; on one xdist worker it made
    test_v46_ledger_cover's final_checks keep a copied sentence it must drop. Only a module already imported is reset."""
    import sys
    ledger = sys.modules.get("src.rag.citation_ledger")
    if ledger is not None:
        ledger.protect([])
    yield


@pytest.fixture(autouse=True)
def _reading_store_off(monkeypatch):
    """79.19.40.18: READING_STORE (default on) off in every test -- one test's stored reading never answers another's
    call; a test of the store turns it on, with its own STATE_DIR."""
    monkeypatch.setenv("READING_STORE", "false")


@pytest.fixture(autouse=True)
def _intake_without_model(monkeypatch):
    """v61: no test reaches a model through the intake (src/rag/intake.ask_model): the rules and the defaults decide,
    as with the model unavailable. A test of the model's part stubs ask_model itself."""
    from src.rag import intake
    monkeypatch.setattr(intake, "ask_model", lambda *a, **k: {})


@pytest.fixture(autouse=True)
def _case_frame_without_model(monkeypatch):
    """v79.14.0: no test reaches a model through the case frame (src/rag/case_frame._default_call): with CASE_FRAME on
    and no fake, the call fails and every field falls back to the rules. A test of the frame fakes the call itself."""
    from src.rag import case_frame

    def refuse(messages, kwargs):
        raise RuntimeError("no model in the tests")
    monkeypatch.setattr(case_frame, "_default_call", refuse)


@pytest.fixture(autouse=True)
def _analysis_step_without_model(monkeypatch):
    """v79.15.0: no test reaches a model through the analysis step (src/rag/analysis_step._default_call): with
    ANALYSIS_STEP on and no fake, the call fails and nothing from the step is used. A test of the step fakes the call."""
    from src.rag import analysis_step

    def refuse(messages, kwargs):
        raise RuntimeError("no model in the tests")
    monkeypatch.setattr(analysis_step, "_default_call", refuse)


@pytest.fixture(autouse=True)
def _line_options_without_model(monkeypatch):
    """79.19.40.76: no test reaches a model through the card's wording call (src/rag/line_options._default_call): with
    LINE_OPTIONS on and no fake, the call fails and every option keeps the code's text. A test of the call fakes it."""
    from src.rag import line_options

    def refuse(messages, max_tokens):
        raise RuntimeError("no model in the tests")
    monkeypatch.setattr(line_options, "_default_call", refuse)


@pytest.fixture(autouse=True)
def _rulings_by_issue_without_graph_or_model(monkeypatch):
    """79.19.40.77: no test reaches the graph's index or a model through the issue channel (src/rag/rulings_by_issue
    default_search, default_call): with RULINGS_BY_ISSUE on and no fake, the search fails and no ruling is found on the
    issue. A test of the channel fakes them."""
    from src.rag import rulings_by_issue

    def refuse(*args, **kwargs):
        raise RuntimeError("no graph or model in the tests")
    monkeypatch.setattr(rulings_by_issue, "default_search", refuse)
    monkeypatch.setattr(rulings_by_issue, "default_call", refuse)
    monkeypatch.setattr(rulings_by_issue, "default_meaning", refuse)       # 79.19.40.78 (parts 1, 2)
    monkeypatch.setattr(rulings_by_issue, "default_sections", refuse)


@pytest.fixture(autouse=True)
def _writer_model_without_endpoint(monkeypatch):
    """79.19.40.79: no test reaches the writer's second endpoint (src/rag/writer_model.post): with WRITER_MODEL_SEPARATE
    on and no fake, the call fails twice and the writer falls back to the default model. A test of the call fakes it."""
    from src.rag import writer_model

    def refuse(*args, **kwargs):
        raise writer_model.EndpointError("no endpoint in the tests")
    monkeypatch.setattr(writer_model, "post", refuse)


@pytest.fixture(autouse=True)
def _corpus_names_unknown(monkeypatch):
    """v79.9 (B2): no test reads the graph's document names -- unknown, so no missing-laws line, unless a test sets them
    (corpus_laws.set_names, or missing_laws(ctx, known))."""
    from src.rag import corpus_laws
    monkeypatch.setitem(corpus_laws._NAMES, "names", None)
