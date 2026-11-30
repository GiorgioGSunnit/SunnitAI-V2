"""v79.19.24 (context budget): CONTEXT_BUDGET (default 32768) sizes the budgets that were sized for the 20k-token
serving context -- the draft's prompt, the case's characters (and their twins), the yes/no check's cap, the section
texts' totals, the chat history, an uploaded document -- with 2,000 tokens of headroom; CONTEXT_BUDGET=20000 gives
every one back as it was. Synthetic text only; no model, no graph.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from src.chatbot import session  # noqa: E402
from src.rag import context_budget as cb  # noqa: E402
from src.rag import defensive_generation as dg  # noqa: E402
from src.rag import fact_signals, plan_then_write as ptw  # noqa: E402
from src.utils import document  # noqa: E402

OLD = {"draft": 13000, "facts": 12000, "case_chars": 12000, "max_checked": 36, "sections": [8000, 15000, 9000],
       "history": 24000, "document": 40000}
PROBE = """
import json
from src.rag import defensive_generation as dg, fact_signals, plan_then_write as ptw
from src.chatbot import session
from src.utils import document
print(json.dumps({"draft": dg._DRAFT_INPUT_BUDGET, "facts": dg._FACTS_CHARS, "case_chars": fact_signals._CASE_CHARS,
                  "max_checked": dg._APPLICABILITY_MAX_CHECKED, "sections": list(ptw.SECTION_TEXT_CHARS),
                  "history": session.HISTORY_CHAR_BUDGET, "document": document.document_char_limit()}))
"""


def _probe(**env):
    """The budgets as a fresh process imports them under env (they are read at import)."""
    run_env = {k: v for k, v in os.environ.items()
               if k not in ("CONTEXT_BUDGET", "HISTORY_CHAR_BUDGET", "DOCUMENT_TEXT_CHARS")}
    out = subprocess.run([sys.executable, "-c", PROBE], cwd=str(ROOT), env={**run_env, **env}, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_default_window_and_its_budgets():
    assert cb.window() == 32768 and cb.budget() == 30768
    assert dg._DRAFT_INPUT_BUDGET == 25768 and dg._DRAFT_INPUT_BUDGET * 7 // 10 == 18037
    assert dg._FACTS_CHARS == fact_signals._CASE_CHARS == 20512
    assert dg._APPLICABILITY_MAX_CHECKED == 71
    assert ptw.SECTION_TEXT_CHARS == (13674, 25640, 15384)
    assert session.HISTORY_CHAR_BUDGET == 53184 and document.document_char_limit() == 72949


def test_context_budget_20000_gives_back_every_old_value():
    assert _probe(CONTEXT_BUDGET="20000") == OLD


def test_their_own_settings_still_win():
    got = _probe(HISTORY_CHAR_BUDGET="30000", DOCUMENT_TEXT_CHARS="50000")
    assert got["history"] == 30000 and got["document"] == 50000 and got["draft"] == 25768


def test_a_bad_value_is_the_default(monkeypatch):
    for bad in ("abc", "-5", "1000"):
        monkeypatch.setenv(cb.CONTEXT_ENV, bad)
        assert cb.window() == cb.DEFAULT_WINDOW
    monkeypatch.setenv(cb.CONTEXT_ENV, "40960")
    assert cb.budget() == 38960 and cb.scaled(12000) == int(12000 * 38960 / 18000)
    monkeypatch.setenv(cb.CONTEXT_ENV, "8000")                    # a small model: never under a quarter of the 20k value
    assert cb.scaled(24000, fixed=7500) == 6000


def test_the_budgets_fit_the_window_with_the_headroom():
    """The draft's prompt and its answer fill the budget, as 13,000 + 5,000 filled 18,000; the plan's (the same prompt,
    a 6,000-token answer) stays inside the window; history and a document, at a dense 3 characters a token, beside
    their fixed parts, inside the budget."""
    assert dg._DRAFT_INPUT_BUDGET + dg._PARERE_TOKENS == cb.budget()
    assert dg._DRAFT_INPUT_BUDGET + ptw._PLAN_TOKENS < cb.window()
    assert session.HISTORY_CHAR_BUDGET / 3.0 + 7500 <= cb.budget()
    assert document.document_char_limit() / 3.0 + 2500 <= cb.budget()


def test_the_h9_sized_prompt_now_fits_untrimmed():
    """test_parere_prompt_budget's long case (the h9 shape: 11,000-character case, 20 articles, 10 rulings) is over the
    20k budget and fits the 32k one as built."""
    import test_parere_prompt_budget as P
    case, rows, rulings = P._long_case(), P._many_articles(), [P._ruling(i) for i in range(10)]
    analysis = {"questioni": [], "fatti": []}
    articles = dg._grouped_source_block(rows, [], dg._ARTICLE_CHARS)
    ruling_block = dg._source_block(rulings, dg._PASSAGE_CHARS + 100)
    before = dg._parere_human(case, analysis, articles, ruling_block)
    assert P.BUDGET_20K < P._tokens(P.SYSTEM, before) <= dg._DRAFT_INPUT_BUDGET
    assert dg._fit_parere_prompt(P.SYSTEM, case, analysis, rows, rulings) == (articles, ruling_block, before)


def test_the_case_is_cut_at_the_new_size_and_the_twins_follow():
    text = dg._case_text("x" * (dg._FACTS_CHARS + 10), "Indica la strategia")
    assert "x" * dg._FACTS_CHARS in text and "x" * (dg._FACTS_CHARS + 1) not in text
    src = Path(ptw.__file__).read_text(encoding="utf-8")
    assert "[:dg._FACTS_CHARS]" in src and "[:12000]" not in src
    for n in range(3):
        assert f"per_article(SECTION_TEXT_CHARS[{n}]" in src
