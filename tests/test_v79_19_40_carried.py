"""79.19.40 -- carried from 4747491 as they stand: fix E of the 7 Dec live patch (a hearing set for later is no fact of
the case: the querela term was counted to it; tests of tests/test_v79_19_38_p.py), row 194's three-month rule
(render_computed.querela_terms as 79.19.38.2 left it; the test of tests/test_v79_19_38_2.py) and the line step's
max_tokens 450 (row 197). Rows 193-194's own tests: tests/test_v79_19_38_1_review_b.py. Invented texts only."""
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag import fact_signals as fs  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import render_computed as R  # noqa: E402


# --- E ------------------------------------------------------------------------------------------------------------------
def test_e_a_hearing_set_for_later_is_no_fact():
    facts = {"events": [{"what": "Mevio danneggia l'auto di Caio", "date": "10 maggio 2026"}],
             "proceedings": [{"stage": "Udienza preliminare fissata", "date": "15 marzo 2027"}]}
    assert fs.latest_fact(facts)[0].startswith("Mevio danneggia")


def test_e_a_held_hearing_still_counts():
    facts = {"events": [{"what": "Mevio danneggia l'auto di Caio", "date": "10 maggio 2026"}],
             "proceedings": [{"stage": "Udienza preliminare", "decision": "rinviata al 3 luglio",
                              "date": "12 maggio 2026"}]}
    assert fs.latest_fact(facts)[0].startswith("Udienza preliminare")


# --- row 194, as 79.19.38.2 left it -------------------------------------------------------------------------------------
QUERELA_TERM = {"id": "querela", "ref": "art. 124 c.p.", "text": "querela: termine di 3 mesi dalla notizia del fatto"}
OTHER_TERM = {"id": "prescrizione_ordinaria", "ref": "art. 2946 c.c.", "text": "prescrizione ordinaria: 10 anni"}


def test_the_three_month_line_goes_when_no_offence_shown_is_on_three_months():
    twelve = {"querela": True, "querela_termine": "dodici mesi (art. 609-septies c.p., co. 2)"}
    analysis = {"offences": [("609-bis", "Violenza sessuale")], "offence_facts": {"609-bis": twelve}}
    assert R.querela_terms([QUERELA_TERM, OTHER_TERM], analysis) == [OTHER_TERM]
    default = {"querela": True, "querela_termine": "tre mesi (art. 124 c.p.)"}
    analysis = {"offences": [("609-bis", "Violenza sessuale"), ("612", "Minaccia")],
                "offence_facts": {"609-bis": twelve, "612": default}}
    assert R.querela_terms([QUERELA_TERM, OTHER_TERM], analysis) == [QUERELA_TERM, OTHER_TERM]
    unread = {"querela": True}
    analysis = {"offences": [("612", "Minaccia")], "offence_facts": {"612": unread}}
    assert R.querela_terms([QUERELA_TERM], analysis) == [QUERELA_TERM]


# --- the line step's reply budget ---------------------------------------------------------------------------------------
def test_the_line_step_asks_for_450_tokens():
    assert L.request_kwargs()["max_tokens"] == 450
