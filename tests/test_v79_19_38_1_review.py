"""Review of 79.19.38.1 (Antonelo, 5 Dec 2026) -- on 891ba1b; rows 189 and 190 of strategy_review_v7919381_5dec.md:

  189  analysis_step.pretesa_entry: every «pretese» entry the frame's pretese name, not the first alone -- the first as
       before (its name, its contract, its articles first), the articles of the others after, their names in «also»;
       institution_claim logs «also». A pretesa naming the works' defects and the damages claimed 1668 c.c. alone, and
       1218 / 1223 c.c. stayed in the never-a-line set (claims_entry_article) whatever their grade.
  190  opinion_writer.without_dates: a date taken out with the verb of its own clause («… il termine per l'opposizione
       scade il <data>.») left the clause's subject with no verb («… il termine per l'opposizione.»): the sentence goes,
       as one ending on a preposition already does; a relative clause («…, che scade il <data>, …») loses its clause
       only, as before; a date after «entro il» as before.

Invented sentences and the PM's works-contract articles only; no model, no graph.
"""

import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag import analysis_step as A  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402

WORKS = "Il contratto di appalto per il rifacimento del tetto."
VIZI = "riduzione del prezzo / eliminazione dei vizi"


def _frame(*domande):
    items = [{"articolo": None, "descrizione": d} for d in domande]
    return {"rito": {"valore": "civile"}, **({"addebito_o_domanda": items[0]} if len(items) == 1 else {"addebiti": items})}


# --- row 189: every entry the pretese name ----------------------------------------------------------------------------------

def test_a_pretesa_naming_the_defects_and_the_damages_claims_both():
    p, got = A.pretesa_entry(_frame("domanda il ripristino delle difformità e il risarcimento delle spese"), WORKS, True)
    assert got == {"name": VIZI, "contract": "appalto", "articles": ["1668 c.c.", "1218 c.c.", "1223 c.c."],
                   "also": ["risarcimento contrattuale"]}
    assert p["testo"].startswith("domanda il ripristino")


def test_two_pretese_naming_different_entries_are_both_claimed():
    p, got = A.pretesa_entry(_frame("chiede l'eliminazione dei vizi dell'opera",
                                    "chiede il risarcimento del danno da ritardo"), WORKS, True)
    assert got["name"] == VIZI and got["articles"] == ["1668 c.c.", "1218 c.c.", "1223 c.c."]
    assert got["also"] == ["risarcimento contrattuale"] and p["testo"].startswith("chiede l'eliminazione")


def test_one_entry_named_is_the_claim_of_before():
    _, got = A.pretesa_entry(_frame("il committente chiede la riparazione dei difetti del tetto"), WORKS, True)
    assert got == {"name": VIZI, "contract": "appalto", "articles": ["1668 c.c."]}          # no «also»
    _, got = A.pretesa_entry(_frame("chiede il risarcimento delle spese aggiuntive"), WORKS, True)
    assert got == {"name": "risarcimento contrattuale", "articles": ["1218 c.c.", "1223 c.c."]}


def test_an_entry_named_twice_is_claimed_once_and_no_pretesa_is_no_claim():
    _, got = A.pretesa_entry(_frame("chiede il risarcimento del danno da ritardo",
                                    "chiede il risarcimento delle spese aggiuntive"), WORKS, True)
    assert got == {"name": "risarcimento contrattuale", "articles": ["1218 c.c.", "1223 c.c."]}
    assert A.pretesa_entry(_frame("chiede di sapere che cosa fare"), WORKS, True) == ({}, None)


def test_an_entry_keeps_its_own_condition():
    # outside a contract the damages entry is the extracontractual one: 1218 / 1223 c.c. are not claimed
    _, got = A.pretesa_entry(_frame("domanda l'eliminazione dei vizi e il risarcimento del danno"), WORKS, False)
    assert got["articles"] == ["1668 c.c.", "2043 c.c."] and got["also"] == ["risarcimento extracontrattuale"]


def test_the_damages_articles_named_with_the_defects_are_claim_articles():
    frame = _frame("domanda l'eliminazione dei vizi e il risarcimento del danno da ritardo")
    norms = [{"article": "1667 c.c."}, {"article": "1668 c.c."}, {"article": "1218 c.c."}, {"article": "1223 c.c."}]
    got = A.institution_claim(frame, norms, "", True, WORKS)
    assert got["entry"] == VIZI and got["articles"] == ["1668 c.c.", "1218 c.c.", "1223 c.c."]
    assert got["via_rule"] == ["1218 c.c.", "1223 c.c."] and got["also"] == ["risarcimento contrattuale"]
    entry = A.claim_of(frame, "", WORKS, True)["entry"]
    assert A.claims_entry_article("1218 c.c.", entry) and A.claims_entry_article("1223 c.c.", entry)
    assert not A.claims_entry_article("1453 c.c.", entry)               # an article no named entry holds stays out


# --- row 190: the date and its clause's verb --------------------------------------------------------------------------------

def test_a_date_taken_with_its_clause_s_verb_drops_the_sentence():
    # before: «La querela è stata presentata il 10 marzo 2026, quindi il termine per l'opposizione.»
    assert O.without_dates("La querela è stata presentata il 10 marzo 2026, quindi il termine per l'opposizione scade "
                           "il 9 aprile 2026.", ["9 aprile 2026"]) == ""
    # before: «Il termine per depositare la memoria.»
    assert O.without_dates("Il termine per depositare la memoria scade il 3 luglio 2027.", ["3 luglio 2027"]) == ""
    assert O.without_dates("Il termine di cinque anni scadrà il **3 maggio 2027** e va interrotto prima.",
                           ["3 maggio 2027"]) == ""
    assert O.without_dates("La garanzia scade in 3 luglio 2027.", ["3 luglio 2027"]) == ""


def test_a_relative_clause_loses_its_clause_only():
    got = O.without_dates("Il termine per l'opposizione, che scade il 9 aprile 2026, è perentorio e non ammette "
                          "proroghe.", ["9 aprile 2026"])
    assert got and "9 aprile" not in got and "scade" not in got and got.endswith("è perentorio e non ammette proroghe.")


def test_a_date_after_entro_is_taken_out_as_before():
    assert O.without_dates("L'assistito deve procedere con la querela entro il 4 febbraio 2027 e valutare il resto.",
                           ["4 febbraio 2027"]) == "L'assistito deve procedere con la querela e valutare il resto."
    assert O.without_dates("Il ricorso va notificato entro il 24 dicembre 2026, a pena di decadenza.",
                           ["24 dicembre 2026"]) == "Il ricorso va notificato, a pena di decadenza."


def test_only_the_named_date_decides():
    # the verb belongs to another date, one the case has: the sentence stays, the invented date goes
    got = O.without_dates("Il termine scade il 9 aprile 2026 e la memoria va depositata entro il 3 luglio 2027.",
                          ["3 luglio 2027"])
    assert got == "Il termine scade il 9 aprile 2026 e la memoria va depositata."
