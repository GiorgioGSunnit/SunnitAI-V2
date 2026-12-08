"""Review of 79.19.38.1, second part (Antonelo, 5 Dec 2026) -- on 891ba1b + review_fixes_7919381.diff; rows 193 and 194:
two lines of the code-built «Profili processuali e termini» section that every saved draft of a case carried.

  193  lawyer_method (riti): art. 444, co. 1-bis, c.p.p. -- for an offence the patteggiamento's row lists
       («limited_offences») its limit is the row's «limited_years» (2), never the 5 of co. 1 (rite_limit): the same
       computation, read against that limit and naming it («…, oltre 2 anni, il limite per il reato contestato (art.
       444, co. 1-bis, c.p.p.)»), decides the status. Before: «possibile … 4 anni, entro 5 anni» for art. 609-bis c.p.
  194  render_computed.querela_terms: the querela's term (art. 124 c.p.) is no line of «Termini» when the store holds
       every offence the section shows as procedibile d'ufficio; an offence a querela starts, or one the store does not
       hold, keeps it as before.

The law's own lists and invented penas only; no model, no graph.
"""

import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag import lawyer_method as M  # noqa: E402
from src.rag import render_computed as R  # noqa: E402

IMPUTATO = {"rito": "penale", "family": "penale", "role": "imputato", "stage": "primo_grado", "intake_rito": "penale"}
NAME = "Applicazione della pena su richiesta (art. 444 c.p.p.)"
SOURCE = "art. 444, co. 1-bis, c.p.p."


def _patt(pena, number):
    return next(x for x in M.rite_statuses(pena, number) if x["id"] == "patteggiamento")


# --- row 193: the patteggiamento's two-year limit for the offences of art. 444, co. 1-bis, c.p.p. ----------------------------

def test_a_listed_offence_over_two_years_is_precluded_and_the_line_names_the_limit():
    got = _patt("reclusione da sei a dodici anni", "609-bis")
    assert (got["status"], got["why"], got["limit"]) == (M.PRECLUDED, "min", 2)
    assert got["line"] == (
        f"{NAME}: preclusa, perché anche nel caso più favorevole la pena supera 2 anni. Calcolo: minimo edittale 6 "
        "anni, senza attenuanti integrate o da provare; meno un terzo per il rito (art. 444, co. 1, c.p.p.): 4 anni, "
        f"oltre 2 anni, il limite per il reato contestato ({SOURCE}).")
    assert "5 anni" not in got["line"]
    # the counters read the same numbers: a precluded line whose result is over its own limit is no mismatch
    assert M.rite_counts({"rites": [got]})["rites_computation_mismatch"] == 0


def test_a_listed_offence_within_two_years_stays_possible_against_its_own_limit():
    got = _patt("reclusione da due a sei anni", "609-quater")            # an invented pena: the rule, not the article's
    assert (got["status"], got["limit"]) == (M.POSSIBLE, 2)
    assert f"1 anno e 4 mesi, entro 2 anni, il limite per il reato contestato ({SOURCE})." in got["line"]
    assert "5 anni" not in got["line"] and got["line"].startswith(f"{NAME}: possibile, dipende dalla pena in concreto.")
    assert M.rite_counts({"rites": [got]})["rites_computation_mismatch"] == 0


def test_an_offence_the_row_does_not_list_keeps_the_five_years_of_co_1():
    got = _patt("reclusione da tre a sette anni", "572")
    assert (got["status"], got["limit"]) == (M.POSSIBLE, 5)
    assert got["line"] == (
        f"{NAME}: possibile, dipende dalla pena in concreto. Calcolo nel caso più favorevole: minimo edittale 3 anni, "
        "senza attenuanti integrate o da provare; meno un terzo per il rito (art. 444, co. 1, c.p.p.): 2 anni, entro "
        "5 anni. Richiede il consenso del pubblico ministero (art. 444, co. 1, c.p.p.).")
    over = _patt("reclusione da dodici a venti anni", "572")            # invented: precluded on the five years, as before
    assert (over["status"], over["why"], over["limit"]) == (M.PRECLUDED, "min", 5)
    assert "oltre 5 anni." in over["line"] and "1-bis" not in over["line"]
    assert _patt("reclusione da tre a sette anni", "")["limit"] == 5      # another code's article: no number


def test_a_listed_offence_with_no_pena_read_is_to_verify_on_two_years():
    got = _patt("", "609-bis")
    assert got["status"] == M.TO_VERIFY_RITE and "non superi due anni" in got["line"] and SOURCE in got["line"]
    assert "cinque anni" not in got["line"]
    assert "non superi cinque anni" in _patt("", "572")["line"]                   # as before


def test_the_precluded_rito_is_among_what_the_writer_must_not_propose():
    pena = "reclusione da sei a dodici anni"
    assert any(x.startswith(NAME) for x in M.riti_precluded(IMPUTATO, pena, "609-bis"))
    assert not any(x.startswith(NAME) for x in M.riti_lines(IMPUTATO, pena, "609-bis"))
    assert any(x.startswith(NAME) for x in M.riti_lines(IMPUTATO, "reclusione da tre a sette anni", "572"))


def test_the_row_lists_only_the_articles_co_1_bis_names_whole():
    row = next(r for r in M.data()["riti_alternativi"] if r["id"] == "patteggiamento")
    assert row["max_years_after_reduction"] == 5 and row["limited_years"] == 2 and row["limited_source"] == SOURCE
    assert set(row["limited_offences"]) == {"600-bis", "600-quinquies", "609-bis", "609-ter", "609-quater", "609-octies"}
    assert "da verificare dall'avvocato" in row["status"]        # a draft: the lawyer confirms the list
    assert M.rite_limit(row, "609-octies") == 2 and M.rite_limit(row, "600-ter") == 5 and M.rite_limit(row) == 5
    other = next(r for r in M.data()["riti_alternativi"] if r["id"] == "abbreviato")
    assert M.rite_limit(other, "609-bis") is None                        # a row without a limit has none


# --- row 194: the querela's term only with an offence a querela starts -------------------------------------------------------

QUERELA = {"id": "querela", "ref": "art. 124 c.p.", "text": "querela: termine di 3 mesi dalla notizia del fatto"}
OTHER = {"id": "prescrizione_ordinaria", "ref": "art. 2946 c.c.", "text": "prescrizione ordinaria: 10 anni"}
UFFICIO = {"querela": False, "procedibilita": "d'ufficio", "pena": "reclusione da tre a sette anni"}
A_QUERELA = {"querela": True, "querela_termine": "tre mesi", "procedibilita": "a querela della persona offesa"}


def _analysis(offences, facts):
    return {"offences": offences, "offence_facts": facts}


def test_the_querela_term_goes_when_every_offence_shown_is_d_ufficio():
    a = _analysis([("572", "Maltrattamenti contro familiari e conviventi"), ("611", "Violenza o minaccia")],
                  {"572": UFFICIO, "611": dict(UFFICIO)})
    assert R.querela_terms([QUERELA, OTHER], a) == [OTHER]


def test_it_stays_with_an_offence_a_querela_starts():
    a = _analysis([("572", "Maltrattamenti contro familiari e conviventi"), ("590", "Lesioni personali colpose")],
                  {"572": UFFICIO, "590": A_QUERELA})
    assert R.querela_terms([QUERELA, OTHER], a) == [QUERELA, OTHER]


def test_it_stays_when_the_store_does_not_say():
    terms = [QUERELA, OTHER]
    assert R.querela_terms(terms, _analysis([("572", "Maltrattamenti"), ("610", "Violenza privata")],
                                            {"572": UFFICIO})) == terms          # an offence the store does not hold
    assert R.querela_terms(terms, _analysis([], {})) == terms                    # no offence shown
    assert R.querela_terms(terms, _analysis([("572", "Maltrattamenti")], None)) == terms      # the table's path
    assert R.querela_terms(terms, {}) == terms and R.querela_terms(terms, None) == terms


def test_only_the_offences_the_section_shows_decide():
    shown = [(str(n), "Delitto") for n in range(600, 600 + R.OFFENCES_MAX)]
    facts = {n: dict(UFFICIO) for n, _ in shown}
    past = shown + [("590", "Lesioni personali colpose")]                 # past the section's cut: not shown
    assert R.querela_terms([QUERELA], _analysis(past, {**facts, "590": A_QUERELA})) == []


def test_the_termini_block_follows_the_rule(monkeypatch):
    monkeypatch.setattr(R, "criminal_procedure", lambda analysis: "")
    penal = {"rito": "penale", "family": "penale", "role": "imputato", "stage": "indagini", "intake_rito": "penale"}
    signals = {"terms": [dict(QUERELA)]}

    def termini(facts):
        got = dict(R.blocks({"fact_signals": signals, "posture": penal, "offences": [("572", "Maltrattamenti")],
                             "offence_facts": facts}))
        return got.get("Termini", "")

    assert "querela" not in termini({"572": UFFICIO})
    assert "querela" in termini({"572": A_QUERELA})
