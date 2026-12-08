"""79.19.39 (Flav, 7 Dec 2026) -- on 79.19.38.2 + fixes_AE_on_7919382.diff (applied unchanged):

  195  The d'ufficio conditions of the governing article read against the case's facts with the records' verdicts
       (provato / contestato / non ricorre / da provare): one provato -- «procedibile d'ufficio (<where>, n. N:
       <condition>, «<fact>»)»; every one «non ricorre» -- «procedibile a querela (…)», its twelve months and its
       irrevocable querela after it; one open -- the open ones first, «procedibilità: d'ufficio se <condition> (<where>)
       — da verificare sul fatto «…»; altrimenti a querela (…)». Never «d'ufficio solo se …: da verificare». Addendum
       (Flav): a «da provare» no case sentence bears on is «non evidenziato», never «non ricorre» -- none open, «procedibile
       a querela (…); salvo i casi di procedibilità d'ufficio (co. N: …), che i fatti esposti non evidenziano»; beside
       open ones, «, salvo gli altri casi …» after «altrimenti a querela».
  guard  A writer sentence stating a procedibilità §5's line contradicts removed, logged «procedibilita_removed»; the
         addendum's «a querela, salvo i casi …» line is a querela line (the querela required stays, «d'ufficio» goes).
  date   A month and year date the fact (the first of the month, approximate): no «Data del fatto: non nota».
  A      A line's rulings first under «Linee», one line in the writer's system text, the section's line rulings first;
         logged line_rulings_given / _cited.
  B      The elements call (line_elements, LINE_ELEMENTS): strict parse, one retry, the records' verdicts on failure,
         at most 20 s inside the step's reserve; «ELEMENTI DELLA LINEA» with the facts quoted.

Every text below is this file's own: the governing article's wording is in the shape of the law (the querela, its term,
the irrevocable querela, a numbered list of d'ufficio cases), the case sentences invented. No model, no graph.
"""

import json
import os
import re
import sys
import time
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from src.rag import analysis_step as A  # noqa: E402
from src.rag import fact_signals as F  # noqa: E402
from src.rag import interaction_copy as C  # noqa: E402
from src.rag import line_elements as LE  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import procedural_facts as P  # noqa: E402
from src.rag import render_computed as R  # noqa: E402
from src.rag import rulings  # noqa: E402

GOVERNING = ("I delitti previsti dall'articolo 609-bis sono punibili a querela della persona offesa.\n"
             "Il termine per la proposizione della querela è di dodici mesi.\nLa querela proposta è irrevocabile.\n"
             "Si procede tuttavia d'ufficio:\n1) se il fatto è commesso nei confronti di persona che non ha compiuto "
             "gli anni diciotto;\n2) se il fatto è commesso dal tutore della persona offesa;\n3) se il fatto è "
             "connesso con altro delitto per il quale si deve procedere d'ufficio.")
OFFENCE = "Chiunque costringe taluno a subire atti sessuali è punito con la reclusione da sei a dodici anni."
SAID = {"S2": "Marta, la cliente, ha sedici anni.", "S3": "Il vicino sostiene che Marta fosse maggiorenne.",
        "S4": "L'aggressore è il tutore di Marta.", "S5": "I fatti sono avvenuti a febbraio 2026."}


class _Result:
    def __init__(self, rows):
        self.rows = rows

    def data(self):
        return self.rows


class Graph:
    """attach's two reads: no stored entry; the governing article's text."""

    def run(self, query, **kw):
        if query == P.RULES_QUERY:
            return _Result([{"doc": it["doc"], "num": it["num"], "plain_text": GOVERNING, "abstract": None}
                            for it in kw["items"] if it["num"] == "609-septies"])
        return _Result([])


def _facts():
    row = {"_article": ("609-bis", "c.p."), "s": {"name": "609-bis", "plain_text": OFFENCE}, "d": {"id": "CP"}}
    P.attach(Graph(), [row])
    return row["_proc"]


def _read(*records):
    """The offence's facts with the records' readings (records: {n: record}, n the condition's number)."""
    facts = _facts()
    conds = facts["ufficio_condizioni"]
    return P.with_statuses(facts, [{"text": conds[n - 1]["text"], **r} for n, r in records], SAID)


NONE = {"status": "da provare"}                     # no case sentence bears on it: not shown (never «non ricorre»)
OUT = {"status": "non risulta", "contradicting": ["S3"]}    # the record: it does not occur


# --- row 195: the line ------------------------------------------------------------------------------------------------

def test_each_listed_case_keeps_its_number():
    conds = _facts()["ufficio_condizioni"]
    assert [c["numero"] for c in conds] == ["1", "2", "3"] and all(c["comma"].startswith("art. 609-septies c.p.")
                                                                   for c in conds)


def test_a_proved_condition_makes_it_d_ufficio_with_its_number_and_the_fact_quoted():
    facts = _read((1, {"status": "provato", "supporting": ["S2"]}), (2, NONE), (3, NONE))
    assert facts["ufficio_esito"] == "provato" and facts["ufficio_condizioni"][0]["reading"] == "provato"
    text = P.procedibilita_text(facts)
    where = facts["ufficio_condizioni"][0]["comma"]
    assert text == (f"procedibile d'ufficio ({where}, n. 1: il fatto è commesso nei confronti di persona che non ha "
                    "compiuto gli anni diciotto, «Marta, la cliente, ha sedici anni»)")
    line = P.line("609-bis", "Violenza sessuale", facts)
    assert text in line and "querela entro" not in line and "a querela" not in line


def test_every_condition_not_occurring_makes_it_a_querela_with_its_term_and_irrevocable():
    facts = _read((1, OUT), (2, OUT), (3, OUT))
    assert facts["ufficio_esito"] == "non risulta"
    assert [c["reading"] for c in facts["ufficio_condizioni"]] == ["non ricorre"] * 3
    line = P.line("609-bis", "Violenza sessuale", facts)
    assert ("procedibile a querela della persona offesa (art. 609-septies c.p., co. 1; nessuno dei casi di "
            "procedibilità d'ufficio ricorre nei fatti)") in line
    assert "querela entro dodici mesi" in line and "irrevocabile" in line and "d'ufficio se" not in line
    assert P.line_verdict(facts) == P.LINE_QUERELA


def test_no_fact_shown_is_never_non_ricorre_a_querela_save_those_cases():
    facts = _read((1, NONE), (2, NONE), (3, OUT))
    assert [c["reading"] for c in facts["ufficio_condizioni"]] == ["non evidenziato", "non evidenziato", "non ricorre"]
    assert facts["ufficio_esito"] == "da provare" and P.line_verdict(facts) == P.LINE_QUERELA_SAVE
    where = facts["ufficio_condizioni"][0]["comma"]
    text = P.procedibilita_text(facts)
    assert text == ("procedibile a querela della persona offesa (art. 609-septies c.p., co. 1); salvo i casi di "
                    f"procedibilità d'ufficio ({where}: n. 1, il fatto è commesso nei confronti di persona che non ha "
                    "compiuto gli anni diciotto; n. 2, il fatto è commesso dal tutore della persona offesa), che i "
                    "fatti esposti non evidenziano")
    assert "connesso" not in text                       # only the case the record marks «non risulta» drops out
    line = P.line("609-bis", "Violenza sessuale", facts)
    assert "querela entro dodici mesi" in line and "da verificare" not in line


def test_a_case_is_named_short_and_a_plural_condition_stays_plural():
    long = {"comma": "co. 2", "numero": "4", "text": "ricorrano circostanze aggravanti ad effetto speciale, diverse "
                                                     "dalla recidiva, e il fatto è commesso con armi o da persona "
                                                     "travisata o da più persone riunite"}
    short = P._short(long)
    assert short.startswith("n. 4, ricorrono circostanze aggravanti") and short.endswith(" …")
    assert len(short) <= len("n. 4, ") + P.CONDITION_SHORT_CHARS + 2
    assert P._only_if({"text": "ricorra taluna delle circostanze"}) == "ricorre taluna delle circostanze"

def test_an_open_condition_leads_the_line_with_the_fact_to_verify():
    facts = _read((1, {"status": "da provare", "supporting": ["S2"]}), (2, NONE), (3, NONE))
    assert facts["ufficio_esito"] == "da provare"
    text = P.procedibilita_text(facts)
    where = facts["ufficio_condizioni"][0]["comma"]
    assert text == (f"procedibilità: d'ufficio se il fatto è commesso nei confronti di persona che non ha compiuto gli "
                    f"anni diciotto ({where}, n. 1) — da verificare sul fatto «Marta, la cliente, ha sedici anni»; "
                    "altrimenti a querela della persona offesa (art. 609-septies c.p., co. 1), salvo gli altri casi di "
                    f"procedibilità d'ufficio ({where}: n. 2, il fatto è commesso dal tutore della persona offesa; n. 3, "
                    "il fatto è connesso con altro delitto per il quale si deve procedere d'ufficio), che i fatti "
                    "esposti non evidenziano")
    assert text.count("da verificare") == 1                 # the cases no fact shows are not left to verify
    assert P.line_verdict(facts) == P.LINE_OPEN
    line = P.line("609-bis", "Violenza sessuale", facts)
    assert line.split(": ", 1)[1].startswith("procedibilità: d'ufficio se") and "querela entro dodici mesi" in line


def test_a_contested_condition_is_open_with_the_allegation_quoted():
    facts = _read((1, NONE), (2, {"status": "da provare", "contested_by": "Il vicino", "contested_ids": ["S4"],
                                  "supporting": ["S4"]}), (3, NONE))
    assert facts["ufficio_condizioni"][1]["reading"] == "contestato"
    text = P.procedibilita_text(facts)
    assert "d'ufficio se il fatto è commesso dal tutore della persona offesa (" in text
    assert "— contestato, da verificare sul fatto «L'aggressore è il tutore di Marta»; altrimenti a querela" in text


def test_never_the_bare_only_if_form():
    for records in ([], [(1, {"status": "da provare", "supporting": ["S2"]})], [(1, NONE), (2, NONE), (3, NONE)],
                    [(2, {"status": "provato", "supporting": ["S4"]})]):
        facts = _read(*records)
        line = P.line("609-bis", "Violenza sessuale", facts)
        assert "solo se" not in line and ": da verificare" not in line
    assert not hasattr(C, "PROCEDURE_TO_VERIFY")
    unread = P.procedibilita_text(_read())                  # no record read: every case open, on the facts
    assert unread.count("— da verificare sui fatti del caso") == 3


def test_a_condition_the_frame_proves_reads_provato():
    # settled_by_frame's own reading (an employee in the frame) is test_v79_19_30_procedibilita.py's; here the form
    facts = _read((1, NONE), (2, NONE), (3, NONE))
    conds = [{**c, "status": "provato", "by": "frame", "why": "il quadro: tutore"} if c["numero"] == "2" else c
             for c in facts["ufficio_condizioni"]]
    proved = {**facts, "ufficio_condizioni": [{**c, "reading": "provato"} if c.get("by") == "frame" else c
                                              for c in conds]}
    proved["ufficio_esito"] = P.readings_verdict(proved["ufficio_condizioni"])
    assert proved["ufficio_esito"] == "provato"
    assert "procedibile d'ufficio (art. 609-septies c.p., co. 2, n. 2: il fatto è commesso dal tutore della persona " \
           "offesa, il quadro: tutore)" in P.procedibilita_text(proved)


# --- row 195: the writer guard ----------------------------------------------------------------------------------------

def _offences(facts, shown=True):
    return {"609-bis": {"rubrica": "Violenza sessuale", "facts": facts, "shown": shown}}


@pytest.mark.parametrize("records,said", [
    ([(1, {"status": "provato", "supporting": ["S2"]})], "d'ufficio"),
    ([(1, {"status": "da provare", "supporting": ["S2"]}), (2, NONE), (3, NONE)], "aperta"),
])
def test_querela_needed_is_removed_where_section_5_says_d_ufficio_or_open(records, said):
    offences = _offences(_read(*records))
    prose = ("La violenza sessuale è contestata alla controparte. Per procedere è necessaria la querela di Marta. "
             "La difesa raccoglierà i certificati.")
    text, log = O.checks(prose, [], "", None, offences=offences)
    assert text == "La violenza sessuale è contestata alla controparte. La difesa raccoglierà i certificati."
    entry = log["procedibilita_removed"][0]
    assert entry["said"] == "a querela" and entry["line"] == {"609-bis c.p.": P.line_verdict(offences["609-bis"]["facts"])}
    assert P.line_verdict(offences["609-bis"]["facts"]) == {"d'ufficio": P.LINE_UFFICIO, "aperta": P.LINE_OPEN}[said]


@pytest.mark.parametrize("records", [[(1, OUT), (2, OUT), (3, OUT)], [(1, NONE), (2, NONE), (3, NONE)]])
def test_a_querela_line_keeps_the_querela_sentence_and_removes_a_d_ufficio_one(records):
    # «a querela» and the addendum's «a querela, salvo i casi … che i fatti esposti non evidenziano» alike
    offences = _offences(_read(*records))
    for kept in ("Per la violenza sessuale è necessaria la querela della persona offesa.",
                 "Se la querela non è stata sporta, il reato non è perseguibile.",
                 "Si procede d'ufficio se la vittima non ha compiuto diciotto anni."):     # the exception, stated
        text, log = O.checks(kept, [], "", None, offences=offences)
        assert text == kept and log["procedibilita_removed"] == [], kept
    text, log = O.checks("La violenza sessuale è procedibile d'ufficio. Altro.", [], "", None, offences=offences)
    assert text == "Altro." and log["procedibilita_removed"][0]["said"] == "d'ufficio"
    assert log["procedibilita_removed"][0]["line"] == {"609-bis c.p.": P.line_verdict(offences["609-bis"]["facts"])}


def test_the_rule_with_its_exception_a_sentence_on_both_and_a_hidden_line_stay():
    open_ = _offences(_read((1, {"status": "da provare", "supporting": ["S2"]}), (2, NONE), (3, NONE)))
    for prose in ("La violenza sessuale è procedibile a querela, salvo che la vittima sia minorenne.",
                  "Il reato è procedibile a querela, ma si procede d'ufficio se la vittima è minorenne.",
                  "Il difensore d'ufficio sarà nominato."):
        text, log = O.checks(prose, [], "", None, offences=open_)
        assert text == prose and log["procedibilita_removed"] == []
    hidden = _offences(open_["609-bis"]["facts"], shown=False)      # §5 prints no procedibilità: nothing to contradict
    text, log = O.checks("Serve la querela: senza querela il reato non è perseguibile.", [], "", None, offences=hidden)
    assert log["procedibilita_removed"] == []


def test_a_sentence_on_another_offence_stays():
    open_ = _offences(_read((1, {"status": "da provare", "supporting": ["S2"]}), (2, NONE), (3, NONE)))
    rubriche = {("337", "c.p."): "Resistenza a un pubblico ufficiale", ("609-bis", "c.p."): "Violenza sessuale"}
    for prose in ("Per gli atti sessuali con minorenne (art. 609-quater c.p.), la procedibilità è d'ufficio.",
                  "- **Resistenza a un pubblico ufficiale**: procedibile d'ufficio, non richiede querela.",
                  "Il reato di maltrattamenti in famiglia è procedibile d'ufficio."):
        text, log = O.checks(prose, ["609-quater c.p."], "", None, offences=open_, rubriche=rubriche)
        assert text == prose and log["procedibilita_removed"] == [], prose
    # its own rule article names it; a bare «il reato» names none: §5's one offence
    for prose in ("La procedibilità è a querela della persona offesa (art. 609-septies c.p.).",
                  "Se la querela non è stata sporta, il reato non è perseguibile."):
        text, log = O.checks(prose, ["609-septies c.p."], "", None, offences=open_, rubriche=rubriche)
        assert text == "" and len(log["procedibilita_removed"]) == 1, prose
    assert P.procedibility_claim("la procedibilità è **d'ufficio**") == "d'ufficio"


def test_a_removed_opening_sentence_lets_the_next_open_the_paragraph():
    offences = _offences(_read((1, {"status": "provato", "supporting": ["S2"]})))
    prose = "Se la querela non è stata sporta, il reato non è perseguibile. Inoltre, la difesa chiederà i certificati."
    text, log = O.checks(prose, [], "", None, offences=offences)
    assert text == "La difesa chiederà i certificati." and len(log["procedibilita_removed"]) == 1


# --- the date of the fact ---------------------------------------------------------------------------------------------

def test_a_month_and_year_date_the_fact_approximately():
    facts = {"events": [{"date": "febbraio 2026", "what": "acquisto dell'auto", "kind": "contratto"},
                        {"date": "2025", "what": "primo incontro", "kind": "altro"},
                        {"date": "10 marzo 2026", "what": "querela sporta", "kind": "querela"}]}
    found = F.fact_date(facts)
    assert found["approximate"] and (found["date"].year, found["date"].month, found["date"].day) == (2026, 2, 1)
    dated, approx = R.fact_dated(facts, False)
    assert dated and approx == found
    lines = R.procedure_lines([], [], dated, approximate=approx)
    assert lines[-1].startswith("- Data del fatto: febbraio 2026 (il caso indica solo mese e anno: dal 1° febbraio "
                                "2026, data approssimativa).") and "non nota" not in "\n".join(lines)


def test_a_day_date_counts_a_year_alone_or_a_proceeding_does_not():
    day = {"events": [{"date": "14 settembre 2026", "what": "la lite al bar", "kind": "altro"}]}
    assert R.fact_dated(day, False) == (True, None)
    assert R.procedure_lines([], [], True, approximate=None) == []
    none = {"events": [{"date": "2026", "what": "la lite", "kind": "altro"},
                       {"date": "3 ottobre 2026", "what": "notifica dell'atto", "kind": "notifica"}]}
    assert F.fact_date(none) is None and R.fact_dated(none, False) == (False, None)
    assert "Data del fatto: non nota" in R.procedure_lines([], [], False)[-1]


def test_the_offence_event_comes_before_an_earlier_other():
    facts = {"events": [{"date": "gennaio 2026", "what": "assunzione", "kind": "contratto"},
                        {"date": "5 marzo 2026", "what": "lesione al braccio", "kind": "lesione"}]}
    found = F.fact_date(facts)
    assert found["what"] == "lesione al braccio" and not found["approximate"]


# --- lever A: the line's rulings ----------------------------------------------------------------------------------------

PASSAGE = "La servitù sorge quando le opere visibili esistevano al momento della divisione."


def test_the_system_text_carries_the_line_rulings_rule_only_with_rulings():
    assert O.LINE_RULINGS_RULE == ("Quando una linea ha una pronuncia tra le fonti, l'argomentazione della linea la "
                                   "cita e la usa per ciò che il passaggio dice.")
    assert O.LINE_RULINGS_RULE in O.system_text(True) and O.LINE_RULINGS_RULE not in O.system_text(False)


def test_a_line_s_rulings_come_first_with_the_passage_whole():
    t = {"label": "1062 c.c.", "rubrica": "Destinazione", "status": "linea verificata", "text": "Testo 1062.",
         "elements": ["- le opere visibili: provato"], "passages": [{"estremi": "Cass. n. 4321/2025", "text": PASSAGE,
                                                                     "fatto": ""}],
         "sources": True, "line_sources": True}
    block = O.article_block(t)
    first, elements, text = (block.index(O.LINE_SOURCES_LEAD), block.index(O.ELEMENTS_LEAD + ":"),
                             block.index("Testo 1062."))
    assert first < elements < text and f"- Cass. n. 4321/2025: «{PASSAGE}»" in block
    assert O.SOURCES_LEAD + ":" not in block                # not repeated after the text
    other = O.article_block({**t, "label": "1051 c.c.", "line_sources": False, "elements": []})
    assert O.LINE_SOURCES_LEAD not in other and other.index("Testo 1062.") < other.index(O.SOURCES_LEAD)


def test_the_section_lists_the_line_s_rulings_first():
    record = {"kept": [{"article": "1051 c.c.", "estremi": "Cass. n. 1/2024"},
                       {"article": "1062 c.c.", "estremi": "Cass. n. 2/2025"}]}
    plain = rulings.section_text(record)
    lined = rulings.section_text(record, lines=["1062 c.c."])
    assert plain.index("Art. 1051 c.c.") < plain.index("Art. 1062 c.c.")
    assert lined.index("Art. 1062 c.c.") < lined.index("Art. 1051 c.c.")


def test_the_line_rulings_given_and_cited_are_logged():
    out = {}
    texts = [{"label": "1062 c.c.", "text": "x", "line_sources": True,
              "passages": [{"estremi": "Cass. n. 4321/2025"}, {"estremi": "Cass. n. 77/2023"}]},
             {"label": "1051 c.c.", "text": "x", "passages": [{"estremi": "Cass. n. 9/2020"}]}]
    O.line_rulings_logged(out, texts, "Come afferma Cass. n. 4321/2025, la servitù è sorta.")
    assert out["line_rulings_given"] == {"1062 c.c.": ["Cass. n. 4321/2025", "Cass. n. 77/2023"]}
    assert out["line_rulings_cited"] == {"1062 c.c.": ["Cass. n. 4321/2025"]}
    none = {}
    O.line_rulings_logged(none, texts[1:], "testo")
    assert none == {}


# --- lever B: the elements call -----------------------------------------------------------------------------------------

def _norm(article, elements):
    return {"article": article, "rubrica": f"Rubrica {article}", "text": f"Testo dell'art. {article}.",
            "elements": [{"id": f"r{i}", "testo": t, "eid": f"A{A._id_token(article)}:E{i + 1}"}
                         for i, t in enumerate(elements)], "periods": [], "fit": "", "remedy": False}


def _inp():
    return {"frame": {}, "norms": [_norm("901 c.c.", ("il contratto", "l'inadempimento", "la gravità")),
                                   _norm("902 c.c.", ("il danno",))],
            "graded": [{"article": "901 c.c.", "grade": 3, "elements": [{"id": "r0", "status": "provato"},
                                                                        {"id": "r1", "status": "da provare"},
                                                                        {"id": "r2", "status": "da provare"}]},
                       {"article": "902 c.c.", "grade": 3, "elements": [{"id": "r0", "status": "da provare"}]}],
            "places": {}, "settled_charge": "901 c.c.", "institution_claim": {"articles": ["901 c.c.", "902 c.c."]},
            "contract_type": {},
            "sentences": [{"id": "S1", "text": "Le parti hanno firmato il contratto."},
                          {"id": "S2", "text": "Il debitore non ha pagato tre rate."},
                          {"id": "S3", "text": "Il debitore dice di aver pagato.", "alleged_by": "il debitore"}],
            "questions": [], "side": "attore", "claimant": True, "charge": ""}


def _analysis(inp):
    lead = {"articolo": "901 c.c."}
    sub = {"articolo": "902 c.c."}
    return L.build_analysis(inp, lead, sub)


def _cands(inp):
    return L.line_candidates(inp)[0]


# 79.19.39.3: the call reads the step's candidates (C1 901, C2 902 here: the claim road), before the step's call
GOOD = [{"id": "C1", "elementi": [{"nome": "E1", "stato": "provato", "fatti": ["S1"]},
                                  {"nome": "E2", "stato": "contestato", "fatti": ["S2", "S3", "S9"]},
                                  {"nome": "E3", "stato": "manca", "fatti": []}]},
        {"id": "C2", "elementi": [{"nome": "il danno", "stato": "manca", "fatti": []}]}]


def _replies(*texts):
    seen = []

    def call(messages, kwargs):
        seen.append((messages, kwargs))
        return texts[min(len(seen), len(texts)) - 1]
    return call, seen


def _per_candidate(**replies):
    """79.19.39.3: the elements calls run one per candidate, at once -- each candidate's replies in turn, by the id its
    message shows."""
    seen = []

    def call(messages, kwargs):
        cid = re.search(r"^\[([A-Z]\d+)\] art\.", messages[1].content, re.MULTILINE).group(1)
        seen.append((cid, messages, kwargs))
        texts = replies[cid]
        return texts[min(sum(1 for x in seen if x[0] == cid), len(texts)) - 1]
    return call, seen


def test_the_candidates_and_their_elements_are_numbered_in_the_message():
    inp = _inp()
    lines = LE.candidate_lines(inp, _cands(inp))
    assert [(x["id"], x["article"]) for x in lines] == [("C1", "901 c.c."), ("C2", "902 c.c.")]
    text = LE.human_text(inp, lines)
    assert "[C1] art. 901 c.c. — Rubrica 901 c.c.\nE1. il contratto\nE2. l'inadempimento\nE3. la gravità" in text
    assert "S3 (allegazione di il debitore). Il debitore dice di aver pagato." in text and "S1. Le parti" in text


def test_a_good_reply_is_read_strictly_and_replaces_the_verdicts():
    inp = _inp()
    call, seen = _per_candidate(C1=[json.dumps([GOOD[0]])], C2=[json.dumps([GOOD[1]])])
    got = LE.run(inp, _cands(inp), call=call)
    assert got["status"] == "ok" and sorted(x[0] for x in seen) == ["C1", "C2"]     # 79.19.39.3: a call each
    assert all(x[2]["max_tokens"] == 600 for x in seen) and got["dropped_ids"] == []
    els = got["elements"]["901 c.c."]
    assert [(e["esito"], e["cita_fatti"], e["record_esito"]) for e in els] == [
        ("provato", ["S1"], "provato"), ("contestato", ["S2", "S3"], "da_provare"), ("manca", [], "da_provare")]
    assert all(e["origine"] == LE.ORIGIN for e in els) and els[0]["elemento"] == "il contratto"
    assert got["bad_fact_ids"] == ["S9"] and got["changed"] == 1      # E2 da provare -> contestato
    assert got["elements"]["902 c.c."][0]["esito"] == "manca"


@pytest.mark.parametrize("reply,error", [
    ("Ecco: " + json.dumps(GOOD), "non è un JSON"),
    # 79.19.39.3 addendum (row 196): malformed only when no candidate is read, the first defect the message
    (json.dumps([{**GOOD[0], "elementi": [{"nome": "E1", "stato": "forse", "fatti": []}]}]), "stato"),
    (json.dumps([GOOD[0], {**GOOD[0], "elementi": GOOD[0]["elementi"][:1]}]), "ripetuto con un'altra lettura"),
    # 79.19.39.3: an id naming no candidate is dropped, the real ones read (tests/test_v79_19_39_3.py)
    (json.dumps([{**GOOD[0], "id": "C9"}]), "nessun candidato letto"),
    (json.dumps({"id": "C1"}), "senza «elementi»"),        # row 196: an object alone is a reply (was «non è un array»)
    ("[]", "nessun candidato letto"),
])
def test_a_reply_with_no_candidate_read_is_malformed(reply, error):
    inp = _inp()
    lines = LE.candidate_lines(inp, _cands(inp))
    with pytest.raises(ValueError, match=error):
        LE.parse_reply(reply, lines, ["S1", "S2", "S3"])


@pytest.mark.parametrize("first,error", [          # row 196: a defect of C1 drops C1 only, C2 is read
    ({**GOOD[0], "elementi": [{"nome": "E1", "stato": "forse", "fatti": []}]}, "stato"),
    ({**GOOD[0], "elementi": [{"nome": "E1", "stato": "provato", "fatti": ["S9"]}] + GOOD[0]["elementi"][1:]},
     "senza un fatto del caso"),
    ({**GOOD[0], "elementi": {"E1": "provato"}}, "senza «elementi»"),
    ({**GOOD[0], "elementi": [{"nome": "E7", "stato": "manca", "fatti": []}]}, "elemento sconosciuto"),
])
def test_a_defect_drops_its_candidate_only(first, error):
    inp = _inp()
    lines = LE.candidate_lines(inp, _cands(inp))
    got = LE.parse_reply(json.dumps([first, GOOD[1]]), lines, ["S1", "S2", "S3"])
    assert list(got["read"]) == ["C2"] and got["missing"] == ["C1"] and error in got["dropped"]["C1"]
    assert got["bad_fact_ids"] == []                # a dropped candidate's ids are not counted


def test_a_fenced_reply_is_read():
    inp = _inp()
    lines = LE.candidate_lines(inp, _cands(inp))
    got = LE.parse_reply("```json\n" + json.dumps(GOOD) + "\n```", lines, ["S1", "S2", "S3"])
    assert got["read"]["C1"]["E2"] == {"stato": "contestato", "fatti": ["S2", "S3"]}


def test_one_retry_then_the_records_stand():
    inp = _inp()
    call, seen = _per_candidate(C1=["non so", json.dumps([GOOD[0]])], C2=[json.dumps([GOOD[1]])])
    got = LE.run(inp, _cands(inp), call=call)
    assert got["status"] == "ok" and len(seen) == 3        # 79.19.39.3: each candidate's call its own retry
    assert [(c["id"], c["attempt"], c["status"]) for c in got["calls"]] == [
        ("C1", 1, "malformed"), ("C1", 2, "ok"), ("C2", 1, "ok")]
    call, seen = _replies("non so")
    got = LE.run(inp, _cands(inp), call=call)
    assert got["status"] == "malformed" and len(seen) == 4 and got["elements"] == {}
    assert got["error"].startswith("C1: ") and "; C2: " in got["error"]


def test_the_budget_is_at_most_twenty_seconds_and_none_left_calls_nothing():
    inp = _inp()
    call, seen = _replies(json.dumps(GOOD))
    assert LE.run(inp, _cands(inp), call=call, budget=300)["budget_s"] == 20.0
    got = LE.run(inp, _cands(inp), call=call, budget=0)
    assert got["status"] == "timeout" and len(seen) == 2                # the first run's calls only (one a candidate)
    assert LE.run(inp, [], call=call)["status"] == "no_input" and len(seen) == 2


def test_the_line_step_runs_it_with_its_own_call_inside_the_reserve():
    inp = _inp()
    roles = json.dumps([{"id": "C1", "ruolo": "linea", "perché": "Il debitore non ha pagato."},
                        {"id": "C2", "ruolo": "subordinata", "perché": "Il danno resta."}])
    call, seen = _replies(roles)
    el_call, el_seen = _per_candidate(C1=[json.dumps([GOOD[0]])], C2=[json.dumps([GOOD[1]])])
    res = L.analyse(inp, call=call, elements_call=el_call)
    assert len(seen) == 1 and len(el_seen) == 2 and res["counters"]["analysis_calls"] == 1 and len(res["calls"]) == 1
    assert res["line_step"]["elements"]["status"] == "ok" and res["line_step"]["elements"]["changed"] == 1
    assert res["analysis"][LE.ANALYSIS_KEY]["901 c.c."][1]["esito"] == "contestato"
    assert [e["esito"] for e in res["analysis"]["elementi"]["901 c.c."]] == ["provato", "da_provare", "da_provare"]
    late = L.analyse(inp, call=call, started=time.time() - L.reserve_s() + 3, elements_call=el_call)
    assert late["line_step"]["elements"]["budget_s"] <= 3.0


def test_the_records_stand_when_the_call_fails_or_the_switch_is_off(monkeypatch):
    inp = _inp()
    roles = json.dumps([{"id": "C1", "ruolo": "linea", "perché": "Il debitore non ha pagato."}])
    call, _ = _replies(roles)
    res = L.analyse(inp, call=call)                 # the default call (conftest refuses it): failed twice
    assert res["line_step"]["elements"]["status"] == "failed" and LE.ANALYSIS_KEY not in res["analysis"]
    monkeypatch.setenv("LINE_ELEMENTS", "false")
    el_call, el_seen = _replies(json.dumps(GOOD))
    res = L.analyse(inp, call=call, elements_call=el_call)
    assert res["line_step"]["elements"] == {} and el_seen == [] and LE.ANALYSIS_KEY not in res["analysis"]


def test_the_writer_prints_the_called_elements_with_the_facts_quoted(monkeypatch):
    inp = _inp()
    call, _ = _replies(json.dumps(GOOD))
    analysis = _analysis(inp)
    analysis[LE.ANALYSIS_KEY] = LE.run(inp, _cands(inp), call=call)["elements"]
    verified = {"analysis": analysis, "sentences": {s["id"]: s["text"] for s in inp["sentences"]}}
    lines = O.element_lines(verified, "901 c.c.")
    assert lines == ["- il contratto: provato (fatti del caso: «Le parti hanno firmato il contratto.»)",
                     "- l'inadempimento: contestato (fatti del caso: «Il debitore non ha pagato tre rate.»; «Il "
                     "debitore dice di aver pagato.»)",
                     "- la gravità: manca nei fatti (da provare)"]
    assert O.called_elements(verified, "901 c.c.") is not None
    block = O.article_block({"label": "901 c.c.", "text": "Testo.", "elements": lines, "elements_called": True})
    assert f"{O.ELEMENTS_LINE_LEAD}:\n- il contratto" in block
    monkeypatch.setenv("LINE_ELEMENTS", "false")                # off: the records' verdicts
    assert O.called_elements(verified, "901 c.c.") is None
    assert O.element_lines(verified, "901 c.c.")[1] == "- l'inadempimento: da provare"
