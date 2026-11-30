"""v79.19.16, on v79.19.15: (1) the quesiti verifier -- a model quesito that is a piece of one compound question of the
text is verified as that whole question (the pieces its sub-questions, for the answers section); the rules' quesiti
only when no model quesito is verified; (2) the grader's scale (3 «decide una questione posta dal caso o è
l'addebito/la pretesa stessa», 2 «serve ad argomentare una linea», 1 «contesto») and one re-ask on the grade-3 set with
the case sentence cited by S-id -- a 3 that cites none becomes 2. Synthetic fixtures only (invented names and facts,
archive names); no model, no database.
"""

import json
import os
import re
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402

from src.rag import case_frame as cf, defensive_generation as dg, intake, interactive_flow as flow  # noqa: E402
from src.rag import lawyer_method as lm  # noqa: E402

CONDO = ("Sono proprietaria di un appartamento nel condominio di via dei Tigli 4. All'assemblea del 6 ottobre 2026, "
         "a cui non ho partecipato, sono stati approvati lavori straordinari al tetto per 120.000 euro. "
         "Posso impugnare la delibera, entro quale termine e davanti a chi?")
WHOLE = "Posso impugnare la delibera, entro quale termine e davanti a chi?"
PIECES = ["Posso impugnare la delibera?", "Entro quale termine?", "Davanti a chi?"]


def _frame(quesiti, text=CONDO):
    rep = cf._Report(text)
    cf._verify_quesiti(rep, quesiti)
    return rep


# --- (1) the quesiti verifier ---------------------------------------------------------------------------------------------

def test_the_pieces_of_one_compound_question_are_verified_as_that_question_and_kept_as_its_sub_questions():
    rep = _frame(PIECES)
    assert rep.frame["quesiti"] == [WHOLE]
    assert rep.frame["sottoquesiti"] == {WHOLE: PIECES}
    assert "quesiti" not in rep.unverified and rep.counters["frame_quesiti_from_pieces"] == 3
    whole = _frame([WHOLE])                       # the whole question as before: no sub-questions
    assert whole.frame["quesiti"] == [WHOLE] and "sottoquesiti" not in whole.frame


def test_a_question_cut_short_or_a_piece_of_two_questions_is_still_dropped():
    text = ("Assisto Alfa. Quali reati sono configurabili a carico di Rossi se il pagamento è avvenuto dopo la diffida? "
            "Redigi un parere: come può Alfa recuperare il credito?")
    cut = _frame(["Quali reati sono configurabili a carico di Rossi"], text)      # one part: never a piece
    assert cut.frame["quesiti"] == [] and cut.unverified["quesiti"][0].startswith("non è una domanda intera")
    two = ("Il conduttore non paga. Posso chiedere lo sfratto, entro quale termine? "
           "Posso chiedere i danni, entro quale termine?")
    rep = _frame(["entro quale termine"], two)
    assert rep.frame["quesiti"] == [] and "quesiti" in rep.unverified           # in two different questions
    assert cf.question_parts(WHOLE) == ["Posso impugnare la delibera", "Posso impugnare la delibera, entro quale termine",
                                        "entro quale termine", "entro quale termine e davanti a chi", "davanti a chi"]


def test_with_no_model_quesito_verified_the_rules_quesiti_and_never_mixed(monkeypatch):
    monkeypatch.setattr(cf, "_log", lambda *a, **k: None)
    reply = {"quesiti": ["Posso fare causa al condominio?"]}                      # not in the text: fails
    res = cf.read(CONDO, call=lambda m, k: json.dumps(reply), fallback={"quesiti": intake.questions(CONDO)})
    assert res["status"] == cf.OK and res["frame"]["quesiti"] == [WHOLE]
    assert res["from_rules"] == ["quesiti"] and res["counters"]["frame_quesiti_from_rules"] == 1
    assert "quesiti" in res["verified"] and "quesiti" not in res["fallback"]
    assert res["unverified"]["quesiti"][0].startswith("domanda non nel testo")     # the model's failure still logged
    ok = cf.read(CONDO, call=lambda m, k: json.dumps({"quesiti": PIECES[1:]}),
                 fallback={"quesiti": ["Chi paga i lavori del tetto?"]})
    assert ok["frame"]["quesiti"] == [WHOLE] and ok["from_rules"] == []            # a verified one: the rules unused
    assert ok["frame"]["sottoquesiti"] == {WHOLE: PIECES[1:]}
    none = cf.read(CONDO, call=lambda m, k: json.dumps({"quesiti": []}), fallback={})
    assert none["frame"]["quesiti"] == [] and none["from_rules"] == []


def test_the_sub_questions_reach_intake_and_the_answers_section(monkeypatch):
    monkeypatch.setattr(cf, "_log", lambda *a, **k: None)
    res = cf.read(CONDO, call=lambda m, k: json.dumps({"quesiti": PIECES}))
    view = cf.intake_view(res)
    assert view["questions"] == [WHOLE] and view["sub_questions"] == {WHOLE: PIECES}
    assert cf.sub_questions({"frame": {"quesiti": [WHOLE]}}) == {}
    assert lm.pieces_of(WHOLE, view["sub_questions"]) == PIECES and lm.pieces_of("Chi paga?", view["sub_questions"]) == []
    procedure = ("L'impugnazione della delibera si propone davanti al tribunale del luogo del condominio. "
                 "Il termine è di trenta giorni dalla comunicazione della delibera per l'assente.")
    strategy = ["La linea principale è: la delibera è annullabile."]
    got = lm.piece_answers(["Ha senso agire?", "Entro quale termine?", "Davanti a chi?"], procedure, strategy)
    assert got[0] == strategy[0]                                                    # a piece that is no procedure
    assert any("trenta giorni" in x for x in got) and any("tribunale" in x for x in got)
    assert len(got) == len(set(got))


def test_the_answers_block_answers_a_compound_question_piece_by_piece():
    ctx = {"asked": [WHOLE], "sub_questions": {WHOLE: ["Ha senso agire?", "Entro quale termine?"]}, "case": CONDO}
    procedure = "Il termine è di trenta giorni dalla comunicazione della delibera per l'assente."
    sols = [{"tesi": "la delibera è annullabile"}]
    block, _ = lm.answers_block(ctx, [], procedure, sols, 0, {"esito": lm.FAVOREVOLE, "why": "il vizio è provato"},
                                "Bianca Neri", lambda x: x, log=(log := {}))
    assert log["answers"] == ["sotto-quesiti"]
    assert "trenta giorni" in block and "esito probabile" in block     # the term piece from §8, the other from the
    #                                                                     selection (its main line: «v. §1»'s rule)


# --- (2) the grader's scale and the grade-3 re-ask ---------------------------------------------------------------------

def test_the_scale_names_the_three_grades_as_the_brief_does():
    system = dg._GRADED_SYSTEM
    assert "- 3: decide una questione posta dal caso o è l'addebito/la pretesa stessa;" in system
    assert "- 2: serve ad argomentare una linea;" in system and "- 1: contesto" in system
    assert "questione centrale, quella da cui dipende l'esito" not in system
    assert "- 3: decide una questione posta dal caso" in dg._graded_system(evidence=True)       # the evidence variant


CASE = ("Tizio possiede il fondo da venticinque anni, in modo pacifico e pubblico. Caio rivendica il fondo davanti "
        "al tribunale. Chi è proprietario del fondo?")


def test_case_sentences_are_numbered_from_s1():
    got = dg.case_sentences(CASE)
    assert got[0] == ("S1", "Tizio possiede il fondo da venticinque anni, in modo pacifico e pubblico.")
    assert [sid for sid, _ in got] == ["S1", "S2", "S3"]


class Model:
    """The graded call and the re-ask: grades per label on the graded prompt; on the re-ask, the S-id per label (None:
    «frase» null; "S99": a sentence the case does not hold; absent: left out of the reply)."""

    def __init__(self, grades, cites, fail_reask=False, cut=False):
        self.grades, self.cites, self.fail_reask, self.cut, self.calls = grades, cites, fail_reask, cut, []

    def __call__(self, messages, max_tokens=None, temperature=None, **kwargs):
        system, human = messages[0].content, messages[-1].content
        sent = re.findall(r"^\[(A\d+)\] (.+)$", human, re.MULTILINE)
        if system == dg._GRADE3_SYSTEM:
            self.calls.append(("reask", [label for _, label in sent], human))
            if self.fail_reask:
                raise RuntimeError("upstream timeout")
            items = [{"a": key, "frase": self.cites[label], "questione": "x"} for key, label in sent
                     if label in self.cites]
            reply = json.dumps(items)
            return reply[:-1] if self.cut else reply
        self.calls.append(("grade", [label for _, label in sent], human))
        return json.dumps([{"a": key, "voto": self.grades.get(label, 1), "questione": "q", "perche": "x"}
                           for key, label in sent])


def _row(number, text, **tags):
    return {"d": {"id": "doc-c.c.", "name": "Codice Civile 2026"},
            "s": {"name": f"{number}.0.0", "plain_text": text, "titolo_articolo": ""},
            "_article": (number, "c.c."), **tags}


POOL = [_row("1158", "La proprietà dei beni immobili si acquista in virtù del possesso continuato per venti anni."),
        _row("948", "Il proprietario può rivendicare la cosa da chiunque la possiede o detiene."),
        _row("1140", "Il possesso è il potere sulla cosa che si manifesta in un'attività."),
        _row("832", "Il proprietario ha diritto di godere e disporre delle cose in modo pieno ed esclusivo.")]


@pytest.fixture
def graded(monkeypatch):
    monkeypatch.setenv("CHECK_GRADED_ENABLED", "true")
    for name in ("GRADER_EVIDENCE_ENABLED", "GRADE_ALL_PROMPT", "GRADER_VOTE", "GRADE3_CITED"):
        monkeypatch.delenv(name, raising=False)
    events = []
    monkeypatch.setattr(dg, "vlog", lambda event, data=None, *a, **k: events.append((event, data)))
    return events


def test_a_3_with_a_case_sentence_stays_a_3_one_with_none_becomes_2(monkeypatch, graded):
    model = Model({"1158 c.c.": 3, "948 c.c.": 3, "832 c.c.": 3, "1140 c.c.": 1},
                  {"1158 c.c.": "S1", "948 c.c.": None, "832 c.c.": "S99"})
    monkeypatch.setattr(dg, "_call_chat", model)
    limits = {"graded": True}
    with dg.grading_limits(limits):
        rows = {r["_article"][0]: r for r in dg._filter_applicable_articles(CASE, "", POOL, {})}
    assert rows["1158"]["_grade"] == 3 and rows["948"]["_grade"] == 2 and rows["832"]["_grade"] == 2
    assert rows["1140"]["_grade"] == 1
    reask = [c for c in model.calls if c[0] == "reask"]
    assert len(reask) == 1 and sorted(reask[0][1]) == ["1158 c.c.", "832 c.c.", "948 c.c."]   # the 3s only, once
    assert "S1 Tizio possiede il fondo" in reask[0][2] and "S3 Chi è proprietario del fondo?" in reask[0][2]
    [log] = [d for e, d in graded if e == "grade3_cited"]
    assert log["kept"] == ["1158 c.c."] and sorted(log["to_2"]) == ["832 c.c.", "948 c.c."]
    assert limits["grade3_cited"][0]["asked"] == 3
    assert limits["grades_all"]["948 c.c."] == 2 and limits["grades_all"]["1158 c.c."] == 3   # after the re-ask
    applic = [d for e, d in graded if e == "case_analysis_applicability"][-1]
    assert applic["grades"]["948 c.c."] == 2


def test_a_failed_or_cut_re_ask_keeps_the_3s_and_the_switch_turns_it_off(monkeypatch, graded):
    grades = {"1158 c.c.": 3, "948 c.c.": 3}
    model = Model(grades, {}, fail_reask=True)
    monkeypatch.setattr(dg, "_call_chat", model)
    rows = {r["_article"][0]: r for r in dg._filter_applicable_articles(CASE, "", POOL, {})}
    assert rows["1158"]["_grade"] == 3 and rows["948"]["_grade"] == 3                  # the call failed: kept
    [log] = [d for e, d in graded if e == "grade3_cited"]
    assert log["errors"] and sorted(log["unanswered"]) == ["1158 c.c.", "948 c.c."]
    cut = Model(grades, {"1158 c.c.": "S2"}, cut=True)                                  # 948 never reached
    monkeypatch.setattr(dg, "_call_chat", cut)
    rows = {r["_article"][0]: r for r in dg._filter_applicable_articles(CASE, "", POOL, {})}
    assert rows["948"]["_grade"] == 3
    monkeypatch.setenv("GRADE3_CITED", "false")
    off = Model(grades, {})
    monkeypatch.setattr(dg, "_call_chat", off)
    rows = {r["_article"][0]: r for r in dg._filter_applicable_articles(CASE, "", POOL, {})}
    assert rows["948"]["_grade"] == 3 and [c[0] for c in off.calls] == ["grade"]


def test_round_1_keeps_every_grade_and_the_re_ask_log_and_the_recall_stores_them():
    merged = flow.grade3_cited_log([{"asked": 3, "kept": ["1158 c.c."], "to_2": ["948 c.c.", "832 c.c."], "calls": 1,
                                     "s": 1.5}, {"asked": 1, "kept": [], "to_2": ["52 c.p."], "calls": 1, "s": 0.5}])
    assert merged["asked"] == 4 and merged["to_2"] == ["948 c.c.", "832 c.c.", "52 c.p."] and merged["s"] == 2.0
    assert flow.grade3_cited_log(None)["asked"] == 0
    import retrieval_recall as R
    state = {"round1_graded": {"948 c.c.": 2}, "grade3_cited": merged}
    view = R.round1_view(state)
    assert view["graded"] == {"948 c.c.": 2} and view["grade3_cited"]["asked"] == 4


# --- (1) the sub-questions in the writer's message -------------------------------------------------------------------------

def test_the_writers_message_carries_the_questions_line_under_the_case_text():
    from src.rag import opinion_writer as O
    state = {"records": {}, "intake": {"questions": [WHOLE, "Chi paga i lavori?"], "sub_questions": {WHOLE: PIECES}}}
    line = O.questions_line(state)
    assert line == ("Domande poste: Posso impugnare la delibera, entro quale termine e davanti a chi? (a) Posso "
                    "impugnare la delibera? (b) Entro quale termine? (c) Davanti a chi? Chi paga i lavori?")
    seen = {}

    def call(messages, max_tokens):
        seen["human"] = messages[1].content
        return "Parere."
    O.write(state, None, [], CONDO, "", call=call)
    assert seen["human"].startswith(f"CASO:\n{CONDO}\n{line}")
    assert O.questions_line({"intake": {"questions": [WHOLE], "sub_questions": {}}}) == ""      # no pieces: no line
    assert O.human_message(CONDO, [], "") == f"CASO:\n{CONDO}"                                  # as 79.19.15's
