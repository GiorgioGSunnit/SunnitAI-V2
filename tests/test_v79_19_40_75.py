"""79.19.40.75: three defects of .74, procedural questions, several typed articles -- the stance asked about the dispute
as a whole and refused against the verified role (CLIENT_STANCE), the client shown by a request asking for a party's
defence and «non accertato» only after the question (CLIENT_LINE), the plan's notes given as notes and taken out of the
opinion when copied (PLAN_NOTES_HIDDEN), a procedural question with its procedural articles and a typed procedural
article out of the outcomes (PLAN_QUESTIONS), several chosen articles read with the line (LINE_CHOICE). Invented articles
(9100-9104 c.c., 9200-9201 c.p., 9300-9303 c.p.c., 9400 c.p.p.), names and facts only; every call a stub."""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from src.rag import case_frame  # noqa: E402
from src.rag import client_line as CL  # noqa: E402
from src.rag import client_stance as ST  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_choice as LC  # noqa: E402
from src.rag import plan_notes as PN  # noqa: E402
from src.rag import plan_questions as PQ  # noqa: E402
from src.rag import verbose_logger  # noqa: E402
from src.rag import writer_plan as WP  # noqa: E402

import test_v79_19_40_69 as T69  # noqa: E402
import test_v79_19_40_72 as T72  # noqa: E402
import test_v79_19_40_74 as T74  # noqa: E402


@pytest.fixture(autouse=True)
def frame_on(monkeypatch):
    monkeypatch.setattr(case_frame, "enabled", lambda: True)


@pytest.fixture
def logs(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: got.append((event, data)))
    return got


# --- 1. CLIENT_STANCE: the dispute as a whole; against the verified role, no stance ------------------------------------

def test_1_the_question_is_about_the_dispute_as_a_whole():
    for prompt in (ST.PROMPT_NUMBERS, ST.PROMPT_QUOTE):
        assert "controversia nel suo insieme" in prompt and "avere perso un grado" in prompt
        assert "ricorso" in prompt and "posizione_cliente" in prompt


def _roled(role, valore, dal=None):
    st = T74._stance_state(valore=valore)
    st["frame"]["frame"]["ruolo"] = {"valore": role, "intake": role, **({"dal_ruolo": dal} if dal else {})}
    return st


@pytest.mark.parametrize("role, valore", [("ricorrente", "resiste"), ("attore", "resiste"),
                                          ("persona_offesa", "resiste"), ("convenuto", "propone"),
                                          ("imputato/indagato", "propone"), ("resistente", "propone")])
def test_1_a_verified_answer_against_the_verified_role_is_no_stance(T74_stance_on, role, valore):
    st = _roled(role, valore)
    assert ST.verified(st) is None
    plan = WP._stance(T74._plan(), st)
    assert not any(ST.PLAN_KEY in o for o in plan["outcomes"])
    assert ST.header(st) == ST.HEADER_NONE.format(client="Tizio Neri")
    assert ST.requirement_rule(st) == ST.RULE_NO_STANCE


@pytest.mark.parametrize("role, valore", [("ricorrente", "propone"), ("convenuto", "resiste"),
                                          ("sconosciuto", "resiste")])
def test_1_an_answer_the_role_agrees_with_stands(T74_stance_on, role, valore):
    st = _roled(role, valore)
    assert ST.verified(st)["valore"] == valore
    assert ST.header(st) == (ST.HEADER_ADVANCES if valore == ST.ADVANCES else ST.HEADER_RESISTS).format(
        client="Tizio Neri")


def test_1_the_role_as_the_text_gave_it_decides(T74_stance_on):
    # a role moved to the rite's role of its side keeps that side; «dal_ruolo» is read first
    assert ST.verified(_roled("attore", "resiste", dal="ricorrente")) is None
    assert ST.verified(_roled("convenuto", "resiste", dal="resistente"))["valore"] == ST.RESISTS


def test_1_the_conflict_logged_at_the_frame_read(T74_stance_on, logs):
    result = {"frame": {"ruolo": {"valore": "ricorrente", "intake": "attore"}}}
    ST.on_read(result, {ST.FIELD: {"valore": "resiste", "frasi": ["S3"]}}, T74.CASE5, T74._sents())
    assert result[ST.KEY][ST.CONFLICT_KEY] == {"valore": ST.RESISTS, "ruolo": "ricorrente", "lato": "victim"}
    assert (ST.CONFLICT_EVENT, {"where": "frame", "valore": ST.RESISTS, "ruolo": "ricorrente", "lato": "victim"}) in logs
    agree = {"frame": {"ruolo": {"valore": "convenuto"}}}
    ST.on_read(agree, {ST.FIELD: {"valore": "resiste", "frasi": ["S3"]}}, T74.CASE5, T74._sents())
    assert ST.CONFLICT_KEY not in agree[ST.KEY]


@pytest.fixture
def T74_stance_on(monkeypatch):
    monkeypatch.setenv("CLIENT_LINE", "true")
    monkeypatch.setenv("CLIENT_STANCE", "true")


def test_1_off_nothing_asked(monkeypatch):
    assert ST.prompt_addition(True) == "" and ST.prompt_addition(False) == ""


# --- 2. CLIENT_LINE: the request names the defended party; «non accertato» only after the question --------------------

P1 = "Ugo Ferri impugna davanti al giudice la delibera del Comune di Zeta che vincola i suoi terreni."   # invented
P2 = "Il Comune di Zeta riceve la notifica del ricorso e si costituisce."                                # invented
P3 = "Il candidato illustri la possibile linea difensiva del Comune."                                    # invented


def _cstate(request=P3, parti=None, facts=None, monkeypatch=None):
    text = f"{P1} {P2} {request}"
    parti = parti if parti is not None else [{"nome": "Ugo Ferri", "lato": "cliente"},
                                             {"nome": "Comune di Zeta", "lato": "controparte"}]
    st = {"text": text, "request": "", "mode": "single_shot",
          "sentences": [{"id": "S1", "text": P1}, {"id": "S2", "text": P2}, {"id": "S3", "text": request}],
          "frame": {"frame": {"cliente": None, "ruolo": None, "parti": parti}, case_frame.SETTLED: True}}
    if monkeypatch is not None:
        monkeypatch.setattr(flow, "_facts", lambda analysis: facts or {"parties": []})
    return st


@pytest.fixture
def line_on(monkeypatch):
    monkeypatch.setenv("CLIENT_LINE", "true")


def test_2_the_request_asking_the_defence_of_a_party_shows_the_client(line_on, monkeypatch):
    st = _cstate(monkeypatch=monkeypatch)
    rec = CL.check(st)
    assert rec["passed"] and rec["nome"] == "Comune di Zeta" and rec["rule"] == CL.RULE_REQUEST
    assert rec["frase"] == P3 and rec["sid"] == "S3" and rec["why_before"] == CL.WHY_NO_CLIENT
    assert CL.writer_line(st) == f"ASSISTITO: Comune di Zeta — dal caso: «{P3}»"


@pytest.mark.parametrize("asked", [
    "Il candidato illustri la tutela di Ugo Ferri.",
    "Il candidato esamini la posizione della Ugo Ferri srl.",
])
def test_2_by_name_or_by_its_first_word(line_on, monkeypatch, asked):
    parti = [{"nome": "Ugo Ferri", "lato": "cliente"}, {"nome": "Comune di Zeta", "lato": "controparte"}]
    st = _cstate(request=asked, parti=parti, monkeypatch=monkeypatch)
    rec = CL.check(st)
    assert rec["passed"] and rec["nome"] == "Ugo Ferri"


@pytest.mark.parametrize("asked", [
    "Il candidato illustri la posizione di Ugo Ferri e la difesa del Comune.",      # two parties
    "Il candidato illustri la linea difensiva della Regione.",                      # not a party of the case
    "Il candidato illustri la linea difensiva del ricorrente.",                     # a role, not a name
    "Il candidato illustri la difesa di Ugo Ferri contro il Comune di Zeta e la difesa del Comune.",
    "Il candidato rediga il parere.",                                               # no such words
])
def test_2_no_party_or_more_than_one_nothing_shown(line_on, monkeypatch, asked):
    st = _cstate(request=asked, monkeypatch=monkeypatch)
    rec = CL.check(st)
    assert not rec["passed"] and rec["why"] == CL.WHY_NO_CLIENT


def test_2_a_party_s_defence_in_the_facts_is_no_request(line_on, monkeypatch):
    st = _cstate(request="Il candidato rediga il parere.", monkeypatch=monkeypatch)
    st["text"] = f"{P1} La difesa del Comune è debole. Il candidato rediga il parere."
    assert not CL.check(st)["passed"]


def test_2_the_check_failing_the_question_goes_over_every_party(line_on, monkeypatch):
    facts = {"parties": [{"name": "Ugo Ferri", "role": "cliente, privato"},
                         {"name": "Comune di Zeta", "role": "pubblica amministrazione"},
                         {"name": "Tribunale di Zeta", "role": "autorità"}]}
    st = _cstate(request="Il candidato rediga il parere.", facts=facts, monkeypatch=monkeypatch)
    CL.check(st)
    q = CL._question(st)
    assert q and q["id"] == "parte_assistita" and q["names"] == ["Ugo Ferri", "Comune di Zeta"]
    one = _cstate(request="Il candidato rediga il parere.", parti=[{"nome": "Comune di Zeta", "lato": "controparte"}],
                  monkeypatch=monkeypatch)
    CL.check(one)
    assert CL._question(one)["names"] == ["Comune di Zeta"]          # one option is asked too


def test_2_asked_before_the_lines_and_never_non_accertato_unasked(line_on, monkeypatch, logs):
    monkeypatch.setenv("LINE_CHOICE", "true")
    st = _cstate(request="Il candidato rediga il parere.", monkeypatch=monkeypatch)
    assert CL.before_prepare(st, [1]) == ("", [])
    assert LC.record(st)["status"] == LC.STATUS_CLIENT
    fresh = _cstate(request="Il candidato rediga il parere.", monkeypatch=monkeypatch)
    CL.check(fresh)
    assert CL.writer_line(fresh) == ""
    assert (CL.EVENT, {"step": "writer_line_left_out", "why": CL.WHY_LEFT_OUT}) in logs
    fresh[CL.KEY]["how"] = CL.HOW_ASKED_UNSET
    assert CL.writer_line(fresh) == "ASSISTITO: non accertato"


def test_2_off_nothing_read(monkeypatch):
    st = _cstate(monkeypatch=monkeypatch)
    assert CL.writer_line(st) == ""


# --- 3. PLAN_NOTES_HIDDEN: notes, not sections; copied ones taken out ----------------------------------------------------

@pytest.fixture
def notes_on(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_NOTES_HIDDEN", "true")


def _nplan():
    return {"outcomes": [{"label": "linea principale", "lead": "9100 c.c.", ST.PLAN_KEY: ST.RESISTS_LINE,
                          "facts": [{"fact": "il depositario custodisce la cosa", "state": WP.MET, "sentence": "S1"},
                                    {"fact": "la cosa è perita", "state": WP.NOT_STATED, "sentence": ""}]}]}


def test_3_off_the_plan_as_on_74(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    block = WP.block(_nplan())
    assert ST.PLAN_PREFIX.format(line=ST.RESISTS_LINE) in block and "- fatti: il depositario" in block
    assert PN.RULE not in WP.rule(_nplan())
    text = "**Stato**: condizionato.\n**Base di fatto**:\n- S1."
    assert PN.remove(text) == (text, [])


def test_3_the_stance_and_the_requirements_a_note_and_the_rule_says_so(notes_on, monkeypatch):
    block = WP.block(_nplan())
    assert PN.stance_note(ST.RESISTS_LINE) in block and "chi invoca la norma:" not in block
    assert ("(Nota per te, da non riportare nel parere: i requisiti dell'articolo e i fatti del caso che li soddisfano "
            "— il depositario custodisce la cosa, accertato (S1); la cosa è perita, non indicato nel caso. Ragiona su "
            "ciascuno nel testo dell'esito.)") in block
    assert "- fatti:" not in block
    assert WP.rule(_nplan()).endswith(PN.RULE)
    monkeypatch.setenv("CLIENT_LINE", "true")
    monkeypatch.setenv("CLIENT_STANCE", "true")
    assert ST.requirement_rule(T74._stance_state()) == ST.RULE_NOTE


COPIED = "\n".join([
    "## ESITO 1 — linea principale — art. 9100 c.c.",
    "**Chi invoca la norma**: L’assistito invoca questa norma contro Banca Gamma: i requisiti vanno verificati sulla "
    "controparte e sui fatti; la prova spetta all’assistito, salvo che il testo dell’articolo la ponga a carico "
    "dell’altra parte.",
    "**Base di fatto**:",
    "- Il quadro è stato consegnato il 3 marzo 2030 (S1).",
    "**Stato:** condizionato; da accertare: la data della perdita.",
    "- passaggio dell'articolo indicato per il caso (frasi del caso: S2): «Il depositario custodisce la cosa.»",
    "### Base di fatto",
    "Questa norma è invocata contro l'assistito: la prova dei requisiti spetta a chi la invoca; l'assistito ne "
    "contesta i requisiti e oppone le eccezioni. Il depositario deve provare la causa non imputabile.",
    "Lo Stato: non c'entra.",
])


def test_3_copied_notes_taken_out_the_reasoning_kept(notes_on, logs):
    out, removed = PN.remove(COPIED)
    assert out.split("\n") == [
        "## ESITO 1 — linea principale — art. 9100 c.c.",
        "- Il quadro è stato consegnato il 3 marzo 2030 (S1).",
        "Condizionato; da accertare: la data della perdita.",
        "- «Il depositario custodisce la cosa.»",
        "Il depositario deve provare la causa non imputabile.",
        "Lo Stato: non c'entra.",
    ]
    assert [(r["kind"], r["label"]) for r in removed] == [
        (PN.KIND_LABEL, "Chi invoca la norma"), (PN.KIND_STANCE, ""), (PN.KIND_LABEL, "Base di fatto"),
        (PN.KIND_LABEL, "Stato"), (PN.KIND_LABEL, "passaggio dell'articolo indicato per il caso"),
        (PN.KIND_LABEL, "Base di fatto"), (PN.KIND_STANCE, "")]
    assert any(e == PN.EVENT and d["removed"] == removed for e, d in logs)


def test_3_the_writer_path_takes_them_out(notes_on, monkeypatch, logs):
    monkeypatch.setattr(T69.O, "material", lambda st, v: {"lines": ["9100 c.c."], "general_part": [],
                                                          "grade3": ["9101 c.c."], "grade2": [], "grade2_why": {},
                                                          "grade2_withheld": []})
    prose = ("## ESITO 1 — linea principale — art. 9100 c.c.\n**Stato**: condizionato; il depositario risponde "
             "(art. 9100 c.c.).")
    out, _ = T69._write(copy.deepcopy(T69._state()), prose=prose)
    assert "**Stato**" not in str(out) and "Condizionato; il depositario risponde" in str(out)


# --- 4. PLAN_QUESTIONS: procedural questions; a typed procedural article is no outcome ----------------------------------

@pytest.mark.parametrize("part, procedural", [
    ("soffermandosi sulle modalità di presentazione del gravame e sui termini per l'impugnazione", True),
    ("valuti l'eventuale ricorso in Cassazione", True),
    ("quale giudice ha giurisdizione sulla domanda", True),
    ("entro quale termine proporre opposizione al decreto", True),
    ("se chiedere un provvedimento d'urgenza", True),
    ("valuti la sospensione condizionale della pena", False),
    ("la responsabilità per il sequestro di persona", False),
    ("individui la disciplina applicabile al deposito", False),
])
def test_4_which_parts_are_procedural(part, procedural):
    assert PQ.procedural_part(part) is procedural


QP = "Il collega illustri i termini per l'impugnazione della sentenza e la qualificazione del fatto."     # invented


def _pstate():
    st = T69._state()
    st["intake"] = {"questions": [QP]}
    st["records"].update({
        "9300 c.p.c.": {"grade": 2, "issue": "Notificazione dell'atto"},
        "9301 c.p.c.": {"grade": 3, "issue": "Forma dell'appello"},
        "9302 c.p.c.": {"grade": 3, "issue": "Termini per l'impugnazione della sentenza"},
        "9303 c.p.c.": {"grade": 2, "issue": "Sospensione"},
        "9400 c.p.p.": {"grade": 3, "issue": "Ricorso", "dropped": True},
        "9104 c.c.": {"grade": 3, "issue": "Termini per l'impugnazione della sentenza"}})
    st["applicability"]["verdicts"]["9300 c.p.c."] = {"fit": "si", "state": "verified"}
    st["applicability"]["verdicts"]["9303 c.p.c."] = {"fit": "si", "state": "verified_weak"}
    st["retrieved"] = ["9301 c.p.c.", "9300 c.p.c.", "9302 c.p.c.", "9100 c.c."]
    return st


@pytest.fixture
def questions_on(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_QUESTIONS", "true")


def test_4_the_procedural_articles_tied_then_grade_3_then_a_verified_si(questions_on):
    st = _pstate()
    tied = [{"article": "9302 c.p.c.", "how": PQ.HOW_ISSUE, "issue": "x", "rank": 3},
            {"article": "9104 c.c.", "how": PQ.HOW_ISSUE, "issue": "y", "rank": None}]
    got = PQ.procedural_articles(st, tied)
    assert [x["article"] for x in got] == ["9302 c.p.c.", "9301 c.p.c.", "9300 c.p.c."]
    assert [x["how"] for x in got] == [PQ.HOW_ISSUE, PQ.HOW_PROC_GRADE3, PQ.HOW_PROC_SI]


def test_4_at_most_five(questions_on):
    st = _pstate()
    for i in range(10):
        st["records"][f"93{10 + i} c.p.c."] = {"grade": 3, "issue": "Altro"}
    assert len(PQ.procedural_articles(st, [])) == PQ.PROCEDURAL_MAX


def test_4_a_procedural_question_an_entry_never_answered_by_the_outcomes(questions_on, logs):
    plan = {"outcomes": [{"lead": "9100 c.c.", "label": "linea principale", "facts": []}]}
    PQ.attach(plan, _pstate())
    e = PQ.entries(plan)[0]
    assert e["procedural"] and e["articles"][:3] == ["9302 c.p.c.", "9301 c.p.c.", "9300 c.p.c."]
    assert "9104 c.c." not in e["articles"]
    block = "\n\n".join(PQ.block_parts(plan))
    assert PQ.BLOCK_PROCEDURAL in block and PQ.BLOCK_SHELF not in block
    assert PQ.RULE_PROCEDURAL in PQ.rule(plan)
    assert next(d for ev, d in logs if ev == PQ.EVENT)["questions"][0]["procedural"] is True


def test_4_no_procedural_article_the_shelf_and_the_missing_rule(questions_on):
    st = _pstate()
    st["records"] = {k: v for k, v in st["records"].items() if not PQ.procedural_article(k)}
    plan = {"outcomes": [{"lead": "9100 c.c.", "label": "linea principale", "facts": []}]}
    PQ.attach(plan, st)                 # the substantive article the issue ties stands in
    assert PQ.entries(plan)[0]["articles"] == ["9104 c.c."]
    del st["records"]["9104 c.c."]
    plan = {"outcomes": [{"lead": "9100 c.c.", "label": "linea principale", "facts": []}]}
    PQ.attach(plan, st)
    block = "\n\n".join(PQ.block_parts(plan))
    assert PQ.entries(plan)[0]["articles"] == []
    assert PQ.BLOCK_SHELF in block and PQ.BLOCK_PROCEDURAL_NONE in block


def test_4_off_the_question_as_on_74(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    plan = {"outcomes": [{"lead": "9100 c.c.", "label": "linea principale", "facts": []}]}
    PQ.attach(plan, _pstate())
    assert PQ.entries(plan) == []


@pytest.fixture
def chosen_q(monkeypatch):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv("PLAN_QUESTIONS", "true")


def test_4_a_typed_procedural_article_its_own_section_not_an_outcome(chosen_q, logs):
    st = T72._chosen(T69._state(), ["9100 c.c.", "9300 c.p.c."])
    plan = WP.build(st, T72._verified(), [])
    assert [o["lead"] for o in plan["outcomes"]] == ["9100 c.c."] and plan["typed_procedural"] == ["9300 c.p.c."]
    assert plan["chosen"] == ["9100 c.c."] and plan["line"] == "9100 c.c."
    PQ.attach(plan, st)
    e = PQ.entries(plan)[-1]
    assert e["typed"] and e["n"] == PQ.TYPED_N and e["articles"] == ["9300 c.p.c."]
    block = WP.block(plan)
    assert PQ.TYPED_TITLE in block and "ESITO 2" not in block
    assert PQ.RULE_TYPED in WP.rule(plan)
    given = PQ.into_material({}, plan, [])
    assert PQ.status("9300 c.p.c.", given) == PQ.TYPED_STATUS
    assert PQ.answered("## " + PQ.TYPED_TITLE + "\n\nL'opposizione si propone (art. 9300 c.p.c.).", e)
    assert PQ.reask([e], True).startswith("Nella stesura precedente manca la risposta a: " + PQ.TYPED_TITLE)


def test_4_a_typed_procedural_article_joins_the_procedural_question(chosen_q):
    st = T72._chosen(_pstate(), ["9100 c.c.", "9303 c.p.c."])
    plan = WP.build(st, T72._verified(), [])
    PQ.attach(plan, st)
    e = next(x for x in PQ.entries(plan) if x.get("procedural"))
    assert not e.get("typed") and e["articles"][0] == "9303 c.p.c." and "9302 c.p.c." in e["articles"]
    assert not any(x.get("typed") for x in PQ.entries(plan))


def test_4_every_typed_article_procedural_they_stay_outcomes(chosen_q, logs):
    st = T72._chosen(T69._state(), ["9300 c.p.c.", "9301 c.p.c."])
    plan = WP.build(st, T72._verified(), [])
    assert [o["lead"] for o in plan["outcomes"]] == ["9300 c.p.c.", "9301 c.p.c."] and "typed_procedural" not in plan
    assert (WP.CHOSEN_EVENT, {"typed_procedural": ["9300 c.p.c.", "9301 c.p.c."], "kept_as_outcomes": True,
                              "why": WP.TYPED_ALL_WHY}) in logs


def test_4_without_plan_questions_the_typed_article_an_outcome_as_on_74(monkeypatch):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("WRITER_PLAN", "true")
    st = T72._chosen(T69._state(), ["9100 c.c.", "9300 c.p.c."])
    plan = WP.build(st, T72._verified(), [])
    assert [o["lead"] for o in plan["outcomes"]] == ["9100 c.c.", "9300 c.p.c."]


# --- 5. LINE_CHOICE: several chosen articles read with the line ----------------------------------------------------------

def test_5_the_others_subordinate_read_with_the_line(monkeypatch):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("WRITER_PLAN", "true")
    st = T72._chosen(T69._state(), ["9102 c.c.", "9101 c.c."])
    plan = WP.build(st, T72._verified(), [])
    assert plan["together"] is True
    assert [o["label"] for o in plan["outcomes"]] == [WP.LINE_LABEL["main"], WP.LINE_LABEL["sub"]]
    assert WP.RULE_TOGETHER.format(lead="9102 c.c.") in WP.rule(plan)


def test_5_one_article_or_a_penal_case_as_today(monkeypatch):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("WRITER_PLAN", "true")
    one = WP.build(T72._chosen(T69._state(), ["9102 c.c."]), T72._verified(), [])
    assert "together" not in one and "Gli esiti dopo il primo" not in WP.rule(one)
    penal = T72._chosen(T69._state(intake={"rito": "penale"}), ["9200 c.p.", "9201 c.p."])
    plan = WP.build(penal, T72._verified("9200 c.p.", ()), [])
    assert [o["lead"] for o in plan["outcomes"]] == ["9200 c.p.", "9201 c.p."] and "together" not in plan
    assert WP.penal_case({"posture": {"family": "penale"}}) and not WP.penal_case({"intake": {"rito": "civile"}})


# --- copy ------------------------------------------------------------------------------------------------------------------

def test_copy_rows_for_the_new_strings():
    copy_doc = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for name in ("RULE_NOTE", "ASK_FOR_RE", "STANCE_NOTE", "FACTS_NOTE", "TYPED_TITLE", "BLOCK_PROCEDURAL",
                 "BLOCK_PROCEDURAL_NONE", "RULE_PROCEDURAL", "RULE_TYPED", "RULE_TOGETHER", "TYPED_STATUS"):
        assert name in copy_doc, name
