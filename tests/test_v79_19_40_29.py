"""79.19.40.29: the labour block by the case (LABOUR_BLOCK_BY_FRAME, part 1), a note's lead in civil cases and the lead
only (NOTE_LEAD, NOTE_LEAD_ONLY, part 2), attempts in the procedural block (ATTEMPT_EXPOSURE, part 3), the clean-up
(part 4). Synthetic notes, invented facts and article numbers; no model, no graph."""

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

import pytest  # noqa: E402

from src.rag import analysis_step as A  # noqa: E402
from src.rag import distinction_notes as DN  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import lawyer_method as LM  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_writer as ow  # noqa: E402
from src.rag import procedural_facts as PF  # noqa: E402
from src.rag import render_computed as R  # noqa: E402
from src.rag.interactive_flow import CASE_KEY  # noqa: E402

CIVIL = {"rito": "civile", "family": "civile", "intake_rito": "civile", "role": "attore", "stage": "pre_filing"}
LABOUR = {**CIVIL, "rito": "lavoro", "intake_rito": "lavoro"}
PENAL = {"rito": "penale", "family": "penale", "intake_rito": "penale", "role": "imputato", "stage": "primo_grado"}


# --- part 1: the labour block by the case ----------------------------------------------------------------------------------

def _labour(posture, areas=("civile",)):
    return {"store_offences_only": True, "topic_refs": [("2110", "c.c."), ("2048", "c.c.")], "posture": posture,
            "frame": {"areas": list(areas)}, CASE_KEY: "Alfa è caduto nel cortile e si è fatto male."}


def _printed(analysis):
    return any(t == (R.labour_list().get("title") or "Controversia di lavoro") for t, _ in R.blocks(analysis))


def test_an_article_in_the_labour_range_is_not_enough():
    got = R.labour_of(_labour(CIVIL))
    assert got["lines"] == [] and got["refused"] == "2110 c.c." and got["why"] == "case_not_labour"
    assert not _printed(_labour(CIVIL))


@pytest.mark.parametrize("posture,areas,by", [(LABOUR, ("civile",), "rito"), (CIVIL, ("civile", "lavoro"), "frame")])
def test_the_rito_or_the_frame_says_labour(posture, areas, by):
    analysis = _labour(posture, areas)
    assert R.labour_case(analysis) == by and R.labour_of(analysis)["lines"] and _printed(analysis)


def test_no_posture_and_no_frame_reads_as_before():
    bare = {k: v for k, v in _labour(CIVIL).items() if k not in ("posture", "frame")}
    assert R.labour_case(bare) == "unread" and R.labour_of(bare)["lines"]


def test_labour_switch_off_is_28(monkeypatch):
    monkeypatch.setenv("LABOUR_BLOCK_BY_FRAME", "false")
    assert R.labour_of(_labour(CIVIL))["lines"] and _printed(_labour(CIVIL))
    assert R.LABOUR_FLAG == "LABOUR_BLOCK_BY_FRAME"


# --- part 2: a note's lead -------------------------------------------------------------------------------------------------

NOTE = {"id": "uno", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Uno",
        "groups": [["901 c.c."]], "fetch": ["930 c.c."], "lead": ["930 c.c.", "931 c.c."],
        "text": "Testo inventato della nota uno."}


@pytest.fixture
def notes(monkeypatch):
    monkeypatch.setattr(DN, "notes", lambda: [dict(NOTE)])
    monkeypatch.setattr(DN, "case_rito", lambda state: "civile")
    monkeypatch.setenv("DISTINCTION_NOTES", "all")


def _norm(article, fit="si", **more):
    return {"article": article, "rubrica": f"Rubrica {article}", "text": f"Testo dell'art. {article}.", "elements": [],
            "periods": [], "fit": fit, "remedy": False, **more}


def _civil(**lead):
    """A civil case: the note's two lead articles, one in the remedy set (930: as 1218 c.c. is) judged «no» -- graded 2,
    as on .28 -- and three grade-3 records judged «sì»."""
    norms = [_norm("901 c.c."), _norm("905 c.c."), _norm("906 c.c."),
             _norm("930 c.c.", fit="", remedy=True, fit_check={"fit": "no", "state": "weak", "perche": "x"}, **lead),
             _norm("931 c.c.", fit="")]
    grades = {"901 c.c.": 3, "905 c.c.": 3, "906 c.c.": 3, "930 c.c.": 2, "931 c.c.": 2}
    return {"frame": {}, "norms": norms, "graded": [{"article": a, "grade": g} for a, g in grades.items()],
            "places": {}, "settled_charge": "", "institution_claim": {}, "contract_type": {},
            "sentences": [{"id": "S1", "text": "Alfa si è fatto male a scuola durante la ricreazione."}],
            "questions": [], "side": "attore", "claimant": True, "charge": ""}


def _ready(**lead):
    inp = _civil(**lead)
    DN.apply({}, inp)
    return inp


def test_a_remedy_set_lead_is_offered_in_a_civil_case(notes):
    inp = _ready()
    cands, others = L.line_candidates(inp)
    lead = {c["article"]: c for c in cands if c.get("note_lead")}
    assert set(lead) == {"930 c.c.", "931 c.c."} and lead["930 c.c."]["fit_said_no"]
    assert "930 c.c." not in [o["article"] for o in others]


def test_a_remedy_set_lead_with_note_lead_off_is_not_offered(notes, monkeypatch):
    monkeypatch.setenv("NOTE_LEAD", "false")
    cands, _ = L.line_candidates(_ready())
    assert not any(c.get("note_lead") for c in cands) and "930 c.c." not in [c["article"] for c in cands]


def test_an_accused_s_general_part_is_never_a_lead(notes):
    inp = _ready(**{A.DEFENCE_GENERAL: True})
    assert "930 c.c." not in [c["article"] for c in L.line_candidates(inp)[0]]


def _ids(inp):
    cands, _ = L.line_candidates(inp)
    return {c["article"]: c["id"] for c in cands}


def _replies(*items):
    """A call answering each attempt in turn, the messages kept."""
    seen = []

    def call(messages, kwargs):
        seen.append(messages[-1].content)
        return json.dumps(items[min(len(seen), len(items)) - 1])
    return call, seen


def test_another_linea_is_refused_once_with_a_note_naming_the_lead(notes):
    inp = _ready()
    ids = _ids(inp)
    other, lead = ids["901 c.c."], ids["930 c.c."]
    call, seen = _replies([{"id": other, "ruolo": "linea", "perché": "a"}],
                          [{"id": lead, "ruolo": "linea", "perché": "b"}, {"id": other, "ruolo": "subordinata",
                                                                           "perché": "a"}])
    got = L.analyse(inp, call=call)
    assert got["status"] == A.OK and got["line_step"]["lead"] == "930 c.c." and got["line_step"]["subordinate"] == \
        "901 c.c."
    assert len(seen) == 2 and f"{lead} (art. 930 c.c.)" in seen[1] and f"{ids['931 c.c.']} (art. 931 c.c.)" in seen[1]
    assert seen[1].endswith("agli altri candidati assegna «subordinata» o «esclusa»")
    assert [x["outcome"] for x in got["line_step"]["note_lead_only"]] == ["refused"]


def test_a_second_refusal_sets_the_lead_the_model_ranked(notes):
    inp = _ready()
    ids = _ids(inp)
    other = ids["901 c.c."]
    reply = [{"id": other, "ruolo": "linea", "perché": "a"}, {"id": ids["931 c.c."], "ruolo": "subordinata",
                                                              "perché": "c"}]
    call, seen = _replies(reply, reply)
    got = L.analyse(inp, call=call)
    assert got["status"] == A.OK and got["line_step"]["lead"] == "931 c.c."       # the lead it gave «subordinata»
    assert got["line_step"]["subordinate"] == "901 c.c."                          # the model's «linea», subordinate
    assert got["line_step"]["note_lead_only"][-1]["outcome"] == "lead_set"


def test_a_lead_chosen_is_kept_and_the_switch_off_is_28_with_2a(notes, monkeypatch):
    inp = _ready()
    ids = _ids(inp)
    call, seen = _replies([{"id": ids["930 c.c."], "ruolo": "linea", "perché": "b"}])
    assert L.analyse(inp, call=call)["line_step"]["lead"] == "930 c.c." and len(seen) == 1
    monkeypatch.setenv("NOTE_LEAD_ONLY", "false")
    call, seen = _replies([{"id": ids["901 c.c."], "ruolo": "linea", "perché": "a"}])
    got = L.analyse(_ready(), call=call)
    assert got["line_step"]["lead"] == "901 c.c." and len(seen) == 1 and got["line_step"]["note_lead_only"] == []
    assert "930 c.c." in [c["article"] for c in got["line_step"]["candidates"]]         # 2a stays


def test_a_failed_step_leads_with_the_note_s_lead(notes):
    got = L.analyse(_ready(), call=lambda m, k: "non è JSON")
    assert got["line_step"]["fallback"] and got["line_step"]["lead"] == "931 c.c."     # the first lead listed (930's
    # «no» places it last)
    assert got["counters"]["line_step_note_lead_fallback"] == 1


# --- part 3: attempts -------------------------------------------------------------------------------------------------------

def test_the_attempt_s_range():
    p = LM.attempt_range(LM.pena_of("reclusione da sei mesi a tre anni"))
    assert p["attempt"] and abs(p["low"] - 2 / 12) < 1e-9 and abs(p["high"] - 2.0) < 1e-9
    e = LM.attempt_range(LM.pena_of("ergastolo"))
    assert not e["ergastolo"] and e["low"] == 12.0 and e["high"] == 24.0 and e["from_ergastolo"]
    assert LM.attempt_pena_text("reclusione da sei mesi a tre anni").startswith(
        "pena del tentativo (art. 56 c.p.): reclusione da 2 mesi a 2 anni")
    assert LM.attempt_pena_text("ergastolo") == LM.ATTEMPT_PENA_ERGASTOLO


def _status(statuses, rid):
    return next(x for x in statuses if x["id"] == rid)


def test_the_thresholds_read_the_attempt_s_bounds():
    # messa alla prova: the maximum (six years consummated -> four attempted: within four)
    before = LM.rite_statuses("reclusione da due a sei anni", "999")
    after = LM.rite_statuses("reclusione da due a sei anni", "999", attempt=True)
    assert _status(before, "messa_alla_prova")["status"] == LM.PRECLUDED
    assert _status(after, "messa_alla_prova")["status"] != LM.PRECLUDED
    # tenuità: the minimum (three years consummated -> one attempted: within two)
    before = LM.rite_statuses("reclusione da tre a dieci anni", "999")
    after = LM.rite_statuses("reclusione da tre a dieci anni", "999", attempt=True)
    assert _status(before, "particolare_tenuita")["status"] == LM.PRECLUDED
    assert _status(after, "particolare_tenuita")["status"] == LM.POSSIBLE
    assert all(x["line"].endswith(LM.ATTEMPT_RITE_NOTE) and x["attempt"] for x in after)
    assert not any(LM.ATTEMPT_RITE_NOTE in x["line"] for x in before)


def test_the_offence_line_names_the_attempt():
    facts = {"pena": "reclusione da sei mesi a tre anni", "ufficio": True}
    plain = PF.line("640", "Truffa", facts, procedibilita=False)
    tried = PF.line("640", "Truffa", {**facts, "attempt": True}, procedibilita=False)
    assert plain.startswith("- Truffa (art. 640 c.p.)") and "tentativo" not in plain
    assert tried.startswith("- Delitto tentato: truffa (artt. 56 e 640 c.p.)")
    assert "pena del tentativo (art. 56 c.p.): reclusione da 2 mesi a 2 anni" in tried


def _penal_inp():
    norms = [_norm("640 c.p."), _norm("624 c.p.")]
    return {"frame": {}, "norms": norms, "graded": [{"article": "640 c.p.", "grade": 3},
                                                    {"article": "624 c.p.", "grade": 3}],
            "places": {}, "settled_charge": "", "read_charges": ["640 c.p."], "institution_claim": {},
            "contract_type": {}, "sentences": [{"id": "S1", "text": "Alfa ha tentato di vendere un orologio falso."}],
            "questions": [], "side": "difesa", "claimant": False, "charge": "640 c.p.", "frame_matters": []}


def test_the_step_asks_tentato_only_with_the_switch_on(monkeypatch):
    label = L.config()["labels"]["attempt_field"]
    reply = '[{"id": "C1", "ruolo": "linea", "perché": "x", "tentato": true}]'
    inp = _penal_inp()
    cands, others = L.line_candidates(inp)
    assert label not in L.human_text(inp, cands, others)
    got = L.analyse(inp, call=lambda m, k: reply)
    assert "tentato" not in got["analysis"]["linea_principale"] and "tentato" not in got["line_step"]
    monkeypatch.setenv("ATTEMPT_EXPOSURE", "true")
    assert label in L.human_text(inp, cands, others)
    got = L.analyse(inp, call=lambda m, k: reply)
    assert got["analysis"]["linea_principale"]["tentato"] is True and got["line_step"]["tentato"] is True


FRAUD_ROW = {"_article": ("640", "c.p."), "_proc": {"pena": "reclusione da sei mesi a tre anni e multa da euro 51 a "
                                                            "euro 1.032"},
             "s": {"plain_text": "Chiunque, con artifizi o raggiri, inducendo taluno in errore, procura a sé o ad altri "
                                 "un ingiusto profitto con altrui danno, è punito con la reclusione da sei mesi a tre "
                                 "anni e con la multa da euro 51 a euro 1.032.", "titolo_articolo": "Truffa"}}


def _verified(tentato=True):
    return {"status": A.OK, "analysis": {"linea_principale": {"articolo": "640 c.p.", "stato": A.VERIFIED,
                                                              "tentato": tentato}}}


def test_the_flow_s_attempt_lead_and_rites_both_sides(monkeypatch):
    monkeypatch.setattr(LM, "circumstance_candidates", lambda *a, **k: [])
    monkeypatch.setattr(flow, "_log", lambda *a, **k: None)
    state = {"records": {"640 c.p.": {"rubrica": "Truffa", "side": "weapon"}}, "posture": dict(PENAL),
             "text": "Alfa ha tentato di vendere un orologio falso.", "rites": [],
             "analysis_step": {"status": A.OK, "line_step": {"fallback": False}}}
    assert flow.attempt_lead(state, _verified(), PENAL) == ""                       # off
    got = flow.procedure_on_lead(state, _verified(), PENAL, [FRAUD_ROW], attempt="")
    assert got["rites"] and not any(x.get("attempt") for x in got["rites"])
    monkeypatch.setenv("ATTEMPT_EXPOSURE", "true")
    assert flow.attempt_lead(state, _verified(), PENAL) == "640 c.p."
    assert flow.attempt_lead(state, _verified(False), PENAL) == ""
    got = flow.procedure_on_lead(state, _verified(), PENAL, [FRAUD_ROW], attempt="640 c.p.")
    assert got["rites"] and all(x.get("attempt") for x in got["rites"])
    marked = flow.attempt_marked({"attempt_lead": "640 c.p."}, {"640": {"pena": "x"}, "624": {"pena": "y"}})
    assert marked["640"]["attempt"] and "attempt" not in marked["624"]


def test_the_flow_wires_the_attempt():
    import inspect
    src = inspect.getsource(flow)
    assert 'attempt = "" if unled else (_isolated("attempt_lead", lambda: attempt_lead(state, verified, posture)' in src
    assert "offences, attempt=attempt), None)" in src
    assert 'and not state.get("attempt_lead"):' in src
    assert "offence_facts = attempt_marked(state, offence_facts_of(offences, rows, all_rows))" in src


def test_the_attempt_s_lines_and_rules_are_drafts():
    review = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for name in ("ATTEMPT_OFFENCE_LINE", "ATTEMPT_PENA", "ATTEMPT_PENA_ERGASTOLO", "ATTEMPT_PENA_UNREAD", "ATTEMPT_RITE_NOTE",
                 "ATTEMPT_THRESHOLDS"):
        row = next(x for x in review.splitlines() if f"`lawyer_method.{name}`" in x)
        assert row.rstrip().endswith("| bozza |")


# --- part 4: the clean-up ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("head", ["Avvocato", "*Avvocato*", "**Avvocato**", "Avv."])
def test_a_lone_avvocato_and_the_date_under_it_go(head):
    text = f"**1. Fatti**\n\nAlfa ha comprato un bene.\n\n{head}\n14 dicembre 2026\n\nIl contratto vale."
    out, log = ow.checks(text, [], "", None)
    assert head not in out and "14 dicembre 2026" not in out and "Il contratto vale." in out
    assert [x["sentence"] for x in log["letterhead_removed"]] == [head, "14 dicembre 2026"]


def test_a_date_line_not_under_a_letterhead_stays():
    text = "Alfa ha comprato un bene.\n\n14 dicembre 2026\n\nIl contratto vale."
    known = "Il 14 dicembre 2026 Alfa ha comprato un bene."       # a date of the case (the date check keeps it)
    out, _ = ow.checks(text, [], "", None, known=known, dated=known)
    assert "14 dicembre 2026" in out


def test_a_line_of_marks_and_a_bracket_goes():
    text = ("- Il termine è breve [da verificare] (termine di 30 giorni). [da verificare]\n"
            "- [da verificare] (termine di 30 giorni). [da verificare]\n- Il contratto vale.")
    out, log = ow.checks(text, [], "", None)
    assert "- [da verificare] (termine di 30 giorni)" not in out and "Il termine è breve" in out
    assert "Il contratto vale." in out and log["bare_marks"]


def test_new_switches_are_documented():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `LABOUR_BLOCK_BY_FRAME` | **true** |" in flags and "| `NOTE_LEAD_ONLY` | **true** |" in flags
    assert "| `ATTEMPT_EXPOSURE` | false |" in flags
    assert "`LABOUR_BLOCK_BY_FRAME` and `NOTE_LEAD_ONLY` (79.19.40.29), which default to\n    `true`." in flags
    assert not LM.attempt_exposure() and L.note_lead_only() and R.labour_by_frame()
