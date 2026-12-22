"""79.19.40.56 (REMEDY_BY_STAGE): the opinion argues the remedy data/act_choice.json gives for the stage of the
proceedings -- picked by code (act_choice.by_stage), handed to the writer, checked after writing, put in by the single
shared rewrite. Invented cases, invented article texts, invented notes: no real note, no test case."""
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import pytest

from src.rag import act_choice as AC
from src.rag import act_drafting as AD
from src.rag import cenni
from src.rag import must_use as MU
from src.rag import opinion_writer as O
from src.rag import remedy_by_stage as RS
from src.rag import verbose_logger

import test_v79_19_40_52 as T52
import test_v79_19_40_54 as T54

ROOT = Path(__file__).resolve().parent.parent
REF_551 = "6d9fcae"         # VERSION 79.19.40.55.1: the reference the switch-off tests compare with


@pytest.fixture
def vlogged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("REMEDY_BY_STAGE", "true")


def _ev(seen, event):
    return [d for e, d in seen if e == event]


def _opinion(family, role, stage, text, stage_conf="rule", role_conf="rule"):
    """An opinion's state as the reading finds it (invented): the intake's stage and role read by a rule."""
    bp = {"asked": "parere", "act": {"named": False, "name": ""}, "stage": stage, "stage_from": "intake"}
    state = {"lang": "it", "intake": {"stage": stage, "confidence": {"stage": stage_conf, "role": role_conf},
                                      "blueprint": bp},
             "posture": {"family": family, "role": role, "stage": stage}}
    return state, text + " Si chiede un parere."


NEW_ROWS = [
    ("P8", "penale", "imputato", "pre_filing",
     "A Bruno Galli è stato notificato un decreto penale di condanna per guida senza patente."),
    ("C9", "civile", "attore", "pre_filing",
     "Elena Fabbri ha in mano una sentenza passata in giudicato che condanna Marco Sala a pagarle 8.000 euro, ma Marco "
     "Sala non ha mai pagato."),
    ("A5", "amministrativo", "attore", "pre_filing",
     "Il TAR Lombardia ha annullato il diniego opposto a Carla Neri con sentenza passata in giudicato. Il Comune di "
     "Lodi non ha ancora dato esecuzione alla sentenza."),
]
ALL_ROWS = list(T52.ROWS) + NEW_ROWS


def _row(row_id):
    return next(r for r in AC.table()["rows"] if r["id"] == row_id)


def _texts(labels):
    return [{"label": a, "rubrica": "Rubrica inventata", "text": f"Testo inventato dell'art. {a}."} for a in labels]


PAD = " L'assistito non ha mai ricevuto alcuna comunicazione prima di quel giorno." * 6
DRAFT = ("## 1. Linea principale\n\nL'assistito ha ragioni da far valere." + PAD +
         "\n\n## 2. Rischi\n\nLa controparte può contestare i fatti.")
SECTION = DRAFT.split("\n\n## 2.")[0]


def _with_remedy(label, articles):
    cited = ", ".join(f"art. {a}" for a in articles)
    return f"\n\n## Rimedio\n\nIl rimedio è: {label} ({cited}), per i fatti del caso."


# --- the data ---------------------------------------------------------------------------------------------------------

def test_the_switch_defaults_off_and_the_new_stages_are_read_only_with_it():
    assert not RS.enabled() and not AC.remedy_rules_on() and RS.FLAG == AC.REMEDY_FLAG == "REMEDY_BY_STAGE"


def test_every_row_has_its_remedy_a_draft_and_the_brief_s_articles():
    data = json.loads((ROOT / "data" / "act_choice.json").read_text(encoding="utf-8"))
    want = {"P1": ("Appello", ["593 c.p.p."]), "P2": ("Ricorso per cassazione", ["606 c.p.p."]),
            "P3": ("Riesame", ["309 c.p.p."]),
            "P4": ("Memorie e richieste dopo l'avviso di conclusione delle indagini", ["415-bis c.p.p."]),
            "P5": ("Opposizione alla richiesta di archiviazione", ["410 c.p.p."]),
            "P6": ("Querela", ["336 c.p.p.", "120 c.p."]), "P7": ("Incidente di esecuzione", ["666 c.p.p."]),
            "C1": ("Costituzione e risposta", ["167 c.p.c."]),
            "C2": ("Costituzione nel procedimento cautelare", ["669-sexies c.p.c."]),
            "C3": ("Opposizione a decreto ingiuntivo", ["645 c.p.c."]), "C4": ("Appello", ["339 c.p.c."]),
            "C5": ("Opposizione all'esecuzione o agli atti esecutivi", ["615 c.p.c.", "617 c.p.c."]),
            "C6": ("Ricorso al giudice del lavoro", ["414 c.p.c."]), "C7": ("Citazione", ["163 c.p.c."]),
            "C8": ("Memorie integrative", ["171-ter c.p.c."]), "A1": ("Azione di annullamento", ["29 c.p.a."]),
            "A2": ("Azione avverso il silenzio", ["31 c.p.a.", "117 c.p.a."]),
            "A3": ("Costituzione in giudizio", ["46 c.p.a."]), "A4": ("Appello al Consiglio di Stato", ["100 c.p.a."]),
            "P8": ("Opposizione", ["461 c.p.p."]), "C9": ("Precetto", ["480 c.p.c."]),
            "A5": ("Giudizio di ottemperanza", ["112 c.p.a.", "114 c.p.a."])}
    got = {r["id"]: (r["remedy"]["label"], r["remedy"]["articles"]) for r in data["rows"]}
    assert got == want
    assert all(r["remedy"]["status"] == "bozza" and r["status"] == "bozza" for r in data["rows"])
    assert all(r["client"] in data["clients"] and r["stage"] in data["stages"] for r in data["rows"])
    acts = {r["id"]: r["act"] for r in data["rows"] if r["id"] in ("P8", "C9", "A5")}
    assert acts == {"P8": "Opposizione a decreto penale di condanna", "C9": "Atto di precetto",
                    "A5": "Ricorso per l'ottemperanza"}


def test_each_new_row_sits_before_the_general_row_of_its_area():
    ids = [r["id"] for r in AC.table()["rows"]]
    assert ids.index("P8") < ids.index("P1") and ids.index("C9") < ids.index("C1") and ids.index("A5") < ids.index("A1")
    first = {}
    for r in AC.table()["rows"]:
        first.setdefault(r["area"], r["id"])
    assert first == {"penale": "P8", "civile": "C9", "amministrativo": "A5"}


# --- each row, old and new: reached, handed, rewritten once when missing, left alone when there -----------------------

@pytest.mark.parametrize("row_id, family, role, stage, text", ALL_ROWS, ids=[r[0] for r in ALL_ROWS])
def test_each_row_reaches_its_remedy_handed_rewritten_once_or_left_alone(row_id, family, role, stage, text, on,
                                                                         vlogged):
    state, case = _opinion(family, role, stage, text)
    rec = RS.prepare(state, case)
    row = _row(row_id)
    label, articles = row["remedy"]["label"], row["remedy"]["articles"]
    assert (rec["ran"], rec["row_id"], rec["label"], rec["articles"]) == (True, row_id, label, articles), rec
    assert rec["stage"] == row["stage"] and rec["how_stage_found"] and RS.writer_labels(state) == articles
    block = RS.hand(state, _texts(articles))
    data = AC.table()
    sentence = " ".join(rec["sentence"].split())
    stage_text = f"{data['stages'][row['stage']]} («{sentence}»)" if sentence else data["stages"][row["stage"]]
    assert block == RS.BLOCK.format(label=label, articles=" (" + ", ".join(f"art. {a}" for a in articles) + ")",
                                    client=data["clients"][row["client"]], stage=stage_text)
    assert rec["handed"] is True and rec["articles_not_in_corpus"] == []
    # a draft without the remedy section: one rewrite, then it passes
    call = T54.Call(reply=SECTION + _with_remedy(label, articles))
    out = MU.apply(state, None, DRAFT, articles, _texts(articles), case, call=call, limit=100)
    assert len(call.asked) == 1 and call.asked[0][0].content == RS.REMEDY_SYSTEM["it"]
    assert block in call.asked[0][-1].content and RS.check(state, out)["found"]
    assert (rec["section_found_before"], rec["rewritten"], rec["section_found_after"], rec["kept"]) == \
        (False, True, True, "rewrite")
    assert out.endswith("## 2. Rischi\n\nLa controparte può contestare i fatti.")
    # a draft with one: left alone, no call
    RS.prepare(state, case)
    RS.hand(state, _texts(articles))
    call = T54.Call(reply="mai")
    there = DRAFT + _with_remedy(label, articles[-1:])
    assert MU.apply(state, None, there, articles, _texts(articles), case, call=call, limit=100) == there
    rec = state[RS.KEY]
    assert call.asked == []
    assert (rec["section_found_before"], rec["rewritten"], rec["kept"]) == (True, False, "original")
    RS.log_once(state)
    RS.log_once(state)
    assert _ev(vlogged, RS.EVENT) == [rec]


# --- the three new readings, before the general ones ------------------------------------------------------------------

def _stage(family, role, stage, text):
    state, case = _opinion(family, role, stage, text)
    return AC.by_stage(state, state["intake"]["blueprint"], state["posture"], case)


def test_a_final_judgment_not_carried_out_does_not_fall_to_the_harmful_act(monkeypatch):
    fam, role, stage, text = NEW_ROWS[2][1:]
    before = _stage(fam, role, stage, text)
    assert before["row_id"] in ("A1", "A4", None) and before["stage"] in ("atto_lesivo", "sentenza_tar")
    monkeypatch.setenv("REMEDY_BY_STAGE", "true")
    got = _stage(fam, role, stage, text)
    assert (got["row_id"], got["stage"]) == ("A5", "ottemperanza")
    how = got["how_stage_found"]
    assert "passata in giudicato" in how and "non ha ancora dato esecuzione" in how
    harmed = _stage("amministrativo", "attore", "pre_filing",
                    "Il Comune di Lodi ha respinto l'istanza di Carla Neri con un provvedimento di diniego.")
    assert harmed["row_id"] == "A1"            # an act, no judgment: the general row as before
    judged = _stage("amministrativo", "attore", "pre_filing",
                    "Il TAR Lombardia ha respinto il ricorso di Carla Neri con sentenza n. 7/2026.")
    assert judged["row_id"] == "A4"            # a judgment against the client, complied with or not: the appeal


def test_a_served_penal_decree_before_the_appeal_and_the_conviction(monkeypatch):
    fam, role, stage, text = NEW_ROWS[0][1:]
    assert _stage(fam, role, stage, text)["row_id"] != "P8"
    monkeypatch.setenv("REMEDY_BY_STAGE", "true")
    assert _stage(fam, role, stage, text)["row_id"] == "P8"
    opposed = text + " Bruno Galli ha proposto opposizione al decreto."
    assert _stage(fam, role, stage, opposed)["row_id"] != "P8"
    for_victim = _stage("penale", "persona_offesa", "pre_filing", text)
    assert for_victim["stage"] != "decreto_penale"        # the defence's reading only


def test_an_enforceable_title_not_paid_for_the_creditor_not_the_debtor(monkeypatch):
    fam, role, stage, text = NEW_ROWS[1][1:]
    assert _stage(fam, role, stage, text)["row_id"] != "C9"
    monkeypatch.setenv("REMEDY_BY_STAGE", "true")
    assert _stage(fam, role, stage, text)["row_id"] == "C9"
    decree = "Elena Fabbri ha ottenuto un decreto ingiuntivo dichiarato esecutivo contro Marco Sala, che non ha pagato."
    assert _stage("civile", "attore", "pre_filing", decree)["row_id"] == "C9"
    assert _stage("civile", "convenuto", "pre_filing", decree)["row_id"] == "C3"     # the debtor's row, as before
    begun = "La banca Beta ha notificato a Marco Sala un atto di precetto e ha avviato il pignoramento del conto."
    assert _stage("civile", "convenuto", "esecuzione", begun)["row_id"] == "C5"
    unpaid = "Elena Fabbri ha prestato 5.000 euro a Marco Sala, che non li ha restituiti."
    assert _stage("civile", "attore", "pre_filing", unpaid)["row_id"] == "C7"    # no title: a suit, as before


def test_act_choose_by_stage_reads_the_new_rows_only_with_this_switch(monkeypatch, vlogged):
    monkeypatch.setenv("ACT_CHOOSE_BY_STAGE", "true")
    state, bp, case = T52._staged(*NEW_ROWS[0][1:])
    choice = AD.choose(bp, state["posture"], case, state=state, act_path=True)
    assert choice["source"] != AD.SOURCE_STAGE or choice["act"]["name"] != "Opposizione a decreto penale di condanna"
    monkeypatch.setenv("REMEDY_BY_STAGE", "true")
    choice = AD.choose(bp, state["posture"], case, state=state, act_path=True)
    assert choice["source"] == AD.SOURCE_STAGE and choice["act"]["name"] == "Opposizione a decreto penale di condanna"


# --- no row, no stage, no side: nothing happens, logged ---------------------------------------------------------------

@pytest.mark.parametrize("family, role, text, conf, why", [
    ("penale", "imputato", "Mario Rossi è amico di Bianchi.", {"stage_conf": "default"}, AC.NO_STAGE),
    ("civile", "convenuto", "La società Alfa ha notificato a Mario Rossi un atto di citazione davanti al Tribunale.",
     {"role_conf": "default"}, AC.NO_SIDE),
    ("tributario", "attore", "Mario Rossi ha ricevuto un avviso di accertamento.", {}, AC.NO_AREA),
], ids=["no_stage", "no_side", "no_area"])
def test_no_row_nothing_happens_and_the_log_says_why(family, role, text, conf, why, on, vlogged):
    stage = "primo_grado" if why == AC.NO_SIDE else "pre_filing"
    state, case = _opinion(family, role, stage, text, **conf)
    rec = RS.prepare(state, case)
    assert rec["ran"] is False and rec["why_not"] == why and rec["row_id"] is None
    assert RS.writer_labels(state) == [] and RS.hand(state, _texts(["593 c.p.p."])) == "" and RS.pending(state) is None
    assert MU.apply(state, None, DRAFT, [], [], case, call=T54.Call(reply="mai"), limit=100) == DRAFT
    RS.log_once(state)
    assert _ev(vlogged, RS.EVENT) == [rec] and rec["handed"] is False


# --- with a note ------------------------------------------------------------------------------------------------------

def _noted(monkeypatch, leads, row=T52.ROWS[0]):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    state, case = _opinion(*row[1:])
    state["distinction_notes"] = {"applied": [], "lead": list(leads), "block": "Nota inventata."}
    return state, case


def test_a_note_lead_equal_to_the_row_s_article_nothing_added(monkeypatch, on, vlogged):
    state, case = _noted(monkeypatch, ["593 c.p.p."])
    rec = RS.prepare(state, case)
    assert rec["note_remedy"] == {"lead": "593 c.p.p.", "as": RS.NOTE_AS_LINE} and rec["why_not"] == RS.WHY_NOTE_SAME
    assert RS.writer_labels(state) == [] and RS.hand(state, _texts(["593 c.p.p."])) == ""
    assert RS.pending(state) is None and rec["handed"] is False


def test_a_branch_lead_equal_to_the_row_s_article_nothing_added(monkeypatch, on):
    from src.rag import distinction_notes as DN
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    state, case = _noted(monkeypatch, [])
    state[DN.BRANCHES_KEY] = {"lead": ["593 c.p.p."], "subordinate": []}
    assert RS.prepare(state, case)["note_remedy"]["as"] == RS.NOTE_AS_LINE


def test_a_note_lead_on_another_remedy_article_the_note_first_either_accepted(monkeypatch, on):
    state, case = _noted(monkeypatch, ["606 c.p.p."])
    rec = RS.prepare(state, case)
    assert rec["note_remedy"] == {"lead": "606 c.p.p.", "as": RS.NOTE_AS_FIRST, "alternative": ["593 c.p.p."]}
    assert RS.writer_labels(state) == ["606 c.p.p.", "593 c.p.p."]
    block = RS.hand(state, _texts(["606 c.p.p.", "593 c.p.p."]))
    assert block.startswith("Rimedio per lo stato del procedimento: art. 606 c.p.p.; in alternativa: Appello "
                            "(art. 593 c.p.p.). Perché: imputato — condanna in primo grado")
    for art in ("606 c.p.p.", "593 c.p.p."):
        assert RS.check(state, DRAFT + _with_remedy("Rimedio", [art]))["found"]
    assert not RS.check(state, DRAFT + _with_remedy("Rimedio", ["309 c.p.p."]))["found"]


def test_a_note_lead_of_another_code_is_not_a_remedy(monkeypatch, on):
    state, case = _noted(monkeypatch, ["640 c.p."])
    assert RS.prepare(state, case)["note_remedy"] is None and RS.writer_labels(state) == ["593 c.p.p."]


# --- an article the corpus does not hold ------------------------------------------------------------------------------

def test_an_article_the_corpus_does_not_hold_the_label_is_used_logged(on, vlogged):
    state, case = _opinion(*NEW_ROWS[2][1:])
    RS.prepare(state, case)
    block = RS.hand(state, _texts(["112 c.p.a."]) + [{"label": "114 c.p.a.", "text": "", "omitted": "no_text"}])
    rec = state[RS.KEY]
    assert rec["articles_not_in_corpus"] == ["114 c.p.a."] and "(art. 112 c.p.a.)" in block
    block = RS.hand(state, [])
    assert rec["articles_not_in_corpus"] == ["112 c.p.a.", "114 c.p.a."]
    assert block.startswith("Rimedio per lo stato del procedimento: Giudizio di ottemperanza. Perché: privato — ")
    assert RS.check(state, DRAFT + "\n\n## Rimedio\n\nSi propone il giudizio di ottemperanza.")["found"]
    assert not RS.check(state, DRAFT + "\n\n## Rimedio\n\nSi propone un nuovo ricorso.")["found"]


# --- one rewrite for two or three checks; the guards ------------------------------------------------------------------

def _three(monkeypatch, reply=None, fail=None, delay=0.0):
    """WRITER_MUST_USE (902 c.c. missing), WRITER_LINE_HOLDS (901 c.c. late) and the remedy (none) all failing."""
    for k in ("WRITER_MUST_USE", "WRITER_LINE_HOLDS", "REMEDY_BY_STAGE"):
        monkeypatch.setenv(k, "true")
    state, case = _opinion(*NEW_ROWS[1][1:])
    RS.prepare(state, case)
    texts = T54.TEXTS + _texts(["480 c.p.c."])
    RS.hand(state, texts)
    call = T54.Call(reply=reply, fail=fail, delay=delay)
    out = MU.apply(state, T54.CLAIMANT, T54.LATE, T54.GIVEN + ["480 c.p.c."], texts, case, call=call, limit=100)
    return state, out, call


FULL = T54.REWRITE + "\n\n## Rimedio\n\nElena Fabbri può notificare il precetto (art. 480 c.p.c.): Marco Sala non ha " \
                     "mai pagato quanto dovuto in base alla sentenza."


def test_three_checks_failing_one_call_all_instructions_all_kept(monkeypatch):
    state, out, call = _three(monkeypatch, reply=FULL)
    assert len(call.asked) == 1
    system, human = call.asked[0][0].content, call.asked[0][-1].content
    assert system.startswith(MU.LINE_SYSTEM["it"]) and MU.LINE_ADD["it"] in system and RS.REMEDY_ADD["it"] in system
    assert "Precetto (art. 480 c.p.c.)" in human and "ARTICOLI DA AGGIUNGERE" in human
    rec, mu, lh = state[RS.KEY], state[MU.EVENT], state[MU.LINE_EVENT]
    assert rec["shared_with"] == [RS.OTHER_MUST_USE, RS.OTHER_LINE_HOLDS] and rec["kept"] == "rewrite"
    assert mu["kept"] == lh["kept"] == "rewrite" and mu["shared_with_remedy"] and lh["shared_with_remedy"]
    assert RS.check(state, out)["found"] and "art. 902 c.c." in out


def test_two_checks_failing_one_call(monkeypatch):
    monkeypatch.setenv("WRITER_MUST_USE", "true")
    monkeypatch.setenv("REMEDY_BY_STAGE", "true")
    state, case = _opinion(*NEW_ROWS[1][1:])
    RS.prepare(state, case)
    texts = T54.TEXTS + _texts(["480 c.p.c."])
    RS.hand(state, texts)
    call = T54.Call(reply=FULL)
    MU.apply(state, T54.CLAIMANT, T54.LATE, T54.GIVEN + ["480 c.p.c."], texts, case, call=call, limit=100)
    assert len(call.asked) == 1 and call.asked[0][0].content.startswith(MU.REWRITE_SYSTEM["it"])
    assert RS.REMEDY_ADD["it"] in call.asked[0][0].content and state[RS.KEY]["shared_with"] == [RS.OTHER_MUST_USE]


@pytest.mark.parametrize("reply, why", [
    ("## Rimedio\n\nPrecetto (art. 480 c.p.c.).", MU.WHY_SHORTER),
    ("## 1. Linea principale\n\n" + T54.PAD * 3 + "\n\n## Rimedio\n\nPrecetto (art. 480 c.p.c.).", MU.WHY_DROPPED),
    (T54.REWRITE, RS.WHY_STILL),
], ids=["shorter", "dropped_article", "no_remedy_section"])
def test_a_rewrite_failing_a_guard_keeps_the_original(monkeypatch, reply, why):
    state, out, call = _three(monkeypatch, reply=reply)
    rec = state[RS.KEY]
    assert out == T54.LATE and len(call.asked) == 1
    assert (rec["rewritten"], rec["kept"], rec["section_found_after"], rec["why"]) == (True, "original", False, why)
    assert state[MU.EVENT]["kept"] == state[MU.LINE_EVENT]["kept"] == "original"


def test_a_timeout_or_a_failed_call_keeps_the_original(monkeypatch):
    monkeypatch.setenv("MUST_USE_TIMEOUT_S", "0.05")
    state, out, _ = _three(monkeypatch, reply=FULL, delay=0.4)
    assert out == T54.LATE and state[RS.KEY]["why"] == MU.WHY_TIMEOUT and state[RS.KEY]["kept"] == "original"
    state, out, _ = _three(monkeypatch, fail=RuntimeError("invented failure"))
    assert out == T54.LATE and state[RS.KEY]["why"].startswith(MU.WHY_FAILED)
    assert state[RS.KEY]["rewritten"] is False


def test_the_remedy_alone_runs_its_own_rewrite_with_must_use_on_and_nothing_missing(monkeypatch):
    monkeypatch.setenv("WRITER_MUST_USE", "true")
    monkeypatch.setenv("REMEDY_BY_STAGE", "true")
    state, case = _opinion(*NEW_ROWS[1][1:])
    RS.prepare(state, case)
    texts = T54.TEXTS + _texts(["480 c.p.c."])
    RS.hand(state, texts)
    call = T54.Call(reply=T54.HOLDS.split("\n\n## 2.")[0] + "\n\n## Rimedio\n\nIl precetto (art. 480 c.p.c.).")
    MU.apply(state, T54.CLAIMANT, T54.HOLDS, T54.GIVEN + ["480 c.p.c."], texts, case, call=call, limit=100)
    assert len(call.asked) == 1 and call.asked[0][0].content == RS.REMEDY_SYSTEM["it"]
    assert state[MU.EVENT]["why"] == MU.WHY_NOTHING and state[RS.KEY]["shared_with"] == []


# --- act requests and the institutes form: untouched ------------------------------------------------------------------

def test_the_institutes_form_untouched(monkeypatch, on, vlogged):
    import test_v79_19_40_37 as T37
    state = {**T37.R33._state(), "request_form": "istituti", "intake": {"form": "istituti", "blueprint": {"also": []}},
             "posture": {"family": "penale", "role": "imputato"}}
    rec = RS.prepare(state, T52.ROWS[0][4])
    assert rec["why_not"] == RS.WHY_FORM and rec["ran"] is False and RS.writer_labels(state) == []
    out, seen = T37._istituti_write(monkeypatch, "## Istituti di diritto sostanziale\nLa servitù (art. 1062 c.c.).",
                                    state)
    assert "Rimedio per lo stato" not in seen["human"] and "Rimedio" not in out["text"]


def test_an_act_request_untouched(monkeypatch, tmp_path):
    env = {**T52.BASE, **T52.ALL_ON, "OPINION_WRITER": "true"}
    off = T52._run(monkeypatch, tmp_path, env, T52.CASE_415)
    on_ = T52._run(monkeypatch, tmp_path / "on", {**env, "REMEDY_BY_STAGE": "true"}, T52.CASE_415)
    assert on_["out"]["choice"]["act"]["name"] == off["out"]["choice"]["act"]["name"]
    assert on_["answer"] == off["answer"]
    assert not on_["by"].get(RS.EVENT) and RS.KEY not in on_["state"]


# --- a full answer: the 79.15.0 civil fixture -------------------------------------------------------------------------

TITLE_SENTENCE = (" Ettore Bassi è già stato condannato con sentenza passata in giudicato a restituire 15.000 euro ad "
                  "Anna Corsi, ma Ettore Bassi non ha mai pagato.")
ART_480 = ("Rubrica inventata del precetto",
           "Testo inventato: il precetto intima di adempiere l'obbligo risultante dal titolo esecutivo entro un "
           "termine.")


def _graph(documents):
    def fetch(refs):
        return [{"_article": ("480", "c.p.c."), "d": {"id": "doc_cpc", "name": "c.p.c."},
                 "s": {"name": "480.0.0", "plain_text": ART_480[1], "titolo_articolo": ART_480[0]}}
                for n, c in refs if (str(n), str(c)) == ("480", "c.p.c.")]
    return fetch, (lambda subject, code: [])


REMEDY_REPLY = (T54.DRAFT.split("\n\n## 2.")[0] + "\n\n## 2. Rimedio\n\nAnna Corsi può intimare il pagamento con atto "
                "di precetto (art. 480 c.p.c.): Ettore Bassi non ha mai pagato quanto dovuto in base alla sentenza "
                "passata in giudicato.")


def _full(monkeypatch, tmp_path, env, title=True):
    import _fixture_79_15_0 as H
    asked = []

    def call(messages, max_tokens):
        asked.append(messages)
        return REMEDY_REPLY if "PARTE COME SCRITTA" in messages[-1].content else T54.DRAFT
    monkeypatch.setattr(O, "_default_call", call)
    monkeypatch.setattr(cenni, "graph_tools", _graph)
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "schede"))
    case = T54._fixture_case({"OPINION_WRITER": "true", **env})
    if title:
        case.TEXT = case.TEXT + TITLE_SENTENCE
    run = H.run(monkeypatch, tmp_path, case)
    assert run["answer"].strip() and not [f for f in run["failed"] if not f.startswith(("decompose_fetch:",
                                                                                         "general_fetch:"))]
    return run, asked


def test_a_full_answer_hands_the_remedy_rewrites_once_and_logs_once(monkeypatch, tmp_path):
    run, asked = _full(monkeypatch, tmp_path, {"REMEDY_BY_STAGE": "true"})
    lines = [d for d, _ in run["by"].get(RS.EVENT) or []]
    assert len(lines) == 1
    rec = lines[0]
    assert (rec["row_id"], rec["label"], rec["articles"], rec["handed"]) == ("C9", "Precetto", ["480 c.p.c."], True)
    assert rec["articles_not_in_corpus"] == [] and rec["section_found_before"] is False and rec["kept"] == "rewrite"
    writer_human = asked[0][-1].content
    assert "Rimedio per lo stato del procedimento: Precetto (art. 480 c.p.c.). Perché: creditore — " in writer_human
    assert "art. 480 c.p.c." in writer_human and RS.REMEDY_STATUS in writer_human
    assert len([a for a in asked if "PARTE COME SCRITTA" in a[-1].content]) == 1
    assert "## 2. Rimedio" in run["state"]["opinion_writer"]["text"]
    print("REMEDY_BY_STAGE_LINE", json.dumps(rec, ensure_ascii=False))


def test_a_full_answer_with_no_stage_is_the_switch_off_answer(monkeypatch, tmp_path):
    off, asked_off = _full(monkeypatch, tmp_path, {}, title=False)
    on_, asked_on = _full(monkeypatch, tmp_path / "on", {"REMEDY_BY_STAGE": "true"}, title=False)
    rec = [d for d, _ in on_["by"].get(RS.EVENT) or []]
    assert len(rec) == 1 and rec[0]["ran"] is False and rec[0]["why_not"] == AC.NO_STAGE
    assert on_["answer"] == off["answer"] and len(asked_on) == len(asked_off) == 1
    assert [m.content for m in asked_on[0]] == [m.content for m in asked_off[0]]


def test_a_full_answer_switch_off_nothing_of_this_runs(monkeypatch, tmp_path):
    run, asked = _full(monkeypatch, tmp_path, {})
    assert not run["by"].get(RS.EVENT) and RS.KEY not in run["state"] and RS.WORK not in run["state"]
    assert "Rimedio per lo stato" not in asked[0][-1].content and len(asked) == 1
    assert "remedy" not in (run["state"]["opinion_writer"].get("material") or {})


# --- switch off: .55.1's modules, from git ----------------------------------------------------------------------------

def _module_551(tmp_path, name):
    src = subprocess.run(["git", "show", f"{REF_551}:src/rag/{name}.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    path = tmp_path / f"{name}_551.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"src.rag._{name}551_ref", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "src.rag"
    spec.loader.exec_module(mod)
    if name == "act_choice":            # its table where today's module reads it
        mod.TABLE_FILE = AC.TABLE_FILE
    return mod


def test_switch_off_every_stage_reading_as_on_55_1(tmp_path, monkeypatch):
    monkeypatch.setenv("ACT_CHOOSE_BY_STAGE", "true")
    old = _module_551(tmp_path, "act_choice")
    cases = ALL_ROWS + [("x", "civile", "convenuto", "pre_filing", "Elena Fabbri ha ottenuto un decreto ingiuntivo "
                         "dichiarato esecutivo contro Marco Sala, che non ha pagato.")]
    for _, family, role, stage, text in cases:
        state, case = _opinion(family, role, stage, text)
        bp, posture = state["intake"]["blueprint"], state["posture"]
        assert AC.by_stage(state, bp, posture, case) == old.by_stage(state, bp, posture, case), text


def test_switch_off_the_shared_rewrite_as_on_55_1(tmp_path, monkeypatch):
    old = _module_551(tmp_path, "must_use")
    monkeypatch.setenv("WRITER_MUST_USE", "true")
    monkeypatch.setenv("WRITER_LINE_HOLDS", "true")
    results = []
    for mod in (MU, old):
        state = {"lang": "it"}
        call = T54.Call(reply=T54.REWRITE)
        out = mod.apply(state, T54.CLAIMANT, T54.LATE, T54.GIVEN, T54.TEXTS, T54.CASE, call=call, limit=100)
        for k in (MU.EVENT, MU.LINE_EVENT):
            state[k].pop("seconds", None)
        results.append((out, [[m.content for m in a] for a in call.asked], state))
    assert results[0] == results[1]


# --- smoke ------------------------------------------------------------------------------------------------------------

def test_smoke_remedies_lists_every_row_and_what_the_corpus_holds(capsys):
    import smoke_corpus
    holds = lambda labels: {x: x != "114 c.p.a." for x in labels}          # noqa: E731
    assert smoke_corpus.cmd_remedies(None, lookup=holds) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    rows = {x["row"]: x for x in lines if "row" in x}
    assert len(rows) == len(AC.table()["rows"]) == 22
    assert rows["A5"]["articles"] == {"112 c.p.a.": True, "114 c.p.a.": False} and rows["A5"]["label"] == \
        "Giudizio di ottemperanza"
    assert lines[-1] == {"summary": "remedies", "rows": 22, "articles": 26, "not_in_corpus": ["114 c.p.a."]}


def test_smoke_act_prints_the_remedy_up_to_handed(monkeypatch, tmp_path, capsys):
    import smoke_corpus
    case = tmp_path / "caso.txt"
    family, role, stage, text = NEW_ROWS[0][1:]
    state, bp, full = T52._staged(family, role, stage, text)
    case.write_text(full, encoding="utf-8")

    def intake_(text_):
        from src.rag.request_blueprint import ROUTE_ACT
        return {"route": ROUTE_ACT}

    def single_shot(body, lang, req, intake=None):
        choice = AD.choose(bp, state["posture"], body, state=state, act_path=True)
        return {"kind": "act", "choice": choice, "brief": {"atto": (choice.get("act") or {}).get("name")},
                "not_drafted": True}
    args = type("A", (), {"case": str(case)})()
    code = smoke_corpus.cmd_act(args, classify=lambda q: [], request_intake=intake_, single_shot=single_shot,
                                lookup=lambda labels: {x: True for x in labels})
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert code == 0 and lines[0]["switches"]["REMEDY_BY_STAGE"] is True
    rem = next(x[RS.EVENT] for x in lines if RS.EVENT in x)
    assert list(rem) == list(smoke_corpus.REMEDY_KEYS) and rem["handed"] is True
    assert (rem["row_id"], rem["label"], rem["articles"], rem["articles_not_in_corpus"]) == \
        ("P8", "Opposizione", ["461 c.p.p."], [])
    assert next(x[AC.STAGE_EVENT] for x in lines if AC.STAGE_EVENT in x)["row_id"] == "P8"
    assert not RS.enabled() and not AC.remedy_rules_on()        # the environment untouched


def test_smoke_documented():
    import smoke_corpus
    assert "remedies [--env F]" in smoke_corpus.__doc__ and "remedy_by_stage line" in smoke_corpus.__doc__
    doc = (ROOT / "docs" / "SMOKE_CORPUS.md").read_text(encoding="utf-8")
    assert "## remedies" in doc and "remedy_by_stage" in doc


# --- docs -------------------------------------------------------------------------------------------------------------

def test_the_flag_the_limits_and_the_copy():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `REMEDY_BY_STAGE` | false |" in flags
    assert "79.19.40.56" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for name in ("BLOCK", "BLOCK_NOTE", "HEADINGS", "REMEDY_SYSTEM", "REMEDY_ADD", "REMEDY_HEAD", "WHY_NOTE_SAME",
                 "REMEDY_STATUS"):
        assert f"remedy_by_stage.{name}" in copy
    for name in ("FINAL_JUDGMENT_RE", "NOT_COMPLIED_RE", "PENAL_DECREE_RE", "TITLE_RE", "NOT_PAID_RE"):
        assert f"act_choice.{name}" in copy
