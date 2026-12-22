"""79.19.40.52: acts drafted in one go (ACT_PICK_TEMPLATE, ACT_CHOOSE_BY_STAGE) and every part of a request
(REQUEST_ALL_PARTS) -- all off by default. Synthetic cases only: every case below is invented."""
import asyncio
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from src.rag import act_choice as AC
from src.rag import act_drafting as AD
from src.rag import opinion_writer as O
from src.rag import request_blueprint as RB
from src.rag import verbose_logger

import test_v79_19_40_37 as T37

ROOT = Path(__file__).resolve().parent.parent
REF_51 = "ae5b928"          # VERSION 79.19.40.51
SWITCHES = ("ACT_PICK_TEMPLATE", "ACT_CHOOSE_BY_STAGE", "REQUEST_ALL_PARTS")
ASK = " Il candidato rediga l'atto più opportuno."


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


def _ev(seen, event):
    return [d for e, d in seen if e == event]


def test_the_switches_default_off():
    assert not AC.pick_on() and not AC.by_stage_on() and not RB.all_parts_on() and not AC.new_log()


# --- part 1: the template picked -------------------------------------------------------------------------------------------

CANDS = [{"key": "appello_motivi", "label": "Atto di appello", "sublabel": "con motivi", "score": 0.71},
         {"key": "appello_breve", "label": "Motivi di appello", "sublabel": "breve", "score": 0.69}]


def _step(cands, catalog=T37.CATALOG):
    gen = T37._Gen()
    prep = T37._prep()
    step = AD.on_template(prep, lambda q: [dict(c) for c in cands], gen, catalog,
                          call=lambda m, k: "## Diritto\nMotivo.")
    return prep, step, gen


def test_two_templates_above_the_score_the_top_one_drafted_no_question(monkeypatch, logged):
    monkeypatch.setenv("ACT_PICK_TEMPLATE", "true")
    prep, step, gen = _step(CANDS)
    assert step["used"] == AD.USED_TEMPLATE and step["doc_type"] == "appello_motivi" and step["pending"] is None
    assert [k for _, k in gen.calls] == ["appello_motivi"] and step["candidates"] == []
    assert step["head"] == "Modello usato: Atto di appello (con motivi). Altri modelli disponibili: Motivi di appello."
    kept = step["kept"]
    assert kept["stage"] == AD.STAGE_ALTERNATIVES and [c["key"] for c in kept["candidates"]] == ["appello_breve"]
    assert kept["brief"] == prep["brief"] and kept["used"] == "appello_motivi"
    answer = AD.compose(prep, step["body"], step["line"], step["head"])
    assert answer.index(AD.act_line(prep["choice"])) < answer.index(step["head"]) < answer.index("DOCUMENTO")
    line = _ev(logged, AC.CHOICE_EVENT)
    assert len(line) == 1 and line[0]["picked"] == {"key": "appello_motivi", "label": "Atto di appello"}
    assert line[0]["asked"] is False and line[0]["named_act"] == "Atto di appello"
    assert line[0]["candidates"] == [{"label": "Atto di appello", "sublabel": "con motivi", "score": 0.71},
                                     {"label": "Motivi di appello", "sublabel": "breve", "score": 0.69}]
    assert line[0]["why"] == AC.WHY_PICKED.format(score=0.71, floor=AC.min_score())


def test_none_reaching_the_score_today_s_variants_question(monkeypatch, logged):
    monkeypatch.setenv("ACT_PICK_TEMPLATE", "true")
    monkeypatch.setenv("ACT_PICK_MIN_SCORE", "0.8")
    _prep, step, gen = _step(CANDS)
    assert step["used"] == AD.USED_VARIANTS and step["pending"]["stage"] == AD.STAGE_VARIANTS and gen.calls == []
    assert "head" not in step and "kept" not in step and step["candidates"] == CANDS
    assert step["body"] == AD.variants_text("Atto di appello", CANDS)
    line = _ev(logged, AC.CHOICE_EVENT)
    assert len(line) == 1 and line[0]["asked"] is True and line[0]["picked"] is None
    assert line[0]["why"] == AC.WHY_BELOW.format(score=0.71, floor=0.8)


def test_the_min_score_defaults_to_the_search_s_floor(monkeypatch):
    from src.rag import template_selection
    assert AC.min_score() == template_selection.FLOOR
    monkeypatch.setenv("ACT_PICK_MIN_SCORE", "0.75")
    assert AC.min_score() == 0.75
    monkeypatch.setenv("ACT_PICK_MIN_SCORE", "alto")
    assert AC.min_score() == template_selection.FLOOR


def test_a_score_missing_is_never_picked(monkeypatch):
    monkeypatch.setenv("ACT_PICK_TEMPLATE", "true")
    assert AC.picked([{"key": "a", "score": None}, {"key": "b", "score": None}]) is None
    assert AC.picked([dict(CANDS[0])]) is None         # one template: today's single-template path


def test_two_templates_sharing_a_label_are_told_apart_by_the_sublabel():
    tar = [{"key": "tar_1", "label": "Ricorso al TAR", "sublabel": "annullamento", "score": 0.8},
           {"key": "tar_2", "label": "Ricorso al TAR", "sublabel": "silenzio", "score": 0.78},
           {"key": "tar_3", "label": "Motivi aggiunti", "sublabel": "", "score": 0.77}]
    assert AC.pick_line(tar[0], tar) == ("Modello usato: Ricorso al TAR (annullamento). Altri modelli disponibili: "
                                         "Ricorso al TAR (silenzio), Motivi aggiunti.")
    kept = {"stage": AD.STAGE_ALTERNATIVES, "candidates": tar[1:]}
    assert AD.picked(kept, "usa il ricorso al TAR")["key"] == "tar_2"
    assert AD.picked(kept, "2") is None                # the line lists no numbers
    assert AD.picked({"stage": AD.STAGE_VARIANTS, "candidates": tar}, "2")["key"] == "tar_2"     # today's, unchanged


def _module_51(tmp_path, name):
    src = subprocess.run(["git", "show", f"{REF_51}:src/rag/{name}.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    path = tmp_path / f"{name}51.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"src.rag._{name}51_ref", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "src.rag"
    spec.loader.exec_module(mod)
    if name == "act_drafting":      # its data files where the repo keeps them (the copy sits in a temporary folder)
        mod._DATA, mod.TABLE_FILE, mod.SKELETON_FILE = AD._DATA, AD.TABLE_FILE, AD.SKELETON_FILE
    return mod


@pytest.mark.parametrize("cands", [CANDS, CANDS[:1], []])
def test_with_the_switches_off_the_template_step_and_its_logs_are_51_s(monkeypatch, tmp_path, cands):
    old = _module_51(tmp_path, "act_drafting")
    out = []
    for mod in (old, AD):
        seen = []
        monkeypatch.setattr(verbose_logger, "vlog", lambda e, d=None, *a, seen=seen, **k: seen.append((e, d)))
        gen = T37._Gen()
        step = mod.on_template(T37._prep(), lambda q: [dict(c) for c in cands], gen, T37.CATALOG,
                               call=lambda m, k: "## Diritto\nMotivo.")
        # 79.19.40.57 (Repair 1, no switch): the act's writing step logs its own writer_context -- the rest as .51's
        seen = [x for x in seen if x[0] != "writer_context"]
        out.append((step, gen.calls, seen, mod.compose(T37._prep(), step["body"], step["line"])))
    assert out[0] == out[1]


def test_with_the_switches_off_choose_and_its_log_are_51_s(monkeypatch, tmp_path):
    old = _module_51(tmp_path, "act_drafting")
    for bp, posture, case in [({"act": {"named": True, "name": "Ricorso per cassazione"}}, {}, ""),
                              ({"act": {"named": False}, "stage": "impugnazione"},
                               {"family": "penale", "role": "imputato", "stage": "impugnazione"},
                               "Alfa è stato condannato dal Tribunale."),
                              ({"act": {"named": False}}, {"family": "civile", "role": "attore"}, "Un fatto.")]:
        out = []
        for mod in (old, AD):
            seen = []
            monkeypatch.setattr(verbose_logger, "vlog", lambda e, d=None, *a, seen=seen, **k: seen.append((e, d)))
            out.append((mod.choose(bp, posture, case), seen))
        assert out[0] == out[1]


# --- part 1 through the API: the act drafted, the others kept for the next message -----------------------------------------

@pytest.fixture
def api(monkeypatch):
    import src.chatbot.api as api
    monkeypatch.setattr(api.chatbot, "_save_sessions", lambda *a, **k: None)
    monkeypatch.setattr(api, "vlog", lambda *a, **k: None)
    monkeypatch.setattr(api, "_get_cached_sections", lambda s: [])
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.setenv("ACT_DRAFTING", "true")
    return api


def test_api_the_act_drafted_on_the_best_template_then_another_by_its_name(api, monkeypatch):
    from src.rag import interactive_flow as flow
    monkeypatch.setenv("ACT_PICK_TEMPLATE", "true")
    monkeypatch.setattr(flow, "single_shot", lambda *a, **k: T37._prep())
    monkeypatch.setattr(api, "classify_system_template", lambda q, lang, top_k=5: [dict(c) for c in CANDS])
    monkeypatch.setattr(api, "SYSTEM_TEMPLATES_BY_KEY", T37.CATALOG)
    monkeypatch.setattr(AD, "_default_call", lambda m, k: "## Diritto\nMotivo.")
    seen = []
    monkeypatch.setattr(api, "_run_generation_sync", lambda m, lang, key, cached=None, studio="": seen.append(key)
                        or {"draft": f"DOC {key}", "case_details": {}, "sources": [], "doc_type": key})
    session = T37._Session()
    got = asyncio.run(api._act_case(session, "sid", "un caso narrato", "it", {"route": RB.ROUTE_ACT}))
    assert got.status_messages == ["act_mode"] and got.generation_candidates == [] and seen == ["appello_motivi"]
    assert "Modello usato: Atto di appello (con motivi)." in got.answer and "DOC appello_motivi" in got.answer
    assert "dimmi quale preferisci" not in got.answer
    kept = session.messages[-1].metadata["act_pending"]
    assert kept["stage"] == AD.STAGE_ALTERNATIVES
    assert asyncio.run(api._act_variant_turn(session, "sid", "Quali sono i termini?", None, None)) is None
    again = asyncio.run(api._act_variant_turn(session, "sid", "Usa i motivi di appello", None, None))
    assert seen == ["appello_motivi", "appello_breve"] and "DOC appello_breve" in again.answer
    assert again.status_messages == ["act_mode"] and "act_pending" not in (session.messages[-1].metadata or {})


def test_api_with_the_switch_off_the_variants_question_as_today(api, monkeypatch):
    from src.rag import interactive_flow as flow
    monkeypatch.setattr(flow, "single_shot", lambda *a, **k: T37._prep())
    monkeypatch.setattr(api, "classify_system_template", lambda q, lang, top_k=5: [dict(c) for c in CANDS])
    monkeypatch.setattr(api, "SYSTEM_TEMPLATES_BY_KEY", T37.CATALOG)
    monkeypatch.setattr(AD, "_default_call", lambda m, k: "## Diritto\nMotivo.")
    monkeypatch.setattr(api, "_run_generation_sync", T37._never)
    session = T37._Session()
    got = asyncio.run(api._act_case(session, "sid", "un caso narrato", "it", {"route": RB.ROUTE_ACT}))
    assert got.status_messages == ["act_variants"] and "Modello usato" not in got.answer
    assert session.messages[-1].metadata["act_pending"]["stage"] == AD.STAGE_VARIANTS


# --- part 2: the act by area, side and stage ------------------------------------------------------------------------------

def _staged(family, role, stage, text, stage_conf="rule", role_conf="rule", named=""):
    bp = {"asked": "atto", "act": {"named": bool(named), "name": named}, "stage": stage, "stage_from": "intake"}
    state = {"intake": {"stage": stage, "confidence": {"stage": stage_conf, "role": role_conf}, "blueprint": bp},
             "posture": {"family": family, "role": role, "stage": stage}}
    return state, bp, text + ASK


ROWS = [
    ("P1", "penale", "imputato", "impugnazione",
     "Mario Rossi è stato condannato dal Tribunale di Pavia a due anni di reclusione per furto."),
    ("P2", "penale", "imputato", "impugnazione",
     "Mario Rossi era imputato di furto. La Corte d'appello di Milano ha confermato la condanna di Mario Rossi."),
    ("P3", "penale", "imputato", "indagini",
     "Mario Rossi è indagato per rapina. Il GIP ha disposto nei confronti di Mario Rossi la custodia cautelare in carcere."),
    ("P4", "penale", "imputato", "indagini",
     "A Mario Rossi è stato notificato l'avviso di conclusione delle indagini ex art. 415-bis c.p.p. per truffa."),
    ("P5", "penale", "persona_offesa", "indagini",
     "Mario Rossi ha denunciato Bianchi per lesioni. Il pubblico ministero ha chiesto l'archiviazione del procedimento."),
    ("P6", "penale", "persona_offesa", "pre_filing",
     "Ieri Bianchi ha sottratto a Mario Rossi il portafoglio davanti alla stazione."),
    ("P7", "penale", "imputato", "esecuzione",
     "La sentenza di condanna di Mario Rossi è divenuta irrevocabile e il giudice ha disposto la confisca dell'auto."),
    ("C1", "civile", "convenuto", "primo_grado",
     "La società Alfa ha notificato a Mario Rossi un atto di citazione davanti al Tribunale di Roma."),
    # 79.19.40.55: the claimant's pending suit (the row added after C1)
    ("C8", "civile", "attore", "primo_grado",
     "Mario Rossi ha convenuto la società Alfa davanti al Tribunale di Roma e la causa è pendente."),
    ("C2", "civile", "convenuto", "primo_grado",
     "La società Alfa ha depositato un ricorso ex art. 700 c.p.c. contro Mario Rossi e l'udienza è fissata."),
    ("C3", "civile", "convenuto", "primo_grado",
     "A Mario Rossi è stato notificato un decreto ingiuntivo per 10.000 euro chiesto dalla banca Beta."),
    ("C4", "civile", "attore", "impugnazione",
     "Il Tribunale di Pavia ha rigettato la domanda di Mario Rossi con sentenza n. 12/2026."),
    ("C5", "civile", "convenuto", "esecuzione",
     "La banca Beta ha notificato a Mario Rossi un atto di precetto e ha poi avviato il pignoramento del conto."),
    ("C6", "lavoro", "attore", "pre_filing",
     "Mario Rossi lavorava per la società Alfa ed è stato licenziato senza preavviso."),
    ("C7", "civile", "attore", "pre_filing",
     "Mario Rossi ha prestato 5.000 euro a Bianchi, che non li ha restituiti."),
    ("A1", "amministrativo", "attore", "pre_filing",
     "Il Comune di Pavia ha respinto l'istanza di permesso di costruire presentata da Mario Rossi."),
    ("A2", "amministrativo", "attore", "pre_filing",
     "Mario Rossi ha presentato un'istanza al Comune di Pavia, che non ha mai risposto."),
    ("A3", "amministrativo", "convenuto", "primo_grado",
     "La società Beta ha proposto ricorso al TAR Lombardia contro l'aggiudicazione disposta dal Comune di Pavia."),
    ("A4", "amministrativo", "attore", "impugnazione",
     "Il TAR Lombardia ha respinto il ricorso di Mario Rossi con sentenza n. 100/2026."),
]


@pytest.mark.parametrize("row_id, family, role, stage, text", ROWS, ids=[r[0] for r in ROWS])
def test_each_table_row_reached_by_an_invented_case(row_id, family, role, stage, text):
    state, bp, case = _staged(family, role, stage, text)
    got = AC.by_stage(state, bp, state["posture"], case)
    row = next(r for r in AC.table()["rows"] if r["id"] == row_id)
    assert (got["row_id"], got["act"]) == (row_id, row["act"]), got
    assert got["stage"] == row["stage"] and got["how_stage_found"]


def test_every_row_of_the_table_has_a_case_above_and_the_table_is_a_draft():
    data = json.loads((ROOT / "data" / "act_choice.json").read_text(encoding="utf-8"))
    # 79.19.40.56 (REMEDY_BY_STAGE): P8, C9 and A5 and their stages, each with a case in test_v79_19_40_56.py; every
    # row's «remedy»
    assert {r["id"] for r in data["rows"]} == {r[0] for r in ROWS} | {"P8", "C9", "A5"}
    assert data["status"] == "bozza" and all(r["status"] == "bozza" for r in data["rows"])
    assert all(set(r) == {"id", "area", "client", "stage", "act", "remedy", "status"} for r in data["rows"])
    assert all(r["client"] in data["clients"] and r["stage"] in data["stages"] for r in data["rows"])
    assert "non sono dell'avvocato" in data["_about"]


def test_the_chosen_act_s_line_and_the_catalogue_query(monkeypatch, logged):
    monkeypatch.setenv("ACT_CHOOSE_BY_STAGE", "true")
    state, bp, case = _staged(*ROWS[0][1:])
    choice = AD.choose(bp, state["posture"], case, state=state, act_path=True)
    assert choice["source"] == AD.SOURCE_STAGE and choice["act"]["name"] == "Atto di appello"
    assert AD.act_line(choice) == "Atto scelto: Atto di appello. Perché: imputato — condanna in primo grado."
    assert AD.template_query({"atto": choice["act"]["name"], "famiglia": "penale"}) == "Atto di appello penale"
    line = _ev(logged, AC.STAGE_EVENT)
    assert len(line) == 1 and line[0]["row_id"] == "P1" and line[0]["fallback_question"] is False
    assert line[0]["how_stage_found"].startswith("parole del caso") and line[0]["area"] == "penale"
    assert _ev(logged, AC.CHOICE_EVENT) == []         # written once, later (the template step or the question)


def test_no_stage_established_today_s_question(monkeypatch, logged):
    monkeypatch.setenv("ACT_CHOOSE_BY_STAGE", "true")
    state, bp, case = _staged("penale", "imputato", "pre_filing", "Mario Rossi è amico di Bianchi.",
                              stage_conf="default")
    choice = AD.choose(bp, state["posture"], case, state=state, act_path=True)
    assert choice["source"] == AD.SOURCE_ASKED and choice["act"] is None
    assert AD.compose({"choice": choice, "premise": "P"}).endswith(AD.ASK_NONE)
    line = _ev(logged, AC.STAGE_EVENT)[0]
    assert line["row_id"] is None and line["fallback_question"] is True and line["why"] == AC.NO_STAGE


def test_the_side_not_established_today_s_choice(monkeypatch, logged):
    monkeypatch.setenv("ACT_CHOOSE_BY_STAGE", "true")
    state, bp, case = _staged(*ROWS[7][1:4], ROWS[7][4], role_conf="default")
    choice = AD.choose(bp, state["posture"], case, state=state, act_path=True)
    assert choice["source"] != AD.SOURCE_STAGE
    line = _ev(logged, AC.STAGE_EVENT)[0]
    assert line["row_id"] is None and line["why"] == AC.NO_SIDE and line["stage"] == "causa_pendente"


def test_a_named_act_the_table_is_not_used(monkeypatch, logged):
    monkeypatch.setenv("ACT_CHOOSE_BY_STAGE", "true")
    state, bp, case = _staged(*ROWS[0][1:], named="Ricorso per cassazione")
    choice = AD.choose(bp, state["posture"], case, state=state, act_path=True)
    assert choice["source"] == AD.SOURCE_NAMED and choice["act"]["name"] == "Ricorso per cassazione"
    line = _ev(logged, AC.STAGE_EVENT)[0]
    assert line["row_id"] is None and line["act"] is None and line["why"] == AC.NAMED


def test_the_opinion_s_offer_never_reads_the_table(monkeypatch, logged):
    monkeypatch.setenv("ACT_CHOOSE_BY_STAGE", "true")
    state, bp, case = _staged(*ROWS[0][1:])
    choice = AD.choose(bp, state["posture"], case)          # act_offer / named_section: no act_path
    assert choice["source"] != AD.SOURCE_STAGE and _ev(logged, AC.STAGE_EVENT) == []
    assert _ev(logged, AC.CHOICE_EVENT) == [{"source": choice["source"], "rows_matched": choice["rows_matched"],
                                            "acts": [a["name"] for a in choice["acts"]]}]


@pytest.mark.parametrize("text, stage", [
    ("Mario Rossi rischia di essere condannato dal Tribunale.", ""),              # feared, not given
    ("Mario Rossi potrebbe ricevere l'avviso ex art. 415-bis c.p.p.", ""),         # hypothetical
    ("La sentenza di condanna di Mario Rossi è divenuta irrevocabile.", ""),      # no enforcement question
])
def test_a_word_not_stated_as_a_fact_establishes_no_stage(text, stage):
    state, bp, case = _staged("penale", "imputato", "indagini", text, stage_conf="default")
    assert AC.by_stage(state, bp, state["posture"], case)["stage"] == stage


def test_the_request_s_own_sentence_establishes_no_stage():
    state, bp, _case = _staged("penale", "imputato", "indagini", "", stage_conf="default")
    case = "Mario Rossi è amico di Bianchi. Il candidato rediga l'atto più opportuno contro la custodia cautelare."
    assert AC.by_stage(state, bp, state["posture"], case)["stage"] == ""


def test_a_losing_party_needs_the_judgment_against_the_client():
    state, bp, case = _staged("civile", "convenuto", "impugnazione",
                              "Il Tribunale di Pavia ha rigettato la domanda della società Alfa contro Mario Rossi.")
    got = AC.by_stage(state, bp, state["posture"], case)
    assert got["stage"] == "sentenza_primo_grado" and got["against_client"] is False and got["row_id"] is None


def test_a_payment_order_already_opposed_is_no_payment_order_stage():
    state, bp, case = _staged("civile", "convenuto", "primo_grado",
                              "A Mario Rossi è stato notificato un decreto ingiuntivo. Mario Rossi ha proposto "
                              "opposizione davanti al Tribunale.")
    got = AC.by_stage(state, bp, state["posture"], case)
    assert got["stage"] == "opposizione_pendente" and got["row_id"] is None


def test_prepared_on_the_act_path_logs_the_question_s_act_choice_once(monkeypatch, logged):
    monkeypatch.setenv("ACT_CHOOSE_BY_STAGE", "true")
    state, bp, case = _staged("penale", "imputato", "pre_filing", "Mario Rossi è amico di Bianchi.",
                              stage_conf="default")
    state.update(T37._state())
    state["posture"] = {"family": "penale", "role": "imputato", "stage": "pre_filing"}
    state["intake"] = {"stage": "pre_filing", "confidence": {"stage": "default", "role": "rule"}, "blueprint": bp}
    state["act_material"] = {**T37.MATERIAL, "case": case}
    prep = AD.prepared(state, act_path=True)
    assert prep["answer"] and not prep["choice"]["act"]
    line = _ev(logged, AC.CHOICE_EVENT)
    assert len(line) == 1 and line[0]["asked"] is True and line[0]["why"] == AC.WHY_QUESTION
    assert len(_ev(logged, AC.STAGE_EVENT)) == 1


# --- part 3: every part of a request -----------------------------------------------------------------------------------------

STORY = ("Mario Rossi ha acquistato un'auto usata dalla società Alfa. Dopo una settimana il motore si è rotto e la "
         "società Alfa rifiuta la riparazione. ")


def _read(ending, on, monkeypatch):
    monkeypatch.setenv("REQUEST_ALL_PARTS", "true" if on else "false")
    return RB.read(STORY + ending, call=T37._never, log=False)


def test_institutes_and_the_actions_both_parts_in_order(monkeypatch):
    ending = "Previa illustrazione degli istituti sottesi al caso, esponga le azioni esperibili."
    off = _read(ending, False, monkeypatch)
    assert (off["asked"], off["also"]) == ("istituti", []) and "parts" not in off
    on = _read(ending, True, monkeypatch)
    assert (on["asked"], on["also"], on["parts"]) == ("parere", ["istituti"], ["istituti", "parere"])
    assert RB.recipe(on)["form"] == "parere" and RB.recipe(on)["also"] == ["istituti"]
    assert not RB.opinion_first(on)


def test_the_opinion_asked_first_then_the_institutes(monkeypatch):
    on = _read("Esponga i rimedi esperibili e illustri gli istituti sottesi al caso.", True, monkeypatch)
    assert on["parts"] == ["parere", "istituti"] and RB.opinion_first(on)


def test_offences_and_the_defence_line(monkeypatch):
    ending = "Il candidato individui le fattispecie configurabili e prospetti la linea difensiva."
    assert _read(ending, False, monkeypatch)["also"] == []
    on = _read(ending, True, monkeypatch)
    assert on["parts"] == ["istituti", "parere"] and (on["asked"], on["also"]) == ("parere", ["istituti"])


@pytest.mark.parametrize("ending", [
    "Illustri gli istituti sottesi al caso.",
    "Illustri gli istituti a tutela del consumatore.",               # «a tutela di» is no opinion part
    "Quali rimedi ha Mario Rossi?",
    "Il candidato rediga l'atto più opportuno.",
])
def test_a_single_part_request_is_read_as_today(ending, monkeypatch):
    assert _read(ending, True, monkeypatch) == _read(ending, False, monkeypatch)


def test_an_act_with_another_part_the_act_first_and_the_opinion_not_written(monkeypatch):
    on = _read("Il candidato rediga l'atto più opportuno e indichi i rimedi esperibili.", True, monkeypatch)
    assert on["asked"] == "atto" and on["parts"] == ["atto", "parere"]
    line = RB.parts_line(on)
    assert [p["in_answer"] for p in line["recipe_per_part"]] == [RB.IN_ATTO, RB.IN_ATTO_NOT]
    assert line["recipe_per_part"][1]["recipe"] == "case_first/parere"


def test_the_request_parts_line_once_from_applied(monkeypatch, logged):
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.setenv("REQUEST_ALL_PARTS", "true")
    message = STORY + "Previa illustrazione degli istituti sottesi al caso, esponga le azioni esperibili."
    RB.applied({"deliverable": "parere", "route": "case_first", "rito": "civile", "stage": "pre_filing"}, message,
               call=T37._never)
    line = _ev(logged, RB.PARTS_EVENT)
    assert line == [{"parts": ["istituti", "parere"], "composed": "case_first/parere+istituti", "recipe_per_part": [
        {"part": "istituti", "recipe": "case_first/istituti", "in_answer": RB.IN_ISTITUTI_FIRST},
        {"part": "parere", "recipe": "case_first/parere", "in_answer": RB.IN_PARERE}]}]
    monkeypatch.setenv("REQUEST_ALL_PARTS", "false")
    logged.clear()
    RB.applied({"deliverable": "parere", "route": "case_first", "rito": "civile", "stage": "pre_filing"}, message,
               call=T37._never)
    assert _ev(logged, RB.PARTS_EVENT) == []


def test_the_request_line_lists_the_parts_in_the_order_asked(monkeypatch):
    monkeypatch.setenv("ANSWER_STATES_REQUEST", "true")
    bp = {"asked": "parere", "also": ["istituti"], "parts": ["istituti", "parere"]}
    today = RB.request_line(bp)
    monkeypatch.setenv("REQUEST_ALL_PARTS", "true")
    assert RB.request_line(bp) == "Richiesta letta: istituti che il caso solleva e parere."
    assert today.startswith("Richiesta letta: parere e ")


def test_the_institutes_section_follows_the_opinion_when_asked_after(monkeypatch):
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.setenv("REQUEST_ALL_PARTS", "true")
    prose = ("## Istituti in gioco\n\nDiritto sostanziale:\n- La servitù di passaggio (art. 1062 c.c.)\n\n"
             "## Linea\n\nIl parere sulla servitù (art. 1062 c.c.).")
    state = {**T37.R33._state(), "intake": {"blueprint": {"asked": "parere", "also": ["istituti"],
                                                          "parts": ["parere", "istituti"]}}}
    out, _seen = T37._istituti_write(monkeypatch, prose, state)
    assert out["text"].index("## Linea") < out["text"].index("## Istituti in gioco")
    assert out["checks"]["istituti_opening"]["after"] is True
    state["intake"]["blueprint"]["parts"] = ["istituti", "parere"]
    out, _seen = T37._istituti_write(monkeypatch, prose, state)
    assert out["text"].index("## Istituti in gioco") < out["text"].index("## Linea")


def test_istituti_after_leaves_a_text_without_the_section():
    assert O.istituti_after("## Linea\n\nTesto.") == ("## Linea\n\nTesto.", False)
    text, moved = O.istituti_after("## Istituti in gioco\n\n- a (art. 1 c.c.)\n\n## Linea\n\nTesto.\n")
    assert moved and text == "## Linea\n\nTesto.\n\n## Istituti in gioco\n\n- a (art. 1 c.c.)\n"


# --- end to end on the 79.15.0 fixture (an invented penal case) --------------------------------------------------------------

def _fixture(env, text=None):
    import test_v79_15_0_fixture_penal as PENAL

    class C:
        pass
    c = C()
    for k in dir(PENAL):
        if not k.startswith("__"):
            setattr(c, k, getattr(PENAL, k))
    c.ENV = {**dict(getattr(PENAL, "ENV", None) or {}), **env}
    if text is not None:
        c.TEXT = text
    return c


def _run(monkeypatch, tmp_path, env, text=None):
    import _fixture_79_15_0 as H
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "schede"))
    return H.run(monkeypatch, tmp_path, _fixture(env, text))


BASE = {"REQUEST_TYPES": "true", "ACT_DRAFTING": "true"}
ALL_ON = {k: "true" for k in SWITCHES}


def test_every_switch_on_an_opinion_answer_is_unchanged(monkeypatch, tmp_path):
    off = _run(monkeypatch, tmp_path, BASE)
    on = _run(monkeypatch, tmp_path / "on", {**BASE, **ALL_ON})
    assert off["out"]["kind"] == "answer" and off["answer"].strip()
    assert on["answer"] == off["answer"]
    assert _ev([(e, d) for e, d, _ in on["events"]], AC.STAGE_EVENT) == []


ACT_CASE = ("Assisto la società Ferramenta Lunardi, persona offesa. Dario Melis lavorava come cassiere presso la "
            "società Ferramenta Lunardi e custodiva la cassa del negozio. Dario Melis ha trattenuto 4.000 euro degli "
            "incassi. La società Ferramenta Lunardi ha denunciato Dario Melis per appropriazione indebita. Il pubblico "
            "ministero ha chiesto l'archiviazione del procedimento. Il candidato rediga l'atto più opportuno.")
CASE_415 = ("Assisto Dario Melis, indagato per appropriazione indebita. Dario Melis lavorava come cassiere presso la "
            "società Ferramenta Lunardi e custodiva la cassa del negozio. Secondo la Procura, Dario Melis ha trattenuto "
            "4.000 euro degli incassi. A Dario Melis è stato notificato l'avviso di conclusione delle indagini ex art. "
            "415-bis c.p.p. Il candidato rediga l'atto più opportuno.")
OPPOSIZIONE = "Opposizione alla richiesta di archiviazione"


def test_an_unnamed_act_is_chosen_by_stage_end_to_end(monkeypatch, tmp_path):
    run = _run(monkeypatch, tmp_path, {**BASE, **ALL_ON}, ACT_CASE)
    out = run["out"]
    events = [(e, d) for e, d, _ in run["events"]]
    assert out["kind"] == "act" and not out.get("answer") and not out.get("not_drafted")
    assert out["choice"]["source"] == AD.SOURCE_STAGE and out["choice"]["act"]["name"] == OPPOSIZIONE
    assert out["brief"]["atto"] == OPPOSIZIONE
    stage = _ev(events, AC.STAGE_EVENT)
    assert len(stage) == 1 and stage[0]["row_id"] == "P5" and stage[0]["stage"] == "richiesta_archiviazione"
    assert stage[0]["client"] == "persona_offesa" and stage[0]["fallback_question"] is False
    assert len(_ev(events, RB.PARTS_EVENT)) == 1 and _ev(events, AC.CHOICE_EVENT) == []
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda e, d=None, *a, **k: seen.append((e, d)))
    gen = T37._Gen()
    step = AD.on_template(out, lambda q: [{"key": "opp_arch", "label": OPPOSIZIONE, "sublabel": "art. 410 c.p.p.",
                                           "score": 0.74},
                                          {"key": "opp_arch_gip", "label": "Opposizione all'archiviazione",
                                           "sublabel": "udienza camerale", "score": 0.7}], gen, {},
                          call=lambda m, k: "## Diritto\nMotivo.")
    assert [k for _, k in gen.calls] == ["opp_arch"]
    answer = AD.compose(out, step["body"], step["line"], step.get("head") or "")
    assert (f"Atto scelto: {OPPOSIZIONE}. Perché: persona offesa — il pubblico ministero ha chiesto l'archiviazione."
            in answer)
    assert (f"Modello usato: {OPPOSIZIONE} (art. 410 c.p.p.). Altri modelli disponibili: Opposizione "
            "all'archiviazione." in answer)
    line = _ev(seen, AC.CHOICE_EVENT)
    assert len(line) == 1 and line[0]["source"] == AD.SOURCE_STAGE and line[0]["asked"] is False
    assert line[0]["picked"]["key"] == "opp_arch"


def test_a_chosen_act_not_drafted_for_want_of_a_defence_ground_logs_its_act_choice_once(monkeypatch, tmp_path):
    run = _run(monkeypatch, tmp_path, {**BASE, **ALL_ON}, CASE_415)
    out = run["out"]
    events = [(e, d) for e, d, _ in run["events"]]
    assert out["choice"]["act"]["name"] == "Memoria difensiva ex art. 415-bis c.p.p."
    assert _ev(events, AC.STAGE_EVENT)[0]["row_id"] == "P4"
    assert out["not_drafted"] is True           # 79.19.40.40 (part 3d), unchanged: no defence ground, no act
    line = _ev(events, AC.CHOICE_EVENT)
    assert len(line) == 1 and line[0]["why"] == AC.WHY_NOT_DRAFTED and line[0]["asked"] is True


def test_a_fact_ending_on_a_code_s_abbreviation_before_the_request_is_read():
    assert AC.fact_sentences(CASE_415)[-1] == ("A Dario Melis è stato notificato l'avviso di conclusione delle "
                                               "indagini ex art. 415-bis c.p.p.")


# --- smoke_corpus.py act -----------------------------------------------------------------------------------------------------

def test_smoke_act_prints_the_three_lines_and_drafts_nothing(monkeypatch, tmp_path, capsys):
    import smoke_corpus
    case = tmp_path / "caso.txt"
    case.write_text(ACT_CASE, encoding="utf-8")

    def intake_(text):
        from src.rag import verbose_logger as V
        V.vlog(RB.PARTS_EVENT, {"parts": ["atto"], "recipe_per_part": [], "composed": "act_case/atto"})
        return {"route": RB.ROUTE_ACT}

    def single_shot(body, lang, req, intake=None):
        prep = T37._prep()
        prep["choice"] = {**prep["choice"], "source": AD.SOURCE_STAGE}
        from src.rag import verbose_logger as V
        V.vlog(AC.STAGE_EVENT, {"row_id": "P1"})
        return prep
    args = type("A", (), {"case": str(case)})()
    code = smoke_corpus.cmd_act(args, classify=lambda q: [dict(c) for c in CANDS], request_intake=intake_,
                                single_shot=single_shot)
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    # 79.19.40.56: REMEDY_BY_STAGE read on too, and the remedy_by_stage line (here: the act's choice never reached)
    assert code == 0 and lines[0]["switches"] == {**{k: True for k in SWITCHES}, "REMEDY_BY_STAGE": True}
    assert lines[1][AC.CHOICE_EVENT]["picked"]["key"] == "appello_motivi"
    assert lines[2] == {AC.STAGE_EVENT: {"row_id": "P1"}} and lines[3][RB.PARTS_EVENT]["composed"] == "act_case/atto"
    assert lines[4]["remedy_by_stage"]["ran"] is False and lines[4]["remedy_by_stage"]["handed"] is False
    assert lines[5] == {"route": RB.ROUTE_ACT, "act": "Atto di appello", "source": AD.SOURCE_STAGE,
                        "template": "appello_motivi", "question": False, "drafted": False}
    assert not AC.pick_on() and not RB.all_parts_on()      # the environment untouched


def test_smoke_act_in_the_parser_and_the_docs():
    import smoke_corpus
    assert "act --case PATH [--env F]" in smoke_corpus.__doc__
    assert "## act" in (ROOT / "docs" / "SMOKE_CORPUS.md").read_text(encoding="utf-8")


# --- docs ----------------------------------------------------------------------------------------------------------------------

def test_the_flag_and_setting_rows():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    for name in SWITCHES:
        assert f"| `{name}` | false |" in flags
    assert "`ACT_PICK_MIN_SCORE`" in flags
    assert "79.19.40.52" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")


def test_the_new_lines_are_drafts_in_the_copy_review():
    review = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for text in ("Modello usato: {used}. Altri modelli disponibili: {others}.",
                 "Atto scelto: {act}. Perché: {client} — {stage}."):
        assert text in review
