"""79.19.40.37 (REQUEST_TYPES): the request's blueprint (step 1), the recipes (step 2), an act from a case or a document
(step 3), the act on a catalogue template (step 4). Synthetic narratives, invented article numbers and names, mocked
model, catalogue and generator only; no graph, no server."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from src.rag import act_drafting as AD  # noqa: E402
from src.rag import intake as IN  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import request_blueprint as RB  # noqa: E402
from src.rag import verbose_logger  # noqa: E402

FLAGS_MD = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
COPY_MD = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")


def _never(*a, **k):
    raise AssertionError("no model call expected")


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.setenv("ACT_DRAFTING", "true")   # 79.19.40.41: drafting from a case is its own switch


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


# --- step 1: the reading ------------------------------------------------------------------------------------------------
# a narrative whose words mislead: a «parere» of someone else, a «ricorso» thought of, «istituti» of credit, an «atto»
# received -- none of them the request
BODY = ("Alfa Rossi ha acquistato da Beta Neri un'auto usata il 3 marzo. Dopo un mese il motore si è rotto e Beta ha "
        "inviato un atto in cui nega ogni responsabilità, citando un parere del suo consulente. Alfa aveva già pensato "
        "a un ricorso e agli istituti di credito. ")
INTAKE = {"deliverable": "parere", "stage": "pre_filing"}

KINDS = [
    ("Il candidato, assunte le vesti del legale di Alfa, rediga l'atto giudiziario ritenuto più opportuno.", "atto", []),
    ("Il candidato rediga l'atto più idoneo a tutelare Alfa.", "atto", []),
    ("Si rediga l'atto di citazione nell'interesse di Alfa.", "atto", []),
    ("Predisponga il ricorso per decreto ingiuntivo in favore di Alfa.", "atto", []),
    ("Il candidato esprima parere motivato.", "parere", []),
    ("Si rediga parere sulla posizione di Alfa.", "parere", []),
    ("Quali iniziative può assumere Alfa?", "parere", []),
    ("Il candidato illustri la linea difensiva di Alfa.", "parere", []),
    ("Il candidato illustri gli istituti giuridici sottesi alla vicenda.", "istituti", []),
    ("Si individuino gli istituti di diritto sostanziale e processuale coinvolti.", "istituti", []),
    ("Indichi quali istituti vengono in rilievo.", "istituti", []),
    # 79.19.40.38 (part 4b): on a narrated case calcolo / ricerca_giurisprudenza are never primary -- a parere; the
    # case law asked for stays in «also» (test_v79_19_40_38 keeps them primary with no case)
    ("Calcoli gli interessi moratori dovuti da Beta.", "parere", []),
    ("Mi trovi le sentenze della Cassazione su casi simili.", "parere", ["ricerca_giurisprudenza"]),
    ("Cerchi la giurisprudenza di legittimità sul punto.", "parere", ["ricerca_giurisprudenza"]),
]


@pytest.mark.parametrize("ending, asked, also", KINDS)
def test_each_kind_read_from_the_request_sentence_by_rule(ending, asked, also):
    bp = RB.read(BODY + ending, "", INTAKE, call=_never, log=False)
    assert (bp["asked"], bp["also"], bp["by"], bp["given"]) == (asked, also, RB.RULE, "caso")
    assert bp["request_sentences"] == ["S4"]            # the last sentence: the story's three are no request


@pytest.mark.parametrize("ending, asked, also", [
    ("Premessi brevi cenni sugli istituti di diritto sostanziale e processuale, il candidato rediga l'atto più "
     "idoneo.", "atto", ["istituti"]),
    # 79.19.40.38 (part 4a): precedence atto, parere, istituti
    ("Il candidato dica quali istituti vengono in rilievo e prospetti la linea difensiva.", "parere", ["istituti"]),
    ("Il candidato rediga parere motivato e predisponga l'atto di citazione.", "atto", ["parere"]),
])
def test_two_asks_ordered_by_the_data_file_s_precedence(ending, asked, also):
    bp = RB.read(BODY + ending, "", INTAKE, call=_never, log=False)
    assert (bp["asked"], bp["also"]) == (asked, also)
    order = RB.kinds_data()["precedence"]
    assert order.index("atto") < order.index("parere") < order.index("istituti")     # 79.19.40.38 (part 4a)


@pytest.mark.parametrize("ending, named, name", [
    ("Si rediga l'atto di citazione nell'interesse di Alfa.", True, "atto di citazione"),
    ("Predisponga il ricorso per decreto ingiuntivo in favore di Alfa.", True, "ricorso per decreto ingiuntivo"),
    ("Scrivi un'opposizione a decreto ingiuntivo per Alfa.", True, "opposizione a decreto ingiuntivo"),
    ("Il candidato rediga l'atto giudiziario ritenuto più opportuno.", False, ""),
    ("Il candidato rediga l'atto più idoneo a tutelare Alfa.", False, ""),
])
def test_an_act_named_and_an_act_left_to_the_reader(ending, named, name):
    bp = RB.read(BODY + ending, "", INTAKE, call=_never, log=False)
    assert bp["asked"] == "atto"
    assert bp["act"]["named"] is named
    assert bp["act"]["name"].lower() == name


def test_no_asking_sentence_the_model_reads_it_and_must_name_a_sentence():
    seen = {}

    def call(messages):
        seen["messages"] = messages
        return '{"asked": "istituti", "also": ["parere"], "frase": "S4"}'
    # 79.19.40.38 (part 4e): a narrative with no request sentence is a parere by rule -- the model reads a request
    # sentence no rule sorts
    bp = RB.read(BODY + "Il candidato si soffermi sui profili rilevanti.", "", INTAKE, call=call, log=False)
    assert (bp["asked"], bp["also"], bp["by"]) == ("istituti", ["parere"], RB.MODEL)
    assert "S4" in seen["messages"][-1].content


@pytest.mark.parametrize("reply", ['{"asked": "istituti", "also": [], "frase": "S99"}',
                                   '{"asked": "romanzo", "also": [], "frase": "S1"}', "non è json"])
def test_an_invalid_model_reply_falls_back_to_the_intake(reply):
    bp = RB.read(BODY + "Il candidato si soffermi sui profili rilevanti.", "", INTAKE, call=lambda m: reply, log=False)
    assert (bp["asked"], bp["by"]) == ("parere", RB.DEFAULT) and bp["why"].startswith("modello")


UPLOAD = "ATTO DI CITAZIONE\nGamma Verdi cita in giudizio Delta Bianchi per sentirlo condannare al pagamento."


def test_the_system_s_upload_overrides_the_model():
    bp = RB.read("Cosa ne pensi?", UPLOAD, {"deliverable": "parere"},
                 call=lambda m: '{"asked": "parere", "also": [], "frase": "S1", "given": "niente"}', log=False)
    assert bp["given"] == "documento" and bp["by"] == RB.MODEL
    no_file = RB.read("Rivedi il documento allegato e correggi gli errori.", "", {"deliverable": "parere"},
                      call=lambda m: '{"asked": "altro", "also": [], "frase": "S1"}', log=False)
    with_file = RB.read("Rivedi il documento allegato e correggi gli errori.", UPLOAD, {"deliverable": "parere"},
                        call=_never, log=False)
    assert no_file["asked"] != "revisione_documento" and no_file["given"] == "niente"
    assert (with_file["asked"], with_file["given"]) == ("revisione_documento", "documento")


@pytest.mark.parametrize("text, asked, given, named", [
    ("Che termine ha l'appello civile?", "quesito", "niente", False),
    ("Redigi un atto di appello penale.", "atto", "niente", True),
])
def test_no_case_by_rule(text, asked, given, named):
    bp = RB.read(text, "", {"deliverable": "cenni"}, call=_never, log=False)
    assert (bp["asked"], bp["given"], bp["act"]["named"]) == (asked, given, named)


def test_the_blueprint_is_logged_with_its_fields(logged):
    RB.read(BODY + "Il candidato, assunte le vesti del legale di Alfa, rediga l'atto di citazione.", "", INTAKE,
            call=_never)
    (event, data), = [x for x in logged if x[0] == RB.EVENT]
    assert set(data) >= {"asked", "also", "given", "act", "request_sentences", "client", "stage", "by"}
    assert data["act"] == {"named": True, "name": "atto di citazione"} and data["client"] == "Alfa"


def _intake_mocks(monkeypatch, result):
    monkeypatch.setattr(IN, "read_frame", lambda *a, **k: None)
    monkeypatch.setattr(IN, "safe_detect", lambda *a, **k: dict(result))
    monkeypatch.setattr(RB, "_default_call", _never)


def test_switch_off_the_intake_is_36_s(monkeypatch):
    today = {"deliverable": "parere", "route": IN.CASE_FIRST, "rito": "civile"}
    _intake_mocks(monkeypatch, today)
    got = IN.request_intake(BODY + "Si rediga l'atto di citazione nell'interesse di Alfa.")
    assert got == today
    assert not flow.request_form({"intake": {"form": "atto"}}) and RB.enabled() is False


def test_switch_on_the_intake_carries_the_blueprint_and_the_recipe_s_route(monkeypatch, on):
    _intake_mocks(monkeypatch, {"deliverable": "parere", "route": IN.CASE_FIRST, "rito": "civile"})
    got = IN.request_intake(BODY + "Si rediga l'atto di citazione nell'interesse di Alfa.")
    assert got["blueprint"]["asked"] == "atto" and got["route"] == RB.ROUTE_ACT and got["form"] == "atto"
    assert IN.log_view(got)["recipe"]["route"] == RB.ROUTE_ACT


def test_the_report_script_reads_a_folder_without_the_pipeline(tmp_path):
    (tmp_path / "a.txt").write_text(BODY + "Si rediga l'atto di citazione nell'interesse di Alfa.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Che termine ha l'appello civile?", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "blueprint_report.py"), str(tmp_path), "--rules-only",
                          "--json"], capture_output=True, text=True, env=env, timeout=120, cwd=str(ROOT))
    assert out.returncode == 0, out.stderr
    rows = [json.loads(x) for x in out.stdout.splitlines() if x.strip().startswith("{")]
    by = {r["file"]: r for r in rows}
    assert by["a.txt"]["asked"] == "atto" and by["a.txt"]["act"]["name"] == "atto di citazione"
    assert by["b.txt"]["asked"] == "quesito"
    src = (ROOT / "scripts" / "blueprint_report.py").read_text(encoding="utf-8")
    assert "single_shot" not in src and "rag_run" not in src and "main import" not in src


# --- step 2: the recipes ------------------------------------------------------------------------------------------------

def _routed(monkeypatch, asked, given, result=None):
    bp = {"asked": asked, "also": [], "given": given, "act": {"named": False, "name": ""}, "request_sentences": ["S1"],
          "client": "Alfa", "stage": "pre_filing", "by": "rule"}
    monkeypatch.setattr(RB, "read", lambda *a, **k: dict(bp))
    base = dict(result or {"deliverable": "parere", "route": IN.CASE_FIRST, "rito": "civile"})
    return base, RB.applied(base, "x", "testo" if given in ("documento", "entrambi") else "")


@pytest.mark.parametrize("asked, given, route, form, deliverable", [
    ("parere", "caso", IN.CASE_FIRST, "parere", "parere"),
    ("istituti", "caso", IN.CASE_FIRST, "istituti", "parere"),
    ("istituti", "documento", IN.CASE_FIRST, "istituti", "parere"),
    ("atto", "caso", RB.ROUTE_ACT, "atto", "atto"),
    ("atto", "documento", RB.ROUTE_ACT, "atto", "atto"),
    ("atto", "entrambi", RB.ROUTE_ACT, "atto", "atto"),
    ("atto", "niente", IN.GENERATION, RB.TODAY, "atto"),
])
def test_each_row_routed_as_written(monkeypatch, asked, given, route, form, deliverable):
    monkeypatch.setenv("ACT_DRAFTING", "true")   # 79.19.40.41: the act rows route to the act only with drafting on
    _, got = _routed(monkeypatch, asked, given)
    assert (got["route"], got["form"], got["deliverable"]) == (route, form, deliverable)


@pytest.mark.parametrize("asked", ["quesito", "ricerca_giurisprudenza", "calcolo", "revisione_documento", "altro"])
def test_the_others_keep_today_s_route(monkeypatch, asked):
    base, got = _routed(monkeypatch, asked, "caso", {"deliverable": "cenni", "route": IN.RAG, "rito": ""})
    assert (got["route"], got["deliverable"], got["form"]) == (IN.RAG, "cenni", RB.TODAY)


def test_the_code_routes_from_the_table_only(monkeypatch, tmp_path):
    table = tmp_path / "recipes.json"
    table.write_text(json.dumps({"rows": [{"asked": "parere", "route": "generation", "form": "today",
                                           "deliverable": "atto"}]}), encoding="utf-8")
    monkeypatch.setattr(RB, "RECIPES_FILE", str(table))
    _, got = _routed(monkeypatch, "parere", "caso")
    assert got["route"] == IN.GENERATION


def test_the_recipes_and_kinds_files_are_drafts():
    for name in ("request_kinds.json", "request_recipes.json", "act_skeleton.json"):
        assert "bozza" in json.dumps(json.loads((ROOT / "data" / name).read_text(encoding="utf-8")), ensure_ascii=False)


import test_v79_19_33 as R33  # noqa: E402


def _istituti_write(monkeypatch, prose, state):
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1062 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": [], "grade2_why": {}, "grade2_withheld": []})
    seen = {}

    def call(messages, max_tokens):
        seen.update(system=messages[0].content, human=messages[-1].content)
        return prose
    out = O.write(state, {"analysis": {"linea_principale": {"articolo": "1062 c.c.", "stato": "verificata"}}},
                  R33.ROWS, "Il caso di Carlo Mori.", "", call=call)
    return out, seen


def test_the_institutes_form_two_sections_no_side_no_party_question(monkeypatch, on):
    state = {**R33._state(), "request_form": "istituti", "intake": {"form": "istituti", "blueprint": {"also": []}}}
    out, seen = _istituti_write(monkeypatch, "## Istituti di diritto sostanziale\nLa servitù (art. 1062 c.c.).",
                                state)
    assert seen["system"] == O.ISTITUTI_SYSTEM + O.ISTITUTI_ITEM_RULE      # 79.19.40.38 (part 6c)
    assert "## Istituti di diritto sostanziale" in out["text"] and "## Istituti di diritto processuale" in out["text"]
    assert O.ISTITUTI_NONE in out["text"] and "Iniziative per" not in seen["system"]
    assert "quale parte" in O.ISTITUTI_SYSTEM and "Non prendi le parti" in O.ISTITUTI_SYSTEM


def test_also_parere_with_a_named_client_adds_the_closing_section(monkeypatch, on):
    state = {**R33._state(), "request_form": "istituti", "answered": {"parte_assistita": "Alfa"},
             "intake": {"form": "istituti", "blueprint": {"also": ["parere"]}}}
    out, seen = _istituti_write(monkeypatch, "## Istituti di diritto sostanziale\nx (art. 1062 c.c.).\n"
                                             "## Iniziative per Alfa\ny.", state)
    assert seen["system"] == O.ISTITUTI_SYSTEM + O.ISTITUTI_CLOSING.format(client="Alfa") + O.ISTITUTI_ITEM_RULE
    text = out["text"]
    assert text.index("## Istituti di diritto processuale") < text.index("## Iniziative per Alfa")


def test_the_note_names_no_party_in_the_institutes_form(monkeypatch):
    from src.rag import opinion_note as N
    monkeypatch.setattr(N, "party", lambda st: ("attore", "La parte assistita è l'attore."))
    state = {"request_form": "istituti"}
    assert "La parte assistita" not in N.apply("## Istituti di diritto sostanziale\nTesto.", state)
    assert "La parte assistita" in N.apply("Testo.", {})


def _single_shot_env(monkeypatch, form, material=None):
    seen = {"prepare_side": 0}

    def take(state, read, message, request=""):
        state["intake"] = {"form": form, "blueprint": {"asked": form, "also": [], "act": {"named": True,
                                                                                         "name": "Atto di appello"}}}
        state["questions"] = [{"id": "parte_assistita"}, {"id": "altro"}]
    monkeypatch.setattr(flow, "take_intake", take)
    monkeypatch.setattr(flow, "apply_stated", lambda *a, **k: None)
    monkeypatch.setattr(flow, "apply_intake_client", lambda *a, **k: None)
    monkeypatch.setattr(flow, "prepare_side", lambda st: seen.__setitem__("prepare_side", seen["prepare_side"] + 1))
    monkeypatch.setattr(flow, "covered_topics", lambda st: [])

    def write(state, numbers):
        seen["questions"] = [q["id"] for q in state.get("questions") or []]
        if material is not None:
            state["act_material"] = material
        return "testo", []
    monkeypatch.setattr(flow, "write_answer", write)
    return seen


def test_single_shot_the_institutes_form_asks_no_party_and_takes_no_side(monkeypatch, on):
    seen = _single_shot_env(monkeypatch, "istituti")
    try:
        flow.single_shot("Un caso.", "it", intake={"form": "istituti"})
    except Exception:           # noqa: BLE001 -- only what ran before write_answer matters here
        pass
    assert seen["questions"] == ["altro"] and seen["prepare_side"] == 0


# --- step 3: an act from a case or a document ---------------------------------------------------------------------------

CONDANNA = ("Alfa Rossi è stato condannato dal Tribunale di Roccaverde alla pena di un anno per furto. "
            "La sentenza è stata depositata il 2 marzo. Alfa sostiene di essere estraneo al fatto.")
GENERAL = ("Alfa Rossi è imputato di furto davanti al Tribunale di Roccaverde. "
           "Se l'imputato fosse condannato, potrebbe proporre appello. Alfa sostiene di essere estraneo al fatto.")
PENAL = {"rito": "penale_ordinario", "family": "penale", "role": "imputato", "stage": "primo_grado"}


def test_the_act_named_is_that_act(logged):
    got = AD.choose({"act": {"named": True, "name": "atto di appello"}}, PENAL, GENERAL)
    assert got["source"] == AD.SOURCE_NAMED and got["act"]["name"] == "atto di appello"
    assert ("act_choice", {"source": "named", "rows_matched": [], "acts": ["atto di appello"]}) in logged


def test_one_row_with_one_act():
    got = AD.choose({"act": {"named": False}}, PENAL, CONDANNA)
    assert got["source"] == AD.SOURCE_TABLE and got["rows_matched"] == [0] and got["act"]["name"] == "Atto di appello"
    prep = {"choice": got, "premise": "**Premessa**"}
    answer = AD.compose(prep, "## Intestazione\nTesto.")
    assert answer.startswith("Atto redatto: Atto di appello") and "Perché:" in answer.split("\n")[0]


def test_two_acts_no_act_the_candidates_and_a_question():
    got = AD.choose({"act": {"named": False}}, {"family": "civile", "role": "attore", "stage": "pre_filing"}, CONDANNA)
    assert got["source"] == AD.SOURCE_ASKED and got["act"] is None and len(got["acts"]) == 2
    answer = AD.compose({"choice": got, "premise": "**Premessa**"})
    assert answer.startswith("**Premessa**") and AD.ASK_SEVERAL in answer
    assert all(a["name"] in answer and a["why"] in answer for a in got["acts"])
    assert "non ho un modello" not in answer.lower()


def test_no_row_the_question_alone():
    got = AD.choose({"act": {"named": False}}, {"family": "civile", "role": "terzo", "stage": "pre_filing"}, CONDANNA)
    assert (got["source"], got["acts"], got["act"]) == (AD.SOURCE_ASKED, [], None)
    assert AD.ASK_NONE in AD.compose({"choice": got, "premise": ""})


def test_when_any_only_in_a_general_passage_matches_no_row():
    assert "condannat" in GENERAL                       # the word is there, in a conditional sentence only
    got = AD.choose({"act": {"named": False}}, PENAL, GENERAL)
    assert got["rows_matched"] == [] and got["act"] is None


def test_the_table_is_the_supplied_file_and_the_model_never_proposes():
    rows = json.loads((ROOT / "data" / "act_by_stage.json").read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 10 and all(r.get("acts") for r in rows)
    src = (ROOT / "src" / "rag" / "act_drafting.py").read_text(encoding="utf-8")
    choose_src = src[src.index("def choose("):src.index("# --- 3.5")]
    assert "_default_call" not in choose_src and "call(" not in choose_src


VERIFIED = {"analysis": {"linea_principale": {"articolo": "1999 c.p.", "tesi": "difetto di prova",
                                              "cita_fatti": ["S3", "S9"], "stato": "verificata"},
                         "linea_subordinata": {"articolo": "1998 c.p.", "tesi": "attenuante", "cita_fatti": ["S1"]}}}
RULING = "Cass. pen., sez. IX, n. 1/2001"


def _state(rulings=True):
    return {"sentences": [{"id": "S1", "text": "Alfa Rossi è stato condannato dal Tribunale di Roccaverde.",
                           "source": "caso"},
                          {"id": "S2", "text": "La sentenza è stata depositata il 2 marzo.", "source": "caso"},
                          {"id": "S3", "text": "Alfa sostiene di essere estraneo al fatto.", "source": "caso"},
                          {"id": "S4", "text": "Parte assistita assunta: Alfa", "source": "sistema"}],
            "posture": PENAL, "rulings_check": {} if rulings else None,
            "rulings_record": {"kept": [{"article": "1999 c.p.", "estremi": RULING}]},
            "analysis_step": {"analysis": {"rimedi": ["1997 c.p.p."]}}, "records": {"1999 c.p.": {}}}


MATERIAL = {"verified": VERIFIED, "rows": [], "case": CONDANNA,
            "rendered": "Termine per l'appello: 45 giorni dal deposito.\nUn'altra riga."}


def test_the_brief_holds_only_what_the_analysis_produced(logged):
    b = AD.brief(_state(), MATERIAL)
    assert [f["id"] for f in b["fatti"]] == ["S1", "S2", "S3"]         # the case's sentences, in order; no system one
    assert b["linea"] == {"norma": "1999 c.p.", "tesi": "difetto di prova", "fatti": ["S3"]}   # S9 is no sentence
    assert [g["norma"] for g in b["subordinata"]] == ["1998 c.p."]
    assert b["motivi"][0]["pronunce"] == [RULING] and b["motivi"][1]["pronunce"] == []
    assert b["termini"] == ["Termine per l'appello: 45 giorni dal deposito."]
    assert b["autorita"] == "Tribunale di Roccaverde"
    (_, data), = [x for x in logged if x[0] == "act_brief"]
    assert data["tokens"] > 0 and "motivi" in data["sections"]
    bare = AD.brief(_state(rulings=False), {"case": CONDANNA})
    assert bare["motivi"] == [] and bare["linea"] is None and bare["termini"] == [] and bare["richieste"] == \
        [{"via": "rimedio", "norma": "1997 c.p.p.", "oggetto": ""}]
    assert RULING not in AD.brief_text(bare)


def _act_call(seen, reply="## Intestazione\nCorte di appello [DA COMPILARE]\n## Diritto\nSi invoca l'art. 1999 c.p. "
                          "e " + RULING + ". Anche art. 2050 c.c. si applica."):
    def call(messages, max_tokens):
        seen.append({"system": messages[0].content, "human": messages[-1].content, "max_tokens": max_tokens})
        return reply
    return call


def test_the_act_as_text_one_call_and_the_opinion_s_checks():
    seen = []
    b = {**AD.brief(_state(), MATERIAL), "atto": "Atto di appello"}
    got = AD.write_act(b, "Atto di appello", _act_call(seen), material=MATERIAL)
    assert got["calls"] == 1 and got["split"] is False and seen[0]["max_tokens"] == O.max_tokens()
    assert "2050 c.c." not in got["text"] and "1999 c.p." in got["text"] and RULING in got["text"]
    assert got["checks"]["articles_removed"] and got["tokens_in"] > 0 and got["tokens_out"] > 0
    assert "SCHEDA DELL'ATTO" in seen[0]["human"] and all(f"## {s['title']}" in seen[0]["system"]
                                                           for s in AD.skeleton()["sections"])


def test_the_act_one_call_per_section_when_one_call_cannot_hold_it():
    seen = []
    b = {**AD.brief(_state(), MATERIAL), "atto": "Atto di appello"}
    got = AD.write_act(b, "Atto di appello", _act_call(seen), material=MATERIAL, split_tokens=10)
    assert got["split"] is True and got["calls"] == len(AD.skeleton()["sections"]) == len(seen)
    assert all(x["max_tokens"] == O.max_tokens() for x in seen)        # the limit is never raised


def test_the_whole_act_cut_at_the_cap_is_written_again_one_section_at_a_time():
    from src.rag.ai_chat import last_reply
    seen = []

    def call(messages, max_tokens):
        seen.append(messages[0].content)
        last_reply.finish_reason, last_reply.max_tokens = ("length" if len(seen) == 1 else "stop"), max_tokens
        return "## Intestazione\nTesto troncato a met" if len(seen) == 1 else "## Sezione\nTesto intero."
    b = {**AD.brief(_state(), MATERIAL), "atto": "Atto di appello"}
    got = AD.write_act(b, "Atto di appello", call, material=MATERIAL)
    assert got["cut"] is True and got["split"] is True and got["calls"] == 1 + len(AD.skeleton()["sections"])
    assert "troncato" not in got["text"] and got["text"].count("Testo intero.") == len(AD.skeleton()["sections"])


def test_prepared_no_act_answers_with_the_premise_and_the_question(logged):
    state = {**_state(), "intake": {"blueprint": {"act": {"named": False}, "also": ["istituti"]}},
             "posture": {"family": "civile", "role": "terzo", "stage": "pre_filing"}, "act_material": MATERIAL}
    prep = AD.prepared(state)
    assert prep["kind"] == "act" and prep["choice"]["act"] is None and "act_material" not in state
    assert prep["answer"].startswith("**Premessa**") and AD.ASK_NONE in prep["answer"]
    assert AD.PREMISE_ISTITUTI.split("{")[0] in prep["premise"]


def test_single_shot_the_act_form_ends_in_the_act_s_preparation(monkeypatch, on):
    seen = _single_shot_env(monkeypatch, "atto", material=MATERIAL)
    got = flow.single_shot("Un caso.", "it", intake={"form": "atto"})
    assert got["kind"] == "act" and got["choice"]["source"] == AD.SOURCE_NAMED and got["answer"] == ""
    assert got["brief"]["atto"] == "Atto di appello" and seen["questions"] == ["altro"]


# --- step 4: the act on a catalogue template ----------------------------------------------------------------------------

def _prep():
    b = {**AD.brief(_state(), MATERIAL), "atto": "Atto di appello"}
    choice = {"source": AD.SOURCE_TABLE, "rows_matched": [0], "acts": [{"name": "Atto di appello", "article": "x",
                                                                        "why": "y"}]}
    choice["act"] = choice["acts"][0]
    return {"kind": "act", "brief": b, "choice": choice, "premise": AD.premise(b), "material": MATERIAL, "answer": ""}


CATALOG = {"appello_motivi": {"sections": [{"heading": "Intestazione"}, {"heading": "Motivi di appello"}]},
           "appello_breve": {"sections": [{"heading": "Intestazione"}, {"heading": "Conclusioni"}]}}


class _Gen:
    def __init__(self):
        self.calls = []

    def __call__(self, message, key):
        self.calls.append((message, key))
        return {"draft": f"DOCUMENTO {key}", "case_details": {}, "sources": ["fonte"], "doc_type": key}


def test_the_selection_gets_only_the_act_s_name(logged):
    asked = []
    AD.on_template(_prep(), lambda q: asked.append(q) or [{"key": "appello_motivi", "score": 0.8}], _Gen(), CATALOG,
                   call=_never)
    assert asked == ["Atto di appello penale"]
    assert AD.template_query({"atto": "Atto di appello penale", "famiglia": "penale"}) == "Atto di appello penale"


def test_above_the_floor_the_generator_gets_the_brief(logged):
    gen = _Gen()
    got = AD.on_template(_prep(), lambda q: [{"key": "appello_motivi", "score": 0.8}], gen, CATALOG, call=_never,
                         floor=0.62)
    (message, key), = gen.calls
    assert key == "appello_motivi" and message.startswith(AD.FACTS_FIXED + "\n\nSCHEDA DELL'ATTO")   # .39 (2d): facts fixed and "S1 Alfa Rossi" in message
    assert got["used"] == AD.USED_TEMPLATE and got["draft"] == "DOCUMENTO appello_motivi"
    (_, data), = [x for x in logged if x[0] == "act_template"]
    assert data == {"query": "Atto di appello penale", "best": 0.8, "floor": 0.62, "used": "template",
                    "candidates": ["appello_motivi"], "grounds": "in_template"}


def test_a_template_with_no_place_for_the_grounds_gets_them_appended(logged):
    seen = []
    got = AD.on_template(_prep(), lambda q: [{"key": "appello_breve", "score": 0.7}], _Gen(), CATALOG,
                         call=_act_call(seen, "## Diritto\nSi invoca l'art. 1999 c.p."))
    assert got["draft"].startswith("DOCUMENTO appello_breve")
    assert f"## {AD.GROUNDS_HEADING}\n\nSi invoca l'art. 1999 c.p." in got["draft"]
    assert len(seen) == 1 and "## In diritto" in seen[0]["system"] and "## Intestazione" not in seen[0]["system"]
    assert [x for x in logged if x[0] == "act_template"][0][1]["grounds"] == "appended"


def test_below_the_floor_the_text_act_and_its_line(logged):
    seen = []
    prep = _prep()
    got = AD.on_template(prep, lambda q: [], _Gen(), CATALOG, call=_act_call(seen))
    assert got["used"] == AD.USED_SKELETON and got["line"] == AD.NO_TEMPLATE_LINE and got["tokens"]["calls"] == 1
    answer = AD.compose(prep, got["body"], got["line"])
    assert answer.startswith("Atto redatto: Atto di appello") and answer.endswith(AD.NO_TEMPLATE_LINE)
    assert answer.index("**Premessa**") < answer.index("## Intestazione")


def test_the_variants_listed_and_kept_then_the_variants_turn_reuses_the_brief(logged, monkeypatch):
    seen = []
    cands = [{"key": "appello_motivi", "label": "Appello con motivi", "score": 0.7},
             {"key": "appello_breve", "label": "Appello breve", "score": 0.69}]
    got = AD.on_template(_prep(), lambda q: cands, _Gen(), CATALOG, call=_act_call(seen, "## Diritto\nMotivo."))
    assert got["used"] == AD.USED_VARIANTS and "1. Appello con motivi" in got["body"] and "2. Appello breve" in got["body"]
    pending = json.loads(json.dumps(got["pending"]))                # kept in the session: JSON as it is saved
    assert pending["grounds_text"] == "Motivo." and len(seen) == 1   # written while the analysis was in memory
    monkeypatch.setattr(flow, "single_shot", _never)
    pick = AD.picked(pending, "2")
    assert pick["key"] == "appello_breve" and AD.picked(pending, "Appello con motivi")["key"] == "appello_motivi"
    assert AD.picked(pending, "Ho un'altra domanda sul caso") is None
    gen = _Gen()
    step = AD.from_pending(pending, pick["key"], gen, CATALOG)
    assert gen.calls[0][0] == f"{AD.FACTS_FIXED}\n\n{AD.brief_text(pending['brief'])}"   # .39 (2d)
    assert step["draft"].endswith(f"## {AD.GROUNDS_HEADING}\n\nMotivo.")


# --- the API -------------------------------------------------------------------------------------------------------------

class _Session:
    def __init__(self, messages=()):
        self.messages = list(messages)
        self.session_language, self.title, self._dirty, self.anchors = "it", "t", False, {}

    def add_message(self, role, content, metadata=None):
        self.messages.append(SimpleNamespace(role=role, content=content, metadata=metadata))


@pytest.fixture
def api(monkeypatch):
    import src.chatbot.api as api
    monkeypatch.setattr(api.chatbot, "_save_sessions", lambda *a, **k: None)
    monkeypatch.setattr(api, "vlog", lambda *a, **k: None)
    monkeypatch.setattr(api, "_get_cached_sections", lambda s: [])
    return api


def _pending_session():
    cands = [{"key": "appello_motivi", "label": "Appello con motivi"}, {"key": "appello_breve", "label": "Breve"}]
    prep = _prep()
    pending = {"brief": prep["brief"], "premise": prep["premise"], "choice": prep["choice"], "candidates": cands,
               "grounds_text": "", "query": "Atto di appello penale"}
    return _Session([SimpleNamespace(role="user", content="caso", metadata=None),
                     SimpleNamespace(role="assistant", content="varianti", metadata={"act_pending": pending})])


def test_api_the_variants_turn_generates_from_the_kept_brief(api, monkeypatch, on):
    seen = []
    monkeypatch.setattr(api, "_run_generation_sync", lambda m, lang, key, cached=None, studio="": seen.append((m, key))
                        or {"draft": "DOC", "case_details": {}, "sources": [], "doc_type": key})
    monkeypatch.setattr(flow, "single_shot", _never)
    session = _pending_session()
    got = asyncio.run(api._act_variant_turn(session, "sid", "1", None, None))
    assert seen == [(f"{AD.FACTS_FIXED}\n\n" + AD.brief_text(session.messages[1].metadata["act_pending"]["brief"]),
                     "appello_motivi")]   # .39 (2d): the facts fixed
    assert got.status_messages == ["act_mode"] and "DOC" in got.answer and got.answer.startswith("Atto redatto")
    assert "act_pending" not in (session.messages[-1].metadata or {})


def test_api_switch_off_no_variants_turn(api, monkeypatch):
    monkeypatch.setattr(api, "_run_generation_sync", _never)
    assert api._act_pending(_pending_session()) is None
    assert asyncio.run(api._act_variant_turn(_pending_session(), "sid", "1", None, None)) is None


def test_api_the_act_route_lists_the_variants_in_the_answer_and_keeps_the_brief(api, monkeypatch, on):
    monkeypatch.setattr(flow, "single_shot", lambda *a, **k: _prep())
    cands = [{"key": "appello_motivi", "label": "Appello con motivi", "score": 0.7},
             {"key": "appello_breve", "label": "Breve", "score": 0.69}]
    monkeypatch.setattr(api, "classify_system_template", lambda q, lang, top_k=5: cands)
    monkeypatch.setattr(api, "SYSTEM_TEMPLATES_BY_KEY", CATALOG)
    monkeypatch.setattr(AD, "_default_call", lambda m, k: "## Diritto\nMotivo.")
    monkeypatch.setattr(api, "_run_generation_sync", _never)
    session = _Session()
    got = asyncio.run(api._act_case(session, "sid", "un caso narrato", "it", {"route": RB.ROUTE_ACT}))
    assert got.status_messages == ["act_variants"] and got.generation_candidates == cands
    assert "1. Appello con motivi" in got.answer and "2. Breve" in got.answer
    kept = session.messages[-1].metadata["act_pending"]
    assert kept["brief"]["atto"] == "Atto di appello" and kept["candidates"][1]["key"] == "appello_breve"
    assert session.messages[-1].content == got.answer          # the list is in the history too


def test_api_the_download_with_a_picked_variant_uses_the_kept_brief(api, monkeypatch, on):
    from fastapi.testclient import TestClient
    from src.db.base import get_db
    session = _pending_session()
    monkeypatch.setattr(api.chatbot, "get_session", lambda sid, user_id=None, db=None: session)
    monkeypatch.setattr(api, "SYSTEM_TEMPLATES_BY_KEY", {**CATALOG, "appello_motivi": {
        **CATALOG["appello_motivi"], "label": "Appello con motivi"}})
    seen = []
    monkeypatch.setattr(api, "_run_generation_sync", lambda m, lang, key, cached=None, studio="": seen.append((m, key))
                        or {"draft": "DOC", "case_details": {}, "sources": [], "doc_type": key})
    api.app.dependency_overrides[get_db] = lambda: None
    api.app.dependency_overrides[api.get_current_user] = lambda: None
    try:
        client = TestClient(api.app)
        narrated = "Alfa è stato condannato. Il candidato rediga l'atto ritenuto più opportuno."
        assert not api.is_generation_request(narrated)
        ok = client.post("/api/generate/download", json={"message": narrated, "session_id": "sid",
                                                         "doc_type": "appello_motivi"})
        assert ok.status_code == 200, ok.text
        assert seen == [(f"{AD.FACTS_FIXED}\n\n" + AD.brief_text(session.messages[1].metadata["act_pending"]["brief"]),
                     "appello_motivi")]   # .39 (2d): the facts fixed
        other = client.post("/api/generate/download", json={"message": narrated, "session_id": "sid",
                                                            "doc_type": "non_candidato"})
        assert other.status_code == 400
    finally:
        api.app.dependency_overrides.pop(get_db, None)
        api.app.dependency_overrides.pop(api.get_current_user, None)


# --- the docs ------------------------------------------------------------------------------------------------------------

def test_the_flag_row_is_rewritten_and_the_drafts_listed():
    row = next(x for x in FLAGS_MD.splitlines() if x.startswith("| `REQUEST_TYPES`"))
    assert "not built" not in row and "79.19.40.37" in row
    for text in (AD.NO_TEMPLATE_LINE, AD.GROUNDS_HEADING, AD.ASK_SEVERAL, O.ISTITUTI_NONE, AD.VARIANTS_HEAD):
        assert text in COPY_MD, text
    assert "data/act_by_stage[" in COPY_MD and "data/request_kinds." in COPY_MD and "data/act_skeleton[" in COPY_MD


def test_api_a_failed_act_route_never_answers_with_the_no_template_copy(api, monkeypatch, on):
    session = _Session()
    monkeypatch.setattr(api.chatbot, "get_session", lambda sid, user_id=None, db=None: session)

    async def intake(box, message, sess, *a, **k):
        box["intake"] = {"route": RB.ROUTE_ACT, "deliverable": "atto"}
        return box["intake"]

    async def failed(*a, **k):
        return None
    monkeypatch.setattr(api, "_request_intake", intake)
    monkeypatch.setattr(api, "_act_case", failed)
    monkeypatch.setattr(api, "classify_system_template", _never)
    monkeypatch.setattr(api, "_run_generation_sync", _never)
    request = api.ChatRequest(message="Alfa è stato condannato dal Tribunale. Il candidato rediga l'atto più opportuno.",
                              session_id="sid")
    got = asyncio.run(api._chat_answer(request, None, None))
    assert got.answer == api._ACT_FAILED and got.status_messages == ["act_error"]
    assert "non ho un modello" not in got.answer.lower()
