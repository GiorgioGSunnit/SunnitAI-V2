"""79.19.40.38 -- repairs only, each under the switch it belongs to. Part 1: the line step's call never carries the fit's
reply format (and no switch changes the format of a call it does not own); part 2: the procedural search's articles
graded in places of their own, events placed by sentence id; part 3: the scanned notice (a dated law in a charge, the
side by every rito source, the blueprint's stage from the title); part 4: the sorting rules; part 5: the act table, a
second turn in repeat_run.py; part 6: the party question and the header, the pena of the article's own conduct, the
institutes' items naming their norm. Synthetic fixtures only: invented names (Alfa, Beta, Caio, X, Y), no real matter,
no model, no graph.
"""

import importlib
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

import conftest  # noqa: E402
from src.rag import act_drafting as AD  # noqa: E402
from src.rag import applicability as AP  # noqa: E402
from src.rag import case_frame as CF  # noqa: E402
from src.rag import followup as FU  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import lawyer_method as LM  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import procedural_facts as PF  # noqa: E402
from src.rag import read_procedural as RP  # noqa: E402
from src.rag import request_blueprint as RB  # noqa: E402
from src.rag import stage_title as ST  # noqa: E402
from src.rag import verbose_logger  # noqa: E402


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("REQUEST_TYPES", "true")


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


def _never(_messages):
    raise AssertionError("the model is not called")


# --- part 1: no switch changes the format of a call it does not own -------------------------------------------------------
# The cause (79.19.40.36): applicability.request_kwargs gained response_format json_object under FIT_BY_NUMBERS, and the
# line step (line_step.request_kwargs) and the analysis step (analysis_step.request_kwargs) copied the fit's kwargs -- a
# JSON object forced where the line step reads an array: «la risposta non è un array JSON di ruoli» in every run.
FORMAT_KEYS = ("response_format", "tools", "tool_choice", "functions", "function_call", "stop", "guided_json",
               "guided_regex", "guided_choice", "guided_grammar")
# the call builders and the switches that own their format: a builder not listed owns none
OWNERS = {("applicability", "request_kwargs"): {"FIT_BY_NUMBERS"}}


def _builders():
    """Every zero-argument «*_kwargs» function of src/rag -- the bind kwargs a step's call is built from."""
    out = []
    for path in sorted((ROOT / "src" / "rag").glob("*.py")):
        for m in re.finditer(r"^def (\w*kwargs)\(\)\s*->", path.read_text(encoding="utf-8"), re.MULTILINE):
            out.append((path.stem, m.group(1)))
    return out


def _formats(monkeypatch, on_flags):
    for name in conftest.FLAGS:
        monkeypatch.delenv(name, raising=False)
    for name in on_flags:
        monkeypatch.setenv(name, "true")
    got = {}
    for module, fn in _builders():
        kwargs = getattr(importlib.import_module(f"src.rag.{module}"), fn)()
        body = kwargs.get("extra_body") or {}
        got[(module, fn)] = {k: kwargs.get(k, body.get(k)) for k in FORMAT_KEYS if k in kwargs or k in body}
    return got


def test_part1_the_builders_are_found():
    found = set(_builders())
    assert {("line_step", "request_kwargs"), ("analysis_step", "request_kwargs"), ("applicability", "base_kwargs"),
            ("applicability", "request_kwargs"), ("case_frame", "request_kwargs"),
            ("request_blueprint", "role_kwargs")} <= found          # 79.19.40.40: ROLE_BY_NUMBERS' own call


def test_part1_the_two_calls_of_79_19_40_40_keep_their_own_format(monkeypatch):
    """79.19.40.40: FRAME_BY_NUMBERS asks the frame's own call (case_frame.request_kwargs: its format unchanged, the
    switch on or off); ROLE_BY_NUMBERS' call is json object, its own, and no other builder gains a format with either."""
    off = _formats(monkeypatch, [])
    for flag in ("FRAME_BY_NUMBERS", "ROLE_BY_NUMBERS"):
        assert _formats(monkeypatch, [flag]) == off, flag
    from src.rag import request_blueprint
    assert request_blueprint.role_kwargs()["response_format"] == {"type": "json_object"}
    assert "response_format" not in CF.request_kwargs()
    monkeypatch.setenv("CASE_FRAME", "true")
    monkeypatch.setenv("FRAME_BY_NUMBERS", "true")
    seen = []
    CF.read("Caio è stato citato da Beta per il pagamento di una fornitura. Come mi difendo?",
            call=lambda m, k: seen.append(k) or "{}")
    assert seen and all(k == CF.request_kwargs() for k in seen)


def test_part1_no_switch_changes_the_format_of_a_call_it_does_not_own(monkeypatch):
    base = _formats(monkeypatch, [])
    changed = []
    for flag in sorted(conftest.FLAGS) + ["*all*"]:
        now = _formats(monkeypatch, sorted(conftest.FLAGS) if flag == "*all*" else [flag])
        for builder, fmt in now.items():
            owners = OWNERS.get(builder, set())
            if fmt != base[builder] and not (owners and (flag in owners or flag == "*all*")):
                changed.append((flag, builder, fmt))
    assert changed == []


def test_part1_the_fit_keeps_its_own_format_and_the_line_step_never_gets_it(monkeypatch):
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    monkeypatch.setenv("APPLICABILITY_FIT", "true")
    assert AP.request_kwargs()["response_format"] == {"type": "json_object"}
    assert "response_format" not in AP.base_kwargs()
    assert "response_format" not in L.request_kwargs()
    from src.rag import analysis_step
    assert "response_format" not in analysis_step.request_kwargs()


def test_part1_only_the_owners_write_a_reply_format():
    """A reply format written anywhere else is a format no switch's owner chose."""
    writers = sorted(p.name for p in (ROOT / "src").rglob("*.py") if '"response_format"' in p.read_text(encoding="utf-8"))
    # 79.19.40.39 (part 1c): fit_feed.same_unit_kwargs, FIT_SAME_UNIT's own call
    assert writers == ["applicability.py", "fit_feed.py", "request_blueprint.py"]


def test_part1_the_line_step_reads_its_array_with_the_fit_by_numbers_on(monkeypatch):
    import test_v79_19_36 as T36
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    monkeypatch.setenv("APPLICABILITY_FIT", "true")
    monkeypatch.setenv("LINE_LIST_ORDER", "false")
    seen = []

    def call(messages, kwargs):
        seen.append(kwargs)
        return json.dumps([{"id": "C2", "ruolo": "linea", "perché": "Il debitore non ha pagato."}])
    res = L.analyse(T36._inp(), call=call)
    assert res["status"] == "ok" and not res["line_step"]["fallback"] and len(seen) == 1
    assert "response_format" not in seen[0]


# --- part 2a: the procedural search's own places ---------------------------------------------------------------------------

def _row(number, code="c.p.p.", **more):
    return {"_article": (number, code), "s": {"plain_text": f"Testo dell'art. {number}."}, **more}


def test_part2a_merged_keeps_the_search_rows_in_places_not_in_the_cap_s_reserve():
    pool = [_row("415-bis")]
    found = [_row("415-bis", _procedural_search="S2", _first_read="avviso", _first_read_channel=RP.SEARCH_CHANNEL),
             _row("64", _procedural_search="S3", _first_read="interrogatorio")]
    must, places = [], {}
    added = RP.merged(pool, found, must, places=places)
    assert [r["_article"][0] for r in added] == ["64"] and must == []
    assert list(places) == [flow._key(("415-bis", "c.p.p.")), flow._key(("64", "c.p.p."))]
    assert places[flow._key(("415-bis", "c.p.p."))] is pool[0] and pool[0]["_procedural_search"] == "S2"
    must2 = []                                          # without places (no search): in must, as 79.19.40.35
    RP.merged([], [_row("96")], must2)
    assert must2 == ["96 c.p.p."]


def test_part2a_places_outside_the_cap_whatever_the_gates_did(monkeypatch):
    monkeypatch.setenv("PROCEDURAL_SEARCH_K", "1")
    monkeypatch.setenv("PROCEDURAL_SEARCH_EVENTS", "2")
    a, b, c = _row("415-bis"), _row("64"), _row("63")
    places = {flow._key(r["_article"]): r for r in (a, b, c)}
    capped = [_row("640", "c.p."), a]
    rows, log = RP.procedural_places(places, capped, ["64 c.p.p."], flow._key)
    assert rows == [b, c] and b["_procedural_place"] and c["_procedural_place"]
    assert log["limit"] == 2 and log["in_cap"] == ["415-bis c.p.p."]
    assert log["placed"] == [{"article": "64 c.p.p.", "why": "cap"}, {"article": "63 c.p.p.", "why": "gate"}]
    monkeypatch.setenv("PROCEDURAL_SEARCH_EVENTS", "1")             # at most K x EVENTS places
    rows, log = RP.procedural_places(places, capped, [], flow._key)
    assert len(rows) == 1 and log["over_limit"] == ["63 c.p.p."]


def test_part2a_the_log_gains_added_graded_fit_per_article(logged):
    state = {"procedural_search": {"events": [
        {"sentence": "S2", "name": "avviso", "top": [["415-bis c.p.p.", 0.9], ["64 c.p.p.", 0.5]],
         "added": ["415-bis c.p.p."], "in_pool": ["64 c.p.p."]}],
        "places": {"placed": [{"article": "415-bis c.p.p.", "why": "cap"}]}},
        "round1_graded": {"415-bis c.p.p.": 3},
        "applicability": {"judgments": [], "verdicts": {}, "not_judged": ["415-bis c.p.p."]}}
    out = RP.outcome(state)
    assert out["articles"] == [
        {"article": "415-bis c.p.p.", "event": "S2", "added": True, "placed": True, "graded": 3,
         "fit": "non giudicato: procedura"},
        {"article": "64 c.p.p.", "event": "S2", "added": False, "placed": False, "graded": None, "fit": None}]
    assert ("procedural_search", out) in logged and out["phase"] == "esito"
    assert RP.outcome({}) is None


def test_part2a_a_top_article_already_in_the_pool_is_tagged_once(monkeypatch):
    monkeypatch.setenv("PROCEDURAL_SEARCH", "true")
    monkeypatch.setenv("READ_PROCEDURAL", "true")
    case = "Caio è indagato. Il pubblico ministero gli notificava l'avviso di conclusione delle indagini."
    pending = _Done({"eventi": [{"evento": "avviso", "frase": "S2", "istituto": "avviso di conclusione"}],
                     RP.SENTENCES_KEY: RP.case_sentences(case)})
    have = {flow._key(("415-bis", "c.p.p."))}

    def nearest(query, code, n):
        return [{"ref": ("415-bis", "c.p.p."), "score": 0.9}, {"ref": ("64", "c.p.p."), "score": 0.5}]
    rows, log = RP.search_rows(pending, case, "penale", [], have, nearest,
                               lambda refs: [_row(r[0], r[1]) for r in refs], lambda q, docs: [0.9, 0.5],
                               key_of=flow._key)
    assert [r["_article"][0] for r in rows] == ["415-bis", "64"] and rows[0]["_procedural_in_pool"]
    assert log["events"][0]["in_pool"] == ["415-bis c.p.p."] and log["events"][0]["added"] == ["64 c.p.p."]


# --- part 2b: the event's sentence by its id ----------------------------------------------------------------------------------

class _Done:
    def __init__(self, raw):
        self.raw, self.seconds, self.error = raw, 0.1, ""

    def result(self):
        return self.raw


CASE2 = ("Caio è stato sentito come persona informata sui fatti. Il giorno dopo gli veniva notificata "
         "l'informazione di garanzia. Il difensore chiedeva copia degli atti.")


def test_part2b_the_call_gives_numbered_sentences_and_asks_for_the_id(monkeypatch):
    from src.rag import defensive_generation as dg
    seen = {}
    monkeypatch.setattr(dg, "_reading_call", lambda step, messages, call, ok=None: seen.setdefault("m", messages)
                        and {"eventi": []})
    raw = RP.call(CASE2)
    human = seen["m"][1].content
    assert "S1 Caio è stato sentito" in human and "S2 Il giorno dopo" in human
    assert "l'id della frase" in RP.SYSTEM and "parola per parola" not in RP.SYSTEM
    assert [s["id"] for s in raw[RP.SENTENCES_KEY]] == ["S1", "S2", "S3"]


def test_part2b_an_event_placed_by_its_id_a_wrong_id_dropped():
    sents = RP.case_sentences(CASE2)
    raw = {"eventi": [{"evento": "garanzia", "frase": "S2", "istituto": "informazione di garanzia"},
                      {"evento": "atti", "frase": "s 3", "istituto": "rilascio di copie"},
                      {"evento": "inventato", "frase": "S9", "istituto": "x"},
                      {"evento": "nessuno", "frase": "", "istituto": "y"}],
           RP.SENTENCES_KEY: sents}
    kept, dropped = RP.items(raw, CASE2)
    assert [(k["sentence"], k["by"]) for k in kept] == [("S2", "id"), ("S3", "id")]
    assert kept[0]["quote"] == sents[1]["text"]                    # the sentence's own text, nothing copied
    assert [d["why"] for d in dropped] == ["id di frase inesistente: S9", "nessun id di frase"]
    assert [e["sentence"] for e in RP.in_text_order(list(reversed(kept)), CASE2)] == ["S2", "S3"]
    assert RP.query_of(kept[0]).startswith(sents[1]["text"])        # the search's query: that sentence's text


# --- part 3a: a dated law in a charge ------------------------------------------------------------------------------------

NOTICE = ("AVVISO. Imputato del reato p. e p. dagli artt. {nums} del d.lgs. 10 marzo 2000, n. 7 4, perché ometteva la "
          "dichiarazione. Altro.")


@pytest.mark.parametrize("nums, want", [("1 0 e 4", ["10", "4"]), ("10 e 4", ["10", "4"]), ("5, 1 0 e 4", ["10", "4"])])
def test_part3a_every_number_of_the_list_with_a_dated_law(nums, want):
    rep = CF._Report(NOTICE.format(nums=nums))
    got = CF.charge_numbers(rep, {"articolo": "art. 10 d.lgs. 74/2000", "frase": "artt. 10 e 4 del d.lgs. 74/2000"},
                            "penale")
    assert got and [e["numero"] for e in got["_more"]] == want
    assert {e["articolo"] for e in got["_more"]} == {f"{n} d.lgs. 74/2000" for n in want}


def test_part3a_the_law_read_with_its_date_or_its_n():
    assert CF.canon_law("del d.lgs. 10 marzo 2000, n. 74, perché") == "d.lgs. 74/2000"
    assert CF.canon_law("d.lgs. n. 74/2000") == "d.lgs. 74/2000"
    assert CF.canon_law("legge 20 maggio 1970, n. 3 00") == "l. 300/1970"
    assert CF.canon_law("d.lgs. 74/2000") == ""                 # already as numbered: left to parse_article
    assert [n for n, _, _ in CF.marked_numbers("artt. 1 0, 4 e 5 del")] == ["10", "4", "5"]


# --- part 3b: the side by every rito source -----------------------------------------------------------------------------------

def _frame(monkeypatch, role="imputato", rito=None, charges=()):
    monkeypatch.setattr(CF, "bound", lambda state, field, posture=None: {"ruolo": role, "rito": rito}.get(field))
    monkeypatch.setattr(CF, "charges", lambda holder: list(charges))


def test_part3b_a_frame_rito_of_another_view_no_longer_blocks_a_verified_role(monkeypatch):
    _frame(monkeypatch, rito="tributario", charges=["10 d.lgs. 74/2000"])
    state = {"frame_matters": [{"matter": "civile"}], "posture": {"family": "tributario"}, "text": "", "request": ""}
    views, sources = FU.own_rito_views(state)
    assert sources["frame"] == "tributario" and sources["addebito"] == "penale" and "penale" in views
    cs = FU.settle_side(state, lambda s: "imputato")
    assert cs["role"] == "imputato" and not cs["unfit"] and "penale" in cs["views"]


def test_part3b_no_source_of_the_role_s_view_still_no_settling(monkeypatch):
    _frame(monkeypatch, rito="civile")
    state = {"frame_matters": [{"matter": "civile"}], "posture": {"family": "civile"},
             "text": "Alfa ha comprato un'auto da Beta.", "request": ""}
    cs = FU.settle_side(state, lambda s: "imputato")
    assert cs["role"] == "" and cs["unfit"] == "imputato"


# --- part 3c: the blueprint's stage is the title's ------------------------------------------------------------------------------

TITLED = ("AVVISO ALL'INDAGATO DELLA CONCLUSIONE DELLE INDAGINI PRELIMINARI\n- art. 415 bis c.p.p. -\n"
          "Il pubblico ministero, visti gli atti nei confronti di Caio, procede come segue.")


def test_part3c_the_title_in_the_message_too():
    title = ST.title(TITLED)
    assert title and title["stage"]
    got = RB.stage_reading("", {"stage": "primo_grado"}, TITLED)
    assert got == {"stage": title["stage"], "from": RB.STAGE_FROM_TITLE, "title_article": title["article"]}
    assert RB.stage_reading("", {"stage": "primo_grado"}, "Caio è stato sentito.")["from"] == RB.STAGE_FROM_INTAKE
    bp = RB.read(TITLED + "\nIl candidato rediga l'atto più idoneo per Caio.", "", {"stage": "primo_grado"},
                 call=_never, log=False)
    assert (bp["stage"], bp["stage_from"]) == (title["stage"], RB.STAGE_FROM_TITLE)


def test_part3c_sync_and_the_act_table_read_the_title_s_stage(logged):
    state = {"intake": {"blueprint": {"stage": "primo_grado", "stage_from": "intake"}},
             "posture": {"stage": "indagini", "stage_reading": {"from": "title"}}}
    assert RB.sync_stage(state)["now"] == "indagini" and state["intake"]["blueprint"]["stage"] == "indagini"
    state = {"intake": {"blueprint": {"stage": "indagini", "stage_from": "title"}},
             "posture": {"stage": "primo_grado", "stage_reading": {"from": "sentence"}}}
    RB.sync_stage(state)
    assert state["posture"]["stage"] == "indagini"
    choice = AD.choose({"act": {"named": False}, "stage": "indagini", "stage_from": "title"},
                       {"family": "penale", "role": "imputato", "stage": "primo_grado"},
                       "A Caio veniva notificato l'avviso di conclusione delle indagini ex art. 415-bis c.p.p.")
    assert [a["name"] for a in choice["acts"]] == ["Memoria difensiva"]


# --- part 4: the sorting rules ---------------------------------------------------------------------------------------------------

BODY = "Alfa vendeva a Beta un immobile. Beta non pagava il prezzo pattuito e tratteneva le chiavi. "


def _bp(ending, upload="", intake=None):
    return RB.read(BODY + ending, upload, intake or {"deliverable": "parere"}, call=_never, log=False)


def test_part4a_precedence_atto_parere_istituti():
    assert RB.kinds_data()["precedence"][:3] == ["atto", "parere", "istituti"]
    bp = _bp("Il candidato individui gli istituti sottesi e indichi la linea difensiva.")
    assert (bp["asked"], bp["also"]) == ("parere", ["istituti"])
    assert RB.recipe(bp)["also"] == ["istituti"] and RB.recipe(bp)["form"] == "parere"
    alone = _bp("Il candidato individui gli istituti giuridici sottesi alla vicenda.")
    assert (alone["asked"], RB.recipe(alone)["form"]) == ("istituti", "istituti")


@pytest.mark.parametrize("ending, asked, also", [
    ("Può Alfa agire in giudizio?", "parere", []),
    ("Quali contestazioni possono essere mosse a Beta?", "parere", []),
    ("Si illustrino gli orientamenti giurisprudenziali sulla risoluzione.", "parere", ["ricerca_giurisprudenza"]),
    ("Si calcolino gli interessi dovuti da Beta.", "parere", []),
])
def test_part4b_a_question_about_a_narrated_case_is_a_parere(ending, asked, also):
    bp = _bp(ending)
    assert (bp["asked"], bp["also"], bp["given"], bp["by"]) == (asked, also, "caso", RB.RULE)


def test_part4b_with_no_case_the_three_kinds_stay_primary():
    for text, asked in (("Si calcolino gli interessi legali dal 2020 su diecimila euro.", "calcolo"),
                        ("Mi trovi le sentenze della Cassazione sulla risoluzione per inadempimento.",
                         "ricerca_giurisprudenza")):
        assert RB.read(text, "", {"deliverable": "parere"}, call=_never, log=False)["asked"] == asked


def test_part4b_calcolo_only_as_a_request_to_compute_and_the_pattern_named():
    assert RB.rule_kinds("Il calcolo del termine è stato effettuato dal cancelliere.") == []
    assert "calcolo" not in RB.rule_kinds("Beta aveva calcolato male gli interessi.")
    assert RB.rule_hits("Calcoli gli interessi.") == {"calcolo": [0]}
    assert _bp("Si calcolino gli interessi dovuti.")["rule_hits"] == {"calcolo": [0]}


@pytest.mark.parametrize("ending, name", [
    ("Il candidato proponga incidente di esecuzione.", "incidente di esecuzione"),
    ("Si presenti appello avverso la sentenza.", "appello"),
    ("Il candidato depositi opposizione nell'interesse di Beta.", "opposizione"),
    ("Predisponga reclamo per Alfa.", "reclamo"),
])
def test_part4c_proponga_presenti_depositi_an_act_named(ending, name):
    bp = _bp(ending)
    assert bp["asked"] == "atto" and bp["act"] == {"named": True, "name": name}


@pytest.mark.parametrize("ending, named, name", [
    ("Si rediga atto di appello soffermandosi sugli istituti e le eccezioni.", True, "atto di appello"),
    ("Si rediga atto di appello deducendo i plurimi profili di illegittimità.", True, "atto di appello"),
    ("Si rediga il ricorso per cassazione nell'interesse di Alfa.", True, "ricorso per cassazione"),
    ("Si rediga la comparsa di risposta per la convenuta.", True, "comparsa di risposta"),
    ("Si rediga la memoria a tutela di Beta.", True, "memoria"),
    ("Si rediga il ricorso idoneo a far valere le ragioni di Alfa.", True, "ricorso"),
    ("Il candidato rediga l'atto richiesto dalla traccia.", False, ""),
    ("Il candidato rediga l'atto difensivo per Beta.", False, ""),
    ("Il candidato rediga l'atto defensionale.", False, ""),
    ("Il candidato rediga l'atto giudiziario.", False, ""),
    ("Il candidato rediga l'atto più idoneo a tutelare Alfa.", False, ""),
    ("Il candidato rediga l'atto più opportuno.", False, ""),
])
def test_part4d_the_act_s_name_stops_and_generic_phrases_are_no_name(ending, named, name):
    bp = _bp(ending)
    assert bp["asked"] == "atto" and (bp["act"]["named"], bp["act"]["name"]) == (named, name)


@pytest.mark.parametrize("message", [
    "Il venditore consegnava la merce all'acquirente. L'acquirente rifiutava il pagamento e restituiva la merce.",
    "X conclude con Y un contratto di locazione. Y non paga i canoni da sei mesi. Può X agire in giudizio?",
    "Il sig. R. acquistava dal sig. T. un'auto usata. L'auto si guastava dopo un mese.",
])
def test_part4e_narratives_the_rule_missed_are_a_case(message):
    bp = RB.read(message, "", {"deliverable": "parere"}, call=_never, log=False)
    assert bp["given"] == "caso" and bp["asked"] == "parere" and bp["by"] == RB.RULE


def test_part4e_a_narrated_case_with_no_request_sentence_is_a_parere():
    bp = RB.read(BODY.strip(), "", {"deliverable": "parere"}, call=_never, log=False)
    assert (bp["asked"], bp["by"], bp["why"]) == ("parere", RB.RULE, "un caso narrato, nessuna richiesta")
    assert RB.given_of("Che cos'è la risoluzione per inadempimento?", "") == "niente"     # no case: as before


@pytest.mark.parametrize("ending, client", [
    ("Si rediga parere nell'interesse di Beta.", "Beta"),
    ("Si rediga parere in favore di Alfa.", "Alfa"),
    ("Si rediga parere per conto di Beta.", "Beta"),
    ("Si rediga parere a tutela di Alfa.", "Alfa"),
    ("Essendo il legale di Alfa, si rediga parere.", "Alfa"),
    ("Si rediga parere nell'interesse di Gamma.", RB.UNKNOWN),       # not a party of the case
])
def test_part4f_the_client_the_request_names(ending, client):
    bp = _bp(ending)
    assert bp["client"] == client
    if client != RB.UNKNOWN:
        assert client in bp["client_phrase"]


def test_part4a_the_opening_names_the_institutes_by_code_when_the_writer_leaves_it_out(on, monkeypatch):
    state = {"intake": {"blueprint": {"asked": "parere", "also": ["istituti"]}},
             "records": {"1453 c.c.": {"rubrica": "Risolubilità del contratto per inadempimento"},
                         "163 c.p.c.": {"rubrica": "Contenuto della citazione"}}}
    assert O.parere_istituti(state)
    monkeypatch.setattr(O, "procedure_article", lambda label, rec=None: label.endswith("c.p.c."))
    text, log = O.istituti_opening("## Linea\nIl parere.", state, ["1453 c.c.", "163 c.p.c."])
    assert log["by"] == "code" and text.startswith("## Istituti in gioco")
    assert "- Risolubilità del contratto per inadempimento (art. 1453 c.c.)" in text
    assert text.index("Diritto sostanziale") < text.index("Diritto processuale") < text.index("## Linea")
    written = "## Istituti in gioco\n\nDiritto sostanziale:\n- La risoluzione (art. 1453 c.c.)\n- Un istituto senza norma\n\n## Linea\nx"
    text, log = O.istituti_opening(written, state, ["1453 c.c."])
    assert log["by"] == "writer" and "senza norma" not in text and "art. 1453 c.c." in text
    assert not O.parere_istituti({**state, "intake": {"blueprint": {"asked": "parere", "also": []}}})


def test_part4a_the_writer_is_told_to_open_with_the_institutes():
    assert "## Istituti in gioco" in O.PARERE_ISTITUTI_OPENING and "norma" in O.PARERE_ISTITUTI_OPENING


# --- part 5: the act table, a second turn ------------------------------------------------------------------------------------

def test_part5a_the_table_is_the_supplied_one():
    table = json.loads((ROOT / "data" / "act_by_stage.json").read_text(encoding="utf-8"))
    assert table["status"] == "bozza" and len(table["rows"]) == 10
    assert "condann" in table["rows"][0]["when_any"] and "sequestr" in table["rows"][3]["when_any"]
    assert "when_any" not in table["rows"][6]                        # the convenuto's comparsa: on the stage alone


def test_part5b_then_sends_the_second_turn_of_the_same_conversation(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("repeat_run_38", ROOT / "scripts" / "repeat_run.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    (tmp_path / "serve_test.pid").write_text(f"{os.getpid()} 8037\n")
    (tmp_path / ".env.v45").write_text(f"STATE_DIR=\"{tmp_path / 'state'}\"\n")
    monkeypatch.setenv("STATE_DIR", str(tmp_path / "elsewhere"))
    monkeypatch.delenv("ENV_FILE", raising=False)
    case = tmp_path / "caso.txt"
    case.write_text("Caio veniva condannato. Si rediga l'atto più idoneo.")
    sent = []

    def post(port, text, session_id=""):
        sent.append((text, session_id))
        return {"session_id": session_id or f"s{len(sent)}", "answer": f"Risposta {len(sent)}"}
    out = tmp_path / "out"
    assert rr.main([str(case), "--n", "1", "--out", str(out), "--then", "1"], root=str(tmp_path), post=post) == 0
    assert sent == [("Caio veniva condannato. Si rediga l'atto più idoneo.", ""), ("1", "s1")]
    assert (out / "run1.md").read_text() == "Risposta 1" and (out / "run1_then.md").read_text() == "Risposta 2"
    assert rr.main([str(case), "--then", " "], root=str(tmp_path), post=post) == 2


# --- part 6a: the party question and the header -------------------------------------------------------------------------------

def test_part6a_one_option_is_no_question(on):
    facts = {"parties": [{"name": "Alfa", "role": ""}], "client_ambiguous": []}
    assert flow.client_question(facts, (), "Alfa vendeva un immobile.") == []


def test_part6a_one_option_asked_as_before_with_the_switch_off():
    facts = {"parties": [{"name": "Alfa", "role": ""}], "client_ambiguous": []}
    assert [q["id"] for q in flow.client_question(facts, (), "Alfa vendeva un immobile.")] == ["parte_assistita"]


def test_part6a_the_blueprint_s_client_is_the_request_s_own(on, logged):
    state = {"intake": {"blueprint": {"client": "Beta", "client_phrase": "nell'interesse di Beta"}}}
    said = flow.request_said(state, {"client": "", "client_role": "", "angle": ""})
    assert said["client"] == "Beta" and said["told"] == "nell'interesse di Beta"
    assert ("interactive_client_by_blueprint",
            {"client": "Beta", "stated": "", "phrase": "nell'interesse di Beta"}) in logged
    assert flow.request_said({"intake": {"blueprint": {"client": RB.UNKNOWN}}}, {"client": ""}) == {"client": ""}


def test_part6a_the_header_follows_the_client_the_request_names(on, monkeypatch):
    monkeypatch.setattr(CF, "held", lambda holder: {"frame": {}})
    monkeypatch.setattr(CF, "bound", lambda state, field, posture=None: {"ruolo": "persona_offesa",
                                                                          "cliente": "Mevio"}.get(field))
    state = {"intake": {"blueprint": {"client": "Caio"}}, "posture": {"role": "imputato"}}
    assert flow.followup_side(state) == "imputato"                  # the role read for Caio, not the frame's client's
    state["intake"]["blueprint"]["client"] = "Mevio"
    assert flow.followup_side(state) == "persona_offesa"            # the same party: the frame's role, as before


# --- part 6b: the pena of the article's own conduct ---------------------------------------------------------------------------

AIDING = ("Chiunque, dopo che fu commesso un delitto per il quale la legge stabilisce l'ergastolo o la reclusione, "
          "aiuta taluno a eludere le investigazioni dell'Autorità, è punito con la reclusione fino a quattro anni.")


def test_part6b_the_pena_from_the_sanction_formula_on():
    assert PF.pena(AIDING) == ("reclusione fino a quattro anni", 4, False)
    got = LM.pena_of(AIDING)
    assert got["known"] and not got["ergastolo"] and got["high"] == 4
    assert PF.pena("Si applica la pena dell'ergastolo se il fatto è commesso con premeditazione.")[2] is True
    assert PF.pena("Chiunque cagiona la morte di un uomo è punito con la reclusione non inferiore ad anni ventuno.")[1] \
        == 24.0
    facts = PF.extract("378", "c.p.", [(1, AIDING)])      # an offence's number; the text a paraphrase
    assert facts["pena"].startswith("reclusione fino a quattro anni") and "assise" not in str(facts.get("competenza"))


def test_part6b_a_stored_entry_of_version_4_has_its_pena_read_again(logged):
    row = {"_article": ("378", "c.p."), "s": {"plain_text": AIDING}}
    stored = {"version": 4, "pena": "ergastolo (co. 1)", "competenza": "Corte d'assise", "querela": False}
    out = PF.pena_now(row, stored)
    assert out["pena"].startswith("reclusione fino a quattro anni") and out["competenza"] != "Corte d'assise"
    assert any(e == "procedural_pena_reread" for e, _ in logged)
    assert PF.VERSION == 5 and 4 in PF.READ_VERSIONS


# --- part 6c: every institute names its norm ------------------------------------------------------------------------------------

def test_part6c_an_item_with_no_norm_is_left_out(logged):
    text = ("## Istituti di diritto sostanziale\n\n**Risoluzione** (art. 1453 c.c.): il caso la solleva.\n\n"
            "## Istituti di diritto processuale\n\nUn paragrafo senza titolo né norma.\n\n"
            "**Citazione** (art. 163 c.p.c.): la forma dell'atto.\n\nUn altro paragrafo che non cita nulla.")
    out, removed = O.istituti_items(text, ["1453 c.c.", "163 c.p.c."])
    assert "senza titolo" not in out and "non cita nulla" not in out
    assert "art. 1453 c.c." in out and "art. 163 c.p.c." in out and len(removed) == 2
    only, _ = O.istituti_items("## Istituti di diritto processuale\n\nNiente norme qui.", ["163 c.p.c."])
    assert O.ISTITUTI_NONE in only
    assert "non va scritto" in O.ISTITUTI_ITEM_RULE


# --- docs --------------------------------------------------------------------------------------------------------------------------

def test_docs_flags_and_copy_rows():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "79.19.40.38" in flags
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for key in ("opinion_writer.PARERE_ISTITUTI_OPENING", "opinion_writer.ISTITUTI_ITEM_RULE", "read_procedural.SYSTEM"):
        assert key in copy
