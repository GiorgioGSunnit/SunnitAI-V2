"""v79.19.33 (RULINGS_REASONING, default on): rulings as reasoning -- (1) each ruling the rulings check keeps goes to
the writer as a source, its principio (at most rulings.PRINCIPIO_CHARS) and its estremi under the article it supports;
the system text's rail on rulings becomes «cita solo le pronunce riportate …» with «Dove una pronuncia tra le fonti
enuncia il principio applicabile, argomenta la linea su quel principio, citandola con i suoi estremi»; check 2 strips
every other ruling and counts the given ones the prose cites (rulings_cited); (2) the check runs before the analysis
step on its likely lines (step_rulings) and the step may take a kept ruling's rule as an element (analysis_step.
ruling_elements), logged element_from_ruling {article, ruling, S-ids}; the writer's other material articles checked
after the step and merged (writer_rulings_after_step); (3) «Pronunce sulle norme applicate» prints the rulings the
prose used, the rest «Altre pronunce». Off: 79.19.32 as it was. Synthetic fixtures only (invented names, facts and
ruling numbers); no model, no graph, no database.
"""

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

import test_v79_15_0_analysis as T  # noqa: E402  (its autouse sealing fixture is re-exported below)
import test_v79_19_32_claim as C  # noqa: E402
from src.rag import analysis_step as A, interactive_flow as flow, opinion_writer as O, rulings  # noqa: E402

_sealed = T._sealed

R1 = "Cass. civ., Sez. II, n. 4321/2025"
R2 = "Cass. civ., Sez. II, n. 87/2026 (13.02.2026)"
P1 = ("La servitù per destinazione del padre di famiglia sorge quando le opere visibili e permanenti esistevano al "
      "momento in cui i fondi hanno cessato di appartenere allo stesso proprietario.")
P2 = "Il passaggio coattivo presuppone l'interclusione assoluta o relativa del fondo."
SENTENCES = [("S1", "Il fondo di Carlo Mori e quello di Elena Fabbri appartenevano entrambi al padre di Carlo."),
             ("S2", "Il padre aveva costruito un vialetto lastricato che attraversa il fondo oggi di Elena Fabbri.")]
# 79.19.38 (C1): a ruling's case sentence, quoted in place of its S-id
S2_QUOTED = f"(riguarda la frase del caso «{SENTENCES[1][1]}»)"


def checked():
    return rulings.check_against_case(
        {"kept": [{"id": "g1", "article": "1062 c.c.", "estremi": R1, "passage": P1},
                  {"id": "g2", "article": "1051 c.c.", "estremi": R2, "passage": P2}],
         "orientations": [], "landmarks": {}, "log": {}}, SENTENCES,
        lambda m, t: json.dumps([{"id": "R1", "riguarda": "sì", "frase": "S2"},
                                 {"id": "R2", "riguarda": "sì", "frase": "S1"}]))[0]


# --- (1) the writer: the kept rulings as sources ------------------------------------------------------------------------

def test_the_principio_is_cut_at_a_word_and_the_estremi_go_with_it():
    long = "parola " * 120
    cut = rulings.principio(long)
    assert len(cut) <= rulings.PRINCIPIO_CHARS and cut.endswith("…") and not cut.endswith(" …")
    assert rulings.principio(P1) == P1
    assert rulings.writer_passages(checked()) == {"1062 c.c.": [{"text": P1, "frase": "S2", "estremi": R1}],
                                                  "1051 c.c.": [{"text": P2, "frase": "S1",
                                                                 "estremi": "Cass. civ., Sez. II, n. 87/2026"}]}  # row 141


@pytest.mark.parametrize("text, cites", [
    ("come chiarito da Cass. civ., Sez. II, n. 4321/2025, la servitù", True),
    ("(Cass. 4321/25)", True),
    ("la sentenza n. 4321 del 2025", True),
    ("Cass. n. 14321/2025", False),
    ("Cass. n. 4321/2024", False),
    ("art. 4321 c.c.", False),
])
def test_the_prose_cites_a_ruling_by_its_number_and_its_year(text, cites):
    assert rulings.cites_ruling(text, R1) is cites


def _state():
    return {"records": {"1062 c.c.": {"grade": 3}, "1051 c.c.": {"grade": 3}}, "rulings_record": checked(),
            "rulings_check": {"kept": [{"id": "R1"}, {"id": "R2"}], "dropped": []}, "applicability": {"verdicts": {}},
            "sentences": [{"id": i, "text": t} for i, t in SENTENCES]}


ROWS = [{"_article": ("1062", "c.c."), "s": {"plain_text": C.ART_1062, "titolo_articolo": "Destinazione del padre di "
                                                                                          "famiglia"}},
        {"_article": ("1051", "c.c."), "s": {"plain_text": C.ART_1051, "titolo_articolo": "Passaggio coattivo"}}]


def _write(monkeypatch, prose):
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1062 c.c."], "general_part": [], "grade3": ["1051 c.c."],
                                                      "grade2": [], "grade2_why": {}, "grade2_withheld": []})
    seen = {}

    def call(messages, max_tokens):
        seen.update(system=messages[0].content, human=messages[-1].content)
        return prose
    out = O.write(_state(), {"analysis": {"linea_principale": {"articolo": "1062 c.c.", "stato": "verificata"}}},
                  ROWS, "Il caso di Carlo Mori.", "", call=call)
    return out, seen


def test_the_writer_gets_each_kept_ruling_with_its_estremi_and_may_cite_it(monkeypatch):
    monkeypatch.setenv("OPINION_SCOPE", "false")        # 79.19.39.1: the opinion as 79.19.39 printed it
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")   # 79.19.39.1: the writer's one call
    prose = ("La servitù è sorta per destinazione del padre di famiglia (art. 1062 c.c.): come afferma Cass. civ., "
             "Sez. II, n. 4321/2025, conta lo stato dei luoghi alla divisione. Non vale Cass. n. 555/2019 qui.")
    out, seen = _write(monkeypatch, prose)
    # 79.19.38 (C1); 79.19.39 (lever A): a line's rulings first, under its own lead
    assert f"{O.LINE_SOURCES_LEAD}:\n- {R1}: «{P1}» {S2_QUOTED}" in seen["human"]
    assert O.RULINGS_RAIL in seen["system"] and O.RULINGS_REASONING_RULE in seen["system"]
    assert O.NO_RULINGS_RAIL not in seen["system"] and O.PASSAGES_LEAD not in seen["human"]
    assert "Cass. civ., Sez. II, n. 4321/2025" in out["text"] and "555/2019" not in out["text"]
    assert out["checks"]["rulings_stripped"] == ["Cass. n. 555/2019"] and out["checks"]["rulings_cited"] == [R1]
    assert out["rulings_given"] == [R1, "Cass. civ., Sez. II, n. 87/2026"] and out["rulings_cited"] == [R1]   # row 141
    assert "sources" not in out["texts"][0]


def test_a_given_ruling_s_date_is_no_invented_date(monkeypatch):
    monkeypatch.setenv("OPINION_SCOPE", "false")        # 79.19.39.1: the opinion as 79.19.39 printed it
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")   # 79.19.39.1: the writer's one call
    # v79.19.35 (row 141): no ruling's date is given (rulings.PRINT_DATES off) -- one the prose writes is the
    # writer's own: taken out with its comma, the reference kept
    out, _ = _write(monkeypatch, "Il passaggio coattivo richiede l'interclusione (Cass. civ., Sez. II, n. 87/2026, "
                                 "13.02.2026).")
    assert "13.02.2026" not in out["text"] and "(Cass. civ., Sez. II, n. 87/2026)" in out["text"]
    assert out["checks"]["date_removed"][0]["dates"] == ["13.02.2026"]


def test_check_2_sees_a_ruling_cited_in_full():
    # «Cass. civ., Sez. II, n. …» was cut in two at «Sez. II» by the sentence split: never stripped before 79.19.33
    text, log = O.checks("Come afferma Cass. civ., Sez. II, n. 4321/2025, la servitù è sorta.", [], "", None)
    assert text == "Come afferma, la servitù è sorta." and log["rulings_stripped"] == ["Cass. civ., Sez. II, n. 4321/2025"]
    text, log = O.checks("Lo conferma Cass. pen., Sez. 5, n. 1234/2025. Il reato sussiste.", [], "", None)
    assert "1234/2025" not in text and text.endswith("Il reato sussiste.") and len(log["rulings_stripped"]) == 1


def test_off_the_writer_message_and_the_system_text_are_79_19_32_s(monkeypatch):
    monkeypatch.setenv("RULINGS_REASONING", "false")
    out, seen = _write(monkeypatch, "Come afferma Cass. civ., Sez. II, n. 4321/2025, la servitù è sorta.")
    assert seen["system"] == O.SYSTEM and O.NO_RULINGS_RAIL in O.SYSTEM
    assert f"{O.PASSAGES_LEAD}:\n- «{P1}» {S2_QUOTED}" in seen["human"] and "4321/2025" not in seen["human"]
    assert "4321/2025" not in out["text"] and "rulings_cited" not in out["checks"] and "rulings_given" not in out


def test_no_ruling_given_the_system_text_is_unchanged():
    assert O.system_text(False) == O.SYSTEM
    assert O.system_text(True) == O.SYSTEM.replace(O.NO_RULINGS_RAIL, O.RULINGS_RAIL + "\n" + O.RULINGS_REASONING_RULE
                                                   + "\n" + O.LINE_RULINGS_RULE)      # 79.19.39 (lever A)
    assert O.RULINGS_REASONING_RULE == ("Dove una pronuncia tra le fonti enuncia il principio applicabile, argomenta la "
                                        "linea su quel principio, citandola con i suoi estremi.")


# --- (3) «Pronunce»: the rulings the prose used; the rest «Altre pronunce» ----------------------------------------------

def test_pronunce_prints_the_rulings_the_prose_used_and_the_rest_under_altre_pronunce():
    rec = checked()
    used = rulings.rulings_used(rec, "Come afferma Cass. civ., Sez. II, n. 4321/2025, la servitù è sorta.")
    assert used == [R1]
    text = rulings.section_text(rec, used=used)
    first, rest = text.split(rulings.SECTION_TITLES["others"])
    assert first.startswith(rulings.SECTION_TITLES["rulings"]) and "4321/2025" in first and "87/2026" not in first
    # v79.19.35: the corpus line spans the years of the rulings printed, those of both titles
    assert "87/2026" in rest and rest.rstrip().endswith("Corpus giurisprudenziale disponibile: Cassazione 2025–2026.")
    none = rulings.section_text(rec, used=[])
    assert rulings.SECTION_TITLES["rulings"] not in none and rulings.SECTION_TITLES["others"] in none
    assert rulings.section_text(rec) == rulings.section_text(rec, used=None)      # as before
    assert rulings.SECTION_TITLES["others"] not in rulings.section_text(rec)


def test_the_opinion_s_section_splits_by_use(monkeypatch):
    seen = {}

    def section(record, points=None, used=None, lines=()):      # 79.19.39 (lever A): the lines' rulings first
        seen.update(kept=[r["estremi"] for r in record.get("kept") or []], used=used)
        return "SEZIONE PRONUNCE"
    monkeypatch.setattr(rulings, "section_text", section)
    state = _state()
    state["records"]["1137 c.c."] = {"grade": 2}
    draft = "La linea è l'art. 1051 c.c.; come afferma Cass. civ., Sez. II, n. 4321/2025, la servitù è sorta."
    text = flow.step_aside_answer(state, draft, [], "")
    assert "SEZIONE PRONUNCE" in text
    # the used ruling is printed though the prose cites no article of it; 1051's ruling, its article cited, is the rest
    assert seen["used"] == [R1] and seen["kept"] == [R1, "Cass. civ., Sez. II, n. 87/2026 (13.02.2026)"]
    monkeypatch.setenv("RULINGS_REASONING", "false")
    flow.step_aside_answer(_state(), draft, [], "")
    assert seen["used"] is None and seen["kept"] == ["Cass. civ., Sez. II, n. 87/2026 (13.02.2026)"]     # 79.19.32


# --- (2) the check before the step; the step's elements from rulings ---------------------------------------------------

def _records_state():
    return {"records": {"1062 c.c.": {"grade": 3}, "1051 c.c.": {"grade": 2}, "1061 c.c.": {"grade": 3},
                        "1027 c.c.": {"grade": 3, "dropped": "x"}, "1158 c.c.": {"grade": 1}},
            "applicability": {"verdicts": {}}, "charge": {"article": "1158 c.c."},
            "sentences": [{"id": s, "text": t, "source": "caso"} for s, t in SENTENCES]}


def test_the_rulings_before_the_step_are_the_likely_lines_and_after_it_the_rest_of_the_material(monkeypatch):
    monkeypatch.setenv("RULINGS_RECORD", "true")
    built = []

    def build(ctx, rows):
        built.append(sorted(ctx["records"]))
        return {"kept": [{"id": f"g{len(built)}", "article": label, "estremi": f"Cass. civ., Sez. II, n. {len(built)}0/2025",
                          "passage": "Un principio."} for label in sorted(ctx["records"])][:1],
                "orientations": [], "landmarks": {}, "log": {}}
    yes = reply_all()
    state = _records_state()
    assert flow.step_ruling_labels(state) == ["1062 c.c.", "1061 c.c.", "1158 c.c."]     # grade 3, the settled charge
    flow.step_rulings(state, [], "il caso", build=build, call=yes)
    assert built == [["1061 c.c.", "1062 c.c.", "1158 c.c."]] and state["rulings_check"]["before_step"] is True
    assert state["rulings_check"]["articles"] == ["1062 c.c.", "1061 c.c.", "1158 c.c."]
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1062 c.c."], "general_part": [], "grade3": ["1061 c.c."],
                                                      "grade2": ["1051 c.c."], "grade2_why": {}})
    record = flow.writer_rulings_after_step(state, None, [], "il caso", build=build, call=yes)
    assert built[1] == ["1051 c.c."]                                 # only what the first check did not see
    assert [r["estremi"] for r in record["kept"]] == ["Cass. civ., Sez. II, n. 10/2025", "Cass. civ., Sez. II, n. 20/2025"]
    log = state["rulings_check"]
    assert log["after_step"] == ["1051 c.c."] and log["calls"] == 2 and len(log["kept"]) == 2
    assert state["rulings_record"] is record and record["checked"] is True
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1062 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": [], "grade2_why": {}})
    assert flow.writer_rulings_after_step(state, None, [], "il caso", build=build, call=yes) is record
    assert len(built) == 2                                           # nothing left: no build, no call


def test_off_no_check_before_the_step_and_after_it_the_material_as_before(monkeypatch):
    monkeypatch.setenv("RULINGS_RECORD", "true")
    monkeypatch.setenv("RULINGS_REASONING", "false")
    built = []

    def build(ctx, rows):
        built.append(sorted(ctx["records"]))
        return {"kept": [], "orientations": [], "landmarks": {}, "log": {}}
    state = _records_state()
    assert flow.step_rulings(state, [], "il caso", build=build, call=reply_all()) is None and built == []
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1062 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": ["1051 c.c."], "grade2_why": {}})
    flow.writer_rulings_after_step(state, None, [], "il caso", build=build, call=reply_all())
    assert built == [["1051 c.c.", "1062 c.c."]] and not state["rulings_check"].get("before_step")


def reply_all():
    def call(messages, max_tokens):
        ids = [x.split("]")[0] for x in messages[-1].content.split("[R")[1:]]
        return json.dumps([{"id": f"R{i}", "riguarda": "sì", "frase": "S2"} for i in ids])
    return call


def test_a_kept_ruling_s_rule_is_an_element_of_its_article_for_the_step(monkeypatch):
    # v79.19.35 (row 140): only a passage that names its own article -- P1 names none, so no element
    assert A.ruling_elements({"rulings_record": checked(), "rulings_check": {"before_step": True, "kept": []}}) == {}
    named = P1.replace("sorge quando", "(art. 1062 c.c.) sorge quando")
    record = rulings.check_against_case({"kept": [{"id": "g1", "article": "1062 c.c.", "estremi": R1, "passage": named}],
                                         "orientations": [], "landmarks": {}, "log": {}}, SENTENCES,
                                        lambda m, t: json.dumps([{"id": "R1", "riguarda": "sì", "frase": "S2"}]))[0]
    state = {"rulings_record": record, "rulings_check": {"before_step": True, "kept": []}}
    els = A.ruling_elements(state)
    key = flow._key(flow._parse_label("1062 c.c."))
    assert els[key] == [{"id": "giur1", "testo": f"(giurisprudenza: {R1}) {named}", "ruling": R1}]
    assert A.ruling_elements({**state, "rulings_check": {"kept": []}}) == {}            # checked after the step: none
    monkeypatch.setenv("RULINGS_REASONING", "false")
    assert A.ruling_elements(state) == {}


def _inp_with_ruling():
    norms = [C.NORMS[0], {**C.NORMS[1], "elements": C.NORMS[1]["elements"] + [
        {"id": "giur1", "testo": f"(giurisprudenza: {R1}) {P1}", "ruling": R1}]}]
    return C._inp(norms=norms)


def test_the_step_may_take_the_ruling_s_rule_and_it_is_logged():
    inp = _inp_with_ruling()
    n1062 = next(n for n in inp["norms"] if n["article"] == "1062 c.c.")
    giur = n1062["elements"][-1]
    assert giur["ruling"] == R1 and giur["eid"] == A.element_id("1062 c.c.", 4)
    taken = {"articolo": "1062 c.c.", "elemento": giur["eid"], "esito": "provato", "cita_fatti": ["S2"],
             "parte_che_afferma": None}
    model = T._Model(T._reply(C.LINE_1062, elementi=C.ELS[2:] + [taken]))
    a = A.analyse(inp, call=model)["analysis"]
    system = model.seen[0]["messages"][0].content
    assert A.RULING_ELEMENT_RULE in system and f"[{giur['eid']}] (giurisprudenza: {R1})" in \
        model.seen[0]["messages"][-1].content
    els = a["elementi"]["1062 c.c."]
    assert [e["esito"] for e in els] == ["provato", "provato", "provato", "provato"] and els[-1]["ruling"] == R1
    assert a["element_from_ruling"] == [{"article": "1062 c.c.", "ruling": R1, "sids": ["S2"], "esito": "provato",
                                         "eid": giur["eid"]}]


def test_a_ruling_s_rule_the_step_does_not_take_is_no_element_of_the_line():
    inp = _inp_with_ruling()
    res = A.analyse(inp, call=T._Model(T._reply(C.LINE_1062, elementi=C.ELS[2:])))
    els = res["analysis"]["elementi"]["1062 c.c."]
    assert len(els) == 3 and not any(e.get("ruling") for e in els) and res["analysis"]["element_from_ruling"] == []
    assert res["counters"]["analysis_element_missing"] == 0
    plain = A.analyse(C._inp(), call=T._Model(T._reply(C.LINE_1062, elementi=C.ELS[2:])))
    assert plain["analysis"]["element_from_ruling"] == []


def test_no_ruling_element_no_rule_in_the_step_s_prompt():
    model = T._Model(T._reply(C.LINE_1062, elementi=C.ELS[2:]))
    A.analyse(C._inp(), call=model)
    assert A.RULING_ELEMENT_RULE not in model.seen[0]["messages"][0].content
    assert model.seen[0]["messages"][0].content == A.prompt_system()


def test_the_flow_logs_each_element_drawn_from_a_ruling(monkeypatch):
    logged = []
    monkeypatch.setattr(flow, "_log", lambda event, data: logged.append((event, data)))
    monkeypatch.setattr(A, "enabled", lambda: True)
    monkeypatch.setattr(A, "inputs", lambda state: {})
    monkeypatch.setattr(A, "run", lambda state, inp=None, started=None: {"status": "ok", "analysis": {
        "element_from_ruling": [{"article": "1062 c.c.", "ruling": R1, "sids": ["S2"], "esito": "provato",
                                 "eid": "A1062cc:E4"}]}, "counters": {}})
    monkeypatch.setattr(A, "view", lambda result, inp: {})
    flow.analysis_step_run({})
    assert [x for x in logged if x[0] == "element_from_ruling"] == [("element_from_ruling", {
        "article": "1062 c.c.", "ruling": R1, "sids": ["S2"], "esito": "provato", "eid": "A1062cc:E4"})]
