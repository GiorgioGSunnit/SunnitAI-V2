"""v79.19.20, on 443687f (the sid logger): the writer argues verdicts, not candidates (OPINION_WRITER) -- (1) each
article text in the writer's message carries its status line (linea verificata / grado 3 / grado 2, confermato dal
giudizio / parte generale / rito) and a line its elements' esiti by S-id; the system text's verdicts rule; (2) the rulings
checked against the case before the section is printed and before the writer is called (one batched call: a passage
answered «sì» with a valid S-id is printed and handed to the writer under its article, every other entry dropped and
logged rulings_check); (3) the qualification rule and the leading line's weak or contested fit. Synthetic fixtures only
(invented names and facts); no model, no graph, no database.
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

from src.rag import interactive_flow as flow, opinion_writer as O, rulings  # noqa: E402

SENTENCES = [("S1", "Marta Bellini è proprietaria di un appartamento nel condominio di via dei Tigli 4."),
             ("S2", "L'assemblea del 6 ottobre ha approvato lavori al tetto per 120.000 euro."),
             ("S3", "Marta Bellini non era presente all'assemblea.")]


def record():
    """An invented rulings record: two passages under 1137 c.c., one ruling with no passage, a landmark, an
    orientation."""
    return {"kept": [{"id": "g1", "article": "1137 c.c.", "estremi": "Cass. civ., Sez. II, n. 1001/2025",
                      "passage": "Il condomino assente può impugnare la delibera entro trenta giorni dalla comunicazione."},
                     {"id": "g2", "article": "1137 c.c.", "estremi": "Cass. civ., Sez. II, n. 1002/2025",
                      "passage": "La delibera sulla ripartizione delle spese di un supercondominio è nulla."},
                     {"id": "g3", "article": "1136 c.c.", "estremi": "Cass. civ., Sez. VI, n. 1003/2026", "passage": ""}],
            "orientations": [{"article": "1137 c.c.", "element": "x", "status": "prevalente", "rulings": []}],
            "landmarks": {"1136 c.c.": [{"estremi": "Cass. S.U. n. 9/2025",
                                         "principio": "Le maggioranze si calcolano sui presenti e sui millesimi."}]},
            "log": {}}


def reply(*objs):
    return lambda messages, max_tokens: json.dumps(list(objs), ensure_ascii=False)


# --- (2) the rulings check ----------------------------------------------------------------------------------------------

def test_only_a_passage_answered_yes_with_a_valid_sid_is_kept():
    seen = {}

    def call(messages, max_tokens):
        seen.update(system=messages[0].content, human=messages[-1].content, tokens=max_tokens)
        return ('```json\n[{"id": "R1", "riguarda": "sì", "frase": "S3"}, {"id": "R2", "riguarda": "no", '
                '"frase": null}, {"id": "R3", "riguarda": "sì", "frase": "S9"}]\n```')
    checked, log = rulings.check_against_case(record(), SENTENCES, call)
    assert seen["system"] == rulings.CHECK_SYSTEM and "S3 Marta Bellini non era presente" in seen["human"]
    assert "Art. 1137 c.c.:\n[R1] «Il condomino assente" in seen["human"] and "[R3] «Le maggioranze" in seen["human"]
    assert seen["tokens"] == rulings.CHECK_TOKENS[0] + 3 * rulings.CHECK_TOKENS[1]      # one call, three passages
    assert [r["estremi"] for r in checked["kept"]] == ["Cass. civ., Sez. II, n. 1001/2025"]
    assert checked["kept"][0]["frase"] == "S3" and checked["landmarks"] == {} and checked["orientations"] == []
    assert log["kept"] == [{"id": "R1", "kind": "ruling", "article": "1137 c.c.",
                            "estremi": "Cass. civ., Sez. II, n. 1001/2025", "frase": "S3"}]
    assert [(d["id"], d["why"]) for d in log["dropped"]] == [("R2", "no"), ("R3", "frase non valida"),
                                                              ("", "nessun passaggio")]
    assert log["calls"] == 1 and log["orientations_dropped"] == 1 and log["error"] == ""


def test_a_failed_or_cut_call_prints_nothing_the_check_has_not_seen():
    def fail(messages, max_tokens):
        raise TimeoutError("no reply")
    checked, log = rulings.check_against_case(record(), SENTENCES, fail)
    assert checked["kept"] == [] and checked["landmarks"] == {} and log["error"].startswith("TimeoutError")
    assert {d["why"] for d in log["dropped"]} == {"chiamata fallita", "nessun passaggio"}
    checked, log = rulings.check_against_case(record(), SENTENCES, reply({"id": "R2", "riguarda": "sì", "frase": "S2"}))
    assert [r["id"] for r in checked["kept"]] == ["g2"] and {d["why"] for d in log["dropped"]} == \
        {"non risposto", "nessun passaggio"}
    none, log = rulings.check_against_case({"kept": [], "landmarks": {}}, SENTENCES, fail)
    assert log["calls"] == 0 and none["kept"] == []                                 # nothing to judge: no call
    text = rulings.section_text(rulings.check_against_case(record(), SENTENCES, fail)[0])
    assert rulings.CHECKED_NONE_LINE in text and "1001/2025" not in text and rulings.NO_RULINGS_LINE not in text
    assert rulings.NO_RULINGS_LINE in rulings.section_text({"kept": [], "landmarks": {}})        # unchecked: as before


def test_the_writer_rulings_and_the_printed_section_are_the_checked_record(monkeypatch):
    monkeypatch.setenv("RULINGS_RECORD", "true")
    built = []

    def build(ctx, rows):
        built.append(sorted(ctx["records"]))
        return record()
    state = {"records": {"1137 c.c.": {"grade": 3}, "1136 c.c.": {"grade": 2}},
             "sentences": [{"id": s, "text": t, "source": "caso"} for s, t in SENTENCES]
             + [{"id": "S4", "text": "Si assume che la delibera sia stata comunicata.", "source": "sistema"}],
             "applicability": {"verdicts": {}}}
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1137 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": ["1136 c.c."], "grade2_why": {}})
    seen = {}

    def call(messages, max_tokens):
        seen["human"] = messages[-1].content
        return json.dumps([{"id": "R1", "riguarda": "sì", "frase": "S3"}, {"id": "R3", "riguarda": "sì", "frase": "S2"}])
    checked = flow.writer_rulings(state, None, [], "il caso", build=build, call=call)
    assert built == [["1136 c.c.", "1137 c.c."]] and "S4" not in seen["human"]      # the assumption is no fact
    assert state["rulings_record"] is checked and [r["id"] for r in checked["kept"]] == ["g1"]
    assert list(checked["landmarks"]) == ["1136 c.c."] and state["rulings_check"]["kept"][1]["kind"] == "landmark"
    assert rulings.writer_passages(checked) == {      # v79.19.33: each with its estremi
        "1137 c.c.": [{"text": "Il condomino assente può impugnare la delibera entro trenta giorni dalla comunicazione.",
                       "frase": "S3", "estremi": "Cass. civ., Sez. II, n. 1001/2025"}],
        "1136 c.c.": [{"text": "Le maggioranze si calcolano sui presenti e sui millesimi.", "frase": "S2",
                       "estremi": "Cass. S.U. n. 9/2025"}]}
    assert rulings.writer_passages(record()) == {}                  # a record the check has not seen: nothing
    part = rulings.cited_part(checked, ["1137 c.c."])
    assert [r["id"] for r in part["kept"]] == ["g1"] and part["landmarks"] == {}
    monkeypatch.setenv("RULINGS_RECORD", "false")
    fresh = {"records": state["records"]}
    assert flow.writer_rulings(fresh, None, [], "", build=build, call=call) is None and "rulings_check" not in fresh


def test_step_aside_prints_the_checked_part_and_never_builds_another(monkeypatch):
    monkeypatch.setenv("RULINGS_RECORD", "true")
    checked = rulings.check_against_case(record(), SENTENCES, reply({"id": "R1", "riguarda": "sì", "frase": "S3"},
                                                                    {"id": "R3", "riguarda": "sì", "frase": "S1"}))[0]
    state = {"records": {"1137 c.c.": {"grade": 3, "requisites": []}, "1136 c.c.": {"grade": 2, "requisites": []}},
             "rulings_record": checked, "rulings_check": {"kept": [], "dropped": []}}

    def never(ctx, rows):
        raise AssertionError("a record built past the check")
    out = flow.step_aside_answer(state, "**1. Sintesi**\n\nLa delibera si impugna ai sensi dell'art. 1137 c.c.", [],
                                 "il caso", "", build=never)
    assert "Cass. civ., Sez. II, n. 1001/2025" in out and "1002/2025" not in out and "1003/2026" not in out
    assert "Cass. S.U. n. 9/2025" not in out                       # 1136 c.c. is not cited by the prose
    assert state["rulings_record"]["kept"] == [checked["kept"][0]]


# --- (1) and (3) the verdicts in the writer's message ------------------------------------------------------------------

def verified():
    return {"analysis": {
        "linea_principale": {"articolo": "1137 c.c.", "stato": "verificata"},
        "linea_subordinata": {"articolo": "1105 c.c.", "stato": "addebito_del_quadro"},
        "elementi": {"1137 c.c.": [
            {"elemento": "delibera assembleare contraria alla legge o al regolamento", "esito": "provato",
             "cita_fatti": ["S2"]},
            {"elemento": "condomino assente, dissenziente o astenuto", "esito": "contestato", "cita_fatti": ["S3"]},
            {"elemento": "impugnazione entro trenta giorni", "esito": "da_provare", "cita_fatti": []}]}}}


GIVEN = {"lines": ["1137 c.c.", "1105 c.c."], "general_part": ["52 c.p."], "grade3": ["1136 c.c."],
         "grade2": ["1129 c.c.", "702 c.p.c.", "1118 c.c."],
         "grade2_why": {"1129 c.c.": "confermato dal giudizio di applicabilità", "702 c.p.c.": "procedura del rito",
                        "1118 c.c.": "legge di una linea"}}


def test_each_article_has_its_status_line_and_a_line_its_elements():
    weak = {"applicability": {"verdicts": {"1137 c.c.": {"fit": "si", "state": "verified_weak"}}}}
    contested = {"applicability": {"verdicts": {"1137 c.c.": {"fit": "dipende", "state": "verified"}}}}
    assert O.status_line("1137 c.c.", GIVEN, verified(), weak) == \
        "linea verificata (principale); giudizio di applicabilità: debole"
    assert O.status_line("1137 c.c.", GIVEN, verified(), contested) == \
        "linea verificata (principale); giudizio di applicabilità: contestato"
    assert O.status_line("1137 c.c.", GIVEN, verified(), {}) == "linea verificata (principale)"
    assert O.status_line("1105 c.c.", GIVEN, verified(), weak) == "linea (addebito del quadro) (subordinata)"
    assert [O.status_line(x, GIVEN, verified(), {}) for x in ("52 c.p.", "1136 c.c.", "1129 c.c.", "702 c.p.c.",
                                                               "1118 c.c.")] == \
        ["parte generale", "grado 3", "grado 2, confermato dal giudizio", "rito", "grado 2, legge di una linea"]
    assert O.fit_signal({"applicability": {"verdicts": {"x": {"fit": "si", "state": "verified",
                                                              "contradicts": True}}}}, "x") == "contestato"
    # 79.19.38.1 (C1): the cited facts quoted, never their S-id -- an id naming no sentence left out
    said = dict(SENTENCES)
    assert O.element_lines(verified(), "1137 c.c.", said) == [
        f"- delibera assembleare contraria alla legge o al regolamento: provato (fatti del caso: «{said['S2']}»)",
        f"- condomino assente, dissenziente o astenuto: contestato (fatti del caso: «{said['S3']}»)",
        "- impugnazione entro trenta giorni: da provare"]
    assert O.element_lines(verified(), "1137 c.c.")[0] == \
        "- delibera assembleare contraria alla legge o al regolamento: provato"
    assert O.element_lines(verified(), "1136 c.c.") == []


def test_the_writer_message_carries_the_verdicts_and_the_checked_passages(monkeypatch):
    monkeypatch.setenv("RULINGS_REASONING", "false")        # v79.19.33: the flag off -- 79.19.20's message
    rows = [{"_article": ("1137", "c.c."), "s": {"plain_text": "Contro le deliberazioni contrarie alla legge ogni "
                                                               "condomino assente può adire l'autorità giudiziaria.",
                                                 "titolo_articolo": "Impugnazione delle deliberazioni"}},
            {"_article": ("1136", "c.c."), "s": {"plain_text": "L'assemblea è regolarmente costituita.",
                                                 "titolo_articolo": "Costituzione dell'assemblea"}}]
    checked = rulings.check_against_case(record(), SENTENCES, reply({"id": "R1", "riguarda": "sì", "frase": "S3"}))[0]
    state = {"records": {"1137 c.c.": {"grade": 3}, "1136 c.c.": {"grade": 3}}, "rulings_record": checked,
             "rulings_check": {"kept": [{"id": "R1"}], "dropped": []},
             "applicability": {"verdicts": {"1137 c.c.": {"fit": "no", "state": "verified"}}},
             "sentences": [{"id": i, "text": t} for i, t in SENTENCES]}
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1137 c.c."], "general_part": [], "grade3": ["1136 c.c."],
                                                      "grade2": [], "grade2_why": {}, "grade2_withheld": []})
    seen = {}

    def call(messages, max_tokens):
        seen.update(system=messages[0].content, human=messages[-1].content)
        return "Il parere."
    out = O.write(state, verified(), rows, "Il caso.", "", call=call)
    human = seen["human"]
    assert O.VERDICTS_RULE in seen["system"] and O.QUALIFICATION_RULE in seen["system"]
    block = human[human.index("ARTICOLO: 1137 c.c."):human.index("ARTICOLO: 1136 c.c.")]
    assert block.startswith("ARTICOLO: 1137 c.c. — Impugnazione delle deliberazioni\n"
                            "STATO: linea verificata (principale); giudizio di applicabilità: contestato\nELEMENTI:\n"
                            "- delibera assembleare contraria alla legge o al regolamento: provato (fatti del caso: "
                            "«L'assemblea del 6 ottobre ha approvato lavori al tetto per 120.000 euro.»)\n")
    assert not re.search(r"\bS\d+\b", human)         # 79.19.38.1 (C1): no S-id anywhere in the writer's message
    # 79.19.38 (C1): the case sentence quoted in place of its S-id (the writer's case text is not numbered)
    assert f"{O.PASSAGES_LEAD}:\n- «Il condomino assente può impugnare la delibera entro trenta giorni dalla " \
           "comunicazione.» (riguarda la frase del caso «Marta Bellini non era presente all'assemblea.»)" in block
    assert "1001/2025" not in human                                # the writer gets the principle, not the estremi
    assert "ARTICOLO: 1136 c.c. — Costituzione dell'assemblea\nSTATO: grado 3\nL'assemblea" in human
    assert [t["status"] for t in out["texts"]] == ["linea verificata (principale); giudizio di applicabilità: contestato",
                                                   "grado 3"] and "passages" not in out["texts"][0]
    state.pop("rulings_check")                                      # unchecked: no passage in the message
    O.write(state, verified(), rows, "Il caso.", "", call=call)
    assert O.PASSAGES_LEAD not in seen["human"]


def test_the_recall_stores_the_rulings_check():
    import retrieval_recall as R
    checked = rulings.check_against_case(record(), SENTENCES, reply({"id": "R1", "riguarda": "sì", "frase": "S3"}))
    w = R.at_writer({"reached": True, "rulings_check": checked[1], "writer_passages": 1}, {})
    assert len(w["rulings_check"]["kept"]) == 1 and w["writer_passages"] == 1
    assert 'out["rulings_check"] = dict(state["rulings_check"])' in __import__("inspect").getsource(R.writer_view)


# --- (4) the co-cited anchors ---------------------------------------------------------------------------------------------

from src.rag import co_cited, topic_groups  # noqa: E402


def cited_rows():
    """The co-citation query's rows for an invented lead (1137 c.c.), best first: the ricorso's boilerplate among them."""
    return [{"n": 96, "code": "c.p.c.", "article": "360", "k": 59}, {"n": 96, "code": "c.c.", "article": "1136", "k": 27},
            {"n": 96, "code": "c.c.", "article": "1123", "k": 26}, {"n": 96, "code": "Cost.", "article": "111", "k": 15},
            {"n": 96, "code": "c.c.", "article": "1130", "k": 21}, {"n": 96, "code": "c.c.", "article": "1135", "k": 21},
            {"n": 96, "code": "c.c.", "article": "1117", "k": 20}, {"n": 96, "code": "c.c.", "article": "1118", "k": 15},
            {"n": 96, "code": "c.c.", "article": "1129", "k": 14}, {"n": 96, "code": "c.p.c.", "article": "348-ter",
                                                                   "k": 14},
            {"n": 96, "code": "c.c.", "article": "1138", "k": 11}, {"n": 96, "code": "c.c.", "article": "1120", "k": 2}]


class FakeSession:
    def __init__(self, rows, count=0):
        self.rows, self.count, self.calls = rows, count, []

    def run(self, query, **params):
        self.calls.append(params)
        session = self

        class Result:
            def data(self):
                return session.rows

            def single(self):
                return {"n": session.count}
        return Result()


def test_the_co_cited_set_top_eight_three_rulings_no_boilerplate():
    got = co_cited.anchors(FakeSession(cited_rows()), "1137 c.c.")
    assert got["rulings"] == 96 and got["cites"] is True
    assert got["anchors"] == [["1136 c.c.", 27], ["1123 c.c.", 26], ["1130 c.c.", 21], ["1135 c.c.", 21],
                              ["1117 c.c.", 20], ["1118 c.c.", 15], ["1129 c.c.", 14], ["348-ter c.p.c.", 14]]
    assert co_cited.pick(cited_rows(), top=20)[-1] == ["1138 c.c.", 11]           # 1120 c.c.: 2 rulings, out
    special = FakeSession(cited_rows())
    got = co_cited.anchors(special, "73 d.P.R. 309/1990")                         # no CITES edge: no query
    assert got == {"lead": "73 d.P.R. 309/1990", "rulings": 0, "anchors": [], "cites": False, "s": 0.0}
    assert special.calls == []
    alone = co_cited.anchors(FakeSession([], count=2), "1105 c.c.")             # cited, nothing beside it
    assert alone["rulings"] == 2 and alone["anchors"] == []
    assert co_cited.anchor_labels({"anchors": [["1136 c.c.", 27]]}, {"anchors": [["1136 c.c.", 3], ["1117 c.c.", 4]]}
                                  ) == ["1136 c.c.", "1117 c.c."]


def row(label, **tags):
    n, c = label.split(" ", 1)
    return {"_article": (n, c), "s": {"plain_text": f"Testo dell'art. {label}."}, **tags}


def test_round_one_tags_fetches_and_keeps_the_anchors_past_the_scope_and_matter_gates(monkeypatch):
    monkeypatch.setattr(flow, "_log", lambda *a, **k: None)
    import src.rag.article_text as article_text
    monkeypatch.setattr(article_text, "fill_texts", lambda session, rows, store=None: None)
    rows = [row("1137 c.c."), row("1136 c.c."), row("2043 c.c.")]
    out = {}
    got = flow.co_cited_rows(None, [], None, rows, "1137 c.c.", out,
                             query=lambda lead: {"lead": lead, "rulings": 96, "cites": True, "s": 0.1,
                                                 "anchors": [["1136 c.c.", 27], ["1123 c.c.", 26], ["1130 c.c.", 21]]},
                             fetch=lambda refs: [row(f"{n} {c}") for n, c in refs if n != "1130"])
    labels = [f"{r['_article'][0]} {r['_article'][1]}" for r in got]
    assert labels == ["1137 c.c.", "1136 c.c.", "2043 c.c.", "1123 c.c."]
    assert [r.get("_co_cited") for r in got] == [None, "1137 c.c.", None, "1137 c.c."]
    log = out["co_cited_anchors"]
    assert (log["present"], log["added"], log["missing"]) == (["1136 c.c."], ["1123 c.c."], ["1130 c.c."])
    assert flow.found_by(got[3]) == ["co_cited"]
    # a scope or matter gate drops an anchor: back after the kept ones, logged; any other row stays dropped
    kept = flow.keep_co_cited(got, [got[0]], "matter_gate", out)
    assert kept == [got[0], got[1], got[3]] and log["bypassed"] == {"matter_gate": ["1136 c.c.", "1123 c.c."]}
    # after the gates: graded first inside the cap (must), the others' gate said
    must = flow.co_cited_keep([got[0], got[3]], ["1137 c.c."], {"1136 c.c.": "general_part_gate"}, out)
    assert must == ["1137 c.c.", "1123 c.c."] and log["kept"] == ["1123 c.c."]
    assert log["gated"] == {"1136 c.c.": "general_part_gate"}
    out["grading"] = {"grades": {"1123 c.c.": 3, "2043 c.c.": 0}}
    flow.co_cited_grades(out)
    assert log["grades"] == {"1123 c.c.": 3}
    src = __import__("inspect").getsource(flow._retrieve)
    for gate in flow.CO_CITED_GATES:
        assert f'keep_co_cited(before_{gate.split("_")[0]}, article_rows, "{gate}", out)' in src
    assert src.index("co_cited_rows(") < src.index("area_gate(article_rows")
    assert src.index("co_cited_keep(") < src.index("grading_keep(article_rows, case, anchor_keep, must)")


def test_the_topic_limit_and_the_capo_gate_on_topics_keep_the_anchors():
    topic = {"title": "Impugnazione", "articles": [f"{n} c.c." for n in range(1100, 1110)] + ["1123 c.c.", "1130 c.c."],
             "planned": 12, "grades": {"1123 c.c.": 2, "1130 c.c.": 1}}
    rows = [row("1123 c.c.", _co_cited="1137 c.c."), row("1130 c.c.", _co_cited="1137 c.c.")]
    wanted = flow._topic_refs(topic)
    assert len(wanted) == flow.TOPIC_ARTICLES and ("1123", "c.c.") not in wanted
    assert flow.co_cited_past_topics([topic], rows, wanted) == [("1123", "c.c.")]     # 1130: grade 1, not kept
    scope = {"x": 1}
    import src.rag.topic_groups as tg
    orig = tg.out_of_scope
    try:
        tg.out_of_scope = lambda ref, sc: ref[0] in ("1123", "1104")
        log = {}
        kept = topic_groups.gate_topics([topic], scope, log, keep=["1123 c.c."])
        assert "1123 c.c." in kept[0]["articles"] and "1104 c.c." not in kept[0]["articles"]
    finally:
        tg.out_of_scope = orig


def test_the_round_one_lead_is_the_frames_charge(monkeypatch):
    monkeypatch.setattr(co_cited, "enabled", lambda: True)
    frame = {"frame": {"addebito_o_domanda": {"articolo": "1137 c.c.", "frase": "impugnare la delibera"}}}
    assert flow.co_cited_lead_of(frame) == "1137 c.c."
    assert flow.co_cited_lead_of({"frame": {}}) == "" and flow.co_cited_lead_of(None) == ""
    monkeypatch.setattr(co_cited, "enabled", lambda: False)
    assert flow.co_cited_lead_of(frame) == ""
    src = __import__("inspect").getsource(flow.analyse_case)
    assert '**({"co_cited_lead": lead} if lead else {})' in src


def test_each_verified_line_its_anchors_graded_and_judged_at_the_answer(monkeypatch):
    monkeypatch.setattr(flow, "_log", lambda *a, **k: None)
    monkeypatch.setattr(co_cited, "enabled", lambda: True)
    import src.rag.applicability as applicability
    monkeypatch.setattr(applicability, "enabled", lambda: True)
    state = {"co_cited_anchors": {"lead": "1137 c.c."},
             "records": {"1137 c.c.": {"grade": 3, "dropped": None}, "1117 c.c.": {"grade": 2, "dropped": None},
                         "1102 c.c.": {"grade": None, "dropped": "prefiltro (fuori dai primi N per somiglianza)",
                                       "kept": []}},
             "rows": [], "applicability": {"verdicts": {"1137 c.c.": {"fit": "si", "state": "verified"}}}}
    queried, judged = [], []

    def query(lead):
        queried.append(lead)
        return {"lead": lead, "rulings": 40, "cites": True, "s": 0.2,
                "anchors": [["1117 c.c.", 12], ["1102 c.c.", 9], ["1108 c.c.", 7], ["1110 c.c.", 5], ["1418 c.c.", 4]]}

    def grade(st, rows):
        g = {"1102": 2, "1108": 3, "1110": 1}
        return [{**r, "_grade": g[r["_article"][0]]} for r in rows if r["_article"][0] in g]

    def judge(st, posture, labels, have):
        judged.append(list(labels))
        return {x: {"fit": "si", "state": "verified"} for x in labels}
    added = flow.line_anchors(state, verified(), {"role": "attore"}, [row("1102 c.c.")], {("1418", "c.c.")},
                              query=query, fetch=lambda keys: [row(f"{n} {c}") for n, c in keys], grade=grade,
                              judge=judge)
    assert queried == ["1105 c.c."]                         # 1137 c.c. was round 1's lead
    log = state["co_cited_lines"][0]
    assert log["already"] == ["1117 c.c."] and log["dead"] == ["1418 c.c."]
    assert log["graded"] == {"1102 c.c.": 2, "1108 c.c.": 3, "1110 c.c.": 1}
    assert log["records"] == ["1102 c.c.", "1108 c.c."] and judged == [["1102 c.c.", "1108 c.c."]]
    recs = state["records"]
    assert recs["1102 c.c."]["dropped"] is None and recs["1102 c.c."]["grade"] == 2
    assert recs["1108 c.c."]["kept"] == ["grado 3", "citato con la linea 1105 c.c. dalle sentenze"]
    assert "1110 c.c." not in recs
    assert state["applicability"]["verdicts"]["1108 c.c."] == {"fit": "si", "state": "verified"}
    assert state["applicability"]["verdicts"]["1137 c.c."] == {"fit": "si", "state": "verified"}      # unmoved
    assert sorted(r["_article"][0] for r in added) == ["1102", "1108", "1117"]      # 1117: its row read, no text held
    assert len(state["rows"]) == 3
    src = __import__("inspect").getsource(flow._write_answer)
    assert src.index("line_anchors(") < src.index("writer_rulings_after_step(state, verified, all_rows, case)")


def test_the_recall_reads_the_co_cited_set_against_the_key_articles():
    import retrieval_recall as R
    view = R.co_cited_view({"lead": "1137 c.c.", "rulings": 96, "cites": True,
                            "anchors": [["1136 c.c.", 27], ["1123 c.c.", 26]], "kept": ["1136 c.c.", "1123 c.c."],
                            "grades": {"1136 c.c.": 3, "1123 c.c.": 1}, "bypassed": {"matter_gate": ["1123 c.c."]}},
                           [{"lead": "73 d.P.R. 309/1990", "rulings": 0, "cites": False, "anchors": []}],
                           ["1137 c.c.", "1136 c.c.", "1105 c.c."], {"expected": ["1137 c.c.", "1136 c.c."]})
    assert view["key_in_set"] == ["1136 c.c."] and view["key_at_writer"] == ["1136 c.c."]
    assert [x["stage"] for x in view["leads"]] == ["round 1", "answer"]
    results = [{"id": "civ_x", "area": "civile", "expected": {"1137 c.c.": [], "1136 c.c.": [], "1105 c.c.": []},
                "stages": {s: {"hits": []} for s in R.STAGES}, "none": [],
                "found_by": {x: [] for x in ("1137 c.c.", "1136 c.c.", "1105 c.c.")}, "misses": [],
                "round1": {}, "co_cited": view}]
    s = R.summary(results)["co_cited"]
    assert (s["key_in_set"], s["leads"], s["leads_below_min"], s["leads_no_cites"]) == (1, 2, 1, 1)
    md = R.markdown(results)
    assert "## Co-cited anchors (item 4)" in md and "73 d.P.R. 309/1990 (0, no CITES, answer)" in md


# ---- the cross-reference clause: a number is one clause (found by the item-4 recall: the answer hung in _forced) ----

import subprocess  # noqa: E402

from src.rag.nodes import retrieval as RT  # noqa: E402

LONG_RUN = ("1. Alla riscossione del tributo speciale si applicano gli articoli: 208, comma 2, riferito all'articolo 247; "
            + "; ".join(str(n) for n in range(210, 260)) + ".")


def test_a_window_of_numbers_with_no_act_after_it_ends_at_once():
    """An invented text with a long run of article numbers and no act after them: every run's look-ahead ends in a
    child process within the time limit (the old \\d+ split each number every way and never ended)."""
    child = ("import sys; sys.path.insert(0, %r)\nfrom src.rag.nodes import retrieval as R\nt = %r\n"
             "print(sum(bool(R._OTHER_ACT_AFTER.match(t, m.end(), m.end() + 160)) for m in R._CROSS_REF_RUN.finditer(t)))"
             % (str(ROOT), LONG_RUN))
    out = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=30, cwd=str(ROOT))
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "0"


def test_the_clause_keeps_what_it_read_another_act_and_this_code():
    """The same outcomes as before on the documented shapes: another act after the run is read, this code's is not."""
    def other(text):
        run = next(RT._CROSS_REF_RUN.finditer(text))
        return bool(RT._OTHER_ACT_AFTER.match(text, run.end(), run.end() + 160))
    assert other("si applica l'articolo 186, comma 2, del decreto legislativo n. 285/1992")
    assert other("ai sensi degli articoli 2 e 3 della legge n. 689/1981")
    assert other("a norma dell'art. 444 c.p.p.")
    assert other("di cui all'articolo 12, commi 1 e 3, lettera b), del testo unico")
    assert not other("si applica l'articolo 186 del presente codice")
    assert not other("previsti dagli articoli 581 e 582, primo comma, sono puniti")
    assert "\\d+(?!\\d)" in RT._CROSS_REF_CLAUSE
