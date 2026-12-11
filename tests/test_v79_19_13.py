"""v79.19.13 (branch v79.19) -- the search's code-only fixes and rule 2's grade-2 roads. Synthetic fixtures only
(invented names and facts, archive names); no model, no database.

1. grade_cap: the evidence tiers' order at the cap (T1, T2, then the rest, each by rank); evidenced_kept /
   evidenced_dropped logged; rows without a tier by rank, as before.
2. first_read_documents: the area's codes only (79.19.11 searched the other codes after them).
3. opinion_writer.material: a record graded 2 goes to the writer by a road (grade2_road) -- its special law holds a
   line, in a code within GRADE2_NEAR articles of a line, the identified offence -- else it is withheld.
"""

import os
import sys
from pathlib import Path

import pytest

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from src.rag import corpus_laws, evidence_tiers, interactive_flow as flow, opinion_writer as O  # noqa: E402


@pytest.fixture(autouse=True)
def _cap_order_of_79_19_40_19(monkeypatch):
    """79.19.40.20: these tests read the cap's order before GRADE_CAP_BY_RANK (tier, then the reranker or the rank)."""
    monkeypatch.setenv("GRADE_CAP_BY_RANK", "false")


def _row(n, code, rank, tier=None):
    row = {"_article": (n, code), "s": {"titolo_articolo": ""}, "_fused_rank": rank}
    if tier:
        row["_tier"] = tier
    return row


def _labels(rows):
    return [f"{r['_article'][0]} {r['_article'][1]}" for r in rows]


@pytest.fixture(autouse=True)
def _gates_legacy(monkeypatch):
    """v79.19.35: this module pins the writer's grade-2 roads (the «no road» withholding) -- GATES_LEGACY restores
    them (the default, without them: tests/test_v79_19_35.py)."""
    monkeypatch.setenv("GATES_LEGACY", "true")


# --- 1. the grade cap reads the evidence tiers ----------------------------------------------------------------------

def test_a_t2_article_ranked_past_the_cap_is_graded_and_a_t3_one_gives_way():
    rows = [_row(str(1000 + i), "c.c.", rank=i, tier=evidence_tiers.T3) for i in range(1, 6)]
    rows.append(_row("633", "c.p.c.", rank=40, tier=evidence_tiers.T2))     # two channels, ranked last
    out, log = flow.grade_cap(rows, [], cap=5)
    assert "633 c.p.c." in _labels(out) and "1005 c.c." not in _labels(out)
    assert log["evidenced_kept"] == ["633 c.p.c."] and log["evidenced_dropped"] == []
    assert log["dropped"] == ["1005 c.c."] and log["kept"] == 5


def test_t1_before_t2_and_an_evidenced_article_past_the_cap_is_logged():
    rows = [_row("10", "c.c.", 1, evidence_tiers.T2), _row("20", "c.c.", 2, evidence_tiers.T2),
            _row("30", "c.c.", 3, evidence_tiers.T1)]
    out, log = flow.grade_cap(rows, [], cap=2)
    assert _labels(out) == ["10 c.c.", "30 c.c."]
    assert log["evidenced_dropped"] == ["20 c.c."]


def test_rows_without_a_tier_are_capped_by_rank_as_before():
    rows = [_row(str(100 + i), "c.c.", rank=i) for i in range(1, 8)]
    out, log = flow.grade_cap(rows, ["107 c.c."], cap=3)
    assert _labels(out) == ["101 c.c.", "102 c.c.", "107 c.c."]
    assert set(log) - {"by_rank", "reserved", "cut", "last_in"} == {"kept", "dropped", "anchors_kept"}  # no tier


# --- 2. the first read searches the area's codes ---------------------------------------------------------------------

def test_the_first_read_searches_the_area_codes_only(monkeypatch):
    docs = [{"id": "cc", "name": "Codice Civile 2026"}, {"id": "cpc", "name": "Codice di procedura civile 2026"},
            {"id": "cp", "name": "Codice Penale 2026"}, {"id": "cpa", "name": "Codice del processo amministrativo 2026"},
            {"id": "loc", "name": "Locazioni di Immobili Urbani 2026"}]
    names = [d["name"] for d in docs]
    monkeypatch.setitem(corpus_laws._NAMES, "names", names)
    monkeypatch.setitem(corpus_laws._NAMES, "set", frozenset(corpus_laws.norm(n) for n in names))
    monkeypatch.setitem(corpus_laws._NAMES, "others", frozenset())
    order = flow.first_read_documents(docs, {"frame": {"areas": ["civile"]}}, {}, "")
    assert order["codes"] == ["c.c.", "c.p.c."]                         # no c.p., no c.p.a. for a civil case
    assert [d["name"] for d in order["laws"]] == ["Locazioni di Immobili Urbani 2026"]     # the leggi speciali stay


# --- 3. rule 2: the grade-2 roads to the writer ------------------------------------------------------------------------

LOC = "Locazioni di Immobili Urbani 2026"


def _records():
    rec = lambda grade, **kw: {"grade": grade, "dropped": None, "rubrica": "", **kw}
    return {"1490 c.c.": rec(3), "1494 c.c.": rec(2), "1495 c.c.": rec(2), "1218 c.c.": rec(2),
            f"34 {LOC}": rec(3), f"28 {LOC}": rec(2), "447-bis c.p.c.": rec(2),
            "612 c.p.": rec(2, kept=["grado 2", "reato identificato"]), "2043 c.c.": rec(2, dropped="prefiltro")}


def test_a_grade_2_record_by_a_line_goes_and_one_by_no_line_is_withheld(monkeypatch):
    verified = {"analysis": {"linea_principale": {"articolo": "1492 c.c."}, "linea_subordinata": {
        "articolo": f"34 {LOC}"}}}
    state = {"records": {**_records(), "1492 c.c.": {"grade": 2, "dropped": None, "rubrica": ""}}}
    # v79.19.15 (Part A): «reato identificato» only for an offence the frame charges -- the frame charges 612 c.p.
    monkeypatch.setenv("CASE_FRAME", "true")
    state["case_frame"] = {"frame": {"addebiti": [{"label": "612 c.p."}]}}
    m = O.material(state, verified)
    assert m["lines"] == ["1492 c.c.", f"34 {LOC}"] and m["grade3"] == ["1490 c.c."]
    assert m["grade2_why"] == {"1494 c.c.": "vicino a una linea", "1495 c.c.": "vicino a una linea",
                               f"28 {LOC}": "legge di una linea", "612 c.p.": "reato identificato"}
    assert m["grade2_withheld"] == ["1218 c.c.", "447-bis c.p.c."]       # far from 1492, another code
    assert O.article_labels(state, verified) == ["1492 c.c.", f"34 {LOC}", "1490 c.c.", "1494 c.c.", "1495 c.c.",
                                                 f"28 {LOC}", "612 c.p."]


def test_without_lines_only_the_identified_offence_goes_at_grade_2(monkeypatch):
    # v79.19.15 (Part A): the offence the frame charges -- no frame, no offence charged: 612 c.p. withheld
    m = O.material({"records": _records()}, None)
    assert m["grade2"] == [] and {"612 c.p.", "1494 c.c."} <= set(m["grade2_withheld"])
    monkeypatch.setenv("CASE_FRAME", "true")
    m = O.material({"records": _records(), "case_frame": {"frame": {"addebiti": [{"label": "612 c.p."}]}}}, None)
    assert m["grade2"] == ["612 c.p."] and "1494 c.c." in m["grade2_withheld"]
    assert O.GRADE2_NEAR == 5 and O.GRADES == (3,)


def test_the_near_road_counts_articles_in_the_same_code_only():
    anchors = [O._key("582 c.p.")]
    assert O.grade2_road("583 c.p.", {}, anchors) == "vicino a una linea"
    assert O.grade2_road("588 c.p.", {}, anchors) == ""                  # six away
    assert O.grade2_road("583 c.c.", {}, anchors) == ""                  # another code


# --- the funnel's bookkeeping: every retrieved article and the gate that dropped it ------------------------------------

def test_round1_keeps_every_retrieved_article_and_the_gate_that_dropped_it():
    src = (HERE.parent / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    assert src.count("track_gates(") == 13 and "track_gate(top, gates, stage, rows)" in src     # 12 gates + the def
    assert '"retrieved": list(found.get("retrieved") or [])' in src and '"gate_of": dict(found.get("gate_of")' in src
    every = [{"article": "1 c.c."}, {"article": "2 c.c."}, {"article": "3 c.c."}]
    gate_of = {}
    flow.track_gate(every, gate_of, "area_gate", [{"_article": ("1", "c.c.")}, {"_article": ("3", "c.c.")}])
    flow.track_gate(every, gate_of, "grade_cap", [{"_article": ("1", "c.c.")}])
    assert gate_of == {"2 c.c.": "area_gate", "3 c.c.": "grade_cap"}


def test_the_writers_message_holds_the_grade_2_records_a_road_hands_over():
    # 79.19.13's first recall: material listed them, the message did not (write() read lines + grade 3 only)
    state = {"records": {"1490 c.c.": {"grade": 3, "dropped": None, "rubrica": ""},
                         "1494 c.c.": {"grade": 2, "dropped": None, "rubrica": ""},
                         "1218 c.c.": {"grade": 2, "dropped": None, "rubrica": ""}},
             "reserve": [{"_article": ["1495", "c.c."], "s": {"plain_text": "L'azione si prescrive in un anno."}}]}
    state["records"]["1495 c.c."] = {"grade": 2, "dropped": None, "rubrica": ""}
    rows = [{"_article": ("1490", "c.c."), "s": {"plain_text": "Il venditore è tenuto a garantire."}},
            {"_article": ("1494", "c.c."), "s": {"plain_text": "Il venditore è tenuto al risarcimento del danno."}},
            {"_article": ("1218", "c.c."), "s": {"plain_text": "Il debitore che non esegue esattamente."}}]
    verified = {"analysis": {"linea_principale": {"articolo": "1490 c.c."}}}
    seen = []

    def call(messages, max_tokens):
        seen.append(messages[-1].content)
        return "Si applica l'art. 1490 c.c."
    out = O.write(state, verified, rows, "Caso.", "", call=call)
    assert out["articles"] == ["1490 c.c.", "1494 c.c.", "1495 c.c."]          # 1495 from the reserve
    assert "ARTICOLO: 1494 c.c." in seen[0] and "prescrive in un anno" in seen[0]
    assert "ARTICOLO: 1218 c.c." not in seen[0] and out["material"]["grade2_withheld"] == ["1218 c.c."]


# --- the labour gate never takes the lease rito ----------------------------------------------------------------------

def test_447_bis_is_the_lease_rito_and_passes_the_labour_gate():
    from src.rag import special_laws
    rows = [{"_article": (n, "c.p.c."), "s": {}} for n in ("414", "441-bis", "447", "447-bis")]
    kept, dropped = special_laws.labour_gate(rows, False, set())
    assert dropped == ["414 c.p.c.", "441-bis c.p.c.", "447 c.p.c."]
    assert [r["_article"][0] for r in kept] == ["447-bis"]


def test_a_grade_2_record_with_no_row_is_read_from_the_graph():
    law = "Legge sul Procedimento Amministrativo 2026"
    state = {"records": {f"21-octies {law}": {"grade": 3, "dropped": None, "rubrica": ""},
                         f"10-bis {law}": {"grade": 2, "dropped": None, "rubrica": ""}}}
    rows = [{"_article": ("21-octies", law), "s": {"plain_text": "Il provvedimento adottato in violazione di legge."}}]
    verified = {"analysis": {"linea_principale": {"articolo": f"21-octies {law}"}}}
    asked = []

    def fetch(refs):
        asked.append(refs)
        return [{"_article": ("10-bis", law), "s": {"plain_text": "Nei procedimenti ad istanza di parte, prima della "
                                                                  "formale adozione di un provvedimento negativo."}}]
    seen = []
    out = O.write(state, verified, rows, "Caso.", "", call=lambda m, t: seen.append(m[-1].content) or "Testo.",
                  fetch=fetch)
    assert asked == [[("10-bis", law)]] and out["articles"] == [f"21-octies {law}", f"10-bis {law}"]
    assert "provvedimento negativo" in seen[0]
    # the fetch failing: the article is left out, as before
    out = O.write(state, verified, rows, "Caso.", "", call=lambda m, t: "Testo.",
                  fetch=lambda refs: (_ for _ in ()).throw(RuntimeError("no graph")))
    assert out["articles"] == [f"21-octies {law}"]
