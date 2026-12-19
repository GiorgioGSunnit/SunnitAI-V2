"""v79.19.35, Flav's three additions of 2 Dec -- (1) the writer's grade-2 records no road hands over: only the first
NO_ROAD_TOP_N (default 3; env NO_ROAD_TOP_N) by the round-1 reranker's place (the record's "rerank", else its
"fused_rank", else the records' order), the rest withheld; GATES_LEGACY withholds them all as before. (2) Row 144 by any
channel: an institution whose resolved articles of a code all sit in one chapter of the code's institutions index brings
the chapter's other articles (fact_resolver.chapter_rows) -- the first read's channels, the case analysis' resolutions
-- tagged _chapter_candidate, never a first-read hit nor graded first. (3) the closing «Corpus giurisprudenziale» line
from the years of the rulings cited. Synthetic fixtures only (an invented chapter «Della delega di fiducia», articles
901-905; invented rulings); no model, no graph.
"""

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

from src.rag import defensive_generation as dg  # noqa: E402
from src.rag import fact_resolver as fr  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import issue_records as IR  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402


# --- (1) the no-road rule: the reranker's first N ------------------------------------------------------------------------

def _no_road_state():
    """Five grade-2 records far from any line (no road), one grade 3; the reranker's places shuffled."""
    return {"records": {"1453 c.c.": {"grade": 3},
                        "1201 c.c.": {"grade": 2, "rerank": 40, "fused_rank": 3},
                        "1302 c.c.": {"grade": 2, "rerank": 2, "fused_rank": 30},
                        "1403 c.c.": {"grade": 2, "rerank": 17},
                        "1504 c.c.": {"grade": 2, "fused_rank": 1},
                        "1605 c.c.": {"grade": 2, "rerank": 5, "fused_rank": 2}}}


def test_only_the_reranker_s_first_two_no_road_records_reach_the_writer():
    assert O.NO_ROAD_TOP_N == 2 and O.no_road_top_n() == 2         # v79.19.35.1: 3 -> 2
    m = O.material(_no_road_state(), None)
    assert m["grade3"] == ["1453 c.c."]
    assert m["grade2"] == ["1302 c.c.", "1605 c.c."]                # the records' order among the kept
    assert m["grade2_withheld"] == ["1201 c.c.", "1403 c.c.", "1504 c.c."]
    assert m["no_road_top"] == {"n": 2, "kept": ["1302 c.c.", "1605 c.c."],
                                "withheld": ["1403 c.c.", "1201 c.c.", "1504 c.c."], "by": "rerank"}
    assert "1201 c.c." not in O.article_labels(_no_road_state(), None)


def test_no_road_top_n_from_the_environment(monkeypatch):
    monkeypatch.setenv("NO_ROAD_TOP_N", "1")
    assert O.material(_no_road_state(), None)["grade2"] == ["1302 c.c."]
    monkeypatch.setenv("NO_ROAD_TOP_N", "0")
    m = O.material(_no_road_state(), None)
    assert m["grade2"] == [] and len(m["grade2_withheld"]) == 5
    monkeypatch.setenv("NO_ROAD_TOP_N", "tutti")                         # not a number: the default
    assert len(O.material(_no_road_state(), None)["grade2"]) == 2


def test_without_a_reranker_place_the_fused_rank_then_the_records_order():
    state = {"records": {"1201 c.c.": {"grade": 2}, "1302 c.c.": {"grade": 2, "fused_rank": 9},
                         "1403 c.c.": {"grade": 2}, "1504 c.c.": {"grade": 2, "fused_rank": 4}}}
    m = O.material(state, None)
    assert m["no_road_top"]["kept"] == ["1504 c.c.", "1302 c.c."] and m["no_road_top"]["by"] == "fused_rank"
    assert m["no_road_top"]["withheld"] == ["1201 c.c.", "1403 c.c."]
    assert O.no_road_order(["1403 c.c.", "1201 c.c."], {"1201 c.c.": {}, "1403 c.c.": {}}) == ["1201 c.c.", "1403 c.c."]


def test_a_record_with_a_road_is_never_counted_among_the_n():
    state = _no_road_state()
    state["records"]["1454 c.c."] = {"grade": 2, "rerank": 90}              # within GRADE2_NEAR of the line 1453
    verified = {"analysis": {"linea_principale": {"articolo": "1453 c.c."}}}
    m = O.material(state, verified)
    assert "1454 c.c." in m["grade2"] and m["grade2_why"]["1454 c.c."] == O.GRADE2_ROADS["near"]
    assert "1454 c.c." not in m["no_road_top"]["kept"] + m["no_road_top"]["withheld"]
    assert len(m["no_road_top"]["kept"]) == 2


def test_gates_legacy_withholds_every_no_road_record(monkeypatch):
    monkeypatch.setenv("GATES_LEGACY", "true")
    m = O.material(_no_road_state(), None)
    assert m["grade2"] == [] and len(m["grade2_withheld"]) == 5 and "no_road_top" not in m


def test_the_records_keep_the_round_one_reranker_place_and_fused_rank():
    rows = [{"_article": ("901", "c.c."), "_rerank": 7, "_fused_rank": 12, "_grade": 2, "s": {}},
            {"_article": ("902", "c.c."), "_fused_rank": 3, "_grade": 2, "s": {}},
            {"_article": ("903", "c.c."), "_grade": 2, "s": {}}]
    topics = [{"title": "Delega", "articles": ["901 c.c.", "902 c.c.", "903 c.c."],
               "grades": {"901 c.c.": 2, "902 c.c.": 2, "903 c.c.": 2}}]
    records = IR.build(topics, rows, {})
    assert records["901 c.c."]["rerank"] == 7 and records["901 c.c."]["fused_rank"] == 12
    assert records["902 c.c."]["fused_rank"] == 3 and "rerank" not in records["902 c.c."]
    assert "rerank" not in records["903 c.c."] and "fused_rank" not in records["903 c.c."]


def test_round_one_stamps_the_reranker_s_place_on_its_rows():
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    at = src.index('reranked = _isolated("rerank_candidates"')
    assert at < src.index('r["_rerank"] = reranked[_key(r["_article"])]', at) < src.index("grade_cap(article_rows", at)


# --- (2) row 144, any channel: the one chapter's other articles ----------------------------------------------------------

RUBRICHE = {"901": "Fonti della delega di fiducia", "902": "Atto compiuto dal delegato", "903": "Forma della delega",
            "904": "Ratifica", "905": "Delega senza potere"}
CHAPTER = {"name": "Della delega di fiducia", "rubricated": "Della delega di fiducia", "level": "CAPO",
           "articles": list(RUBRICHE)}
OTHER = {"name": "Del mandato di fiducia", "rubricated": "Del mandato di fiducia", "level": "CAPO",
         "articles": ["921", "922"]}
SECTION = {"name": "Della forma", "level": "SEZIONE", "articles": ["902", "903"]}
INDEX = [SECTION, CHAPTER, OTHER, {"name": "Forma della delega", "level": "ARTICOLO", "articles": ["903"]}]


def _row(n, code="c.c."):
    return {"_article": (n, code), "d": {"id": "cc"}, "s": {"name": n, "titolo_articolo": RUBRICHE.get(n, "")}}


@pytest.fixture
def fetch():
    asked = []

    def read(session, items):
        asked.append(list(items))
        return {(doc, n): [{"d": {"id": doc}, "s": {"name": n, "plain_text": f"Testo {n}."}}] for doc, n in items}
    read.asked = asked
    return read


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(fr, "_log", lambda event, data: seen.append((event, data)))
    return seen


def test_the_chapter_is_the_one_holding_every_resolved_article():
    assert fr.chapter_entry("c.c.", ["901", "902", "903"], INDEX) is CHAPTER        # a Sezione inside it: the Capo
    assert fr.chapter_entry("c.c.", ["905"], INDEX) is CHAPTER
    assert fr.chapter_entry("c.c.", ["901", "921"], INDEX) is None                   # two chapters
    assert fr.chapter_entry("c.c.", ["901", "2043"], INDEX) is None                  # one in none
    assert fr.chapter_entry("c.c.", ["2043"], INDEX) is None
    assert fr.chapter_entry("c.c.", [], INDEX) is None and fr.chapter_entry("c.c.", ["901"], []) is None


def test_an_institution_resolved_by_its_rubrica_brings_the_rest_of_its_chapter(fetch, logged):
    rows, logs = fr.chapter_rows(None, [_row("901"), _row("902"), _row("903")], "delega di fiducia", "rubrica",
                                 index_of=lambda code: INDEX, fetch=fetch)
    assert [r["_article"] for r in rows] == [("904", "c.c."), ("905", "c.c.")]
    assert {r["_chapter_candidate"] for r in rows} == {"Della delega di fiducia"}
    assert {r["_chapter_of"] for r in rows} == {"delega di fiducia"}
    assert fetch.asked == [[("cc", "904"), ("cc", "905")]]                          # one read for the chapter
    assert logs == [{"institution": "delega di fiducia", "channel": "rubrica", "code": "c.c.",
                     "chapter": "Della delega di fiducia", "level": "CAPO",
                     "resolved": ["901 c.c.", "902 c.c.", "903 c.c."], "added": ["904 c.c.", "905 c.c."]}]
    assert logged == [("institution_chapter_candidates", logs[0])]


# the bound (Flav): a chapter of more than CHAPTER_MAX_ARTICLES -- only the Sezione holding every resolved article
BIG = {"name": "Della società fiduciaria", "rubricated": "Della società fiduciaria", "level": "CAPO",
       "articles": [str(n) for n in range(3001, 3046)]}                                         # 45 articles
BIG_S1 = {"name": "Dell'assemblea fiduciaria", "level": "SEZIONE", "articles": [str(n) for n in range(3001, 3011)]}
BIG_S2 = {"name": "Degli amministratori fiduciari", "level": "SEZIONE", "articles": [str(n) for n in range(3011, 3021)]}
BIG_INDEX = [BIG, BIG_S1, BIG_S2]


def test_a_chapter_of_forty_articles_at_most_is_pulled_whole():
    assert fr.CHAPTER_MAX_ARTICLES == 40
    forty = {"name": "Capo di quaranta", "level": "CAPO", "articles": [str(n) for n in range(4001, 4041)]}
    assert fr.pulled_unit("c.c.", ["4001", "4039"], [forty]) is forty
    assert fr.pulled_unit("c.c.", ["901", "903"], INDEX) is CHAPTER
    one_more = {**forty, "articles": forty["articles"] + ["4041"]}
    assert fr.pulled_unit("c.c.", ["4001", "4039"], [one_more]) is None                 # 41, and no Sezione


def test_a_larger_chapter_brings_only_the_sezione_of_the_resolved_articles(fetch, logged):
    assert fr.pulled_unit("c.c.", ["3003", "3007"], BIG_INDEX) is BIG_S1
    assert fr.pulled_unit("c.c.", ["3003", "3012"], BIG_INDEX) is None                  # two Sezioni: nothing
    assert fr.pulled_unit("c.c.", ["3030"], BIG_INDEX) is None                          # in no Sezione: nothing
    rows, logs = fr.chapter_rows(None, [_row("3003"), _row("3007")], "assemblea fiduciaria", "testo",
                                 index_of=lambda code: BIG_INDEX, fetch=fetch)
    assert [r["_article"][0] for r in rows] == [str(n) for n in range(3001, 3011) if n not in (3003, 3007)]
    assert {r["_chapter_candidate"] for r in rows} == {"Dell'assemblea fiduciaria"}
    assert logs[0]["level"] == "SEZIONE" and logs[0]["chapter"] == "Dell'assemblea fiduciaria"
    assert fr.chapter_rows(None, [_row("3003"), _row("3012")], "x", index_of=lambda code: BIG_INDEX,
                           fetch=fetch) == ([], [])


def test_the_index_channel_keeps_the_bound_too(monkeypatch, logged):
    rubriche = {str(n): f"Rubrica {n}" for n in range(3001, 3046)}
    rubriche.update({"3004": "Convocazione della società fiduciaria", "3005": "Quorum della società fiduciaria"})
    big = {**BIG, "rubriche": rubriche}
    monkeypatch.setattr(fr, "_rows_for", lambda session, doc, code, numbers: [
        {"_article": (n, code), "s": {"titolo_articolo": rubriche.get(n, "")}} for n in numbers])
    rows, log = fr.index_channel(None, [{"id": "cc", "name": "Codice Civile 2026"}], "società fiduciaria", "c.c.",
                                 index=[big, BIG_S1, BIG_S2])
    assert [r["_article"][0] for r in rows][:2] == ["3004", "3005"]
    assert {r["_article"][0] for r in rows} == {str(n) for n in range(3001, 3011)}       # the Sezione, not the 45
    assert log["chapter"]["level"] == "SEZIONE" and log["chapter"]["unit"] == "Dell'assemblea fiduciaria"
    split = {**big, "rubriche": {**rubriche, "3012": "Revoca della società fiduciaria"}}
    rows, log = fr.index_channel(None, [{"id": "cc", "name": "Codice Civile 2026"}], "società fiduciaria", "c.c.",
                                 index=[split, BIG_S1, BIG_S2])
    assert [r["_article"][0] for r in rows] == ["3004", "3005", "3012"] and "chapter" not in log
    assert log["chapter_bound"] == {"unit": "Della società fiduciaria", "articles": 45, "max": 40}


def test_articles_of_two_chapters_or_of_a_code_without_an_index_bring_nothing(fetch, logged):
    assert fr.chapter_rows(None, [_row("901"), _row("921")], "x", index_of=lambda code: INDEX, fetch=fetch) == ([], [])
    assert fr.chapter_rows(None, [_row("7", "L. 1/2000")], "x", index_of=lambda code: None, fetch=fetch) == ([], [])
    whole = [_row(n) for n in RUBRICHE]                                             # the chapter already whole
    assert fr.chapter_rows(None, whole, "x", index_of=lambda code: INDEX, fetch=fetch) == ([], [])
    assert fetch.asked == [] and logged == []


def test_the_first_read_s_rubrica_channel_brings_the_chapter_as_candidates_never_hits(fetch, logged, monkeypatch):
    monkeypatch.setattr(flow, "FIRST_READ_CHAPTER_PULL", True)      # v79.19.36 (F): off by default -- the mechanism
    def chapter(own, rows, inst, channel=""):
        return fr.chapter_rows(own, rows, inst, channel, index_of=lambda code: INDEX, fetch=fetch)
    rows, log = flow.first_read_search(
        None, "db", [{"id": "cc", "name": "Codice Civile"}], [{"name": "delega di fiducia", "rubricated": "",
                                                                "claim": ""}], ["c.c."], session=object(),
        resolve=lambda own, documents, istituto: [_row("901"), _row("903")], text_search=lambda *a: ([], {}),
        index_search=lambda *a: ([], {}), chapter=chapter)
    assert [r["_article"][0] for r in rows] == ["901", "903", "902", "904", "905"]
    assert {r["_article"][0]: r["_first_read_channel"] for r in rows} == {
        "901": "rubrica", "903": "rubrica", "902": "capo", "904": "capo", "905": "capo"}
    assert log["hits"]["delega di fiducia"] == ["901 c.c.", "903 c.c."]
    assert log["chapter"] == {"delega di fiducia": ["902 c.c.", "904 c.c.", "905 c.c."]}
    assert logged[0][1]["channel"] == "rubrica"


def test_another_institution_s_hit_replaces_a_chapter_row_of_the_same_article(fetch, logged):
    def chapter(own, rows, inst, channel=""):
        return fr.chapter_rows(own, rows, inst, channel, index_of=lambda code: INDEX, fetch=fetch)

    def resolve(own, documents, istituto):          # v79.19.35.2 (row 149): two resolved articles pull the chapter
        return [_row("901"), _row("903")] if istituto["nome"] == "delega di fiducia" else [_row("905")]
    rows, log = flow.first_read_search(
        None, "db", [{"id": "cc", "name": "Codice Civile"}], ["delega di fiducia", "delega senza potere"], ["c.c."],
        session=object(), resolve=resolve, text_search=lambda *a: ([], {}), index_search=lambda *a: ([], {}),
        chapter=chapter)
    by = {r["_article"][0]: r for r in rows}
    assert not by["905"].get("_chapter_candidate") and by["905"]["_first_read"] == "delega senza potere"
    assert log["hits"]["delega senza potere"] == ["905 c.c."]


def test_the_case_analysis_resolutions_bring_the_chapter_too(fetch, monkeypatch):
    real = fr.chapter_rows
    monkeypatch.setattr(fr, "chapter_rows", lambda own, rows, inst, channel="": real(
        own, rows, inst, channel, index_of=lambda code: INDEX, fetch=fetch))
    # v79.19.35.2 (row 149): two resolved articles of the chapter (one pulls nothing)
    monkeypatch.setattr(dg, "_resolve_institution", lambda own, documents, istituto, kw=None: [_row("902"),
                                                                                               _row("904")])
    got = dg._institution_reads([], {}, {"nome": "delega di fiducia", "codice": "c.c."}, False)(object())
    assert [r["_article"][0] for r in got["chapter"]] == ["901", "903", "905"]
    rows = dg.chapter_candidates([_row("902"), _row("904")], got["chapter"] + got["chapter"])
    assert [r["_article"][0] for r in rows] == ["901", "903", "905"]                 # each once, none already held
    assert {r["_source"] for r in rows} == {dg.CASE_ANALYSIS_SOURCE}
    assert all(r["_chapter_candidate"] == "Della delega di fiducia" for r in rows)



def test_the_selection_appends_the_chapter_rows_after_the_cap_and_the_broadening():
    src = (ROOT / "src" / "rag" / "defensive_generation.py").read_text(encoding="utf-8")
    v2 = src.index("def _select_articles_v2(")
    assert src.index('chapter_more += [r for r in read.get("chapter")', v2) < \
        src.index("broaden_article_context(", v2) < src.index('"chapter_rows": chapter}', v2)
    fusion = src.index("def _select_articles_fusion(")
    assert src.index('chapter_candidates(article_rows, v2.get("chapter_rows")', fusion) < \
        src.index('vlog("evidence_tiers"', src.index('chapter_candidates(article_rows, v2.get("chapter_rows")', fusion))


# --- (3) the corpus line from the years of the rulings printed -----------------------------------------------------------

from src.rag import rulings  # noqa: E402


def test_the_corpus_line_spans_the_years_of_the_rulings_printed():
    assert rulings.corpus_line(["Cass. pen., Sez. 2, n. 4321/2024 (12.03.2024)", "Cass. civ., Sez. 3, n. 77/2026",
                                "Cass. civ., Sez. Un., n. 9/2025"]) == \
        "Corpus giurisprudenziale disponibile: Cassazione 2024–2026."
    assert rulings.corpus_line(["Cass. civ., Sez. 3, n. 77/2025"]) == "Corpus giurisprudenziale disponibile: Cassazione 2025."
    assert rulings.corpus_line(["Corte cost., n. 12/2019", "Cass. pen., Sez. 1, n. 5/2023"]) == \
        "Corpus giurisprudenziale disponibile: Corte costituzionale 2019, Cassazione 2023."
    assert rulings.corpus_line([]) == "Corpus giurisprudenziale disponibile: nessuna pronuncia citata."


def test_the_section_closes_on_the_line_of_its_own_rulings_never_the_fixed_span():
    record = {"kept": [{"id": "R1", "article": "901 c.c.", "estremi": "Cass. civ., Sez. 2, n. 11/2023 (01.02.2023)"}],
              "orientations": [{"element": "la delega", "article": "902 c.c.", "status": "da_verificare",
                                "rulings": ["Cass. civ., Sez. 1, n. 22/2024"]}],
              "landmarks": {"903 c.c.": [{"estremi": "Cass. civ., Sez. Un., n. 33/2021", "principio": "p"}]}}
    text = rulings.section_text(record)
    assert text.split("\n")[-1] == "Corpus giurisprudenziale disponibile: Cassazione 2021–2024."
    assert "2025–2026" not in text and rulings.section_lines_ok(text) == []
    empty = rulings.section_text({"kept": [], "landmarks": {}})
    assert empty.endswith("Corpus giurisprudenziale disponibile: nessuna pronuncia citata.")
    assert rulings.section_lines_ok(empty) == []


# --- the measure's instruments (GATES_SHADOW, the recall's new fields, the writer's call once) --------------------------

from src.rag import feature_flags  # noqa: E402


def test_a_removed_gate_s_shadow_names_what_it_would_withhold_and_applies_nothing():
    rows = [{"_article": ("901", "c.c.")}, {"_article": ("902", "c.c.")}, {"_article": ("903", "c.c."), "_co_cited": 1},
            {"_article": ("904", "c.c."), "_claim": 1}]
    out = {}
    flow.shadow_gate("matter_gate", rows, rows[:1], out)
    flow.shadow_gate("matter_gate", rows, rows[:1], out)                          # once each
    assert out == {"gates_shadow": {"matter_gate": ["902 c.c."]}} and len(rows) == 4
    assert feature_flags.GATES_SHADOW_FLAG == "GATES_SHADOW" and feature_flags.gates_shadow() is False


def test_round_one_carries_the_shadows_the_reranker_s_places_and_the_chapter_pulls():
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    # v79.19.35.1: the matter and family shadows whenever those gates are removed; the distinctive one (its calls)
    # under GATES_SHADOW; the general-part gate back on (no shadow)
    assert "shadow = case_first and not legacy\n" in src
    for name in ("matter_gate", "family_gate"):
        assert f'shadow_gate("{name}"' in src
    assert 'shadow_gate("general_part_gate"' not in src
    assert "elif shadow and graded is not None and feature_flags.gates_shadow():" in src
    assert 'out.setdefault("gates_shadow", {})["distinctive_link"]' in src
    assert 'out["rerank_positions"] = {_label(k): p for k, p in reranked.items()}' in src
    assert src.count('out.setdefault("chapter_pulls", {})') == 2
    assert "chapter" in flow.found_by({"_chapter_candidate": "Della delega di fiducia"})


def test_the_recall_keeps_the_measure_s_fields_and_makes_the_writer_s_call_once(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import retrieval_recall as R
    view = R.round1_view({"rerank_positions": {"901 c.c.": 0}, "gates_shadow": {"family_gate": ["902 c.c."]},
                          "gates_removed": ["matter_gate"], "chapter_pulls": {"first_read": {"x": ["903 c.c."]}}})
    assert view["rerank_positions"] == {"901 c.c.": 0} and view["gates_shadow"] == {"family_gate": ["902 c.c."]}
    assert view["gates_removed"] == ["matter_gate"] and view["chapter_pulls"]["first_read"] == {"x": ["903 c.c."]}
    calls = []

    def real_write(state, verified, *a, **k):
        calls.append(O._default_call)
        return {"text": "Parere.", "seconds": 3.0, "call_s": 2.5, "rulings_given": ["Cass. civ., Sez. 2, n. 1/2025"],
                "rulings_cited": [], "checks": {"rulings_ungrounded": [{"ruling": "x"}], "rulings_stripped": [],
                                                "articles_removed": ["2043 c.c."]}}
    stub = O._default_call
    got = R.writer_once(real_write, "REAL", {}, None, (), {})
    assert calls == ["REAL"] and O._default_call is stub
    assert got["checks"]["rulings_ungrounded"] == 1 and got["checks_detail"]["articles_removed"] == ["2043 c.c."]
    assert got["rulings_given"] == ["Cass. civ., Sez. 2, n. 1/2025"] and got["text"] == "Parere."


def test_round_one_s_state_keeps_the_measure_s_fields(monkeypatch):
    """The .35 measure's round 1 computed the shadows, the places and the pulls, and analyse_case's state left them out
    (saved empty): the state now carries ROUND1_MEASURE_KEYS when round 1 found them."""
    import test_case_first as TCF
    monkeypatch.setenv("INTERACTIVE_CASE_FIRST", "true")
    monkeypatch.setattr(TCF.dg, "_analyse_case_for_pipeline", lambda text, lang, request="": {"frame": {"areas": ["penale"]}})
    monkeypatch.setattr(TCF.case_read, "read", lambda text, request="", lang="it": TCF.case_read.clean(TCF.READ, request))
    rows = [TCF._graded("52", "c.p.", 3, "Difesa legittima"), TCF._graded("575", "c.p.", 3, "Omicidio")]
    built = TCF.topic_groups.build(rows, TCF.UNITS)
    measure = {"rerank_positions": {"52 c.p.": 0, "575 c.p.": 1}, "gates_removed": ["matter_gate"],
               "gates_shadow": {"family_gate": ["624 c.p."]}, "gates_shadow_distinctive_s": 1.5,
               "chapter_pulls": {"first_read": {"legittima difesa": ["53 c.p."]}}}
    monkeypatch.setattr(flow, "_retrieve", lambda text, request, lang, analysis, pending=None: {
        "article_rows": rows, "regime_rows": [], "topics": built["topics"], "others": [], "topic_rows": rows,
        "rubriche": TCF.topic_groups.rubriche_of(rows), "grading": {"s": 1.0}, "reserve": [], **measure})
    monkeypatch.setattr(flow, "_case_branches_early", lambda *a: __import__("contextlib").nullcontext())
    monkeypatch.setattr(TCF.render_computed, "render", lambda *a, **k: "")
    state = flow.analyse_case("Tizio spara al ladro.", "Sei l'avvocato di Tizio. Che atto?")
    # 79.19.40.38 (part 2a): ROUND1_MEASURE_KEYS also carries procedural_search, absent here (no search ran)
    assert {k: state.get(k) for k in flow.ROUND1_MEASURE_KEYS if k != "procedural_search"} == measure
    assert state.get("procedural_search") is None
    sys.path.insert(0, str(ROOT / "scripts"))
    import retrieval_recall as R
    view = R.round1_view(state)
    assert view["gates_shadow"] == {"family_gate": ["624 c.p."]} and view["rerank_positions"]["575 c.p."] == 1
