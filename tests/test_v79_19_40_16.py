"""79.19.40.16: (1) the fit judges but does not withhold (FIT_WITHHOLD); (2) the chapter gates let strong candidates
through (CAPO_GATE_STRONG_PASS); (3) the procedural block follows the lead unless the charge is stated; (4) the act's
sentence check tolerates the case's spelling; (5) leftovers -- a letterhead line with no colon, the procedural heading's
number, a list point left with a bracket only. Synthetic fixtures only (invented facts; the articles are the codes' own
numbers)."""
import os
from pathlib import Path

import pytest

for _k, _v in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
               ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(_k, _v)

from src.rag import answer_log as AL  # noqa: E402
from src.rag import article_trace as T  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import intake  # noqa: E402
from src.rag import lawyer_method as LM  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_writer as W  # noqa: E402
from src.rag import posture as P  # noqa: E402
from src.rag import render_computed as R  # noqa: E402
from src.rag.applicability import NO, SI, STATE_VERIFIED  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(flow, "_log", lambda event, data, *a, **k: got.append((event, data)))
    return got


def test_the_two_switches_are_registered_and_documented():
    import conftest
    assert {"FIT_WITHHOLD", "CAPO_GATE_STRONG_PASS"} <= set(conftest.FLAGS)
    # 79.19.40.17 (part C): CAPO_GATE_STRONG_PASS off by default; 79.19.40.21 (item 3): on by default again
    assert not W.fit_withhold() and flow.capo_strong_pass() and flow.capo_gate_top_n() == flow.CAPO_GATE_TOP_N == 10
    docs = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `FIT_WITHHOLD` | **false** |" in docs and "| `CAPO_GATE_STRONG_PASS` | **true** |" in docs


# --- 1. the fit judges, it does not withhold --------------------------------------------------------------------------

def _rec(grade):
    return {"grade": grade, "dropped": None, "rubrica": "", "kept": [f"grado {grade}"]}


def _fit_state():
    # 2043 the line; 2045 and 2046 graded 2 near it (the road «vicino a una linea"); the fit: «no» on 2045, nothing on
    # 2046; 1490 and 1494 graded 3, «no» on 1490 (grade 3: never a «no» that counts)
    return {"records": {"2043 c.c.": _rec(3), "2045 c.c.": _rec(2), "2046 c.c.": _rec(2), "1490 c.c.": _rec(3),
                        "1494 c.c.": _rec(3)},
            "applicability": {"verdicts": {"2045 c.c.": {"fit": NO, "state": STATE_VERIFIED},
                                           "1490 c.c.": {"fit": NO, "state": STATE_VERIFIED}}, "protected": []}}


LINE = {"analysis": {"linea_principale": {"articolo": "2043 c.c."}}}


@pytest.fixture
def legacy_roads(monkeypatch):
    monkeypatch.setenv("GATES_LEGACY", "true")


def test_off_a_no_is_given_after_the_others_of_its_grade(legacy_roads):
    m = W.material(_fit_state(), LINE)
    assert m["grade2"] == ["2046 c.c.", "2045 c.c."]                # given, after the unjudged one of its grade
    assert m["fit_no_given"] == ["2045 c.c."] and "fit_rejected" not in m
    assert m["grade3"] == ["1490 c.c.", "1494 c.c."]                 # grade 3: as before (never a «no» that counts)
    assert "2045 c.c." in W.article_labels(_fit_state(), LINE)


def test_on_the_no_withholds_as_before(legacy_roads, monkeypatch):
    monkeypatch.setenv("FIT_WITHHOLD", "true")
    m = W.material(_fit_state(), LINE)
    assert m["grade2"] == ["2046 c.c."] and m["fit_rejected"] == ["2045 c.c."] and "fit_no_given" not in m


def test_a_yes_and_an_unjudged_come_before_a_no_whatever_their_place():
    assert W.fit_no_last(["a", "b", "c", "d"], ["a", "c"]) == ["b", "d", "a", "c"]
    assert W.fit_no_last(["a", "b"], []) == ["a", "b"]


def test_the_no_road_top_puts_the_no_last(monkeypatch):
    monkeypatch.setenv("NO_ROAD_TOP_N", "1")
    state = {"records": {"2043 c.c.": _rec(3), "1218 c.c.": {**_rec(2), "rerank": 1},
                         "1176 c.c.": {**_rec(2), "rerank": 2}},
             "applicability": {"verdicts": {"1218 c.c.": {"fit": NO, "state": STATE_VERIFIED}}, "protected": []}}
    m = W.material(state, LINE)
    assert m["no_road_top"]["kept"] == ["1176 c.c."] and m["no_road_top"]["withheld"] == ["1218 c.c."]
    assert m["fit_no_given"] == ["1218 c.c."]


def test_the_query_line_and_the_trace_show_the_no_given(legacy_roads):
    state = _fit_state()
    m = W.material(state, LINE)
    state["opinion_writer"] = {"material": m, "articles": ["2043 c.c.", "2046 c.c.", "2045 c.c."],
                               "texts": [{"label": x, "tier": "", "status": "", "chars": 100}
                                         for x in ("2043 c.c.", "2046 c.c.", "2045 c.c.")]}
    handed, held = AL.at_writer(state)
    assert [x for x in handed if "fit no" in x] == [x for x in handed if "2045" in x] and len(handed) == 3
    assert not any("2045" in x for x in held)
    rec = {a["article"]: a for a in T.record(state, LINE)["articles"]}
    given = [f for f in rec[T.norm("2045 c.c.")]["fate"] if f["stage"] == "given"]
    assert given and given[0]["fit_no_given"] is True and given[0]["fit"].startswith("no")
    other = [f for f in rec[T.norm("2046 c.c.")]["fate"] if f["stage"] == "given"]
    assert other and "fit_no_given" not in other[0] and "fit" not in other[0]


# --- 2. the chapter gate lets strong candidates through ---------------------------------------------------------------

@pytest.fixture
def strong_on(monkeypatch):
    """79.19.40.17 (part C): the switch is off by default -- these tests turn it on."""
    monkeypatch.setenv("CAPO_GATE_STRONG_PASS", "true")

def _row(number, code="c.c.", found=(), rank=None):
    r = {"_article": (number, code), "_found_by": list(found)}
    if rank is not None:
        r["_fused_rank"] = rank
    return r


def _gate(monkeypatch=None):
    kept = _row("1453")
    two = _row("1571", found=("bm25", "vector"), rank=40)            # two channels
    top = _row("1575", found=("vector",), rank=3)                    # within the fused top 10
    weak = _row("1580", found=("vector",), rank=55)                  # one channel, far down
    return [kept, two, top, weak], [kept]


def test_a_strong_candidate_passes_the_gate_in_its_place(events, strong_on):
    before, after = _gate()
    out: dict = {}
    log = {"rows": [{"article": "1571 c.c."}, {"article": "1575 c.c."}, {"article": "1580 c.c."}]}
    got = flow.strong_pass("capo_gate", before, after, {}, out, log, "rows")
    assert [r["_article"][0] for r in got] == ["1453", "1571", "1575"]
    assert all(r.get("_strong_pass") == "capo_gate" for r in got[1:])
    entry = out["gate_strong_pass"]["capo_gate"]
    assert entry["cut"] == ["1580 c.c."] and entry["on"] and entry["top_n"] == 10
    assert [(p["article"], p["why"]) for p in entry["passed"]] == [("1571 c.c.", "2 canali"),
                                                                   ("1575 c.c.", "rango 3 nei primi 10")]
    assert log["rows"] == [{"article": "1580 c.c."}] and log["strong_pass"] == ["1571 c.c.", "1575 c.c."]
    logged = [d for e, d in events if e == "capo_gate_strong_pass"]
    assert logged[0]["cut_n"] == 1 and logged[0]["passed_n"] == 2


def test_the_channels_count_the_retrieval_stages_once_and_never_the_pool():
    r = _row("1571", found=("vector",))
    assert flow.strong_channels(r, {"1571 c.c.": ["vector·2", "pool"]}) == ["vector"]
    assert flow.strong_channels(r, {"1571 c.c.": ["bm25"]}) == ["vector", "bm25"]


def test_the_top_n_is_configurable(events, monkeypatch, strong_on):
    monkeypatch.setenv("CAPO_GATE_TOP_N", "2")
    before, after = _gate()
    out: dict = {}
    got = flow.strong_pass("code_scope_gate", before, after, {}, out)
    assert [r["_article"][0] for r in got] == ["1453", "1571"]       # rank 3 is past 2
    assert out["gate_strong_pass"]["code_scope_gate"]["top_n"] == 2


def test_off_nothing_passes_and_the_cut_is_logged(events, monkeypatch):
    monkeypatch.setenv("CAPO_GATE_STRONG_PASS", "false")
    before, after = _gate()
    out: dict = {}
    got = flow.strong_pass("capo_gate", before, after, {}, out, {"rows": []}, "rows")
    assert [r["_article"][0] for r in got] == ["1453"]
    assert out["gate_strong_pass"]["capo_gate"] == {"on": False, "top_n": 10, "passed": [],
                                                   "cut": ["1571 c.c.", "1575 c.c.", "1580 c.c."]}


def test_the_trace_shows_what_each_gate_cut_and_let_through():
    state = {"gate_strong_pass": {"capo_gate": {"on": True, "top_n": 10, "cut": ["1580 c.c."],
                                                "passed": [{"article": "1571 c.c.", "channels": ["bm25", "vector"],
                                                            "rank": 40, "why": "2 canali"}]}}}
    rec = T.record(state)
    assert rec["gates"] == {"capo_gate": {"cut": 1, "passed": 1, "on": True, "top_n": 10}}
    fate = T.fate_of(T.norm("1571 c.c."), state, None, {}, {})
    assert {"stage": "gate_pass", "what": "capo_gate", "why": "2 canali"} in fate


# --- 3. the block follows the lead unless the charge is stated --------------------------------------------------------

PENAL = {"rito": "penale", "family": "penale", "intake_rito": "penale", "role": "imputato", "stage": "indagini"}
THEFT_ROW = {"_article": ("624", "c.p."), "_proc": {"pena": "reclusione da sei mesi a tre anni e multa da euro 154 a "
                                                            "euro 516"},
             "s": {"plain_text": "Chiunque s'impossessa della cosa mobile altrui, sottraendola a chi la detiene, al fine "
                                 "di trarne profitto per sé o per altri, è punito con la reclusione da sei mesi a tre "
                                 "anni e con la multa da euro 154 a euro 516.", "titolo_articolo": "Furto"}}


def _verified(lead):
    return {"analysis": {"linea_principale": {"articolo": lead}}}


def _state(records=None, named=()):
    return {"records": records or {}, "posture": dict(PENAL), "rites": [],
            "text": "Tizio prende la bicicletta di Caio nel cortile.",
            "intake": {"named_articles": [{"article": a} for a in named]}}


@pytest.fixture
def no_circumstances(monkeypatch):
    monkeypatch.setattr(LM, "circumstance_candidates", lambda *a, **k: [])


def test_the_user_s_named_offence_comes_before_the_lead(events, no_circumstances):
    got = flow.procedure_on_lead(_state(named=["624 c.p."]), _verified("640 c.p."), PENAL, [THEFT_ROW])
    assert got["lead"] == {"article": "624 c.p.", "rubrica": "Furto", "source": "user"}
    assert [d["source"] for e, d in events if e == "procedure_exposure"] == ["user"]


def test_the_lead_comes_before_a_charge_the_case_does_not_state(events, no_circumstances):
    records = {"640 c.p.": {"rubrica": "Truffa", "charged": 1, "side": "threat"}}       # the frame's: no NAMED_WHY
    got = flow.procedure_on_lead(_state(records), _verified("624 c.p."), PENAL, [THEFT_ROW])
    assert got["lead"]["source"] == "lead" and got["lead"]["article"] == "624 c.p."
    assert got["offences"] == [("624", "Furto"), ("640", "Truffa")]   # the confirmed charge after the lead


def test_with_no_lead_a_confirmed_hypothesis_sets_the_block(events, no_circumstances):
    records = {"624 c.p.": {"rubrica": "Furto", "charged": 1, "side": "threat"}}
    got = flow.procedure_on_lead(_state(records), _verified("2043 c.c."), PENAL, [THEFT_ROW])
    assert got["lead"] == {"article": "624 c.p.", "rubrica": "Furto", "source": "hypothesis"}


def test_an_unconfirmed_offence_and_a_circumstance_are_never_listed(events, no_circumstances):
    records = {"625 c.p.": {"rubrica": "Circostanze aggravanti", "charged": 1, "side": "threat"}}
    got = flow.procedure_on_lead(_state(records), _verified("624 c.p."), PENAL, [THEFT_ROW],
                                 [("625", "Circostanze aggravanti"), ("646", "Appropriazione indebita"),
                                  ("577", "Altre circostanze aggravanti")])
    assert got["offences"] == [("624", "Furto")]


def test_a_circumstance_is_never_a_lead(events, no_circumstances):
    records = {"625 c.p.": {"rubrica": "Circostanze aggravanti"}}
    assert flow.procedure_on_lead(_state(records), _verified("625 c.p."), PENAL, [THEFT_ROW]) is None
    assert [d.get("why") for e, d in events if e == "procedure_exposure"] == ["lead_not_offence"]


@pytest.mark.parametrize("label,rubrica,yes", [("625 c.p.", "Circostanze aggravanti", True),
                                               ("577 c.p.", "", True),       # the method's circumstance table
                                               ("61 c.p.", "", True),        # Libro I: no offence
                                               ("624 c.p.", "Furto", False), ("640 c.p.", "", False),
                                               ("1453 c.c.", "Circostanze", False)])
def test_a_circumstance(label, rubrica, yes):
    assert P.circumstance(label, rubrica) is yes


def test_the_topics_offences_leave_a_circumstance_out():
    rows = [{"_article": ("625", "c.p."), "s": {"plain_text": "La pena è della reclusione da due a sei anni.",
                                                 "titolo_articolo": "Circostanze aggravanti"}}, THEFT_ROW]
    assert flow._offences([{"anchor": "624 c.p.", "matched": ["625 c.p."]}], rows) == [("624", "Furto")]


def test_the_procedibility_list_leaves_a_charged_circumstance_out():
    records = {"624 c.p.": {"rubrica": "Furto", "charged": 1}, "625 c.p.": {"rubrica": "Circostanze aggravanti",
                                                                           "charged": 2}}
    kept, _ = P.procedure_offences(records, [("624", "Furto"), ("625", "Circostanze aggravanti")])
    assert kept == [("624", "Furto")]


@pytest.mark.parametrize("source,line", [("lead", R.HYPOTHESIS_LINE), ("user", R.HYPOTHESIS_LINE_USER),
                                         ("hypothesis", R.HYPOTHESIS_LINE_CONFIRMED), ("", R.HYPOTHESIS_LINE)])
def test_the_hypothesis_line_says_where_the_exposure_comes_from(source, line):
    title, text = R.hypothesis_block({"hypothesis_lead": {"article": "624 c.p.", "rubrica": "Furto",
                                                          "source": source}})
    assert title == R.HYPOTHESIS_TITLE and text == line.format(article="624 c.p.", rubrica=" (Furto)")
    # 79.19.40.26 (part 2): the lead's line is the lawyer's wording (the lead named as the «linea principale»)
    assert ("non su un addebito contestato" in text) if source in ("user", "hypothesis") \
        else text == "Nel caso non è indicata un’imputazione: pena, riti alternativi e tenuità sono valutati " \
                     "sull’ipotesi di reato indicata come linea principale."


# --- 4. the act's sentence: the case's spelling -----------------------------------------------------------------------

ADMIN = ("La società Delta aveva un chiosco su area comunale. Con atto del 4 maggio la P.A. ha revocato la concessione "
         "perche' l'area serve al mercato settimanale. Delta chiede come difendersi.")


@pytest.mark.parametrize("quoted", [
    "Con atto del 4 maggio la P.A. ha revocato la concessione perche' l'area serve al mercato settimanale.",   # as is
    "con atto del 4 maggio la PA ha revocato la concessione, perché l'area serve al mercato settimanale",     # accents
    "Con atto del 4 maggio la P.A. ha revocato la concesione perche l'area serve al mercato setimanale",      # typos
    "la P.A. ha revocato la concessione perché l'area serve al mercato",                                     # a clause
])
def test_a_close_quote_is_the_case_s_sentence(quoted):
    sentence, ratio = intake.sentence_match(quoted, ADMIN)
    assert sentence.startswith("Con atto del 4 maggio") and ratio >= intake.ACT_MATCH_RATIO


@pytest.mark.parametrize("quoted", ["Il Comune ha negato il permesso di costruire a Delta.", "revoca", ""])
def test_another_sentence_or_a_fragment_is_none(quoted):
    assert intake.sentence_match(quoted, ADMIN)[0] == ""


def test_the_act_is_read_on_the_case_s_sentence_and_the_match_kept():
    reading = {"asked": True, "kind": "revoca", "words": "ha revocato la concessione, perché",
               "sentence": "Con atto del 4 maggio la PA ha revocato la concessione, perché l'area serve al mercato "
                           "settimanale"}
    act, why = intake.read_act(reading, ADMIN)
    assert why == "" and act["kind"] == "revoca"
    assert act["sentence"].startswith("Con atto del 4 maggio la P.A.") and act["quoted"] == reading["sentence"]
    assert act["match"] >= intake.ACT_MATCH_RATIO
    assert act["words"] == "ha revocato la concessione perche"       # the words as the case spells them
    logged = L.no_act({"challenged_act": act}, {"fixed": True})
    assert logged["sentence"] == act["sentence"] and logged["quoted"] == act["quoted"] and logged["match"]


def test_the_folded_span():
    at = ADMIN.index("perche'")
    assert intake._folded_span("PERCHÉ l'area", ADMIN) == (at, at + len("perche' l'area"))
    assert intake._folded_span("mercato coperto", ADMIN) is None


# --- 5. leftovers -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("line,yes", [("Avvocato [Nome]", True), ("**Avv.** [Nome e Cognome]", True),
                                      ("Data [gg/mm/aaaa]", True), ("- Firma [Avvocato]", True),
                                      ("L'avvocato [Nome] ritiene fondato il ricorso.", False),
                                      ("Avvocato Rossi ha depositato la memoria.", False)])
def test_a_letterhead_line_with_no_colon(line, yes):
    assert W.letterhead(line) is yes


def test_the_letterhead_with_no_colon_goes_from_the_opinion():
    out, log = W.checks("Avvocato [Nome]\n\n## 1. Fatti\n\nIl Comune ha revocato la concessione.", [], "", None)
    assert "Avvocato [Nome]" not in out and [e["sentence"] for e in log["letterhead_removed"]] == ["Avvocato [Nome]"]


@pytest.mark.parametrize("text,n", [("## 1. Fatti\n\n## 2. Analisi\n\n### 1. Punto\n\n## 4. Conclusioni", 5),
                                    ("**1. Fatti**\n\nTesto.\n\n**2. Analisi**\n\nTesto.", 3),
                                    ("Un parere senza sezioni numerate.\n\n1. un punto\n2. un altro", 0)])
def test_the_procedural_section_takes_the_next_free_number(text, n):
    assert W.next_section_number(text) == n
    out = W.final_text(text, "BLOCCO")
    from src.rag import plan_then_write as ptw
    head = f"**{n}. {ptw.SECTION_TITLES[4]}**" if n else f"**{ptw.SECTION_TITLES[4]}**"
    assert out.endswith(f"{head}\n\nBLOCCO")


def test_an_unnumbered_section_is_still_found_to_restore():
    draft = f"Testo.\n\n**{R.SECTION_TITLE}**\n\nCAMBIATO\n"
    out, changed = R.restore(draft, {R.RENDERED_KEY: "BLOCCO"})
    assert changed and out.endswith("BLOCCO")


@pytest.mark.parametrize("point", ["-(buona fede e correttezza).", "- (buona fede e correttezza)",
                                   "2. **Buona fede**: (correttezza)."])
def test_a_point_left_with_a_bracket_only_goes_whole(point):
    log = W.empty_log()
    out = W.tidy_lists(["- Il contratto va eseguito.", point], [False, True], log)
    assert out == ["- Il contratto va eseguito."] and log["empty_point_removed"] == [point]


def test_a_point_with_a_bracket_and_words_stays():
    log = W.empty_log()
    points = ["- (a) il contratto è nullo.", "- Il contratto (art. 1418 c.c.) è nullo."]
    assert W.tidy_lists(points, [True, True], log) == points and log["empty_point_removed"] == []
