"""79.19.40.48 -- ARTICLE_PAIRS (default off): the article pairs attached at three points. Part 1: a pair's other
article brought in before the fit (source «coppia»). Part 2: at the line step -- the partner promoted, the block of
distinctions. Part 3: at the writer -- the block, a ruling source the corpus holds joining the rulings record. The
switch off: the line step's candidates and message are 79.19.40.44's on the golden inputs. Synthetic only: the pairs
below are invented (their «deciding_fact» and «only_when» are placeholder sentences, their rulings invented numbers),
the facts are invented (Alfa, Beta), no real matter, no real card, no model, no graph."""

import copy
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
sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402

import conftest  # noqa: E402
import line45_inputs as I  # noqa: E402
from src.rag import article_pairs as AP  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_writer as OW  # noqa: E402
from src.rag import rulings as R  # noqa: E402
from src.rag import verbose_logger  # noqa: E402

GOLDEN = json.loads((HERE / "fixtures" / "line_candidates_44.json").read_text(encoding="utf-8"))
OTHERS = ("LINE_FROM_APPROVED", "CHARGE_GUESS_OPEN", "LINE_FALLBACK_APPROVED", "STATED_ONLY", "REMEDY_BY_FUNCTION",
          "LINE_BY_ELEMENTS", "PASSAGE_BY_NUMBERS", "HEAVIER_ONLY_STATED")
FACT_A = "Fatto sintetico: questo articolo vale quando la cosa è presa con un mezzo, l'altro articolo quando no."
FACT_B = "Fatto sintetico speculare: l'altro articolo vale quando la cosa è presa con un mezzo, questo articolo no."
RULING = "Cass. pen., Sez. II, sent. n. 91001/2024"            # an invented number
RULING_ABSENT = "Cass. pen., Sez. V, ord. n. 91002/2025"       # an invented number, not held
TEXT_SOURCE = "art. 483 c.p., primo comma"


def _cards(folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (folder / name).write_text(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                                   encoding="utf-8")
    return folder


def _entry(article, fact=FACT_A, source=RULING, **more):
    return {"article": article, "deciding_fact": fact, "source": source, **more}


@pytest.fixture
def pairs_on(monkeypatch, tmp_path):
    """The switch on, the folder a new one under tmp_path; returns a function writing its files."""
    folder = tmp_path / "schede"
    monkeypatch.setenv("ARTICLE_PAIRS", "true")
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(folder))

    def write(files):
        return _cards(folder, files)
    return write


@pytest.fixture
def vlogged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


@pytest.fixture
def logs(monkeypatch):
    seen = []
    monkeypatch.setattr(L, "_log", lambda event, data: seen.append((event, data)))
    return seen


def _json(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


# --- the switch and the settings ------------------------------------------------------------------------------------------

def test_switch_default_off_known_to_the_suite_and_the_settings(monkeypatch):
    assert "ARTICLE_PAIRS" in conftest.FLAGS and AP.FLAG == "ARTICLE_PAIRS"
    assert AP.enabled() is False
    assert (AP.fetch_max(), AP.shown_max()) == (3, 4)
    monkeypatch.setenv("PAIRS_FETCH_MAX", "1")
    monkeypatch.setenv("PAIRS_SHOWN_MAX", "x")
    assert (AP.fetch_max(), AP.shown_max()) == (1, 4)


def test_folder_default_is_the_state_folders_schede(monkeypatch, tmp_path):
    from src import state_paths
    monkeypatch.delenv("ARTICLE_PAIRS_DIR", raising=False)
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    assert AP.folder() == os.path.join(str(tmp_path), "schede") == state_paths.path("schede")
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", "rel/schede")
    assert AP.folder() == str(ROOT / "rel" / "schede")


# --- the folder read ------------------------------------------------------------------------------------------------------

def test_the_folder_read_mirrored_part_and_broken_entries(pairs_on, vlogged):
    pairs_on({
        "a.json": [{"article": "628 c.p.", "status": "bozza", "altro": 1,
                    "confused_with": [_entry("624 c.p.", only_when="Solo se sintetico."),
                                      {"article": "610 c.p.", "source": RULING},          # no deciding_fact
                                      {"deciding_fact": FACT_A}]},                          # no article
                   {"article": "628 c.p.", "part": 2, "confused_with": [_entry("629 c.p.", source=TEXT_SOURCE)]},
                   {"status": "bozza", "confused_with": [_entry("1 c.p.")]}],               # no article
        "b.json": [{"article": "624 c.p.", "confused_with": [_entry("628 c.p.", fact=FACT_B)]}],
        "c.json": "{ not json",
        "d.json": {"article": "1 c.p."}})                                                   # not a list
    got = AP.loaded()
    assert (got["files"], got["cards"], got["entries"], got["pairs"]) == (4, 3, 3, 2)
    on_628 = AP.between("628 c.p.", "624 c.p.")
    assert [e["card"] for e in on_628] == ["628 c.p.", "624 c.p."]          # mirrored: each under its own card
    assert [e["deciding_fact"] for e in on_628] == [FACT_A, FACT_B]
    assert AP.between("624 c.p.", "628 c.p.")[0]["card"] == "624 c.p."
    assert AP.between("628 c.p.", "629 c.p.")[0]["part"] == 2             # a card with «part»: the article's
    assert AP.partners("628 c.p.") == ["624 c.p.", "629 c.p."]
    whys = sorted(x["why"] for x in got["skipped"])
    assert "voce senza «deciding_fact»" in whys and "voce senza «article»" in whys
    assert "scheda senza «article»" in whys and "il file non è una lista di schede" in whys
    assert any(w.startswith("file non letto") for w in whys)
    assert next(d for e, d in vlogged if e == AP.LOAD_EVENT)["skipped"]


def test_a_missing_folder_no_pairs_no_error(pairs_on):
    got = AP.loaded()
    assert got["entries"] == 0 and got["by_card"] == {} and got["skipped"] == [{"file": "", "why": "cartella assente"}]
    assert AP.between("628 c.p.", "624 c.p.") == [] and AP.partners("628 c.p.") == []


def test_read_once_and_again_when_changed(pairs_on, vlogged):
    folder = pairs_on({"a.json": [{"article": "628 c.p.", "confused_with": [_entry("624 c.p.")]}]})
    AP.loaded()
    AP.loaded()
    assert len([e for e, _ in vlogged if e == AP.LOAD_EVENT]) == 1          # read once
    path = folder / "a.json"
    path.write_text(json.dumps([{"article": "628 c.p.", "confused_with": [_entry("624 c.p."), _entry("629 c.p.")]}]),
                    encoding="utf-8")
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    assert AP.loaded()["entries"] == 2
    os.remove(path)
    assert AP.loaded()["entries"] == 0


# --- part 1: the other article brought in ------------------------------------------------------------------------------------

def _row(label, rubrica=None):
    num, code = label.split(" ", 1)
    return {"_article": (num, code), "s": {"name": num, "titolo_articolo": rubrica or f"Rubrica {label}",
                                           "plain_text": f"Testo sintetico dell'art. {label}."},
            "d": {"name": "Codice sintetico", "id": "doc-x"}}


def _fetcher(known, asked):
    def fetch(keys):
        asked.extend(keys)
        return [_row(flow._label(k)) for k in keys if flow._label(k) in known]
    return fetch


def _state():
    """A penal case: the first reading's hypothesis 640 c.p. (rule read_hypothesis), a record graded 3 (483 c.p.), a
    record graded 2 (479 c.p.)."""
    return {"text": "Alfa ha ricevuto denaro da Beta.", "posture": {"family": "penale", "prior_decisions": []},
            "charge": {"article": "640 c.p.", "rule": "read_hypothesis"}, "rows": [_row("640 c.p."), _row("483 c.p.")],
            "records": {"640 c.p.": {"article": "640 c.p.", "rubrica": "Truffa", "grade": 3, "dropped": None},
                        "483 c.p.": {"article": "483 c.p.", "rubrica": "Falsità", "grade": 3, "dropped": None},
                        "479 c.p.": {"article": "479 c.p.", "rubrica": "Falsità", "grade": 2, "dropped": None}}}


def test_1_a_hypothesis_pair_brought_in_as_coppia_and_a_fourth_not(pairs_on, monkeypatch):
    pairs_on({"a.json": [{"article": "640 c.p.", "confused_with": [_entry("646 c.p."), _entry("629 c.p."),
                                                                   _entry("479 c.p.")]},
                         {"article": "483 c.p.", "confused_with": [_entry("489 c.p."), _entry("490 c.p.")]}]})
    monkeypatch.setattr(flow, "_documents", lambda: [])
    state, asked = _state(), []
    added = AP.bring_in(state, state["posture"], fetch=_fetcher({"646 c.p.", "629 c.p.", "489 c.p."}, asked),
                        documents=lambda: [])
    assert added == ["646 c.p.", "629 c.p.", "489 c.p."]              # 479 c.p. is a record: not fetched
    rec = state["records"]["646 c.p."]
    assert rec["source"] == AP.SOURCE == "coppia" and rec["grade"] == 2 and rec["pair_of"] == "640 c.p."
    assert rec["kept"] == [AP.RECORD_KEPT.format(article="640 c.p.")]
    assert {flow._label(flow._key(r["_article"])) for r in state["rows"]} >= {"646 c.p.", "629 c.p.", "489 c.p."}
    run = state[AP.STATE_KEY]
    assert [(x["for"], x["article"], x["ok"]) for x in run["fetched"]] == [
        ("640 c.p.", "646 c.p.", True), ("640 c.p.", "629 c.p.", True), ("483 c.p.", "489 c.p.", True)]
    assert {"step": "fetch", "for": "483 c.p.", "article": "490 c.p.", "why": AP.WHY_MAX} in run["skipped"]
    assert "490 c.p." not in state["records"] and len(asked) == 3


def test_1_an_article_the_corpus_does_not_hold_is_skipped_and_logged(pairs_on, monkeypatch):
    pairs_on({"a.json": [{"article": "640 c.p.", "confused_with": [_entry("646 c.p.")]}]})
    state = _state()
    added = AP.bring_in(state, state["posture"], fetch=_fetcher(set(), []), documents=lambda: [])
    assert added == [] and "646 c.p." not in state["records"]
    assert state[AP.STATE_KEY]["fetched"] == [{"for": "640 c.p.", "article": "646 c.p.", "ok": False,
                                              "why": AP.WHY_NOT_IN_CORPUS}]


def test_1_a_dropped_record_is_revived_as_a_pair(pairs_on):
    pairs_on({"a.json": [{"article": "640 c.p.", "confused_with": [_entry("646 c.p.")]}]})
    state = _state()
    state["records"]["646 c.p."] = {"article": "646 c.p.", "grade": 1, "dropped": "grado 1"}
    state["rows"].append(_row("646 c.p."))
    asked = []
    AP.bring_in(state, state["posture"], fetch=_fetcher(set(), asked), documents=lambda: [])
    rec = state["records"]["646 c.p."]
    assert rec["dropped"] is None and rec["revived_from"] == "grado 1" and rec["source"] == "coppia"
    assert rec["grade"] == 2 and asked == []                    # its row already read: no graph read


def test_1_the_fit_judges_the_pairs_after_the_records_graded_3():
    records = {"a": {"grade": 3}, "b": {"grade": 2}, "c": {"grade": 3}, "p": {"grade": 2, "source": "coppia"},
               "d": {"grade": 2}}
    assert AP.fit_order(["a", "b", "c", "p", "d"], records) == ["a", "b", "c", "p", "d"]
    assert AP.fit_order(["p", "a", "b", "c", "d"], records) == ["a", "b", "c", "p", "d"]
    assert AP.fit_order(["b", "p", "d"], records) == ["p", "b", "d"]
    assert AP.fit_order(["a", "b"], records) == ["a", "b"]


def test_1_applicability_fit_reads_the_order_with_the_switch_on(monkeypatch):
    from src.rag import applicability, fit_feed
    seen = []
    monkeypatch.setattr(flow, "opinion_flag", lambda: True)
    monkeypatch.setattr(fit_feed, "bound_on", lambda: False)
    monkeypatch.setattr(applicability, "judge", lambda norms, *a, **k: seen.append([n["article"] for n in norms])
                        or {"judgments": []})
    monkeypatch.setattr(flow, "fit_second_judge", lambda *a, **k: set())
    monkeypatch.setattr(flow, "fit_protected", lambda *a, **k: [])
    from src.rag import opinion_writer
    monkeypatch.setattr(opinion_writer, "procedure_article", lambda *a, **k: False)
    state = {"records": {"646 c.p.": {"grade": 2, "source": "coppia"}, "640 c.p.": {"grade": 3},
                         "479 c.p.": {"grade": 2}}, "sentences": [{"id": "S1", "text": "Alfa.", "source": "caso"}]}
    flow.applicability_fit(state, {}, [_row("640 c.p."), _row("646 c.p."), _row("479 c.p.")], set())
    assert seen[-1] == ["646 c.p.", "640 c.p.", "479 c.p."]          # the switch off: the records' order
    monkeypatch.setenv("ARTICLE_PAIRS", "true")
    flow.applicability_fit(state, {}, [_row("640 c.p."), _row("646 c.p."), _row("479 c.p.")], set())
    assert seen[-1] == ["640 c.p.", "646 c.p.", "479 c.p."]


def test_1_the_flow_brings_them_in_before_the_fit():
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    at = src.index("article_pairs.bring_in(state, posture)")
    assert src.index('_isolated("charge_unread"') < at < src.index("def judged(wanted, have)")


# --- part 2: the line step --------------------------------------------------------------------------------------------------

def _capture():
    seen = []

    def call(messages, kwargs):
        seen.append(messages[-1].content)
        return json.dumps([])
    return call, seen


def test_2_both_among_the_items_the_block_after_the_candidates(pairs_on, logs):
    pairs_on({"a.json": [{"article": "483 c.p.", "confused_with": [
        _entry("640 c.p.", only_when="Solo se il fatto sintetico è accertato.", source=TEXT_SOURCE)]}]})
    call, seen = _capture()
    res = L.analyse(I.penal_stated(), call=call)
    text = seen[0]
    assert AP.LINE_TITLE in text and AP.LINE_RULE in text
    head = AP.ITEM_HEAD.format(a="483 c.p.", b="640 c.p.", fact=FACT_A)     # the card's order, not the list's
    assert head in text
    assert "  Vale solo se: Solo se il fatto sintetico è accertato." in text and f"  (fonte: {TEXT_SOURCE})" in text
    assert text.index("[C") < text.index(AP.LINE_TITLE)
    assert res["line_step"]["pairs"]["shown_line"] == [["483 c.p.", "640 c.p."]]


def test_2_no_pair_among_the_items_the_message_is_todays(pairs_on, logs, monkeypatch):
    pairs_on({"a.json": [{"article": "1 c.p.", "confused_with": [_entry("2 c.p.")]}]})
    call, on = _capture()
    L.analyse(I.penal_stated(), call=call)
    monkeypatch.setenv("ARTICLE_PAIRS", "false")
    call, off = _capture()
    L.analyse(I.penal_stated(), call=call)
    assert on[0] == off[0] and AP.LINE_TITLE not in on[0]


def test_2_at_most_pairs_shown_max_in_the_lists_order(pairs_on, logs, monkeypatch):
    monkeypatch.setenv("PAIRS_SHOWN_MAX", "1")
    pairs_on({"a.json": [{"article": "640 c.p.", "confused_with": [_entry("483 c.p."), _entry("62-bis c.p.")]}]})
    cands, others = L.line_candidates(I.penal_stated())
    block, shown = AP.line_block(cands, others)
    assert shown == [["640 c.p.", "483 c.p."]] and block.count("- art. ") == 1


def test_2_a_candidates_partner_among_the_records_is_promoted_next_to_it(pairs_on, logs):
    pairs_on({"a.json": [{"article": "640 c.p.", "confused_with": [_entry("479 c.p.")]}]})
    inp = I.penal_stated()
    cands, others = L.line_candidates(inp)
    assert "479 c.p." in [o["article"] for o in others]
    out, rest, trace = AP.promote(inp, cands, others)
    arts = [c["article"] for c in out]
    assert arts[arts.index("640 c.p.") + 1] == "479 c.p."
    assert [c["id"] for c in out] == [f"C{i + 1}" for i in range(len(out))]
    assert "479 c.p." not in [o["article"] for o in rest] and [o["id"] for o in rest] == \
        [f"R{i + 1}" for i in range(len(rest))]
    new = next(c for c in out if c["article"] == "479 c.p.")
    assert new["road"] == AP.PROMOTED_ROAD.format(article="640 c.p.") and new["text"]
    assert trace["promoted"][0]["article"] == "479 c.p." and trace["promoted"][0]["next_to"] == "640 c.p."


def test_2_a_full_cap_the_last_free_candidate_makes_room(pairs_on, logs):
    pairs_on({"a.json": [{"article": "640 c.p.", "confused_with": [_entry("479 c.p.")]}]})
    inp = I.penal_stated()
    cands, others = L.line_candidates(inp)
    cap = int(L.config().get("max_candidates") or 6)
    extra = [dict(cands[-1], id=f"X{i}", article=f"{900 + i} c.p.", road="grado 3") for i in range(cap - len(cands))]
    full = cands + extra
    out, rest, trace = AP.promote(inp, full, others)
    assert len(out) == cap and "479 c.p." in [c["article"] for c in out]
    gone = trace["promoted"][0]["displaced"]
    assert gone == full[-1]["article"] and rest[0]["article"] == gone and rest[0]["id"] == "R1"


def test_2_a_partner_with_a_verified_no_is_not_promoted(pairs_on, logs):
    pairs_on({"a.json": [{"article": "640 c.p.", "confused_with": [_entry("479 c.p.")]}]})
    inp = I.penal_stated()
    cands, others = L.line_candidates(inp)
    next(n for n in inp["norms"] if n["article"] == "479 c.p.")["fit_no_verified"] = True
    out, rest, trace = AP.promote(inp, cands, others)
    assert "479 c.p." not in [c["article"] for c in out] and out == cands
    assert trace["not_promoted"] == [{"article": "479 c.p.", "next_to": "640 c.p.", "why": AP.WHY_FIT_NO}]


def test_2_through_analyse_the_promoted_partner_is_a_candidate_in_the_message(pairs_on, logs):
    pairs_on({"a.json": [{"article": "640 c.p.", "confused_with": [_entry("479 c.p.")]}]})
    call, seen = _capture()
    res = L.analyse(I.penal_stated(), call=call)
    assert "479 c.p." in [c["article"] for c in res["line_step"]["candidates"]]
    assert res["line_step"]["pairs"]["promoted"][0]["article"] == "479 c.p."
    assert AP.ITEM_HEAD.format(a="640 c.p.", b="479 c.p.", fact=FACT_A) in seen[0]


# --- part 3: the writer -----------------------------------------------------------------------------------------------------

def test_3_parse_ruling_to_the_registrys_form():
    p = AP.parse_ruling(RULING)
    assert p["estremi"] == "Cass. pen., Sez. 2, n. 91001/2024" and p["act"] == "S" and p["section"] == "20"
    assert AP.parse_ruling("Cass. civ., Sez. Un., ord. n. 123/2025")["estremi"] == "Cass. civ., Sez. Un., n. 123/2025"
    assert AP.parse_ruling("Cass. pen., Sez. VI-1, sent. n. 7/2023")["estremi"] == "Cass. pen., Sez. 6-1, n. 7/2023"
    assert AP.parse_ruling(TEXT_SOURCE) is None and AP.parse_ruling("art. 586 c.p.") is None
    assert AP.file_pattern(p) == "(?i).*snpen[@_ ]s2\\w[@_ ]a2024[@_ ]n0*91001[@_ ]ts.*"


def _writer_state():
    return {"rulings_record": {"kept": [], "checked": True}, "rulings_check": {"kept": []},
            "sentences": [{"id": "S1", "text": "Alfa ha ricevuto denaro.", "source": "caso"}]}


def test_3_the_block_a_held_ruling_joins_the_registry_one_not_held_without_estremi(pairs_on):
    pairs_on({"a.json": [{"article": "640 c.p.", "confused_with": [_entry("646 c.p."),
                                                                   _entry("483 c.p.", source=RULING_ABSENT),
                                                                   _entry("479 c.p.", source=TEXT_SOURCE)]}]})
    state = _writer_state()
    lookup = lambda parsed: {RULING: {"id": "doc-r1", "estremi": "Cass. pen., Sez. 2, n. 91001/2024"}}  # noqa: E731
    block = AP.for_writer(state, ["640 c.p.", "646 c.p.", "483 c.p.", "479 c.p."], lookup=lookup)
    assert block.startswith(AP.WRITER_TITLE) and block.endswith(AP.WRITER_RULE)
    assert "(fonte: Cass. pen., Sez. 2, n. 91001/2024)" in block                        # the registry's form
    assert "91002" not in block and AP.NOT_IN_ARCHIVE.strip() in block                  # not held: no estremi
    assert f"(fonte: {TEXT_SOURCE})" in block                                           # a text: as given
    kept = state["rulings_record"]["kept"]
    assert kept == [{"id": "doc-r1", "estremi": "Cass. pen., Sez. 2, n. 91001/2024", "article": "640 c.p.",
                     "passage": FACT_A, "frase": "", "element": "", "element_id": "", "verso": "neutro",
                     "pair": ["640 c.p.", "646 c.p."], "pair_criterion": True}]
    run = state[AP.STATE_KEY]
    assert run["registry_added"] == [{"estremi": "Cass. pen., Sez. 2, n. 91001/2024", "article": "640 c.p.",
                                      "pair": ["640 c.p.", "646 c.p."]}]
    assert [x["source"] for x in run["source_not_found"]] == [RULING_ABSENT]
    assert run["shown_writer"] == [["640 c.p.", "646 c.p."], ["640 c.p.", "483 c.p."], ["640 c.p.", "479 c.p."]]


def test_3_the_joined_ruling_reaches_the_writers_passages_and_section(pairs_on, monkeypatch):
    pairs_on({"a.json": [{"article": "640 c.p.", "confused_with": [_entry("646 c.p.")]}]})
    monkeypatch.setenv("RULINGS_REASONING", "true")
    state = _writer_state()
    AP.for_writer(state, ["640 c.p.", "646 c.p."],
                  lookup=lambda parsed: {RULING: {"id": "doc-r1", "estremi": "Cass. pen., Sez. 2, n. 91001/2024"}})
    passages = R.writer_passages(state["rulings_record"])
    assert passages["640 c.p."][0]["estremi"] == "Cass. pen., Sez. 2, n. 91001/2024"
    assert passages["640 c.p."][0]["text"] == FACT_A
    line = R.ruling_line(state["rulings_record"]["kept"][0])
    assert line == f"- Cass. pen., Sez. 2, n. 91001/2024, {R.PAIR_POINT_LABEL}: {FACT_A}"
    assert R.PASSAGE_LABEL not in line and "«" not in line


def test_3_no_checked_record_no_lookup_and_no_estremi(pairs_on):
    pairs_on({"a.json": [{"article": "640 c.p.", "confused_with": [_entry("646 c.p.")]}]})
    state = {"rulings_record": None}
    asked = []
    block = AP.for_writer(state, ["640 c.p.", "646 c.p."], lookup=lambda p: asked.append(p) or {})
    assert asked == [] and "91001" not in block and AP.NOT_IN_ARCHIVE.strip() in block
    assert state[AP.STATE_KEY]["source_not_found"][0]["why"] == AP.WHY_NO_RECORD


def test_3_no_pair_in_the_material_no_block(pairs_on):
    pairs_on({"a.json": [{"article": "640 c.p.", "confused_with": [_entry("646 c.p.")]}]})
    assert AP.for_writer(_writer_state(), ["640 c.p.", "483 c.p."]) == ""


def test_3_the_writer_builds_the_block_before_annotate_and_sends_it():
    src = (ROOT / "src" / "rag" / "opinion_writer.py").read_text(encoding="utf-8")
    body = src[src.index("def write(state"):]
    at = body.index("article_pairs.for_writer(state")
    assert body.index("texts = article_texts(") < at < body.index("texts = annotate(texts")
    assert 'out += f"\\n\\n{pairs_block}" if pairs_block else ""' in body


# --- the log ------------------------------------------------------------------------------------------------------------

def test_the_log_once_per_answer_uncut(pairs_on, vlogged):
    state = {AP.STATE_KEY: {"loaded": {"cards": 1}, "fetched": [{"for": "a", "article": "b", "ok": True}],
                            "skipped": [{"why": "x"}], "shown_writer": [["a", "b"]], "registry_added": [],
                            "source_not_found": []},
             "analysis_step": {"line_step": {"pairs": {"promoted": [{"article": "b"}], "shown_line": [["a", "b"]],
                                                       "not_promoted": [{"article": "c", "why": "y"}]}}}}
    AP.log_once(state)
    AP.log_once(state)
    lines = [d for e, d in vlogged if e == AP.EVENT]
    assert len(lines) == 1
    assert set(lines[0]) == {"loaded", "fetched", "promoted", "shown_line", "shown_writer", "registry_added",
                             "source_not_found", "skipped"}
    assert lines[0]["skipped"] == [{"why": "x"}, {"article": "c", "why": "y", "step": "linea"}]
    AP.begin(state)
    assert AP.STATE_KEY not in state and "_article_pairs_logged" not in state


def test_the_switch_off_no_log(vlogged):
    AP.log_once({})
    assert vlogged == []


# --- the switch off: the golden inputs ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_switch_off_candidates_and_message_as_on_44(name, logs, monkeypatch, tmp_path):
    for s in OTHERS:
        monkeypatch.setenv(s, "false")
    _cards(tmp_path / "schede", {"a.json": [{"article": "640 c.p.", "confused_with": [_entry("483 c.p.")]}]})
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "schede"))
    monkeypatch.setenv("ARTICLE_PAIRS", "false")
    assert _json(I.snapshot(L, I.GOLDEN[name](), logs)) == GOLDEN[name]
    call, seen = _capture()
    res = L.analyse(I.GOLDEN[name](), call=call)
    assert "pairs" not in res["line_step"]
    if seen:
        assert AP.LINE_TITLE not in seen[0]


# --- smoke_corpus.py ----------------------------------------------------------------------------------------------------

def test_smoke_switches_and_compare_without_the_pairs_records(monkeypatch):
    import smoke_corpus as SC
    monkeypatch.setenv("ARTICLE_PAIRS", "true")
    assert SC.switches()["ARTICLE_PAIRS"] is True
    seen = []

    def step(state):
        seen.append((AP.enabled(), sorted(state["records"]), state["records"]["479 c.p."].get("dropped")))
        return {"analysis": {"linea_principale": {"articolo": "640 c.p."}}}
    monkeypatch.setattr(flow, "analysis_step_run", step)
    before = {"records": {"640 c.p.": {"grade": 3}, "646 c.p.": {"grade": 2, "source": "coppia"},
                          "479 c.p.": {"grade": 2, "source": "coppia", "revived_from": "grado 1", "dropped": None}}}
    assert SC.lead_all_off(before) == "640 c.p."
    assert seen == [(False, ["479 c.p.", "640 c.p."], "grado 1")]
    assert AP.enabled() and "646 c.p." in before["records"]          # restored; the run's own state untouched


def test_smoke_line_prints_the_article_pairs_line(monkeypatch, tmp_path, capsys):
    import smoke_corpus as SC
    case = tmp_path / "caso.txt"
    case.write_text("Alfa ha ricevuto denaro da Beta.", encoding="utf-8")
    monkeypatch.setenv("ARTICLE_PAIRS", "true")

    def fake_step(state):
        state["analysis_step"] = {"status": "ok", "line_step": {"roles": [], "pairs": {"shown_line": [["a", "b"]]}}}
        return {"analysis": {"linea_principale": {"articolo": "640 c.p."}}}
    monkeypatch.setattr(flow, "analysis_step_run", fake_step)

    def fake_flow(text):
        flow.analysis_step_run({"posture": {"rito": "penale"}, "records": {},
                                AP.STATE_KEY: {"fetched": [{"for": "a", "article": "b", "ok": True}]}})
    args = SC.argparse.Namespace(case=str(case), compare=False)
    assert SC.cmd_line(args, run_flow=fake_flow) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    got = next(x["article_pairs"] for x in lines if "article_pairs" in x)
    assert got["shown_line"] == [["a", "b"]] and got["fetched"][0]["article"] == "b"
    assert lines[0]["switches"]["ARTICLE_PAIRS"] is True


def test_smoke_pairs_counts_skipped_and_sources(pairs_on, capsys):
    import smoke_corpus as SC
    pairs_on({"a.json": [{"article": "640 c.p.", "confused_with": [_entry("646 c.p."),
                                                                   _entry("483 c.p.", source=RULING_ABSENT),
                                                                   _entry("479 c.p.", source=TEXT_SOURCE),
                                                                   {"article": "1 c.p."}]}]})
    lookup = lambda parsed: {RULING: {"id": "doc-r1", "estremi": "Cass. pen., Sez. 2, n. 91001/2024"}}  # noqa: E731
    assert SC.cmd_pairs(SC.argparse.Namespace(), lookup=lookup) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert (lines[0]["cards"], lines[0]["pairs"], lines[0]["entries"]) == (1, 3, 3)
    assert lines[1]["skipped"]["why"] == "voce senza «deciding_fact»"
    by = {x["source"]: x for x in lines if "source" in x}
    assert by[RULING]["in_corpus"] is True and by[RULING]["registry"] == "Cass. pen., Sez. 2, n. 91001/2024"
    assert by[RULING_ABSENT]["in_corpus"] is False and by[RULING_ABSENT]["estremi"] == \
        "Cass. pen., Sez. 5, n. 91002/2025"
    assert by[TEXT_SOURCE]["kind"] == "testo"
    assert lines[-1] == {"summary": "pairs", "sources": 3, "rulings": 2, "in_corpus": 1}


def test_docs_name_the_switch_and_its_values():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `ARTICLE_PAIRS` | false |" in flags
    assert all(f"`{x}`" in flags for x in ("ARTICLE_PAIRS_DIR", "PAIRS_FETCH_MAX", "PAIRS_SHOWN_MAX"))
    assert "ARTICLE_PAIRS" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    smoke = (ROOT / "docs" / "SMOKE_CORPUS.md").read_text(encoding="utf-8")
    assert "smoke_corpus.py pairs --env" in smoke and "article_pairs" in smoke
    copy_doc = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for line in (AP.LINE_RULE, AP.WRITER_RULE, AP.NOT_IN_ARCHIVE.strip(), AP.LINE_TITLE, R.PAIR_POINT_LABEL):
        assert line[:40] in copy_doc


def test_the_log_lines_are_uncut():
    assert verbose_logger.FULL_EVENT_KEYS[AP.EVENT] is None and verbose_logger.FULL_EVENT_KEYS[AP.LOAD_EVENT] is None
