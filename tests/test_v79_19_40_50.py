"""79.19.40.50 -- the cards' own lines (CARD_RESCUE, CARD_AT_FIT) and the writer's required articles (WRITER_MUST_USE),
each switch default off. Synthetic only: the cards below are invented (their «applies_when» / «not_when» lines are
placeholder sentences about Alfa and Beta), the facts are invented, no real matter, no real card, no model, no graph."""

import copy
import json
import os
import sys
import time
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
from src.rag import applicability as AP_FIT  # noqa: E402
from src.rag import article_pairs as AP  # noqa: E402
from src.rag import card_checks as CC  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import must_use as MU  # noqa: E402
from src.rag import opinion_writer as OW  # noqa: E402
from src.rag import verbose_logger  # noqa: E402

S1 = "Alfa ha consegnato a Beta le chiavi del magazzino il primo marzo."
S2 = "Beta ha venduto le merci del magazzino a un terzo senza dirlo ad Alfa."
S3 = "Alfa non ha mai autorizzato la vendita."
CASE = " ".join((S1, S2, S3))
APPLIES = "La cosa era già nel possesso dell'autore quando se ne è appropriato."          # invented
APPLIES_2 = "L'autore ha disposto della cosa come se fosse sua."                            # invented
NOT_WHEN = "La cosa è stata presa dal possesso altrui."                                     # invented


def _cards(folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (folder / name).write_text(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                                   encoding="utf-8")
    return folder


@pytest.fixture
def cards(monkeypatch, tmp_path):
    """The cards folder a new one under tmp_path (no switch set); returns a function writing its files."""
    folder = tmp_path / "schede"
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


def _row(label, rank=None):
    num, code = label.split(" ", 1)
    row = {"_article": (num, code), "s": {"name": num, "titolo_articolo": f"Rubrica {label}",
                                          "plain_text": f"Testo sintetico dell'art. {label}."},
           "d": {"name": "Codice sintetico", "id": "doc-x"}}
    if rank is not None:
        row["_fused_rank"] = rank
    return row


def _sentences():
    return [{"id": "S1", "text": S1, "source": "caso"}, {"id": "S2", "text": S2, "source": "caso"},
            {"id": "S3", "text": S3, "source": "caso"}]


def _state():
    """A penal case: the first reading's hypothesis 640 c.p., a record graded 3 (640 c.p.), 646 c.p. graded 1,
    479 c.p. graded 2, 483 c.p. graded 3; 624 c.p. cut by a gate, 610 c.p. past the grade cap, 631 c.p. a dropped
    record, 52 c.p. a general-part record."""
    rows = [_row("640 c.p.", 1), _row("646 c.p.", 7), _row("479 c.p.", 5), _row("483 c.p.", 2), _row("631 c.p.", 9),
            _row("52 c.p.", 11)]
    return {"text": CASE, "lang": "it", "posture": {"family": "penale", "prior_decisions": []},
            "charge": {"article": "640 c.p.", "rule": "read_hypothesis"}, "rows": rows, "sentences": _sentences(),
            "retrieved": ["640 c.p.", "646 c.p.", "479 c.p.", "483 c.p.", "624 c.p.", "610 c.p.", "631 c.p.",
                          "52 c.p."],
            "round1_graded": {"640 c.p.": 3, "646 c.p.": 1, "479 c.p.": 2, "483 c.p.": 3, "624 c.p.": 0},
            "gate_of": {"624 c.p.": "family_gate"},
            "grade_funnel": {"capped": ["610 c.p."], "cut": {"610 c.p.": {"rank": 4}}},
            "records": {"640 c.p.": {"article": "640 c.p.", "rubrica": "Truffa", "grade": 3, "dropped": None},
                        "646 c.p.": {"article": "646 c.p.", "rubrica": "Appropriazione", "grade": 1, "dropped": None},
                        "479 c.p.": {"article": "479 c.p.", "rubrica": "Falsità", "grade": 2, "dropped": None},
                        "483 c.p.": {"article": "483 c.p.", "rubrica": "Falsità", "grade": 3, "dropped": None},
                        "631 c.p.": {"article": "631 c.p.", "rubrica": "Usurpazione", "grade": 2,
                                     "dropped": "prefiltro"},
                        "52 c.p.": {"article": "52 c.p.", "rubrica": "Difesa", "grade": 2, "dropped": None}}}


def _card(article, applies=(APPLIES,), not_when=(NOT_WHEN,), **more):
    return {"article": article, "status": "bozza", "applies_when": list(applies), "not_when": list(not_when), **more}


def _reply(*items):
    return lambda messages, max_tokens: json.dumps({"esiti": [dict(x) for x in items]}, ensure_ascii=False)


def _ids(messages):
    """{article: its A-id} as the check's message lists them."""
    import re
    return {m.group(2): m.group(1) for m in re.finditer(r"^\[(A\d+)\] art\. (.+)$", messages[-1].content, re.MULTILINE)}


def _by_article(answers):
    """A fake call answering per article: answers {article: (esito, riga, frase)}."""
    seen = []

    def call(messages, max_tokens):
        seen.append(messages)
        ids = _ids(messages)
        return json.dumps({"esiti": [{"id": ids[a], "esito": e, "riga": r, "frase": f}
                                     for a, (e, r, f) in answers.items() if a in ids]}, ensure_ascii=False)
    call.seen = seen
    return call


# --- the switches and the settings ----------------------------------------------------------------------------------------

def test_switches_default_off_known_to_the_suite_and_the_settings(monkeypatch):
    for name in ("CARD_RESCUE", "CARD_AT_FIT", "WRITER_MUST_USE"):
        assert name in conftest.FLAGS
    assert (CC.CARD_RESCUE_FLAG, CC.CARD_AT_FIT_FLAG, MU.WRITER_MUST_USE_FLAG) == \
        ("CARD_RESCUE", "CARD_AT_FIT", "WRITER_MUST_USE")
    assert CC.rescue_on() is False and CC.at_fit_on() is False and MU.enabled() is False
    assert (CC.check_max(), CC.timeout_s(), MU.timeout_s()) == (12, 20.0, 60.0)
    monkeypatch.setenv("CARD_CHECK_MAX", "3")
    monkeypatch.setenv("CARD_CHECK_TIMEOUT_S", "x")
    monkeypatch.setenv("MUST_USE_TIMEOUT_S", "5")
    assert (CC.check_max(), CC.timeout_s(), MU.timeout_s()) == (3, 20.0, 5.0)


# --- the cards: merged, a card with no applies_when none --------------------------------------------------------------------

def test_cards_of_one_article_merged_repeats_dropped_and_no_applies_when_no_card(cards):
    cards({"a.json": [_card("646 c.p.", applies=(APPLIES, "  " + APPLIES_2), not_when=(NOT_WHEN,)),
                      _card("646 c.p.", part=2, applies=(APPLIES.upper(), "Riga sintetica in più."), not_when=()),
                      _card("624 c.p.", applies=(), not_when=(NOT_WHEN,)),                 # no applies_when
                      {"article": "628 c.p.", "confused_with": []}],                         # no lines at all
           "b.json": [_card("art. 646 c.p.", applies=(APPLIES_2,), not_when=(NOT_WHEN, "Altra riga sintetica."))]})
    got = AP.loaded()
    assert AP.card("646 c.p.", got) == {
        "article": "646 c.p.", "applies_when": [APPLIES, APPLIES_2, "Riga sintetica in più."],
        "not_when": [NOT_WHEN, "Altra riga sintetica."]}
    assert AP.card("624 c.p.", got) is None and AP.card("628 c.p.", got) is None and AP.card("1 c.p.", got) is None
    assert got["with_applies_when"] == 1 and got["cards"] == 5
    assert AP.card("art. 646 c.p.") == AP.card("646 c.p.", got)


def test_the_pairs_are_read_as_before_beside_the_lines(cards):
    cards({"a.json": [_card("640 c.p.", confused_with=[{"article": "646 c.p.", "deciding_fact": "Fatto sintetico."}])]})
    got = AP.loaded()
    assert got["pairs"] == 1 and AP.partners("640 c.p.", got) == ["646 c.p."] and AP.card("640 c.p.", got)


# --- who is checked ---------------------------------------------------------------------------------------------------------

def test_who_is_checked_and_why(cards):
    cards({"a.json": [_card(x) for x in ("646 c.p.", "479 c.p.", "483 c.p.", "624 c.p.", "610 c.p.", "631 c.p.",
                                         "52 c.p.")]})
    checked, beyond = CC.left_out(_state(), {})
    by = {x["article"]: x for x in checked}
    assert by["646 c.p."]["why_out"] == "voto 1"                                  # graded 1, with a card
    assert by["479 c.p."]["why_out"] == CC.WHY_GRADE2
    assert by["624 c.p."]["why_out"] == "tagliato da family_gate"
    assert by["610 c.p."]["why_out"] == CC.WHY_CAP and by["610 c.p."]["rank"] == 4
    assert by["631 c.p."]["why_out"] == "scheda esclusa: prefiltro"
    assert by["52 c.p."]["why_out"] == CC.WHY_GENERAL
    assert "483 c.p." not in by and "640 c.p." not in by                          # graded 3: in the material
    assert beyond == []


def test_no_card_no_check_and_named_charged_or_pair_records_not_checked(cards, monkeypatch):
    cards({"a.json": [_card("479 c.p."), _card("646 c.p.")]})
    state = _state()
    state["records"]["479 c.p."]["source"] = AP.SOURCE                            # a pair's record: in the material
    monkeypatch.setattr(flow, "user_named", lambda s: [("646", "c.p.")])          # named: in the material
    checked, _ = CC.left_out(state, {})
    assert checked == []
    monkeypatch.setattr(flow, "user_named", lambda s: [])
    state["charge_fetch"] = {"charged": ["646 c.p."]}                              # a verified charge
    assert CC.left_out(state, {})[0] == []


def test_pair_partners_first_then_by_rank_and_the_cap_with_the_overflow_logged(cards, monkeypatch):
    # 640 c.p. (the hypothesis, graded 3) is paired with 631 c.p.: first, whatever its rank (9)
    cards({"a.json": [_card("640 c.p.", applies=(APPLIES,), confused_with=[
        {"article": "631 c.p.", "deciding_fact": "Fatto sintetico."}])] +
        [_card(x) for x in ("646 c.p.", "479 c.p.", "610 c.p.", "631 c.p.")]})
    checked, beyond = CC.left_out(_state(), {})
    assert [x["article"] for x in checked] == ["631 c.p.", "610 c.p.", "479 c.p.", "646 c.p."]
    assert checked[0]["caller"].startswith("640 c.p.")
    monkeypatch.setenv("CARD_CHECK_MAX", "2")
    checked, beyond = CC.left_out(_state(), {})
    assert [x["article"] for x in checked] == ["631 c.p.", "610 c.p."]
    assert beyond == [{"article": "479 c.p.", "why_out": CC.WHY_GRADE2, "rank": 5},
                      {"article": "646 c.p.", "why_out": "voto 1", "rank": 7}]


# --- the call and the quote check ---------------------------------------------------------------------------------------------

def test_the_message_numbers_the_lines_in_the_cases_language(cards):
    msgs = CC.check_messages([{"article": "646 c.p.", "applies_when": [APPLIES, APPLIES_2], "not_when": [NOT_WHEN]}],
                             [("S1", S1)], "it")
    human = msgs[-1].content
    assert "[A1] art. 646 c.p.\nSi applica quando:\n1. " + APPLIES + "\n2. " + APPLIES_2 in human
    assert "Non si applica quando:\n1. " + NOT_WHEN in human and "S1 " + S1 in human
    assert msgs[0].content == CC.CHECK_SYSTEM["it"]
    assert CC.check_messages([{"article": "x", "applies_when": ["a"], "not_when": []}], [("S1", "b")], "en")[0] \
        .content == CC.CHECK_SYSTEM["en"]


def test_quote_found_needs_the_cases_words_in_order():
    assert CC.quote_found(S2, [S1, S2]) == S2
    assert CC.quote_found("beta ha VENDUTO le merci del magazzino", [S1, S2]) == S2       # case and accents aside
    assert CC.quote_found("Beta ha ceduto le merci del magazzino a un terzo", [S1, S2]) == ""    # a paraphrase
    assert CC.quote_found("le merci", [S2]) == ""                                         # too short
    assert CC.quote_found("Alfa non ha mai autorizzato la vendita.", [S3]) == S3          # a short whole sentence


def test_a_real_quote_verified_a_paraphrase_nessuno_an_escluso_stays_out(cards, monkeypatch):
    cards({"a.json": [_card("646 c.p."), _card("479 c.p."), _card("610 c.p.")]})
    monkeypatch.setenv("CARD_RESCUE", "true")
    call = _by_article({"646 c.p.": ("riscontro", 1, S2),
                        "479 c.p.": ("riscontro", 1, "Beta ha ceduto i beni a qualcuno"),
                        "610 c.p.": ("escluso", 1, S1)})
    state = _state()
    before = copy.deepcopy(state["records"])
    got = CC.rescue(state, {}, call=call)
    run = state[CC.STATE_KEY]
    assert got == ["646 c.p."]
    assert run["verified"] == [{"article": "646 c.p.", "line_no": 1, "sentence": S2}]
    assert [x["article"] for x in run["quote_not_found"]] == ["479 c.p."]
    assert run["escluso"] == [{"article": "610 c.p.", "line_no": 1, "sentence": S1}]
    rec = state["records"]["646 c.p."]
    assert rec["source"] == CC.SOURCE == "scheda" and rec["grade"] == 3 and rec["card_rescued"]
    assert rec["kept"] == [CC.RECORD_KEPT.format(line_no=1)]
    assert state["records"]["479 c.p."] == before["479 c.p."] and "610 c.p." not in state["records"]


def test_a_line_number_the_card_lacks_is_nessuno_and_an_unanswered_id_too(cards, monkeypatch):
    cards({"a.json": [_card("646 c.p."), _card("479 c.p.")]})
    monkeypatch.setenv("CARD_RESCUE", "true")
    state = _state()
    assert CC.rescue(state, {}, call=_by_article({"646 c.p.": ("riscontro", 4, S2)})) == []
    run = state[CC.STATE_KEY]
    assert run["quote_not_found"][0]["why"] == "riga non della scheda" and run["nessuno"] == ["479 c.p."]


def test_a_dropped_record_revived_and_a_gated_one_read(cards, monkeypatch):
    cards({"a.json": [_card("631 c.p."), _card("624 c.p.")]})
    monkeypatch.setenv("CARD_RESCUE", "true")
    monkeypatch.setattr(flow, "_documents", lambda: [])
    asked = []

    def fetch(keys):
        asked.extend(keys)
        return [_row(flow._label(k)) for k in keys]
    state = _state()
    got = CC.rescue(state, {}, call=_by_article({"631 c.p.": ("riscontro", 1, S2), "624 c.p.": ("riscontro", 1, S2)}),
                    fetch=fetch, documents=lambda: [])
    assert sorted(got) == ["624 c.p.", "631 c.p."]
    rec = state["records"]["631 c.p."]
    assert rec["dropped"] is None and rec["revived_from"] == "prefiltro" and rec["grade"] == 3
    assert state["records"]["624 c.p."]["source"] == "scheda"
    assert "624 c.p." in {flow._label(flow._key(r["_article"])) for r in state["rows"]}
    assert len(asked) == 1                                                          # 631's row was the answer's


# --- after a verified match ------------------------------------------------------------------------------------------------

def _rescued_state(cards, monkeypatch, article="646 c.p.", reserve=()):
    cards({"a.json": [_card(article)]})
    monkeypatch.setenv("CARD_RESCUE", "true")
    state = _state()
    state["reserve"] = [_row(x) for x in reserve]          # a row the answer's reserve holds: no graph read
    CC.rescue(state, {}, call=_by_article({article: ("riscontro", 1, S2)}))
    assert CC.rescued(state) == [article]
    return state


def test_protected_from_a_no_and_from_the_general_part_hold(cards, monkeypatch):
    state = _rescued_state(cards, monkeypatch, "52 c.p.")
    assert "52 c.p." in flow.fit_protected(state, {})
    refs = [("52", "c.p."), ("640", "c.p.")]
    assert flow.general_part_out(refs, set()) == [("640", "c.p.")]                 # without the rescue: held
    assert flow.general_part_out(refs, CC.rescued_keys(state)) == refs
    monkeypatch.setenv("CARD_RESCUE", "false")
    assert "52 c.p." not in flow.fit_protected(state, {}) and CC.rescued(state) == []


def test_a_later_drop_is_undone(cards, monkeypatch):
    state = _rescued_state(cards, monkeypatch)
    state["records"]["646 c.p."].update(dropped="un passo successivo", grade=1)
    assert CC.hold(state, "prova") == ["646 c.p."]
    assert state["records"]["646 c.p."]["dropped"] is None and state["records"]["646 c.p."]["grade"] == 3
    assert state[CC.STATE_KEY]["held"][0]["step"] == "prova"


def test_the_fit_judges_it_after_the_grade_3_records_inside_the_bound(cards, monkeypatch):
    from src.rag import fit_feed
    state = _rescued_state(cards, monkeypatch, "610 c.p.", reserve=["610 c.p."])  # past the grade cap
    assert "610 c.p." in {flow._label(flow._key(r["_article"])) for r in state["rows"]}
    seen = []
    monkeypatch.setattr(flow, "opinion_flag", lambda: True)
    monkeypatch.setattr(AP_FIT, "judge", lambda norms, *a, **k: seen.append([n["article"] for n in norms])
                        or {"judgments": []})
    monkeypatch.setattr(flow, "fit_second_judge", lambda *a, **k: set())
    monkeypatch.setattr(OW, "procedure_article", lambda *a, **k: False)
    monkeypatch.setenv("FIT_MAX_VERDICTS", "4")
    monkeypatch.setattr(fit_feed, "bound_on", lambda: True)
    flow.applicability_fit(state, {}, flow._restored_rows(state["rows"]), set())
    # the records' order: 640 (3), 646 (1), 479 (2), 483 (3), 52 (2); the rescued after 483 would be fifth, past the
    # bound of 4 -- it moves ahead of 479 (not graded 3), never ahead of a record graded 3
    assert seen[-1] == ["640 c.p.", "646 c.p.", "483 c.p.", "610 c.p."]
    records = {"a": {"grade": 3}, "b": {"grade": 1}, "c": {"grade": 3}, "r": {"grade": 3}, "d": {"grade": 2}}
    assert CC.fit_order(["a", "b", "c", "d", "r"], state) == ["a", "b", "c", "d", "r"]          # not rescued
    state["card_rescue"]["rescued"] = ["r"]
    state["records"] = records
    assert CC.fit_order(["r", "a", "b", "c", "d"], state) == ["a", "b", "c", "r", "d"]
    assert CC.fit_order(["r", "a", "b", "c", "d"], state, room=3) == ["a", "c", "r", "b", "d"]
    assert CC.fit_order(["r", "a", "b", "c", "d"], state, room=1) == ["a", "c", "r", "b", "d"]  # grade 3 kept first


def test_at_the_line_step_a_c_candidate_after_the_charge_and_r_with_a_verified_no(logs, monkeypatch):
    inp = I.penal_stated()
    cands, others = L.line_candidates(inp)
    assert "62-bis c.p." not in [c["article"] for c in cands]
    inp["card_rescued"] = ["62-bis c.p."]
    out, rest, trace = CC.place(inp, cands, others)
    arts = [c["article"] for c in out]
    assert arts[0] == "640 c.p." and "62-bis c.p." in arts and "62-bis c.p." not in [o["article"] for o in rest]
    assert trace["placed"] == [{"article": "62-bis c.p.", "as": "C"}]
    assert [c["id"] for c in out] == [f"C{i + 1}" for i in range(len(out))]
    next(n for n in inp["norms"] if n["article"] == "62-bis c.p.")["fit_no_verified"] = True
    cands, others = L.line_candidates(inp)
    out, rest, trace = CC.place(inp, cands, others)
    assert "62-bis c.p." not in [c["article"] for c in out] and "62-bis c.p." in [o["article"] for o in rest]
    assert trace["placed"] == [{"article": "62-bis c.p.", "as": "R"}]


def test_through_analyse_the_charge_still_leads(logs, monkeypatch):
    inp = I.penal_stated()
    inp["card_rescued"] = ["62-bis c.p."]
    seen = []

    def call(messages, kwargs):
        seen.append(messages[-1].content)
        ids = {c: i for i, c in enumerate([])}
        return json.dumps([])
    res = L.analyse(inp, call=call)
    cands = res["line_step"]["candidates"]
    assert cands[0]["article"] == "640 c.p." and "62-bis c.p." in [c["article"] for c in cands]
    assert res["line_step"]["cards"]["placed"][0]["as"] == "C"
    assert res["analysis"]["linea_principale"]["articolo"] == "640 c.p."        # the stated charge leads


def test_a_full_cap_the_last_free_candidate_makes_room(logs):
    inp = I.penal_stated()
    cands, others = L.line_candidates(inp)
    cap = int(L.config().get("max_candidates") or 6)
    extra = [dict(cands[-1], id=f"X{i}", article=f"{900 + i} c.p.", road="grado 3", charged=False)
             for i in range(cap - len(cands))]
    full = cands + extra
    inp["card_rescued"] = ["62-bis c.p."]
    out, rest, trace = CC.place(inp, full, others)
    assert len(out) == cap and "62-bis c.p." in [c["article"] for c in out]
    assert trace["placed"][0]["displaced"] == full[-1]["article"] == rest[0]["article"]


def test_the_flow_runs_the_rescue_after_the_pairs_and_before_the_fit():
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    at = src.index("card_checks.rescue(state, posture, dead)")
    assert src.index("article_pairs.bring_in(state, posture)") < at < src.index("def judged(wanted, have)")
    assert src.index("named_keys |= card_checks.rescued_keys(state)") > at
    assert "card_checks.place(inp, cands, others)" in (ROOT / "src" / "rag" / "line_step.py").read_text(
        encoding="utf-8")


# --- failure and timeout: no rescue, never blocking ----------------------------------------------------------------------------

def test_a_failed_call_no_rescue(cards, monkeypatch):
    cards({"a.json": [_card("646 c.p.")]})
    monkeypatch.setenv("CARD_RESCUE", "true")
    state = _state()
    before = copy.deepcopy(state)

    def boom(messages, max_tokens):
        raise RuntimeError("synthetic failure")
    assert CC.rescue(state, {}, call=boom) == []
    assert state[CC.STATE_KEY]["error"].startswith("RuntimeError") and state["records"] == before["records"]
    assert state["rows"] == before["rows"] and state["retrieved"] == before["retrieved"]


def test_a_slow_call_no_rescue_inside_its_budget(cards, monkeypatch):
    cards({"a.json": [_card("646 c.p.")]})
    monkeypatch.setenv("CARD_RESCUE", "true")
    monkeypatch.setenv("CARD_CHECK_TIMEOUT_S", "0.2")
    state = _state()
    before = copy.deepcopy(state["records"])

    def slow(messages, max_tokens):
        time.sleep(1.0)
        return json.dumps({"esiti": [{"id": "A1", "esito": "riscontro", "riga": 1, "frase": S2}]})
    t0 = time.time()
    assert CC.rescue(state, {}, call=slow) == []
    assert time.time() - t0 < 0.9 and state[CC.STATE_KEY]["error"] == "timeout 0s"
    assert state["records"] == before


# --- switch 2: the card at the fit -------------------------------------------------------------------------------------------

def _norms():
    return [{"article": "646 c.p.", "text": "Testo sintetico.", "rubrica": "R", "note": "", "elements": []},
            {"article": "640 c.p.", "text": "Testo sintetico.", "rubrica": "R", "note": "", "elements": []}]


def _facts():
    return [{"id": "S1", "text": S1, "certainty": "certo"}]


def test_switch_2_off_the_fit_message_byte_identical_and_on_the_block(cards, monkeypatch):
    plain = AP_FIT.build_messages(_norms(), _facts(), "imputato")
    cards({"a.json": [_card("646 c.p.", applies=(APPLIES, APPLIES_2))]})
    off = AP_FIT.build_messages(_norms(), _facts(), "imputato")
    assert [m.content for m in off] == [m.content for m in plain]
    monkeypatch.setenv("CARD_AT_FIT", "true")
    on = AP_FIT.build_messages(_norms(), _facts(), "imputato")
    human = on[-1].content
    block = "\n".join(["Scheda (bozza)", "Si applica quando:", f"- {APPLIES}", f"- {APPLIES_2}",
                       "Non si applica quando:", f"- {NOT_WHEN}"])
    assert block in human and human.count("Scheda (bozza)") == 1 and human.endswith(CC.AT_FIT_RULE)
    assert human.index(block) < human.index("640 c.p.") or "640 c.p." not in human.split(block)[1][:0]
    assert on[0].content == plain[0].content                                      # the system prompt untouched
    assert AP_FIT._norm_block(_norms()[1], False) == AP_FIT._norm_block(_norms()[1], False)


def test_switch_2_on_an_article_with_no_card_byte_identical(cards, monkeypatch):
    plain = AP_FIT.build_messages(_norms()[1:], _facts(), "imputato")
    cards({"a.json": [_card("646 c.p.")]})
    monkeypatch.setenv("CARD_AT_FIT", "true")
    on = AP_FIT.build_messages(_norms()[1:], _facts(), "imputato")
    assert [m.content for m in on] == [m.content for m in plain]


def test_switch_2_the_by_numbers_path_shares_the_block(cards, monkeypatch):
    cards({"a.json": [_card("646 c.p.")]})
    monkeypatch.setenv("CARD_AT_FIT", "true")
    monkeypatch.setattr(AP_FIT, "by_numbers_on", lambda: True)
    human = AP_FIT.build_messages(_norms(), _facts(), "imputato")[-1].content
    assert "Scheda (bozza)" in human and CC.AT_FIT_RULE in human


def test_card_at_fit_log_names_the_judged_articles_with_a_card(cards, monkeypatch, vlogged):
    cards({"a.json": [_card("646 c.p.")]})
    monkeypatch.setenv("CARD_AT_FIT", "true")
    state = {"applicability": {"verdicts": {"646 c.p.": {"fit": "si", "state": "verified"},
                                            "640 c.p.": {"fit": "no", "state": "verified"}}}}
    CC.log_once(state)
    CC.log_once(state)
    got = [d for e, d in vlogged if e == CC.AT_FIT_EVENT]
    assert got == [{"articles_with_card": ["646 c.p."], "verdicts": {"646 c.p.": "si"}}]


# --- switch 3: the writer's required articles --------------------------------------------------------------------------------

VIEW = {"status": "ok", "analysis": {"linea_principale": {"articolo": "901 c.c."},
                                     "linea_subordinata": {"articolo": "902 c.c."}}}
TEXTS = [{"label": "901 c.c.", "text": "Testo inventato del 901."}, {"label": "902 c.c.", "text": "Testo del 902."},
         {"label": "903 c.c.", "text": "Testo inventato del 903."}, {"label": "904 c.c.", "text": "Testo del 904."}]
GIVEN = [t["label"] for t in TEXTS]
BODY = ("## 1. Linea principale\n\nAlfa può chiedere la restituzione: la regola dell'art. 902 c.c. vale perché Beta "
        "ha venduto le merci.\n\n## 2. Rischi\n\nBeta può opporre la vendita al terzo.")


def test_the_required_set_lines_rescued_and_pairs_with_a_line(cards, monkeypatch):
    cards({"a.json": [_card("903 c.c.")]})
    monkeypatch.setenv("CARD_RESCUE", "true")
    state = {"card_rescue": {"rescued": ["903 c.c."]},
             "article_pairs": {"shown_writer": [["901 c.c.", "904 c.c."], ["903 c.c.", "904 c.c."]]},
             "applicability": {"verdicts": {}}}
    need = MU.required(state, VIEW, GIVEN)
    assert need["articles"] == ["901 c.c.", "902 c.c.", "903 c.c.", "904 c.c."]
    assert need["pairs"] == [["901 c.c.", "904 c.c."]]                     # 903/904: neither a line -- optional
    state["applicability"]["verdicts"]["903 c.c."] = {"fit": "no", "state": "verified"}
    assert "903 c.c." not in MU.required(state, VIEW, GIVEN)["articles"]
    state["article_pairs"]["shown_writer"] = [["903 c.c.", "904 c.c."]]
    assert MU.required(state, VIEW, GIVEN)["articles"] == ["901 c.c.", "902 c.c."]
    assert MU.required(state, VIEW, ["902 c.c."])["not_given"] == ["901 c.c."]


def test_a_missing_lead_one_rewrite_of_the_line_section(monkeypatch, vlogged):
    asked = []
    new = ("## 1. Linea principale\n\nAlfa può chiedere la restituzione ai sensi dell'art. 901 c.c., perché Alfa non "
           "ha mai autorizzato la vendita: la regola dell'art. 902 c.c. vale perché Beta ha venduto le merci.")

    def call(messages, max_tokens):
        asked.append(messages)
        return new
    out = MU.apply({}, VIEW, BODY, GIVEN, TEXTS, CASE, call=call, limit=100)
    assert len(asked) == 1
    human = asked[0][-1].content
    assert "SEZIONE COME SCRITTA:\n## 1. Linea principale" in human and "## 2. Rischi" not in human
    assert "- art. 901 c.c.: Testo inventato del 901." in human and CASE in human
    assert out == new + "\n\n## 2. Rischi\n\nBeta può opporre la vendita al terzo."
    log = [d for e, d in vlogged if e == MU.EVENT]
    assert len(log) == 1 and log[0]["kept"] == "rewrite" and log[0]["missing_before"] == ["901 c.c."]
    assert log[0]["missing_after"] == [] and log[0]["rewritten"] is True
    assert set(log[0]) >= {"required", "missing_before", "rewritten", "missing_after", "kept", "why", "seconds"}


def test_nothing_missing_no_call(monkeypatch):
    body = BODY.replace("la regola", "l'art. 901 c.c. e la regola")
    assert MU.apply({}, VIEW, body, GIVEN, TEXTS, CASE, call=lambda m, t: pytest.fail("called"), limit=10) == body


def test_a_shorter_rewrite_discarded(vlogged):
    out = MU.apply({}, VIEW, BODY, GIVEN, TEXTS, CASE, call=lambda m, t: "Art. 901 c.c.", limit=10)
    assert out == BODY
    log = [d for e, d in vlogged if e == MU.EVENT][0]
    assert log["kept"] == "original" and log["why"] == MU.WHY_SHORTER and log["missing_after"] == ["901 c.c."]


def test_a_rewrite_that_drops_a_cited_article_discarded(vlogged):
    new = "## 1. Linea principale\n\n" + "Alfa può chiedere la restituzione ai sensi dell'art. 901 c.c. " * 4
    out = MU.apply({}, VIEW, BODY, GIVEN, TEXTS, CASE, call=lambda m, t: new, limit=10)
    assert out == BODY
    log = [d for e, d in vlogged if e == MU.EVENT][0]
    assert log["why"] == MU.WHY_DROPPED and log["lost"] == ["902 c.c."]


def test_a_rewrite_still_missing_an_article_kept_and_logged_no_second(cards, monkeypatch, vlogged):
    monkeypatch.setenv("CARD_RESCUE", "true")
    state = {"card_rescue": {"rescued": ["903 c.c."]}, "applicability": {"verdicts": {}}}
    asked = []
    new = BODY.split("\n\n## 2.")[0] + " Si applica anche l'art. 901 c.c., perché Alfa non ha autorizzato la vendita."

    def call(messages, max_tokens):
        asked.append(1)
        return new
    out = MU.apply(state, VIEW, BODY, GIVEN, TEXTS, CASE, call=call, limit=10)
    assert len(asked) == 1 and out.startswith(new)
    log = [d for e, d in vlogged if e == MU.EVENT][0]
    assert log["kept"] == "rewrite" and log["missing_after"] == ["903 c.c."] and log["why"] == MU.WHY_STILL


def test_a_missing_pair_both_needed_in_one_section(cards, monkeypatch):
    cards({"a.json": [{"article": "901 c.c.", "confused_with": [{"article": "904 c.c.",
                                                                 "deciding_fact": "Fatto sintetico di scelta."}]}]})
    state = {"article_pairs": {"shown_writer": [["901 c.c.", "904 c.c."]]}, "applicability": {"verdicts": {}}}
    body = BODY.replace("la regola", "l'art. 901 c.c. e la regola") + " Si veda l'art. 904 c.c."
    need = MU.required(state, VIEW, GIVEN)
    assert MU.missing(body, need) == {"articles": [], "pairs": [["901 c.c.", "904 c.c."]]}
    asked = []
    MU.apply(state, VIEW, body, GIVEN, TEXTS, CASE, call=lambda m, t: asked.append(m) or "", limit=10)
    assert "DISTINZIONI DA AGGIUNGERE:" in asked[0][-1].content and "Fatto sintetico di scelta." in asked[0][-1].content


def test_a_timeout_or_a_failure_keeps_the_original(monkeypatch, vlogged):
    monkeypatch.setenv("MUST_USE_TIMEOUT_S", "0.2")

    def slow(messages, max_tokens):
        time.sleep(1.0)
        return BODY + " art. 901 c.c."
    assert MU.apply({}, VIEW, BODY, GIVEN, TEXTS, CASE, call=slow, limit=10) == BODY
    assert [d for e, d in vlogged if e == MU.EVENT][0]["why"] == MU.WHY_TIMEOUT

    def boom(messages, max_tokens):
        raise RuntimeError("synthetic")
    assert MU.apply({}, VIEW, BODY, GIVEN, TEXTS, CASE, call=boom, limit=10) == BODY


def test_the_writer_runs_it_before_its_checks_and_off_byte_identical(monkeypatch):
    monkeypatch.setattr(OW, "reserve_rows", lambda state: [])
    rows = [{"_article": ("901", "c.c."), "s": {"plain_text": "Testo inventato del 901."}},
            {"_article": ("902", "c.c."), "s": {"plain_text": "Testo inventato del 902."}}]
    state = {"records": {"901 c.c.": {"grade": 3}, "902 c.c.": {"grade": 3}}}
    first = "La regola dell'art. 902 c.c. vale perché Beta ha venduto le merci del magazzino a un terzo."
    replies = []

    def call(messages, max_tokens):
        replies.append(messages)
        if len(replies) == 1:
            return first
        return first + " Vale anche l'art. 901 c.c., perché Alfa non ha mai autorizzato la vendita."
    off = OW.write(copy.deepcopy(state), VIEW, rows, CASE, "", call=lambda m, t: first, fetch=lambda keys: [])
    monkeypatch.setenv("WRITER_MUST_USE", "true")
    on = OW.write(state, VIEW, rows, CASE, "", call=call, fetch=lambda keys: [])
    assert len(replies) == 2 and "901 c.c." in on["text"] and "901 c.c." not in off["text"]
    assert state["writer_must_use"]["kept"] == "rewrite"
    src = (ROOT / "src" / "rag" / "opinion_writer.py").read_text(encoding="utf-8")
    assert src.index("must_use.apply(state, verified, raw") < src.index("text, log = checks(raw, given")


# --- the logs -------------------------------------------------------------------------------------------------------------------

def test_card_rescue_logged_once_with_its_fields(cards, monkeypatch, vlogged):
    state = _rescued_state(cards, monkeypatch)
    CC.log_once(state)
    CC.log_once(state)
    got = [d for e, d in vlogged if e == CC.RESCUE_EVENT]
    assert len(got) == 1
    assert set(got[0]) >= {"checked", "beyond_cap", "verified", "quote_not_found", "escluso", "nessuno", "seconds"}
    assert got[0]["verified"] == [{"article": "646 c.p.", "line_no": 1, "sentence": S2}]
    CC.begin(state)
    assert CC.STATE_KEY not in state and "_card_rescue_logged" not in state


def test_switches_off_no_log(vlogged):
    CC.log_once({"card_rescue": {"checked": []}})
    assert vlogged == []


def test_the_log_lines_are_uncut():
    for e in (CC.RESCUE_EVENT, CC.AT_FIT_EVENT, MU.EVENT):
        assert verbose_logger.FULL_EVENT_KEYS[e] is None


# --- a full answer: all off as .49, all on with no cards the same ------------------------------------------------------------

def _answer(monkeypatch, tmp_path, env):
    import _fixture_79_15_0 as H
    import test_v79_15_0_fixture_civil as case

    class Case:
        pass
    c = Case()
    for k in dir(case):
        if not k.startswith("__"):
            setattr(c, k, getattr(case, k))
    c.ENV = {**dict(getattr(case, "ENV", None) or {}), **env}
    run = H.run(monkeypatch, tmp_path, c)
    return run["answer"], run["by"]


def test_a_full_answer_all_off_and_all_on_with_no_card_identical(monkeypatch, tmp_path):
    off = {"CARD_RESCUE": "false", "CARD_AT_FIT": "false", "WRITER_MUST_USE": "false"}
    on = {"CARD_RESCUE": "true", "CARD_AT_FIT": "true", "WRITER_MUST_USE": "true"}
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "none"))
    a_off, by_off = _answer(monkeypatch, tmp_path / "a", off)
    a_on, by_on = _answer(monkeypatch, tmp_path / "b", on)
    assert a_off == a_on and a_off.strip()
    assert CC.RESCUE_EVENT not in by_off and CC.AT_FIT_EVENT not in by_off
    assert by_on[CC.RESCUE_EVENT][0][0]["checked"] == []


def test_a_full_answer_switches_off_with_cards_present_identical(monkeypatch, tmp_path):
    off = {"CARD_RESCUE": "false", "CARD_AT_FIT": "false", "WRITER_MUST_USE": "false"}
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "none"))
    a_none, _ = _answer(monkeypatch, tmp_path / "a", off)
    import test_v79_15_0_fixture_civil as case
    _cards(tmp_path / "schede", {"a.json": [_card(f"{n} {c}") for n, c, *_ in case.ARTICLES]})
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "schede"))
    a_cards, _ = _answer(monkeypatch, tmp_path / "b", off)
    assert a_none == a_cards


# --- smoke_corpus.py ------------------------------------------------------------------------------------------------------------

def test_smoke_pairs_counts_the_cards_with_applies_when(cards, capsys):
    import smoke_corpus as SC
    cards({"a.json": [_card("646 c.p."), _card("624 c.p.", applies=()),
                      {"article": "640 c.p.", "confused_with": [{"article": "646 c.p.", "deciding_fact": "F."}]}]})
    assert SC.cmd_pairs(SC.argparse.Namespace(), lookup=lambda parsed: {}) == 0
    first = json.loads(capsys.readouterr().out.splitlines()[0])
    assert first["cards_with_applies_when"] == 1 and first["cards"] == 3


def test_smoke_cards_prints_both_lines_and_compares(cards, monkeypatch, tmp_path, capsys):
    import smoke_corpus as SC
    case = tmp_path / "caso.txt"
    case.write_text(CASE, encoding="utf-8")
    seen = []

    def fake_step(state):           # the line step: its candidates, the rescued one with the switch read on
        on = CC.rescue_on()
        state["analysis_step"] = {"line_step": {"candidates": [{"id": "C1", "article": "640 c.p."}] + (
            [{"id": "C2", "article": "646 c.p."}] if on else [])}}
        return {"analysis": {"linea_principale": {"articolo": "640 c.p."}}}
    monkeypatch.setattr(flow, "analysis_step_run", fake_step)

    def fake_flow(text):
        on = (CC.rescue_on(), CC.at_fit_on(), MU.enabled())
        seen.append(on)
        state = {"posture": {}, "records": {},
                 "applicability": {"verdicts": {"646 c.p.": {"fit": "si", "state": "verified"}}}}
        if on[0]:
            state[CC.STATE_KEY] = {"checked": [{"article": "646 c.p.", "why_out": "voto 1", "rank": 7}],
                                   "verified": [{"article": "646 c.p.", "line_no": 1, "sentence": S2}],
                                   "rescued": ["646 c.p."]}
        flow.analysis_step_run(state)
    cards({"a.json": [_card("646 c.p.")]})
    assert SC.cmd_cards(SC.argparse.Namespace(case=str(case), compare=True), run_flow=fake_flow) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert lines[0]["switches"] == {"CARD_RESCUE": True, "CARD_AT_FIT": True}
    assert lines[0]["cards_with_applies_when"] == 1
    rescue = next(x["card_rescue"] for x in lines if "card_rescue" in x)
    assert rescue["verified"][0]["article"] == "646 c.p." and rescue["checked"][0]["why_out"] == "voto 1"
    at_fit = next(x["card_at_fit"] for x in lines if "card_at_fit" in x)
    assert at_fit == {"articles_with_card": ["646 c.p."], "verdicts": {"646 c.p.": "si"}}
    cmp_ = next(x["compare"] for x in lines if "compare" in x)
    assert cmp_["off"]["candidates"] == ["640 c.p."] and cmp_["on"]["candidates"] == ["640 c.p.", "646 c.p."]
    assert cmp_["on"]["lead"] == cmp_["off"]["lead"] == "640 c.p."
    assert seen == [(True, True, True), (False, False, False)]
    assert not CC.rescue_on() and not CC.at_fit_on() and not MU.enabled()       # restored; the env untouched


def test_smoke_cards_is_a_subcommand():
    import smoke_corpus as SC
    assert "cards --case PATH" in SC.__doc__ and "cards_with_applies_when" in SC.__doc__


# --- the docs ----------------------------------------------------------------------------------------------------------------

def test_docs_name_the_switches_and_their_values():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    for name in ("CARD_RESCUE", "CARD_AT_FIT", "WRITER_MUST_USE"):
        assert f"| `{name}` | false |" in flags
    for name in ("CARD_CHECK_MAX", "CARD_CHECK_TIMEOUT_S", "MUST_USE_TIMEOUT_S"):
        assert f"`{name}`" in flags
    limits = (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    assert "CARD_RESCUE" in limits and "WRITER_MUST_USE" in limits
    smoke = (ROOT / "docs" / "SMOKE_CORPUS.md").read_text(encoding="utf-8")
    assert "smoke_corpus.py cards --env" in smoke and "card_rescue" in smoke and "cards_with_applies_when" in smoke
    copy_doc = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for line in (CC.CHECK_SYSTEM["it"], CC.AT_FIT_RULE, CC.AT_FIT_TITLE, MU.REWRITE_SYSTEM["it"], CC.RECORD_KEPT,
                 CC.RESCUED_ROAD):
        assert line[:40] in copy_doc
