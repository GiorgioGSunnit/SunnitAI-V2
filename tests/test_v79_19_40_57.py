"""79.19.40.57: three repairs from the server log -- the writer's prompt fits the model (no switch), a lighter note lead
is the accused's «linea difensiva» (NOTE_LEAD_AS_DEFENCE), a settling lead wins over a bound set only when held
(NOTE_BOUND_NEEDS_HELD). Synthetic texts, invented notes and facts: no real note, no test case."""
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from src.rag import act_drafting as AD
from src.rag import distinction_notes as DN
from src.rag import line_step as LS
from src.rag import must_use as MU
from src.rag import opinion_writer as O
from src.rag import verbose_logger
from src.rag import writer_context as WC
import test_v79_19_40_54 as T54
import test_v79_19_40_55 as T55
from test_v79_19_40_55 import _cstate, bound, cnote, vlogged  # noqa: F401 -- fixtures

ROOT = Path(__file__).resolve().parent.parent
REF_56 = "53fa091"          # VERSION 79.19.40.56: the reference the switch-off tests compare with
LENGTH_400 = ("Error code: 400 - {'object': 'error', 'message': \"This model's maximum context length is 32768 tokens. "
              "However, you requested 38211 tokens (35211 in the messages, 3000 in the completion). Please reduce the "
              "length of the messages or completion.\", 'type': 'BadRequestError', 'param': None, 'code': 400}")


class BadRequestError(Exception):
    pass


def _ev(seen, event):
    return [d for e, d in seen if e == event]


# --- Repair 1: the count ----------------------------------------------------------------------------------------------

def test_the_settings_and_the_budget(monkeypatch):
    assert (WC.margin(), WC.chars_per_token(), WC.window()) == (600, 2.5, 32768)
    monkeypatch.setenv("WRITER_CONTEXT_MARGIN", "900")
    monkeypatch.setenv("WRITER_CHARS_PER_TOKEN", "3")
    monkeypatch.setenv("MODEL_CONTEXT_TOKENS", "16000")
    rec = WC.new_record(1000, thinking=False)
    assert (rec["window"], rec["reply_tokens"], rec["margin"], rec["budget"]) == (16000, 1000, 900, 14100)
    from src.rag.ai_chat import THINKING_EXTRA_TOKENS
    assert WC.new_record(1000, thinking=True)["reply_tokens"] == 1000 + THINKING_EXTRA_TOKENS
    for bad in ("x", "-1"):
        monkeypatch.setenv("WRITER_CONTEXT_MARGIN", bad)
        monkeypatch.setenv("WRITER_CHARS_PER_TOKEN", bad)
        assert (WC.margin(), WC.chars_per_token()) == (600, 2.5)
    assert set(rec) == {"window", "reply_tokens", "margin", "budget", "measured_before", "measured_after",
                        "how_measured", "cuts", "retried", "fell_back", "why"}


def test_every_message_is_counted_with_its_overhead():
    assert WC.tokens("x" * 10) == 4 and WC.tokens("") == 0
    assert WC.measure(["x" * 10, "y" * 25]) == 4 + 10 + 2 * WC.MESSAGE_OVERHEAD


def test_a_length_refusal_is_read_another_error_is_not():
    assert WC.is_length_error(BadRequestError(LENGTH_400))
    assert WC.is_length_error("max_model_len 32768")
    assert not WC.is_length_error(RuntimeError("Connection reset by peer"))
    assert not WC.is_length_error(BadRequestError("Error code: 400 - invalid temperature"))


# --- Repair 1: (c) an article down to its pointed commi ---------------------------------------------------------------

ART = ("1. Chiunque compie un fatto inventato è punito con una pena inventata. "
       "2. La pena è aumentata se il fatto riguarda una cassa custodita per conto altrui. "
       "3. Il fatto non è punibile quando la restituzione avviene prima del giudizio. "
       "4. Si procede a querela della persona offesa, salvo i casi previsti dal comma secondo.")


def test_reduce_keeps_the_opening_and_the_pointed_commi_marks_the_rest():
    got = WC.reduce_text(ART, {"3"})
    assert got.startswith("1. Chiunque") and "3. Il fatto non è punibile" in got
    assert "2. La pena" not in got and "4. Si procede" not in got
    assert got.endswith(f"{WC.GAP} {WC.REDUCED}") and f"{WC.GAP} 3. Il fatto" in got


def test_reduce_keeps_a_part_the_focus_points_to():
    got = WC.reduce_text(ART, set(), focus="cassa custodita per conto altrui")
    assert "2. La pena è aumentata" in got and "3. Il fatto" not in got


def test_reduce_gives_none_when_nothing_would_go():
    assert WC.reduce_text("Una sola frase senza commi.", {"1"}) is None
    assert WC.reduce_text(ART, {"1", "2", "3", "4"}) is None


def test_the_pointers_read_the_case_the_fit_and_the_requisites():
    state = {"applicability": {"verdicts": {"646 c.p.": {"comma": "2", "passage": "custodita per conto altrui"}}},
             "records": {"646 c.p.": {"requisites": [{"comma": "4"}, {"comma": "1-bis"}]}}}
    pointed, focus = WC.pointers(state, "646 c.p.", "Si discute dell'art. 646, comma 3, c.p.", ["- custodia: provato"])
    assert pointed == {"2", "3", "4", "1-bis"} and "custodita per conto altrui" in focus and "custodia" in focus


# --- Repair 1: the order of the cuts and what is never cut ------------------------------------------------------------

CASE_TEXT = "CASO: Alfa custodiva una cassa per Beta e ne ha trattenuto il denaro."      # invented
LONG = " Frase inventata che allunga il testo dell'articolo senza dire nulla di nuovo." * 12


def _art(n, k=4):
    return " ".join(f"{i}. Comma {i} inventato dell'art. {n}.{LONG}" for i in range(1, k + 1))


def _synthetic():
    texts = [{"label": "646 c.p.", "text": _art(646), "elements": ["- cassa custodita: provato"]},     # a line
             {"label": "61 c.p.", "text": _art(61)},                                                 # a note's fetch
             {"label": "640 c.p.", "text": _art(640, 6)},                                            # grade 2, longest
             {"label": "641 c.p.", "text": _art(641, 2)},                                            # grade 2
             {"label": "624 c.p.", "text": _art(624, 3),
              "passages": [{"text": f"Passo {i}." + LONG} for i in range(4)]},
             {"label": "480 c.p.c.", "text": _art(480, 3)}]                                          # the remedy
    groups = {"lines": ["646 c.p."], "fetch": ["61 c.p."], "grade2": ["640 c.p.", "641 c.p."], "remedy": ["480 c.p.c."]}
    return texts, groups


NOTE = "NOTA\nIl caso rientra nel ramo «cassa».\nPrimo paragrafo della nota.\n\nSecondo paragrafo." + LONG * 3
SHORT = "NOTA\nIl caso rientra nel ramo «cassa».\nPrimo paragrafo della nota."
PAIRS = "COPPIE\n" + LONG * 4


def _compose(ts, note, pairs):
    body = "\n\n".join(f"{t['label']}\n{t['text']}" + "".join(f"\n- {p['text']}" for p in t.get("passages") or [])
                       for t in ts if t.get("text"))
    return ["ISTRUZIONI", f"{CASE_TEXT}\n\n{note}\n\n{body}\n\n{pairs}"]


def test_the_cuts_come_in_the_stated_order_each_logged():
    texts, groups = _synthetic()
    state = {"records": {"646 c.p.": {"requisites": [{"comma": "2"}]}}}
    _, note, pairs, cuts, after = WC.trim(texts, NOTE, PAIRS, _compose, 1, groups, state, CASE_TEXT, SHORT)
    whats = [c["what"] for c in cuts]
    order = [WC.CUT_GRADE2, WC.CUT_PASSAGES, WC.CUT_FETCH, WC.CUT_LINE, WC.CUT_NOTE, WC.CUT_PAIRS, WC.CUT_OTHER]
    assert [w for w in order if w in whats] == order
    assert sorted(whats, key=order.index) == whats                                    # never back to an earlier step
    assert [c["article"] for c in cuts if c["what"] == WC.CUT_GRADE2] == ["640 c.p.", "641 c.p."]    # longest first
    assert all(c["tokens"] > 0 for c in cuts) and note == SHORT and pairs == ""
    print("ORDER", json.dumps(cuts, ensure_ascii=False))


def test_nothing_in_the_never_cut_list_is_cut():
    texts, groups = _synthetic()
    state = {"records": {"646 c.p.": {"requisites": [{"comma": "2"}]}}}
    ts, note, _, cuts, _ = WC.trim(texts, NOTE, PAIRS, _compose, 1, groups, state, CASE_TEXT, SHORT)
    msg = _compose(ts, note, "")[1]
    by = {t["label"]: t for t in ts}
    assert CASE_TEXT in msg                                                           # the case
    assert "2. Comma 2 inventato dell'art. 646" in by["646 c.p."]["text"]             # the line's pointed comma
    assert by["646 c.p."]["text"].endswith(WC.REDUCED)
    assert "Il caso rientra nel ramo «cassa»." in note                                # the branch line
    assert by["480 c.p.c."]["text"] == _art(480, 3)                                   # the remedy, whole
    assert all(c["article"] not in ("646 c.p.", "480 c.p.c.") or c["what"] == WC.CUT_LINE for c in cuts)


def test_a_prompt_within_the_target_is_returned_untouched():
    texts, groups = _synthetic()
    big = WC.measure(_compose(texts, NOTE, PAIRS))
    ts, note, pairs, cuts, after = WC.trim(texts, NOTE, PAIRS, _compose, big, groups, {}, CASE_TEXT, SHORT)
    assert (ts, note, pairs, cuts, after) == (texts, NOTE, PAIRS, [], big)


def test_the_notes_block_shortened_keeps_titles_and_branch_lines(monkeypatch):
    note = {"id": "inv", "title": "Nota inventata", "text": "Primo paragrafo.\n\nSecondo paragrafo lungo."}
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    monkeypatch.setattr(DN, "notes", lambda: [note])
    lines = {"inv": "Il caso rientra nel ramo «uno»."}
    state = {"distinction_notes": {"applied": ["inv"], "block": DN.block([note], lines)},
             DN.BRANCHES_KEY: {"lines": lines}}
    assert DN.short_note(state) == DN.block([{**note, "text": "Primo paragrafo."}], lines)
    state["distinction_notes"]["block"] += " cambiato"                  # not the block given: never cut
    assert DN.short_note(state) == ""


# --- Repair 1: a full answer (the 79.15.0 civil fixture) --------------------------------------------------------------

class Writer:
    """The writer's fake: fails the first `fails` calls with a length refusal, then answers."""

    def __init__(self, fails=0):
        self.asked, self.fails = [], fails

    def __call__(self, messages, max_tokens):
        self.asked.append(messages)
        if len(self.asked) <= self.fails:
            raise BadRequestError(LENGTH_400)
        return T54.DRAFT


def _full(monkeypatch, tmp_path, env=None, fails=0):
    import _fixture_79_15_0 as H
    writer = Writer(fails)
    monkeypatch.setattr(O, "_default_call", writer)
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "schede"))
    run = H.run(monkeypatch, tmp_path, T54._fixture_case({"OPINION_WRITER": "true", **(env or {})}))
    assert run["answer"].strip() and not [f for f in run["failed"] if not f.startswith(("decompose_fetch:",
                                                                                         "general_fetch:"))]
    return run, writer


def _window_for(run, budget):
    """The MODEL_CONTEXT_TOKENS that gives this budget, with the reply as the run counted it."""
    rec = _ev(_pairs(run), WC.EVENT)[0]
    return str(budget + rec["reply_tokens"] + rec["margin"])


def _pairs(run):
    return [(e, d) for e, items in run["by"].items() for d, _ in items]


def _record(run):
    got = [d for d, _ in run["by"].get(WC.EVENT) or []]
    assert len(got) == 1
    return got[0]


def test_under_the_budget_the_prompt_is_as_given_logged_once(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(WC, "trim", lambda *a, **k: called.append(1))
    run, writer = _full(monkeypatch, tmp_path)
    rec = _record(run)
    assert not called and len(writer.asked) == 1 and rec["cuts"] == [] and rec["why"] == WC.WHY_FITS
    assert rec["measured_before"] == rec["measured_after"] == WC.measure_messages(writer.asked[0])
    assert (rec["retried"], rec["fell_back"]) == (False, False) and WC.KEY not in run["state"]
    big, writer_big = _full(monkeypatch, tmp_path / "big", {"MODEL_CONTEXT_TOKENS": "1000000"})
    assert big["answer"] == run["answer"]
    assert [m.content for m in writer_big.asked[0]] == [m.content for m in writer.asked[0]]


def test_over_the_budget_the_prompt_is_trimmed_and_the_call_made(monkeypatch, tmp_path):
    first, w0 = _full(monkeypatch, tmp_path)
    measured = _record(first)["measured_before"]
    run, writer = _full(monkeypatch, tmp_path / "over", {"MODEL_CONTEXT_TOKENS": _window_for(first, measured - 60)})
    rec = _record(run)
    assert rec["cuts"] and rec["measured_after"] <= rec["budget"] < rec["measured_before"] == measured
    assert len(writer.asked) == 1 and WC.measure_messages(writer.asked[0]) == rec["measured_after"]
    human = writer.asked[0][-1].content
    assert "ARTICOLO: 1385 c.c." in human                                   # the line stays
    case = T54._fixture_case({}).TEXT
    assert case.split(".")[0] in human and rec["why"] == WC.WHY_TRIMMED
    assert run["state"]["opinion_writer"]["text"].strip()
    print("WRITER_CONTEXT_LINE", json.dumps(rec, ensure_ascii=False))


def test_a_length_refusal_retries_once_smaller(monkeypatch, tmp_path):
    first, _ = _full(monkeypatch, tmp_path)
    measured = _record(first)["measured_before"]
    run, writer = _full(monkeypatch, tmp_path / "r", {"MODEL_CONTEXT_TOKENS": _window_for(first, measured + 40)},
                        fails=1)
    rec = _record(run)
    assert len(writer.asked) == 2 and rec["retried"] and not rec["fell_back"] and rec["why"] == WC.WHY_RETRIED
    assert WC.measure_messages(writer.asked[1]) < WC.measure_messages(writer.asked[0]) == measured
    assert rec["retry_budget"] == WC.retry_budget(rec["budget"]) and rec["cuts"]
    assert rec["measured_after"] == WC.measure_messages(writer.asked[1])
    assert run["state"]["opinion_writer"]["text"].strip() and not run["state"]["opinion_writer"]["error"]


def test_a_second_length_refusal_falls_back_and_says_so(monkeypatch, tmp_path, caplog):
    first, _ = _full(monkeypatch, tmp_path)
    measured = _record(first)["measured_before"]
    with caplog.at_level("WARNING"):
        run, writer = _full(monkeypatch, tmp_path / "f", {"MODEL_CONTEXT_TOKENS": _window_for(first, measured + 40)},
                            fails=2)
    rec = _record(run)
    assert len(writer.asked) == 2 and rec["retried"] and rec["fell_back"] and rec["why"] == WC.WHY_FELL_BACK
    ow = run["state"]["opinion_writer"]
    assert ow["text"] == "" and "maximum context length" in ow["error"]
    assert "refused for length twice -- no opinion, the legacy page runs" in caplog.text


def test_another_error_is_not_retried(monkeypatch, tmp_path):
    import _fixture_79_15_0 as H
    asked = []

    def down(messages, max_tokens):
        asked.append(messages)
        raise RuntimeError("Connection reset by peer")
    monkeypatch.setattr(O, "_default_call", down)
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "schede"))
    run = H.run(monkeypatch, tmp_path, T54._fixture_case({"OPINION_WRITER": "true"}))
    rec = _record(run)
    assert len(asked) == 1 and not rec["retried"] and rec["fell_back"] and rec["why"] == WC.WHY_OTHER_ERROR


# --- Repair 1: the rewrite and the act --------------------------------------------------------------------------------

REQ = {"articles": ["901 c.c.", "902 c.c.", "903 c.c."], "pairs": [], "not_given": []}
TEXTS_LONG = [dict(t) for t in T54.TEXTS]
TEXTS_LONG[2] = {"label": "903 c.c.", "text": _art(903)}


class Seq:
    def __init__(self, *outcomes):
        self.asked, self.outcomes = [], list(outcomes)

    def __call__(self, messages, max_tokens):
        self.asked.append(messages)
        got = self.outcomes[min(len(self.asked), len(self.outcomes)) - 1]
        if isinstance(got, Exception):
            raise got
        return got


def _rewrite(monkeypatch, call, budget=None):
    monkeypatch.setenv("WRITER_MUST_USE", "true")
    monkeypatch.setattr(MU, "required", lambda st, v, g: REQ)
    if budget is not None:
        monkeypatch.setenv("MODEL_CONTEXT_TOKENS", str(budget + WC.reply_tokens(100) + WC.margin()))
    state = {"lang": "it", WC.KEY: {"why": "writer"}}
    out = MU.apply(state, T54.CLAIMANT, T54.HOLDS, T54.GIVEN, TEXTS_LONG, T54.CASE, call=call, limit=100)
    return out, state


def test_the_rewrite_over_its_budget_is_trimmed_never_the_section_or_the_case(monkeypatch):
    reply = T54.REWRITE + " Rileva anche l'art. 903 c.c. con un fatto."
    whole = Seq(reply)
    _rewrite(monkeypatch, whole)
    m = WC.measure_messages(whole.asked[0])
    call = Seq(reply)
    out, state = _rewrite(monkeypatch, call, budget=m - 40)
    rec = state[WC.KEY]["rewrite"]
    assert rec["cuts"] and rec["cuts"][0]["article"] == "903 c.c." and rec["measured_after"] <= rec["budget"]
    sent = call.asked[0][-1].content
    assert T54.CASE in sent and T54.HOLDS.split("\n\n## 2.")[0].strip()[:80] in sent and WC.REDUCED in sent
    assert out != T54.HOLDS and state[MU.EVENT]["kept"] == MU.KEPT_REWRITE


def test_the_rewrite_refused_for_length_retries_once_smaller(monkeypatch):
    reply = T54.REWRITE + " Rileva anche l'art. 903 c.c. con un fatto."
    whole = Seq(reply)
    _rewrite(monkeypatch, whole)
    m = WC.measure_messages(whole.asked[0])
    call = Seq(BadRequestError(LENGTH_400), reply)
    out, state = _rewrite(monkeypatch, call, budget=m + 20)
    rec = state[WC.KEY]["rewrite"]
    assert len(call.asked) == 2 and rec["retried"] and rec["why"] == WC.WHY_RETRIED and not rec["fell_back"]
    assert WC.measure_messages(call.asked[1]) < m and state[MU.EVENT]["kept"] == MU.KEPT_REWRITE
    twice = Seq(BadRequestError(LENGTH_400), BadRequestError(LENGTH_400))
    out, state = _rewrite(monkeypatch, twice, budget=m + 20)
    assert out == T54.HOLDS and state[WC.KEY]["rewrite"]["fell_back"] and state[MU.EVENT]["kept"] == MU.KEPT_ORIGINAL


def test_the_rewrite_alone_keeps_no_record_in_the_state(monkeypatch):
    monkeypatch.setenv("WRITER_MUST_USE", "true")
    monkeypatch.setattr(MU, "required", lambda st, v, g: REQ)
    state = {"lang": "it"}
    MU.apply(state, T54.CLAIMANT, T54.HOLDS, T54.GIVEN, TEXTS_LONG, T54.CASE, call=Seq("x"), limit=100)
    assert WC.KEY not in state


ACT_NOTE = "Primo paragrafo della nota inventata." + "\n\n" + ("Secondo paragrafo della nota." + LONG) * 6
BRIEF = {"atto": "Atto di prova", "fatti": [{"id": "F1", "testo": "Alfa custodiva la cassa."}],
         "motivi": [{"norma": "646 c.p.", "via": "principale", "tesi": "La cassa era custodita."}], "nota": ACT_NOTE}


def test_the_act_over_its_budget_cuts_the_note_first(monkeypatch, vlogged):
    whole = Seq("## Motivi\n\nTesto.")
    AD.write_act(dict(BRIEF), "Atto di prova", call=whole, split_tokens=10 ** 6)
    m = WC.measure_messages(whole.asked[0])
    monkeypatch.setenv("MODEL_CONTEXT_TOKENS", str(m - 100 + WC.reply_tokens(O.max_tokens()) + WC.margin()))
    call = Seq("## Motivi\n\nTesto.")
    AD.write_act(dict(BRIEF), "Atto di prova", call=call, split_tokens=10 ** 6)
    sent = call.asked[0][-1].content
    assert "Primo paragrafo della nota inventata." in sent and "Secondo paragrafo" not in sent and WC.REDUCED in sent
    rec = _ev(vlogged, WC.EVENT)[-1]
    assert rec["step"] == "act" and [c["what"] for c in rec["cuts"]] == [WC.CUT_ACT_NOTE]
    assert rec["why"] == WC.WHY_TRIMMED


def test_the_act_refused_for_length_retries_with_the_note_out(monkeypatch, vlogged):
    whole = Seq("## Motivi\n\nTesto.")
    AD.write_act(dict(BRIEF), "Atto di prova", call=whole, split_tokens=10 ** 6)
    m = WC.measure_messages(whole.asked[0])
    monkeypatch.setenv("MODEL_CONTEXT_TOKENS", str(m + 10 + WC.reply_tokens(O.max_tokens()) + WC.margin()))
    call = Seq(BadRequestError(LENGTH_400), "## Motivi\n\nTesto.")
    got = AD.write_act(dict(BRIEF), "Atto di prova", call=call, split_tokens=10 ** 6)
    assert len(call.asked) == 2 and "nota inventata" not in call.asked[1][-1].content.split("Motivi:")[-1] or \
        WC.measure_messages(call.asked[1]) < m
    rec = _ev(vlogged, WC.EVENT)[-1]
    assert rec["retried"] and rec["why"] == WC.WHY_RETRIED and got["text"]


def test_the_act_under_its_budget_is_as_given(monkeypatch, vlogged):
    call = Seq("## Motivi\n\nTesto.")
    AD.write_act(dict(BRIEF), "Atto di prova", call=call, split_tokens=10 ** 6)
    assert ACT_NOTE in call.asked[0][-1].content
    rec = _ev(vlogged, WC.EVENT)[-1]
    assert rec["cuts"] == [] and rec["why"] == WC.WHY_FITS and not rec["retried"]


# --- Repair 2: NOTE_LEAD_AS_DEFENCE -----------------------------------------------------------------------------------

ACCUSED = {"side": "difesa", "settled_charge": "646 c.p.", "frame": {},
           "distinction": {"lead_from": {"640 c.p.": {"note": "inv", "branch": "artifizi"}}}}
FIXED = {"id": "C1", "article": "646 c.p.", "fixed": True, "why": ""}


def _cands(*rows):
    return [{"id": f"C{i}", "article": a, "rubrica": "", "grade": 3, "road": "r", **kw}
            for i, (a, kw) in enumerate(rows, 1)]


CANDS = _cands(("646 c.p.", {}), ("640 c.p.", {"note_lead": True, "note_branch_lead": True}), ("624 c.p.", {}))


def _roles(items, cands=CANDS):
    return LS.check_roles(items, cands, [], charge_id="C1", fixed_id="C1")


@pytest.fixture
def defence(monkeypatch):
    monkeypatch.setenv("NOTE_LEAD_AS_DEFENCE", "true")


def test_the_switches_default_off():
    assert not DN.lead_as_defence_on() and not DN.bound_needs_held()
    assert (DN.DEFENCE_FLAG, DN.NEEDS_HELD_FLAG) == ("NOTE_LEAD_AS_DEFENCE", "NOTE_BOUND_NEEDS_HELD")


def test_an_accused_a_fixed_charge_a_lighter_lead_is_the_defence_line(defence, vlogged):
    got = _roles([{"id": "C2", "ruolo": "linea", "perche": "artifizi e raggiri"}])
    assert [(r["id"], r["ruolo"]) for r in got["roles"]] == [("C1", "linea"), ("C2", "subordinata")]
    got = LS.lead_as_defence(ACCUSED, got, CANDS, FIXED)
    analysis = LS.analysis_from_roles(ACCUSED, got, CANDS, [])
    from src.rag.analysis_step import DEFENCE_LINE
    assert analysis["linea_principale"]["articolo"] == "646 c.p."                    # the accusation's thesis
    assert analysis[DEFENCE_LINE]["articolo"] == "640 c.p." and analysis["linea_subordinata"] is None
    rec = _ev(vlogged, LS.LEAD_AS_DEFENCE_EVENT)
    assert rec == [{"charge": "646 c.p.", "article": "640 c.p.", "note": "inv", "branch": "artifizi", "id": "C2",
                    "was": "subordinata"}]
    verified = {"status": "ok", "penal": True, "analysis": analysis}
    assert MU.client_line(verified) == ("640 c.p.", MU.LINE_HOW_DEFENCE)             # WRITER_LINE_HOLDS's line
    print("NOTE_LEAD_AS_DEFENCE", json.dumps(rec[0], ensure_ascii=False))


def test_a_general_part_defence_gives_way_named_in_the_log(defence, vlogged):
    defences = [{"id": "D1", "article": "52 c.p.", "rubrica": ""}]
    got = LS.check_roles([{"id": "C1", "ruolo": "linea", "perche": ""}, {"id": "D1", "ruolo": "linea difensiva",
                                                                         "perche": "x"}],
                         CANDS, [], defences, charge_id="C1", fixed_id="C1")
    got = LS.lead_as_defence(ACCUSED, got, CANDS, FIXED)
    assert [r["id"] for r in got["roles"] if r["ruolo"] == LS.DIFENSIVA] == ["C2"]
    assert _ev(vlogged, LS.LEAD_AS_DEFENCE_EVENT)[0]["displaced"] == ["D1"]


@pytest.mark.parametrize("why, inp, fixed, cands", [
    ("heavier", {**ACCUSED, "distinction": {"heavier": ["640 c.p."]}}, FIXED, CANDS),
    ("not an accused", {**ACCUSED, "side": "attore"}, FIXED, CANDS),
    ("no fixed charge", ACCUSED, {**FIXED, "fixed": False, "why": "hypothesis"}, CANDS),
    ("no fixed charge at all", ACCUSED, {}, CANDS),
    ("the charge itself", ACCUSED, FIXED, _cands(("646 c.p.", {"note_lead": True}))),
    ("a charged article", ACCUSED, {**FIXED, "charged_ids": ["C2"]}, CANDS),
    ("not an offence", ACCUSED, FIXED, _cands(("646 c.p.", {}), ("2043 c.c.", {"note_lead": True}))),
    ("no note lead", ACCUSED, FIXED, _cands(("646 c.p.", {}), ("640 c.p.", {}))),
])
def test_otherwise_as_today(defence, vlogged, why, inp, fixed, cands):
    got = _roles([{"id": "C1", "ruolo": "linea", "perche": ""}], cands)
    assert LS.lead_as_defence(inp, got, cands, fixed) is got, why
    assert not _ev(vlogged, LS.LEAD_AS_DEFENCE_EVENT)


def test_a_heavier_lead_is_never_offered_as_today():
    assert LS.lead_rule({"article": "640 c.p."}, {}, heavier=["640 c.p."]) == LS.LEAD_RULE_HEAVIER


def test_the_bound_lead_when_no_chosen_or_note_lead(defence, vlogged):
    cands = _cands(("646 c.p.", {}), ("629 c.p.", {"note_bound": True}), ("640 c.p.", {"note_bound": True}))
    inp = {**ACCUSED, "distinction": {"bound": ["640 c.p.", "629 c.p."],
                                      "lead_from": {"640 c.p.": {"note": "b", "branch": "r1"}}}}
    got = LS.lead_as_defence(inp, _roles([{"id": "C1", "ruolo": "linea", "perche": ""}], cands), cands, FIXED)
    assert [r["article"] for r in got["roles"] if r["ruolo"] == LS.DIFENSIVA] == ["640 c.p."]


def test_switch_off_as_56(vlogged):
    got = _roles([{"id": "C2", "ruolo": "linea", "perche": "p"}])
    assert LS.lead_as_defence(ACCUSED, got, CANDS, FIXED) is got and not _ev(vlogged, LS.LEAD_AS_DEFENCE_EVENT)


def test_the_lead_s_note_and_branch(monkeypatch):
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    note = cnote("inv", leads=("640 c.p.", "646 c.p."))
    plain = {**cnote("piano"), "lead": ["624 c.p."]}
    plain.pop("branches")
    assert [b["id"] for b in DN.branches_of(note)] == ["r0", "r1"]
    branched = {"per_note": {"inv": {"chosen": "r0"}}}
    assert DN.lead_origin([note, plain], branched, "640 c.p.") == {"note": "inv", "branch": "r0"}
    assert DN.lead_origin([note, plain], branched, "624 c.p.") == {"note": "piano", "branch": None}
    assert DN.lead_origin([note, plain], {}, "646 c.p.", bound_note="inv") == {"note": "inv", "branch": "r1"}
    assert DN.lead_origin([note, plain], {}, "999 c.p.") == {}


def test_apply_hands_the_origins_only_with_the_switch(bound, monkeypatch):  # noqa: F811
    second = cnote("secondo", met=(0,), leads=("932 c.c.", "905 c.c."))
    state, inp = bound([second])
    assert "lead_from" not in inp["distinction"]
    monkeypatch.setenv("NOTE_LEAD_AS_DEFENCE", "true")
    state, inp = bound([second])
    assert inp["distinction"]["lead_from"] == {"932 c.c.": {"note": "secondo", "branch": "r0"}}
    assert inp["distinction"]["heavier"] == []


# --- Repair 3: NOTE_BOUND_NEEDS_HELD ----------------------------------------------------------------------------------

@pytest.fixture
def needs_held(monkeypatch):
    monkeypatch.setenv("NOTE_BOUND_NEEDS_HELD", "true")


def _two(lead):
    """«primo» unbound (no branch met), «piano» a note-level lead."""
    plain = {**cnote("piano"), "lead": [lead], "fetch": [lead]}
    plain.pop("branches")
    return [plain, cnote("primo", leads=("930 c.c.", "931 c.c."))]


def test_a_note_lead_not_held_the_other_note_bounds(bound, needs_held):  # noqa: F811
    state, inp = bound(_two("977 c.c."))                    # the corpus holds no 977 c.c.: not offered
    rec = state[DN.BOUND_KEY]
    assert rec["note"] == "primo" and rec["bound"] == ["930 c.c.", "931 c.c."]
    assert rec["settling_not_held"] == ["977 c.c."] and inp["distinction"]["bound"] == ["930 c.c.", "931 c.c."]
    assert DN.bound_line(state)["settling_not_held"] == ["977 c.c."]


def test_a_fixed_charge_keeping_the_chosen_branch_s_lead_lets_the_other_bound(bound, needs_held,  # noqa: F811
                                                                             monkeypatch):
    monkeypatch.setattr(LS, "fixed_charge", lambda inp, c: {"id": "C1", "article": "901 c.c.", "fixed": True})
    second = cnote("secondo", met=(0,), leads=("932 c.c.", "905 c.c."))
    state, inp = bound([cnote("primo", leads=("930 c.c.", "931 c.c.")), second])
    rec = state[DN.BOUND_KEY]
    assert rec["note"] == "primo" and rec["settling_not_held"] == ["932 c.c."]


def test_a_held_lead_wins_as_on_56(bound, needs_held):  # noqa: F811
    state, inp = bound(_two("905 c.c."))
    assert inp["distinction"]["lead"] == ["905 c.c."] and "bound" not in inp["distinction"]
    assert state[DN.BOUND_KEY]["note"] is None and "settling_not_held" not in state[DN.BOUND_KEY]


def test_switch_off_a_lead_not_held_still_wins_as_on_56(bound):  # noqa: F811
    state, inp = bound(_two("977 c.c."))
    assert state[DN.BOUND_KEY]["note"] is None and "bound" not in inp["distinction"]
    assert DN.BOUND_SETTLED.split(":")[0] in state[DN.BOUND_KEY]["why"]


# --- switches off: .56's modules, from git ----------------------------------------------------------------------------

def _module_56(tmp_path, name):
    src = subprocess.run(["git", "show", f"{REF_56}:src/rag/{name}.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    path = tmp_path / f"{name}_56.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"src.rag._{name}56_ref", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "src.rag"
    spec.loader.exec_module(mod)
    if name == "line_step":             # its data where today's module reads it
        mod.DATA_FILE, mod.DEFENCE_FILE = LS.DATA_FILE, LS.DEFENCE_FILE
    return mod


@pytest.mark.parametrize("notes_", ["two_unheld", "two_held", "chosen"])
def test_switches_off_apply_is_56_s(tmp_path, bound, monkeypatch, notes_):  # noqa: F811
    sets = {"two_unheld": _two("977 c.c."), "two_held": _two("905 c.c."),
            "chosen": [cnote("primo", leads=("930 c.c.", "931 c.c.")),
                       cnote("secondo", met=(0,), leads=("932 c.c.", "905 c.c."))]}
    old = _module_56(tmp_path, "distinction_notes")
    out = []
    for mod in (old, DN):
        monkeypatch.setattr(mod, "notes", lambda: [dict(n) for n in sets[notes_]])
        monkeypatch.setattr(mod, "_facts_call", DN._facts_call)
        monkeypatch.setattr(mod, "case_rito", lambda state: "civile")
        state = _cstate()
        inp = T55._civil()
        mod.apply(state, inp)
        state.pop(DN.EACH_RUN, None)
        out.append((json.dumps(state, sort_keys=True, default=str), json.dumps(inp, sort_keys=True, default=str)))
    assert out[0] == out[1]


def test_switch_off_the_line_step_s_roles_are_56_s(tmp_path):
    old = _module_56(tmp_path, "line_step")
    for items in ([{"id": "C2", "ruolo": "linea", "perche": "p"}], [{"id": "C1", "ruolo": "linea", "perche": ""}]):
        a = LS.check_roles(items, CANDS, [], charge_id="C1", fixed_id="C1")
        b = old.check_roles(items, CANDS, [], charge_id="C1", fixed_id="C1")
        assert LS.analysis_from_roles(ACCUSED, LS.lead_as_defence(ACCUSED, a, CANDS, FIXED), CANDS, []) == \
            old.analysis_from_roles(ACCUSED, b, CANDS, [])


# --- docs -------------------------------------------------------------------------------------------------------------

def test_the_flags_the_settings_the_limits_and_the_copy():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    for row in ("| `NOTE_LEAD_AS_DEFENCE` | false |", "| `NOTE_BOUND_NEEDS_HELD` | false |",
                "| `WRITER_CONTEXT_MARGIN` | 600 |", "| `WRITER_CHARS_PER_TOKEN` | 2.5 |"):
        assert row in flags
    assert "79.19.40.57" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for name in ("REDUCED", "CUT_GRADE2", "CUT_LINE", "CUT_NOTE", "WHY_FELL_BACK", "HOW_MEASURED"):
        assert f"writer_context.{name}" in copy
