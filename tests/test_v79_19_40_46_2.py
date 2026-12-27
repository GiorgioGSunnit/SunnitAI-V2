"""79.19.40.46.2 -- three items on 79.19.40.46.1. Part 1: the passage call (PASSAGE_BY_NUMBERS) carries «verso» and
«pertinenza», used as the linking call's. Part 2: a passage chosen once per answer. Part 3: the computed part builds
nothing on a guess (STATED_ONLY). Synthetic fixtures only: invented rulings, invented names, no real matter, no model,
no graph."""

import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pytest  # noqa: E402

import passage46_inputs as PI  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import lawyer_method as LM  # noqa: E402
from src.rag import posture as P  # noqa: E402
from src.rag import render_computed as R  # noqa: E402
from src.rag import rulings  # noqa: E402

# a principle on R1 both calls can quote: a rule verb («sussistono») and the element's nouns
RULE = ("Ai fini della truffa, gli artifici o raggiri sussistono anche quando il venditore tace un vizio essenziale "
        "della cosa venduta.")
TEXT3 = "Il ricorso va pertanto rigettato e le spese seguono la soccombenza. " + RULE


def _three():
    return PI.Session({("CP", "640"): [PI.ruling(i) for i in (1, 2, 3)]}, {f"S{i}": TEXT3 for i in (1, 2, 3)})


VERSI = ("a favore", "a favore", "contro")


@pytest.fixture
def rlog(monkeypatch):
    seen = []
    monkeypatch.setattr(rulings, "_log", lambda event, data, ms=None: seen.append((event, data)))
    return seen


def _numbers_call(versi=VERSI, pertinenze=(2, 2, 2)):
    seen = []
    pid = "P" + str(rulings.numbered_sentences(TEXT3, "640 c.p.").index(RULE) + 1)

    def call(messages, max_tokens):
        seen.append(messages)
        n = messages[1].content.count("PRONUNCIA [D")
        return {f"D{k}": {"frase": pid, "elemento": "R1", "perche": "x", "pertinenza": pertinenze[k - 1],
                          "verso": versi[k - 1]} for k in range(1, n + 1)}
    return call, seen


def _link_call(versi=VERSI):
    def call(messages, max_tokens):
        return {f"P{i}": {"frase": f"P{i}.1", "elemento": "R1", "pertinenza": 2, "verso": versi[i - 1]}
                for i in range(1, 4)}
    return call


# --- Part 1: «verso» and «pertinenza» ---------------------------------------------------------------------------------------------

def test_1_the_orientation_is_the_linking_call_s_for_the_same_three(monkeypatch, rlog):
    linked = rulings.build(PI.ctx(), PI.ROWS, _three(), call=_link_call())
    monkeypatch.setenv("PASSAGE_BY_NUMBERS", "true")
    call, seen = _numbers_call()
    numbered = rulings.build(PI.ctx(), PI.ROWS, _three(), call=call)
    assert len(seen) == 1 and "\"verso\"" in seen[0][0].content and "\"pertinenza\"" in seen[0][0].content
    assert [r["passage"] for r in numbered["kept"]] == [RULE] * 3
    on, off = numbered["orientations"], linked["orientations"]
    assert on == off and on[0]["status"] == "prevalente" and (on[0]["for"], on[0]["against"]) == (2, 1)
    assert rulings.orientation_line(on[0]) == rulings.orientation_line(off[0])
    assert "elemento integrato (2 pronunce su 3)" in rulings.orientation_line(on[0])
    numbers = next(d for e, d in rlog if e == "passage_by_numbers")
    assert numbers["verso"] == {"a favore": 2, "contro": 1, "neutro": 0} and numbers["unrelated"] == 0


def test_1_a_pertinenza_that_drops_it_today_drops_it(monkeypatch, rlog):
    monkeypatch.setenv("PASSAGE_BY_NUMBERS", "true")
    call, _ = _numbers_call(pertinenze=(2, 0, 2))
    record = rulings.build(PI.ctx(), PI.ROWS, _three(), call=call)
    assert len(record["kept"]) == 2 and len(record["log"]["dropped_unrelated"]) == 1
    numbers = next(d for e, d in rlog if e == "passage_by_numbers")
    assert numbers["unrelated"] == 1


@pytest.mark.parametrize("given, pertinenza, verso", [({"pertinenza": "7", "verso": "Contro"}, 2, "contro"),
                                                       ({"pertinenza": "molta", "verso": "forse"}, None, "neutro"),
                                                       ({"pertinenza": -1}, 0, "neutro")])
def test_1_values_out_of_the_schema_as_the_linking_call_reads_them(given, pertinenza, verso):
    r = {"numbered": ["Una frase della motivazione abbastanza lunga da essere numerata."], "elements": [{"id": "R1"}]}
    counts = {"picked": 0, "null": 0, "bad_id": 0, "bad_element": 0}
    rulings.passage_reply(r, {"frase": "P1", "elemento": "R1", **given}, counts)
    linked = [{"article": "640 c.p.", "candidates": r["numbered"], "elements": [{"id": "R1", "text": "x"}]}]
    rulings.link(linked, call=lambda m, t: {"P1": {"frase": "", **given}})
    assert (r["pertinenza"], r["verso"]) == (pertinenza, verso) == (linked[0]["pertinenza"], linked[0]["verso"])


# --- Part 2: once per answer -----------------------------------------------------------------------------------------------------

def test_2_the_same_record_twice_the_second_build_makes_no_call(monkeypatch, rlog):
    monkeypatch.setenv("PASSAGE_BY_NUMBERS", "true")
    cache = {}
    call, seen = _numbers_call()
    first = rulings.build({**PI.ctx(), "passage_cache": cache}, PI.ROWS, _three(), call=call)
    assert len(seen) == 1 and len(cache) == 3
    rlog.clear()
    second = rulings.build({**PI.ctx(), "passage_cache": cache}, PI.ROWS, _three(), call=call)
    assert len(seen) == 1                                        # no call
    numbers = next(d for e, d in rlog if e == "passage_by_numbers")
    assert numbers["reused"] == numbers["rulings"] == 3 and numbers["calls"] == 0
    assert second["kept"] == first["kept"] and second["orientations"] == first["orientations"]


def test_2_a_changed_sentence_of_the_case_asks_again(monkeypatch, rlog):
    monkeypatch.setenv("PASSAGE_BY_NUMBERS", "true")
    cache = {}
    call, seen = _numbers_call()
    rulings.build({**PI.ctx(), "passage_cache": cache}, PI.ROWS, _three(), call=call)
    ctx = PI.ctx()
    ctx["sentences"][1] = {**ctx["sentences"][1], "text": "Alfa ha detto a Beta che il motore era nuovo."}
    rulings.build({**ctx, "passage_cache": cache}, PI.ROWS, _three(), call=call)
    assert len(seen) == 2
    rlog.clear()
    ctx = {**PI.ctx(), "asked": ["Beta può chiedere i danni?"], "passage_cache": cache}      # a changed question too
    rulings.build(ctx, PI.ROWS, _three(), call=call)
    assert len(seen) == 3


def test_2_a_ruling_not_seen_before_is_asked_alone(monkeypatch, rlog):
    monkeypatch.setenv("PASSAGE_BY_NUMBERS", "true")
    cache = {}
    call, seen = _numbers_call()
    one = PI.Session({("CP", "640"): [PI.ruling(1)]}, {"S1": TEXT3})
    rulings.build({**PI.ctx(), "passage_cache": cache}, PI.ROWS, one, call=call)
    rulings.build({**PI.ctx(), "passage_cache": cache}, PI.ROWS, _three(), call=call)
    assert len(seen) == 2 and seen[1][1].content.count("PRONUNCIA [D") == 2
    numbers = [d for e, d in rlog if e == "passage_by_numbers"][-1]
    assert numbers["reused"] == 1


def test_2_the_cache_is_the_answer_s(monkeypatch):
    monkeypatch.setenv("PASSAGE_BY_NUMBERS", "true")
    state = {"sentences": [], "intake": {}}
    ctx_a, ctx_b = {}, {}
    flow.passage_ctx(ctx_a, state)
    flow.passage_ctx(ctx_b, state)
    assert ctx_a["passage_cache"] is ctx_b["passage_cache"] is state[flow.PASSAGE_CACHE_KEY]
    src = (HERE.parent / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    body = src[src.index("def _answer_prepare("):]      # .69: _write_answer's first half
    assert "state.pop(PASSAGE_CACHE_KEY, None)" in body[:body.index("\ndef ")]       # cleared at each answer's start


def test_2_switch_off_no_cache(rlog):
    rulings.build({**PI.ctx(), "passage_cache": {}}, PI.ROWS, _three(), call=_link_call())
    assert not any(e == "passage_by_numbers" for e, _ in rlog)


# --- Part 3: the computed part builds nothing on a guess -------------------------------------------------------------------------

PENAL = {"rito": "penale", "family": "penale", "intake_rito": "penale", "role": "imputato", "stage": "indagini"}
FRAUD_ROW = {"_article": ("640", "c.p."), "_proc": {"pena": "reclusione da sei mesi a tre anni e multa da euro 51 a "
                                                            "euro 1.032"},
             "s": {"plain_text": "Chiunque, con artifizi o raggiri, inducendo taluno in errore, procura a sé o ad altri "
                                 "un ingiusto profitto con altrui danno, è punito.", "titolo_articolo": "Truffa"}}
THEFT_ROW = {"_article": ("646", "c.p."), "_proc": {"pena": "reclusione da due a cinque anni e multa da euro 1.000 a "
                                                            "euro 3.000"},
             "s": {"plain_text": "Chiunque, per procurare a sé o ad altri un ingiusto profitto, si appropria del denaro "
                                 "o della cosa mobile altrui, è punito.", "titolo_articolo": "Appropriazione indebita"}}
ROWS = [FRAUD_ROW, THEFT_ROW]


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(flow, "_log", lambda event, data, *a, **k: got.append((event, data)))
    monkeypatch.setattr(LM, "circumstance_candidates", lambda *a, **k: [])
    return got


def _verified(lead):
    return {"analysis": {"linea_principale": {"articolo": lead}}}


def _state(stated=False):
    """The first reading's guess, 646 c.p., marked charged (not named in the case); with stated, 640 c.p. named."""
    records = {"646 c.p.": {"rubrica": "Appropriazione indebita", "charged": 1, "side": "threat",
                            "requisites": [{"id": "R1", "text": "appropriazione", "status": "provato"}]},
               "640 c.p.": {"rubrica": "Truffa", "side": "weapon"}}
    if stated:
        records["640 c.p."] = {"rubrica": "Truffa", "charged": 2, "side": "threat", "side_why": P.NAMED_WHY,
                               "requisites": [{"id": "R2", "text": "raggiri", "status": "provato"}]}
    return {"records": records, "posture": dict(PENAL), "text": "Alfa vende a Beta un'auto difettosa.", "rites": []}


OFFENCES = [("646", "Appropriazione indebita"), ("640", "Truffa")]


def test_3_a_guess_and_a_different_cp_lead_the_lead_s_figures_the_guess_not_listed(monkeypatch, events):
    monkeypatch.setenv("STATED_ONLY", "true")
    got = flow.procedure_on_lead(_state(), _verified("640 c.p."), PENAL, ROWS, OFFENCES)
    assert got["lead"]["article"] == "640 c.p." and got["lead"]["source"] == "lead"
    assert all(r["charge"] == "640 c.p." for r in got["rites"]) and got["rites"][0]["pena"].startswith("reclusione da sei")
    assert got["offences"] == [("640", "Truffa")]                                   # no «646» under «Procedibilità»
    monkeypatch.setenv("STATED_ONLY", "false")
    off = flow.procedure_on_lead(_state(), _verified("640 c.p."), PENAL, ROWS, OFFENCES)
    assert ("646", "Appropriazione indebita") in off["offences"]                    # as on .46.1


@pytest.mark.parametrize("lead", ["110 c.p.", "2043 c.c."])
def test_3_a_guess_and_a_lead_with_no_figures_no_pena_no_rites_the_line(monkeypatch, events, lead):
    """A lead that is no offence (flow.lead_offence False): on .46.1 the block was worked out on the guess."""
    monkeypatch.setenv("STATED_ONLY", "true")
    state = _state()
    assert not flow.lead_offence(lead, PENAL)
    assert flow.exposure_sources(state, _verified(lead), PENAL)[flow.EXPOSURE_HYPOTHESIS] == []
    assert flow.charge_rites(state, PENAL, ROWS) == []
    assert next(d for e, d in events if e == "charge_rites") == {"skipped": "ipotesi", "guess": ["646 c.p."]}
    assert flow.procedure_on_lead(state, _verified(lead), PENAL, ROWS, OFFENCES) is None
    assert flow.lead_without_figures(state, _verified(lead), PENAL, [], None, "") == lead
    assert state["no_lead_exposure"] == {"why": flow.NO_FIGURES_WHY, "lead": lead}
    text = R.render({"no_lead_exposure": True, "posture": PENAL})
    assert R.NO_LEAD_LINE in text
    # .46.1: the guess's figures
    monkeypatch.setenv("STATED_ONLY", "false")
    state = _state()
    rites = flow.charge_rites(state, PENAL, ROWS)
    assert rites and rites[0]["charge"] == "646 c.p."
    got = flow.procedure_on_lead(state, _verified(lead), PENAL, ROWS, OFFENCES)
    assert got["lead"] == {"article": "646 c.p.", "rubrica": "Appropriazione indebita", "source": "hypothesis"}
    assert flow.lead_without_figures(state, _verified(lead), PENAL, [], None, "") is None


def test_3_a_special_law_offence_lead_is_already_the_lead_s_unchanged(monkeypatch, events):
    """flow.lead_offence takes a special law's offence (special_offence): the block is worked out on the lead itself
    with or without the switch -- the guess is never read for it."""
    lead = "73 d.P.R. 309/1990"
    assert flow.lead_offence(lead, PENAL)
    got = {}
    for value in ("false", "true"):
        monkeypatch.setenv("STATED_ONLY", value)
        got[value] = flow.procedure_on_lead(_state(), _verified(lead), PENAL, ROWS, OFFENCES)
        assert got[value]["lead"]["article"] == lead and all(r["charge"] == lead for r in got[value]["rites"])
    assert ("646", "Appropriazione indebita") in got["false"]["offences"]
    assert ("646", "Appropriazione indebita") not in got["true"]["offences"]          # the guess not listed


def test_3_a_stated_charge_as_on_44(monkeypatch, events):
    on = {}
    for value in ("false", "true"):
        monkeypatch.setenv("STATED_ONLY", value)
        events.clear()
        state = _state(stated=True)
        on[value] = (flow.procedure_on_lead(state, _verified("646 c.p."), PENAL, ROWS, OFFENCES),
                     [d["source"] for e, d in events if e == "procedure_exposure"],
                     flow.lead_without_figures(state, _verified("646 c.p."), PENAL, [], None, ""))
    assert on["true"] == on["false"] == (None, ["stated"], None)
    monkeypatch.setenv("STATED_ONLY", "true")
    rites = flow.charge_rites(_state(stated=True), PENAL, ROWS)
    assert rites and all(r["charge"] == "640 c.p." for r in rites)              # the stated charge, never the guess


def test_3_block_offences_counts_only_what_is_stated(monkeypatch, events):
    from src.rag import line_step
    monkeypatch.setattr(line_step, "list_order", lambda: False)
    assert flow.block_offences(_state(), _verified("640 c.p."), PENAL, OFFENCES) is None        # off: as .46.1
    monkeypatch.setenv("STATED_ONLY", "true")
    assert flow.block_offences(_state(), _verified("640 c.p."), PENAL, OFFENCES) == [("640", "Truffa")]
    monkeypatch.setattr(line_step, "list_order", lambda: True)
    assert flow.block_offences(_state(), _verified("640 c.p."), PENAL, OFFENCES) == [("640", "Truffa")]
    assert flow.block_offences(_state(stated=True), _verified("646 c.p."), PENAL, OFFENCES) is None   # both kept
