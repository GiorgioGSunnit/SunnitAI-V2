"""79.19.38 addendum (Flav, 4 Dec 2026) -- B1, the read made twice, on 79.19.38:

  (1) the agreement on the readings' own hypotheses -- the articles their own names designate (posture.named_articles:
      a rubricated name or an institution whose content stems the record's rubrica holds), never what the search
      brought for their words by another channel --, the element scoring after, among the articles both name;
  (2) the institutions both readings name searched first, then the rest of the union, the cap unchanged;
  (3) one reading timing out (or failing) -- the other counts as a single reading, deciding as before READ_TWICE.

Synthetic fixtures only (invented parties and facts); no model, no graph.
"""

import os
import sys
import threading
import time
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pytest  # noqa: E402

from src.rag import case_read, posture  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
import test_v79_10_5 as T105  # noqa: E402
import test_v79_19_38 as T38  # noqa: E402


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(flow, "_log", lambda event, data: got.append((event, data)))
    return got


def _pair_log(events):
    return next(d for e, d in events if e == "first_read_pair")


# --- (1) the agreement on the readings' own hypotheses, the scoring after ---------------------------------------------------

def test_a_hypothesis_names_the_records_its_own_names_designate():
    records = {"624 c.p.": {"rubrica": "Furto"}, "646 c.p.": {"rubrica": "Appropriazione indebita"},
               "624-bis c.p.": {"rubrica": "Furto in abitazione e furto con strappo"},
               "1218 c.c.": {"rubrica": "Responsabilità del debitore"}}
    assert posture.named_articles(T38.THEFT, records) == ["624 c.p."]              # its own rubrica first, alone
    burglary = {"line": "principale", "claim": "x", "institutions": [], "rubricated": ["Furto in abitazione"]}
    assert posture.named_articles(burglary, records) == ["624-bis c.p."]             # none equal: the one holding it
    assert posture.named_articles(T38.MISAPPROPRIATION, records) == ["646 c.p."]
    # a name of generic stems only names nothing («Responsabilità» never designates 1218 c.c.)
    generic = {"line": "principale", "claim": "x", "institutions": ["responsabilità"], "rubricated": ["Responsabilità"]}
    assert posture.named_articles(generic, records, ["1218 c.c."]) == []
    pleaded = {"line": "controparte", "claim": "", "institutions": []}       # read_hypotheses' pleaded claim
    assert posture.named_articles(pleaded, records, ["646 c.p.", "999 c.p."]) == ["646 c.p."]


def test_the_search_bringing_the_other_offence_for_a_reading_s_words_is_no_agreement(monkeypatch, events):
    # the lent car: «furto» brought 646 c.p. too (its rubrica channel) -- on 79.19.38 the scoring then picked 646 for
    # both readings and they «agreed»; their own names designate 624 and 646: apart
    state = T38._state(monkeypatch, case_read.pair(T38._read(T38.THEFT), T38._read(T38.MISAPPROPRIATION)))
    state["rows"].append(T105._row("646", "c.p.", "furto", "Appropriazione indebita"))
    posture.mark_sides(state, T105.IMPUTATO)
    assert state["charge"] == {"article": "", "rule": posture.READ_DISAGREE_RULE, "readings": ["624 c.p.", "646 c.p."]}
    log = _pair_log(events)
    assert (log["agree"], log["agreed"], log["named"]) == (False, [], [["624 c.p."], ["646 c.p."]])
    assert log["charges"] == ["624 c.p.", "646 c.p."] and log["single"] is False


def test_two_readings_naming_both_offences_agree_and_the_scoring_picks_among_them(monkeypatch, events):
    one = T38._read(T38.THEFT, dict(T38.MISAPPROPRIATION, line="subordinata"))
    two = T38._read(T38.MISAPPROPRIATION, dict(T38.THEFT, line="subordinata"))
    state = T38._state(monkeypatch, case_read.pair(one, two))
    posture.mark_sides(state, T105.IMPUTATO)
    # both name 624 and 646; 646 holds two elements integrato, 624 one
    assert state["charge"] == {"article": "646 c.p.", "rule": "read_hypothesis"}
    log = _pair_log(events)
    assert log["agree"] is True and sorted(log["agreed"]) == ["624 c.p.", "646 c.p."] and log["decides"] is True
    assert next(d for e, d in events if e == "charge_rule")["scores"] == {"624 c.p.": [1, 0, 1], "646 c.p.": [2, 0, 2]}


def test_neither_reading_naming_an_article_is_no_charge(monkeypatch, events):
    vague = {"line": "principale", "claim": "Qualcosa è successo.", "institutions": ["illecito"], "rubricated": [],
             "party": "Marta Neri"}
    state = T38._state(monkeypatch, case_read.pair(T38._read(vague), T38._read(dict(vague, claim="Altro."))))
    posture.mark_sides(state, T105.IMPUTATO)
    assert state["charge"] == {"article": "", "rule": posture.NO_CHARGE_RULE}
    assert _pair_log(events)["named"] == [[], []]


# --- (2) the shared institutions searched first, the cap unchanged -----------------------------------------------------------

def test_the_institutions_both_readings_name_are_searched_first_the_cap_unchanged():
    def hyp(line, *names):
        return {"line": line, "claim": "c", "institutions": list(names), "rubricated": [], "party": "Marta Neri"}
    one = T38._read(hyp("principale", "a1", "a2", "a3", "a4", "a5"), hyp("subordinata", "comune"))
    two = T38._read(hyp("principale", "b1", "b2", "b3", "b4", "b5"), hyp("subordinata", "comune"))
    got = case_read.pair(one, two)
    names = [x["name"] for x in flow.read_institutions(got)]
    assert len(names) == flow.FIRST_READ_MAX == 8
    assert names == ["comune", "a1", "a2", "a3", "a4", "a5", "b1", "b2"]
    assert [x["name"] for x in flow.read_institutions(one)][-1] == "comune"      # a single read: its lines' order


# --- (3) one reading missing: the other a single read ------------------------------------------------------------------------

def test_one_reading_timing_out_leaves_the_other_a_single_read(monkeypatch, events):
    monkeypatch.setenv("READ_TWICE", "true")         # off by default since B2 (4 Dec)
    monkeypatch.setattr(case_read, "READ_SECONDS", 0.2)
    lock, calls = threading.Lock(), []

    def reader(text, request, lang):
        with lock:
            calls.append(1)
            n = len(calls)
        if n in (1, 3):
            time.sleep(0.6)                 # the first call and its retry (79.19.40.18): past the budget
        return T38._read(T38.MISAPPROPRIATION)
    got = case_read.start("caso", reader=reader).result()
    assert got["pair"]["single"] is True and got["pair"]["missing"] == "timeout"
    assert got["hypotheses"] == [T38.MISAPPROPRIATION]
    state = T38._state(monkeypatch, got)
    posture.mark_sides(state, T105.IMPUTATO)
    assert state["charge"] == {"article": "646 c.p.", "rule": "read_hypothesis"}
    assert _pair_log(events)["single"] is True


def test_one_reading_failing_leaves_the_other_a_single_read_too(monkeypatch):
    monkeypatch.setenv("READ_TWICE", "true")
    lock, calls = threading.Lock(), []

    def reader(text, request, lang):
        with lock:
            calls.append(1)
            n = len(calls)
        return {} if n == 1 else T38._read(T38.THEFT)
    got = case_read.start("caso", reader=reader).result()
    assert got["pair"]["single"] is True and got["pair"]["missing"] == "failed" and got["hypotheses"] == [T38.THEFT]


# --- a reading's claim article: never another typed contract than the frame's -----------------------------------------

DEFECTS = {"line": "principale", "claim": "L'impresa ha eseguito i lavori con vizi.",
           "institutions": ["vizi dell'opera"], "rubricated": ["Difformità e vizi dell'opera"], "party": "Rita Monti"}


def _appalto_state(monkeypatch, read, contract=True):
    monkeypatch.setattr(flow, "case_text", lambda s: "Rita Monti affida all'impresa la ristrutturazione; i lavori hanno vizi.")
    monkeypatch.setattr(posture, "alternative_rows", lambda s, rows=(): [])
    from src.rag import opinion_writer
    monkeypatch.setattr(opinion_writer, "contract_type", lambda s: {"type": "appalto", "name": "appalto",
                                                                     "article": "1655 c.c."} if contract else None)
    # «Difformità e vizi dell'opera» is the rubrica of 1667 (appalto) and of 2226 (contratto d'opera); 2226 holds more
    # elements integrato -- on the scoring alone it is the claim
    return {"read": read, "reserve": [],
            "rows": [T105._row("2226", "c.c.", "vizi dell'opera", "Difformità e vizi dell'opera"),
                     T105._row("1667", "c.c.", "vizi dell'opera", "Difformità e vizi dell'opera")],
            "records": {"1667 c.c.": {"rubrica": "Difformità e vizi dell'opera",
                                      "requisites": [T105._req(1, "l'opera presenta difformità o vizi")]},
                        "2226 c.c.": {"rubrica": "Difformità e vizi dell'opera",
                                      "requisites": [T105._req(2, "l'opera presenta difformità o vizi"),
                                                     T105._req(3, "il committente denuncia i vizi")]}}}


def test_two_readings_agreeing_settle_the_claim_of_the_frame_s_contract_never_another(monkeypatch, events):
    read = case_read.pair(T38._read(DEFECTS), T38._read(dict(DEFECTS, claim="Le opere sono difformi.")))
    state = _appalto_state(monkeypatch, read)
    posture.mark_sides(state, T105.ATTORE)
    assert state["charge"] == {"article": "1667 c.c.", "rule": "read_hypothesis"}
    log = _pair_log(events)
    assert log["agreed"] == ["1667 c.c."] and log["other_contract"] == ["2226 c.c."]
    assert next(d for e, d in events if e == "charge_rule")["other_contract"] == ["2226 c.c."]
    # no contract type the frame names: nothing refused, the scoring picks 2226 as before
    events.clear()
    state = _appalto_state(monkeypatch, read, contract=False)
    posture.mark_sides(state, T105.ATTORE)
    assert state["charge"]["article"] == "2226 c.c." and _pair_log(events)["other_contract"] == []


def test_a_single_read_never_settles_another_typed_contract_either(monkeypatch, events):
    state = _appalto_state(monkeypatch, T38._read(DEFECTS))          # unpaired: the search's hits, as before
    posture.mark_sides(state, T105.ATTORE)
    assert state["charge"] == {"article": "1667 c.c.", "rule": "read_hypothesis"}
    assert next(d for e, d in events if e == "charge_rule")["other_contract"] == ["2226 c.c."]
