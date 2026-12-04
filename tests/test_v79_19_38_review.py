"""Review of 79.19.38 (Antonelo, 4 Dec 2026, evening) -- on c88334b; row 182 of strategy_review_v791938_4dec.md:

  182  rulings.link asks once more about the rulings that have candidate sentences and were given none (no «frase»,
       or no entry in the reply): one second call with those rulings alone and the same instructions; a sentence the
       second look names is applied as the first's would be, one it does not name leaves the first look's verdict
       (the «unrelated» drop of rulings.build included); never a third call; rulings.LINK_SECOND_LOOK False is the
       one call of before.

Synthetic fixtures only (test_v78's graph and model stand-ins); no model, no graph.
"""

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

from src.rag import rulings  # noqa: E402
import test_v78 as T78  # noqa: E402

NAMED = {"frase": "P1.1", "elemento": "R2", "pertinenza": 2, "verso": "a favore"}
NONE = {"frase": "", "elemento": "", "pertinenza": 0, "verso": "neutro"}


def _replies(*replies):
    """A model stand-in answering its calls in order ({} past the last); the user messages it received."""
    seen = []

    def call(messages, max_tokens):
        seen.append(messages[1].content)
        got = replies[len(seen) - 1] if len(seen) <= len(replies) else {}
        if isinstance(got, Exception):
            raise got
        return got
    return call, seen


def _two(second_text=T78.TEXT):
    return T78.Session({("CP", "584"): [T78._ruling(1), T78._ruling(2)]}, {"S1": T78.TEXT, "S2": second_text})


def _build(call):
    return rulings.build(T78._ctx(), T78.ROWS, _two(), call=call)


def test_a_ruling_left_with_no_sentence_is_asked_once_more_and_kept():
    call, seen = _replies({"P1": NAMED, "P2": NONE}, {"P1": NAMED})
    record = _build(call)
    assert len(seen) == 2 and seen[0].count("PRONUNCIA [") == 2
    assert seen[1].count("PRONUNCIA [") == 1 and "[P1.1]" in seen[1] and "[P2" not in seen[1]     # that ruling alone
    assert [r["passage"] for r in record["kept"]] == [T78.PASSAGE, T78.PASSAGE]
    assert record["log"]["dropped_unrelated"] == []
    look = record["log"]["link_call"]["second_look"]
    assert (look["asked"], look["recovered"], look["error"]) == (1, 1, "") and record["log"]["link_call"]["ok"]


def test_a_second_look_naming_none_leaves_the_first_look_s_verdict():
    call, seen = _replies({"P1": NAMED, "P2": NONE}, {"P1": NONE})
    record = _build(call)
    assert len(seen) == 2 and len(record["kept"]) == 1 and len(record["log"]["dropped_unrelated"]) == 1
    look = record["log"]["link_call"]["second_look"]
    assert (look["asked"], look["recovered"]) == (1, 0)


def test_a_ruling_the_first_reply_left_out_is_asked_again():
    call, seen = _replies({"P1": NAMED}, {"P1": NAMED})                  # no entry for P2: the reply stopped early
    record = _build(call)
    assert len(seen) == 2 and [r["passage"] for r in record["kept"]] == [T78.PASSAGE, T78.PASSAGE]


def test_no_second_call_when_every_ruling_with_sentences_got_one():
    call, seen = _replies(T78._all_for(2), {"P1": NAMED})
    record = _build(call)
    assert len(seen) == 1 and "second_look" not in record["log"]["link_call"]


def test_a_ruling_with_no_candidate_sentence_is_not_asked_again():
    call, seen = _replies({"P1": NAMED, "P2": NONE}, {"P1": NAMED})
    rulings.build(T78._ctx(), T78.ROWS, _two("Il ricorso va pertanto rigettato."), call=call)
    assert len(seen) == 1 and "(nessuna)" in seen[0]                     # nothing to name: one call, as before


def test_a_failed_second_call_changes_nothing():
    call, seen = _replies({"P1": NAMED, "P2": NONE}, RuntimeError("model down"))
    record = _build(call)
    assert len(seen) == 2 and len(record["kept"]) == 1 and len(record["log"]["dropped_unrelated"]) == 1
    look = record["log"]["link_call"]["second_look"]
    assert look["recovered"] == 0 and look["error"].startswith("RuntimeError") and record["log"]["link_call"]["ok"]


def test_an_empty_first_reply_asks_nothing_more():
    call, seen = _replies({}, {"P1": NAMED})
    record = _build(call)
    assert len(seen) == 1 and not record["log"]["link_call"]["ok"] and "second_look" not in record["log"]["link_call"]


def test_never_a_third_call():
    call, seen = _replies({"P1": NONE, "P2": NONE}, {"P1": NONE, "P2": NONE}, {"P1": NAMED, "P2": NAMED})
    record = _build(call)
    assert len(seen) == 2 and record["kept"] == [] and len(record["log"]["dropped_unrelated"]) == 2


def test_the_switch_off_is_the_one_call_of_before(monkeypatch):
    monkeypatch.setattr(rulings, "LINK_SECOND_LOOK", False)
    call, seen = _replies({"P1": NAMED, "P2": NONE}, {"P1": NAMED})
    record = _build(call)
    assert len(seen) == 1 and len(record["kept"]) == 1 and len(record["log"]["dropped_unrelated"]) == 1
    assert "second_look" not in record["log"]["link_call"]
