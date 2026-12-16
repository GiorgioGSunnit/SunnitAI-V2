"""79.19.40.32: (1) WRITER_MAX_WORDS (default 1200) -- the «Massimo 1.200 parole» of SYSTEM_ROW_112 printed as the number
set; (2) inside RULINGS_ON_LINES (default false): (a) the first N «sulla norma» taken after the rulings kept «sul caso»
are removed, (b) the check call's third answer «sulla norma» -- only the rulings that get it are given «sulla norma», no
extra call; each step's count logged per answer (rulings_on_rule_steps). Defaults: .31's messages. Synthetic fixtures
only (invented names, facts, passages and ruling numbers); no model, no graph.
"""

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

import pytest  # noqa: E402

import test_v79_19_33 as R33  # noqa: E402
import test_v79_19_40_30 as W30  # noqa: E402
from src.rag import opinion_writer as O, rulings, verbose_logger  # noqa: E402


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


# --- (1) the word limit ----------------------------------------------------------------------------------------------

def test_off_the_row_is_31_s(monkeypatch):
    monkeypatch.delenv("WRITER_MAX_WORDS", raising=False)
    assert O.max_words() == 1200 and O.words_limit() == "Massimo 1.200 parole."
    assert O.system_text(False) == O.SYSTEM and O.writer_parts(True) == O.SYSTEM_ROW_112
    assert O.SYSTEM_ROW_112.endswith("Massimo 1.200 parole.")


@pytest.mark.parametrize("value, printed", [("900", "Massimo 900 parole."), ("1500", "Massimo 1.500 parole."),
                                            (" 2000 ", "Massimo 2.000 parole."), ("molte", "Massimo 1.200 parole."),
                                            ("0", "Massimo 1.200 parole."), ("-3", "Massimo 1.200 parole.")])
def test_the_row_prints_the_number_set(monkeypatch, value, printed):
    monkeypatch.setenv("WRITER_MAX_WORDS", value)
    for text in (O.system_text(False), O.system_text(True, two_parts=True, questions=False), O.writer_parts(True)):
        assert printed in text and text.count(" parole.") == 1


def test_the_writer_s_call_gets_it(monkeypatch):
    monkeypatch.setenv("WRITER_MAX_WORDS", "1800")
    _, seen = W30._write(monkeypatch, "La servitù è sorta (art. 1062 c.c.).")
    assert "Massimo 1.800 parole." in seen["system"] and "1.200" not in seen["system"]


def test_with_the_sections_on_the_limit_is_still_the_setting(monkeypatch):
    monkeypatch.setenv("WRITER_SECTIONS", "true")
    monkeypatch.setenv("WRITER_MAX_WORDS", "2500")
    assert "Massimo 2.500 parole." in O.system_text(False)


# --- (2) the rulings «sulla norma» ------------------------------------------------------------------------------------

P1, P2, P3, P4 = ("La servitù per destinazione richiede opere visibili poste dal medesimo proprietario.",
                  "Le opere devono rivelare la destinazione di un fondo al servizio dell'altro.",
                  "La servitù apparente richiede opere permanenti destinate al suo esercizio.",
                  "Il condominio risponde dei danni da infiltrazioni.")
POOL = [{"id": "g1", "article": "1062 c.c.", "estremi": "Cass. civ., Sez. II, n. 7101/2025", "passage": P1},
        {"id": "g2", "article": "1062 c.c.", "estremi": "Cass. civ., Sez. II, n. 7102/2025", "passage": P2},
        {"id": "g3", "article": "1062 c.c.", "estremi": "Cass. civ., Sez. II, n. 7103/2025", "passage": P3},
        {"id": "g4", "article": "1062 c.c.", "estremi": "Cass. civ., Sez. II, n. 7104/2025", "passage": P4}]


def _record():
    return {"kept": [dict(POOL[0]), dict(POOL[1])], "orientations": [], "landmarks": {}, "log": {},
            "on_rule_pool": {"1062 c.c.": [dict(r) for r in POOL]}}


def _check(answers):
    seen = []

    def call(messages, max_tokens):
        seen.append(messages)
        return json.dumps([{"id": rid, "riguarda": a, "frase": "S2" if a == "sì" else None}
                           for rid, a in answers.items()])
    return call, seen


def test_off_the_check_is_31_s(monkeypatch):
    monkeypatch.delenv("RULINGS_ON_LINES", raising=False)
    call, seen = _check({"R1": "sì", "R2": "sulla norma", "R3": "sulla norma"})
    rec, log = rulings.check_against_case(_record(), R33.SENTENCES, call)
    assert seen[0][0].content == rulings.CHECK_SYSTEM and "[R3]" not in seen[0][1].content
    assert [d["why"] for d in log["dropped"]] == ["no"]          # a stray «sulla norma» reads «no», as before
    assert "on_rule_checked" not in rec and "on_rule_judged" not in log


def test_on_one_call_with_the_third_answer_and_the_pool(monkeypatch):
    monkeypatch.setenv("RULINGS_ON_LINES", "true")
    call, seen = _check({"R1": "sì", "R2": "sulla norma", "R3": "sulla norma", "R4": "sì"})
    rec, log = rulings.check_against_case(_record(), R33.SENTENCES, call)
    assert len(seen) == 1 and log["calls"] == 1 and seen[0][0].content == rulings.CHECK_SYSTEM_ON_RULE
    assert "[R3]" in seen[0][1].content and "[R4]" in seen[0][1].content       # the pool's g3, g4 judged too
    assert [r["id"] for r in rec["kept"]] == ["g1"]                             # a pool «sì» is never kept «sul caso»
    assert [d["why"] for d in log["dropped"]] == ["sulla norma"]
    assert rec["on_rule_checked"] and rec["on_rule_ok"] == [["g2", "1062 c.c."], ["g3", "1062 c.c."]]
    assert [x["answer"] for x in log["on_rule_judged"]] == ["sulla norma", "sì"] and log["on_rule_ok"] == 2
    assert len(log["kept"]) + len(log["dropped"]) == 2                          # the funnel counts the record's only


def test_on_rule_removes_the_kept_then_keeps_the_third_answer_then_takes_n(monkeypatch):
    monkeypatch.setenv("RULINGS_ON_LINES", "true")
    call, _ = _check({"R1": "sì", "R2": "no", "R3": "sulla norma", "R4": "sulla norma"})
    rec, _ = rulings.check_against_case(_record(), R33.SENTENCES, call)
    same = lambda a, b: a == b      # noqa: E731
    steps = []
    assert [r["id"] for r in rulings.on_rule(rec, "1062 c.c.", 1, same, steps)] == ["g3"]
    assert steps == [{"article": "1062 c.c.", "pool": 4, "after_kept": 3, "after_check": 2, "given": 1}]
    assert [r["id"] for r in rulings.on_rule(rec, "1062 c.c.", 3, same)] == ["g3", "g4"]


def test_a_failed_call_gives_nothing_on_the_rule(monkeypatch):
    monkeypatch.setenv("RULINGS_ON_LINES", "true")

    def down(messages, max_tokens):
        raise RuntimeError("check down")
    rec, log = rulings.check_against_case(_record(), R33.SENTENCES, down)
    assert rulings.on_rule(rec, "1062 c.c.", 3, lambda a, b: a == b) == [] and log["error"]


def test_the_writer_logs_each_step(monkeypatch, logged):
    monkeypatch.setenv("RULINGS_ON_LINES", "true")
    state = R33._state()
    call, _ = _check({"R1": "sì", "R2": "no", "R3": "sulla norma", "R4": "no"})
    state["rulings_record"] = rulings.check_against_case(_record(), R33.SENTENCES, call)[0]
    out, seen = W30._write(monkeypatch, "La servitù è sorta (art. 1062 c.c.).", state)
    assert out["rulings_on_rule"] == [POOL[2]["estremi"]]
    got = [d for e, d in logged if e == "rulings_on_rule_steps"][0]
    assert got["third_answer"] is True and got["per_line"] == 3
    assert (got["pool"], got["after_kept"], got["after_check"], got["given"]) == (4, 3, 1, 1)
    assert state["rulings_on_rule_steps"] == got


def test_the_two_checks_third_answers_are_merged():
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    assert 'record["on_rule_ok"] = list(before.get("on_rule_ok") or []) + list(after.get("on_rule_ok") or [])' in src
    assert 'merged["on_rule_judged"]' in src


def test_one_setting_documented_and_the_instruction_listed():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `WRITER_MAX_WORDS` |" in flags
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    assert "rulings.CHECK_SYSTEM_ON_RULE" in copy
