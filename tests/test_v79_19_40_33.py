"""79.19.40.33: (1) RULINGS_LINE_FIXED (default false) -- the line's articles get every ruling with a rule-chosen
sentence, whatever the linking call or the check answer, in a fixed order, capped by RULINGS_LINE_MAX, the model's
answer a heading only; cut for the context from the end, subordinates first, logged; (2) WRITER_LINE_MATCH (default
false) -- a draft whose main-line section does not argue the plan's «linea» written once more; (3) UNSOURCED_CASELAW
(default false) -- a sentence reporting case law with no ruling handed over removed whole. Defaults: .32. Synthetic
fixtures only (invented article texts, rulings, names); no model, no graph.
"""

import json
import os
import random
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

import test_v78 as T78  # noqa: E402
import test_v79_19_33 as R33  # noqa: E402
import test_v79_19_40_30 as W30  # noqa: E402
from src.rag import opinion_writer as O, rulings, verbose_logger  # noqa: E402

SWITCHES = ("RULINGS_LINE_FIXED", "RULINGS_LINE_MAX", "WRITER_LINE_MATCH", "UNSOURCED_CASELAW", "RULINGS_ON_LINES",
            "RULINGS_MUST_CITE", "MODEL_CONTEXT_TOKENS")


@pytest.fixture
def off(monkeypatch):
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


# --- (1) the line's rulings, fixed ------------------------------------------------------------------------------------

def _rows():
    return [T78._ruling(1, when="2025-06-01"), T78._ruling(3, section="U0", when="2024-01-01"),
            T78._ruling(4, when="2025-09-01"), T78._ruling(5, when="2025-06-01"), T78._ruling(6, when="2023-03-01")]


def _build(call):
    session = T78.Session({("CP", "584"): _rows()}, {f"S{i}": T78.TEXT for i in range(1, 7)})
    return rulings.build(T78._ctx(), T78.ROWS, session, call=call)


SAME = staticmethod(lambda a, b: a == b)


def _same(a, b):
    return a == b


def test_off_build_has_no_fixed_set(off):
    record = _build(T78._call(T78._all_for(6, pertinenza=1)))
    assert "line_pool" not in record
    off.setenv("RULINGS_LINE_FIXED", "true")
    on = _build(T78._call(T78._all_for(6, pertinenza=1)))
    assert {k: v for k, v in on.items() if k != "line_pool"} == record          # nothing else changes in the record


def test_the_order_is_sezioni_unite_then_newest_then_number(off):
    off.setenv("RULINGS_LINE_FIXED", "true")
    record = _build(T78._call(T78._all_for(6, pertinenza=1)))
    got = rulings.line_fixed_set(record, "584 c.p.", _same)
    assert [e["id"] for e in got["handed"]] == ["R3", "R4", "R1", "R5", "R6"]        # R1 and R5 same day: by number
    assert all(e["sentence"] for e in got["handed"]) and got["cut"] == []


def test_a_ruling_the_linking_call_calls_unrelated_is_handed_over(off):
    off.setenv("RULINGS_LINE_FIXED", "true")
    record = _build(T78._call(T78._all_for(6, pertinenza=0)))      # every ruling «unrelated» (pertinenza 0)
    assert record["kept"] == []
    got = rulings.line_fixed_set(record, "584 c.p.", _same)
    assert len(got["handed"]) == 5 and {e["heading"] for e in got["handed"]} == {rulings.ON_NORM}


def test_a_failed_linking_call_or_no_model_quote_hands_over_the_rule_chosen_sentence(off):
    off.setenv("RULINGS_LINE_FIXED", "true")

    def down(messages, max_tokens):
        raise RuntimeError("linking call down")
    record = _build(down)
    assert all(not r.get("passage") for r in record["kept"])
    got = rulings.line_fixed_set(record, "584 c.p.", _same)
    assert len(got["handed"]) == 5 and all(T78.PASSAGE.split(",")[0] in e["sentence"] for e in got["handed"])


def test_a_check_no_puts_it_under_the_norm_heading(off):
    off.setenv("RULINGS_LINE_FIXED", "true")
    record = _build(T78._call(T78._all_for(6, pertinenza=1)))
    ids = [r["id"] for r in record["kept"]]
    answers = [{"id": f"R{i}", "riguarda": "sì" if i == 1 else "no", "frase": "S1" if i == 1 else None}
               for i in range(1, len(ids) + 1)]
    checked, _ = rulings.check_against_case(record, [("S1", "Sempronio schiaffeggia Caio.")],
                                            lambda m, t: json.dumps(answers))
    got = {e["id"]: e for e in rulings.line_fixed_set(checked, "584 c.p.", _same)["handed"]}
    assert len(got) == 5
    assert got[ids[0]]["heading"] == rulings.ON_CASE and got[ids[0]]["frase"] == "S1"
    assert all(got[i]["heading"] == rulings.ON_NORM for i in ids[1:])


def test_the_cap_cuts_from_the_end_of_the_order(off):
    off.setenv("RULINGS_LINE_FIXED", "true")
    off.setenv("RULINGS_LINE_MAX", "2")
    record = _build(T78._call(T78._all_for(6, pertinenza=1)))
    got = rulings.line_fixed_set(record, "584 c.p.", _same)
    assert [e["id"] for e in got["handed"]] == ["R3", "R4"] and got["cut"] == ["R1", "R5", "R6"]
    assert rulings.line_max() == 2
    off.setenv("RULINGS_LINE_MAX", "nessuno")
    assert rulings.line_max() == 12


def _random_call(seed):
    rnd = random.Random(seed)

    def call(messages, max_tokens):
        return {f"P{i}": {"frase": rnd.choice([f"P{i}.1", f"P{i}.9"]), "elemento": "R2",       # the call's parsed answer
                          "pertinenza": rnd.choice([0, 1, 2]), "verso": "a favore"} for i in range(1, 7)}
    return call


def _random_check(seed):
    rnd = random.Random(seed)

    def call(messages, max_tokens):
        return json.dumps([{"id": f"R{i}", "riguarda": rnd.choice(["sì", "no"]), "frase": "S1"}
                           for i in range(1, 12)])
    return call


def test_two_runs_with_models_answering_differently_give_the_same_set(off):
    off.setenv("RULINGS_LINE_FIXED", "true")
    sigs, headings = set(), []
    for seed in range(6):
        record = _build(_random_call(seed))
        checked, _ = rulings.check_against_case(record, [("S1", "Sempronio schiaffeggia Caio.")], _random_check(seed))
        got = rulings.line_fixed_set(checked, "584 c.p.", _same)
        sigs.add(got["set_sig"])
        headings.append(tuple(e["heading"] for e in got["handed"]))
    assert len(sigs) == 1 and len(set(headings)) > 1          # the same list; only the headings differ


# --- (1) at the writer ------------------------------------------------------------------------------------------------

S_1062 = ("La servitù per destinazione richiede opere visibili e permanenti poste dal medesimo proprietario dei due "
          "fondi.")
S_1051 = "Il passaggio coattivo presuppone che il fondo sia circondato da fondi altrui senza uscita sulla via pubblica."


def _entry(i, article, sentence, su=False, when="2025-01-01"):
    return {"id": f"f{i}", "article": article, "estremi": f"Cass. civ., Sez. II, n. {7100 + i}/2025", "su": su,
            "date": when, "number": 7100 + i, "sentence": sentence, "in_map": False}


def _fixed_state(kept_case=True):
    state = R33._state()
    record = dict(state["rulings_record"])
    record["line_pool"] = {"1062 c.c.": [_entry(1, "1062 c.c.", S_1062, when="2024-05-01"),
                                         _entry(2, "1062 c.c.", S_1062 + " Le opere vanno provate.", su=True),
                                         _entry(3, "1062 c.c.", S_1062 + " Anche un vialetto basta.")],
                           "1051 c.c.": [_entry(4, "1051 c.c.", S_1051), _entry(5, "1051 c.c.", S_1051 + " Ancora.")]}
    others = [k for k in record["kept"] if k["article"] != "1062 c.c."]          # 1051's ruling stays as it was
    record["kept"] = others + ([{"id": "f1", "article": "1062 c.c.", "estremi": "Cass. civ., Sez. II, n. 7101/2025",
                                 "passage": "la citazione del modello", "frase": "S2"}] if kept_case else [])
    state["rulings_record"] = record
    return state


VERIFIED_SUB = {"analysis": {"linea_principale": {"articolo": "1062 c.c.", "stato": "verificata"},
                             "linea_subordinata": {"articolo": "1051 c.c.", "stato": "verificata"}}}


def _write(monkeypatch, prose, state, verified=None, replies=None):
    W30._material(monkeypatch)
    seen = []

    def call(messages, max_tokens):
        seen.append({"system": messages[0].content, "human": messages[-1].content})
        return replies[len(seen) - 1] if replies else prose
    out = O.write(state, verified or W30.VERIFIED, W30.ROWS, "Il caso di Carlo Mori.", "", call=call)
    return out, seen


def test_the_writer_gets_the_fixed_set_in_order(off, logged):
    # 79.19.40.34 (part 1): one group per article, no heading by the model's label (tests/test_v79_19_40_34.py)
    off.setenv("RULINGS_LINE_FIXED", "true")
    state = _fixed_state()
    out, seen = _write(off, "La servitù è sorta (art. 1062 c.c.).", state)
    human = seen[0]["human"]
    group = human.split(O.LINE_RULINGS_LEAD.format(article="1062 c.c.") + ":\n")[1].split("\n\n")[0]
    assert [x.split("n. ")[1][:4] for x in group.splitlines()] == ["7102", "7103", "7101"]   # SU first, then newest
    assert "la citazione del modello" not in human                    # the rule-chosen sentence, not the quote
    log = out["rulings_line_fixed"]
    assert [x["article"] for x in log] == ["1062 c.c."] and log[0]["role"] == "linea"
    assert [h["id"] for h in log[0]["handed"]] == ["f2", "f3", "f1"]
    assert log[0]["labels"] == {rulings.ON_NORM: 2, rulings.ON_CASE: 1} and log[0]["cut"] == []
    assert "rulings_on_rule" not in state


def test_an_article_not_of_the_line_is_unchanged(off):
    off.setenv("RULINGS_LINE_FIXED", "true")
    _, seen_on = _write(off, "La servitù è sorta (art. 1062 c.c.).", _fixed_state())
    off.delenv("RULINGS_LINE_FIXED")
    _, seen_off = _write(off, "La servitù è sorta (art. 1062 c.c.).", _fixed_state())
    block = lambda h: h.split("ARTICOLO: 1051 c.c.")[1].split("ARTICOLO:")[0]     # noqa: E731
    its = lambda h: [x for x in h.splitlines() if "87/2026" in x]                # noqa: E731  -- 1051's ruling (R2)
    assert block(seen_on[0]["human"]) == block(seen_off[0]["human"])
    assert its(seen_on[0]["human"]) == its(seen_off[0]["human"]) != []


def test_off_the_writer_s_message_is_32_s(off):
    plain, _ = _write(off, "La servitù è sorta (art. 1062 c.c.).", R33._state())
    _, seen = _write(off, "La servitù è sorta (art. 1062 c.c.).", _fixed_state())
    assert "n. 7102/2025" not in seen[0]["human"] and "rulings_line_fixed" not in plain


def test_the_subordinate_s_rulings_are_handed_too(off, logged):
    off.setenv("RULINGS_LINE_FIXED", "true")
    out, seen = _write(off, "La servitù è sorta (art. 1062 c.c.).", _fixed_state(), VERIFIED_SUB)
    assert [x["role"] for x in out["rulings_line_fixed"]] == ["linea", "subordinata"]
    assert "n. 7104/2025" in seen[0]["human"] and "n. 7105/2025" in seen[0]["human"]


def test_the_context_cut_takes_the_subordinate_s_first_and_is_logged(off, logged):
    off.setenv("RULINGS_LINE_FIXED", "true")
    full, _ = _write(off, "x", _fixed_state(), VERIFIED_SUB)
    count = lambda text: text.count("Cass. civ., Sez. II, n. 71")       # noqa: E731  -- one «token» per fixed ruling
    off.setattr(O, "estimate_tokens", count)
    off.setattr(O, "fixed_budget", lambda: 3)                             # five handed: two must go
    out, seen = _write(off, "x", _fixed_state(), VERIFIED_SUB)
    log = {x["article"]: x for x in out["rulings_line_fixed"]}
    assert log["1051 c.c."]["cut"] == ["f5", "f4"] and log["1051 c.c."]["why_cut"] == {"f5": "contesto", "f4": "contesto"}
    assert log["1062 c.c."]["cut"] == [] and log["1051 c.c."]["budget"] == 3
    assert "n. 7104/2025" not in seen[0]["human"] and "n. 7101/2025" in seen[0]["human"]
    off.setattr(O, "fixed_budget", lambda: 1)                             # then the line's, from its end
    out, _ = _write(off, "x", _fixed_state(), VERIFIED_SUB)
    log = {x["article"]: x for x in out["rulings_line_fixed"]}
    assert log["1062 c.c."]["cut"] == ["f1", "f3"] and [h["id"] for h in log["1062 c.c."]["handed"]] == ["f2"]


def test_the_same_line_gives_the_same_signature_at_the_writer(off, logged):
    off.setenv("RULINGS_LINE_FIXED", "true")
    sigs = set()
    for kept in (True, False):                  # the check's answer differs: the set does not
        out, _ = _write(off, "x", _fixed_state(kept_case=kept))
        sigs.add(out["rulings_line_fixed"][0]["set_sig"])
    assert len(sigs) == 1


def test_on_lines_does_not_apply_to_the_line_with_the_fixed_set_on(off, logged):
    off.setenv("RULINGS_LINE_FIXED", "true")
    off.setenv("RULINGS_ON_LINES", "true")
    _write(off, "x", _fixed_state())
    assert not [e for e, _ in logged if e == "rulings_on_rule_steps"]


# --- (2) the line the plan chose ---------------------------------------------------------------------------------------

GOOD = ("**1. Qualificazione**\n\nIl caso riguarda una servitù.\n\n**2. Linea principale**\n\nLa linea principale è la "
        "servitù per destinazione del padre di famiglia (art. 1062 c.c.).\n\n**3. Rischi**\n\nLa prova delle opere.")
OTHER = GOOD.replace("la servitù per destinazione del padre di famiglia (art. 1062 c.c.)",
                     "il passaggio coattivo (art. 1051 c.c.)")


def test_a_draft_that_argues_the_line_is_kept_with_no_second_call(off, logged):
    off.setenv("WRITER_LINE_MATCH", "true")
    out, seen = _write(off, GOOD, R33._state())
    assert len(seen) == 1 and out["writer_line_match"]["outcome"] == "ok" and out["line_mismatch"] is False
    assert [d for e, d in logged if e == "writer_line_match"][0]["found"] == ["1062 c.c."]


def test_a_draft_naming_another_article_is_written_once_more(off, logged):
    off.setenv("WRITER_LINE_MATCH", "true")
    out, seen = _write(off, "", R33._state(), replies=[OTHER, GOOD])
    assert len(seen) == 2 and seen[1]["system"] == seen[0]["system"]
    closing = O.writer_data()["line_match_retry"].format(line="1062 c.c.")
    assert seen[1]["human"] == f"{seen[0]['human']}\n\n{closing}"
    assert out["writer_line_match"]["outcome"] == "rewritten_ok" and "1062 c.c." in out["text"]
    assert out["line_mismatch"] is False


def test_a_second_draft_that_still_differs_is_kept_and_logged(off, logged):
    off.setenv("WRITER_LINE_MATCH", "true")
    out, seen = _write(off, "", R33._state(), replies=[OTHER, OTHER, GOOD])
    assert len(seen) == 2                                        # no third call
    assert out["writer_line_match"]["outcome"] == "rewritten_mismatch" and out["line_mismatch"] is True
    assert "passaggio coattivo" in out["text"]
    got = [d for e, d in logged if e == "writer_line_match"][0]
    assert got["line"] == "1062 c.c." and got["found"] == ["1051 c.c."] and "s" in got


def test_no_valid_lead_is_not_checked(off):
    off.setenv("WRITER_LINE_MATCH", "true")
    state = {**R33._state(), "no_lead_exposure": {"why": "status failed", "lead": "1062 c.c."}}
    out, seen = _write(off, OTHER, state)
    assert len(seen) == 1 and "writer_line_match" not in out and "line_mismatch" not in out


def test_off_no_check(off):
    out, seen = _write(off, OTHER, R33._state())
    assert len(seen) == 1 and "writer_line_match" not in out


@pytest.mark.parametrize("text, ok, found", [
    (GOOD, True, ["1062 c.c."]),
    (OTHER, False, ["1051 c.c."]),
    # 79.19.40.34 (part 2): another article named in the section beside the line is no mismatch
    ("**Linea principale**\n\nIn via principale si invoca l'art. 1062 c.c., richiamando anche l'art. 1051 c.c. come "
     "linea alternativa.", True, ["1062 c.c.", "1051 c.c."]),
    ("**Linea principale**\n\nLa servitù è sorta per destinazione (art. 1062 c.c.); il fondo non è intercluso (art. "
     "1051 c.c.).", True, ["1062 c.c.", "1051 c.c."]),
    ("Il parere non ha sezioni. Il passaggio coattivo (art. 1051 c.c.) basta.", False, []),
])
def test_the_main_line_section_is_read_by_rule(text, ok, found):
    got = O.line_match(text, "1062 c.c.", ["1062 c.c.", "1051 c.c."])
    assert got["ok"] is ok and got["found"] == found


# --- (3) case law with no source ---------------------------------------------------------------------------------------

R = "Cass. civ., Sez. II, n. 7101/2025"
PASS = {R: "La servitù per destinazione richiede opere visibili poste dal medesimo proprietario."}


def _checks(prose, on=True):
    return O.checks(prose, [], "", None, rulings=[R], passages=PASS, caselaw=on)


def test_a_sentence_naming_a_handed_ruling_stays():
    text, log = _checks(f"La Cassazione ha chiarito che la servitù richiede opere visibili poste dal medesimo "
                        f"proprietario ({R}).")
    assert "ha chiarito" in text and log["caselaw_removed"] == [] and len(log["caselaw_kept"]) == 1


def test_a_citation_in_brackets_after_the_full_stop_keeps_it():
    text, log = _checks(f"Secondo la giurisprudenza, le opere devono essere visibili e poste dal medesimo "
                        f"proprietario. ({R}).")
    assert "Secondo la giurisprudenza" in text and log["caselaw_removed"] == []


def test_a_sentence_naming_no_ruling_goes_whole_and_the_numbering_closes_up():
    text, log = _checks("1. Primo punto.\n\n2. Secondo la giurisprudenza consolidata il termine è perentorio, e "
                        "l'azione va proposta presto.\n\n3. Ultimo punto.")
    assert "perentorio" not in text and "presto" not in text and "2. Ultimo punto." in text
    assert log["caselaw_removed"][0]["why"] == O.CASELAW_WHY and log["renumbered"]
    assert "caselaw_removed" in [x["check"] for x in O.removal_entries(log)]


def test_a_ruling_not_handed_over_is_removed_by_the_existing_check_not_twice():
    text, log = _checks("La Corte ha ribadito che l'azione è imprescrittibile (Cass. civ., Sez. III, n. 9999/2020). "
                        "Il resto regge.")
    assert "imprescrittibile" not in text and "Il resto regge." in text
    assert log["caselaw_removed"] == [] and len(log["ruling_sentence_removed"]) == 1 and log["rulings_stripped"]
    off_text, off_log = _checks("La Corte ha ribadito che l'azione è imprescrittibile (Cass. civ., Sez. III, n. "
                                "9999/2020). Il resto regge.", on=False)
    assert off_text == text and len(off_log["ruling_sentence_removed"]) == 1   # .32 removes it the same way


@pytest.mark.parametrize("sentence", [
    "Il giudice dovrà valutare se le opere fossero visibili al momento della divisione.",
    "Sarà il tribunale a stabilire se il fondo sia intercluso.",
    "La Corte d'appello dovrà accertare la data delle opere.",
])
def test_what_the_judge_will_have_to_assess_stays(sentence):
    text, log = _checks(sentence)
    assert text == sentence and log["caselaw_removed"] == []


@pytest.mark.parametrize("sentence", [
    "La Cassazione ha chiarito che la servitù non si estingue per non uso decennale.",
    "Per costante giurisprudenza il termine è perentorio.",
    "È principio consolidato che l'onere della prova grava sull'attore.",
    "Le Sezioni Unite hanno affermato che il vizio è insanabile.",
])
def test_reports_of_case_law_are_read(sentence):
    assert O.reports_caselaw(sentence)


def test_the_procedural_block_is_untouched(off, logged):
    off.setenv("UNSOURCED_CASELAW", "true")
    rendered = "Termine: secondo la giurisprudenza consolidata il termine di dieci giorni è perentorio."
    W30._material(off)
    out = O.write(R33._state(), W30.VERIFIED, W30.ROWS, "Il caso.", rendered,
                  call=lambda m, t: "La servitù è sorta (art. 1062 c.c.). Secondo la giurisprudenza le opere bastano.")
    assert "Secondo la giurisprudenza" not in out["text"] and out["checks"]["caselaw_removed"]
    assert rendered in O.final_text(out["text"], rendered)
    got = [d for e, d in logged if e == "caselaw_unsourced"][0]
    assert got["removed"] == ["Secondo la giurisprudenza le opere bastano."] and got["why"] == [O.CASELAW_WHY]


def test_off_case_law_sentences_pass_as_in_32(off):
    text, log = _checks("Secondo la giurisprudenza consolidata il termine è perentorio.", on=False)
    assert "perentorio" in text and "caselaw_removed" not in log
    out, _ = _write(off, "Secondo la giurisprudenza consolidata il termine è perentorio.", R33._state())
    assert "perentorio" in out["text"] and "caselaw_removed" not in out["checks"]


def test_the_markers_are_data():
    data = json.loads((ROOT / "data" / "caselaw_markers.json").read_text(encoding="utf-8"))
    assert data["frames"] and data["courts"] and data["reporting"]
    assert not any("giudice" == x.strip("\\b") for x in data["courts"])


# --- docs --------------------------------------------------------------------------------------------------------------

def test_the_switches_are_documented_and_the_line_is_a_draft():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    for name in ("RULINGS_LINE_FIXED", "RULINGS_LINE_MAX", "WRITER_LINE_MATCH", "UNSOURCED_CASELAW",
                 "TEMPLATE_SELECT_OPENING", "NOTE_FACTS_CHECK"):
        assert f"| `{name}` |" in flags
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    line = next(x for x in copy.splitlines() if "writer_instructions.line_match_retry" in x)
    assert "bozza" in line
