"""79.19.40.30: (1) WRITER_MAX_TOKENS (default 3000) -- the writer's cap a setting; a reply cut at its cap (finish_reason
«length») closed at its last complete sentence, logged writer_cut; (2) WRITER_COVER_GIVEN (default false) -- the writer
told to discuss every article given in «Linee» and «Confermati»; writer_coverage logged per answer; (3) the rulings'
funnel logged per answer (rulings_funnel); RULINGS_ON_LINES (default false) / RULINGS_PER_LINE (default 3) -- the first N
rulings with a quoted passage of each line article given to the writer «sulla norma» even when the check drops them,
printed under their own heading. Defaults: .29's messages and sections. Synthetic fixtures only (invented names, facts
and ruling numbers); no model, no graph, no database.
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
from src.rag import interactive_flow as flow, opinion_writer as O, rulings, verbose_logger  # noqa: E402
from src.rag.ai_chat import last_reply  # noqa: E402

_sealed = R33._sealed

ART_1137 = ("Il proprietario del fondo servente non può compiere alcuna cosa che tenda a diminuire l'esercizio della "
            "servitù o a renderlo più incomodo.")
ROWS = R33.ROWS + [{"_article": ("1137", "c.c."), "s": {"plain_text": ART_1137, "titolo_articolo": "Divieto"}}]
VERIFIED = {"analysis": {"linea_principale": {"articolo": "1062 c.c.", "stato": "verificata"}}}
R3, R4, R5 = "Cass. civ., Sez. II, n. 3003/2025", "Cass. civ., Sez. Un., n. 4004/2024", "Cass. civ., Sez. II, n. 5005/2026"
P3 = ("La destinazione del padre di famiglia richiede opere visibili e permanenti poste dal medesimo proprietario dei "
      "due fondi.")
P4 = "Le opere permanenti devono rivelare in modo inequivoco la destinazione di un fondo al servizio dell'altro."
P5 = "La servitù apparente si acquista anche per usucapione quando le opere sono visibili."


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


def _material(monkeypatch, possible=False):
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1062 c.c."], "general_part": [], "grade3": ["1051 c.c."],
                                                      "grade2": ["1137 c.c."] if possible else [], "grade2_why": {},
                                                      "grade2_withheld": []})


def _write(monkeypatch, prose, state=None, finish=None, possible=False):
    _material(monkeypatch, possible)
    seen = {}

    def call(messages, max_tokens):
        seen.update(system=messages[0].content, human=messages[-1].content, max_tokens=max_tokens)
        last_reply.finish_reason, last_reply.max_tokens = finish, max_tokens
        return prose
    out = O.write(state if state is not None else R33._state(), VERIFIED, ROWS, "Il caso di Carlo Mori.", "",
                  call=call)
    return out, seen


# --- (1) the cap and the cut ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value, cap", [(None, 3000), ("6000", 6000), (" 4500 ", 4500), ("molti", 3000), ("0", 3000),
                                        ("-5", 3000)])
def test_the_writer_s_cap_is_the_setting(monkeypatch, value, cap):
    if value is None:
        monkeypatch.delenv("WRITER_MAX_TOKENS", raising=False)
    else:
        monkeypatch.setenv("WRITER_MAX_TOKENS", value)
    assert O.max_tokens() == cap


def test_the_call_gets_the_cap_and_the_result_says_it(monkeypatch):
    monkeypatch.delenv("WRITER_MAX_TOKENS", raising=False)
    out, seen = _write(monkeypatch, "La servitù è sorta (art. 1062 c.c.).")
    assert seen["max_tokens"] == 3000 == out["max_tokens"] and "cut" not in out
    monkeypatch.setenv("WRITER_MAX_TOKENS", "7000")
    out, seen = _write(monkeypatch, "La servitù è sorta (art. 1062 c.c.).")
    assert seen["max_tokens"] == 7000 == out["max_tokens"] and out["call_reply"]["max_tokens"] == 7000


@pytest.mark.parametrize("text, closed", [
    ("Primo punto. Secondo punto rimasto a metà", "Primo punto."),
    ("Una frase intera.\n\n**3. Conclusioni**\n\nIn conclusione la servitù", "Una frase intera."),
    ("Premessa.\n\nI rischi sono:\n- la prova delle opere;\n- il termine, che decor", "Premessa.\n\nI rischi sono:\n- la "
                                                                                     "prova delle opere."),
    ("Premessa.\n\nI rischi sono:\n- la prova", "Premessa."),
    ("Il termine (art. 1062 c.c.; opere visibili) e la sua decor", ""),
    ("Tutto chiuso (art. 1062 c.c.).", "Tutto chiuso (art. 1062 c.c.)."),
    ("Chiuso con le virgolette: «così».", "Chiuso con le virgolette: «così»."),
])
def test_a_cut_reply_is_closed_at_its_last_complete_sentence(text, closed):
    got, tail = O.close_cut(text)
    assert got == closed
    assert (tail == "") is (got == text)


def test_a_reply_cut_at_the_cap_never_ends_mid_sentence_and_the_cut_is_logged(monkeypatch, logged):
    prose = ("La servitù è sorta per destinazione del padre di famiglia (art. 1062 c.c.). Le opere erano visibili.\n\n"
             "**Rischi**\n\nI rischi sono:\n- la prova delle opere;\n- la data della divisione, che va accert")
    out, _ = _write(monkeypatch, prose, finish="length")
    assert out["text"].rstrip().endswith("- la prova delle opere.") and "accert" not in out["text"]
    assert out["raw"] == out["text"] or "accert" not in out["raw"]
    assert out["cut"]["max_tokens"] == 3000 and out["cut"]["dropped"].endswith("che va accert")
    assert [d for e, d in logged if e == "writer_cut"] == [out["cut"]]


def test_a_reply_not_cut_is_left_as_it_is(monkeypatch, logged):
    prose = "La servitù è sorta (art. 1062 c.c.). Le opere erano visibili e la data va accert"
    for finish in (None, "stop"):
        out, _ = _write(monkeypatch, prose, finish=finish)
        assert out["text"].endswith("va accert") and "cut" not in out
    assert not [e for e, _ in logged if e == "writer_cut"]


def test_an_earlier_call_s_cut_is_never_read_as_the_writer_s(monkeypatch):
    _material(monkeypatch)
    last_reply.finish_reason = "length"             # a call before the writer's, on this thread
    out = O.write(R33._state(), VERIFIED, ROWS, "Il caso.", "", call=lambda m, t: "La servitù è sorta e la data va")
    assert "cut" not in out and out["text"].endswith("va")


# --- (2) coverage ----------------------------------------------------------------------------------------------------------

def test_off_the_messages_are_29_s_and_coverage_is_logged(monkeypatch, logged):
    monkeypatch.delenv("WRITER_COVER_GIVEN", raising=False)
    out, seen = _write(monkeypatch, "La servitù è sorta (art. 1062 c.c.).", possible=True)
    assert O.COVER_RULE not in seen["system"] and O.COVER_LEAD not in seen["human"]
    assert out["coverage"] == {"given": ["1062 c.c.", "1051 c.c."], "cited": ["1062 c.c."], "not_cited": ["1051 c.c."],
                               "asked": False}
    assert [d for e, d in logged if e == "writer_coverage"] == [out["coverage"]]


def test_on_the_writer_is_told_to_discuss_every_line_and_confirmed_article(monkeypatch, logged):
    monkeypatch.setenv("WRITER_COVER_GIVEN", "true")
    out, seen = _write(monkeypatch, "La servitù è sorta (art. 1062 c.c.); il passaggio coattivo (art. 1051 c.c.) non "
                                    "serve.", possible=True)
    assert f"{O.TIERS_RULE}\n{O.COVER_RULE}" in seen["system"]
    listed = seen["human"].split(f"{O.COVER_LEAD}:\n")[1].split("\n\n")[0]
    assert "1062" in listed and "1051" in listed and "1137" not in listed           # «Possibili»: not asked
    assert out["coverage"] == {"given": ["1062 c.c.", "1051 c.c."], "cited": ["1062 c.c.", "1051 c.c."],
                               "not_cited": [], "asked": True}


def test_coverage_reads_citations_by_key():
    cov = O.coverage("Si applica l'articolo 1062 del codice civile e l'art. 1051 c.c.", ["1062 c.c.", "1051 c.c.",
                                                                                          "2043 c.c."])
    assert cov["not_cited"] == ["2043 c.c."] and "1051 c.c." in cov["cited"]


def test_the_system_text_is_unchanged_without_the_switches():
    assert O.system_text(False) == O.SYSTEM and O.system_text(True, cover=False, on_rule=False) == O.system_text(True)
    assert O.COVER_RULE not in O.SYSTEM and O.RULINGS_ON_RULE_RULE not in O.system_text(True)


# --- (3a) the funnel -------------------------------------------------------------------------------------------------------

def test_the_funnel_sums_each_check_s_counts():
    state = {}
    rec = {"log": {"articles": {"1062 c.c.": {"found": 40, "linked": 38, "off_rubrica": 20, "in_map": 1, "graded": 4,
                                              "kept": 3, "passages": 2},
                                "1051 c.c.": {"found": 10, "linked": 10, "off_rubrica": 9, "graded": 1, "kept": 1}},
                   "funnel": {"shortlisted": 7, "linked_kept": 5, "after_filters": 5, "with_passage": 3}}}
    check = {"kept": [{"id": "R1"}], "dropped": [{"id": "R2", "why": "no"}, {"id": "", "why": "nessun passaggio"}]}
    flow.funnel_add(state, rec, check)
    flow.funnel_add(state, rec, {"kept": [], "dropped": [{"id": "R1", "why": "no"}]})
    f = state["rulings_funnel"]
    assert f["found"] == 100 and f["off_rubrica"] == 58 and f["shortlisted"] == 14 and f["with_passage"] == 6
    assert f["articles"] == 4 and f["check_judged"] == 3 and f["check_kept"] == 1
    assert f["check_dropped"] == {"no": 2, "nessun passaggio": 1}


def test_the_writer_logs_the_funnel_with_what_it_was_given(monkeypatch, logged):
    state = R33._state()
    state["rulings_funnel"] = {"found": 12, "check_kept": 2}
    out, _ = _write(monkeypatch, "Come afferma Cass. civ., Sez. II, n. 4321/2025, la servitù per destinazione del padre "
                                 "di famiglia sorge con opere visibili e permanenti esistenti alla cessazione.", state)
    funnel = [d for e, d in logged if e == "rulings_funnel"]
    assert funnel == [{"found": 12, "check_kept": 2, "given_on_case": 2, "given_on_rule": 0, "given": 2, "cited": 1}]


def test_build_counts_the_linking_call_and_the_passages():
    import test_v78 as T
    rows = [T._ruling(1, when="2025-06-01"), T._ruling(3, section="U0", when="2025-01-01"),
            T._ruling(4, when="2025-09-01"), T._ruling(5, when="2025-03-01")]
    session = T.Session({("CP", "584"): rows}, {f"S{i}": T.TEXT for i in range(1, 6)})
    record = rulings.build(T._ctx(), T.ROWS, session, call=T._call(T._all_for(5, pertinenza=1)))
    # four linked, all sent to the linking call, all kept by it with a passage; three kept (PER_ARTICLE)
    assert record["log"]["funnel"] == {"shortlisted": 4, "linked_kept": 4, "after_filters": 4, "with_passage": 4}
    assert len(record["kept"]) == 3


# --- (3b) rulings on the rule ----------------------------------------------------------------------------------------------

def test_build_keeps_each_article_s_rulings_with_a_passage_only_when_on(monkeypatch):
    import test_v78 as T
    rows = [T._ruling(1, when="2025-06-01"), T._ruling(3, section="U0", when="2025-01-01"),
            T._ruling(4, when="2025-09-01"), T._ruling(5, when="2025-03-01")]
    session = T.Session({("CP", "584"): rows}, {f"S{i}": T.TEXT for i in range(1, 6)})
    off = rulings.build(T._ctx(), T.ROWS, session, call=T._call(T._all_for(5, pertinenza=1)))
    assert "on_rule_pool" not in off
    monkeypatch.setenv("RULINGS_ON_LINES", "true")
    on = rulings.build(T._ctx(), T.ROWS, session, call=T._call(T._all_for(5, pertinenza=1)))
    pool = on["on_rule_pool"]["584 c.p."]
    assert all(r["passage"] for r in pool) and len(pool) == 4
    assert [r["id"] for r in pool[:3]] == [r["id"] for r in on["kept"]]          # the kept's own order
    assert pool[0]["su"] is True and pool[0]["id"] == "R3"                     # Sezioni Unite first, marked
    assert {k: v for k, v in on.items() if k != "on_rule_pool"} == off


def _record_with_pool():
    pool = [{"id": "g1", "article": "1062 c.c.", "estremi": R33.R1, "passage": R33.P1},
            {"id": "g3", "article": "1062 c.c.", "estremi": R3, "passage": P3},
            {"id": "g4", "article": "1062 c.c.", "estremi": R4, "passage": P4, "su": True},
            {"id": "g5", "article": "1062 c.c.", "estremi": R5, "passage": P5}]
    return rulings.check_against_case(
        {"kept": [{"id": "g1", "article": "1062 c.c.", "estremi": R33.R1, "passage": R33.P1},
                  {"id": "g3", "article": "1062 c.c.", "estremi": R3, "passage": P3}],
         "orientations": [], "landmarks": {}, "log": {}, "on_rule_pool": {"1062 c.c.": pool}}, R33.SENTENCES,
        # 79.19.40.32 (part 2b): with RULINGS_ON_LINES on the call also judges the pool's g4 (R3) and g5 (R4) and has
        # a third answer -- g3 and g4 «sulla norma», g5 «no»; off, R3 and R4 are not asked and «sulla norma» reads «no»
        lambda m, t: json.dumps([{"id": "R1", "riguarda": "sì", "frase": "S2"},
                                 {"id": "R2", "riguarda": "sulla norma", "frase": None},
                                 {"id": "R3", "riguarda": "sulla norma", "frase": None},
                                 {"id": "R4", "riguarda": "no", "frase": None}]))[0]


def test_on_rule_takes_the_first_n_the_check_did_not_keep():
    rec = _record_with_pool()       # built with the switch off: no third answer asked, so step (b) does not filter
    same = lambda a, b: a == b      # noqa: E731
    # 79.19.40.32 (part 2a): the kept «sul caso» (g1) removed first, then the first n -- on .30 n=3 gave g3, g4
    assert [r["id"] for r in rulings.on_rule(rec, "1062 c.c.", 3, same)] == ["g3", "g4", "g5"]
    assert [r["id"] for r in rulings.on_rule(rec, "1062 c.c.", 1, same)] == ["g3"]      # .30: [] (g1 took the slot)
    assert [r["id"] for r in rulings.on_rule(rec, "1062 c.c.", 9, same)] == ["g3", "g4", "g5"]
    assert rulings.on_rule(rec, "1051 c.c.", 3, same) == [] and rulings.on_rule({}, "1062 c.c.", 3, same) == []
    assert all(r["on_rule"] for r in rulings.on_rule(rec, "1062 c.c.", 3, same))


def _state_with_pool():
    state = R33._state()
    state["rulings_record"] = _record_with_pool()
    return state


def test_on_the_line_s_rulings_reach_the_writer_on_the_rule(monkeypatch, logged):
    monkeypatch.setenv("RULINGS_ON_LINES", "true")
    state = _state_with_pool()
    prose = (f"Secondo {R3}, la destinazione del padre di famiglia richiede opere visibili e permanenti poste dal "
             f"medesimo proprietario. Lo conferma anche {R5} sulla servitù.")
    out, seen = _write(monkeypatch, prose, state)
    rule_block = seen["human"].split(f"{O.RULE_SOURCES_LEAD}:\n")[1].split("\n\n")[0]
    assert R3 in rule_block and R4 in rule_block and R5 not in rule_block and "riguarda la frase" not in rule_block
    case_block = seen["human"].split(f"{O.SOURCES_LEAD}:\n")[1].split(f"{O.RULE_SOURCES_LEAD}")[0]
    assert R33.R1 in case_block and R3 not in case_block
    assert O.RULINGS_ON_RULE_RULE in seen["system"]
    assert out["rulings_on_rule"] == [R3, R4] and [r["id"] for r in state["rulings_on_rule"]] == ["g3", "g4"]
    assert R3 in out["text"] and R5 not in out["text"]          # grounded and given / never given
    funnel = [d for e, d in logged if e == "rulings_funnel"][0]
    assert funnel["given_on_rule"] == 2 and funnel["given_on_case"] == 1 and funnel["given"] == 3


def test_a_ruling_on_the_rule_the_sentence_does_not_ground_is_stripped(monkeypatch):
    monkeypatch.setenv("RULINGS_ON_LINES", "true")
    out, _ = _write(monkeypatch, f"Come afferma {R3}, il contratto è nullo per difetto di forma.", _state_with_pool())
    assert R3 not in out["text"] and out["checks"]["rulings_ungrounded"]


def test_per_line_sets_n(monkeypatch):
    monkeypatch.setenv("RULINGS_ON_LINES", "true")
    monkeypatch.setenv("RULINGS_PER_LINE", "2")
    out, _ = _write(monkeypatch, "La servitù è sorta (art. 1062 c.c.).", _state_with_pool())
    assert out["rulings_on_rule"] == [R3, R4]       # 79.19.40.32 (part 2a): .30 gave [R3] (g1, kept, took a slot)
    monkeypatch.setenv("RULINGS_PER_LINE", "0")
    out, seen = _write(monkeypatch, "La servitù è sorta (art. 1062 c.c.).", _state_with_pool())
    assert "rulings_on_rule" not in out and O.RULE_SOURCES_LEAD not in seen["human"]


def test_off_nothing_on_the_rule_is_given(monkeypatch):
    monkeypatch.delenv("RULINGS_ON_LINES", raising=False)
    state = _state_with_pool()
    out, seen = _write(monkeypatch, "La servitù è sorta (art. 1062 c.c.).", state)
    assert O.RULE_SOURCES_LEAD not in seen["human"] and O.RULINGS_ON_RULE_RULE not in seen["system"]
    assert "rulings_on_rule" not in out and "rulings_on_rule" not in state


def test_only_the_lead_and_the_subordinates_not_the_defence_line():
    from src.rag.analysis_step import DEFENCE_LINE
    v = {"analysis": {"linea_principale": {"articolo": "640 c.p."}, "linea_subordinata": {"articolo": "646 c.p."},
                      DEFENCE_LINE: {"articolo": "47 c.p."}}}
    assert O.rule_line_labels(v) == ["640 c.p.", "646 c.p."]


# --- (3c) the closing block --------------------------------------------------------------------------------------------------

def test_the_closing_block_prints_the_rulings_on_the_rule_under_their_own_heading():
    rec = {**_record_with_pool(), "on_rule": [{"article": "1062 c.c.", "estremi": R4, "passage": P4}]}
    text = rulings.section_text(rec, used=[R33.R1])
    first, rule = text.split(rulings.ON_RULE_TITLE)
    assert rulings.SECTION_TITLES["rulings"] in first and R33.R1 in first and R4 not in first
    assert R4 in rule and "4004/2024" in rule and "Cassazione 2024–2025" in rule
    plain = rulings.section_text(_record_with_pool(), used=[R33.R1])
    assert rulings.ON_RULE_TITLE not in plain                                     # none given: as before
    assert rulings.section_lines_ok(text) == []


def test_the_opinion_s_closing_block_gets_what_the_writer_was_given(monkeypatch):
    seen = {}

    def section(record, points=None, used=None):
        seen.update(on_rule=record.get("on_rule"))
        return "SEZIONE PRONUNCE"
    monkeypatch.setattr(rulings, "section_text", section)
    state = _state_with_pool()
    state["rulings_on_rule"] = [{"id": "g4", "article": "1062 c.c.", "estremi": R4, "passage": P4}]
    flow.step_aside_answer(state, "La linea è l'art. 1062 c.c.", [], "")
    assert seen["on_rule"] == [{"id": "g4", "article": "1062 c.c.", "estremi": R4, "passage": P4}]
    flow.step_aside_answer(_state_with_pool(), "La linea è l'art. 1062 c.c.", [], "")
    assert seen["on_rule"] is None


def test_the_pools_of_both_checks_are_merged(monkeypatch):
    before = {"kept": [], "landmarks": {}, "on_rule_pool": {"1062 c.c.": [{"id": "a"}]}, "checked": True}
    state = {"rulings_check": {"before_step": True, "articles": ["1062 c.c."]}, "rulings_record": before,
             "records": {"1062 c.c.": {"grade": 3}, "1051 c.c.": {"grade": 3}}}
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1062 c.c."], "general_part": [], "grade3": ["1051 c.c."],
                                                      "grade2": []})
    monkeypatch.setattr(flow, "writer_rulings", lambda st, v, r, c, build=None, call=None, labels=None: {
        "kept": [], "landmarks": {}, "on_rule_pool": {"1051 c.c.": [{"id": "b"}]}})
    record = flow.writer_rulings_after_step(state, None, [], "Caso.")
    assert record["on_rule_pool"] == {"1062 c.c.": [{"id": "a"}], "1051 c.c.": [{"id": "b"}]}


# --- docs ------------------------------------------------------------------------------------------------------------------

def test_the_four_settings_are_documented_and_the_heading_is_a_draft():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    for name in ("WRITER_MAX_TOKENS", "WRITER_COVER_GIVEN", "RULINGS_ON_LINES", "RULINGS_PER_LINE"):
        assert f"| `{name}` |" in flags
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    line = next(x for x in copy.splitlines() if "ON_RULE_TITLE" in x)
    assert "bozza" in line and "Pronunce sulla norma" in line
