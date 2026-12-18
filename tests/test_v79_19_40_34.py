"""79.19.40.34: (1) RULINGS_LINE_FIXED repaired -- the line's articles' rulings one group per article under a neutral
heading, no model label, their own instruction (no minimum), RULINGS_MUST_CITE not on them; printed: the cited ones,
then RULINGS_LINE_PRINT (default 3) others in the fixed order under «Altre pronunce», the rest not printed; the printed
passage the handed one; set_sig as in .33; (2) WRITER_LINE_MATCH repaired -- the main-line section found in every form
the drafts use, bounded by the headings' levels, a match when the line is named in it; (3) the opening's template
selection as on live (tests/test_v79_19_40_33_templates.py); (4) the punctuation a removal leaves inside a sentence,
on that sentence only. Synthetic fixtures only (invented rulings, names, texts); no model, no graph.
"""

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
import test_v79_19_40_33 as F33  # noqa: E402
from src.rag import interactive_flow as flow, opinion_writer as O, rulings, verbose_logger  # noqa: E402

SWITCHES = ("RULINGS_LINE_FIXED", "RULINGS_LINE_MAX", "RULINGS_LINE_PRINT", "WRITER_LINE_MATCH", "UNSOURCED_CASELAW",
            "RULINGS_ON_LINES", "RULINGS_MUST_CITE", "MODEL_CONTEXT_TOKENS")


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


# --- (1) the line's rulings at the writer ---------------------------------------------------------------------------------

def _many_state():
    """A line article (1062 c.c.) with six rulings in its pool: f2 Sezioni Unite, then by date."""
    state = F33._fixed_state()
    pool = [F33._entry(i, "1062 c.c.", F33.S_1062 + f" Variante {i}.", su=(i == 2), when=f"2025-0{i}-01")
            for i in range(1, 7)]
    state["rulings_record"] = {**state["rulings_record"], "line_pool": {"1062 c.c.": pool,
                                                                       "1051 c.c.": state["rulings_record"]
                                                                       ["line_pool"]["1051 c.c."]}}
    return state


ORDER = ["f2", "f6", "f5", "f4", "f3", "f1"]          # SU first, then the newest


def _ref(i):
    return f"Cass. civ., Sez. II, n. {7100 + i}/2025"


def test_the_writer_s_message_has_no_not_about_the_case_wording_and_no_label(off, logged):
    off.setenv("RULINGS_LINE_FIXED", "true")
    out, seen = F33._write(off, "La servitù è sorta (art. 1062 c.c.).", F33._fixed_state())
    human, system = seen[0]["human"], seen[0]["system"]
    group = human.split(O.LINE_RULINGS_LEAD.format(article="1062 c.c.") + ":\n")[1].split("\n\n")[0]
    assert len(group.splitlines()) == 3
    for gone in ("non riferiti ai fatti", "non riguardano i fatti", O.RULE_SOURCES_LEAD, O.RULINGS_ON_RULE_RULE):
        assert gone not in human and gone not in system
    assert "riguarda la frase del caso" not in group and "sulla norma" not in group and "sul caso" not in group
    assert O.LINE_RULINGS_LEAD.split("{")[0] in human and O.LINE_RULINGS_RULE in system


def test_the_instruction_asks_no_minimum_and_must_cite_does_not_apply(off, logged):
    assert not any(w in O.LINE_RULINGS_RULE.lower() for w in ("almeno", "minimo", "tutte le pronunce"))
    off.setenv("RULINGS_LINE_FIXED", "true")
    off.setenv("RULINGS_MUST_CITE", "true")
    out, seen = F33._write(off, "La servitù è sorta (art. 1062 c.c.).", F33._fixed_state())
    assert "1062 c.c." not in (out.get("rulings_use") or {}).get("by_article", {})      # the line group is not «sul caso»
    texts = [{"label": "1062 c.c.", "text": "x", "sources": True,
              "passages": [{"text": "p", "estremi": _ref(1), "line": True}]}]
    assert O.case_rulings(texts) == {}


def test_rulings_line_use_counts_what_the_opinion_cites(off, logged):
    off.setenv("RULINGS_LINE_FIXED", "true")
    prose = f"La servitù è sorta per destinazione, con opere visibili poste dal medesimo proprietario ({_ref(3)})."
    out, _ = F33._write(off, prose, F33._fixed_state())
    use = [d for e, d in logged if e == "rulings_line_use"]
    assert use == [{"article": "1062 c.c.", "handed": ["f2", "f3", "f1"], "cited": ["f3"]}]


# --- (1) the line's rulings printed --------------------------------------------------------------------------------------

def _printed(off, prose, state=None, n=None):
    off.setenv("RULINGS_LINE_FIXED", "true")
    if n is not None:
        off.setenv("RULINGS_LINE_PRINT", str(n))
    state = state or _many_state()
    out, seen = F33._write(off, prose, state)
    answer = flow.step_aside_answer(state, out["text"], W30.ROWS, "Il caso di Carlo Mori.", "")
    return state, out, seen, answer


def _section(answer, title):
    if title not in answer:
        return ""
    rest = answer.split(title, 1)[1]
    return rest.split("\n\n**", 1)[0]


def test_a_cited_ruling_is_printed_and_three_others_in_the_fixed_order(off, logged):
    prose = f"La servitù è sorta per destinazione, con opere visibili poste dal medesimo proprietario ({_ref(4)})."
    state, out, _, answer = _printed(off, prose)
    first = _section(answer, rulings.SECTION_TITLES["rulings"])
    others = _section(answer, rulings.SECTION_TITLES["others"])
    assert "n. 7104/2025" in first and "n. 7104/2025" not in others
    assert [x for x in ("7102", "7106", "7105", "7103", "7101") if f"n. {x}/2025" in others] == ["7102", "7106", "7105"]
    assert "n. 7103/2025" not in answer and "n. 7101/2025" not in answer          # the rest: handed, not printed
    assert rulings.ON_RULE_TITLE not in answer
    log = [d for e, d in logged if e == "rulings_line_fixed"]
    assert len(log) == 1 and log[0]["printed"] == ["f4", "f2", "f6", "f5"] and log[0]["not_printed"] == ["f3", "f1"]


def test_the_setting_sets_how_many_uncited_are_printed(off, logged):
    _, _, _, answer = _printed(off, "La servitù è sorta (art. 1062 c.c.).", n=1)
    others = _section(answer, rulings.SECTION_TITLES["others"])
    assert "n. 7102/2025" in others and "n. 7106/2025" not in answer
    log = [d for e, d in logged if e == "rulings_line_fixed"][0]
    assert log["printed"] == ["f2"] and log["not_printed"] == ["f6", "f5", "f4", "f3", "f1"]
    assert rulings.line_print_n() == 1
    off.setenv("RULINGS_LINE_PRINT", "tre")
    assert rulings.line_print_n() == 3


def test_the_printed_passage_is_the_handed_one(off, logged):
    state, out, seen, answer = _printed(off, "La servitù è sorta (art. 1062 c.c.).")
    group = seen[0]["human"].split(O.LINE_RULINGS_LEAD.format(article="1062 c.c.") + ":\n")[1].split("\n\n")[0]
    handed = {line.split(": «")[0][2:]: line.split(": «", 1)[1].rstrip("»") for line in group.splitlines()}
    for estremi in (_ref(2), _ref(6), _ref(5)):
        line = next(x for x in answer.splitlines() if f"n. {estremi.split('n. ')[1]}" in x)
        assert f"«{handed[estremi]}»" in line
    assert "la citazione del modello" not in answer                           # never the model's quote


def test_set_sig_is_unchanged_by_the_print(off, logged):
    sigs = set()
    for n in (0, 3, 6):
        logged.clear()
        _printed(off, "La servitù è sorta (art. 1062 c.c.).", n=n)
        sigs.add([d for e, d in logged if e == "rulings_line_fixed"][0]["set_sig"])
    expected = rulings.line_fixed_set(_many_state()["rulings_record"], "1062 c.c.", F33._same)["set_sig"]
    assert sigs == {expected}


def test_the_other_articles_print_as_before(off, logged):
    _, _, _, answer = _printed(off, "La servitù è sorta (art. 1062 c.c.). Il passaggio non serve (art. 1051 c.c.).")
    assert "87/2026" in answer                    # 1051's ruling, the record's kept one, with its quoted passage
    assert R33.P2 in answer


def test_off_the_writer_and_the_print_are_33_s(off, logged):
    state = _many_state()
    out, seen = F33._write(off, "La servitù è sorta (art. 1062 c.c.).", state)
    answer = flow.step_aside_answer(state, out["text"], W30.ROWS, "Il caso di Carlo Mori.", "")
    assert O.LINE_RULINGS_LEAD.split("{")[0] not in seen[0]["human"] and O.LINE_RULINGS_RULE not in seen[0]["system"]
    assert "n. 7102/2025" not in answer and "la citazione del modello" in answer    # the record's kept, as before
    assert not [e for e, _ in logged if e in ("rulings_line_fixed", "rulings_line_use")]


def test_no_text_logs_the_set_at_the_writer(off, logged):
    off.setenv("RULINGS_LINE_FIXED", "true")
    F33._write(off, "", _many_state())
    log = [d for e, d in logged if e == "rulings_line_fixed"]
    assert len(log) == 1 and log[0]["printed"] == [] and log[0]["not_printed"] == ORDER


# --- (2) the main-line section ---------------------------------------------------------------------------------------------

RISCHI = "Rischio: la prova del vialetto resta difficile."
FORMS = {
    "numbered bold": ("**1. Qualificazione**\n\nIl caso.\n\n**2. Linea principale e argomentazione**\n\nLa servitù è "
                      f"sorta (art. 1062 c.c.).\n\n**3. Rischi**\n\n{RISCHI}", "bold_heading"),
    "line and subordinate": ("**1. Qualificazione**\n\nIl caso.\n\n**2. Linea principale e subordinata**\n\nLa servitù "
                             "è sorta (art. 1062 c.c.); in subordine il passaggio (art. 1051 c.c.).\n\n**3. Rischi**"
                             f"\n\n{RISCHI}", "bold_heading"),
    "no number": ("**Qualificazione**\n\nIl caso.\n\n**Linea principale e argomentazione**\n\nLa servitù è sorta (art. "
                  f"1062 c.c.).\n\n**Rischi**\n\n{RISCHI}", "bold_heading"),
    "markdown": ("### **1. Qualificazione**\n\nIl caso.\n\n### **2. Linea principale e argomentazione**\n\nLa servitù è "
                 f"sorta (art. 1062 c.c.).\n\n### **3. Rischi**\n\n{RISCHI}", "markdown_heading"),
    "bold sub-heading": ("**1. Qualificazione**\n\nIl caso.\n\n**2. Analisi delle linee**\n\n**Linea principale: la "
                         "destinazione del padre di famiglia**\n\nLa servitù è sorta (art. 1062 c.c.).\n\n**Linea "
                         f"subordinata: il passaggio coattivo**\n\n{RISCHI}", "subheading"),
    "bold sub-heading with the article": ("**1. Qualificazione**\n\nIl caso.\n\n**2. Analisi**\n\n**Linea principale (art. "
                                          "1062 c.c.):**\n\nLe opere sono visibili.\n\n**3. Rischi**\n\n" + RISCHI,
                                          "subheading"),
    "markdown sub-heading": ("### **1. Qualificazione**\n\nIl caso.\n\n### **2. Analisi**\n\n#### **Linea principale: "
                             "art. 1062 c.c. (destinazione del padre di famiglia)**\n\nLe opere sono visibili.\n\n### "
                             f"**3. Rischi**\n\n{RISCHI}", "subheading"),
    "sentence, bold": ("Il caso è semplice.\n\nLa **linea principale** del parere si fonda sull'art. 1062 c.c., per le "
                       f"opere visibili.\n\n**Rischi**\n\n{RISCHI}", "sentence"),
    "sentence": ("Il caso è semplice.\n\nLa linea principale si basa sulla servitù per destinazione (art. 1062 c.c.).\n\n"
                 f"**Rischi**\n\n{RISCHI}", "sentence"),
}


@pytest.mark.parametrize("name", list(FORMS))
def test_every_form_is_found_and_bounded(name):
    draft, form = FORMS[name]
    got = O.main_line_section(draft)
    assert got["form"] == form
    assert "1062 c.c." in got["text"] and "Il caso." not in got["text"] and RISCHI not in got["text"]
    match = O.line_match(draft, "1062 c.c.", ["1062 c.c.", "1051 c.c."])
    assert match["ok"] and match["why"] == "" and match["section_form"] == form


def test_a_subordinate_sub_heading_stays_inside_a_subordinate_section_closes_it():
    inside = O.main_line_section("### **2. Linea principale e argomentazione**\n\nLa servitù (art. 1062 c.c.).\n\n"
                                 "#### **Linea subordinata**\n\nIl passaggio (art. 1051 c.c.).\n\n### **3. Rischi**\n\nX.")
    assert "1051 c.c." in inside["text"] and "Rischi" not in inside["text"]
    after = O.main_line_section("**2. Linea principale**\n\nLa servitù (art. 1062 c.c.).\n\n**3. Linea subordinata**\n\n"
                                "Il passaggio (art. 1051 c.c.).")
    assert "1051 c.c." not in after["text"]


SEVERAL = ("**1. Qualificazione**\n\nTre capi.\n\n**2. Linea principale e argomentazione**\n\n**Capo A**\n\nLa truffa "
           "non regge (art. 640 c.p.).\n\n**Capo B**\n\nL'appropriazione è la linea (art. 646 c.p.).\n\n**Capo C**\n\n"
           "Il falso (art. 485 c.p.).\n\n**3. Rischi**\n\nX.")


def test_the_line_named_among_several_charged_articles_is_a_match_with_no_second_call(off, logged):
    got = O.line_match(SEVERAL, "646 c.p.", ["640 c.p.", "646 c.p.", "485 c.p."])
    assert got["ok"] and got["found"] == ["640 c.p.", "646 c.p.", "485 c.p."]
    off.setenv("WRITER_LINE_MATCH", "true")
    out, seen = F33._write(off, F33.GOOD, R33._state())
    assert len(seen) == 1
    log = [d for e, d in logged if e == "writer_line_match"][0]
    assert log["first"] == "ok" and log["why"] == "" and log["section_form"] == "bold_heading" and "second" not in log


def test_the_line_absent_is_a_mismatch_and_one_second_call(off, logged):
    off.setenv("WRITER_LINE_MATCH", "true")
    out, seen = F33._write(off, "", R33._state(), replies=[F33.OTHER, F33.GOOD])
    assert len(seen) == 2 and out["writer_line_match"]["outcome"] == "rewritten_ok"
    log = [d for e, d in logged if e == "writer_line_match"][0]
    assert log["first"] == "mismatch" and log["why"] == "line_absent" and log["second"]["ok"] is True


def test_the_announcing_sentence_naming_another_article_is_a_mismatch():
    draft = ("Il caso è semplice.\n\nLa linea principale si fonda sull'art. 1051 c.c. Resta sullo sfondo l'art. 1062 "
             "c.c.")             # the line named in the section, but not by the sentence that announces the line
    got = O.line_match(draft, "1062 c.c.", ["1062 c.c.", "1051 c.c."])
    assert not got["ok"] and got["why"] == "announced_other" and got["section_form"] == "sentence"
    heading = "**2. Linea principale: art. 1051 c.c.**\n\nSi richiama anche l'art. 1062 c.c.\n\n**3. Rischi**"
    assert O.line_match(heading, "1062 c.c.", ["1062 c.c.", "1051 c.c."])["why"] == "announced_other"


def test_no_section_in_any_form_is_a_mismatch(off, logged):
    off.setenv("WRITER_LINE_MATCH", "true")
    draft = "**1. Qualificazione**\n\nIl caso (art. 1062 c.c.).\n\n**2. Rischi**\n\nX."
    out, seen = F33._write(off, "", R33._state(), replies=[draft, draft])
    log = [d for e, d in logged if e == "writer_line_match"][0]
    assert log["first"] == "mismatch" and log["why"] == "no_section" and log["section_form"] == "none"
    assert len(seen) == 2 and out["line_mismatch"] is True


def test_the_draft_is_read_as_returned_before_any_check(off, logged):
    # a citation the checks would strip (a ruling not handed over) does not hide the line from the rule
    off.setenv("WRITER_LINE_MATCH", "true")
    draft = ("**2. Linea principale**\n\nLa servitù è sorta (art. 1062 c.c.; Cass. civ., Sez. III, n. 9999/2020).\n\n"
             "**3. Rischi**\n\nX.")
    out, seen = F33._write(off, draft, R33._state())
    assert len(seen) == 1 and out["writer_line_match"]["first"] == "ok"


def test_off_no_check_no_log(off, logged):
    out, seen = F33._write(off, F33.OTHER, R33._state())
    assert len(seen) == 1 and "writer_line_match" not in out
    assert not [e for e, _ in logged if e == "writer_line_match"]


# --- (4) punctuation after a removal ---------------------------------------------------------------------------------------

R = "Cass. civ., Sez. III, n. 9999/2020"


def _checks(text):
    return O.checks(text, ["1062 c.c."], "", None, dated="Il caso. 1 gennaio 2026",
                    rulings=["Cass. civ., Sez. II, n. 7101/2025"])


@pytest.mark.parametrize("before, after", [
    ("Il termine è perentorio;.", "Il termine è perentorio."),
    ("Il termine è perentorio ,.", "Il termine è perentorio."),
    ("Il termine è perentorio ; .", "Il termine è perentorio."),
    ("Il termine  è perentorio .", "Il termine è perentorio."),
    ("La norma è l'art. 1062 c.c.,.", "La norma è l'art. 1062 c.c."),
    ("  - Il termine è perentorio .", "  - Il termine è perentorio."),
    ("Il termine è perentorio (art. 1062 c.c.).", "Il termine è perentorio (art. 1062 c.c.)."),
    ("Così dispone l'art. 1062 c.c. … e altro.", "Così dispone l'art. 1062 c.c. … e altro."),
])
def test_after_removal(before, after):
    assert O.after_removal(before) == after


@pytest.mark.parametrize("sentence, now", [
    (f"La servitù è sorta per destinazione ({R});.", "La servitù è sorta per destinazione."),
    (f"La servitù è sorta per destinazione (cfr. {R}), .", "La servitù è sorta per destinazione."),
    ("Il ricorso va proposto entro il 12 aprile 2031, .", "Il ricorso va proposto."),
])
def test_a_removal_inside_a_sentence_leaves_its_punctuation_clean(sentence, now):
    text, _ = _checks(sentence)
    assert text == now


def test_only_the_touched_sentence_is_tidied():
    untouched = "Il primo termine è perentorio;."
    text, log = _checks(f"{untouched} La servitù è sorta per destinazione ({R});.")
    assert text == f"{untouched} La servitù è sorta per destinazione." and log["rulings_stripped"]
    text, _ = _checks(untouched)
    assert text == untouched                  # no removal: nothing tidied


def test_a_note_reference_removed_is_tidied_too():
    before = "Il primo termine è perentorio;. La servitù è sorta ,. Il resto regge."
    after = "Il primo termine è perentorio;. La servitù è sorta ,. Il resto regge  ,."
    assert O.tidy_touched(before, after) == "Il primo termine è perentorio;. La servitù è sorta ,. Il resto regge."
    assert O.tidy_touched(before, before) == before


# --- docs --------------------------------------------------------------------------------------------------------------

def test_the_switches_are_documented_and_the_texts_are_drafts():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    for name in ("RULINGS_LINE_FIXED", "RULINGS_LINE_PRINT", "WRITER_LINE_MATCH", "TEMPLATE_SELECT_OPENING"):
        assert f"| `{name}` |" in flags
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for key in ("opinion_writer.LINE_RULINGS_LEAD", "opinion_writer.LINE_RULINGS_RULE"):
        line = next(x for x in copy.splitlines() if f"`{key}`" in x)
        assert line.rstrip().endswith("| bozza |")
