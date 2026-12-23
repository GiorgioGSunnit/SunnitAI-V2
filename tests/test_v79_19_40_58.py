"""79.19.40.58 (SECONDARY_ARGUED): the opinion argues its secondary set -- every subordinate line and the applied notes'
articles -- each in a paragraph of its own, checked by code, the missing ones added by one addendum call. Synthetic
views, invented notes, drafts and facts: no real note, no test case."""
import json
import time
from pathlib import Path

import pytest

from src.rag import distinction_notes as DN
from src.rag import must_use as MU
from src.rag import opinion_writer as O
from src.rag import secondary_argued as SA
from src.rag import verbose_logger
from src.rag import writer_context as WC
import test_v79_19_40_54 as T54

ROOT = Path(__file__).resolve().parent.parent

CASE = ("Alfa ha consegnato a Beta un carico di merci perché le custodisse. Beta ha venduto le merci a Gamma senza "
        "avvisare Alfa. Gamma ha pagato il prezzo pieno delle merci a Beta. Alfa chiede che cosa può ottenere.")  # invented
VIEW = {"status": "ok", "analysis": {
    "side": "attore",
    "linea_principale": {"articolo": "901 c.c.", "stato": "verificata",
                         "tesi": "Alfa può chiedere la restituzione delle merci. Beta le custodiva soltanto."},
    "linea_subordinata": {"articolo": "902 c.c.", "stato": "verificata"},
    "linee_subordinate": [{"articolo": "902 c.c.", "stato": "verificata"},
                          {"articolo": "903 c.c.", "stato": "verificata"}]}}
TEXTS = [{"label": x, "rubrica": f"Rubrica inventata {x.split()[0]}", "text": f"Testo inventato dell'art. {x}."}
         for x in ("901 c.c.", "902 c.c.", "903 c.c.", "62 c.p.", "309 c.p.p.", "1227 c.c.", "2043 c.c.", "1218 c.c.",
                   "2058 c.c.", "2059 c.c.")]
NOTES = [{"id": "nota_a", "fetch": ["62 c.p.", "309 c.p.p.", "901 c.c.", "1227 c.c.", "1176 c.c.", "2043 c.c.",
                                    "1218 c.c."],
          "text": "Primo paragrafo inventato della nota.\n\nL'art. 1227 c.c. riduce il risarcimento quando il "
                  "creditore ha concorso al danno.\n\nUltimo paragrafo."},
         {"id": "nota_b", "fetch": ["2058 c.c.", "2059 c.c."], "text": "Nota inventata."}]
PAD = " Gamma ha pagato il prezzo pieno delle merci a Beta, e la circostanza va considerata con attenzione."
SUB = ("[[art. 902 c.c.]]\nIn via subordinata, l'art. 902 c.c. consente ad Alfa di agire contro chi ha disposto delle "
       "merci: Beta ha venduto le merci a Gamma senza avvisare Alfa, e da questo segue il diritto dell'assistito al "
       "valore delle merci." + PAD)


@pytest.fixture
def vlogged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("SECONDARY_ARGUED", "true")


@pytest.fixture
def notes(monkeypatch):
    monkeypatch.setattr(DN, "enabled", lambda: True)
    monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in NOTES])


class Call:
    def __init__(self, reply="", fail=None, delay=0.0):
        self.asked, self.reply, self.fail, self.delay = [], reply, fail, delay

    def __call__(self, messages, max_tokens):
        self.asked.append(messages)
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise self.fail
        return self.reply


def _log(vlogged):
    got = [d for e, d in vlogged if e == SA.EVENT]
    assert len(got) == 1
    return got[0]


def _state(applied=()):
    return {"lang": "it", **({"distinction_notes": {"applied": list(applied)}} if applied else {})}


def _run(body, call, state=None, verified=VIEW, texts=TEXTS):
    state = state if state is not None else _state()
    SA.prepare(state, verified, texts)
    return SA.apply(state, verified, body, texts, CASE, call=call, limit=500)


# --- the switch, the settings --------------------------------------------------------------------------------------------

def test_the_switch_and_the_settings_default(monkeypatch):
    assert not SA.enabled() and SA.FLAG == "SECONDARY_ARGUED"
    assert (SA.note_max(), SA.min_chars(), SA.timeout_s()) == (4, 250, 45.0)
    for bad in ("x", "0", "-3"):
        for name in (SA.NOTE_MAX_SETTING, SA.MIN_CHARS_SETTING, SA.TIMEOUT_SETTING):
            monkeypatch.setenv(name, bad)
        assert (SA.note_max(), SA.min_chars(), SA.timeout_s()) == (0 if bad == "0" else 4, 250, 45.0)


def test_switch_off_nothing_built_nothing_checked(vlogged):
    state = _state(["nota_a"])
    assert SA.prepare(state, VIEW, TEXTS) is None and SA.block(None) == "" and SA.WORK not in state
    draft = "## 1. Linea principale (art. 901 c.c.)\n\nTesto."
    call = Call(SUB)
    assert SA.apply(state, VIEW, draft, TEXTS, CASE, call=call) == draft
    assert not call.asked and not vlogged and state == _state(["nota_a"])


# --- the set -------------------------------------------------------------------------------------------------------------

def test_the_set_subordinates_then_note_articles_in_fetch_order_capped(on, notes, monkeypatch):
    monkeypatch.setenv("REMEDY_BY_STAGE", "true")
    state = {**_state(["nota_a", "nota_b"]), "remedy_by_stage": {"articles": ["1218 c.c."]}}
    got = SA.required(state, VIEW, TEXTS)
    assert got["subordinates"] == ["902 c.c.", "903 c.c."]
    # 309 c.p.p. a procedure code's, 901 c.c. a line, 1176 c.c. not handed, 1218 c.c. the remedy: left out
    assert got["note_articles"] == [{"note": "nota_a", "article": "62 c.p."},
                                    {"note": "nota_a", "article": "1227 c.c."},
                                    {"note": "nota_a", "article": "2043 c.c."},
                                    {"note": "nota_b", "article": "2058 c.c."}]
    assert got["beyond_cap"] == [{"note": "nota_b", "article": "2059 c.c."}]
    monkeypatch.setenv("SECONDARY_NOTE_MAX", "2")
    got = SA.required(state, VIEW, TEXTS)
    assert [e["article"] for e in got["note_articles"]] == ["62 c.p.", "1227 c.c."]
    assert [e["article"] for e in got["beyond_cap"]] == ["2043 c.c.", "2058 c.c.", "2059 c.c."]
    monkeypatch.setenv("SECONDARY_NOTE_MAX", "0")
    got = SA.required(state, VIEW, TEXTS)
    assert got["note_articles"] == [] and len(got["beyond_cap"]) == 5


def test_the_set_never_takes_the_main_line_the_accusation_or_the_defence_line(on):
    view = {"status": "ok", "penal": True, "relabel": {"applied": True, "accusa": {"articolo": "646 c.p."},
                                                       "difesa": {"articolo": "62 c.p."}, "accuse": ["646 c.p."]},
            "analysis": {"side": "difesa", "linea_principale": {"articolo": "646 c.p.", "stato": "verificata"},
                         "linee_subordinate": [{"articolo": "646 c.p."}, {"articolo": "624 c.p."}],
                         "linea_difensiva": {"articolo": "62 c.p."}}}
    assert SA.subordinate_labels({}, view) == ["624 c.p."]


def test_the_set_s_block_for_the_writer(on, notes):
    state = _state(["nota_a"])
    rec = SA.prepare(state, VIEW, TEXTS)
    text = SA.block(rec)
    assert text.startswith(SA.BLOCK_HEAD) and SA.HEAD_SUB in text and SA.HEAD_MORE in text
    assert "- art. 902 c.c.\n- art. 903 c.c." in text and "- art. 1227 c.c." in text and SA.TO_VERIFY in text


def test_no_subordinate_and_no_note_nothing_required_logged(on, vlogged):
    view = {"status": "ok", "analysis": {"side": "attore", "linea_principale": {"articolo": "901 c.c.",
                                                                                 "stato": "verificata"}}}
    call = Call(SUB)
    draft = "## 1. Linea principale (art. 901 c.c.)\n\nTesto."
    assert _run(draft, call, verified=view) == draft and not call.asked
    rec = _log(vlogged)
    assert not rec["ran"] and rec["why_not"] == SA.WHY_NOTHING and not rec["addendum_call"]


# --- the check -----------------------------------------------------------------------------------------------------------

MAIN = ("## 1. Linea principale: restituzione (art. 901 c.c.)\n\nAlfa può chiedere la restituzione delle merci perché "
        "Beta le custodiva soltanto. In subordine valgono gli artt. 902 e 903 c.c." + PAD + "\n\n")
P902 = ("L'art. 902 c.c. dà ad Alfa un'azione contro chi ha disposto delle merci: Beta ha venduto le merci a Gamma "
        "senza avvisare Alfa, quindi Alfa può chiederne il valore." + PAD)
P903 = ("L'art. 903 c.c. riguarda il terzo acquirente: se Gamma sapesse della custodia è un punto da verificare, e "
        "va chiesto ad Alfa se Gamma conosceva l'accordo con Beta." + PAD)
ARGUED = MAIN + "## 2. In via subordinata\n\n" + P902 + "\n\n" + P903 + "\n\n## 3. Rischi\n\nGamma può opporsi."


def test_each_article_argued_in_its_own_paragraph_no_call(on, vlogged):
    call = Call(SUB)
    assert _run(ARGUED, call) == ARGUED and not call.asked
    rec = _log(vlogged)
    assert rec["ran"] and rec["argued_before"] == ["902 c.c.", "903 c.c."] and rec["missing"] == []
    assert rec["addendum_call"] is False and set(rec) == {"ran", "why_not", "subordinates", "note_articles",
                                                          "beyond_cap", "argued_before", "missing", "addendum_call",
                                                          "added", "dropped", "seconds"}


def test_the_main_line_section_does_not_count():
    assert SA.check(MAIN.replace("In subordine", P902 + " In subordine"), ["902 c.c."], CASE)["missing"] == ["902 c.c."]


@pytest.mark.parametrize("paragraph,label,argued", [
    (P902, "902 c.c.", True),
    (P903, "903 c.c.", True),                               # «da verificare», no case run
    (P902[:200], "902 c.c.", False),                        # too short
    (P902.replace("902", "905"), "902 c.c.", False),        # another article
    ("L'art. 902 c.c. regola un'azione di valore contro chi dispone di beni custoditi per conto altrui, nei limiti "
     "previsti dalla legge e con le cautele che il giudice ritiene opportune, secondo i principi generali della "
     "materia e la giurisprudenza consolidata sul punto.", "902 c.c.", False),     # no case fact, no «da verificare»
])
def test_what_argues_an_article(paragraph, label, argued):
    body = MAIN + "## 2. Altro\n\n" + paragraph
    assert (SA.check(body, [label], CASE)["argued"] == [label]) is argued


def test_content_words_are_the_fit_s_plain_words_less_the_stop_words():
    assert SA.content_words("L'assistita è caduta dalla scala, perché") == ["caduta", "scala"]
    assert SA.rests_on_case("Si legge che Beta HA VENDUTO le merci a Gamma.", SA.case_sentences(CASE))
    assert not SA.rests_on_case("Beta ha venduto merci.", SA.case_sentences(CASE))


# --- the addendum --------------------------------------------------------------------------------------------------------

ONE_CLAUSE = MAIN + "## 2. In via subordinata\n\nIn subordine, art. 902 c.c.\n\n" + P903 + "\n\n## 3. Rischi\n\nGamma può opporsi."
NO_SECTION = MAIN + "## 2. Rischi\n\nGamma può opporsi."


def test_a_one_clause_mention_is_not_argued_the_addendum_adds_its_paragraph(on, vlogged):
    call = Call(SUB)
    out = _run(NO_SECTION, call)
    rec = _log(vlogged)
    assert len(call.asked) == 1 and rec["missing"] == ["902 c.c.", "903 c.c."] and rec["addendum_call"]
    assert rec["added"] == ["902 c.c."] and rec["dropped"] == [{"article": "903 c.c.", "why": SA.DROP_MISSING}]
    at = NO_SECTION.index("## 2. Rischi")
    assert out.startswith(NO_SECTION[:at]) and out.endswith(NO_SECTION[at:])        # the body untouched
    added = out[at:len(out) - len(NO_SECTION) + at]
    assert added == "## In via subordinata\n\n" + SUB.split("\n", 1)[1] + "\n\n"
    human = call.asked[0][-1].content
    assert CASE in human and "art. 901 c.c. — Alfa può chiedere la restituzione delle merci." in human
    assert "- art. 902 c.c. (Rubrica inventata 902): Testo inventato dell'art. 902 c.c." in human


def test_an_existing_section_gets_the_paragraph_at_its_end(on, vlogged):
    out = _run(ONE_CLAUSE, Call(SUB))
    at = ONE_CLAUSE.index("\n\n## 3. Rischi")
    assert out == ONE_CLAUSE[:at] + "\n\n" + SUB.split("\n", 1)[1] + ONE_CLAUSE[at:]
    assert _log(vlogged)["missing"] == ["902 c.c."]


def test_a_note_article_goes_under_its_own_heading_with_the_note_s_paragraph(on, notes, vlogged):
    state = _state(["nota_a"])
    reply = SUB + ("\n\n[[art. 1227 c.c.]]\nL'art. 1227 c.c. riduce il risarcimento se il creditore ha concorso: "
                   "se Alfa abbia avvisato Gamma è da verificare, chiedendo ad Alfa quando ha saputo della vendita."
                   + PAD)
    call = Call(reply)
    out = _run(ARGUED, call, state=state)
    rec = _log(vlogged)
    assert "1227 c.c." in rec["added"]
    assert "## " + SA.HEAD_MORE + "\n\nL'art. 1227 c.c. riduce" in out
    assert out.index(SA.HEAD_MORE) > out.index("## 2. In via subordinata") and out.endswith("## 3. Rischi\n\nGamma può opporsi.")
    assert "Paragrafo della nota che lo nomina: L'art. 1227 c.c. riduce il risarcimento" in call.asked[0][-1].content


@pytest.mark.parametrize("paragraph,why", [
    ("[[art. 902 c.c.]]\nL'art. 902 c.c. vale qui.", SA.DROP_SHORT.format(n=len("L'art. 902 c.c. vale qui."), min=250)),
    ("[[art. 902 c.c.]]\n" + P902.replace("902", "905"), SA.DROP_OTHER.format(other="905 c.c.")),
    ("[[art. 902 c.c.]]\nL'art. 902 c.c. regola un'azione di valore contro chi dispone di beni custoditi per conto "
     "altrui, nei limiti previsti dalla legge e con le cautele che il giudice ritiene opportune, secondo i principi "
     "generali della materia e la giurisprudenza consolidata.", SA.DROP_NO_FACT),
])
def test_a_returned_paragraph_that_fails_is_dropped_and_logged(on, vlogged, paragraph, why):
    out = _run(NO_SECTION, Call(paragraph))
    rec = _log(vlogged)
    assert out == NO_SECTION and rec["added"] == [] and {"article": "902 c.c.", "why": why} in rec["dropped"]


@pytest.mark.parametrize("fail,delay", [(RuntimeError("down"), 0.0), (None, 0.5)])
def test_a_timeout_or_a_failure_leaves_the_draft(on, vlogged, monkeypatch, fail, delay):
    monkeypatch.setenv("SECONDARY_TIMEOUT_S", "0.1")
    out = _run(NO_SECTION, Call(SUB, fail=fail, delay=delay))
    rec = _log(vlogged)
    assert out == NO_SECTION and rec["addendum_call"] and rec["added"] == []
    why = SA.DROP_TIMEOUT if delay else f"{SA.DROP_FAILED}: RuntimeError: down"
    assert rec["dropped"] == [{"article": "902 c.c.", "why": why}, {"article": "903 c.c.", "why": why}]


def test_refused_for_length_one_retry_smaller(on, vlogged, monkeypatch):
    from test_v79_19_40_57 import LENGTH_400, BadRequestError
    texts = [dict(t, text=("1. Comma inventato. " + "Frase lunga inventata dell'articolo. " * 60 + " 2. Altro comma. ")
                  * 2) for t in TEXTS]
    state = {**_state(), WC.KEY: {"cuts": []}}
    items = [{"article": x, "kind": "sub", "note": ""} for x in ("902 c.c.", "903 c.c.")]
    measured = WC.measure_messages(SA.addendum_messages(CASE, SA.main_line(state, VIEW), items, texts))
    monkeypatch.setenv("MODEL_CONTEXT_TOKENS", str(measured + 5 + WC.reply_tokens(500, WC.thinking_asked()) + 600))
    asked = []

    def call(messages, max_tokens):
        asked.append(messages)
        if len(asked) == 1:
            raise BadRequestError(LENGTH_400)
        return SUB
    SA.prepare(state, VIEW, texts)
    SA.apply(state, VIEW, NO_SECTION, texts, CASE, call=call, limit=500)
    ctx = state[WC.KEY]["secondary"]
    assert len(asked) == 2 and ctx["retried"] and WC.measure_messages(asked[1]) < WC.measure_messages(asked[0]) \
        == measured and ctx["cuts"] and ctx["why"] == WC.WHY_RETRIED
    assert _log(vlogged)["added"] == ["902 c.c."]


def test_the_institutes_form_and_an_act_request_are_untouched(on, vlogged):
    for state, why in (({**_state(), "request_form": O.ISTITUTI_FORM}, SA.WHY_FORM),
                       ({**_state(), "intake": {"form": "atto"}}, SA.WHY_ACT),
                       ({**_state(), "intake": {"blueprint": {"asked": "atto"}}}, SA.WHY_ACT)):
        vlogged.clear()
        call = Call(SUB)
        assert _run(NO_SECTION, call, state=state) == NO_SECTION and not call.asked
        rec = _log(vlogged)
        assert not rec["ran"] and rec["why_not"] == why and SA.block(SA.prepare(state, VIEW, TEXTS)) == ""


def test_the_rewrite_s_record_name_is_unchanged_by_default():
    state = {WC.KEY: {}}
    MU.rewrite_fit(state, lambda ts: [], [], "", 100, [])
    MU.rewrite_fit(state, lambda ts: [], [], "", 100, [], key="secondary")
    assert set(state[WC.KEY]) == {"rewrite", "secondary"}


# --- a full answer: the 79.15.0 civil fixture, a subordinate line added to the view ------------------------------------

ADD = ("[[art. 1453 c.c.]]\nIn via subordinata, l'art. 1453 c.c. consente la risoluzione per inadempimento: Anna Corsi "
       "ha versato a Ettore Bassi 15.000 euro a titolo di caparra confirmatoria, ed Ettore Bassi sostiene di aver "
       "venduto l'appartamento a un terzo; ne segue che Anna Corsi può chiedere la risoluzione e il risarcimento.")


def _full(monkeypatch, tmp_path, env):
    import _fixture_79_15_0 as H
    asked, checked = [], []
    real_write, real_checks = O.write, O.checks

    def write(state, verified, *a, **k):            # an invented subordinate line beside the fixture's own lead
        a_ = dict(verified["analysis"])
        sub = {"articolo": "1453 c.c.", "stato": "verificata", "tesi": "Risoluzione."}
        a_.update(linea_subordinata=sub, linee_subordinate=[sub])
        return real_write(state, {**verified, "analysis": a_}, *a, **k)

    def checks(raw, *a, **k):
        checked.append(raw)
        return real_checks(raw, *a, **k)

    def call(messages, max_tokens):
        asked.append(messages)
        return ADD if messages[0].content == SA.ADD_SYSTEM else T54.DRAFT
    monkeypatch.setattr(O, "write", write)
    monkeypatch.setattr(O, "checks", checks)
    monkeypatch.setattr(O, "_default_call", call)
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "schede"))
    run = H.run(monkeypatch, tmp_path, T54._fixture_case({"OPINION_WRITER": "true", **env}))
    assert run["answer"].strip() and not [f for f in run["failed"] if not f.startswith(("decompose_fetch:",
                                                                                         "general_fetch:"))]
    return run, asked, checked


def test_a_full_answer_the_addendum_added_and_checked_logged_once(monkeypatch, tmp_path):
    run, asked, checked = _full(monkeypatch, tmp_path, {"SECONDARY_ARGUED": "true"})
    rec = [d for d, _ in run["by"].get(SA.EVENT) or []]
    assert len(rec) == 1 and rec[0]["subordinates"] == ["1453 c.c."] and rec[0]["added"] == ["1453 c.c."]
    assert len(asked) == 2 and SA.BLOCK_HEAD in asked[0][-1].content and "- art. 1453 c.c." in asked[0][-1].content
    assert checked and "## In via subordinata" in checked[0] and checked[0].startswith(T54.DRAFT.split("## 2.")[0])
    text = run["state"]["opinion_writer"]["text"]
    assert "## In via subordinata" in text and "consente la risoluzione per inadempimento" in text
    ctx = [d for d, _ in run["by"].get(WC.EVENT) or []]
    assert len(ctx) == 1 and ctx[0]["secondary"]["why"] == WC.WHY_FITS
    print("SECONDARY_ARGUED_LINE", json.dumps(rec[0], ensure_ascii=False))


def test_a_full_answer_switch_off_one_call_no_block_no_log(monkeypatch, tmp_path):
    run, asked, checked = _full(monkeypatch, tmp_path, {})
    assert not run["by"].get(SA.EVENT) and len(asked) == 1 and SA.BLOCK_HEAD not in asked[0][-1].content
    assert "## In via subordinata" not in run["state"]["opinion_writer"]["text"]
    assert SA.WORK not in run["state"] and SA.LOGGED not in run["state"]


# --- docs -------------------------------------------------------------------------------------------------------------------

def test_the_flag_the_settings_the_limits_and_the_copy():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `SECONDARY_ARGUED` | false |" in flags
    for name in ("SECONDARY_NOTE_MAX", "SECONDARY_MIN_CHARS", "SECONDARY_TIMEOUT_S"):
        assert f"| `{name}` |" in flags
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for name in ("BLOCK_HEAD", "BLOCK_RULE", "ADD_SYSTEM", "HEAD_SUB", "HEAD_MORE", "DROP_NO_FACT", "WHY_NOTHING"):
        assert f"secondary_argued.{name}" in copy
    assert "SECONDARY_ARGUED" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
