"""79.19.40.81: the short writer instruction -- WRITER_PROMPT_SHORT (1, and 2: the steps after the writer that read the
old titles), HEADER_CLEAN part (a) removed (3), CLIENT_JOINT (4). Each switch off by default. Invented articles (9100+
c.c.), invented names and facts only; no model, no graph, no network.
"""
import hashlib
import inspect
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

import test_v79_19_40_69 as T69  # noqa: E402
import test_v79_19_40_70 as T70  # noqa: E402
from src.rag import client_line as CL, client_stance as CS, fit_feed, header_clean as HC  # noqa: E402
from src.rag import interactive_flow as flow, line_choice as LC, opinion_writer as O  # noqa: E402
from src.rag import verbose_logger, writer_plan as WP, writer_short as WS, writer_tidy  # noqa: E402

FILE = ROOT / "data" / "writer_prompt_short.txt"
VERIFIED = {"analysis": {"linea_principale": {"articolo": "9100 c.c.", "stato": "verificata"}}}
OPEN_Q = "Il caso non dice quando il quadro fu consegnato: puoi precisarlo?"                         # invented


@pytest.fixture
def logs(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: got.append((event, data)))
    return got


def _on(monkeypatch, *flags):
    for f in flags:
        monkeypatch.setenv(f, "true")


def _write(monkeypatch, prose="## La custodia\n\nIl depositario risponde (art. 9100 c.c.).\n\n## VALUTAZIONE\n\nBene.",
           replies=None):
    """write() on the synthetic deposit case: 9100 c.c. the line, one open point, 9100 c.c. to treat one by one."""
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["9100 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": [], "grade2_why": {}, "grade2_withheld": []})
    monkeypatch.setattr(fit_feed, "must_address", lambda st, given, form=False: ["9100 c.c."])
    calls = []
    answers = list(replies or [])

    def call(messages, max_tokens):
        calls.append([m.content for m in messages])
        return answers.pop(0) if answers else prose
    st = T69._state(questions=[{"id": "q1", "text": OPEN_Q}])
    out = O.write(st, VERIFIED, [dict(r) for r in T69.ROWS[:2]], T69.CASE, "", call=call)
    return out, calls


# --- 1. WRITER_PROMPT_SHORT: the file, the system text, the user message ----------------------------------------------

def test_the_file_holds_the_brief_s_text():
    text = FILE.read_text(encoding="utf-8")
    assert text.startswith("Sei un avvocato italiano con lunga esperienza. Scrivi un parere legale per l'assistito")
    assert text.rstrip("\n").endswith("Non più di 1.400 parole.")
    for part in ("Metodo.", "Posizione.", "Linea indicata dall'avvocato.", "Etichette.", "Fonti.", "Forma."):
        assert f"\n\n{part} " in text
    assert "«## Ulteriore profilo da considerare»" in text and "infine «## VALUTAZIONE»" in text


def test_off_nothing_is_read(monkeypatch, logs):
    monkeypatch.setattr(WS, "PATH", "/nessun/file.txt")
    assert WS.load() is None and not logs


def test_on_the_file_read_whole_with_its_sha256(monkeypatch):
    _on(monkeypatch, WS.FLAG)
    got = WS.load()
    data = FILE.read_bytes()
    assert got["text"] == data.decode("utf-8").strip() and got["sha256"] == hashlib.sha256(data).hexdigest()


def test_a_missing_or_empty_file_is_logged_and_none(monkeypatch, logs, tmp_path):
    _on(monkeypatch, WS.FLAG)
    assert WS.load(str(tmp_path / "manca.txt")) is None
    empty = tmp_path / "vuoto.txt"
    empty.write_text("  \n", encoding="utf-8")
    assert WS.load(str(empty)) is None
    assert [e for e, _ in logs] == [WS.MISSING_EVENT, WS.MISSING_EVENT]


def test_off_the_writer_s_message_as_today(monkeypatch):
    _on(monkeypatch, "WRITER_NO_LETTER")
    _, calls = _write(monkeypatch)
    system, human = calls[0]
    assert system != FILE.read_text(encoding="utf-8").strip() and writer_tidy.NO_LETTER_RULE.strip() in system
    assert f"{O.OPEN_POINTS_LEAD}:\n- {OPEN_Q}" in human and f"{fit_feed.MUST_ADDRESS_LEAD}:" in human


def test_on_the_system_text_is_the_file_whole_and_the_message_has_both_edits(monkeypatch, logs):
    _on(monkeypatch, WS.FLAG, "WRITER_NO_LETTER")
    out, calls = _write(monkeypatch)
    system, human = calls[0]
    assert len(calls) == 1 and system == FILE.read_text(encoding="utf-8").strip()      # nothing added to it
    assert writer_tidy.NO_LETTER_RULE.strip() not in system and fit_feed.MUST_ADDRESS_RULE.strip() not in system
    assert f"{WS.POINTS_LEAD}:\n- {OPEN_Q}" in human and O.OPEN_POINTS_LEAD not in human       # (a)
    assert fit_feed.MUST_ADDRESS_LEAD not in human                                          # (b)
    assert human.startswith("CASO:\n") and "9100 c.c." in human                             # the rest as today
    sha = hashlib.sha256(FILE.read_bytes()).hexdigest()
    assert [d for e, d in logs if e == WS.EVENT] == [{"call": "main", "sha256": sha,
                                                      "chars": len(FILE.read_text(encoding="utf-8").strip())}]
    assert "must_address" not in (out.get("coverage") or {})                               # no duty after


def test_on_with_the_file_missing_the_current_instruction(monkeypatch, logs):
    _on(monkeypatch, WS.FLAG)
    monkeypatch.setattr(WS, "PATH", "/nessun/file.txt")
    _, calls = _write(monkeypatch)
    system, human = calls[0]
    assert system != FILE.read_text(encoding="utf-8").strip() and O.OPEN_POINTS_LEAD in human
    assert [e for e, _ in logs if e in (WS.EVENT, WS.MISSING_EVENT)] == [WS.MISSING_EVENT]


def test_the_institutes_form_and_the_claims_path_keep_their_own(monkeypatch, logs):
    _on(monkeypatch, WS.FLAG)
    monkeypatch.setattr(O, "istituti_form", lambda st: True)
    _, calls = _write(monkeypatch, prose="Istituti.")
    assert calls[0][0] != FILE.read_text(encoding="utf-8").strip()
    assert (WS.SKIP_EVENT, {"step": "writer", "why": WS.WHY_FORM}) in logs


# --- 2. after the writer: the plan check by citation, the steps by title skipped --------------------------------------

PLAN = {"outcomes": [{"lead": "9100 c.c.", "label": "linea principale"},
                     {"lead": "9101 c.c.", "label": "linea subordinata"}], "chosen": ["9100 c.c.", "9101 c.c."]}
MSGS = [SystemMessage(content="ISTRUZIONE BREVE"), HumanMessage(content="CASO: …")]


class Caller:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages, max_tokens):
        self.seen.append(messages)
        return self.replies.pop(0) if self.replies else ""


def test_an_outcome_is_treated_when_its_lead_is_cited_with_any_title():
    text = ("## Il deposito\n\nLa custodia (art. 9100 c.c.) e la restituzione (art. 9101 c.c.).\n\n"
            "## VALUTAZIONE\n\nLa linea regge.")
    call = Caller()
    got = WS.run_check(PLAN, text, MSGS, 1000, call)
    assert got["reasked"] is False and got["sections_found"] == [1, 2] and not call.seen and got["short"] is True


def test_an_untreated_lead_makes_one_re_ask_naming_it_on_the_short_system(monkeypatch, logs):
    text = "## Il deposito\n\nLa custodia (art. 9100 c.c.).\n\n## VALUTAZIONE\n\nRegge."
    call = Caller("## Il deposito\n\nArt. 9100 c.c. e art. 9101 c.c.\n\n## VALUTAZIONE\n\nRegge.")
    got = WS.run_check(PLAN, text, MSGS, 1000, call, short={"sha256": "x", "chars": 1})
    assert len(call.seen) == 1 and call.seen[0][0].content == "ISTRUZIONE BREVE"
    ask = call.seen[0][-1].content
    assert ask.startswith("CASO: …\n\n") and WS.REASK_UNTREATED.format(articles="art. 9101 c.c.") in ask
    assert "ESITO" not in ask and got["missing_first"] == [2] and "missing_after" not in got
    assert (WS.EVENT, {"call": "plan_reask", "sha256": "x", "chars": 1}) in logs


@pytest.mark.parametrize("text, answered", [
    ("## Linea\n\nArt. 9100 c.c. e art. 9101 c.c.\n\n## Sul termine\n\nRisposta.\n\n## VALUTAZIONE\n\nX.", True),
    ("## Linea\n\nArt. 9100 c.c. e art. 9101 c.c.\n\n## Ulteriore profilo da considerare\n\nY.\n\n"
     "## VALUTAZIONE\n\nX.", False),
    ("## Linea\n\nArt. 9100 c.c. e art. 9101 c.c.\n\n## VALUTAZIONE\n\nX.", False)])
def test_a_question_is_answered_by_a_section_after_the_outcomes(text, answered):
    """79.19.40.82 (1): recorded only -- an unanswered question no longer makes a re-ask."""
    plan = {**PLAN, "questions": [{"n": 1, "question": "Entro quando va chiesta la restituzione?", "articles": []}]}
    call = Caller()
    got = WS.run_check(plan, text, MSGS, 1000, call)
    assert got["questions_unanswered"] == ([] if answered else [1]) and not call.seen
    assert got["reask_reason"] == "none" and got["reasked"] is False


def test_the_unused_passage_and_the_note_join_the_same_re_ask_without_esito(monkeypatch):
    _on(monkeypatch, "NOTE_REASK")
    text = "## Linea\n\nArt. 9100 c.c. e art. 9101 c.c.\n\n## VALUTAZIONE\n\nX."
    issue = {"9100 c.c.": [{"estremi": "Cass. civ. 9100/2031", "text": "Il depositario prova il fortuito."}]}
    call = Caller()
    got = WS.run_check(PLAN, text, MSGS, 1000, call, issue=issue, note="Nota: rileva l'art. 9102 c.c.")
    ask = call.seen[0][-1].content
    assert len(call.seen) == 1 and "ESITO" not in ask
    assert "per l'art. 9100 c.c., Cass. civ. 9100/2031: «Il depositario prova il fortuito.»" in ask
    assert "La nota di orientamento richiama l'art. 9102 c.c." in ask
    assert got["issue_unused_first"] == ["Cass. civ. 9100/2031"] and got["note_missing_first"] == ["9102 c.c."]


def test_the_assessment_is_recorded_never_re_asked_and_the_layout_checks_skipped(monkeypatch, logs):
    _on(monkeypatch, "WRITER_PLAN", "PLAN_ASSESSED", "OUTCOMES_NEED_FACT")
    text = "## Linea\n\nArt. 9100 c.c. e art. 9101 c.c.\n\n## Conclusioni\n\nNessuna valutazione."
    call = Caller()
    got = WS.run_check(PLAN, text, MSGS, 1000, call)
    assert not call.seen and got["assessment_found"] is False and got["reasked"] is False
    assert {d["step"] for e, d in logs if e == WS.SKIP_EVENT} == {"plan_layout", "plan_layout_held", "plan_assessment"}
    assert WP.layout_missing(text, PLAN) is True                    # the old check would have re-asked


def test_no_re_ask_word_of_the_short_form_names_an_esito():
    for name in ("REASK_UNTREATED", "REASK_UNTREATED_ALSO", "REASK_QUESTIONS", "REASK_QUESTIONS_ALSO", "REASK_ISSUE",
                 "REASK_ISSUE_ALSO", "REASK_ISSUE_ITEM"):
        assert "ESITO" not in getattr(WS, name).upper()


def test_the_line_match_re_ask_is_skipped_and_logged(monkeypatch, logs):
    _on(monkeypatch, WS.FLAG, "WRITER_LINE_MATCH")
    _, calls = _write(monkeypatch, prose="## Il deposito\n\nNessuna linea nominata (art. 9101 c.c.).")
    assert len(calls) == 1
    assert (WS.SKIP_EVENT, {"step": "line_match", "why": WS.WHY_LINE_MATCH}) in logs


def test_off_the_line_match_still_re_asks(monkeypatch):
    _on(monkeypatch, "WRITER_LINE_MATCH")
    _, calls = _write(monkeypatch, prose="## Il deposito\n\nNessuna linea nominata (art. 9101 c.c.).")
    assert len(calls) == 2


@pytest.mark.parametrize("flag, step", [("WRITER_MUST_USE", "must_use"), ("SECONDARY_ARGUED", "secondary_argued")])
def test_the_rewrites_by_title_are_skipped_and_logged(monkeypatch, logs, flag, step):
    _on(monkeypatch, WS.FLAG, flag)
    _, calls = _write(monkeypatch)
    assert len(calls) == 1 and any(e == WS.SKIP_EVENT and d["step"] == step for e, d in logs)


def test_the_write_uses_the_short_check_with_the_plan():
    src = inspect.getsource(O.write)
    assert "writer_short.run_check(plan59, raw, messages, limit, call or _default_call, short81" in src
    assert src.index("writer_short.run_check(") < src.index("writer_model.unroute()")


# --- 3. HEADER_CLEAN: part (a) removed --------------------------------------------------------------------------------

def test_the_header_never_takes_the_frame_s_role(monkeypatch):
    monkeypatch.setattr(CS, "enabled", lambda: True)
    monkeypatch.setattr(CS, "_client", lambda st: "difensore di Tizia Neri")
    monkeypatch.setattr(CS, "verified", lambda st: None)
    from src.rag import case_frame
    monkeypatch.setattr(case_frame, "bound", lambda st, field, *a: "attore" if field == "ruolo" else None)
    _on(monkeypatch, HC.FLAG)
    assert CS.header({}) == "Il parere è scritto per Tizia Neri."


# --- 4. CLIENT_JOINT ---------------------------------------------------------------------------------------------------

NAMES = ["Banca Gamma", "Tizio Neri", "Caia Rossi"]


@pytest.mark.parametrize("reply, label", [
    ("Tizio Neri e Banca Gamma", "Tizio Neri e Banca Gamma"),
    ("Assisto Tizio Neri, Caia Rossi e Banca Gamma.", "Tizio Neri, Caia Rossi e Banca Gamma"),
    ("tizio neri ed caia rossi", "tizio neri ed caia rossi"),
    ("Tizio Neri, Caia Rossi", "Tizio Neri, Caia Rossi"),
    ("Tizio Neri ma non Banca Gamma", ""),
    ("Tizio Neri e anche Banca Gamma", ""),
    ("Tizio Neri", "")])
def test_the_names_joined_as_written(monkeypatch, reply, label):
    hits = [n for n in NAMES if CL._name_in(n, reply)]
    assert CL.joint(reply, hits) == ""                   # off
    _on(monkeypatch, CL.JOINT_FLAG)
    assert CL.joint(reply, hits) == label


def _asked(monkeypatch):
    _on(monkeypatch, "LINE_CHOICE", "CLIENT_LINE")
    st = T70._bank_state(cliente={})
    st[LC.KEY] = {"status": LC.STATUS_CLIENT, "numbers": [1], "client_asked": 0,
                  "client_question": {"id": "parte_assistita", "text": "Chi assisti: Banca Gamma o Tizio Neri?",
                                      "names": ["Banca Gamma", "Tizio Neri"]}}
    monkeypatch.setattr(flow, "write_answer", lambda s, n: ("PARERE", []))
    monkeypatch.setattr(flow, "single_shot_done", lambda s, t, c, n, t0, t1: {"answer": t, "kind": "answer"})
    return st


def test_off_two_names_are_asked_again(monkeypatch):
    st = _asked(monkeypatch)
    out = CL.reply("Banca Gamma e Tizio Neri", st, 0.0)
    assert out["kind"] == LC.KIND_OFFER and out["answer"].startswith(CL.REASK)


def test_on_two_names_joined_are_joint_clients_and_the_answer_goes_on(monkeypatch, logs):
    st = _asked(monkeypatch)
    _on(monkeypatch, CL.JOINT_FLAG)
    out = CL.reply("Banca Gamma e Tizio Neri", st, 0.0)
    assert out == {"answer": "PARERE", "kind": "answer"}
    assert st["answered"]["parte_assistita"] == "Banca Gamma e Tizio Neri"
    assert st[CL.KEY]["passed"] and st[CL.KEY]["nome"] == "Banca Gamma e Tizio Neri"
    assert st[CL.KEY]["joint"] == ["Banca Gamma", "Tizio Neri"] and st[CL.KEY]["how"] == "avvocato"
    assert (CL.EVENT, {"step": "joint", "nome": "Banca Gamma e Tizio Neri", "names": ["Banca Gamma", "Tizio Neri"]}) \
        in logs


def test_on_one_name_as_before(monkeypatch):
    st = _asked(monkeypatch)
    _on(monkeypatch, CL.JOINT_FLAG)
    CL.reply("Tizio Neri", st, 0.0)
    assert st["answered"]["parte_assistita"] == "Tizio Neri" and "joint" not in st[CL.KEY]


# --- the copy ------------------------------------------------------------------------------------------------------------

def test_every_new_string_has_its_copy_row():
    rows = (ROOT / "scripts" / "copy_export.py").read_text(encoding="utf-8")
    for name in ("POINTS_LEAD", "REASK_UNTREATED", "REASK_UNTREATED_ALSO", "REASK_QUESTIONS", "REASK_QUESTIONS_ALSO",
                 "REASK_ISSUE", "REASK_ISSUE_ALSO", "REASK_ISSUE_ITEM", "WHY_FORM", "WHY_CLAIMS", "WHY_LINE_MATCH",
                 "WHY_MUST_USE", "WHY_SECONDARY", "WHY_LAYOUT", "WHY_ASSESSMENT"):
        assert f'("writer_short", "{name}"' in rows
    assert '"HEADER_ROLE"' not in rows
