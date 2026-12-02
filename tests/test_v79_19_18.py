"""v79.19.18, on v79.19.17: the answer's log -- [sid=<session>] on every pipeline log line of an answer (verbose_logger's
lines, every logging record, the thread pools' tasks), and one summary line at the end of every answer:
Query: <first 100 chars> | retrieved: N | graded 2+: N | at the writer: art. … (grade/road) | withheld: art. …
(reason) | writer checks: removed N, flagged N | fit timeouts: T (retried R, recovered V, still out U) | seconds: round1 N, writer N. Logging only. Synthetic fixtures only
(invented names and facts); no model, no graph, no database.
"""

import asyncio
import contextvars
import inspect
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from src.rag import answer_log as AL, verbose_logger  # noqa: E402

SID = "3f2a9c1e-7b44-4d0e-9a51-2c6f0e8d1b77"
QUERY = ("Sono proprietaria di un appartamento nel condominio di via dei Tigli 4 e all'assemblea del 6 ottobre "
         "sono stati approvati lavori al tetto per 120.000 euro: posso impugnare la delibera?")


def isolated(fn, *args):
    """fn in a context of its own: a session bound there never reaches the other tests."""
    return contextvars.copy_context().run(fn, *args)


def state():
    """An invented condominium case's state after the opinion writer."""
    return {
        "retrieved": ["1137 c.c.", "1136 c.c.", "2377 c.c.", "1123 c.c.", "21 c.c.", "702 c.p.c.", "585 c.p.p."],
        "round1_graded": {"1137 c.c.": 3, "1136 c.c.": 2, "2377 c.c.": 2, "1123 c.c.": 2, "21 c.c.": 3,
                          "702 c.p.c.": 2, "1105 c.c.": 1},
        "records": {"1137 c.c.": {"grade": 3}, "1136 c.c.": {"grade": 2}, "21 c.c.": {"grade": 3},
                    "702 c.p.c.": {"grade": 2}, "2377 c.c.": {"grade": 2}, "1123 c.c.": {"grade": 2}},
        "opinion_writer": {
            "articles": ["1137 c.c.", "21 c.c.", "1136 c.c."], "seconds": 61.4, "omitted": ["702 c.p.c."],
            "material": {"lines": ["1137 c.c."], "general_part": [], "grade3": ["21 c.c."],
                         "grade2": ["1136 c.c.", "702 c.p.c."],
                         "grade2_why": {"1136 c.c.": "confermato dal giudizio di applicabilità",
                                        "702 c.p.c.": "procedura del rito"},
                         "grade2_withheld": ["1123 c.c."], "fit_rejected": ["2377 c.c."]},
            "checks": {"articles_removed": [{"articles": ["1418 c.c."]}], "rulings_stripped": ["Cass. 1/2020"],
                       "terms_flagged": [{"terms": ["entro 30 giorni"]}, {"terms": ["dal 6 ottobre"]}]}},
        "single_shot_timings": {"round1_s": 141.2, "answer_s": 98.0},
        "timings": {"analysis_s": 40.0, "retrieval_s": 100.0, "writer_s": 7.0},
    }


WANT = (f"Query: {' '.join(QUERY.split())[:100]} | retrieved: 7 | graded 2+: 6 | "
        "at the writer: art. 1137 c.c. (3/line), art. 21 c.c. (3/grade 3), "
        "art. 1136 c.c. (2/confermato dal giudizio di applicabilità) | "
        "withheld: art. 2377 c.c. (fit no), art. 1123 c.c. (grade 2, no road), art. 702 c.p.c. (size limit) | "
        "writer checks: removed 1, flagged 2 | fit timeouts: - | seconds: round1 141.2, writer 61.4.")


def test_the_summary_line_of_a_case_first_answer():
    assert AL.summary_line(QUERY, state()) == WANT
    assert len(AL.query_text(QUERY)) == 100 and AL.query_text("  a\n b  ") == "a b"
    assert AL.art("21 Disciplina Organica dei Contratti di Lavoro 2026") == "art. 21 d.lgs. 81/2015"


def test_the_summary_line_without_the_opinion_writer_and_without_a_state():
    s = {"retrieved": ["1137 c.c."], "topics": [{"grades": {"1137 c.c.": 3, "1136 c.c.": 1}}],
         "records": {"1137 c.c.": {"grade": 3}, "1124 c.c.": {"grade": 1, "dropped": "non scrivibile"}},
         "timings": {"round1_s": 50.0, "writer_s": 20.5}}
    assert AL.summary_line("Domanda breve", s) == (
        "Query: Domanda breve | retrieved: 1 | graded 2+: 1 | at the writer: art. 1137 c.c. (3/record) | "
        "withheld: art. 1124 c.c. (non scrivibile) | writer checks: - | fit timeouts: - | seconds: round1 50.0, writer 20.5.")
    assert AL.summary_line("Che cos'è l'usucapione?", None) == (
        "Query: Che cos'è l'usucapione? | retrieved: - | graded 2+: - | at the writer: - | withheld: - | "
        "writer checks: - | fit timeouts: - | seconds: round1 -, writer -.")
    assert AL.seconds({"timings": {"analysis_s": 40.0, "retrieval_s": 100.0}}) == (140.0, None)


def test_the_prefix_on_the_verbose_lines(monkeypatch, capsys):
    monkeypatch.setattr(verbose_logger, "VERBOSE", True)

    def run():
        AL.bind(SID)
        verbose_logger.vlog("interactive_grading", {"n": 3})
        assert AL.prefix() == f"[sid={SID}] " and AL.prefix("x y%z") == "[sid=xyz] "
    isolated(run)
    verbose_logger.vlog("interactive_grading", {"n": 4})           # no session bound here: no prefix
    lines = [x for x in capsys.readouterr().out.splitlines() if "interactive_grading" in x]
    assert lines[0].startswith(f"[sid={SID}] [VERBOSE:interactive_grading]")
    assert lines[1].startswith("[VERBOSE:interactive_grading]")


def test_every_logging_record_and_every_pool_task_carry_the_session(caplog):
    AL.install()
    AL.install()                                                  # once per process
    other = contextvars.ContextVar("other_state", default="unset")
    log = logging.getLogger("src.rag.some_stage")

    def run():
        AL.bind(SID)
        other.set("the request's")
        log.warning("grading: %d articles", 5)
        log.warning(f"[sid={SID}] already prefixed")
        with ThreadPoolExecutor(max_workers=1) as pool:
            seen = pool.submit(lambda: (AL.SID.get(), other.get())).result()
            mapped = list(pool.map(lambda x: AL.prefix() + str(x), [1, 2]))
            log_in_worker = pool.submit(log.warning, "worker line")
            log_in_worker.result()
        return seen, mapped
    with caplog.at_level(logging.WARNING, logger="src.rag.some_stage"):
        seen, mapped = isolated(run)
        log.warning("outside any answer")
    assert seen == (SID, "unset")             # the session only: no other context variable reaches the worker
    assert mapped == [f"[sid={SID}] 1", f"[sid={SID}] 2"]
    msgs = [r.getMessage() for r in caplog.records]
    assert msgs == [f"[sid={SID}] grading: 5 articles", f"[sid={SID}] already prefixed", f"[sid={SID}] worker line",
                    "outside any answer"]
    with ThreadPoolExecutor(max_workers=1) as pool:              # a worker reused after an answer: no session left
        assert pool.submit(AL.SID.get).result() is None


def test_one_summary_line_at_the_end_of_every_answer(monkeypatch, capsys):
    import src.chatbot.api as api
    src = inspect.getsource(api._chat_answer)          # the session bound before the request's first line
    assert src.index("answer_log.bind(session_id)") < src.index('vlog("request_start"')
    assert "answer_log.note_state(result.get(\"state\"))" in inspect.getsource(api._interactive_reply)

    async def answer(request, current_user, db):
        AL.bind(SID)
        api.answer_log.note_state(state())
        return api.ChatResponse(session_id=SID, answer="Il parere.", original_query=request.message,
                                resolved_query=request.message)

    async def old_path(request, current_user, db):
        AL.bind("s-2")
        return api.ChatResponse(session_id="s-2", answer="L'usucapione è…", original_query=request.message,
                                resolved_query=request.message)
    monkeypatch.setattr(api, "_chat_answer", answer)
    body = asyncio.run(api._chat_impl(api.ChatRequest(message=QUERY), None, None))
    assert body.answer == "Il parere."
    monkeypatch.setattr(api, "_chat_answer", old_path)
    asyncio.run(api._chat_impl(api.ChatRequest(message="Che cos'è l'usucapione?"), None, None))
    lines = [x for x in capsys.readouterr().out.splitlines() if "Query: " in x]
    assert lines == [f"[sid={SID}] {WANT}",
                     "[sid=s-2] Query: Che cos'è l'usucapione? | retrieved: - | graded 2+: - | at the writer: - | "
                     "withheld: - | writer checks: - | fit timeouts: - | seconds: round1 -, writer -."]
