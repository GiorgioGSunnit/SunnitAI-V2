"""v79.19.22: the answer's progress -- src/rag/progress.py (the events, kept in memory per session for the answer's
lifetime), its stage-meter listener, the synthetic end-to-end fixture's events in order (tests/_fixture_79_15_0.py on
the civil case: intake.request_intake -> interactive_flow.single_shot), and GET /api/chat/progress/{session_id} as
server-sent events for the session's own user only. Synthetic fixtures only (invented names and facts); no model, no
graph, no database.
"""

import json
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

from src.rag import answer_log, progress, stage_meter  # noqa: E402

STAGES = ["frame", "search", "grading", "analysis", "rulings", "writing", "done"]
USER_A = {"sub": "00000000-0000-0000-0000-00000000000a", "tenant_id": "00000000-0000-0000-0000-0000000000f1"}
USER_B = {"sub": "00000000-0000-0000-0000-00000000000b", "tenant_id": "00000000-0000-0000-0000-0000000000f1"}


@pytest.fixture(autouse=True)
def _clean():
    progress.reset()
    yield
    progress.reset()
    answer_log.bind(None)


def stages_of(sid):
    return [e["stage"] for e in progress.snapshot(sid)["events"]]


def test_the_events_only_move_forward_and_close_with_done():
    answer_log.bind("s-1")
    progress.start("s-1", "u")
    assert progress.emit("frame") and progress.emit("search") and progress.emit("search", "12 trovati")
    assert not progress.emit("search", "12 trovati")            # the same stage and detail: once
    assert not progress.emit("frame")                            # never backwards
    assert progress.emit("grading", "9 valutati") and not progress.emit("search", "3 trovati")
    assert not progress.emit("nowhere")
    progress.finish("s-1")
    snap = progress.snapshot("s-1")
    assert snap["done"] and snap["user"] == "u" and stages_of("s-1") == ["frame", "search", "search", "grading", "done"]
    assert [e["seq"] for e in snap["events"]] == [1, 2, 3, 4, 5]
    assert snap["events"][2] == {"type": "progress", "stage": "search", "label_it": "Cerco gli articoli",
                                 "detail": "12 trovati", "seq": 3}
    assert not progress.emit("writing")                          # a finished answer takes nothing more
    progress.start("s-1", "u")                                   # the next answer: emptied, numbered
    assert progress.snapshot("s-1")["answer"] == 2 and progress.snapshot("s-1")["events"] == []


def test_no_answer_bound_no_event_and_the_labels():
    assert not progress.emit("frame")                            # nothing bound: a no-op
    assert [label for _, label in progress.STAGES] == [
        "Leggo il caso", "Cerco gli articoli", "Valuto quali si applicano", "Costruisco la linea",
        "Verifico le pronunce", "Scrivo il parere", "Completato"]


def test_the_stage_meters_marks_open_the_stages():
    answer_log.bind("s-2")
    progress.start("s-2", "u")
    meter = stage_meter.Meter()
    for name in ("analysis", "route", "select", "grading", "topic_step", "grade_chosen", "settle_client",
                 "rulings_check", "opinion_writer", "citations"):
        meter.mark(name)
    assert stages_of("s-2") == ["frame", "search", "grading", "analysis", "rulings", "writing"]


def test_the_synthetic_fixtures_events_in_order(monkeypatch, tmp_path):
    """The civil fixture end to end (the real entry, round 1 faked): «Leggo il caso» from the intake, round 1's two
    counts, then the answer stage's marks -- the method's inputs read the rulings, its jobs write."""
    import _fixture_79_15_0 as H
    import test_v79_15_0_fixture_civil as civil
    answer_log.bind("fixture-1")
    progress.start("fixture-1", USER_A["sub"])
    try:
        run = H.run(monkeypatch, tmp_path, civil.case)
    finally:
        progress.finish("fixture-1")
    assert run["answer"]
    events = progress.snapshot("fixture-1")["events"]
    stages = [e["stage"] for e in events]
    assert list(dict.fromkeys(stages)) == STAGES
    assert stages == sorted(stages, key=progress.ORDER.get)
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    detail = {e["stage"]: e["detail"] for e in events if e["detail"]}
    assert detail["search"].endswith(" trovati") and detail["grading"].endswith(" valutati")
    assert all(e["label_it"] == progress.LABELS[e["stage"]] for e in events)


# --- the endpoint --------------------------------------------------------------------------------------------------------

@pytest.fixture
def client(monkeypatch, tmp_path):
    import src.chatbot.api as api
    from fastapi.testclient import TestClient
    from src.db.base import get_db
    monkeypatch.setattr(api.chatbot, "_sessions", {})
    monkeypatch.setattr(api.chatbot, "_sessions_file", str(tmp_path / "sessions.json"))
    monkeypatch.setattr(api.chatbot, "_save_sessions", lambda *a, **k: None)
    monkeypatch.setattr(api, "enforce_tenant_product_access", lambda *a: None)
    monkeypatch.setattr(api, "PROGRESS_POLL_S", 0.02)
    monkeypatch.setattr(api, "PROGRESS_WAIT_S", 5.0)
    who = {"user": USER_A}
    api.app.dependency_overrides[get_db] = lambda: None
    api.app.dependency_overrides[api.require_user] = lambda: who["user"]
    try:
        yield api, TestClient(api.app), who
    finally:
        api.app.dependency_overrides.pop(get_db, None)
        api.app.dependency_overrides.pop(api.require_user, None)


def _frames(response):
    out = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            out.append(json.loads(line[len("data: "):]))
    return out


def test_the_stream_sends_the_next_answers_events_in_order_then_ends(client):
    api, http, _ = client
    sid = api.chatbot.create_session(user_id=USER_A["sub"], tenant_id=USER_A["tenant_id"]).session_id

    def answer():
        time.sleep(0.2)                                          # the client subscribed first, as the frontend does
        answer_log.bind(sid)
        progress.start(sid, USER_A["sub"])
        for stage, detail in (("frame", ""), ("search", ""), ("search", "40 trovati"), ("grading", "12 valutati"),
                              ("analysis", ""), ("rulings", ""), ("writing", "")):
            progress.emit(stage, detail)
            time.sleep(0.03)
        progress.finish(sid)
    worker = threading.Thread(target=answer)
    worker.start()
    with http.stream("GET", f"/api/chat/progress/{sid}") as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        frames = _frames(r)
    worker.join()
    assert [f["stage"] for f in frames] == ["frame", "search", "search", "grading", "analysis", "rulings", "writing",
                                            "done"]
    assert frames[2]["detail"] == "40 trovati" and frames[-1]["type"] == "progress"


def test_an_answer_in_progress_is_replayed_from_its_first_event(client):
    api, http, _ = client
    sid = api.chatbot.create_session(user_id=USER_A["sub"], tenant_id=USER_A["tenant_id"]).session_id
    progress.start(sid, USER_A["sub"])
    progress.emit("frame", session_id=sid)
    progress.emit("search", session_id=sid)
    threading.Timer(0.2, lambda: progress.finish(sid)).start()
    with http.stream("GET", f"/api/chat/progress/{sid}") as r:
        frames = _frames(r)
    assert [f["stage"] for f in frames] == ["frame", "search", "done"]


def test_only_the_sessions_own_user_reads_it(client):
    api, http, who = client
    sid = api.chatbot.create_session(user_id=USER_A["sub"], tenant_id=USER_A["tenant_id"]).session_id
    who["user"] = USER_B
    assert http.get(f"/api/chat/progress/{sid}").status_code == 404
    api.app.dependency_overrides.pop(api.require_user)
    assert http.get(f"/api/chat/progress/{sid}").status_code == 401


def test_the_chat_handler_opens_the_answer_and_closes_it_with_done(client, monkeypatch):
    """_chat_impl: progress.start after the session is bound, «done» on the way out -- an answer that fails too."""
    import asyncio
    api, _, _ = client
    sid = api.chatbot.create_session(user_id=USER_A["sub"], tenant_id=USER_A["tenant_id"]).session_id

    async def fails(request, current_user, db):
        answer_log.bind(request.session_id)
        progress.start(request.session_id, current_user["sub"])
        progress.emit("frame")
        raise RuntimeError("the answer failed")
    monkeypatch.setattr(api, "_chat_answer", fails)
    with pytest.raises(RuntimeError):
        asyncio.run(api._chat_impl(api.ChatRequest(message="Un caso inventato.", session_id=sid), USER_A, None))
    assert stages_of(sid) == ["frame", "done"] and progress.snapshot(sid)["done"]
    src = Path(api.__file__).read_text(encoding="utf-8")
    assert "progress.start(session_id, _uid)" in src
