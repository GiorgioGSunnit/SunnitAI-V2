"""79.19.40.48.1: part 1 -- the timings' five fields uncut and the «stage_calls» line (no behaviour changed); part 2 --
GIVEN_BY_FRAME: a case the frame verified a party in, outside the request sentences, is given («caso», facts true).
Synthetic data only: invented parties written as initials, invented amounts."""
import inspect
import json
import time

import pytest

from src.rag import request_blueprint as rb, stage_meter, verbose_logger


# --- part 1: uncut fields ---------------------------------------------------------------------------------------------

def _emitted(monkeypatch, event, data):
    lines = []
    monkeypatch.setattr(verbose_logger.logger, "info", lambda msg, *a, **k: lines.append(msg))
    verbose_logger._emit(event, data)
    return lines[0]


def test_the_timings_five_fields_are_written_whole(monkeypatch):
    long = {f"stage_{i}_s": float(i) for i in range(40)}
    data = {k: long for k in ("round1", "round1_stages", "answer", "answer_stages", "counters")}
    data["other"] = long
    line = _emitted(monkeypatch, "interactive_single_shot_timings", data)
    for k in ("round1", "round1_stages", "answer", "answer_stages", "counters"):
        assert f"{k}={json.dumps(long)}" in line
    assert f"other={repr(long)[:100]}" in line          # any other field still cut at 100


def test_the_stage_calls_and_given_by_frame_lines_are_uncut():
    assert verbose_logger.FULL_EVENT_KEYS["stage_calls"] is None
    assert verbose_logger.FULL_EVENT_KEYS["given_by_frame"] is None


# --- part 1: the session and its summary ------------------------------------------------------------------------------

def _meter(label, marks, stages=None):
    m = stage_meter.Meter(label)
    m.marks = list(marks)
    for name, counts in (stages or {}).items():
        m._bucket(name).update(counts)
    return m


def _call(sess, meter, name, t0, t1, tin=100, tout=10):
    sess.calls.append({"meter": meter, "call": name, "t0": t0, "t1": t1, "in": tin, "out": tout})


def test_each_stage_has_its_calls_seconds_tokens_and_other():
    sess = stage_meter.Session()
    sess.started = 0.0
    r1 = _meter("round1", [(0.0, "analysis"), (10.0, "retrieval"), (30.0, stage_meter.END)],
                {"retrieval": {"graph": 12, "embed": 2}})
    sess.meters.append(r1)
    _call(sess, r1, "analyse", 1.0, 7.0, 200, 50)           # analysis: 6 s of 10
    _call(sess, r1, "grade", 12.0, 16.0, 300, 20)           # retrieval: two calls side by side, 12-18 busy
    _call(sess, r1, "grade", 13.0, 18.0, None, None)
    out = stage_meter.summary(sess, now=40.0)
    rows = {r["stage"]: r for r in out["stages"]}
    a, r = rows["analysis"], rows["retrieval"]
    assert (a["meter"], a["s"], a["calls"], a["calls_s"], a["longest_s"]) == ("round1", 10.0, 1, 6.0, 6.0)
    assert (a["tokens_in"], a["tokens_out"], a["side_by_side"], a["other_s"]) == (200, 50, 0, 4.0)
    assert (r["s"], r["calls"], r["calls_s"], r["longest_s"], r["side_by_side"]) == (20.0, 2, 9.0, 5.0, 2)
    assert r["other_s"] == 14.0                              # 20 s less the 6 s some call was in flight
    assert (r["graph"], r["embed"], r["tokens_in"], r["tokens_unknown"]) == (12, 2, 300, 1)
    assert out["totals"]["calls"] == 3 and out["totals"]["unattributed"] == 0 and out["totals"]["session_s"] == 40.0


def test_a_call_is_its_starting_stage_s_and_a_stage_marked_twice_adds_up():
    sess = stage_meter.Session()
    m = _meter("answer", [(0.0, "plan"), (5.0, "write"), (9.0, "plan"), (12.0, stage_meter.END)])
    sess.meters.append(m)
    _call(sess, m, "planner", 4.0, 8.0)                     # starts in plan, ends in write
    rows = {r["stage"]: r for r in stage_meter.summary(sess, now=12.0)["stages"]}
    assert rows["plan"]["s"] == 8.0 and rows["plan"]["calls"] == 1
    assert rows["write"]["calls"] == 0 and rows["write"]["other_s"] == 1.0     # 5-8 the call still in flight
    assert [r["stage"] for r in stage_meter.summary(sess, now=12.0)["stages"]] == ["plan", "write"]


def test_calls_no_stage_holds_are_given_by_their_llm_call_name_and_where():
    sess = stage_meter.Session()
    m = _meter("round1", [(10.0, "analysis"), (20.0, stage_meter.END)])
    sess.meters.append(m)
    _call(sess, m, "early_read", 5.0, 12.0)                 # before the first stage
    _call(sess, m, "prepare_side", 25.0, 27.0)              # after the meter stopped
    _call(sess, m, "prepare_side", 28.0, 29.0)
    _call(sess, None, "orphan", 30.0, 31.0)                 # counted on no meter at all
    foreign = stage_meter.Meter.__new__(stage_meter.Meter)  # a meter of no session (made outside one)
    foreign.marks, foreign.label = [(0.0, "x")], "old"
    _call(sess, foreign, "stale", 32.0, 33.0)
    out = stage_meter.summary(sess, now=40.0)
    got = {(u["where"], u["call"]): u["calls"] for u in out["unattributed"]}
    assert got == {("round1: before its first stage", "early_read"): 1, ("round1: after its last stage", "prepare_side"): 2,
                   ("no meter of the session", "orphan"): 1, ("no meter of the session", "stale"): 1}
    assert out["totals"]["unattributed"] == 5
    assert out["stages"][0]["calls"] == 0


def test_side_by_side_counts_calls_of_other_meters_and_an_open_meter_runs_to_its_end():
    sess = stage_meter.Session()
    r1 = _meter("round1", [(0.0, "analysis"), (10.0, stage_meter.END)])
    fr = _meter("first_read", [(0.0, "first_read")])
    fr.ended = 8.0
    sess.meters += [r1, fr]
    _call(sess, r1, "analyse", 1.0, 3.0)
    _call(sess, fr, "read", 2.0, 8.0)
    rows = stage_meter.summary(sess, now=50.0)["stages"]
    assert [(r["meter"], r["stage"], r["s"], r["side_by_side"]) for r in rows] == [
        ("round1", "analysis", 10.0, 1), ("first_read", "first_read", 8.0, 1)]
    assert "open" not in rows[1]
    fr.ended = None
    assert stage_meter.summary(sess, now=50.0)["stages"][1] == {**rows[1], "s": 50.0, "other_s": 44.0, "open": True}


def test_a_meter_made_in_a_session_joins_it_and_calls_record_with_exact_times():
    with stage_meter.session() as sess:
        m = stage_meter.Meter("round1")
        with m.active():
            m.mark("analysis")
            t = time.time()
            stage_meter.call("fixed_name", 0.0, 10, 2, started=t, llm_name="asking_fn")
            time.sleep(0.001)
            m.stop()
    assert stage_meter.current_session() is None
    assert sess.meters == [m] and [c["call"] for c in sess.calls] == ["asking_fn"]
    assert m.calls[0]["call"] == "fixed_name"               # the meter's own record unchanged
    row = stage_meter.summary(sess)["stages"][0]
    assert row["calls"] == 1 and row["tokens_in"] == 10


def test_the_meters_own_call_record_and_log_are_unchanged():
    m = stage_meter.Meter()
    with m.active():
        m.mark("analysis")
        stage_meter.call("x", 1.0, 3, 4)
        m.stop()
    assert set(m.calls[0]) == {"stage", "call", "s", "in", "out", "at"}
    log = m.as_log()
    assert set(log) == {"analysis_s", "total_s", "analysis_calls", "analysis_tokens_in", "analysis_tokens_out",
                        "total_llm", "total_embed", "total_graph"}
    assert set(log["analysis_calls"][0]) == {"call", "s", "in", "out", "at"}


def test_the_stage_call_records_the_name_of_the_llm_call_line():
    from src.rag import ai_chat

    def fit_step():                     # a step calling the model directly, as applicability._default_call does
        ai_chat._stage_call("applicability_fit", time.time() - 0.2, None)
    with stage_meter.session() as sess:
        m = stage_meter.Meter("answer")
        with m.active():
            m.mark("fit")
            fit_step()
            m.stop()
    assert [c["call"] for c in sess.calls] == ["fit_step"]
    assert m.calls[0]["call"] == "applicability_fit"


def test_single_shot_runs_in_a_session_and_the_line_is_logged_only_with_one(monkeypatch):
    from src.rag import interactive_flow as flow
    assert getattr(flow.single_shot, "__wrapped__", None) is not None
    assert "single_shot_timings(state, t0, t1)" in inspect.getsource(flow.single_shot_done)     # .69: the tail
    logged = []
    monkeypatch.setattr(flow, "_log", lambda event, data=None, *a, **k: logged.append((event, data, k)))
    assert flow.stage_calls_log() is None and logged == []
    with stage_meter.session():
        got = flow.stage_calls_log()
    assert logged == [("stage_calls", got, {"bare": True})] and set(got) == {"stages", "unattributed", "totals"}


def test_single_shot_timings_writes_the_stage_calls_line_after_the_timings(monkeypatch):
    from src.rag import interactive_flow as flow
    logged = []
    monkeypatch.setattr(flow, "_log", lambda event, data=None, *a, **k: logged.append(event))
    monkeypatch.setattr(flow, "case_counters", lambda state, total: {})
    with stage_meter.session():
        flow.single_shot_timings({}, time.time() - 2, time.time() - 1)
    assert logged == ["single_shot_timings", "stage_calls"]
    logged.clear()
    flow.single_shot_timings({}, time.time() - 2, time.time() - 1)
    assert logged == ["single_shot_timings"]


def test_the_first_read_meter_is_labelled_and_ended():
    from src.rag import case_read
    with stage_meter.session() as sess:
        pending = case_read.Pending("testo", reader=lambda *a: {"hypotheses": []})
        pending._future.result(timeout=5)
    assert pending.meter.label == "first_read" and pending.meter.ended is not None
    assert pending.meter in sess.meters


# --- part 2: GIVEN_BY_FRAME -------------------------------------------------------------------------------------------

STORY = ("M.R., commerciante di trentotto anni, acquista un lotto di trenta orologi di marca privi di qualsiasi "
         "documentazione al prezzo complessivo di 3.000 euro, pur conoscendone il valore di mercato pari ad almeno "
         "25.000 euro. M.R. custodisce gli orologi nel retrobottega del proprio negozio e rivende dieci esemplari a "
         "clienti abituali per 900 euro ciascuno, emettendo scontrini con una descrizione generica della merce. ")
ASK = ("Assunte le vesti del difensore di M.R., si individuino i profili di rilevanza penale della vicenda e si "
       "delinei una linea difensiva.")
MSG = STORY + ASK
VERIFIED = ["parti", "cliente", "ruolo", "rito", "addebito_o_domanda", "quesiti"]


def _frame(parties=("M.R.",), status="ok", verified=VERIFIED, **party):
    return {"status": status, "verified": list(verified),
            "frame": {"parti": [{"nome": p, "lato": "cliente", "ruolo_nel_fatto": "", **party} for p in parties]}}


@pytest.fixture
def run(monkeypatch):
    from src.rag import intake
    events = []
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.setenv("CASE_FRAME", "true")
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: events.append((event, data)))

    def go(message, frame, on=True):
        if on:
            monkeypatch.setenv("GIVEN_BY_FRAME", "true")
        else:
            monkeypatch.delenv("GIVEN_BY_FRAME", raising=False)
        monkeypatch.setattr(intake, "read_frame", lambda *a, **k: frame)
        events.clear()
        got = intake.request_intake(message)
        return got, [d for e, d in events if e == rb.GIVEN_FRAME_EVENT]
    return go


def test_the_switch_is_a_conftest_flag_and_off_by_default():
    import conftest
    assert rb.GIVEN_FRAME_FLAG == "GIVEN_BY_FRAME" and "GIVEN_BY_FRAME" in conftest.FLAGS
    assert rb.given_by_frame_on() is False


def test_the_rules_read_no_event_in_a_present_tense_story_of_initials():
    # what made «niente» (the report): no past form, date or sequence word; the present is an event only after a
    # school name (Tizio …); initials are no party of any rule -- so no sentence about a party either
    from src.rag import intake
    sig = intake._signals(MSG)
    assert sig["events"] == 0 and sig["parties"] == []
    assert rb.narrated(MSG)["narrated"] is False and rb.given_of(MSG, "") == "niente"
    assert intake.narrates_facts(MSG, sig) is False


def test_on_a_three_sentence_case_is_given_and_takes_the_narrated_route(run):
    got, logs = run(MSG, _frame())
    bp = got["blueprint"]
    assert (bp["given"], bp["asked"], bp["request_sentences"]) == ("caso", "parere", ["S3"])
    assert got["facts"] is True and got["route"] == "case_first" and got["case_in"] == "message"
    assert logs == [{"field": "facts", "was": False, "now": True, "ids": ["S1", "S2"]},
                    {"field": "given", "was": "niente", "now": "caso", "ids": ["S1", "S2"]}]


def test_off_the_same_request_is_as_on_48(run):
    got, logs = run(MSG, _frame(), on=False)
    assert got["blueprint"]["given"] == "niente" and got["facts"] is False and got["route"] == rb.ROUTE_ASK
    assert logs == []


def test_a_request_alone_stays_as_today(run):
    # «scrivimi un parere sulla truffa»: «niente», and the route of .48 -- «scrivimi» is the intake's generation rule
    # (asked «atto» by the intake's reading, route generation), not ask_case; «mi serve un parere …» is ask_case
    for msg in ("scrivimi un parere sulla truffa", "Mi serve un parere sulla truffa"):
        off, _ = run(msg, _frame(parties=()), on=False)
        got, logs = run(msg, _frame(parties=()))
        assert got["blueprint"]["given"] == "niente" and logs == []
        assert (got["route"], got["deliverable"], got["facts"]) == (off["route"], off["deliverable"], off["facts"])
    assert run("Mi serve un parere sulla truffa", _frame(parties=()))[0]["route"] == rb.ROUTE_ASK
    assert run("scrivimi un parere sulla truffa", _frame(parties=()))[0]["route"] == "generation"


def test_a_party_named_only_in_the_request_sentence_is_no_case(run):
    msg = "Scrivimi un parere sulla truffa subita da M.R."
    got, logs = run(msg, _frame())
    assert got["blueprint"]["given"] == "niente" and got["facts"] is False and logs == []


@pytest.mark.parametrize("frame", [_frame(status="timeout"), _frame(verified=["cliente", "quesiti"]),
                                   _frame(parties=("Z.Q.",)), None])
def test_no_ok_frame_or_no_verified_party_in_the_story_changes_nothing(run, frame):
    got, logs = run(MSG, frame)
    assert got["blueprint"]["given"] == "niente" and got["facts"] is False and logs == []


def test_a_party_cited_by_sentence_ids_counts_as_named(monkeypatch):
    from src.rag import case_frame
    monkeypatch.setenv("GIVEN_BY_FRAME", "true")
    numbers = case_frame.numbered_sentences(MSG)
    story_id = next(x["id"] for x in numbers if x["text"].startswith("M.R. custodisce"))
    frame = _frame(parties=("il rivenditore",), frasi=[story_id])      # its name not in the text as written
    assert rb.frame_case_ids(frame, MSG) == ["S2"]
    assert rb.frame_case_ids(_frame(parties=("il rivenditore",)), MSG) == []


def test_given_by_frame_never_raises(monkeypatch):
    monkeypatch.setenv("GIVEN_BY_FRAME", "true")
    monkeypatch.setattr(rb, "frame_case_ids", lambda *a: (_ for _ in ()).throw(RuntimeError("x")))
    assert rb.given_by_frame("given", "niente", "caso", _frame(), MSG) == "niente"
