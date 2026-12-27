"""79.19.40.49: knowing whether an opinion or an act is asked -- part 1 REQUEST_OBJECT_DECIDES (what a verb of writing
governs decides), part 2 REQUEST_CONFIRM (a reading not certain: one question, its reply settles «asked»), part 3
ANSWER_STATES_REQUEST (the computed part's first line says what was read), part 4 CLIENT_INITIALS (a client written as
initials read whole), and scripts/blueprint_report.py --expect / --switches. Every switch default off. Synthetic data
only: invented parties, invented places, no real matter."""
import asyncio
import inspect
import json
import os
from types import SimpleNamespace

import pytest

from src.rag import act_drafting as AD, intake, interaction_copy as C, interactive_flow as flow, \
    request_blueprint as RB, verbose_logger

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLAGS_MD = open(os.path.join(ROOT, "docs", "FLAGS.md"), encoding="utf-8").read()
LIMITS_MD = open(os.path.join(ROOT, "docs", "LIMITS.md"), encoding="utf-8").read()
COPY_MD = open(os.path.join(ROOT, "docs", "copy_review.md"), encoding="utf-8").read()

SWITCHES = ("REQUEST_OBJECT_DECIDES", "REQUEST_CONFIRM", "ANSWER_STATES_REQUEST", "CLIENT_INITIALS")

CASE_DENIAL = "Il sig. Bianchi ha ricevuto dal comune di Valfonda un diniego del permesso di costruire il 3 marzo."
FAMMI = f"{CASE_DENIAL} Fammi sapere come muovermi."
REDIGI = f"{CASE_DENIAL} Redigi l'atto più opportuno."
EVERYDAY = ("Il comune di Valfonda ha negato il permesso al sig. Bianchi. Il cliente vuole prendere atto della "
            "decisione, cosa conviene fare?")


def _no_model(_messages):
    raise RuntimeError("model refused (test)")


@pytest.fixture
def types_on(monkeypatch):
    monkeypatch.setenv("REQUEST_TYPES", "true")
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(RB, "_default_call", _no_model)


@pytest.fixture
def object_on(types_on, monkeypatch):
    monkeypatch.setenv("REQUEST_OBJECT_DECIDES", "true")


@pytest.fixture
def confirm_on(object_on, monkeypatch):
    monkeypatch.setenv("REQUEST_CONFIRM", "true")


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


def _read(message, upload=""):
    return intake.request_intake(message, upload)


# --- all four default off ------------------------------------------------------------------------------------------------

def test_the_four_switches_are_default_off(monkeypatch):
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    assert not (RB.object_decides_on() or RB.confirm_on() or RB.states_request_on() or RB.initials_on())


def test_the_switches_are_flag_constants_conftest_sees():
    for const, name in (("OBJECT_FLAG", "REQUEST_OBJECT_DECIDES"), ("CONFIRM_FLAG", "REQUEST_CONFIRM"),
                        ("STATES_FLAG", "ANSWER_STATES_REQUEST"), ("INITIALS_FLAG", "CLIENT_INITIALS")):
        assert getattr(RB, const) == name


# --- part 1: the thing asked for decides ---------------------------------------------------------------------------------

def test_1_scrivimi_un_parere_is_an_opinion(object_on):
    got = _read("Scrivimi un parere sulla truffa.")
    assert got["blueprint"]["asked"] == "parere" and got["deliverable"] != "atto"
    assert got["blueprint"]["request_object"]["verbs"] == ["scrivimi"]


def test_1_a_draft_of_an_appeal_is_an_act_named(object_on):
    got = _read("Mi serve una bozza di ricorso contro il diniego.")
    bp = got["blueprint"]
    assert bp["asked"] == "atto" and bp["act"] == {"named": True, "name": "ricorso"}


def test_1_both_named_both_asked_the_act_first(object_on):
    bp = _read("Redigi parere e atto di citazione.")["blueprint"]
    assert bp["asked"] == "atto" and bp["also"] == ["parere"]
    assert bp["act"]["name"] == "atto di citazione"


def test_1_a_verb_governing_nothing_nameable_is_not_settled_by_the_rules(object_on):
    bp = _read("Scrivimi qualcosa sul caso.")["blueprint"]
    assert bp["by"] != RB.RULE and bp["asked"] != "atto"
    assert RB.object_reading("Scrivimi qualcosa sul caso.") == {"verbs": ["scrivimi"], "objects": []}


def test_1_the_intakes_deliverable_follows_asked_and_is_logged(object_on, logged):
    got = _read("Scrivimi un parere sulla truffa.")
    line = next(d for e, d in logged if e == RB.OBJECT_EVENT)
    assert line["verb"] == ["scrivimi"] and line["object"] == ["parere"]
    assert line["asked_before"] == "atto" and line["asked_after"] == "parere"
    assert line["deliverable_before"] == "atto" and got["deliverable"] == line["deliverable_after"] == "parere"


def test_1_object_reading_forms():
    r = RB.object_reading
    assert [o["kind"] for o in r("Prepara una breve consulenza sulla vicenda")["objects"]] == ["parere"]
    assert [o["kind"] for o in r("Predisponi l'atto di appello")["objects"]] == ["atto"]
    assert r("Stendi una diffida al condominio")["objects"][0]["phrase"].startswith("diffida")
    assert r("Fammi un'analisi del contratto")["objects"][0]["kind"] == "parere"
    assert r("Il cliente scrive al comune")["verbs"] == []


@pytest.mark.parametrize("message", ["Scrivimi un parere sulla truffa.",
                                     "Mi serve una bozza di ricorso contro il diniego.",
                                     "Redigi parere e atto di citazione.", "Scrivimi qualcosa sul caso."])
def test_1_switch_off_reads_as_before(types_on, logged, message):
    got = _read(message)
    assert "request_object" not in got["blueprint"]
    assert not any(e == RB.OBJECT_EVENT for e, _ in logged)
    assert got["route"] != RB.ROUTE_CONFIRM and "confirm" not in got


def test_1_switch_off_today_s_readings_kept(types_on):
    assert _read("Scrivimi un parere sulla truffa.")["deliverable"] == "atto"         # as on .48.1
    assert _read("Redigi parere e atto di citazione.")["blueprint"]["asked"] == "parere"


# --- part 2: not certain, asked once -------------------------------------------------------------------------------------

def test_2_u1_a_narrated_case_and_a_failing_model_ask_the_question(confirm_on):
    got = _read(FAMMI)
    assert got["route"] == RB.ROUTE_CONFIRM and got["confirm"]["why"] == ["U1"]
    assert got["blueprint"]["by"] == RB.DEFAULT and got["route_unconfirmed"] == intake.CASE_FIRST


def test_2_u3_an_unnamed_act_and_no_stage_ask_the_question(confirm_on):
    got = _read(REDIGI)
    assert got["route"] == RB.ROUTE_CONFIRM and "U3" in got["confirm"]["why"]


def test_2_u4_prendere_atto_is_no_act_and_no_question(confirm_on):
    got = _read(EVERYDAY)
    assert got["blueprint"]["asked"] != "atto" and got["route"] != RB.ROUTE_CONFIRM


def test_2_u4_reason_on_everyday_words_alone():
    assert RB.everyday_only("Il cliente vuole prendere atto della decisione.")
    assert RB.everyday_only("Il danno è in atto da mesi.")
    assert not RB.everyday_only("Il cliente vuole prendere atto della decisione; redigi l'atto di appello.")
    assert not RB.everyday_only("Prepara un ricorso al TAR.")
    bp = {"asked": "atto", "by": RB.RULE, "act": {"named": False}, "request_sentences": ["S1"], "stage": "",
          "stage_from": "intake"}
    assert "U4" in RB.confirm_reasons(bp, {"deliverable": "atto"}, "Il cliente deve dare atto del pagamento.")


def test_2_u2_the_intake_and_the_blueprint_disagree():
    bp = {"asked": "parere", "by": RB.RULE, "act": {}}
    assert RB.confirm_reasons(bp, {"deliverable": "atto"}, "x") == ["U2"]
    assert RB.confirm_reasons({**bp, "by": RB.USER}, {"deliverable": "atto"}, "x") == []


def test_2_a_certain_request_asks_nothing(confirm_on):
    for message in ("Mi serve una bozza di ricorso contro il diniego.", "Scrivimi un parere sulla truffa.",
                    f"{CASE_DENIAL} Scrivi un parere sulle possibilità di impugnare il diniego."):
        got = _read(message)
        assert got["route"] != RB.ROUTE_CONFIRM and "confirm" not in got, message


def test_2_a_certain_request_routes_as_with_the_switch_off(object_on, monkeypatch):
    message = "Mi serve una bozza di ricorso contro il diniego."
    off = _read(message)
    monkeypatch.setenv("REQUEST_CONFIRM", "true")
    on = _read(message)
    assert (on["route"], on["deliverable"], on["blueprint"]) == (off["route"], off["deliverable"], off["blueprint"])


def test_2_the_act_drafting_opinion_is_no_disagreement(confirm_on, monkeypatch):
    monkeypatch.delenv("ACT_DRAFTING", raising=False)
    got = _read(f"{CASE_DENIAL} Redigi il ricorso al TAR contro il diniego.")
    assert got["blueprint"]["asked"] == "atto" and got.get("act_drafting") is False
    assert got["route"] != RB.ROUTE_CONFIRM


@pytest.mark.parametrize("reply, asked, act, settled", [
    ("un parere", "parere", "", True), ("Parere", "parere", "", True), ("Atto", "atto", "", True),
    ("un ricorso al TAR", "atto", "ricorso al TAR", True), ("vorrei l'atto di citazione", "atto", "atto di citazione",
                                                            True),
    ("boh, vedi tu", "parere", "", False)])
def test_2_the_reply_read_as_the_answer(reply, asked, act, settled):
    got = RB.confirm_answer(reply)
    assert (got["asked"], got["act"]["name"], got["settled"]) == (asked, act, settled)


def test_2_the_reply_sets_asked_the_first_message_stays_the_case(confirm_on):
    got = intake.request_intake(REDIGI, settled=RB.confirm_answer("un ricorso al TAR"))
    bp = got["blueprint"]
    assert bp["asked"] == "atto" and bp["act"] == {"named": True, "name": "ricorso al TAR"}
    assert bp["by"] == RB.USER and bp["given"] == "caso" and got["route"] != RB.ROUTE_CONFIRM


def test_2_the_card_is_the_interactive_question_form():
    card = RB.confirm_card(["U1"])
    q = card["questions"][0]
    assert q["kind"] == RB.CONFIRM_KIND and q["choices"] == ["Parere", "Atto"] and q["free_text"] is True
    assert q["text"] == RB.CONFIRM_QUESTION and card["state"] == RB.CONFIRM_ID


# --- part 2: the API's turns ---------------------------------------------------------------------------------------------

class _Session:
    def __init__(self, messages=()):
        self.messages = list(messages)
        self.session_language, self.title, self._dirty, self.anchors = "it", "t", False, {}

    def add_message(self, role, content, metadata=None):
        self.messages.append(SimpleNamespace(role=role, content=content, metadata=metadata))

    def _summarize_if_needed(self):
        return None


@pytest.fixture
def api(monkeypatch):
    import src.chatbot.api as api
    monkeypatch.setattr(api.chatbot, "_save_sessions", lambda *a, **k: None)
    monkeypatch.setattr(api, "_get_cached_sections", lambda s: [])
    return api


def _interactive_only(api, monkeypatch, session, started):
    monkeypatch.setattr(api.chatbot, "get_session", lambda sid, user_id=None, db=None: session)
    monkeypatch.setattr(api, "_interactive_on", lambda: True)
    monkeypatch.setattr(api, "_interactive_document", lambda *a, **k: None)

    async def no_follow_up(*a, **k):
        return None

    async def start(sess, session_id, message, lang, case=None, user_meta=None, intake=None):
        started.append({"message": message, "intake": intake})
        sess.add_message("user", message, metadata={"intake": {}})
        sess.add_message("assistant", "PARERE", metadata={"type": "interactive"})
        return api.ChatResponse(session_id=session_id, answer="PARERE", original_query=message,
                                resolved_query=message, session_language="it")
    monkeypatch.setattr(api, "_interactive_follow_up", no_follow_up)
    monkeypatch.setattr(api, "_interactive_start", start)


def test_api_u1_the_question_then_the_reply_runs_the_first_message_as_an_opinion(api, monkeypatch, confirm_on, logged):
    monkeypatch.setattr(api, "vlog", lambda event, data=None, *a, **k: logged.append((event, data)))
    session, started = _Session(), []
    _interactive_only(api, monkeypatch, session, started)
    first = asyncio.run(api._chat_impl(api.ChatRequest(message=FAMMI, session_id="sid"), None, None))
    assert first.answer == RB.CONFIRM_QUESTION and first.status_messages == ["request_confirm"]
    assert first.interaction["questions"][0]["choices"] == ["Parere", "Atto"] and not started
    assert session.messages[-1].metadata["type"] == "request_confirm"
    got = asyncio.run(api._chat_impl(api.ChatRequest(message="un parere", session_id="sid"), None, None))
    assert got.answer == "PARERE" and started[0]["message"] == FAMMI
    bp = started[0]["intake"]["blueprint"]
    assert bp["asked"] == "parere" and bp["by"] == RB.USER
    assert [m.content for m in session.messages] == [FAMMI, RB.CONFIRM_QUESTION, "un parere", "PARERE"]
    line = next(d for e, d in logged if e == RB.CONFIRM_EVENT)
    assert line == {"why": ["U1"], "asked_before": "parere", "asked_after": "parere", "act": None, "reply_chars": 9}


def test_api_the_question_is_never_asked_twice(api, monkeypatch, confirm_on):
    session, started = _Session(), []
    _interactive_only(api, monkeypatch, session, started)
    asyncio.run(api._chat_impl(api.ChatRequest(message=FAMMI, session_id="sid"), None, None))
    asyncio.run(api._chat_impl(api.ChatRequest(message="un parere", session_id="sid"), None, None))
    again = asyncio.run(api._chat_impl(api.ChatRequest(message=REDIGI, session_id="sid"), None, None))
    assert again.answer != RB.CONFIRM_QUESTION
    assert sum(1 for m in session.messages if (m.metadata or {}).get("type") == "request_confirm") == 1


def test_api_a_reply_that_settles_nothing_is_an_opinion_logged(api, monkeypatch, confirm_on, logged):
    monkeypatch.setattr(api, "vlog", lambda event, data=None, *a, **k: logged.append((event, data)))
    session, started = _Session(), []
    _interactive_only(api, monkeypatch, session, started)
    asyncio.run(api._chat_impl(api.ChatRequest(message=FAMMI, session_id="sid"), None, None))
    asyncio.run(api._chat_impl(api.ChatRequest(message="vedi tu", session_id="sid"), None, None))
    line = next(d for e, d in logged if e == RB.CONFIRM_EVENT)
    assert line["asked_after"] == "parere" and line["unsettled"] == RB.CONFIRM_UNSETTLED
    assert started[0]["intake"]["blueprint"]["asked"] == "parere"


def test_api_switch_off_no_question(api, monkeypatch, object_on):
    session, started = _Session(), []
    _interactive_only(api, monkeypatch, session, started)
    got = asyncio.run(api._chat_impl(api.ChatRequest(message=FAMMI, session_id="sid"), None, None))
    assert got.answer == "PARERE" and started[0]["message"] == FAMMI


def test_api_the_three_dispatch_points_know_the_route():
    import src.chatbot.api as api
    src = inspect.getsource(api._chat_answer)
    assert src.count("== _ROUTE_CONFIRM") == 3 and src.count("_confirm_reply(") == 3
    assert src.index("answer_log.bind(session_id)") < src.index('vlog("request_start"')


# --- part 3: the answer says what was read ---------------------------------------------------------------------------------

@pytest.fixture
def states_on(monkeypatch):
    monkeypatch.setenv("ANSWER_STATES_REQUEST", "true")
    monkeypatch.delenv("ACT_DRAFTING", raising=False)


def test_3_an_opinion(states_on):
    assert RB.request_line({"asked": "parere", "by": RB.RULE}) == "Richiesta letta: parere."


def test_3_the_institutes(states_on):
    assert RB.request_line({"asked": "istituti", "by": RB.RULE}) == "Richiesta letta: istituti che il caso solleva."


def test_3_an_act_drafted(states_on, monkeypatch):
    monkeypatch.setenv("ACT_DRAFTING", "true")
    bp = {"asked": "atto", "by": RB.RULE, "act": {"named": True, "name": "ricorso al TAR"}}
    assert RB.request_line(bp) == "Richiesta letta: atto — ricorso al TAR."
    assert RB.request_line({"asked": "atto"}, drafted_act="atto di citazione") == \
        "Richiesta letta: atto — atto di citazione."


def test_3_an_act_with_drafting_off_named_or_not(states_on):
    named = {"asked": "atto", "by": RB.RULE, "act": {"named": True, "name": "ricorso al TAR"}}
    assert RB.request_line(named) == ("Richiesta letta: atto (ricorso al TAR). La redazione degli atti non è attiva: "
                                      "segue il parere, con l'atto adatto al caso.")
    assert RB.request_line({"asked": "atto", "by": RB.RULE, "act": {"named": False}}).startswith(
        "Richiesta letta: atto (non indicato). La redazione")


def test_3_two_things_asked_in_order(states_on):
    got = RB.request_line({"asked": "atto", "also": ["parere"], "by": RB.RULE,
                           "act": {"named": True, "name": "atto di citazione"}})
    assert got.startswith("Richiesta letta: atto (atto di citazione) e parere. La redazione")


def test_3_after_the_question(states_on):
    assert RB.request_line({"asked": "parere", "by": RB.USER}) == "Richiesta letta (come precisato): parere."


def test_3_switch_off_no_line(monkeypatch):
    monkeypatch.delenv("ANSWER_STATES_REQUEST", raising=False)
    assert RB.request_line({"asked": "parere", "by": RB.RULE}) == ""
    prep = {"blueprint": {"asked": "atto"}, "choice": {"act": {"name": "ricorso al TAR"}}, "premise": "P"}
    assert AD.compose(prep, "CORPO").startswith(AD.act_line(prep["choice"]))


def test_3_the_drafted_act_opens_with_the_line(states_on, monkeypatch):
    monkeypatch.setenv("ACT_DRAFTING", "true")
    prep = {"blueprint": {"asked": "atto", "by": RB.RULE}, "choice": {"act": {"name": "ricorso al TAR"}},
            "premise": "P"}
    assert AD.compose(prep, "CORPO").startswith("Richiesta letta: atto — ricorso al TAR.\n\n")
    assert AD.compose({**prep, "blueprint": None}, "CORPO").startswith("Richiesta letta: atto — ricorso al TAR.")


def test_3_single_shot_puts_it_first_never_the_model():
    src = inspect.getsource(flow.single_shot) + inspect.getsource(flow.single_shot_done)     # .69: its tail
    at = src.index("request_blueprint.request_line(")
    assert src.index("act_drafting.named_section") < at < src.index('state["last_answer"]')
    assert "states_request_on()" in src


# --- part 4: a client written as initials ---------------------------------------------------------------------------------

@pytest.fixture
def initials(monkeypatch):
    monkeypatch.setenv("CLIENT_INITIALS", "true")


EXAM_MR = "Assunte le vesti del difensore di M.R., rediga parere sulla vicenda del furto in negozio."
FOR_T = "Il furto è avvenuto in un negozio di Valfonda. Scrivi un parere per conto di T."


def test_4_initials_read_whole_in_the_blueprint(initials):
    assert RB.read(EXAM_MR, log=False, call=_no_model)["client"] == "M.R."
    assert RB.client_named(EXAM_MR)["name"] == "M.R."


def test_4_an_initial_at_the_end_of_a_sentence(initials):
    assert RB.read(FOR_T, intake_result=intake.safe_detect(FOR_T, model=False), log=False, call=_no_model)["client"] == "T."
    assert intake.client_rule(FOR_T)["name"] == "T."


def test_4_forms(initials):
    w = RB.whole_name
    assert w("difensore di M. R., rediga", "M") == "M. R."
    assert w("difensore di M. Rossi, rediga", "M") == "M. Rossi"
    assert w("difensore di M.R. Assunte le vesti", "M.R") == "M.R."      # the next sentence's word is no surname
    assert w("Mario Rossi ha firmato.", "Mario Rossi") == "Mario Rossi"   # a sentence's stop is never the name's
    assert intake.client_rule(EXAM_MR)["name"] == "M.R."


def test_4_the_role_step_reads_the_whole_name(initials):
    import re
    rx = re.compile(RB._name_rx("M.R."))
    assert rx.search("M.R. veniva fermato all'uscita").group(0) == "M.R."


def test_4_the_side_line_one_stop(initials, monkeypatch):
    assert C.fill(C.SINGLE_SHOT_CLIENT_KNOWN, client="T.") == "Il parere è reso nell'interesse di T."
    monkeypatch.delenv("CLIENT_INITIALS")
    assert C.fill(C.SINGLE_SHOT_CLIENT_KNOWN, client="T.") == "Il parere è reso nell'interesse di T.."
    assert C.fill(C.SINGLE_SHOT_CLIENT_KNOWN, client="Tizio") == "Il parere è reso nell'interesse di Tizio."


def test_4_switch_off_as_before(monkeypatch):
    monkeypatch.delenv("CLIENT_INITIALS", raising=False)
    assert intake.client_rule(EXAM_MR)["name"] == "M.R"
    assert intake.client_rule(FOR_T)["name"] == "T"
    assert RB.whole_name("difensore di M.R., rediga", "M.R") == "M.R"


# --- the script ----------------------------------------------------------------------------------------------------------

def test_script_expect_and_switches(tmp_path, monkeypatch, capsys):
    import blueprint_report as BR
    for name in SWITCHES + ("REQUEST_TYPES",):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(RB, "_default_call", _no_model)
    folder = tmp_path / "req"
    folder.mkdir()
    (folder / "a.txt").write_text("Scrivimi un parere sulla truffa.", encoding="utf-8")
    (folder / "b.txt").write_text("Redigi parere e atto di citazione.", encoding="utf-8")
    (folder / "c.txt").write_text(FAMMI, encoding="utf-8")
    (folder / "d.txt").write_text(EVERYDAY, encoding="utf-8")
    expect = tmp_path / "expect.json"
    expect.write_text(json.dumps({"a.txt": "parere", "b.txt": ["atto", "parere"], "c.txt": "parere",
                                  "d.txt": "parere", "z.txt": "atto"}), encoding="utf-8")
    monkeypatch.setattr(os, "environ", dict(os.environ))     # the script's switches stay in this test
    assert BR.main([str(folder), "--expect", str(expect), "--switches",
                    "REQUEST_OBJECT_DECIDES,REQUEST_CONFIRM,CLIENT_INITIALS"]) == 0
    out = capsys.readouterr().out
    assert "== expected × read ==" in out and "as expected: 4 of 4" in out
    assert "missing from the folder: z.txt" in out
    assert "== by ==\nrule\t3\nmodel\t0\ndefault\t1" in out
    assert "U1\t1" in out and "stopped: 1 of 4; of those, read as expected anyway: 1" in out
    assert "c.txt\t" in out and "confirm=U1" in out


def test_script_differing_files_show_the_patterns(tmp_path, monkeypatch, capsys):
    import blueprint_report as BR
    monkeypatch.setattr(RB, "_default_call", _no_model)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for name in SWITCHES:
        os.environ.pop(name, None)
    folder = tmp_path / "req"
    folder.mkdir()
    (folder / "a.txt").write_text("Scrivimi un parere sulla truffa.", encoding="utf-8")
    expect = tmp_path / "expect.json"
    expect.write_text(json.dumps({"a.txt": "atto"}), encoding="utf-8")
    BR.main([str(folder), "--expect", str(expect), "--switches", "REQUEST_OBJECT_DECIDES"])
    out = capsys.readouterr().out
    assert "a.txt\texpected=atto\tasked=parere\talso=-\tby=rule\tpatterns=parere:0 verb:scrivimi object:parere«parere»" \
        in out


def test_script_rejects_a_bad_switch_name(tmp_path):
    import blueprint_report as BR
    with pytest.raises(SystemExit):
        BR.main([str(tmp_path), "--switches", "not-a-switch"])


def test_script_docstring_documents_both():
    import blueprint_report as BR
    assert "--expect FILE" in BR.__doc__ and "--switches A,B,C" in BR.__doc__


# --- the docs and the data -----------------------------------------------------------------------------------------------

def test_flags_and_limits_rows():
    for name in SWITCHES:
        row = next(x for x in FLAGS_MD.splitlines() if x.startswith(f"| `{name}`"))
        assert "79.19.40.49" in row and row.split(" | ")[1] == "false"
    assert "79.19.40.49" in LIMITS_MD


def test_the_drafts_are_listed():
    for text in (RB.CONFIRM_QUESTION, RB.STATED_ACT_NOT_ACTIVE, RB.STATED_LEAD, RB.CONFIRM_UNSETTLED):
        assert text in COPY_MD, text
    data = json.load(open(os.path.join(ROOT, "data", "request_kinds.json"), encoding="utf-8"))
    assert data["request_object"]["status"] == "bozza"
