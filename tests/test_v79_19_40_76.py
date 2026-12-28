"""79.19.40.76: the pause's question as one card of selectable options (LINE_OPTIONS, needs LINE_CHOICE). Invented
articles (9100-9101 c.c., 9300-9302 c.p.c.), invented names and facts only: no real article text, no case tried
before, no graph, no model (every call a stub)."""
import datetime as dt
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from src.rag import case_frame  # noqa: E402
from src.rag import client_line as CL  # noqa: E402
from src.rag import client_stance as CS  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_choice as LC  # noqa: E402
from src.rag import line_options as LO  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import plan_questions as PQ  # noqa: E402
from src.rag import verbose_logger  # noqa: E402
from test_v79_19_40_69 import _ctx, _state  # noqa: E402


@pytest.fixture
def logs(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: got.append((event, data)))
    return got


@pytest.fixture
def path(monkeypatch):
    monkeypatch.setattr(flow, "opinion_flag", lambda: True)
    monkeypatch.setattr(flow, "analysis_flag", lambda: True)
    monkeypatch.setattr(case_frame, "request_texts", lambda st: [])


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("LINE_OPTIONS", "true")
    monkeypatch.setattr(flow, "opinion_flag", lambda: True)
    monkeypatch.setattr(flow, "analysis_flag", lambda: True)
    monkeypatch.setattr(case_frame, "request_texts", lambda st: [])


@pytest.fixture
def finish(monkeypatch):
    seen = {}

    def fin(st, numbers, ctx):
        seen["ctx"], seen["numbers"] = ctx, numbers
        return "PARERE SCRITTO", []
    monkeypatch.setattr(flow, "_answer_finish", fin)
    monkeypatch.setattr(flow, "single_shot_done", lambda st, text, cit, numbers, t0, t1: {"answer": text,
                                                                                        "kind": "answer"})
    return seen


def _paused(**extra):
    st = _state(schema=flow.SCHEMA, **extra)
    LC.after_step(st, [1], _ctx())
    st["state"] = flow.LINE_OFFERED
    return st


def _call(reply, seen=None):
    def call(messages, max_tokens):
        if seen is not None:
            seen.append((messages, max_tokens))
        return json.dumps(reply, ensure_ascii=False) if not isinstance(reply, str) else reply
    return call


GOOD = {"intro": "Ecco le impostazioni possibili per il parere di Alfa Rossi.",
        "options": {"L1": "Il parere si costruisce sull'art. 9100 c.c. (Custodia): Beta Bianchi ha perso il quadro.",
                    "L2": "Il parere si costruisce sull'art. 9101 c.c. (Restituzione) e sulla consegna del quadro."}}


# --- off ---------------------------------------------------------------------------------------------------------------

def test_off_nothing_changes(monkeypatch, path):
    assert not LO.enabled()
    monkeypatch.setenv("LINE_OPTIONS", "true")
    assert not LO.enabled()                                   # needs LINE_CHOICE
    monkeypatch.delenv("LINE_OPTIONS")
    monkeypatch.setenv("LINE_CHOICE", "true")
    st = _paused()
    out = LC.offer_result(st, 0.0)
    assert [q["id"] for q in out["interaction"]["questions"]] == ["linea"]
    assert "intro" not in out["interaction"] and "card" not in st[LC.KEY]
    assert out["answer"] == st[LC.KEY]["text"]
    assert dt.datetime.fromisoformat(st["expires"]) - flow._now() < dt.timedelta(hours=25)
    assert LO.pending_card(flow.store({}, st)) is None
    assert LO.attach_topics({"outcomes": []}, st) is None
    assert LO.stance_picked(st) == "" and not LO.gone({"linea": ["L1"]}, [], "x")


# --- the card ----------------------------------------------------------------------------------------------------------

def test_the_line_group_multiple_with_altro(on, monkeypatch):
    monkeypatch.setattr(LO, "_default_call", _call(GOOD))
    st = _paused()
    out = LC.offer_result(st, 0.0)
    qs = out["interaction"]["questions"]
    assert [q["id"] for q in qs] == ["linea"]                 # no client question, no conflict, no procedural article
    q = qs[0]
    assert q["multiple"] and q["required"] and q["free_text"] and q["other_label"] == "Altro"
    assert q["text"] == LO.LINE_GROUP
    assert [c["id"] for c in q["choices"]] == ["L1", "L2"]
    assert q["choices"][0]["text"] == GOOD["options"]["L1"] and q["choices"][0]["worded"]
    assert q["choices"][0]["label"].startswith("Linea 1: art. 9100 c.c.")       # the code's label kept beside it
    assert out["answer"] == GOOD["intro"] and out["interaction"]["intro"] == GOOD["intro"]
    assert out["kind"] == LC.KIND_OFFER and out["interaction"]["card"] == LO.CARD_LINES


def test_one_call_a_card_never_asked_again(on, monkeypatch, logs):
    seen = []
    monkeypatch.setattr(LO, "_default_call", _call(GOOD, seen))
    st = _paused()
    LC.offer_result(st, 0.0)
    LC.offer_result(st, 0.0, lead=LC.REASK)
    assert len(seen) == 1 and seen[0][1] == LO.WORDING_TOKENS
    human = seen[0][0][1].content
    rows = [json.loads(x) for x in human.splitlines()]
    assert rows[0]["articoli"] == ["art. 9100 c.c."] and rows[0]["frase_del_caso"] == \
        "Beta Bianchi ha perso il quadro nel trasloco di giugno 2031."
    assert any(e == LO.EVENT and d.get("step") == "worded" and "seconds" in d for e, d in logs)


def test_the_call_asks_thinking_off(monkeypatch):
    from src.rag import defensive_generation as dg
    got = {}
    monkeypatch.setattr(dg, "_call_chat", lambda messages, **k: got.update(k) or "{}")
    LO.call_model([], 50)
    assert got["thinking"] is False and got["max_tokens"] == 50


@pytest.mark.parametrize("text, why", [
    ("Il parere sull'art. 9100 c.c. è la linea più solida per Alfa Rossi.", LO.WHY_BARRED),
    ("Il parere sull'art. 9100 c.c. è consigliata per Alfa Rossi.", LO.WHY_BARRED),
    ("Il parere sull'art. 9100 c.c. e sull'art. 9102 c.c. per Alfa Rossi.", LO.WHY_OTHER_ARTICLE),
    ("Il parere sulla custodia del quadro per Alfa Rossi.", LO.WHY_ARTICLE),
    ("Il parere sull'art. 9100 c.c. " + "parola " * 40, LO.WHY_LONG),
    ("Il parere sull'art. 9100 c.c.: danno di 5000 euro.", LO.WHY_FIGURE),
    ("Il parere sull'art. 9100 c.c. coinvolge anche Gamma Verdi.", LO.WHY_NAME),
    ("", LO.WHY_MISSING),
])
def test_each_option_checked_by_code(text, why):
    facts = {"id": "L1", "articoli": ["art. 9100 c.c."], "rubriche": ["Custodia"], "assistito": "Alfa Rossi",
             "frase_del_caso": "Beta Bianchi ha perso il quadro nel trasloco di giugno 2031."}
    assert LO.check_option(text, facts, ["9100 c.c."]) == why
    assert LO.check_option("Il parere si costruisce sull'art. 9100 c.c. (Custodia): Beta Bianchi ha perso il quadro "
                           "nel 2031.", facts, ["9100 c.c."]) == ""


def test_a_failed_option_falls_back_to_the_code_s_label(on, monkeypatch):
    bad = {"intro": GOOD["intro"], "options": {"L1": "La linea più solida è l'art. 9100 c.c.",
                                               "L2": GOOD["options"]["L2"]}}
    monkeypatch.setattr(LO, "_default_call", _call(bad))
    st = _paused()
    q = LC.offer_result(st, 0.0)["interaction"]["questions"][0]
    assert q["choices"][0]["text"] == q["choices"][0]["label"] and not q["choices"][0].get("worded")
    assert q["choices"][1]["text"] == GOOD["options"]["L2"]
    assert st[LC.KEY]["wording"][LO.CARD_LINES]["failed"] == {"L1": LO.WHY_BARRED}


@pytest.mark.parametrize("reply", ["non è JSON", RuntimeError("down")])
def test_a_failed_call_the_code_s_texts_and_today_s_offer(on, monkeypatch, reply):
    if isinstance(reply, Exception):
        def call(messages, max_tokens):
            raise reply
    else:
        call = _call(reply)
    monkeypatch.setattr(LO, "_default_call", call)
    st = _paused()
    out = LC.offer_result(st, 0.0)
    assert out["answer"] == st[LC.KEY]["text"] == LC.offer_text(st[LC.KEY]["lines"])
    assert all(c["text"] == c["label"] for c in out["interaction"]["questions"][0]["choices"])


def _client_paused(monkeypatch, frame_parties=()):
    monkeypatch.setattr(CL, "_question", lambda st: {"id": "parte_assistita", "kind": "party", "free_text": True,
                                                    "text": "Chi assisti in questo caso: Alfa Rossi o Comune di Beta?",
                                                    "choices": [], "names": ["Alfa Rossi", "Comune di Beta"]})
    st = _state(analysis={"fact_signals": {"facts": {"parties": [
        {"name": "Alfa Rossi", "role": "ricorrente, cliente"}, {"name": "Comune di Beta", "role": "resistente"}]}}})
    assert flow._write_answer(st, [1]) == ("", [])
    return st


def test_the_client_asked_alone_first_as_a_colleague(on, monkeypatch):
    monkeypatch.setattr(LO, "_default_call", _call("guasto"))
    st = _client_paused(monkeypatch)                          # CLIENT_LINE off: LINE_OPTIONS asks it
    assert st[LC.KEY]["status"] == LC.STATUS_CLIENT
    out = LC.offer_result(st, 0.0)
    qs = out["interaction"]["questions"]
    assert [q["id"] for q in qs] == ["parte_assistita"] and not qs[0]["multiple"] and qs[0]["free_text"]
    assert out["answer"] == ("Per impostare il parere: assistiamo Alfa Rossi, ricorrente, oppure Comune di Beta, "
                             "resistente?")
    assert "Chi assisti" not in out["answer"]
    assert [c["text"] for c in qs[0]["choices"]] == ["Alfa Rossi, ricorrente", "Comune di Beta, resistente"]


def test_the_client_question_worded_and_checked(on, monkeypatch):
    worded = {"intro": "Per impostare il parere: assistiamo il Comune di Beta, che resiste al ricorso, oppure Alfa "
                       "Rossi, che lo ha proposto?",
              "options": {"Alfa Rossi": "Alfa Rossi, che ha proposto il ricorso",
                          "Comune di Beta": "Il Comune di Beta, che resiste al ricorso"}}
    monkeypatch.setattr(LO, "_default_call", _call(worded))
    st = _client_paused(monkeypatch)
    out = LC.offer_result(st, 0.0)
    assert out["answer"] == worded["intro"]
    assert [c["text"] for c in out["interaction"]["questions"][0]["choices"]] == list(worded["options"].values())
    assert LO.check_intro("Chi assisti: Alfa Rossi o Comune di Beta?", [], LO.CARD_CLIENT,
                          ["Alfa Rossi", "Comune di Beta"]) == LO.WHY_NOT_QUESTION
    assert LO.check_intro("Per impostare il parere: assistiamo Alfa Rossi?", [{"parte": "Alfa Rossi"}],
                          LO.CARD_CLIENT, ["Alfa Rossi", "Comune di Beta"]) == LO.WHY_PARTY


def test_the_client_picked_on_the_card_then_the_lines(on, monkeypatch):
    monkeypatch.setattr(LO, "_default_call", _call("guasto"))
    st = _client_paused(monkeypatch)
    LC.offer_result(st, 0.0)
    calls = []
    monkeypatch.setattr(flow, "write_answer", lambda s, n: calls.append(n) or ("PARERE", []))
    monkeypatch.setattr(flow, "single_shot_done", lambda s, t, c, n, t0, t1: {"answer": t, "kind": "answer"})
    out = flow.follow_up("Assistiamo: Comune di Beta", st, {"parte_assistita": ["Comune di Beta"]})
    assert out == {"answer": "PARERE", "kind": "answer"} and calls == [[1]]
    assert st["answered"]["parte_assistita"] == "Comune di Beta"


def test_the_procedural_group_from_the_material(on, monkeypatch):
    monkeypatch.setattr(LO, "_default_call", _call("guasto"))
    recs = {"9300 c.p.c.": {"grade": 3, "issue": "termine per proporre appello"},
            "9301 c.p.c.": {"grade": 3, "issue": "giurisdizione del giudice"},
            "9302 c.p.c.": {"grade": 3, "issue": "forma degli atti"}}
    st = _paused()
    st["records"].update(recs)
    qs = LC.offer_result(st, 0.0)["interaction"]["questions"]
    assert [q["id"] for q in qs] == ["linea", "profili_processuali"]
    p = qs[1]
    assert p["multiple"] and not p["required"] and p["default"] == [] and p["free_text"]
    assert [(c["id"], c["articles"]) for c in p["choices"]] == [("impugnazioni_termini", ["9300 c.p.c."]),
                                                               ("giurisdizione_competenza", ["9301 c.p.c."])]
    assert p["choices"][0]["text"] == "Impugnazioni e termini (art. 9300 c.p.c.)"


def test_no_procedural_group_when_the_request_asks_a_procedural_question(on, monkeypatch):
    monkeypatch.setattr(PQ, "request_questions", lambda st: [{"question": "q", "parts": ["entro quale termine "
                                                                                       "proporre appello"]}])
    st = _paused()
    st["records"]["9300 c.p.c."] = {"grade": 3, "issue": "termine per proporre appello"}
    assert LO.procedural_topics(st) == []


def _conflicted(monkeypatch):
    monkeypatch.setenv("CLIENT_STANCE", "true")
    monkeypatch.setenv("CLIENT_LINE", "true")
    monkeypatch.setattr(case_frame, "held", lambda st: {"frame": {"ruolo": {"valore": "persona offesa"}},
                                                         CS.KEY: {"verified": True, "valore": CS.ADVANCES,
                                                                  CS.CONFLICT_KEY: {"valore": CS.ADVANCES,
                                                                                    "ruolo": "persona offesa",
                                                                                    "lato": "victim"}}})
    monkeypatch.setattr(CS, "counterparty", lambda st: "Beta Bianchi")
    monkeypatch.setattr(case_frame, "bound", lambda st, k: "Alfa Rossi")


def test_a_stance_against_the_role_asked_with_the_lines(on, monkeypatch, finish):
    monkeypatch.setattr(LO, "_default_call", _call("guasto"))
    _conflicted(monkeypatch)
    st = _paused(answered={"parte_assistita": "Alfa Rossi"})
    assert CS.verified(st) is None                            # .75: the conflict, no stance
    qs = LC.offer_result(st, 0.0)["interaction"]["questions"]
    assert [q["id"] for q in qs] == ["posizione_cliente", "linea"] and not qs[0]["multiple"]
    assert qs[0]["text"] == "Per impostare il parere: Alfa Rossi fa valere la pretesa o vi resiste?"
    flow.follow_up("Linea scelta", st, {"posizione_cliente": ["resiste"], "linea": ["L1"]})
    assert LO.stance_picked(st) == CS.RESISTS
    assert CS.verified(st) == {"valore": CS.RESISTS, "verified": True, "how": "avvocato"}


# --- the reply ---------------------------------------------------------------------------------------------------------

def test_several_lines_chosen_their_articles_in_order(on, monkeypatch, finish, logs):
    monkeypatch.setattr(LO, "_default_call", _call(GOOD))
    st = _paused()
    LC.offer_result(st, 0.0)
    out = flow.follow_up("Linea scelta: Linea 2; Linea 1", st, {"linea": ["L2", "L1"]})
    assert out == {"answer": "PARERE SCRITTO", "kind": "answer"}
    ch = st[LC.KEY]["choice"]
    assert ch["articles"] == ["9101 c.c.", "9100 c.c."] and ch["line"] == "L2" and ch["how"] == LC.HOW_CLICKED
    an = finish["ctx"]["verified"]["analysis"]
    assert an["linea_principale"]["articolo"] == "9101 c.c."


def test_altro_read_as_a_typed_reply(on, monkeypatch, finish):
    monkeypatch.setattr(LO, "_default_call", _call(GOOD))
    monkeypatch.setattr(O, "graph_rows", lambda labels, fetch=None: [])
    st = _paused()
    LC.offer_result(st, 0.0)
    again = flow.follow_up("Linea scelta: art. 9103 c.c.", st, {"linea": [], "other": "art. 9103 c.c."})
    assert again["kind"] == LC.KIND_OFFER and again["answer"].startswith("Non trovo l'art. 9103 c.c.")
    assert again["interaction"]["questions"][0]["choices"][0]["text"] == GOOD["options"]["L1"]   # the card again
    flow.follow_up("Linea scelta: …", st, {"linea": ["L1"], "other": {"linea": "conclusione: responsabilità del "
                                                                              "depositario"}})
    ch = st[LC.KEY]["choice"]
    assert ch["articles"] == ["9100 c.c."] and ch["conclusion"] == "responsabilità del depositario"
    assert ch["how"] == LC.HOW_TYPED


def test_nothing_chosen_the_card_again(on, monkeypatch, finish):
    monkeypatch.setattr(LO, "_default_call", _call(GOOD))
    st = _paused()
    LC.offer_result(st, 0.0)
    again = flow.follow_up("Continua", st, {"linea": []})
    assert again["kind"] == LC.KIND_OFFER and again["answer"].startswith(LC.REASK)
    assert "ctx" not in finish


def test_a_reply_by_text_read_as_today(on, monkeypatch, finish):
    monkeypatch.setattr(LO, "_default_call", _call(GOOD))
    st = _paused()
    LC.offer_result(st, 0.0)
    flow.follow_up("la seconda", st)
    assert st[LC.KEY]["choice"]["line"] == "L2" and st[LC.KEY]["choice"]["how"] == LC.HOW_TYPED


def test_the_topics_chosen_mark_a_part_or_add_a_section(on, monkeypatch, finish):
    monkeypatch.setattr(LO, "_default_call", _call("guasto"))
    st = _paused()
    st["records"].update({"9300 c.p.c.": {"grade": 3, "issue": "termine per proporre appello"},
                          "9301 c.p.c.": {"grade": 3, "issue": "giurisdizione del giudice"}})
    LC.offer_result(st, 0.0)
    flow.follow_up("Linea scelta", st, {"linea": ["L1"], "profili_processuali": ["impugnazioni_termini",
                                                                                 "giurisdizione_competenza"]})
    picks = st[LC.KEY]["procedural"]
    assert [p["id"] for p in picks] == ["impugnazioni_termini", "giurisdizione_competenza"]
    monkeypatch.setattr(PQ, "request_questions", lambda st: [{"question": "q", "parts": ["a", "b"]}])
    plan = {"outcomes": [], PQ.KEY: [{"n": 2, "question": "chi decide la lite", "articles": ["9301 c.p.c."],
                                      "issues": {}}]}
    LO.attach_topics(plan, st)
    e = plan[PQ.KEY]
    assert e[0]["procedural"] and e[0]["n"] == 2                                  # the part marked
    assert e[1] == {"n": 3, "question": "Impugnazioni e termini", "articles": ["9300 c.p.c."], "issues": {},
                    "procedural": True, "topic": "impugnazioni_termini"}         # a section of its own
    assert "DOMANDA 3 — Impugnazioni e termini" in "\n".join(PQ.block_parts(plan))


def test_the_readable_message():
    st = {LC.KEY: {"lines": [{"id": "L1", "articles": ["9100 c.c."], "rubriche": {"9100 c.c.": "Custodia"}}]}}
    assert LO.said({"linea": ["L1"], "other": "conclusione: rigetto"}, st) == \
        "Linea scelta: art. 9100 c.c. (Custodia); conclusione: rigetto"


# --- coming back -------------------------------------------------------------------------------------------------------

def test_kept_thirty_days_and_returned_with_the_conversation(on, monkeypatch):
    monkeypatch.setattr(LO, "_default_call", _call(GOOD))
    st = _paused()
    LC.offer_result(st, 0.0)
    anchors = flow.store({}, st)
    later = flow._now() + dt.timedelta(days=25)
    monkeypatch.setattr(flow, "_now", lambda: later)
    got = LO.pending_card(json.loads(json.dumps(anchors)))         # another worker: the stored copy
    assert got["pending"] and got["questions"][0]["choices"][0]["text"] == GOOD["options"]["L1"]
    assert got["intro"] == GOOD["intro"] and got["state"] == flow.LINE_OFFERED
    gone = flow._now() + dt.timedelta(days=31)
    monkeypatch.setattr(flow, "_now", lambda: gone)
    assert LO.pending_card(anchors) is None


def test_no_pending_card_once_answered(on, monkeypatch, finish):
    monkeypatch.setattr(LO, "_default_call", _call(GOOD))
    st = _paused()
    LC.offer_result(st, 0.0)
    flow.follow_up("Linea scelta", st, {"linea": ["L1"]})
    st["state"] = flow.ANSWERED
    assert LO.pending_card(flow.store({}, st)) is None


def test_resumed_on_another_worker_from_the_stored_copy(on, monkeypatch, finish):
    monkeypatch.setattr(LO, "_default_call", _call(GOOD))
    st = _paused()
    LC.offer_result(st, 0.0)
    st = flow._jsonable(st)
    LC._MEMORY.clear()
    flow.follow_up("Linea scelta", st, {"linea": ["L1"]})
    assert finish["ctx"]["verified"]["analysis"]["linea_principale"]["articolo"] == "9100 c.c."


class _Msg:
    def __init__(self, role, content, metadata=None):
        self.role, self.content, self.metadata = role, content, metadata


def test_a_reply_to_a_card_whose_state_is_gone(on):
    offer = [_Msg("user", "Alfa Rossi ha consegnato un quadro."), _Msg("assistant", "Linee", {"kind": LC.KIND_OFFER})]
    assert LO.gone({"linea": ["L1"]}, [], "x")
    assert LO.gone(None, offer, "la prima")
    assert not LO.gone(None, offer[:1] + [_Msg("assistant", "Parere", {"kind": "answer"})], "la prima")
    f = LO.gone_field("Alfa Rossi ha consegnato un quadro.")
    assert f["state"] == LO.STATE_GONE and f["actions"] == [LO.ACTION_RESTART]
    assert f["restart"]["message"] == "Alfa Rossi ha consegnato un quadro."


def test_the_api_gone_reply_offers_the_restart(on, monkeypatch):
    from src.chatbot import api
    from src.chatbot.session import ChatSession
    s = ChatSession(session_id="s-76")
    s.add_message("user", "Alfa Rossi ha consegnato un quadro a Beta Bianchi.")
    s.add_message("assistant", "Linee", metadata={"type": "interactive", "kind": LC.KIND_OFFER})
    monkeypatch.setattr(api.chatbot, "_save_sessions", lambda: None)
    monkeypatch.setattr(api, "vlog", lambda *a, **k: None)
    got = api._card_gone_reply(s, "s-76", "Linea scelta: Linea 1", {"linea": ["L1"]})
    assert got.answer == LO.GONE_TEXT and got.interaction["actions"] == [LO.ACTION_RESTART]
    assert got.interaction["restart"]["message"] == "Alfa Rossi ha consegnato un quadro a Beta Bianchi."
    assert s.messages[-2].metadata["choice"] == {"linea": ["L1"]}
    monkeypatch.delenv("LINE_OPTIONS")
    assert api._card_gone_reply(s, "s-76", "x", {"linea": ["L1"]}) is None        # off: the old path


def test_the_request_carries_a_choice():
    from src.chatbot import api
    r = api.ChatRequest(message="Linea scelta: Linea 1", session_id="s", choice={"linea": ["L1"], "other": ""})
    assert r.choice == {"linea": ["L1"], "other": ""}
    assert api.ChatRequest(message="la prima").choice is None


def test_the_card_and_the_choice_kept_on_the_messages(monkeypatch):
    from src.chatbot import session as S
    assert "choice" not in S.message_keys()
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("LINE_OPTIONS", "true")
    keys = S.message_keys()
    assert {"kind", "interaction", "choice"} <= set(keys) and len(keys) == len(set(keys))
    m = S.Message("user", "Linea scelta", metadata={"choice": {"linea": ["L1"]}})
    assert m.to_dict()["choice"] == {"linea": ["L1"]}


def test_copy_rows_for_every_printed_string():
    import importlib.util
    spec = importlib.util.spec_from_file_location("copy_export", ROOT / "scripts" / "copy_export.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    names = {r[1] if len(r) > 1 else "" for r in getattr(mod, "EXTRA", [])}
    text = (ROOT / "scripts" / "copy_export.py").read_text(encoding="utf-8")
    for n in ("OTHER_LABEL", "LINE_GROUP", "PROC_GROUP", "STANCE_ASK", "STANCE_ADVANCES", "STANCE_RESISTS",
              "COLLEAGUE_ASK", "PARTY_ROLE", "TOPIC_LABEL", "CHOSEN_SAID", "GONE_TEXT", "RESTART_LABEL", "PROMPT",
              "PROMPT_CLIENT", "PROMPT_FORMAT", "TOPICS"):
        assert f'"line_options", "{n}"' in text or n in names, n


def test_the_session_view_returns_the_open_card(on, monkeypatch):
    import uuid
    from src.chatbot import api
    from src.chatbot.session import ChatSession
    monkeypatch.setattr(LO, "_default_call", _call(GOOD))
    st = _paused()
    LC.offer_result(st, 0.0)
    s = ChatSession(session_id="s-76")
    s.anchors = flow.store({}, st)

    class Bot:
        def get_session(self, sid, user_id=None, db=None):
            return s
    monkeypatch.setattr(api, "chatbot", Bot())
    monkeypatch.setattr(api, "enforce_tenant_product_access", lambda db, tid: None)
    user = {"sub": "u", "tenant_id": str(uuid.uuid4())}
    view = api.get_session("s-76", current_user=user, db=None)
    assert view["pending_interaction"]["questions"][0]["id"] == "linea"
    assert view["pending_interaction"]["pending"] is True
    monkeypatch.delenv("LINE_OPTIONS")
    assert "pending_interaction" not in api.get_session("s-76", current_user=user, db=None)
