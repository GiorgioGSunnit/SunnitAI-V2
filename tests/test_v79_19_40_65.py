"""79.19.40.65: a second check on the facts of a note that passed (NOTE_FACTS_CONFIRM). Invented notes and invented
cases only: no real note, no case tried before, no graph, no model (the fact call and the confirm call are stubs)."""
import json
import re
import threading
import time
from pathlib import Path

import pytest

from src.rag import ai_chat
from src.rag import defensive_generation as DG
from src.rag import distinction_notes as DN
from src.rag import run_record as RR
from test_v79_19_40_53 import Judge, branch, vlogged  # noqa: F401 -- fixtures

ROOT = Path(__file__).resolve().parent.parent

S1 = "Gamma ha preso in prestito l'auto di Delta per una settimana."           # invented
S2 = "Alla scadenza Gamma non ha restituito l'auto e l'ha venduta."            # invented
S3 = "Delta abita in una casa di campagna."                                    # invented
SENTS = [{"id": f"S{i}", "text": t, "source": "caso"} for i, t in enumerate((S1, S2, S3), 1)]
PAIRS = [(s["id"], s["text"]) for s in SENTS]


def _state():
    return {"lang": "it", "sentences": [dict(s) for s in SENTS], "text": " ".join((S1, S2, S3))}


def nota(nid="prestito", facts=("Il bene era stato affidato SI:S1", "Il bene non fu restituito SI:S2"), not_facts=(),
         **kw):
    base = {"id": nid, "status": "draft", "rito": ["penale"], "min_groups": 1, "title": f"Nota {nid}",
            "groups": [["646 c.p."]], "fetch": ["624 c.p.", "640 c.p."], "facts": list(facts),
            "not_facts": list(not_facts), "text": f"Testo inventato della nota {nid}."}
    base.update(kw)
    return base


class Confirm:
    """The confirm call faked: a fact containing «RIFIUTA» answered «enunciato» no, «SMENTITO» smentito S3, «ROTTO» a
    failed call, «LENTO» a late one, «VUOTO» nothing readable; anything else confirmed (with reasoning in front)."""

    def __init__(self, delay=0.0, late=2.0):
        self.calls, self.delay, self.late = [], delay, late
        self.lock = threading.Lock()
        self.live = self.peak = 0

    def __call__(self, messages, max_tokens):
        with self.lock:
            self.calls.append((messages, max_tokens))
            self.live += 1
            self.peak = max(self.peak, self.live)
        try:
            fact = re.search(r"^Fatto: (.*)$", messages[-1].content, re.MULTILINE).group(1)
            if self.delay:
                time.sleep(self.delay)
            if "LENTO" in fact:
                time.sleep(self.late)
            if "ROTTO" in fact:
                raise RuntimeError("chiamata non riuscita")
            if "VUOTO" in fact:
                return "<think>ragiono</think>"
            if "RIFIUTA" in fact:
                return json.dumps({"manca": "il luogo estero", "parole": "", "enunciato": "no", "smentito": "no"})
            if "SMENTITO" in fact:
                return json.dumps({"manca": "niente", "parole": "x", "enunciato": "si", "smentito": "S3"})
            return "<think>{\"enunciato\": \"no\"}</think>" + json.dumps(
                {"manca": "niente", "parole": "parole del caso", "enunciato": "sì", "smentito": "no"})
        finally:
            with self.lock:
                self.live -= 1

    def facts(self):
        return [re.search(r"^Fatto: (.*)$", m[-1].content, re.MULTILINE).group(1) for m, _ in self.calls]


@pytest.fixture
def on(monkeypatch):
    for k in ("DISTINCTION_NOTES", "NOTE_FACTS_EACH", "NOTE_FACTS_CONFIRM"):
        monkeypatch.setenv(k, "all" if k == "DISTINCTION_NOTES" else "true")
    judge, conf = Judge(), Confirm()
    monkeypatch.setattr(DN, "_facts_call", judge)
    monkeypatch.setattr(DN, "_confirm_call", conf)
    monkeypatch.setattr(DN, "case_rito", lambda state: "penale")
    return judge, conf


def _each(notes_, state=None):
    state = state if state is not None else _state()
    DN.begin(state)
    told = DN.facts_each(state, notes_, ["646 c.p."])
    return state, told, DN.each_run(state)["per_note"]


# --- the switch off ------------------------------------------------------------------------------------------------

def test_off_no_call_and_record_unchanged(on, monkeypatch):
    judge, conf = on
    monkeypatch.delenv("NOTE_FACTS_CONFIRM")
    state, told, per = _each([nota(facts=("Il bene era stato affidato RIFIUTA SI:S1",))])
    assert conf.calls == [] and told == {"prestito": ""}
    assert "confirm" not in per["prestito"] and "confirm_calls" not in DN.each_run(state)
    assert not any(k.startswith("confirm") for k in RR.build(state, "")["notes"])


def test_needs_facts_each(on, monkeypatch):
    monkeypatch.delenv("NOTE_FACTS_EACH")
    assert DN.confirm_on() is False


def test_off_signature_unchanged(on, monkeypatch):
    n = nota()
    sig_on = DN._note_sig(n)
    monkeypatch.delenv("NOTE_FACTS_CONFIRM")
    assert DN._note_sig(n) != sig_on and DN.CONFIRM_FLAG not in DN._note_sig(n)


# --- the call --------------------------------------------------------------------------------------------------------

def test_one_call_a_fact_with_the_shape(on):
    judge, conf = on
    _each([nota()])
    assert sorted(conf.facts()) == ["Il bene era stato affidato SI:S1", "Il bene non fu restituito SI:S2"]
    msgs, tokens = conf.calls[0]
    assert tokens == 2500 and msgs[0].content == DN.CONFIRM_SYSTEM
    human = msgs[1].content
    sid = "S1" if "affidato" in human.split("Fatto: ")[1] else "S2"
    text = dict(PAIRS)[sid]
    assert human == ("Frasi del caso:\n" + "\n".join(f"{s}: {t}" for s, t in PAIRS) + "\n\nFatto: "
                     + re.search(r"Fatto: (.*)", human).group(1) + f"\n\nFrase indicata ({sid}): {text}")


def test_system_message_exact():
    assert DN.CONFIRM_SYSTEM == (
        "Ricevi le frasi di un caso, un fatto e la frase del caso indicata come quella che lo afferma. Controlla se il "
        "caso afferma il fatto: la frase indicata, letta insieme alle altre frasi del caso, deve dirlo, non renderlo "
        "soltanto probabile, simile o deducibile. Se il fatto elenca alternative (con «o», «oppure»), ne basta una. Gli "
        "esempi tra parentesi non sono richiesti. Se il fatto contiene una qualità precisa (un luogo, un tipo di ente, "
        "di bene o di atto, una condizione come «non superata»), anche quella deve essere detta dal caso. Rispondi SOLO "
        "con un JSON: {\"manca\": \"<ciò che il fatto dice e il caso non dice, oppure niente>\", \"parole\": \"<le "
        "parole esatte del caso che affermano il fatto>\", \"enunciato\": \"si\" o \"no\", \"smentito\": "
        "\"<identificativo di una frase del caso che dice il contrario, oppure no>\"}.")


def test_confirm_call_asks_reasoning_at_zero(monkeypatch):
    seen = {}
    monkeypatch.setattr(DG, "_call_chat", lambda messages, **kw: seen.update(kw) or "{}")
    DN._confirm_call(["m"], DN.CONFIRM_TOKENS)
    assert seen == {"max_tokens": 2500, "temperature": 0, "reasoning": True}


class _Model:
    def __init__(self):
        self.kw = None

    def bind(self, **kw):
        self.kw = kw
        return self

    def invoke(self, messages):
        return ai_chat.AIMessage(content="<think>r</think>{\"enunciato\": \"si\"}")


@pytest.mark.parametrize("setting", [None, "false", "per_call"])
def test_reasoning_body_whatever_llm_thinking(monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv("LLM_THINKING", raising=False)
    else:
        monkeypatch.setenv("LLM_THINKING", setting)
    model = _Model()
    monkeypatch.setattr(ai_chat, "chat_model", model)
    out = ai_chat._call_chat([ai_chat.HumanMessage(content="x")], max_tokens=2500, temperature=0, reasoning=True)
    assert out == "{\"enunciato\": \"si\"}"
    assert model.kw["extra_body"] == ai_chat.thinking_body() and model.kw["max_tokens"] == 2500
    ai_chat._call_chat([ai_chat.HumanMessage(content="x")], max_tokens=10, temperature=0)
    assert "extra_body" not in model.kw


@pytest.mark.parametrize("raw,confirmed", [
    ("{\"enunciato\": \"si\", \"smentito\": \"no\"}", True),
    ("{\"enunciato\": \"Sì\"}", True),
    ("{\"enunciato\": \"SI\", \"smentito\": \"\"}", True),
    ("{\"enunciato\": \"si\", \"smentito\": \"NO\"}", True),
    ("<think>{\"enunciato\": \"no\"}</think>{\"enunciato\": \"si\"}", True),
    ("{\"enunciato\": \"si\", \"smentito\": \"S2\"}", False),
    ("{\"enunciato\": \"no\", \"smentito\": \"no\"}", False),
    ("{\"smentito\": \"no\"}", False),
    ("{\"enunciato\": true}", False),
])
def test_reply_reading(raw, confirmed):
    assert DN.confirm_reply(raw)["confirmed"] is confirmed


@pytest.mark.parametrize("raw", ["", "<think>solo ragionamento</think>", "nessun json", "[\"si\"]"])
def test_reply_nothing_readable(raw):
    assert DN.confirm_reply(raw) is None


# --- what a result does ----------------------------------------------------------------------------------------------

def test_refused_fact_note_does_not_apply(on):
    judge, conf = on
    state, told, per = _each([nota(facts=("Il bene era all'estero RIFIUTA SI:S3", "Il bene non fu restituito SI:S2"))])
    assert told == {"prestito": "fatto non confermato: F1"}
    e = per["prestito"]
    assert e["applies"] is False and e["facts"] == {"F1": "no", "F2": "S2"}
    assert e["confirm"]["F1"] == {"sid": "S3", "confirmed": False, "manca": "il luogo estero", "smentito": "no"}
    assert e["confirm"]["F2"] == {"sid": "S2", "confirmed": True, "manca": "niente", "smentito": "no"}
    assert DN.confirm_line(state) == {"confirm_calls": 2, "confirm_refused": 1, "confirm_failed": 0,
                                      "confirm_seconds": DN.confirm_line(state)["confirm_seconds"]}


def test_smentito_refuses(on):
    state, told, per = _each([nota(facts=("Il bene era stato affidato SMENTITO SI:S1",))])
    assert told == {"prestito": "fatto non confermato: F1"}
    assert per["prestito"]["confirm"]["F1"]["smentito"] == "S3"


def test_two_refused_listed(on):
    state, told, per = _each([nota(facts=("Uno RIFIUTA SI:S1", "Due RIFIUTA SI:S2", "Tre SI:S2"))])
    assert told == {"prestito": "fatto non confermato: F1, F2"}


def test_match_reads_the_correction_before_yields_to(on, monkeypatch):
    judge, conf = on
    a = nota("a", facts=("Il bene era all'estero RIFIUTA SI:S3",))
    b = nota("b", yields_to=["a"])
    monkeypatch.setattr(DN, "notes", lambda: [a, b])
    state = _state()
    DN.begin(state)
    applied, log = DN.match(["646 c.p."], "penale", facts=lambda found: DN.facts_each(state, found, ["646 c.p."]),
                            state=state)
    assert [n["id"] for n in applied] == ["b"]
    assert log["why"]["a"] == "controllo dei fatti: fatto non confermato: F1" and "yielded" not in log


def test_refused_branch_fact_empties_its_branch(on, monkeypatch):
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    n = nota(facts=("Il bene era stato affidato SI:S1",),
             branches=[branch("vendita", ["Il bene fu venduto all'estero RIFIUTA SI:S2"], "624 c.p."),
                       branch("trattenuto", ["Il bene non fu restituito SI:S2"], "640 c.p.")])
    state, told, per = _each([n])
    e = per["prestito"]
    assert told == {"prestito": ""} and e["applies"] is True and e["why"] == ""
    assert e["branches"] == {"B1": {"W1": "no"}, "B2": {"W1": "S2"}}
    assert e["confirm"]["B1.W1"]["confirmed"] is False and e["confirm"]["B2.W1"]["confirmed"] is True
    choice = DN.branch_choice(n, e, {s for s, _ in PAIRS})
    assert choice["chosen"] == "trattenuto" and choice["branches"]["vendita"]["met"] is False


def test_refused_branch_fact_off_both_met(on, monkeypatch):
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    monkeypatch.delenv("NOTE_FACTS_CONFIRM")
    n = nota(facts=("Il bene era stato affidato SI:S1",),
             branches=[branch("vendita", ["Il bene fu venduto all'estero RIFIUTA SI:S2"], "624 c.p."),
                       branch("trattenuto", ["Il bene non fu restituito SI:S2"], "640 c.p.")])
    state, told, per = _each([n])
    assert DN.branch_choice(n, per["prestito"], {s for s, _ in PAIRS})["chosen"] is None


def test_branch_confirmed_stays_full(on, monkeypatch):
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    n = nota(facts=("Il bene era stato affidato SI:S1",),
             branches=[branch("vendita", ["Il bene fu venduto SI:S2"], "624 c.p."),
                       branch("truffa", ["Ci fu un inganno"], "640 c.p.")])
    state, told, per = _each([n])
    assert per["prestito"]["branches"]["B1"] == {"W1": "S2"}
    assert sorted(per["prestito"]["confirm"]) == ["B1.W1", "F1"]


@pytest.mark.parametrize("word", ["ROTTO", "VUOTO"])
def test_failed_or_unreadable_call_leaves_first_answer(on, word):
    state, told, per = _each([nota(facts=(f"Il bene era stato affidato {word} SI:S1", "Il bene non fu restituito SI:S2"))])
    e = per["prestito"]
    assert told == {"prestito": ""} and e["facts"] == {"F1": "S1", "F2": "S2"}
    assert e["confirm"]["F1"]["sid"] == "S1" and e["confirm"]["F1"]["failed"]
    assert "confirmed" not in e["confirm"]["F1"]
    line = DN.confirm_line(state)
    assert (line["confirm_calls"], line["confirm_refused"], line["confirm_failed"]) == (2, 0, 1)
    assert not DN.each_run(state)["failed"]           # never treated as the fact call's failure


def test_failed_note_not_kept_for_a_later_answer(on):
    judge, conf = on
    n = nota(facts=("Il bene era stato affidato ROTTO SI:S1",))
    state, _, _ = _each([n])
    _each([n], state)
    assert len(judge.calls) == 2 and len(conf.calls) == 2


def test_confirmed_note_kept_for_a_later_answer(on):
    judge, conf = on
    n = nota()
    state, _, _ = _each([n])
    state2, told, per = _each([n], state)
    assert len(judge.calls) == 1 and len(conf.calls) == 2
    assert told == {"prestito": ""} and per["prestito"]["confirm"]["F1"]["confirmed"] is True
    assert DN.confirm_line(state2)["confirm_calls"] == 0          # this answer made none


def test_late_call_leaves_first_answer_within_timeout(on, monkeypatch):
    judge, conf = on
    monkeypatch.setenv("NOTE_CONFIRM_TIMEOUT_S", "0.3")
    conf.late = 2.0
    t0 = time.time()
    state, told, per = _each([nota(facts=("Il bene era stato affidato LENTO SI:S1", "Il bene non fu restituito SI:S2"))])
    assert time.time() - t0 < 1.5
    assert told == {"prestito": ""}
    assert per["prestito"]["confirm"]["F1"] == {"sid": "S1", "failed": DN.CONFIRM_LATE}
    assert per["prestito"]["confirm"]["F2"]["confirmed"] is True
    assert DN.confirm_line(state)["confirm_failed"] == 1


def test_timeout_is_the_answers_whole_round(on, monkeypatch):
    judge, conf = on
    monkeypatch.setenv("NOTE_CONFIRM_TIMEOUT_S", "5")
    state = _state()
    DN.begin(state)
    DN.each_run(state)["confirm_seconds"] = 4.95          # an earlier round of this answer spent almost all of it
    conf.delay = 0.5
    DN.facts_each(state, [nota()], ["646 c.p."])
    per = DN.each_run(state)["per_note"]["prestito"]
    assert all(v.get("failed") == DN.CONFIRM_LATE for v in per["confirm"].values())


def test_calls_run_in_parallel(on):
    judge, conf = on
    conf.delay = 0.3
    notes_ = [nota(f"n{i}", facts=(f"Fatto {i}a SI:S1", f"Fatto {i}b SI:S2", f"Fatto {i}c SI:S1")) for i in range(3)]
    t0 = time.time()
    state, told, per = _each(notes_)
    took = time.time() - t0
    assert len(conf.calls) == 9 and conf.peak == 9 and took < 1.5
    assert DN.confirm_line(state)["confirm_seconds"] < 1.5


def test_contrary_facts_never_asked(on, monkeypatch):
    judge, conf = on
    monkeypatch.setenv("NOTE_FACT_STATES", "true")
    n = nota(facts=("Il bene era stato affidato SI:S1",), not_facts=("Il bene era in una casa di campagna SI:S3",),
             soft_not=[1])
    state, told, per = _each([n])
    assert per["prestito"]["applies"] is True and per["prestito"]["not_facts"] == {"N1": "S3"}
    assert conf.facts() == ["Il bene era stato affidato SI:S1"] and list(per["prestito"]["confirm"]) == ["F1"]


def test_fact_answered_no_never_asked(on, monkeypatch):
    judge, conf = on
    monkeypatch.setenv("NOTE_FACT_STATES", "true")
    n = nota(facts=("Il bene era stato affidato SI:S1", "Il bene era all'estero"), core=[1])
    state, told, per = _each([n])
    assert per["prestito"]["applies"] is True
    assert conf.facts() == ["Il bene era stato affidato SI:S1"]


def test_note_refused_by_first_check_gets_no_call(on):
    judge, conf = on
    state, told, per = _each([nota(facts=("Il bene era stato affidato SI:S1", "Il bene era all'estero"))])
    assert told == {"prestito": "fatto non enunciato: F2"} and conf.calls == []
    assert "confirm" not in per["prestito"]


def test_states_refused_same_as_first_check_no(on, monkeypatch):
    judge, conf = on
    monkeypatch.setenv("NOTE_FACT_STATES", "true")
    refused = nota("r", facts=("Il bene era stato affidato SI:S1", "Il bene era all'estero RIFIUTA SI:S3"), core=[1, 2])
    first_no = nota("f", facts=("Il bene era stato affidato SI:S1", "Il bene era all'estero RIFIUTA"), core=[1, 2])
    _, _, per_r = _each([refused])
    _, _, per_f = _each([first_no])
    keys = ("applies", "state", "fact_states", "contradicted_soft", "depends_on", "facts")
    assert {k: per_r["r"][k] for k in keys} == {k: per_f["f"][k] for k in keys}
    assert per_r["r"]["state"] == DN.OPEN and per_r["r"]["applies"] is True


def test_states_refused_every_fact_out(on, monkeypatch):
    monkeypatch.setenv("NOTE_FACT_STATES", "true")
    state, told, per = _each([nota(facts=("Uno RIFIUTA SI:S1",))])
    assert per["prestito"]["state"] == DN.OUT and told == {"prestito": "fatto non confermato: F1"}


# --- record, log, settings -------------------------------------------------------------------------------------------

def test_record_and_settings(on, monkeypatch):
    monkeypatch.setenv("RUN_RECORD", "true")
    state, _, _ = _each([nota(facts=("Uno RIFIUTA SI:S1", "Due SI:S2"))])
    rec = RR.build(state, "")
    assert rec["switches"]["NOTE_FACTS_CONFIRM"] is True
    assert rec["settings"]["NOTE_CONFIRM_TIMEOUT_S"] == 45.0
    notes_ = rec["notes"]
    assert (notes_["confirm_calls"], notes_["confirm_refused"], notes_["confirm_failed"]) == (2, 1, 0)
    assert isinstance(notes_["confirm_seconds"], float)
    assert notes_["per_note"]["prestito"]["confirm"]["F1"]["confirmed"] is False


def test_record_switch_listed_off(on, monkeypatch):
    monkeypatch.setenv("RUN_RECORD", "true")
    monkeypatch.setenv("NOTE_FACTS_CONFIRM", "false")
    state, _, _ = _each([nota()])
    rec = RR.build(state, "")
    assert rec["switches"]["NOTE_FACTS_CONFIRM"] is False and "confirm_calls" not in rec["notes"]


@pytest.mark.parametrize("raw,want", [(None, 45.0), ("12", 12.0), ("x", 45.0), ("0", 45.0), ("-3", 45.0)])
def test_timeout_setting(monkeypatch, raw, want):
    if raw is None:
        monkeypatch.delenv("NOTE_CONFIRM_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("NOTE_CONFIRM_TIMEOUT_S", raw)
    assert DN.confirm_timeout_s() == want


def test_one_log_event_a_answer(on, vlogged):
    state, _, _ = _each([nota(facts=("Uno RIFIUTA SI:S1", "Due ROTTO SI:S2"))])
    DN.log_once(state)
    DN.log_once(state)
    got = [d for e, d in vlogged if e == DN.CONFIRM_EVENT]
    assert len(got) == 1
    assert {k: got[0][k] for k in ("confirm_calls", "confirm_refused", "confirm_failed")} == \
        {"confirm_calls": 2, "confirm_refused": 1, "confirm_failed": 1}
    DN.begin(state)
    DN.log_once(state)
    assert len([d for e, d in vlogged if e == DN.CONFIRM_EVENT]) == 2


def test_no_log_off(on, monkeypatch, vlogged):
    monkeypatch.delenv("NOTE_FACTS_CONFIRM")
    state, _, _ = _each([nota()])
    DN.log_once(state)
    assert not [e for e, _ in vlogged if e == DN.CONFIRM_EVENT]


# --- docs ------------------------------------------------------------------------------------------------------------

def test_docs():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `NOTE_FACTS_CONFIRM` | false |" in flags and "| `NOTE_CONFIRM_TIMEOUT_S` | `45` |" in flags
    assert "79.19.40.65" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    assert "Ricevi le frasi di un caso, un fatto e la frase del caso indicata" in copy
    assert "fatto non confermato: {ids}" in copy
