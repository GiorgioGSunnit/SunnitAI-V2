"""79.19.40.43 -- two repairs. Part 1 (FRAME_BY_NUMBERS): the frame call on a long document -- its deadline and its
reply's allowance grow with the sentences (today's up to a short case), the reply asks the charge first and carries ids
and short values only, a cut reply keeps its complete fields and only the missing ones are asked again (once, by name),
an empty field the text plainly holds is a form fault asked again once; with no charge read where the act states one,
the answer says so. Part 2: the client and the role -- the prompt names the client's forms and never leaves the role
null, both re-asked when empty, and the header says for which side the opinion is written when the frame has no client.
Synthetic fixtures only: invented names (Alfa, Beta, Caio, Tizio, Mevio), invented facts, no real matter, no model, no
graph.
"""

import json
import os
import subprocess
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

from src.rag import case_frame as CF  # noqa: E402
from src.rag import interaction_copy as C  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import render_computed as RC  # noqa: E402
from src.rag import verbose_logger  # noqa: E402


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


def _events(logged, name):
    return [d for e, d in logged if e == name]


@pytest.fixture
def frame_on(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")
    monkeypatch.setenv("FRAME_BY_NUMBERS", "true")


# --- Part 1: the frame read on a long document ---------------------------------------------------------------------------

def _long_text(n=200, charge_at=180):
    lines = ["Assisto Caio Tizi."]
    for i in range(1, n + 1):
        if i == charge_at:
            lines.append(f"Al punto {i} del verbale Caio Tizi è imputato del reato previsto dall'art. 640 c.p. per avere "
                         f"indotto in errore Mevio Alfa.")
        else:
            lines.append(f"Al punto {i} del verbale si legge che la società Beta ha ricevuto la merce del lotto {i}.")
    lines.append("Il processo pende in primo grado davanti al Tribunale di Gamma.")
    lines.append("Quali difese posso proporre?")
    return "\n".join(lines)


def _id_of(text, start):
    return next(s["id"] for s in CF.numbered_sentences(text) if s["text"].startswith(start))


def _long_reply(text, at="Al punto 180 ", **over):
    charge = _id_of(text, at)
    court, client, ask = _id_of(text, "Il processo"), _id_of(text, "Assisto"), _id_of(text, "Quali")
    out = {"addebito_o_domanda": [{"articolo": "640 c.p.", "descrizione": "truffa", "frasi": [charge]}],
           "parti": [{"nome": "Caio Tizi", "lato": "cliente", "ruolo_nel_fatto": "imputato", "frasi": [charge]},
                     {"nome": "Mevio Alfa", "lato": "controparte", "ruolo_nel_fatto": "indotto in errore",
                      "frasi": [charge]}],
           "cliente": {"nome": "Caio Tizi", "frasi": [client]},
           "ruolo": {"valore": "imputato/indagato", "fonte": "testo", "frasi": [charge]},
           "rito": {"valore": "penale", "frasi": [charge]},
           "stadio": {"valore": "primo_grado", "frasi": [court]},
           "istituto": {"testo": "difesa dell'imputato", "frasi": [court]},
           "quesiti": [{"frasi": [ask]}]}
    out.update(over)
    return out


def test_part1_a_short_case_keeps_today_s_budget_and_a_long_one_grows_to_a_ceiling():
    assert CF.numbers_budget(40) == (15.0, 30.0, 1500)
    assert CF.numbers_kwargs(40) == CF.request_kwargs()                 # a short case: the call exactly as today
    deadline, total, allowance = CF.numbers_budget(204)
    assert 1500 < allowance < CF.NUMBERS_TOKENS_CEILING and 15 < deadline < CF.NUMBERS_DEADLINE_CEILING_S and total > 30
    assert CF.numbers_budget(5000) == (CF.NUMBERS_DEADLINE_CEILING_S, CF.NUMBERS_TOTAL_CEILING_S,
                                       CF.NUMBERS_TOKENS_CEILING)
    grown = CF.numbers_kwargs(204)
    assert {k: v for k, v in grown.items() if k != "max_tokens"} == \
        {k: v for k, v in CF.request_kwargs().items() if k != "max_tokens"}      # the format unchanged


def test_part1_two_hundred_sentences_with_the_charge_in_the_180th_give_a_verified_charge(frame_on, logged):
    text = _long_text()
    sents = CF.numbered_sentences(text)
    assert len(sents) >= 200
    seen = []
    r = CF.read(text, call=lambda m, k: seen.append(k) or json.dumps(_long_reply(text)))
    assert len(seen) == 1 and seen[0]["max_tokens"] == CF.numbers_budget(len(sents))[2] > 1500
    assert "addebito_o_domanda" in r["verified"] and r["frame"]["addebito_o_domanda"]["articolo"] == "640 c.p."
    call = _events(logged, CF.FRAME_CALL_EVENT)[-1]
    assert call["sentences"] == len(sents) and call["allowance"] > 1500 and call["deadline"] > 15
    assert call["cut"] is False and call["reasked"] == []


def _cut_after(reply, fields):
    """The reply's JSON (its keys in REPLY_ORDER) cut inside the field after the given number of fields."""
    ordered = {k: reply[k] for k in CF.REPLY_ORDER}
    full = json.dumps(ordered, ensure_ascii=False)
    nxt = CF.REPLY_ORDER[fields]
    at = full.index(f'"{nxt}"')
    return full[:at + len(nxt) + 12]                # into the next field's value, never closed


def test_part1_a_reply_cut_after_three_fields_keeps_them_and_asks_the_rest_once(frame_on, logged):
    text = _long_text()
    first = _long_reply(text)
    second = _long_reply(text, addebito_o_domanda=[{"articolo": "648 c.p.", "frasi": [_id_of(text, "Al punto 180")]}])
    seen = []

    def call(messages, kwargs):
        seen.append(messages)
        return _cut_after(first, 3) if len(seen) == 1 else json.dumps(second)
    r = CF.read(text, call=call)
    assert len(seen) == 2                                   # once only
    note = seen[1][-1].content
    rest = ["ruolo", "rito", "stadio", "istituto", "quesiti"]
    assert all(f in note for f in rest) and CF.REASK_WHY["cut"] in note and "addebito_o_domanda" not in note
    call_log = _events(logged, CF.FRAME_CALL_EVENT)[-1]
    assert call_log["cut"] and call_log["kept"] == ["addebito_o_domanda", "parti", "cliente"]
    assert call_log["reasked"] == rest
    assert r["frame"]["addebito_o_domanda"]["articolo"] == "640 c.p."       # a kept field never taken from the second
    assert set(rest) <= set(r["verified"])


def test_part1_a_cut_reply_is_never_read_as_one_of_its_pieces(frame_on):
    text = _long_text()
    reply = _long_reply(text)
    cut = _cut_after(reply, 1)              # the charge whole, the parties cut inside: a party object complete
    raw, was_cut = CF.numbers_reply_of(cut)
    assert was_cut and list(raw) == ["addebito_o_domanda"]          # never {"nome": …} taken as the frame
    raw, was_cut = CF.numbers_reply_of('{"addebito_o_domanda": [{"articolo": "640')
    assert was_cut and raw == {}                                    # nothing complete: every field asked again
    with pytest.raises(ValueError):
        CF.numbers_reply_of("")
    assert CF.numbers_reply_of(json.dumps({"quadro": {"rito": {"valore": "penale"}}})) == \
        ({"rito": {"valore": "penale"}}, False)


def test_part1_an_empty_charge_the_text_holds_is_asked_again_once(frame_on, logged):
    text = _long_text(n=30, charge_at=20)
    charge = _id_of(text, "Al punto 20 ")
    empty = _long_reply(text, at="Al punto 20 ", addebito_o_domanda=None, ruolo={"valore": "imputato/indagato", "frasi": [charge]},
                        rito={"valore": "penale", "frasi": [charge]},
                        parti=[{"nome": "Caio Tizi", "lato": "cliente", "frasi": [charge]}])
    full = dict(empty, addebito_o_domanda=[{"articolo": "640 c.p.", "frasi": [charge]}])
    seen = []

    def call(messages, kwargs):
        seen.append(messages)
        return json.dumps(empty if len(seen) == 1 else full)
    r = CF.read(text, call=call)
    assert len(seen) == 2 and "addebito_o_domanda" in seen[1][-1].content and CF.REASK_WHY["empty"] in seen[1][-1].content
    assert "addebito_o_domanda" in r["verified"]
    assert _events(logged, CF.NUMBERS_REASK_EVENT)[-1]["fields"] == ["addebito_o_domanda"]
    seen.clear()
    r = CF.read(text, call=lambda m, k: seen.append(m) or json.dumps(empty))
    assert len(seen) == 2 and "addebito_o_domanda" not in r["verified"]      # asked once, never twice


def test_part1_an_empty_field_the_text_does_not_hold_is_not_asked():
    assert not CF.plainly_held("addebito_o_domanda", "Il contratto di fornitura tra Alfa e Beta è scaduto ieri.")
    assert CF.plainly_held("addebito_o_domanda", "Caio è imputato del reato di truffa.")
    assert not CF.plainly_held("istituto", "Caio è imputato del reato di truffa.")
    assert CF.plainly_held("rito", "x", rito_hint="penale") and not CF.plainly_held("rito", "x", rito_hint="sconosciuto")


def test_part1_the_prompt_asks_the_charge_first_and_short_values():
    system = CF.NUMBERS_SYSTEM
    keys = [system.index(f'\\"{k}\\"') if f'\\"{k}\\"' in system else system.index(f'"{k}"') for k in CF.REPLY_ORDER]
    assert keys == sorted(keys)
    assert "Non copiare le frasi" in system and "al massimo cinque parole" in system and "mai una frase del testo" in system


@pytest.fixture
def penal_no_charge(frame_on, monkeypatch):
    monkeypatch.setattr(CF, "held", lambda holder: {"frame": {}})
    monkeypatch.setattr(CF, "charges", lambda holder: [])


def test_part1_no_charge_read_where_the_act_states_one_is_said(penal_no_charge, logged):
    state = {}
    posture = {"rito": "penale", "stage": "indagini", "stage_reading": {"title_article": "415-bis c.p.p."}}
    got = flow.charge_unread(state, posture)
    assert got == {"title": "415-bis c.p.p.", "stage": ""} and state["charge_unread"] == got
    analysis = {"hypothesis_lead": {"article": "640 c.p.", "rubrica": "Truffa", "source": "lead"}, "charge_unread": True}
    title, line = RC.hypothesis_block(analysis)
    assert line.startswith("L'imputazione non è stata letta") and "non è indicata" not in line and "640 c.p." in line
    assert "Non presentare la linea principale" in O.CHARGE_UNREAD_WRITER
    assert flow.charge_unread({}, {"rito": "penale", "stage": "primo_grado"})["stage"] == "primo_grado"


def test_part1_no_charge_said_outside_those_cases(penal_no_charge):
    assert flow.charge_unread({}, {"rito": "penale", "stage": "indagini"}) == {}          # no act stating a charge
    assert flow.charge_unread({}, {"rito": "civile", "stage": "primo_grado"}) == {}       # not penal
    assert flow.charge_unread({}, {"rito": "penale", "stage": "primo_grado", "prior_decisions": [
        {"outcome": "contestazione", "articles": ["640 c.p."]}]}) == {}                  # the intake read a charge
    analysis = {"hypothesis_lead": {"article": "640 c.p.", "source": "lead"}}
    assert "non è indicata" in RC.hypothesis_block(analysis)[1]                           # the approved line as before


def test_part1_off_nothing_changes(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")
    monkeypatch.delenv("FRAME_BY_NUMBERS", raising=False)
    seen = []
    CF.read("Caio è stato citato da Beta per il pagamento di una fornitura. Come mi difendo?",
            call=lambda m, k: seen.append(k) or "{}")
    assert len(seen) == 1 and seen[0] == CF.request_kwargs()            # no re-ask, no budget, as before
    assert flow.charge_unread({}, {"rito": "penale", "stage": "primo_grado"}) == {}


# --- Part 2: the client and the role -------------------------------------------------------------------------------------

SHORT = ("Assisto Caio Tizi. Il 3 marzo Caio Tizi ha preso l'auto di Mevio Alfa senza il suo permesso e l'ha restituita "
         "il giorno dopo. Mevio Alfa ha sporto denuncia. Quali reati rischia il mio assistito?")


def test_part2_an_empty_client_and_role_are_asked_again_once(frame_on, logged):
    ids = {s["text"][:12]: s["id"] for s in CF.numbered_sentences(SHORT)}
    fact = next(v for k, v in ids.items() if k.startswith("Il 3 marzo"))
    client = next(v for k, v in ids.items() if k.startswith("Assisto"))
    ask = next(v for k, v in ids.items() if k.startswith("Quali"))
    base = {"addebito_o_domanda": None,
            "parti": [{"nome": "Caio Tizi", "lato": "cliente", "ruolo_nel_fatto": "ha preso l'auto", "frasi": [client]},
                      {"nome": "Mevio Alfa", "lato": "controparte", "ruolo_nel_fatto": "denunciante", "frasi": [fact]}],
            "cliente": None, "ruolo": None, "rito": {"valore": "penale", "frasi": [fact]},
            "stadio": {"valore": "indagini", "frasi": [fact]}, "istituto": None, "quesiti": [{"frasi": [ask]}]}
    full = dict(base, cliente={"nome": "Caio Tizi", "frasi": [client]},
                ruolo={"valore": "imputato/indagato", "fonte": "dedotto", "frasi": [fact]})
    seen = []
    r = CF.read(SHORT, call=lambda m, k: seen.append(m) or json.dumps(base if len(seen) == 1 else full))
    assert len(seen) == 2
    log = _events(logged, CF.NUMBERS_REASK_EVENT)[-1]
    assert {"cliente", "ruolo"} <= set(log["fields"]) and log["kept"]
    assert {"cliente", "ruolo"} <= set(r["verified"]) and r["frame"]["cliente"]["nome"] == "Caio Tizi"


def test_part2_the_prompt_names_the_client_s_forms_and_never_leaves_the_role_null():
    assert "«assisto X»" in CF.NUMBERS_SYSTEM and "«il mio assistito X»" in CF.NUMBERS_SYSTEM
    assert "mai null" in CF.NUMBERS_SYSTEM


def test_part2_with_no_frame_client_the_header_names_the_side(frame_on, monkeypatch, logged):
    monkeypatch.setattr(flow, "_log", lambda event, data=None, *a, **k: logged.append((event, data)))
    monkeypatch.setattr(CF, "held", lambda holder: {"frame": {}, "status": CF.OK, "verified": ["rito"]})
    monkeypatch.setattr(CF, "bound", lambda holder, field: None)
    line = flow.side_only_line({"mode": "single_shot"}, {"role": "imputato", "stage": "indagini"})
    assert line == C.CLIENT_SIDE_ONLY.format(parte="indagato")
    assert any(e == "client_settled" and d["how"] == "side_only" for e, d in logged)
    assert flow.side_only_line({}, {"role": "sconosciuto"}) == ""
    assert flow.side_only_line({"answered_in_reply": True}, {"role": "imputato"}) == ""      # quiet in the rounds
    monkeypatch.setattr(CF, "held", lambda holder: {"frame": {}, "status": CF.MALFORMED, "verified": []})
    assert flow.side_only_line({}, {"role": "imputato"}) == ""                               # a failed frame: as off
    monkeypatch.setattr(CF, "held", lambda holder: {"frame": {}, "status": CF.OK, "verified": ["rito"]})
    monkeypatch.setattr(CF, "bound", lambda holder, field: "Caio Tizi" if field == "cliente" else None)
    assert flow.side_only_line({}, {"role": "imputato"}) == ""                               # the frame's client


# --- the whole build ------------------------------------------------------------------------------------------------------

def test_docs_and_copy_rows():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    limits = (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    assert "79.19.40.43" in flags and "`frame_call`" in flags and "79.19.40.43" in limits
    for text in (CF.REASK_WHY["cut"], flow.CHARGE_UNREAD_HEADER[:50], RC.CHARGE_UNREAD_LINE[:50],
                 O.CHARGE_UNREAD_WRITER[:50], C.CLIENT_SIDE_ONLY[:40], CF.NUMBERS_REASK[:50]):
        assert text in copy, text


def test_the_protected_files_are_unchanged():
    got = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "data/distinction_notes.json",
                          "data/distinction_note_facts.json", "data/act_by_stage.json"], cwd=ROOT)
    assert got.returncode == 0
