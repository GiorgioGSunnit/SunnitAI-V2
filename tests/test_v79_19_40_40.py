"""79.19.40.40 -- one change of method and four repairs. Part 1 (FRAME_BY_NUMBERS): the case frame cites sentence ids,
not quotes -- a field verified when its ids exist, the charge's article numbers found in its cited sentences by digits,
an id that does not exist asked again once, frame_quote_match never reached. Part 2 (ROLE_BY_NUMBERS): the client's
role from one call by numbers (closed kinds), defence first, role_reading's patterns not consulted, the conviction
rule first. Part 3: the act's header and signature never an «empty heading» (3a); a procedural article of the case's
own rito graded 2 or 3 delivered whatever channel found it (3b); WRITER_MUST_ADDRESS_FORM (3c); the premise of an act
for an accused client (3d). Synthetic fixtures only: invented names (Alfa, Beta, Caio, Tizio, Mevio, Gamma), invented
facts, no real matter, no model, no graph.
"""

import json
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
from src.rag import act_drafting as AD  # noqa: E402
from src.rag import case_frame as CF  # noqa: E402
from src.rag import fit_feed as FF  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import read_procedural as RP  # noqa: E402
from src.rag import request_blueprint as RB  # noqa: E402
from src.rag import verbose_logger  # noqa: E402


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


def _events(logged, name):
    return [d for e, d in logged if e == name]


def _verdict(fit, state="verified"):
    return {"fit": fit, "state": state, "failing": "", "why": "", "contradicts": []}


# --- Part 1: the case frame cites sentences, not quotes (FRAME_BY_NUMBERS) ------------------------------------------------

@pytest.fixture
def frame_on(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")
    monkeypatch.setenv("FRAME_BY_NUMBERS", "true")


# a scanned notice: split words («artif izi»), swapped characters («rcato», «pcr»), a space inside each article number
SCANNED = ("Assisto Caio Tizi.\n"
           "Il sig. Caio Tizi è imputato del rcato p. e p. dagli artt. 6 40 e 64 8 c.p. pcr avere, con artif izi e "
           "raggiri,\n"
           "indotto in errore Mevio Alfa procurandosi un ingiusto profitto. Il processo pende in primo grado davanti al "
           "Tribunale di Beta.\n"
           "Quali difese posso proporre?")


def _ids(text):
    return {s["text"][:30]: s["id"] for s in CF.numbered_sentences(text)}


def _reply(text, **over):
    ids = _ids(text)
    charge = next(v for k, v in ids.items() if k.startswith("Il sig. Caio"))
    tail = next(v for k, v in ids.items() if k.startswith("indotto"))
    court = next(v for k, v in ids.items() if k.startswith("Il processo"))
    client = next(v for k, v in ids.items() if k.startswith("Assisto"))
    ask = next(v for k, v in ids.items() if k.startswith("Quali"))
    out = {"parti": [{"nome": "Caio Tizi", "lato": "cliente", "ruolo_nel_fatto": "imputato", "frasi": [charge]},
                     {"nome": "Mevio Alfa", "lato": "controparte", "frasi": [tail]}],
           "cliente": {"nome": "Caio Tizi", "frasi": [client]},
           "ruolo": {"valore": "imputato/indagato", "fonte": "testo", "frasi": [charge]},
           "rito": {"valore": "penale", "frasi": [charge]},
           "stadio": {"valore": "primo_grado", "frasi": [court]},
           "addebito_o_domanda": [{"articolo": "artt. 640 e 648 c.p.", "descrizione": "truffa e ricettazione",
                                   "frasi": [charge, tail]}],
           "istituto": {"testo": "la difesa dell'imputato nel giudizio di primo grado", "frasi": [court]},
           "quesiti": [{"frasi": [ask]}]}
    out.update(over)
    return out


def test_part1_the_sentences_and_their_ids_are_the_fit_s(frame_on):
    sents = CF.numbered_sentences(SCANNED)
    fit = RP.case_sentences(SCANNED)            # the fit check's numbering (issue_records.sentences)
    assert [(s["id"], s["text"][:260]) for s in sents[:len(fit)]] == [(s["id"], s["text"]) for s in fit]
    rest = sents[len(fit):]                     # the request's own sentences, numbered after the case's
    assert {s["source"] for s in rest} == {"richiesta"} and any(s["text"].startswith("Assisto") for s in rest)


def test_part1_a_scanned_charge_is_verified_with_both_numbers(frame_on, logged, monkeypatch):
    def never(*a, **k):
        raise AssertionError("no quote is matched")
    monkeypatch.setattr(CF, "quote_check", never)
    monkeypatch.setattr(CF, "scan_found", never)
    seen = []

    def call(messages, kwargs):
        seen.append((messages, kwargs))
        return json.dumps(_reply(SCANNED))
    r = CF.read(SCANNED, call=call)
    assert len(seen) == 1 and seen[0][1] == CF.request_kwargs()        # the frame's own call format
    assert "frasi numerate" in seen[0][0][1].content and "Non copiare le frasi" in seen[0][0][0].content
    assert {"addebito_o_domanda", "ruolo", "rito", "stadio", "cliente", "parti", "istituto", "quesiti"} <= \
        set(r["verified"])
    charges = r["frame"]["addebiti"]
    assert [c["articolo"] for c in charges] == ["640 c.p.", "648 c.p."]
    assert charges[0]["frasi"] and "6 40" in charges[0]["frase"]
    assert r["frame"]["quesiti"] == ["Quali difese posso proporre?"]
    assert not _events(logged, "frame_quote_match")
    lines = {d["field"]: d for d in _events(logged, CF.NUMBERS_EVENT)}
    assert lines["addebito_o_domanda"]["verified"] and lines["addebito_o_domanda"]["ids"] == charges[0]["frasi"]


def test_part1_a_number_in_no_cited_sentence_leaves_the_charge_unverified(frame_on, logged):
    ids = _ids(SCANNED)
    court = next(v for k, v in ids.items() if k.startswith("Il processo"))
    reply = _reply(SCANNED, addebito_o_domanda=[{"articolo": "640 c.p.", "frasi": [court]}])
    r = CF.read(SCANNED, call=lambda m, k: json.dumps(reply))
    assert "addebito_o_domanda" not in r["verified"]
    assert any("numero non nelle frasi citate" in x for x in r["unverified"]["addebito_o_domanda"])
    line = next(d for d in _events(logged, CF.NUMBERS_EVENT) if d["field"] == "addebito_o_domanda")
    assert not line["verified"] and "640" in line["why"]


def test_part1_an_id_out_of_range_is_asked_again_once(frame_on, logged):
    bad = _reply(SCANNED, rito={"valore": "penale", "frasi": ["S99"]})
    good = _reply(SCANNED)
    seen = []

    def call(messages, kwargs):
        seen.append(messages)
        return json.dumps(bad if len(seen) == 1 else good)
    r = CF.read(SCANNED, call=call)
    assert len(seen) == 2 and "rito" in seen[1][-1].content and "S99" in seen[1][-2].content
    assert "rito" in r["verified"]
    log = _events(logged, CF.NUMBERS_REASK_EVENT)[-1]
    assert log["fields"] == ["rito"] and log["kept"]


def test_part1_the_re_ask_is_once_only(frame_on, logged):
    bad = _reply(SCANNED, rito={"valore": "penale", "frasi": ["S99"]})
    seen = []

    def call(messages, kwargs):
        seen.append(messages)
        return json.dumps(bad)
    r = CF.read(SCANNED, call=call)
    assert len(seen) == 2 and "rito" not in r["verified"]
    assert any("S99" in x for x in r["unverified"]["rito"])


def test_part1_a_description_is_accepted_when_its_ids_exist(frame_on):
    r = CF.read(SCANNED, call=lambda m, k: json.dumps(_reply(SCANNED)))
    assert r["frame"]["istituto"]["testo"] == "la difesa dell'imputato nel giudizio di primo grado"
    assert r["frame"]["istituto"]["citazione"][0].startswith("Il processo pende")


@pytest.mark.parametrize("chunk, number, found", [
    ("artt. 6 40 e 64 8 c.p.", "640", True),
    ("art. 6\n40-bis c.p.", "640-bis", True),
    ("art. 640 bis c.p.", "640", False),            # the suffix kept: 640-bis is another article
    ("art. 6.40 c.p.", "640", True),
    ("artt. 640, 61 n. 7 c.p.", "61", True),
    ("art. 640 c.p.", "648", False),
])
def test_part1_numbers_compared_by_digits(chunk, number, found):
    assert (CF._digits(number) in CF.chunk_numbers(chunk)) is found


def test_part1_off_the_frame_asks_for_quotes_as_before(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")
    monkeypatch.delenv("FRAME_BY_NUMBERS", raising=False)
    seen = []
    CF.read(SCANNED, call=lambda m, k: seen.append(m) or "{}")
    assert seen[0][0].content == CF.prompt_system() and "frasi numerate" not in seen[0][1].content


# --- Part 2: the client's role by sentence numbers (ROLE_BY_NUMBERS) ---------------------------------------------------------

@pytest.fixture
def role_on(monkeypatch):
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.setenv("ACT_DRAFTING", "true")   # 79.19.40.41: drafting from a case is its own switch
    monkeypatch.setenv("ROLE_BY_NUMBERS", "true")

    def never(*a, **k):
        raise AssertionError("role_reading's patterns are not consulted")
    monkeypatch.setattr(RB, "role_evidence", never)


def _answer(monkeypatch, pick):
    """The role call answered by pick(sentences) -> [(id, kind)]; the calls kept."""
    seen = []

    def call(messages):
        seen.append(messages)
        lines = [x.split(" ", 1) for x in messages[1].content.split("FRASI:\n", 1)[1].split("\n") if x.strip()]
        return json.dumps({"frasi": [{"id": i, "tipo": k} for i, k in pick(dict(lines))]})
    monkeypatch.setattr(RB, "_role_default_call", call)
    return seen


def _find(sents, start):
    return next(i for i, t in sents.items() if t.startswith(start))


# wording role_reading's patterns do not hold: the neighbours «intendono ottenere il ristoro» of what they suffered
SUED = ("Assisto la Gamma S.r.l.\nI condomini dello stabile di via Alfa lamentano infiltrazioni nei loro appartamenti. "
        "Gli stessi imputano alla Gamma le infiltrazioni e intendono ottenere il ristoro di quanto patito. "
        "Come posso tutelarla?")


def test_part2_a_client_others_claim_damages_from_is_the_defendant(role_on, monkeypatch, logged):
    seen = _answer(monkeypatch, lambda s: [(_find(s, "Gli stessi"), "claim_against_client")])
    state = {"intake": {"blueprint": {"client": "Gamma S.r.l."}}, "posture": {"role": "attore", "family": "civile"}}
    out = RB.settle_role(state, SUED)
    assert out["role"] == "convenuto" and out["by"] == RB.BY_NUMBERS and out["won"] == "lettura"
    assert state["posture"]["role"] == "convenuto" and out["overrode"] == "attore"
    assert "CLIENTE: Gamma S.r.l." in seen[0][1].content
    log = _events(logged, RB.ROLE_NUMBERS_EVENT)[-1]
    assert log["role"] == "convenuto" and log["intake"] == "attore" and log["won"] == "lettura"
    assert list(log["kinds"].values()) == ["claim_against_client"] and log["ids"]


def test_part2_a_client_reported_who_also_claims_is_on_the_defence_side(role_on, monkeypatch):
    # 79.19.40.44 (part 3): the role call never changes the family -- a civil matter reads only the civil kinds (the
    # charge is not one of them: the client's claim makes it the claimant); a penal one makes the client the accused
    text = ("Assisto Caio. Mevio ha sporto querela nei confronti di Caio per lesioni. Caio a sua volta chiede a "
            "Mevio la restituzione dell'auto. Cosa posso fare?")
    _answer(monkeypatch, lambda s: [(_find(s, "Mevio ha sporto"), "charge_against_client"),
                                    (_find(s, "Caio a sua volta"), "client_claims")])
    state = {"intake": {"blueprint": {"client": "Caio"}}, "posture": {"role": "attore", "family": "civile"}}
    out = RB.settle_role(state, text)
    assert out["side"] == RB.SIDE_CLAIM and out["role"] == "attore" and out["family"] == "civile"
    assert "family_was" not in out and state["posture"]["family"] == "civile"
    state = {"intake": {"blueprint": {"client": "Caio"}}, "posture": {"role": "persona_offesa", "family": "penale",
                                                                      "rito": "penale"}}
    out = RB.settle_role(state, text)
    assert out["side"] == RB.SIDE_DEFENCE and out["role"] == "imputato" and out["family"] == "penale"


def test_part2_a_client_no_sentence_speaks_of_keeps_the_intake_s_role(role_on, monkeypatch, logged):
    text = "Assisto Tizio. Il contratto con Beta è stato firmato a marzo. Quali sono i termini?"
    _answer(monkeypatch, lambda s: [])
    state = {"intake": {"blueprint": {"client": "Tizio"}}, "posture": {"role": "attore", "family": "civile"}}
    out = RB.settle_role(state, text)
    assert out["role"] == "attore" and out["by"] == RB.BY_POSTURE and out["won"] == "posizione"
    assert _events(logged, RB.ROLE_NUMBERS_EVENT)[-1]["kinds"] == {}


def test_part2_the_conviction_rule_runs_first(role_on, monkeypatch):
    def never(messages):
        raise AssertionError("no call: the conviction fixed the role")
    monkeypatch.setattr(RB, "_role_default_call", never)
    state = {"intake": {"blueprint": {"client": "Caio"}}, "posture": {"role": "persona_offesa", "family": "penale"},
             "request": "Prepara l'atto di appello contro la sentenza."}
    out = RB.settle_role(state, "Caio è stato condannato dal Tribunale di Beta per furto. Prepara l'atto di appello "
                                "contro la sentenza.")
    assert out["by"] == RB.BY_CONVICTION and out["role"] == "imputato"


def test_part2_a_client_named_by_a_description_is_passed_as_written(role_on, monkeypatch):
    text = ("Il mio assistito ha ricevuto un atto di citazione da Beta, che gli chiede il pagamento di una fornitura. "
            "Come rispondo?")
    seen = _answer(monkeypatch, lambda s: [(_find(s, "Il mio assistito"), "claim_against_client")])
    state = {"intake": {"blueprint": {"client": ""}}, "posture": {"role": "", "family": "civile"}}
    out = RB.settle_role(state, text)
    assert "CLIENTE: Il mio assistito" in seen[0][1].content and out["role"] == "convenuto"


def test_part2_a_second_settling_reuses_the_reading(role_on, monkeypatch):
    seen = _answer(monkeypatch, lambda s: [(_find(s, "Gli stessi"), "claim_against_client")])
    state = {"intake": {"blueprint": {"client": "Gamma S.r.l."}}, "posture": {"role": "attore", "family": "civile"}}
    RB.settle_role(state, SUED)
    again = RB.settle_role(state, SUED)
    assert len(seen) == 1 and again["role"] == "convenuto" and again["intake"] == "attore"


def test_part2_an_id_or_a_kind_outside_the_list_is_dropped(role_on, monkeypatch):
    _answer(monkeypatch, lambda s: [("S99", "claim_against_client"), (_find(s, "Gli stessi"), "vittima")])
    state = {"intake": {"blueprint": {"client": "Gamma S.r.l."}}, "posture": {"role": "attore", "family": "civile"}}
    out = RB.settle_role(state, SUED)
    assert out["role"] == "attore" and [d["why"] for d in out["numbers"]["dropped"]] == ["id inesistente",
                                                                                        "tipo fuori elenco"]


@pytest.mark.parametrize("kinds, family, side, fam", [
    (["decision_against_client"], "penale", RB.SIDE_DEFENCE, "penale"),
    (["decision_against_client"], "civile", "", "civile"),          # outside a penal matter: the intake's
    (["decision_against_client", "client_appeals_or_applies"], "tributario", RB.SIDE_CLAIM, "tributario"),
    (["client_appeals_or_applies"], "amministrativo", RB.SIDE_CLAIM, "amministrativo"),
    (["charge_against_client", "claim_against_client"], "civile", RB.SIDE_DEFENCE, "civile"),
    (["none"], "civile", "", "civile"),
])
def test_part2_the_role_follows_from_the_kinds_defence_first(kinds, family, side, fam):
    assert RB.role_from_kinds(kinds, family) == (side, fam)


def test_part2_off_the_patterns_read_as_before(monkeypatch):
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.setenv("ACT_DRAFTING", "true")   # 79.19.40.41: drafting from a case is its own switch
    monkeypatch.delenv("ROLE_BY_NUMBERS", raising=False)

    def never(messages):
        raise AssertionError("no call with the switch off")
    monkeypatch.setattr(RB, "_role_default_call", never)
    state = {"intake": {"blueprint": {"client": "Caio"}}, "posture": {"role": "attore", "family": "civile"}}
    out = RB.settle_role(state, "Caio è stato citato in giudizio da Beta per il risarcimento del danno.")
    assert out["by"] == RB.BY_TEXT and out["role"] == "convenuto"


# --- Part 3a: the act's header is never an empty heading --------------------------------------------------------------------

TEMPLATE = """**TRIBUNALE ORDINARIO DI ALFA**
**Sezione penale**
**Proc. n. 123/2031 R.G.N.R.**
**ATTO DI APPELLO**
**ai sensi dell'art. 593 c.p.p.**
**nell'interesse di**
**CAIO TIZI**
**contro**
**la sentenza n. 45/2031 del Tribunale di Alfa**

## MOTIVI

### Primo motivo

La condotta è scriminata dall'art. 52 c.p.

### Secondo motivo

## CONCLUSIONI

Voglia la Corte riformare la sentenza.

**Alfa, lì**
**Avv. Mevio Beta**"""


def test_part3a_the_template_s_own_header_and_signature_are_kept():
    log = {}
    out = AD.act_tidy(TEMPLATE, log)
    for line in TEMPLATE.split("\n"):
        if line.strip() and line != "### Secondo motivo":
            assert line in out, line
    assert log["empty_headings_removed"] == ["### Secondo motivo"]


def test_part3a_an_empty_heading_in_the_body_still_goes():
    text = "**ATTO DI OPPOSIZIONE**\n\n## FATTO\n\nIl fatto.\n\n## DIRITTO\n\n### Primo motivo\n\n## CONCLUSIONI\n\nSi chiede."
    log = {}
    out = AD.act_tidy(text, log)
    assert "### Primo motivo" not in out and "**ATTO DI OPPOSIZIONE**" in out and "## DIRITTO" not in out


# --- Part 3b: a procedural article of the case's own rito, whatever channel found it ---------------------------------------

def test_part3b_a_procedural_remedy_outside_the_search_s_places_is_delivered(monkeypatch, logged):
    monkeypatch.setenv("WRITER_APPROVED", "true")
    state = {"posture": {"family": "civile", "role": "convenuto"},
             "records": {"9001 c.c.": {"grade": 3}, "700 c.p.c.": {"grade": 3}, "669-bis c.p.c.": {"grade": 2},
                         "324 c.p.p.": {"grade": 3}, "702 c.p.c.": {"grade": 1}},
             "applicability": {"verdicts": {"9001 c.c.": _verdict("si")}},
             "procedural_search": {"places": {"placed": [{"article": "700 c.p.c.", "why": "cap"}], "in_cap": [],
                                              "over_limit": []}}}
    out = FF.writer_material(state, {"lines": ["9001 c.c."], "general_part": [], "grade3": [], "grade2": []})
    assert out["procedural"] == ["700 c.p.c.", "669-bis c.p.c."]       # not «324 c.p.p.» (another rito's), not grade 1
    assert state["writer_approved"]["procedural_other_channel"] == ["669-bis c.p.c."]


def test_part3b_the_group_s_limit_holds(monkeypatch):
    monkeypatch.setenv("WRITER_APPROVED", "true")
    monkeypatch.setenv("PROCEDURAL_SEARCH_K", "1")
    monkeypatch.setenv("PROCEDURAL_SEARCH_EVENTS", "1")
    state = {"posture": {"family": "civile"}, "records": {"700 c.p.c.": {"grade": 3}, "669-bis c.p.c.": {"grade": 2}}}
    got, left = FF.procedural_group(state, set())
    assert got == ["700 c.p.c."] and left == [{"article": "669-bis c.p.c.", "why": "oltre il limite del gruppo (1)"}]


# --- Part 3c: the institutes form's own number ---------------------------------------------------------------------------

def _form_write(monkeypatch, logged):
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.setenv("ACT_DRAFTING", "true")   # 79.19.40.41: drafting from a case is its own switch
    monkeypatch.setenv("WRITER_APPROVED", "true")
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1062 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": [], "grade2_why": {}, "grade2_withheld": []})
    state = {**R33._state(), "request_form": "istituti", "intake": {"form": "istituti", "blueprint": {"also": []}},
             "applicability": {"verdicts": {"1062 c.c.": _verdict("si")}}}
    seen = {}

    def call(messages, max_tokens):
        seen.update(system=messages[0].content, human=messages[1].content)
        return "## Istituti di diritto sostanziale\n\n**Servitù** La servitù per destinazione (art. 1062 c.c.)."
    O.write(state, {"analysis": {"linea_principale": {"articolo": "1062 c.c.", "stato": "verificata"}}},
            R33.ROWS, "Il caso di Carlo Mori.", "", call=call)
    return seen


def test_part3c_with_0_the_form_is_written_as_before(monkeypatch, logged):
    monkeypatch.delenv("WRITER_MUST_ADDRESS_FORM", raising=False)
    monkeypatch.setenv("WRITER_MUST_ADDRESS", "8")
    seen = _form_write(monkeypatch, logged)
    assert FF.MUST_ADDRESS_RULE_FORM not in seen["system"] and FF.MUST_ADDRESS_LEAD not in seen["human"]
    assert not [d for d in _events(logged, "writer_coverage") if d.get("must_address")]


def test_part3c_the_form_s_number_governs_the_form(monkeypatch, logged):
    monkeypatch.setenv("WRITER_MUST_ADDRESS_FORM", "3")
    monkeypatch.setenv("WRITER_MUST_ADDRESS", "0")          # the opinion's number: not the form's
    seen = _form_write(monkeypatch, logged)
    assert seen["system"].endswith(FF.MUST_ADDRESS_RULE_FORM) and FF.MUST_ADDRESS_LEAD in seen["human"]


def test_part3c_the_opinion_reads_its_own_number(monkeypatch):
    monkeypatch.setenv("WRITER_APPROVED", "true")
    monkeypatch.setenv("WRITER_MUST_ADDRESS", "1")
    monkeypatch.setenv("WRITER_MUST_ADDRESS_FORM", "0")
    state = {"applicability": {"verdicts": {"1062 c.c.": _verdict("si"), "1063 c.c.": _verdict("si")}}}
    material = {"lines": ["1062 c.c."], "approved": ["1063 c.c."]}
    assert FF.must_address(state, material) == ["1062 c.c."]
    assert FF.must_address(state, material, form=True) == []


# --- Part 3d: the premise of an act for an accused client ------------------------------------------------------------------

def _defence_brief(own):
    return {"atto": "Atto di appello", "lato": "difesa", "addebito": ["640 c.p.", "61 c.p."],
            "linea": {"norma": "61 c.p.", "tesi": "Le aggravanti concomitanti rafforzano l'addebito principale",
                      "fatti": []},
            "difesa": own, "motivi": [], "subordinata": []}


def test_part3d_the_premise_prints_the_charge_then_the_defence_s_ground():
    b = _defence_brief({"norma": "52 c.p.", "tesi": "legittima difesa", "fatti": ["S2"]})
    text = AD.premise(b)
    assert "Addebito da contrastare: 640 c.p., 61 c.p." in text and "Linea della difesa: legittima difesa (52 c.p.)" in text
    assert "Linea scelta" not in text and "rafforzano" not in text
    assert text.index("Addebito da contrastare") < text.index("Linea della difesa")


def test_part3d_no_defence_ground_no_act(monkeypatch, logged):
    monkeypatch.setattr(AD, "brief", lambda state, material: _defence_brief(None))
    monkeypatch.setattr(AD, "choose", lambda bp, posture, case: {"source": AD.SOURCE_TABLE, "rows_matched": [0],
                                                                 "acts": [{"name": "Atto di appello"}],
                                                                 "act": {"name": "Atto di appello"}})
    prep = AD.prepared({"posture": {}, "intake": {"blueprint": {}}})
    assert prep["not_drafted"] and AD.PREMISE_NO_DEFENCE in prep["answer"] and "Linea scelta" not in prep["answer"]
    assert _events(logged, "act_not_drafted")


def test_part3d_the_brief_marks_the_defence_s_own_ground(monkeypatch):
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.setenv("ACT_DRAFTING", "true")   # 79.19.40.41: drafting from a case is its own switch
    verified = {"analysis": {"linea_principale": {"articolo": "640 c.p.", "stato": "verificata", "tesi": "truffa"},
                             "linea_subordinata": {"articolo": "61 c.p.", "stato": "verificata",
                                                   "tesi": "Le aggravanti concomitanti rafforzano l'addebito"}},
                "relabel": {"applied": True, "accusa": {"articolo": "640 c.p."}, "difesa": {"articolo": ""},
                            "accuse": []}}
    state = {"posture": {"family": "penale", "role": "imputato"}, "sentences": [],
             "intake": {"blueprint": {"client": "Caio"}}}
    RB.settle_role(state, "Caio è stato rinviato a giudizio per truffa.")
    b = AD.brief(state, {"verified": verified})
    assert b["lato"] == "difesa" and b["difesa"] is None          # the aggravating line is no defence ground
    assert AD.PREMISE_NO_DEFENCE in AD.premise(b) and "rafforzano" not in AD.premise(b)


# --- the whole build ------------------------------------------------------------------------------------------------------

def test_docs_and_copy_rows():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    for name in ("FRAME_BY_NUMBERS", "ROLE_BY_NUMBERS", "WRITER_MUST_ADDRESS_FORM"):
        assert name in flags, name
    limits = (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    assert "79.19.40.40" in limits
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for text in (CF.NUMBERS_SYSTEM[:60], CF.NUMBERS_REASK[:50], RB.ROLE_SYSTEM[:60], AD.PREMISE_DEFENCE[:18],
                 AD.PREMISE_NO_DEFENCE[:50]):
        assert text in copy, text


def test_the_protected_files_are_unchanged():
    import subprocess
    got = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "data/distinction_notes.json",
                          "data/distinction_note_facts.json", "data/act_by_stage.json"], cwd=ROOT)
    assert got.returncode == 0
