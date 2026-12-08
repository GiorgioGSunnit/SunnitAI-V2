"""79.19.39.2 (Flav, 8 Dec 2026) -- on 79.19.39.1's addendum (e0215eb):

  elements  the format line shows two lines, as placeholders; a partial reply is read -- the lines it answers replace
            the records' verdicts, a line it leaves out keeps them, an element it leaves out keeps its record's; a reply
            answering no line is malformed (one retry, then the records stand).
  penal     a frame with a settled charge or a penal hypothesis (a «penale» matter) takes the penal candidate order with
            the rito «sconosciuto» (analysis_step.penal_view; a verified rito decides as before); with a «penale»
            matter the contract type is the civil matter's; «prestito di <una cosa>» is a comodato, lent money a mutuo.
            After the re-run (Flav): only a charge from the user's text is fixed as the lead -- «rubrica_match» (the
            first read's hypothesis by its rubrica) is supposed, as «read_hypothesis» and «case_frame».
  scope     a cut step reply limits the opinion only when the lead was lost (charge_forced, fallback); else logged.
  map       the matter map reads the quesiti too; a matter's institutions (the rows «institution_of» it) come before
            its own articles.

Every text below is this file's own: the articles, the matters and the case sentences invented. No model, no graph.
"""

import json
import os
import re
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from src.rag import analysis_step as A  # noqa: E402
from src.rag import case_frame  # noqa: E402
from src.rag import line_elements as LE  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import matter_floor as M  # noqa: E402
from src.rag import opinion_scope as S  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402

UNKNOWN = {"rito": {"valore": "sconosciuto", "intake": "sconosciuto"}}


# --- (1) the elements call ----------------------------------------------------------------------------------------------

def _norm(article, elements=()):
    return {"article": article, "rubrica": f"Rubrica {article}", "text": f"Testo dell'art. {article}.",
            "elements": [{"id": f"r{i}", "testo": t, "eid": f"A{A._id_token(article)}:E{i + 1}"}
                         for i, t in enumerate(elements)], "periods": [], "fit": "", "remedy": False}


def _inp():
    return {"frame": {}, "norms": [_norm("901 c.c.", ("il contratto", "l'inadempimento", "la gravità")),
                                   _norm("902 c.c.", ("il danno",))],
            "graded": [{"article": "901 c.c.", "grade": 3, "elements": [{"id": "r0", "status": "provato"},
                                                                        {"id": "r1", "status": "da provare"},
                                                                        {"id": "r2", "status": "da provare"}]},
                       {"article": "902 c.c.", "grade": 3, "elements": [{"id": "r0", "status": "da provare"}]}],
            "places": {}, "settled_charge": "901 c.c.", "institution_claim": {"articles": ["901 c.c.", "902 c.c."]},
            "contract_type": {},
            "sentences": [{"id": "S1", "text": "Le parti hanno firmato il contratto."},
                          {"id": "S2", "text": "Il debitore non ha pagato tre rate."},
                          {"id": "S3", "text": "Il debitore dice di aver pagato.", "alleged_by": "il debitore"}],
            "questions": [], "side": "attore", "claimant": True, "charge": ""}


def _analysis(inp):
    return L.build_analysis(inp, {"articolo": "901 c.c."}, {"articolo": "902 c.c."})


def _cands(inp):                    # 79.19.39.3: the call reads the step's candidates (C1 901, C2 902 here)
    return L.line_candidates(inp)[0]


LINE_1 = {"id": "C1", "elementi": [{"nome": "E1", "stato": "provato", "fatti": ["S1"]},
                                      {"nome": "E2", "stato": "contestato", "fatti": ["S2", "S3"]},
                                      {"nome": "E3", "stato": "manca", "fatti": []}]}
LINE_2 = {"id": "C2", "elementi": [{"nome": "E1", "stato": "manca", "fatti": []}]}


def _replies(*texts):
    seen = []

    def call(messages, kwargs):
        seen.append((messages, kwargs))
        return texts[min(len(seen), len(texts)) - 1]
    return call, seen


def _verified(inp, analysis):
    return {"analysis": analysis, "sentences": {s["id"]: s["text"] for s in inp["sentences"]}}


def test_the_format_line_shows_two_lines_as_placeholders():
    """79.19.39.3: per candidate (and one object with a single one, the format each call gets since 79.19.39.3 runs one
    call per candidate: tests/test_v79_19_39_3.py)."""
    line = next(x for x in LE.prompt_system().splitlines() if "<id del primo candidato>" in x)
    shape = json.loads(line[line.index("[{"):])
    assert [x["id"] for x in shape] == ["<id del primo candidato>", "<id del secondo candidato>"]
    assert all(set(x) == {"id", "elementi"} and set(x["elementi"][0]) == {"nome", "stato", "fatti"} for x in shape)


def test_a_reply_answering_the_first_line_alone_is_read_and_the_second_keeps_its_records():
    """79.19.39.3: one call per candidate -- C2's call gets the reply on C1 alone: C1 an id not its own, dropped,
    nothing read; malformed twice, C2's records stand."""
    inp = _inp()
    call, seen = _replies(json.dumps([LINE_1]))
    got = LE.run(inp, _cands(inp), call=call)
    assert got["status"] == "ok" and len(seen) == 3
    assert [(c["id"], c["status"]) for c in got["calls"]] == [("C1", "ok"), ("C2", "malformed"), ("C2", "malformed")]
    assert list(got["elements"]) == ["901 c.c."] and got["missing"] == ["902 c.c."]
    assert got["missing_elements"] == {} and got["changed"] == 1
    analysis = _analysis(inp)
    analysis[LE.ANALYSIS_KEY] = got["elements"]
    verified = _verified(inp, analysis)
    assert O.called_elements(verified, "902 c.c.") is None                     # the records' verdicts stand
    assert O.element_lines(verified, "902 c.c.") == ["- il danno: da provare"]
    assert O.element_lines(verified, "901 c.c.")[1].startswith("- l'inadempimento: contestato")


def test_an_element_left_out_keeps_its_record_s_verdict():
    inp = _inp()
    call, _ = _replies(json.dumps([{**LINE_1, "elementi": LINE_1["elementi"][:2]}, LINE_2]))
    got = LE.run(inp, _cands(inp), call=call)
    assert got["status"] == "ok" and got["missing"] == [] and got["missing_elements"] == {"901 c.c.": ["E3"]}
    els = got["elements"]["901 c.c."]
    assert [(e["esito"], e["origine"]) for e in els] == [("provato", LE.ORIGIN), ("contestato", LE.ORIGIN),
                                                         ("da_provare", L.RECORD_ORIGIN)]
    assert els[2]["record_esito"] == "da_provare" and got["elements"]["902 c.c."][0]["esito"] == "manca"
    analysis = _analysis(inp)
    analysis[LE.ANALYSIS_KEY] = got["elements"]
    assert O.element_lines(_verified(inp, analysis), "901 c.c.")[2] == "- la gravità: da provare"


def test_a_reply_answering_no_line_is_malformed_then_the_records_stand():
    inp = _inp()
    lines = LE.candidate_lines(inp, _cands(inp))
    with pytest.raises(ValueError, match="nessun candidato letto"):
        LE.parse_reply("[]", lines, ["S1", "S2", "S3"])
    call, seen = _replies("[]")
    got = LE.run(inp, _cands(inp), call=call)
    assert got["status"] == "malformed" and len(seen) == 4 and got["elements"] == {}      # two candidates, twice each


# --- (2) the penal order, the contract type ---------------------------------------------------------------------------

def test_an_unknown_rito_gives_way_to_a_penal_charge_or_a_penal_matter():
    assert A.penal_frame(UNKNOWN, "646 c.p.") is False                 # as released: «sconosciuto» read as verified
    assert A.penal_view(UNKNOWN, ["646 c.p."]) is True
    assert A.penal_view(UNKNOWN, ["1803 c.c.", "640 c.p."]) is True    # a reading's offence
    assert A.penal_view(UNKNOWN, [], penal_hint=True) is True          # a «penale» matter: a penal hypothesis
    assert A.penal_view(UNKNOWN, ["1803 c.c."]) is False
    assert A.penal_view({}, ["646 c.p."]) is True
    assert A.penal_view({"rito": {"valore": "civile"}}, ["646 c.p."], penal_hint=True) is False   # a verified rito
    assert A.penal_view({"rito": {"valore": "penale"}}, ["1803 c.c."]) is True


def _penal_inp(**extra):
    inp = {"frame": dict(UNKNOWN), "norms": [_norm("646 c.p."), _norm("624 c.p."), _norm("1809 c.c.")],
           "graded": [{"article": "646 c.p.", "grade": 2}, {"article": "624 c.p.", "grade": 3},
                      {"article": "1809 c.c.", "grade": 3}],
           "places": {}, "settled_charge": "646 c.p.", "institution_claim": {}, "contract_type": {},
           "frame_matters": [{"matter": "penale", "charge": "646 c.p."}],
           "sentences": [{"id": "S1", "text": "Ho dato il mio furgone a un conoscente per una settimana."},
                         {"id": "S2", "text": "Sono passati due mesi e non me lo ha più ridato."}],
           "questions": ["Posso denunciarlo?"], "side": "parte_offesa", "claimant": True, "charge": ""}
    inp.update(extra)
    return inp


def test_the_settled_charge_leads_the_penal_order_with_the_rito_unknown():
    inp = _penal_inp()
    assert L.candidate_order(inp) == {"frame": "penale", "order": list(L.PENAL_ORDER)}
    cands, _ = L.line_candidates(inp)
    assert (cands[0]["article"], cands[0]["road"]) == ("646 c.p.", L.config()["roads"]["settled_charge"])
    hint = _penal_inp(settled_charge="")                                # no settled charge: the penale matter
    assert L.candidate_order(hint)["frame"] == "penale"
    civil = _penal_inp(settled_charge="1809 c.c.", frame_matters=[{"matter": "civile"}])
    assert L.candidate_order(civil)["frame"] == "civile"
    verified_civil = _penal_inp(frame={"rito": {"valore": "civile", "intake": "civile"}})
    assert L.candidate_order(verified_civil)["frame"] == "civile"


@pytest.mark.parametrize("rule,fixed", [("rubrica_match", False), ("read_hypothesis", False), ("case_frame", False),
                                        ("user_article", True)])
def test_only_a_charge_from_the_user_s_text_is_fixed_as_the_lead(rule, fixed):
    """«rubrica_match»: a rubrica matching a name the first read gave its hypothesis -- supposed, never fixed; the
    charge stays the «addebito definito» candidate and the step chooses."""
    inp = _penal_inp(settled_charge="624 c.p.", settled_charge_rule=rule)
    cands, others = L.line_candidates(inp)
    assert L.fixed_charge(inp, cands) == {"id": "C1", "article": "624 c.p.", "fixed": fixed,
                                          "why": "" if fixed else "hypothesis"}
    fixed_line = L.config()["labels"]["charge_fixed"].format(id="C1", article="624 c.p.")
    assert L.human_text(inp, cands, others).endswith(fixed_line) is fixed
    other = next(x["id"] for x in cands + others if x["article"] == "646 c.p.")
    reply = [{"id": "C1", "ruolo": "subordinata", "perché": "Il furgone gli era stato affidato."},
             {"id": other, "ruolo": "linea", "perché": "Lo ha tenuto per sé dopo il termine."}]
    res = L.analyse(inp, call=_replies(json.dumps(reply))[0], elements_call=_replies("[]")[0])
    lead = res["analysis"]["linea_principale"]["articolo"]
    assert lead == ("624 c.p." if fixed else "646 c.p.")


def _framed(frame, matters):
    return {"frame": {case_frame.SETTLED: True, "counters": {}, "frame": frame}, "frame_matters": matters,
            "records": {}}


def test_a_penal_matter_makes_the_contract_type_the_civil_matter_s(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")
    frame = {**UNKNOWN, "istituto": {"testo": "prestito di un furgone"}}
    civil = {"matter": "civile", "pretesa": "rivuole il furgone prestato", "entry": "restituzione",
             "articles": ["1809 c.c."], "contract": "comodato"}
    got = O.contract_type(_framed(frame, [{"matter": "penale", "charge": "646 c.p."}, civil]))
    assert (got["type"], got["article"], got["field"]) == ("comodato", "1803 c.c.", "frame_matters")
    assert O.contract_type(_framed(frame, [{"matter": "penale"}, {**civil, "contract": None}])) is None
    plain = O.contract_type(_framed(frame, [civil]))                    # no penal matter: the frame's own words
    assert (plain["type"], plain["field"]) == ("comodato", "istituto")


@pytest.mark.parametrize("words,kind", [
    ("prestito di automobile", "comodato"), ("il prestito dell'auto", "comodato"),
    ("prestito di un trattore", "comodato"), ("prestito del motorino", "comodato"),
    ("un prestito", "mutuo"), ("prestito di 5.000 euro", "mutuo"), ("prestito di denaro", "mutuo"),
    ("prestito di una somma", "mutuo"), ("prestito della somma di mille euro", "mutuo"),
    ("contratto di prestito", "mutuo"), ("prestito dei soldi", "mutuo"),
])
def test_a_lent_thing_is_a_comodato_and_lent_money_a_mutuo(words, kind):
    assert (O.type_named(words) or {}).get("id") == kind


# --- (2) the scope on a cut step reply --------------------------------------------------------------------------------

CASE = "Mario Rossi ha venduto un trattore a Caio, che non ha pagato il prezzo. Mario chiede la risoluzione."
CLEAN = ("**Parere legale per Mario Rossi**\n\n**1. Linea principale**\n\nMario può chiedere la risoluzione "
         "(art. 1453 c.c.).")


def _scope_state(**trace):
    return {"records": {"1453 c.c.": {"grade": 3, "rubrica": "Risolubilità del contratto"}},
            "client": {"name": "Mario Rossi"}, "posture": {"role": "attore", "rito": "civile"},
            "frame": {"parti": [{"nome": "Mario Rossi", "lato": "cliente"}]},
            "applicability": {"verdicts": {"1453 c.c.": {"fit": "si", "state": "verified"}}},
            "analysis_step": {"line_step": {"truncated": True, **trace}}}


def _scope_verified():
    return {"status": "ok", "analysis": {"linea_principale": {"articolo": "1453 c.c.", "stato": "verificata"},
                                         "institution_claim": {"istituto": "vendita", "articles": ["1453 c.c."]}},
            "rubriche": {"1453 c.c.": "Risolubilità del contratto"}}


def _out():
    return {"text": CLEAN, "error": "", "cut": False, "line_rulings_given": {"1453 c.c.": ["Cass. civ., n. 1/2025"]},
            "texts": [{"label": "1453 c.c.", "rubrica": "Risolubilità del contratto"}]}


@pytest.mark.parametrize("trace,lost", [({}, False), ({"charge_forced": True}, True), ({"fallback": True}, True)])
def test_a_cut_step_reply_is_logged_only(trace, lost):
    # 79.19.39.3 addendum (row 197): logged whether or not the lead was lost (79.19.39.2 limited the opinion then)
    found, _ = S.reasons(_scope_state(**trace), _scope_verified(), _out(), CASE)
    cut = [r for r in found if r["code"] == "step_cut"]
    assert len(cut) == 1 and cut[0]["where"] == S.LOG and cut[0]["lead_lost"] is lost


# --- (3) the map road ---------------------------------------------------------------------------------------------------

def _rows():
    rows = {"fondi": {"name": "fondi vicini", "terms": [r"\bfondo\s+servente"], "family": "civile",
                      "articles": {"801 c.c.": 30, "802 c.c.": 20, "803 c.c.": 4}},
            "destinazione": {"name": "destinazione", "terms": [r"\bunico\s+padrone"], "family": "civile",
                             "articles": {"803 c.c.": 4, "804 c.c.": 9}, "institution_of": "fondi"}}
    for m in rows.values():
        m["_res"] = [re.compile(t, re.IGNORECASE) for t in m["terms"]]
    return {"matters": rows}


def test_a_matter_s_institutions_come_before_its_own_articles(monkeypatch):
    monkeypatch.setattr(M, "_DATA", _rows())
    want = [("804 c.c.", "fondi vicini"), ("803 c.c.", "fondi vicini"), ("801 c.c.", "fondi vicini"),
            ("802 c.c.", "fondi vicini")]
    assert L._matter_articles("Il fondo servente non dà passaggio.", [{"matter": "civile"}]) == want
    assert L._matter_articles("Il fondo servente aveva un unico padrone.", [{"matter": "civile"}]) == want
    assert L._matter_articles("Il fondo aveva un unico padrone.", [{"matter": "civile"}]) == [
        ("804 c.c.", "destinazione"), ("803 c.c.", "destinazione")]


def _map_inp(questions):
    labels = ("801 c.c.", "802 c.c.", "803 c.c.", "804 c.c.")
    return {"frame": {"rito": {"valore": "civile"}}, "norms": [_norm(x) for x in labels],
            "graded": [{"article": x, "grade": 2} for x in labels], "places": {}, "settled_charge": "",
            "institution_claim": {}, "contract_type": {}, "frame_matters": [{"matter": "civile"}],
            "sentences": [{"id": "S1", "text": "Il vicino ha chiuso il cancello sul sentiero."}],
            "questions": questions, "side": "attore", "claimant": True, "charge": ""}


def test_the_map_reads_the_quesiti_and_its_articles_take_places_whatever_their_grade(monkeypatch):
    monkeypatch.setattr(M, "_DATA", _rows())
    cands, others = L.line_candidates(_map_inp(["Il mio fondo servente deve tollerarlo?"]))
    road = L.config()["roads"]["matter_floor"].format(name="fondi vicini")
    assert [(c["article"], c["road"], c["grade"]) for c in cands] == [("804 c.c.", road, 2), ("803 c.c.", road, 2)]
    assert [o["article"] for o in others] == ["801 c.c.", "802 c.c."]
    cands, _ = L.line_candidates(_map_inp(["Posso passare?"]))                  # no matter named: no map place
    assert cands == []


def test_the_servitu_row_gives_its_institution_first():
    """The map's data (not a case): servitù's places go to destinazione del padre di famiglia's articles."""
    got = L._matter_articles("Posso chiedere una servitù di passaggio?", [{"matter": "civile"}])
    assert {a for a, _ in got[:2]} == {"1061 c.c.", "1062 c.c."}
