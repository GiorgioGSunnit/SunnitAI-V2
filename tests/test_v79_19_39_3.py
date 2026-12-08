"""79.19.39.3 (Flav, 8 Dec 2026) -- on 79.19.39.2: the elements call moves before the line step and runs on its
candidates (C, at most six, then D when present): per candidate elementi [{nome, stato, fatti}], one call (max_tokens
600), the strict reader, a partial reply accepted, at most 20 s inside the step's reserve. The step's message shows each
candidate's elements table (facts quoted) as its main evidence, the fit's verdict one line; after the step the chosen
lines' readings go to the writer (no second call). LINE_ELEMENTS the switch.

Every text below is this file's own: the articles, the elements and the case sentences invented. No model, no graph.
"""

import json
import os
import sys
import time
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from src.rag import analysis_step as A  # noqa: E402
from src.rag import line_elements as LE  # noqa: E402
from src.rag import line_step as L  # noqa: E402

SENTENCES = [{"id": "S1", "text": "Il 2 marzo ho consegnato la mia barca a vela a Bruno perché la custodisse."},
             {"id": "S2", "text": "Doveva riconsegnarla il 30 aprile e non l'ha fatto."},
             {"id": "S3", "text": "Bruno dice di averla già restituita.", "alleged_by": "Bruno"}]


def _norm(article, elements, fit=None):
    n = {"article": article, "rubrica": f"Rubrica {article}", "text": f"Testo dell'art. {article}, " + "parola " * 40,
         "elements": [{"id": f"r{i}", "testo": t, "eid": f"A{A._id_token(article)}:E{i + 1}"}
                      for i, t in enumerate(elements)], "periods": [], "fit": "", "remedy": False}
    if fit:
        n["fit_check"] = fit
        n["fit_no_verified"] = fit.get("fit") == "no" and fit.get("state") == "verified"
    return n


def _inp():
    return {"frame": {"rito": {"valore": "civile"}},
            "norms": [_norm("901 c.c.", ("la consegna della cosa", "il termine di riconsegna", "la mancata riconsegna"),
                            {"fit": "si", "state": "verified", "cita_fatti": ["S1", "S2"]}),
                      _norm("902 c.c.", ("il danno",), {"fit": "no", "state": "verified", "cita_fatti": ["S2"],
                                                         "perche": "Nessun danno è indicato."}),
                      _norm("903 c.c.", ("la colpa del custode",), {"fit": "si", "state": "verified",
                                                                     "cita_fatti": ["S2"]})],
            "graded": [{"article": "901 c.c.", "grade": 3, "elements": [{"id": "r0", "status": "provato"},
                                                                        {"id": "r1", "status": "da provare"},
                                                                        {"id": "r2", "status": "da provare"}]},
                       {"article": "902 c.c.", "grade": 3, "elements": [{"id": "r0", "status": "da provare"}]},
                       {"article": "903 c.c.", "grade": 3, "elements": [{"id": "r0", "status": "da provare"}]}],
            "places": {}, "settled_charge": "", "institution_claim": {"articles": ["901 c.c.", "902 c.c.", "903 c.c."]},
            "contract_type": {}, "frame_matters": [{"matter": "civile"}], "sentences": [dict(s) for s in SENTENCES],
            "questions": ["Come riavere la barca?"], "side": "attore", "claimant": True, "charge": ""}


HEAD = "Elementi sui fatti (prova principale):"
READ = [{"id": "C1", "elementi": [{"nome": "E1", "stato": "provato", "fatti": ["S1"]},
                                  {"nome": "E2", "stato": "provato", "fatti": ["S2"]},
                                  {"nome": "E3", "stato": "contestato", "fatti": ["S2", "S3"]}]},
        {"id": "C2", "elementi": [{"nome": "E1", "stato": "manca", "fatti": []}]}]
ROLES = [{"id": "C1", "ruolo": "linea", "perché": "La barca non è stata riconsegnata."},
         {"id": "C2", "ruolo": "esclusa", "perché": "Nessun danno indicato."},
         {"id": "C3", "ruolo": "subordinata", "perché": "Il custode risponde della colpa."}]


class _Calls:
    """The step's and the elements call's stand-ins, recording the order they ran in."""

    def __init__(self, roles=ROLES, read=READ):
        self.order, self.step, self.elements = [], [], []
        self.roles, self.read = roles, read

    def step_call(self, messages, kwargs):
        self.order.append("step")
        self.step.append((messages, kwargs))
        return json.dumps(self.roles)

    def elements_call(self, messages, kwargs):
        self.order.append("elements")
        self.elements.append((messages, kwargs))
        return self.read if isinstance(self.read, str) else json.dumps(self.read)


def _run(calls, inp=None, **kw):
    return L.analyse(inp or _inp(), call=calls.step_call, elements_call=calls.elements_call, **kw)


def test_the_call_runs_once_before_the_step_on_its_candidates():
    calls = _Calls()
    res = _run(calls)
    assert calls.order == ["elements", "step"] and calls.elements[0][1]["max_tokens"] == 600
    human = calls.elements[0][0][1].content
    assert "[C1] art. 901 c.c." in human and "[C2] art. 902 c.c." in human and "[C3] art. 903 c.c." in human
    trace = res["line_step"]["elements"]
    assert trace["status"] == "ok" and trace["candidates"] == ["901 c.c.", "902 c.c.", "903 c.c."]
    assert trace["missing"] == ["903 c.c."] and len(trace["calls"]) == 1


def test_the_step_s_message_shows_the_table_and_the_fit_as_one_line():
    calls = _Calls()
    _run(calls)
    text = calls.step[0][0][1].content
    c1 = text[text.index("[C1]"):text.index("[C2]")]
    assert (f"{HEAD}\n- la consegna della cosa: provato — S1 «Il 2 marzo ho consegnato la mia barca a vela "
            "a Bruno perché la custodisse.»") in c1
    assert ("- la mancata riconsegna: contestato — S2 «Doveva riconsegnarla il 30 aprile e non l'ha fatto.»; S3 «Bruno "
            "dice di averla già restituita.»") in c1
    assert "Giudizio di applicabilità: sì\n" in c1 and "fatti citati" not in c1       # one line, no fact
    assert c1.index("Elementi sui fatti") < c1.index("Giudizio di applicabilità") < c1.index("Testo:")
    c2 = text[text.index("[C2]"):text.index("[C3]")]
    assert "- il danno: manca nei fatti" in c2 and "Giudizio di applicabilità: no; motivo: Nessun danno è indicato\n" in c2
    c3 = text[text.index("[C3]"):]                       # left out by the reply: the fit note as before
    assert "Elementi sui fatti" not in c3 and "fatti citati: S2 «Doveva riconsegnarla" in c3
    assert calls.step[0][0][0].content == L.prompt_system()        # the system text as on 79.19.39.2


def test_the_chosen_lines_readings_go_to_the_writer_with_no_second_call():
    calls = _Calls()
    res = _run(calls)
    an = res["analysis"]
    assert an["linea_principale"]["articolo"] == "901 c.c." and [x["articolo"] for x in an[A.SUBORDINATES]] == [
        "903 c.c."]
    assert list(an[LE.ANALYSIS_KEY]) == ["901 c.c."]        # 902 excluded; 903 chosen, not read: its records stand
    assert [e["esito"] for e in an[LE.ANALYSIS_KEY]["901 c.c."]] == ["provato", "provato", "contestato"]
    assert res["line_step"]["elements"]["lines"] == ["901 c.c."] and calls.order.count("elements") == 1
    assert [e["esito"] for e in an["elementi"]["901 c.c."]] == ["provato", "da_provare", "da_provare"]  # the records'


def test_an_r_line_has_no_reading_and_keeps_the_records():
    inp = _inp()
    inp["norms"].append(_norm("904 c.c.", ("la cosa custodita",)))
    inp["graded"].append({"article": "904 c.c.", "grade": 2, "elements": [{"id": "r0", "status": "da provare"}]})
    roles = [{"id": "C1", "ruolo": "linea", "perché": "La barca non è stata riconsegnata."},
             {"id": "R1", "ruolo": "subordinata", "perché": "La custodia resta."}]
    calls = _Calls(roles=roles)
    res = _run(calls, inp)
    an = res["analysis"]
    assert [x["articolo"] for x in an[A.SUBORDINATES]] == ["904 c.c."] and list(an[LE.ANALYSIS_KEY]) == ["901 c.c."]
    assert "904 c.c." not in res["line_step"]["elements"]["candidates"]


def test_the_d_candidates_are_read_too(monkeypatch):
    inp = _inp()
    inp["norms"].append(_norm("50 c.p.", ("il consenso dell'avente diritto",)))
    inp["graded"].append({"article": "50 c.p.", "grade": 2, "elements": [{"id": "r0", "status": "da provare"}]})
    defence = L._candidate(inp["norms"][-1], "D1", "difesa", 2, inp)
    monkeypatch.setattr(L, "defence_candidates", lambda i, c=(), u=None: [defence])
    read = READ + [{"id": "D1", "elementi": [{"nome": "E1", "stato": "manca", "fatti": []}]}]
    calls = _Calls(read=read)
    res = _run(calls, inp)
    assert "[D1] art. 50 c.p." in calls.elements[0][0][1].content
    assert res["line_step"]["elements"]["candidates"][-1] == "50 c.p."
    text = calls.step[0][0][1].content
    assert f"{HEAD}\n- il consenso dell'avente diritto: manca nei fatti" in text[text.index("[D1]"):]


def test_a_failed_call_or_the_switch_off_leaves_the_message_as_before(monkeypatch):
    calls = _Calls(read="non so")
    res = _run(calls)
    assert calls.order == ["elements", "elements", "step"] and res["line_step"]["elements"]["status"] == "malformed"
    text = calls.step[0][0][1].content
    assert "Elementi sui fatti" not in text and "fatti citati: S1" in text and LE.ANALYSIS_KEY not in res["analysis"]
    monkeypatch.setenv("LINE_ELEMENTS", "false")
    off = _Calls()
    res = _run(off)
    assert off.order == ["step"] and res["line_step"]["elements"] == {} and LE.ANALYSIS_KEY not in res["analysis"]
    assert off.step[0][0][1].content == text                  # the same message as a failed call's


def test_its_seconds_are_inside_the_reserve():
    calls = _Calls()
    res = _run(calls)
    assert res["line_step"]["elements"]["budget_s"] == 20.0
    late = _run(_Calls(), started=time.time() - L.reserve_s() + 3)
    assert late["line_step"]["elements"]["budget_s"] <= 3.0


def test_one_candidate_gets_a_one_object_format_line():
    one = LE.prompt_system(1)
    assert "<id del candidato>" in one and "<id del secondo candidato>" not in one
    line = next(x for x in one.splitlines() if "<id del candidato>" in x)
    assert [x["id"] for x in json.loads(line[line.index("[{"):])] == ["<id del candidato>"]
    inp = _inp()
    lines = LE.candidate_lines(inp, [{"id": "C1", "article": "901 c.c."}])
    assert LE.build_messages(inp, lines)[0].content == one
    assert LE.FORMAT_SLOT not in LE.prompt_system() and LE.FORMAT_SLOT not in one


def test_the_table_keeps_to_its_room():
    els = [{"elemento": "la consegna della cosa", "esito": "provato", "cita_fatti": ["S1", "S2"]},
           {"elemento": "la mancata riconsegna", "esito": "manca", "cita_fatti": []},
           {"elemento": "il termine", "esito": "da_provare", "origine": L.RECORD_ORIGIN, "cita_fatti": []}]
    inp = _inp()
    whole = L.elements_table(els, inp, 900)
    assert whole.endswith("- il termine: da provare (non letto sui fatti)") and "S1 «Il 2 marzo" in whole
    cut = L.elements_table(els, inp, 200)
    assert len(cut) <= 200 and ("S1 «Il 2 marzo ho consegnato la mia barca a vela a Bruno perché la custodisse.»"
                                not in cut)
    ids = L.elements_table(els, inp, 130)
    assert len(ids) <= 130 and "— S1; S2" in ids
    least = L.elements_table(els, inp, 60)
    assert len(least) <= 60 and least.endswith("…")


@pytest.mark.parametrize("reply", [json.dumps([{"id": "L2", "elementi": []}]), json.dumps([READ[0], READ[0]])])
def test_the_reader_stays_strict(reply):
    inp = _inp()
    lines = LE.candidate_lines(inp, L.line_candidates(inp)[0])
    with pytest.raises(ValueError, match="sconosciuto o ripetuto"):
        LE.parse_reply(reply, lines, ["S1", "S2", "S3"])
