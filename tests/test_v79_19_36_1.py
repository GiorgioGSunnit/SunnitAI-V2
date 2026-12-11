"""79.19.36.1 (Flav, 3 Dec, after the 79.19.36 review) -- on 16a4c4d with Antonelo's F1-F5 (test_v79_19_36_review.py):

  1  the step's input: per candidate the fit's verdict (sì / no / dipende, «non verificato») and the S-ids its
     judgment cited with their sentences, inside the candidate's 1,200-character text budget (row 161);
  2  the «regola del caso» road and the matter map's candidate places only for a matter among the frame's matters
     (row 166);
  3  the institution_claim event under the line step, as the old step logs it; the step's tokens_out the server's
     (a streamed reply asks for its usage);
  4  the listed records (R) capped at 8 by the reranker's place (row 164);
  5  the client's side in the step's prompt; for an accused the general-part articles of the case's general-part
     section are «difesa» candidates (D), the step may name one «linea difensiva», which reaches the writer first with
     the status «linea difensiva» (row 153, row 156).

Synthetic fixtures only (invented parties and facts); no model, no graph.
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

from src.rag import analysis_step as A  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import matter_floor  # noqa: E402
from src.rag import opinion_writer as OW  # noqa: E402
import test_v79_19_36 as T36  # noqa: E402


@pytest.fixture(autouse=True)
def _line_list_of_79_19_40_20(monkeypatch):
    """79.19.40.21: these tests read the line step's list before LINE_LIST_ORDER (the roads' order, an R record may
    lead, the rito's articles and a «no» listed as before)."""
    monkeypatch.setenv("LINE_LIST_ORDER", "false")



@pytest.fixture(autouse=True)
def _defences_on(monkeypatch):
    """4 Dec review (row 177): the «difesa» candidates ship off (max_defences 0); these tests are of the mechanism."""
    monkeypatch.setitem(L.config(), "max_defences", 3)

_REAL_CALL = A._default_call            # conftest refuses the model call in every test; one test fakes the model below


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(A, "_log", lambda event, data: got.append((event, data)))
    return got


# --- 1. the fit's verdict and its facts in the step's input --------------------------------------------------------------

SENTENCES = [{"id": "S1", "text": "Il committente non ha pagato l'ultima rata del corrispettivo."},
             {"id": "S2", "text": "L'appaltatore ha consegnato l'opera con due mesi di ritardo."},
             {"id": "S3", "text": "Le parti hanno firmato il verbale di consegna senza riserve."}]


def test_fit_checks_read_each_norm_s_verdict_its_state_and_its_cited_facts():
    state = {"applicability": {"judgments": [
        {"article": "1667 c.c.", "fit": "si", "verified": True, "state": "verified", "cita_fatti": ["S2", "S3"]},
        {"article": "1668 c.c.", "fit": "no", "verified": False, "state": "verified_weak", "cita_fatti": []},
        {"article": "1669 c.c.", "fit": "dipende", "verified": False, "state": "unverified", "cita_fatti": ["S9"]},
        {"article": "1669 c.c.", "fit": "si", "verified": True, "state": "verified", "cita_fatti": ["S1"]},
        {"article": "1670 c.c.", "fit": "fuori", "verified": True}]}}
    got = {f"{k[0]} {k[1]}" if isinstance(k, tuple) else k: v for k, v in A.fit_checks(state).items()}
    checks = list(got.values())
    # v79.19.36.2: each with its judgment's sentence («perche»; none here -- test_v79_19_36_2.py)
    assert {"fit": "si", "state": "verified", "cita_fatti": ["S2", "S3"], "perche": ""} in checks
    assert {"fit": "no", "state": "verified_weak", "cita_fatti": [], "perche": ""} in checks
    assert {"fit": "si", "state": "verified", "cita_fatti": ["S1"], "perche": ""} in checks    # a verified one wins
    assert {"fit": "", "state": "verified", "cita_fatti": [], "perche": ""} in checks           # a fit out of schema
    assert len(checks) == 4 and A.fit_checks({}) == {}


def test_make_input_carries_the_fit_check():
    check = {"fit": "si", "state": "verified", "cita_fatti": ["S1"]}
    inp = A.make_input({}, [{"article": "1667 c.c.", "text": "Testo.", "fit_check": check}, {"article": "1668 c.c."}],
                       SENTENCES)
    assert inp["norms"][0]["fit_check"] == check and "fit_check" not in inp["norms"][1]


def _fit_inp(**over):
    norms = [T36._norm("1667 c.c."), T36._norm("1668 c.c."), T36._norm("1669 c.c.")]
    norms[0]["fit_check"] = {"fit": "si", "state": "verified", "cita_fatti": ["S2", "S9", "S3"]}
    norms[1]["fit_check"] = {"fit": "no", "state": "verified_weak", "cita_fatti": ["S1"]}
    inp = T36._inp(norms=norms, graded=[{"article": n["article"], "grade": 3} for n in norms], places={},
                   settled_charge="1667 c.c.", institution_claim={}, contract_type={}, sentences=SENTENCES)
    inp.update(over)
    return inp


def test_each_candidate_carries_the_fit_s_verdict_and_the_sentences_it_cited():
    cands, others = L.line_candidates(_fit_inp())
    by = {c["article"]: c for c in cands}
    first = by["1667 c.c."]
    assert first["fit"] == "si" and first["fit_ids"] == ["S2", "S3"]          # S9 is no sentence of the case
    assert first["fit_note"] == ("Giudizio di applicabilità: sì; fatti citati: S2 «L'appaltatore ha consegnato l'opera "
                                 "con due mesi di ritardo.»; S3 «Le parti hanno firmato il verbale di consegna senza "
                                 "riserve.»")
    # a verdict not verified is «non verificato», with no fact; no judgment at all the same -- v79.19.36.2 (addendum):
    # a «no» not verified reads «no (non verificato)» (its reason after it, none here: test_v79_19_36_2.py)
    assert by["1668 c.c."]["fit_note"] == "Giudizio di applicabilità: no (non verificato)" and \
        by["1668 c.c."]["fit"] == ""
    assert by["1669 c.c."]["fit_note"] == "Giudizio di applicabilità: non verificato"
    human = L.human_text(_fit_inp(), cands, others)
    assert "[C1] art. 1667 c.c." in human and first["fit_note"] in human
    assert human.index(first["fit_note"]) < human.index("Testo: Testo dell'art. 1667 c.c.")
    assert "«Giudizio di applicabilità»" in L.prompt_system()


def test_a_norm_with_no_check_says_its_verified_fit_without_facts():
    norms = [T36._norm("1667 c.c.", fit="dipende")]
    cands, _ = L.line_candidates(_fit_inp(norms=norms, graded=[{"article": "1667 c.c.", "grade": 3}]))
    assert cands[0]["fit_note"] == "Giudizio di applicabilità: dipende" and cands[0]["fit_ids"] == []


def test_the_note_and_the_text_stay_inside_max_text_chars():
    long_facts = [{"id": f"S{i}", "text": f"Fatto numero {i}: " + "parola " * 60} for i in range(1, 6)]
    norms = [T36._norm("1667 c.c.", text="testo " * 400)]
    norms[0]["fit_check"] = {"fit": "si", "state": "verified", "cita_fatti": ["S1", "S2", "S3", "S4", "S5"]}
    cands, _ = L.line_candidates(_fit_inp(norms=norms, graded=[{"article": "1667 c.c.", "grade": 3}],
                                          sentences=long_facts))
    c = cands[0]
    cfg = L.config()
    assert cfg["max_text_chars"] == 1800 and cfg["max_fit_chars"] == 600            # 79.19.37.1: 1800 (was 1200)
    assert len(c["fit_note"]) <= 600 and len(c["text"]) + len(c["fit_note"]) == 1800
    assert c["fit_ids"] == ["S1", "S2"] and c["fit_note"].endswith("…»")          # the second cut short, then none
    assert c["fit_note"].count("«") == 2


# --- 2. the map and the case's rule only for the frame's matters ----------------------------------------------------------

def test_a_map_matter_s_family_is_the_floor_data_s():
    assert matter_floor.matter_family("delitti_liberta") == "penale"
    assert matter_floor.matter_family("inadempimento_risoluzione") == "civile"
    assert matter_floor.matter_family("licenziamento_individuale") == "civile"          # lavoro: civil family
    assert matter_floor.matter_family("appalti_pubblici") == "amministrativo"
    assert matter_floor.matter_family("destinazione_padre_famiglia") == "civile"        # an institution: its matter's
    assert matter_floor.matter_family("risarcimento contrattuale") == ""                # a claim's entry: none
    penal, both = [{"matter": "penale", "charge": "640 c.p."}], [{"matter": "penale"}, {"matter": "civile"}]
    assert not matter_floor.in_frame("inadempimento_risoluzione", penal)
    assert matter_floor.in_frame("inadempimento_risoluzione", both) and matter_floor.in_frame("delitti_liberta", penal)
    assert matter_floor.in_frame("inadempimento_risoluzione", []) and matter_floor.in_frame("x", penal)
    assert matter_floor.frame_families([{"matter": "lavoro"}]) == {"civile"}


def _map_inp(frame_matters):
    inp = T36._inp(norms=[T36._norm("1453 c.c."), T36._norm("1455 c.c."), T36._norm("902 c.c.")],
                   settled_charge="", institution_claim={}, contract_type={},
                   graded=[{"article": "902 c.c.", "grade": 3}], places={})
    if frame_matters is not None:
        inp["frame_matters"] = frame_matters
    return inp


def test_the_map_s_places_only_for_a_matter_among_the_frame_s(events):
    civil = [c["road"].split(":")[0] for c in L.line_candidates(_map_inp([{"matter": "civile"}]))[0]]
    assert civil == ["mappa della materia", "mappa della materia", "grado 3"]          # 1453, 1455 by the map
    cands, _ = L.line_candidates(_map_inp([{"matter": "penale", "charge": "640 c.p."}]))
    assert [c["road"] for c in cands] == ["grado 3"]
    off = [d for e, d in events if e == "line_matter_off_frame"]
    assert off and "inadempimento_risoluzione" in off[-1]["matters"] and off[-1]["families"] == ["penale"]
    # no frame matter known (the input's frame says nothing): every matter, as released
    assert [c["road"].split(":")[0] for c in L.line_candidates(_map_inp(None))[0]] == civil


def test_without_frame_matters_the_step_reads_them_from_its_frame():
    inp = _map_inp(None)
    inp["frame"] = {"rito": {"valore": "penale"}}
    assert L.frame_matters_of(inp, "") == [{"matter": "penale", "charge": ""}]
    assert [c["road"] for c in L.line_candidates(inp)[0]] == ["grado 3"]


def _rule_state(frame_matters):
    return {"records": {"1403 c.c.": {"grade": 2, "rerank": 80}, "640 c.p.": {"grade": 2, "rerank": 70},
                        "1201 c.c.": {"grade": 2, "rerank": 40}, "1504 c.c.": {"grade": 2, "rerank": 60}},
            "frame_matters": frame_matters,
            "analysis": {"rule_required": [["1403", "c.c."], ["640", "c.p."]],
                         "fact_signals": {"fired": [{"id": "civ", "area": "civile", "requires": [["1403", "c.c."]]},
                                                    {"id": "pen", "area": "penale", "requires": [["640", "c.p."]]}]}},
            "map_floor": {"held": ["1201 c.c."], "named_by": {"1201 c.c.": ["inadempimento_risoluzione"]},
                          "raised": [{"article": "1504 c.c.", "grader_grade": 1, "rulings": 6,
                                      "matter": "inadempimento_risoluzione"}]}}


def test_the_case_rule_road_only_for_a_matter_among_the_frame_s(monkeypatch):
    logged = []
    import src.rag.verbose_logger as vl
    monkeypatch.setattr(vl, "vlog", lambda event, data: logged.append((event, data)))
    assert OW.case_rule_keys(_rule_state([{"matter": "penale", "charge": "640 c.p."}])) == {("640", "c.p.")}
    assert logged[-1] == ("case_rule_off_frame", {"families": ["penale"], "rules": ["1403 c.c."],
                                                  "floor": ["1504 c.c.", "1201 c.c."]})
    m = OW.material(_rule_state([{"matter": "penale", "charge": "640 c.p."}]), None)
    assert m["grade2_why"] == {"640 c.p.": "regola del caso"}
    both = OW.case_rule_keys(_rule_state([{"matter": "penale"}, {"matter": "civile"}]))
    assert both == {("1403", "c.c."), ("640", "c.p."), ("1201", "c.c."), ("1504", "c.c.")}
    assert OW.case_rule_keys(_rule_state([])) == both                       # no frame matter known: as released


def test_an_article_two_rules_require_stays_when_one_rule_is_the_frame_s():
    from src.rag import interactive_flow as flow
    analysis = {"fact_signals": {"fired": [{"area": "civile", "requires": [["2043", "c.c."], ["1218", "c.c."]]},
                                           {"area": "penale", "requires": [["2043", "c.c."]]}]}}
    assert flow.rule_required_off_frame(analysis, [{"matter": "penale"}]) == ["1218 c.c."]
    assert flow.rule_required_off_frame(analysis, []) == []


def test_the_floor_logs_every_matter_naming_a_label():
    rows = [{"_article": ("1664", "c.c."), "_grade": 1}, {"_article": ("1667", "c.c."), "_grade": 3}]
    log = matter_floor.apply(rows, "Il contratto di appalto per la ristrutturazione dell'immobile.")
    assert log["raised"] == [{"article": "1664 c.c.", "grader_grade": 1, "rulings": 9, "matter": "appalti_pubblici"}]
    assert log["held"] == ["1667 c.c."]
    assert set(log["named_by"]["1664 c.c."]) == {"appalto_privato", "appalti_pubblici"}
    assert log["named_by"]["1667 c.c."] == ["appalto_privato"]
    assert json.load(open(ROOT / "data" / "matter_floor.json"))["matters"]["appalti_pubblici"]["family"] == \
        "amministrativo"
    assert matter_floor.in_frame("appalto_privato", [{"matter": "civile"}])
    assert not matter_floor.in_frame("appalti_pubblici", [{"matter": "civile"}])


# --- 3. the institution_claim event and the step's tokens ----------------------------------------------------------------

def test_the_line_step_logs_institution_claim_as_the_old_step_did(events):
    # v79.19.36.2: a civil frame, no «addebito definito» slot -- the claim's article is C1, the map's 1455 c.c. C2
    call, _ = T36._replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "La pretesa è fondata."},
                                       {"id": "C2", "ruolo": "subordinata", "perché": "x"}]))
    inp = T36._inp(institution_claim={"istituto": "risoluzione", "entry": "risoluzione per inadempimento",
                                      "articles": ["902 c.c."], "via_rule": False})
    res = L.analyse(inp, call=call)
    logged = [d for e, d in events if e == "institution_claim"]
    assert len(logged) == 1 and logged[0]["outcome"] == "already_leading" and logged[0]["article"] == "902 c.c."
    assert logged[0]["candidate"] == "C1" and logged[0]["line_step"] and logged[0]["entry"] == "risoluzione per inadempimento"
    assert logged[0]["after"] == ["902 c.c.", "1455 c.c."]
    assert res["analysis"]["institution_claim"] == logged[0]
    call, _ = T36._replies(json.dumps([{"id": "C2", "ruolo": "linea", "perché": "x"},
                                       {"id": "C1", "ruolo": "esclusa", "perché": "y"}]))
    assert L.analyse(inp, call=call)["analysis"]["institution_claim"]["outcome"] == "excluded"
    inp = T36._inp(institution_claim={"istituto": "x", "articles": []})
    assert L.analyse(inp, call=call)["analysis"]["institution_claim"]["outcome"] == "not_fitted"
    events.clear()
    assert "institution_claim" not in L.analyse(T36._inp(institution_claim={}), call=call)["analysis"]
    assert not [e for e, _ in events if e == "institution_claim"]


class _Chunk:
    def __init__(self, text, usage=None):
        self.content = text
        self.response_metadata = {"finish_reason": "stop"} if usage else {}
        self.usage_metadata = usage

    def __add__(self, other):
        out = _Chunk(self.content + other.content)
        out.response_metadata = other.response_metadata or self.response_metadata
        out.usage_metadata = other.usage_metadata or self.usage_metadata
        return out


class _Model:
    """A chat model that streams the reply and, asked for its usage, sends the counts in a last empty chunk."""
    def __init__(self, reply):
        self.reply, self.asked = reply, []

    def bind(self, **kwargs):
        return self

    def stream(self, messages, **kwargs):
        self.asked.append(kwargs)
        yield _Chunk(self.reply)
        if (kwargs.get("stream_options") or {}).get("include_usage"):
            yield _Chunk("", usage={"input_tokens": 812, "output_tokens": 47, "total_tokens": 859})


def test_the_step_s_streamed_call_asks_for_its_usage_and_tokens_out_is_recorded(monkeypatch):
    from src.rag import ai_chat
    model = _Model('[{"id": "C1", "ruolo": "linea", "perché": "x"}]')
    monkeypatch.setattr(ai_chat, "chat_model", model)
    monkeypatch.setattr(A, "_default_call", _REAL_CALL)
    res = L.analyse(T36._inp())
    assert model.asked == [A.STREAM_USAGE] and A.STREAM_USAGE == {"stream_options": {"include_usage": True}}
    assert res["status"] == "ok" and res["counters"]["line_step_tokens_out"] == 47
    assert res["line_step"]["tokens_out"] == 47 and res["calls"][0]["tokens_out"] == 47


def test_a_request_that_does_not_stream_never_carries_stream_options():
    seen = []

    class Plain:
        def invoke(self, messages, **kwargs):
            seen.append(kwargs)
            return "ok"
    assert A._invoke(Plain(), [], None, stream_kwargs=A.STREAM_USAGE) == "ok" and seen == [{}]


# --- 4. the listed records: 8, by the reranker's place --------------------------------------------------------------------

def test_the_listed_records_are_the_8_best_by_the_reranker_s_place(events):
    inp = T36._inp()
    extra = [f"{n} c.c." for n in range(920, 930)]
    inp["norms"] += [T36._norm(a) for a in extra]
    inp["graded"] += [{"article": a, "grade": 2} for a in extra]
    inp["places"].update({a: {"rerank": 50 - i} for i, a in enumerate(extra)})     # 929 c.c. the best placed
    _, others = L.line_candidates(inp)
    assert L.config()["max_others"] == 8 and len(others) == 8
    # 905 (rerank 5) and 907 (no place) are grade 3: 905 kept, 907 (no place: last) out; grade 3 listed first
    assert [o["article"] for o in others] == ["905 c.c.", "929 c.c.", "928 c.c.", "927 c.c.", "926 c.c.", "925 c.c.",
                                              "924 c.c.", "923 c.c."]
    assert [o["id"] for o in others] == [f"R{i}" for i in range(1, 9)]
    capped = [d for e, d in events if e == "line_others_capped"][-1]
    assert capped["kept"] == 8 and set(capped["left_out"]) == {"907 c.c.", "920 c.c.", "921 c.c.", "922 c.c."}


# --- 5. the client's side; an accused's «difesa» candidates and «linea difensiva» ----------------------------------------

FACTS = [{"id": "S1", "text": "Durante una lite il vicino ha colpito Luca Ferri con un bastone."},
         {"id": "S2", "text": "Luca Ferri lo ha spinto via e il vicino, cadendo, si è ferito al braccio."},
         {"id": "S3", "text": "La Procura contesta a Luca Ferri le lesioni personali."}]


def _accused_inp(**over):
    frame = {"rito": {"valore": "penale"}, "ruolo": {"valore": "imputato"}, "cliente": {"nome": "Luca Ferri"}}
    norms = [{"article": a, "rubrica": f"Rubrica {a}", "text": f"Testo dell'art. {a}."}
             for a in ("582 c.p.", "612 c.p.", "52 c.p.", "62-bis c.p.", "55 c.p.", "59 c.p.", "54 c.p.")]
    norms[2]["fit_check"] = {"fit": "si", "state": "verified", "cita_fatti": ["S1", "S2"]}
    norms[6]["fit_no_verified"] = True
    inp = A.make_input(frame, norms, FACTS, ["Come posso difendermi?"], "Luca Ferri")
    grades = {"582 c.p.": 3, "612 c.p.": 3, "52 c.p.": 3, "62-bis c.p.": 2, "55 c.p.": 2, "59 c.p.": 1, "54 c.p.": 3}
    inp.update(graded=[{"article": a, "grade": g} for a, g in grades.items()],
               places={"55 c.p.": {"rerank": 3}, "62-bis c.p.": {"rerank": 9}, "612 c.p.": {"rerank": 1}},
               settled_charge="582 c.p.", aliases={}, contract_type={})
    inp.update(over)
    return inp


def test_the_prompt_states_the_client_s_side():
    inp = _accused_inp()
    assert inp["side"] == A.SIDE_DEFENCE and L.accused(inp)
    assert L.side_text(inp) == "Il cliente, Luca Ferri, è l'indagato o l'imputato: il parere ne sostiene la difesa."
    human = L.human_text(inp, *L.line_candidates(inp), L.defence_candidates(inp, L.line_candidates(inp)[0]))
    assert human.startswith("CLIENTE\nIl cliente, Luca Ferri, è l'indagato") and human.index("CLIENTE") < \
        human.index("FATTI DEL CASO")
    claimant = T36._inp()                       # side «attore», no name
    assert L.side_text(claimant) == "Il cliente è la parte che agisce: il parere ne sostiene la domanda."
    assert L.side_text(dict(claimant, side="difesa")) == ("Il cliente è la parte convenuta o resistente: il parere ne "
                                                          "sostiene la difesa.")
    assert L.side_text(dict(claimant, side="neutro")) == "Il caso non dice da quale parte stia il cliente."
    system = L.prompt_system()
    assert "«CLIENTE»" in system and "«linea difensiva»" in system and "Un id D compare solo per questo." in system


def test_an_accused_s_general_part_records_are_the_defence_candidates():
    inp = _accused_inp()
    cands, _ = L.line_candidates(inp)
    assert [c["article"] for c in cands] == ["582 c.p.", "612 c.p."]          # never a general-part article
    defences = L.defence_candidates(inp, cands)
    # grade first, then the reranker's place; 59 (grade 1) and 54 (the fit's verified «no») never; at most 3
    assert [(d["id"], d["article"]) for d in defences] == [("D1", "52 c.p."), ("D2", "55 c.p."), ("D3", "62-bis c.p.")]
    assert all(d["road"] == "parte generale, per la difesa" for d in defences)
    assert defences[0]["fit"] == "si" and defences[0]["fit_ids"] == ["S1", "S2"]
    human = L.human_text(inp, cands, [], defences)
    assert "ARTICOLI PER LA DIFESA" in human and "[D1] art. 52 c.p. — Rubrica 52 c.p. (grado 3; strada: parte " \
        "generale, per la difesa)" in human
    assert human.index("ARTICOLI CANDIDATI") < human.index("ARTICOLI PER LA DIFESA")
    assert L.defence_candidates(dict(inp, side="attore"), cands) == []          # a claimant: none
    assert L.defence_candidates(dict(inp, frame={"rito": {"valore": "civile"}}, settled_charge="2043 c.c."), []) == []


def test_a_d_id_names_the_defence_line_only_once():
    inp = _accused_inp()
    cands, _ = L.line_candidates(inp)
    defences = L.defence_candidates(inp, cands)
    items = L.parse_roles(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "L'accusa contesta le lesioni."},
                                      {"id": "D2", "ruolo": "esclusa", "perché": "x"},
                                      {"id": "D1", "ruolo": "linea difensiva", "perché": "Ha reagito a un'aggressione."},
                                      {"id": "D3", "ruolo": "linea_difensiva", "perché": "y"},
                                      {"id": "C2", "ruolo": "linea difensiva", "perché": "z"}]))
    got = L.check_roles(items, cands, [], defences)
    assert got["defence"] == "D1" and got["defence_ignored"] == ["D2", "D3", "C2"]
    assert [(r["id"], r["ruolo"]) for r in got["roles"]] == [("C1", "linea"), ("D1", "linea difensiva")]
    # a D id given «linea» or «subordinata» names the defence line; it is never the «linea»
    got = L.check_roles(L.parse_roles(json.dumps([{"id": "D2", "ruolo": "subordinata", "perché": "x"},
                                                  {"id": "C1", "ruolo": "linea", "perché": "y"}])), cands, [], defences)
    assert got["defence"] == "D2" and [r["ruolo"] for r in got["roles"]] == ["linea difensiva", "linea"]
    with pytest.raises(ValueError):
        L.check_roles(L.parse_roles(json.dumps([{"id": "D1", "ruolo": "linea", "perché": "x"}])), cands, [], defences)


def _defence_reply():
    return json.dumps([{"id": "C1", "ruolo": "linea", "perché": "L'accusa contesta le lesioni."},
                       {"id": "C2", "ruolo": "subordinata", "perché": "La minaccia resta."},
                       {"id": "D1", "ruolo": "linea difensiva", "perché": "Ha reagito a un'aggressione in atto."}])


def test_the_step_s_defence_line_is_the_relabel_s_linea_difensiva(events):
    inp = _accused_inp()
    call, seen = T36._replies(_defence_reply())
    res = L.analyse(inp, call=call)
    assert "[D1] art. 52 c.p." in seen[0][0][1].content
    a = res["analysis"]
    line = a[A.DEFENCE_LINE]
    assert line["articolo"] == "52 c.p." and line["stato"] == A.VERIFIED and line["candidato"] == "D1"
    assert line["strada"] == "parte generale, per la difesa" and "52 c.p." in a["elementi"]
    assert res["counters"]["line_step_defences"] == 3 and res["counters"]["line_step_defence"] == 1
    assert res["line_step"]["defence"] == "52 c.p." and [d["article"] for d in res["line_step"]["defences"]] == [
        "52 c.p.", "55 c.p.", "62-bis c.p."]
    assert [x["articolo"] for _, x in A.line_entries(a)] == ["582 c.p.", "612 c.p.", "52 c.p."]
    step = [d for e, d in events if e == "line_step"][-1]
    assert step["defence"] == "52 c.p."
    v = A.view(res, inp)
    r = v["relabel"]
    assert r["applied"] and r["by"] == "line_step" and r["accusa"]["articolo"] == "582 c.p."
    assert r["difesa"]["articolo"] == "52 c.p." and not r["nessun_elemento"] and r["subordinata"]["articolo"] == "612 c.p."
    assert [label for label, _ in A._lines(v)] == ["Tesi dell'accusa", "Linea difensiva", A.LABEL_SUB]
    logged = [d for e, d in events if e == "analysis_defence_relabel"][-1]
    assert logged["difesa"] == "52 c.p." and logged["line"] == "582 c.p."


def test_the_defence_line_reaches_the_writer_first_with_its_status():
    inp = _accused_inp()
    call, _ = T36._replies(_defence_reply())
    v = A.view(L.analyse(inp, call=call), inp)
    state = {"records": {"582 c.p.": {"grade": 3}, "612 c.p.": {"grade": 3}, "52 c.p.": {"grade": 3},
                         "55 c.p.": {"grade": 2}}}
    m = OW.material(state, v)
    assert m["lines"] == ["52 c.p.", "582 c.p.", "612 c.p."]
    assert OW.defence_lines(v) == ("582 c.p.", "52 c.p.")
    assert OW.status_line("52 c.p.", m, v, state) == OW.DIFESA_STATUS == "linea difensiva"
    assert OW.status_line("582 c.p.", m, v, state) == OW.ACCUSA_STATUS
    assert OW.status_line("612 c.p.", m, v, state).startswith("linea verificata (subordinata)")


def test_with_no_relabel_the_step_s_defence_line_is_still_the_defence_s():
    inp = _accused_inp()
    v = {"analysis": {"side": A.SIDE_DEFENCE, "linea_principale": {"articolo": "2043 c.c.", "stato": A.VERIFIED,
                                                                     "candidato": "C1"},
                      A.DEFENCE_LINE: {"articolo": "52 c.p.", "stato": A.VERIFIED, "candidato": "D1"}},
         "penal": True, "charge": "582 c.p.", "aliases": {}}
    v["relabel"] = A.defence_relabel(v)
    assert not v["relabel"]["applied"]                      # a civil article leads
    assert OW.defence_lines(v) == ("", "52 c.p.")
    m = OW.material({"records": {"2043 c.c.": {"grade": 3}, "52 c.p.": {"grade": 3}}}, v)
    assert m["lines"] == ["52 c.p.", "2043 c.c."] and OW.status_line("52 c.p.", m, v, {}) == OW.DIFESA_STATUS
    assert [label for label, _ in A._lines(v)] == [A.LABEL_MAIN, "Linea difensiva"]
    assert inp["side"] == A.SIDE_DEFENCE


def test_no_defence_named_and_the_relabel_as_antonelo_s_fix():
    inp = _accused_inp()
    call, _ = T36._replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"}]))
    res = L.analyse(inp, call=call)
    assert res["analysis"][A.DEFENCE_LINE] is None and res["counters"]["line_step_defence"] == 0
    r = A.view(res, inp)["relabel"]
    assert r["applied"] and r["difesa"] is None and r["nessun_elemento"]
