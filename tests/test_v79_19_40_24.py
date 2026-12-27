"""79.19.40.24: (1) in a penal rito the lead is an offence (LINE_LIST_ORDER) -- only offences are C candidates, a matter
map's candidate of another Titolo goes, a «linea» on a non-offence refused, retried, then an offence leads, the
procedural block lists the lead and the confirmed offences only; (2) a distinction note stays invisible -- the
instruction and the check on the prose. Synthetic fixtures only (invented facts); no model, no graph."""

import inspect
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

from src.rag import distinction_notes as DN  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_writer as ow  # noqa: E402
from src.rag import posture as posture_mod  # noqa: E402


def _norm(article, fit="", **more):
    return {"article": article, "rubrica": f"Rubrica {article}", "text": f"Testo dell'art. {article}.", "elements": [],
            "periods": [], "fit": fit, "remedy": False, **more}


def _penal(monkeypatch, map_articles=()):
    """A penal case (the readings' offence 624 c.p., nothing fixed): two arrest rules and a procedibility rule graded, the map's articles."""
    monkeypatch.setattr(L, "_matter_articles", lambda text, matters=None: [(a, "patrimonio") for a in map_articles])
    arts = ["624 c.p.", "380 c.p.p.", "381 c.p.p.", "649-bis c.p."] + [a for a in map_articles if a not in
                                                                         ("649-bis c.p.",)]
    norms = [_norm(a, fit="si") for a in dict.fromkeys(arts)]
    grades = {"624 c.p.": 3, "380 c.p.p.": 3, "381 c.p.p.": 3, "649-bis c.p.": 2}
    return {"frame": {}, "norms": norms, "graded": [{"article": a, "grade": g} for a, g in grades.items()],
            "places": {}, "settled_charge": "", "read_charges": ["624 c.p."], "institution_claim": {},
            "contract_type": {},
            "sentences": [{"id": "S1", "text": "Alfa ha preso un oggetto dallo scaffale ed è uscito senza pagare."}],
            "questions": [], "side": "difesa", "claimant": False, "charge": "624 c.p.", "frame_matters": []}


def _arts(entries):
    return [e["article"] for e in entries]


# --- 1a. only offences ------------------------------------------------------------------------------------------------

def test_the_offence_test():
    assert L.offence("624 c.p.") and L.offence("612-bis c.p.") and L.offence("2621 c.c.")
    for x in ("380 c.p.p.", "649-bis c.p.", "56 c.p.", "131-bis c.p.", "120 c.p.", "2043 c.c."):
        assert not L.offence(x), x


def test_in_a_penal_rito_only_offences_are_c_candidates(monkeypatch):
    inp = _penal(monkeypatch, ["649-bis c.p."])
    cands, others = L.line_candidates(inp)
    assert _arts(cands) == ["624 c.p."]
    assert {"380 c.p.p.", "381 c.p.p.", "649-bis c.p."} <= set(_arts(others))      # listed: a «subordinata» at most
    assert "Rito penale: la «linea» è uno dei reati candidati C" in L.human_text(inp, cands, others)


def test_switch_off_or_a_civil_view_unchanged(monkeypatch):
    inp = _penal(monkeypatch, ["649-bis c.p."])
    monkeypatch.setenv("LINE_LIST_ORDER", "false")
    assert "380 c.p.p." in _arts(L.line_candidates(inp)[0])
    monkeypatch.delenv("LINE_LIST_ORDER")
    civil = {**inp, "settled_charge": "", "read_charges": [], "charge": "", "side": "attore", "claimant": True,
             "norms": [_norm("1218 c.c.", fit="si"), _norm("1453 c.c.", fit="si"), _norm("380 c.p.p.", fit="si")],
             "graded": [{"article": "380 c.p.p.", "grade": 3}, {"article": "1453 c.c.", "grade": 3}]}
    assert "380 c.p.p." in _arts(L.line_candidates(civil)[0]) and not L.penal_view(civil)


def test_left_out_says_why(monkeypatch):
    inp = _penal(monkeypatch)
    inp["norms"] += [_norm(f"{n} c.p.", fit="si") for n in (610, 612, 614, 628, 629, 630, 632)]
    inp["graded"] += [{"article": f"{n} c.p.", "grade": 3} for n in (610, 612, 614, 628, 629, 630, 632)]
    cands, others = L.line_candidates(inp)
    why = L.left_out(inp, cands, others)
    assert all(v == "non è un reato: mai la «linea» in un rito penale" for k, v in why.items() if not L.offence(k))


# --- 1b. the matter map's other Titolo ----------------------------------------------------------------------------------

def test_a_map_offence_of_another_titolo_goes_one_of_the_same_stays(monkeypatch):
    inp = _penal(monkeypatch, ["571 c.p.", "640 c.p."])
    cands, _ = L.line_candidates(inp)
    assert "571 c.p." not in _arts(cands) and "640 c.p." in _arts(cands)
    assert L.titolo_of("571 c.p.") == "c.p. Libro II, Titolo XI" and L.titolo_of("640 c.p.") == "c.p. Libro II, Titolo XIII"


# --- 1c. a non-offence named the «linea» --------------------------------------------------------------------------------

REPLY_R = '[{"id": "C1", "ruolo": "subordinata", "perché": "x"}, {"id": "R1", "ruolo": "linea", "perché": "y"}]'


def test_a_non_offence_named_the_linea_is_refused_retried_then_the_offence_leads(monkeypatch):
    seen = []

    def call(messages, kwargs):
        seen.append(messages[-1].content)
        return REPLY_R
    result = L.analyse(_penal(monkeypatch), call=call)
    trace = result["line_step"]
    assert len(seen) == 2 and "non è un reato" in seen[1]
    assert trace["lead"] == "624 c.p." and trace["fallback"] is True
    assert [r["article"] for r in trace["non_offence_lead_refused"]] == [trace["others"][0]["article"]] * 2
    assert result["counters"]["line_step_non_offence_lead"] == 1


def test_check_roles_refuses_a_non_offence_c_candidate():
    cands = [{"id": "C1", "article": "380 c.p.p."}, {"id": "C2", "article": "624 c.p."}]
    items = [{"id": "C1", "ruolo": "linea", "perche": "x"}, {"id": "C2", "ruolo": "subordinata", "perche": "y"}]
    with pytest.raises(L.NonOffenceLine):
        L.check_roles(items, cands, [], refuse_non_offence=True)
    assert L.check_roles(items, cands, [])["roles"][0]["ruolo"] == "linea"        # not asked: as before


# --- 1d. the procedural block ---------------------------------------------------------------------------------------------

def _block_case(monkeypatch, lead="624 c.p."):
    monkeypatch.setattr(flow, "exposure_sources", lambda state, verified, posture: {"_lead": [lead] if lead else []})
    monkeypatch.setattr(posture_mod, "positive_fit",
                        lambda state, x: {"confirmed": x == "614 c.p."})
    state = {"records": {"628 c.p.": {"charged": 1}, "624 c.p.": {}, "614 c.p.": {}, "635 c.p.": {}}}
    offences = [("624", "Furto"), ("628", "Rapina"), ("614", "Violazione di domicilio"), ("635", "Danneggiamento")]
    return state, {"family": "penale", "rito": "penale"}, offences


def test_the_block_lists_the_lead_and_the_confirmed_offences(monkeypatch):
    state, posture, offences = _block_case(monkeypatch)
    monkeypatch.setattr(posture_mod, "intake_family", lambda p: "penale")
    got = flow.block_offences(state, {}, posture, offences)
    assert got == [("624", "Furto"), ("628", "Rapina"), ("614", "Violazione di domicilio")]     # 635: neither


def test_the_block_unchanged_off_or_in_another_family(monkeypatch):
    state, posture, offences = _block_case(monkeypatch)
    monkeypatch.setattr(posture_mod, "intake_family", lambda p: "civile")
    assert flow.block_offences(state, {}, posture, offences) is None
    monkeypatch.setattr(posture_mod, "intake_family", lambda p: "penale")
    monkeypatch.setenv("LINE_LIST_ORDER", "false")
    assert flow.block_offences(state, {}, posture, offences) is None


def test_the_flow_re_renders_the_block_on_the_kept_offences():
    src = "".join(inspect.getsource(f) for f in (flow._write_answer, flow._answer_prepare,   # .69: in two halves
                                                 flow._answer_finish))
    at = src.index("block_offences(state, verified, posture, offences)")
    assert src.index('procedure_on_lead(state, verified, posture, all_rows') < at < src.index("opinion_writer.write(")
    assert "rendered = render_procedure(state, analysis_p, who, single)" in src[at:at + 1200]


# --- 2. the note stays invisible ------------------------------------------------------------------------------------------

def test_the_instruction_asks_for_the_writer_s_own_reasoning():
    assert "come tuo ragionamento sugli articoli forniti" in DN.RULE and "«orientamento indicato»" in DN.RULE
    assert DN.block([{"title": "T", "text": "X"}]).startswith(f"{DN.HEADING}:\n{DN.RULE}")


@pytest.mark.parametrize("text, want", [
    ("Secondo l'orientamento indicato, il fatto è tentato.", "Il fatto è tentato."),
    ("Il fatto, secondo l'orientamento indicato, è tentato.", "Il fatto è tentato."),
    ("Il fatto è tentato secondo le indicazioni fornite.", "Il fatto è tentato."),
    ("Il fatto è tentato, in linea con la guida ricevuta.", "Il fatto è tentato."),
    ("La regola vale (come da nota di distinzione) per Alfa.", "La regola vale per Alfa."),
    ("La nota di distinzione separa due casi. Alfa ha agito in nome proprio.", "Alfa ha agito in nome proprio."),
])
def test_references_to_the_note_are_removed(text, want):
    got, removed = DN.references_out(text)
    assert got == want and removed


@pytest.mark.parametrize("text", [
    "Le indicazioni fornite dal cliente sono coerenti.",
    "L'orientamento indicato dalla Cassazione è costante.",
    "Il ricorso va notificato secondo le forme indicate dall'art. 1 c.p.c.",
    "La nota spese è allegata.",
])
def test_other_indications_stay(text):
    assert DN.references_out(text) == (text, [])


def test_the_writer_removes_them_only_with_a_note_shown(monkeypatch):
    monkeypatch.setattr(ow, "reserve_rows", lambda state: [])
    rows = [{"_article": ("901", "c.c."), "s": {"plain_text": "Testo inventato del 901."}}]
    reply = "Secondo l'orientamento indicato, il contratto vale (art. 901 c.c.)."
    state = {"records": {"901 c.c.": {"grade": 3}},
             "distinction_notes": {"applied": ["alfa"], "writer": [], "block": DN.block([{"title": "T", "text": "X"}])}}
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    out = ow.write(state, None, rows, "Caso inventato.", "", call=lambda m, t: reply, fetch=lambda keys: [])
    assert out["text"].startswith("Il contratto vale (art. 901 c.c.).")
    assert out["checks"]["note_refs_removed"] == [{"kind": "opening", "text": "Secondo l'orientamento indicato"}]
    assert any(r["check"] == "note_refs_removed" for r in out["checks"]["removals"])
    monkeypatch.delenv("DISTINCTION_NOTES")
    out = ow.write(state, None, rows, "Caso inventato.", "", call=lambda m, t: reply, fetch=lambda keys: [])
    assert out["text"].startswith("Secondo l'orientamento indicato") and not out["checks"]["note_refs_removed"]
