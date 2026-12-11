"""79.19.36.2 (Flav, 3 Dec) -- on 2a81827:

  1  the «addebito definito» slot only on a penal frame: on a civil frame the settled charge (the first read's
     hypothesis) enters as any record, by its grade and the reranker's place; a civil frame's order -- the claim
     article (the rule fired), the map's articles (at most 2), the contract-type article, the grade-3 records by the
     reranker's place; the order used logged («line_candidate_order») and in the trace;
  2  the step's system text rewritten to the brief's principles, in Italian, short, no example case; the reply's
     format unchanged;
  3  a «no» the fit line shows carries the fit's one-sentence reason, within the same character budget.

Addendum (Flav, 3 Dec): (a) a «no» not verified reads «no (non verificato); motivo: …»; (b) a norm the fit verifiably
said «no» to is a candidate with its reason, «subordinata» at most -- a «linea» on it refused and retried once, then
read as «esclusa»; row 125 unchanged (a failed step's lead never one); logged «line_over_fit_no»; one prompt line.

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
sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402

from src.rag import analysis_step as A  # noqa: E402
from src.rag import line_step as L  # noqa: E402
import test_v79_19_36 as T36  # noqa: E402


@pytest.fixture(autouse=True)
def _line_list_of_79_19_40_20(monkeypatch):
    """79.19.40.21: these tests read the line step's list before LINE_LIST_ORDER (the roads' order, an R record may
    lead, the rito's articles and a «no» listed as before)."""
    monkeypatch.setenv("LINE_LIST_ORDER", "false")


CIVIL = {"rito": {"valore": "civile"}}
PENAL = {"rito": {"valore": "penale"}}


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(A, "_log", lambda event, data: got.append((event, data)))
    return got


def _order(events):
    return [d for e, d in events if e == "line_candidate_order"]


# --- 1. the candidates' order on a civil frame ------------------------------------------------------------------------------

def test_a_civil_frame_has_no_settled_charge_slot_a_grade_2_settled_charge_is_listed_by_its_place(events):
    inp = T36._inp(frame=CIVIL, institution_claim={"articles": ["902 c.c."]})          # settled 901 c.c., grade 2
    cands, others = L.line_candidates(inp)
    assert [(c["article"], c["road"].split(":")[0]) for c in cands] == [
        ("902 c.c.", "pretesa o istituto del caso"), ("1455 c.c.", "mappa della materia"),
        ("1655 c.c.", "tipo di contratto"), ("906 c.c.", "grado 3"), ("903 c.c.", "grado 3"), ("905 c.c.", "grado 3")]
    assert "addebito definito" not in [c["road"] for c in cands]
    assert [(o["id"], o["article"]) for o in others] == [("R1", "907 c.c."), ("R2", "901 c.c.")]
    log = _order(events)
    assert len(log) == 1 and log[0]["frame"] == "civile" and log[0]["order"] == list(L.CIVIL_ORDER) == [
        "claim", "matter_floor", "contract_type", "grade3"]
    assert log[0]["settled_charge"] == "901 c.c." and log[0]["settled_as"] == "R2"
    assert [c["id"] for c in log[0]["candidates"]] == ["C1", "C2", "C3", "C4", "C5", "C6"]


def test_a_grade_3_settled_charge_on_a_civil_frame_takes_its_grade_3_place(events):
    inp = T36._inp(frame=CIVIL, settled_charge="905 c.c.", institution_claim={"articles": ["902 c.c."]})
    cands, _ = L.line_candidates(inp)
    # the grade-3 records by the reranker's place: 906 (1), 903 (2), 905 (5) -- 905 is no first candidate
    assert [c["article"] for c in cands] == ["902 c.c.", "1455 c.c.", "1655 c.c.", "906 c.c.", "903 c.c.", "905 c.c."]
    assert cands[5]["road"] == "grado 3" and _order(events)[0]["settled_as"] == "C6"


def test_a_frame_with_no_rito_and_a_civil_settled_charge_is_civil(events):
    cands, _ = L.line_candidates(T36._inp(institution_claim={"articles": ["902 c.c."]}))
    assert cands[0]["article"] == "902 c.c." and _order(events)[0]["frame"] == "civile"
    assert L.candidate_order(T36._inp()) == {"frame": "civile", "order": list(L.CIVIL_ORDER)}


def test_a_penal_frame_keeps_the_settled_charge_first(events):
    inp = T36._inp(frame=PENAL, settled_charge="646 c.p.", institution_claim={})
    inp["norms"].append(T36._norm("646 c.p."))
    inp["graded"].append({"article": "646 c.p.", "grade": 2})
    cands, _ = L.line_candidates(inp)
    assert (cands[0]["article"], cands[0]["road"]) == ("646 c.p.", "addebito definito")
    assert not any(c["road"].startswith("tipo di contratto") for c in cands)
    log = _order(events)[0]
    assert log["frame"] == "penale" and log["order"] == list(L.PENAL_ORDER) == [
        "settled_charge", "read_charges", "claim", "matter_floor", "grade3"]         # 79.19.38 (B): read_charges
    assert log["settled_as"] == "C1"


def test_a_failed_step_on_a_civil_frame_leads_with_the_text_s_article_else_candidate_1():
    inp = T36._inp(frame=CIVIL, settled_charge="905 c.c.", institution_claim={"articles": ["902 c.c."]}, charge="")
    cands, _ = L.line_candidates(inp)
    assert L.fallback_candidate(inp, cands)["article"] == "902 c.c."            # not the settled 905 c.c. (C6)
    assert L.fallback_candidate(dict(inp, charge="903 c.c."), cands)["article"] == "903 c.c."
    call, _ = T36._replies("nessun JSON", "ancora nessun JSON")
    lead = L.analyse(inp, call=call)["analysis"]["linea_principale"]
    assert lead["articolo"] == "902 c.c." and lead["stato"] == L.FALLBACK_STATO


def test_the_trace_carries_the_frame_and_the_order_used():
    call, _ = T36._replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "La pretesa è fondata."}]))
    civil = L.analyse(T36._inp(frame=CIVIL, institution_claim={"articles": ["902 c.c."]}), call=call)
    assert civil["line_step"]["frame"] == "civile" and civil["line_step"]["order"] == list(L.CIVIL_ORDER)
    assert civil["analysis"]["linea_principale"]["articolo"] == "902 c.c."


# --- 2. the system text ---------------------------------------------------------------------------------------------------

def test_the_system_text_states_the_principles_without_an_example_case():
    system = L.prompt_system()
    for principle in ("Per la parte del cliente indicata in «CLIENTE»", "un avvocato firmerebbe, non la più citata",
                      "i cui elementi i fatti esposti già soddisfano", "fatti che il caso non dà",
                      "Un diritto che il cliente ha già (per legge, per contratto o per il tempo trascorso)",
                      "il giudice dovrebbe costituire", "l'addebito è la tesi da contestare",
                      "«linea difensiva» l'articolo per la difesa (D)", "è un indizio, non un ordine",
                      "un «no» con un motivo che sui fatti ritieni sbagliato si può disattendere",
                      "dalla più forte", "un'«esclusa» porta il motivo nella frase"):
        assert principle in system, principle
    for example in ("usucapione", "padre di famiglia", "servitù", "sentenza costitutiva", "scriminanti", "attenuanti",
                    "cause di giustificazione"):
        assert example not in system, example
    assert len(system) < 1500                                      # shorter than 79.19.36.1's 1,521 characters


def test_the_reply_s_format_is_unchanged():
    lines = L.config()["prompt_system"]
    for kept in ('Rispondi solo con un array JSON, senza altro testo prima o dopo: [{"id": "<id>", "ruolo": "linea", '
                 '"perché": "<una frase>"}]',
                 "- Un oggetto per ogni candidato C; «ruolo» è «linea», «subordinata» o «esclusa».",
                 "- «perché»: una frase sola, al più 15 parole, sui fatti del caso.",
                 "- Gli «Altri articoli di grado 2 o 3» (R) non si elencano: un id R compare solo per indicarne uno "
                 "come «linea» o «subordinata»."):
        assert kept in lines, kept
    system = L.prompt_system()
    assert "«subordinate»" not in system and "Un id D compare solo per questo." in system
    assert L.request_kwargs()["max_tokens"] == 450 and L.RUOLI == ("linea", "subordinata", "esclusa", "linea difensiva")


# --- 3. the fit's reason for a «no» -----------------------------------------------------------------------------------------

SENTENCES = [{"id": "S1", "text": "Il fornitore ha consegnato pannelli di un modello diverso da quello ordinato."},
             {"id": "S2", "text": "Il cliente ha contestato la consegna per iscritto dopo cinque giorni."}]


def _no(perche, fit="no", state="verified"):
    n = T36._norm("1667 c.c.", text="testo " * 400)
    n["fit_check"] = {"fit": fit, "state": state, "cita_fatti": ["S1", "S2"], "perche": perche}
    return n


def test_a_no_carries_the_fit_s_one_sentence_reason_before_the_facts():
    inp = T36._inp(sentences=SENTENCES)
    note, verdict, ids = L.fit_note(_no("Il contratto è una vendita, non un appalto."), inp, 600)
    assert verdict == "no" and ids == ["S1", "S2"]
    assert note == ("Giudizio di applicabilità: no; motivo: Il contratto è una vendita, non un appalto; fatti citati: "
                    "S1 «Il fornitore ha consegnato pannelli di un modello diverso da quello ordinato.»; S2 «Il cliente "
                    "ha contestato la consegna per iscritto dopo cinque giorni.»")
    # a «sì» never; a «no» not verified: test_an_unverified_no_reads_no_non_verificato_with_its_reason (addendum)
    assert "motivo" not in L.fit_note(_no("Le opere sono difformi.", fit="si"), inp, 600)[0]


def test_the_reason_stays_inside_the_same_budget():
    inp = T36._inp(sentences=SENTENCES)
    long = " ".join(["Il contratto non riguarda un'opera ma la fornitura di beni di serie"] * 20)
    note, _, ids = L.fit_note(_no(long), inp, 600)
    assert len(note) <= 600 and note.startswith("Giudizio di applicabilità: no; motivo: Il contratto non riguarda")
    assert note.endswith("…") and ids == []                       # the reason cut short; no room left for a fact
    c = L._candidate(_no(long), "C1", "grado 3", 3, inp)
    assert len(c["fit_note"]) <= L.config()["max_fit_chars"] == 600
    assert len(c["text"]) + len(c["fit_note"]) == L.config()["max_text_chars"] == 1800      # 79.19.37.1
    assert L.config()["labels"]["fit_reason"] == "; motivo: {reason}"


def test_fit_checks_carry_the_judgment_s_sentence():
    state = {"applicability": {"judgments": [
        {"article": "1667 c.c.", "fit": "no", "verified": True, "state": "verified", "cita_fatti": ["S1"],
         "perche": "Il contratto  è una\nvendita."},
        {"article": "1668 c.c.", "fit": "si", "verified": True, "state": "verified", "perché": "Le opere sono difformi."}]}}
    got = sorted(A.fit_checks(state).values(), key=lambda x: x["fit"])
    assert [x["perche"] for x in got] == ["Il contratto è una vendita.", "Le opere sono difformi."]


# --- the replay's dry run (no call) -------------------------------------------------------------------------------------------

def test_the_dry_replay_builds_the_candidates_and_logs_their_order_with_no_call(tmp_path):
    import step_replay
    recall = {"results": [{"id": "sintetico_barca", "round1": {"rerank_positions": {"1492 c.c.": 1, "1490 c.c.": 4},
                                                                 "writer": {
        "frame": {}, "charge": {"article": "1490 c.c."}, "frame_matters": [{"matter": "civile"}],
        "records": {"1490 c.c.": 2, "1453 c.c.": 3, "1492 c.c.": 3},
        "fit": {"verdicts": [{"article": "1492 c.c.", "fit": "si", "verified": True, "state": "verified",
                              "cita_fatti": ["S2"]}]},
        "analysis_step": {"malformed": [{"status": "malformed", "error": "no JSON", "prompt": T36.OLD_PROMPT}]}}}}]}
    path = tmp_path / "recall.json"
    path.write_text(json.dumps(recall), encoding="utf-8")

    def call(messages, kwargs):
        raise AssertionError("no call in a dry run")
    rows = step_replay.main([str(tmp_path / "out.json"), str(path), "--line-step", "--dry"], call=call)
    got = rows[0]["line_step"]
    assert [(c["id"], c["article"], c["road"]) for c in got["candidates"]] == [("C1", "1492 c.c.", "grado 3")]
    assert got["candidates"][0]["fit_note"] == ("Giudizio di applicabilità: sì; fatti citati: S2 «Il motore era corroso "
                                                "alla consegna.»")
    assert got["others"] == ["1490 c.c."]                       # the settled charge, grade 2: a listed record
    assert got["order"]["frame"] == "civile" and got["order"]["settled_as"] == "R1"
    assert got["system"] == L.prompt_system() and got["human"].startswith("CLIENTE")
    assert json.load(open(tmp_path / "out.json"))["rows"][0]["line_step"]["order"]["order"] == list(L.CIVIL_ORDER)


# --- addendum: the fit's «no» as evidence ------------------------------------------------------------------------------------

def test_an_unverified_no_reads_no_non_verificato_with_its_reason():
    inp = T36._inp(sentences=SENTENCES)
    for state in ("unverified", "verified_weak"):
        note, verdict, ids = L.fit_note(_no("Non è un appalto.", state=state), inp, 600)
        assert note == "Giudizio di applicabilità: no (non verificato); motivo: Non è un appalto"
        assert verdict == "" and ids == []                      # not verified: no fact cited
    assert L.fit_note(_no("Le opere sono difformi.", fit="si", state="unverified"), inp, 600)[0] == \
        "Giudizio di applicabilità: non verificato"
    assert L.config()["labels"]["fit_no_unverified"] == "no (non verificato)"


NO_REASON = "Il fornitore non ha assunto un'obbligazione di risultato"


def _no_inp(**over):
    norms = [T36._norm("902 c.c."), T36._norm("903 c.c.", fit_no=True), T36._norm("905 c.c.")]
    norms[1]["fit_check"] = {"fit": "no", "state": "verified", "cita_fatti": ["S1"], "perche": NO_REASON + "."}
    inp = T36._inp(frame=CIVIL, norms=norms, graded=[{"article": n["article"], "grade": 3} for n in norms],
                   places={"903 c.c.": {"rerank": 1}, "905 c.c.": {"rerank": 2}}, settled_charge="",
                   institution_claim={"articles": ["902 c.c."]}, contract_type={}, sentences=SENTENCES, charge="")
    inp.update(over)
    return inp


def test_a_verified_no_is_a_candidate_with_its_reason_never_a_listed_record():
    cands, others = L.line_candidates(_no_inp())
    assert [(c["id"], c["article"], c["fit_no"]) for c in cands] == [("C1", "902 c.c.", False), ("C2", "903 c.c.", True),
                                                                      ("C3", "905 c.c.", False)]
    no = cands[1]
    assert no["fit"] == "no" and no["fit_reason"] == NO_REASON + "."
    assert no["fit_note"].startswith(f"Giudizio di applicabilità: no; motivo: {NO_REASON}; fatti citati: S1 «")
    assert no["fit_note"] in L.human_text(_no_inp(), cands, others)
    # beyond the six places a verified «no» is no listed record (the fixture's 904 c.c.)
    _, others = L.line_candidates(T36._inp())
    assert "904 c.c." not in [o["article"] for o in others]
    assert "- Un candidato con giudizio «no» verificato può essere al più «subordinata»." in \
        L.config()["prompt_system"]


def test_a_verified_no_may_be_subordinata_logged_with_both_sentences(events):
    call, seen = T36._replies(json.dumps([{"id": "C1", "ruolo": "linea", "perché": "La pretesa è fondata."},
                                          {"id": "C2", "ruolo": "subordinata", "perché": "Il risultato era pattuito."}]))
    res = L.analyse(_no_inp(), call=call)
    assert len(seen) == 1 and res["status"] == "ok"
    assert res["analysis"]["linea_principale"]["articolo"] == "902 c.c."
    assert res["analysis"]["linea_subordinata"]["articolo"] == "903 c.c."
    logged = [d for e, d in events if e == "line_over_fit_no"]
    assert logged == [{"id": "C2", "article": "903 c.c.", "ruolo": "subordinata", "outcome": "subordinata",
                       "fit_reason": NO_REASON + ".", "perche": "Il risultato era pattuito."}]
    assert res["counters"]["line_step_over_fit_no"] == 1 and res["line_step"]["over_fit_no"] == logged
    step_log = [d for e, d in events if e == "line_step"][0]
    assert step_log["over_fit_no"] == logged


def test_a_linea_on_a_verified_no_is_refused_retried_once_then_read_as_esclusa(events):
    over = json.dumps([{"id": "C2", "ruolo": "linea", "perché": "Il risultato era pattuito."},
                       {"id": "C3", "ruolo": "linea", "perché": "La fornitura è difforme."}])
    call, seen = T36._replies(over, over)
    res = L.analyse(_no_inp(), call=call)
    assert len(seen) == 2 and res["status"] == "ok" and res["counters"]["line_step_retried"] == 1
    assert res["calls"][0]["status"] == "malformed" and "giudizio «no» verificato" in res["calls"][0]["error"]
    assert res["analysis"]["linea_principale"]["articolo"] == "905 c.c."             # the retry: C2 read as «esclusa»
    roles = {r["id"]: r["ruolo"] for r in res["line_step"]["roles"]}
    assert roles == {"C2": "esclusa", "C3": "linea"}
    assert [(d["outcome"], d["perche"]) for e, d in events if e == "line_over_fit_no"] == [
        ("refused", "Il risultato era pattuito."), ("esclusa", "Il risultato era pattuito.")]
    assert res["counters"]["line_step_over_fit_no"] == 2
    # the retry's message names the refusal in one line; the system text and the rest of the input unchanged
    line = "C2 ha giudizio «no» verificato: può essere al più «subordinata»; scegli un'altra «linea»"
    first, second = seen[0][0], seen[1][0]
    assert second[0].content == first[0].content == L.prompt_system()
    assert second[1].content == first[1].content + "\n\n" + line and line not in first[1].content
    assert res["line_step"]["retry_note"] == line and L.config()["labels"]["retry_fit_no"].startswith("{id} ha giudizio")


def test_a_retry_for_any_other_failure_resends_the_same_input():
    call, seen = T36._replies("nessun JSON", json.dumps([{"id": "C1", "ruolo": "linea", "perché": "x"}]))
    res = L.analyse(_no_inp(), call=call)
    assert len(seen) == 2 and seen[1][0][1].content == seen[0][0][1].content and res["line_step"]["retry_note"] == ""
    assert L.retry_messages(seen[0][0], [{"id": "C2", "outcome": "subordinata"}]) == (list(seen[0][0]), "")


def test_a_retry_with_no_other_linea_fails_and_the_lead_is_never_the_verified_no(events):
    alone = json.dumps([{"id": "C2", "ruolo": "linea", "perché": "Il risultato era pattuito."}])
    call, seen = T36._replies(alone, alone)
    res = L.analyse(_no_inp(), call=call)
    assert len(seen) == 2 and res["line_step"]["fallback"]
    lead = res["analysis"]["linea_principale"]
    assert lead["articolo"] == "902 c.c." and lead["stato"] == L.FALLBACK_STATO          # row 125: never 903 c.c.
    cands, _ = L.line_candidates(_no_inp())
    assert L.fallback_candidate(_no_inp(), [cands[1], cands[2]])["article"] == "905 c.c."
    assert L.fallback_candidate(_no_inp(), [cands[1]]) is None
    only_no = _no_inp(norms=[_no_inp()["norms"][1]], institution_claim={})
    res = L.analyse(only_no, call=T36._replies("nessun JSON")[0])
    assert res["analysis"] is None and res["counters"][A.SKIPPED_REASON] == A.SKIP_STEP_FAILED


def test_a_verified_no_wins_over_an_earlier_verified_judgment():
    state = {"applicability": {"judgments": [
        {"article": "1667 c.c.", "fit": "si", "verified": True, "state": "verified", "cita_fatti": ["S1"]},
        {"article": "1667 c.c.", "fit": "no", "verified": True, "state": "verified", "cita_fatti": ["S2"],
         "perche": "Non è un appalto."},
        {"article": "1668 c.c.", "fit": "no", "verified": False, "state": "unverified", "perche": "x"},
        {"article": "1668 c.c.", "fit": "si", "verified": True, "state": "verified", "perche": "y"}]}}
    got = {v["perche"]: v for v in A.fit_checks(state).values()}
    assert got["Non è un appalto."]["fit"] == "no" and got["Non è un appalto."]["cita_fatti"] == ["S2"]
    assert got["y"]["fit"] == "si"                              # a verified one over an unverified, as before
    assert len(A.fit_no_verified(state)) == 1
