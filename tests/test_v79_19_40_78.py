"""79.19.40.78: the issue channel as it should work -- candidates by meaning, the right part of the ruling, in parallel,
a supplied passage that is not used, inadmissibility. Invented articles (9201-9202 c.p.), invented rulings, names and
facts only: no real article text, no case tried before, no graph, no model (every search and call a stub)."""
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from src.rag import rulings as R  # noqa: E402
from src.rag import rulings_by_issue as RI  # noqa: E402
from src.rag import verbose_logger  # noqa: E402
from src.rag import writer_plan as WP  # noqa: E402


@pytest.fixture
def logs(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: got.append((event, data)))
    return got


def _on(monkeypatch, *flags):
    for f in flags:
        monkeypatch.setenv(f, "true")


LABEL, OTHER = "9201 c.p.", "9202 c.p."
FACTS = ("RITENUTO IN FATTO. Il mittente affidò la merce al vettore, che la perse durante il trasporto notturno. "
         "La Corte territoriale condannò il vettore al risarcimento del danno subito dal mittente.")
LAW = ("CONSIDERATO IN DIRITTO. La responsabilità del vettore per la perdita della merce richiede soltanto la prova "
       "della consegna e della mancata riconsegna al destinatario. "
       "Ne discende che la clausola di esonero non opera contro il mittente in buona fede.")
NO_PRINCIPLE = ("Il ricorso è proposto per motivi non consentiti dalla legge in sede di legittimità. "
                "La Corte dichiara inammissibile il ricorso e condanna il ricorrente al pagamento delle spese.")


def _file(i, section="50", act="S"):
    return f"snpen@s{section}@a2024@n{i:05d}@t{act}.clean.pdf"


def _sec(rid, i, text, n="1", heading="", file_=None):
    return {"ruling": rid, "file_name": file_ or _file(int(rid[2:])), "name": "", "date_enacted": None,
            "section": f"{rid}-{n}", "section_name": n, "heading": heading, "plain_text": text}


def _state(**extra):
    st = {"records": {LABEL: {"rubrica": "Perdita della merce", "issue": "responsabilità del vettore", "grade": 3}},
          "analysis": {"frame": {"central_issue_candidates": [{"nome": "esonero del vettore"}]}},
          "sentences": [{"id": "S1", "text": "Caio, vettore, perse la merce di Tizio."}],
          "rulings_record": {"kept": [], "checked": True, "landmarks": {}},
          "rulings_check": {"kept": [], "dropped": []}}
    st.update(extra)
    return st


def _verified(*labels):
    out = {"analysis": {"linea_principale": {"articolo": labels[0] if labels else LABEL}}}
    if len(labels) > 1:
        out["analysis"]["linee_subordinate"] = [{"articolo": x} for x in labels[1:]]
    return out


# --- part 1: candidates by meaning -------------------------------------------------------------------------------------

def test_each_channel_scaled_to_its_best_then_merged_per_ruling():
    v = RI._normalised([{"doc_id": "A", "score": 0.8}, {"doc_id": "A", "score": 0.9}, {"doc_id": "B", "score": 0.45}],
                       "doc_id")
    assert v == {"A": 1.0, "B": 0.5}
    merged, counts = RI.merge_channels({"vector": v, "words": {"B": 1.0, "C": 0.2}, "map": {"K": 0.9}}, ["K"])
    assert [(e["id"], e["score"]) for e in merged] == [("A", 1.0), ("B", 1.0), ("C", 0.2)]
    assert next(e for e in merged if e["id"] == "B")["channels"] == ["vector", "words"]
    assert counts == {"vector": 2, "words": 2, "map": 1, "excluded": 1, "merged": 3}


def test_the_map_search_runs_on_the_issue_with_no_article_named(monkeypatch):
    _on(monkeypatch, RI.FLAG, R.FLAG)
    asked = []

    def meaning(text, k):
        asked.append((text, k))
        return [{"doc_id": "RX7", "score": 0.7}], [{"doc_id": "RX8", "score": 3.0}]
    st = _state()
    st["analysis"][RI.MAP_SIMS_KEY] = {"RX6": 0.95}
    seen = []
    RI.attach(st, _verified(), "Il caso inventato.", search=lambda q, n: [], meaning=meaning,
              read_sections=lambda ids: seen.append(list(ids)) or [_sec(r, 0, LAW) for r in ids],
              call=lambda m, t: {"pronunce": []}, check_call=lambda m, t: "")
    assert asked == [("responsabilità del vettore; esonero del vettore", RI.MEANING_K)]
    assert sorted(seen[0]) == ["RX6", "RX7", "RX8"]
    sent = st[RI.STATE_KEY]["outcomes"][0]["sent"]
    assert {s["id"]: s["channels"] for s in sent} == {"RX6": ["map"], "RX7": ["vector"], "RX8": ["map_fulltext"]}


def test_with_no_issue_the_map_search_runs_on_the_case(monkeypatch):
    _on(monkeypatch, RI.FLAG, R.FLAG)
    asked = []
    st = _state(records={LABEL: {"rubrica": "", "issue": ""}}, analysis={})
    RI.attach(st, _verified(), "Tizio affidò la merce a Caio.", search=lambda q, n: 1 / 0,
              meaning=lambda text, k: asked.append(text) or ([], []), read_sections=lambda ids: [],
              call=lambda m, t: 1 / 0)
    assert asked == ["Tizio affidò la merce a Caio."]
    assert st[RI.STATE_KEY]["outcomes"][0]["meaning_on"] == "caso"


def test_the_map_keeps_its_similarities_only_with_the_switch(monkeypatch):
    from src.rag import ruling_cards, source_tiers as ST, vote_pool as V
    monkeypatch.setattr(V, "idf_table", lambda d, db: ({}, 1.0))
    monkeypatch.setattr(V, "_similar_rulings", lambda s, t, i, k: ([], []))
    monkeypatch.setattr(V, "distinct_counts", lambda a, b: {})
    monkeypatch.setattr(V, "ruling_sims", lambda a, b: {"RX1": 0.9, "RX2": 0.4})
    for name in ("_citations",):
        monkeypatch.setattr(V, name, lambda s, top: {})
    monkeypatch.setattr(V, "_card_refs", lambda: {})
    monkeypatch.setattr(V, "filter_areas", lambda a: [])
    monkeypatch.setattr(V, "filter_refs", lambda v, a, p, t: ({}, {}))
    monkeypatch.setattr(V, "vote_scores", lambda *a: {})
    monkeypatch.setattr(V, "vote_stats", lambda *a: {})
    monkeypatch.setattr(ruling_cards, "store", lambda: None)
    off = {}
    ST.ruling_map(None, None, "db", "Caso.", "idx", off)
    assert RI.MAP_SIMS_KEY not in off
    _on(monkeypatch, RI.FLAG)
    on = {}
    ST.ruling_map(None, None, "db", "Caso.", "idx", on)
    assert on[RI.MAP_SIMS_KEY] == {"RX1": 0.9, "RX2": 0.4}


# --- part 2: the right part of the ruling -----------------------------------------------------------------------------

def test_a_section_is_marked_by_its_heading_words():
    assert RI.section_part(_sec("RX1", 0, "Testo qualsiasi.", heading="Considerato in diritto")) == \
        ("Testo qualsiasi.", RI.LAW)
    text, mark = RI.section_part(_sec("RX1", 0, FACTS + " " + LAW))
    assert mark == RI.LAW and text.startswith("La responsabilità del vettore")
    assert RI.section_part(_sec("RX1", 0, FACTS)) == (FACTS, RI.FACT)
    assert RI.section_part(_sec("RX1", 0, "Una questione in diritto, scritta in minuscolo."))[1] == ""


def test_the_two_best_sections_the_reasoning_in_law_first():
    parts = [(FACTS, RI.FACT), ("Una sezione qualsiasi sul trasporto della merce e del vettore.", ""),
             (LAW, RI.LAW), ("Un'altra sezione senza parole utili.", "")]
    got = RI.best_sections(parts, RI._stems("vettore merce trasporto"))
    assert [m for _, m in got] == [RI.LAW, ""] and got[1][0].startswith("Una sezione qualsiasi")
    assert [m for _, m in RI.best_sections([(FACTS, RI.FACT), ("Altro.", "")], set())] == ["", RI.FACT]


def test_the_cap_is_shared_between_the_two_sections():
    many = " ".join(f"Frase numero {i} della motivazione, scritta per la prova del vettore." for i in range(1, 21))
    few = "Prima frase breve della sezione sul vettore. Seconda frase breve della sezione sul vettore."
    both = RI.shared_sentences([(many, ""), (many, "")], LABEL, 16)
    assert len(both) == 16
    lopsided = RI.shared_sentences([(few, ""), (many, "")], LABEL, 16)
    assert len(lopsided) == 16 and lopsided[:2] == R.numbered_sentences(few, LABEL)
    assert len(RI.shared_sentences([(many, "")], LABEL, 16)) == 16
    assert RI.shared_sentences([], LABEL, 16) == []


def test_the_candidate_reads_two_sections_with_their_marks():
    rows = [_sec("RX2", 0, FACTS, "1"), _sec("RX2", 0, LAW, "2"), _sec("RX2", 0, "Le spese seguono la soccombenza "
                                                                                "e sono liquidate in dispositivo.", "3")]
    merged = RI.merge_channels({"words": {"RX2": 1.0}}, [])[0]
    cands, counts = RI.candidates(merged, rows, LABEL, 4, RI._stems("vettore merce"))
    assert cands[0]["marks"] == [RI.LAW, ""] and counts["law_marked"] == 1
    assert cands[0]["numbered"][0].startswith("La responsabilità del vettore")
    assert not any("RITENUTO" in s or "affidò la merce" in s for s in cands[0]["numbered"])


# --- part 5: inadmissibility ------------------------------------------------------------------------------------------

def test_inadmissible_only_when_no_section_states_a_principle():
    assert RI.inadmissible_only([(NO_PRINCIPLE, "")])
    assert not RI.inadmissible_only([(NO_PRINCIPLE, ""), (LAW, RI.LAW)])
    assert RI.inadmissible_only([(NO_PRINCIPLE, ""), (LAW, RI.FACT)])        # a facts section never counts
    assert not RI.inadmissible_only([(LAW, RI.LAW)])                           # no declaration: never
    assert not RI.inadmissible_only([(NO_PRINCIPLE + " Si enuncia il seguente principio di diritto.", "")])


def test_a_sentenza_that_declares_inadmissibility_and_states_nothing_is_last_too():
    rows = [_sec("RX2", 0, NO_PRINCIPLE), _sec("RX3", 0, LAW)]
    merged = RI.merge_channels({"words": {"RX2": 1.0, "RX3": 0.5}}, [])[0]
    cands, counts = RI.candidates(merged, rows, LABEL, 4, set())
    assert [c["id"] for c in cands] == ["RX3", "RX2"] and counts["inadmissible_last"] == 1


# --- part 3: in parallel ----------------------------------------------------------------------------------------------

def test_the_worker_limit_is_the_fit_checks(monkeypatch):
    assert RI.workers(2) == 2 and RI.workers(9) == 4 and RI.workers(0) == 1
    monkeypatch.setenv("SEQUENTIAL_JUDGES", "true")
    from src.rag import deterministic_calls
    if deterministic_calls.sequential():
        assert RI.workers(3) == 1


def test_the_outcomes_jobs_run_at_once_and_log_in_order(monkeypatch):
    _on(monkeypatch, RI.FLAG, R.FLAG)
    st = _state(records={LABEL: {"issue": "responsabilità del vettore"}, OTHER: {"issue": "esonero del vettore"}})
    barrier = threading.Barrier(2, timeout=5)

    def call(messages, max_tokens):
        barrier.wait()          # both calls in flight together, or the barrier breaks
        return {"pronunce": [{"pronuncia": "D1", "frasi": ["P1"]}]}
    rows = {"RX2": _sec("RX2", 0, LAW), "RX3": _sec("RX3", 0, LAW)}
    log = RI.attach(st, _verified(LABEL, OTHER), "Caso.", search=lambda q, n: [], call=call,
                    meaning=lambda text, k: ([{"doc_id": "RX2" if "responsabilità" in text else "RX3",
                                              "score": 1.0}], []),
                    read_sections=lambda ids: [rows[i] for i in ids],
                    check_call=lambda m, t: "\n".join(json.dumps({"id": f"R{i}", "riguarda": "sì", "frase": "S1"})
                                                      for i in (1, 2)))
    assert log["workers"] == 2 and [o["article"] for o in log["outcomes"]] == [LABEL, OTHER]
    assert [o["picked"][0]["estremi"][:30] for o in log["outcomes"]] == ["Cass. pen., Sez. 5, n. 2/2024 ",
                                                                         "Cass. pen., Sez. 5, n. 3/2024 "]
    assert log["calls"] == 3 and len(st["rulings_record"]["kept"]) == 2


def test_one_outcomes_failure_is_its_own(monkeypatch):
    _on(monkeypatch, RI.FLAG, R.FLAG)
    st = _state(records={LABEL: {"issue": "responsabilità del vettore"}, OTHER: {"issue": "esonero del vettore"}})

    def meaning(text, k):
        if text.startswith("esonero"):
            raise RuntimeError("indice")
        return [{"doc_id": "RX2", "score": 1.0}], []
    log = RI.attach(st, _verified(LABEL, OTHER), "Caso.", search=lambda q, n: 1 / 0, meaning=meaning,
                    read_sections=lambda ids: [_sec("RX2", 0, LAW)], call=lambda m, t: {"pronunce": []})
    assert [o.get("why") for o in log["outcomes"]] == ["nessun principio", "ricerca fallita"]


# --- part 4: a supplied passage that is not used -----------------------------------------------------------------------

ESTREMI = "Cass. pen., Sez. 5, n. 2/2024"
PLAN = {"outcomes": [{"lead": LABEL, "label": "linea principale", "facts": [], "companions": []}]}
CITED = (f"## ESITO 1 — linea principale — art. {LABEL}\nL'art. {LABEL} si applica: come chiarisce {ESTREMI}, il "
         "vettore risponde della perdita.\n")
UNCITED = f"## ESITO 1 — linea principale — art. {LABEL}\nL'art. {LABEL} si applica ai fatti.\n"
GIVEN = {LABEL: [{"estremi": ESTREMI, "text": "La responsabilità del vettore richiede soltanto la prova."}]}


def _writer(*drafts):
    seen = []

    def call(messages, max_tokens):
        seen.append(messages[-1].content)
        return drafts[len(seen) - 1]
    return seen, call


def _messages():
    from langchain_core.messages import HumanMessage, SystemMessage
    return [SystemMessage(content="s"), HumanMessage(content="Scrivi.")]


def test_off_no_passage_no_check_and_nothing_more():
    seen, call = _writer()
    out = WP.run_check(PLAN, UNCITED, _messages(), 100, call)
    assert out["reasked"] is False and "issue_unused" not in out and seen == []


def test_a_cited_passage_asks_nothing():
    seen, call = _writer()
    out = WP.run_check(PLAN, CITED, _messages(), 100, call, issue=GIVEN)
    assert out["reasked"] is False and out["issue_unused"] == [] and seen == []


def test_an_unused_passage_joins_the_single_reask_named():
    seen, call = _writer(CITED)
    out = WP.run_check(PLAN, UNCITED, _messages(), 100, call, issue=GIVEN)
    assert len(seen) == 1 and ESTREMI in seen[0] and "La responsabilità del vettore richiede" in seen[0]
    assert seen[0].startswith("Scrivi.\n\nNella stesura precedente la sezione dell'esito non cita")
    assert out["raw"] == CITED and out["issue_unused"] == [] and out["issue_unused_first"] == [ESTREMI]


def test_still_unused_after_the_reask_is_logged_and_the_text_left(logs):
    seen, call = _writer(UNCITED + "Nient'altro.")
    out = WP.run_check(PLAN, UNCITED, _messages(), 100, call, issue=GIVEN)
    assert len(seen) == 1 and out["raw"] == UNCITED + "Nient'altro." and out["issue_unused"] == [ESTREMI]
    st = {RI.STATE_KEY: {}}
    RI.log_unused(st, out, GIVEN)
    rec = [d for e, d in logs if e == RI.UNUSED_EVENT][0]
    assert rec == {"supplied": 1, "unused_first": [ESTREMI], "unused": [ESTREMI], "reasked": True}
    assert st[RI.STATE_KEY]["unused"] == rec


def test_with_another_gap_the_passage_is_added_to_the_same_reask():
    plan = {"outcomes": PLAN["outcomes"] + [{"lead": OTHER, "label": "linea subordinata", "facts": [],
                                             "companions": []}]}
    seen, call = _writer(CITED + f"## ESITO 2 — linea subordinata — art. {OTHER}\nL'art. {OTHER}.\n")
    out = WP.run_check(plan, UNCITED, _messages(), 100, call, issue=GIVEN)
    assert len(seen) == 1 and "manca la sezione per" in seen[0] and "Usa inoltre" in seen[0] and ESTREMI in seen[0]
    assert out["issue_unused"] == [] and out["sections_found"] == [1, 2]


def test_the_writer_messages_passages_supplied():
    texts = [{"label": LABEL, "text": "t", "passages": [{"estremi": "a", "text": "x"},
                                                        {"estremi": ESTREMI, "text": "y", "issue": True}]},
             {"label": OTHER, "text": "", "passages": [{"estremi": "b", "issue": True}]}]
    assert RI.supplied(texts) == {LABEL: [{"estremi": ESTREMI, "text": "y"}]}
    assert RI.supplied([]) == {}
    st = {}
    RI.log_unused(st, {}, {})
    assert st == {}


def test_the_hook_passes_the_passages_only_when_some_are_given():
    import inspect
    from src.rag import opinion_writer as O
    src = inspect.getsource(O.write)
    assert 'run_check(plan59, raw, messages, limit, call or _default_call,' in src
    assert '**({"issue": supplied} if supplied else {})' in src


def test_copy_rows_are_listed():
    text = (ROOT / "scripts" / "copy_export.py").read_text(encoding="utf-8")
    for name in ("REASK_ISSUE_ITEM", "REASK_ISSUE", "REASK_ISSUE_ALSO"):
        assert f'("writer_plan", "{name}"' in text
