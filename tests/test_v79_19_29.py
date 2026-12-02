"""v79.19.29: seconds under load -- (B1) the graded check's batches sized to the window (graded_batches: 80 candidates in
3 calls, GRADED_BATCH=12 the old batches); (C1) the leggi speciali's per-law rubrica searches 6 at a time, the same rows
and tries as one law after another; (D) WRITER_THINKING (default true: the writer's call asks for thinking, as before).
Synthetic labels and texts only; the model, the graph and the writer's call stubbed.
"""

import contextlib
import os
import sys
import threading
import time
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "scripts"))

import pytest  # noqa: E402

from src.rag import context_budget  # noqa: E402
from src.rag import defensive_generation as dg  # noqa: E402
from src.rag import interactive_flow as IF  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402

TEXT = "Testo inventato di un articolo. " * 46                    # 1,472 characters: about an article's cut


def _texts(n):
    return {f"{1000 + i} c.c.": TEXT for i in range(n)}


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setenv(dg.GRADED_BATCH_ENV, dg.GRADED_BATCH_WINDOW)          # B1 measured: behind its setting
    monkeypatch.delenv(dg.GRADER_VOTE_FLAG, raising=False)
    monkeypatch.delenv(context_budget.CONTEXT_ENV, raising=False)
    return monkeypatch


# --- B1: the graded check's batches sized to the window ------------------------------------------------------------------

def test_the_default_stays_twelve_a_call(monkeypatch):
    """B1's flip check: the window's batches moved 15-28 grades of 80 a case against 3-8 between two sends of the same
    batches -- the default stays 12 a call; GRADED_BATCH=window gives the window's."""
    monkeypatch.delenv(dg.GRADED_BATCH_ENV, raising=False)
    texts = _texts(80)
    assert [len(b) for b in dg.graded_batches([list(texts)], texts, "x", dg._GRADED_SYSTEM)] == [12] * 6 + [8]
    monkeypatch.setenv(dg.GRADED_BATCH_ENV, "nonsense")
    assert len(dg.graded_batches([list(texts)], texts, "x", dg._GRADED_SYSTEM)) == 7


def test_eighty_candidates_go_in_three_even_calls(window):
    texts = _texts(80)
    room = dg.graded_batch_room("Un caso inventato.", dg._GRADED_SYSTEM, texts)
    assert 27 <= room < 80
    sizes = [len(b) for b in dg.graded_batches([list(texts)], texts, "Un caso inventato.", dg._GRADED_SYSTEM)]
    assert sizes == [27, 27, 26]
    window.setenv(dg.GRADED_BATCH_ENV, "12")                                       # the batches of 79.19.28
    assert [len(b) for b in dg.graded_batches([list(texts)], texts, "x", dg._GRADED_SYSTEM)] == [12] * 6 + [8]


def test_the_room_follows_the_window_and_the_texts(window):
    texts = _texts(80)
    wide = dg.graded_batch_room("caso", dg._GRADED_SYSTEM, texts)
    window.setenv(context_budget.CONTEXT_ENV, "20000")
    assert dg.graded_batch_room("caso", dg._GRADED_SYSTEM, texts) < wide          # a smaller window, fewer a call
    window.delenv(context_budget.CONTEXT_ENV)
    assert dg.graded_batch_room("caso", dg._GRADED_SYSTEM, {"1 c.c.": "x" * 100000}) == 1     # never under one
    short = dg.graded_batch_room("caso", dg._GRADED_SYSTEM, {f"{i} c.c.": "breve" for i in range(10)})
    assert short > wide                                                            # short texts, more a call


def test_groups_are_batched_apart_in_their_order(window):
    texts = _texts(40)
    order = [list(texts)[:5], list(texts)[5:]]
    got = dg.graded_batches(order, texts, "caso", dg._GRADED_SYSTEM)
    assert [list(b) for b in got][0] == order[0] and sum(len(b) for b in got) == 40
    assert [label for b in got for label in b] == list(texts)


def test_the_graded_check_makes_three_calls_for_eighty(window):
    sizes = []

    def batch(case, texts, retry=False, *a, **k):
        sizes.append(len(texts))
        return {label: {"grade": "2"} for label in texts}, ""
    window.setattr(dg, "_graded_batch", batch)
    got, ungraded = dg._graded_verdicts("Un caso inventato.", _texts(80))
    assert sorted(sizes) == [26, 27, 27] and len(got) == 80 and ungraded == []


# --- C1: the leggi speciali's rubrica searches six at a time -------------------------------------------------------------

class Driver:
    """A graph driver whose sessions are plain objects; counts the sessions open at once."""

    def __init__(self):
        self.lock, self.now, self.most = threading.Lock(), 0, 0

    @contextlib.contextmanager
    def _open(self):
        with self.lock:
            self.now += 1
            self.most = max(self.most, self.now)
        try:
            yield object()
        finally:
            with self.lock:
                self.now -= 1

    def session(self, database=None, default_access_mode=None):
        return self._open()


LAWS = [{"id": f"l{i}", "name": f"Legge inventata {i} 2026"} for i in range(1, 15)]


def _resolve(own, docs, q):
    time.sleep(0.01)
    doc = q.get("documento") or {}
    if doc.get("name") == "Legge inventata 3 2026" and q["nome"] == "recesso" or \
            doc.get("name") == "Legge inventata 9 2026" and q["nome"] == "Recesso dal contratto":
        return [{"_article": ("5", doc["name"]), "s": {"plain_text": "Il recesso inventato."}}]
    return []


def _text_many(own, docs, query, nouns=""):
    return [{"_article": ("12", d["name"]), "s": {"plain_text": "Un testo inventato."}} for d in docs
            if d["name"] in ("Legge inventata 7 2026", "Legge inventata 11 2026") and query == "Recesso dal contratto"]


def _search(driver, session):
    institutions = [{"name": "recesso", "rubricated": "Recesso dal contratto", "claim": ""},
                    {"name": "caparra", "rubricated": "", "claim": ""}]
    return IF.first_read_search(driver, "neo4j", [], institutions, [], session=session, resolve=_resolve,
                                text_search=lambda *a: [], index_search=lambda *a: [], laws=LAWS,
                                text_many=_text_many)


def test_the_parallel_law_search_gives_the_rows_and_tries_of_the_serial_one():
    driver = Driver()
    rows_p, log_p = _search(driver, None)
    rows_s, log_s = _search(None, object())                                       # one law after another
    key = lambda rows: [(r["_article"], r.get("_first_read"), r.get("_first_read_channel")) for r in rows]
    assert key(rows_p) == key(rows_s) and key(rows_p)
    assert log_p["laws_hits"] == log_s["laws_hits"] and log_p["tried"] == log_s["tried"]
    assert 1 < driver.most <= IF.LAW_SEARCH_WORKERS + 1                            # six laws at once (+ the text job)


# --- D: WRITER_THINKING ---------------------------------------------------------------------------------------------------

def test_the_writer_thinks_by_default_and_not_with_the_flag_off(monkeypatch):
    sent = []
    monkeypatch.setattr(dg, "_call_chat", lambda messages, **kw: sent.append(kw) or "Testo.")
    from src.rag import lawyer_method
    monkeypatch.setattr(lawyer_method, "thinking_supported", lambda: True)
    monkeypatch.delenv(O.WRITER_THINKING_FLAG, raising=False)
    O._default_call([], 100)
    monkeypatch.setenv(O.WRITER_THINKING_FLAG, "false")
    O._default_call([], 100)
    assert sent[0].get("thinking") is True and "thinking" not in sent[1]
    assert O.writer_thinking() is False


def test_the_recall_s_writer_ab_calls_the_writer_twice_and_alternates_the_order(monkeypatch):
    import retrieval_recall as R
    seen = []

    def real_write(state, verified, *a, **k):
        on = os.environ.get(O.WRITER_THINKING_FLAG)
        seen.append(on)
        return {"seconds": 2.0 if on == "true" else 1.0, "call_s": 1.5, "text": "Parere.", "raw": "Parere.",
                "error": "", "checks": {"articles_removed": ["x"] if on == "true" else [], "terms_flagged": []}}
    monkeypatch.setitem(R.WRITER_AB, "n", 0)
    first = R.writer_ab(real_write, lambda m, t: "", {}, None, (), {})
    second = R.writer_ab(real_write, lambda m, t: "", {}, None, (), {})
    assert first["order"] == ["on", "off"] and second["order"] == ["off", "on"]
    assert first["on"]["s"] == 2.0 and first["off"]["checks"] == {"articles_removed": 0, "terms_flagged": 0}
    assert seen == ["true", "false", "false", "true"] and O.WRITER_THINKING_FLAG not in os.environ
    assert R.at_writer({"reached": True, "ab": first}, {})["ab"] == first     # v79.19.30: what the json keeps


# --- C2: the records' rulings fetched six at a time --------------------------------------------------------------------

def test_the_rulings_prefetch_fetches_each_unit_once_and_build_reads_it(monkeypatch):
    from src.rag import rulings
    labels = [f"{1400 + i} c.c." for i in range(8)]
    ctx = {"records": {label: {"rubrica": "Rubrica inventata", "elements": []} for label in labels}}
    rows = [{"_article": tuple(label.split(" ", 1)), "s": {"name": f"{label.split()[0]}.0.0"}, "d": {"id": "cc"}}
            for label in labels[:6]]                                       # two records with no row: never fetched
    asked, lock = [], threading.Lock()

    def fetch(session, doc, num, limit=None):
        with lock:
            asked.append((doc, num))
        time.sleep(0.02)
        return {}
    monkeypatch.setattr(rulings, "fetch", fetch)
    driver = Driver()
    got = rulings.prefetch(ctx, rows, driver, "neo4j")
    assert sorted(got) == sorted(("cc", label.split()[0]) for label in labels[:6]) and len(asked) == 6
    assert 1 < driver.most <= rulings.FETCH_WORKERS
    asked.clear()
    monkeypatch.setattr(rulings, "texts", lambda session, ids: {})
    monkeypatch.setattr(rulings, "link", lambda short, case, call: {"ok": True})
    record = rulings.build(ctx, rows, object(), prefetched={k: v for k, v in list(got.items())[:4]})
    assert len(asked) == 2 and record["log"]["articles"][labels[0]]["found"] == 0   # the two it lacked, fetched here


# --- F: the page's plan, made only when the opinion path reads it ---------------------------------------------------

def test_the_plan_is_skipped_only_when_the_opinion_path_does_not_read_it(monkeypatch):
    from src.rag import fact_signals
    plain = {"fact_signals": {"terms": [{"id": "prescrizione", "status": "decorre"}]}}
    monkeypatch.delenv("OPINION_WRITER", raising=False)
    assert IF.page_plan_skip(plain) == ""                                          # the flag off: always made
    monkeypatch.setenv("OPINION_WRITER", "true")
    assert IF.page_plan_skip(plain) == IF.PAGE_PLAN_SKIP_WHY
    no_term = {"fact_signals": {"terms": [{"id": "azione_negatoria", "status": fact_signals.NO_PRESCRIPTION_STATUS}]}}
    assert IF.page_plan_skip(no_term) == ""                     # for_the_plan keeps such a term by the plan's words
    assert IF.page_plan_skip({"fact_signals": {"damages": {"emergente": ["spese"]}}}) == ""     # the party: damages
    assert IF.page_plan_skip(plain, [{"kind": "alternative"}]) == ""               # the alternatives read the plan
    assert IF.page_plan_skip(plain, [{"kind": "cenni", "subject": "x"}]) == IF.PAGE_PLAN_SKIP_WHY


def test_skipped_the_procedural_section_is_the_one_the_plan_would_give():
    """What the opinion path reads of the plan: for_the_plan's analysis and render's party -- with none of the skip's
    conditions in play, any plan gives the same section as the empty one the skip uses."""
    from src.rag import plan_then_write as ptw, render_computed
    analysis = {"fact_signals": {"terms": [{"id": "prescrizione", "status": "decorre", "label": "Prescrizione",
                                            "ref": "art. 2946 c.c."}]}}
    planned = {"questioni": [{"titolo": "Inadempimento", "argomento": "azione negatoria", "norme": [("1453", "c.c.")]}],
               "parte_assistita": "Mario Rossi", "posizione": "danneggiato, attore"}
    _, a1 = ptw.for_the_plan(planned, analysis)
    _, a2 = ptw.for_the_plan({"questioni": []}, analysis)
    assert a1 == a2
    assert render_computed.render(a1, "Mario Rossi danneggiato, attore") == render_computed.render(a2, "")


# --- E: appalto (c.c.) and appalti pubblici (the Codice degli Appalti) ------------------------------------------------

CODICE = "Codice degli Appalti 2026"


def _appalti_row(n, institution=""):
    row = {"_article": (str(n), CODICE), "d": {"name": CODICE}, "s": {"name": f"{n}.0.0"}}
    if institution:
        row["_first_read"] = institution          # a first-read hit by the institution's whole name: the «nome intero»
    return row


def _decide(case, institutions, parties, n=122, institution=""):
    from src.rag import family_gate
    ctx = family_gate.context(case, case, institutions, frame_parties=parties)
    return family_gate.decide(CODICE, CODICE, ctx, _appalti_row(n, institution), number=str(n)), ctx


def test_a_private_appalto_admits_no_article_of_the_codice_degli_appalti():
    from src.rag import family_gate
    case = ("Ho firmato un contratto di appalto con l'impresa Edilnova srl per rifare il tetto della mia casa; i lavori "
            "sono fermi e voglio sciogliere il contratto.")
    d, ctx = _decide(case, ["contratto di appalto"], ["Mario Bianchi", "Edilnova srl"], institution="contratto di appalto")
    assert d["ok"] is False and d["why"] == family_gate.RESTRICTED_WHY and not d.get("door")    # the door shut too
    assert family_gate.restricted(_appalti_row(122, "contratto di appalto"), ctx) == ""


def test_a_tender_a_public_party_or_the_code_named_admit_it():
    from src.rag import family_gate
    gara = ("La nostra impresa è stata esclusa dalla gara d'appalto per la manutenzione delle strade: vogliamo "
            "impugnare l'esclusione.")
    d, ctx = _decide(gara, ["esclusione dalla gara"], ["Strade Nuove srl"], n=10)
    assert d["ok"] and d["by"].startswith(family_gate.TENDER_RULE)
    assert family_gate.restricted(_appalti_row(10), ctx).startswith(family_gate.TENDER_RULE)
    lavori = "Ci hanno affidato i lavori di rifacimento della piazza e non pagano gli stati di avanzamento."
    d, _ = _decide(lavori, [], ["Comune di Ravenna", "Strade Nuove srl"], n=125)
    assert d["ok"] and d["by"] == f"{family_gate.PUBLIC_RULE}: «Comune di Ravenna»"
    d, _ = _decide(lavori, [], ["Mario Bianchi", "Strade Nuove srl"], n=125)
    assert not d["ok"]                                                        # the same words, a private client
    d, _ = _decide(lavori + " Si applica il d.lgs. 36/2023?", [], ["Mario Bianchi"], n=125)
    assert d["ok"] and d["by"] == "nominata dall'utente"
    assert family_gate.admitted_by(f"{family_gate.PUBLIC_RULE}: «x»") == "public_party"      # carried to the answer


def test_the_register_sends_a_private_appalto_to_the_civil_code():
    import json as _json
    entries = _json.loads((HERE.parent / "data" / "institution_laws.json").read_text(encoding="utf-8"))["institutions"]

    def law_of(name):
        import re as _re
        return next((e["law"] for e in entries if any(_re.search(p, name, _re.IGNORECASE) for p in e["patterns"])), "")
    assert law_of("contratto di appalto") == law_of("contratto d'appalto") == law_of("subappalto") == "c.c."
    assert law_of("gara d'appalto") == law_of("appalto pubblico di lavori") == "d.lgs. 36/2023"
