"""79.19.40.18: (1) no races before retrieval -- every step that feeds it waited for, retried once, never dropped
silently (channel_missing), the score-ordered Cypher searches with a second key; (2) the same case gets the same reading
(READING_STORE, READ_MERGE_N, scripts/reading_store.py); (3) a bare article request is answered only for that article
of that law. Synthetic fixtures only (invented texts, invented law numbers and years)."""
import json
import os
import re
import threading
import time
from pathlib import Path

import pytest

for _k, _v in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
               ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(_k, _v)

from src.rag import answer_log  # noqa: E402
from src.rag import article_answer as AA  # noqa: E402
from src.rag import case_frame as cf  # noqa: E402
from src.rag import case_read  # noqa: E402
from src.rag import channel_guard as CG  # noqa: E402
from src.rag import defensive_generation as dg  # noqa: E402
from src.rag import reading_store as RS  # noqa: E402
from src.rag.doc_lookup import _extract_article_references  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(CG, "_log", lambda event, data: got.append((event, data)))
    monkeypatch.setattr(RS, "_log", lambda event, data: got.append((event, data)))
    return got


@pytest.fixture
def sid():
    token = answer_log.SID.set(f"t18-{time.time_ns()}")
    yield answer_log.SID.get()
    RS.end()
    CG.taken()
    answer_log.SID.reset(token)


@pytest.fixture
def store(monkeypatch, tmp_path, sid):
    monkeypatch.setenv("READING_STORE", "true")
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    monkeypatch.setattr(RS, "version", lambda: "79.19.40.18+test")
    return tmp_path


# --- 1. no races before retrieval -------------------------------------------------------------------------------------

def test_a_failed_call_is_asked_once_more_and_the_second_reply_taken(events, sid):
    calls = []

    def call():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("connessione chiusa")
        return {"ok": 1}
    assert CG.retried("case_analysis", call) == {"ok": 1} and len(calls) == 2
    assert [e for e, _ in events] == ["channel_retried"] and not CG.seen()


def test_a_step_failing_twice_writes_one_channel_missing_line_and_the_caller_goes_on(events, sid):
    with pytest.raises(CG.Missing) as got:
        CG.retried("distill", lambda: [], ok=lambda r: bool(r))         # a reply ok() refuses, twice
    assert got.value.step == "distill"
    lines = [d for e, d in events if e == "channel_missing"]
    assert lines == [{"step": "distill", "reason": "risposta non valida"}] and CG.seen() == lines
    assert isinstance(got.value, Exception)            # every caller's fail-open handler takes it


def _future_after(seconds, value=None, error=None):
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=1)

    def run():
        time.sleep(seconds)
        if error:
            raise error
        return value
    fut = pool.submit(run)
    pool.shutdown(wait=False)
    return fut


def test_the_frame_reply_is_chosen_by_a_fixed_rule_not_by_arrival(sid):
    # past its deadline, the first is asked once more; the second lands first (at 0.1 s) -- the first's reply is read
    starts = iter([lambda: _future_after(0.3, "primo"), lambda: _future_after(0.0, "secondo")])
    assert CG.waited("case_frame", lambda: next(starts)(), 0.1, 1.0) == ("primo", 2)
    # the first not back by the end: the second's
    starts = iter([lambda: _future_after(2.0, "primo"), lambda: _future_after(0.05, "secondo")])
    assert CG.waited("case_frame", lambda: next(starts)(), 0.1, 0.4) == ("secondo", 2)
    # back by the deadline: the first, no second call
    starts = iter([lambda: _future_after(0.01, "primo")])
    assert CG.waited("case_frame", lambda: next(starts)(), 0.5, 1.0) == ("primo", 1)
    # the first failed: the second's
    starts = iter([lambda: _future_after(0.0, error=RuntimeError("x")), lambda: _future_after(0.05, "secondo")])
    assert CG.waited("case_frame", lambda: next(starts)(), 0.1, 1.0) == ("secondo", 2)


def test_neither_back_is_channel_missing_with_the_timeout(events, sid):
    starts = iter([lambda: _future_after(1.0, "a"), lambda: _future_after(1.0, "b")])
    with pytest.raises(CG.Missing) as got:
        CG.waited("case_frame", lambda: next(starts)(), 0.05, 0.15)
    assert got.value.timeout and [d["step"] for e, d in events if e == "channel_missing"] == ["case_frame"]


def test_the_case_frame_reads_the_first_call_even_when_the_second_lands_earlier(monkeypatch, sid):
    monkeypatch.setitem(cf.config(), "deadline_s", 0.1)
    monkeypatch.setitem(cf.config(), "deadline_total_s", 2.0)
    lock, calls = threading.Lock(), []
    first = {"parti": [{"nome": "Bruno Fermi", "ruolo_nel_fatto": "locatore", "lato": "cliente"}],
             "quesiti": ["Posso chiedere il rilascio dell'immobile?"]}
    second = {**first, "quesiti": ["Posso chiedere il rilascio dell'immobile e il pagamento dei canoni?"]}
    text = ("Bruno Fermi ha locato un immobile a Dario Neri, che non paga da mesi. Posso chiedere il rilascio "
            "dell'immobile e il pagamento dei canoni? Posso chiedere il rilascio dell'immobile?")

    def call(messages, kwargs):
        with lock:
            calls.append(1)
            n = len(calls)
        time.sleep(0.4 if n == 1 else 0.0)
        return json.dumps(first if n == 1 else second)
    res = cf.read(text, call=call)
    assert res["status"] == cf.OK and res["attempts"] == 2 and res["counters"]["frame_retried"] == 1
    assert res["frame"]["quesiti"] == first["quesiti"]


def test_a_late_first_read_is_asked_once_more_and_never_dropped_silently(monkeypatch, events, sid):
    monkeypatch.setenv("READ_TWICE", "false")
    monkeypatch.setattr(case_read, "READ_SECONDS", 0.15)
    lock, calls = threading.Lock(), []

    def reader(text, request, lang):
        with lock:
            calls.append(1)
            n = len(calls)
        if n == 1:
            time.sleep(0.6)                 # past twice READ_SECONDS: the retry's read
        return {"hypotheses": [{"line": "principale", "claim": f"lettura {n}"}]}
    pending = case_read.start("caso", reader=reader)
    got = pending.result()
    assert got["hypotheses"][0]["claim"] == "lettura 2" and pending.retried and not pending.timed_out
    calls.clear()

    def late_then_quick(text, request, lang):
        with lock:
            calls.append(1)
            n = len(calls)
        time.sleep(0.2 if n == 1 else 0.0)  # late, but back by twice READ_SECONDS: the first's read
        return {"hypotheses": [{"line": "principale", "claim": f"lettura {n}"}]}
    pending = case_read.start("caso", reader=late_then_quick)
    assert pending.result()["hypotheses"][0]["claim"] == "lettura 1" and pending.retried
    late = case_read.start("caso", reader=lambda *a: time.sleep(0.8) or {"x": 1})
    assert late.result() == {} and late.timed_out
    assert [d["step"] for e, d in events if e == "channel_missing"] == ["first_read"]


def test_the_case_analysis_failing_once_is_asked_again_never_left_empty(monkeypatch, sid):
    monkeypatch.setenv("CASE_ANALYSIS_ENABLED", "true")
    calls = []
    reply = {"parte_assistita": "Lia Conti", "area": "civile",
             "questioni": [{"titolo": "danno da cosa in custodia", "istituti": [{"nome": "custodia", "codice": "c.c."}]}]}

    def chat_json(messages, max_tokens, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("read timed out")
        return reply
    monkeypatch.setattr(dg, "_chat_json", chat_json)
    got = dg._analyse_case_v2("Lia Conti è caduta su una scala bagnata del condominio.", "it")
    assert len(calls) == 2 and got["questioni"] and got["parte_assistita"] == "Lia Conti"


def test_the_case_analysis_failing_twice_goes_on_empty_with_one_line(monkeypatch, events, sid):
    def chat_json(messages, max_tokens, **kw):
        raise TimeoutError("read timed out")
    monkeypatch.setattr(dg, "_chat_json", chat_json)
    got = dg._analyse_case_v2("Lia Conti è caduta su una scala bagnata del condominio.", "it")
    assert got["questioni"] == []
    assert [d["step"] for e, d in events if e == "channel_missing"] == ["case_analysis"]
    assert "TimeoutError" in [d for e, d in events if e == "channel_missing"][0]["reason"]


def test_the_distill_bullets_are_asked_once_more(monkeypatch, sid):
    calls = []

    def chat_json(messages, max_tokens, **kw):
        calls.append(1)
        return "nessuna lista" if len(calls) == 1 else [{"categoria": "fatto", "testo": "caduta su scala bagnata"}]
    monkeypatch.setattr(dg, "_chat_json", chat_json)
    assert dg._fusion_distill_bullets("caso") == [{"categoria": "fatto", "testo": "caduta su scala bagnata"}]
    assert len(calls) == 2


def test_the_reranker_late_once_is_asked_again(monkeypatch, events, sid):
    from src.rag import interactive_flow as flow
    rows = [{"_article": ("2051", "c.c."), "_fused_rank": 1, "s": {"name": "2051", "plain_text": "custodia"}},
            {"_article": ("2043", "c.c."), "_fused_rank": 2, "s": {"name": "2043", "plain_text": "fatto illecito"}}]
    calls = []

    def score(query, docs, timeout, requests_max):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("reranker: 1 of 1 requests not back")
        return [0.1, 0.9]
    got = flow.rerank_candidates(rows, "caso", score=score)
    assert len(calls) == 2 and got is not None and got[flow._key(("2043", "c.c."))] == 0
    assert not [e for e, _ in events if e == "channel_missing"]


_SCORE_ORDER_RE = re.compile(r"ORDER BY (?:score|sim) DESC(?!,)")


def test_every_search_ordered_by_score_has_a_second_key():
    offenders = []
    for path in (ROOT / "src").rglob("*.py"):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _SCORE_ORDER_RE.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{n}")
    assert offenders == []
    flow_src = (ROOT / "src/rag/interactive_flow.py").read_text(encoding="utf-8")
    assert "ORDER BY score DESC, doc_name, name" in flow_src


# --- 2. the same case gets the same reading ---------------------------------------------------------------------------

def test_the_key_reads_the_case_normalised_and_the_build():
    one = "Lia Conti scrive: «la scala era bagnata»\r\nL’amministratore\t\nnon ha messo cartelli."
    two = 'Lia  Conti scrive: "la scala era bagnata"\nL\'amministratore\nnon ha messo   cartelli.  '
    assert RS.key_of(one, "b1") == RS.key_of(two, "b1")
    assert RS.key_of(one, "b1") != RS.key_of(one, "b2")                        # a new build: a new key
    assert RS.key_of(one, "b1") != RS.key_of(one + " Ieri.", "b1")


def test_a_first_turn_is_stored_and_the_same_case_later_makes_no_call(store, events):
    calls = []

    def call():
        calls.append(1)
        return {"questioni": [{"titolo": "custodia"}]}
    RS.open("Lia Conti è caduta sulla scala.", first_turn=True)
    assert RS.through("case_analysis", "input A", call) == {"questioni": [{"titolo": "custodia"}]}
    assert RS.finish() and len(calls) == 1 and RS.status()["result"] == "miss"
    RS.end()
    RS.open("Lia  Conti è caduta sulla scala.\n", first_turn=True)            # the same case, other white space
    assert RS.through("case_analysis", "input A", call) == {"questioni": [{"titolo": "custodia"}]}
    assert len(calls) == 1
    assert RS.finish() is None and RS.status()["result"] == "hit" and RS.status()["reused"] == 1
    results = [d.get("result") for e, d in events if e == "reading_store"]
    assert results[:2] == ["miss", "saved"] and "hit" in results


def test_a_follow_up_never_reads_nor_writes_the_store(store, events):
    RS.open("Lia Conti è caduta sulla scala.", first_turn=True)
    RS.through("case_analysis", "x", lambda: {"a": 1})
    RS.finish()
    RS.end()
    calls = []
    RS.open("Lia Conti è caduta sulla scala.", first_turn=False)
    assert RS.active() is None
    assert RS.through("case_analysis", "x", lambda: calls.append(1) or {"a": 2}) == {"a": 2} and calls == [1]
    assert RS.finish() is None and RS.status()["result"] == "follow_up"


def test_a_new_build_never_reuses_an_old_entry(store, monkeypatch):
    RS.open("caso Beta", first_turn=True)
    RS.through("intake", "x", lambda: "vecchia")
    RS.finish()
    RS.end()
    monkeypatch.setattr(RS, "version", lambda: "79.19.40.19+other")
    RS.open("caso Beta", first_turn=True)
    assert RS.through("intake", "x", lambda: "nuova") == "nuova" and RS.status()["result"] == "miss"


def test_an_entry_with_a_step_missing_is_not_saved(store, events):
    RS.open("caso Gamma", first_turn=True)
    RS.through("case_analysis", "x", lambda: {"a": 1})
    with pytest.raises(CG.Missing):
        RS.through("distill", "y", lambda: CG.retried("distill", lambda: (_ for _ in ()).throw(RuntimeError("no"))))
    assert RS.finish() is None
    assert not (store / RS.FOLDER).exists() or not os.listdir(store / RS.FOLDER)
    assert any(d.get("result") == "not_saved" for e, d in events if e == "reading_store")


def test_the_intake_opens_the_store_on_a_first_turn_only(monkeypatch):
    from src.rag import intake
    seen = []
    monkeypatch.setattr(RS, "open", lambda text, first_turn: seen.append(first_turn))
    intake.request_intake("Lia Conti è caduta sulla scala.")
    intake.request_intake("e il condominio?", history=[{"role": "user", "content": "caso"}])
    assert seen == [True, False]


def test_the_round_finishes_the_store_after_the_first_read():
    src = (ROOT / "src/rag/interactive_flow.py").read_text(encoding="utf-8")
    at = src.index("read = pending.result() if pending is not None else {}")
    assert "reading_store.finish" in src[at:at + 300]


def test_merge_takes_the_union_for_lists_and_the_majority_for_single_values():
    a = {"ruolo": "attore", "stadio": "pre_filing", "istituti": [{"nome": "custodia"}], "parole": ["scala"]}
    b = {"ruolo": "convenuto", "stadio": "pre_filing", "istituti": [{"nome": "Custodia"}, {"nome": "fatto illecito"}],
         "parole": ["scala", "cartello"]}
    c = {"ruolo": "convenuto", "stadio": "primo_grado", "istituti": [{"nome": "concorso del danneggiato"}],
         "parole": ["bagnato"]}
    got, contributed = RS.merge([a, b, c])
    assert got["ruolo"] == "convenuto" and got["stadio"] == "pre_filing"
    assert [i["nome"] for i in got["istituti"]] == ["custodia", "fatto illecito", "concorso del danneggiato"]
    assert got["parole"] == ["scala", "cartello", "bagnato"]
    assert contributed[1]["added"] == 2 and contributed[2]["added"] == 2
    assert contributed[0]["outvoted"] == ["ruolo"] and contributed[2]["outvoted"] == ["stadio"]
    text, _ = RS.merge(['{"rito": "civile"}', 'Ecco: {"rito": "civile"}', '{"rito": "penale"}'])
    assert json.loads(text) == {"rito": "civile"}
    tie, _ = RS.merge([{"lato": "cliente"}, {"lato": "controparte"}])
    assert tie == {"lato": "cliente"}                                           # a tie: the first reading's


def test_read_merge_n_builds_the_entry_from_n_readings_and_logs_them(store, monkeypatch, events):
    monkeypatch.setenv("READ_MERGE_N", "3")
    assert RS.merge_n() == 3
    lock, n = threading.Lock(), []

    def call():
        with lock:
            n.append(1)
            k = len(n)
        return {"ruolo": "attore" if k != 2 else "convenuto", "istituti": [{"nome": f"istituto {k}"}]}
    RS.open("caso Delta", first_turn=True)
    got = RS.through("case_frame", "x", call)
    assert len(n) == 3 and got["ruolo"] == "attore" and len(got["istituti"]) == 3
    merged = [d for e, d in events if e == "reading_merge"]
    assert merged and merged[0]["readings"] == 3 and merged[0]["step"] == "case_frame"
    path = RS.finish()
    assert json.load(open(path, encoding="utf-8"))["readings"] == 3
    monkeypatch.setenv("READ_MERGE_N", "nove")
    assert RS.merge_n() == 1


def test_the_store_script_lists_shows_and_clears(store, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("reading_store_script", ROOT / "scripts/reading_store.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    RS.open("caso Epsilon", first_turn=True)
    RS.through("intake", "x", lambda: "risposta")
    RS.finish()
    key = RS.key_of("caso Epsilon")
    assert script.main(["list"]) == 0 and key in capsys.readouterr().out
    assert script.main(["show", key]) == 0 and '"intake:' in capsys.readouterr().out
    assert script.main(["show", "ffff"]) == 1
    assert script.main(["clear", key]) == 0 and RS.entries() == []
    assert script.main(["bogus"]) == 2


def test_the_trace_and_repeat_check_say_whether_the_reading_was_stored(store, monkeypatch):
    import importlib.util
    from src.rag import article_trace
    RS.open("caso Zeta", first_turn=True)
    RS.through("intake", "x", lambda: "r")
    RS.finish()
    CG.missing("distill", "TimeoutError: read timed out")
    rec = article_trace.record({"retrieved": []})
    assert rec["reading_store"]["result"] == "miss" and rec["channel_missing"][0]["step"] == "distill"
    spec = importlib.util.spec_from_file_location("repeat_check", ROOT / "scripts/repeat_check.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    one = {"reading_store": {"result": "miss", "made": 1}, "channel_missing": rec["channel_missing"], "articles": []}
    two = {"reading_store": {"result": "hit", "reused": 9, "made": 0}, "articles": []}
    out = rc.report(one, two)
    assert out[0] == "lettura del caso: run 1 nuova (made 1), run 2 memorizzata (reused 9, made 0)"
    assert out[1].startswith("canali mancanti: run 1 distill (TimeoutError") and out[1].endswith("run 2 nessuno")


def test_the_switch_is_registered_on_by_default(monkeypatch):
    monkeypatch.delenv("READING_STORE", raising=False)
    assert RS.enabled() is True and RS.FLAG == "READING_STORE" and RS.MERGE_SETTING == "READ_MERGE_N"
    flags = (ROOT / "docs/FLAGS.md").read_text(encoding="utf-8")
    assert "READING_STORE" in flags and "READ_MERGE_N" in flags


# --- 3. bare article requests: never another article ------------------------------------------------------------------

def test_the_suffix_is_kept_from_the_request():
    assert _extract_article_references("articolo 7-nonies legge 55/2011") == [("7-nonies", "articolo 7-nonies")]
    assert _extract_article_references("art. 9 novies l. 55/2011")[0][0] == "9-nonies"
    assert _extract_article_references("art. 452-quaterdecies c.p.")[0][0] == "452-quaterdecies"
    assert AA.asked_numbers("articolo 7-nonies legge 55/2011") == ["7-nonies"]


@pytest.mark.parametrize("message,law,yes", [
    ("articolo 7-nonies legge 55/2011", "Legge 3 marzo 2011, n. 55 - Norme sul procedimento Alfa", True),
    ("articolo 7-nonies legge 55/2011", "Testo unico Beta d.P.R. 99/2003 2026", False),
    ("art. 7 della legge 3 marzo 2011, n. 55", "Norme Alfa L. 55/2011 2026", True),
    ("art. 640 c.p.", "Codice Penale 2026", True),
    ("art. 52 c.p.p.", "Codice Penale 2026", False),
    ("Parlami dell'articolo 100 del Codice Procedura Penale", "Codice di Procedura Penale 2026", True),
    ("cosa dice l'articolo 2051 del codice civile", "Codice Penale 2026", False),
])
def test_the_law_resolved_must_be_the_law_asked(message, law, yes):
    assert AA.law_matches(AA.law_asked(message), law) is yes


def _row(doc, name, text, heading=""):
    s = {"name": name, "plain_text": text, **({"titolo_articolo": heading} if heading else {})}
    return {"d": doc, "s": s}


BETA = {"id": "DOC_BETA", "name": "Testo unico Beta d.P.R. 99/2003 2026"}
ALFA = {"id": "DOC_ALFA", "name": "Legge 3 marzo 2011, n. 55 - Norme sul procedimento Alfa"}


def _request_state(message, doc, rows):
    from src.rag.nodes import retrieval as RT
    req = RT.article_request({"raw_query": message}, _extract_article_references(message), doc["id"], False)
    assert req is not None
    req = RT.request_named(req, rows, None, "neo4j")
    return {"query": message, "raw_query": message, "raw_result": rows, "article_request": req}


def _no_call(*a, **k):
    raise AssertionError("no model call")


def test_another_law_s_article_is_never_answered():
    rows = [_row(BETA, "7", "Il dichiarante è responsabile delle dichiarazioni rese.", "Responsabilità")]
    got = AA.answer(_request_state("articolo 7-nonies legge 55/2011", BETA, rows), _no_call, block=lambda *a: "")
    assert got["answer"] == AA.LAW_NOT_FOUND.format(number="7-nonies", law="legge 55/2011")
    assert got["references"] == [] and "Responsabilità" not in got["answer"]


def test_the_article_without_its_suffix_is_never_answered():
    rows = [_row(ALFA, "7", "Il procedimento si conclude entro trenta giorni.", "Termine")]
    got = AA.answer(_request_state("articolo 7-nonies legge 55/2011", ALFA, rows), _no_call, block=lambda *a: "")
    assert got["answer"].startswith("L'articolo 7-nonies non risulta nel testo di")
    assert "trenta giorni" not in got["answer"] and got["references"] == []


def test_a_request_naming_no_law_is_not_guessed():
    rows = [_row(ALFA, "7", "Il procedimento si conclude entro trenta giorni.", "Termine")]
    got = AA.answer(_request_state("cosa dice l'articolo 7?", ALFA, rows), _no_call, block=lambda *a: "")
    assert got["answer"] == AA.NO_LAW.format(number="7")


def test_the_right_article_of_the_right_law_is_answered():
    rows = [_row(ALFA, "7-nonies", "L'atto illegittimo può essere annullato d'ufficio entro un termine ragionevole.",
                 "Annullamento d'ufficio")]
    got = AA.answer(_request_state("articolo 7-nonies legge 55/2011", ALFA, rows),
                    lambda messages, max_tokens: "L'articolo consente di annullare l'atto entro un termine ragionevole.",
                    block=lambda *a: "")
    assert got["answer"].startswith("**Art. 7-nonies l. 55/2011** – Annullamento d'ufficio")
    assert [r["_article"][0] for r in got["references"]] == ["7-nonies"]


def test_a_dropped_citation_takes_its_clause_with_it():
    material = [AA.article_of("589", "cp", [_row({"id": "cp", "name": "Codice Penale 2026"}, "589",
                                                 "Chiunque cagiona per colpa la morte di una persona è punito.")])]
    log = {}
    got = AA.drop_clauses("La norma punisce la morte cagionata per colpa, che richiama l'art. 43 c.p. (Colpa). "
                          "La pena è la reclusione.", material, log)
    assert got == "La norma punisce la morte cagionata per colpa. La pena è la reclusione."
    assert "(Colpa)" not in got and "richiama." not in got and log["dropped_clauses"]
    got = AA.drop_clauses("Secondo l'art. 43 c.p., la colpa è negligenza.", material)
    assert got == "La colpa è negligenza."
    got = AA.drop_clauses("La colpa, definita dall'articolo 43, rileva qui.", material)
    assert got == "La colpa rileva qui."
    assert AA.drop_clauses("L'art. 589 c.p. punisce chi cagiona la morte.", material) == \
        "L'art. 589 c.p. punisce chi cagiona la morte."


def test_the_new_copy_is_in_the_review_export():
    src = (ROOT / "scripts/copy_export.py").read_text(encoding="utf-8")
    assert "LAW_NOT_FOUND" in src and "NO_LAW" in src
