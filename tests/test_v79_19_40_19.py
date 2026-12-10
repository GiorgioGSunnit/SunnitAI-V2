"""79.19.40.19: (1) the reading store's steps matched on the normalised text, as its key is; (2) scripts/repeat_run.py
(the test server only); (3) a bare article request's law resolved as the user names it -- number and year, short name,
abbreviation -- whatever the archive name. Synthetic fixtures only (invented texts, law numbers, years and names; the
corpus table stubbed)."""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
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
from src.rag import corpus_laws  # noqa: E402
from src.rag import defensive_generation as dg  # noqa: E402
from src.rag import reading_store as RS  # noqa: E402
from src.rag.nodes import retrieval as RT  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def store(monkeypatch, tmp_path):
    monkeypatch.setenv("READING_STORE", "true")
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    monkeypatch.setattr(RS, "version", lambda: "79.19.40.19+test")
    token = answer_log.SID.set(f"t19-{time.time_ns()}")
    yield tmp_path
    RS.end()
    CG.taken()
    answer_log.SID.reset(token)


# --- 1. one notion of «same case» ----------------------------------------------------------------------------------------

PASTE_A = ("Lia Conti scrive: «la scala del condominio era bagnata e senza cartelli».\r\n"
           "L’amministratore dice che non è colpa sua.\t\nPosso chiedere il risarcimento?")
PASTE_B = ('Lia Conti scrive:  "la scala del condominio era bagnata e senza cartelli".\n\n'
           "L'amministratore dice che non è colpa sua.\nPosso chiedere il risarcimento?   ")


def _one_turn(text, calls):
    """The steps a first turn makes on the case (each fake counts its calls)."""
    frame = {"parti": [{"nome": "Lia Conti", "ruolo_nel_fatto": "condomina", "lato": "cliente"}],
             "quesiti": ["Posso chiedere il risarcimento?"]}

    def frame_call(messages, kwargs):
        calls.append("case_frame")
        return json.dumps(frame)

    def chat_json(messages, max_tokens, **kw):
        system = str(messages[0].content)
        if system == dg._CASE_FRAME_SYSTEM:
            calls.append("frame")
            return {"facts": ["scala bagnata"], "central_issue_candidates": [{"nome": "custodia", "codice": "c.c."}]}
        if system == case_read._SYSTEM:
            calls.append("first_read")
            return {"cliente": {"nome": "Lia Conti"}, "ipotesi": []}
        if system.startswith(dg._FUSION_DISTILL_SYSTEM[:40]):
            calls.append("distill")
            return [{"categoria": "fatto", "testo": "caduta su scala bagnata"}]
        calls.append("case_analysis")
        return {"parte_assistita": "Lia Conti", "questioni": [{"titolo": "custodia", "istituti": [{"nome": "custodia"}]}]}
    RS.open(text, first_turn=True)
    cf.read(text, call=frame_call)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dg, "_chat_json", chat_json)
        dg._case_frame(text, "")
        case_read.read(text)
        dg._analyse_case_v2(text, "it")
        dg._fusion_distill_bullets(dg._case_text(text, ""))
    RS.finish()
    status = RS.status()
    RS.end()
    return status


def test_a_paste_differing_only_in_spacing_line_ends_and_quotes_reuses_every_step(store):
    first, second = [], []
    got = _one_turn(PASTE_A, first)
    assert got["result"] == "miss" and len(first) == 5
    got = _one_turn(PASTE_B, second)
    assert second == [] and got["result"] == "hit" and got["made"] == 0 and got["reused"] == 5


def test_a_word_changed_is_another_case(store):
    _one_turn(PASTE_A, [])
    again = []
    got = _one_turn(PASTE_A.replace("bagnata", "scivolosa"), again)
    assert got["result"] == "miss" and len(again) == 5


def test_the_step_key_reads_the_input_normalised():
    assert RS.call_key("intake", "CASO:\n«a»  b\r\n") == RS.call_key("intake", 'CASO: "a" b')
    assert RS.call_key("intake", "CASO: a b") != RS.call_key("intake", "CASO: a c")
    assert RS.call_key("intake", "x") != RS.call_key("frame", "x")


# --- 2. scripts/repeat_run.py --------------------------------------------------------------------------------------------

@pytest.fixture
def served(tmp_path, monkeypatch):
    """A checkout as serve_test.sh leaves it: serve_test.pid (this process, port 8037), its log, the env file."""
    state = tmp_path / "state"
    (tmp_path / "serve_test.pid").write_text(f"{os.getpid()} 8037\n")
    (tmp_path / ".env.v45").write_text(f"# test\nexport STATE_DIR=\"{state}\"\nARTICLE_TRACE=true\n")
    monkeypatch.setenv("STATE_DIR", str(tmp_path / "elsewhere"))    # restored after the test
    monkeypatch.delenv("ENV_FILE", raising=False)
    return tmp_path


def test_the_port_is_only_the_test_server_s(served, tmp_path_factory):
    rr = _script("repeat_run")
    assert rr.choose_port(str(served), None) == (8037, "")
    assert rr.choose_port(str(served), 8037) == (8037, "")
    assert rr.choose_port(str(served), 8000)[0] is None and "live" in rr.choose_port(str(served), 8000)[1]
    assert rr.choose_port(str(served), 8010)[0] is None
    assert rr.choose_port(str(served), 8031)[0] is None                    # not the port serve_test.sh recorded
    empty = tmp_path_factory.mktemp("nopid")
    assert rr.choose_port(str(empty), None)[0] is None                     # no pid file: no run
    (empty / "serve_test.pid").write_text("999999 8037\n")
    assert rr.choose_port(str(empty), None)[0] is None                     # its process not running
    (served / "serve_test.pid").write_text(f"{os.getpid()} 8000\n")
    assert rr.choose_port(str(served), None)[0] is None                    # 8000 whatever the pid file says


def test_a_refused_port_sends_nothing(served, tmp_path):
    rr = _script("repeat_run")
    case = tmp_path / "caso.txt"
    case.write_text("caso inventato")
    sent = []
    assert rr.main([str(case), "--port", "8000"], root=str(served), post=lambda p, t: sent.append(t)) == 2
    assert sent == []


def _trace(result, articles):
    return {"sid": "x", "answers": [{"reading_store": {"result": result}, "articles": [
        {"article": a, "channels": ["frame_query"], "grade": 2, "fate": []} for a in articles]}]}


def test_n_runs_each_a_new_first_turn_saved_and_compared(served, tmp_path, capsys):
    rr = _script("repeat_run")
    case = tmp_path / "caso.txt"
    exact = "Mario Bianchi presta l'auto a un collega.\r\n\tNon gliela restituisce.  \n"
    case.write_bytes(exact.encode("utf-8"))
    traces = served / "state" / "logs" / "article_trace"
    traces.mkdir(parents=True)
    (traces / "s1.json").write_text(json.dumps(_trace("miss", ["646 c.p.", "624 c.p."])))
    (traces / "s2.json").write_text(json.dumps(_trace("hit", ["646 c.p."])))
    (served / "serve_test.log").write_text("[sid=s1] Query: Mario Bianchi | retrieved: 40 | seconds: round1 90.1.\n"
                                           "[sid=s2] Query: Mario Bianchi | retrieved: 38 | seconds: round1 12.0.\n")
    sent = []

    def post(port, text):
        sent.append((port, text))
        return {"session_id": f"s{len(sent)}", "answer": f"Risposta {len(sent)}"}
    out = tmp_path / "out"
    assert rr.main([str(case), "--n", "2", "--out", str(out)], root=str(served), post=post) == 0
    assert sent == [(8037, exact), (8037, exact)]                      # the exact text, twice, the test port
    assert (out / "run1.md").read_text() == "Risposta 1" and json.loads((out / "run2.json").read_text())["session_id"] == "s2"
    assert (out / "trace_run1.json").exists()
    printed = capsys.readouterr().out
    assert "=== run 1 / run 2" in printed
    assert "Query: Mario Bianchi | retrieved: 40" in printed and "Query: Mario Bianchi | retrieved: 38" in printed
    assert "lettura del caso: run 1 nuova, run 2 memorizzata" in printed
    assert "frame_query" in printed


def test_a_run_with_no_answer_is_said_and_the_exit_is_1(served, tmp_path, capsys):
    rr = _script("repeat_run")
    case = tmp_path / "caso.txt"
    case.write_text("caso inventato")

    def post(port, text):
        raise OSError("connection refused")
    assert rr.main([str(case), "--n", "1", "--out", str(tmp_path / "o")], root=str(served), post=post) == 1
    assert "no answer" in capsys.readouterr().err


def test_the_reply_is_read_past_the_keep_alive_spaces():
    rr = _script("repeat_run")
    got = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            got["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"   " + json.dumps({"session_id": "abc", "answer": "ok"}).encode("utf-8"))

        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.handle_request, daemon=True).start()
    try:
        reply = rr.post_chat(server.server_address[1], "testo «esatto»\n", timeout=10)
    finally:
        server.server_close()
    assert reply == {"session_id": "abc", "answer": "ok"} and got["body"] == {"message": "testo «esatto»\n"}


def test_the_env_file_is_read_as_serve_test_reads_it(tmp_path):
    rr = _script("repeat_run")
    env = tmp_path / "e"
    env.write_text("# c\n\nexport A=\"1\"\nB='x y'\r\nC=plain\n  # D=no\n")
    assert rr.env_values(str(env)) == {"A": "1", "B": "x y", "C": "plain"}


# --- 3. the law as the user names it ------------------------------------------------------------------------------------

TABLE = {"laws": {"L. 55/2011": {"number": "55", "year": "2011", "aliases": ["legge sul procedimento alfa"],
                                 "archive_names": ["Norme sul Procedimento Alfa 2026"]},
                  "d.P.R. 99/2003": {"number": "99", "year": "2003", "aliases": ["testo unico beta"],
                                     "archive_names": ["D.P.R. 99/2003 - Testo unico Beta"]}},
         "codes": {}}
DOCS = [{"id": "D_BETA", "name": "D.P.R. 99/2003 - Testo unico Beta", "aliases": []},
        {"id": "D_ALFA", "name": "Norme sul Procedimento Alfa 2026", "aliases": []},
        {"id": "D_GAMMA", "name": "Disciplina Gamma 2026", "aliases": ["legge gamma"]},
        {"id": "D_CP", "name": "Codice Penale 2026", "aliases": []},
        {"id": "D_CPP", "name": "Codice di Procedura Penale 2026", "aliases": []}]


@pytest.fixture
def table(monkeypatch):
    monkeypatch.setitem(corpus_laws._EXPECTED, "d", TABLE)


@pytest.mark.parametrize("message,doc", [
    # by number and year -- the archive name carries neither (the corpus table's entry)
    ("articolo 7-nonies legge 55/2011", "D_ALFA"),
    ("art. 7 della legge 3 marzo 2011, n. 55", "D_ALFA"),
    ("articolo 7 l. n. 55 del 2011", "D_ALFA"),
    ("art. 12 d.P.R. 99/2003", "D_BETA"),
    # by short name -- the corpus table's alias, the document's own
    ("articolo 7 della legge sul procedimento alfa", "D_ALFA"),
    ("art. 3 legge gamma", "D_GAMMA"),
    # by abbreviation -- never the shorter code's
    ("art. 52 c.p.p.", "D_CPP"),
    ("art. 52 c.p.", "D_CP"),
    ("Parlami dell'articolo 100 del Codice Procedura Penale", "D_CPP"),
])
def test_the_law_named_resolves_to_the_loaded_document(table, message, doc):
    got = AA.named_document(message, DOCS)
    assert got is not None and got["id"] == doc


@pytest.mark.parametrize("message", ["articolo 7 legge 56/2011", "cosa dice l'articolo 7?", "articolo 7 del codice"])
def test_no_document_for_another_law_no_law_or_a_generic_word(table, message):
    assert AA.named_document(message, DOCS) is None


class _Session:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, *a, **k):
        class R(list):
            def single(self):
                return None

            def data(self):
                return []
        return R()


class _Driver:
    def session(self, **k):
        return _Session()


def test_the_router_takes_the_law_named_over_the_classifier_s(table, monkeypatch):
    monkeypatch.setattr(RT, "_fetch_doc_names", lambda *a, **k: DOCS)
    got = RT.article_router({"query": "articolo 7-nonies legge 55/2011", "raw_query": "articolo 7-nonies legge 55/2011",
                             "law_hint_doc_id": "D_BETA"}, _Driver(), "neo4j")
    assert got["law_hint_doc_id"] == "D_ALFA"
    # not a bare article request: the classifier's pick, as before
    got = RT.article_router({"query": "Tizio chiede se l'art. 7 legge 55/2011 si applica al suo ricorso contro il "
                                      "Comune che gli ha negato il permesso",
                             "raw_query": "Tizio chiede se l'art. 7 legge 55/2011 si applica al suo ricorso contro il "
                                          "Comune che gli ha negato il permesso", "law_hint_doc_id": "D_BETA"},
                            _Driver(), "neo4j")
    assert got["law_hint_doc_id"] == "D_BETA"


def test_the_article_of_the_law_named_is_answered_whatever_its_archive_name(table):
    doc = {"id": "D_ALFA", "name": "Norme sul Procedimento Alfa 2026"}
    rows = [{"d": doc, "s": {"name": "7-nonies", "plain_text": "L'atto illegittimo può essere annullato d'ufficio.",
                             "titolo_articolo": "Annullamento d'ufficio"}}]
    message = "articolo 7-nonies legge 55/2011"
    req = RT.request_named(RT.article_request({"raw_query": message}, [("7-nonies", "articolo 7-nonies")], "D_ALFA",
                                              False), rows, None, "neo4j")
    got = AA.answer({"query": message, "raw_query": message, "raw_result": rows, "article_request": req},
                    lambda messages, max_tokens: "L'articolo consente l'annullamento d'ufficio.", block=lambda *a: "")
    assert got["answer"].startswith("**Art. 7-nonies L. 55/2011** – Annullamento d'ufficio")


def test_a_document_alias_counts_in_the_answer_s_own_check():
    asked = AA.law_asked("art. 3 legge gamma")
    assert not AA.law_matches(asked, "Disciplina Gamma 2026")
    assert AA.law_matches(asked, "Disciplina Gamma 2026", ["legge gamma"])
