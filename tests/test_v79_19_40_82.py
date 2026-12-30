"""79.19.40.82: the questions recorded only (1), LINE_TYPED_SPECIAL (2), HEADER_CLEAN's plural client (3), the short
instruction's third person (4), WRITER_BRIEF (5), the short writer's fallback to the default model (6). Each switch
off by default. Invented articles (9100+ c.c., 9500+ of a special law's table entry), invented names and facts only;
no model, no graph, no network.
"""
import hashlib
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

import test_v79_19_40_69 as T69  # noqa: E402
import test_v79_19_40_81 as T81  # noqa: E402
from src.rag import client_line as CL, client_stance as CS, defensive_generation as dg, header_clean as HC  # noqa: E402
from src.rag import interactive_flow as flow, line_choice as LC, line_typed_special as LT  # noqa: E402
from src.rag import opinion_writer as O, verbose_logger, writer_brief as WB, writer_model as W  # noqa: E402
from src.rag import writer_plan as WP, writer_short as WS  # noqa: E402
from src.rag.ai_chat import last_reply  # noqa: E402

opinion_path, finish = T69.opinion_path, T69.finish          # the .69 fixtures: the paused answer resumed
SHORT_FILE = ROOT / "data" / "writer_prompt_short.txt"
BRIEF_FILE = ROOT / "data" / "writer_brief.txt"
BRIEF = ("ASSISTITO: Tizia Neri, depositante.\nDOMANDE VERE: se il depositario risponde.\nNORME DECISIVE: art. 9100 "
         "c.c.\nPUNTO PROCESSUALE: non ricavabile dai testi.\nDIFESA MIGLIORE: la custodia mancata.")   # invented


@pytest.fixture
def logs(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: got.append((event, data)))
    return got


def _on(monkeypatch, *flags):
    for f in flags:
        monkeypatch.setenv(f, "true")


# --- 1. under WRITER_PROMPT_SHORT: the questions recorded only ----------------------------------------------------------

QPLAN = {**T81.PLAN, "questions": [{"n": 1, "question": "Entro quando va chiesta la restituzione?", "articles": []}]}
CITED = "## Linea\n\nArt. 9100 c.c. e art. 9101 c.c.; il termine è breve (art. 9100 c.c.).\n\n## VALUTAZIONE\n\nX."


def test_an_unanswered_question_is_recorded_and_makes_no_re_ask():
    call = T81.Caller()
    got = WS.run_check(QPLAN, CITED, T81.MSGS, 1000, call)
    assert not call.seen and got["reasked"] is False
    assert got["questions_unanswered"] == [1] and got["reask_reason"] == "none"


@pytest.mark.parametrize("text, issue, reason", [
    ("## Linea\n\nArt. 9100 c.c.\n\n## VALUTAZIONE\n\nX.", None, "untreated"),
    (CITED, {"9100 c.c.": [{"estremi": "Cass. civ. 9100/2031", "text": "Il depositario prova il fortuito."}]},
     "passage"),
    ("## Linea\n\nArt. 9100 c.c.\n\n## VALUTAZIONE\n\nX.",
     {"9100 c.c.": [{"estremi": "Cass. civ. 9100/2031", "text": "Il depositario prova il fortuito."}]},
     "untreated+passage")])
def test_the_re_ask_stays_for_an_untreated_lead_and_an_unused_passage(text, issue, reason):
    call = T81.Caller()
    got = WS.run_check(QPLAN, text, T81.MSGS, 1000, call, **({"issue": issue} if issue else {}))
    assert len(call.seen) == 1 and got["reask_reason"] == reason
    assert WS.REASK_QUESTIONS.split("{")[0] not in call.seen[0][-1].content      # no question in the ask
    assert got["questions_unanswered_first"] == [1]


def test_the_plan_s_log_carries_the_reason(logs):
    st = {}
    WP.log(st, {**QPLAN, "outcomes": [{**o, "facts": [], "companions": []} for o in QPLAN["outcomes"]],
                "order_by": "piano"},
           {"sections_found": [1, 2], "reasked": False, "short": True, "reask_reason": "none"}, [])
    assert st[WP.KEY]["reask_reason"] == "none" and st[WP.KEY]["short"] is True
    WP.log(st, {**QPLAN, "outcomes": [{**o, "facts": [], "companions": []} for o in QPLAN["outcomes"]],
                "order_by": "piano"}, {"sections_found": [1, 2], "reasked": False}, [])
    assert "reask_reason" not in st[WP.KEY]                                          # off: as before


# --- 2. LINE_TYPED_SPECIAL ----------------------------------------------------------------------------------------------

DOCS = [{"name": "Codice degli Appalti 2026"}, {"name": "Codice del processo amministrativo"}]


class Graph:
    """The graph's read: invented articles 9500 (the public contracts code) and 9502 (c.p.a.) only."""
    def __init__(self):
        self.asked = []

    def __call__(self, keys):
        self.asked.append(list(keys))
        return [{"_article": tuple(k), "s": {"plain_text": f"Testo inventato dell'art. {k[0]}.",
                                             "titolo_articolo": "Requisiti inventati"}}
                for k in keys if k[0] in ("9500", "9502")]


@pytest.mark.parametrize("msg, labels", [
    ("art. 9500 d.lgs. 36/2023", ["9500 d.lgs. 36/2023"]),
    ("Seguirei l'art. 9501 l. 241/1990, comma 2", ["9501 l. 241/1990"]),
    ("artt. 9501 e 9503 l. 241/1990", ["9501 l. 241/1990", "9503 l. 241/1990"]),
    ("art. 9500 del d.lgs. 31 marzo 2023, n. 36", ["9500 d.lgs. 36/2023"]),
    ("art. 9100 c.c. e art. 9500 d.lgs. 36/2023", ["9500 d.lgs. 36/2023"]),
    ("art. 9502 c.p.a.", []),                       # the shared parser reads it (take: a code other than the four)
    ("art. 9500 che dice", []),                     # no law after the number: as today
    ("art. 9100 c.c.", [])])
def test_the_special_articles_read_as_the_case_text_s(msg, labels):
    assert [m["label"] for m in LT.mentions(msg)] == labels


def _reply(monkeypatch, msg, graph=None):
    st, _ = T69._paused()
    built = []

    def build(state, label, row, seconds):
        built.append(label)
        state["records"][label] = {"grade": 2, "rubrica": "Requisiti inventati", "requisites": []}
        return state["records"][label], ""
    monkeypatch.setattr(flow, "line_record", build)
    monkeypatch.setattr(O, "graph_rows", lambda labels, fetch=None: [])
    out = LC.reply(msg, st, 0.0, fetch=graph or Graph(), documents=lambda: DOCS)
    return st, out, built


def test_off_a_special_law_s_article_is_not_read(monkeypatch, opinion_path, finish):
    st, out, _ = _reply(monkeypatch, "art. 9500 d.lgs. 36/2023")
    assert out["kind"] == LC.KIND_OFFER and LC.UNKNOWN_WHY_READ in out["answer"] and "ctx" not in finish


def test_on_a_special_law_s_article_in_the_corpus_is_the_chosen_line(monkeypatch, opinion_path, finish, logs):
    _on(monkeypatch, LT.FLAG)
    st, out, built = _reply(monkeypatch, "art. 9500 d.lgs. 36/2023")
    assert out == {"answer": "PARERE SCRITTO", "kind": "answer"}
    lead = finish["ctx"]["verified"]["analysis"]["linea_principale"]
    assert lead["articolo"] == "9500 Codice degli Appalti 2026" and lead["strada"] == LC.ROAD
    assert built == ["9500 Codice degli Appalti 2026"]
    assert {"article": "9500 Codice degli Appalti 2026", "from": LC.ROAD} in st["intake"]["named_articles"]
    assert any(r["_article"] == ("9500", "Codice degli Appalti 2026") for r in finish["ctx"]["all_rows"])
    assert st[LC.KEY]["choice"]["words"] == ""                 # the reference alone: no words of the lawyer's
    ev = [d for e, d in logs if e == LT.EVENT]
    assert ev[0]["how"] == "chosen" and ev[0]["found"][0]["chosen"] == "9500 Codice degli Appalti 2026"


def test_on_a_code_other_than_the_four_and_a_c_c_article_in_the_order_typed(monkeypatch, opinion_path, finish):
    _on(monkeypatch, LT.FLAG)
    st, out, _ = _reply(monkeypatch, "Imposterei su art. 9502 c.p.a. e art. 9100 c.c.")
    assert out["kind"] == "answer"
    assert st[LC.KEY]["choice"]["articles"] == ["9502 c.p.a.", "9100 c.c."]
    assert st[LC.KEY]["choice"]["words"].startswith("Imposterei")


def test_on_a_special_article_not_in_the_corpus_is_said_and_the_question_stays_open(monkeypatch, opinion_path,
                                                                                    finish, logs):
    _on(monkeypatch, LT.FLAG)
    st, out, _ = _reply(monkeypatch, "art. 9501 l. 241/1990")
    assert out["kind"] == LC.KIND_OFFER and "ctx" not in finish
    assert out["answer"].startswith("Non trovo nel corpus l'art. 9501 l. 241/1990: indica un'altra norma o scegli "
                                    "tra le linee proposte.")
    assert st[LC.KEY]["status"] == LC.STATUS_ASKED_AGAIN and LC.pending(st)
    assert [d["how"] for e, d in logs if e == LT.EVENT] == ["not_found"]


def test_on_a_reference_read_by_neither_is_as_today(monkeypatch, opinion_path, finish):
    _on(monkeypatch, LT.FLAG)
    _, out, _ = _reply(monkeypatch, "art. 9500 d.lgs. 36/2023 e art. 12 del testo unico depositi")
    assert out["kind"] == LC.KIND_OFFER and LC.UNKNOWN_WHY_READ in out["answer"]


# --- 3. HEADER_CLEAN: a plural client ----------------------------------------------------------------------------------

@pytest.mark.parametrize("given, shown", [
    ("tre proprietari di appartamenti", "i tre proprietari di appartamenti"),
    ("il tre proprietari di appartamenti", "i tre proprietari di appartamenti"),
    ("due sorelle di Caio", "le due sorelle di Caio"), ("otto eredi di Mevio", "gli otto eredi di Mevio"),
    ("3 condomini", "i 3 condomini"), ("Tre Torri S.p.A.", "Tre Torri S.p.A."), ("il lavoratore", "il lavoratore")])
def test_a_number_opening_the_name_makes_it_plural(monkeypatch, given, shown):
    assert HC.name(given) == given                                  # off: as given
    _on(monkeypatch, HC.FLAG)
    assert HC.name(given) == shown


def _header(monkeypatch, client, valore, state=None):
    monkeypatch.setattr(CS, "enabled", lambda: True)
    monkeypatch.setattr(CS, "_client", lambda st: client)
    monkeypatch.setattr(CS, "verified", lambda st: {"valore": valore})
    return CS.header(state or {})


def test_a_plural_client_takes_the_plural_verb(monkeypatch):
    assert _header(monkeypatch, "tre proprietari di appartamenti", CS.ADVANCES) == \
        "Il parere è scritto per tre proprietari di appartamenti, che fa valere la pretesa o l'accusa."   # off
    _on(monkeypatch, HC.FLAG)
    assert _header(monkeypatch, "tre proprietari di appartamenti", CS.ADVANCES) == \
        "Il parere è scritto per i tre proprietari di appartamenti, che fanno valere la pretesa o l'accusa."
    assert _header(monkeypatch, "genitori di Caio", "resiste") == \
        "Il parere è scritto per i genitori di Caio, che resistono alla pretesa o all'accusa."
    joint = {CL.KEY: {"nome": "Banca Gamma e Tizio Neri", "joint": ["Banca Gamma", "Tizio Neri"]}}
    assert _header(monkeypatch, "Banca Gamma e Tizio Neri", CS.ADVANCES, joint) == \
        "Il parere è scritto per Banca Gamma e Tizio Neri, che fanno valere la pretesa o l'accusa."


def test_a_singular_client_unchanged(monkeypatch):
    _on(monkeypatch, HC.FLAG)
    assert _header(monkeypatch, "Tizia Neri", CS.ADVANCES) == \
        "Il parere è scritto per Tizia Neri, che fa valere la pretesa o l'accusa."
    assert _header(monkeypatch, "Le Vele S.r.l.", "resiste") == \
        "Il parere è scritto per Le Vele S.r.l., che resiste alla pretesa o all'accusa."


# --- 4. the short instruction: the third person ------------------------------------------------------------------------

def test_the_short_instruction_writes_of_the_client_in_the_third_person():
    text = SHORT_FILE.read_text(encoding="utf-8")
    added = ("Scrivi dell'assistito in terza persona: non rivolgerti a lui con «Lei» e non scrivere frasi "
             "sull'incarico («Accetto l'incarico»).")
    assert f"l'elenco dei punti da chiarire con il cliente. {added} Non più di 1.400 parole." in text
    assert text.count(added) == 1 and text.rstrip("\n").endswith("Non più di 1.400 parole.")
    forma = text.split("\n\nForma. ", 1)[1]
    assert forma.startswith("Titoli su riga propria preceduti da «## ».") and "\n" not in forma.rstrip("\n")


# --- 5. WRITER_BRIEF -----------------------------------------------------------------------------------------------------

def test_the_brief_s_file_holds_the_supplied_text():
    text = BRIEF_FILE.read_text(encoding="utf-8")
    assert text.startswith("Sei un avvocato italiano esperto. Non scrivi il parere:")
    parts = ("ASSISTITO:", "DOMANDE VERE:", "NORME DECISIVE:", "FATTI CHE LA LEGGE QUALIFICA:",     # 79.19.40.83 (8)
             "MISURE E CONSEGUENZE:", "PUNTO PROCESSUALE:", "DIFESA MIGLIORE:")
    for part in parts:
        assert f"\n{part} " in text
    assert [text.index(f"\n{p} ") for p in parts] == sorted(text.index(f"\n{p} ") for p in parts)
    assert "in non più di 400 parole:" in text                                  # 79.19.40.83 (8): was 300
    assert text.rstrip("\n").endswith("DIFESA MIGLIORE: in due frasi, l'argomento più forte per l'assistito.")


class BriefCall:
    def __init__(self, text=BRIEF, finish="stop", error=None):
        self.text, self.finish, self.error, self.seen = text, finish, error, []

    def __call__(self, messages):
        self.seen.append(messages)
        if self.error:
            raise self.error
        return self.text, self.finish, "modello-prova"


def test_off_or_without_the_short_instruction_no_brief(monkeypatch):
    call = BriefCall()
    monkeypatch.setattr(WB, "_default_call", call)
    _on(monkeypatch, WS.FLAG)
    out, calls = T81._write(monkeypatch)
    assert not call.seen and WB.LEAD not in calls[0][1] and "writer_brief" not in out     # WRITER_BRIEF off
    monkeypatch.delenv(WS.FLAG)
    _on(monkeypatch, WB.FLAG)
    out, calls = T81._write(monkeypatch)
    assert not call.seen and WB.LEAD not in calls[0][1] and "writer_brief" not in out     # no short instruction


def test_on_the_brief_is_appended_to_the_writer_s_message_and_logged(monkeypatch, logs):
    call = BriefCall()
    monkeypatch.setattr(WB, "_default_call", call)
    _on(monkeypatch, WS.FLAG, WB.FLAG)
    out, calls = T81._write(monkeypatch)
    sent = call.seen[0]
    assert sent[0].content == BRIEF_FILE.read_text(encoding="utf-8").strip()
    system, human = calls[0]
    assert system == SHORT_FILE.read_text(encoding="utf-8").strip()
    assert human == f"{sent[1].content}\n\n{WB.LEAD}\n{BRIEF}"               # the user message unchanged, then the brief
    assert human.index(WS.POINTS_LEAD) < human.index(WB.LEAD)
    sha = hashlib.sha256(BRIEF_FILE.read_bytes()).hexdigest()
    ev = [d for e, d in logs if e == WB.EVENT]
    assert len(ev) == 1 and ev[0]["used"] is True and ev[0]["sha256"] == sha and ev[0]["chars"] == len(BRIEF)
    assert set(ev[0]) == {"seconds", "chars", "sha256", "used", "why"}
    assert out["writer_brief"]["used"] is True and "text" not in out["writer_brief"]
    assert BRIEF not in out["text"] and WB.LEAD not in out["text"]


def test_the_re_ask_uses_the_message_with_the_brief(monkeypatch):
    msgs = [SystemMessage(content="BREVE"), HumanMessage(content=f"CASO\n\n{WB.LEAD}\n{BRIEF}")]
    seen = T81.Caller("## Linea\n\nArt. 9100 c.c. e art. 9101 c.c.\n\n## VALUTAZIONE\n\nX.")
    WS.run_check(T81.PLAN, "## Linea\n\nArt. 9100 c.c.\n\n## VALUTAZIONE\n\nX.", msgs, 1000, seen)
    assert seen.seen[0][-1].content.startswith(f"CASO\n\n{WB.LEAD}\n{BRIEF}\n\n")


@pytest.mark.parametrize("kind", ["error", "empty", "cut", "file"])
def test_without_a_usable_brief_the_writer_writes_without_it(monkeypatch, logs, tmp_path, kind):
    call = {"error": BriefCall(error=TimeoutError("60 s")), "empty": BriefCall(text="  "),
            "cut": BriefCall(finish="length"), "file": BriefCall()}[kind]
    monkeypatch.setattr(WB, "_default_call", call)
    if kind == "file":
        monkeypatch.setattr(WB, "PATH", str(tmp_path / "nessuna_scheda.txt"))
    _on(monkeypatch, WS.FLAG, WB.FLAG)
    out, calls = T81._write(monkeypatch)
    assert WB.LEAD not in calls[0][1] and len(calls) == 1
    ev = [d for e, d in logs if e == WB.EVENT]
    want = {"error": WB.WHY_FAILED.format(error="TimeoutError: 60 s"), "empty": WB.WHY_EMPTY, "cut": WB.WHY_CUT,
            "file": WB.WHY_FILE}[kind]
    assert ev[0]["used"] is False and ev[0]["why"] == want and out["writer_brief"]["why"] == want
    assert bool(call.seen) is (kind != "file")


def test_the_brief_is_saved_with_the_answer_s_messages(monkeypatch, tmp_path):
    import json
    from src import state_paths
    from src.rag import answer_messages
    from src.rag.article_trace import session_id
    monkeypatch.setattr(state_paths, "logs_dir", lambda: str(tmp_path))
    monkeypatch.setattr(WB, "_default_call", BriefCall())
    _on(monkeypatch, WS.FLAG, WB.FLAG, "RUN_RECORD")
    st = T69._state()
    O.write(st, T81.VERIFIED, [dict(r) for r in T69.ROWS[:2]], T69.CASE, "",
            call=lambda m, n: "## La custodia\n\nIl depositario risponde (art. 9100 c.c.).\n\n## VALUTAZIONE\n\nBene.")
    saved = json.load(open(answer_messages.path_of(session_id(st)), encoding="utf-8"))["answers"][-1]["writer"]
    assert [e["call"] for e in saved] == ["brief", "main"]
    assert saved[0]["messages"][-1] == {"role": "assistant", "content": BRIEF} and saved[0]["model"] == "modello-prova"


def test_the_brief_goes_to_the_second_model_when_the_writer_does(monkeypatch, logs):
    monkeypatch.setenv(W.FLAG, "true")
    monkeypatch.setenv("LLM_BASE_URL", "http://10.0.0.5:8000/v1")
    monkeypatch.setenv(W.BASE_URL, "http://10.0.0.5:8020/v1")
    monkeypatch.setenv(W.MODEL, "secondo")
    monkeypatch.setenv(W.API_KEY, "chiave-di-prova")
    monkeypatch.setenv(W.EXTRA_BODY, '{"chat_template_kwargs": {"enable_thinking": true}}')
    sent = []

    def poster(url, payload, key, timeout):
        sent.append((payload, timeout))
        return {"choices": [{"message": {"content": BRIEF}, "finish_reason": "stop"}], "usage": {}}
    monkeypatch.setattr(W, "post", poster)
    W.begin({})
    text, finish_, model = WB._default_call([SystemMessage(content="S"), HumanMessage(content="U")])
    assert (text, finish_, model) == (BRIEF, "stop", "secondo") and len(sent) == 1
    payload, timeout = sent[0]
    assert timeout == WB.TIMEOUT_S and payload["max_tokens"] == WB.MAX_TOKENS and payload["temperature"] == 0
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert [d["call"] for e, d in logs if e == W.EVENT] == ["brief"]
    W.begin(None)


def test_on_the_second_model_a_failed_brief_is_not_retried_and_no_fallback(monkeypatch, logs):
    monkeypatch.setenv(W.FLAG, "true")
    monkeypatch.setenv("LLM_BASE_URL", "http://10.0.0.5:8000/v1")
    monkeypatch.setenv(W.BASE_URL, "http://10.0.0.5:8020/v1")
    monkeypatch.setenv(W.MODEL, "secondo")
    monkeypatch.setenv(W.API_KEY, "chiave-di-prova")
    tries = []
    monkeypatch.setattr(W, "post", lambda *a, **k: tries.append(1) or (_ for _ in ()).throw(W.EndpointError("x")))
    st = {}
    W.begin(st)
    _on(monkeypatch, WB.FLAG)
    got = WB.run(st, "U", {"text": "S"})
    assert got["used"] is False and len(tries) == 1 and not W.fell_back()
    assert not [e for e, _ in logs if e == W.FALLBACK_EVENT]
    W.begin(None)


# --- 6. under WRITER_PROMPT_SHORT: the fallback to the default model ---------------------------------------------------

def _separate(monkeypatch):
    monkeypatch.setenv(W.FLAG, "true")
    monkeypatch.setenv("LLM_BASE_URL", "http://10.0.0.5:8000/v1")
    monkeypatch.setenv(W.BASE_URL, "http://10.0.0.5:8020/v1")
    monkeypatch.setenv(W.MODEL, "secondo")
    monkeypatch.setenv(W.API_KEY, "chiave-di-prova")
    monkeypatch.setattr(W, "_SAID", set())
    sent_default = []

    def default(messages, max_tokens=None, **kw):
        sent_default.append([m.content for m in messages])
        last_reply.finish_reason, last_reply.tokens_in, last_reply.tokens_out = "stop", 900, 200
        return "## La custodia\n\nIl depositario risponde (art. 9100 c.c.).\n\n## VALUTAZIONE\n\nBene."
    monkeypatch.setattr(dg, "_call_chat", default)
    return sent_default


def _write_routed(monkeypatch):
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["9100 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": [], "grade2_why": {}, "grade2_withheld": []})
    from src.rag import fit_feed
    monkeypatch.setattr(fit_feed, "must_address", lambda st, given, form=False: ["9100 c.c."])
    st = T69._state(questions=[{"id": "q1", "text": T81.OPEN_Q}])
    return O.write(st, T81.VERIFIED, [dict(r) for r in T69.ROWS[:2]], T69.CASE, ""), st


def test_a_fallen_back_short_writer_writes_with_the_old_instruction_and_checks(monkeypatch, logs):
    sent = _separate(monkeypatch)
    monkeypatch.setattr(W, "post", lambda *a, **k: (_ for _ in ()).throw(W.EndpointError("HTTP 503: occupato")))
    brief = BriefCall()
    monkeypatch.setattr(WB, "_default_call", brief)
    _on(monkeypatch, WS.FLAG, WB.FLAG, "WRITER_LINE_MATCH")
    out, st = _write_routed(monkeypatch)
    system, human = sent[0]
    assert system != SHORT_FILE.read_text(encoding="utf-8").strip()           # the old instruction
    assert f"{O.OPEN_POINTS_LEAD}:\n- {T81.OPEN_Q}" in human and WB.LEAD not in human
    from src.rag import fit_feed
    assert f"{fit_feed.MUST_ADDRESS_LEAD}:" in human                         # the list given back
    assert [e for e, _ in logs if e == WS.FALLBACK_EVENT] == [WS.FALLBACK_EVENT]
    assert not any(e == WS.SKIP_EVENT and d["step"] == "line_match" for e, d in logs)     # the old checks run
    assert len(brief.seen) == 1                                                # asked before; not used
    W.begin(None)


def test_a_short_writer_that_answers_is_not_switched(monkeypatch, logs):
    sent = _separate(monkeypatch)
    monkeypatch.setattr(W, "post", lambda *a, **k: {"choices": [{"message": {"content": (
        "## La custodia\n\nIl depositario risponde (art. 9100 c.c.).\n\n## VALUTAZIONE\n\nBene.")},
        "finish_reason": "stop"}], "usage": {}})
    _on(monkeypatch, WS.FLAG)
    _write_routed(monkeypatch)
    assert not sent and not [e for e, _ in logs if e == WS.FALLBACK_EVENT]
    W.begin(None)


def test_off_the_fallback_sends_its_own_messages(monkeypatch, logs):
    sent = _separate(monkeypatch)
    monkeypatch.setattr(W, "post", lambda *a, **k: (_ for _ in ()).throw(W.EndpointError("HTTP 503")))
    _write_routed(monkeypatch)
    assert len(sent) == 1 and not [e for e, _ in logs if e == WS.FALLBACK_EVENT]
    W.begin(None)


# --- the copy ------------------------------------------------------------------------------------------------------------

def test_every_new_string_has_its_copy_row():
    rows = (ROOT / "scripts" / "copy_export.py").read_text(encoding="utf-8")
    for module, names in (("line_typed_special", ("NOT_FOUND",)),
                          ("writer_brief", ("LEAD", "WHY_FILE", "WHY_FAILED", "WHY_EMPTY", "WHY_CUT")),
                          ("writer_short", ("WHY_FALLBACK",)),
                          ("client_stance", ("HEADER_ADVANCES_PLURAL", "HEADER_RESISTS_PLURAL"))):
        for name in names:
            assert f'("{module}", "{name}"' in rows, (module, name)
