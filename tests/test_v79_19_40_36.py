"""79.19.40.36: part 1 (FIT_BY_NUMBERS: the fit answers with the ids of the case's sentences and the article's periods),
part 2 (PROCEDURAL_SEARCH: the procedural reading searches by the event's sentence). Synthetic articles, sentences and
replies only: invented article numbers and names; no model, no graph."""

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

from src.rag import applicability as AP  # noqa: E402

FLAGS_MD = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
COPY_MD = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")

# --- part 1: FIT_BY_NUMBERS -------------------------------------------------------------------------------------------

CUSTODIA = {"article": "1999 c.c.", "rubrica": "Custodia inventata",
            "text": "Chi consegna una cosa mobile a un altro perché la custodisca ha diritto alla restituzione. "
                    "Il custode risponde della perdita della cosa se non prova che non gli è imputabile."}
FACTS = [{"id": "S1", "text": "Alfa ha consegnato una bicicletta a Beta perché la custodisse.", "certainty": "accertato"},
         {"id": "S2", "text": "Beta dice di averla persa durante un trasloco.", "certainty": "allegato"},
         {"id": "S3", "text": "Parte assistita assunta: Alfa", "certainty": "assunto"}]


@pytest.fixture
def fit_env(monkeypatch, tmp_path):
    monkeypatch.setenv("THESIS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(AP, "_default_call", lambda m, k: (_ for _ in ()).throw(AssertionError("no model call")))
    monkeypatch.setenv("ARTICLE_SCHEMAS_FILE", str(tmp_path / "schemas.jsonl"))
    monkeypatch.setenv("ARTICLE_SCHEMAS_REVIEWED_FILE", str(tmp_path / "reviewed.jsonl"))
    logs = []
    monkeypatch.setattr(AP, "_log", lambda e, d, *a, **k: logs.append((e, d)))
    return logs


def _calls(*replies):
    """The model replaced: each call answers the next reply (the last one again when they run out)."""
    seen = []

    def call(messages, kwargs):
        seen.append({"messages": messages, "kwargs": kwargs})
        return json.dumps({"giudizi": [replies[min(len(seen), len(replies)) - 1]]}, ensure_ascii=False)
    return call, seen


def _n(fit, frasi=(), periodi=(), domanda="", motivo="Un motivo breve."):
    return {"articolo": "1999 c.c.", "giudizio": fit, "frasi": list(frasi), "periodi": list(periodi),
            "domanda": domanda, "motivo": motivo}


def test_p1_switch_off_by_default_and_documented():
    assert AP.BY_NUMBERS_FLAG == "FIT_BY_NUMBERS" and not AP.by_numbers_on()
    assert "`FIT_BY_NUMBERS`" in FLAGS_MD and "`applicability.BY_NUMBERS_SYSTEM`" in COPY_MD


def test_p1_the_message_numbers_the_sentences_and_the_periods_and_asks_for_json(fit_env, monkeypatch):
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    call, seen = _calls(_n("si", ["S1"], ["A1999cc.1"]))
    AP.judge([CUSTODIA], FACTS, "attore", call=call)
    system, human = seen[0]["messages"][0].content, seen[0]["messages"][1].content
    assert system == AP.BY_NUMBERS_SYSTEM and "non copiare" in system
    assert "S1 [" in human and "[A1999cc.1] Chi consegna" in human and "[A1999cc.2] Il custode" in human
    assert "Parte assistita assunta" not in human                     # the system's assumption is no sentence
    assert seen[0]["kwargs"]["response_format"] == {"type": "json_object"}


def test_p1_the_instruction_does_not_lean_toward_yes():
    text = AP.BY_NUMBERS_SYSTEM
    assert "governa i fatti" in text and "senza preferirne uno" in text
    assert "\"no\" (non li governa)" in text and "\"dipende\"" in text


@pytest.mark.parametrize("reply, fit", [
    (_n("si", ["S1"], ["A1999cc.1"]), "si"),
    (_n("no", ["S2"], []), "no"),
    (_n("no", [], ["A1999cc.2"]), "no"),
    (_n("dipende", ["S2"], ["A1999cc.2"], "La perdita è imputabile a Beta"), "dipende"),
])
def test_p1_a_valid_reply_for_each_verdict(fit_env, monkeypatch, reply, fit):
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    call, seen = _calls(reply)
    res = AP.judge([CUSTODIA], FACTS, "attore", call=call)
    rec = res["judgments"][0]
    assert len(seen) == 1 and rec["verified"] and rec["fit"] == fit and rec["by_numbers"]
    assert rec["motivo"] == "Un motivo breve."
    if fit == "dipende":
        assert rec["condizione"] == "La perdita è imputabile a Beta?"
    log = next(d for e, d in fit_env if e == "applicability_fit")
    assert log["by_numbers"] is True and log["verdicts"] == {fit: 1} and log["form_refused"] == 0
    assert log["reasked"] == 0 and log["unverified"] == 0


def test_p1_downstream_fields_are_the_text_of_the_ids(fit_env, monkeypatch):
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    call, _ = _calls(_n("no", ["S1", "S2"], ["A1999cc.2"], motivo="Nulla che sia copiato."))
    rec = AP.judge([CUSTODIA], FACTS, "attore", call=call)["judgments"][0]
    assert rec["passage"] == "Il custode risponde della perdita della cosa se non prova che non gli è imputabile."
    assert rec["fact_quotes"] == [FACTS[0]["text"], FACTS[1]["text"]]
    assert rec["perche"] == FACTS[0]["text"] + " " + FACTS[1]["text"]
    assert rec["cita_fatti"] == ["S1", "S2"] and rec["cita_norma"] == ["A1999cc.2"] and rec["facts"] == ["S1", "S2"]
    assert rec["comma"] == "1"
    entry = AP.effects({"judgments": [rec]}, [])["removed"][0]
    assert entry["passage"] == rec["passage"] and entry["fact_quotes"] == rec["fact_quotes"]
    assert "«" + rec["passage"] + "»" in AP.contest_pro(entry)


def test_p1_an_id_that_does_not_exist_is_asked_once_more_then_kept_unverified(fit_env, monkeypatch):
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    bad = _n("no", ["S9"], [])
    call, seen = _calls(bad, bad)
    res = AP.judge([CUSTODIA], FACTS, "attore", call=call)
    rec = res["judgments"][0]
    assert len(seen) == 2 and "cita_fatti: fatto inesistente: S9" in seen[1]["messages"][-1].content
    assert rec["fit_unverified"] and rec["state"] == AP.STATE_UNVERIFIED and not AP.effects(res, [])["removed"]
    assert not AP.counts_for_no(AP.second_judge(res)["1999 c.c."], 2)
    log = next(d for e, d in fit_env if e == "applicability_fit")
    assert log["form_refused"] == 1 and log["reasked"] == 1 and log["unverified"] == 1
    assert next(d for e, d in fit_env if e == "applicability_fit_discard")["kind"] == "form"


def test_p1_the_second_reply_valid_takes_its_verdict(fit_env, monkeypatch):
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    call, seen = _calls(_n("si", ["S1"], ["A1999cc.7"]), _n("si", ["S1"], ["A1999cc.1"]))
    rec = AP.judge([CUSTODIA], FACTS, "attore", call=call)["judgments"][0]
    assert len(seen) == 2 and rec["verified"] and rec["reasked"]
    assert rec["first_reason"].startswith("cita_norma: periodo non dell'articolo")


def test_p1_the_system_s_assumption_is_no_sentence_to_cite(fit_env, monkeypatch):
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    call, _ = _calls(_n("si", ["S3"], ["A1999cc.1"]))
    rec = AP.judge([CUSTODIA], FACTS, "attore", call=call)["judgments"][0]
    assert not rec["verified"] and rec["fit_unverified"]


@pytest.mark.parametrize("reply, why", [
    (_n("si", ["S1"], []), "cita_norma mancante"),
    (_n("si", [], ["A1999cc.1"]), "cita_fatti mancante"),
    (_n("dipende", ["S2"], []), "dipende senza condizione"),
    (_n("forse", ["S1"], ["A1999cc.1"]), "fit fuori schema"),
])
def test_p1_a_positive_verdict_needs_a_sentence_and_a_period(fit_env, monkeypatch, reply, why):
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    call, seen = _calls(reply)
    rec = AP.judge([CUSTODIA], FACTS, "attore", call=call)["judgments"][0]
    assert len(seen) == 2 and not rec["verified"] and rec["fit_unverified"] and rec["reason"].startswith(why)
    assert AP.discard_kind(rec["reason"]) == "form"


def test_p1_a_reason_of_several_sentences_or_any_words_is_accepted(fit_env, monkeypatch):
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    long = ("Il deposito è provato. Beta deve restituire la cosa; la soglia di mille euro e la colpa grave non c'entrano. "
            "Parole che non sono né nel testo né nei fatti: usucapione, servitù, 1234.")
    call, seen = _calls(_n("si", ["S1"], ["A1999cc.1"], motivo=long))
    rec = AP.judge([CUSTODIA], FACTS, "attore", call=call)["judgments"][0]
    assert len(seen) == 1 and rec["verified"] and rec["motivo"] == long


def test_p1_a_no_citing_no_sentence_removes_nothing(fit_env, monkeypatch):
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    call, _ = _calls(_n("no", [], ["A1999cc.2"]))
    res = AP.judge([CUSTODIA], FACTS, "attore", call=call)
    assert res["judgments"][0]["verified"] and not AP.effects(res, [])["removed"]
    assert AP.second_judge(res)["1999 c.c."]["state"] == AP.STATE_WEAK
    call, _ = _calls(_n("no", ["S2"], []))
    res = AP.judge([CUSTODIA], FACTS, "attore", call=call)
    assert AP.effects(res, [])["removed"] and AP.second_judge(res)["1999 c.c."]["state"] == AP.STATE_VERIFIED


def test_p1_a_reply_leaving_the_norm_out_is_asked_once_more(fit_env, monkeypatch):
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    call, seen = _calls({"articolo": "777 c.c.", "giudizio": "si"}, _n("si", ["S1"], ["A1999cc.1"]))
    rec = AP.judge([CUSTODIA], FACTS, "attore", call=call)["judgments"][0]
    assert len(seen) == 2 and rec["verified"]


def test_p1_the_re_ask_holds_with_fit_form_reask_off_and_on(fit_env, monkeypatch):
    monkeypatch.setenv("FIT_BY_NUMBERS", "true")
    for reask in ("false", "true"):
        monkeypatch.setenv("FIT_FORM_REASK", reask)
        call, seen = _calls(_n("si", ["S1"], []), _n("si", ["S1"], ["A1999cc.1"]))
        assert AP.judge([CUSTODIA], FACTS, "attore", call=call)["judgments"][0]["verified"] and len(seen) == 2


def test_p1_switch_off_exactly_the_old_form(fit_env):
    old = {"articolo": "1999 c.c.", "fit": "si", "perche": "Chi consegna una cosa mobile per custodirla.",
           "cita_norma": ["A1999cc.1"], "cita_fatti": [], "condizione": "", "ambito": "fattispecie"}
    call, seen = _calls(old)
    res = AP.judge([CUSTODIA], FACTS, "attore", call=call)
    assert len(seen) == 1 and seen[0]["messages"][0].content == "\n".join(AP.config()["prompt_system"])
    assert "response_format" not in seen[0]["kwargs"] and "Parte assistita assunta" in seen[0]["messages"][1].content
    assert "by_numbers" not in res and "by_numbers" not in res["judgments"][0]
    log = next(d for e, d in fit_env if e == "applicability_fit")
    assert "by_numbers" not in log and "reasked" not in log
    # a by-numbers reply with the switch off: no «fit» key, refused as the old form refuses it, never asked again
    call, seen = _calls(_n("si", ["S1"], ["A1999cc.1"]))
    rec = AP.judge([CUSTODIA], FACTS, "attore", call=call)["judgments"][0]
    assert len(seen) == 1 and not rec["verified"] and rec["reason"].startswith("fit fuori schema")


# --- part 2: PROCEDURAL_SEARCH ----------------------------------------------------------------------------------------

from src.rag import read_procedural as RP  # noqa: E402

CASE = ("Alfa è indagato per un fatto inventato. Il giorno 3 la polizia ha perquisito la sua abitazione senza un "
        "decreto. Il giorno 9 gli è stato notificato un atto di chiusura delle indagini. Beta è un vicino.")
EVENTS = {"eventi": [
    {"evento": "avviso", "frase": "Il giorno 9 gli è stato notificato un atto di chiusura delle indagini",
     "istituto": "avviso di conclusione", "rubricato": "Avviso all'indagato della conclusione delle indagini"},
    {"evento": "perquisizione", "frase": "Il giorno 3 la polizia ha perquisito la sua abitazione senza un decreto",
     "istituto": "perquisizione", "rubricato": "perquisizione"},
    {"evento": "inventato", "frase": "Gamma ha confessato tutto", "istituto": "confessione", "rubricato": ""}]}
SECTIONS = {   # invented: what the index would give near each query, best first
    "notificato": [(("905", "c.p.p."), 0.81), (("2001", "c.c."), 0.80), (("906", "c.p.p."), 0.70),
                   (("907", "c.p.p."), 0.60), (("908", "c.p.p."), 0.50)],
    "perquisito": [(("950", "c.p.p."), 0.79), (("951", "c.p.p."), 0.65), (("640", "c.p."), 0.9)],
}
RERANK = {"905": 0.95, "906": 0.10, "907": 0.40, "908": 0.30, "950": 0.20, "951": 0.85}


class Done:
    """A reading already back (Pending's interface)."""
    seconds, error = 0.1, ""

    def __init__(self, raw):
        self.raw = raw

    def result(self):
        return self.raw


def _nearest(asked):
    def nearest(query, code, n):
        asked.append((query, code, n))
        key = "notificato" if "notificato" in query else "perquisito" if "perquisito" in query else ""
        return [{"ref": ref, "score": sc} for ref, sc in SECTIONS.get(key, [])]
    return nearest


def _fetch(refs):
    return [{"_article": tuple(r), "s": {"name": r[0], "plain_text": f"Testo inventato dell'art. {r[0]}"},
             "d": {"name": "Codice inventato"}} for r in refs]


def _score(query, docs):
    return [RERANK[d.rsplit("art. ", 1)[1]] for d in docs]


def _sentences():
    from src.rag import issue_records
    return issue_records.sentences(CASE)


@pytest.fixture
def ps_env(monkeypatch):
    logs = []
    monkeypatch.setattr("src.rag.verbose_logger.vlog", lambda e, d, *a, **k: logs.append((e, d)))
    monkeypatch.setenv("READ_PROCEDURAL", "true")
    monkeypatch.setenv("PROCEDURAL_SEARCH", "true")
    return logs


def test_p2_switches_off_by_default_need_read_procedural_and_are_documented(monkeypatch):
    assert RP.SEARCH_FLAG == "PROCEDURAL_SEARCH" and not RP.search_on()
    monkeypatch.setenv("PROCEDURAL_SEARCH", "true")
    assert not RP.search_on()                                       # without READ_PROCEDURAL: nothing
    monkeypatch.setenv("READ_PROCEDURAL", "true")
    assert RP.search_on() and RP.search_k() == 3 and RP.search_events() == 6
    for name in ("PROCEDURAL_SEARCH", "PROCEDURAL_SEARCH_K", "PROCEDURAL_SEARCH_EVENTS"):
        assert f"`{name}`" in FLAGS_MD


def test_p2_the_event_s_sentence_finds_its_article_and_only_the_code_s(ps_env):
    asked = []
    rows, log = RP.search_rows(Done(EVENTS), CASE, "penale", _sentences(), set(), _nearest(asked), _fetch, _score)
    labels = [f"{r['_article'][0]} {r['_article'][1]}" for r in rows]
    assert labels == ["951 c.p.p.", "950 c.p.p.", "905 c.p.p.", "907 c.p.p.", "908 c.p.p."]   # reranked, k 3
    assert all(r["_article"][1] == "c.p.p." for r in rows)          # 2001 c.c., 640 c.p.: never
    assert "2001 c.c." not in labels and "640 c.p." not in labels
    ev = {e["name"]: e for e in log["events"]}
    assert ev["avviso di conclusione"]["top"][0] == ["905 c.p.p.", 0.95]
    assert [t[0] for t in ev["perquisizione"]["top"]] == ["951 c.p.p.", "950 c.p.p."]
    assert ev["perquisizione"]["sentence"] == "S2" and ev["avviso di conclusione"]["sentence"] == "S3"
    assert [e["name"] for e in log["events"]] == ["perquisizione", "avviso di conclusione"]     # the text's order
    assert log["dropped_no_quote"] == ["inventato"] and len(asked) == 2                     # no quote: no search
    q = asked[0][0]
    assert q.startswith("Il giorno 3 la polizia ha perquisito") and q.endswith("perquisizione")
    row = rows[0]
    assert row["_first_read_channel"] == RP.SEARCH_CHANNEL and row["_read_procedural"] and row["_procedural_search"]
    assert ("procedural_search", log) in ps_env


def test_p2_the_caps_are_respected(ps_env, monkeypatch):
    monkeypatch.setenv("PROCEDURAL_SEARCH_K", "1")
    monkeypatch.setenv("PROCEDURAL_SEARCH_EVENTS", "1")
    asked = []
    rows, log = RP.search_rows(Done(EVENTS), CASE, "penale", _sentences(), set(), _nearest(asked), _fetch, _score)
    assert len(asked) == 1 and len(rows) == 1 and log["skipped"] == ["avviso di conclusione"]
    assert len(log["events"][0]["top"]) == 1


def test_p2_a_candidate_already_in_the_pool_is_not_added_again(ps_env):
    rows, log = RP.search_rows(Done(EVENTS), CASE, "penale", _sentences(), {("951", "c.p.p.")}, _nearest([]),
                               _fetch, _score)
    ev = next(e for e in log["events"] if e["name"] == "perquisizione")
    assert ev["top"][0][0] == "951 c.p.p." and ev["added"] == ["950 c.p.p."]


def test_p2_no_procedural_code_for_the_rito_no_search(ps_env):
    asked = []
    rows, log = RP.search_rows(Done(EVENTS), CASE, "tributario", _sentences(), set(), _nearest(asked), _fetch, _score)
    assert rows == [] and asked == [] and log["why"]


def test_p2_the_reranker_failing_keeps_the_vector_order(ps_env):
    def broken(query, docs):
        raise RuntimeError("giù")
    rows, log = RP.search_rows(Done(EVENTS), CASE, "penale", _sentences(), set(), _nearest([]), _fetch, broken)
    ev = next(e for e in log["events"] if e["name"] == "avviso di conclusione")
    assert ev["by"] == "vettore" and [t[0] for t in ev["top"]] == ["905 c.p.p.", "906 c.p.p.", "907 c.p.p."]


def test_p2_off_the_title_resolution_as_35(monkeypatch):
    monkeypatch.setenv("READ_PROCEDURAL", "true")
    seen = []

    def search(insts, codes):
        seen.append(([i["name"] for i in insts], codes))
        return [], {}
    rows, log = RP.pool_rows(Done(EVENTS), CASE, "penale", search)
    assert seen and seen[0][1] == ["c.p.p."] and "events" in log and isinstance(log["events"], int)


# --- part 3: repairs (synthetic acts, names and requests) -------------------------------------------------------------

from src.rag import stage_title as ST, render_computed as RC, intake as IN, opinion_writer as OW  # noqa: E402
from src.rag import followup as FU, interactive_flow as IF  # noqa: E402

SCAN = """PROCURA DELLA REPUBBLICA PRESSO IL TRIBUNALE DI ALFAVILLE
NOMINA DEL DIFENSORE DI FIDUCIA E FACOLTA' DELL'INDAGATO
- ar1. 96 c.p.p. -
AVVISO ALL'INDAGATO DELLA CONCLUSIONE DELLE INDAGINI PRELIMINARI
- a1t. 415 bis c.p.p.-
Il pubblico ministero, visti gli atti del procedimento nei confronti di Gamma Rossi,
nato a Betaville, procede come segue.
L'interessato ha diritto di essere assistito da un difensore anche nella fase di
esecuzione della pena e di nominare un interprete."""


def _penal(titles=()):
    return {"family": "penale", "rito": "penale", "stage": "indagini", "stage_reading": {"titles": list(titles)}}


def test_3a_the_notice_block_only_with_its_title_or_a_stated_notice():
    assert RC.when_met(_penal(["415-bis c.p.p."]), "Caso inventato.") == ["Avviso di conclusione delle indagini"]
    assert RC.when_met(_penal(["369-bis c.p.p."]), "Alfa è indagato per un fatto inventato.") == []
    for told in ("Il 3 marzo è stato notificato al sig. Alfa l'avviso di conclusione delle indagini.",
                 "L'avviso di conclusione delle indagini preliminari è stato ricevuto da Alfa il 3 marzo.",
                 "Ad Alfa è stato notificato l'avviso ex art. 415 bis c.p.p."):
        assert RC.when_met(_penal(), told) == ["Avviso di conclusione delle indagini"], told
    for not_told in ("Alfa è indagato per un fatto inventato e la polizia lo ha sentito.",
                     "Se sarà notificato l'avviso di conclusione delle indagini, l'indagato potrà difendersi.",
                     "L'indagato ha diritto di ricevere l'avviso di conclusione delle indagini."):
        assert RC.when_met(_penal(), not_told) == [], not_told


def test_3a_stage_blocks_prints_a_when_block_only_when_met(monkeypatch):
    monkeypatch.setenv("STAGE_FROM_TITLE", "true")
    base = {"family": "penale", "rito": "penale", "stage": "indagini", "role": "imputato", "entry": {}}
    titles = lambda p: [t for t, _ in RC.stage_blocks(p)]                        # noqa: E731
    assert "Avviso di conclusione delle indagini" not in titles({**base, "stage_reading": {"when_met": []}})
    assert "Avviso di conclusione delle indagini" in titles(
        {**base, "stage_reading": {"when_met": ["Avviso di conclusione delle indagini"]}})


def test_3b_the_scanned_title_with_its_reference_on_the_next_line_and_several_titles():
    found = ST.titles(SCAN)
    assert [t["article"] for t in found] == ["96 c.p.p.", "415-bis c.p.p."]       # every title, logged
    assert found[0]["stage"] == "" and found[1]["stage"] == "indagini"
    assert ST.title(SCAN)["article"] == "415-bis c.p.p."                         # the first that maps to a stage
    assert ST.titles("Alfa è indagato.\nIl pm procede (art. 415 bis c.p.p.).") == []     # prose is no title


def test_3b_a_rights_sentence_broken_over_lines_sets_no_stage(monkeypatch):
    kept, removed = ST.stated(SCAN)
    assert any(s.startswith("L'interessato ha diritto") and s.endswith("interprete.") for s in removed)
    assert "esecuzione della pena" not in kept
    monkeypatch.setenv("STAGE_FROM_TITLE", "true")
    assert IN.stage_rule(SCAN)[0] == "indagini"
    assert ST.unwrapped("Il fatto avvenne a\nBetaville.\nPoi Alfa partì.") == "Il fatto avvenne a Betaville.\nPoi Alfa partì."


def _framed(monkeypatch, role="imputato", rito=None):
    from src.rag import case_frame
    monkeypatch.setattr(case_frame, "bound", lambda state, field, posture=None: {"ruolo": role, "rito": rito}.get(field))


def test_3c_a_verified_role_settles_the_side_when_the_rule_reads_its_rito(monkeypatch):
    _framed(monkeypatch)
    text = ("Alfa Rossi è imputato nel procedimento penale davanti al Tribunale di Betaville per il reato di truffa "
            "(art. 640 c.p.).")
    state = {"frame_matters": [{"matter": "civile"}], "posture": {"family": "civile"}, "text": text, "request": ""}
    cs = FU.settle_side(state, lambda s: "imputato")
    assert cs["role"] == "imputato" and cs["by_role"]["rito_from"]["rule"] == "penale"


def test_3c_no_rito_of_the_role_no_settling(monkeypatch):
    _framed(monkeypatch)
    text = "Alfa Rossi ha comprato un'auto usata dalla Beta S.r.l. e il motore si è rotto dopo un mese."
    state = {"frame_matters": [{"matter": "civile"}], "posture": {"family": "civile"}, "text": text, "request": ""}
    cs = FU.settle_side(state, lambda s: "imputato")
    assert cs["role"] == "" and cs["unfit"] == "imputato"
    # 79.19.40.38 (3b): the frame's rito no longer binds alone -- the posture's penal family settles the verified role
    _framed(monkeypatch, rito="civile")
    state = {"frame_matters": [{"matter": "civile"}], "posture": {"family": "penale"}, "text": "", "request": ""}
    assert FU.settle_side(state, lambda s: "imputato")["role"] == "imputato"


READER_FORMS = [
    ("Sei l'avvocato di Alfa Rossi. Redigi un parere.", "Alfa Rossi"),
    ("Sei l'avvocato dell'indagato Beta Bianchi: valuta la sua posizione.", "Beta Bianchi"),
    ("Sei il difensore di fiducia di Gamma Verdi.", "Gamma Verdi"),
    ("Agisci come difensore di Delta Neri e scrivi un parere.", "Delta Neri"),
    ("Agisci in qualità di legale della società Alfa S.r.l.", "Alfa S.r.l."),
    ("Immedesimati nel difensore di Epsilon Gialli.", "Epsilon Gialli"),
    ("Fai l'avvocato di Zeta Viola.", "Zeta Viola"),
    ("Ti chiedo di essere il difensore di Eta Blu.", "Eta Blu"),
    ("Svolgi il ruolo di avvocato di Theta Rosa.", "Theta Rosa"),
    ("Assumi il ruolo di difensore dell'imputato Iota Grigi.", "Iota Grigi"),
    ("Rappresenta Kappa Neri in giudizio.", "Kappa Neri"),
    ("Tu sei l'avvocato del sig. Mu Azzurri.", "Mu Azzurri"),
    ("Ricopri il ruolo di legale di Xi Rossi.", "Xi Rossi"),
    ("Vesti i panni del difensore di Omicron Bianchi.", "Omicron Bianchi"),
    ("Nel ruolo di avvocato di Pi Neri, prepara un parere.", "Pi Neri"),
    ("Sei il legale incaricato da Rho Verdi.", "Rho Verdi"),
    ("Immagina di essere l'avvocato di Tau Rossi.", "Tau Rossi"),
    ("In veste di difensore di Ypsilon Blu, analizza il caso.", "Ypsilon Blu"),
]


@pytest.mark.parametrize("request_text,client", READER_FORMS)
def test_3d_whose_lawyer_the_request_says_is_the_client(request_text, client):
    assert IF.stated(request_text)["client"] == client


def test_3d_a_lawyer_in_the_narrative_is_no_reader():
    for text in ("Il legale di Tizio Rossi ha inviato una diffida.",
                 "L'avvocato della controparte Beta Neri ha scritto ieri.",
                 "Rappresenta un problema serio.",
                 "Il difensore dell'imputato Alfa Verdi ha chiesto un rinvio."):
        assert IF.reader_lawyer_of(text) == {} and IF.stated(text)["client"] == "", text


def test_3d_the_question_is_not_asked_and_the_request_wins_over_the_frame(monkeypatch, tmp_path):
    monkeypatch.setenv("THESIS_LOG_DIR", str(tmp_path / "logs"))
    said = IF.stated("Sei l'avvocato di Alfa Rossi. Redigi un parere.")
    assert said["told"]
    state = {"analysis": {"facts": {"parties": [{"name": "Alfa Rossi", "role": "indagato"},
                                                {"name": "Beta Neri", "role": "persona offesa"}]}},
             "questions": [{"id": "parte_assistita"}, {"id": "altro"}]}
    IF.apply_stated(state, said)
    assert [q["id"] for q in state["questions"]] == ["altro"] and state["answered"]["parte_assistita"] == "Alfa Rossi"
    from src.rag import case_frame
    monkeypatch.setattr(case_frame, "bound", lambda s, f, posture=None: "Beta Neri" if f == "cliente" else None)
    assert IF.bound_said({}, said)["client"] == "Alfa Rossi"                    # told by the request: by rule
    assert IF.bound_said({}, IF.stated("Il cliente è Alfa Rossi."))["client"] == "Beta Neri"     # as before


def test_3d_a_lawyer_is_never_an_option():
    kept, out = IF.counsel_parties(
        ["Alfa Rossi", "Avv. Gamma Bianchi", "Delta Verdi", "Epsilon Neri"],
        [{"name": "Delta Verdi", "role": "difensore della persona offesa"},
         {"name": "Epsilon Neri", "role": "legale rappresentante della Beta S.r.l."}])
    assert kept == ["Alfa Rossi", "Epsilon Neri"]                                # a company's representative stays
    assert [o["name"] for o in out] == ["Avv. Gamma Bianchi", "Delta Verdi"]


def test_3e_a_sentence_whose_subject_went_is_dropped():
    for draft in ("Premessa. Cass. n. 1/2020 ha chiarito che il termine decorre dalla notifica. Altro.",
                  "Premessa. Cass. pen., Sez. V, n. 99999/2024 afferma che il fatto sussiste. Altro."):
        text, log = OW.checks(draft, [], "", None)
        assert text == "Premessa. Altro." and log["unbounded_removed"][0]["why"] == OW.SUBJECT_GONE
    assert not OW.subject_gone("Il termine decorre dalla notifica (Cass. n. 1/2020).", "Il termine decorre dalla notifica.")
    assert not OW.subject_gone("Ha chiarito che (Cass. n. 1/2020) il termine decorre.", "Ha chiarito che il termine decorre.")


def test_3e_a_hollow_list_item_goes():
    text, log = OW.checks("Premessa.\n\n- Art.\n- La regola generale si applica.", [], "", None)
    assert text == "Premessa.\n\n- La regola generale si applica." and log["empty_point_removed"] == ["- Art."]
    text, log = OW.checks("Premessa.\n\n1. Art.\n2. La regola.\n3. Altra regola.", [], "", None)
    assert text == "Premessa.\n\n1. La regola.\n2. Altra regola."
    text, _ = OW.checks("Premessa.\n\n- La regola. Art. 3 della legge.", [], "", None)
    assert text == "Premessa.\n\n- La regola. Art. 3 della legge."              # an item with content stays


def _possession(asset, use):
    return {"parties": [{"name": "Alfa Rossi", "role": "cliente"}, {"name": "Beta Neri", "role": "vicino"}],
            "possession": [{"who": "il cliente Alfa Rossi", "asset": asset, "use": use, "since": "", "how": ""}]}


def test_3f_the_way_question_only_when_a_way_is_used(monkeypatch, tmp_path):
    monkeypatch.setenv("THESIS_LOG_DIR", str(tmp_path / "logs"))
    logged = []
    monkeypatch.setattr(IF, "_log", lambda e, d, *a, **k: logged.append((e, d)))
    for asset, use in (("la casa", "vi abita"), ("il campo", "lo coltiva"), ("l'auto", "la guida")):
        assert IF._family_questions("possesso_inizio", _possession(asset, use), {}) == [], asset
    assert [d["why"] for e, d in logged if e == "question_not_asked"] == ["nessun passaggio"] * 3
    asked = IF._family_questions("possesso_inizio", _possession("il sentiero", "passaggio a piedi"), {})
    assert [q["template"] for q in asked] == ["possesso_inizio"]
