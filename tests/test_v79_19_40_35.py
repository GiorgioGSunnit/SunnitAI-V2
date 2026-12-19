"""79.19.40.35: parts 1, 2, 4, 5, 6 and 7 (part 8 in test_v79_19_40_35_defects.py). Synthetic notes, sentences,
documents and invented article numbers throughout; no model, no graph."""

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

from src.rag import distinction_notes as DN  # noqa: E402
from src.rag import line_step as L  # noqa: E402

FLAGS_MD = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
COPY_MD = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")


# --- part 1: NOTES_FACTS_FIRST ----------------------------------------------------------------------------------------

NOTES = [
    {"id": "alfa", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Alfa",
     "groups": [["901 c.c."]], "fetch": ["911 c.c."], "text": "Testo inventato della nota alfa."},
    {"id": "gamma", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Gamma",
     "groups": [["905 c.c."]], "fetch": ["915 c.c."], "lead": ["916 c.c."], "text": "Testo inventato della nota gamma."},
    {"id": "zeta", "status": "draft", "rito": ["penale"], "min_groups": 1, "title": "Zeta",
     "groups": [["907 c.p."]], "fetch": ["917 c.p."], "text": "Testo inventato della nota zeta."},
]
SENTENCES = [{"id": "S1", "text": "Alfa ha consegnato un bene a Beta perché lo custodisse.", "source": "messaggio"}]


@pytest.fixture
def notes(monkeypatch):
    monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in NOTES])
    monkeypatch.setattr(DN, "case_rito", lambda state: "civile")
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    return NOTES


def _model(monkeypatch, reply):
    seen = []

    def call(messages, max_tokens):
        seen.append(messages[1].content)
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(DN, "_facts_call", call)
    return seen


def _logs(monkeypatch):
    got = []
    monkeypatch.setattr(DN, "_log", lambda event, data: got.append((event, data)))
    return got


def _norm(article, fit="si"):
    return {"article": article, "rubrica": f"Rubrica {article}", "text": f"Testo dell'art. {article}.", "elements": [],
            "periods": [], "fit": fit, "remedy": False}


def _inp(fetched=()):
    arts = ["901 c.c.", *fetched]
    return {"frame": {}, "norms": [_norm(a) for a in arts], "graded": [{"article": a, "grade": 3} for a in arts],
            "places": {}, "settled_charge": "", "institution_claim": {}, "contract_type": {},
            "sentences": SENTENCES, "questions": [], "side": "attore", "claimant": True, "charge": ""}


def _state():
    return {"sentences": [dict(s) for s in SENTENCES], "records": {"901 c.c.": {"grade": 3}}}


BOTH_YES = ('[{"id": "N1", "riguarda": "no", "frase": null}, {"id": "N2", "riguarda": "sì", "frase": "S1"}]')


def test_part1_switch_off_by_default_and_documented(monkeypatch):
    assert DN.FACTS_FIRST_FLAG == "NOTES_FACTS_FIRST" and not DN.facts_first_on()
    monkeypatch.setenv("NOTES_FACTS_FIRST", "true")
    assert not DN.facts_first_on()                     # NOTE_FACTS_CHECK off: it does nothing
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    assert DN.facts_first_on()
    assert "`NOTES_FACTS_FIRST`" in FLAGS_MD


def test_part1_a_note_with_no_group_judged_yes_is_fetched_and_applied(notes, monkeypatch):
    monkeypatch.setenv("NOTES_FACTS_FIRST", "true")
    seen = _model(monkeypatch, BOTH_YES)
    logs = _logs(monkeypatch)
    state = _state()
    assert DN.prefetch(state, []) == ["915 c.c.", "916 c.c."]       # gamma's «fetch» and «lead», alfa refused
    assert len(seen) == 1 and "[N1] «Alfa»" in seen[0] and "[N2] «Gamma»" in seen[0] and "Zeta" not in seen[0]
    facts = next(d for e, d in logs if e == DN.FACTS_EVENT)
    assert facts["judged_without_groups"] == ["gamma"] and facts["yes_without_groups"] == ["gamma"]
    inp = _inp(("915 c.c.", "916 c.c."))
    out = DN.apply(state, inp)
    assert out["applied"] == ["gamma"] and out["by"] == {"gamma": "facts_first"}
    assert out["groups"] == {"alfa": 1, "gamma": 0}                  # still counted and logged
    assert out["candidates"] == ["915 c.c."] and inp["distinction"]["lead"] == ["916 c.c."]
    assert len(seen) == 1                                             # apply reads the same answers
    cands, _ = L.line_candidates(inp)
    assert any(c["article"] == "916 c.c." and c.get("note_lead") for c in cands)


def test_part1_judged_no_is_skipped_and_nothing_is_fetched(notes, monkeypatch):
    monkeypatch.setenv("NOTES_FACTS_FIRST", "true")
    _model(monkeypatch, '[{"id": "N1", "riguarda": "sì", "frase": "S1"}, {"id": "N2", "riguarda": "no"}]')
    state = _state()
    assert DN.prefetch(state, []) == ["911 c.c."]
    out = DN.apply(state, _inp())
    assert out["applied"] == ["alfa"] and out["by"] == {"alfa": "groups"}
    assert out["why"]["gamma"] == "controllo dei fatti: no"


def test_part1_a_note_of_another_rito_is_not_judged(notes, monkeypatch):
    monkeypatch.setenv("NOTES_FACTS_FIRST", "true")
    seen = _model(monkeypatch, BOTH_YES)
    DN.prefetch(_state(), [])
    assert "Zeta" not in seen[0]
    out = DN.apply(_state(), _inp())
    assert out["why"]["zeta"].startswith("rito del caso")


@pytest.mark.parametrize("reply,why", [(RuntimeError("down"), "chiamata fallita"), ("non è un JSON", "risposta non leggibile")])
def test_part1_a_failed_call_falls_back_to_34(notes, monkeypatch, reply, why):
    monkeypatch.setenv("NOTES_FACTS_FIRST", "true")
    _model(monkeypatch, reply)
    logs = _logs(monkeypatch)
    state = _state()
    assert DN.prefetch(state, []) == []
    out = DN.apply(state, _inp())
    assert out["applied"] == [] and out["why"]["gamma"] == "0 gruppi di 1"      # 79.19.40.34's reason
    assert out["facts_first_fallback"] == why
    assert any(e == DN.FACTS_FIRST_EVENT and d["fallback"] == why for e, d in logs)


def test_part1_switch_off_is_34(notes, monkeypatch):
    seen = _model(monkeypatch, BOTH_YES)
    state = _state()
    DN.prefetch(state, [])
    assert "[N2]" not in seen[0]                                     # only the note that fits by its groups judged
    out = DN.apply(state, _inp(("915 c.c.", "916 c.c.")))
    assert "by" not in out and out["why"]["gamma"] == "0 gruppi di 1"
    assert out["applied"] == []                                      # alfa answered «no» (N1)


# --- part 2: READ_PROCEDURAL -------------------------------------------------------------------------------------------

from src.rag import read_procedural as RP  # noqa: E402

CASE = ("Alfa è stato sentito dalla polizia come persona informata sui fatti. Poi è stato iscritto come indagato. "
        "Nessun avviso gli è stato dato prima dell'atto.")


class _Done:
    def __init__(self, reply, seconds=0.1, error=""):
        self.reply, self.seconds, self.error = reply, seconds, error

    def result(self):
        return self.reply


def _event(quote, institute="Dichiarazioni indizianti", rubricated="Dichiarazioni indizianti"):
    return {"evento": "sentito come testimone poi indagato", "frase": quote, "istituto": institute,
            "rubricato": rubricated}


def _search(rows):
    seen = []

    def search(insts, codes):
        seen.append((insts, codes))
        return rows, {}
    return search, seen


def _row(num, code, inst="Dichiarazioni indizianti"):
    return {"_article": (num, code), "_first_read": inst, "_first_read_code": code, "_first_read_channel": "rubrica"}


def test_part2_switch_off_by_default_and_documented(monkeypatch):
    assert RP.FLAG == "READ_PROCEDURAL" and not RP.enabled() and RP.start(CASE) is None
    assert "read_procedural" in __import__("src.rag.reading_store", fromlist=["x"]).STEPS
    assert "`READ_PROCEDURAL`" in FLAGS_MD and "`read_procedural.SYSTEM`" in COPY_MD
    assert not __import__("re").search(r"\bart(?:t)?\.\s*\d|\b\d+\s*c\.p", RP.SYSTEM)     # names no article


def test_part2_a_verified_event_resolved_by_title_enters_the_pool(monkeypatch):
    logs = []
    monkeypatch.setattr(RP, "_log", logs.append)
    search, seen = _search([_row("9063", "c.p.p.")])
    rows, log = RP.pool_rows(_Done({"eventi": [_event("Poi è stato iscritto come indagato.")]}), CASE, "penale", search)
    assert [r["_article"] for r in rows] == [("9063", "c.p.p.")] and rows[0]["_read_procedural"]
    assert seen[0][1] == ["c.p.p."] and seen[0][0][0]["rubricated"] == "Dichiarazioni indizianti"
    assert log["resolved"] == {"Dichiarazioni indizianti": ["9063 c.p.p."]} and log["unresolved"] == []
    assert set(logs[0]) >= {"events", "institutes", "resolved", "unresolved", "dropped_no_quote", "seconds"}
    must, pool = [], [{"_article": ("9001", "c.p.")}]
    added = RP.merged(pool, rows, must)
    assert added == rows and must == ["9063 c.p.p."]
    must = []
    again = RP.merged([{"_article": ("9063", "c.p.p.")}], rows, must)       # already a candidate: tagged, not added
    assert again == [] and must == ["9063 c.p.p."]


def test_part2_no_verified_quote_is_dropped(monkeypatch):
    monkeypatch.setattr(RP, "_log", lambda d: None)
    search, seen = _search([_row("9063", "c.p.p.")])
    rows, log = RP.pool_rows(_Done({"eventi": [_event("Alfa ha confessato tutto al giudice in udienza.")]}), CASE,
                             "penale", search)
    assert rows == [] and seen == [] and log["dropped_no_quote"] == ["sentito come testimone poi indagato"]


def test_part2_an_institute_not_resolvable_is_logged_unresolved(monkeypatch):
    monkeypatch.setattr(RP, "_log", lambda d: None)
    search, _ = _search([])
    rows, log = RP.pool_rows(_Done({"eventi": [_event("Nessun avviso gli è stato dato prima dell'atto.",
                                                      "Avviso omesso", "")]}), CASE, "penale", search)
    assert rows == [] and log["unresolved"] == ["Avviso omesso"]


def test_part2_an_article_outside_the_rito_s_procedural_code_is_not_added(monkeypatch):
    monkeypatch.setattr(RP, "_log", lambda d: None)
    search, _ = _search([_row("9063", "c.p."), _row("9064", "c.p.c.")])
    rows, log = RP.pool_rows(_Done({"eventi": [_event("Poi è stato iscritto come indagato.")]}), CASE, "penale", search)
    assert rows == [] and log["not_added"] == ["9063 c.p.", "9064 c.p.c."]
    rows, log = RP.pool_rows(_Done({"eventi": [_event("Poi è stato iscritto come indagato.")]}), CASE, "", search)
    assert rows == [] and log["why"] == "nessun codice di procedura per il rito"


def test_part2_the_call_is_a_reading_store_step_a_hit_makes_no_call(monkeypatch, tmp_path):
    import time
    from src.rag import answer_log, reading_store as RS, defensive_generation as dg
    monkeypatch.setenv("READING_STORE", "true")
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    monkeypatch.setattr(RS, "version", lambda: "79.19.40.35+test")
    calls = []
    monkeypatch.setattr(dg, "_chat_json", lambda messages, **k: calls.append(messages) or {"eventi": []})
    token = answer_log.SID.set(f"t35-{time.time_ns()}")
    try:
        RS.open(CASE, True)
        bare = lambda raw: {k: v for k, v in raw.items() if k != RP.SENTENCES_KEY}     # 79.19.40.38 (2b)  # noqa: E731
        assert bare(RP.call(CASE)) == {"eventi": []} and len(calls) == 1
        assert calls[0][0].content == RP.SYSTEM
        RS.finish()
        RS.open(CASE, True)
        assert bare(RP.call(CASE)) == {"eventi": []} and len(calls) == 1    # stored: no call
        RS.finish()
    finally:
        RS.end()
        answer_log.SID.reset(token)


def test_part2_the_pending_call_runs_beside_and_off_makes_none(monkeypatch):
    monkeypatch.setenv("READ_PROCEDURAL", "true")
    p = RP.start(CASE, "", caller=lambda t, r: {"eventi": [_event("Poi è stato iscritto come indagato.")]})
    assert p.result()["eventi"] and p.seconds is not None
    failing = RP.start(CASE, "", caller=lambda t, r: (_ for _ in ()).throw(RuntimeError("giù")))
    assert failing.result() == {} and failing.error.startswith("RuntimeError")


# --- part 4: CHARGE_NUMBERS_CHECK -------------------------------------------------------------------------------------

from src.rag import case_frame as CF  # noqa: E402

SCAN = ("UFFICIO INVENTATO\nAvviso. Si procede nei confronti di Alfa per il reato di cui agli a1t. 9 12 e 908 del "
        "D.Lgs. 4 1/2031 per avere emesso fattuve per operazioni inesistenti.\nAltro paragrafo senza numeri.")
# 79.19.40.39 (part 3a): a quote with the scan's damage only now passes the quote check by similarity
# (test_v79_19_40_39); the numbers path is for a quote whose wording is not the text's -- the reply's paraphrase here
CHARGE = {"articolo": "912 d.lgs. 41/2031",
          "frase": "«per il reato di cui agli artt. 912 e 908 del D.Lgs. 41/2031 per aver fatturato operazioni mai "
                   "avvenute nella realtà»",
          "descrizione": "emissione di fatture per operazioni inesistenti"}


def _frame(text, charge=CHARGE):
    return CF.verify({"addebito_o_domanda": [dict(charge)]}, text)


def test_part4_switch_off_by_default_and_documented():
    assert CF.CHARGE_NUMBERS_FLAG == "CHARGE_NUMBERS_CHECK" and not CF.charge_numbers_on()
    assert "`CHARGE_NUMBERS_CHECK`" in FLAGS_MD


def test_part4_scan_noise_kept_with_its_articles_wording_not_passed_on(monkeypatch):
    monkeypatch.setenv("CHARGE_NUMBERS_CHECK", "true")
    logs = []
    monkeypatch.setattr(CF, "_log", lambda e, d: logs.append((e, d)))
    out = _frame(SCAN)
    got = out["frame"]["addebiti"]
    assert [g["articolo"] for g in got] == ["912 d.lgs. 41/2031", "908 D.Lgs. 41/2031"]   # each as the reply wrote it
    assert all(g["wording_unverified"] for g in got)
    assert all(g["descrizione"] == "" for g in got)                     # «fatture»: not the text's word
    assert all("fatture" not in g["frase"] and "a1t. 9 12" in g["frase"] for g in got)   # the document's own words
    assert out["frame"]["addebito_o_domanda"]["articolo"] == "912 d.lgs. 41/2031"
    unverified = next(d for e, d in logs if e == "case_frame_unverified")
    assert unverified["numbers_ok"] is True and unverified["reason"].startswith("citazione non nel testo")
    kept = next(d for e, d in logs if e == "charge_numbers_kept")
    assert kept == {"articles": ["912 d.lgs. 41/2031", "908 D.Lgs. 41/2031"], "law": ["d.lgs. 41/2031"],
                    "wording_unverified": True}


def test_part4_a_number_not_after_art_is_not_verified(monkeypatch):
    monkeypatch.setenv("CHARGE_NUMBERS_CHECK", "true")
    text = "Avviso. Alfa ha versato 912 euro e 908 euro ai sensi del D.Lgs. 4 1/2031 con fattuve."
    out = _frame(text)
    assert not out["frame"].get("addebiti") and out["log"][-1]["numbers_ok"] is False


def test_part4_the_law_not_named_nearby_is_not_verified(monkeypatch):
    monkeypatch.setenv("CHARGE_NUMBERS_CHECK", "true")
    text = ("Avviso. Si procede per il reato di cui agli a1t. 9 12 e 908 per avere emesso fattuve.\n"
            + "Testo di riempimento senza alcun numero. " * 8 + "\nRichiamato il D.Lgs. 4 1/2031.")
    assert not _frame(text)["frame"].get("addebiti")


def test_part4_a_number_of_another_law_is_not_verified(monkeypatch):
    monkeypatch.setenv("CHARGE_NUMBERS_CHECK", "true")
    text = SCAN.replace("4 1/2031", "4 2/2031")
    assert not _frame(text)["frame"].get("addebiti")


def test_part4_clean_text_as_today(monkeypatch):
    clean = ("Avviso. Si procede per il reato di cui agli artt. 912 e 908 del D.Lgs. 41/2031 per avere emesso fatture "
             "per operazioni inesistenti.")
    charge = {**CHARGE, "frase": "«per il reato di cui agli artt. 912 e 908 del D.Lgs. 41/2031»"}
    off = _frame(clean, charge)["frame"]["addebiti"]
    monkeypatch.setenv("CHARGE_NUMBERS_CHECK", "true")
    on = _frame(clean, charge)["frame"]["addebiti"]
    assert on == off and len(on) == 1 and "wording_unverified" not in on[0]


def test_part4_switch_off_drops_the_scanned_charge():
    out = _frame(SCAN)
    assert not out["frame"].get("addebiti") and "numbers_ok" not in out["log"][-1]


def test_part4_marks_by_rule():
    assert [n for n, _, _ in CF.marked_numbers("artt. 5, 6 e 7-bis; arl. 1 0; articolo 9; parte 12")] == \
        ["5", "6", "7bis", "10", "9"]


# --- part 5: STAGE_FROM_TITLE -----------------------------------------------------------------------------------------

from src.rag import intake as IN  # noqa: E402
from src.rag import posture as PO  # noqa: E402
from src.rag import render_computed as RC  # noqa: E402
from src.rag import stage_title as ST  # noqa: E402

ACT = ("UFFICIO INVENTATO DI ALFA\n"
       "AVVISO ALL'INDAGATO DELLA CONCLUSIONE DELLE INDAGINI (a1t. 41 5-bis c.p.p.)\n"
       "Si comunica a Beta che le indagini nei suoi confronti sono concluse.\n"
       "Beta ha diritto di chiedere l'esecuzione della pena in forma alternativa in caso di condanna.\n"
       "Qualora sia pronunciata sentenza di condanna passata in giudicato, potrà essere emesso ordine di esecuzione.")


def test_part5_switch_off_by_default_and_documented():
    assert ST.FLAG == "STAGE_FROM_TITLE" and not ST.enabled()
    assert "`STAGE_FROM_TITLE`" in FLAGS_MD and "`data/stage_by_unit[c.p.p./" in COPY_MD
    rows = json.loads((ROOT / "data" / "stage_by_unit.json").read_text(encoding="utf-8"))["codes"]
    assert all(r["status"] == "bozza" for code in rows.values() for r in code)


def test_part5_the_title_gives_the_stage_and_the_rights_list_is_ignored(monkeypatch):
    monkeypatch.setenv("STAGE_FROM_TITLE", "true")
    got = ST.title(ACT)
    assert got["article"] == "415-bis c.p.p." and got["stage"] == "indagini"
    assert IN.stage_rule(ACT)[0] != "esecuzione"                         # the general sentences set nothing
    assert IN.prior_decisions(ACT) == []
    stage, reading = PO.stage_reading({}, ACT, "esecuzione")
    assert stage == "indagini" and reading["from"] == "title" and reading["title_article"] == "415-bis c.p.p."
    assert "esecuzione della pena" in reading["ignored"] and any(w.startswith("condann") for w in reading["ignored"])


def test_part5_switch_off_reads_the_words_as_34():
    assert IN.stage_rule(ACT)[0] == "esecuzione"
    assert any(d["outcome"] == "condanna" for d in IN.prior_decisions(ACT))


def test_part5_a_sentence_stating_a_decision_sets_it(monkeypatch):
    monkeypatch.setenv("STAGE_FROM_TITLE", "true")
    text = "Il Tribunale di Alfa con sentenza del 3 marzo 2030 ha condannato Beta. Beta può impugnarla."
    assert [d["outcome"] for d in IN.prior_decisions(text)] == ["condanna"]
    assert ST.title(text) is None
    stage, reading = PO.stage_reading({}, text, "impugnazione")
    assert stage == "impugnazione" and reading["from"] == "sentence"


def test_part5_no_title_today_s_reading_with_rule_2(monkeypatch):
    monkeypatch.setenv("STAGE_FROM_TITLE", "true")
    text = "Alfa è indagato per furto. In caso di condanna potrà chiedere l'affidamento in prova."
    assert IN.stage_rule(text)[0] == "indagini"
    assert ST.ignored(text) and "affidamento in prova" in ST.ignored(text)


def test_part5_the_stage_s_rows_are_printed_and_the_draft_row_needs_the_switch(monkeypatch):
    posture = {"rito": "penale", "family": "penale", "role": "imputato", "stage": "indagini", "entry": {},
               # 79.19.40.36 (3a): the block is printed only when its condition holds (render_computed.when_met)
               "stage_reading": {"when_met": ["Avviso di conclusione delle indagini"]}}
    titles = lambda: [t for t, _ in RC.stage_blocks(posture)]
    assert "Avviso di conclusione delle indagini" not in titles()
    monkeypatch.setenv("STAGE_FROM_TITLE", "true")
    assert "Avviso di conclusione delle indagini" in titles()
    body = dict(RC.stage_blocks(posture))["Avviso di conclusione delle indagini"]
    assert "415-bis" in body


# --- part 6: RULINGS_SUCCESSION ---------------------------------------------------------------------------------------

import test_v78 as T78  # noqa: E402
from src.rag import rulings as RU  # noqa: E402

SUCC = [{"old": {"article": "9584", "law": "c.p."}, "new": {"article": "584", "law": "c.p."}, "status": "draft"}]


class _Session(T78.Session):
    """The v78 graph plus the old article's rulings, read by its law's name (FETCH_BY_NAME_QUERY)."""

    def __init__(self, by_article, by_name, texts):
        super().__init__(by_article, texts)
        self.by_name = by_name

    def run(self, query, **kw):
        if query == RU.FETCH_BY_NAME_QUERY:
            self.queries.append(query)
            rows = self.by_name.get((kw["law"], kw["num"]), [])

            class R:
                def data(self_inner):
                    return rows
            return R()
        return super().run(query, **kw)


def _succ_build(monkeypatch, rows=SUCC):
    monkeypatch.setattr(RU, "successions", lambda: [dict(r) for r in rows])
    own = [T78._ruling(1, when="2025-06-01"), T78._ruling(3, section="U0", when="2024-01-01"),
           T78._ruling(4, when="2025-09-01")]
    old = [T78._ruling(7, when="2026-01-01"), T78._ruling(8, section="U0", when="2019-01-01")]
    session = _Session({("CP", "584"): own}, {("Codice Penale", "9584"): old},
                       {f"S{i}": T78.TEXT for i in range(1, 9)})
    record = RU.build(T78._ctx(), T78.ROWS, session, call=T78._call(T78._all_for(6, pertinenza=1)))
    return record, session


def test_part6_switch_off_by_default_and_documented():
    assert RU.SUCCESSION_FLAG == "RULINGS_SUCCESSION" and not RU.succession_on()
    assert json.loads((ROOT / "data" / "article_succession.json").read_text(encoding="utf-8"))["rows"] == []
    assert "`RULINGS_SUCCESSION`" in FLAGS_MD and "`rulings.SUCCESSION_LINE`" in COPY_MD
    assert (ROOT / "scripts" / "succession_report.py").exists()


def test_part6_the_old_article_s_rulings_join_after_the_own_marked(monkeypatch):
    monkeypatch.setenv("RULINGS_LINE_FIXED", "true")
    monkeypatch.setenv("RULINGS_SUCCESSION", "true")
    logs = []
    monkeypatch.setattr(RU, "_log", lambda e, d, *a: logs.append((e, d)))
    record, session = _succ_build(monkeypatch)
    got = RU.line_fixed_set(record, "584 c.p.", lambda a, b: a == b)
    assert [e["id"] for e in got["handed"]] == ["R3", "R4", "R1", "R8", "R7"]    # own in order, then the old in order
    old = [e for e in got["handed"] if e.get("succession")]
    assert [e["id"] for e in old] == ["R8", "R7"]
    assert old[0]["succession"] == {"old": "9584 c.p.", "new": "584 c.p.", "status": "draft"}
    line = RU.SUCCESSION_LINE.format(old="9584 c.p.", new="584 c.p.")
    assert RU.line_passage(old[0]).startswith(line)
    assert not RU.line_passage(got["handed"][0]).startswith("(Pronuncia")
    entry = next(d for e, d in logs if e == RU.SUCCESSION_EVENT)
    assert entry == {"article": "584 c.p.", "old": "9584 c.p.", "own": 3, "added": 2, "status": "draft"}


def test_part6_the_old_passage_is_what_the_writer_gets_and_what_is_printed(monkeypatch):
    monkeypatch.setenv("RULINGS_LINE_FIXED", "true")
    monkeypatch.setenv("RULINGS_SUCCESSION", "true")
    record, _ = _succ_build(monkeypatch)
    entry = next(e for e in record["line_pool"]["584 c.p."] if e.get("succession"))
    printed, _, _ = RU.line_printed(record, {"584 c.p.": RU.line_fixed_set(record, "584 c.p.", lambda a, b: a == b)},
                                    "", [], lambda a, b: a == b, n=10)
    row = next(r for r in printed["kept"] if r.get("id") == entry["id"])
    assert row["passage"] == RU.line_passage(entry) and row["passage"].startswith("(Pronuncia resa sull'art. 9584")


def test_part6_no_row_nothing(monkeypatch):
    monkeypatch.setenv("RULINGS_LINE_FIXED", "true")
    monkeypatch.setenv("RULINGS_SUCCESSION", "true")
    record, session = _succ_build(monkeypatch, rows=[])
    assert RU.FETCH_BY_NAME_QUERY not in session.queries
    assert not any(e.get("succession") for e in record["line_pool"]["584 c.p."])


def test_part6_switch_off_no_read_and_the_pool_as_34(monkeypatch):
    monkeypatch.setenv("RULINGS_LINE_FIXED", "true")
    record, session = _succ_build(monkeypatch)
    assert RU.FETCH_BY_NAME_QUERY not in session.queries
    assert [e["id"] for e in record["line_pool"]["584 c.p."]] == ["R3", "R4", "R1"]     # the own rulings alone
    assert not any(e.get("succession") for e in record["line_pool"]["584 c.p."])


# --- part 7: FIT_FORM_REASK -------------------------------------------------------------------------------------------

import test_v79_14_2 as T142  # noqa: E402
from src.rag import applicability as AP  # noqa: E402


@pytest.fixture
def fit_env(monkeypatch, tmp_path):
    monkeypatch.setenv("THESIS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(AP, "_default_call", lambda m, k: (_ for _ in ()).throw(AssertionError("no model call")))
    monkeypatch.setenv("ARTICLE_SCHEMAS_FILE", str(tmp_path / "schemas.jsonl"))
    monkeypatch.setenv("ARTICLE_SCHEMAS_REVIEWED_FILE", str(tmp_path / "reviewed.jsonl"))
    logs = []
    monkeypatch.setattr(AP, "_log", lambda e, d, *a, **k: logs.append((e, d)))
    return logs


BAD_FORM = T142._item("1439 c.c.", "no", "«Il pubblico ministero procede per truffa» (S3).")      # no cita_fatti
GOOD_NO = T142._item("1439 c.c.", "no", "«Il pubblico ministero procede per truffa» (S3).", cf=["S3"])


def _calls(*replies):
    seen = []

    def call(messages, kwargs):
        seen.append(messages)
        return json.dumps({"giudizi": [replies[min(len(seen), len(replies)) - 1]]}, ensure_ascii=False)
    return call, seen


def test_part7_switch_off_by_default_and_documented():
    assert AP.FORM_REASK_FLAG == "FIT_FORM_REASK" and not AP.form_reask_on()
    assert "`FIT_FORM_REASK`" in FLAGS_MD and "`applicability.REASK_NOTE`" in COPY_MD
    assert AP.form_refusal("cita_fatti mancante") and AP.form_refusal("perché di più frasi")
    assert AP.form_refusal("contenuto non nei periodi citati, nei fatti o nella nota: x")
    assert not AP.form_refusal(AP.CONTRADICTS + ": x") and not AP.form_refusal("giudizio mancante nella risposta")


def test_part7_a_form_refusal_then_a_good_reply_takes_the_second_verdict(fit_env, monkeypatch):
    monkeypatch.setenv("FIT_FORM_REASK", "true")
    call, seen = _calls(BAD_FORM, GOOD_NO)
    res = AP.judge([T142.CONTRATTO], T142.FACTS, "imputato", call=call)
    rec = res["judgments"][0]
    assert len(seen) == 2 and "cita_fatti mancante" in seen[1][-1].content and AP.REASK_NOTE in seen[1][-1].content
    assert rec["verified"] and rec["fit"] == "no" and rec["reasked"] and rec["first_reason"] == "cita_fatti mancante"
    assert AP.effects(res, [])["removed"]                         # a well-formed «no» discards as today
    assert res["reasked"] == 1 and res["unverified"] == 0
    fit = next(d for e, d in fit_env if e == "applicability_fit")
    assert fit["reasked"] == 1 and fit["unverified"] == 0


def test_part7_two_form_refusals_keep_the_record_marked(fit_env, monkeypatch):
    monkeypatch.setenv("FIT_FORM_REASK", "true")
    call, seen = _calls(BAD_FORM, BAD_FORM)
    res = AP.judge([T142.CONTRATTO], T142.FACTS, "imputato", call=call)
    rec = res["judgments"][0]
    assert len(seen) == 2 and rec["fit_unverified"] and rec["state"] == AP.STATE_UNVERIFIED
    assert not AP.effects(res, [])["removed"]
    assert not AP.counts_for_no(AP.second_judge(res)["1439 c.c."], 2)          # keeps its grade
    discard = next(d for e, d in fit_env if e == "applicability_fit_discard")
    assert discard["kind"] == "form"
    assert res["unverified"] == 1


def test_part7_a_well_formed_no_is_not_asked_again(fit_env, monkeypatch):
    monkeypatch.setenv("FIT_FORM_REASK", "true")
    call, seen = _calls(GOOD_NO)
    res = AP.judge([T142.CONTRATTO], T142.FACTS, "imputato", call=call)
    assert len(seen) == 1 and res["judgments"][0]["verified"] and AP.effects(res, [])["removed"]


def test_part7_switch_off_no_second_call(fit_env):
    call, seen = _calls(BAD_FORM, GOOD_NO)
    res = AP.judge([T142.CONTRATTO], T142.FACTS, "imputato", call=call)
    rec = res["judgments"][0]
    assert len(seen) == 1 and not rec["verified"] and "reasked" not in rec and "reasked" not in res
    assert "kind" not in next(d for e, d in fit_env if e == "applicability_fit_discard")
