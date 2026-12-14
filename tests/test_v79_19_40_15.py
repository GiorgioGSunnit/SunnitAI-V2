"""79.19.40.15: (1) the procedural block on the step's leading offence when no charge is confirmed; (2) the challenged
act from the intake call, act_fixed always logged; (3) a ruling stripped in a heading or a bracket takes its connective;
(4) the stated client in every rito, the note's party from the recorded role; (5) no letterhead, the sections numbered
in order; (6) ARTICLE_TRACE. Synthetic fixtures only."""
import json
import os

import pytest

for _k, _v in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
               ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(_k, _v)       # 79.19.40.16: the file runs alone too (no other module set them first)

from src.rag import article_trace as T  # noqa: E402
from src.rag import followup  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import intake  # noqa: E402
from src.rag import lawyer_method as LM  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_note  # noqa: E402
from src.rag import opinion_writer as W  # noqa: E402
from src.rag import render_computed as R  # noqa: E402


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(flow, "_log", lambda event, data, *a, **k: got.append((event, data)))
    return got


# --- 1. the procedural block follows the lead ------------------------------------------------------------------------

PENAL = {"rito": "penale", "family": "penale", "intake_rito": "penale", "role": "imputato", "stage": "indagini"}
FRAUD_ROW = {"_article": ("640", "c.p."), "_proc": {"pena": "reclusione da sei mesi a tre anni e multa da euro 51 a "
                                                            "euro 1.032"},
             "s": {"plain_text": "Chiunque, con artifizi o raggiri, inducendo taluno in errore, procura a sé o ad altri "
                                 "un ingiusto profitto con altrui danno, è punito con la reclusione da sei mesi a tre "
                                 "anni e con la multa da euro 51 a euro 1.032.", "titolo_articolo": "Truffa"}}


def _verified(lead):
    return {"analysis": {"linea_principale": {"articolo": lead}}}


def _state(records=None, posture=None):
    return {"records": records if records is not None else {"640 c.p.": {"rubrica": "Truffa", "side": "weapon"}},
            "posture": posture or dict(PENAL), "text": "Tizio vende a Caio un orologio falso.", "rites": []}


def test_no_charge_and_an_offence_leading_the_block_is_computed_on_the_lead(events, monkeypatch):
    monkeypatch.setattr(LM, "circumstance_candidates", lambda *a, **k: [])
    state = _state()
    got = flow.procedure_on_lead(state, _verified("640 c.p."), PENAL, [FRAUD_ROW], [("624", "Furto")])
    assert got["lead"] == {"article": "640 c.p.", "rubrica": "Truffa", "source": "lead"}    # .16: with its source
    assert got["offences"] == [("640", "Truffa")]       # .16 (item 3): an offence no one confirmed is not listed
    assert got["rites"] and all(r["charge"] == "640 c.p." and r.get("hypothesis") for r in got["rites"])
    assert got["rites"][0]["pena"].startswith("reclusione da sei mesi")
    logged = [d for e, d in events if e == "procedure_exposure"]
    assert logged == [{"source": "lead", "article": "640 c.p.", "lead": "640 c.p.", "charged": [],
                       "pena": got["rites"][0]["pena"]}]
    assert state["block_counters"]["procedure_exposure_lead"] == 1


def test_a_charge_still_wins(events):
    # 79.19.40.16 (item 3): a charge the case states (named in the addebito) still wins -- source «stated»
    from src.rag import posture as P
    state = _state({"640 c.p.": {"rubrica": "Truffa", "charged": 1, "side": "threat", "side_why": P.NAMED_WHY}})
    assert flow.procedure_on_lead(state, _verified("624 c.p."), PENAL, [FRAUD_ROW]) is None
    assert [d["source"] for e, d in events if e == "procedure_exposure"] == ["stated"]


def test_an_intake_charge_still_wins(events):
    posture = {**PENAL, "prior_decisions": [{"outcome": "contestazione", "articles": ["640 c.p."]}]}
    assert flow.procedure_on_lead(_state(posture=posture), _verified("624 c.p."), posture, [FRAUD_ROW]) is None
    assert [d["source"] for e, d in events if e == "procedure_exposure"] == ["stated"]


@pytest.mark.parametrize("lead,why", [("2043 c.c.", "lead_not_offence"), ("110 c.p.", "lead_not_offence"),
                                      ("", "no_lead")])
def test_a_lead_that_is_no_offence_leaves_the_block(events, lead, why):
    assert flow.procedure_on_lead(_state(), _verified(lead), PENAL, [FRAUD_ROW]) is None
    logged = [d for e, d in events if e == "procedure_exposure"]
    assert logged[0]["source"] == "none" and logged[0]["why"] == why


def test_outside_a_penal_matter_nothing_changes(events):
    civil = {"rito": "civile", "family": "civile", "intake_rito": "civile", "role": "attore", "stage": "pre_filing"}
    assert flow.procedure_on_lead(_state(posture=civil), _verified("640 c.p."), civil, [FRAUD_ROW]) is None


def test_the_block_prints_the_lead_as_the_opinion_s_hypothesis(monkeypatch):
    monkeypatch.setattr(R, "blocks", lambda analysis, party: [("Riti alternativi", "- Patteggiamento: ammesso.")])
    text = R.render({"hypothesis_lead": {"article": "640 c.p.", "rubrica": "Truffa"}})
    assert text.startswith(f"**{R.HYPOTHESIS_TITLE}**\n\n")
    assert R.HYPOTHESIS_LINE in text        # 79.19.40.26 (part 2): the lawyer's wording, the lead named by the line
    assert "addebito di" not in text
    assert not R.render({}).startswith(f"**{R.HYPOTHESIS_TITLE}**")
    monkeypatch.setattr(R, "blocks", lambda analysis, party: [])
    assert R.render({"hypothesis_lead": {"article": "640 c.p."}}) == ""      # nothing computed: no line either


# --- 2. the challenged act from the intake call -------------------------------------------------------------------------

ADMIN = ("La società Delta aveva ottenuto dal Comune di Alfa una concessione per un chiosco. Con atto del 4 maggio la "
         "P.A. ha ritirato la concessione per ragioni di interesse pubblico. Delta chiede come difendersi.")


def test_an_abbreviated_administration_is_read_through_the_call():
    reading = {"asked": True, "kind": "revoca", "words": "ha ritirato la concessione",
               "sentence": "Con atto del 4 maggio la P.A. ha ritirato la concessione per ragioni di interesse pubblico"}
    act, why = intake.read_act(reading, ADMIN)
    assert why == "" and act["kind"] == "revoca" and act["articles"] == ["21-quinquies l. 241/1990"]
    assert act["by"] == intake.MODEL and act["sentence"].endswith("interesse pubblico.")


@pytest.mark.parametrize("reading,why", [
    (None, intake.ACT_WHY_NOT_ASKED),
    ({"asked": True, "kind": "nessuno", "sentence": "", "words": ""}, intake.ACT_WHY_NONE),
    ({"asked": True, "kind": "", "sentence": "", "words": ""}, intake.ACT_WHY_NONE),
    ({"asked": True, "kind": "sequestro", "sentence": "x", "words": ""}, intake.ACT_WHY_NOT_LISTED),
    ({"asked": True, "kind": "revoca", "sentence": "Il Comune ha revocato il porto d'armi di Delta.", "words": ""},
     intake.ACT_WHY_NO_SENTENCE),
])
def test_why_no_act_is_recorded(reading, why):
    assert intake.read_act(reading, ADMIN) == ({}, why)


def test_the_call_is_asked_for_the_act_on_a_case_that_may_be_administrative(monkeypatch):
    asked = []

    def ask(message, upload, history, fields):
        asked.append(list(fields))
        return {"rito": "amministrativo", "atto": "revoca", "atto_frase": "la P.A. ha ritirato la concessione",
                "atto_parole": "ha ritirato"}
    monkeypatch.setattr(intake, "ask_model", ask)
    got = intake.detect(ADMIN + " Redigi un parere.")
    assert asked and set(intake.ACT_FIELDS) <= set(asked[0])
    assert got["act_reading"] == {"asked": True, "kind": "revoca", "sentence": "la P.A. ha ritirato la concessione",
                                  "words": "ha ritirato"}


def test_the_model_s_act_fields_are_kept_as_written(monkeypatch):
    import src.rag.ai_chat as ai_chat
    monkeypatch.setattr(ai_chat, "_call_chat", lambda *a, **k: json.dumps(
        {"rito": "amministrativo", "atto": "annullamento d'ufficio", "atto_frase": "Il Comune ha annullato il permesso.",
         "atto_parole": "ha annullato"}))
    got = _REAL_ASK("x", "", [], ["rito"] + list(intake.ACT_FIELDS))
    assert got == {"rito": "amministrativo", "atto": "annullamento d'ufficio",
                   "atto_frase": "Il Comune ha annullato il permesso.", "atto_parole": "ha annullato"}


_REAL_ASK = intake.ask_model


def test_act_fixed_is_logged_without_an_act_with_its_reason():
    assert L.no_act({"challenged_act_why": intake.ACT_WHY_HYPOTHETICAL}, {}) == {
        "kind": "", "words": "", "articles": [], "id": "", "article": "", "fixed": False, "why": "hypothetical"}
    assert L.no_act({}, {})["why"] == L.NO_ACT
    assert L.no_act({"challenged_act": {"kind": "revoca"}}, {"fixed": True})["why"] == L.NO_ACT_CHARGE


def test_resolve_keeps_why_no_act_and_logs_it(monkeypatch):
    got_log = []
    monkeypatch.setattr(intake, "vlog", lambda event, data, *a: got_log.append((event, data)))
    out = intake._resolve({"rito": "amministrativo", "role": "attore", "stage": "pre_filing",
                           "act_reading": {"asked": True, "kind": "nessuno", "sentence": "", "words": ""},
                           "confidence": {"rito": intake.RULE, "role": intake.RULE}}, {flow.CASE_KEY: ADMIN})
    assert "challenged_act" not in out and out["challenged_act_why"] == intake.ACT_WHY_NONE
    assert [d["why"] for e, d in got_log if e == "intake_challenged_act"] == [intake.ACT_WHY_NONE]


# --- 3. clean removal inside headings and brackets ------------------------------------------------------------------

@pytest.mark.parametrize("text,want", [
    ("**2. La responsabilità (art. 2043 c.c. e Cass. civ. n. 1234/2020):**", "**2. La responsabilità (art. 2043 c.c.):**"),
    ("**2. La responsabilità (art. 2043 c.c., Cass. civ. n. 1234/2020)**", "**2. La responsabilità (art. 2043 c.c.)**"),
    ("**2. La responsabilità (art. 2043 c.c. nonché Cass. civ. n. 1234/2020)**",
     "**2. La responsabilità (art. 2043 c.c.)**"),
    ("**2. La responsabilità (Cass. civ. n. 1234/2020 e art. 2043 c.c.)**", "**2. La responsabilità (art. 2043 c.c.)**"),
    ("## Il danno: art. 2043 c.c. e Cass. n. 55/2019", "## Il danno: art. 2043 c.c."),
    ("Il danno è risarcibile (art. 2043 c.c. e Cass. n. 55/2019).", "Il danno è risarcibile (art. 2043 c.c.)."),
    ("Il danno è risarcibile (art. 2043 c.c., Cass. n. 55/2019 e art. 2059 c.c.).",
     "Il danno è risarcibile (art. 2043 c.c. e art. 2059 c.c.)."),
    ("Il danno è risarcibile (Cass. n. 55/2019).", "Il danno è risarcibile."),
])
def test_the_connective_goes_with_the_ruling(text, want):
    out, log = W.checks(text, ["2043 c.c.", "2059 c.c."], "", None)
    assert out == want and log["rulings_stripped"]


def test_no_connective_left_dangling():
    out, _ = W.checks("### Termini (art. 2947 c.c. e Cass. n. 3/2021, nonché Cass. n. 4/2022)", ["2947 c.c."], "", None)
    assert out == "### Termini (art. 2947 c.c.)"


# --- 4. the stated client ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,client", [
    ("Il Comune ha revocato la licenza a Beta. Redigi un parere per la difesa di Beta.", "Beta"),
    ("Mevio è accusato di furto. Si rediga parere in favore della difesa di Mevio.", "Mevio"),
    ("Il candidato, assunta la difesa di Filano, rediga parere motivato.", "Filano"),
    ("Parere nell'interesse di Gamma S.p.A., esclusa dalla gara.", "Gamma S.p.A."),
    ("Caio investe Tizio con l'auto. L'avvocato di Caio rediga parere.", "Caio"),
])
def test_whose_defence_or_lawyer_is_the_client(text, client):
    assert flow.stated(text)["client"] == client
    assert intake.detect(text, model=False)["client"]["name"] == client


def test_the_other_side_s_lawyer_is_no_client():
    assert flow.stated("Tizio querela Caio. Il legale di Tizio chiede il risarcimento. Cosa può fare Caio?")["client"] \
        == ""


@pytest.mark.parametrize("posture,side", [({"role": "imputato"}, "imputato"), ({"role": "indagato"}, "imputato"),
                                          ({"role": "parte_civile"}, "persona_offesa"), ({"role": "ricorrente"},
                                                                                          "ricorrente"),
                                          ({"role": "sconosciuto"}, ""), ({"role": "terzo"}, "")])
def test_the_recorded_role_is_the_note_s_side_when_the_frame_holds_none(posture, side):
    assert flow.recorded_side({"posture": posture}) == side
    assert flow.followup_side({"posture": posture}) == side


def test_the_note_never_says_unknown_while_a_role_is_recorded(monkeypatch):
    monkeypatch.setattr(opinion_note, "data", lambda: {"party": "Il parere è scritto per {party}.",
                                                       "party_unknown": "La descrizione del caso non indica quale "
                                                                        "parte è assistita.",
                                                       "party_names": {"imputato": "l'imputato"}})
    role, line = opinion_note.party({"posture": {"role": "imputato", "family": "penale"}})
    assert role == "imputato" and line == "Il parere è scritto per l'imputato."


def test_no_client_held_no_recorded_side():
    from src.rag import case_frame
    assert flow.recorded_side({"posture": {"role": "imputato"}, "client": {"how": case_frame.NO_CLIENT_HOW}}) == ""


# --- 5. no letterhead from the writer -----------------------------------------------------------------------------------

LETTERHEAD = """**PARERE**

Richiedente: Delta S.r.l.
Data di riferimento: 10 dicembre 2026
**Avvocato:** [Nome e Cognome]
Data: 10/12/2026

## 1. Fatti

Il Comune ha revocato la concessione.

## 3. Analisi

La revoca va motivata.

### 1. Il presupposto

Testo.

### 1. La motivazione

Testo.

## 3. Conclusioni

Data: il caso non dice quando sia stato notificato l'atto. Lo si chiede al cliente."""


def test_letterhead_lines_go_and_sections_are_numbered_in_order():
    out, log = W.checks(LETTERHEAD, [], "", None)
    for gone in ("Richiedente:", "Data di riferimento:", "[Nome e Cognome]", "Data: 10/12/2026"):
        assert gone not in out
    assert [e["sentence"] for e in log["letterhead_removed"]] == [
        "Richiedente: Delta S.r.l.", "Data di riferimento: 10 dicembre 2026", "**Avvocato:** [Nome e Cognome]",
        "Data: 10/12/2026"]
    heads = [x for x in out.split("\n") if x.startswith("#")]
    assert heads == ["## 1. Fatti", "## 2. Analisi", "### 1. Il presupposto", "### 2. La motivazione",
                     "## 3. Conclusioni"]
    assert "Data: il caso non dice quando" in out        # prose after a label is the opinion's own
    assert [e["check"] for e in W.removal_entries(log)].count("letterhead_removed") == 4


def test_sections_already_in_order_are_untouched():
    text = "## 1. Fatti\n\nTesto.\n\n## 2. Analisi\n\nTesto.\n\n1. punto\n3. punto"
    out, log = W.checks(text, [], "", None)
    assert out == text and log["sections_renumbered"] == []


@pytest.mark.parametrize("line,yes", [("Richiedente: Delta S.r.l.", True), ("**Data:** 10/12/2026", True),
                                      ("Avvocato: [Nome e Cognome]", True), ("[Firma]", True),
                                      ("Data: il caso non lo dice. Va chiesto.", False),
                                      ("La data della notifica decide il termine.", False)])
def test_letterhead_line(line, yes):
    assert W.letterhead(line) is yes


# --- 6. ARTICLE_TRACE -------------------------------------------------------------------------------------------------

LONG = "Il fatto descritto integra gli artifizi e il danno patrimoniale " * 20       # never truncated


def _trace_state():
    return {
        "retrieved": ["640 c.p.", "624 c.p.", "2043 c.c."],
        "retrieved_by": {"640 c.p.": ["vector·primary", "named"], "624 c.p.": ["fulltext"]},
        "rows": [{"_article": ["640", "c.p."], "_source": "broaden_article_crossref"}],
        "gate_of": {"2043 c.c.": "family"},
        "grade_verdicts": {"640 c.p.": {"grade": 3, "reason": LONG, "issue": "truffa"},
                           "624 c.p.": {"grade": 1, "reason": "manca l'impossessamento", "issue": ""}},
        "records": {"640 c.p.": {"grade": 3}, "624 c.p.": {"grade": 1, "dropped": "grado sotto 2"}},
        "applicability": {"judgments": [{"article": "640 c.p.", "fit": "si", "state": "verified", "perche": LONG,
                                         "cita_fatti": ["S1", "S2"]}]},
        "opinion_writer": {"articles": ["640 c.p."], "material": {"lines": ["640 c.p."], "grade2_withheld": []},
                           "texts": [{"label": "640 c.p.", "chars": 900, "cut": True, "tier": "Linee",
                                      "status": "linea principale"}],
                           "checks": {"articles_removed": [{"articles": ["2043 c.c."], "sentence": "Si veda l'art. "
                                                                                                   "2043 c.c."}]}},
        "case_id": "case-1",
    }


def test_the_record_holds_every_article_uncut():
    rec = T.record(_trace_state(), _verified("640 c.p."))
    by = {a["article"]: a for a in rec["articles"]}
    assert set(by) >= {"640 c.p.", "624 c.p.", "2043 c.c."}
    a = by["640 c.p."]
    assert a["channels"] == ["vector·primary", "named", "crossref"] and a["rank"] == 1
    assert (a["tier"], a["tier_why"]) == ("Linee", "linea dell'analisi")
    assert a["grade"] == 3 and a["grade_reason"] == LONG and a["grade_by"] == "grading"
    assert a["fit"] == [{"fit": "si", "state": "verified", "reason": LONG, "facts": ["S1", "S2"]}]
    stages = [(s["stage"], s["what"]) for s in a["fate"]]
    assert ("line", "linea_principale") in stages and ("given", "Linee") in stages and ("cut", "article text") in stages
    assert [(s["stage"], s["what"], s["why"]) for s in by["624 c.p."]["fate"]] == [
        ("cut", "record dropped", "grado sotto 2")]
    assert by["624 c.p."]["grade_reason"] == "manca l'impossessamento"
    gone = by["2043 c.c."]["fate"]
    assert gone[0] == {"stage": "cut", "what": "gate", "why": "family"} and gone[1]["stage"] == "removed_from_prose"


def test_off_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    assert T.write(_trace_state()) is None
    assert not (tmp_path / "logs").exists()


def test_on_one_file_per_session_each_answer_appended(tmp_path, monkeypatch):
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    monkeypatch.setenv(T.FLAG, "true")
    from src.rag import answer_log
    answer_log.bind("sid-42")
    try:
        p1 = T.write(_trace_state(), _verified("640 c.p."))
        p2 = T.write(_trace_state(), _verified("640 c.p."))
    finally:
        answer_log.bind(None)
    assert p1 == p2 == os.path.join(str(tmp_path), "logs", "article_trace", "sid-42.json")
    data = json.loads(open(p1, encoding="utf-8").read())
    assert data["sid"] == "sid-42" and len(data["answers"]) == 2


def test_the_script_prints_one_article_s_path(tmp_path, monkeypatch, capsys):
    import importlib.util
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    monkeypatch.setenv(T.FLAG, "true")
    path = T.write(_trace_state(), _verified("640 c.p."))
    spec = importlib.util.spec_from_file_location("article_trace_script", os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "article_trace.py"))
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.main([path, "art. 640 c.p."]) == 0
    printed = capsys.readouterr().out
    assert "art. 640 c.p." in printed and LONG.strip() in printed and "esito: line -- linea_principale" in printed
    assert script.main([path, "999 c.p."]) == 0
    assert "non presente nella traccia" in capsys.readouterr().out


def test_the_flag_is_registered():
    from tests import conftest
    assert T.FLAG in conftest.FLAGS
