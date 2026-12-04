"""v79.19.34 -- (4) the fit under load: a timed-out fit call retried once with half its material before its norms count
as unverified (applicability.half_jobs: its norms in two halves, one norm at half its bound); a «no» whose own check
failed («cita_fatti mancante», «contenuto non nei periodi citati», «perché mancante») unverified, never a removal
(applicability.no_check_failed); the answer's fit timeouts in the summary line (answer_log.fit_timeouts). Synthetic
fixtures only (invented names and facts); no model, no graph, no database.
"""

import os
import sys
import time
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pytest  # noqa: E402

import test_v79_13_applicability as A13  # noqa: E402
from src.rag import answer_log, applicability as ap  # noqa: E402


# --- (4) the fit under load -----------------------------------------------------------------------------------------

def _si(labels):
    return A13._reply(*[A13._item(label, "si", "Tizio e Caio (S1): «Chiunque partecipa a una rissa».",
                                  cn=[f"A{ap.article_token(label)}.1"]) for label in labels])


@pytest.fixture(autouse=True)
def _old_step(monkeypatch):
    """v79.19.36: these are 79.19.35.1's step (analysis_step.analyse) -- the line step (LINE_STEP, default on) off."""
    monkeypatch.setenv("LINE_STEP", "false")



def test_a_timed_out_call_is_retried_with_half_its_material_and_its_verdicts_read(monkeypatch):
    cfg = dict(ap.config(), deadline_s=0.8)
    monkeypatch.setattr(ap, "config", lambda: cfg)

    def reply_for(labels):
        if len(labels) > 4:             # the whole batch is too slow under load; half of it is back in time
            time.sleep(2.0)
        return _si(labels)
    call = A13._fake(reply_for)
    norms = [dict(A13.RISSA, article=f"{100 + i} c.p.", elements=[]) for i in range(8)]
    res = ap.judge(norms, A13.FACTS_RISSA, "imputato", call=call)
    c = res["counters"]
    assert c["fit_timeouts"] == 1 and c["fit_retried_calls"] == 2 and c["fit_retry_recovered"] == 8
    assert c["fit_retry_timeouts"] == 0 and c["fit_failed_calls"] == 0 and c["fit_si"] == 8
    assert [len(x["labels"]) for x in call.seen] == [8, 4, 4]
    calls = res["timing"]["calls"]
    assert calls[0]["status"] == "timeout" and calls[0]["retried"] is True
    assert [(x["retry"], x["status"], x["norms"]) for x in calls[1:]] == [(True, "ok", 4), (True, "ok", 4)]
    assert all(j["reason"] == "" and j["state"] != ap.STATE_UNVERIFIED for j in res["judgments"])   # every one judged


def test_a_retry_not_back_either_leaves_its_norms_unverified(monkeypatch):
    cfg = dict(ap.config(), deadline_s=0.2)
    monkeypatch.setattr(ap, "config", lambda: cfg)

    def reply_for(labels):
        if len(labels) > 2:
            time.sleep(1.0)
        return _si(labels)
    norms = [dict(A13.RISSA, article=f"{100 + i} c.p.", elements=[]) for i in range(6)]
    res = ap.judge(norms, A13.FACTS_RISSA, "imputato", call=A13._fake(reply_for))
    c = res["counters"]
    assert c["fit_timeouts"] == 1 and c["fit_retried_calls"] == 2 and c["fit_retry_timeouts"] == 2
    assert c["fit_retry_recovered"] == 0 and c["fit_failed_calls"] == 1
    assert {j["reason"] for j in res["judgments"]} == {"chiamata oltre il tempo, anche ripetuta"}
    assert {j["state"] for j in res["judgments"]} == {ap.STATE_UNVERIFIED}


def test_half_the_material_is_half_the_norms_or_one_norm_at_half_its_bound():
    assert ap.half_jobs([3, 4, 5, 6, 7], [6000, 5000, 4000, 3000, 2000]) == [([3, 4, 5], [6000, 5000, 4000]),
                                                                              ([6, 7], [3000, 2000])]
    assert ap.half_jobs([9], [6000]) == [([9], [3000])]
    assert ap.half_jobs([9], [1000]) == [([9], [ap.CALL_FLOOR_CHARS])]


def test_a_no_failing_its_own_check_is_unverified_and_never_a_removal():
    # «verified» by the perché's six words of the text, no fact cited: 79.19.15 counted it; its own check fails
    quote = "Chiunque partecipa a una rissa è punito"
    item = A13._item("588 c.p.", "no", f"Il testo dice «{quote}», ma qui nessuno ha partecipato.", cf=[])
    res = ap.judge([A13.RISSA], A13.FACTS_RISSA, "imputato", call=A13._fake(lambda labels: A13._reply(item)))
    j = res["judgments"][0]
    assert j["reason"] == "cita_fatti mancante" and j["state"] == ap.STATE_UNVERIFIED
    assert j["failing"] == ap.CHECK_FAILED and j["why"] == "cita_fatti mancante"
    assert res["counters"]["fit_no_check_failed"] == 1
    verdict = ap.second_judge(res)["588 c.p."]
    assert verdict["state"] == ap.STATE_UNVERIFIED and not ap.counts_for_no(verdict, 2)
    # a «sì» failing a check, and a «no» failing another one, keep the states they had
    assert ap.no_check_failed({"fit": "si", "reason": "cita_fatti mancante"}) == {}
    assert ap.no_check_failed({"fit": "no", "reason": "fatto inesistente: S9"}) == {}
    assert ap.no_check_failed({"fit": "no", "reason": "perché mancante"})["state"] == ap.STATE_UNVERIFIED
    # v79.19.35: «contenuto non nei periodi citati» is no failed check of a «no» (tests/test_v79_19_35.py)
    assert ap.no_check_failed({"fit": "no", "reason": "contenuto non nei periodi citati, nei fatti o nella nota: "
                                                      "locatore"}) == {}


def test_the_summary_line_says_the_fit_s_timeouts():
    assert answer_log.fit_timeouts({}) == "-"
    assert answer_log.fit_timeouts({"block_counters": {"fit_calls": 3, "fit_timeouts": 0}}) == "0"
    state = {"block_counters": {"fit_calls": 3, "fit_timeouts": 2, "fit_retried_calls": 4, "fit_retry_recovered": 9,
                                "fit_retry_timeouts": 1}}
    assert answer_log.fit_timeouts(state) == "2 (retried 4, recovered 9, still out 1)"
    assert "| fit timeouts: 2 (retried 4, recovered 9, still out 1) | seconds:" in answer_log.summary_line("x", state)


# --- (1) the pretesa -> its claim article (data/institution_claims.json «pretese») -------------------------------------

import test_v79_15_0_analysis as T  # noqa: E402  (its autouse sealing fixture is re-exported below)
from src.rag import analysis_step as A, interactive_flow as flow, opinion_writer as O  # noqa: E402

_sealed = T._sealed

ART_1454 = ("Alla parte inadempiente l'altra può intimare per iscritto di adempiere in un congruo termine, con "
            "dichiarazione che, decorso inutilmente detto termine, il contratto s'intenderà senz'altro risoluto.")
ART_1809 = ("Il comodatario è obbligato a restituire la cosa alla scadenza del termine convenuto o, in mancanza di "
            "termine, quando se ne è servito in conformità del contratto.")
ART_1655 = ("L'appalto è il contratto col quale una parte assume, con organizzazione dei mezzi necessari e con gestione "
            "a proprio rischio, il compimento di un'opera o di un servizio verso un corrispettivo in danaro.")
E1454 = ["intimazione scritta ad adempiere in un congruo termine", "decorso inutile del termine"]
E1809 = ["scadenza del termine convenuto o uso conforme al contratto"]
E1655 = ["compimento di un'opera verso un corrispettivo"]
T.ELEMENTS["1454 c.c."], T.ELEMENTS["1809 c.c."], T.ELEMENTS["1655 c.c."] = E1454, E1809, E1655
APPALTO = ["Paola Riva ha affidato con un contratto d'appalto all'impresa Edil Nord la ristrutturazione del bagno.",   # S1
           "L'impresa ha lasciato i lavori a metà da tre mesi.",                                                    # S2
           "Paola Riva le ha intimato per iscritto di finire entro quindici giorni, ma i lavori sono ancora fermi."]  # S3
APPALTO_FRAME = {
    "parti": [{"nome": "Paola Riva", "ruolo_nel_fatto": "committente", "lato": "cliente"},
              {"nome": "Edil Nord", "ruolo_nel_fatto": "appaltatrice", "lato": "controparte"}],
    "cliente": {"nome": "Paola Riva"}, "ruolo": {"valore": "attore", "intake": "attore"},
    "rito": {"valore": "civile", "intake": "civile"},
    "addebito_o_domanda": {"articolo": None, "descrizione": "risoluzione del contratto d'appalto",
                           "frase": APPALTO[2], "citazione": [APPALTO[2]]},
    "quesiti": ["Paola Riva può sciogliersi dal contratto?"]}
APPALTO_NORMS = [T._norm("1655 c.c.", ART_1655, "Nozione", E1655, "N"),
                 T._norm("1453 c.c.", T.ART_1453, "Risolubilità del contratto per inadempimento", T.E1453, "R"),
                 T._norm("1454 c.c.", ART_1454, "Diffida ad adempiere", E1454, "D")]


def _appalto(frame=APPALTO_FRAME, sentences=APPALTO, norms=APPALTO_NORMS):
    return A.make_input(frame, norms, T._sents(sentences), frame.get("quesiti") or [], client="Paola Riva",
                        client_roles=["attore"])


def test_with_no_institution_the_verified_domanda_names_the_claim_and_the_log_says_which_key():
    claim = _appalto()["institution_claim"]
    assert claim["key"] == "pretesa" and claim["pretesa"] == "risoluzione del contratto d'appalto"
    assert claim["entry"] == "risoluzione" and claim["articles"] == ["1453 c.c.", "1454 c.c."]
    assert claim["via_rule"] == ["1453 c.c."] and claim["quote"] == [APPALTO[2]]      # never-lead: only by the rule
    named = {**APPALTO_FRAME, "istituto": {"testo": "diffida ad adempiere", "citazione": [APPALTO[2]]}}
    assert _appalto(frame=named)["institution_claim"]["key"] == "istituto"          # the istituto first


def test_1456_and_1457_only_when_the_text_names_the_clause_or_the_term():
    with_clause = APPALTO + ["Il contratto prevede una clausola risolutiva espressa per il ritardo."]
    norms = APPALTO_NORMS + [T._norm("1456 c.c.", "I contraenti possono convenire espressamente che il contratto si "
                                     "risolva.", "Clausola risolutiva espressa", ["clausola"], "C")]
    claim = _appalto(sentences=with_clause, norms=norms)["institution_claim"]
    assert claim["articles"] == ["1453 c.c.", "1454 c.c.", "1456 c.c."]
    assert _appalto(norms=norms)["institution_claim"]["articles"] == ["1453 c.c.", "1454 c.c."]


@pytest.mark.parametrize("descrizione, contractual_words, rito, entry, articles", [
    ("restituzione dell'automobile data in comodato", "", "civile", "restituzione", ["1809 c.c."]),
    ("riduzione del prezzo dell'appalto", "", "civile", "riduzione del prezzo / eliminazione dei vizi", ["1668 c.c."]),
    ("risarcimento del danno da inadempimento del contratto", "", "civile", "risarcimento contrattuale",
     ["1218 c.c.", "1223 c.c."]),
    ("risarcimento del danno subito nell'incidente", "", "civile", "risarcimento extracontrattuale", ["2043 c.c."]),
    ("rilascio dell'appartamento", "", "civile", "rilascio", ["1591 c.c.", "658 c.p.c."]),
    ("reintegrazione nel posto di lavoro", "", "lavoro", "reintegrazione", ["18 L. 300/1970"]),
    ("annullamento del provvedimento di diniego", "", "amministrativo", "annullamento (atto amministrativo)",
     ["21-octies L. 241/1990", "21-nonies L. 241/1990"]),
    ("adempimento del contratto preliminare", "", "civile", "adempimento", ["1453 c.c.", "2932 c.c."]),
])
def test_each_pretesa_names_its_articles(descrizione, contractual_words, rito, entry, articles):
    frame = {"rito": {"valore": rito}, "addebito_o_domanda": {"descrizione": descrizione, "frase": descrizione}}
    got = A.claim_of(frame, "", "", A.is_contractual(frame))
    assert got["key"] == "pretesa" and got["entry"]["name"] == entry and got["entry"]["articles"] == articles


def test_against_someone_is_no_damages_claim():
    # «truffa ai danni di Carla Tasso»: «ai danni di» is «against», not a pretesa of damages
    frame = {"rito": {"valore": "civile"}, "addebito_o_domanda": {"descrizione": "truffa ai danni di Carla Tasso"}}
    assert A.claim_of(frame, "", "") == {}
    frame["addebito_o_domanda"]["descrizione"] = "rimborso dei danni subiti"
    assert A.claim_of(frame, "", "")["entry"]["name"] == "risarcimento extracontrattuale"


def test_a_contract_s_pretesa_names_nothing_without_one_of_its_contracts():
    frame = {"rito": {"valore": "civile"}, "addebito_o_domanda": {"descrizione": "restituzione della somma",
                                                                  "frase": "vuole indietro la somma"}}
    assert A.claim_of(frame, "", "Le ho dato del denaro.") == {}
    assert A.claim_of(frame, "", "Le ho dato del denaro con un contratto di mutuo.")["entry"]["articles"] == ["1813 c.c."]
    annul = {"rito": {"valore": "civile"}, "addebito_o_domanda": {"descrizione": "annullamento del contratto"}}
    assert A.claim_of(annul, "", "") == {}                  # the administrative entry is the administrative rito's


def test_the_step_is_led_by_the_pretesa_s_claim_article_and_the_re_ask_names_the_domanda():
    line = T._line("1655 c.c.", E1655[0], "L'appalto è stato concluso.", ["S1"], ["A1655cc.1"])
    els = [T._el("1655 c.c.", E1655[0], "provato", ["S1"])]
    model = T._Model(T._reply(line, elementi=els), T._reply(line, elementi=els))
    res = A.analyse(_appalto(), call=model)
    a = res["analysis"]
    assert "la domanda del quadro («risoluzione del contratto d'appalto») poggia su art. 1453 c.c., art. 1454 c.c." in \
        model.seen[1]["messages"][-1].content
    assert a["linea_principale"]["articolo"] == "1453 c.c." and a["linea_principale"]["regola"] == "institution_claim"
    assert a["institution_claim"]["key"] == "pretesa" and a["institution_claim"]["outcome"] == "led"


# --- (2) more than one matter per case ----------------------------------------------------------------------------------

CAR = ["Marco Neri ha prestato in comodato la sua automobile al collega Luca Fanti per un mese.",          # S1
       "Scaduto il mese, Luca Fanti non l'ha restituita e l'ha venduta a un terzo.",                     # S2
       "Marco Neri vuole denunciarlo e riavere l'automobile."]                                          # S3
CAR_FRAME = {
    "parti": [{"nome": "Marco Neri", "ruolo_nel_fatto": "proprietario dell'automobile", "lato": "cliente"},
              {"nome": "Luca Fanti", "ruolo_nel_fatto": "collega", "lato": "controparte"}],
    "cliente": {"nome": "Marco Neri"}, "ruolo": {"valore": "persona offesa", "intake": "persona offesa"},
    "rito": {"valore": "penale", "intake": "penale"},
    "addebito_o_domanda": {"articolo": "646 c.p.", "descrizione": "appropriazione indebita", "frase": CAR[1],
                           "citazione": [CAR[1]]},
    "addebiti": [{"articolo": "646 c.p.", "descrizione": "appropriazione indebita", "frase": CAR[1],
                  "citazione": [CAR[1]]},
                 {"articolo": None, "descrizione": "riavere l'automobile", "frase": CAR[2], "citazione": [CAR[2]]}],
    "istituto": {"testo": "appropriazione indebita", "citazione": [CAR[1]]},
    "quesiti": ["Marco Neri può riavere l'automobile?"]}
CAR_NORMS = [T._norm("646 c.p.", A13.ART_646, "Appropriazione indebita", ["si appropria della cosa altrui"], "P"),
             T._norm("1809 c.c.", ART_1809, "Restituzione", E1809, "R"),
             T._norm("282-ter c.p.p.", "Il giudice prescrive di non avvicinarsi.", "Divieto di avvicinamento",
                     ["divieto"], "V")]
T.ELEMENTS["646 c.p."] = ["si appropria della cosa altrui"]


def test_a_penal_frame_with_a_civil_pretesa_holds_two_matters():
    matters = A.frame_matters(CAR_FRAME, " ".join(CAR))
    assert matters == [{"matter": "penale", "charge": "646 c.p."},
                       {"matter": "civile", "pretesa": "riavere l'automobile", "entry": "restituzione",
                        "articles": ["1809 c.c."], "contract": "comodato"}]
    assert A.frame_matters(APPALTO_FRAME, " ".join(APPALTO)) == [{"matter": "civile"}]
    plain = {**CAR_FRAME, "addebiti": CAR_FRAME["addebiti"][:1], "quesiti": ["Che pena rischia Luca Fanti?"]}
    assert A.frame_matters(plain, " ".join(CAR)) == [{"matter": "penale", "charge": "646 c.p."}]


def test_the_civil_pretesa_may_come_from_the_quesiti_and_the_damages_are_not_contractual():
    frame = {**CAR_FRAME, "addebiti": CAR_FRAME["addebiti"][:1],
             "quesiti": ["Marco Neri può ottenere il risarcimento dei danni?"]}
    civ = [m for m in A.frame_matters(frame, "") if m["matter"] == "civile"]
    assert civ == [{"matter": "civile", "pretesa": "Marco Neri può ottenere il risarcimento dei danni?",
                    "entry": "risarcimento extracontrattuale", "articles": ["2043 c.c."]}]


def test_the_civil_view_is_civil_its_pretese_and_the_client_s_side_in_civil_words():
    v = A.civil_view(CAR_FRAME)
    assert v["rito"]["valore"] == "civile" and v["istituto"] is None and v["ruolo"]["valore"] == "attore"
    assert [x["descrizione"] for x in v["addebiti"]] == ["riavere l'automobile", "Marco Neri può riavere l'automobile?"]
    accused = {**CAR_FRAME, "ruolo": {"valore": "indagato", "intake": "indagato"}}
    assert A.civil_view(accused)["ruolo"]["valore"] == "convenuto"
    assert A.client_side(v)[0] == A.SIDE_CLAIMANT


def test_the_civil_step_stands_on_the_civil_norms_and_leads_with_the_pretesa_s_article():
    inp = A.make_input(CAR_FRAME, CAR_NORMS, T._sents(CAR), CAR_FRAME["quesiti"], client="Marco Neri",
                       client_roles=["persona offesa"])
    matters = A.frame_matters(inp["frame"], " ".join(CAR))
    civ = A.civil_input(inp, matters)
    assert [n["article"] for n in civ["norms"]] == ["1809 c.c."] and civ["claimant"] is True
    assert civ["institution_claim"]["key"] == "pretesa" and civ["institution_claim"]["articles"] == ["1809 c.c."]
    line = T._line("1809 c.c.", E1809[0], "L'auto va restituita.", ["S2"], ["A1809cc.1"])
    a = A.analyse(civ, call=T._Model(T._reply(line, elementi=[T._el("1809 c.c.", E1809[0], "provato", ["S2"])])))
    assert a["analysis"]["linea_principale"]["articolo"] == "1809 c.c."
    assert a["analysis"]["institution_claim"]["outcome"] == "already_leading"
    assert A.civil_input(_appalto(), A.frame_matters(APPALTO_FRAME)) is None           # one matter: no civil step


def test_round_one_reads_the_civil_code_too_when_a_civil_pretesa_is_beside_the_crime(monkeypatch):
    logged = []
    monkeypatch.setattr(flow, "_log", lambda event, data: logged.append((event, data)))
    analysis = {"frame": {"areas": ["penale"]}}
    claims = flow.matters_areas(analysis, {"frame": CAR_FRAME}, " ".join(CAR))
    assert claims == [("1809 c.c.", "pretesa civile: restituzione")]       # candidates of their own, floored
    assert analysis["frame"]["areas"] == ["penale", "civile"] and "c.c." in flow.area_codes(analysis)
    assert logged[0][0] == "frame_matters_round1" and logged[0][1]["areas_after"] == ["penale", "civile"]
    assert logged[0][1]["claims"] == ["1809 c.c."]
    alone = {"frame": {"areas": ["penale"]}}
    plain = {**CAR_FRAME, "addebiti": CAR_FRAME["addebiti"][:1], "quesiti": []}
    assert flow.matters_areas(alone, {"frame": plain}, "") == [] and alone["frame"]["areas"] == ["penale"]


def test_a_frame_whose_rito_is_unverified_is_penal_by_its_settled_charge_or_the_case_s_areas():
    # the 2 Dec run of pen_auto_prestata: rito unverified, the domanda «Ha commesso un reato» with no article, the
    # restitution only in the quesiti -- read as one civil matter, so no civil step and no 1809 c.c.
    loose = {**CAR_FRAME, "rito": {}, "ruolo": {"valore": "sconosciuto"},
             "addebito_o_domanda": {"articolo": None, "descrizione": "", "frase": "Ha commesso un reato"},
             "addebiti": [{"articolo": None, "descrizione": "", "frase": "Ha commesso un reato"}],
             "quesiti": ["Ha commesso un reato e posso denunciarlo?",
                         "Come faccio a riavere l'automobile o almeno il suo valore?"]}
    text = "Ho prestato la mia automobile al vicino. Non me l'ha restituita e l'ha venduta."
    assert [m["matter"] for m in A.frame_matters(loose, text)] == ["civile"]
    by_charge = A.frame_matters(loose, text, charge="646 c.p.")
    assert by_charge[0] == {"matter": "penale", "charge": "646 c.p."}
    assert by_charge[1]["articles"] == ["1809 c.c."] and by_charge[1]["contract"] == "comodato"
    assert [m["matter"] for m in A.frame_matters(loose, text, penal_hint=True)] == ["penale", "civile"]
    civil = {**loose, "rito": {"valore": "civile"}}
    assert [m["matter"] for m in A.frame_matters(civil, text, penal_hint=True)] == ["civile"]    # a verified rito wins
    # the 2 Dec re-run: the frame's rito «sconosciuto» -- unverified, so the settled charge (624 c.p. there) decides
    unknown = {**loose, "rito": {"valore": "sconosciuto", "intake": "sconosciuto"}}
    assert [m["matter"] for m in A.frame_matters(unknown, text, charge="624 c.p.")] == ["penale", "civile"]
    assert [m["matter"] for m in A.frame_matters(unknown, text, penal_hint=True)] == ["penale", "civile"]
    assert A.frame_matters(unknown, text) == [{"matter": "civile"}]


def test_the_claim_articles_are_round_one_candidates_kept_graded_first_and_floored():
    from src.rag import matter_floor
    rows = [{"_article": ("646", "c.p."), "_grade": 3}]
    out: dict = {}
    fetched = []

    def fetch(refs):
        fetched.append(list(refs))
        return [{"_article": ("1809", "c.c."), "s": {"plain_text": ART_1809}}]
    got = flow.claim_rows(None, [], None, rows, [("1809 c.c.", "pretesa civile: restituzione")], out, fetch=fetch)
    assert fetched == [[("1809", "c.c.")]] and out["frame_claims"]["added"] == ["1809 c.c."]
    claim = next(r for r in got if r["_article"] == ("1809", "c.c."))
    assert claim["_claim"] == "pretesa civile: restituzione" and "frame_claim" in flow.found_by(claim)
    gated = flow.keep_co_cited(got, [rows[0]], "area_gate", out)                # a gate dropped it: back
    assert claim in gated
    assert flow.claim_keep(gated, ["646 c.p."], out) == ["646 c.p.", "1809 c.c."]
    claim["_grade"] = 1
    log = matter_floor.apply(gated, "", claims=[("1809 c.c.", "pretesa civile: restituzione")])
    assert claim["_grade"] == 2 and claim["_grade_grader"] == 1
    assert log["raised"] == [{"article": "1809 c.c.", "grader_grade": 1, "rulings": 0,
                              "matter": "pretesa civile: restituzione"}]


def test_the_contract_is_resolved_is_a_pretesa_of_risoluzione():
    frame = {"rito": {"valore": "civile"}, "addebiti": [{"articolo": None, "descrizione": "",
                                                         "frase": "«il contratto è risolto?»"}]}
    assert A.claim_of(frame, "", "")["entry"]["articles"] == ["1453 c.c.", "1454 c.c."]


def _verified_two_parts():
    return {"analysis": {"linea_principale": {"articolo": "646 c.p.", "stato": "verificata"},
                         "elementi": {"646 c.p.": [{"elemento": "si appropria della cosa altrui", "esito": "provato",
                                                    "cita_fatti": ["S2"]}]}},
            "parts": [{"matter": "civile", "pretesa": "riavere l'automobile", "status": "ok",
                       "analysis": {"linea_principale": {"articolo": "1809 c.c.", "stato": "verificata"},
                                    "elementi": {"1809 c.c.": [{"elemento": E1809[0], "esito": "provato",
                                                                "cita_fatti": ["S2"]}]}}}]}


def test_the_writer_gets_the_civil_line_and_writes_two_parts(monkeypatch):
    v = _verified_two_parts()
    assert O.line_labels(v) == ["646 c.p.", "1809 c.c."] and O._line_of(v, "1809 c.c.")[0] == "civile"
    assert O.element_lines(v, "1809 c.c.", {"S2": "Caio non restituì l'auto."}) == [      # 79.19.38.1 (C1): quoted
        f"- {E1809[0]}: provato (fatti del caso: «Caio non restituì l'auto.»)"]
    given = {"lines": ["646 c.p.", "1809 c.c."]}
    assert O.status_line("1809 c.c.", given, v, {}) == "linea verificata (civile)"
    assert O.status_line("646 c.p.", given, v, {}) == "linea verificata (principale)"
    assert O.system_text(False, two_parts=True) == O.SYSTEM + "\n" + O.TWO_PARTS_RULE
    monkeypatch.setattr(O, "material", lambda st, ver: {"lines": ["646 c.p.", "1809 c.c."], "general_part": [],
                                                        "grade3": [], "grade2": [], "grade2_why": {}})
    seen = {}

    def call(messages, max_tokens):
        seen.update(system=messages[0].content, human=messages[-1].content)
        return "A) Il profilo penale. B) Il profilo civile."
    rows = [{"_article": ("646", "c.p."), "s": {"plain_text": A13.ART_646, "titolo_articolo": "Appropriazione indebita"}},
            {"_article": ("1809", "c.c."), "s": {"plain_text": ART_1809, "titolo_articolo": "Restituzione"}}]
    out = O.write({"records": {"646 c.p.": {"grade": 3}, "1809 c.c.": {"grade": 2}}, "applicability": {"verdicts": {}}},
                  v, rows, " ".join(CAR), "", call=call)
    assert O.TWO_PARTS_RULE in seen["system"] and "STATO: linea verificata (civile)" in seen["human"]
    assert out["parts"] == [{"matter": "civile", "pretesa": "riavere l'automobile", "lines": ["1809 c.c."]}]
    assert O.civil_parts({"analysis": v["analysis"]}) == [] and "parts" not in O.write(
        {"records": {"646 c.p.": {"grade": 3}}, "applicability": {"verdicts": {}}}, {"analysis": v["analysis"]}, rows,
        "", "", call=call)


def test_the_flow_runs_the_civil_step_beside_the_penal_one_and_logs_the_matters(monkeypatch):
    logged = []
    monkeypatch.setattr(flow, "_log", lambda event, data: logged.append((event, data)))
    inp = A.make_input(CAR_FRAME, CAR_NORMS, T._sents(CAR), CAR_FRAME["quesiti"], client="Marco Neri",
                       client_roles=["persona offesa"])
    monkeypatch.setattr(A, "enabled", lambda: True)
    monkeypatch.setattr(A, "inputs", lambda state: inp)
    penal = {"status": "ok", "analysis": {"linea_principale": {"articolo": "646 c.p.", "stato": A.VERIFIED},
                                          "linea_subordinata": None, "elementi": {}}, "counters": {}}
    civil = {"status": "ok", "analysis": {"linea_principale": {"articolo": "1809 c.c.", "stato": A.VERIFIED},
                                          "linea_subordinata": None, "elementi": {}}, "counters": {}, "seconds": 1.0}
    monkeypatch.setattr(A, "run", lambda state, inp=None, started=None: penal)
    seen = []
    monkeypatch.setattr(A, "analyse", lambda i, call=None, started=None: (seen.append(i), civil)[1])
    state: dict = {}
    v = flow.analysis_step_run(state)
    assert [m["matter"] for m in state["frame_matters"]] == ["penale", "civile"]
    assert [n["article"] for n in seen[0]["norms"]] == ["1809 c.c."]
    assert v["parts"][0]["matter"] == "civile" and O.line_labels(v) == ["646 c.p.", "1809 c.c."]
    assert state["analysis_step"]["civil"]["pretesa"] == "riavere l'automobile"
    events = dict(logged)
    assert [m["matter"] for m in events["frame_matters"]["matters"]] == ["penale", "civile"]
    assert events["analysis_step_civil"]["lines"] == ["1809 c.c.", ""]


# --- the loan: comodato or mutuo by what is lent (data/contract_types.json, Flav 2 Dec) ----------------------------------

@pytest.mark.parametrize("words, name", [
    ("Marco ha prestato la sua automobile a Luca", "comodato"),
    ("ha dato in prestito il trattore al vicino", "comodato"),
    ("le prestava la sua casa al mare", "comodato"),
    ("contratto di comodato", "comodato"),
    ("ha prestato 5.000 euro a Luca", "mutuo"),
    ("un prestito di 3.000 euro", "mutuo"),
    ("ha preso in prestito 500 euro", "mutuo"),
    ("ha prestato denaro al fratello", "mutuo"),
    ("presta servizio presso la ditta", None),
    ("il prestatore di lavoro", None),
])
def test_a_thing_lent_is_a_comodato_money_lent_a_mutuo(words, name):
    assert (O.type_named(words) or {}).get("name") == name


def test_the_car_lent_and_not_returned_claims_1809_without_the_word_comodato():
    car = ["Marco Neri ha prestato la sua automobile al vicino Luca Fanti per due settimane.",
           "Scadute le due settimane, Luca Fanti non l'ha restituita e l'ha venduta a un rivenditore.",
           "Marco Neri vuole denunciarlo e riavere l'automobile."]
    frame = {**CAR_FRAME, "addebiti": [CAR_FRAME["addebiti"][0],
                                       {"articolo": None, "descrizione": "riavere l'automobile", "frase": car[2],
                                        "citazione": [car[2]]}]}
    civ = [m for m in A.frame_matters(frame, " ".join(car)) if m["matter"] == "civile"]
    assert civ == [{"matter": "civile", "pretesa": "riavere l'automobile", "entry": "restituzione",
                    "articles": ["1809 c.c."], "contract": "comodato"}]


# --- when the step fails: the settled charge first (Flav, 2 Dec) --------------------------------------------------------

ART_640 = ("Chiunque, con artifizi o raggiri, inducendo taluno in errore, procura a sé o ad altri un ingiusto profitto "
           "con altrui danno, è punito con la reclusione.")


def _car_inp(settled="646 c.p."):
    norms = [T._norm("640 c.p.", ART_640, "Truffa", ["artifizi o raggiri"], "T")] + CAR_NORMS
    inp = A.make_input(CAR_FRAME, norms, T._sents(CAR), CAR_FRAME["quesiti"], client="Marco Neri",
                       client_roles=["persona offesa"])
    inp["settled_charge"] = settled
    return inp


def test_when_the_step_fails_the_settled_charge_leads_and_the_graded_articles_only_without_one(monkeypatch):
    logged = []
    monkeypatch.setattr(A, "_log", lambda event, data: logged.append((event, data)))
    for status in ("malformed", "timeout", "failed"):
        line = A.view({"status": status}, _car_inp())["analysis"]["linea_principale"]
        assert line["articolo"] == "646 c.p." and line["regola"] == A.SETTLED_RULE and line["stato"] == A.FRAME_LINE
    assert ("analysis_step_fallback", {"status": "failed", "by": A.SETTLED_RULE, "settled_charge": "646 c.p.",
                                       "article": "646 c.p."}) in logged
    # no settled charge, or one that is no record: the graded articles, as before (640 c.p., the first fitted norm)
    assert A.view({"status": "malformed"}, _car_inp(""))["analysis"]["linea_principale"]["articolo"] == "640 c.p."
    assert A.view({"status": "malformed"}, _car_inp("624 c.p."))["analysis"]["linea_principale"]["articolo"] == "640 c.p."
    # the step not run at all: as before
    assert A.view({"status": A.NO_INPUT}, _car_inp())["analysis"]["linea_principale"]["articolo"] == "640 c.p."


def test_the_civil_part_s_settled_article_is_its_pretesa_s_claim_article():
    inp = _car_inp()
    civ = A.civil_input(inp, A.frame_matters(inp["frame"], " ".join(CAR)))
    assert civ["settled_charge"] == "1809 c.c."
    assert A.view({"status": "malformed"}, civ)["analysis"]["linea_principale"]["articolo"] == "1809 c.c."


def test_a_reply_with_no_json_is_kept_whole_with_its_prompt():
    prose = "Ecco la mia analisi del caso: la linea principale è l'appropriazione indebita. " * 40
    res = A.analyse(_car_inp(), call=T._Model(prose, prose))
    assert res["status"] == A.MALFORMED and [c["status"] for c in res["calls"]] == ["malformed", "malformed"]
    first = res["calls"][0]
    assert first["reply"] == prose.strip() or first["reply"] == prose
    assert first["reply_chars"] == len(first["reply"]) and first["reply_chars"] > 2000      # no longer cut at 2000
    assert first["prompt_chars"] > 1000 and [m["role"] for m in first["prompt"]][:1] == ["system"]
