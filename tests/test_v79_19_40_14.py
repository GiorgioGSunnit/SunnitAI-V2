"""79.19.40.14 (10 Dec brief):

  1  Charge and exposure need a positive fit: an offence neither the case nor the user names is charged only on a
     verified «sì»; «nominata nell'addebito o nella domanda del caso» only where the case or the user names it.

Synthetic records, cases and judgments (invented facts; the articles are the codes' own numbers); the graph and the
model stubbed.
"""
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402

from src.rag import applicability  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import issue_records  # noqa: E402
from src.rag import posture  # noqa: E402


@pytest.fixture(autouse=True)
def _line_list_of_79_19_40_20(monkeypatch):
    """79.19.40.21: these tests read the line step's list before LINE_LIST_ORDER (the roads' order, an R record may
    lead, the rito's articles and a «no» listed as before)."""
    monkeypatch.setenv("LINE_LIST_ORDER", "false")


PROVATO, DA_PROVARE = flow.PROVATO, flow.DA_PROVARE


def _rec(rubrica, *statuses):
    reqs = [{"kind": "requisito", "comma": 1, "text": f"elemento {i}", "status": st} for i, st in enumerate(statuses, 1)]
    rec = {"rubrica": rubrica, "requisites": reqs}
    rec["verdict"] = issue_records.verdict(rec)
    return rec


# --- 1  the charge needs a positive fit ----------------------------------------------------------------------------------

CASE_1 = "Tizio riceve in prestito da Caio un'automobile e non la restituisce alla scadenza concordata."
PENAL = {"family": "penale", "role": "imputato"}


def _judgment(article, fit, state=applicability.STATE_VERIFIED, cita=("S1",)):
    return {"article": article, "fit": fit, "verified": state == applicability.STATE_VERIFIED, "state": state,
            "cita_fatti": list(cita), "reason": "" if cita else "cita_fatti mancante"}


def _state_1(judgments, case=CASE_1, rubricated=("Appropriazione indebita",)):
    records = {"646 c.p.": _rec("Appropriazione indebita", PROVATO, DA_PROVARE),
               "624 c.p.": _rec("Furto", DA_PROVARE)}
    state = {"records": records, "text": case, "analysis": {flow.CASE_KEY: case},
             "read": {"hypotheses": [{"line": "principale", "rubricated": list(rubricated), "institutions": []}],
                      "alternatives": []}}
    if judgments is not None:
        state["applicability"] = {"judgments": list(judgments), "verdicts": {}}
    return state


@pytest.fixture
def fit_on(monkeypatch):
    monkeypatch.setattr(applicability, "enabled", lambda: True)


def test_a_rubrica_match_with_a_verified_si_is_charged(fit_on):
    state = _state_1([_judgment("646 c.p.", "si")])
    posture.mark_sides(state, PENAL)
    assert state["charge"]["article"] == "646 c.p." and state["charge"]["rule"] == "rubrica_match"
    assert state["records"]["646 c.p."]["charged"] == 1
    assert state["records"]["646 c.p."]["side_why"] == posture.FIT_WHY     # not «nominata»: the case names no article


@pytest.mark.parametrize("judgment", [
    _judgment("646 c.p.", "no", applicability.STATE_WEAK, cita=()),         # the discarded «no» (cita_fatti mancante)
    _judgment("646 c.p.", "no"),                                             # a verified «no»
    _judgment("646 c.p.", "si", applicability.STATE_WEAK, cita=()),          # a «sì» with no fact cited
    _judgment("646 c.p.", "si", applicability.STATE_UNVERIFIED),
    _judgment("646 c.p.", "dipende"),
])
def test_anything_but_a_verified_si_leaves_the_offence_out_of_the_charge(fit_on, judgment):
    state = _state_1([judgment])
    out = posture.mark_sides(state, PENAL)
    assert state["charge"]["article"] == "" and state["charge"]["rule"] == posture.NO_CHARGE_RULE
    assert state["charge"]["unconfirmed"] == ["646 c.p."]
    assert out["charged"] == [] and out["exposure"] == ""
    assert not state["records"]["646 c.p."].get("charged") and state["records"]["646 c.p."]["side"] == "weapon"
    assert state["block_counters"]["charge_fit_unconfirmed"] == 1


def test_an_unjudged_offence_waits_for_the_topup_and_is_charged_on_its_si(fit_on):
    state = _state_1([])
    posture.mark_sides(state, PENAL)
    assert state["charge"]["unconfirmed"] == ["646 c.p."] and not state["records"]["646 c.p."].get("charged")

    def judge(norms, facts, role, **_):
        return {"judgments": [{**_judgment("646 c.p.", "si")}]}
    done = flow.fit_charged_topup(state, PENAL, [], judge=judge)
    assert done == ["646 c.p."]
    posture.mark_sides(state, PENAL)            # the flow's rerun (record_sides_after_fit)
    assert state["charge"]["article"] == "646 c.p." and "unconfirmed" not in state["charge"]
    assert state["records"]["646 c.p."]["charged"] == 1


def test_the_user_naming_the_article_needs_no_fit(fit_on):
    case = CASE_1 + " Il PM contesta a Tizio l'art. 646 c.p."
    state = _state_1([_judgment("646 c.p.", "no", applicability.STATE_WEAK, cita=())], case=case)
    posture.mark_sides(state, PENAL)
    assert state["charge"]["article"] == "646 c.p." and state["charge"]["rule"] == "user_article"
    assert state["records"]["646 c.p."]["side_why"] == posture.NAMED_WHY


def test_with_the_judgment_off_the_charge_is_as_before(monkeypatch):
    monkeypatch.setattr(applicability, "enabled", lambda: False)
    state = _state_1([_judgment("646 c.p.", "no", applicability.STATE_WEAK, cita=())])
    posture.mark_sides(state, PENAL)            # APPLICABILITY_FIT off: unchanged
    assert state["charge"]["article"] == "646 c.p."
    assert state["records"]["646 c.p."]["side_why"] == posture.READ_WHY


def test_a_confirmed_article_takes_the_lead_from_an_unconfirmed_one(fit_on):
    state = _state_1([_judgment("646 c.p.", "no"), _judgment("624 c.p.", "si")],
                     rubricated=("Appropriazione indebita", "Furto"))
    posture.mark_sides(state, PENAL)
    assert state["charge"]["article"] == "624 c.p." and state["charge"]["unconfirmed"] == ["646 c.p."]


# --- 2  the stage after a stated judgment ----------------------------------------------------------------------------------

from src.rag import intake  # noqa: E402
from src.rag import render_computed  # noqa: E402


@pytest.mark.parametrize("case", [
    "Tizio è stato condannato dal Tribunale di Alfa a un anno di reclusione per furto. Vuole sapere come difendersi.",
    "Con sentenza n. 12/2027 il Tribunale di Beta ha assolto Caio; la parte civile chiede che cosa può fare.",
    "Il Tribunale di Gamma ha rigettato la domanda di risarcimento proposta da Mevio contro Sempronio.",
    "Il giudice di pace ha condannato Tizio al pagamento di 3.000 euro.",
])
def test_a_judgment_stated_as_given_is_the_appeal_stage(case):
    assert intake.judgment_given(case)
    for early in ("primo_grado", "pre_filing", "indagini", "", intake.UNKNOWN):
        assert intake.stage_after_judgment(early, case)[0] == "impugnazione"
    assert intake.stage_after_judgment("esecuzione", case)[0] == "esecuzione"


@pytest.mark.parametrize("case", [
    "Il PM chiede la condanna di Tizio per furto; l'udienza è fissata al 3 marzo.",
    "Tizio rischia di essere condannato per appropriazione indebita.",
    "Se Tizio venisse condannato, potrebbe chiedere la sospensione condizionale?",
    "Tizio ha ricevuto un decreto penale di condanna per guida senza patente.",
    "Caio ha notificato a Mevio un decreto ingiuntivo, poi il giudice ha accolto il ricorso per ingiunzione.",
    "Tizio, già condannato in passato per furto, è ora imputato di ricettazione; il dibattimento è in corso.",
])
def test_no_judgment_given_leaves_the_stage(case):
    assert intake.judgment_given(case) == ""
    assert intake.stage_after_judgment("primo_grado", case)[0] == "primo_grado"


def test_resolve_moves_a_frame_first_instance_to_the_appeal():
    case = "Tizio è stato condannato dal Tribunale di Alfa per lesioni personali. Il difensore valuta i passi successivi."
    got = intake._resolve({"rito": "penale", "role": "imputato", "stage": "primo_grado",
                           "confidence": {"stage": intake.FRAME, "rito": intake.RULE, "role": intake.RULE}},
                          {flow.CASE_KEY: case})
    assert got["stage"] == "impugnazione" and got["stage_was"] == "primo_grado"
    assert got["confidence"]["stage"] == intake.RULE and "condannat" in got["stage_judgment"]


def test_the_appeal_stage_shows_the_appeal_blocks_and_no_first_instance_rite():
    late = {"rito": "penale", "family": "penale", "role": "imputato", "stage": "impugnazione", "entry": {},
            "prior_decisions": []}
    titles = [t for t, _ in render_computed.stage_blocks(late)]
    assert "Termini" in titles and "Atto" in titles and render_computed.RITES_TITLE not in titles
    rites = [{"id": "abbreviato", "status": "ammesso", "why": "", "charge": "582 c.p."}]
    assert render_computed.accused_rites(late, rites) is None
    trial = {**late, "stage": "primo_grado"}
    assert render_computed.RITES_TITLE in [t for t, _ in render_computed.stage_blocks(trial)]
    civil = {"rito": "civile", "family": "civile", "role": "convenuto", "stage": "impugnazione", "entry": {},
             "prior_decisions": []}
    assert "Termini" in [t for t, _ in render_computed.stage_blocks(civil)]


# --- 4  the writer checks' removals: logged one per line, made cleanly ------------------------------------------------------

from src.rag import opinion_writer as W  # noqa: E402


def test_a_stripped_citation_takes_its_clause_with_it():
    text = "Il recesso è legittimo, come confermato dalla pronuncia Cass. n. 123/2020, perché la consegna è mancata."
    out, log = W.checks(text, ["1453 c.c."], "", None)
    assert "pronuncia" not in out and "come confermato" not in out
    assert out.startswith("Il recesso è legittimo") and "consegna è mancata" in out
    assert log["rulings_stripped"] and log["ruling_clause_removed"]
    assert "come confermato dalla pronuncia" in log["ruling_clause_removed"][0]["clause"]


def test_a_sentence_leaning_on_a_stripped_ruling_goes_whole():
    text = ("Il termine decorre dalla scoperta del vizio. La Suprema Corte (Cass. n. 456/2019) ha affermato che "
            "la denuncia è tempestiva. Il committente può agire.")
    out, log = W.checks(text, [], "", None)
    assert "Suprema Corte" not in out and "denuncia è tempestiva" not in out
    assert out == "Il termine decorre dalla scoperta del vizio. Il committente può agire."
    assert len(log["ruling_sentence_removed"]) == 1


def test_a_sentence_on_case_law_in_general_stands_without_the_estremi():
    out, log = W.checks("La giurisprudenza (Cass. n. 123/2020) esclude il reato quando manca il profitto.", [], "", None)
    assert out == "La giurisprudenza esclude il reato quando manca il profitto." and not log["ruling_sentence_removed"]


def test_a_kept_citation_keeps_its_clause():
    text = "Il recesso è legittimo, come confermato da Cass. n. 123/2020."
    out, log = W.checks(text, [], "", None, rulings=["Cass. n. 123/2020"])
    assert "come confermato da Cass. n. 123/2020" in out and not log["ruling_clause_removed"]


def test_a_removed_point_leaves_no_empty_point_and_the_list_is_renumbered():
    text = ("Le iniziative possibili:\n1. Diffida al venditore ai sensi dell'art. 1453 c.c.\n"
            "2. Azione ex art. 9999 c.c. per altro titolo.\n3. Ricorso al giudice competente ai sensi dell'art. 1453 c.c.")
    out, log = W.checks(text, ["1453 c.c."], "", None)
    lines = out.split("\n")
    assert lines == ["Le iniziative possibili:", "1. Diffida al venditore ai sensi dell'art. 1453 c.c.",
                     "2. Ricorso al giudice competente ai sensi dell'art. 1453 c.c."]
    assert log["renumbered"] == [{"was": [1, 3], "now": [1, 2]}]


def test_a_point_whose_first_sentence_goes_keeps_its_marker():
    text = "- Si applica l'art. 9999 c.c. al caso. Il venditore risponde dei vizi.\n- Altro punto."
    out, _ = W.checks(text, [], "", None)
    assert out.split("\n")[0] == "- Il venditore risponde dei vizi."


def test_a_point_left_with_only_its_heading_goes():
    text = "1. **Rimedi**: l'art. 9999 c.c. consente la risoluzione.\n2. **Rischi**: la prova del vizio."
    out, log = W.checks(text, [], "", None)
    assert out == "1. **Rischi**: la prova del vizio." and log["renumbered"] == [{"was": [2], "now": [1]}]


def test_a_paragraph_reduced_to_its_marker_and_heading_goes():
    text = "Testo.\n2. **Rimedi**: Si applica l'art. 9999 c.c. al caso.\n3. **Rischi**: la prova del vizio."
    out, log = W.checks(text, [], "", None)
    assert "Rimedi" not in out and log["empty_point_removed"]
    assert out.split("\n")[-1] == "2. **Rischi**: la prova del vizio."


def test_every_removal_is_one_log_line_with_its_check_and_reason(monkeypatch):
    seen = []
    monkeypatch.setattr("src.rag.verbose_logger.vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    text = "L'art. 9999 c.c. si applica. Il recesso è legittimo, come affermato dalla sentenza Cass. n. 1/2020."
    _, log = W.checks(text, [], "", None)
    entries = W.removal_entries(log)
    assert {e["check"] for e in entries} == {"articles_removed", "rulings_stripped", "ruling_clause_removed"}
    assert all(e["text"] and e["reason"] for e in entries)
    W.log_removals(entries)
    assert [e for e, _ in seen] == ["writer_removal"] * len(entries)
    assert seen[0][1]["check"] == "articles_removed" and "9999 c.c." in seen[0][1]["reason"]


# --- 5  an institute's name is never replaced by a law's citation ------------------------------------------------------------

from src.rag import corpus_laws  # noqa: E402

INVENTED = {"laws": {"d.l. 77/2031": {"number": "77", "year": "2031", "aliases": [],
                                     "archive_names": ["Composizione Concordata delle Liti 2026"]},
                     "l. 88/2032": {"number": "88", "year": "2032", "aliases": [],
                                    "archive_names": ["Legge sulle liti condominiali 2026"]}},
            "codes": {}}


@pytest.fixture
def invented_laws(monkeypatch):
    monkeypatch.setattr(corpus_laws, "expected", lambda: INVENTED)
    corpus_laws._TITLES.clear()
    yield
    corpus_laws._TITLES.clear()


def test_the_institute_in_words_stays_and_the_title_becomes_the_citation(invented_laws):
    text = ("**Composizione concordata delle liti obbligatoria**\nOccorre l'invito alla composizione concordata delle "
            "liti. Si veda la Composizione Concordata delle Liti 2026 e la disciplina (Composizione Concordata delle "
            "Liti); la Composizione Concordata delle Liti prevede un termine.")
    log = []
    out = corpus_laws.cite_titles(text, log)
    assert out.startswith("**Composizione concordata delle liti obbligatoria**")
    assert "l'invito alla composizione concordata delle liti." in out
    assert out.count("d.l. 77/2031") == 3 and "d.l. 77/2031 obbligatoria" not in out


def test_a_name_that_names_a_law_is_cited_in_any_case(invented_laws):
    out = corpus_laws.cite_titles("Si applica la legge sulle liti condominiali, art. 3.")
    assert out == "Si applica la l. 88/2032, art. 3."


def test_law_named():
    assert corpus_laws.law_named("Codice della strada") and corpus_laws.law_named("Testo unico in materia edilizia")
    assert corpus_laws.law_named("Licenziamenti Individuali L. 604/1966")
    assert not corpus_laws.law_named("Negoziazione Assistita") and not corpus_laws.law_named("Mediazione Civile")


# --- 8  an administrative case: the challenged act fixes the lead ------------------------------------------------------------

import json  # noqa: E402

from src.rag import analysis_step as A  # noqa: E402
from src.rag import line_step as L  # noqa: E402

ADMIN_CASE = ("La società Delta aveva ottenuto dal Comune di Alfa una concessione per un chiosco. Con provvedimento del "
              "4 maggio il Comune ha revocato la concessione per ragioni di interesse pubblico. Delta chiede come "
              "difendersi.")


# 79.19.40.15 (item 2): the act is the intake call's reading (intake.read_act), no longer a wording match -- these
# tests give the reading the call would return


def _reading(kind, sentence, words=""):
    return {"asked": True, "kind": kind, "sentence": sentence, "words": words}


@pytest.mark.parametrize("sentence,kind,words", [
    ("Con provvedimento del 4 maggio il Comune ha revocato la concessione per ragioni di interesse pubblico.",
     "revoca", "revocato"),
    ("L'amministrazione ha respinto l'istanza di permesso di costruire presentata da Caio.", "diniego", "ha respinto"),
    ("La stazione appaltante ha escluso l'impresa Beta dalla gara per un'irregolarità contributiva.", "esclusione",
     "ha escluso"),
    ("Il Comune non ha mai risposto all'istanza presentata da Mevio sei mesi fa.", "silenzio", "non ha mai risposto"),
])
def test_the_act_the_administration_adopted_is_read(sentence, kind, words):
    act, why = intake.read_act(_reading(kind, sentence, words), f"Premessa del caso. {sentence} Cosa fare?")
    assert act["kind"] == kind and why == "" and act["sentence"] == sentence


@pytest.mark.parametrize("sentence,kind,words,why", [
    ("Il Comune potrebbe revocare la concessione se il canone non viene pagato.", "revoca", "revocare",
     "hypothetical"),
    ("Delta intende chiedere al TAR l'annullamento del bando del Comune.", "annullamento d'ufficio", "annullamento",
     "requested"),
])
def test_no_act_where_the_administration_adopted_none(sentence, kind, words, why):
    assert intake.read_act(_reading(kind, sentence, words), sentence) == ({}, why)


def test_resolve_records_the_act_on_an_administrative_case_only():
    reading = _reading("revoca", "Con provvedimento del 4 maggio il Comune ha revocato la concessione per ragioni di "
                                 "interesse pubblico.", "revocato")
    got = intake._resolve({"rito": "amministrativo", "role": "attore", "stage": "pre_filing", "act_reading": reading,
                           "confidence": {"rito": intake.RULE, "role": intake.RULE}}, {flow.CASE_KEY: ADMIN_CASE})
    assert got["challenged_act"]["kind"] == "revoca"
    assert got["challenged_act"]["articles"] == ["21-quinquies l. 241/1990"]
    civil = intake._resolve({"rito": "civile", "role": "attore", "stage": "pre_filing", "act_reading": reading,
                             "confidence": {"rito": intake.RULE, "role": intake.RULE}}, {flow.CASE_KEY: ADMIN_CASE})
    assert "challenged_act" not in civil


def _admin_act():
    return intake.read_act(_reading("revoca", "Il Comune ha revocato la concessione per ragioni di interesse pubblico.",
                                    "revocato"), ADMIN_CASE + " Il Comune ha revocato la concessione per ragioni di "
                                                              "interesse pubblico.")[0]


ADMIN_FACTS = [{"id": "S1", "text": "La società Delta aveva ottenuto dal Comune di Alfa una concessione per un chiosco."},
               {"id": "S2", "text": "Il Comune ha revocato la concessione per ragioni di interesse pubblico."}]


def _admin_inp(act=True, user_named=(), fit_no=False, act_grade=2):
    frame = {"rito": {"valore": "amministrativo"}, "ruolo": {"valore": "ricorrente"}, "cliente": {"nome": "Delta"}}
    arts = ("822 c.c.", "21-quinquies l. 241/1990", "3 l. 241/1990")
    norms = [{"article": a, "rubrica": r, "text": f"Testo dell'art. {a}."}
             for a, r in zip(arts, ("Demanio pubblico", "Revoca del provvedimento", "Motivazione del provvedimento"))]
    if fit_no:
        norms[1].update(fit_no_verified=True, fit_check={"fit": "no", "state": "verified", "cita_fatti": ["S2"],
                                                         "perche": "Non è una revoca."})
    inp = A.make_input(frame, norms, ADMIN_FACTS, ["Come può difendersi Delta?"], "Delta")
    inp.update(graded=[{"article": "822 c.c.", "grade": 3}, {"article": "21-quinquies l. 241/1990", "grade": act_grade},
                       {"article": "3 l. 241/1990", "grade": 2}],
               places={"822 c.c.": {"rerank": 1}, "21-quinquies l. 241/1990": {"rerank": 3}}, settled_charge="",
               aliases={}, contract_type={}, frame_matters=[], user_named=list(user_named),
               challenged_act=_admin_act() if act else {})
    return inp


def test_the_act_s_rule_is_the_first_candidate_and_fixed():
    inp = _admin_inp()
    cands, others = L.line_candidates(inp)
    assert (cands[0]["article"], cands[0]["road"]) == ("21-quinquies l. 241/1990", "atto impugnato: revoca")
    fixed = L.fixed_act(inp, cands)
    assert fixed["fixed"] and fixed["id"] == cands[0]["id"] and fixed["kind"] == "revoca"
    assert "disciplina l'atto impugnato (revoca)" in L.human_text(inp, cands, others)


def test_the_reply_s_linea_on_the_matter_s_rule_is_a_subordinate(events):
    inp = _admin_inp()
    cands, _ = L.line_candidates(inp)
    matter = next(c["id"] for c in cands if c["article"] == "822 c.c.")
    act_id = next(c["id"] for c in cands if c["article"] == "21-quinquies l. 241/1990")
    reply = [{"id": matter, "ruolo": "linea", "perché": "Il chiosco è su suolo demaniale."},
             {"id": act_id, "ruolo": "subordinata", "perché": "La revoca va motivata."}]
    res = L.analyse(inp, call=T36_replies(json.dumps(reply)))
    assert res["analysis"]["linea_principale"]["articolo"] == "21-quinquies l. 241/1990"
    assert [x["articolo"] for x in res["analysis"][A.SUBORDINATES]] == ["822 c.c."]
    logged = [d for e, d in events if e == "act_fixed"]
    assert len(logged) == 1 and logged[0]["fixed"] and logged[0]["fixed_lead"] and logged[0]["kind"] == "revoca"
    assert res["counters"]["line_step_act_fixed"] == 1


@pytest.mark.parametrize("kw,why", [({"user_named": ["822 c.c."]}, "user_named"), ({"fit_no": True}, "fit_no")])
def test_a_user_named_rule_or_a_no_on_the_act_s_rule_leaves_the_choice(kw, why):
    inp = _admin_inp(**kw)
    cands, others = L.line_candidates(inp)
    fixed = L.fixed_act(inp, cands)
    assert not fixed["fixed"] and fixed["why"] == why
    assert "disciplina l'atto impugnato" not in L.human_text(inp, cands, others)


def test_an_act_whose_rules_are_not_graded_fixes_nothing(events):
    inp = _admin_inp(act_grade=1)
    cands, _ = L.line_candidates(inp)
    assert not any(c["road"].startswith("atto impugnato") for c in cands)
    got = L.fixed_act(inp, cands)
    for k in ("sentence", "quoted", "match"):       # 79.19.40.16 (item 4): the matched sentence, logged with the act
        got.pop(k, None)
    assert got == {"kind": "revoca", "words": "revocato", "articles": ["21-quinquies l. 241/1990"],
                   "id": "", "article": "", "fixed": False, "why": "not_graded"}


def test_no_act_no_change():
    inp = _admin_inp(act=False)
    cands, others = L.line_candidates(inp)
    assert L.fixed_act(inp, cands) == {} and not any(c["road"].startswith("atto") for c in cands)


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(A, "_log", lambda event, data: got.append((event, data)))
    return got


def T36_replies(text):
    def call(messages, kwargs):
        return text
    return call
