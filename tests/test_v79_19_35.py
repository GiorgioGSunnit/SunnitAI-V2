"""v79.19.35 -- the fit's «no» rule narrowed (Flav, 2 Dec: «contenuto non nei periodi citati» is no failed check of a
«no»); rows 122-131 (the PM's cases of 1-2 Dec), 138-142 (the 79.19.33 review), 144; the gates the .34 run showed
redundant or harmful, behind GATES_LEGACY. Synthetic fixtures only (invented names and facts); no model, no graph, no
database.
"""

import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pytest  # noqa: E402

import test_v79_13_applicability as A13  # noqa: E402
from src.rag import applicability as ap  # noqa: E402


# --- the fit: a «no» citing its facts stays verified ----------------------------------------------------------------

def test_a_no_citing_its_facts_with_content_beyond_them_stays_verified_and_removes():
    item = A13._item("588 c.p.", "no", "Tizio e Caio (S1) erano soltanto due: la rissa richiede almeno tre persone.",
                     cf=["S1"])
    res = ap.judge([A13.RISSA], A13.FACTS_RISSA, "imputato", call=A13._fake(lambda labels: A13._reply(item)))
    j = res["judgments"][0]
    assert j["reason"].startswith("contenuto non nei periodi citati")
    assert j["state"] == ap.STATE_VERIFIED and j.get("failing") != ap.CHECK_FAILED
    assert res["counters"]["fit_no_check_failed"] == 0
    assert ap.counts_for_no(ap.second_judge(res)["588 c.p."], 2)


def test_a_no_with_no_fact_cited_is_still_unverified():
    quote = "Chiunque partecipa a una rissa è punito"
    item = A13._item("588 c.p.", "no", f"Il testo dice «{quote}», ma qui nessuno ha partecipato.", cf=[])
    res = ap.judge([A13.RISSA], A13.FACTS_RISSA, "imputato", call=A13._fake(lambda labels: A13._reply(item)))
    assert res["judgments"][0]["state"] == ap.STATE_UNVERIFIED and res["counters"]["fit_no_check_failed"] == 1
    assert ap.CHECK_FAILURES == ("cita_fatti mancante", "perché mancante")


# --- row 139: a ruling's passage states a rule --------------------------------------------------------------------------

from src.rag import analysis_step as A, opinion_writer as O, rulings  # noqa: E402

ELEMENTS_646 = [{"id": "E1", "text": "si appropria del denaro o della cosa mobile altrui", "article": "646 c.p."}]
ART_609 = ("Il delitto è punibile a querela della persona offesa. Il termine per la proposizione della querela è di "
           "dodici mesi.")


@pytest.mark.parametrize("sentence, why", [
    ("Sostiene, in particolare, che la condotta di chi si appropria della cosa altrui integra il reato.", "party_argument"),
    ("Il ricorrente assume che chi si appropria della cosa mobile altrui risponde del reato.", "party_argument"),
    ("Non ricorrerebbe il reato quando chi si appropria della cosa altrui la restituisce.", "conditional"),
    ("Si configura il reato quando l'agente si appropria della cosa altrui, appropria- zione che rileva.", "damaged"),
    ("Si configura il reato quando l'agente si appropria.La cosa mobile altrui è del proprietario.", "damaged"),
    ("Si configura il reato quando l'agente si appropria della cosa altrui. la cosa resta del proprietario.",
     "damaged"),
])
def test_a_passage_that_is_no_rule_never_reaches_the_writer(sentence, why):
    assert rulings.sentence_filter(sentence, ELEMENTS_646) == why


def test_a_rule_passes_and_assume_rilievo_is_a_rule_verb():
    rule = "Il reato di appropriazione indebita si configura quando l'agente si appropria della cosa mobile altrui."
    assert rulings.sentence_filter(rule, ELEMENTS_646) == ""
    assert rulings.sentence_filter("La condotta di chi si appropria della cosa altrui assume rilievo penale quando "
                                   "manca il consenso.", ELEMENTS_646) == ""
    assert not rulings._DAMAGED_RE.search("Come precisato da Sez. U, cit. la condotta si configura così.")


def test_the_article_s_own_sentence_is_no_passage():
    sentence = "Il delitto è punibile a querela della persona offesa."
    assert rulings.sentence_filter(sentence, ELEMENTS_646, ART_609) == "article_sentence"
    assert rulings.sentence_filter(sentence, ELEMENTS_646) != "article_sentence"         # the text unknown: not read


def test_a_passage_ending_on_an_open_bracket_is_cut_at_the_sentence_end_before_it():
    raw = ("Il reato di appropriazione indebita si configura quando l'agente si appropria della cosa mobile altrui "
           "(Cass. Sez. 2, Sentenza n. 20540 del 29/09/2020;")
    assert rulings.cut_open_bracket(raw) == ("Il reato di appropriazione indebita si configura quando l'agente si "
                                             "appropria della cosa mobile altrui.")
    closed = "Il reato si configura (art. 646 c.p.) quando l'agente si appropria della cosa."
    assert rulings.cut_open_bracket(closed) == closed
    counts = {}
    got = rulings.candidate_sentences(raw, ELEMENTS_646, "646 c.p.", counts)
    assert got == [rulings.cut_open_bracket(raw)] and counts["bracket_cut"] == 1


# --- row 138: a citation of a given ruling says what its passage says ----------------------------------------------------

R = "Cass. pen., Sez. 2, n. 4321/2025"
PASSAGE_646 = "Il reato di appropriazione indebita si configura quando l'agente si appropria della cosa mobile altrui."


def test_a_citation_sharing_nothing_with_its_passage_is_stripped_and_logged():
    off = "La chiusura del cancello è un atto lecito che obbliga a un'indennità (Cass. pen., Sez. 2, n. 4321/2025)."
    on = "L'appropriazione della cosa mobile altrui integra il reato (Cass. pen., Sez. 2, n. 4321/2025)."
    text, log = O.checks(f"{off} {on}", [], "", None, rulings=[R], passages={R: PASSAGE_646})
    assert "4321/2025" in text.split(". ")[-1] and "indennità." in text
    assert log["rulings_ungrounded"] == [{"estremi": R, "sentence": off}]
    assert log["rulings_cited"] == [R]
    assert rulings.grounded(on, PASSAGE_646) and not rulings.grounded("La giurisprudenza ha chiarito il principio.",
                                                                      PASSAGE_646)


def test_without_passages_a_given_ruling_s_citation_stays_as_in_79_19_33():
    off = "La chiusura del cancello è un atto lecito che obbliga a un'indennità (Cass. pen., Sez. 2, n. 4321/2025)."
    text, log = O.checks(off, [], "", None, rulings=[R])
    assert "4321/2025" in text and log["rulings_ungrounded"] == [] and log["rulings_cited"] == [R]


# --- row 140: a ruling's element -- its estremi outside the cap, from a passage naming its article ------------------------

def test_a_ruling_s_element_keeps_its_estremi_whole_and_its_rule_capped():
    principio = "Si configura il reato quando l'agente " + "si appropria della cosa altrui " * 10
    lead = f"(giurisprudenza: {R}) "
    v = {"analysis": {"linea_principale": {"articolo": "646 c.p.", "stato": "verificata"},
                      "elementi": {"646 c.p.": [{"elemento": lead + principio, "esito": "contestato",
                                                 "cita_fatti": ["S2"], "ruling": R}]}}}
    line = O.element_lines(v, "646 c.p.", {"S2": "Tizio vendette l'auto."})[0]     # 79.19.38.1 (C1): quoted
    tail = ": contestato (fatti del caso: «Tizio vendette l'auto.»)"
    assert line.startswith(f"- {lead}Si configura il reato") and line.endswith(tail)
    assert len(line) - len(f"- {lead}") - len(tail) == O.ELEMENT_CHARS


def test_only_a_passage_naming_its_article_is_an_element():
    assert rulings.names_article("Ai fini dell'art. 646 c.p. la cosa è altrui quando …", "646 c.p.")
    assert rulings.names_article("Il reato di cui al 646 c.p. richiede …", "646 c.p.")
    assert not rulings.names_article("Il marchio contraffatto (art. 474 c.p.) richiede …", "648 c.p.")


# --- row 141: no ruling's date printed -----------------------------------------------------------------------------------

def test_no_ruling_s_date_is_printed_while_the_source_is_untraced():
    assert rulings.PRINT_DATES is False
    assert rulings.undated("Cass. pen., Sez. 1, n. 871/2026 (21.11.2026)") == "Cass. pen., Sez. 1, n. 871/2026"
    assert rulings.undated("Cass. civ., Sez. 3, n. 678/2026 (data n.d.)") == "Cass. civ., Sez. 3, n. 678/2026"
    assert rulings.reference({"estremi": "Cass. pen., Sez. 1, n. 871/2026 (21.11.2026)"}) == \
        "Cass. pen., Sez. 1, n. 871/2026"
    line = rulings.ruling_line({"estremi": "Cass. pen., Sez. 1, n. 871/2026 (21.11.2026)", "passage": ""})
    assert line == "- Cass. pen., Sez. 1, n. 871/2026." and "2026)" not in line
    assert rulings.estremi_printed("come Cass. pen., Sez. 1, n. 871/2026 afferma") == ["Cass. pen., Sez. 1, n. 871/2026"]
    # the record keeps the date it read
    assert rulings.render_estremi({"archive": "penale", "section": "1", "act": "S", "number": "871", "year": "2026"},
                                  "2026-11-21").endswith("(21.11.2026)")


# --- row 142: the posture's rito family is always among the families ----------------------------------------------------

from src.rag import interactive_flow as flow  # noqa: E402


def test_the_rito_s_family_joins_the_case_s_families_and_the_area_gate_keeps_the_criminal_articles():
    analysis = {"frame": {"areas": ["civile"]}}
    rows = [{"_article": ("646", "c.p.")}, {"_article": ("1803", "c.c.")}]
    kept, outside = flow.area_gate(rows, analysis, "")
    assert [r["_article"][0] for r in outside] == ["646"]                   # 79.19.33's case C run 2
    assert flow.rito_family(analysis, {"frame": {"rito": {"valore": "penale"}}}) == "penale"
    assert flow.frame_families(analysis) == ["civile", "penale"]
    kept, outside = flow.area_gate(rows, analysis, "")
    assert outside == [] and len(kept) == 2


def test_the_intake_s_rito_when_the_frame_verified_none_and_nothing_twice():
    a = {"frame": {"areas": ["civile"]}}
    assert flow.rito_family(a, {"frame": {"rito": {"valore": "sconosciuto", "intake": "penale_gdp"}}}) == "penale"
    assert flow.rito_family(a, {"frame": {"rito": {"valore": "penale"}}}) == ""          # already there
    assert flow.rito_family({"frame": {"areas": ["civile"]}}, {"frame": {"rito": {"valore": "sconosciuto"}}}) == ""
    assert flow.rito_family({"frame": {"areas": ["civile"]}}, None) == ""


# --- row 125: a line the fit verifiably said «no» to is never written -----------------------------------------------------

import test_v79_15_0_analysis as T15  # noqa: E402


def test_a_line_on_a_norm_the_fit_verifiably_rejected_is_refused():
    norms = [dict(T15.CIVIL_NORMS[0], fit_no_verified=True)] + T15.CIVIL_NORMS[1:]
    inp = T15._civil(norms=norms)
    reply = T15._reply(T15._line("1385 c.c.", T15.E1385[0], "Lucia Ferri può esigere il doppio della caparra.",
                                 ["S1"], ["A1385cc.1"]))
    got = A.verify(reply, inp)
    assert got["lines"]["linea_principale"] is None and got["counters"]["analysis_line_fit_no"] == 1
    assert any("verificato è «no»" in r["why"] for r in got["rejected"])
    plain = A.verify(reply, T15._civil())                        # the same line, no verified «no»: verified as before
    assert plain["lines"]["linea_principale"]["articolo"] == "1385 c.c."


def test_only_a_verified_no_counts():
    state = {"applicability": {"judgments": [
        {"article": "1054 c.c.", "fit": "no", "state": "verified"},
        {"article": "1671 c.c.", "fit": "no", "state": "unverified", "verified": True},
        {"article": "1453 c.c.", "fit": "no", "state": "verified_weak"},
        {"article": "1062 c.c.", "fit": "si", "state": "verified"},
        {"article": "2043 c.c.", "fit": "no", "verified": True}]}}              # no state: 79.15.0's flag
    keys = A.fit_no_verified(state)
    assert keys == {flow._key(flow._parse_label(x)) for x in ("1054 c.c.", "2043 c.c.")}


# --- row 122: a fired rule's required articles pass the scope gate with the anchors ---------------------------------------

ROOT = HERE.parent


def test_the_fired_rules_required_articles_are_read_once_each():
    analysis = {"rule_required": [("1158", "c.c."), ("1061", "c.c."), ("1158", "c.c.")]}
    assert flow.rule_required_labels(analysis) == ["1158 c.c.", "1061 c.c."]
    fired = {"fact_signals": {"fired": [{"id": "usucapione_servitu", "requires": [["1158", "c.c."], ["2043", "c.c."]]},
                                        {"id": "altra", "requires": [["1061", "c.c."]]}]}}
    assert flow.rule_required_labels(fired) == ["1158 c.c.", "2043 c.c.", "1061 c.c."]
    assert flow.rule_required_labels({}) == []


def test_the_scope_gate_is_handed_the_required_articles_with_the_anchors():
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    at = src.index("required = _isolated(\"rule_required\"")
    assert at < src.index("list(dict.fromkeys(anchor_keep + required))") < src.index("code_log[\"rule_required\"]")


# --- row 123: no «imputato» on a civil rito; a prohibition binding the counterparty, the client's role unknown ----------

from src.rag import intake, issue_records as IR  # noqa: E402

SERVIENT = ("il proprietario del fondo servente non può compiere alcuna cosa che tenda a diminuire l'esercizio della "
            "servitù o a renderlo più incomodo")


def test_an_accused_s_role_on_a_civil_rito_is_read_again():
    got = intake._resolve({"rito": "civile", "role": "imputato", "confidence": {"role": intake.MODEL}},
                          {"frame": {"areas": ["civile"]}})
    assert got["role"] not in intake.CIVIL_REREAD_ROLES and got["role_reread"] == "imputato"
    penal = intake._resolve({"rito": "penale", "role": "imputato", "confidence": {"role": intake.MODEL}},
                            {"frame": {"areas": ["penale"]}})
    assert penal["role"] == "imputato" and "role_reread" not in penal
    ruled = intake._resolve({"rito": "civile", "role": "imputato", "confidence": {"role": intake.RULE}}, {})
    assert ruled["role"] == "imputato"


def _servient_case(monkeypatch, parties):
    rows = [{"_article": ("1067", "c.c."), "_grade": 2}]
    monkeypatch.setattr(IR, "distinctive", lambda rows, analysis: {"1067 c.c.": {"comma": 2, "text": SERVIENT,
                                                                                 "kind": "requisito"}})
    call = lambda topic, reqs, sents: {r["id"]: {"sostiene": [], "contraddice": ["S1"], "manca": ""} for _, r in reqs}
    analysis = {"fact_signals": {"facts": {"client_side": "Leonardo Neri (imputato)", "parties": parties}}}
    return rows, IR.demote_contradicted(rows, "Paolo Bassi ha chiuso il cancello con un lucchetto nel 2024.", analysis,
                                        call=call)


def test_a_breach_of_the_counterparty_s_prohibition_is_no_contradiction_with_the_client_s_role_unknown(monkeypatch):
    rows, log = _servient_case(monkeypatch, [{"name": "Leonardo Neri", "role": "imputato"},
                                             {"name": "Paolo Bassi", "role": "proprietario del fondo servente"}])
    assert rows[0]["_grade"] == 2 and log["kept_breach_counterparty"] == ["1067 c.c."] and log["demoted"] == []
    rows, log = _servient_case(monkeypatch, [{"name": "Leonardo Neri", "role": "imputato"}])   # no counterparty read
    assert rows[0]["_grade"] == 1 and not log.get("kept_breach")


# --- row 124: the records the fit says «sì» to (and a fired rule's) linked though outside the chosen topics --------------

def test_a_verified_si_outside_the_chosen_topics_is_linked_and_the_rule_s_required_after_it():
    req = [{"id": "R1", "text": "opere visibili e permanenti al momento della separazione"}]
    state = {"records": {"1051 c.c.": {"requisites": req}, "1062 c.c.": {"requisites": req},
                         "1158 c.c.": {"requisites": req}, "2043 c.c.": {"requisites": req},
                         "1350 c.c.": {"requisites": req}, "1061 c.c.": {"requisites": [], "dropped": None}},
             "applicability": {"judgments": [{"article": "1062 c.c.", "fit": "si", "state": "verified"},
                                             {"article": "1350 c.c.", "fit": "no", "state": "verified"},
                                             {"article": "1051 c.c.", "fit": "si", "state": "verified"},
                                             {"article": "2043 c.c.", "fit": "si", "state": "verified_weak"}]},
             "analysis": {"rule_required": [("1158", "c.c."), ("1061", "c.c."), ("1062", "c.c.")]}}
    topics = [{"title": "Passaggio coattivo", "articles": ["1051 c.c."]}]
    assert flow.linked_after_fit(state, topics, set()) == ["1062 c.c.", "1158 c.c."]
    dead = {flow._key(flow._parse_label("1158 c.c."))}
    assert flow.linked_after_fit(state, topics, dead) == ["1062 c.c."]


def test_the_link_reads_the_fit_s_records_before_it_runs():
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    assert src.index("linked_after_fit(state, topics, dead)") < src.index("link_records(state, topics, dead, extra)")


# --- row 128: the engine's questions reach the writer -------------------------------------------------------------------

def test_the_engine_s_open_questions_are_handed_to_the_writer():
    state = {"questions": [{"id": "q1", "text": "Quando i fondi furono separati, esistevano già opere visibili?"},
                           {"id": "q2", "text": "Con quale atto e in quale anno i fondi furono separati?"},
                           {"id": "q3", "text": "Il cancello è chiuso a chiave?"},
                           {"id": "q2b", "text": "Con quale atto e in quale anno i fondi furono  separati?"}],
             "answered": {"q3": "sì"}}
    asked = O.engine_questions(state)
    assert asked == ["Quando i fondi furono separati, esistevano già opere visibili?",
                     "Con quale atto e in quale anno i fondi furono separati?"]
    human = O.human_message("Il caso.", [], "", "", "", asked)
    # 79.19.38.1 (row 175): as statements -- never a question the writer copies into the opinion
    assert f"{O.OPEN_POINTS_LEAD}:\n- Da chiarire con il cliente: quando i fondi furono separati, esistevano già opere " \
           "visibili.\n- Da chiarire con il cliente: con quale atto e in quale anno i fondi furono separati." in human
    assert O.OPEN_POINTS_LEAD not in O.human_message("Il caso.", [], "", "", "")
    many = {"questions": [{"id": f"q{i}", "text": f"Domanda {i}?"} for i in range(9)]}
    assert len(O.engine_questions(many)) == O.QUESTIONS_MAX


# --- row 129: a fired rule attached to no topic is warned and logged -----------------------------------------------------

def test_a_lost_rule_is_warned_with_its_articles(caplog):
    rules = [{"title": "Usucapione", "source": "regola usucapione_servitu", "anchor": "1158 c.c.",
              "matched": ["1061 c.c.", "1158 c.c."]},
             {"title": "Passaggio coattivo", "anchor": "1051 c.c."}]
    out = {}
    with caplog.at_level("WARNING"):
        got = flow.warn_lost_rules(["Usucapione"], rules, out, {"1061 c.c."})
    assert got == [{"rule": "Usucapione", "source": "regola usucapione_servitu", "articles": ["1158 c.c.", "1061 c.c."],
                    "graded": ["1061 c.c."]}] and out["lost_rules_detail"] == got
    assert "attached to no topic: Usucapione (1158 c.c., 1061 c.c.)" in caplog.text
    assert flow.warn_lost_rules([], rules, {}) == []


# --- the gates: removed by default, GATES_LEGACY=true restores them -------------------------------------------------------

from src.rag import feature_flags  # noqa: E402


def _material_state():
    return {"records": {"1453 c.c.": {"grade": 3}, "1460 c.c.": {"grade": 2}, "1458 c.c.": {"grade": 2},
                        "2043 c.c.": {"grade": 1}, "1176 c.c.": {}, "1175 c.c.": {"grade": 1, "dropped": "x"}},
            "applicability": {"verdicts": {"1458 c.c.": {"fit": "no", "state": "verified"}}}}


def test_the_writer_gets_the_no_road_grade_2_but_never_a_verified_no_nor_grade_1_without_the_legacy_gates():
    assert feature_flags.gates_legacy() is False
    m = O.material(_material_state(), None)
    assert m["grade3"] == ["1453 c.c."] and m["grade2"] == ["1460 c.c."] and m["grade2_withheld"] == []
    assert m["fit_rejected"] == ["1458 c.c."]
    # v79.19.35.1 (Flav): the grade-1 / ungraded records withheld again, whatever GATES_LEGACY
    assert "other" not in m and O.article_labels(_material_state(), None) == ["1453 c.c.", "1460 c.c."]


def test_gates_legacy_restores_the_writer_s_withholding(monkeypatch):
    monkeypatch.setenv("GATES_LEGACY", "true")
    m = O.material(_material_state(), None)
    assert m["grade3"] == ["1453 c.c."] and m["grade2"] == [] and "other" not in m
    assert sorted(m["grade2_withheld"]) == ["1458 c.c.", "1460 c.c."]


def test_the_round_one_gates_run_only_under_gates_legacy():
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    assert flow.GATES_REMOVED == ("matter_gate", "family_gate", "distinctive_link")     # v79.19.35.1
    at = src.index("legacy = feature_flags.gates_legacy()")
    matter = src.index("if case_first and legacy:   # v79.6 (item 6)")
    assert at < matter < src.index("demote_instead(\"matter_gate\"", matter)
    assert "matter_log, every=True, held=held_scope)" in src[matter:matter + 1200]
    # v79.19.35.1 (Flav): the general-part gate back on, whatever GATES_LEGACY
    general = src.index("if case_first:              # v79.19.35.1 (Flav): the general-part gate back on")
    assert "kept_general, general_out = cenni.general_part_gate(article_rows" in src[general:general + 1500]
    assert "if legacy else ()                   # v79.19.35 (gates): the family gate" in src
    assert src.index("if case_first and graded is not None and legacy:") < src.index("issue_records.demote_contradicted(")
    flags = (ROOT / "src" / "rag" / "feature_flags.py").read_text(encoding="utf-8")
    assert 'GATES_LEGACY_FLAG = "GATES_LEGACY"' in flags


# --- row 144: a chapter's other articles are the reranker's candidates, never graded first --------------------------------

def test_a_chapter_s_added_articles_never_join_the_must_list():
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    at = src.index('if row.get("_chapter_candidate"):')
    assert at < src.index("must.append(f\"{row['_article'][0]} {row['_article'][1]}\")", at)
