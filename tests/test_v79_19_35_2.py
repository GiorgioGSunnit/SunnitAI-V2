"""v79.19.35.2 (Flav, 3 Dec; on 79.19.35.1, 3e15393) -- the 3 Dec review's rows 145-153 on 79.19.35.1:

  145  the engine's open questions reach the writer under their own lead («PUNTI DA CHIARIRE CON IL CLIENTE»), never
       79.19.16's «Domande poste» (opinion_writer.OPEN_POINTS_LEAD);
  146  a grade-2 record no other road hands over whose article the case's rule names (the fired rules' required
       articles, the matter floor's raised / held) goes by the road «regola del caso», outside NO_ROAD_TOP_N;
  147  the «riduzione del prezzo / eliminazione dei vizi» claim reads the works' repair («sistemazione delle difformità»);
  148  «prestito» admits the comodato's Capo XIV as well as the mutuo's XV; a penal frame's contract type is its civil
       matter's (frame_matters);
  149  a Capo / Sezione pull only when two resolved articles or more share it; the Sezione bounded at 40 as the Capo;
  150  a row the frame's addebito search found is floored at grade 2 (interactive_flow.addebito_floor);
  151  rulings: 3 shared stems ground a sentence, never a reporting / generic one; a passage that is one quotation is
       dropped; damaged text gains a bare number, a hyphen between spaces, a word with a digit inside;
  152  an element id in a line's cita_norma is read as its article's period; the charge whose lines were all rejected
       for form leads;
  153  an accused's charge line is «tesi dell'accusa, da contrastare» on the writer's message, the «Linea difensiva»
       first.

Synthetic fixtures only (invented articles, parties and rulings; the step's penal input of tests/test_v79_19_1.py); no
model, no graph.
"""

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

import json  # noqa: E402

import pytest  # noqa: E402

from src.rag import analysis_step as A  # noqa: E402
from src.rag import case_frame  # noqa: E402
from src.rag import fact_resolver as fr  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import rulings  # noqa: E402
from src.rag import topic_groups  # noqa: E402
import test_v79_19_1 as T1  # noqa: E402


# --- row 145: the engine's questions as points to clarify -----------------------------------------------------------------

def test_the_engine_s_questions_reach_the_writer_as_points_to_clarify_not_as_the_request_s():
    assert O.OPEN_POINTS_LEAD.startswith("PUNTI DA CHIARIRE CON IL CLIENTE")
    assert O.QUESTIONS_LEAD == "Domande poste" and O.OPEN_POINTS_LEAD != O.QUESTIONS_LEAD
    asked = ["Il contratto di fornitura era scritto?", "In che data è arrivata la merce?"]
    human = O.human_message("Il caso.", [], "", "", "", asked)
    assert f"{O.OPEN_POINTS_LEAD}:\n- {asked[0]}\n- {asked[1]}" in human
    assert "Domande poste" not in human
    # the request's own pieces keep 79.19.16's line under the case
    state = {"intake": {"questions": ["Posso recedere dal contratto?"],
                        "sub_questions": {"Posso recedere dal contratto?": ["entro quando", "con quale forma"]}}}
    line = O.questions_line(state)
    assert line == "Domande poste: Posso recedere dal contratto? (a) entro quando (b) con quale forma"
    both = O.human_message("Il caso.", [], "", line, "", asked)
    assert both.index("Domande poste: Posso") < both.index("PUNTI DA CHIARIRE CON IL CLIENTE")


# --- row 146: the case's rule is a road ----------------------------------------------------------------------------------

def _rule_state():
    """Five grade-2 records no road hands over; 1403 required by a fired rule, 1504 raised and 1201 held by the floor."""
    return {"records": {"1453 c.c.": {"grade": 3},
                        "1201 c.c.": {"grade": 2, "rerank": 40},
                        "1302 c.c.": {"grade": 2, "rerank": 2},
                        "1403 c.c.": {"grade": 2, "rerank": 80},
                        "1504 c.c.": {"grade": 2, "rerank": 60},
                        "1605 c.c.": {"grade": 2, "rerank": 5}},
            "analysis": {"rule_required": [["1403", "c.c."]]},
            "map_floor": {"matters": ["delega_di_fiducia"], "held": ["1201 c.c."],
                          "raised": [{"article": "1504 c.c.", "grader_grade": 1, "rulings": 6,
                                      "matter": "delega_di_fiducia"}]}}


def test_the_case_rule_s_articles_reach_the_writer_by_their_own_road_outside_the_n():
    assert O.GRADE2_ROADS["rule"] == "regola del caso"
    state = _rule_state()
    assert O.case_rule_keys(state) == {("1403", "c.c."), ("1504", "c.c."), ("1201", "c.c.")}
    m = O.material(state, None)
    assert m["grade2"] == ["1201 c.c.", "1302 c.c.", "1403 c.c.", "1504 c.c.", "1605 c.c."]
    assert {k: v for k, v in m["grade2_why"].items()} == {x: "regola del caso" for x in ("1201 c.c.", "1403 c.c.",
                                                                                           "1504 c.c.")}
    assert m["no_road_top"] == {"n": 2, "kept": ["1302 c.c.", "1605 c.c."], "withheld": [], "by": "rerank"}
    assert O.tier_of("1403 c.c.", m) == O.TIER_CONFIRMED and O.tier_of("1302 c.c.", m) == O.TIER_POSSIBLE
    assert O.status_line("1504 c.c.", m, None, state) == "grado 2, regola del caso"


def test_the_fired_rules_own_requires_count_too_and_without_a_rule_the_n_as_before():
    state = _rule_state()
    state["analysis"] = {"fact_signals": {"fired": [{"rule": "x", "requires": [["1403", "c.c."]]}]}}
    state.pop("map_floor")
    m = O.material(state, None)
    assert m["grade2_why"] == {"1403 c.c.": "regola del caso"}
    assert m["no_road_top"]["kept"] == ["1302 c.c.", "1605 c.c."]
    assert m["no_road_top"]["withheld"] == ["1201 c.c.", "1504 c.c."]
    state.pop("analysis")
    assert "1403 c.c." in O.material(state, None)["grade2_withheld"]


def test_a_verified_no_of_the_fit_still_takes_a_rule_s_article_out():
    state = _rule_state()
    state["applicability"] = {"verdicts": {"1403 c.c.": {"fit": "no", "state": "verified"}}}
    m = O.material(state, None)
    assert "1403 c.c." not in m["grade2"] and "1403 c.c." in m.get("fit_rejected", [])


# --- row 147: the works' repair is the vizi claim ------------------------------------------------------------------------

@pytest.mark.parametrize("domanda", [
    "il committente chiede la riparazione dei difetti del tetto",
    "chiede la sistemazione delle difformità riscontrate dal direttore dei lavori",
    "domanda il ripristino delle difformità e il risarcimento delle spese",
])
def test_the_repair_of_the_works_is_the_vizi_entry_and_its_appalto_article(domanda):
    frame = {"rito": {"valore": "civile"}, "addebito_o_domanda": {"articolo": None, "descrizione": domanda}}
    p, got = A.pretesa_entry(frame, "Il contratto di appalto per il rifacimento del tetto.", True)
    assert got == {"name": "riduzione del prezzo / eliminazione dei vizi", "contract": "appalto",
                   "articles": ["1668 c.c."]}


def test_the_damages_alone_stay_the_damages_entry():
    frame = {"rito": {"valore": "civile"},
             "addebito_o_domanda": {"articolo": None, "descrizione": "chiede il risarcimento delle spese aggiuntive"}}
    _, got = A.pretesa_entry(frame, "Il contratto di appalto per il rifacimento del tetto.", True)
    assert got["name"] == "risarcimento contrattuale"


# --- row 148: «prestito» and the penal frame's civil contract ------------------------------------------------------------

def _scope_analysis(contract):
    return {"fact_signals": {"facts": {"contracts": [{"type": contract}]}}}


def test_a_prestito_admits_the_comodato_s_capo_and_the_mutuo_s():
    assert topic_groups.contract_scope(_scope_analysis("prestito"))["admitted"] == ["XIV", "XV"]
    assert topic_groups.contract_scope(_scope_analysis("comodato d'uso"))["admitted"] == ["XIV"]
    assert topic_groups.contract_scope(_scope_analysis("mutuo fondiario"))["admitted"] == ["XV"]


def _penal_state(matters):
    frame = {"rito": {"valore": "penale"}, "addebito_o_domanda": {"articolo": "646 c.p.", "descrizione": "x"}}
    return {"frame": {case_frame.SETTLED: True, "counters": {}, "frame": frame}, "frame_matters": matters,
            "records": {"646 c.p.": {"grade": 3}}}


def test_a_penal_frame_s_contract_type_is_its_civil_matter_s(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")
    civil = {"matter": "civile", "pretesa": "rivuole la bicicletta prestata", "entry": "restituzione",
             "articles": ["1809 c.c."], "contract": "comodato"}
    got = O.contract_type(_penal_state([{"matter": "penale", "charge": "646 c.p."}, civil]))
    assert got == {"type": "comodato", "name": "comodato", "article": "1803 c.c.",
                   "read": "rivuole la bicicletta prestata", "field": "frame_matters"}
    m = O.material(_penal_state([{"matter": "penale", "charge": "646 c.p."}, civil]), None)
    assert m["contract_type"] == ["1803 c.c."] and m["contract_type_of"]["field"] == "frame_matters"
    assert O.contract_type(_penal_state([{"matter": "penale", "charge": "646 c.p."}])) is None
    assert O.contract_type(_penal_state([{"matter": "penale"}, {**civil, "contract": None}])) is None


# --- row 149: a pull needs two resolved articles; the Sezione bounded ----------------------------------------------------

CHAPTER = {"name": "Della delega di fiducia", "rubricated": "Della delega di fiducia", "level": "CAPO",
           "articles": ["901", "902", "903", "904", "905"]}
INDEX = [CHAPTER]


def _row(n, code="c.c."):
    return {"_article": (n, code), "d": {"id": "cc"}, "s": {"name": n}}


def _fetch(session, items):
    return {(doc, n): [{"d": {"id": doc}, "s": {"name": n, "plain_text": f"Testo {n}."}}] for doc, n in items}


def test_one_resolved_article_pulls_nothing_two_pull_their_chapter(monkeypatch):
    monkeypatch.setattr(fr, "_log", lambda event, data: None)
    assert fr.CHAPTER_MIN_RESOLVED == 2
    assert fr.pulled_unit("c.c.", ["903"], INDEX) is None
    assert fr.pulled_unit("c.c.", ["903", "903"], INDEX) is None                     # one article, twice
    assert fr.pulled_unit("c.c.", ["902", "903"], INDEX) is CHAPTER
    assert fr.chapter_rows(None, [_row("903")], "x", index_of=lambda code: INDEX, fetch=_fetch) == ([], [])
    rows, _ = fr.chapter_rows(None, [_row("902"), _row("903")], "x", index_of=lambda code: INDEX, fetch=_fetch)
    assert [r["_article"][0] for r in rows] == ["901", "904", "905"]


def test_a_sezione_of_more_than_forty_articles_is_never_pulled():
    big = {"name": "Della società fiduciaria", "level": "CAPO", "articles": [str(n) for n in range(3001, 3101)]}
    s77 = {"name": "Dell'assemblea fiduciaria", "level": "SEZIONE", "articles": [str(n) for n in range(3001, 3078)]}
    s40 = {"name": "Dei sindaci fiduciari", "level": "SEZIONE", "articles": [str(n) for n in range(3078, 3101)]}
    assert fr.pulled_unit("c.c.", ["3003", "3007"], [big, s77, s40]) is None                 # 77 articles: none
    assert fr.pulled_unit("c.c.", ["3080", "3090"], [big, s77, s40]) is s40                  # 23: pulled
    assert fr._section_within(big, ["3003", "3007"], [big, s77, s40]) is None


def test_the_index_channel_pulls_only_on_two_resolved_articles(monkeypatch):
    rubriche = {"901": "Fonti della delega di fiducia", "902": "Atto dell'incaricato", "903": "Forma dell'atto",
                "904": "Ratifica", "905": "Revoca"}
    chapter = {**CHAPTER, "rubriche": rubriche}
    monkeypatch.setattr(fr, "_log", lambda event, data: None)
    monkeypatch.setattr(fr, "_rows_for", lambda session, doc, code, numbers: [
        {"_article": (n, code), "s": {"titolo_articolo": rubriche.get(n, "")}} for n in numbers])
    rows, log = fr.index_channel(None, [{"id": "cc", "name": "Codice Civile 2026"}], "delega di fiducia", "c.c.",
                                 index=[chapter])
    assert [r["_article"][0] for r in rows] == ["901"] and "chapter" not in log
    assert log["chapter_skipped"] == {"unit": "Della delega di fiducia", "resolved": 1, "min": 2}
    two = {**chapter, "rubriche": {**rubriche, "905": "Revoca della delega di fiducia"}}
    rows, log = fr.index_channel(None, [{"id": "cc", "name": "Codice Civile 2026"}], "delega di fiducia", "c.c.",
                                 index=[two])
    assert [r["_article"][0] for r in rows] == ["901", "905", "902", "903", "904"] and log["chapter"]
    unnamed = {**chapter, "rubriche": {n: "Rubrica" for n in rubriche}}        # the chapter named by its own name:
    rows, log = fr.index_channel(None, [{"id": "cc", "name": "Codice Civile 2026"}], "delega di fiducia", "c.c.",
                                 index=[unnamed])                               # its first three, then the rest
    assert [r["_article"][0] for r in rows] == ["901", "902", "903", "904", "905"] and log["chapter"]


# --- row 150: the frame's addebito search floors its rows at grade 2 ------------------------------------------------------

def test_the_addebito_search_tags_its_rows_whatever_their_best_query():
    from src.rag import article_text, defensive_generation as dg
    import test_v79_19_15_c as T15
    saved = (dg._CASE_POOL_PRIMARY_INDEX, flow._log, article_text.fill_texts)
    dg._CASE_POOL_PRIMARY_INDEX, flow._log = "primary_section_embeddings_v2", (lambda e, d, ms=None: None)
    article_text.fill_texts = lambda session, rows, store=None: None
    try:
        session = T15._Session([[T15._hit("1137"), T15._hit("1136")], [T15._hit("1123"), T15._hit("1137")]])
        rows = [{"_article": ("1136", "c.c."), "s": {}}]
        out = {}
        got = flow.frame_query_rows(session, [], None, rows, flow.frame_queries(T15.FRAME), out,
                                    embed=lambda texts: [[0.1] * 3 for _ in texts],
                                    fetch=lambda refs: [{"_article": tuple(r), "s": {}} for r in refs])
    finally:
        dg._CASE_POOL_PRIMARY_INDEX, flow._log, article_text.fill_texts = saved
    by = {r["_article"][0]: r for r in got}
    assert by["1137"]["_frame_query"] == "quesito 1" and by["1137"]["_frame_addebito"] is True
    assert by["1123"]["_frame_addebito"] is True and "_frame_addebito" not in by["1136"]
    assert out["frame_query"]["addebito"] == ["1137 c.c.", "1123 c.c."]


def test_a_row_the_addebito_search_found_is_floored_at_grade_2():
    rows = [{"_article": ("624-bis", "c.p."), "_frame_addebito": True, "_grade": 1},
            {"_article": ("625", "c.p."), "_frame_addebito": True, "_grade": 3},
            {"_article": ("626", "c.p."), "_frame_addebito": True, "_grade": 0, "_demoted": True, "_grade_before": 2},
            {"_article": ("627", "c.p."), "_frame_addebito": True},                             # cut ungraded: none
            {"_article": ("628", "c.p."), "_grade": 1}]                                         # another channel
    log = flow.addebito_floor(rows)
    assert log == {"raised": [{"article": "624-bis c.p.", "grader_grade": 1},
                              {"article": "626 c.p.", "grader_grade": 2}], "held": ["625 c.p."]}
    assert [r.get("_grade") for r in rows] == [2, 3, 2, None, 1]
    assert rows[0]["_grade_grader"] == 1 and rows[2]["_grade_grader"] == 2


def test_round_one_floors_the_addebito_rows_after_the_map_floor_and_keeps_its_log():
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    at = src.index('floor_log = _isolated("map_floor"')
    assert at < src.index('addebito_floor(article_rows)', at) < src.index('stage_meter.mark("misaligned")', at)
    assert '"addebito_floor": _jsonable(found.get("addebito_floor") or {})' in src


# --- row 151: the rulings' grounding and passages ------------------------------------------------------------------------

def test_three_content_stems_ground_a_sentence_and_reporting_or_generic_stems_never_count():
    assert rulings.GROUNDED_STEMS == 3
    passage = "Il reato di danneggiamento richiede la distruzione della cosa altrui, come ribadito in giurisprudenza."
    two = "La giurisprudenza ha ribadito che il reato richiede la distruzione."
    assert not rulings.grounded(two, passage)                       # richied, distruzion: two
    three = "Il reato richiede la distruzione della cosa altrui."
    assert rulings.grounded(three, passage)                         # richied, distruzion, altru
    for word in ("ribadito", "ribadisce", "chiarito", "chiarisce", "affermato", "afferma", "reato", "reati",
                 "giurisprudenza", "comportamenti", "comporta"):
        assert not rulings.content_stems(word), word


def test_a_reversed_sentence_on_shared_generic_stems_is_ungrounded():
    passage = ("Cessata la coabitazione dei fratelli, il reato di abbandono non è configurabile, come la "
               "giurisprudenza ha più volte ribadito.")
    answer = "Anche dopo la cessazione della coabitazione, il reato può configurarsi, come ribadito."
    assert not rulings.grounded(answer, passage)
    reiterated = "Rilevano comportamenti reiterati, ancorché non sistematici, come ribadito dalla Corte."
    assert not rulings.grounded("La pena comporta una commisurazione ribadita dalla Corte.", reiterated)


@pytest.mark.parametrize("sentence", [
    "«Il delitto di molestia è punibile a querela del vicino.",
    "«Il delitto di molestia è punibile a querela del vicino».",
    "“Il delitto di molestia è punibile a querela del vicino.”",
])
def test_a_passage_that_is_one_quotation_is_dropped(sentence):
    assert rulings.one_quotation(sentence)
    assert rulings.sentence_filter(sentence, []) == "quotation"


def test_a_passage_with_a_quotation_inside_is_kept():
    assert not rulings.one_quotation("«Il delitto» di molestia è punibile a querela del vicino.")
    assert not rulings.one_quotation("Il delitto di «molestia» è punibile a querela del vicino.")
    assert "quotation" in rulings.FILTERS


@pytest.mark.parametrize("sentence", [
    "Il reato si configura quando l'agente si impossessa della bicicletta 4 sottraendola al proprietario.",
    "La simulazione è stata messa in 4 scena dal debitore.",
    "Integra il reato l'abuso di fiducia 7 in merito alla custodia.",
    "Le somme erano state 2022 in conto versate al gestore.",
    "La cosa era detenuta a qualsiasi - titolo dal custode.",
    "Il 13tto del custode si configura.",
    "Il custode che si appro4pria della cosa altrui risponde del reato.",
])
def test_damaged_text_gains_a_bare_number_a_spaced_hyphen_and_a_word_with_a_digit(sentence):
    assert rulings.damaged(sentence)


@pytest.mark.parametrize("sentence", [
    "Il reato di cui all'art. 612bis c.p. si configura con condotte reiterate.",
    "Il reato è punito con la reclusione da 1 a 4 anni ai sensi del comma 2 della legge.",
    "Il termine di 60 giorni decorre dal 3 febbraio 2020 secondo il comma 2 lettera b.",
    "Nel 2019 la corte ha ritenuto che chi ha 3 figli abbia diritto all'assegno.",
    "La pena di 2 anni per 3 volte è legittima per chi esplode 3 colpi di pistola.",
    "La condotta, reiterata in 2 occasioni dal 2015 al 2018, integra il reato.",
    "Ai sensi dell'art 5 comma 1 del dpr 309 del 1990 la detenzione è punita.",
    "La cosa era detenuta – a qualsiasi titolo – dal custode.",
])
def test_numbers_in_their_place_are_no_damage(sentence):
    assert not rulings.damaged(sentence)


# --- row 152: an element id read as its period; the charge leads over a form rejection -----------------------------------

def test_an_element_id_in_cita_norma_is_read_as_its_article_s_period():
    norm = {"article": "900 c.c.", "elements": [{"id": "E1", "testo": "non esegue esattamente la prestazione dovuta"}],
            "periods": [{"id": "A900cc.1", "text": "Primo periodo dell'articolo."},
                        {"id": "A900cc.2", "text": "Il debitore che non esegue esattamente la prestazione dovuta è "
                                                   "tenuto al risarcimento del danno."}]}
    m = {"norms": {"900 c.c.": norm}, "labels": ["900 c.c."]}
    assert A.eid_period("A900cc:E1", "900 c.c.", m) == "A900cc.2"           # the period holding its text
    assert A.eid_period("E1", "900 c.c.", m) == "A900cc.2"                  # a bare E-id: the line's article
    assert A.eid_period("A900cc:E7", "900 c.c.", m) is None                 # no such element
    assert A.eid_period("A900cc.1", "900 c.c.", m) is None                  # a period id is no element id
    elsewhere = {**norm, "elements": [{"id": "E1", "testo": "un testo che nessun periodo contiene"}]}
    assert A.eid_period("E1", "900 c.c.", {"norms": {"900 c.c.": elsewhere}, "labels": ["900 c.c."]}) == "A900cc.1"


def test_a_line_citing_its_element_id_as_a_norm_is_verified():
    inp = T1._inp()
    m = A._maps(inp)
    period = A.eid_period("A646cp:E2", "646 c.p.", m)
    assert period in m["periods"]["646 c.p."]
    reply = {"linea_principale": {"articolo": "646 c.p.", "elemento_in_gioco": "A646cp:E1", "tesi": "t",
                                  "cita_fatti": ["S1"], "cita_norma": ["A646cp:E2"]}}
    checked = A.verify(reply, inp)
    line = checked["lines"]["linea_principale"]
    assert checked["rejected"] == [] and line["stato"] == A.VERIFIED and line["cita_norma"] == [period]
    assert checked["counters"]["analysis_eid_as_period"] == 1
    other = {"linea_principale": {**reply["linea_principale"], "cita_norma": ["A640cp:E1"]}}      # another article's
    bad = A.verify(other, inp)
    assert bad["rejected"][0]["why"] == "art. 646 c.p.: cita_norma non dell'articolo: A640cp:E1"


def _form_reply(why="fact"):
    charge = {"articolo": "646 c.p.", "elemento_in_gioco": "A646cp:E1", "tesi": "t", "cita_fatti": ["S9"],
              "cita_norma": []}
    if why == "eid":
        charge.update(elemento_in_gioco="A646cp:E9", cita_fatti=["S1"])
    return {"linea_principale": {"articolo": "640 c.p.", "elemento_in_gioco": "A640cp:E1", "tesi": "la truffa",
                                 "cita_fatti": ["S1"], "cita_norma": []},
            "linea_subordinata": charge}


@pytest.mark.parametrize("why", ["fact", "eid"])
def test_the_charge_whose_lines_were_rejected_for_form_only_leads(why):
    inp = T1._inp()                                                         # the text names 646 c.p.
    checked = A.verify(_form_reply(why), inp)
    assert [r["articolo"] for r in checked["rejected"]] == ["646 c.p."]
    checked["rejected_all"] = [dict(r, attempt=1) for r in checked["rejected"]]
    out = A.finish(checked, inp)
    lead, sub = out["linea_principale"], out["linea_subordinata"]
    assert lead["articolo"] == "646 c.p." and lead["stato"] == A.FRAME_LINE and lead["regola"] == A.CHARGE_FORM_RULE
    assert sub["articolo"] == "640 c.p." and sub["stato"] == A.VERIFIED
    assert out["charge_form_lead"] is True and out["frame_charge_overridden"] is False
    assert all(e["esito"] == A.DA_PROVARE for e in out["elementi"]["646 c.p."])
    c = checked["counters"]
    assert c["analysis_charge_form_lead"] == 1 and c[A.SKIPPED_REASON] == A.SKIP_CHARGE_FORM
    assert c["analysis_frame_charge_overridden"] == 0


def test_the_settled_charge_leads_the_same_way_when_the_text_names_none():
    inp = T1._inp(T1._frame(da_fatti=True))
    inp["settled_charge"] = "646 c.p."
    assert inp["charge"] == ""
    checked = A.verify(_form_reply(), inp)
    out = A.finish(checked, inp)                                            # no rejected_all: the last attempt's
    assert out["linea_principale"]["articolo"] == "646 c.p." and out["linea_principale"]["regola"] == A.CHARGE_FORM_RULE


def test_a_substance_rejection_on_any_attempt_keeps_the_charge_out():
    inp = T1._inp()
    checked = A.verify(_form_reply(), inp)
    checked["rejected_all"] = [{"kind": "linea_principale", "articolo": "646 c.p.", "attempt": 1,
                                "why": "art. 646 c.p.: il giudizio di applicabilità verificato è «no», mai una linea"}] \
        + [dict(r, attempt=2) for r in checked["rejected"]]
    out = A.finish(checked, inp)
    assert out["linea_principale"]["articolo"] == "640 c.p." and out["charge_form_lead"] is False
    assert out["frame_charge_overridden"] is True


def test_the_step_hands_every_attempt_s_rejections_to_finish():
    inp = T1._inp()
    replies = [json.dumps(_form_reply()), json.dumps(_form_reply("eid"))]
    res = A.analyse(inp, call=lambda messages, kwargs: replies.pop(0))
    assert res["status"] == A.OK and [r["attempt"] for r in res["rejected"] if r.get("articolo") == "646 c.p."
                                      and r.get("kind") != A.RECORD_KIND] == [1, 2]
    assert res["analysis"]["linea_principale"]["articolo"] == "646 c.p."
    assert res["analysis"]["linea_principale"]["regola"] == A.CHARGE_FORM_RULE
    assert res["counters"]["analysis_charge_form_lead"] == 1


# --- row 153: an accused's charge is the accusation's thesis --------------------------------------------------------------

ACCUSA = {"articolo": "646 c.p.", "stato": "verificata", "esito_in_gioco": "provato", "elemento_in_gioco": "x"}
DIFESA = {"articolo": "640 c.p.", "stato": "verificata", "esito_in_gioco": "contestato", "elemento_in_gioco": "y"}


def _accused(difesa=True):
    return {"analysis": {"linea_principale": ACCUSA, "linea_subordinata": DIFESA},
            "relabel": {"applied": True, "accusa": ACCUSA, "difesa": DIFESA if difesa else None,
                        "nessun_elemento": not difesa, "subordinata": None if difesa else DIFESA}}


STATE_153 = {"records": {"646 c.p.": {"grade": 3}, "640 c.p.": {"grade": 3}}}


def test_the_defence_line_comes_first_and_the_charge_is_the_accusation_s_thesis():
    verified = _accused()
    m = O.material(STATE_153, verified)
    assert m["lines"] == ["640 c.p.", "646 c.p."]
    assert O.defence_lines(verified) == ("646 c.p.", "640 c.p.")
    assert O.status_line("646 c.p.", m, verified, STATE_153) == "tesi dell'accusa, da contrastare"
    assert O.status_line("640 c.p.", m, verified, STATE_153) == "linea difensiva"
    texts = [{"label": x, "rubrica": "", "text": f"Testo {x}.", "chars": 9, "cut": False} for x in m["lines"]]
    human = O.human_message("Il caso.", O.annotate(texts, m, verified, STATE_153), "")
    assert "linea verificata (principale)" not in human
    assert human.index("ARTICOLO: 640 c.p.\nSTATO: linea difensiva") < \
        human.index("ARTICOLO: 646 c.p.\nSTATO: tesi dell'accusa, da contrastare")


def test_without_a_defence_line_the_charge_is_still_the_accusation_s():
    verified = _accused(difesa=False)
    m = O.material(STATE_153, verified)
    assert m["lines"] == ["646 c.p.", "640 c.p."]
    assert O.status_line("646 c.p.", m, verified, STATE_153) == O.ACCUSA_STATUS
    assert O.status_line("640 c.p.", m, verified, STATE_153) == "linea verificata (subordinata)"


def test_no_relabel_the_lines_as_before():
    verified = {**_accused(), "relabel": {"applied": False}}
    m = O.material(STATE_153, verified)
    assert m["lines"] == ["646 c.p.", "640 c.p."] and O.defence_lines(verified) == ("", "")
    assert O.status_line("646 c.p.", m, verified, STATE_153) == "linea verificata (principale)"


@pytest.fixture(autouse=True)
def _fit_withholds(monkeypatch):
    """79.19.40.16 (item 1): these tests pin the fit's «no» that withholds -- FIT_WITHHOLD true, the earlier default."""
    monkeypatch.setenv("FIT_WITHHOLD", "true")
