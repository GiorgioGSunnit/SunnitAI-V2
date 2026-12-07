"""79.19.38.1 (Flav, 4 Dec 2026) -- the open bugs of Antonelo's reviews (rows 155-185), on c88334b:

  185  a law reference the register does not know removes its sentence (references_removed); a legal term whose
       qualifier no text given to the writer holds is flagged TERM_MARK once, the noun alone after (terms_unknown);
  184  any sentence of 20 characters or more repeated word for word in the opinion cut to the first (repetition_removed);
  155  check 1 as before (the material and the section printed as §5 count as given; a §5 article's figures still
       read against it); a sentence stating an article against its rubrica marked «[da verificare]» (article_misstated);
  C1   no S-id anywhere in the writer's message -- an element's cited facts quoted;
  167  the writer's message's own labels never printed (internal_removed), the computed section's status labels in words
       (interactive_flow.computed_labels); posture_role logged with its words, role_disagreement when the intake's and
       the frame's disagree (the frame's wins, the choice unchanged);
  175  the open points as statements -- «puoi precisarlo?» never reaches the opinion (questions_restated);
  154  general_part_withheld no longer repeats general_part_possible; writer_cited_tiers lists the fit-confirmed
       «Confermati» not cited.

Synthetic fixtures only (invented parties and facts; the references and terms are the rules' triggers); no model, no
graph.
"""

import os
import re
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pytest  # noqa: E402

from src.rag import answer_invariants as AI  # noqa: E402
from src.rag import case_frame, intake, posture  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
import test_v79_19_20 as T20  # noqa: E402


# --- row 185: law references the register does not know ----------------------------------------------------------------

def test_an_invented_law_reference_removes_its_sentence_as_an_uncited_article():
    prose = ("I fatti rientrano nella truffa (art. 640 c.p.), nella sua formulazione aggiornata dal D.Lgs. 2026 "
             "L. 689/1981. Bruno potrà sporgere querela.")
    text, log = O.checks(prose, ["640 c.p."], "", None)
    assert "D.Lgs. 2026" not in text and "689/1981" not in text and text == "Bruno potrà sporgere querela."
    assert log["references_removed"] == [{"references": ["D.Lgs. 2026"], "sentence": prose.split(" Bruno")[0]}]


@pytest.mark.parametrize("sentence", [
    "La sanzione amministrativa segue la L. 689/1981.",
    "Si applica il rito del d.lgs. n. 150 del 2011.",
    "Il rito è quello del D.Lgs. 1 settembre 2011, n. 150.",
    "La mediazione è condizione di procedibilità (d.lgs. 28/2010).",
    "Il lavoratore invoca la legge 604/1966.",
])
def test_a_law_the_register_knows_stays(sentence):
    text, log = O.checks(sentence, [], "", None)
    assert text == sentence and log["references_removed"] == []


def test_a_real_law_the_register_does_not_hold_is_removed_too():
    text, log = O.checks("Il condono segue la L. 47/1985. Resta la domanda.", [], "", None)
    assert text == "Resta la domanda." and log["references_removed"][0]["references"] == ["L. 47/1985"]


# --- row 185: legal terms no given text holds --------------------------------------------------------------------------------

ARTICLE_1062 = ("La destinazione del padre di famiglia ha luogo quando consta che due fondi, attualmente divisi, sono "
                "stati posseduti dallo stesso proprietario. Il passaggio coattivo è dovuto al fondo intercluso.")


def test_an_invented_term_is_flagged_once_and_not_repeated(monkeypatch):
    monkeypatch.setattr(O, "PRINT_TERM_MARKS", True)     # 79.19.38.2 (row 191): printed only with the switch on
    prose = ("**Linea subordinata: Servitù acquavolta per destinazione del padre di famiglia (art. 1062 c.c.)**\n"
             "Se si configurasse una servitù acquavolta, Bruno potrebbe passare. La servitù potrebbe estinguersi. "
             "Resta il passaggio coattivo, una servitù coattiva.")
    text, log = O.checks(prose, ["1062 c.c."], "", None, vocabulary="Bruno ha un fondo.\n" + ARTICLE_1062)
    assert text.count(O.TERM_MARK) == 1 and f"Servitù acquavolta {O.TERM_MARK} per destinazione" in text
    assert "acquavolta" not in text.split(O.TERM_MARK, 1)[1] and "configurasse una servitù, Bruno" in text
    assert [(e["term"], e["first"]) for e in log["terms_unknown"]] == [("Servitù acquavolta", True),
                                                                        ("servitù acquavolta", False)]
    assert "servitù coattiva" in text and "servitù potrebbe" in text        # a known qualifier, a verb: no term


def test_no_vocabulary_no_term_check():
    text, log = O.checks("Vale la servitù acquavolta.", [], "", None)
    assert text == "Vale la servitù acquavolta." and log["terms_unknown"] == []


def test_the_writer_reads_the_terms_against_what_it_was_given(monkeypatch):
    monkeypatch.setenv("OPINION_SCOPE", "false")        # 79.19.39.1: the opinion as 79.19.39 printed it
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")   # 79.19.39.1: the writer's one call
    monkeypatch.setenv("RULINGS_REASONING", "false")
    monkeypatch.setattr(O, "PRINT_TERM_MARKS", True)     # 79.19.38.2 (row 191): printed only with the switch on
    rows = [{"_article": ("1137", "c.c."), "s": {"plain_text": "Contro le deliberazioni contrarie alla legge ogni "
                                                               "condomino assente può adire l'autorità giudiziaria.",
                                                 "titolo_articolo": "Impugnazione delle deliberazioni"}}]
    state = {"records": {"1137 c.c.": {"grade": 3}}}
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1137 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": [], "grade2_why": {}, "grade2_withheld": []})
    reply = ("L'azione impugnatoria segue l'art. 1137 c.c. L'azione revocatoria non serve qui. "
             "L'azione revocatoria non serve qui.")
    out = O.write(state, T20.verified(), rows, "Marta impugna la delibera.", "Azione impugnatoria: entro trenta "
                  "giorni.", call=lambda m, n: reply)
    assert out["text"].count(O.TERM_MARK) == 1 and f"revocatoria {O.TERM_MARK}" in out["text"]
    assert f"impugnatoria {O.TERM_MARK}" not in out["text"]        # the computed section's words are given words


# --- row 184: a sentence repeated word for word ---------------------------------------------------------------------------

def test_a_sentence_repeated_word_for_word_is_cut_to_the_first():
    again = "La difesa dovrà sostenere che le condotte non integrano il reato."
    prose = f"{again} Bruno non era presente.\n\n- {again}\n\n**{again}** Sì. Sì."
    text, removed = O.repeated_sentences(prose)
    assert text.count(again) == 1 and removed == [f"- {again}", f"**{again}**"]
    assert text == f"{again} Bruno non era presente.\n\nSì. Sì."     # under 20 characters: never cut
    assert O.repeated_sentences("Una frase sola, abbastanza lunga.") == ("Una frase sola, abbastanza lunga.", [])


def test_the_writer_cuts_its_repeated_sentences_and_logs_them(monkeypatch):
    monkeypatch.setenv("OPINION_SCOPE", "false")        # 79.19.39.1: the opinion as 79.19.39 printed it
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")   # 79.19.39.1: the writer's one call
    monkeypatch.setenv("RULINGS_REASONING", "false")
    rows = [{"_article": ("1137", "c.c."), "s": {"plain_text": "Ogni condomino assente può impugnare.",
                                                 "titolo_articolo": "Impugnazione delle deliberazioni"}}]
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1137 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": [], "grade2_why": {}, "grade2_withheld": []})
    once = "Marta può impugnare la delibera assunta in sua assenza (art. 1137 c.c.)."
    out = O.write({"records": {"1137 c.c.": {"grade": 3}}}, T20.verified(), rows, "Il caso.", "",
                  call=lambda m, n: f"{once}\n\n**Rischi**\n\n{once} Il termine va verificato.\n\n{once}")
    assert out["text"].count(once) == 1 and out["checks"]["repetition_removed"] == [once, once]


# --- row 155: check 1 -- the material and §5 count as given, §5's figures still read ---------------------------------

RENDERED = ("- querela: entro tre mesi dal fatto (art. 124 c.p.).\n- estinzione per non uso: vent'anni (art. 1073 c.c.).\n"
            "**Trascrizione della domanda giudiziale (art. 2653, n. 1, c.c.)**")


@pytest.mark.parametrize("sentence", [
    "La querela va presentata entro tre mesi dal fatto (art. 124 c.p.).",
    "La servitù si estingue per non uso ventennale (art. 1073 c.c.).",
    "La domanda va trascritta (art. 2653 c.c.).",
])
def test_an_article_printed_in_section_5_counts_as_given(sentence):
    text, log = O.checks(sentence, ["646 c.p."], RENDERED, None)
    assert text == sentence and log["articles_removed"] == [] and O.VERIFY_MARK not in text


def test_a_section_5_article_s_sentence_keeps_its_figures_checked():
    text, log = O.checks("La querela va presentata entro sei mesi dal fatto (art. 124 c.p.).", ["646 c.p."], RENDERED,
                         None)
    assert text.endswith(O.VERIFY_MARK) and log["terms_flagged"][0]["terms"] == ["entro sei mesi"]


def test_an_article_neither_given_nor_in_section_5_is_removed():
    text, log = O.checks("Vale l'art. 1158 c.c. per l'usucapione. Bruno ha ragione.", ["646 c.p."], RENDERED, None)
    assert text == "Bruno ha ragione." and log["articles_removed"][0]["articles"] == ["1158 c.c."]


# --- row 155: an article stated against its rubrica ----------------------------------------------------------------------

RUBRICHE = {O._key("1810 c.c."): "Comodato senza determinazione di durata", O._key("640 c.p."): "Truffa",
            O._key("1051 c.c."): "Passaggio coattivo"}


def test_a_sentence_misstating_what_an_article_rules_is_marked():
    s = "Il comodato a tempo determinato, disciplinato dall'art. 1810 c.c., obbliga a restituire l'auto alla scadenza."
    text, log = O.checks(s, ["1810 c.c."], "", None, rubriche=RUBRICHE)
    assert text == f"{s} {O.VERIFY_MARK}"
    assert log["article_misstated"][0]["articles"] == [{"article": "1810 c.c.", "rubrica": RUBRICHE[O._key("1810 c.c.")],
                                                         "said": "Il comodato a tempo determinato"}]


@pytest.mark.parametrize("sentence", [
    "Il comodato senza determinazione di durata, disciplinato dall'art. 1810 c.c., cessa a richiesta.",
    "I fatti rientrano nel reato di truffa disciplinato dall'art. 640 c.p.",
    "La pretesa di Bruno è fondata sul diritto di passaggio coattivo disciplinato dall'art. 1051 c.c.",
    "Il comodato a tempo determinato è previsto dall'art. 1810 c.c.",          # «previsto»: not read
])
def test_a_sentence_matching_its_rubrica_is_not_marked(sentence):
    text, log = O.checks(sentence, ["1810 c.c.", "640 c.p.", "1051 c.c."], "", None, rubriche=RUBRICHE)
    assert O.VERIFY_MARK not in text and log["article_misstated"] == []


# --- C1: no S-id in the writer's message ---------------------------------------------------------------------------------

def test_the_writer_message_quotes_the_element_facts_and_holds_no_s_id(monkeypatch):
    monkeypatch.setenv("RULINGS_REASONING", "false")
    rows = [{"_article": ("1137", "c.c."), "s": {"plain_text": "Ogni condomino assente può impugnare.",
                                                 "titolo_articolo": "Impugnazione delle deliberazioni"}}]
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1137 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": [], "grade2_why": {}, "grade2_withheld": []})
    seen = {}

    def call(messages, max_tokens):
        seen["human"] = messages[-1].content
        return "Il parere."
    v = T20.verified()
    v["analysis"]["elementi"]["1137 c.c."][1]["cita_fatti"] = ["S3", "S9"]        # S9 names no sentence
    state = {"records": {"1137 c.c.": {"grade": 3}}, "sentences": [{"id": i, "text": t} for i, t in T20.SENTENCES]}
    O.write(state, v, rows, "Il caso.", "", call=call)
    assert not re.search(r"\bS\d+\b", seen["human"])
    assert "- condomino assente, dissenziente o astenuto: contestato (fatti del caso: «Marta Bellini non era " \
           "presente all'assemblea.»)" in seen["human"]


# --- row 167: internal labels -------------------------------------------------------------------------------------------

def test_the_computed_block_is_named_as_printed_and_other_internal_labels_never_print():
    prose = ("Con il rito abbreviato la pena è ridotta (vedi calcolo nel blocco processuale). "
             "L'art. 52 c.p. è tra i Confermati. Il quadro va verificato.")
    text, log = O.checks(prose, ["52 c.p."], "", None)
    assert "nella sezione 5 («Profili processuali e termini»)" in text and "blocco" not in text
    assert "Confermati" not in text and text.endswith("Il quadro va verificato.")
    assert log["internal_removed"][0]["labels"] == ["tra i Confermati"]
    text, _ = O.checks("I termini sono nel blocco «Profili processuali (calcolati)».", [], "", None)
    assert text == "I termini sono nella sezione 5 («Profili processuali e termini»)."


def test_the_computed_section_prints_its_status_labels_in_words():
    rendered = ("- azione possessoria: termine annuale DECORSO (fatto nel 2024), artt. 1168 e 1170 c.c.\n"
                "- estinzione per non uso: NON DECORSO, scade nel 2044.\n"
                "- ricorso: termine di 60 giorni — DA VERIFICARE la decorrenza: il caso non indica la data.")
    out, found = flow.computed_labels(rendered)
    assert found == ["DECORSO", "NON DECORSO", "DA VERIFICARE"] and not AI._STATUS_RE.search(out)
    assert "termine annuale già decorso" in out and "non ancora decorso, scade" in out and "da verificare la " in out
    assert flow.computed_labels("- querela: entro tre mesi.") == ("- querela: entro tre mesi.", [])


def test_the_printed_opinion_holds_no_internal_string():
    prose, _ = O.checks("Vedi il blocco processuale per i termini. Il fondo è nel gruppo «Possibili»? No. "
                        "Bruno, grado 3, va difeso.", [], "", None)
    printed = O.final_text(prose, flow.computed_labels("- usucapione: NON DECORSO (art. 1158 c.c.).")[0])
    assert not AI._STATUS_RE.search(printed) and not O._BLOCK_REF_RE.search(printed)
    assert not O._INTERNAL_LABEL_RE.search(printed)


# --- row 167: the role, its words, the disagreement ----------------------------------------------------------------------

def test_the_role_is_logged_with_its_words_and_the_frame_wins_a_disagreement(monkeypatch):
    seen = []
    monkeypatch.setattr(flow, "_log", lambda event, data: seen.append((event, data)))
    monkeypatch.setattr(intake, "resolve", lambda raw, s: {"rito": "civile", "role": "attore", "stage": "",
                                                           "role_why": "Bruno chiede di agire"})
    frame = {"frame": {"cliente": {"nome": "Bruno"},
                       "ruolo": {"intake": "convenuto", "citazione": ["Bruno è stato citato da Carla"]}}}
    monkeypatch.setattr(case_frame, "held", lambda holder: frame)
    state = {"intake": {"role": "attore"}, "text": "Bruno è stato citato da Carla."}
    p = posture.of(state, {flow.CASE_KEY: state["text"]})
    assert p["role"] == "convenuto"                                   # the choice: the frame's, as before
    assert dict(seen)["posture_role"] == {"role": "convenuto", "from": "frame", "evidence": "Bruno è stato citato "
                                          "da Carla", "intake_role": "attore", "intake_evidence": "Bruno chiede di "
                                          "agire", "frame_role": "convenuto"}
    assert dict(seen)["role_disagreement"] == {"intake": "attore", "frame": "convenuto", "intake_evidence":
                                               "Bruno chiede di agire", "frame_evidence": "Bruno è stato citato da "
                                               "Carla", "won": "frame"}


def test_the_intake_s_own_role_is_the_one_resolve_proposed_when_the_frame_beat_it_there(monkeypatch):
    seen = []
    monkeypatch.setattr(flow, "_log", lambda event, data: seen.append((event, data)))
    monkeypatch.setattr(intake, "resolve", lambda raw, s: {"rito": "civile", "role": "attore", "stage": "",
                                                           "role_why": "quadro del caso", "frame_conflicts": [
                                                               {"field": "ruolo", "step": "intake.resolve",
                                                                "proposed": "convenuto", "frame": "attore"}]})
    frame = {"frame": {"cliente": {"nome": "Bruno"}, "ruolo": {"intake": "attore", "citazione": ["Bruno chiede"]}}}
    monkeypatch.setattr(case_frame, "held", lambda holder: frame)
    monkeypatch.setattr(case_frame, "conflict", lambda *a, **k: None)
    p = posture.of({"intake": {"role": "convenuto"}, "text": "Bruno chiede."}, {flow.CASE_KEY: "Bruno chiede."})
    assert p["role"] == "attore" and dict(seen)["posture_role"]["intake_role"] == "convenuto"
    assert dict(seen)["role_disagreement"]["intake"] == "convenuto" and dict(seen)["role_disagreement"]["won"] == "frame"


def test_no_frame_the_intake_s_role_and_words_and_no_disagreement(monkeypatch):
    seen = []
    monkeypatch.setattr(flow, "_log", lambda event, data: seen.append((event, data)))
    monkeypatch.setattr(intake, "resolve", lambda raw, s: {"rito": "civile", "role": "attore", "stage": "",
                                                           "role_why": "Bruno chiede di agire"})
    monkeypatch.setattr(case_frame, "held", lambda holder: None)
    p = posture.of({"intake": {"role": "attore"}, "text": "Bruno agisce."}, {flow.CASE_KEY: "Bruno agisce."})
    assert p["role"] == "attore" and dict(seen)["posture_role"]["from"] == "intake"
    assert dict(seen)["posture_role"]["evidence"] == "Bruno chiede di agire" and "role_disagreement" not in dict(seen)


# --- row 175: the open points as statements -------------------------------------------------------------------------------

def test_the_open_points_reach_the_writer_as_statements():
    assert O.as_statement("Il caso non dice se il passaggio era pacifico: puoi precisarlo?") == \
        "Il caso non dice se il passaggio era pacifico."
    assert O.as_statement("Quando è avvenuto il fatto? Serve per i termini.") == \
        "Da chiarire con il cliente: quando è avvenuto il fatto. Serve per i termini."
    human = O.human_message("Il caso.", [], "", "", "", ["Il caso non dice la data: puoi precisarlo?",
                                                          "Il contratto era scritto?"])
    assert "?" not in human and "- Il caso non dice la data.\n- Da chiarire con il cliente: il contratto era " \
                                "scritto." in human


def test_puoi_precisarlo_never_reaches_the_opinion():
    prose = "**c) Il caso non dice se il percorso era usato da tutti i proprietari: puoi precisarlo?** Va chiarito."
    text, log = O.checks(prose, [], "", None)
    assert "?" not in text and text.startswith("**c) Il caso non dice se il percorso era usato da tutti i "
                                               "proprietari.**")
    assert len(log["questions_restated"]) == 1


# --- rows 154 / 180: the logs ---------------------------------------------------------------------------------------------

def test_the_withheld_general_part_no_longer_repeats_the_possible_one(monkeypatch):
    monkeypatch.setenv("GATES_LEGACY", "true")
    state = {"records": {"582 c.p.": {"grade": 3}, "55 c.p.": {"grade": 2}}}
    v = {"analysis": {"linea_principale": {"articolo": "582 c.p."}},
         "general_part": {"side": "difesa", "records": [{"article": "55 c.p.", "grade": 2}]}}
    m = O.material(state, v)
    assert m["general_part_possible"] == ["55 c.p."] and "general_part_withheld" not in m


def test_the_cited_tiers_list_the_fit_confirmed_not_cited():
    given = {"lines": ["1137 c.c."], "grade2": ["1129 c.c.", "1118 c.c."],
             "grade2_why": {"1129 c.c.": O.GRADE2_ROADS["fit"], "1118 c.c.": O.GRADE2_ROADS["law"]}}
    assert O.writer_cited_tiers("Marta impugna (art. 1137 c.c.).", given) == {
        "1137 c.c.": O.TIER_LINES, "1129 c.c.": O.CONFIRMED_NOT_CITED}
    assert O.writer_cited_tiers("Vale l'art. 1129 c.c.", given) == {"1129 c.c.": O.TIER_CONFIRMED}
    assert O.writer_cited_tiers("", given) == {}
