"""79.19.40.31: (1) WRITER_SECTIONS (default false) -- the opinion in fixed, titled sections, every «Linee» and
«Confermati» article its own paragraph in «Applicazione delle norme», COVER_RULE never sent twice; (2)
BODY_FIGURES_FROM_BLOCK (default false) -- the procedural block's figures given as fixed facts, a body figure the block
lacks removed (figure_removed); (3b) CLAIM_CHECK (default false) -- each sentence citing a given article judged against
its text, a «no» removed through the checks' clean-up; (4) RULINGS_MUST_CITE (default false) and rulings_use per answer;
(5) GRADE_CAP (default 80) a setting; (6) repairs: a special law's article cited by its law's number counts as cited, a
label left after a stripped ruling goes, a lettered point whose heading went takes its body and the letters follow,
the Codice della navigazione and its regolamento loaded, D.Lgs. 174/2024 not yet in force. Defaults: .30's messages
and checks. Synthetic fixtures only (invented names, facts, article texts and ruling numbers); no model, no graph.
"""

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

import test_v79_19_33 as R33  # noqa: E402
import test_v79_19_40_30 as W30  # noqa: E402
from src.rag import interactive_flow as flow, opinion_writer as O, verbose_logger  # noqa: E402

SWITCHES = ("WRITER_SECTIONS", "BODY_FIGURES_FROM_BLOCK", "CLAIM_CHECK", "RULINGS_MUST_CITE", "WRITER_COVER_GIVEN",
            "PREJUDICE_TERMS", "CLAIMS_FIRST", "RULINGS_ON_LINES")


@pytest.fixture
def off(monkeypatch):
    for name in SWITCHES + ("GRADE_CAP",):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


# --- defaults --------------------------------------------------------------------------------------------------------

def test_off_the_system_text_and_the_message_are_30_s(off):
    assert O.system_text(False) == O.SYSTEM and O.parts_text() == O.ROW_112_PARTS
    assert O.parts_text(False) == O.NO_QUESTIONS_PARTS
    text = O.system_text(True, cover=True, on_rule=True)
    assert O.COVER_RULE in text and O.MUST_CITE_RULE not in text and O.FIGURES_RULE not in text
    assert O.SECTION_NAMES[3] not in text
    assert O.FIGURES_LEAD not in O.human_message("Il caso.", [], "Querela: entro tre mesi.")


def test_off_write_gives_no_figures_no_judging_and_no_section_key(off, logged):
    out, seen = W30._write(off, "La servitù è sorta (art. 1062 c.c.) e si prescrive in dieci anni.")
    assert "block_figures" not in out and "claim_check" not in out and "sections" not in out["coverage"]
    assert "dieci anni" in out["text"] and O.FIGURES_RULE not in seen["system"]
    assert out["checks"]["figure_removed"] == [] and out["checks"]["claim_removed"] == []


# --- (1) sections ----------------------------------------------------------------------------------------------------

def test_on_the_parts_are_the_seven_sections_in_order(off):
    off.setenv("WRITER_SECTIONS", "true")
    text = O.system_text(False, questions=True)
    at = [text.index(f"{n}. {name}") for n, name in enumerate(O.SECTION_NAMES, 1)]
    assert at == sorted(at) and O.ROW_112_PARTS not in text
    assert "ogni articolo dei gruppi «Linee» e «Confermati» ha un suo breve paragrafo" in text


def test_without_questions_there_is_no_answers_section(off):
    off.setenv("WRITER_SECTIONS", "true")
    text = O.system_text(False, questions=False)
    assert O.SECTION_NAMES[4] not in text and "5. Rischi" in text and "6. Punti da chiarire" in text
    assert O.section_names(False) == [n for n in O.SECTION_NAMES if n != O.SECTION_NAMES[4]]


def test_the_cover_rule_is_not_sent_twice_and_the_list_is_given_once(off):
    off.setenv("WRITER_SECTIONS", "true")
    off.setenv("WRITER_COVER_GIVEN", "true")
    out, seen = W30._write(off, "La servitù è sorta (art. 1062 c.c.).")
    assert O.COVER_RULE not in seen["system"] and seen["human"].count(O.COVER_LEAD) == 1
    assert out["coverage"]["asked"] is True and out["coverage"]["sections"] is True


def test_the_sections_list_the_articles_even_with_the_cover_switch_off(off):
    off.setenv("WRITER_SECTIONS", "true")
    out, seen = W30._write(off, "La servitù è sorta (art. 1062 c.c.).")
    listed = seen["human"].split(f"{O.COVER_LEAD}:\n")[1].split("\n\n")[0]
    assert "1062" in listed and "1051" in listed and O.COVER_RULE not in seen["system"]


def test_two_parts_take_the_sections_each(off):
    off.setenv("WRITER_SECTIONS", "true")
    assert O.system_text(False, two_parts=True).endswith(O.SECTIONS_TWO_PARTS)
    off.delenv("WRITER_SECTIONS")
    assert O.SECTIONS_TWO_PARTS not in O.system_text(False, two_parts=True)


def test_the_claims_prose_call_reads_the_sections_too(off):
    off.setenv("WRITER_SECTIONS", "true")
    assert O.SECTION_NAMES[6] in O.writer_parts(True)


def test_the_points_to_clarify_section_is_never_taken_out():
    text = "**6. Rischi**\n\nIl rischio è basso.\n\n**7. Punti da chiarire con il cliente**\n\n- Quando è stato firmato?"
    assert O.points_answers_out(text, asked=True)[1] == [] and O.points_answers_out(text, asked=False)[1] == []


# --- (2) the block's figures -----------------------------------------------------------------------------------------

BLOCK = ("- Querela: entro tre mesi dalla notizia del fatto.\n- Pena: reclusione da sei mesi a tre anni.\n"
         "- Prescrizione: 6 anni (7 anni e 6 mesi con interruzioni).\n- Rito abbreviato: riduzione di un terzo.\n"
         "- Notifica: 3 novembre 2026")
CASE = "Il 3 novembre 2026 Ugo Ferri ha ricevuto la notifica. Il contratto durava 4 anni."


def _fig():
    return O.figures_context(BLOCK, CASE, f"{CASE}\n{BLOCK}")


def test_the_block_s_figure_lines_are_read():
    assert O.block_figures(BLOCK) == ["Querela: entro tre mesi dalla notizia del fatto.",
                                      "Pena: reclusione da sei mesi a tre anni.",
                                      "Prescrizione: 6 anni (7 anni e 6 mesi con interruzioni).",
                                      "Rito abbreviato: riduzione di un terzo.", "Notifica: 3 novembre 2026"]


@pytest.mark.parametrize("sentence, gone", [
    ("La querela va proposta entro tre mesi dalla notizia del fatto.", []),
    ("Il rito abbreviato comporta la riduzione di 1/3 della pena.", []),             # the same fraction, as a number
    ("La prescrizione matura in 7 anni e 6 mesi.", []),
    ("Il contratto durava 4 anni e il termine è scaduto.", []),                       # the case's own figure
    ("Il termine di prescrizione decorre dal 3 novembre 2026.", []),                 # the block's date
    ("La pena è la reclusione da due a sei anni.", ["da due a sei anni"]),
    ("La pena è ridotta della metà.", ["metà"]),
    ("Il termine di 30 giorni decorre dal 14 dicembre 2026.", ["30 giorni", "14 dicembre 2026"]),
    ("Il contratto è stato firmato nel 2019 per cinque anni.", []),                  # no penalty, reduction or term
])
def test_a_figure_the_block_and_the_case_lack_is_found(sentence, gone):
    assert O.foreign_figures(sentence, _fig()) == gone


@pytest.mark.parametrize("sentence, figures, now", [
    ("La pena è la reclusione da due a sei anni, ridotta della metà.", ["da due a sei anni", "metà"],
     "La pena è la reclusione, ridotta."),
    ("La prescrizione è di dieci anni dalla data del fatto.", ["dieci anni"], ""),     # it cannot stand without it
    ("L'opposizione va proposta entro quaranta giorni dalla notifica del decreto.", ["quaranta giorni"], ""),
    ("Il termine di 30 giorni decorre dal 14 dicembre 2026.", ["30 giorni", "14 dicembre 2026"], ""),
])
def test_the_figure_goes_or_the_sentence_with_it(sentence, figures, now):
    assert O.without_figures(sentence, figures) == now


def test_a_time_limit_dated_from_the_reference_date_goes(logged):
    dated = f"{CASE}\n{BLOCK}\n14 dicembre 2026"            # the date checks' context: the reference date in it
    prose = "**1. Termini**\n\nLa querela va proposta entro tre mesi. Il termine di tre mesi decorre dal 14 dicembre 2026."
    text, log = O.checks(prose, [], BLOCK, None, known=CASE, dated=dated)
    assert "14 dicembre 2026" in text and log["date_removed"] == []                 # .30: it passes
    text, log = O.checks(prose, [], BLOCK, None, known=CASE, dated=dated, figures=_fig())
    assert "14 dicembre 2026" not in text and "La querela va proposta entro tre mesi." in text
    assert log["figure_removed"][0]["figures"] == ["14 dicembre 2026"] and log["figure_removed"][0]["now"] == ""
    entries = O.removal_entries(log)
    assert entries[0]["check"] == "figure_removed" and "14 dicembre 2026" in entries[0]["reason"]


def test_on_write_gives_the_figures_and_checks_them(off, logged):
    off.setenv("BODY_FIGURES_FROM_BLOCK", "true")
    W30._material(off)
    seen = {}

    def call(messages, max_tokens):
        seen.update(system=messages[0].content, human=messages[-1].content)
        return "La servitù è sorta (art. 1062 c.c.). La pena è la reclusione da due a sei anni."
    out = O.write(R33._state(), W30.VERIFIED, W30.ROWS, CASE, BLOCK, call=call)
    assert O.FIGURES_RULE in seen["system"] and f"{O.FIGURES_LEAD}:\n- Querela" in seen["human"]
    assert "da due a sei anni" not in out["text"] and out["block_figures"][0].startswith("Querela")
    assert out["checks"]["figure_removed"][0]["figures"] == ["da due a sei anni"]


def test_on_with_no_block_nothing_is_given_or_checked(off):
    off.setenv("BODY_FIGURES_FROM_BLOCK", "true")
    out, seen = W30._write(off, "La servitù è sorta (art. 1062 c.c.) e si prescrive in dieci anni.")
    assert "block_figures" not in out and O.FIGURES_RULE not in seen["system"]


# --- (3b) the claim check --------------------------------------------------------------------------------------------

TEXTS = [{"label": "999 c.c.", "text": "Il debitore inadempiente risponde del danno.", "tier": "Linee"},
         {"label": "998 c.c.", "text": "Il creditore deve provare il danno.", "tier": "Confermati"}]
OPINION = ("**1. Linea principale**\n\nL'art. 999 c.c. prevede che il debitore risponda del danno. L'art. 999 c.c. "
           "impone anche una penale del doppio. La responsabilità del debitore richiede la colpa grave secondo la "
           "legge.\n\n- Sul danno: l'art. 998 c.c. pone la prova a carico del creditore in parte.\n\n"
           "**2. Punti da chiarire con il cliente**\n\nIl contratto prevede una clausola sulla responsabilità? "
           "La responsabilità del debitore va provata dal creditore.")


def _judge(answers):
    asked = []

    def call(messages, max_tokens):
        asked.append(messages[1].content)
        lines = messages[1].content.split("FRASI:\n")[1].splitlines()
        return json.dumps({f"F{i}": next((v for k, v in answers.items() if k in line), "sì")
                           for i, line in enumerate(lines, 1)})
    return call, asked


def test_the_sentences_judged_and_those_exempt():
    items, exempt = O.claim_items(OPINION, TEXTS)
    assert [x["labels"] for x in items] == [["999 c.c."], ["999 c.c."], [], ["998 c.c."]]
    assert exempt == 4                    # two headings, the question, the sentence under «Punti da chiarire»


def test_a_no_is_removed_an_in_part_kept_and_logged():
    call, asked = _judge({"penale": "no", "colpa grave": "no", "in parte": "in parte"})
    got = O.run_claim_check(OPINION, TEXTS, call)
    assert got["calls"] == 2 and got["judged"] == 4 and got["missing"] == 0
    # the two calls run in parallel: their order is not fixed (79.19.40.35.1: the check made order-free)
    assert all("[999 c.c.] Il debitore" in a and "998 c.c." in a for a in asked)
    assert any("(testi: tutti)" in a for a in asked)
    assert len(got["remove"]) == 2 and len(got["partial"]) == 1
    text, log = O.checks(OPINION, ["999 c.c.", "998 c.c."], "", None, drop=got["remove"])
    assert "penale" not in text and "colpa grave" not in text and "in parte" in text
    assert "L'art. 999 c.c. prevede che il debitore risponda del danno." in text
    assert "va provata dal creditore" in text and len(log["claim_removed"]) == 2


def test_no_verdict_keeps_every_sentence():
    got = O.run_claim_check(OPINION, TEXTS, lambda m, n: "Non so.")
    assert got["remove"] == [] and got["missing"] == 4


def test_a_list_point_judged_no_goes_with_its_heading():
    prose = "Sui danni:\n\n- L'art. 999 c.c. impone una penale del doppio.\n\nIl resto regge."
    text, log = O.checks(prose, ["999 c.c."], "", None, drop=["- L'art. 999 c.c. impone una penale del doppio."])
    assert "penale" not in text and "Sui danni" not in text and "Il resto regge." in text


def test_the_batches_hold_twelve_sentences():
    many = " ".join(f"L'art. 999 c.c. dispone la regola numero {n} sul debitore." for n in range(13))
    call, asked = _judge({})
    got = O.run_claim_check(many, TEXTS, call)
    assert got["calls"] == 2 and got["judged"] == 13


def test_on_write_judges_and_logs(off, logged):
    off.setenv("CLAIM_CHECK", "true")
    W30._material(off)
    def call(messages, max_tokens):
        if messages[0].content == O.CLAIM_JUDGE_TEXT:
            lines = messages[1].content.split("FRASI:\n")[1].splitlines()
            return json.dumps({f"F{i}": "no" if "perpetua" in x else "sì" for i, x in enumerate(lines, 1)})
        return ("La servitù è sorta per destinazione del padre di famiglia (art. 1062 c.c.). L'art. 1062 c.c. rende "
                "la servitù perpetua e gratuita.")
    out = O.write(R33._state(), W30.VERIFIED, W30.ROWS, "Il caso.", "", call=call)
    assert "perpetua" not in out["text"] and "(art. 1062 c.c.)" in out["text"]
    assert out["claim_check"]["calls"] == 1 and out["claim_check"]["removed"] == 1
    assert [d for e, d in logged if e == "claim_check"][0]["judged"] == 2


# --- (4) rulings must be used ----------------------------------------------------------------------------------------

def test_the_must_cite_rule_only_with_the_switch_and_rulings_on_the_case(off, logged):
    out, seen = W30._write(off, "La servitù è sorta (art. 1062 c.c.).")
    assert O.MUST_CITE_RULE not in seen["system"] and out["rulings_use"]["asked"] is False
    off.setenv("RULINGS_MUST_CITE", "true")
    out, seen = W30._write(off, "La servitù è sorta (art. 1062 c.c.).")
    assert O.MUST_CITE_RULE in seen["system"] and out["rulings_use"]["asked"] is True
    assert seen["system"].index(O.RULINGS_REASONING_RULE) < seen["system"].index(O.MUST_CITE_RULE)
    assert [d for e, d in logged if e == "rulings_use"][-1] == out["rulings_use"]


def test_rulings_use_counts_by_article():
    use = O.rulings_use({"1062 c.c.": ["A", "B"], "1051 c.c.": ["C"]}, ["B"], True)
    assert use == {"asked": True, "given": 3, "cited": 1, "not_cited": 2,
                   "by_article": {"1062 c.c.": {"given": ["A", "B"], "cited": ["B"], "not_cited": ["A"]},
                                  "1051 c.c.": {"given": ["C"], "cited": [], "not_cited": ["C"]}}}


def test_rulings_on_the_rule_are_not_counted_as_on_the_case():
    texts = [{"label": "1062 c.c.", "text": "x", "sources": True,
              "passages": [{"estremi": "A", "text": "p"}, {"estremi": "B", "text": "q", "norma": True}]}]
    assert O.case_rulings(texts) == {"1062 c.c.": ["A"]}


# --- (5) the grading cap ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value, cap", [(None, 80), ("120", 120), (" 60 ", 60), ("tanti", 80), ("0", 80)])
def test_the_grading_cap_is_a_setting(off, value, cap):
    if value is not None:
        off.setenv("GRADE_CAP", value)
    assert flow.grade_cap_n() == cap and flow.GRADE_CAP == 80


def test_the_cap_reaches_the_grading(off):
    rows = [{"_article": (str(n), "c.c.")} for n in range(1, 200)]
    off.setenv("GRADE_CAP", "120")
    assert len(flow.grade_cap(rows, [])) <= 120 < len(rows)
    off.setenv("GRADE_CAP", "30")
    assert len(flow.grade_cap(rows, [])) <= 30


# --- (6) repairs -----------------------------------------------------------------------------------------------------

LABEL = "21-nonies Legge sul Procedimento Amministrativo 2026"


@pytest.mark.parametrize("text, hit", [
    ("L'annullamento d'ufficio (art. 21-nonies l. 241/1990) è tardivo.", True),
    ("Gli artt. 21-octies e 21-nonies della legge n. 241 del 1990 si applicano.", True),
    ("L'art. 21-nonies della legge sul procedimento amministrativo lo esclude.", True),
    ("L'art. 21 l. 241/1990 non c'entra.", False),
    ("L'art. 21-nonies d.lgs. 33/2013 non esiste.", False),
])
def test_a_special_law_s_article_cited_by_its_number_is_cited(text, hit):
    assert O.law_cited(text, LABEL) is hit
    assert (LABEL in O.coverage(text, [LABEL])["cited"]) is hit


@pytest.mark.parametrize("item, left", [("-:", True), ("- **Sul dolo:**", True), ("- :", True),
                                        ("- Il dolo è escluso dai fatti.", False)])
def test_a_point_left_with_its_label_only(item, left):
    assert O.label_left(item) is left


def test_a_point_left_with_its_label_goes_with_its_heading():
    prose = ("La linea regge.\n\nGiurisprudenza:\n\n- Sul dolo: Cass. pen., Sez. V, n. 9191/2026.\n\n"
             "- Sulla colpa: Cass. pen., Sez. IV, n. 9292/2026.\n\nIl resto.")
    text, log = O.checks(prose, [], "", None)
    assert "Sul dolo" not in text and "Giurisprudenza" not in text and "Il resto." in text
    assert len(log["label_only_removed"]) == 2


def test_a_lettered_point_whose_heading_goes_takes_its_body_and_the_letters_follow():
    prose = ("**A) Il furto (art. 999 c.p.)**\n\nIl fatto integra il furto.\n\nLa pena è alta.\n\n"
             "**B) La truffa**\n\nNon c'è artificio.\n\n**C) Il danno**\n\nIl danno è lieve.")
    text, log = O.checks(prose, [], "", None)
    assert "furto" not in text and "**A) La truffa**" in text and "**B) Il danno**" in text
    assert len(log["letter_body_removed"]) == 2 and log["letters_renumbered"]


def test_the_codice_della_navigazione_is_loaded_under_its_exact_names():
    data = json.loads((ROOT / "data" / "corpus_expected.json").read_text(encoding="utf-8"))
    assert data["laws"]["R.D. 327/1942"]["archive_names"] == ["R.D. 327/1942 - Codice della navigazione"]
    assert data["laws"]["d.P.R. 328/1952"]["archive_names"] == [
        "D.P.R. 328/1952 - Regolamento per l'esecuzione del codice della navigazione"]


def test_174_2024_is_not_yet_in_force_like_the_other_tax_acts():
    data = json.loads((ROOT / "data" / "corpus_expected.json").read_text(encoding="utf-8"))
    record = data["currency"]["D.Lgs. 174/2024 - Testo unico dei tributi erariali minori"]
    assert record["status"] == "non ancora in vigore" and record["status_from"] == "2027-01-01"


# --- docs ------------------------------------------------------------------------------------------------------------

def test_the_five_settings_are_documented_and_the_titles_are_drafts():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    for name in ("WRITER_SECTIONS", "BODY_FIGURES_FROM_BLOCK", "CLAIM_CHECK", "RULINGS_MUST_CITE", "GRADE_CAP"):
        assert f"| `{name}` |" in flags
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    lines = [x for x in copy.splitlines() if "SECTION_NAMES" in x]
    assert lines and all("bozza" in x for x in lines)
    assert any("Applicazione delle norme" in x for x in lines)
