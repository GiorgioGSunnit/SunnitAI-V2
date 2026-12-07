"""79.19.38.2 (Flav, 7 Dec 2026) -- on 79.19.38.1 + review_fixes_7919381.diff (rows 189-190) + review_fixes_7919381_b.diff
(rows 193-194):

  195  procedural_facts.PROCEDIBILITA_RULES: an offence whose procedibilità another article states takes that article's
       block (rule_block, with_rule; attach reads the articles in one query) -- 609-septies c.p. for 609-bis and 609-ter,
       597, 623-ter and 649-bis c.p. for the offences their text names. 609-bis is no longer «d'ufficio (regola generale:
       l'articolo non prevede la querela)». A «si procede d'ufficio: 1) …; 2) …» list is one condition per item. The
       «Termini» line «querela: termine di 3 mesi (art. 124 c.p.)» stays only for an offence on three months.
  191  opinion_writer.PRINT_TERM_MARKS False: «terms_unknown» logged, the sentence as written.
  192  opinion_writer.checks: a precluded rito's sentence removed where it opened its paragraph -- the next sentence opens
       the paragraph (paragraph_opening): a back-reference to the removed one goes with it, a connective comes off, the
       first letter upper-case, the list marker kept.

The texts of 609-septies and 649-bis below are this file's own wording in the shape of the law (one article states the
querela, its term, the irrevocable querela and a numbered list of d'ufficio cases; the other names the offences of its
chapter); 609-bis's first comma is the code's. Invented sentences elsewhere; no model, no graph.
"""

import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from src.rag import lawyer_method as M  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import procedural_facts as P  # noqa: E402
from src.rag import render_computed as R  # noqa: E402
from src.rag import rule_quote  # noqa: E402

SEPTIES = ("I delitti previsti dagli articoli 609-bis e 609-ter sono punibili a querela della persona offesa.\n"
           "Salvo quanto previsto dall'articolo 597, terzo comma, il termine per la proposizione della querela è di "
           "dodici mesi.\nLa querela proposta è irrevocabile.\nSi procede tuttavia d'ufficio:\n1) se il fatto di cui "
           "all'articolo 609-bis è commesso nei confronti di persona che non ha compiuto gli anni diciotto;\n2) se il "
           "fatto è commesso da un pubblico ufficiale nell'esercizio delle proprie funzioni;\n3) se il fatto è connesso "
           "con altro delitto per il quale si deve procedere d'ufficio.")
BIS = ("Chiunque, con violenza o minaccia o mediante abuso di autorità, costringe taluno a compiere o subire atti "
       "sessuali è punito con la reclusione da sei a dodici anni.")
CHAPTER = ("Per i fatti perseguibili a querela preveduti dagli articoli 640, terzo comma, 640-ter, quarto comma, e per i "
           "fatti di cui all'articolo 646, secondo comma, o aggravati dalle circostanze di cui all'articolo 61, primo "
           "comma, numero 11, si procede d'ufficio qualora ricorrano circostanze aggravanti ad effetto speciale ovvero "
           "se la persona offesa è incapace per età o per infermità.")
FRAUD = ("Chiunque, con artifizi o raggiri, procura a sé un ingiusto profitto con altrui danno è punito con la reclusione "
         "da sei mesi a tre anni. Il delitto è punibile a querela della persona offesa.")


class _Result:
    def __init__(self, rows):
        self.rows = rows

    def data(self):
        return self.rows


class Graph:
    """The two reads of attach: the store (stored: {number: facts}) and the rule articles' texts (texts)."""

    def __init__(self, texts=None, stored=None, fail=False):
        self.texts, self.stored, self.fail, self.queries = texts or {}, stored or {}, fail, []

    def run(self, query, **kw):
        self.queries.append(query)
        if query == P.RULES_QUERY:
            if self.fail:
                raise RuntimeError("read refused")
            return _Result([{"doc": it["doc"], "num": it["num"], "plain_text": self.texts[it["num"]], "abstract": None}
                            for it in kw["items"] if it["num"] in self.texts])
        import json
        return _Result([{"doc": it["doc"], "num": it["num"], "facts": json.dumps(self.stored[it["num"]]),
                         "version": P.VERSION} for it in kw["items"] if it["num"] in self.stored])


def _row(number, text):
    return {"_article": (number, "c.p."), "s": {"name": number, "plain_text": text}, "d": {"id": "CODICE_PENALE"}}


# --- row 195: the procedibilità another article states ----------------------------------------------------------------------

def test_609_bis_is_no_longer_d_ufficio_by_the_general_rule():
    row = _row("609-bis", BIS)
    counts = P.attach(Graph({"609-septies": SEPTIES}), [row])
    assert counts == {"store": 0, "computed": 1, "rule": 1}
    line = P.line("609-bis", "Violenza sessuale", P.by_number([row])["609-bis"])
    assert "regola generale" not in line and "procedibile d'ufficio (" not in line
    # 79.19.39 (row 195): no record read -- every case open, numbered, then «altrimenti a querela» (test_v79_19_39.py)
    assert line.startswith("- Violenza sessuale (art. 609-bis c.p.): procedibilità: d'ufficio se il fatto di cui "
                           "all'articolo 609-bis è commesso nei confronti di persona che non ha compiuto gli anni "
                           "diciotto (art. 609-septies c.p., co. 2, n. 1) — da verificare sui fatti del caso; o se il "
                           "fatto è commesso da un pubblico ufficiale")
    assert "altrimenti a querela della persona offesa (art. 609-septies c.p., co. 1)" in line and "solo se" not in line
    assert "querela entro dodici mesi (art. 609-septies c.p., co. " in line and "querela irrevocabile (art. 609-septies" \
        in line
    assert "reclusione da sei a dodici anni" in line                # its own pena, competenza, prescription stay


def test_609_ter_takes_the_block_too_and_each_listed_case_is_a_condition():
    row = _row("609-ter", "La pena stabilita dall'articolo 609-bis è aumentata di un terzo se i fatti sono commessi "
                          "nei confronti di persona della quale il colpevole sia l'ascendente.")
    P.attach(Graph({"609-septies": SEPTIES}), [row])
    facts = row["_proc"]
    assert facts["querela"] is True and facts["procedibilita_rule"] == ["art. 609-septies c.p."]
    conds = facts["ufficio_condizioni"]
    assert [c["opener"] for c in conds] == ["se", "se", "se"] and all(c["comma"].startswith("art. 609-septies c.p.")
                                                                      for c in conds)
    assert conds[2]["text"] == "il fatto è connesso con altro delitto per il quale si deve procedere d'ufficio"


def test_with_no_rule_article_in_the_graph_or_its_read_failing_the_facts_are_as_before():
    for graph in (Graph({}), Graph({"609-septies": SEPTIES}, fail=True)):
        row = _row("609-bis", BIS)
        P.attach(graph, [row])
        assert row["_proc"]["procedibilita"] == P.UFFICIO_DEFAULT and "procedibilita_rule" not in row["_proc"]


def test_a_stored_entry_takes_the_rule_and_from_row_reads_it_after_attach():
    stored = {"609-bis": {"version": P.VERSION, "procedibilita": P.UFFICIO_DEFAULT, "querela": False,
                          "pena": "reclusione da sei a dodici anni (co. 1)"}}
    row = _row("609-bis", BIS)
    assert P.attach(Graph({"609-septies": SEPTIES}, stored), [row]) == {"store": 1, "computed": 0, "rule": 1}
    assert row["_proc"]["querela"] is True and row["_proc"]["source"] == "store"
    assert P.from_row(row)["querela_comma"] == "art. 609-septies c.p., co. 1"     # the records read from_row
    assert P.from_row(_row("609-bis", BIS))["procedibilita"] == P.UFFICIO_DEFAULT  # a row attach never saw: as before


def test_an_article_naming_its_chapter_s_offences_adds_its_cases_to_a_querela_offence():
    commi = rule_quote.row_commi({"s": {"plain_text": CHAPTER}}, suffixed=True)
    assert P.named_offences(commi) == ["640", "640-ter", "646"]          # never 61, never «numero 11»
    fraud = _row("640", FRAUD)
    P.attach(Graph({"649-bis": CHAPTER}), [fraud])
    facts = fraud["_proc"]
    assert facts["querela"] is True and facts["querela_comma"] == "testo"       # its own querela
    assert [(c["comma"], c["text"]) for c in facts["ufficio_condizioni"]] == [
        ("art. 649-bis c.p.", "ricorrano circostanze aggravanti ad effetto speciale"),
        ("art. 649-bis c.p.", "la persona offesa è incapace per età o per infermità")]
    assert facts["procedibilita_rule"] == ["art. 649-bis c.p."]


def test_a_rule_stating_no_querela_leaves_an_offence_d_ufficio_by_its_text():
    other = _row("646", "Chiunque si appropria del denaro altrui è punito con la reclusione da due a cinque anni.")
    P.attach(Graph({"649-bis": CHAPTER}), [other])
    assert other["_proc"]["procedibilita"] == P.UFFICIO_DEFAULT and "procedibilita_rule" not in other["_proc"]


def test_a_rule_is_applied_once():
    block = P.rule_block("609-septies", rule_quote.row_commi({"s": {"plain_text": SEPTIES}}, suffixed=True))
    once = P.with_rule({"procedibilita": P.UFFICIO_DEFAULT, "querela": False}, [block], "609-bis")
    assert P.with_rule(once, [block], "609-bis") == once and len(once["ufficio_condizioni"]) == 3


def test_a_numbered_d_ufficio_list_is_one_condition_per_item():
    commi = [(1, "Il delitto è punibile a querela della persona offesa."),
             (2, "Si procede d'ufficio: 1) se il fatto è commesso con armi; [2) se il fatto è commesso di notte;] "
                 "3) se la persona offesa è minore.")]
    assert [(c["opener"], c["text"]) for c in P.conditions(commi)] == [
        ("se", "il fatto è commesso con armi"), ("se", "la persona offesa è minore")]      # the bracketed item: none


QUERELA_TERM = {"id": "querela", "ref": "art. 124 c.p.", "text": "querela: termine di 3 mesi dalla notizia del fatto"}
OTHER_TERM = {"id": "prescrizione_ordinaria", "ref": "art. 2946 c.c.", "text": "prescrizione ordinaria: 10 anni"}


def test_the_three_month_line_goes_when_no_offence_shown_is_on_three_months():
    twelve = {"querela": True, "querela_termine": "dodici mesi (art. 609-septies c.p., co. 2)"}
    analysis = {"offences": [("609-bis", "Violenza sessuale")], "offence_facts": {"609-bis": twelve}}
    assert R.querela_terms([QUERELA_TERM, OTHER_TERM], analysis) == [OTHER_TERM]
    default = {"querela": True, "querela_termine": P.QUERELA_DEFAULT}
    analysis = {"offences": [("609-bis", "Violenza sessuale"), ("612", "Minaccia")],
                "offence_facts": {"609-bis": twelve, "612": default}}
    assert R.querela_terms([QUERELA_TERM, OTHER_TERM], analysis) == [QUERELA_TERM, OTHER_TERM]
    unread = {"querela": True}
    analysis = {"offences": [("612", "Minaccia")], "offence_facts": {"612": unread}}
    assert R.querela_terms([QUERELA_TERM], analysis) == [QUERELA_TERM]


# --- row 191: the unknown terms logged, not printed ---------------------------------------------------------------------------

def test_an_unknown_term_is_logged_and_the_sentence_left_as_written():
    assert O.PRINT_TERM_MARKS is False
    prose = "Se si configurasse una servitù acquavolta, Bruno potrebbe passare. Resta la servitù acquavolta."
    text, log = O.checks(prose, [], "", None, vocabulary="Bruno ha un fondo. Il passaggio coattivo è dovuto.")
    assert text == prose and O.TERM_MARK not in text
    assert [(e["term"], e["first"], e["printed"]) for e in log["terms_unknown"]] == [
        ("servitù acquavolta", True, False), ("servitù acquavolta", False, False)]


# --- row 192: the paragraph a removed rito sentence opened --------------------------------------------------------------------

@pytest.fixture
def rites():
    got = M.rite_statuses("reclusione da sei a dodici anni", "609-bis")         # the patteggiamento precluded (row 193)
    assert any(r["id"] == "patteggiamento" and r["status"] == M.PRECLUDED for r in got)
    return got


def test_the_next_sentence_opens_the_paragraph(rites):
    prose = ("**Riti alternativi**\nIl patteggiamento è la strada più rapida. Tuttavia, il giudizio abbreviato resta "
             "percorribile.\nAltro paragrafo.")
    text, log = O.checks(prose, [], "", None, rites=rites)
    assert text == "**Riti alternativi**\nIl giudizio abbreviato resta percorribile.\nAltro paragrafo."
    assert log["rito_removed"][0]["next_opens"] == {"was": "Tuttavia, il giudizio abbreviato resta percorribile.",
                                                    "now": "Il giudizio abbreviato resta percorribile."}


def test_a_sentence_referring_back_to_the_removed_one_goes_with_it(rites):
    prose = ("Il patteggiamento è la strada più rapida. In tal caso la pena sarebbe ridotta. Tale rito richiede il "
             "consenso del pubblico ministero. In alternativa, va valutato il giudizio abbreviato.")
    text, log = O.checks(prose, [], "", None, rites=rites)
    assert text == "Va valutato il giudizio abbreviato."
    assert [bool(e.get("follows")) for e in log["rito_removed"]] == [False, True, True]


def test_the_list_marker_stays_and_a_removal_inside_the_paragraph_changes_nothing_else(rites):
    text, _ = O.checks("- Il patteggiamento è la strada più rapida. Ciò nonostante, l'abbreviato resta.", [], "", None,
                       rites=rites)
    assert text == "- L'abbreviato resta."
    prose = "La difesa valuterà i riti. Il patteggiamento è la strada più rapida. Tuttavia, l'abbreviato resta."
    text, log = O.checks(prose, [], "", None, rites=rites)
    assert text == "La difesa valuterà i riti. Tuttavia, l'abbreviato resta." and "next_opens" not in log["rito_removed"][0]


def test_paragraph_opening():
    assert O.paragraph_opening("è comunque ammesso il giudizio abbreviato.") == "È comunque ammesso il giudizio abbreviato."
    assert O.paragraph_opening("Peraltro, **la difesa** può chiedere l'abbreviato.") == "**La difesa** può chiedere l'abbreviato."
    assert O.paragraph_opening("Ciò consentirebbe una riduzione.") == ""
    assert O.paragraph_opening("Anche se la pena è alta, l'abbreviato resta.") == "Anche se la pena è alta, l'abbreviato resta."
