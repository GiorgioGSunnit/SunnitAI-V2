"""v79.19.30 (1 Dec): (1) an article is looked up by its number as the Section name's first dot-separated segment
(name = N, or name STARTS WITH N + '.' / '_'), never by the name with its dots stripped -- «1.0.0» (art. 1's comma
path) is never art. 100, «2.0.4.3» never art. 2043; (2) a direct question on an article with no facts («parlami di»,
«cosa dice», «spiegami», «articolo N …») takes the plain article path, never the case-first pipeline, also inside an
open case. Synthetic sections and sentences only; the graph stubbed.
"""

import os
import re
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from src.rag import article_text, intake, interactive_flow  # noqa: E402
from src.rag import defensive_generation as dg  # noqa: E402

# --- (1) the article key ------------------------------------------------------------------------------------------------

CP, CC = "doc-cp", "doc-cc"
SECTIONS = {
    CP: {"1": "Nessuno può essere punito per un fatto che non sia espressamente preveduto come reato dalla legge.",
         "1.0.0": "Nessuno può essere punito per un fatto che non sia espressamente preveduto come reato dalla legge.",
         "100": "(1) L'articolo che recitava: «Recidiva facoltativa …» è stato abrogato.",
         "100.0.0": "(1) L'articolo che recitava: «Recidiva facoltativa …» è stato abrogato.",
         "10.0.0": "Lo straniero che commette in territorio estero un delitto è punito secondo la legge italiana."},
    CC: {"2043": "Qualunque fatto doloso o colposo che cagiona ad altri un danno ingiusto obbliga al risarcimento.",
         "2043.0.0": "Qualunque fatto doloso o colposo che cagiona ad altri un danno ingiusto obbliga al risarcimento.",
         "2.0.4.3": "Testo di un comma di un articolo 2 (sintetico).",
         "20.4.3": "Testo di un comma di un articolo 20 (sintetico)."},
}


def _first_segment(name: str, num: str) -> bool:
    """The Cypher name match, as every lookup writes it: name = N or name STARTS WITH N + '.' / N + '_'."""
    return name == num or name.startswith(num + ".") or name.startswith(num + "_")


class _Result:
    def __init__(self, rows):
        self.rows = rows

    def data(self):
        return self.rows


class Graph:
    """A stub session for article_text's sections query: it answers by the query's own name match (asserted)."""

    def run(self, query, items=(), **_):
        assert "s.name = it.num OR s.name STARTS WITH it.num + '.'" in query and "replace(" not in query
        rows = []
        for it in items:
            for name, text in (SECTIONS.get(it["doc"]) or {}).items():
                if _first_segment(name, it["num"]):
                    rows.append({"doc": it["doc"], "num": it["num"], "d": {"id": it["doc"], "name": it["doc"]},
                                 "s": {"name": name, "plain_text": text,
                                       "type": "Articolo" if "." not in name else "Sottocomma"}, "next": None})
        return _Result(rows)


def test_articolo_100_codice_penale_is_the_section_named_100_never_1_0_0():
    rows = article_text.fetch_article(Graph(), CP, "100")
    assert [r["s"]["name"] for r in rows] == ["100.0.0"]
    assert "abrogat" in rows[0]["s"]["plain_text"]                       # the abrogation note, not art. 1's text
    assert "Nessuno può essere punito" not in rows[0]["s"]["plain_text"]


def test_art_2043_cc_is_still_2043_never_2_0_4_3():
    rows = article_text.fetch_article(Graph(), CC, "2043")
    assert [r["s"]["name"] for r in rows] == ["2043.0.0"]
    assert rows[0]["s"]["plain_text"].startswith("Qualunque fatto doloso")


def test_a_section_names_article_is_its_first_segment():
    for name, number in (("1.0.0", "1"), ("100.0.0", "100"), ("2.0.4.3", "2"), ("10.3", "10"), ("21-bis.0.0", "21-bis")):
        assert article_text.article_number(name) == number
        assert dg._article_num(name) == number


_CYPHER_NAME_STRIPPED = re.compile(r"replace\(\s*\w+\.name\s*,\s*['\"]\.['\"]")
_PY_NAME_STRIPPED = re.compile(r"name\w*['\")\]]*\s*(?:or\s+['\"]['\"]\)\s*)?\.replace\(\s*['\"]\.['\"]\s*,\s*['\"]['\"]")


def test_no_lookup_compares_a_section_name_with_its_dots_stripped():
    """Every Section-name lookup in src/ matches the first segment: no Cypher replace(x.name, '.', …), no Python
    name.replace('.', '') (which makes «1.0.0» of «100»)."""
    offenders = []
    for path in (ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for rx in (_CYPHER_NAME_STRIPPED, _PY_NAME_STRIPPED):
            offenders += [f"{path.relative_to(ROOT)}: {m.group(0)}" for m in rx.finditer(text)]
    assert offenders == []


# --- (2) the route ------------------------------------------------------------------------------------------------------

DIRECT = ["Parlami dell'articolo 100 del Codice Procedura Penale",                     # the sentence that went case-first
          "Parlami dell'articolo 100 del Codice di Procedura Penale italiano, per favore",   # nine words and more
          "Cosa dice l'art. 2043 c.c.?",
          "Spiegami l'articolo 1453 del codice civile",
          "articolo 100 codice penale"]
WITH_FACTS = ["Ho venduto la mia auto a Luigi e ora dice che ha vizi: cosa dice l'art. 1490 c.c.?",
              "Mario ha investito un pedone con l'auto. Spiegami l'art. 589 c.p. e cosa rischia Mario.",
              "Il mio datore di lavoro mi ha licenziato senza preavviso, cosa dice l'art. 2119 c.c.?"]


@pytest.mark.parametrize("message", DIRECT)
def test_a_direct_article_question_takes_the_plain_article_path(message):
    assert intake.direct_article_question(message)
    result = intake.detect(message, model=False)
    assert result["route"] == intake.RAG and result["route"] != intake.CASE_FIRST
    assert result["deliverable"] == "cenni" and result["why"]["deliverable"] == intake.DIRECT_ARTICLE
    assert result["facts"] is False                     # «Codice Procedura Penale» is no party
    assert not intake._frame_wanted(message)            # no case frame read for it


@pytest.mark.parametrize("message", WITH_FACTS)
def test_an_article_asked_about_ones_own_facts_is_not_a_direct_question(message):
    assert not intake.direct_article_question(message)
    assert intake.detect(message, model=False)["why"]["deliverable"] != intake.DIRECT_ARTICLE


def test_an_article_of_the_uploaded_document_stays_the_documents():
    deliverable, why = intake.deliverable_rule("Parlami dell'articolo 5", upload="Contratto (sintetico). Art. 5 ...",
                                               refers_to_upload=True)
    assert why != intake.DIRECT_ARTICLE


@pytest.mark.parametrize("message", DIRECT[:1] + DIRECT[2:3])
def test_inside_an_open_case_a_direct_article_question_is_no_reply(message, monkeypatch):
    parsed = []
    monkeypatch.setattr(interactive_flow, "parse_reply", lambda *a, **k: parsed.append(a) or {})
    state = {"state": interactive_flow.ANSWERED, "mode": "single"}
    assert interactive_flow.follow_up(message, state) is None           # the old path: intake, then the plain article
    assert parsed == []                                                  # never read as a reply to the case
