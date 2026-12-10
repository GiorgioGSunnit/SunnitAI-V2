"""article_suffix.py: every Latin suffix spelling normalised to the canonical form
the BE parser writes (SunnitAI-BE lex_package/parsing_utils/article_suffix.py,
an identical copy), and lookups that still find a legacy spelling."""

import os

os.environ.setdefault("NEO4J_URI", "bolt://localhost:7687")
os.environ.setdefault("NEO4J_USER", "neo4j")
os.environ.setdefault("NEO4J_PASSWORD", "test-password")
os.environ.setdefault("LLM_API_KEY", "test-key")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("EMBEDDING_PROVIDER", "openai")
os.environ.setdefault("EMBEDDING_API_KEY", "test-key")

import src.rag.defensive_generation as dg  # noqa: E402
from src.rag import issue_spotting  # noqa: E402
from src.rag.article_suffix import canonical_suffix, normalize_number, number_variants  # noqa: E402
from src.rag import article_suffix  # noqa: E402
import pytest  # noqa: E402


def test_spellings_normalise_to_one_form():
    assert canonical_suffix("novies") == "nonies" and canonical_suffix("quattuordecies") == "quaterdecies"
    assert canonical_suffix("ter  decies") == "terdecies" and canonical_suffix("vicies semel") == "unvicies"
    assert normalize_number("2545 octodecies") == "2545-octiesdecies"
    assert normalize_number("452-terdecies") == "452-terdecies"
    assert number_variants("21-nonies") == ["21-nonies", "21-novies"]
    assert number_variants("2051") == ["2051"]


def test_cited_articles_read_long_suffixes_whole():
    """The old list stopped at "decies": 452-terdecies was read as 452-ter."""
    refs = dg._refs_in("art. 452-terdecies c.p., art. 21-novies c.p.a. e art. 2545-octodecies c.c.")
    assert refs == [("452-terdecies", "c.p."), ("21-nonies", "c.p.a."), ("2545-octiesdecies", "c.c.")]


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def data(self):
        return self._rows


class _Session:
    """Holds one Section, named with a legacy spelling."""
    def __init__(self, name):
        self.name, self.asked = name, []

    def run(self, query, **params):
        num = params["items"][0]["num"]
        self.asked.append(num)
        if self.name in (f"{num}.0.0", num) or self.name.startswith(num + "."):
            return _Result([{"doc": "doc", "num": num, "d": {"id": "doc"}, "s": {"name": self.name}}])
        return _Result([])


def test_fetch_article_tries_the_canonical_spelling_then_legacy_ones():
    session = _Session("21-novies.0.0")
    rows = issue_spotting.fetch_article(session, "doc", "21-nonies")
    assert rows and rows[0]["s"]["name"] == "21-novies.0.0"
    assert session.asked == ["21-nonies", "21-novies"]       # one query per spelling, the canonical one first


# 79.19.40.14 (item 6): 31 -- «triciessemel», as the testi unici tributari print it (69-tricies, 69-triciessemel)
@pytest.mark.parametrize("raw,canonical,ordinal", [
    ("69-novenvicies", "69-novenvicies", 29), ("69-undetricies", "69-novenvicies", 29),
    ("69-tricies", "69-tricies", 30), ("69-triciessemel", "69-triciessemel", 31),
    ("69-tricies semel", "69-triciessemel", 31), ("69 TRICIESSEMEL", "69-triciessemel", 31),
    ("69-untricies", "69-triciessemel", 31),
    # the same prints write 28, 29, 32 and 33 as one word too (69-viciesocties … 69-triciester)
    ("69-viciesocties", "69-octovicies", 28), ("69-viciesnovies", "69-novenvicies", 29),
    ("69-triciesbis", "69-triciesbis", 32), ("69-tricies bis", "69-triciesbis", 32),
    ("69-triciester", "69-triciester", 33), ("69-tricies ter", "69-triciester", 33)])
def test_tricies_and_triciessemel_are_two_numbers(raw, canonical, ordinal):
    assert article_suffix.normalize_number(raw) == canonical
    assert article_suffix.ORDINAL[canonical.split("-")[1]] == ordinal

