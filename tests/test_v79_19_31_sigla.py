"""v79.19.31 (a): a code sigla that runs on into another dotted letter is another code's -- «c.c» inside «c.c.i.i.» and
«c.c.n.l.», «c.p» inside «c.p.i.» and «c.p.m.p.» (Antonelo's ingest reply of 1 Dec). Every reader built from
defensive_generation._CODE_SPELLINGS refuses it: _code_after, _code_of, _CITED_ARTICLE_RE, the «artt.» lists (_LIST_ITEM),
citations.article_refs. «art. 67 l. fall.» names no code. The main codes read as before.
"""

import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from src.rag import citations  # noqa: E402
from src.rag import defensive_generation as dg  # noqa: E402


def _all_readers(text):
    return {"cited": dg._CITED_ARTICLE_RE.findall(text), "refs": citations.article_refs(text),
            "lists": [items for _, _, items in dg._article_lists(text)]}


@pytest.mark.parametrize("text", ["51 c.c.i.i.", "art. 51 c.c.i.i.", "art. 10 c.p.i.", "art. 10 c.p.i, comma 2",
                                  "art. 67 l. fall.", "art. 2 c.c.n.l.", "art. 3 c.p.m.p.", "artt. 51 e 52 c.c.i.i.",
                                  "art. 2 C.C.N.L."])
def test_another_code_s_sigla_is_no_main_code(text):
    assert _all_readers(text) == {"cited": [], "refs": [], "lists": []}


@pytest.mark.parametrize("sigla", ["c.c.i.i.", "c.p.i.", "c.c.n.l.", "c.p.m.p.", "l. fall."])
def test_the_code_after_a_number_and_the_code_of_a_sigla_refuse_it(sigla):
    assert dg._code_after(sigla, []) is None and dg._code_of(sigla) is None


@pytest.mark.parametrize("text,refs", [
    ("art. 2043 c.c.", [("2043", "c.c.")]), ("art. 2043 c.c. a pena di decadenza", [("2043", "c.c.")]),
    ("art. 2043 c.c., e poi", [("2043", "c.c.")]), ("art. 2043 cc", [("2043", "c.c.")]),
    ("art. 2043 C.C.", [("2043", "c.c.")]), ("art. 2043 c.c", [("2043", "c.c.")]),
    ("art. 575 c.p. e art. 360 c.p.c.", [("575", "c.p."), ("360", "c.p.c.")]),
    ("art. 114 c.p.p.", [("114", "c.p.p.")]), ("art. 34 c.d.s.", [("34", "c.d.s.")]),
    ("art. 2043 del codice civile", [("2043", "c.c.")]), ("art. 2043 cod. civ.", [("2043", "c.c.")]),
    ("artt. 1176 e 1218 c.c.", [("1176", "c.c."), ("1218", "c.c.")]),
])
def test_the_main_codes_read_as_before(text, refs):
    assert citations.article_refs(text) == refs
    for sigla in ("c.c.", "c.p.", "c.p.c.", "c.p.p.", "c.p.a.", "c.d.s.", "cpp"):
        assert dg._code_of(sigla) and dg._code_after(sigla, [])
