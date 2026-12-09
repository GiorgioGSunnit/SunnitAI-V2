"""link_ruling_citations.py: the incremental selection (--new-only reads only rulings without the stamp) and the
stamp's name, which the nightly line and the health report rely on."""
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("NEO4J_URI", "bolt://localhost:7687")
os.environ.setdefault("NEO4J_USER", "neo4j")
os.environ.setdefault("NEO4J_PASSWORD", "test-password")
os.environ.setdefault("LLM_API_KEY", "test-key")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("EMBEDDING_PROVIDER", "openai")
os.environ.setdefault("EMBEDDING_API_KEY", "test-key")

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("link_ruling_citations", HERE.parent / "scripts" / "link_ruling_citations.py")
lrc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lrc)


def test_full_pass_reads_every_ruling_and_new_only_skips_the_stamped_ones():
    assert lrc.STAMP == "cites_linked_at"
    assert lrc.ruling_query(False) == \
        "MATCH (d:Document {document_type: 'interpretation'}) RETURN d.id AS id ORDER BY id"
    assert lrc.ruling_query(True) == \
        "MATCH (d:Document {document_type: 'interpretation'}) WHERE d.cites_linked_at IS NULL RETURN d.id AS id ORDER BY id"
    assert lrc.ruling_query(True, 50).endswith(" ORDER BY id LIMIT $n")
    assert lrc.ruling_query(False, 0).endswith(" ORDER BY id")

    assert "--new-only" in lrc.__doc__ and "cites_linked_at" in lrc.__doc__


# --- 9 Dec 2026: lists of articles, the dry run for named rulings, the read-only count (synthetic texts only) --------

import pytest  # noqa: E402

from exp_ruling_links import cited_articles  # noqa: E402  (the scripts folder is on sys.path once lrc is loaded)


@pytest.mark.parametrize("text, cited", [
    ("Il reato di cui agli artt. 646 e 61, n. 11, cod. pen. è contestato.", ["646 c.p.", "61 c.p."]),
    ("Il reato di cui agli artt. 646 e 61, n. 11, cod pen. è contestato.", ["646 c.p.", "61 c.p."]),
    ("in relazione agli artt. 314, 357 e 358 c.p. la qualifica rileva", ["314 c.p.", "357 c.p.", "358 c.p."]),
    ("concorso ai sensi degli artt. 110 e 646 cod pen nella condotta", ["110 c.p.", "646 c.p."]),
    ("violazione dell'art. 606 cod proc pen e degli artt. 1218 e 1223 cod civ", ["606 c.p.p.", "1218 c.c.",
                                                                                "1223 c.c."]),
])
def test_a_list_of_articles_under_one_code_is_read_whole(text, cited):
    assert cited_articles(text) == cited


def test_no_code_no_article():
    assert cited_articles("gli artt. 3 e 4 codpen e il codice") == []
    assert cited_articles("ai sensi degli artt. 5 e 6 della legge n. 1 del 2099") == []


class _Codes(lrc.Codes):
    """Codes without a graph: c.p. holds 61, 110, 314, 357, 646 (no 358)."""

    def __init__(self):
        self.docs = {"c.p.": [("cp", "Codice Penale", {f"{n}.0.0": f"cp{n}" for n in ("61", "110", "314", "357", "646")})]}


def test_the_dry_run_lists_the_edges_to_add_and_to_remove():
    sections = [{"id": "s1", "name": "1", "text": "Il reato di cui agli artt. 646 e 61, n. 11, cod pen. è contestato."},
                {"id": "s2", "name": "2", "text": "Nessun articolo qui."}]
    existing = [{"section": "s1", "target": "cp61", "article": "61", "code": "c.p.", "created_by": lrc.CREATED_BY},
                {"section": "s2", "target": "cp110", "article": "110", "code": "c.p.", "created_by": lrc.CREATED_BY},
                {"section": "s2", "target": "cp314", "article": "314", "code": "c.p.", "created_by": "someone_else"}]
    got = lrc.ruling_diff(sections, existing, _Codes())
    assert got["add"] == [("1", "646 c.p.", "article")] and got["keep"] == 1
    assert got["remove"] == [("2", "110 c.p.")] and got["other"] == [("2", "314 c.p.")]


def test_the_count_finds_the_lists_with_fewer_links_than_articles():
    text = "Gli artt. 314, 357 e 358 c.p.; poi gli artt. 646 e 61, n. 11, cod pen.; e l'art. 110 c.p."
    assert lrc.list_runs(text) == [("c.p.", ["314", "357", "358"]), ("c.p.", ["646", "61"])]
    got = lrc.short_lists(text, [("314", "c.p."), ("357", "c.p."), ("358", "c.p."), ("61", "c.p."), (None, None)],
                          _Codes())
    assert got == [("c.p.", ["646", "61"], ["646"], ["646"])]
    # 358 not in the code: short, but nothing a pass would link
    assert lrc.short_lists("Gli artt. 314, 357 e 358 c.p.", [("314", "c.p."), ("357", "c.p.")], _Codes()) == \
        [("c.p.", ["314", "357", "358"], ["358"], [])]


def test_the_read_only_modes_refuse_to_write():
    for argv in (["--rulings", "x", "--write"], ["--count-lists", "--write"], ["--count-lists", "--undo"]):
        with pytest.raises(SystemExit) as e:
            lrc.main(argv)
        assert "read-only" in str(e.value)
