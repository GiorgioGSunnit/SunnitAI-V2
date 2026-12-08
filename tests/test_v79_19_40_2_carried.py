"""79.19.40.2 -- carried from 4747491 as they stand, with their tests: fix A of the 7 Dec live patch (the pena readers
take «ad»: procedural_facts._PENA_RE, lawyer_method.pena_of; tests of tests/test_v79_19_38_p.py) with its 79.19.39.3
addendum (a unit in the singular, a maximum's «e N mesi»), and scripts/fill_procedural_store.py's --export, --diff,
--report and --restore (tests of tests/test_v79_19_39_3_addendum.py). Invented texts and article numbers only."""
import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import pytest  # noqa: E402

from src.rag import lawyer_method as lm  # noqa: E402
from src.rag import procedural_facts as pf  # noqa: E402
from src.rag import procedural_facts as P  # noqa: E402

sys.path.insert(0, str(HERE.parent / "scripts"))
import fill_procedural_store as FPS  # noqa: E402

PENA_AD = "Chiunque commette il fatto è punito con la reclusione da sei mesi ad otto anni e con la multa da euro 300 a euro 3.000."


# --- A ------------------------------------------------------------------------------------------------------------------
def test_a_procedural_pena_reads_ad():
    text, high, ergastolo = pf.pena(PENA_AD)
    assert text.startswith("reclusione da sei mesi ad otto anni") and high == 8 and not ergastolo


def test_a_pena_of_reads_ad():
    p = lm.pena_of(PENA_AD)
    assert p["known"] and p["low"] == 0.5 and p["high"] == 8 and not p["pecuniary"]


def test_a_fino_ad():
    assert pf.pena("è punito con la reclusione fino ad otto anni")[1] == 8
    assert lm.pena_of("è punito con la reclusione fino ad undici anni")["high"] == 11


def test_a_the_rites_no_longer_read_a_fine_only():
    rows = {r["id"]: r for r in lm.rite_statuses(PENA_AD, "999")}
    assert all("sola pena pecuniaria" not in r["line"] for r in rows.values())
    assert rows["particolare_tenuita"]["status"] == lm.POSSIBLE and rows["particolare_tenuita"]["why"] == "pena"


def test_a_plain_a_unchanged():
    assert pf.pena("è punito con la reclusione da sei mesi a cinque anni")[1] == 5
    assert lm.pena_of("è punito con la reclusione da sei mesi a cinque anni")["low"] == 0.5



# --- (5) row 198: the store's export and diff ------------------------------------------------------------------------

OLD = {"procedibilita": "d'ufficio", "pena": "la sola pena pecuniaria", "competenza": "tribunale monocratico"}
NEW = {"procedibilita": "d'ufficio", "pena": "la reclusione da sei mesi a tre anni", "competenza": "tribunale "
       "monocratico", "termine": ""}


class _Session:
    def __init__(self, rows):
        self.rows, self.queries = rows, []

    def run(self, query, **kw):
        self.queries.append((query, kw))
        rows = self.rows

        class _R:
            def data(self):
                return rows
        return _R()


class _Store:
    def prefix_docs(self, session, prefixes):
        return {p: ["doc-cp"] for p in prefixes}


def test_the_export_keeps_each_section_s_entry_as_stored():
    rows = [{"doc": "doc-cp", "name": "9901.0.0", "id": "sec-1", "element_id": "4:x:1", "facts": json.dumps(OLD),
             "version": 4}]
    session = _Session(rows)
    data = FPS.export(session, ["c.p."], _Store())
    assert data["entries"]["c.p."] == [{"doc": "doc-cp", "name": "9901.0.0", "number": "9901", "id": "sec-1",
                                        "element_id": "4:x:1", "proc_version": 4, "proc_facts": json.dumps(OLD)}]
    query = session.queries[0][0]
    assert "SET" not in query.upper() and "MERGE" not in query.upper() and "proc_facts IS NOT NULL" in query


def test_the_diff_counts_per_field_with_examples():
    exported = {"entries": {"c.p.": [
        {"doc": "doc-cp", "name": "9901", "number": "9901", "proc_version": 4, "proc_facts": json.dumps(OLD)},
        {"doc": "doc-cp", "name": "9902", "number": "9902", "proc_version": 3, "proc_facts": json.dumps(NEW)},
        {"doc": "doc-cp", "name": "9903", "number": "9903", "proc_version": 4, "proc_facts": json.dumps(NEW)},
        {"doc": "doc-cp", "name": "9905", "number": "9905", "proc_version": 4, "proc_facts": json.dumps(NEW)}]}}
    computed = {"c.p.": [{"doc": "doc-cp", "num": n, "facts": json.dumps(NEW), "version": 4}
                         for n in ("9901", "9902", "9903", "9904")]}
    rep = FPS.diff(exported, computed, examples=1)["c.p."]
    assert (rep["compared"], rep["changed"], rep["unchanged"], rep["new"], rep["not_recomputed"]) == (3, 2, 1, 1, 1)
    assert {f: v["count"] for f, v in rep["fields"].items()} == {"pena": 1, "proc_version": 1, "termine": 1}
    assert rep["fields"]["pena"]["examples"] == [{"article": "9901 c.p.", "doc": "doc-cp",
                                                  "old": '"la sola pena pecuniaria"',
                                                  "new": '"la reclusione da sei mesi a tre anni"'}]
    assert rep["fields"]["proc_version"]["examples"][0]["old"] == "3"
    lines = FPS.diff_lines({"c.p.": rep})
    assert lines[0].startswith("## c.p.: 3 entries compared, 2 change, 1 unchanged") and "| pena | 1 |" in lines


def test_export_and_diff_never_go_with_write():
    for flag in ("--export", "--diff"):
        with pytest.raises(SystemExit):
            FPS.main([flag, "x.json", "--write"])


# --- the store's pena: a unit in the singular, a maximum's «e N mesi» -------------------------------------------------

@pytest.mark.parametrize("text,whole,top", [
    ("è punito con la reclusione da un anno a sei anni e sei mesi chiunque sottrae la barca altrui",
     "reclusione da un anno a sei anni e sei mesi", 6.5),
    ("è punito con la reclusione fino a un anno o con la multa fino a euro 516", "reclusione fino a un anno", 1),
    ("è punito con la reclusione da tre mesi a un anno", "reclusione da tre mesi a un anno", 1),
    ("è punito con la reclusione da due anni e sei mesi a cinque anni", "reclusione da due anni e sei mesi a cinque "
     "anni", 5),
    ("è punito con la reclusione da sei mesi ad otto anni e con la multa da euro 100 a euro 900",   # fix A, unchanged
     "reclusione da sei mesi ad otto anni", 8),
    ("è punito con la multa da euro 100 a euro 900", "multa da euro 100 a euro 900", None),
])
def test_the_pena_is_read_in_the_singular_and_with_its_months(text, whole, top):
    assert P.pena(text)[:2] == (whole, top)


def test_a_singular_pena_gives_the_court_and_no_fine_in_its_place():
    # an invented number inside Libro II (rule_quote.OFFENCE_BOOK: 241-649) and an invented text
    text = "Chiunque sottrae la barca altrui è punito con la reclusione da un anno a sei anni e sei mesi."
    row = {"_article": ("649-octies", "c.p."), "s": {"name": "649-octies", "plain_text": text}}
    facts = P.from_row(row)
    assert facts["pena"].startswith("reclusione da un anno a sei anni e sei mesi")
    assert facts["competenza"] == "tribunale in composizione monocratica (art. 33-ter c.p.p.)"


# --- (8) --restore: the export put back -------------------------------------------------------------------------------

class _Graph:
    """The Section nodes of one document, {name: (proc_facts, proc_version)}; the store script's queries on them."""

    def __init__(self, nodes):
        self.nodes, self.queries = dict(nodes), []

    def run(self, query, **kw):
        self.queries.append(query)
        graph = self

        class _R:
            def data(self):
                return [{"doc": "doc-cp", "name": n, "id": n, "element_id": n, "facts": f, "version": v}
                        for n, (f, v) in sorted(graph.nodes.items()) if f is not None]

            def single(self):
                hit = [it for it in kw["items"] if it["name"] in graph.nodes]
                for it in hit:
                    graph.nodes[it["name"]] = (it["facts"], it["version"]) if "SET" in query else (None, None)
                return {"n": len(hit)}
        return _R()


def _saved(nodes):
    return {"entries": {"c.p.": [{"doc": "doc-cp", "name": n, "number": n.split(".")[0], "proc_version": v,
                                  "proc_facts": f} for n, (f, v) in sorted(nodes.items())]}}


def test_restore_dry_run_says_what_would_change_and_writes_nothing():
    before = {"9901": (json.dumps(OLD), 4), "9901.0.0": (json.dumps(OLD), 4), "9902": (json.dumps(NEW), 4)}
    graph = _Graph({"9901": (json.dumps(NEW), 4), "9901.0.0": (json.dumps(OLD), 4), "9902": (json.dumps(NEW), 4),
                    "9903": (json.dumps(NEW), 4)})          # 9901 rewritten, 9903 written after the export
    rep = FPS.restore(graph, _saved(before), ["c.p."], _Store(), write=False)["c.p."]
    assert [e["name"] for e in rep["set"]] == ["9901"] and [e["name"] for e in rep["remove"]] == ["9903"]
    assert rep["unchanged"] == 2 and rep["written"] == 0
    assert all("SET" not in q.upper() and "REMOVE" not in q.upper() for q in graph.queries)
    lines = FPS.restore_lines({"c.p.": rep}, write=False)
    assert lines[0] == "## c.p.: 1 entries to restore, 1 to remove (written after the export), 2 unchanged"
    assert "la reclusione da sei mesi a tre anni" in lines[1] and "la sola pena pecuniaria" in lines[1]


def test_restore_write_puts_the_export_back():
    before = {"9901": (json.dumps(OLD), 4), "9902": (json.dumps(NEW), 3)}
    graph = _Graph({"9901": (json.dumps(NEW), 4), "9902": (json.dumps(NEW), 4), "9903": (json.dumps(NEW), 4)})
    rep = FPS.restore(graph, _saved(before), ["c.p."], _Store(), write=True)["c.p."]
    assert (rep["written"], rep["removed"], rep["left_set"], rep["left_remove"]) == (2, 1, 0, 0)
    assert graph.nodes == {"9901": (json.dumps(OLD), 4), "9902": (json.dumps(NEW), 3), "9903": (None, None)}


def test_restore_never_goes_with_export_or_diff():
    for flag in ("--export", "--diff"):
        with pytest.raises(SystemExit):
            FPS.main(["--restore", "x.json", flag, "y.json"])
