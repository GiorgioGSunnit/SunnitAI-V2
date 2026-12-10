"""79.19.40.9: the label PrimarySection -- corpus_health.py counts it per primary law and exits 1 when a section lacks
it; scripts/label_primary_sections.py puts it on (dry run by default, --write with an undo file, --undo).
Synthetic fixtures only; no model, no graph."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


health = _load("corpus_health")
lab = _load("label_primary_sections")
RULINGS = {"total": 0, "no_link": 0, "before_fix": 0, "never": 0, "fixed_at": "T"}


def _sec(name, primary=True):
    return {"name": name, "labelled": True, "embedded": True, "primary": primary}


# --- corpus_health.py -------------------------------------------------------------------------------------------------

def test_a_law_without_primarysection_is_counted_and_fails_the_exit_code():
    ok = health.law_row({"name": "Codice Penale 2026", "id": "a"}, [_sec("1"), _sec("2")])
    none = health.law_row({"name": "L. 47/1948 - Disposizioni sulla stampa", "id": "b"},
                          [_sec("1", False), _sec("2", False)])
    part = health.law_row({"name": "D.Lgs. 152/2006 - Norme in materia ambientale", "id": "c"},
                          [_sec("1"), _sec("2", False)])
    assert (ok["primary"], ok["not_primary"]) == (2, 0) and health.exit_code([ok]) == 0
    assert (none["primary"], none["not_primary"]) == (0, 2) and health.exit_code([ok, none]) == 1
    assert (part["primary"], part["not_primary"]) == (1, 1) and health.exit_code([ok, part]) == 1


def test_an_orphan_section_counts_as_lacking_the_label():
    row = health.law_row({"name": "Legge", "id": "x"}, [_sec("1")], orphans=1)
    assert (row["sections"], row["primary"], row["not_primary"]) == (2, 1, 1)


def test_the_report_shows_the_column_the_count_of_laws_with_none_and_the_indexes():
    ok = health.law_row({"name": "Codice Penale 2026", "id": "a"}, [_sec("1")])
    none = health.law_row({"name": "L. 47/1948 - Disposizioni sulla stampa", "id": "b"}, [_sec("1", False)])
    indexes = [{"name": "primary_section_embeddings_v2", "present": True, "state": "ONLINE",
                "labels": ["PrimarySection"], "properties": ["embedding_v2"]},
               {"name": "primary_section_embeddings", "present": False}]
    text = health.report_text([ok, none], RULINGS, [], 0, "issues", indexes)
    assert "| L. 47/1948 - Disposizioni sulla stampa | 1 | 1 | 1 | 0 |" in text and "Codice Penale 2026" not in text
    assert "with PrimarySection on no section: 1" in text
    assert "Index primary_section_embeddings_v2: ONLINE, label ['PrimarySection']" in text
    assert "Index primary_section_embeddings: NOT PRESENT" in text


class _Result:
    def __init__(self, rows):
        self.rows = rows

    def data(self):
        return self.rows

    def single(self):
        return self.rows[0]


class _ReadSession:
    def __init__(self, rows):
        self.rows, self.asked = rows, []

    def run(self, query, **kw):
        self.asked.append((query, kw))
        return _Result(self.rows)


def test_read_indexes_reports_present_and_absent():
    s = _ReadSession([{"name": "primary_section_embeddings_v2", "type": "VECTOR", "state": "ONLINE",
                       "labelsOrTypes": ["PrimarySection"], "properties": ["embedding_v2"]}])
    got = health.read_indexes(s)
    assert [(x["name"], x["present"], x["state"]) for x in got] == [
        ("primary_section_embeddings_v2", True, "ONLINE"), ("primary_section_embeddings", False, None)]
    assert s.asked[0][0].startswith("SHOW INDEXES") and s.asked[0][1]["names"] == list(health.PRIMARY_INDEXES)


def test_the_health_script_still_only_reads():
    queries = " ".join(v for k, v in vars(health).items() if k.endswith("_QUERY") and isinstance(v, str))
    assert not re.search(r"\b(CREATE|MERGE|SET|DELETE|REMOVE|DETACH)\b", queries)
    assert "'PrimarySection' IN labels(s) AS primary" in health.SECTIONS_QUERY


# --- label_primary_sections.py ----------------------------------------------------------------------------------------

def test_the_label_script_writes_only_the_label():
    queries = {k: v for k, v in vars(lab).items() if k.endswith("_QUERY")}
    for name, q in queries.items():
        assert not re.search(r"\b(CREATE|MERGE|DELETE|DETACH)\b", q), name
        sets = re.findall(r"\b(?:SET|REMOVE)\s+\S+", q)
        assert sets in ([], ["SET s:PrimarySection"], ["REMOVE s:PrimarySection"]), (name, sets)
    assert "NOT s:PrimarySection" in lab.LABEL_QUERY and "document_type = 'primary'" in lab.TARGETS_QUERY


def test_the_dry_run_table():
    laws = [{"name": "Codice Penale 2026", "sections": 3000, "missing": 0},
            {"name": "L. 47/1948 - Disposizioni sulla stampa", "sections": 54, "missing": 54},
            {"name": "D.Lgs. 152/2006 - Norme in materia ambientale", "sections": 10, "missing": 4}]
    text = lab.report(laws)
    assert "with sections lacking PrimarySection: 2 (1 with it on no section); sections to label: 58." in text
    assert "| L. 47/1948 - Disposizioni sulla stampa | 54 | 54 |" in text and "Codice Penale 2026" not in text
    assert "Codice Penale 2026" in lab.report(laws, show_all=True)


def test_the_undo_file_is_new_written_whole_and_read_back(tmp_path):
    targets = [{"eid": "4:x:1", "id": "s1", "law": "L"}, {"eid": "4:x:2", "id": "s2", "law": "L"}]
    path = tmp_path / "undo.jsonl"
    lab.write_undo_file(path, targets)
    assert lab.read_undo_file(path) == targets
    with pytest.raises(SystemExit):
        lab.write_undo_file(path, targets)


class _Tx:
    def __init__(self, owner):
        self.owner = owner

    def run(self, query, **kw):
        self.owner.written.append((query, list(kw["eids"])))
        return _Result([{"n": len(kw["eids"])}])


class _WriteSession(_ReadSession):
    def __init__(self):
        super().__init__([{"n": 0}])
        self.written = []

    def execute_write(self, fn):
        return fn(_Tx(self))


def test_label_and_undo_in_batches():
    targets = [{"eid": f"e{i}"} for i in range(5)]
    s = _WriteSession()
    assert lab.label(s, targets, size=2) == 5
    assert [len(e) for _, e in s.written] == [2, 2, 1] and all("SET s:PrimarySection" in q for q, _ in s.written)
    s2 = _WriteSession()
    assert lab.undo(s2, targets, write=True, size=3) == 5 and all("REMOVE" in q for q, _ in s2.written)
    s3 = _WriteSession()
    lab.undo(s3, targets, write=False, size=3)
    assert s3.written == [] and all("REMOVE" not in q for q, _ in s3.asked)     # the dry run only counts


def test_write_without_an_undo_file_is_refused():
    with pytest.raises(SystemExit):
        lab.main(["--write"])
