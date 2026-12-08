"""79.19.39.3 addendum (Flav, 8 Dec 2026), on the 8 Dec review of 79.19.39.1 (rows 196-199):
(1) row 196 as principles on the per-candidate elements calls -- a reply read value by value, a defective candidate
    dropped alone, an identical repeat a copy, a retry asking only what was not read; missing / dropped logged per call;
(2) row 197 -- step_cut logged only; the «Non verificabile» lines a client reads say no «troncata» / «non è riuscita»;
(3) the line step's max_tokens 450 (tests/test_v79_19_36*.py pin it);
(4) the first read's alternative offences graded 2 or more are candidates on a penal view;
(5) row 198 -- scripts/fill_procedural_store.py --export / --diff, read only.
Row 199 is tests/test_v79_19_39_1_review_8dec.py (the reviewer's, unchanged).

Every text below is this file's own: the articles (9901 / 9902 c.p. and the c.c. ones of tests/test_v79_19_36.py /
test_v79_19_39_3.py), the elements and the sentences invented. No model, no graph.
"""

import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pytest  # noqa: E402

from src.rag import analysis_step as A  # noqa: E402
from src.rag import line_elements as LE  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_scope as S  # noqa: E402
import test_v79_19_36 as T36  # noqa: E402
import test_v79_19_39_1 as T391  # noqa: E402
import test_v79_19_39_3 as T393  # noqa: E402

sys.path.insert(0, str(HERE.parent / "scripts"))
import fill_procedural_store as FPS  # noqa: E402

READ = T393.READ
KNOWN = ["S1", "S2", "S3"]
PENAL = {"rito": {"valore": "penale"}}


def _one():
    """C1 alone, as each per-candidate call holds it."""
    inp = T393._inp()
    return inp, LE.candidate_lines(inp, [{"id": "C1", "article": "901 c.c."}])


# --- (1) row 196 on the per-candidate calls -------------------------------------------------------------------------

@pytest.mark.parametrize("reply", [
    json.dumps(READ[0]),                                                     # an object alone
    json.dumps(READ[0]) + ", " + json.dumps({**READ[1], "id": "C2"}),        # objects one after another («Extra data»)
    json.dumps([READ[0]]) + "\n" + json.dumps([]),                           # arrays one after another
    json.dumps([READ[0]]) + "\nHo letto gli elementi sui fatti indicati.",   # text after the last value, not read
    "```json\n" + json.dumps(READ[0]) + "\n```",
])
def test_a_reply_is_read_value_by_value(reply):
    _, lines = _one()
    got = LE.parse_reply(reply, lines, KNOWN)
    assert list(got["read"]) == ["C1"] and got["missing"] == [] and got["dropped"] == {}
    assert got["read"]["C1"]["E3"] == {"stato": "contestato", "fatti": ["S2", "S3"]}


def test_a_defective_candidate_is_dropped_alone_and_named_with_why():
    inp = T393._inp()
    lines = LE.candidate_lines(inp, [{"id": "C1", "article": "901 c.c."}, {"id": "C2", "article": "902 c.c."}])
    bad = {**READ[0], "elementi": [{"nome": "E1", "stato": "provato", "fatti": ["S7"]}]}
    got = LE.parse_reply(json.dumps(bad) + "\n" + json.dumps(READ[1]), lines, KNOWN)
    assert list(got["read"]) == ["C2"] and got["missing"] == ["C1"]
    assert got["dropped"] == {"C1": "C1 E1: «provato» senza un fatto del caso"} and got["bad_fact_ids"] == []
    with pytest.raises(LE.NothingRead) as exc:      # alone: malformed, the defect the message, kept for the log
        LE.parse_reply(json.dumps([bad, 7]), lines, KNOWN)
    assert str(exc.value).startswith("C1 E1:") and set(exc.value.dropped) == {"C1", "#2"}


def test_an_identical_repeat_is_still_a_copy_and_a_different_one_drops_the_candidate():
    _, lines = _one()
    got = LE.parse_reply(json.dumps(READ[0]) + " " + json.dumps(READ[0], indent=2), lines, KNOWN)
    assert list(got["read"]) == ["C1"] and got["copies"] == ["C1"]
    other = {**READ[0], "elementi": READ[0]["elementi"][:1]}
    with pytest.raises(ValueError, match="ripetuto con un'altra lettura"):
        LE.parse_reply(json.dumps([READ[0], other]), lines, KNOWN)


def test_each_call_logs_what_it_did_not_read_and_what_it_dropped(monkeypatch):
    events = []
    monkeypatch.setattr(A, "_log", lambda event, data: events.append((event, data)))
    bad = {**READ[0], "elementi": [{"nome": "E1", "stato": "forse", "fatti": []}]}
    call, _ = T393_per_candidate(C1=[json.dumps([bad, {"id": "C8", "elementi": []}])], C2=[json.dumps([READ[1]])])
    inp = T393._inp()
    got = LE.run(inp, [{"id": "C1", "article": "901 c.c."}, {"id": "C2", "article": "902 c.c."}], call=call)
    calls = {(c["id"], c["attempt"]): c for c in got["calls"]}
    assert calls[("C1", 1)]["status"] == "malformed" and calls[("C1", 1)]["missing"] == ["C1"]
    assert calls[("C1", 1)]["dropped"] == {"C1": "C1 E1: stato 'forse'"} and calls[("C1", 1)]["dropped_ids"] == ["C8"]
    assert calls[("C2", 1)]["missing"] == [] and calls[("C2", 1)]["dropped"] == {}
    logged = next(d for e, d in events if e == "line_elements")["calls"]
    assert all("missing" in c and "dropped" in c for c in logged) and got["missing"] == ["901 c.c."]


def test_the_retry_asks_only_the_candidate_not_read():
    call, seen = T393_per_candidate(C1=[json.dumps([READ[0]])], C2=["non so", json.dumps([READ[1]])])
    inp = T393._inp()
    got = LE.run(inp, [{"id": "C1", "article": "901 c.c."}, {"id": "C2", "article": "902 c.c."}], call=call)
    assert got["status"] == "ok" and got["missing"] == []
    assert sorted(x[0] for x in seen) == ["C1", "C2", "C2"]
    retry = [m for cid, m, _ in seen if cid == "C2"][1][1].content
    assert "[C2] art. 902 c.c." in retry and "[C1]" not in retry


def T393_per_candidate(**replies):
    """Each candidate's replies in turn, by the id its message shows (tests/test_v79_19_39.py's _per_candidate)."""
    import test_v79_19_39 as T39
    return T39._per_candidate(**replies)


# --- (2) row 197 -----------------------------------------------------------------------------------------------------

CLIENT_LINE = "l'analisi non ha potuto essere completata con le fonti disponibili"


def test_the_lines_a_client_reads_say_no_troncata_and_no_non_riuscita():
    reasons = S.data()["reasons"]
    for code in ("step_failed", "writer_failed", "writer_cut"):
        assert reasons[code]["text"] == CLIENT_LINE and reasons[code]["where"] == S.OPINION
    for code, spec in reasons.items():
        if spec.get("where") == S.OPINION:
            words = (spec.get("text", "") + " " + spec.get("text_many", "")).lower()
            assert "troncat" not in words and "non è riuscit" not in words, code
    assert reasons["step_cut"]["where"] == S.LOG and "only_when_lead_lost" not in reasons["step_cut"]


def test_a_line_two_reasons_share_is_printed_once():
    found = [S._reason("step_failed", _status="failed"), S._reason("writer_cut")]
    text = S.block({"ok": ["1453 c.c."], "bad": []}, found, {"1453 c.c.": "linea"},
                   {"1453 c.c.": "Risolubilità del contratto"})
    assert text.count("L'analisi non ha potuto essere completata con le fonti disponibili.") == 1
    assert text.endswith("**Non verificabile**\n\n- " + CLIENT_LINE[:1].upper() + CLIENT_LINE[1:] + ".")
    out = T391._out(cut=True)           # the writer cut: the limited opinion's block says it in the client's words
    S.apply(T391._state(), T391._verified(), out, T391.CASE)
    assert "troncat" not in out["text"] and CLIENT_LINE[1:] in out["text"]


def test_a_cut_step_reply_alone_leaves_the_opinion_full():
    out = T391._out()
    log = S.apply(T391._state(analysis_step={"line_step": {"truncated": True, "charge_forced": True}}),
                  T391._verified(), out, T391.CASE)
    assert log["scope"] == S.FULL and [r["where"] for r in log["reasons"] if r["code"] == "step_cut"] == [S.LOG]


# --- (4) the read's alternative offences ------------------------------------------------------------------------------

def _penal(alternatives, grade=2, frame=PENAL):
    """A penal frame: 9901 c.p. settled, the read's alternatives among the norms, five grade-3 c.c. records."""
    inp = T36._inp(frame=frame, settled_charge="9901 c.p.", institution_claim={}, contract_type={})
    for label, g in (("9901 c.p.", 3), ("9902 c.p.", grade), ("9903 c.p.", 3)):
        inp["norms"].append(T36._norm(label))
        inp["graded"].append({"article": label, "grade": g})
    inp["read_alternatives"] = list(alternatives)
    return inp


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(A, "_log", lambda event, data: got.append((event, data)))
    return got


def test_a_read_alternative_graded_two_is_a_candidate_after_the_charge(events):
    cands, others = L.line_candidates(_penal(["9902 c.p."]))
    assert [(c["id"], c["article"]) for c in cands[:2]] == [("C1", "9901 c.p."), ("C2", "9902 c.p.")]
    assert cands[1]["road"] == "qualificazione alternativa della lettura" and len(cands) == 6
    log = next(d for e, d in events if e == "line_candidate_order")
    assert log["read_alternatives"] == ["9902 c.p."] and "read_alternatives" in log["order"]
    assert not any(c["article"] == "9902 c.p." for c in others)
    cands, others = L.line_candidates(_penal([]))           # not the read's alternative: a grade-2 record, listed
    assert "9902 c.p." not in [c["article"] for c in cands] and "9902 c.p." in [o["article"] for o in others]


def test_graded_one_a_civil_article_or_a_civil_view_takes_no_place_by_this_road(events):
    road = "qualificazione alternativa della lettura"
    cands, _ = L.line_candidates(_penal(["9902 c.p."], grade=1))
    assert "9902 c.p." not in [c["article"] for c in cands]
    cands, _ = L.line_candidates(_penal(["906 c.c.", "9903 c.p."]))      # a c.c. alternative: never by this road
    assert [c["article"] for c in cands if c["road"] == road] == ["9903 c.p."]
    civil = _penal(["9902 c.p."], frame={"rito": {"valore": "civile"}})
    cands, _ = L.line_candidates(civil)
    assert not any(c["road"] == road for c in cands)


def test_several_alternatives_by_grade_then_place(events):
    inp = _penal(["9902 c.p.", "9903 c.p."])
    inp["places"].update({"9902 c.p.": {"rerank": 1}, "9903 c.p.": {"rerank": 9}})
    cands, _ = L.line_candidates(inp)
    assert [c["article"] for c in cands[1:3]] == ["9903 c.p.", "9902 c.p."]       # grade 3 before grade 2


def test_the_input_carries_the_live_records_the_read_marks_alternative():
    state = {"records": {"9901 c.p.": {"grade": 3, "rubrica": "Rubrica 9901", "charged": 1},
                         "9902 c.p.": {"grade": 2, "rubrica": "Rubrica 9902", "alternative": True},
                         "9903 c.p.": {"grade": 2, "rubrica": "Rubrica 9903", "alternative": True, "dropped": True}},
             "charge": {"article": "9901 c.p.", "rule": "read_hypothesis"}}
    inp = A.inputs(state)
    assert inp["read_alternatives"] == ["9902 c.p."] and inp["settled_charge"] == "9901 c.p."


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


# --- (6) after r3997: an elements reply cut at max_tokens is read up to its last complete item ----------------------

def test_a_cut_reply_of_repeated_objects_is_read_its_copies_counted():
    """r3997, the car's 646 c.p. call: one object sent again and again until max_tokens, the array never closed."""
    _, lines = _one()
    one = json.dumps(READ[0], separators=(",", ":"))
    reply = "[" + ",".join([one] * 3) + "," + one[:40]
    got = LE.parse_reply(reply, lines, KNOWN)
    assert list(got["read"]) == ["C1"] and got["copies"] == ["C1", "C1"] and got["cut"] is True
    got = LE.parse_reply("```json\n" + reply, lines, KNOWN)            # a fence opened and never closed
    assert list(got["read"]) == ["C1"] and got["cut"] is True
    assert LE.parse_reply(json.dumps([READ[0]]), lines, KNOWN)["cut"] is False


@pytest.mark.parametrize("reply", [
    '[{"id":"C1","elementi":[{"nome":"E1","stato":"prov',          # no item whole
    json.dumps([READ[0]])[:-2] + "]]}]",                            # closed but no JSON (r3997, 2056 c.c.): as before
])
def test_a_cut_reply_with_nothing_whole_or_a_closed_broken_one_stays_malformed(reply):
    _, lines = _one()
    with pytest.raises(ValueError, match="non è un JSON"):
        LE.parse_reply(reply, lines, KNOWN)


def test_the_call_s_entry_says_it_was_cut():
    one = json.dumps(READ[0], separators=(",", ":"))
    call, seen = T393_per_candidate(C1=["[" + one + "," + one[:30]])
    got = LE.run(T393._inp(), [{"id": "C1", "article": "901 c.c."}], call=call)
    assert got["status"] == "ok" and len(seen) == 1 and got["calls"][0]["cut"] is True


# --- (7) the store's pena: a unit in the singular, a maximum's «e N mesi» ---------------------------------------------

from src.rag import procedural_facts as P  # noqa: E402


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


# --- (9) the repealed list: 559 c.p. (struck down) read as 519 / 523 / 546 c.p. ---------------------------------------

from src.rag import article_text as T  # noqa: E402


def test_the_list_holds_559_and_the_store_reads_it_as_repealed():
    data = json.loads((HERE.parent / "data" / "repealed_articles.json").read_text(encoding="utf-8"))
    assert all(len(k.rsplit(" ", 1)) == 2 and v for k, v in data["articles"].items())
    assert "559 c.p." in data["articles"] and T.listed_repealed(("559", "c.p."))
    assert not T.listed_repealed(("559", "c.c."))
    text = "Il custode infedele è punito con la reclusione fino a un anno. Il delitto è punibile a querela."  # invented
    row = {"_article": ("559", "c.p."), "s": {"name": "559", "plain_text": text}}
    repealed = {"_article": ("519", "c.p."), "s": {"name": "519", "plain_text": "(abrogato)"}}
    assert T.row_abrogated(row) and P.from_row(row) == P.from_row(repealed)
    assert "pena" not in P.from_row(row) and "competenza" not in P.from_row(row)
    live = {"_article": ("649-octies", "c.p."), "s": {"name": "649-octies", "plain_text": text}}
    assert not T.row_abrogated(live) and P.from_row(live)["pena"].startswith("reclusione fino a un anno")


def test_a_listed_article_is_repealed_for_every_reader(monkeypatch, tmp_path):
    path = tmp_path / "repealed.json"
    path.write_text(json.dumps({"articles": {"649-novies c.p.": "invented"}}), encoding="utf-8")
    monkeypatch.setattr(T, "REPEALED_FILE", str(path))
    T._listed.cache_clear()
    try:
        assert T.row_abrogated({"_article": ("649-novies", "c.p."), "s": {"plain_text": "Chiunque … è punito."}})
        assert not T.listed_repealed(("559", "c.p."))
    finally:
        T._listed.cache_clear()
