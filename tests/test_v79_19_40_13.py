"""79.19.40.13 (10 Dec brief):

  1  A law not yet in force is no line and no source before its date; the law it replaces names it in its warning.
     From its date it is used and the replaced law gets the «sostituita» warning; for facts before the date, the law
     in force at the time of the facts is used and the sources block says so.
  2  Citation entries for the eight tax testi unici, exactly as the names are written.
  3  The EU treaties' combined document split into the TUE, the TFUE and the Charter (scripts/eu_treaties_split.py).

Synthetic laws (invented names and citations: «Legge Vecchia 2026», «D.Lgs. 9/2027»), synthetic rows and cases; the
graph and the model stubbed. The data assertions read the stored data files only.
"""
import datetime as dt
import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402

from src.rag import corpus_laws  # noqa: E402
from src.rag import followup as F  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import law_currency as L  # noqa: E402

OLD, NEW, OTHER = "Legge Vecchia 2026", "D.Lgs. 9/2027 - Testo unico inventato", "Legge Altra 2026"
DAY = "2027-07-01"
CURRENCY = {
    OLD: {"text_as_of": "2026-06-01", "status": "sostituita", "status_from": DAY,
          "replaced_by": "D.Lgs. 5 marzo 2027, n. 9", "replaced_by_document": ""},
    OTHER: {"text_as_of": "2026-02-01", "status": "vigente"},
}
LAWS = {"d.lgs. 9/2027": {"number": "9", "year": "2027", "aliases": [], "archive_names": [NEW]}}
BEFORE, AFTER = dt.date(2027, 3, 1), dt.date(2027, 9, 1)


@pytest.fixture
def records(monkeypatch):
    monkeypatch.setitem(L._DATA, "expected", {"currency": dict(CURRENCY)})
    monkeypatch.setattr(L, "_label", lambda name: name)
    exp = dict(corpus_laws.expected())
    exp["laws"] = {**(exp.get("laws") or {}), **LAWS}
    monkeypatch.setitem(corpus_laws._EXPECTED, "d", exp)
    corpus_laws._CITED.clear()
    yield
    corpus_laws._CITED.clear()


def row(number, doc):
    return {"_article": (number, doc), "d": {"name": doc}, "s": {"plain_text": "Testo."}}


# --- item 1: a law not yet in force ------------------------------------------------------------------------------------

def test_the_replacing_law_is_found_by_its_citation_and_is_not_yet_in_force(records):
    loaded = [OLD, NEW, OTHER]
    assert L.successor(OLD, loaded) == NEW
    assert L.replaced_laws(NEW, loaded) == [OLD]
    assert L.in_force_from(NEW, loaded) == (True, DAY)
    assert L.in_force_from(OLD, loaded) == (False, "") and L.in_force_from(OTHER, loaded) == (False, "")
    assert L.usable(NEW, BEFORE, None, loaded) == (False, "not_yet")
    assert L.usable(NEW, AFTER, None, loaded) == (True, "")
    assert L.usable(OLD, BEFORE, None, loaded) == (True, "")


def test_its_own_record_says_not_yet_in_force_with_or_without_a_date(monkeypatch, records):
    cur = {**CURRENCY, NEW: {"status": L.NOT_YET, "status_from": "2028-01-01"}, "Senza Data": {"status": L.NOT_YET}}
    monkeypatch.setitem(L._DATA, "expected", {"currency": cur})
    assert L.usable(NEW, AFTER, None, [NEW]) == (False, "not_yet")          # its own date, not the replaced law's
    assert L.usable(NEW, dt.date(2028, 1, 1), None, [NEW]) == (True, "")
    assert L.usable("Senza Data", AFTER) == (False, "no_date")


def test_facts_before_the_date_keep_the_law_in_force_at_the_time(records):
    loaded = [OLD, NEW]
    facts = L.facts_of("Avviso di accertamento per l'anno d'imposta 2025, notificato il 3 ottobre 2026.")
    assert facts[0] == dt.date(2025, 1, 1)
    assert L.usable(NEW, AFTER, facts, loaded) == (False, "facts_before")
    later = L.facts_of("Il 3 agosto 2027 l'ufficio ha notificato l'atto.")
    assert L.usable(NEW, AFTER, later, loaded) == (True, "")
    assert L.facts_of("Nessuna data.") is None


def test_rows_of_a_law_not_yet_in_force_are_dropped_and_logged(records):
    rows = [row("4", NEW), row("10", OLD), row("2", OTHER), {"_article": ("1", "c.c."), "d": {}}]
    log = {}
    kept = L.gate_rows(rows, "Fatti del 2026.", BEFORE, [OLD, NEW, OTHER], log)
    assert [r["_article"][0] for r in kept] == ["10", "2", "1"]
    assert log["dropped"] == [{"article": f"4 {NEW}", "law": NEW, "why": "not_yet"}] and log["laws"] == {NEW: "not_yet"}
    assert len(L.gate_rows(rows, "Il 3 agosto 2027 l'atto.", AFTER, [OLD, NEW, OTHER])) == 4
    after_old_facts = {}
    assert len(L.gate_rows(rows, "Nel 2026 la cessione.", AFTER, [OLD, NEW, OTHER], after_old_facts)) == 3
    assert after_old_facts["laws"] == {NEW: "facts_before"}


def test_before_the_date_the_replaced_law_warns_and_names_the_new_one(records):
    t = L.texts()
    first, warning = L.law_lines(OLD, [OLD, NEW], BEFORE)
    assert warning == (t["warning_future"].format(law=OLD, status="sostituita", date="01/07/2027")
                       + t["warning_by"].format(law="D.Lgs. 5 marzo 2027, n. 9")
                       + t["warning_not_yet"].format(document="D.Lgs. 9/2027 - Testo unico inventato") + t["end"])
    assert "è in vigore" in warning and "non è ancora in vigore" in warning
    _, unloaded = L.law_lines(OLD, [OLD], BEFORE)          # the new law not loaded: named by its citation only
    assert "D.Lgs. 5 marzo 2027, n. 9" in unloaded and "«D.Lgs. 9/2027" not in unloaded


def test_from_the_date_the_replaced_law_gets_the_warning_and_the_new_one_is_used(records):
    t = L.texts()
    _, warning = L.law_lines(OLD, [OLD, NEW], AFTER)
    assert warning.startswith(t["warning"].format(law=OLD, status="sostituita"))
    assert t["warning_loaded"].format(document="D.Lgs. 9/2027 - Testo unico inventato") in warning
    block = L.sources_block([NEW, OLD], [OLD, NEW], {}, AFTER, "Il 3 agosto 2027 l'atto.")
    assert f"- {NEW}:" in block


def test_the_block_leaves_out_the_law_not_in_force_and_says_which_law_the_facts_take(records):
    log = {}
    block = L.sources_block([NEW, OLD], [OLD, NEW], log, BEFORE, "Fatti del 2026.")
    assert NEW + ":" not in block and log["not_in_force"] == {NEW: "not_yet"} and log["laws"] == [OLD]
    log = {}
    block = L.sources_block([OLD, NEW], [OLD, NEW], log, AFTER, "Nel 2026 la cessione dei beni.")
    lines = block.split("\n")
    assert log["not_in_force"] == {NEW: "facts_before"}
    assert lines[-1] == "- " + L.texts()["facts_before"].format(facts="2026", date="01/07/2027", law=OLD)
    assert "in vigore al tempo dei fatti" in lines[-1]
    assert L.sources_block([NEW], [OLD, NEW], {}, BEFORE, "Fatti.") == ""


def test_the_stored_tax_iva_record_warns_before_its_date():
    """The stored record of the loaded TU IVA (sostituita from 1 Jan 2027 by D.Lgs. 10/2026): before the date its
    warning says it is in force and what replaces it; the new text, once loaded under its name, is not yet in force."""
    name = "Testo Unico IVA 2026"
    rec = L.record(name)
    assert rec["status"] == "sostituita" and rec["status_from"] == "2027-01-01"
    _, warning = L.law_lines(name, None, dt.date(2026, 12, 10))
    assert "è in vigore" in warning and "01/01/2027" in warning and "n. 10" in warning
    new = "D.Lgs. 10/2026 - Testo unico dell'imposta sul valore aggiunto"
    assert L.successor(name, [name, new]) == new
    assert L.usable(new, dt.date(2026, 12, 10), None, [name, new]) == (False, "not_yet")
    assert L.usable(new, dt.date(2027, 1, 2), None, [name, new]) == (True, "")


def test_the_retrieval_drops_the_rows_and_logs_them(monkeypatch, records):
    monkeypatch.setattr(corpus_laws, "names", lambda: [OLD, NEW, OTHER])
    monkeypatch.setenv("FACT_SIGNALS_TODAY", "2027-03-01")
    events = []
    monkeypatch.setattr(flow, "_log", lambda name, data, *a, **k: events.append((name, data)))
    out = {}
    kept = flow.in_force_rows([row("4", NEW), row("10", OLD)], "Fatti del 2026.", out)
    assert [r["_article"][0] for r in kept] == ["10"]
    assert out["not_in_force"]["laws"] == {NEW: "not_yet"} and events[0][0] == "not_in_force"
    assert flow.in_force_rows([row("10", OLD)], "x", {}) and not [e for e in events[1:]]


def test_a_named_article_of_a_law_not_in_force_is_said_in_the_follow_up(monkeypatch, records):
    monkeypatch.setattr(corpus_laws, "names", lambda: [OLD, NEW])
    monkeypatch.setenv("FACT_SIGNALS_TODAY", "2027-03-01")
    monkeypatch.setattr(flow, "_log", lambda *a, **k: None)
    monkeypatch.setattr(flow, "case_text", lambda state: "Fatti del 2026.")
    state = {"analysis": {}, "rows": []}
    label = flow._label(flow._key(("4", NEW)))
    got = flow.followup_expand(state, "E l'art. 4?", [label], False, fetch=lambda wanted: [row("4", NEW)],
                               grade=lambda st, rows: rows, judge=lambda *a: {})
    assert got["not_in_force"] == [label] and not got["rows"] and label not in got["lacking"]
    assert "non ancora in vigore" in F.config()["answers"]["not_in_force"]


# --- item 2: the tax testi unici ---------------------------------------------------------------------------------------

TAX_TU = {
    "d.lgs. 10/2026": "D.Lgs. 10/2026 - Testo unico dell'imposta sul valore aggiunto",
    "d.lgs. 117/2026": "D.Lgs. 117/2026 - Testo unico delle imposte sui redditi",
    "d.lgs. 123/2025": "D.Lgs. 123/2025 - Testo unico dell'imposta di registro e di altri tributi indiretti",
    "d.lgs. 141/2026": "D.Lgs. 141/2026 - Testo unico in materia di adempimenti e accertamento",
    "d.lgs. 173/2024": "D.Lgs. 173/2024 - Testo unico delle sanzioni tributarie amministrative e penali",
    "d.lgs. 174/2024": "D.Lgs. 174/2024 - Testo unico dei tributi erariali minori",
    "d.lgs. 175/2024": "D.Lgs. 175/2024 - Testo unico della giustizia tributaria",
    "d.lgs. 33/2025": "D.Lgs. 33/2025 - Testo unico in materia di versamenti e di riscossione",
}


@pytest.mark.parametrize("key,name", sorted(TAX_TU.items()))
def test_each_tax_testo_unico_has_its_citation_entry_by_its_exact_name(key, name):
    assert corpus_laws.law_of_name(name) == key and corpus_laws.citation_of(name) == key
    number, year = key.split(" ")[1].split("/")
    spec = corpus_laws.expected()["laws"][key]
    assert (spec["number"], spec["year"]) == (number, year) and spec["archive_names"] == [name]
    assert corpus_laws.cited_label(f"5 {name}") == f"5 {key}"
    from src.rag import special_laws
    law = special_laws.law_of(name, name_only=True)
    assert law and law["archive_names"] == [name] and law["family"] == "tributario"


def test_the_tuir_s_expression_does_not_claim_the_new_testo_unico():
    from src.rag import special_laws
    assert special_laws.law_of(TAX_TU["d.lgs. 117/2026"], name_only=True)["id"] == "testo_unico_imposte_redditi_117_2026"
    old = next(e for e in json.loads((ROOT / "data" / "special_laws.json").read_text(encoding="utf-8"))["laws"]
               if e["id"] == "processo_tributario")
    assert "175/2024" not in old["aliases"]


def test_the_seven_with_a_pdf_are_stored_not_yet_in_force_from_their_own_clause():
    """Read by scripts/law_currency.py --own-application from each PDF: «… si applicano (a decorrere) dal 1° gennaio
    2027»; the D.Lgs. 174/2024 has no PDF and no record."""
    for key, name in TAX_TU.items():
        rec = L.record(name)
        if key == "d.lgs. 174/2024":
            assert rec == {}
            continue
        assert rec["status"] == L.NOT_YET and rec["status_from"] == "2027-01-01"
        src = rec["source"]["status"]
        assert src["from"] == "code" and "presente testo unico" in src["quote"]
        assert L.verify_effective_date(rec["status_from"], src["quote"])
        assert L.usable(name, dt.date(2026, 12, 10)) == (False, "not_yet")
        assert L.usable(name, dt.date(2027, 1, 1)) == (True, "")


def test_the_own_application_clause_is_read_by_code_and_only_with_one_date():
    import law_currency as D
    got = D.own_application("Art. 90. 1. Le disposizioni del presente testo unico si applicano a decorrere dal "
                            "((1° gennaio 2027)). 2. Altro.")
    assert got["status"] == L.NOT_YET and got["status_from"] == "2027-01-01"
    assert D.own_application("Il presente decreto legislativo entra in vigore il giorno successivo.") == {}
    two = ("Le disposizioni del presente testo unico si applicano dal 1° gennaio 2027. Le disposizioni del presente "
           "decreto si applicano dal 1° luglio 2027.")
    assert D.own_application(two) == {}


def test_add_merges_records_and_apply_keeps_a_code_read_status(tmp_path):
    import law_currency as D
    target = tmp_path / "corpus_expected.json"
    target.write_text(json.dumps({"currency": {"Legge A": {"status": "vigente"}}}), encoding="utf-8")
    own = tmp_path / "own.json"
    rec = D.own_application("Le disposizioni del presente testo unico si applicano dal 1° gennaio 2027.")
    own.write_text(json.dumps({"laws": {"TU Nuovo": rec}}), encoding="utf-8")
    assert D.add(str(own), target) == 0
    cur = json.loads(target.read_text(encoding="utf-8"))["currency"]
    assert cur["Legge A"] == {"status": "vigente"} and cur["TU Nuovo"]["status_from"] == "2027-01-01"
    derived = tmp_path / "derived.json"
    derived.write_text(json.dumps({"laws": {"TU Nuovo": {"loaded_on": "2027-02-01"}, "Legge A": {}}}), encoding="utf-8")
    assert D.apply(str(derived), target) == 0
    cur = json.loads(target.read_text(encoding="utf-8"))["currency"]
    assert cur["TU Nuovo"]["status"] == L.NOT_YET and cur["TU Nuovo"]["loaded_on"] == "2027-02-01"
    assert cur["TU Nuovo"]["source"]["status"]["from"] == "code" and cur["Legge A"]["status"] == ""


# --- item 3: the EU treaties' print split -------------------------------------------------------------------------------

def _print(last=(3, 4, 2), break_at=None):
    """A synthetic print: contents, a short TUE, TFUE, the apart part, the Charter -- the titles' words scrambled as
    pdftotext reads them; break_at drops one article heading (part, number)."""
    def arts(part, n):
        return "\n".join(f"Articolo {i}\nTesto {part} {i}." for i in range(1, n + 1) if (part, i) != break_at)
    head = "02016ME/TXT — IT — 15.03.2025 — 007.001 — 1\n▼B\n"
    return [head + "SOMMARIO TRATTATO SULL'UNIONE EUROPEA (VERSIONE CONSOLIDATA) TRATTATO SUL FUNZIONAMENTO",
            head + "TRATTATO SULL'UNIONE EUROPEA CONSOLIDATA) (VERSIONE PREAMBOLO SUA MAESTÀ IL RE\n" + arts("TUE", last[0]),
            head + "TRATTATO SUL FUNZIONAMENTO DELL'UNIONE EUROPEA (VERSIONE CONSOLIDATA) PREAMBOLO SUA MAESTÀ\n"
            + arts("TFUE", last[1]),
            head + "PROTOCOLLI\nPROTOCOLLO (N. 1)\nArticolo 1\nTesto.",
            head + "DICHIARAZIONI\nArticolo 9",
            head + "CARTA DEI DIRITTI FONDAMENTALI EUROPEA (2016/C 202/02) DELL'UNIONE\n" + arts("CDFUE", last[2])]


def test_each_act_is_cut_at_its_own_first_page_and_the_rest_kept_apart(monkeypatch):
    import eu_treaties_split as E
    monkeypatch.setattr(E, "LAST", {"TUE": 3, "TFUE": 4, "CDFUE": 2})
    report = E.check(_print())
    assert report["errors"] == []
    assert report["cuts"] == {"TUE": 2, "TFUE": 3, "apart": 4, "CDFUE": 6}
    assert report["ranges"] == {"TUE": [(2, 2)], "TFUE": [(3, 3)], "CDFUE": [(6, 6)], "apart": [(1, 1), (4, 5)]}
    assert all(not s["missing"] for s in report["articles"].values())


def test_a_broken_sequence_or_a_missing_part_splits_nothing(monkeypatch):
    import eu_treaties_split as E
    monkeypatch.setattr(E, "LAST", {"TUE": 3, "TFUE": 4, "CDFUE": 2})
    report = E.check(_print(break_at=("TFUE", 2)))
    assert report["errors"] and report["articles"]["TFUE"]["missing"] == [2]
    no_charter = _print()[:-1]
    assert E.check(no_charter)["errors"][0].startswith("a part's first page not found: CDFUE")


def test_the_contents_page_naming_both_treaties_opens_neither():
    import eu_treaties_split as E
    contents = E.flat(_print()[0])
    assert not E.opens(contents, "TUE") and not E.opens(contents, "TFUE")
    assert not E.opens(E.flat(_print()[2]), "TUE")          # the TFUE's title is no TUE's


def test_the_three_acts_are_cited_by_their_own_sigla():
    names = {"TUE": "Trattato sull'Unione europea (TUE)",
             "TFUE": "Trattato sul funzionamento dell'Unione europea (TFUE)",
             "CDFUE": "Carta dei diritti fondamentali dell'Unione europea"}
    import eu_treaties_split as E
    assert E.NAMES == names
    for key, name in names.items():
        assert corpus_laws.citation_of(name) == key and corpus_laws.cited_label(f"47 {name}") == f"47 {key}"
    text = corpus_laws.cite_titles("L'art. 267 del Trattato sul funzionamento dell'Unione europea (TFUE) e l'art. 47 "
                                   "della Carta dei diritti fondamentali dell'Unione europea.", [])
    assert text == "L'art. 267 del TFUE e l'art. 47 della CDFUE."
    from src.rag import special_laws
    for name in list(names.values()) + [E.COMBINED]:
        assert special_laws.law_of(name, name_only=True)["id"] == "trattati_ue"


def test_the_dry_run_lists_where_the_data_names_the_combined_document():
    import eu_treaties_split as E
    refs = E.data_references()
    assert refs["special_laws"] == ["trattati_ue"] and refs["currency"] is True
    assert refs["matter_map_documents"] >= 1
    assert all(acts == ["TFUE"] for label, acts in refs["matter_map_labels"].items() if int(label) > 55)
