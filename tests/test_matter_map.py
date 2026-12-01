"""1 Dec 2026: the matter map (scripts/matter_map.py) and the entries generated from it (scripts/matter_register.py).
A stub graph: synthetic documents, rubriche, rulings and CITES rows -- no real case."""

import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matter_map as MM  # noqa: E402
import matter_register as MR  # noqa: E402

DOCS = [{"id": "cc", "name": "Codice Civile 2026", "type": "primary"},
        {"id": "cp", "name": "Codice Penale 2026", "type": "primary"},
        {"id": "cpc", "name": "Codice di procedura civile 2026", "type": "primary"},
        {"id": "loc", "name": "Locazioni Abitative 2026", "type": "primary"}]
RUBRICHE = [
    {"doc": "cc", "name": "1571", "rubrica": "Nozione", "title": None},
    {"doc": "cc", "name": "1587", "rubrica": "Obbligazioni principali del conduttore", "title": None},
    {"doc": "cc", "name": "1453", "rubrica": "Risolubilità del contratto per inadempimento", "title": None},
    {"doc": "cp", "name": "640", "rubrica": "Truffa", "title": None},
    {"doc": "cpc", "name": "447-bis", "rubrica": "Norme applicabili alle controversie in materia di locazione", "title": None},
    {"doc": "cpc", "name": "658", "rubrica": "Intimazione di sfratto per morosità", "title": None},
    {"doc": "loc", "name": "2", "rubrica": "Modalità di stipula e di rinnovo dei contratti di locazione ad uso abitativo",
     "title": None},
    {"doc": "loc", "name": "5", "rubrica": "Contratti di locazione abitativa di natura transitoria", "title": None},
    {"doc": "loc", "name": "13", "rubrica": "Patti contrari alla legge", "title": None},
    {"doc": "loc", "name": "13.1", "rubrica": "", "title": "duplicate section of 13"}]
CITES = [{"code": "c.c.", "article": "1587", "k": 9}, {"code": "c.c.", "article": "1453", "k": 4},
         {"code": "c.p.c.", "article": "658", "k": 6}, {"code": "c.p.c.", "article": "360", "k": 30},
         {"code": "c.p.c.", "article": "115", "k": 12}, {"code": "c.c.", "article": "2697", "k": 20},
         {"code": "c.p.", "article": "640", "k": 5}, {"code": "c.c.", "article": "1576", "k": 2}]
MATTER = {"id": "locazione_abitativa", "area": "civ_obbligazioni", "name": "locazione abitativa",
          "terms": ["\\blocazion\\w*\\s+(?:ad\\s+)?uso\\s+abitativ", "\\blocazion\\w*\\s+abitativ", "\\bconduttore",
                    "\\bmorosit"],
          "rulings": "\"locazione abitativa\""}
AREA = {"name": "Civile – obbligazioni e contratti", "family": "civile", "exclude_codes": ["c.p.", "c.p.p."]}


class _Result:
    def __init__(self, rows):
        self.rows = rows

    def data(self):
        return self.rows


class Session:
    def __init__(self):
        self.queries = []

    def run(self, query, **kw):
        self.queries.append(query)
        if query == MM.DOCS_QUERY:
            return _Result(DOCS)
        if query == MM.RUBRICHE_QUERY:
            return _Result([r for r in RUBRICHE if r["doc"] in kw["ids"]])
        if query == MM.RULING_IDS_QUERY:
            return _Result([{"id": f"ruling{i}"} for i in range(12)])
        if query == MM.CITES_QUERY:
            return _Result(CITES)
        raise AssertionError(query)


def _one():
    s = Session()
    taxonomy = {"areas": {"civ_obbligazioni": AREA}, "matters": [MATTER]}
    return MM.mine(s, taxonomy, log=lambda *_: None), s


def test_the_queries_only_read():
    _, s = _one()
    for q in s.queries:
        assert not any(w in q.upper() for w in ("CREATE", "MERGE", "SET ", "DELETE", "REMOVE"))


def test_statutes_by_name_and_rubriche_with_their_provenance_and_the_excluded_codes_out():
    data, _ = _one()
    m = data["matters"][0]
    names = [s["document"] for s in m["statutes"]]
    assert names[0] == "Locazioni Abitative 2026"               # its name carries a term: first
    assert "Codice Penale 2026" not in names                     # the area never reads the c.p.
    loc = m["statutes"][0]
    assert loc["title_match"] and loc["rubriche_matched"] == 2 and loc["law"] == "L. 431/1998"
    assert loc["family"] == "locazioni" and loc["law_id"] == "locazioni_abitative_431_1998"
    assert all(len(r) == 4 and r[2] and r[3] == "rubrica" for r in loc["rubriche"])   # the term, the heading's kind


def test_entry_articles_by_rulings_and_by_rubrica_boilerplate_and_procedure_out():
    data, _ = _one()
    entry = {e["label"]: e for e in data["matters"][0]["entry_articles"]}
    assert entry["1587 c.c."]["via"] == "rulings" and entry["1587 c.c."]["rulings"] == 9
    assert entry["1587 c.c."]["rubrica"] == "Obbligazioni principali del conduttore"
    assert "1453 c.c." in entry and entry["1453 c.c."]["rulings"] == 4
    assert "2697 c.c." not in entry and "360 c.p.c." not in entry       # the Cassation's boilerplate
    assert "1576 c.c." not in entry                                       # 2 rulings: under MIN_RULINGS
    assert "640 c.p." not in entry                                        # an excluded code
    assert "658 c.p.c." not in entry                                      # a procedure article: the rite's
    assert entry["2 L. 431/1998"]["via"] == "rubrica" and entry["2 L. 431/1998"]["term"]
    assert all(e["via"] in ("rulings", "rubrica") for e in entry.values())


def test_the_rite_from_the_procedure_codes_with_how_each_was_found():
    data, _ = _one()
    rite = data["matters"][0]["rite"]
    arts = {a["label"]: a for a in rite["articles"]}
    assert arts["658 c.p.c."]["via"] == "rubrica + rulings" and arts["658 c.p.c."]["rulings"] == 6
    assert "115 c.p.c." not in arts and "360 c.p.c." not in arts        # a ruling's own procedure, by rulings alone
    assert rite["rito"] == "civile"
    assert "procedimenti.sfratto" in rite["known"]                       # rito_procedure.json lists 658 already


def test_the_family_from_the_register_else_the_area():
    data, _ = _one()
    fam = data["matters"][0]["family"]
    assert fam["value"] == "locazioni" and "Locazioni Abitative 2026" in fam["from"] and fam["area_family"] == "civile"
    no_statute = MM.build({**MATTER, "terms": ["\\bnessun\\s+termine"]}, AREA, DOCS, {}, [], [])
    assert no_statute["family"] == {"value": "civile", "from": "the area's family (no registered statute)",
                                    "area_family": "civile"}


def test_rito_of_the_procedure_articles():
    assert MM.rito_of("414", "c.p.c.") == "lavoro" and MM.rito_of("447-bis", "c.p.c.") == "civile"
    assert MM.rito_of("473-bis", "c.p.c.") == "famiglia" and MM.rito_of("615", "c.p.c.") == "esecuzione"
    assert MM.rito_of("444", "c.p.p.") == "penale" and MM.rito_of("29", "c.p.a.") == "amministrativo"
    assert MM.rito_of("4", "x", "giudice_pace_penale_274_2000") == "penale_gdp"
    assert MM.rito_of("1453", "c.c.") == ""


def test_the_review_table_one_line_per_matter_with_provenance():
    data, _ = _one()
    table = MM.review_table(data)
    rows = [x for x in table.splitlines() if x.startswith("| 1 |")]
    assert len(rows) == 1
    row = rows[0]
    assert "Locazioni Abitative 2026 (2, *name*)" in row and "1587 c.c. (R 9" in row
    assert "**civile**: 658 c.p.c. (R 6, «Intimazione di sfratto per morosità»)" in row
    assert "already in procedimenti.sfratto" in row and row.rstrip().endswith("| 12 | pending |")


def test_the_taxonomy_holds_flavs_82_matters_and_every_term_compiles():
    tax = json.loads((ROOT / "data" / "matter_taxonomy.json").read_text(encoding="utf-8"))
    assert len(tax["matters"]) == 82 and len({m["id"] for m in tax["matters"]}) == 82
    assert {m["area"] for m in tax["matters"]} == set(tax["areas"])
    for m in tax["matters"]:
        assert m["terms"] and m["rulings"] and MM.compiled(m["terms"])


def test_proposals_for_every_matter_applied_only_when_approved():
    data, _ = _one()
    institutions = {"institutions": [{"name": "x", "law": "L. 392/1978", "patterns": ["\\bavviamento"]}]}
    known = json.loads((ROOT / "data" / "rito_procedure.json").read_text(encoding="utf-8"))
    proposed = MR.proposals(data, institutions, known)
    inst = proposed["institution_laws"]
    assert [e["law"] for e in inst] == ["L. 431/1998"] and inst[0]["patterns"] == MATTER["terms"]
    assert inst[0]["_matter"] == "locazione_abitativa" and "2 rubriche matched, name matched" in inst[0]["_provenance"]
    rito = proposed["rito_procedure"]
    assert rito and rito[0]["riti"] == ["civile"] and "658 c.p.c." in rito[0]["articles"]
    before = (json.dumps(institutions), json.dumps(known))
    assert MR.apply(data, proposed, institutions, known) == {"institution_laws": 0, "rito_procedure": 0}
    assert (json.dumps(institutions), json.dumps(known)) == before          # pending: nothing written
    data["matters"][0]["review"] = "approved"
    n = MR.apply(data, proposed, institutions, known)
    assert n["institution_laws"] == 1
    assert institutions["institutions"][-1] == {"name": "locazione abitativa", "law": "L. 431/1998",
                                                "patterns": MATTER["terms"]}


def test_nothing_in_src_reads_the_map_or_the_proposals():
    for path in (ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "matter_map" not in text and "matter_register" not in text and "matter_taxonomy" not in text, path


# --- the second pass (1 Dec): statutes only, the ratio, the family's weight, the rite's bar, the exclusions ------------

def _taxonomy(n):
    """n synthetic matters of one civil area: every one's rulings cite 1362 c.c. alike; m0's alone cite 1453 c.c."""
    return {"areas": {"civ_obbligazioni": {**AREA, "rito": "civile"}},
            "matters": [{"id": f"m{i}", "area": "civ_obbligazioni", "name": f"m{i}", "terms": ["\\bnessun\\s+termine"],
                         "rulings": "x"} for i in range(n)]}


def _per(n):
    per = {f"m{i}": {"ids": [f"r{i}_{j}" for j in range(100)], "cites": [{"code": "c.c.", "article": "1362", "k": 10}],
                     "error": ""} for i in range(n)}
    per["m0"]["cites"] = [{"code": "c.c.", "article": "1453", "k": 30}, {"code": "c.c.", "article": "1362", "k": 10}]
    return per


def test_the_ratio_keeps_the_matters_own_article_and_drops_the_one_every_matter_cites():
    tax, per = _taxonomy(12), _per(12)
    base = MM.base_rates(per, tax)
    co = MM.co_cited(per["m0"]["cites"], [], base, 100)
    assert [c["label"] for c in co] == ["1453 c.c."] and co[0]["ratio"] == 12.0     # 0.30 against 0.30 / 12
    assert MM.co_cited(per["m0"]["cites"], [], None, 100)[1]["label"] == "1362 c.c."  # no base: by the rulings


def test_a_handful_of_matters_gives_no_ratio():
    raw = {"date": "", "docs": DOCS, "rubriche": {}, "rulings": _per(3)}
    data = MM.build_all(raw, _taxonomy(3), log=lambda *_: None)
    m0 = data["matters"][0]
    assert {e["label"] for e in m0["entry_articles"]} == {"1453 c.c.", "1362 c.c."}
    assert all(not e["ratio"] for e in m0["entry_articles"])


def test_the_reads_saved_rebuild_the_same_map():
    s = Session()
    taxonomy = {"areas": {"civ_obbligazioni": AREA}, "matters": [MATTER]}
    raw = json.loads(json.dumps(MM.read_all(s, taxonomy, log=lambda *_: None)))     # as --raw writes it
    again = MM.build_all(raw, taxonomy, log=lambda *_: None)
    first, _ = _one()
    assert again["matters"] == first["matters"]


def test_documents_that_are_no_statute_are_not_read():
    assert not MM.is_statute("MANUALE APPLICATIVO PER LE SEGNALAZIONI")
    assert not MM.is_statute("CONTRATTO DI LOCAZIONE AD USO TRANSITORIO")              # a contract template
    assert MM.is_statute("Contratto a Tutele Crescenti 2026") and MM.is_statute("Codice Civile 2026")
    assert "document_type = 'primary'" in MM.DOCS_QUERY                                # no commentary, manual, CCNL


def test_a_special_law_dense_in_the_terms_outweighs_a_code_with_more_rubriche():
    big = {"rubriche_matched": 20, "articles": 3200, "title_match": ""}
    small = {"rubriche_matched": 5, "articles": 85, "title_match": ""}
    assert MM.weight_of(small) > MM.weight_of(big)
    named = {"rubriche_matched": 0, "articles": 16, "title_match": "x"}
    assert MM.weight_of(named) == round(MM.NAME_WEIGHT / 4, 3)


def test_a_code_votes_for_the_areas_family():
    docs = [{"id": "cc", "name": "Codice Civile 2026"}, {"id": "cons", "name": "Codice del Consumo 2026"}]
    rub = {"cc": [(str(1453 + i), "Risoluzione per inadempimento", "rubrica") for i in range(20)]
           + [(str(i), "Altro", "rubrica") for i in range(1, 400)],
           "cons": [("42", "Inadempimento del fornitore", "rubrica")] + [(str(i), "Altro", "rubrica") for i in range(100, 400)]}
    m = MM.build({"id": "x", "area": "civ_obbligazioni", "name": "x", "terms": ["\\binadempiment"], "rulings": "x"},
                 {**AREA, "family": "civile"}, docs, rub, [], [])
    assert m["family"]["value"] == "civile" and "a code" in m["family"]["from"]


def test_the_general_procedure_never_makes_the_rite_by_the_rulings_alone():
    assert MM.ruling_procedure("183", "c.p.c.") and MM.ruling_procedure("102", "c.p.c.")
    assert not MM.ruling_procedure("281-decies", "c.p.c.") and not MM.ruling_procedure("633", "c.p.c.")
    assert MM.ruling_procedure("63", "c.p.p.") and not MM.ruling_procedure("275", "c.p.p.")
    assert MM.rito_of("711", "c.p.c.") == "famiglia"


def test_a_few_rulings_on_an_execution_point_never_make_the_rite_the_area_s_is_kept():
    cites = [{"code": "c.p.c.", "article": "615", "k": MM.RITE_RULINGS - 1}, {"code": "c.p.c.", "article": "183", "k": 40}]
    m = MM.build({**MATTER, "terms": ["\\bnessun\\s+termine"]}, {**AREA, "rito": "civile"}, DOCS, {}, ["r"] * 100, cites)
    assert m["rite"]["articles"] == [] and m["rite"]["rito"] == "civile"
    assert m["rite"]["from"].startswith("the area's")
    cites[0]["k"] = MM.RITE_RULINGS
    m = MM.build({**MATTER, "terms": ["\\bnessun\\s+termine"]}, {**AREA, "rito": "civile"}, DOCS, {}, ["r"] * 100, cites)
    assert [a["label"] for a in m["rite"]["articles"]] == ["615 c.p.c."]
    assert m["rite"]["rito"] == "esecuzione" and m["rite"]["area_rito"] == "civile"   # flagged for the review


def test_the_areas_and_the_matters_excluded_laws_are_never_read():
    rub = {"loc": [("2", "Contratti di locazione ad uso abitativo", "rubrica")]}
    docs = [{"id": "loc", "name": "Locazioni Abitative 2026"}]
    m = MM.build(MATTER, AREA, docs, rub, [], [])
    assert [s["document"] for s in m["statutes"]] == ["Locazioni Abitative 2026"]
    for area, matter in (({**AREA, "exclude_laws": ["locazioni_abitative_431_1998"]}, MATTER),
                         (AREA, {**MATTER, "exclude_laws": ["locazioni_abitative_431_1998"]})):
        assert MM.build(matter, area, docs, rub, [], [])["statutes"] == []


def test_a_special_laws_rubriche_come_by_the_taxonomys_term_order():
    rub = {"sp": [("4", "Composizione del Servizio centrale stupefacenti", "rubrica"),
                  ("73", "Produzione, traffico e detenzione illeciti di sostanze stupefacenti", "rubrica")]}
    docs = [{"id": "sp", "name": "Testo Unico sugli Stupefacenti 2026"}]
    m = MM.build({**MATTER, "terms": ["\\bproduzione,?\\s+traffico", "\\bstupefacent"]},
                 {**AREA, "exclude_codes": []}, docs, rub, [], [])
    assert [e["label"] for e in m["entry_articles"]][:2] == ["73 d.P.R. 309/1990", "4 d.P.R. 309/1990"]


def test_a_generated_title_is_marked_and_a_garbled_one_never_read():
    docs = [{"id": "lf", "name": "Legge fallimentare EDIZIONE 2023"}]
    rub = {"lf": [("96", "Stato Passivo", "title"), ("124", "Concordato\u9884\u9632 overposting", "title")]}
    m = MM.build({**MATTER, "terms": ["\\bstato\\s+passivo", "\\bconcordat"]}, AREA, docs, rub, [], [])
    entry = {e["label"]: e for e in m["entry_articles"]}
    assert [e["heading"] for e in entry.values()] == ["title"] and "124" not in " ".join(entry)
    row = MM.review_table({"matters": [m], "mined": {}}).splitlines()[-3]
    assert "«Stato Passivo»†" in row
