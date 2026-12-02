"""1 Dec 2026: Flav's review of the matter map applied (scripts/matter_review.py), the register and rito entries of the
approved matters (scripts/matter_register.py), the cases from the approved table (scripts/matter_cases.py). Synthetic
map rows; the real review file checked for coverage only."""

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

import pytest  # noqa: E402

import matter_cases as MC  # noqa: E402
import matter_register as MREG  # noqa: E402
import matter_review as MR  # noqa: E402

DOCS = {"c.c.": "Codice Civile 2026", "c.p.c.": "Codice di procedura civile Edizione 2026",
        "c.p.p.": "Codice di procedura penale 2026", "Cost.": "Costituzione della Repubblica Italiana 2025",
        "L.392": "Locazioni di Immobili Urbani 2026", "TUB": "Testo Unico Bancario 2026",
        "D274": "Competenza Penale del Giudice di Pace 2026", "TUR": "Codice del Turismo 2021"}
AREA = {"name": "Civile", "family": "civile", "rito": "civile", "exclude_codes": []}
GLOB = {"keep_cost": {"m_keep": ["36"]}, "G2_documents": {"Codice del Turismo 2021": [], "Testo Unico Bancario 2026": ["m_bank"]}}


def _matter(mid="m1", entries=(), rite=None):
    return {"id": mid, "area": "civ_obbligazioni", "matter": mid, "entry_articles": list(entries),
            "rite": rite or {"rito": "civile", "articles": []}, "family": {"value": "civile"}}


MINED = [{"label": "1453 c.c.", "via": "rulings"}, {"label": "3 Cost.", "via": "rulings"},
         {"label": "36 Cost.", "via": "rulings"}, {"label": "961 c.c.", "via": "rubrica", "document": "Codice Civile 2026"},
         {"label": "12 Codice del Turismo 2021", "via": "rubrica", "document": "Codice del Turismo 2021"},
         {"label": "117 Testo Unico Bancario 2026", "via": "rubrica", "document": "Testo Unico Bancario 2026"}]


def test_the_article_lists_and_their_ranges():
    assert MR.numbers("1-4") == ["1", "2", "3", "4"]
    assert MR.numbers("464-bis..quater") == ["464-bis", "464-ter", "464-quater"]
    assert MR.numbers("120-quinquies") == ["120-quinquies"] and MR.numbers("648-ter.1") == ["648-ter.1"]
    assert MR.parse(["c.c. 1453 1453 1454", "L.392 27-28"], DOCS) == [
        ("Codice Civile 2026", "1453"), ("Codice Civile 2026", "1454"),
        ("Locazioni di Immobili Urbani 2026", "27"), ("Locazioni di Immobili Urbani 2026", "28")]
    with pytest.raises(ValueError):
        MR.parse(["XYZ 1"], DOCS)


def test_a_set_is_the_approved_list_exactly():
    a = MR.approve(_matter(entries=MINED), {"decision": "approved", "set": ["c.c. 1571 1575"]}, GLOB, DOCS, AREA)
    assert [x["label"] for x in a["entry_articles"]] == ["1571 c.c.", "1575 c.c."]


def test_the_base_after_g1_g2_drop_and_add():
    a = MR.approve(_matter(entries=MINED), {"decision": "approved", "drop": ["c.c. 961"], "add": ["c.c. 1129"]},
                   GLOB, DOCS, AREA)
    assert [x["label"] for x in a["entry_articles"]] == ["1453 c.c.", "1129 c.c."]     # Cost., turismo, TUB out
    keep = MR.approve(_matter("m_keep", entries=MINED), {"decision": "approved"}, GLOB, DOCS, AREA)
    assert "36 Cost." in [x["label"] for x in keep["entry_articles"]] and "3 Cost." not in [x["label"] for x in keep["entry_articles"]]
    bank = MR.approve(_matter("m_bank", entries=MINED), {"decision": "approved", "only_docs": ["TUB"]}, GLOB, DOCS, AREA)
    assert [x["label"] for x in bank["entry_articles"]] == ["117 Testo Unico Bancario 2026"]


def test_the_rite_set_drop_and_the_area_when_flagged():
    mined = {"rito": "esecuzione", "area_rito": "civile",
             "articles": [{"label": "474 c.p.c.", "rito": "esecuzione"}, {"label": "447-bis c.p.c.", "rito": "civile"}]}
    a = MR.approve(_matter(rite=mined), {"decision": "approved"}, GLOB, DOCS, AREA)
    assert a["rite"]["rito"] == "civile" and [x["label"] for x in a["rite"]["articles"]] == ["447-bis c.p.c."]   # G5
    b = MR.approve(_matter(rite=mined), {"decision": "approved", "rite": ["c.p.c. 712-714"], "rito": "famiglia"},
                   GLOB, DOCS, AREA)
    assert b["rite"]["rito"] == "famiglia" and [x["label"] for x in b["rite"]["articles"]] == ["712 c.p.c.", "713 c.p.c.", "714 c.p.c."]
    c = MR.approve(_matter(rite={"rito": "civile", "articles": [{"label": "658 c.p.c.", "rito": "civile"},
                                                                  {"label": "612 c.p.c.", "rito": "esecuzione"}]}),
                   {"decision": "approved", "rite_drop": ["c.p.c. 612"]}, GLOB, DOCS, AREA)
    assert [x["label"] for x in c["rite"]["articles"]] == ["658 c.p.c."]


def test_a_procedure_article_listed_as_an_entry_goes_to_the_rite():
    a = MR.approve(_matter(), {"decision": "approved", "set": ["c.c. 1453", "D274 35"]}, GLOB, DOCS, AREA)
    assert [x["label"] for x in a["entry_articles"]] == ["1453 c.c."]
    assert [x["label"] for x in a["rite"]["articles"]] == ["35 d.lgs. 274/2000"]


def test_g3_missing_articles_out_and_the_heading_kinds():
    data = {"matters": [{**_matter(), "review": "approved",
                         "approved": MR.approve(_matter(), {"decision": "approved", "set": ["c.c. 1453", "TUB 117 120-quater 118"]},
                                                GLOB, DOCS, AREA)}]}
    checked = {"Codice Civile 2026\t1453": {"sections": 2, "text": "Nei contratti ...", "rubrica": "Risolubilità",
                                            "title": "", "first_line": "Nei contratti", "abrogated": False},
               "Testo Unico Bancario 2026\t117": {"sections": 1, "text": "Contratti\n1. I contratti ...", "rubrica": "",
                                                  "title": "Forma dei contratti", "first_line": "Contratti", "abrogated": False},
               "Testo Unico Bancario 2026\t118": {"sections": 1, "text": "1. Nei contratti ...", "rubrica": "",
                                                  "title": "Modifica unilaterale", "first_line": "1. Nei contratti ...",
                                                  "abrogated": False},
               "Testo Unico Bancario 2026\t120-quater": {"sections": 0, "text": "", "rubrica": "", "title": "",
                                                         "first_line": "", "abrogated": False}}
    stats = MR.apply_checked(data, checked)
    a = data["matters"][0]["approved"]
    assert a["missing"] == ["120-quater Testo Unico Bancario 2026"] and stats["missing"] == 1
    assert [(x["label"], x["heading"]) for x in a["entry_articles"]] == [
        ("1453 c.c.", "rubrica"), ("117 Testo Unico Bancario 2026", "first_line"), ("118 Testo Unico Bancario 2026", "title")]


def test_the_register_and_rito_entries_come_from_the_approved_line():
    approved = MR.approve(_matter(), {"decision": "approved", "set": ["L.392 27 28"], "rite": ["D274 4", "c.p.c. 447-bis"]},
                          GLOB, DOCS, AREA)
    m = {**_matter(), "terms": ["\\bold"], "review": "approved", "approved": approved}
    inst = MREG.institution_proposals(m, [], ["\\bavviamento\\b"])
    assert [e["law"] for e in inst] == ["L. 392/1978", "d.lgs. 274/2000"]           # the rite's procedure law too
    assert all(e["patterns"] == ["\\bavviamento\\b"] for e in inst)                    # the taxonomy's terms as they stand
    rito = MREG.rito_proposal(m, {"riti": {}, "procedimenti": []}, ["\\bavviamento\\b"])
    assert rito["articles"] == ["4 Competenza Penale del Giudice di Pace 2026", "447-bis c.p.c."]   # archive names
    assert rito["words"] == "\\bavviamento\\b"


def test_new_procedimenti_leave_every_line_of_the_file_untouched():
    text = (ROOT / "data" / "rito_procedure.json").read_text(encoding="utf-8")
    before = json.loads(text)
    entry = {"id": "x_test", "nome": "x", "riti": ["civile"], "words": "\\bx\\b", "articles": ["1 c.p.c."]}
    out = MREG.append_procedimenti(text, [entry])
    assert out.startswith(text[:-len("\n  ]\n}\n")]) and json.loads(out)["procedimenti"] == before["procedimenti"] + [entry]


def test_the_review_file_covers_every_matter_and_parses():
    review = json.loads((ROOT / "data" / "matter_review.json").read_text(encoding="utf-8"))
    tax = json.loads((ROOT / "data" / "matter_taxonomy.json").read_text(encoding="utf-8"))
    assert set(review["matters"]) == {m["id"] for m in tax["matters"]}
    held = {"crisi_impresa_fallimento", "titoli_credito_recupero", "concorrenza_marchi", "impugnazioni_penali",
            "contenzioso_tributario", "sanzioni_tributarie"}                       # rows 43, 45, 46, 66, 74, 77
    assert {k for k, v in review["matters"].items() if v["decision"] != "approved"} == held
    for v in review["matters"].values():
        for field in ("set", "add", "drop", "rite", "rite_drop"):
            MR.parse(v.get(field) or [], review["docs"])


def test_the_applied_map_register_and_cases_agree():
    data = json.loads((ROOT / "data" / "matter_map.json").read_text(encoding="utf-8"))
    known = {p["id"] for p in json.loads((ROOT / "data" / "rito_procedure.json").read_text(encoding="utf-8"))["procedimenti"]}
    approved = [m for m in data["matters"] if m.get("review") == "approved"]
    assert len(approved) == 76 and all("approved" in m for m in approved)
    assert all(m["id"] in known for m in approved if (m["approved"].get("rite") or {}).get("articles"))
    cases = json.loads((ROOT / "tests" / "data" / "matter_cases.json").read_text(encoding="utf-8"))["cases"]
    by_id = {m["id"]: m for m in data["matters"]}
    import retrieval_recall as R
    for c in cases:
        table = MC.table_of(by_id[c["matter"]])
        assert by_id[c["matter"]]["review"] == "approved" and c["expected"]
        assert all(R.key(x) in table for x in c["expected"])                    # every expected article from the table


def test_a_generated_procedimento_keeps_the_exceptions_of_the_entries_sharing_its_articles():
    known = {"riti": {}, "procedimenti": [{"id": "opp", "articles": ["6 Riti Civili Semplificati 2026"],
                                           "unless": "\\bedilizi"}]}
    approved = MR.approve(_matter(), {"decision": "approved", "rite": ["D150 6 7"], "rito": "civile"},
                          GLOB, {**DOCS, "D150": "Riti Civili Semplificati 2026"}, AREA)
    m = {**_matter(), "review": "approved", "approved": approved}
    assert MREG.rito_proposal(m, known, ["\\bordinanza[\\s-]+ingiunzion"])["unless"] == "\\bedilizi"
    data = json.loads((ROOT / "data" / "rito_procedure.json").read_text(encoding="utf-8"))
    entry = next(p for p in data["procedimenti"] if p["id"] == "sanzioni_amministrative")
    assert "edilizi" in entry["unless"]          # an abuso edilizio's ordinanza-ingiunzione: the TAR's, never 6 d.lgs. 150/2011


def test_the_register_cites_laws_never_archive_names():
    il = json.loads((ROOT / "data" / "institution_laws.json").read_text(encoding="utf-8"))["institutions"]
    import re
    assert not [x["law"] for x in il if re.search(r"[A-Za-zà-ù]{4,}\s+(?:Edizione\s+)?\d{4}$", x["law"])]   # «… Bancario 2026»
    from src.rag import family_gate
    for law_id, citation in MREG.CITATIONS.items():
        assert family_gate.classify(citation, "")[1] == law_id
