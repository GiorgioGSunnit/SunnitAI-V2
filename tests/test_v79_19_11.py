"""v79.19.11 (branch v79.19) -- every primary document registered; the first read's search over every primary document;
the special-law gate reads the frame; the topic rows cap counted. Synthetic fixtures only (archive names, statutory
article numbers); no model, no database.

1. The register: an entry matches a document by its archive name or by its expression, never one instead of the other
   (a document by name only, by expression only, by both); a dottrina book never by an expression; a number on a name
   is no citation (79.10); every name of tests/data/primary_documents.json resolves; corpus_gaps counts none invisible.
2. first_read_documents: the codes first (the area's, then the others), the leggi speciali of the case's families, the
   rest -- dottrina out; first_read_search over a stubbed graph returns a legge speciale's article the codes do not hold,
   after the codes' rows.
3. The special-law gate and the family gate keep a row by the frame's verified matter.
5. topic_rows_cap counts the graded-2+ articles past a topic's saved rows.
"""

import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402

from src.rag import corpus_laws, family_gate, special_laws  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402

ARCHIVE = json.loads((HERE / "data" / "primary_documents.json").read_text(encoding="utf-8"))["primary"]


def _names(monkeypatch, primary=(), others=()):
    monkeypatch.setitem(corpus_laws._NAMES, "names", list(primary))
    monkeypatch.setitem(corpus_laws._NAMES, "set", frozenset(corpus_laws.norm(n) for n in primary))
    monkeypatch.setitem(corpus_laws._NAMES, "others", frozenset(corpus_laws.norm(n) for n in others))


# --- 1. the register ----------------------------------------------------------------------------------------------------

def test_a_document_matched_by_name_only_by_expression_only_and_by_both(monkeypatch):
    # by its archive name only: «LEGGE 23 settembre 2025, n. 132» -- its expression («132/2025», the common names) does
    # not match the name
    ai = "LEGGE 23 settembre 2025, n. 132"
    assert not special_laws.named_by_expression(special_laws.law_of(ai, name_only=True), ai)
    assert family_gate.classify(ai, ai) == ("intelligenza artificiale", "legge_intelligenza_artificiale")
    # by both: «Codice della Privacy 2026» -- its archive name and its alias «codice della privacy»
    privacy = "Codice della Privacy 2026"
    assert family_gate.classify(privacy, privacy) == ("protezione dei dati", "codice_privacy")
    assert special_laws.law_of("codice della privacy")["id"] == "codice_privacy"       # a label's words
    # by its expression only: a new edition the register names nowhere, a primary document of the graph -- the legacy
    # entries (enti locali: «tuel») and the exact ones (the codice della strada) alike
    _names(monkeypatch, primary=["TUEL 2027", "Codice della strada 2027"], others=["Codice della strada commentato 2027"])
    assert family_gate.classify("TUEL 2027", "TUEL 2027") == ("enti locali", "testo_unico_enti_locali")
    assert family_gate.classify("Codice della strada 2027", "Codice della strada 2027") == ("strada", "codice_della_strada")
    # never one instead of the other: the four's expressions kept beside their archive names
    assert special_laws.law_of("Testo unico degli enti locali 2026", name_only=True)["id"] == "testo_unico_enti_locali"
    assert special_laws.law_of("d.lgs. 267/2000")["id"] == "testo_unico_enti_locali"
    assert special_laws.law_of("Regolamento (UE) 2016/679")["id"] == "gdpr"
    assert special_laws.law_of("Codice degli Appalti 2026", name_only=True)["id"] == "appalti_pubblici"
    assert special_laws.law_of("contratti pubblici")["id"] == "appalti_pubblici"


def test_a_dottrina_book_and_a_name_like_a_citation_are_never_matched_by_the_expression(monkeypatch):
    _names(monkeypatch, primary=["D.lgs. 151/2001"], others=["Codice della strada commentato 2027"])
    commentato = "Codice della strada commentato 2027"          # dottrina: document_type «special»
    assert family_gate.classify(commentato, commentato) == (family_gate.OTHER, "")
    assert family_gate.classify(commentato)[1] == ""
    # a primary document named like a citation is not that law by its number (v79.10 A4)
    assert special_laws.law_of("D.lgs. 151/2001", name_only=True) is None
    assert family_gate.classify("D.lgs. 151/2001", "D.lgs. 151/2001") == (family_gate.OTHER, "")
    # the citation, as a label's code, is
    assert special_laws.law_of("d.lgs. 151/2001")["id"] == "testo_unico_maternita"


@pytest.mark.parametrize("known", [False, True])
def test_every_primary_document_of_the_archive_list_resolves(monkeypatch, known):
    assert len(ARCHIVE) == 108
    if known:
        _names(monkeypatch, primary=ARCHIVE)
    unseen = [n for n in ARCHIVE if family_gate.classify(n, n)[0] == family_gate.OTHER]
    assert unseen == []
    import corpus_gaps
    assert corpus_gaps.run(ARCHIVE)["invisible"] == []
    assert "primary documents invisible: 0 " in corpus_gaps.report(corpus_gaps.run(ARCHIVE))


def test_the_new_entries_carry_family_archive_names_and_aliases_and_compile():
    raw = json.loads((ROOT / "data" / "special_laws.json").read_text(encoding="utf-8"))
    table = {x["id"]: x for x in special_laws.laws()}
    assert len(table) == len(raw["laws"]) == 100                   # v79.19.14 (e): the d.P.R. 600/1973; 79.19.40.12 (K): 5 tax laws; 79.19.40.13 (2): 8 tax testi unici
    names = [n for x in raw["laws"] for n in x.get("archive_names") or []]
    assert len(names) == len(set(names))                          # no archive name in two entries
    for x in raw["laws"]:
        if x.get("aliases"):
            assert x.get("family") and x.get("archive_names") and table[x["id"]]["_signals"], x["id"]
    assert table["codice_crisi_impresa"]["family"] == "crisi d'impresa"
    assert special_laws.law_of("Codice della crisi d'impresa e dell'insolvenza 2026", name_only=True)["id"] == \
        "codice_crisi_impresa"
    assert special_laws.alias_expression("267/2000") == r"\b267\s*/\s*2000\b"
    assert special_laws.rito_families("penale_gdp") == ["penale"] and special_laws.rito_families("esecuzione") == []
    assert special_laws.rito_families("civile") == ["procedura civile"]          # v79.19.12 (item 3)


# --- 2. the first read's search over every primary document ----------------------------------------------------------

DOCS = [{"id": "cp", "name": "Codice Penale 2026"}, {"id": "cpp", "name": "Codice di procedura penale 2026"},
        {"id": "cc", "name": "Codice Civile 2026"}, {"id": "am", "name": "Codice antimafia"},
        {"id": "iva", "name": "Testo Unico IVA 2026"}, {"id": "dot", "name": "Codice antimafia commentato"}]


def test_first_read_documents_orders_the_codes_the_case_families_and_the_rest(monkeypatch):
    _names(monkeypatch, primary=[d["name"] for d in DOCS if d["id"] != "dot"], others=["Codice antimafia commentato"])
    order = flow.first_read_documents(DOCS, {"frame": {"areas": ["penale"]}}, {}, "penale")
    assert order["codes"] == ["c.p.", "c.p.p."]          # the area's codes only (v79.19.13; 79.19.11: then the others)
    assert [d["name"] for d in order["laws"]] == ["Codice antimafia", "Testo Unico IVA 2026"]   # penale, then the rest
    assert order["families"] == ["penale"] and order["in_families"] == 1 and order["rest"] == 1
    # the primary names not read: the area's codes, as before
    monkeypatch.setitem(corpus_laws._NAMES, "names", None)
    order = flow.first_read_documents(DOCS, {"frame": {"areas": ["penale"]}}, {}, "penale")
    assert order["codes"] == ["c.p.", "c.p.p."] and order["laws"] == [] and order["why"]


def test_the_first_read_search_returns_a_legge_speciale_article_after_the_codes():
    seen = []

    def resolve(session, documents, istituto):
        seen.append((istituto["codice"], bool(istituto.get("solo_rubrica"))))
        if istituto["codice"] == "c.p." and istituto["nome"] == "associazione di tipo mafioso":
            return [{"_article": ("416-bis", "c.p."), "s": {"plain_text": "Chiunque fa parte..."}}], {}
        if istituto.get("documento", {}).get("name") == "Codice antimafia" and istituto["nome"] == "sorveglianza speciale":
            return [{"_article": ("6", "Codice antimafia"), "s": {"plain_text": "Alle persone indicate..."}}], {}
        return [], {}
    nothing = lambda *a, **k: ([], {})       # noqa: E731
    institutions = [{"name": "associazione di tipo mafioso", "rubricated": "", "claim": ""},
                    {"name": "sorveglianza speciale", "rubricated": "", "claim": ""}]
    rows, log = flow.first_read_search(None, "neo4j", DOCS, institutions, ["c.p."], session=object(), resolve=resolve,
                                       text_search=nothing, index_search=nothing, laws=[DOCS[3]],
                                       text_many=lambda *a: ([], {}))
    assert [r["_article"] for r in rows] == [("416-bis", "c.p."), ("6", "Codice antimafia")]   # the codes' row first
    assert rows[1]["_first_read"] == "sorveglianza speciale" and rows[1]["_first_read_code"] == "Codice antimafia"
    assert log["laws"] == ["Codice antimafia"] and log["laws_hits"] == {"sorveglianza speciale": ["6 Codice antimafia"]}
    assert ("Codice antimafia", True) in seen and ("c.p.", False) in seen        # the leggi speciali by their rubriche
    # the codes held none of it: the antimafia's article is the legge speciale's own
    assert not [x for x in seen if x[0] == "c.p." and x[1]]


def test_the_leggi_speciali_text_channel_runs_once_over_the_documents_no_rubrica_found():
    calls = []

    def text_many(session, docs, name, nouns=""):
        calls.append(([d["name"] for d in docs], name))
        return [{"_article": ("17", "Testo Unico IVA 2026"), "s": {"plain_text": "detrazione"}}], {}
    rows, log = flow.first_read_search(None, "neo4j", DOCS, [{"name": "detrazione dell'imposta", "rubricated": "",
                                                              "claim": ""}], [], session=object(),
                                       resolve=lambda s, d, i: ([], {}), laws=[DOCS[3], DOCS[4]], text_many=text_many)
    assert calls == [(["Codice antimafia", "Testo Unico IVA 2026"], "detrazione dell'imposta")]
    assert [r["_article"] for r in rows] == [("17", "Testo Unico IVA 2026")]
    assert log["channels"]["detrazione dell'imposta"] == {"17 Testo Unico IVA 2026": "testo"}


# --- 3. the gates read the frame's matter ------------------------------------------------------------------------------

GDP = "Competenza Penale del Giudice di Pace 2026"


def _row(n, doc):
    return {"_article": (n, doc), "d": {"name": doc}, "s": {"plain_text": "..."}}


def test_the_special_law_gate_and_the_family_gate_keep_a_row_by_the_frames_matter():
    case = "Renato Bassi è accusato di minaccia: avrebbe detto al vicino «te la faccio pagare»."
    words = "minaccia al vicino durante una lite"                  # the first read's words: no «giudice di pace»
    plain = family_gate.context(case, words, [])
    framed = family_gate.context(case, words, [], frame_matter="penale_gdp")
    assert framed["frame_families"] == ["penale"] and plain["frame_families"] == []
    rows = [_row("35", GDP)]
    kept, dropped = special_laws.gate(rows, words, set())
    assert kept == [] and dropped                                   # the first read's words alone: dropped
    kept, dropped = special_laws.gate(rows, words, set(), keep=lambda r: bool(family_gate.frame_family(r, framed)))
    assert kept == rows and dropped == []
    assert family_gate.frame_family(rows[0], plain) == "" and family_gate.frame_family(rows[0], framed) == "penale"
    ok, gone, admitted = family_gate.gate(rows, framed, set())
    assert ok == rows and not gone and family_gate.decide(GDP, GDP, framed)["by"] == "materia del quadro: penale_gdp"
    assert family_gate.gate(rows, plain, set())[0] == []
    # a code's row is the codes' rule's, never the frame's
    assert family_gate.frame_family(_row("612", "c.p."), framed) == ""


def test_the_verified_matter_is_the_frames_quoted_rito():
    assert flow.verified_matter({"frame": {"rito": {"valore": "penale_gdp", "perche": "«giudice di pace»"}}}) == "penale_gdp"
    assert flow.verified_matter({"frame": {}}) == "" and flow.verified_matter(None) == ""


# --- 5. the topic rows cap, counted ------------------------------------------------------------------------------------

def test_topic_rows_cap_counts_the_graded_articles_past_the_saved_rows():
    arts = [f"{n} L. 392/1978" for n in range(1, 11)]
    topic = {"title": "Locazione", "articles": arts, "planned": 10,
             "grades": {**{a: 1 for a in arts[:8]}, arts[8]: 2, arts[9]: 3}}
    spilled = {"title": "Altro", "articles": ["2 L. 431/1998", "3 L. 431/1998"],
               "grades": {"2 L. 431/1998": 2, "3 L. 431/1998": 1}}
    got = flow.topic_rows_cap([topic], [spilled])
    assert got["limit"] == flow.TOPIC_ARTICLES == 8 and got["past"] == 2 and got["articles"] == arts[8:]
    from src.rag import topic_groups
    assert got["spilled"] == {"limit": topic_groups.TOPICS_MAX, "count": 1, "articles": ["2 L. 431/1998"]}
    import retrieval_recall as R
    assert R.topic_cap([topic], [spilled])["past"] == 2 and R.topic_cap([topic], [spilled])["spilled"] == 1
