"""79.19.40.27: the short notes in data/ (the lawyer's full texts kept in docs/lawyer, never loaded), every «fetch»
article of an applied note among the writer's texts (NOTE_FETCH_TO_WRITER, default true), a note's law resolved to the
loaded document whatever its name, the ruling check (a bare «SU», a given ruling relabelled, clean removals). Invented
articles, laws, documents and rulings throughout; the lawyer's files are read, never edited; no model, no graph."""

import copy
import hashlib
import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from src.rag import corpus_laws  # noqa: E402
from src.rag import distinction_notes as DN  # noqa: E402
from src.rag import opinion_writer as ow  # noqa: E402

SHORT_SHA = "2e0554571f51134387fe558c9795e64bc1b3f065bbc23311b631fa92c21966fc"
APPROVED = ROOT / "docs" / "lawyer" / "distinction_notes_approved_2026-12-14.json"


# --- part 1: the files ---------------------------------------------------------------------------------------------------

def test_the_short_notes_are_loaded_and_the_full_texts_kept_aside():
    raw = (ROOT / "data" / "distinction_notes.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHORT_SHA
    short, full = json.loads(raw), json.loads(APPROVED.read_text(encoding="utf-8"))
    assert len(short) == 17 and {n["status"] for n in short} == {"draft"}
    assert [n["id"] for n in short] == [n["id"] for n in full]
    assert all(a["groups"] == b["groups"] and a["rito"] == b["rito"] for a, b in zip(short, full))
    assert DN.FILE.endswith(os.path.join("data", "distinction_notes.json"))
    assert not (ROOT / "data" / "distinction_notes_brevi.json").exists()
    import re
    src = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "src").rglob("*.py"))
    assert not re.search(r"open\([^)\n]*distinction_notes_approved|[\"']distinction_notes_approved", src)   # never loaded


def test_the_drafts_apply_only_with_all(monkeypatch):
    note = DN.notes()[0]
    labels = [x for g in note["groups"] for x in g]
    monkeypatch.setenv("DISTINCTION_NOTES", "approved")
    assert DN.match(labels, note["rito"][0])[0] == []                  # every note is a draft now
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    assert [n["id"] for n in DN.match(labels, note["rito"][0])[0]] == [note["id"]]


# --- part 2: every «fetch» article reaches the writer ---------------------------------------------------------------------

def _state():
    return {"records": {"928 c.p.": {"grade": 3, "requisites": [{"id": "R1"}]},
                        "981 c.p.": {"article": "981 c.p.", "grade": None,
                                     "dropped": "prefiltro (fuori dai primi N per somiglianza)"},
                        "982 c.p.": {"article": "982 c.p.", "grade": 1, "dropped": "altri profili"}},
            "distinction_notes": {"applied": ["inventata"], "writer": ["981 c.p.", "982 c.p.", "983 c.p.", "928 c.p."],
                                  "block": "Nota di distinzione (orientamento, non è una fonte):\nx"}}


def test_a_dropped_stub_no_longer_keeps_a_fetch_article_from_the_writer(monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    got = ow.material(_state(), None)
    assert got["distinction_note"] == ["981 c.p.", "982 c.p.", "983 c.p."]     # 928 is already a «Confermato»
    assert set(got["distinction_note_over"]) == {"981 c.p.", "982 c.p."}
    monkeypatch.setenv(ow.NOTE_FETCH_FLAG, "false")                          # .26: a dropped stub skipped
    got = ow.material(_state(), None)
    assert got["distinction_note"] == ["983 c.p."] and "distinction_note_over" not in got


def test_a_withheld_article_is_handed_over_when_the_note_fetches_it(monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    state = _state()
    state["distinction_notes"]["writer"] = ["983 c.p."]
    src = __import__("inspect").getsource(ow.material)
    assert "for k in HANDED_KEYS" in src        # held: what the material hands over, never what it only processed
    assert set(ow.HANDED_KEYS) == {"lines", "contract_type", "general_part", "general_part_possible", "grade3",
                                   "grade2"}


def test_the_total_never_leaves_a_fetch_article_out():
    rows = [{"_article": (str(n), "c.p."), "s": {"plain_text": "x" * 9000}} for n in range(901, 907)]
    labels = [f"{n} c.p." for n in range(901, 907)]
    texts = ow.article_texts(labels, rows, {})
    assert [t.get("omitted") for t in texts][-1] == "total"
    texts = ow.article_texts(labels, rows, {}, keep=["906 c.p."])
    assert texts[-1]["text"] and texts[-1]["chars"] == 9000


def test_the_writer_keeps_a_sentence_citing_a_fetch_article(monkeypatch):
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    monkeypatch.setattr(ow, "reserve_rows", lambda state: [])

    def call(messages, max_tokens):
        return "La violenza dopo la sottrazione resta distinta (art. 981 c.p.). Il fatto è grave (art. 928 c.p.)."
    rows = [{"_article": ("928", "c.p."), "s": {"plain_text": "Testo inventato del 928."}},
            {"_article": ("981", "c.p."), "s": {"plain_text": "Testo inventato del 981."}}]
    out = ow.write(_state(), None, rows, "Caso inventato.", "", call=call, fetch=lambda keys: [])
    assert "981 c.p." in out["articles"] and "art. 981 c.p." in out["text"]
    assert not out["checks"]["articles_removed"]
    monkeypatch.setenv(ow.NOTE_FETCH_FLAG, "false")
    out = ow.write(_state(), None, rows, "Caso inventato.", "", call=call, fetch=lambda keys: [])
    assert "981" not in out["text"] and out["checks"]["articles_removed"]        # .26's removal


# --- part 3: a note's law is the loaded document, whatever its name --------------------------------------------------------

DOCS = {
    "Testo Unico Inventato sulle Scuole 2026": {"source": {"text_as_of": {
        "passage": "sulle scuole Edizione 2026 Altalex Wolters Kluwer 01/02/2026 Decreto legislativo 03/04/2077, n. 77"}}},
    "Legge Inventata sui Porti 2026": {"source": {"text_as_of": {
        "passage": "11/26, 16:48 Normattiva - Export LEGGE 5 maggio 2078 , n. 78 Norme inventate. Vigente al: x"}}},
    "Codice Inventato (D.Lgs. 79/2079)": {},
    "Raccolta Inventata delle Imposte 2026": {},
    "Altra Raccolta Inventata 2026": {"source": {"text_as_of": {
        "passage": "Disposizioni inventate, in attuazione della legge 10 dicembre 2080, n. 80. Vigente"}}},
}


@pytest.fixture
def loaded(monkeypatch):
    exp = copy.deepcopy(corpus_laws.expected())
    exp.setdefault("currency", {}).update(copy.deepcopy(DOCS))
    monkeypatch.setitem(corpus_laws._EXPECTED, "d", exp)
    monkeypatch.setattr(corpus_laws, "_FOR", {})
    monkeypatch.setattr(DN, "_LAW_KEYS", {})
    monkeypatch.setattr(DN, "_LOADED", {"file": {"Raccolta Inventata delle Imposte 2026": "d.P.R. 81/2081"}})
    yield
    DN._LAW_KEYS.clear()


@pytest.mark.parametrize("citation,document", [
    ("d.lgs. 77/2077", "Testo Unico Inventato sulle Scuole 2026"),      # the heading after the publisher's line
    ("L. 78/2078", "Legge Inventata sui Porti 2026"),                    # the heading opening the text
    ("D.Lgs. 79/2079", "Codice Inventato (D.Lgs. 79/2079)"),             # the name
    ("d.P.R. 81/2081", "Raccolta Inventata delle Imposte 2026"),         # data/loaded_law_acts.json
])
def test_a_citation_and_the_document_s_name_are_one_law(loaded, citation, document):
    assert DN.identity(f"12 {citation}") == DN.identity(f"12 {document}")
    assert DN.identity(f"12 {citation}").split("|")[1].startswith(DN.DOC)
    assert DN.fetch_form(f"12 {citation}") == f"12 {document}"
    assert DN.resolved(f"12 {citation}")


def test_an_act_the_heading_only_mentions_is_not_the_document_s(loaded):
    assert DN.law_key("L. 80/2080") == ""
    assert DN.loaded_documents()["Altra Raccolta Inventata 2026"]["act"] == ""


def test_the_table_and_the_codes_come_first():
    assert DN.law_key("Codice Civile 2026") == "code:cc"
    assert DN.law_key("L. 241/1990") == DN.law_key("Legge sul Procedimento Amministrativo 2026") == "L. 241/1990"


def test_every_law_of_the_notes_resolves_but_the_one_not_loaded():
    notes = json.loads((ROOT / "data" / "distinction_notes.json").read_text(encoding="utf-8"))
    assert DN.unresolved(notes) == {"infortunio_alunno_scuola": ["61 L. 312/1980"]}
    acts = json.loads((ROOT / "data" / "loaded_law_acts.json").read_text(encoding="utf-8"))["acts"]
    assert set(acts) <= set(corpus_laws.expected()["currency"])        # each a loaded document, by its exact name


# --- part 4: the ruling check ---------------------------------------------------------------------------------------------

def _check(text, given=(), rulings=()):
    return ow.checks(text, list(given), "", None, rulings=list(rulings))


@pytest.mark.parametrize("text,given,expected", [
    ("Il fatto è tentato (SU 99901/2091).", [], "Il fatto è tentato."),
    ("Lo afferma la Cassazione (SU 99902/2091): il furto si consuma (art. 924 c.p.).", ["924 c.p."],
     "Lo afferma: il furto si consuma (art. 924 c.p.)."),
    ("Il dolo è specifico (art. 928 c.p.; prima SU 99903/2091).", ["928 c.p."], "Il dolo è specifico (art. 928 c.p.)."),
    ("Il dolo è specifico (prima Cass. SU 99903/2091, poi S.U. 99904/2092).", [], "Il dolo è specifico."),
])
def test_a_bare_su_is_caught_and_the_bracket_left_clean(text, given, expected):
    out, log = _check(text, given)
    assert out == expected and log["rulings_stripped"]
    assert "( )" not in out and "()" not in out


def test_su_as_a_word_is_never_a_ruling():
    out, log = _check("La pena su 5 anni resta (art. 928 c.p.); su 12/2091 righe nulla.", ["928 c.p."])
    assert not log["rulings_stripped"]


def test_a_given_ruling_written_with_another_section_takes_the_given_label():
    out, log = _check("Il recesso prevale (Cass. SU 99905/2091).", rulings=["Cass. pen., Sez. 2, n. 99905/2091"])
    assert out == "Il recesso prevale (Cass. pen., Sez. 2, n. 99905/2091)."
    assert log["rulings_relabelled"] == [{"was": "Cass. SU 99905/2091", "now": "Cass. pen., Sez. 2, n. 99905/2091"}]
    out, log = _check("Il recesso prevale (Cass. pen., Sez. 2, n. 99905/2091).",
                      rulings=["Cass. pen., Sez. 2, n. 99905/2091"])
    assert "rulings_relabelled" not in log


def test_no_orphan_bracket_and_no_list_without_points():
    text = ("**Giurisprudenza rilevante:**\n\n- Cass. SU 99906/2091 (reato tentato).\n- SU 99907/2091 (rapina).\n\n"
            "**Conclusioni**\n\nIl fatto resta (art. 928 c.p.).")
    out, log = _check(text, ["928 c.p."])
    assert out == "**Conclusioni**\n\nIl fatto resta (art. 928 c.p.)."
    assert log["empty_list_removed"] == ["**Giurisprudenza rilevante:**"]
    out, log = _check("## 1. Fatti\n\nIl fatto (art. 928 c.p.).\n\n## 2. Pronunce\n\n- Cass. SU 99906/2091 (reato "
                      "tentato).\n\n## 3. Conclusioni\n\nResta (art. 928 c.p.).", ["928 c.p."])
    assert out == ("## 1. Fatti\n\nIl fatto (art. 928 c.p.).\n\n## 2. Conclusioni\n\n"
                   "Resta (art. 928 c.p.).")                                  # renumbered after the heading went
    out, _ = _check("Restano i profili:\n- il furto (art. 924 c.p.);\n- Cass. SU 99908/2091 (tentativo).", ["924 c.p."])
    assert out == "Restano i profili:\n- il furto (art. 924 c.p.);"


def test_a_bracket_alone_after_a_removed_paragraph_goes():
    out, log = _check("Il furto si consuma (Cass. SU 99909/2091).\n\nCass. SU 99910/2091.\n\n(reato tentato).\n\n"
                      "Resta (art. 924 c.p.).", ["924 c.p."])
    assert "(reato tentato)" not in out and log["orphan_removed"]
    assert ow.REMOVAL_REASONS["orphan_removed"] and ow.REMOVAL_REASONS["empty_list_removed"]
