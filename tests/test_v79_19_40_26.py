"""79.19.40.26: the lawyer's notes shown as written, rulings named in a note stripped cleanly, the two printed texts he
rewrote and the approval column of the copy review, BARE_ARTICLE_CONTEXT_LAW and PREJUDICE_TERMS (both default false),
the Legge fallimentare's formula, the tax rules on which law applies, the five confirmed c.p. articles and the
administrative acts' table. Invented notes, laws, rulings and cases throughout; the lawyer's files are read, never
edited; no model, no graph."""

import copy
import datetime as dt
import hashlib
import inspect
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

from src.rag import article_answer as AA  # noqa: E402
from src.rag import claims_first  # noqa: E402
from src.rag import corpus_laws  # noqa: E402
from src.rag import distinction_notes as DN  # noqa: E402
from src.rag import law_currency as LC  # noqa: E402
from src.rag import lawyer_method as M  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_writer as ow  # noqa: E402
from src.rag import procedural_facts as P  # noqa: E402
from src.rag import render_computed as R  # noqa: E402
from src.rag.doc_lookup import _extract_article_references  # noqa: E402

DOCX = ROOT / "docs" / "lawyer" / "risposte_definitive_2026-12-14.docx"
DOCX_SHA = "b2485b4030a286ce35670b5fbb103a26b0861c3115dbf3b6650a4658d5d551b6"
NOTES_SHA = "812b920622145d4590b9e8731b7ddda9858f04ece75e96b78daa7a4679200c46"


# --- part 1: the notes -------------------------------------------------------------------------------------------------

NOTE = {"id": "inventata", "status": "approved", "rito": ["civile"], "min_groups": 1, "title": "Nota inventata",
        "groups": [["901 c.c."]], "fetch": [],
        "text": ("Primo paragrafo della nota inventata.\n\nSecondo paragrafo, con un elenco:\n"
                 "- prima voce (art. 901 c.c.);\n- seconda voce, con una pronuncia (Cass. SU 99901/2091).\n\n"
                 "Ultimo paragrafo.")}


def _norm(n):
    return {"article": n, "rubrica": f"R {n}", "text": f"T {n}.", "elements": [], "periods": [], "fit": "si",
            "remedy": False}


def _inp(block):
    return {"frame": {}, "norms": [_norm("901 c.c.")], "graded": [{"article": "901 c.c.", "grade": 3}], "places": {},
            "settled_charge": "", "institution_claim": {}, "contract_type": {}, "sentences": [{"id": "S1", "text": "x"}],
            "questions": [], "side": "attore", "claimant": True, "charge": "",
            "distinction": {"block": block, "articles": [], "ids": [NOTE["id"]]}}


def test_the_lawyer_s_files_are_the_ones_supplied():
    # 79.19.40.27 (part 1a): the approved full texts moved to docs/lawyer, kept as reference only
    approved = ROOT / "docs" / "lawyer" / "distinction_notes_approved_2026-12-14.json"
    assert hashlib.sha256(approved.read_bytes()).hexdigest() == NOTES_SHA
    assert hashlib.sha256(DOCX.read_bytes()).hexdigest() == DOCX_SHA
    notes = json.loads(approved.read_text(encoding="utf-8"))
    assert len(notes) == 17 and {n["status"] for n in notes} == {"approved"}


def test_a_note_is_shown_as_written_in_the_three_messages():
    block = DN.block([NOTE])
    assert NOTE["text"] in block
    cands, _ = L.line_candidates(_inp(block))
    assert NOTE["text"] in L.human_text(_inp(block), cands, [])
    assert NOTE["text"] in ow.human_message("Caso inventato.", [{"label": "901 c.c.", "text": "T"}], "", note=block)
    msgs = claims_first.claims_messages("Caso inventato.", "", [{"kind": "A", "id": "A1", "label": "901 c.c.",
                                                                 "text": "T"}], note=block)
    assert NOTE["text"] in msgs[1].content


def test_every_note_of_the_file_is_shown_whole():
    for note in DN.notes():
        block = DN.block([note])
        assert str(note["text"]).strip() in block
        assert str(note["text"]).strip() in ow.human_message("Caso.", [], "", note=block)


@pytest.mark.parametrize("text,given,expected", [
    ("Il fatto è tentato (artt. 56 e 624 c.p.; Cass. SU 99902/2091).", ["56 c.p.", "624 c.p."],
     "Il fatto è tentato (artt. 56 e 624 c.p.)."),
    ("Configurabile anche così (art. 628 c.p.; Cass. SU 99903/2091, Inventato).", ["628 c.p."],
     "Configurabile anche così (art. 628 c.p.)."),
    ("Il recesso sostituisce la revoca (Cons. Stato, Ad. plen. 99/2091; art. 21-quinquies l. 241/1990).",
     ["21-quinquies l. 241/1990"], "Il recesso sostituisce la revoca (art. 21-quinquies l. 241/1990)."),
    ("Vale l'art. 152 c.p. (Corte cost. 999/2091); altro.", ["152 c.p."], "Vale l'art. 152 c.p.; altro."),
])
def test_a_ruling_outside_the_corpus_goes_and_the_text_stays_clean(text, given, expected):
    out, log = ow.checks(text, given, "", None)
    assert out == expected
    assert log["rulings_stripped"]


def test_a_preposition_before_a_stripped_ruling_goes_with_it():
    out, _ = ow.checks("Il tetto è stato dichiarato illegittimo da Corte cost. 999/2091; per gli altri vale l'art. "
                       "8 l. 604/1966.", ["8 l. 604/1966"], "", None)
    assert "Corte" not in out and " da;" not in out and " da ;" not in out and "999" not in out


def test_the_splitter_keeps_a_bracket_whole():
    got = ow._sentences("Il fatto è tentato (artt. 56 e 624 c.p.; Cass. SU 99902/2091). Altra frase (Cons. Stato "
                        "9999/2091). Fine.")
    assert got[0] == "Il fatto è tentato (artt. 56 e 624 c.p.; Cass. SU 99902/2091)."
    assert all(x.count("(") == x.count(")") for x in got)
    assert ow._sentences("Vale l'art. 152 c.p. (Corte cost. 999/2091); altro. Fine.") == [
        "Vale l'art. 152 c.p. (Corte cost. 999/2091); altro.", "Fine."]
    assert ow._sentences("Prima frase. (Una frase tra parentesi.) Dopo.")[0] == "Prima frase."     # as before


def test_a_dotted_suffix_is_one_article():
    assert DN.split_label("473-bis.49 c.p.c.")[0] == "473-bis.49"
    assert DN.split_label("art. 4.5 c.c.")[0] == "4"


# --- part 2: printed texts ---------------------------------------------------------------------------------------------

DOC_OPENING = ("Questo parere è una lettura del caso costruita sulle fonti reperite per i fatti così come sono stati "
               "descritti. Non sostituisce l’esame degli atti.")
DOC_NO_CHARGE = ("Nel caso non è indicata un’imputazione: pena, riti alternativi e tenuità sono valutati sull’ipotesi "
                 "di reato indicata come linea principale.")


def test_the_two_rewritten_texts_are_the_lawyer_s():
    note = json.loads((ROOT / "data" / "opinion_note.json").read_text(encoding="utf-8"))
    assert note["note"] == DOC_OPENING
    assert R.HYPOTHESIS_LINE == DOC_NO_CHARGE


def _copy_export():
    import importlib.util
    spec = importlib.util.spec_from_file_location("copy_export", ROOT / "scripts" / "copy_export.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_copy_review_marks_the_approved_texts(tmp_path):
    C = _copy_export()
    rows = {k: t for k, t, _ in C.copy_rows() + C.extra_rows() + C.data_rows()}
    table = C.approved()
    assert len(table) == 17 and all(rows[k] == e["text"] for k, e in table.items())
    assert table["data/opinion_note.note"]["text"] == DOC_OPENING
    assert C.status_of("data/opinion_note.note", DOC_OPENING, table).startswith("approvato (avvocato, 14/12/2026)")
    assert C.status_of("data/opinion_note.note", "altro", table).endswith("poi cambiato: da rivedere")
    assert C.status_of("chiave.inventata", "x", table) == "bozza"
    C.main(["--out", str(tmp_path / "c.md")])
    out = (tmp_path / "c.md").read_text(encoding="utf-8")
    assert "| key | text | where it appears | stato |" in out and "17 approved." in out
    assert "| bozza |" in out


def test_the_deferred_line_is_not_built():
    blob = json.dumps(json.loads((ROOT / "data" / "sources_block.json").read_text(encoding="utf-8")),
                      ensure_ascii=False)
    assert "modificato da" not in blob


# --- part 3a: BARE_ARTICLE_CONTEXT_LAW ----------------------------------------------------------------------------------

LAW_A, ARCHIVE_A = "L. 71/2071", "Legge Inventata sul Rito Alfa 2026"
LAW_B, ARCHIVE_B = "L. 72/2072", "Legge Inventata sul Rito Beta 2026"
TABLE = {"riti": {"civile": [LAW_A], "lavoro": [LAW_A, LAW_B]}, "names": {"civile": "civile", "lavoro": "del lavoro"}}
DOC_A = {"id": "DOC_A", "name": ARCHIVE_A}
DOC_B = {"id": "DOC_B", "name": ARCHIVE_B}


@pytest.fixture
def laws(monkeypatch):
    exp = copy.deepcopy(corpus_laws.expected())
    for law, archive in ((LAW_A, ARCHIVE_A), (LAW_B, ARCHIVE_B)):
        number, year = law.split()[1].split("/")
        exp.setdefault("laws", {})[law] = {"number": number, "year": year, "aliases": [], "archive_names": [archive]}
    monkeypatch.setitem(corpus_laws._EXPECTED, "d", exp)
    monkeypatch.setattr(corpus_laws, "_FOR", {})
    monkeypatch.setattr(DN, "_LAW_KEYS", {})
    monkeypatch.setitem(AA._CONTEXT, "d", TABLE)
    yield
    DN._LAW_KEYS.clear()


def test_the_one_law_of_the_matter_holding_the_article_is_chosen(laws):
    got = AA.context_law([DOC_A, DOC_B], "civile")
    assert got and got["id"] == "DOC_A" and got["name"] == ARCHIVE_A
    assert AA.context_law([DOC_A, DOC_B], "lavoro") is None             # two laws of the matter hold it: asked
    assert AA.context_law([DOC_B], "civile") is None                    # none of the matter's laws holds it
    assert AA.context_law([DOC_A], "") is None and AA.context_law([DOC_A], "penale") is None


def _router_state(message, rito="civile"):
    return {"raw_query": message, "query": message, **({"conversation_rito": rito} if rito else {})}


def test_the_router_chooses_only_with_the_switch_on(laws, monkeypatch):
    from src.rag.nodes import retrieval as RT
    msg = "cosa dice l'articolo 7?"
    refs = _extract_article_references(msg)
    holders = lambda n: [DOC_A, DOC_B]          # noqa: E731
    monkeypatch.delenv(AA.CONTEXT_FLAG, raising=False)
    assert RT._context_law(_router_state(msg), msg, refs, None, "neo4j", holders=holders) is None
    monkeypatch.setenv(AA.CONTEXT_FLAG, "true")
    got = RT._context_law(_router_state(msg), msg, refs, None, "neo4j", holders=holders)
    assert got["id"] == "DOC_A" and got["rito"] == "civile"
    assert RT._context_law(_router_state(msg, "lavoro"), msg, refs, None, "neo4j", holders=holders) is None
    assert RT._context_law(_router_state(msg, ""), msg, refs, None, "neo4j", holders=holders) is None
    named = "cosa dice l'articolo 7 della legge 72/2072?"
    assert RT._context_law(_router_state(named), named, _extract_article_references(named), None, "neo4j",
                           holders=holders) is None


def _row(doc, name, text, heading=""):
    return {"d": doc, "s": {"name": name, "plain_text": text, **({"titolo_articolo": heading} if heading else {})}}


def _request_state(message, doc, rows, context=None):
    from src.rag.nodes import retrieval as RT
    req = RT.article_request({"raw_query": message}, _extract_article_references(message), doc["id"], False)
    req = RT.request_named(req, rows, None, "neo4j")
    if context:
        req["law_context"] = context
    return {"query": message, "raw_query": message, "raw_result": rows, "article_request": req}


def _no_call(*a, **k):
    raise AssertionError("no model call")


def test_the_answer_says_which_law_was_chosen(laws):
    rows = [_row(DOC_A, "7", "Il termine è di trenta giorni.", "Termine inventato")]
    got = AA.answer(_request_state("cosa dice l'articolo 7?", DOC_A, rows, {"law": ARCHIVE_A, "rito": "civile"}),
                    lambda messages, max_tokens: "Il termine è di trenta giorni.", block=lambda *a: "")
    head = got["answer"].split("\n\n")[0]
    assert head.startswith("La richiesta non indica la legge: riporto l'art. 7 ")
    assert "nella materia civile del caso" in head
    assert [r["_article"][0] for r in got["references"]] == ["7"]
    # without the choice: asked, as in .25
    got = AA.answer(_request_state("cosa dice l'articolo 7?", DOC_A, rows), _no_call, block=lambda *a: "")
    assert got["answer"] == AA.NO_LAW.format(number="7")


def test_the_conversation_s_rito_reaches_the_router_with_the_switch_only(monkeypatch):
    from src.chatbot import session as S
    from src.rag import main as rag_main
    monkeypatch.delenv(AA.CONTEXT_FLAG, raising=False)
    assert S.conversation_rito_of(object()) == ""
    assert "conversation_rito" in inspect.signature(rag_main.run).parameters
    src = inspect.getsource(S.ChatBot)
    assert '**({"conversation_rito": conversation} if conversation else {})' in src
    assert AA.conversation_rito({}) == ""


def test_the_matter_lists_are_a_draft():
    table = json.loads((ROOT / "data" / "bare_article_laws.json").read_text(encoding="utf-8"))
    assert "bozza" in table["status"]
    assert set(table["riti"]) <= {"civile", "lavoro", "famiglia", "esecuzione", "penale", "penale_gdp",
                                  "amministrativo", "tributario", "fallimentare"}


# --- part 3b: PREJUDICE_TERMS -------------------------------------------------------------------------------------------

def test_the_prejudice_rule_only_with_the_switch(monkeypatch):
    monkeypatch.delenv(ow.PREJUDICE_FLAG, raising=False)
    off = [ow.system_text(False), ow.system_text(True, True), ow.system_text(False, questions=False)]
    assert all(ow.PREJUDICE_RULE not in x for x in off)
    assert ow.writer_parts() == ow.SYSTEM_ROW_112
    assert ow.system_text(False) == ow.SYSTEM                       # exactly as in .25
    monkeypatch.setenv(ow.PREJUDICE_FLAG, "true")
    assert all(ow.PREJUDICE_RULE in x for x in (ow.system_text(False), ow.system_text(False, questions=False),
                                                ow.writer_parts(), ow.writer_parts(False)))
    assert ow.PROCEDURE_HEADING in ow.PREJUDICE_RULE


# --- part 4a/4b: the sources block ---------------------------------------------------------------------------------------

def test_the_legge_fallimentare_s_formula_as_written(monkeypatch):
    formula = json.loads((ROOT / "data" / "sources_block.json").read_text(encoding="utf-8"))["formulas"][
        "Legge fallimentare"]
    assert LC.formula_of("Legge fallimentare 2026") == formula == LC.formula_of("legge fallimentare")
    monkeypatch.setattr(LC, "record", lambda name: {"loaded_on": "2026-12-08", "status": "sostituita",
                                                    "status_from": "2022-07-15", "replaced_by": "x"})
    lines = LC.law_lines("Legge fallimentare 2026", loaded=[], on=dt.date(2026, 12, 14))
    assert lines[1] == formula
    lines = LC.law_lines("Legge Inventata Sostituita 2026", loaded=[], on=dt.date(2026, 12, 14))
    assert lines[1].startswith("Attenzione:")


RULES = {"regole": [
    {"id": "proc", "by": "act", "text": "Riga processuale inventata.", "laws": ["TU Inventato Processo"]},
    {"id": "sanz", "by": "violation", "text": "Riga sanzioni inventata.", "riti_not": ["penale", "penale_gdp"],
     "laws": ["TU Inventato Sanzioni"]},
    {"id": "reati", "by": "art2cp", "text": "Riga reati inventata.", "riti": ["penale", "penale_gdp"],
     "laws": ["TU Inventato Sanzioni"]}]}


def test_the_tax_rule_follows_the_case_s_rito(monkeypatch):
    monkeypatch.setitem(LC._DATA, "tax", RULES)
    monkeypatch.setattr(LC, "case_rito", lambda case: "penale" if "reato" in str(case) else "tributario")
    assert LC.tax_rule("TU Inventato Processo")["id"] == "proc"
    assert LC.tax_rule("TU Inventato Sanzioni", "un avviso di accertamento")["id"] == "sanz"
    assert LC.tax_rule("TU Inventato Sanzioni", "un reato di dichiarazione")["id"] == "reati"
    assert LC.tax_rule("Legge Inventata Altra") == {}


def test_facts_before_the_date_set_aside_only_the_violation_rule(monkeypatch):
    monkeypatch.setitem(LC._DATA, "tax", RULES)
    monkeypatch.setattr(LC, "case_rito", lambda case: "penale" if "reato" in str(case) else "tributario")
    monkeypatch.setattr(LC, "in_force_from", lambda name, loaded=None: (True, "2027-01-01"))
    on, facts = dt.date(2027, 3, 1), (dt.date(2025, 5, 1), "maggio 2025")
    assert LC.usable("TU Inventato Processo", on, facts) == (True, "")
    assert LC.usable("TU Inventato Sanzioni", on, facts, case="un avviso") == (False, "facts_before")
    assert LC.usable("TU Inventato Sanzioni", on, facts, case="un reato") == (True, "")
    assert LC.usable("Legge Inventata Altra", on, facts) == (False, "facts_before")


def test_the_tax_file_is_the_lawyer_s():
    data = json.loads((ROOT / "data" / "tax_time_rules.json").read_text(encoding="utf-8"))
    by = {r["id"]: r for r in data["regole"]}
    assert {r["by"] for r in data["regole"]} == {"act", "violation", "art2cp"}
    assert by["processuale"]["text"] == "Norme processuali: conta la data dell’atto processuale (tempus regit actum)."
    assert by["reati_tributari"]["text"] == "Reati tributari: la deroga non vale; si applica l’art. 2 c.p."
    assert "Il sistema segnala" not in by["sanzioni_amministrative"]["text"]
    assert "art. 49 della Carta dei diritti fondamentali UE" in by["sanzioni_amministrative"]["text"]


def test_the_block_prints_a_rule_once(monkeypatch):
    monkeypatch.setitem(LC._DATA, "tax", RULES)
    monkeypatch.setattr(LC, "case_rito", lambda case: "tributario")
    monkeypatch.setattr(LC, "in_force_from", lambda name, loaded=None: (False, ""))
    log = {}
    out = LC.sources_block(["TU Inventato Processo", "TU Inventato Processo"], loaded=[], case="un caso", log=log)
    assert out.count("Riga processuale inventata.") == 1 and log["tax_rules"] == ["proc"] and "laws" in log
    log = {}
    LC.sources_block(["Legge Inventata Altra"], loaded=[], case="un caso", log=log)
    assert "laws" in log and "tax_rules" not in log


# --- part 4c: the confirmed c.p. articles --------------------------------------------------------------------------------

def test_the_table_s_facts_replace_the_store_s():
    table = P.confirmed()
    assert set(table) == {"409", "462", "517-sexies", "612-quater", "639-ter"}
    row = {"_article": ("462", "c.p."), "_proc": {"version": 4, "pena": "reclusione inventata", "querela": True,
                                                  "querela_termine": "tre mesi"}}
    got = P.facts_of(row)
    assert got["pena"] == table["462"]["pena"] and got["competenza"] == table["462"]["rito"]
    assert got["procedibilita"] == table["462"]["procedibilita"]
    assert got["querela"] is table["462"]["procedibilita"].lower().startswith("a querela")
    other = {"_article": ("9999", "c.p."), "_proc": {"version": 4, "pena": "reclusione inventata"}}
    assert P.facts_of(other)["pena"] == "reclusione inventata"
    assert P.facts_of({"_article": ("462", "c.c."), "_proc": {"pena": "x"}})["pena"] == "x"


def test_639_ter_is_no_offence_no_pena_no_rito():
    assert P.confirmed_not_offence("639-ter") and not P.confirmed_not_offence("462")
    row = {"_article": ("639-ter", "c.p."), "_proc": {"version": 4, "pena": "reclusione inventata"}}
    assert P.facts_of(row) == {} and "639-ter" not in P.by_number([row])
    posture = {"rito": "penale", "family": "penale", "role": "imputato", "stage": "primo_grado"}
    assert M.charge_rites({}, [row], posture, hypothesis="639-ter c.p.") == []
    assert M.charge_rites({}, [row], posture, article="639-ter c.p.") == []
    ok = {"_article": ("462", "c.p."), "_proc": {"version": 4, "pena": "x"}}
    assert M.charge_rites({}, [ok], posture, hypothesis="462 c.p.")


def test_the_confirmed_pena_is_among_the_writer_s_figures():
    row = {"_article": ("612-quater", "c.p."), "_proc": {"version": 4, "pena": "x"}, "s": {"plain_text": ""}}
    assert [1, 5] in P.by_number([row])["612-quater"]["pene"]


# --- part 4d: the administrative acts --------------------------------------------------------------------------------------

def test_the_acts_table_is_section_5():
    data = json.loads((ROOT / "data" / "administrative_acts.json").read_text(encoding="utf-8"))
    acts = {a["kind"]: a for a in data["acts"]}
    assert len(acts) == 7 and all(a.get(k) for a in acts.values() for k in ("atto", "norme", "presupposti",
                                                                          "rimedio", "patterns"))
    assert acts["revoca"]["articles"] == ["21-quinquies l. 241/1990"]
    assert acts["esclusione"]["articles"] == [f"{n} d.lgs. 36/2023" for n in (10, 94, 95, 96, 97, 98)]
    assert acts["aggiudicazione"]["articles"] == ["17 d.lgs. 36/2023", "90 d.lgs. 36/2023"]
    assert data["not_loaded"] == ["47 cod. nav."] and "47 cod. nav." in acts["decadenza"]["articles"]
    assert not any("c.p.a." in x for a in acts.values() for x in a["articles"])      # remedies: in «rimedio» only
    assert {k for k, a in acts.items() if a.get("removes")} == {"revoca", "annullamento d'ufficio", "decadenza"}
