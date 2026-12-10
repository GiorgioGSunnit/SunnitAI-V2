"""79.19.40.11 (10 Dec brief, item 1 as corrected the same day):

  1  A matter is refused only when no primary statute loaded in the graph belongs to it, or when
     data/out_of_corpus_matters.json «force_refused» names it (empty by default). The readiness record feeds the
     health check and the «Limiti delle fonti» block printed by code -- never a refusal.
  2  Currency per law (data/corpus_expected.json «currency», scripts/law_currency.py): a value is kept only with the
     passage it was read from, checked by code.
  3  The sources block (SOURCES_CURRENCY), printed by code under an opinion and a follow-up answer.
  4  scripts/corpus_health.py: the currency gaps, the matters and their loaded laws, the documents that are no statute,
     the readiness records.

Synthetic messages, invented article numbers (951-953), invented law names and passages; the graph and the model
stubbed. The data assertions read the stored data files only.
"""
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
from src.rag import intake  # noqa: E402
from src.rag import interaction_copy as C  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import law_currency as L  # noqa: E402
from src.rag import opinion_note as N  # noqa: E402
from src.rag import out_of_corpus as O  # noqa: E402

import corpus_health as H  # noqa: E402
import law_currency as D  # noqa: E402  (scripts/law_currency.py: the derivation)

TAX = ("L'Agenzia delle Entrate ha notificato a Tizio un avviso di accertamento IRPEF per il 2021 basato sulle spese "
       "sostenute. Tizio sostiene di aver usato risparmi degli anni precedenti. Come contestarlo?")
INSOLVENCY = ("La Beta S.r.l. è stata dichiarata fallita e il curatore fallimentare chiede la restituzione dei pagamenti "
              "ricevuti dal fornitore nei sei mesi prima. Sono il legale del fornitore: come difenderlo?")
ACT = ("AGENZIA DELLE ENTRATE. AVVISO DI ACCERTAMENTO ai fini IRPEF anno d'imposta 2021, notificato a Caio Verdi. "
       "L'Ufficio ridetermina il reddito complessivo sulla base delle spese sostenute. Avverso il presente atto è "
       "ammesso ricorso alla Corte di giustizia tributaria di primo grado.")
TAX_LAW = "Testo Unico IVA 2026"                       # a document data/special_laws.json files under «tributario»
INSOLVENCY_LAW = "Codice della crisi d'impresa e dell'insolvenza 2026"
CIRCULAR = "CIRCOLARE N. 10/E - Regime forfetario"     # filed under «tributario» too, but no statute
LAW = "Accertamento delle Imposte sui Redditi 2026"


def rules(message, upload=""):
    return intake.request_intake(message, upload, [], refers_to_upload=bool(upload))


def _names(monkeypatch, names):
    monkeypatch.setitem(corpus_laws._NAMES, "names", list(names) if names is not None else None)


def _data(monkeypatch, **changes):
    d = json.loads(json.dumps(O.data()))
    d.update(changes)
    monkeypatch.setattr(O, "_DATA", d)
    return d


# --- item 1: refused only with no law loaded, or forced ----------------------------------------------------------------

def test_the_matters_are_data_and_nothing_is_forced_by_default():
    d = json.loads((ROOT / "data" / "out_of_corpus_matters.json").read_text(encoding="utf-8"))
    assert d["matters"] == {"tributario": "tributaria", "fallimentare": "fallimentare (crisi d'impresa e insolvenza)"}
    assert d["force_refused"] == [] and O.forced() == []
    assert intake.OUT_OF_CORPUS == ("tributario", "fallimentare") and C.OUT_OF_CORPUS_MATTERS == d["matters"]
    assert "lift_setting" not in d and "statutes_only" not in d
    assert not hasattr(O, "lifted") and not hasattr(O, "statutes_only")


def test_names_not_read_refuse_no_matter(monkeypatch):
    _names(monkeypatch, None)
    assert O.laws_of("tributario") is None and O.refused() == []
    assert rules(TAX)["route"] == rules(INSOLVENCY)["route"] == intake.CASE_FIRST


def test_with_its_laws_loaded_each_matter_is_answered(monkeypatch):
    _names(monkeypatch, ["Codice Civile 2026", TAX_LAW, INSOLVENCY_LAW])
    assert O.laws_of("tributario") == [TAX_LAW] and O.laws_of("fallimentare") == [INSOLVENCY_LAW]
    assert O.refused() == []
    tax, insolvency = rules(TAX), rules(INSOLVENCY)
    assert tax["rito"] == "tributario" and tax["route"] == intake.CASE_FIRST
    assert insolvency["rito"] == "fallimentare" and insolvency["route"] == intake.CASE_FIRST


def test_with_no_law_of_the_matter_loaded_it_is_refused(monkeypatch):
    _names(monkeypatch, ["Codice Civile 2026", TAX_LAW])
    assert O.refused() == ["fallimentare"]
    assert rules(TAX)["route"] == intake.CASE_FIRST and rules(INSOLVENCY)["route"] == intake.OUT_OF_SCOPE


def test_a_circular_alone_is_no_law_of_the_matter(monkeypatch):
    _names(monkeypatch, ["Codice Civile 2026", CIRCULAR])
    assert O.laws_of("tributario") == [] and "tributario" in O.refused()
    assert rules(TAX)["route"] == intake.OUT_OF_SCOPE


def test_the_setting_forces_a_refusal_with_the_laws_loaded(monkeypatch):
    _names(monkeypatch, [TAX_LAW, INSOLVENCY_LAW])
    _data(monkeypatch, force_refused=["tributario"])
    assert O.refused() == ["tributario"]
    assert rules(TAX)["route"] == intake.OUT_OF_SCOPE and rules(INSOLVENCY)["route"] == intake.CASE_FIRST
    _names(monkeypatch, None)                               # names not read: the forced matter still refused
    assert O.refused() == ["tributario"] and rules(TAX)["route"] == intake.OUT_OF_SCOPE


def test_a_tax_parere_on_an_upload_goes_to_the_case_first_branch():
    after = rules("Il mio cliente ha ricevuto l'atto allegato: come difenderlo?", ACT)
    assert after["route"] == intake.CASE_FIRST and after["case_in"] == "upload"
    assert intake.doc_intent(after) == "defensive_draft"


def test_an_act_to_draft_on_a_tax_matter_is_never_refused(monkeypatch):
    ask = "Redigi il ricorso contro l'avviso di accertamento allegato."
    _names(monkeypatch, ["Codice Civile 2026"])
    got = rules(ask, ACT)
    assert got["deliverable"] == "atto" and got["route"] == intake.GENERATION


def test_the_map_matters_are_rows_of_the_taxonomy():
    taxonomy = json.loads((ROOT / "data" / "matter_taxonomy.json").read_text(encoding="utf-8"))
    ids = {m["id"]: m["area"] for m in taxonomy["matters"]}
    own = O.data()["map_matters"]
    assert set(own) == set(O.matters())
    assert all(mid in ids for mids in own.values() for mid in mids)
    assert {ids[m] for m in own["tributario"]} == {"tributario"}


# --- item 1: the readiness record -----------------------------------------------------------------------------------------

def test_a_record_names_its_empty_fields():
    rec = O.readiness("tributario", ["Legge Inventata 2026"], {"Legge Inventata 2026": 0, "Altra": 3}, 0, "2026-12-10")
    assert rec["laws"] == ["Legge Inventata 2026"] and rec["completeness"] == {"Legge Inventata 2026": 0}
    # 79.19.40.12 (E): the tax view's own sides (ricorrente, resistente); no rite, no stages of its own
    assert rec["sides"] == ["ricorrente", "resistente"] and rec["rite"] == [] and rec["time_limits"] == 0
    assert rec["map_rows"] == O.map_rows_used("tributario") and rec["map_rows"]
    assert rec["missing"] == ["rite", "time_limits", "rulings"] and rec["ready"] is False
    empty = O.readiness("fallimentare", [], {}, None)
    assert {"laws", "completeness", "rulings"} <= set(empty["missing"]) and "rite" not in empty["missing"]


def test_a_matter_with_nothing_empty_is_ready(monkeypatch):
    monkeypatch.setattr(O, "own_sides", lambda m: ["contribuente"])
    monkeypatch.setattr(O, "rite_articles", lambda m: ["951 " + LAW])
    monkeypatch.setattr(O, "time_limit_blocks", lambda m: 2)
    rec = O.readiness("tributario", [LAW], {LAW: 0}, 4)
    assert rec["missing"] == [] and rec["ready"] is True


def test_the_stored_records_hold_every_field_and_never_refuse(monkeypatch):
    stored = O.data()["readiness"]
    assert set(stored) == set(O.matters())
    for rec in stored.values():
        assert set(O.READINESS_FIELDS) <= set(rec) and rec["laws"] and rec["ready"] is False
    _names(monkeypatch, [TAX_LAW, INSOLVENCY_LAW])
    assert O.refused() == []                                 # not ready, still answered


# --- item 1: the limits block ---------------------------------------------------------------------------------------------

def _state(rito="tributario", lines=("951 " + LAW,)):
    analysis = {"linea_principale": {"articolo": lines[0], "tesi": "L'avviso non è motivato."},
                "linee_subordinate": [{"articolo": x} for x in lines[1:]], "linea_difensiva": None, "elementi": {}}
    rows = [{"_article": flow._parse_label(x), "s": {"name": x.split(" ")[0]}, "d": {"id": f"doc-{i}", "name": LAW}}
            for i, x in enumerate(lines)]
    return {"intake": {"rito": rito}, "frame_matters": [{"matter": rito}],
            "analysis_step": {"status": "ok", "analysis": analysis}, "rows": rows,
            "opinion_writer": {"articles": list(lines)}}


def _count(n):
    seen = []

    def count(units):
        seen.append([dict(u) for u in units])
        return {u["label"]: n for u in units}
    return count, seen


def _record(monkeypatch, matter, **fields):
    d = json.loads(json.dumps(O.data()))
    base = {"laws": [LAW], "completeness": {LAW: 0}, "sides": ["x"], "rite": ["x"], "time_limits": 1,
            "map_rows": ["accertamento_tributario"], "rulings": 3}
    base.update(fields)
    base["missing"] = [f for f in O.READINESS_FIELDS if not base[f] and not (f == "completeness" and base[f])]
    d["readiness"] = {matter: base}
    monkeypatch.setattr(O, "_DATA", d)


def test_a_ready_matter_a_map_row_and_a_linked_ruling_no_block(monkeypatch):
    _record(monkeypatch, "tributario")
    count, seen = _count(2)
    log = {}
    assert O.limits(_state(), TAX, log, count=count) == ""
    assert seen == [[{"label": "951 " + LAW, "doc": "doc-0", "num": "951"}]]
    assert log["why"] == [] and log["map_rows"] == ["accertamento_tributario"]


def test_the_record_s_gaps_and_the_case_s_are_listed(monkeypatch):
    _record(monkeypatch, "tributario", sides=[], rite=[], time_limits=0)
    count, _ = _count(0)
    log = {}
    block = O.limits(_state(), TAX, log, count=count)
    items = O.data()["limits"]["items"]
    assert log["why"] == ["sides", "rite", "time_limits", "rulings"]
    assert block == O.data()["limits"]["block"].format(
        materia="tributaria", items="; ".join(items[w] for w in log["why"]))
    assert block.startswith("Limiti delle fonti per la materia tributaria:") and log["status"].startswith("bozza")


def test_incomplete_laws_are_named_with_their_missing_count(monkeypatch):
    _record(monkeypatch, "tributario", completeness={LAW: 3})
    count, _ = _count(1)
    block = O.limits(_state(), TAX, count=count)
    assert f"{LAW} (3)" in block


def test_no_map_row_the_case_names_is_said(monkeypatch):
    _record(monkeypatch, "tributario")
    count, _ = _count(3)
    log = {}
    block = O.limits(_state(), "Tizio ha ricevuto una lettera dell'ufficio sulle imposte del 2021. Come rispondere?",
                     log, count=count)
    assert log["why"] == ["map_rows"] and O.data()["limits"]["items"]["map_rows"] in block


def test_no_line_read_counts_as_no_ruling(monkeypatch):
    _record(monkeypatch, "tributario")
    s = _state()
    s["analysis_step"] = {}
    count, seen = _count(5)
    log = {}
    assert O.limits(s, TAX, log, count=count) and log["why"] == ["rulings"] and seen == []


def test_another_matter_no_block_and_the_frame_alone_is_enough(monkeypatch):
    count, seen = _count(0)
    assert O.limits(_state("civile"), TAX, count=count) == "" and seen == []
    s = _state()
    s["intake"] = {"rito": "sconosciuto"}
    assert O.case_matter(s) == "tributario"
    s["frame_matters"] = [{"matter": "civile"}]
    assert O.case_matter(s) == ""


def _opinion(monkeypatch, state, linked):
    monkeypatch.setattr(flow, "step_aside_answer", lambda st, draft, rows, case, rendered: draft)
    monkeypatch.setattr(O, "linked_rulings", lambda units: {u["label"]: linked for u in units})
    state["opinion_writer"]["text"] = "L'avviso non indica le ragioni della rettifica (art. 951 " + LAW + ")."
    return flow.opinion_answer(state, "", [], TAX, "")


def test_the_opinion_carries_the_block_under_its_text(monkeypatch):
    _record(monkeypatch, "tributario", sides=[])
    s = _state()
    text = _opinion(monkeypatch, s, 0)
    assert text.endswith(s["matter_limits"]) and text.count("Limiti delle fonti") == 1


def test_with_opinion_note_the_block_sits_before_the_closing_line(monkeypatch):
    _record(monkeypatch, "tributario", sides=[])
    monkeypatch.setenv(N.FLAG, "true")
    s = _state()
    parts = _opinion(monkeypatch, s, 0).split("\n\n")
    assert parts[-2] == s["matter_limits"] and parts[-1].startswith("È possibile chiedere di approfondire")


def test_a_failed_count_prints_no_block_and_the_opinion_goes_on(monkeypatch):
    _record(monkeypatch, "tributario")
    s = _state()
    monkeypatch.setattr(flow, "step_aside_answer", lambda st, draft, rows, case, rendered: draft)

    def broken(units):
        raise RuntimeError("no graph")
    monkeypatch.setattr(O, "linked_rulings", broken)
    s["opinion_writer"]["text"] = "Testo del parere."
    assert flow.opinion_answer(s, "", [], TAX, "") == "Testo del parere." and "matter_limits" not in s


# --- item 2: the checks a derived value passes -------------------------------------------------------------------------

def test_dates_citations_and_text_normalisation():
    assert L.dates_in("Vigente al: 26-11-2026; dal 1° gennaio 2027; 09/06/2026") == ["2026-11-26", "2027-01-01",
                                                                                   "2026-06-09"]
    assert L.name_dates("Legge-inventata - 30122025.pdf") == ["2025-12-30"]
    assert L.citations_in("D.Lgs. 19 gennaio 2026, n. 10 e L. 604/1966") == [("10", "2026"), ("604", "1966")]
    assert L.quote_in("in materia di liquidazione coatta", "leggi speciali in materia di liquida- zione coatta")
    assert not L.quote_in("abrogata", "il testo")                                # fewer than 8 characters
    assert L.verify_effective_date("2027-01-01", "a decorrere dal 1° gennaio 2027, vedi il D.Lgs. 3 marzo 2026, n. 9")
    assert not L.verify_effective_date("2026-03-03", "vedi il D.Lgs. 3 marzo 2026, n. 9")   # the law's own date
    assert L.verify_law("D.Lgs. 3 marzo 2026, n. 9", "sostituito dal decreto n. 9 del 3 marzo 2026")
    assert not L.verify_law("D.Lgs. 3 marzo 2026, n. 9", "sostituito dalla legge n. 12 del 2026")


@pytest.mark.parametrize("name, kind", [
    ("CIRCOLARE N. 99/E - Regime inventato", "circular"),
    ("Contratto di locazione abitativa inventato", "contract template"),
    ("Contratto a Tutele Crescenti 2026", ""),
    ("Legge Inventata sui Contratti 2026", ""),
])
def test_the_documents_that_are_no_statute(name, kind):
    assert L.statute_kind(name) == kind


def _cands():
    return [{"from": "document", "where": "document: header", "kind": "date",
             "passage": "Legge inventata Edizione 2026 Editore 09/06/2026 pubblicata in Gazzetta Ufficiale il 3 marzo 2026"},
            {"from": "notes", "where": "art. 951", "share": 0.02,
             "passage": "Allegato così sostituito dall'art. 4, D.Lgs. 3 marzo 2026, n. 9."},
            {"from": "notes", "where": "art. 952 (ripetuta in 40 articoli su 50)", "share": 0.8,
             "passage": "Per l'abrogazione del presente articolo, a decorrere dal 1° gennaio 2028, vedi l'art. 7 del "
                        "D.Lgs. 3 marzo 2026, n. 9."},
            {"from": "notes", "where": "art. 953", "share": 0.02,
             "passage": "Il presente decreto è abrogato dal 1° gennaio 2028 dal D.Lgs. 3 marzo 2026, n. 9."},
            {"from": "later_law", "where": "Altra legge, art. 5",
             "passage": "La legge 7 aprile 1990, n. 951 è abrogata dalla data di entrata in vigore del presente decreto."},
            {"from": "notes", "where": "art. 954", "share": 0.02,
             "passage": "Le disposizioni del presente decreto entrano in vigore il giorno successivo alla pubblicazione."}]


def _texts():
    return [c["passage"] for c in _cands()]


def _check(reply, cite=None):
    return D.checked(reply, _cands(), _texts(), "legge-inventata.pdf", cite)


def test_a_status_on_a_part_of_the_law_or_from_a_date_passage_is_dropped():
    _, dropped = _check({"status": "sostituita", "status_passage": "P2",
                         "status_quote": "Allegato così sostituito dall'art. 4, D.Lgs. 3 marzo 2026, n. 9."})
    assert dropped == ["status: the quote does not speak of the law as a whole"]
    _, dropped = _check({"status": "abrogata", "status_passage": "P1", "status_quote": "Editore 09/06/2026"})
    assert dropped == ["status: read from a date passage, not a status passage"]


def test_the_model_s_vigente_and_an_unsupported_not_in_force_are_dropped():
    values, dropped = _check({"status": "vigente", "status_passage": "P6",
                              "status_quote": "Le disposizioni del presente decreto entrano in vigore"})
    assert values == {} and dropped == ["status: «vigente» only from a print's «Vigente al» (code)"]
    _, dropped = _check({"status": "non ancora in vigore", "status_from": "", "status_passage": "P6",
                         "status_quote": "Le disposizioni del presente decreto entrano in vigore"})
    assert dropped == ["status: «non ancora in vigore» without a future date in the quote"]


def test_a_note_repeated_on_the_law_s_articles_speaks_of_the_law():
    quote = ("Per l'abrogazione del presente articolo, a decorrere dal 1° gennaio 2028, vedi l'art. 7 del D.Lgs. 3 "
             "marzo 2026, n. 9.")
    values, dropped = _check({"status": "sostituita", "status_from": "2028-01-01", "replaced_by": "D.Lgs. 3 marzo 2026, "
                              "n. 9", "status_passage": "P3", "status_quote": quote})
    assert dropped == [] and values["status"] == "sostituita" and values["status_from"] == "2028-01-01"
    assert values["replaced_by"] == "D.Lgs. 3 marzo 2026, n. 9"
    assert values["status_source"]["whole"] == "repeated" and values["status_source"]["quote"] == quote


def test_the_law_s_own_words_on_itself_are_kept_its_replacing_law_s_date_is_not_a_status_date():
    quote = "Il presente decreto è abrogato dal 1° gennaio 2028 dal D.Lgs. 3 marzo 2026, n. 9."
    values, dropped = _check({"status": "abrogata", "status_from": "2028-01-01", "status_passage": "P4",
                              "status_quote": quote})
    assert values["status"] == "abrogata" and values["status_from"] == "2028-01-01" and dropped == []
    values, dropped = _check({"status": "abrogata", "status_from": "2026-03-03", "status_passage": "P4",
                              "status_quote": quote})
    assert "status_from" not in values
    assert dropped == ["status_from: the date of a cited law, not the day the status runs from"]


def test_a_later_law_must_name_this_law_beside_the_verb():
    quote = "La legge 7 aprile 1990, n. 951 è abrogata dalla data di entrata in vigore del presente decreto."
    values, _ = _check({"status": "abrogata", "status_passage": "P5", "status_quote": quote}, cite=("951", "1990"))
    assert values["status"] == "abrogata" and values["status_source"]["whole"] == "later law"
    values, dropped = _check({"status": "abrogata", "status_passage": "P5", "status_quote": quote}, cite=("952", "1990"))
    assert values == {} and dropped == ["status: the quote does not speak of the law as a whole"]


def test_a_quote_not_in_its_passage_and_a_publication_date_are_dropped():
    values, dropped = _check({"text_as_of": "2026-06-09", "text_as_of_passage": "P1", "text_as_of_quote": "Edizione 2027"})
    assert values == {} and dropped == ["text_as_of: quote not in passage"]
    values, dropped = _check({"text_as_of": "2026-03-03", "text_as_of_passage": "P1",
                              "text_as_of_quote": "pubblicata in Gazzetta Ufficiale il 3 marzo 2026"})
    assert values == {} and dropped == ["text_as_of: a publication date"]
    values, _ = _check({"text_as_of": "2026-06-09", "text_as_of_passage": "P1",
                        "text_as_of_quote": "Edizione 2026 Editore 09/06/2026"})
    assert values["text_as_of"] == "2026-06-09" and values["text_as_of_source"]["where"] == "document: header"


def test_a_file_name_date_must_be_in_the_file_name():
    cands = [{"from": "properties", "where": "properties: file_name", "passage": "legge-inventata-30122025.pdf",
              "kind": "date"}]
    ok, _ = D.checked({"text_as_of": "2025-12-30", "text_as_of_passage": "P1", "text_as_of_quote": "30122025"},
                      cands, [], "legge-inventata-30122025.pdf")
    assert ok["text_as_of"] == "2025-12-30"
    bad, dropped = D.checked({"text_as_of": "2025-12-31", "text_as_of_passage": "P1", "text_as_of_quote": "30122025"},
                             cands, [], "legge-inventata-30122025.pdf")
    assert bad == {} and dropped == ["text_as_of: date not in the file name"]


def test_a_print_s_vigente_al_is_read_by_code():
    iso, passage = D.vigente_al("Normattiva - Export\nLEGGE 7 aprile 1990, n. 951\nVigente al: 26-11-2026\nArt. 1")
    assert iso == "2026-11-26" and "Vigente al: 26-11-2026" in passage
    assert D.vigente_al("Edizione 2026") == ("", "")


def test_the_header_s_notes_stop_at_the_first_article_and_a_repeated_note_is_kept():
    head = ("Legge inventata\n(1) Il presente decreto è abrogato dal 1° gennaio 2028.\nArt. 1\n"
            "Oggetto [nota: Per l'abrogazione del presente articolo vedi il D.Lgs. n. 9/2026]")
    secs = [{"name": str(n), "rubrica": "", "text": "Testo. Per l'abrogazione del presente articolo, a decorrere dal 1° "
                                                    f"gennaio 2028, vedi l'art. {n} del D.Lgs. 3 marzo 2026, n. 9."}
            for n in range(951, 957)] + [{"name": str(n), "rubrica": "", "text": "Testo."} for n in range(957, 961)]
    got = D.own_candidates({"name": "Legge inventata"}, secs, None, head, "")
    assert [c["where"] for c in got if c["from"] == "document"] == ["document: header"]
    assert "Art. 1" not in got[0]["passage"]
    repeated = [c for c in got if c["from"] == "notes"]
    assert len(repeated) == 1 and repeated[0]["share"] == 0.6 and "ripetuta in 6 articoli su 10" in repeated[0]["where"]


def test_apply_stores_each_value_with_its_passage(tmp_path):
    derived = {"date": "2026-12-10", "not_statutes": {CIRCULAR: "circular"}, "laws": {"Legge inventata": {
        "text_as_of": "2026-06-09", "status": "abrogata", "status_from": "2028-01-01",
        "text_as_of_source": {"from": "document", "where": "document: header", "passage": "Editore 09/06/2026"},
        "status_source": {"from": "notes", "where": "art. 953", "passage": "Il presente decreto è abrogato",
                          "quote": "Il presente decreto è abrogato"}, "model_reply": {"x": 1}}}}
    src = tmp_path / "derived.json"
    src.write_text(json.dumps(derived), encoding="utf-8")
    target = tmp_path / "corpus_expected.json"
    target.write_text(json.dumps({"laws": {}}), encoding="utf-8")
    assert D.apply(str(src), target) == 0
    got = json.loads(target.read_text(encoding="utf-8"))
    rec = got["currency"]["Legge inventata"]
    assert rec["text_as_of"] == "2026-06-09" and rec["replaced_by"] == "" and rec["loaded_on"] == ""
    assert rec["source"]["status"]["quote"] == "Il presente decreto è abrogato" and "model_reply" not in rec
    assert got["not_statutes"] == {CIRCULAR: "circular"} and got["laws"] == {}


def test_the_stored_currency_has_a_passage_for_every_value_and_vigente_only_from_a_print():
    exp = json.loads((ROOT / "data" / "corpus_expected.json").read_text(encoding="utf-8"))
    cur = exp["currency"]
    assert cur and exp["currency_derived"]["by"] == "scripts/law_currency.py"
    for name, rec in cur.items():
        assert not L.statute_kind(name)
        assert rec["status"] in ("",) + L.STATUSES
        if rec["text_as_of"]:
            assert rec["source"]["text_as_of"]["passage"]
        if rec["status"]:
            assert rec["source"]["status"]["passage"]
        if rec["status"] == "vigente":
            assert "Vigente al" in rec["source"]["status"]["passage"]
        if rec["status_from"]:
            assert L.verify_effective_date(rec["status_from"], rec["source"]["status"]["quote"])


# --- item 3: the sources block ---------------------------------------------------------------------------------------------

CURRENCY = {"currency": {
    "Legge Inventata A 2026": {"text_as_of": "2026-06-09", "status": "vigente"},
    "Legge Inventata B 2026": {"text_as_of": "", "loaded_on": "2026-05-02", "status": ""},
    "Legge Inventata C 2026": {"text_as_of": "2026-01-15", "status": "sostituita", "status_from": "2028-01-01",
                               "replaced_by": "D.Lgs. 3 marzo 2026, n. 9", "replaced_by_document": "Legge Inventata D 2026"},
    "Legge Inventata E 2026": {"status": "abrogata"}}}


@pytest.fixture
def currency(monkeypatch):
    monkeypatch.setitem(L._DATA, "expected", CURRENCY)
    monkeypatch.setattr(L, "_label", lambda name: name)


def test_each_law_s_date_line(currency):
    t = L.texts()
    assert L.law_lines("Legge Inventata A 2026") == [t["as_of"].format(law="Legge Inventata A 2026", date="09/06/2026")]
    assert L.law_lines("Legge Inventata B 2026") == [t["loaded_on"].format(law="Legge Inventata B 2026",
                                                                           date="02/05/2026")]
    assert L.law_lines("Legge Inventata Z 2026") == [t["no_date"].format(law="Legge Inventata Z 2026")]
    assert "caricato il" in t["loaded_on"] and "aggiornato al" in t["as_of"]


def test_a_replaced_law_gets_one_warning_naming_the_loaded_replacement(currency):
    t = L.texts()
    import datetime as dt       # 79.19.40.13 (item 1): from the date on -- before it, the warning says what is coming
    date, warning = L.law_lines("Legge Inventata C 2026", ["Legge Inventata D 2026"], dt.date(2028, 6, 1))
    assert warning == (t["warning"].format(law="Legge Inventata C 2026", status="sostituita")
                       + t["warning_from"].format(date="01/01/2028")
                       + t["warning_by"].format(law="D.Lgs. 3 marzo 2026, n. 9")
                       + t["warning_loaded"].format(document="Legge Inventata D") + t["end"])
    _, not_loaded = L.law_lines("Legge Inventata C 2026", ["Legge Inventata A 2026"], dt.date(2028, 6, 1))
    assert "«Legge Inventata D»" not in not_loaded and "D.Lgs. 3 marzo 2026, n. 9" in not_loaded
    _, bare = L.law_lines("Legge Inventata E 2026")
    assert bare == t["warning"].format(law="Legge Inventata E 2026", status="abrogata") + t["end"]


def test_the_block_lists_each_law_once_in_order(currency):
    log = {}
    block = L.sources_block(["Legge Inventata C 2026", "Legge Inventata A 2026", "Legge Inventata C 2026"],
                            ["Legge Inventata D 2026"], log)
    lines = block.split("\n")
    assert lines[0] == L.texts()["title"] and len(lines) == 4 and all(x.startswith("- ") for x in lines[1:])
    assert lines[1].startswith("- Legge Inventata C 2026: ") and lines[3].startswith("- Legge Inventata A 2026: ")
    assert log["warnings"] == ["Legge Inventata C 2026"] and log["status"].startswith("bozza")
    assert L.sources_block([]) == ""


def test_labels_are_read_as_documents_by_row_name_or_sigla():
    rows = [{"_article": flow._parse_label("951 Legge Inventata A 2026"), "d": {"name": "Legge Inventata A 2026"}}]
    names = ["Codice Civile 2026", "Legge Inventata A 2026", "Legge Inventata C 2026"]
    got = L.documents_of(["951 Legge Inventata A 2026", "952 Legge Inventata C 2026 co. 2", "953 c.c.",
                          "954 Legge Mai Caricata", "955 Legge Inventata A 2026"], rows, names)
    assert got == ["Legge Inventata A 2026", "Legge Inventata C 2026", "Codice Civile 2026"]


def test_the_printed_name_drops_the_loading_year():
    assert L._label("Legge Inventata A 2026") == "Legge Inventata A"
    assert L._label("Legge inventata EDIZIONE 2023") == "Legge inventata"


def test_the_flag_is_off_by_default_and_counted():
    import conftest
    assert not L.enabled() and L.FLAG == "SOURCES_CURRENCY" and "SOURCES_CURRENCY" in conftest.FLAGS
    assert L.block_for(["951 Legge Inventata A 2026"]) == ""


def _opinion_on(monkeypatch, label="951 Legge Inventata C 2026"):
    monkeypatch.setattr(flow, "step_aside_answer", lambda st, draft, rows, case, rendered: draft)
    s = {"intake": {"rito": "civile"}, "frame_matters": [{"matter": "civile"}],
         "analysis_step": {"status": "ok", "analysis": {"linea_principale": {"articolo": label, "tesi": "x"},
                                                        "linee_subordinate": [], "linea_difensiva": None}},
         "opinion_writer": {"articles": [label], "text": f"La pretesa è fondata (art. {label})."}}
    return s, flow.opinion_answer(s, "", [], "Un caso inventato.", "")


def test_the_opinion_ends_with_the_block_only_with_the_flag(monkeypatch, currency):
    _names(monkeypatch, ["Legge Inventata C 2026", "Legge Inventata D 2026"])
    s, plain = _opinion_on(monkeypatch)
    assert "sources_block" not in s and L.texts()["title"] not in plain
    monkeypatch.setenv(L.FLAG, "true")
    s, text = _opinion_on(monkeypatch)
    assert text.endswith(s["sources_block"]) and s["sources_block"].startswith(L.texts()["title"])
    assert "«Legge Inventata D»" in s["sources_block"] and text.count(L.texts()["title"]) == 1


def test_with_opinion_note_the_block_comes_after_the_closing_line(monkeypatch, currency):
    _names(monkeypatch, ["Legge Inventata C 2026"])
    monkeypatch.setenv(L.FLAG, "true")
    monkeypatch.setenv(N.FLAG, "true")
    s, text = _opinion_on(monkeypatch)
    parts = text.split("\n\n")
    assert parts[-1] == s["sources_block"] and parts[-2].startswith("È possibile chiedere di approfondire")


def test_a_failed_block_leaves_the_opinion_as_it_is(monkeypatch, currency):
    monkeypatch.setenv(L.FLAG, "true")

    def broken(*a, **k):
        raise RuntimeError("no data")
    monkeypatch.setattr(L, "block_for", broken)
    s, text = _opinion_on(monkeypatch)
    assert text == "La pretesa è fondata (art. 951 Legge Inventata C 2026)." and "sources_block" not in s


def _followup_state():
    from test_v79_19_40_followup import RENDERED, _state as base_state, _texts as base_texts
    s = base_state()
    F.build(s, base_texts(), RENDERED)
    F.settle_side(s, lambda st: "attore")
    return s


def test_a_follow_up_answer_ends_with_the_block_of_its_material(monkeypatch):
    monkeypatch.setitem(L._DATA, "expected", {"currency": {"Codice Civile 2026": {"text_as_of": "2026-06-09",
                                                                                  "status": "vigente"}}})
    _names(monkeypatch, ["Codice Civile 2026"])
    write = lambda messages, max_tokens: "Lo scioglimento richiede l'inidoneità all'uso (art. 903 c.c.)."
    plain = F.turn("Approfondisci l'art. 903 c.c.", _followup_state(), select_call=None, write_call=write)
    assert L.texts()["title"] not in plain["answer"] and plain["log"]["sources_block"] == {}
    monkeypatch.setenv(L.FLAG, "true")
    got = F.turn("Approfondisci l'art. 903 c.c.", _followup_state(), select_call=None, write_call=write)
    block = got["answer"].split("\n\n")[-1]
    assert block == L.texts()["title"] + "\n- " + L.texts()["as_of"].format(law=L._label("Codice Civile 2026"),
                                                                             date="09/06/2026")
    assert got["log"]["sources_block"]["laws"] == ["Codice Civile 2026"]


def test_the_texts_are_drafts_for_the_lawyer_and_in_the_copy_review():
    t = L.texts()
    assert t["status"] == "bozza — da approvare dall'avvocato"
    d = O.data()["limits"]
    assert d["status"] == "bozza — da approvare dall'avvocato" and "{materia}" in d["block"]
    import copy_export
    rows = {k: x for k, x, _ in copy_export.data_rows()}
    assert rows["data/sources_block.title"] == t["title"] and rows["data/sources_block.warning"] == t["warning"]
    assert rows["data/out_of_corpus_matters.limits.block"] == d["block"]
    assert rows["data/out_of_corpus_matters.matters.tributario"] == "tributaria"
    assert not any("statutes_only" in k for k in rows)


# --- item 4: the health check -----------------------------------------------------------------------------------------------

def test_the_currency_gaps_and_the_documents_that_are_no_statute():
    names = ["Legge Inventata A 2026", "Legge Inventata B 2026", "Legge Inventata F 2026", CIRCULAR]
    gaps = H.currency_gaps(names, CURRENCY["currency"] | {"Legge Inventata F 2026": {"text_as_of": "", "status": ""}})
    assert gaps["no_record"] == [] and gaps["no_text_as_of"] == ["Legge Inventata F 2026"]
    assert gaps["loaded_on_only"] == ["Legge Inventata B 2026"]
    assert gaps["no_status"] == ["Legge Inventata B 2026", "Legge Inventata F 2026"]
    assert gaps["not_statutes"] == {CIRCULAR: "circular"} and gaps["not_vigente"] == []


def test_the_matters_their_laws_and_the_refused_ones():
    got = H.matters_report(["Codice Civile 2026", TAX_LAW, CIRCULAR])
    assert got["laws"] == {"tributario": [TAX_LAW], "fallimentare": []}
    assert got["refused"] == ["fallimentare"] and got["forced"] == []
    text = H.matters_text(H.currency_gaps([TAX_LAW, CIRCULAR], {}), got,
                          {"tributario": O.readiness("tributario", [TAX_LAW], {TAX_LAW: 0}, 0)})
    assert "refused now: fallimentare" in text and "- fallimentare: 0 primary laws loaded -- refused" in text
    assert f"- {CIRCULAR} (circular)" in text and "readiness tributario: missing rite, time_limits, rulings" in text


def test_a_completeness_result_is_matched_by_its_file_name():
    results = [{"pdf": "legge-inventata-a-2026-DEF pdf.pdf", "missing": ["951", "952"]},
               {"pdf": "legge-inventata-b.pdf", "missing": []}]
    files = {"Legge Inventata A 2026": "legge-inventata-a-2026-DEF.pdf", "Legge Inventata B 2026": "legge-inventata-b.pdf",
             "Legge Inventata C 2026": "altro.pdf"}
    assert H.completeness_of(results, files) == {"Legge Inventata A 2026": 2, "Legge Inventata B 2026": 0,
                                                 "Legge Inventata C 2026": None}


def test_the_records_go_into_the_data_file_on_request(tmp_path):
    target = tmp_path / "matters.json"
    target.write_text(json.dumps({"matters": {"tributario": "tributaria"}, "readiness": {}}), encoding="utf-8")
    src = tmp_path / "readiness.json"
    rec = O.readiness("tributario", [TAX_LAW], {TAX_LAW: 0}, 0, "2026-12-10")
    src.write_text(json.dumps({"readiness": {"tributario": rec}}), encoding="utf-8")
    assert H.apply_readiness(str(src), target) == 0
    got = json.loads(target.read_text(encoding="utf-8"))
    assert got["readiness"]["tributario"]["missing"] == rec["missing"] and got["matters"] == {"tributario": "tributaria"}
