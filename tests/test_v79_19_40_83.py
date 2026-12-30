"""79.19.40.83: REPEAL_READ (1), the law table (2, 3; data, and LAW_TABLE_FETCH), the short instruction's marks (4),
CARD_WORDING (5), RUBRICA_CLEAN (6), CITATIONS_FROM_BODY (7), the brief's text (8). Each switch off by default.
Invented articles (9100+ c.c., 9200+ c.p., 9300+ c.p.c., 9400+ c.p.p.), invented acts, names and facts only; no
model, no graph, no network.
"""
import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

import test_v79_19_40_76 as T76  # noqa: E402
from src.rag import article_text as AT, citations_from_body as CB, corpus_laws as CLW  # noqa: E402
from src.rag import defensive_generation as dg, interactive_flow as flow, issue_spotting as IS  # noqa: E402
from src.rag import line_choice as LC, line_options as LO, opinion_note as ON, opinion_writer as O  # noqa: E402
from src.rag import plan_questions as PQ, repeal_read as RR, rubrica_clean as RC, verbose_logger  # noqa: E402

on, _paused, _call = T76.on, T76._paused, T76._call       # the .76 fixtures: the paused answer with two lines


@pytest.fixture
def logs(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: got.append((event, data)))
    return got


def _on(monkeypatch, *flags):
    for f in flags:
        monkeypatch.setenv(f, "true")


# --- 1. REPEAL_READ ------------------------------------------------------------------------------------------------------

OLD = ("Chiunque, essendo tenuto per legge alla custodia di una cosa altrui, la sottrae o la disperde in modo da "
       "cagionare un danno al proprietario, è punito con la reclusione da sei mesi a tre anni e con la multa fino a "
       "mille euro.")                                                           # an invented offence
LIVE = ("Il custode che restituisce la cosa prima della sentenza non è punibile se il danno è stato interamente "
        "riparato e il proprietario ha dichiarato di non avere altro da pretendere entro il termine fissato.")
ACTS = ("dall'art. 3, comma 1, lett. b), L. 9 marzo 2091, n. 47, a decorrere dal 1° aprile 2091",
        "dalla L. 9 marzo 2091, n. 47", "dal D.Lgs. 10 ottobre 2092, n. 149", "dal D.P.R. 3 novembre 2093, n. 396",
        "dall'art. 89, L. n. 354/2091",
        "dall'art. 2, D.L. 4 luglio 2094, n. 12, convertito, con modificazioni, dalla L. 2 agosto 2094, n. 30")
FORMS = ("(1) Articolo abrogato {act}.", "(1) Articolo soppresso {act}.",
         "(1) L’articolo che recitava: “Custodia infedele. {old}” è stato abrogato {act}.",
         "(1) L’articolo: “Custodia infedele. {old}” è stato abrogato {act}.",
         "(1) L’art. che recitava: \"Custodia infedele. {old}\" È stato abrogato {act}.")
# the 130 of Antonelo's list, by the shape of the text read and where the note is: 109 stored and removed (58 the old
# text in brackets, 51 none: 26 a stub, 25 the old words), 21 said in the text read (18 a note, 2 none, 1 brackets)
SHAPES = ([("brackets", "stored")] * 58 + [("stub", "stored")] * 26 + [("old", "stored")] * 25
          + [("note", "said")] * 18 + [("old", "said")] * 2 + [("brackets", "said")] * 1)


def _row(name, text):
    return {"d": {}, "s": {"name": name, "plain_text": text, "titolo_articolo": None}, "next": None}


def _sections(n, shape, how, note):
    if how == "stored":         # the text read without the note; the note in another Section of the article
        read = {"brackets": f"[{OLD}]", "stub": "(…) (1)", "old": f"Custodia infedele (1).\n{OLD}"}[shape]
        return [_row(n, read), _row(f"{n}_2", f"{read}\n{note}")]
    read = {"brackets": f"[{OLD}]\n{note}", "note": note, "old": f"Custodia infedele (1).\n{OLD}\n{note}"}[shape]
    return [_row(n, read)]


def _the_130():
    out = []
    for i, (shape, how) in enumerate(SHAPES):
        n = f"92{i:02d}" if i < 100 else f"92{i - 100:02d}-bis"
        act = ACTS[i % len(ACTS)]
        note = FORMS[(i // len(ACTS)) % len(FORMS)].format(act=act, old=OLD)
        out.append((n, shape, how, act, _sections(n, shape, how, note)))
    return out


def _read(n, sections):
    got = AT.article_rows(n, sections)
    return got[0] if got else None


def test_the_130_read_as_repealed_with_the_act_as_stored(monkeypatch):
    articles = _the_130()
    assert len(articles) == 130
    off = [n for n, shape, how, _, secs in articles if not AT.row_abrogated(_read(n, secs))]
    assert {n for n, shape, _, _, _ in articles if shape in ("brackets", "old")} <= set(off)     # today: live
    _on(monkeypatch, "REPEAL_READ")
    for n, shape, how, act, secs in articles:
        row = _read(n, secs)
        assert AT.row_abrogated(row), (n, shape, how)
        note = AT.row_repeal_note(row)
        assert act.split(", a decorrere")[0].replace("’", "'") in note.replace("’", "'"), (n, note)
        if "decorrere" in act:
            assert "a decorrere dal 1° aprile 2091" in note


def test_a_whole_note_counts_whatever_its_marker():
    text = f"Custodia infedele (2).\n{OLD}\n(1) Comma così modificato dalla L. 9 marzo 2091, n. 47.\n" \
           f"(2) Articolo abrogato dal D.Lgs. 10 ottobre 2092, n. 149."
    os.environ["REPEAL_READ"] = "true"
    try:
        assert AT.is_abrogated(text)
        assert AT.repeal_note(text).startswith("abrogato dal D.Lgs. 10 ottobre 2092, n. 149")
    finally:
        del os.environ["REPEAL_READ"]


@pytest.mark.parametrize("note", [
    "(1) Comma abrogato dall'art. 3, comma 1, L. 9 marzo 2091, n. 47.",
    "(1) Articolo abrogato, limitatamente al secondo comma, dall'art. 3, L. 9 marzo 2091, n. 47.",
    "(1) Il secondo comma è stato abrogato dal D.Lgs. 10 ottobre 2092, n. 149.",
    "(1) Le parole «e con la multa» sono state soppresse dall'art. 2, L. 9 marzo 2091, n. 47.",
    "(1) Articolo abrogato nella parte in cui prevede la multa dall'art. 2, L. 9 marzo 2091, n. 47.",
    "(1) Articolo così modificato dall'art. 2, L. 9 marzo 2091, n. 47; il terzo comma è stato abrogato.",
])
def test_a_part_repeal_leaves_the_article_live(monkeypatch, note):
    _on(monkeypatch, "REPEAL_READ")
    for secs in ([_row("9250", f"Custodia infedele (1).\n{OLD}\n{note}")],
                 [_row("9250", f"Custodia infedele (1).\n{OLD}"), _row("9250_2", f"Custodia infedele (1).\n{OLD}\n{note}")]):
        assert not AT.row_abrogated(_read("9250", secs)), note


def test_a_neighbour_s_note_is_not_the_article_s(monkeypatch):
    _on(monkeypatch, "REPEAL_READ")
    note = "(1) Articolo abrogato dalla L. 9 marzo 2091, n. 47."
    secs = [_row("9251", f"Custodia restituita.\n{LIVE}"),
            _row("9251_2", f"[{OLD}]\n{note}\nArt. 9251. Custodia restituita.\n{LIVE}")]
    assert not AT.row_abrogated(_read("9251", secs))
    cut = [_row("9252", f"Custodia restituita.\n{LIVE}"), _row("9252_2", f"{LIVE}\nCAPO II - DELLE CUSTODIE\n{note}")]
    assert not AT.row_abrogated(_read("9252", cut))


def test_off_nothing_is_read_again():
    assert not AT.repeal_read()
    secs = _sections("9253", "brackets", "stored", "(1) Articolo abrogato dalla L. 9 marzo 2091, n. 47.")
    row = _read("9253", secs)
    assert not AT.row_abrogated(row) and AT.REPEAL_STORED_KEY not in row["s"]


def _repealed_row(n="9260 c.p."):
    secs = _sections(n.split()[0], "brackets", "stored", f"(1) Articolo abrogato {ACTS[0]}.")
    row = _read(n.split()[0], secs)
    return {**row, "_article": flow._parse_label(n)}


def test_the_charge_reaches_the_writer_marked_repealed(monkeypatch, logs):
    _on(monkeypatch, "REPEAL_READ")
    row = _repealed_row()
    monkeypatch.setattr(flow, "stated_charges", lambda st: ["9260 c.p."])
    out = RR.writer_texts({}, [{"label": "9100 c.c.", "text": "Testo.", "chars": 6}], [row])
    added = out[-1]
    assert added["label"] == "9260 c.p." and added["repealed"] and added["text"].startswith("[Chiunque")
    assert added["status"] == "ABROGATO — Articolo abrogato " + ACTS[0] + "."
    block = O.article_block(added)
    assert f"{O.STATUS_LEAD}: ABROGATO — Articolo abrogato {ACTS[0]}." in block
    assert block.index("ABROGATO") < block.index("[Chiunque")
    assert [d for e, d in logs if e == RR.EVENT] == [{"articles": [{"article": "9260 c.p.", "why": "charge",
                                                                    "how": "added"}]}]
    assert out[0] == {"label": "9100 c.c.", "text": "Testo.", "chars": 6}      # the rest of the material as it was


def test_the_chosen_line_kept_as_given_and_marked(monkeypatch):
    _on(monkeypatch, "REPEAL_READ")
    row = _repealed_row()
    monkeypatch.setattr(flow, "stated_charges", lambda st: [])
    monkeypatch.setattr(LC, "chosen", lambda st: {"articles": ["9260 c.p."]})
    given = [{"label": "9260 c.p.", "text": "[Chiunque …]", "chars": 12, "status": "grado 3"}]
    out = RR.writer_texts({}, given, [row])
    assert out[0]["text"] == "[Chiunque …]" and out[0]["status"].startswith("ABROGATO — Articolo abrogato")


def test_off_or_a_live_article_the_writer_texts_as_given(monkeypatch):
    texts = [{"label": "9100 c.c.", "text": "Testo.", "chars": 6}]
    monkeypatch.setattr(flow, "stated_charges", lambda st: ["9260 c.p."])
    assert RR.writer_texts({}, texts, [_repealed_row()]) is texts
    _on(monkeypatch, "REPEAL_READ")
    live = {**_read("9261", [_row("9261", f"Custodia restituita.\n{LIVE}")]), "_article": flow._parse_label("9261 c.p.")}
    monkeypatch.setattr(flow, "stated_charges", lambda st: ["9261 c.p."])
    assert RR.writer_texts({}, texts, [live]) == texts


def test_the_writer_calls_it_after_the_shelves():
    import inspect
    src = inspect.getsource(O.write)
    assert src.index("writer_shelves.shelve(") < src.index("repeal_read.writer_texts(") < src.index("system = ")


# --- 2, 3. the law table --------------------------------------------------------------------------------------------------

FIVE = ("L. 157/1992 - Protezione della fauna selvatica e prelievo venatorio",
        "D.P.R. 448/1988 - Processo penale a carico di imputati minorenni",
        "L. 312/1980 - Nuovo assetto retributivo-funzionale del personale dello Stato",
        "R.D. 773/1931 - Testo unico delle leggi di pubblica sicurezza",
        "L. 475/1925 - Repressione della falsa attribuzione di lavori altrui")
DOCS = [{"name": n} for n in ("Testo Unico sulla Sicurezza del Lavoro 2026", "Codice degli Appalti 2026",
                              "Mediazione Civile e Commerciale 2026",
                              "Mediazione civile (Decreto Legislativo n. 28/2010) Edizione 2025",
                              "Codice Penale 2026", "Codice Civile 2026")]


def _laws():
    return json.loads((ROOT / "data" / "corpus_expected.json").read_text(encoding="utf-8"))["laws"]


def test_the_table_holds_the_seven_with_their_archive_names():
    laws = _laws()
    entry = lambda key: next(v for k, v in laws.items() if k == key)        # noqa: E731
    assert entry("d.lgs. 81/2008")["archive_names"] == ["Testo Unico sulla Sicurezza del Lavoro 2026"]
    assert entry("d.lgs. 36/2023")["archive_names"] == ["Codice degli Appalti 2026"]
    assert entry("d.lgs. 28/2010")["archive_names"] == ["Mediazione Civile e Commerciale 2026",      # 2026 first
                                                        "Mediazione civile (Decreto Legislativo n. 28/2010) Edizione 2025"]
    assert [k for k, v in laws.items() if v.get("not_loaded")] == ["L. 157/1992", "d.P.R. 448/1988", "L. 312/1980",
                                                                    "R.D. 773/1931", "L. 475/1925"]
    names = [n for v in laws.values() for n in v.get("archive_names") or []]
    for n in FIVE:
        assert n in names, n


@pytest.mark.parametrize("label,law", [("26 d.lgs. 81/2008", "d.lgs. 81/2008"), ("26 D.Lgs. 81/2008", "d.lgs. 81/2008"),
                                       ("26 decreto legislativo 81/2008", "d.lgs. 81/2008"),
                                       ("49 d.lgs. 36/2023", "d.lgs. 36/2023"), ("49 D.Lgs. n. 36/2023", "d.lgs. 36/2023")])
def test_a_cited_law_reads_the_table_s_document(label, law):
    _, code = flow._parse_label(label)
    assert CLW.law_for(code) == law or "decreto legislativo" in label      # the long form: by the store's table
    got = flow.charge_store_label(label, DOCS)
    assert got["in_corpus"] is True
    assert got["store"].split(" ", 1)[1] == CLW.archive_names(law)[0]


def test_the_store_s_name_cites_as_the_law():
    assert CLW.cited_label("26 Testo Unico sulla Sicurezza del Lavoro 2026") == "26 d.lgs. 81/2008"
    assert CLW.cited_label("50 Codice degli Appalti 2026") == "50 d.lgs. 36/2023"


@pytest.mark.parametrize("name", FIVE)
def test_a_law_not_loaded_is_unresolved_and_resolves_once_loaded(name):
    law = name.split(" - ")[0]
    label = f"9 {law}"
    got = flow.charge_store_label(label, DOCS)
    # the table names four by «L.» / «D.P.R.»; «R.D.» is read once the document is loaded (by its number and year)
    assert got["in_corpus"] is False and got["store"] == (f"9 {name}" if not law.startswith("R.D.") else label)
    assert flow.charge_store_label(label, DOCS + [{"name": name}])["in_corpus"] is True


def test_a_document_with_no_sections_is_never_listed():
    import inspect
    from src.rag import doc_lookup
    assert "MATCH (d:Document)-[:CONTAINS]->(:Section)" in inspect.getsource(doc_lookup._fetch_doc_names)


def test_mediation_by_number_is_the_2026_document(monkeypatch):
    assert IS.resolve_code("d.lgs. 28/2010", DOCS)["name"] == "Mediazione Civile e Commerciale 2026"
    own = IS.resolve_code("Mediazione civile (Decreto Legislativo n. 28/2010) Edizione 2025", DOCS)
    _on(monkeypatch, "LAW_TABLE_FETCH")
    assert IS.resolve_code("Mediazione civile (Decreto Legislativo n. 28/2010) Edizione 2025", DOCS) == own
    assert IS.resolve_code("d.lgs. 28/2010", DOCS)["name"] == "Mediazione Civile e Commerciale 2026"
    assert IS.resolve_code("decreto legislativo 28/2010", DOCS)["name"] == "Mediazione Civile e Commerciale 2026"


@pytest.mark.parametrize("label", ["14 d.lgs. 28/2010", "14 D.Lgs. 28/2010", "14 decreto legislativo 28/2010",
                                   "14 d.lgs. n. 28/2010"])
def test_mediation_fetched_from_the_2026_document(label):
    from src.rag import distinction_notes as DN
    assert DN.fetch_form(label) == "14 Mediazione Civile e Commerciale 2026"       # .82: the 2025 edition
    assert flow.charge_store_label(label, DOCS)["store"] == "14 Mediazione Civile e Commerciale 2026"


def test_a_law_not_loaded_is_unresolved_for_the_notes():
    from src.rag import distinction_notes as DN
    for law in ("L. 157/1992", "d.P.R. 448/1988", "L. 312/1980", "R.D. 773/1931", "L. 475/1925"):
        assert not DN.resolved(f"9 {law}"), law
    assert DN.resolved("26 d.lgs. 81/2008") and DN.resolved("49 d.lgs. 36/2023") and DN.resolved("9100 c.c.")


def test_law_table_fetch_a_number_nothing_carries_is_unresolved(monkeypatch):
    before = IS.resolve_code("decreto legislativo 99/2099", DOCS)
    _on(monkeypatch, "LAW_TABLE_FETCH")
    assert IS.resolve_code("decreto legislativo 99/2099", DOCS) is None
    assert IS.resolve_code("L. 157/1992", DOCS) is None                  # mapped, not loaded
    assert IS.resolve_code("L. 157/1992", DOCS + [{"name": FIVE[0]}])["name"] == FIVE[0]
    assert IS.resolve_code("c.p.", DOCS)["name"] == "Codice Penale 2026"
    assert before is not None                                   # off: a document matched on its words


# --- 4. the short instruction's marks --------------------------------------------------------------------------------------

REC = {"cited": {O._key("9105 c.c.")}}


def test_short_marks_a_term_recorded_not_marked():
    s = "La querela va proposta entro tre mesi."
    text, log = O.checks(s, [], "", None)
    assert text.endswith(O.VERIFY_MARK)
    text, log = O.checks(s, [], "", None, short_marks=True)
    assert text == s and log["terms_flagged"][0]["terms"] == ["entro tre mesi"]
    assert log[O.MARKS_WITHHELD_KEY] == [{"check": "terms_flagged", "sentence": s}]


def test_short_marks_a_date_or_figure_recorded_not_marked():
    case = "Il quadro è stato consegnato il 3 marzo 2030."
    s = "Il depositario doveva restituire la cosa il 9 aprile 2031."
    on, log = O.checks(s, [], "", None, dated=case, record=REC, short_marks=True)
    assert on == s and [w["check"] for w in log[O.MARKS_WITHHELD_KEY]] == ["date_removed"]
    f = "La prescrizione del diritto è di 7 anni."
    on2, log2 = O.checks(f, [], "", None, dated=case, figures=O.figures_context("", case, case), record=REC,
                         short_marks=True)
    assert on2 == f and "figure_removed" in [w["check"] for w in log2[O.MARKS_WITHHELD_KEY]]


def test_short_marks_an_article_outside_the_material_still_marked():
    s = "Il depositario risponde ai sensi dell'art. 9199 c.c."
    off, _ = O.checks(s, ["9100 c.c."], "", None, record=REC, gentle=True)
    on, log = O.checks(s, ["9100 c.c."], "", None, record=REC, gentle=True, short_marks=True)
    assert on == off and on.endswith(O.VERIFY_MARK) and not log[O.MARKS_WITHHELD_KEY]


def test_short_marks_only_the_article_and_ruling_reasons():
    assert O.SHORT_MARKS == {"articles_removed", "ruling_sentence_removed", "ruling_clause_removed",
                             "unbounded_removed", "caselaw_removed"}


def test_the_writer_passes_short_marks_only_under_the_short_instruction():
    import inspect
    src = inspect.getsource(O.write)
    assert src.count('**({"short_marks": True} if short81 is not None else {})') == 2
    assert "text = unmarked72" in src and "text = noted71_before" in src


# --- 5. CARD_WORDING ------------------------------------------------------------------------------------------------------

def test_off_the_card_as_in_76(on, monkeypatch):
    monkeypatch.setattr(LO, "_default_call", _call(T76.GOOD))
    q = LC.offer_result(_paused(), 0.0)["interaction"]["questions"][0]
    assert q["text"] == LO.LINE_GROUP and q["choices"][0]["label"].startswith("Linea 1: art. 9100 c.c.")


def test_labels_without_linea_and_the_title_by_count(on, monkeypatch):
    _on(monkeypatch, "CARD_WORDING")
    monkeypatch.setattr(LO, "_default_call", _call("guasto"))
    st = _paused()
    q = LC.offer_result(st, 0.0)["interaction"]["questions"][0]
    assert q["text"] == "Linee su cui impostare il parere (puoi sceglierne più d'una)"
    rub = {x["id"]: x.get("rubriche") or {} for x in st[LC.KEY]["lines"]}
    for c in q["choices"]:
        assert not c["label"].startswith("Linea")
        art = c["articles"][0]
        want = f"{rub[c['id']][art]} (art. {art})" if rub[c["id"]].get(art) else f"art. {art}"
        assert c["label"] == want
        assert c["text"].startswith("Il parere esamina") and len(c["text"].split()) <= 30
    one = _paused()
    one[LC.KEY]["lines"] = one[LC.KEY]["lines"][:1]
    _, qs = LO.groups(one)
    assert qs[0]["text"] == "Linea proposta: conferma, oppure indica un'altra norma in «Altro»"


def test_the_charge_the_client_resists(on, monkeypatch):
    _on(monkeypatch, "CARD_WORDING")
    monkeypatch.setattr(LC, "stated_articles", lambda st: ["9100 c.c."])
    monkeypatch.setattr(LO, "client_name", lambda st: "Tizio Neri")
    monkeypatch.setattr(LO, "party_roles", lambda st, names: {"Tizio Neri": "convenuto"})
    _, qs = LO.groups(_paused())
    q = qs[-1] if qs[-1]["id"] == LC.QUESTION_ID else qs[0]
    assert q["text"] == "Su che cosa impostare la difesa"
    assert q["choices"][0]["label"].startswith("Pretesa da contrastare: ")
    assert q["choices"][0]["text"] == "Il parere esamina i presupposti della pretesa (art. 9100 c.c.) e le difese " \
                                      "dell'assistito."
    assert not q["choices"][1]["label"].startswith("Pretesa")
    x = {"articles": ["9200 c.p."], "rubriche": {"9200 c.p.": "Custodia infedele (1) (6)"}}
    monkeypatch.setattr(LC, "stated_articles", lambda st: ["9200 c.p."])
    monkeypatch.setattr(LO, "party_roles", lambda st, names: {"Tizio Neri": "imputato"})
    assert LO.option_label({}, x) == "Addebito da contrastare: Custodia infedele (1) (6) (art. 9200 c.p.)"
    _on(monkeypatch, "RUBRICA_CLEAN")
    assert LO.option_label({}, x) == "Addebito da contrastare: Custodia infedele (art. 9200 c.p.)"
    assert LO.fallback_text({}, x) == "Il parere esamina gli elementi dell'addebito (art. 9200 c.p.) e gli spazi di " \
                                      "difesa dell'assistito."


def test_the_stance_resiste_counts(monkeypatch):
    from src.rag import client_stance as CS
    monkeypatch.setattr(LO, "stance_picked", lambda st: CS.RESISTS)
    assert LO.client_resists({})
    monkeypatch.setattr(LO, "stance_picked", lambda st: "")
    monkeypatch.setattr(CS, "verified", lambda st: None)
    monkeypatch.setattr(LO, "client_name", lambda st: "Caia Verdi")
    monkeypatch.setattr(LO, "party_roles", lambda st, names: {"Caia Verdi": "attrice"})
    assert not LO.client_resists({})


@pytest.mark.parametrize("text,why", [
    ("Significa che il parere esamina la custodia.", LO.WHY_BARRED),
    ("Il caso si costruirebbe sulla custodia della cosa.", LO.WHY_BARRED),
    ("Come la Linea 2, il parere esamina la custodia.", LO.WHY_BARRED),
    ("Il parere esamina la custodia. Poi la restituzione.", LO.WHY_SENTENCES),
    (" ".join(["parola"] * 31), LO.WHY_LONG),
    ("Il parere esamina gli elementi del reato, le aggravanti contestate e gli spazi di difesa dell'assistito.", ""),
    ("Il parere imposta la domanda di risoluzione e il risarcimento, con i presupposti da provare.", ""),
])
def test_the_option_text_checked_in_its_new_form(text, why):
    facts = {"articoli": ["art. 9100 c.c."], "assistito": "Tizio Neri"}
    assert LO.check_option(text, facts, ["9100 c.c."], short=True) == why


def test_the_call_asks_the_new_form(on, monkeypatch):
    _on(monkeypatch, "CARD_WORDING")
    seen = []
    good = {"intro": "Ecco le impostazioni possibili.",
            "options": {"L1": "Il parere esamina la custodia del quadro e la perdita lamentata.",
                        "L2": "Significa che il parere esamina la restituzione."}}
    monkeypatch.setattr(LO, "_default_call", _call(good, seen))
    q = LC.offer_result(_paused(), 0.0)["interaction"]["questions"][0]
    assert seen[0][0][0].content.startswith(LO.PROMPT_83)
    assert q["choices"][0]["text"] == good["options"]["L1"] and q["choices"][0]["worded"]
    assert q["choices"][1]["text"].startswith("Il parere esamina l'applicazione dell'art. ")


REQUEST = "Mi scrive la madre del ragazzo, per capire che iniziative possono essere prese nei suoi confronti."


def test_a_request_on_what_can_be_done_to_the_client_offers_the_measures(on, monkeypatch):
    monkeypatch.setattr(PQ, "request_questions", lambda st: [{"question": REQUEST, "parts": [REQUEST]}])
    st = _paused()
    st["records"]["9400 c.p.p."] = {"grade": 1, "issue": "arresto obbligatorio in flagranza"}
    assert LO.procedural_topics(st) == []                       # today: a grade 1 record, no topic for arrest
    _on(monkeypatch, "CARD_WORDING")
    assert LO.asks_risk(st)
    assert LO.procedural_topics(st) == [{"id": "misure_persona", "title": "Arresto, fermo e misure cautelari",
                                         "articles": ["9400 c.p.p."]}]


def test_a_risk_request_with_a_measures_part_still_offers_the_group(on, monkeypatch):
    _on(monkeypatch, "CARD_WORDING")
    ask = "Che cosa rischia Tizio Neri? Sono possibili misure cautelari?"
    monkeypatch.setattr(PQ, "request_questions", lambda st: [{"question": ask, "parts": [ask]}])
    st = _paused()
    st["records"]["9401 c.p.p."] = {"grade": 3, "issue": "custodia cautelare in carcere"}
    assert [t["id"] for t in LO.procedural_topics(st)] == ["misure_persona"]
    monkeypatch.setattr(PQ, "request_questions", lambda st: [{"question": "q", "parts": ["entro quale termine "
                                                                                       "proporre appello"]}])
    assert LO.procedural_topics(st) == []                       # no risk asked: as today


# --- 6. RUBRICA_CLEAN -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw,shown", [
    ("((43) (45))", ""), ("Estorsione (1) (6) (7)", "Estorsione"), ("Annullamento d'ufficio[156]", "Annullamento d'ufficio"),
    ("Comunicazione di avvio del procedimento[34] [35]", "Comunicazione di avvio del procedimento"),
    ("((L commi 3 e 4 - R commi 1, 2, 5, 6 e 7) Interventi subordinati a segnalazione",
     "Interventi subordinati a segnalazione"),
    ("((Custodia infedele))", "Custodia infedele"), ("Misure (cautelari) personali", "Misure (cautelari) personali"),
])
def test_a_rubrica_without_its_note_numbers(raw, shown):
    assert RC.clean(raw) == shown


def test_off_the_rubrica_as_stored(monkeypatch):
    assert RC.shown("Estorsione (1) (6) (7)") == "Estorsione (1) (6) (7)"
    assert LC.short_label(["9200 c.p."], {"9200 c.p.": "((43) (45))"}) == "art. 9200 c.p. (((43) (45)))"
    _on(monkeypatch, "RUBRICA_CLEAN")
    assert LC.short_label(["9200 c.p."], {"9200 c.p.": "((43) (45))"}) == "art. 9200 c.p."
    assert LC.line_text(["9200 c.p.", "9201 c.p."], {"9200 c.p.": "Estorsione (1) (6)", "9201 c.p.": "[3]"}) == \
        "gli artt. 9200 c.p. (Estorsione) e 9201 c.p."


def test_the_istituti_and_the_closing_line(monkeypatch):
    st = {"records": {"9200 c.p.": {"rubrica": "Estorsione (1) (6) (7)"}, "9201 c.p.": {"rubrica": "((43) (45))"}},
          "rows": []}
    assert "- Estorsione (1) (6) (7) (art. 9200 c.p.)" in O.opening_by_code(st, [])
    _on(monkeypatch, "RUBRICA_CLEAN")
    block = O.opening_by_code(st, [])
    assert "- Estorsione (art. 9200 c.p.)" in block and "- art. 9201 c.p." in block and "()" not in block
    assert ON.names(st, ["9200 c.p.", "9201 c.p."]) == {"9200 c.p.": "Estorsione", "9201 c.p.": ""}
    text = "## Istituti in gioco\n\n- Estorsione (1) (6) (art. 9200 c.p.)\n- ((Custodia)) (art. 9201 c.p.)\n\n## Altro\n\n(1) resta."
    assert RC.section_lines(text, O.OPENING_TITLE) == ("## Istituti in gioco\n\n- Estorsione (art. 9200 c.p.)\n"
                                                       "- Custodia (art. 9201 c.p.)\n\n## Altro\n\n(1) resta.")


# --- 7. CITATIONS_FROM_BODY ------------------------------------------------------------------------------------------------

def _art_row(label, text="Testo dell'articolo."):
    return {"_article": flow._parse_label(label), "s": {"name": label.split()[0], "plain_text": text,
                                                         "titolo_articolo": "Rubrica"}, "d": {"name": "Codice Penale 2026"}}


DRAFT = "La pena è aumentata per l'aggravante (art. 9261 c.p.) e il fatto integra l'art. 9209-bis c.p."


def _state():
    return {"opinion_writer": {"text": DRAFT, "texts": [{"label": "9209-bis c.p.", "chars": 20},
                                                         {"label": "9261 c.p.", "chars": 20},
                                                         {"label": "9262 c.p.", "chars": 0}]}}


def test_off_only_the_answer_s_rows_are_candidates():
    rows = CB.candidates(_state(), [_art_row("9209-bis c.p.")], [_art_row("9261 c.p.")])
    kept = dg._draft_sources(DRAFT, rows, [], [])
    assert {flow._label(flow._key(r["_article"])) for r in kept} == {"9209-bis c.p."}


def test_on_a_body_cited_article_the_writer_had_is_returned(monkeypatch, logs):
    _on(monkeypatch, "CITATIONS_FROM_BODY")
    st = _state()
    st["opinion_writer"][CB.ROWS_KEY] = [_art_row("9262 c.p.")]
    rows = CB.candidates(st, [_art_row("9209-bis c.p.")], [_art_row("9261 c.p.")])
    assert CB.ROWS_KEY not in st["opinion_writer"]
    kept = dg._draft_sources(DRAFT, rows, [], [])
    assert {flow._label(flow._key(r["_article"])) for r in kept} == {"9209-bis c.p.", "9261 c.p."}
    assert [d for e, d in logs if e == CB.EVENT] == [{"given": 2, "added": ["9261 c.p."]}]


def test_the_writer_keeps_only_the_rows_beyond_the_answer_s(monkeypatch):
    _on(monkeypatch, "CITATIONS_FROM_BODY")
    out = {"text": "Parere."}
    texts = [{"label": "9261 c.p.", "text": "x"}, {"label": "9263 c.p.", "text": "y"}]
    CB.keep(out, texts, [_art_row("9261 c.p.")], [_art_row("9261 c.p."), _art_row("9263 c.p."), _art_row("9264 c.p.")])
    assert [flow._label(flow._key(r["_article"])) for r in out[CB.ROWS_KEY]] == ["9263 c.p."]
    empty = {"text": ""}
    CB.keep(empty, texts, [], [_art_row("9263 c.p.")])
    assert CB.ROWS_KEY not in empty


def test_opinion_only_takes_the_candidates():
    import inspect
    src = inspect.getsource(flow.opinion_only)
    assert src.index("citations_from_body.candidates(") < src.index("dg._draft_sources(")


# --- 8. the brief's text ---------------------------------------------------------------------------------------------------

def test_the_brief_holds_the_text_given():
    text = (ROOT / "data" / "writer_brief.txt").read_text(encoding="utf-8")
    lines = text.rstrip("\n").split("\n")
    assert len(lines) == 9 and text.endswith("\n")
    assert lines[1] == "Scrivi la scheda in questo formato, senza altro testo, in non più di 400 parole:"
    assert lines[5].startswith("FATTI CHE LA LEGGE QUALIFICA: rileggi il caso frase per frase. Per ogni fatto che la "
                               "legge tratta come aggravante, attenuante, causa di non punibilità o condizione di "
                               "procedibilità (il rapporto tra le persone, anche passato; l'età;")
    assert lines[5].endswith("Se nessun testo lo prevede, non scrivere nulla.")
    assert lines[6] == ("MISURE E CONSEGUENZE: se la richiesta chiede che cosa rischia l'assistito o quali iniziative "
                        "possono essere prese nei suoi confronti, indica gli articoli dei testi forniti su arresto, "
                        "misure cautelari, pene accessorie ed effetti della condanna.")
    assert lines[4] == ("NORME DECISIVE: da tre a cinque articoli tra quelli forniti, con il comma, ciascuno con una "
                        "frase sul perché decide il caso. Includi, se c'è, la norma che gioca contro l'assistito o che "
                        "limita la linea dell'avvocato. Non indicare articoli che non sono nei testi forniti.")


# --- the copy ----------------------------------------------------------------------------------------------------------------

def test_every_new_string_has_its_copy_row():
    rows = (ROOT / "scripts" / "copy_export.py").read_text(encoding="utf-8")
    for module, names in (("repeal_read", ("STATUS", "NOTE_NONE")), ("opinion_writer", ("OPENING_ITEM_BARE",)),
                          ("line_options", ("OPTION_LABEL", "OPTION_JOIN", "CHARGE_LABEL", "CLAIM_LABEL",
                                            "DEFENCE_GROUP", "LINE_GROUP_83", "LINE_GROUP_MANY", "LINE_GROUP_ONE",
                                            "FALLBACK_LINE", "FALLBACK_CHARGE", "FALLBACK_CLAIM", "FALLBACK_ONE_ART",
                                            "FALLBACK_MANY_ART", "FACT_AGAINST", "PROMPT_83", "BARRED_83_RE",
                                            "WHY_SENTENCES", "RISK_RE", "MEASURES_TOPIC"))):
        for name in names:
            assert f'("{module}", "{name}"' in rows, (module, name)
