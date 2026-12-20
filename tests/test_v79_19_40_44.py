"""79.19.40.44 -- three repairs and one tool. Part 1 (FRAME_BY_NUMBERS): the charge fetch resolves a special law to the
corpus's own text through the alias the labels use (the fetch asked the graph for the law as written, and nothing
carries that name), «che il corpus non contiene» only for a text the corpus lacks, a verified charge fixes the line read
or not, charge_fetch logged under its own name. Part 2: the charge's number check reads the act's date and number and
the article's parts as no article. Part 3 (ROLE_BY_NUMBERS): the kinds defined, the role by the rito's rules, the
family never moved, an empty reply asked again, the method by the family. Part 4: scripts/smoke_corpus.py. Part 5: the
writer's talk about its instructions removed; «Nel caso:» never quotes the request. Synthetic fixtures only: invented
names (Alfa, Beta, Caio, Mevio, Tizio), invented facts, no real matter, no model, no graph.
"""

import json
import os
import subprocess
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

from src.rag import analysis_step as A  # noqa: E402
from src.rag import article_text  # noqa: E402
from src.rag import case_frame as CF  # noqa: E402
from src.rag import defensive_generation as dg  # noqa: E402
from src.rag import fit_feed as FF  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import lawyer_method as LM  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import render_computed as RC  # noqa: E402
from src.rag import request_blueprint as RB  # noqa: E402
from src.rag import verbose_logger  # noqa: E402


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


def _events(logged, name):
    return [d for e, d in logged if e == name]


# --- Part 1: the charge fetch finds what the corpus holds ------------------------------------------------------------------
# The store keys a special law's rows by its document's name; data/special_laws.json's entry for the crisis code (its
# aliases «14/2019», «codice della crisi», «ccii») names the archive document. Synthetic texts for its articles.

LAW = "d.lgs. 14/2019"
A322, A323 = f"322 {LAW}", f"323 {LAW}"
DOC = "Codice della crisi d'impresa e dell'insolvenza 2026"
DOCS = [{"id": "dc", "name": DOC}, {"id": "dp", "name": "Codice Penale 2026"}]
TEXTS = {"322": "È punito con la reclusione da tre a dieci anni l'imprenditore che ha distratto i beni.",
         "323": "È punito con la reclusione da sei mesi a due anni l'imprenditore che ha aggravato il dissesto."}


def _graph(monkeypatch, held=("322", "323"), asked=None):
    """The graph as the fetch reads it: the real resolution (dg._fetch_any: issue_spotting.resolve_code on the
    documents' names), article_text.fetch_many answering by (document id, number) for the numbers it holds."""
    def fetch_many(session, items, store=None):
        if asked is not None:
            asked.extend(items)
        return {(d, n): ([{"s": {"name": n, "titolo_articolo": f"Rubrica {n}", "plain_text": TEXTS[n]},
                           "d": {"id": d, "name": DOC}}] if d == "dc" and n in held else []) for d, n in items}
    monkeypatch.setattr(article_text, "fetch_many", fetch_many)
    monkeypatch.setattr(dg, "_fetch_articles", lambda session, refs, store=None: [])
    return lambda refs: dg._fetch_any(None, DOCS, list(refs))


@pytest.fixture
def charged(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")
    monkeypatch.setenv("FRAME_BY_NUMBERS", "true")
    monkeypatch.setattr(CF, "held", lambda holder: {"frame": {}})
    monkeypatch.setattr(CF, "charges", lambda holder: [A322, A323])


def _state(rows=()):
    return {"rows": [flow._compact_row(r) for r in rows], "records": {}, "retrieved": [],
            "posture": {"rito": "penale", "role": "imputato"}}


def test_part1_the_law_resolves_to_the_corpus_text_through_the_labels_alias():
    got = flow.charge_store_label(A322, DOCS)
    assert got["store"] == f"322 {DOC}" and got["document"] == DOC and got["in_corpus"] is True and got["alias"]
    for spelled in ("322 codice della crisi", "322 CCII", "322 dlgs14/2019"):
        assert flow.charge_store_label(spelled, DOCS)["document"] == DOC
    assert flow.charge_store_label("640 c.p.", DOCS)["store"] == "640 c.p."         # a main code: as written
    assert flow.charge_store_label(A322, [DOCS[1]])["in_corpus"] is False          # the text not loaded


def test_part1_the_fetch_reads_both_articles_from_the_real_store_shape(charged, monkeypatch, logged):
    asked = []
    state = _state()
    got = flow.charge_fetch(state, fetch=_graph(monkeypatch, asked=asked), documents=lambda: DOCS)
    assert ("dc", "322") in asked and ("dc", "323") in asked
    assert got["charged"] == [f"322 {DOC}", f"323 {DOC}"] and got["missing"] == []
    assert flow.frame_charged(state) == got["charge"] == got["charged"]
    assert state["charge_aliases"] == {A322: f"322 {DOC}", A323: f"323 {DOC}"}
    assert _events(logged, "charge_fetch") == [got]                    # its own name, as frame_call and line_step


def test_part1_a_row_search_already_returned_is_used(charged, monkeypatch):
    found = {"_article": ("323", DOC), "s": {"name": "323", "plain_text": TEXTS["323"]}, "d": {"id": "dc", "name": DOC}}
    asked = []
    state = _state([found])
    got = flow.charge_fetch(state, fetch=_graph(monkeypatch, asked=asked), documents=lambda: DOCS)
    assert asked == [("dc", "322")]                                     # only the one search did not return
    assert got["fetched"] == [f"322 {DOC}"] and got["charged"] == [f"322 {DOC}", f"323 {DOC}"]


def test_part1_text_in_the_corpus_article_not_read_is_said_so_never_not_in_the_corpus(charged, monkeypatch):
    state = _state()
    got = flow.charge_fetch(state, fetch=_graph(monkeypatch, held=("323",)), documents=lambda: DOCS)
    assert got["missing"] == [{"article": A322, "why": flow.CHARGE_MISSING_WHY["unread"], "kind": "unread",
                               "document": DOC}]
    assert got["charge"] == [A322, f"323 {DOC}"]                        # the charge in its order, read or not
    title, line = RC.charge_missing_block({"charge_not_read": [A322]})
    assert title == RC.CHARGE_MISSING_TITLE and "che il corpus non contiene" not in line
    assert "Non è stato possibile leggere art." in line and "322" in line


def test_part1_a_text_the_corpus_lacks_is_said_not_in_the_corpus(charged, monkeypatch):
    got = flow.charge_fetch(_state(), fetch=lambda refs: [], documents=lambda: [DOCS[1]])
    assert {m["kind"] for m in got["missing"]} == {"not_in_corpus"}
    _, line = RC.charge_missing_block({"charge_missing": [A322, A323]})
    assert "che il corpus non contiene" in line and "questi articoli" in line


def test_part1_charge_fetch_is_logged_in_every_run_with_a_verified_penal_charge(charged, monkeypatch, logged):
    rows = [{"_article": (n, DOC), "s": {"name": n, "plain_text": TEXTS[n]}, "d": {"id": "dc", "name": DOC}}
            for n in ("322", "323")]
    flow.charge_fetch(_state(rows), fetch=lambda refs: pytest.fail("nothing to fetch"), documents=lambda: DOCS)
    assert len(_events(logged, "charge_fetch")) == 1                    # every article already among the rows

    def broken():
        raise RuntimeError("documenti non letti")
    got = flow.charge_fetch(_state(), fetch=lambda refs: (_ for _ in ()).throw(RuntimeError("grafo")),
                            documents=broken)
    assert {m["kind"] for m in got["missing"]} == {"fetch_failed"} and len(_events(logged, "charge_fetch")) == 2


def _accused(**over):
    inp = {"side": A.SIDE_DEFENCE, "frame": {"rito": {"valore": "penale"}}, "settled_charge": "",
           "norms": [{"article": "52 c.p.", "rubrica": "Difesa legittima", "fit": "sì"},
                     {"article": "2043 c.c.", "rubrica": "Risarcimento", "fit": "sì"}],
           "frame_charge": [A322, f"323 {DOC}"]}
    inp.update(over)
    return inp


def test_part1_a_verified_charge_fixes_the_line_when_the_step_had_no_input(logged):
    v = A.view({"status": A.NO_INPUT}, _accused())
    lead = v["analysis"]["linea_principale"]
    assert lead["articolo"] == A322 and lead["regola"] == A.FRAME_CHARGE_RULE and lead["non_letto"]
    assert _events(logged, A.CHARGE_LEAD_EVENT)[-1]["read"] is False      # never «2043 c.c.» by the search fallback


def test_part1_a_read_article_of_the_charge_leads_before_an_unread_one():
    inp = _accused(norms=[{"article": f"323 {DOC}", "rubrica": "Bancarotta semplice", "fit": ""}])
    assert A.frame_charge_line(inp)["articolo"] == f"323 {DOC}"


def test_part1_the_step_s_search_line_is_replaced_by_the_charge(logged):
    result = {"status": A.OK, "line_step": {"candidates": []},
              "analysis": {"linea_principale": {"articolo": "2043 c.c.", "stato": A.VERIFIED}, "linea_subordinata": None}}
    v = A.view(result, _accused())
    assert v["analysis"]["linea_principale"]["articolo"] == A322
    assert _events(logged, A.CHARGE_LEAD_EVENT)[-1]["replaced"] == "2043 c.c."
    kept = {**result, "analysis": {**result["analysis"], "linea_principale": {"articolo": A322}}}
    assert A.view(kept, _accused())["analysis"]["linea_principale"] == {"articolo": A322}     # the charge led: as is


def test_part1_a_claimant_s_line_is_as_before():
    assert A.frame_charge_line(_accused(side=A.SIDE_CLAIMANT)) is None
    assert A.frame_charge_line(_accused(frame_charge=[])) is None


# --- Part 2: the charge's number check -----------------------------------------------------------------------------------

@pytest.mark.parametrize("value", [
    "art. 322, co. 1, e 323 D.Lgs. 12/01/2019 n. 14",
    "artt. 322 comma 1 e 323 d.lgs. 14 del 2019",
    "322, 1° comma, e 323 del d.lgs. n. 14 del 12 gennaio 2019",
    "322 co 1 e 323 d.lgs. 12.1.2019 n. 14",
    "322 commi 1 e 2, 323 decreto legislativo 14 del 2019",
])
def test_part2_the_act_s_date_and_number_and_the_article_s_parts_are_no_article(value):
    got = CF.value_articles(value)
    assert [(a["number"], a["code"]) for a in got] == [("322", "dlgs14/2019"), ("323", "dlgs14/2019")]


def test_part2_the_check_looks_only_for_the_article_numbers_in_the_cited_sentences(monkeypatch, logged):
    monkeypatch.setenv("CASE_FRAME", "true")
    monkeypatch.setenv("FRAME_BY_NUMBERS", "true")
    text = ("Assisto Caio Tizi.\nAll'imputato Caio Tizi sono contestati i reati di cui agli artt. 322 e 323 del "
            "codice della crisi.\nQuali difese posso proporre?")
    sid = lambda start: next(s["id"] for s in CF.numbered_sentences(text) if s["text"].startswith(start))  # noqa
    reply = {"addebito_o_domanda": [{"articolo": "322, comma 1, e 323 D.Lgs. 12/01/2019 n. 14",
                                     "descrizione": "bancarotta", "frasi": [sid("All'imputato")]}],
             "parti": [{"nome": "Caio Tizi", "lato": "cliente", "ruolo_nel_fatto": "imputato",
                        "frasi": [sid("All'imputato")]}],
             "cliente": {"nome": "Caio Tizi", "frasi": [sid("Assisto")]},
             "ruolo": {"valore": "imputato/indagato", "fonte": "testo", "frasi": [sid("All'imputato")]},
             "rito": {"valore": "penale", "frasi": [sid("All'imputato")]},
             "stadio": {"valore": "sconosciuto", "frasi": []}, "istituto": None,
             "quesiti": [{"frasi": [sid("Quali")]}]}
    r = CF.read(text, call=lambda m, k: json.dumps(reply))
    charge = [d for d in _events(logged, CF.NUMBERS_EVENT) if d["field"] == "addebito_o_domanda"][-1]
    assert charge["verified"] and "numero non nelle frasi" not in charge["why"]
    assert CF.charges({"case_frame": r}) == ["322 d.lgs. 14/2019", "323 d.lgs. 14/2019"]


# --- Part 3: the role by sentence numbers ---------------------------------------------------------------------------------

@pytest.fixture
def role_on(monkeypatch):
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.setenv("ROLE_BY_NUMBERS", "true")


def _answer(monkeypatch, pick):
    """The role call answered by pick(sentences) -> [(id, kind)], each call; the messages each call was given kept."""
    seen = []

    def call(messages):
        seen.append(messages)
        lines = [x.split(" ", 1) for x in messages[1].content.split("FRASI:\n", 1)[1].split("\n") if x.strip()]
        return json.dumps({"frasi": [{"id": i, "tipo": k} for i, k in pick(dict(lines), len(seen))]})
    monkeypatch.setattr(RB, "_role_default_call", call)
    return seen


def _find(sents, start):
    return next(i for i, t in sents.items() if t.startswith(start))


ORDERED = ("Assisto Alfa S.r.l.\nIl Comune di Beta ha ordinato ad Alfa la demolizione della tettoia entro trenta giorni. "
           "Come posso impugnare l'ordine?")


def test_part3_an_administration_s_order_is_no_charge_and_the_family_stays(role_on, monkeypatch, logged):
    _answer(monkeypatch, lambda s, n: [(_find(s, "Il Comune"), "charge_against_client")])
    state = {"intake": {"blueprint": {"client": "Alfa S.r.l."}},
             "posture": {"role": "attore", "family": "amministrativo", "rito": "amministrativo"}}
    out = RB.settle_role(state, ORDERED)
    assert list(out["numbers"]["kinds"].values()) == ["charge_against_client"] and out["by"] == RB.BY_NUMBERS
    assert out["role"] == "attore" and out["side"] == RB.SIDE_CLAIM          # the applicant
    assert out["family"] == "amministrativo" and "family_was" not in out
    assert state["posture"]["family"] == "amministrativo" and not LM.criminal(state["posture"])
    log = _events(logged, RB.ROLE_NUMBERS_EVENT)[-1]
    assert log["family"] == "amministrativo" and log["family_from"] == "posizione"


def test_part3_an_administrative_case_is_written_with_its_own_method_and_no_accusa(role_on, monkeypatch):
    _answer(monkeypatch, lambda s, n: [(_find(s, "Il Comune"), "charge_against_client")])
    state = {"intake": {"blueprint": {"client": "Alfa S.r.l."}},
             "posture": {"role": "", "family": "amministrativo", "rito": "amministrativo"}}
    RB.settle_role(state, ORDERED)
    penal = LM.criminal(state["posture"])
    records = {"31 d.P.R. 380/2001": {"side": "threat", "requisites": [
        {"id": "E1", "text": "l'opera è stata realizzata senza titolo", "status": LM.PROVATO, "supporting": []},
        {"id": "E2", "text": "l'ordine è stato notificato", "status": LM.DA_PROVARE, "supporting": []}]}}
    objections = LM.objections_fallback(records, {"article": "31 d.P.R. 380/2001"}, penal, {})
    written = " ".join(f"{o['obiezione']} {o['risposta']}" for o in objections)
    assert objections and "accusa" not in written.lower() and "controparte" in written.lower()
    assert "accusa" not in LM.reader_wording("L'accusa sosterrà il fatto.", {}, penal).lower()


def test_part3_a_civil_client_who_sues_and_is_asked_for_something_is_mixed(role_on, monkeypatch, logged):
    text = ("Assisto Tizio. Tizio ha citato Mevio per ottenere il pagamento del prezzo. Mevio ha chiesto in via "
            "riconvenzionale la restituzione dell'acconto. Quali sono le prospettive?")
    _answer(monkeypatch, lambda s, n: [(_find(s, "Tizio ha citato"), "client_claims"),
                                       (_find(s, "Mevio ha chiesto"), "claim_against_client")])
    state = {"intake": {"blueprint": {"client": "Tizio"}},
             "posture": {"role": "attore", "family": "civile", "rito": "civile"}}
    out = RB.settle_role(state, text)
    assert out["role"] == "attore" and out["mixed"] and "overrode" not in out      # the intake's role stays
    assert _events(logged, RB.ROLE_NUMBERS_EVENT)[-1]["mixed"] is True
    assert RB.role_from_kinds(["claim_against_client"], "civile")[0] == RB.SIDE_DEFENCE
    assert RB.role_from_kinds(["client_claims"], "civile")[0] == RB.SIDE_CLAIM


def test_part3_a_client_another_reported_is_asked_again_when_the_reply_is_empty(role_on, monkeypatch, logged):
    text = ("Assisto Caio. Mevio ha presentato una denuncia ai carabinieri contro Caio per il danneggiamento "
            "dell'auto. Cosa rischia Caio?")
    seen = _answer(monkeypatch, lambda s, n: [] if n == 1 else [(_find(s, "Mevio ha presentato"),
                                                                 "charge_against_client")])
    state = {"intake": {"blueprint": {"client": "Caio"}},
             "posture": {"role": "persona_offesa", "family": "penale", "rito": "penale"}}
    out = RB.settle_role(state, text)
    assert len(seen) == 2 and "Caio" in seen[1][-1].content                # one re-ask, naming the client
    assert out["role"] == "imputato" and out["numbers"]["reasked"] and out["overrode"] == "persona_offesa"
    assert _events(logged, RB.ROLE_NUMBERS_EVENT)[-1]["reasked"] is True


def test_part3_a_still_empty_reply_leaves_the_intake_s_role_and_is_asked_once_only(role_on, monkeypatch):
    seen = _answer(monkeypatch, lambda s, n: [])
    state = {"intake": {"blueprint": {"client": "Caio"}},
             "posture": {"role": "persona_offesa", "family": "penale", "rito": "penale"}}
    out = RB.settle_role(state, "Assisto Caio. Il contratto è stato firmato a marzo. Quali sono i termini?")
    assert len(seen) == 2 and out["role"] == "persona_offesa" and out["by"] == RB.BY_POSTURE


@pytest.mark.parametrize("kinds, family, side", [
    (["charge_against_client"], "penale", RB.SIDE_DEFENCE),
    (["decision_against_client"], "penale", RB.SIDE_DEFENCE),
    (["client_claims"], "penale", ""),                                  # none of them: the intake's
    (["charge_against_client"], "amministrativo", RB.SIDE_CLAIM),       # read as a decision: the applicant
    (["decision_against_client"], "tributario", RB.SIDE_CLAIM),
    (["claim_against_client"], "amministrativo", ""),
    (["charge_against_client"], "civile", ""),                          # not a civil kind
    (["claim_against_client", "client_appeals_or_applies"], "civile", ""),     # misto
])
def test_part3_the_role_follows_the_rito_s_rules_and_never_moves_the_family(kinds, family, side):
    assert RB.role_from_kinds(kinds, family) == (side, family)


def test_part3_the_instruction_defines_each_kind_in_one_line():
    text = RB.role_system()
    for kind in ("charge_against_client", "decision_against_client", "claim_against_client", "client_claims",
                 "client_appeals_or_applies"):
        lines = [x for x in text.split("\n") if x.startswith(f"- {kind}:")]
        assert len(lines) == 1
    assert "non sono una domanda" in text and "{client}" in RB.ROLE_REASK


# --- Part 4: scripts/smoke_corpus.py ---------------------------------------------------------------------------------------

SCRIPT = ROOT / "scripts" / "smoke_corpus.py"


def _smoke():
    import importlib.util
    spec = importlib.util.spec_from_file_location("smoke_corpus", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lines(capsys):
    return [json.loads(x) for x in capsys.readouterr().out.strip().splitlines() if x.strip()]


def test_part4_fetch_calls_the_charge_fetch_s_own_work(monkeypatch, capsys):
    fetch = _graph(monkeypatch, held=("323",))
    from src.rag import cenni
    monkeypatch.setattr(cenni, "graph_tools", lambda documents: (fetch, None))
    monkeypatch.setattr(flow, "_documents", lambda: DOCS)
    assert _smoke().main(["fetch", "--articles", "322 e 323 d.lgs. 12 gennaio 2019, n. 14"]) == 1
    lines = _lines(capsys)
    by = {x["label"]: x for x in lines if "label" in x}
    assert by[A323]["found"] and by[A323]["corpus_text"] == DOC and by[A323]["text_chars"] == len(TEXTS["323"])
    assert by[A323]["heading"] == "Rubrica 323"
    assert not by[A322]["found"] and by[A322]["text_in_corpus"] is True and by[A322]["missing_why"]
    assert lines[-1] == {"summary": "fetch", "articles": 2, "found": 1}


def test_part4_same_unit_reads_what_the_step_reads(monkeypatch, capsys):
    row = {"_article": ("640", "c.p."), "s": {"name": "640"}, "d": {"id": "dp", "name": "Codice Penale 2026"}}
    monkeypatch.setattr(O, "graph_rows", lambda labels, fetch=None: [row])
    monkeypatch.setattr(FF, "unit_query", lambda doc, num: [
        {"unit": "u1", "level": "CAPO", "unit_name": "Capo II", "name": str(n), "heading": f"Rubrica {n}"}
        for n in range(636, 652)])
    assert _smoke().main(["same-unit", "--article", "640 c.p."]) == 0
    got = _lines(capsys)[0]
    assert got["unit"] == "CAPO Capo II" and got["headings_n"] == 15 and len(got["first_ten"]) == 10
    assert got["first_ten"][0] == "636 Rubrica 636" and got["why"] == ""


def test_part4_role_and_frame_print_their_lines(monkeypatch, capsys, tmp_path):
    case = tmp_path / "caso.txt"
    case.write_text("Assisto Alfa S.r.l.\nBeta chiede ad Alfa il pagamento della fornitura. Come rispondo?",
                    encoding="utf-8")
    _answer(monkeypatch, lambda s, n: [(_find(s, "Beta chiede"), "claim_against_client")])
    assert _smoke().main(["role", "--file", str(case), "--client", "Alfa S.r.l.", "--rito", "civile"]) == 0
    got = _lines(capsys)[0]
    assert got["role"] == "convenuto" and list(got["kinds"].values()) == ["claim_against_client"]
    monkeypatch.setenv("CASE_FRAME", "true")
    monkeypatch.setenv("FRAME_BY_NUMBERS", "true")
    monkeypatch.setattr(CF, "_default_call", lambda messages, kwargs: json.dumps(
        {"parti": [{"nome": "Alfa S.r.l.", "lato": "cliente", "ruolo_nel_fatto": "debitore", "frasi": ["S1", "S2"]}],
         "cliente": {"nome": "Alfa S.r.l.", "frasi": ["S1"]}, "ruolo": {"valore": "convenuto", "frasi": ["S2"]}}))
    _smoke().main(["frame", "--file", str(case), "--rito", "civile"])
    lines = _lines(capsys)
    assert lines[0]["frame_call"]["sentences"] >= 2 and lines[0]["numbers"] is True
    cliente = next(x for x in lines if x.get("field") == "cliente")
    assert cliente["ids"] == ["S1"] and cliente["verified"] is True


def test_part4_the_script_writes_nothing_and_prints_no_setting():
    text = SCRIPT.read_text(encoding="utf-8")
    import re
    for word in ("CREATE ", "MERGE ", "DETACH", "DELETE ", " SET ", "write_text",
                 "os.environ[", "print(os.", "getenv("):
        assert word not in text, word
    assert not re.search(r"(?<!\w)open\(", text)      # the builtin (79.19.40.45: not charge_guess_open)
    # 79.19.40.45 (part 5): the reading store named only to keep it unwritten (its no_write guard, «line»)
    assert set(re.findall(r"reading_store(?:\.(\w+))?", text)) <= {"", "no_write"}
    assert "with reading_store.no_write():" in text
    out = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, cwd=str(ROOT))
    assert out.returncode == 0 and "fetch" in out.stdout and "same-unit" in out.stdout
    doc = (ROOT / "docs" / "SMOKE_CORPUS.md").read_text(encoding="utf-8")
    for cmd in ("fetch --articles", "same-unit --article", "name-step --name", "frame --file", "role --file"):
        assert f"smoke_corpus.py --env .env.v45 {cmd}" in doc


# --- Part 5 ------------------------------------------------------------------------------------------------------------------

def test_part5a_the_writer_s_talk_about_its_instructions_is_removed():
    text = ("**Conclusioni**\n\nLa linea difensiva regge sull'art. 52 c.p.\n\nNote:\n"
            "- Il parere si fonda esclusivamente sulle norme e pronunce indicate.\n"
            "- Sono state ignorate le norme segnate come non pertinenti.\n"
            "- La data di riferimento è il 3 marzo.")
    out, log = O.checks(text, ["52 c.p."], "", None)
    assert "Il parere si fonda" not in out and "ignorate" not in out and "data di riferimento" not in out
    assert "Note:" not in out and "La linea difensiva regge" in out
    assert len(log["self_talk_removed"]) == 3
    assert {e["check"] for e in O.removal_entries(log)} >= {"self_talk_removed"}
    kept = "Il termine decorre dalla notifica. La difesa si fonda sui fatti narrati."
    assert O.checks(kept, [], "", None)[0].strip() == kept


def test_part5b_nel_caso_quotes_the_case_never_the_request(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")
    state = {"case_frame": {"frame": {"quesiti": ["Ho già mandato due diffide al vicino. Cosa posso fare?"]}}}
    request = CF.request_texts(state)
    assert request == ["Ho già mandato due diffide al vicino.", "Cosa posso fare?"]
    tool = {"id": "misure_coercitive", "text": "Misure coercitive indirette (art. 614-bis c.p.c.).",
            "matched": ["Ho già mandato due diffide al vicino", "il vicino ha costruito un muro sul confine"]}
    line = RC._tool_line(tool, request)
    assert "diffide" not in line and "Nel caso: il vicino ha costruito un muro sul confine." in line
    assert "Nel caso:" not in RC._tool_line({**tool, "matched": tool["matched"][:1]}, request)


# --- the whole build ------------------------------------------------------------------------------------------------------

def test_protected_lawyer_files_are_unchanged():
    out = subprocess.run(["git", "diff", "--name-only", "bf0ac64", "--", "data/distinction_notes.json",
                          "data/distinction_note_facts.json", "data/act_by_stage.json"],
                         capture_output=True, text=True, cwd=str(ROOT))
    assert out.returncode == 0 and out.stdout.strip() == ""


def test_docs_name_the_changes():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    limits = (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    assert "79.19.40.44" in flags and "79.19.40.44" in limits
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for text in (RC.CHARGE_NOT_READ_LINE[:40], RB.ROLE_REASK[:40], flow.CHARGE_MISSING_WHY["unread"]):
        assert text in copy
