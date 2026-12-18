"""79.19.40 -- item 3 (OPINION_NOTE: the note and the closing line, by code) and item 4 (FOLLOWUP_NARROW: the follow-up
on the working set). Invented articles (901-912 c.c.), rubriche, sentences and replies only; no model, no graph."""
import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from src.rag import followup as F  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import opinion_note as N  # noqa: E402
from src.rag import opinion_writer as W  # noqa: E402

T901 = "Il fornitore che consegna macchine difformi dal campione risponde verso il committente della differenza di valore."
T902 = "Il committente decade dalla garanzia se non denuncia la difformità entro trenta giorni dalla consegna."
T903 = "Il contratto di fornitura si scioglie quando la difformità rende le macchine inidonee all'uso pattuito."
T904 = "Il fornitore può sostituire le macchine difformi entro un termine congruo."
T910 = "Chi riceve macchine in prova le custodisce fino alla restituzione."
CASE = ("La Tessitura Blu ha ordinato cinque telai alla Meccanica Verde. Tre telai sono stati consegnati il 3 marzo e "
        "non corrispondono al campione. La Tessitura Blu ha scritto al fornitore dopo dodici giorni.")


def _state():
    """A session after an opinion: 901 c.c. the leading line (two elements, one proved), 902 c.c. the subordinate,
    903 and 904 c.c. other articles the writer was given."""
    el = lambda i, text, esito, facts=(): {"id": f"r{i}", "eid": f"A901cc:E{i + 1}", "elemento": text, "esito": esito,
                                           "cita_fatti": list(facts)}
    return {
        "schema": flow.SCHEMA, "mode": "single_shot", "state": flow.ANSWERED, "text": CASE, "request": "", "lang": "it",
        "version": 1, "topics": [], "analysis": {},
        "sentences": [{"id": "S1", "text": "La Tessitura Blu ha ordinato cinque telai alla Meccanica Verde."},
                      {"id": "S2", "text": "Tre telai sono stati consegnati il 3 marzo e non corrispondono al campione."},
                      {"id": "S3", "text": "La Tessitura Blu ha scritto al fornitore dopo dodici giorni."}],
        "records": {
            "901 c.c.": {"article": "901 c.c.", "rubrica": "Difformità dal campione", "grade": 3, "requisites": [
                {"id": "r0", "text": "la consegna di macchine difformi", "supporting": ["S2"], "missing": ""},
                {"id": "r1", "text": "la differenza di valore", "supporting": [],
                 "missing": "il valore dei telai consegnati rispetto al campione"}]},
            "902 c.c.": {"article": "902 c.c.", "rubrica": "Denuncia della difformità", "grade": 3, "requisites": []},
            "903 c.c.": {"article": "903 c.c.", "rubrica": "Scioglimento della fornitura", "grade": 3},
            "904 c.c.": {"article": "904 c.c.", "rubrica": "Sostituzione delle macchine", "grade": 2}},
        "analysis_step": {"status": "ok", "analysis": {
            "linea_principale": {"articolo": "901 c.c.", "tesi": "La fornitura è difforme."},
            "linea_subordinata": {"articolo": "902 c.c.", "tesi": "La denuncia è tempestiva."},
            "linee_subordinate": [{"articolo": "902 c.c."}], "linea_difensiva": None,
            "elementi": {"901 c.c.": [el(0, "la consegna di macchine difformi", "provato", ["S2"]),
                                      el(1, "la differenza di valore", "da_provare")],
                         "902 c.c.": [{"id": "r0", "elemento": "la denuncia entro trenta giorni", "esito": "provato",
                                       "cita_fatti": ["S3"]}]}}},
        "opinion_writer": {"articles": ["901 c.c.", "902 c.c.", "903 c.c.", "904 c.c."]},
        "opinion_text": "Parere."}


def _texts():
    def t(label, rubrica, text, status, tier, **more):
        return {"label": label, "rubrica": rubrica, "text": text, "chars": len(text), "cut": False, "status": status,
                "tier": tier, **more}
    return [t("901 c.c.", "Difformità dal campione", T901, "linea principale", W.TIER_LINES,
              passages=[{"estremi": "Cass. civ., sez. II, n. 1234/2020", "text": "La difformità si valuta sul campione.",
                         "frase": "[S2]", "fatto": "Tre telai sono stati consegnati il 3 marzo."}], sources=True),
            t("902 c.c.", "Denuncia della difformità", T902, "linea subordinata", W.TIER_LINES),
            t("903 c.c.", "Scioglimento della fornitura", T903, "grado 3", W.TIER_CONFIRMED),
            t("904 c.c.", "Sostituzione delle macchine", T904, "grado 2", W.TIER_POSSIBLE),
            {"label": "905 c.c.", "rubrica": "", "text": "", "chars": 0, "cut": False, "omitted": "total"}]


RENDERED = "**Termini**\n- prescrizione ordinaria: 10 anni (art. 2946 c.c.)"


@pytest.fixture
def state():
    s = _state()
    F.build(s, _texts(), RENDERED)
    F.settle_side(s, lambda st: "attore")       # 79.19.40.5: the conversation's side, read at the first turn
    return s


def _sided(role, penal=None):
    """79.19.40.5: the session on a view that fits the side (an accused, a persona offesa: a penal one)."""
    s = _state()
    if penal or (penal is None and F.SIDE_VIEW.get(role) == "penale"):
        s["frame_matters"] = [{"matter": "penale"}]
    F.build(s, _texts(), RENDERED)
    F.settle_side(s, lambda st: role)
    return s


def _writer(reply):
    seen = []

    def call(messages, max_tokens):
        seen.append((messages, max_tokens))
        return reply
    return call, seen


def _no_call(*a, **k):
    raise AssertionError("no model call expected")


# --- item 3: the note and the closing line -------------------------------------------------------------------------------

def test_the_note_is_off_by_default_and_both_texts_are_drafts_for_the_lawyer():
    assert not N.enabled()
    d = N.data()
    assert "da approvare dall'avvocato" in d["status"]
    assert d["note"].startswith("Questo parere è una lettura") and "{items}" in d["closing"]
    assert "da approvare dall'avvocato" in F.config()["status"]


def test_the_note_stands_above_and_the_closing_line_names_lines_and_cited_articles():
    s = _state()
    written = "La fornitura è difforme (art. 901 c.c.). In subordine vale l'art. 902 c.c.; si veda anche l'art. 903 c.c."
    log = {}
    out = N.apply(written, s, log)
    parts = out.split("\n\n")
    # 79.19.40.5 (item 4): the note names the party -- none read here (no frame): said so
    assert parts[0] == N.note() + " " + N.data()["party_unknown"] and parts[1] == written    # the writer's text untouched
    assert parts[2] == ("È possibile chiedere di approfondire: la linea principale (art. 901 c.c., Difformità dal "
                        "campione); la linea subordinata (art. 902 c.c., Denuncia della difformità); art. 903 c.c., "
                        "Scioglimento della fornitura.")
    assert log == {"note": True, "lines": ["901 c.c.", "902 c.c."], "articles": ["903 c.c."], "status": N.data()["status"],
                   "party": "", "sources_missing": []}        # 79.19.40.6 (item 3): none in the state
    assert "904 c.c." not in parts[2]                                       # given, not cited: not named
    assert N.apply("", s) == ""


def test_the_opinion_answer_carries_the_note_only_with_the_flag(monkeypatch):
    s = _state()
    s["opinion_writer"]["text"] = "La fornitura è difforme (art. 901 c.c.)."
    monkeypatch.setattr(flow, "step_aside_answer", lambda state, draft, rows, case, rendered: draft)
    plain = flow.opinion_answer(dict(s), "", [], CASE, "")
    assert plain == "La fornitura è difforme (art. 901 c.c.)."
    monkeypatch.setenv(N.FLAG, "true")
    noted = flow.opinion_answer(dict(s), "", [], CASE, "")
    assert noted.startswith(N.note() + " " + N.data()["party_unknown"] + "\n\n" + plain)
    assert noted.endswith("Denuncia della difformità).")


# --- item 4: the working set -----------------------------------------------------------------------------------------------

def test_the_working_set_holds_the_first_turn_s_material(state):
    ws = F.held(state)
    assert [(i["id"], i["label"], i["line"], i["turn"]) for i in ws["items"]] == [
        ("L1", "901 c.c.", "linea_principale", 1), ("L2", "902 c.c.", "linea_subordinata", 1),
        ("A1", "903 c.c.", "", 1), ("A2", "904 c.c.", "", 1)]                # 905 c.c.: no text given, no line
    lead = ws["items"][0]
    assert lead["text"] == T901 and lead["status"] == "linea principale" and lead["sources"]
    assert lead["passages"][0]["estremi"] == "Cass. civ., sez. II, n. 1234/2020"
    assert lead["elements"] == [
        {"id": "A901cc:E1", "testo": "la consegna di macchine difformi", "esito": "provato",
         "fatti": ["Tre telai sono stati consegnati il 3 marzo e non corrispondono al campione."], "manca": ""},
        {"id": "A901cc:E2", "testo": "la differenza di valore", "esito": "da_provare", "fatti": [],
         "manca": "il valore dei telai consegnati rispetto al campione"}]
    assert ws["procedure"] == RENDERED and ws["turn"] == 1
    json.dumps(state[F.STATE_KEY])                                           # saved with the session
    assert F.held({}) is None and F.held({F.STATE_KEY: {"items": []}}) is None


def test_the_writer_hands_its_texts_over_only_with_the_flag(monkeypatch):
    rows = [{"_article": ("901", "c.c."), "s": {"plain_text": T901, "titolo_articolo": "Difformità dal campione"}}]
    s = _state()
    monkeypatch.setattr(W, "material", lambda state, verified: {"lines": ["901 c.c."], "general_part": [], "grade3": [],
                                                               "grade2": []})
    call = lambda messages, max_tokens: "La fornitura è difforme (art. 901 c.c.)."
    assert "working_texts" not in W.write(s, None, rows, CASE, "", call=call)
    monkeypatch.setenv(F.FLAG, "true")
    got = W.write(s, None, rows, CASE, "", call=call)
    assert [t["label"] for t in got["working_texts"]] == ["901 c.c."] and got["working_texts"][0]["text"] == T901


# --- the subset ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("message, ids", [
    ("Approfondisci l'art. 903 c.c.", ["A1"]),
    ("approfondisci l'art. 903", ["A1"]),                                    # a bare number one item carries
    ("Spiegami meglio la linea subordinata", ["L2"]),
    ("Puoi approfondire la sostituzione delle macchine?", ["A2"]),           # a rubrica written out
    ("Approfondisci la linea principale e l'art. 904 c.c.", ["A2", "L1"]),
    ("Dimmi di più sui profili processuali", ["P"]),
])
def test_named_articles_lines_and_rubriche_are_matched_by_code_with_no_call(state, message, ids):
    got = F.select(message, F.held(state), call=_no_call)
    assert sorted(got["ids"]) == sorted(ids) and got["how"] == "code" and got["calls"] == 0
    assert not got["missing"] and not got["fuori"]


def test_a_named_article_the_set_lacks_is_missing_with_no_call(state):
    got = F.select("Parlami dell'art. 910 c.c.", F.held(state), call=_no_call)
    assert (got["ids"], got["missing"], got["fuori"], got["calls"]) == ([], ["910 c.c."], False, 0)


def test_free_text_is_mapped_by_one_call_that_returns_ids_of_the_set(state):
    seen = []

    def call(messages, max_tokens):
        seen.append(messages)
        return '```json\n{"ids": ["l2", "A9", "A1"], "fuori": false, "fatto": ""}\n```'
    got = F.select("Il fornitore può dire che abbiamo protestato tardi?", F.held(state), call=call)
    assert (got["ids"], got["bad_ids"], got["how"], got["calls"]) == (["L2", "A1"], ["A9"], "model", 1)
    assert len(seen) == 1
    human = seen[0][1].content
    assert "L1 — la linea principale: art. 901 c.c., Difformità dal campione" in human
    assert "A2 — art. 904 c.c., Sostituzione delle macchine" in human and "P — profili processuali" in human
    assert T901 not in human                                                 # ids and names only, no text


def test_the_call_says_fuori_when_the_set_does_not_hold_it(state):
    got = F.select("E la responsabilità del vettore per il trasporto?", F.held(state),
                   call=lambda m, t: '{"ids": [], "fuori": true, "fatto": ""}')
    assert got["fuori"] and got["ids"] == []
    both = F.select("E la responsabilità del vettore per il trasporto?", F.held(state),
                    call=lambda m, t: '{"ids": ["A1"], "fuori": true, "fatto": ""}')
    assert not both["fuori"] and both["ids"] == ["A1"]                       # an id of the set: inside it


def test_a_fact_is_kept_only_in_the_message_s_own_words(state):
    message = "Per la denuncia: la lettera è stata spedita il 10 marzo con raccomandata."
    reply = {"ids": ["L2"], "fuori": False, "fatto": "la lettera è stata spedita il 10 marzo con raccomandata"}
    got = F.select(message, F.held(state), call=lambda m, t: json.dumps(reply))
    assert got["fact"] == reply["fatto"] and got["ids"] == ["L2"]
    stated = {**reply, "ids": [], "fuori": True}                             # a fact is never «fuori»
    got = F.select(message, F.held(state), call=lambda m, t: json.dumps(stated))
    assert got["fact"] == reply["fatto"] and not got["fuori"]
    reply["fatto"] = "la lettera è stata ricevuta dal fornitore l'11 marzo"
    assert F.select(message, F.held(state), call=lambda m, t: json.dumps(reply))["fact"] == ""
    opened = F.select("Preciso che i telai sono stati pagati per intero, sulla linea principale", F.held(state),
                      call=_no_call)
    assert opened["fact"].startswith("i telai sono stati pagati per intero") and opened["ids"] == ["L1"]


def test_an_unreadable_mapping_falls_back_to_the_lines_never_to_fuori(state):
    for call in (lambda m, t: "non saprei", lambda m, t: (_ for _ in ()).throw(RuntimeError("down"))):
        got = F.select("E se il fornitore contesta tutto?", F.held(state), call=call)
        assert (got["how"], got["ids"], got["fuori"]) == ("fallback", ["L1", "L2"], False)


# --- a turn inside the set -------------------------------------------------------------------------------------------------

def test_inside_the_set_the_writer_receives_only_the_subset_and_nothing_is_retrieved(state, monkeypatch):
    events = []
    monkeypatch.setattr(F, "_log", lambda event, data: events.append((event, data)))
    call, seen = _writer("Lo scioglimento richiede che le macchine siano inidonee all'uso pattuito (art. 903 c.c.).")
    got = F.turn("Approfondisci l'art. 903 c.c.", state, select_call=_no_call, write_call=call, expand=_no_call,
                 reread=_no_call)
    assert len(seen) == 1 and seen[0][1] == F.config()["max_tokens"]
    human = seen[0][0][1].content
    assert T903 in human and "ARTICOLO: 903 c.c. — Scioglimento della fornitura" in human and "STATO: applicabile" in human
    for other in (T901, T902, T904, RENDERED, "Cass. civ."):
        assert other not in human
    assert human.startswith("CASO:\n" + CASE) and human.endswith(        # 79.19.40.5: the side on every kind
        "PARTE ASSISTITA: attore (chi propone la domanda)\n\nDOMANDA DELL'UTENTE:\nApprofondisci l'art. 903 c.c.")
    system = seen[0][0][0].content
    assert system.startswith(F.config()["prompt_system"][0]) and W.SYSTEM_RAILS in system and W.NO_RULINGS_RAIL in system
    assert got["answer"] == (
        "Lo scioglimento richiede che le macchine siano inidonee all'uso pattuito (art. 903 c.c.).\n\n"
        "Posso approfondire anche: la linea principale (art. 901 c.c.); la linea subordinata (art. 902 c.c.); "
        "l'art. 904 c.c.")                                                   # at most three, the lines first
    log = [d for e, d in events if e == "followup"][0]
    assert {k: log[k] for k in ("turn", "set_size", "kept", "expanded", "added", "cited_outside_subset")} == {
        "turn": 2, "set_size": 4, "kept": 1, "expanded": False, "added": 0, "cited_outside_subset": 0}
    assert isinstance(log["seconds"], float) and log["how"] == "code" and log["select_calls"] == 0
    assert F.held(state)["log"] == [{k: log[k] for k in ("turn", "set_size", "kept", "expanded", "added",
                                                         "cited_outside_subset", "seconds", "side", "side_source",
                                                         "side_stated", "side_unfit", "asked_side",
                                                         "pending_answered")}]
    assert (log["side"], log["side_source"], log["asked_side"]) == ("attore", "frame", False)


def test_a_line_goes_with_its_elements_their_facts_and_its_rulings(state):
    call, seen = _writer("La difformità risulta dalla consegna (art. 901 c.c.).")
    F.turn("Approfondisci la linea principale", state, select_call=_no_call, write_call=call)
    human, system = seen[0][0][1].content, seen[0][0][0].content
    assert ("ELEMENTI:\n- la consegna di macchine difformi: provato (fatti: «Tre telai sono stati consegnati il 3 marzo "
            "e non corrispondono al campione.»)\n- la differenza di valore: da provare") in human
    assert "Cass. civ., sez. II, n. 1234/2020: «La difformità si valuta sul campione.»" in human
    assert W.RULINGS_RAIL in system and T902 not in human


def test_a_sentence_citing_an_article_outside_the_subset_is_removed(state, monkeypatch):
    events = []
    monkeypatch.setattr(F, "_log", lambda event, data: events.append((event, data)))
    call, _ = _writer("Lo scioglimento richiede l'inidoneità all'uso (art. 903 c.c.). Resta la garanzia dell'art. 901 "
                      "c.c. sulla differenza di valore. La prescrizione è decennale (art. 2946 c.c.).")
    got = F.turn("Approfondisci l'art. 903 c.c.", state, select_call=_no_call, write_call=call)
    body = got["answer"].split("\n\n")[0]
    assert body == "Lo scioglimento richiede l'inidoneità all'uso (art. 903 c.c.)."
    log = [d for e, d in events if e == "followup"][0]
    assert log["cited_outside_subset"] == 0
    removed = got["written"]["checks"]["articles_removed"] + got["written"]["outside_removed"]
    assert len(removed) >= 2                    # by the writer's own check 1, or by the subset's guard
    assert F.outside(body, ["903 c.c."]) == [] and F.outside("art. 901 c.c. e art. 903 c.c.", ["903 c.c."]) == ["901 c.c."]


def test_the_guard_alone_removes_what_cites_outside():
    text = "Primo periodo sull'art. 903 c.c. Secondo periodo sull'art. 901 c.c.\n\n- voce uno\n- voce due"
    out, removed = F.without_outside(text, ["903 c.c."])
    assert out == "Primo periodo sull'art. 903 c.c.\n\n- voce uno\n- voce due"
    assert [r["articles"] for r in removed] == [["901 c.c."]]
    assert F.without_outside(text, ["903 c.c.", "901 c.c."]) == (text, [])


def test_a_list_marker_left_alone_by_a_removal_goes():
    text = "Premessa.\n1. Primo punto.\n2.\n3. \n- \n\nChiusura."
    assert F.without_empty_items(text) == "Premessa.\n1. Primo punto.\n\nChiusura."
    assert F.without_empty_items("1. Uno\n2. Due") == "1. Uno\n2. Due"


def test_the_procedural_section_reaches_the_writer_only_when_kept(state):
    call, seen = _writer("La prescrizione ordinaria è di dieci anni (art. 2946 c.c.).")
    got = F.turn("Dimmi di più sui profili processuali", state, select_call=_no_call, write_call=call)
    assert RENDERED in seen[0][0][1].content and T901 not in seen[0][0][1].content
    assert got["answer"].startswith("La prescrizione ordinaria è di dieci anni (art. 2946 c.c.).")
    assert "i profili processuali" not in got["answer"].split("\n\n")[-1]
    assert got["log"]["cited_outside_subset"] == 0 and got["log"]["kept"] == 0 and got["log"]["kept_ids"] == ["P"]


# --- beyond the set --------------------------------------------------------------------------------------------------------

def test_a_named_article_outside_the_set_is_retrieved_joins_the_set_and_the_answer_says_so(state):
    asked = []

    def expand(st, message, named, free):
        asked.append((message, named, free))
        return {"rows": [{"label": "910 c.c.", "rubrica": "Macchine in prova", "text": T910, "grade": 2, "fit": "si"}],
                "lacking": [], "abrogated": [], "not_passed": [], "in_set": []}
    call, seen = _writer("Chi riceve macchine in prova deve custodirle (art. 910 c.c.).")
    got = F.turn("Parlami dell'art. 910 c.c.", state, select_call=_no_call, write_call=call, expand=expand)
    assert asked == [("Parlami dell'art. 910 c.c.", ["910 c.c."], False)]
    ws = F.held(state)
    new = ws["items"][-1]
    assert len(ws["items"]) == 5 and (new["id"], new["label"], new["turn"], new["line"]) == ("A3", "910 c.c.", 2, "")
    assert new["status"] == ("aggiunto al turno 2 dalla ricerca per la domanda dell'utente: grado 2, giudizio di "
                             "applicabilità: si")
    human = seen[0][0][1].content
    assert T910 in human and T901 not in human and T903 not in human         # the turn's subset only
    assert got["answer"].startswith("Questa risposta va oltre le fonti del parere originario: l'art. 910 c.c. è stato "
                                    "aggiunto dalla ricerca fatta per questa domanda.\n\nChi riceve macchine in prova")
    assert got["answer"].split("\n\n")[-1] == ("Posso approfondire anche: la linea principale (art. 901 c.c.); la "
                                                "linea subordinata (art. 902 c.c.); l'art. 903 c.c.")
    assert {k: got["log"][k] for k in ("turn", "set_size", "kept", "expanded", "added", "cited_outside_subset")} == {
        "turn": 2, "set_size": 5, "kept": 1, "expanded": True, "added": 1, "cited_outside_subset": 0}
    # the next turn finds it in the set: no retrieval
    call2, _ = _writer("La custodia dura fino alla restituzione (art. 910 c.c.).")
    again = F.turn("Approfondisci l'art. 910 c.c.", state, select_call=_no_call, write_call=call2, expand=_no_call)
    assert (again["log"]["turn"], again["log"]["expanded"], again["log"]["set_size"]) == (3, False, 5)


def test_an_article_the_corpus_lacks_is_said_plainly_and_no_writer_is_called(state):
    expand = lambda st, message, named, free: {"rows": [], "lacking": ["999 c.c."], "abrogated": [], "not_passed": []}
    got = F.turn("Cosa dice l'art. 999 c.c.?", state, select_call=_no_call, write_call=_no_call, expand=expand)
    assert got["answer"].startswith("L'art. 999 c.c. non è presente nel corpus consultabile: non è possibile "
                                    "riportarne il testo.\n\nPosso approfondire anche: ")
    assert got["log"]["expanded"] and got["log"]["added"] == 0 and got["log"]["kept"] == 0 and got["written"] is None
    assert len(F.held(state)["items"]) == 4                                  # nothing added, nothing removed
    fail = lambda st, message, named, free: {"rows": [], "not_passed": ["911 c.c."], "abrogated": ["912 c.c."]}
    said = F.turn("Parlami degli artt. 911 c.c. e 912 c.c.", state, select_call=_no_call, write_call=_no_call,
                  expand=fail)["answer"]
    assert "L'art. 912 c.c. risulta abrogato: non è trattato." in said
    assert "L'art. 911 c.c. è presente nel corpus ma non ha superato il vaglio di pertinenza" in said


def test_fuori_searches_for_the_question_and_says_when_nothing_is_found(state):
    asked = []

    def expand(st, message, named, free):
        asked.append((named, free))
        return {"rows": [], "lacking": [], "in_set": []}
    got = F.turn("E la responsabilità del vettore per il trasporto?", state,
                 select_call=lambda m, t: '{"ids": [], "fuori": true, "fatto": ""}', write_call=_no_call, expand=expand)
    assert asked == [([], True)]
    assert got["answer"].startswith(F.config()["answers"]["nothing_found"])
    assert got["log"]["fuori"] and got["log"]["expanded"] and got["log"]["added"] == 0
    # what the search finds inside the set is kept, not added
    inside = lambda st, message, named, free: {"rows": [], "in_set": ["904 c.c."]}
    call, seen = _writer("Il fornitore può sostituire le macchine (art. 904 c.c.).")
    got = F.turn("E il trasporto?", state, select_call=lambda m, t: '{"ids": [], "fuori": true}', write_call=call,
                 expand=inside)
    assert got["log"]["kept_ids"] == ["A2"] and got["log"]["added"] == 0 and T904 in seen[0][0][1].content


# --- a fact added or corrected ---------------------------------------------------------------------------------------------

def test_a_fact_joins_the_case_and_the_touched_lines_elements_are_read_again_before_writing(state):
    read = []

    def reread(st, labels):
        read.append((list(labels), list(st["additions"])))
        return {"901 c.c.": [{"id": "A901cc:E1", "testo": "la consegna di macchine difformi", "esito": "provato",
                              "fatti": [], "manca": ""},
                             {"id": "A901cc:E2", "testo": "la differenza di valore", "esito": "provato",
                              "fatti": ["una perizia stima la differenza in 9.000 euro"], "manca": ""}]}
    call, seen = _writer("La differenza di valore è ora provata (art. 901 c.c.).")
    message = "Preciso che una perizia stima la differenza in 9.000 euro, sulla linea principale"
    got = F.turn(message, state, select_call=_no_call, write_call=call, reread=reread)
    fact = "una perizia stima la differenza in 9.000 euro, sulla linea principale"
    assert read == [(["901 c.c."], [fact])] and state["additions"] == [fact]
    human = seen[0][0][1].content
    assert "- la differenza di valore: provato (fatti: «una perizia stima la differenza in 9.000 euro»)" in human
    assert "PRECISAZIONI DEL CLIENTE" in human and fact in human
    assert got["answer"].startswith(f"Fatto aggiunto al caso: «{fact}». Gli elementi di art. 901 c.c. sono stati riletti.")
    assert got["log"]["reread"] == ["901 c.c."] and got["log"]["fact"] == fact
    assert F.held(state)["items"][0]["elements"][1]["esito"] == "provato"


def test_a_fact_no_line_is_named_for_touches_every_line(state):
    read = []
    call, _ = _writer("Il fatto rileva per entrambe le linee (artt. 901 c.c. e 902 c.c.).")
    F.turn("Aggiungo che il fornitore ha ammesso il difetto per telefono", state, write_call=call,
           select_call=lambda m, t: '{"ids": [], "fuori": false, "fatto": ""}',
           reread=lambda st, labels: read.append(list(labels)) or {})
    assert read == [["901 c.c.", "902 c.c."]]
    assert state["additions"] == ["il fornitore ha ammesso il difetto per telefono"]


# --- what must be proved ---------------------------------------------------------------------------------------------------

def test_what_must_be_proved_is_the_writer_s_answer_under_the_burden_line_chosen_by_side(state):
    """79.19.40.3 (row 203); 79.19.40.5: the side is the conversation's -- read once, kept."""
    call, seen = _writer("Resta da dimostrare la differenza di valore dei telai (art. 901 c.c.).")
    got = F.turn("Cosa devo provare?", state, select_call=_no_call, write_call=call, expand=_no_call)
    human, system = seen[0][0][1].content, seen[0][0][0].content
    # the material: the kept lines' texts, their elements with states, facts and what is missing, the client's side
    assert T901 in human and T902 in human and T903 not in human and T904 not in human and RENDERED not in human
    assert ("- la differenza di valore: da provare (manca: il valore dei telai consegnati rispetto al campione)"
            in human)
    assert "- la consegna di macchine difformi: provato (fatti: «Tre telai sono stati consegnati" in human
    assert "PARTE ASSISTITA: attore (chi propone la domanda)\n\nDOMANDA DELL'UTENTE:\nCosa devo provare?" in human
    assert system.startswith(F.config()["prompt_proof"][0])
    assert got["answer"] == (
        "Nel processo civile ciascuna parte prova i fatti che fondano la propria domanda o la propria eccezione.\n\n"
        "Resta da dimostrare la differenza di valore dei telai (art. 901 c.c.).\n\n"
        "Posso approfondire anche: l'art. 903 c.c.; l'art. 904 c.c.; i profili processuali.")
    assert {k: got["log"][k] for k in ("proof", "kept", "side", "burden", "asked_side", "cited_outside_subset")} == {
        "proof": True, "kept": 2, "side": "attore", "burden": "civile", "asked_side": False, "cited_outside_subset": 0}
    assert F.held(state)["log"][-1]["side"] == "attore" and F.held(state)["log"][-1]["burden"] == "civile"
    # one line only: the others are not the turn's material; a side reader given later reads nothing -- kept
    call, seen = _writer("La denuncia è provata (art. 902 c.c.).")
    one = F.turn("Cosa resta da provare per la linea subordinata?", state, select_call=_no_call, write_call=call,
                 side=lambda st: "convenuto")
    assert T902 in seen[0][0][1].content and T901 not in seen[0][0][1].content and one["log"]["kept"] == 1
    assert one["answer"].startswith("Nel processo civile ciascuna parte prova") and one["log"]["side"] == "attore"
    # an accused, on a penal view: the prosecution's burden
    call, _ = _writer("Risposta (art. 901 c.c.).")
    acc = F.turn("Cosa devo provare?", _sided("imputato"), select_call=_no_call, write_call=call)
    assert acc["answer"].split("\n\n")[0] == ("Nel processo penale la prova dell'addebito spetta all'accusa: alla "
                                               "difesa non spetta provare l'innocenza.")
    assert acc["log"]["burden"] == "accusa"
    assert F.burden("") == ("", "") and F.burden("sconosciuto") == ("", "")
    assert F.burden("", ["penale"]) == ("ignota", "Nel processo penale la prova dell'addebito spetta all'accusa.")


def test_an_accused_s_proof_turn_asks_what_the_prosecution_must_prove_never_what_the_client_must():
    """79.19.40.4 (1); 79.19.40.5 (item 6): every line, a contested element open too."""
    s = _sided("imputato")
    call, seen = _writer("L'accusa deve provare la differenza di valore; la perizia manca (art. 901 c.c.).")
    got = F.turn("Cosa devo provare?", s, select_call=_no_call, write_call=call)
    human, system = seen[0][0][1].content, seen[0][0][0].content
    assert ("- la differenza di valore: da provare dall'accusa (manca: il valore dei telai consegnati rispetto al "
            "campione)") in human
    assert "- la consegna di macchine difformi: provato (fatti:" in human and ": da provare\n" not in human
    task = F.config()["proof"]["accusa"]["task"]
    assert human.endswith(f"PARTE ASSISTITA: imputato o indagato (difesa)\n\nCOMPITO:\n{task}")
    assert "Cosa devo provare?" not in human and "DOMANDA DELL'UTENTE" not in human     # not asked what the client proves
    assert task.startswith("Per ciascuna linea riportata") and task.endswith("Tratta tutte le linee riportate.")
    assert "(anche se contestato)" in task and "«escluso»" in task
    assert system.startswith(F.config()["proof"]["accusa"]["system"][0]) and W.SYSTEM_RAILS in system
    assert got["log"]["defence_burden"] == 0 and F.held(s)["log"][-1]["defence_burden"] == 0
    # the civil side: the user's own question, «da provare», no count
    call, seen = _writer("Resta da dimostrare la differenza di valore (art. 901 c.c.).")
    civ = F.turn("Cosa devo provare?", _sided("attore"), select_call=_no_call, write_call=call)
    assert seen[0][0][1].content.endswith("DOMANDA DELL'UTENTE:\nCosa devo provare?")
    assert "- la differenza di valore: da provare (manca:" in seen[0][0][1].content
    assert civ["log"]["defence_burden"] is None


def test_a_persona_offesa_has_its_own_burden_line_and_task():
    """79.19.40.4 (2)."""
    call, seen = _writer("La consegna difforme è sostenuta dalla bolla (art. 901 c.c.).")
    got = F.turn("Cosa devo provare?", _sided("persona_offesa"), select_call=_no_call, write_call=call)
    assert got["answer"].split("\n\n")[0] == ("Nel processo penale la prova dell'addebito spetta all'accusa: la persona "
                                               "offesa può indicare i fatti e le prove che la sostengono.")
    human = seen[0][0][1].content
    assert human.endswith("PARTE ASSISTITA: persona offesa dal reato\n\nCOMPITO:\n" + F.config()["proof"]["offesa"]["task"])
    assert "quali fatti del caso e quali prove lo sostengono" in human and "lasciano in dubbio" not in human
    assert seen[0][0][0].content.startswith(F.config()["proof"]["offesa"]["system"][0])
    assert (got["log"]["burden"], got["log"]["defence_burden"]) == ("offesa", None)
    assert F.burden("persona_offesa")[0] == "offesa" and F.burden("imputato")[0] == "accusa"


def test_sentences_putting_a_proof_on_the_defence_are_counted_and_nothing_is_removed():
    """79.19.40.4 (3)."""
    reply = ("L'accusa deve provare la differenza di valore (art. 901 c.c.). Spetta alla difesa documentare l'uso "
             "personale. È necessario dimostrare che i telai erano conformi. Resta da provare che la consegna fosse "
             "regolare. Resta da provare, da parte dell'accusa, che il valore fosse diverso. Alla difesa non spetta "
             "provare l'innocenza. L'imputato dovrà dimostrare la propria buona fede.")
    found = F.defence_burden(reply)
    assert found == ["Spetta alla difesa documentare l'uso personale.",
                     "È necessario dimostrare che i telai erano conformi.",
                     "Resta da provare che la consegna fosse regolare.",
                     "L'imputato dovrà dimostrare la propria buona fede."]
    call, _ = _writer(reply)
    got = F.turn("Cosa devo provare?", _sided("imputato"), select_call=_no_call, write_call=call)
    assert got["log"]["defence_burden"] == 4
    assert got["answer"].split("\n\n")[1] == reply                           # counted only: the reply as written
    assert F.defence_burden("") == [] and F.defence_burden("Occorre che l'accusa provi il fatto.") == []


def test_with_no_side_in_the_frame_the_answer_asks_for_it_and_writes_nothing_else():
    """79.19.40.3; 79.19.40.5 (item 3): asked once, the sides that fit the view."""
    for side in (None, lambda st: "", lambda st: (_ for _ in ()).throw(RuntimeError("no frame"))):
        s = _state()
        s["frame_matters"] = [{"matter": "penale"}]
        F.build(s, _texts(), RENDERED)
        got = F.turn("Cosa devo provare?", s, select_call=_no_call, write_call=_no_call, side=side)
        assert got["answer"] == ("Per dire che cosa va provato occorre sapere quale parte è assistita: l'imputato o "
                                 "indagato o la persona offesa?")             # nothing else: no burden, no «Posso …»
        assert got["log"]["asked_side"] and got["log"]["burden"] == "" and got["written"] is None
    # the reply that states the side is that turn's answer, on the lines it was asked for -- no mapping call
    call, seen = _writer("Alla difesa basta contestare la consegna (art. 901 c.c.).")
    answered = F.turn("Assisto l'imputato.", s, select_call=_no_call, write_call=call)
    assert answered["answer"].startswith("Nel processo penale la prova dell'addebito spetta all'accusa")
    assert answered["log"]["side"] == "imputato" and answered["log"]["kept"] == 2 and len(seen) == 1
    assert s[F.SIDE_KEY]["role"] == "imputato" and s[F.SIDE_KEY]["source"] == "user" and "pending" not in F.held(s)
    # and the side stays for a later proof question
    again = F.turn("Cosa resta da provare per la linea principale?", s, select_call=_no_call, write_call=call)
    assert again["log"]["side"] == "imputato" and not again["log"]["asked_side"]
    assert F.side_stated("Il mio cliente è il convenuto") == "convenuto" and F.side_stated("Cosa devo provare?") == ""
    assert F.side_stated("L'attore ha citato il convenuto") == ""              # two roles named: none stated


def test_the_proof_texts_are_drafts_and_the_old_code_list_is_printed_nowhere():
    cfg = json.dumps(F.config(), ensure_ascii=False)
    for gone in ("nessun elemento risulta mancante", "Elementi ancora da provare", "non sono stati individuati elementi",
                 "Non trattati in questa risposta"):
        assert gone not in cfg
    assert not hasattr(F, "proof_text") and not hasattr(F, "set_aside")
    assert "da approvare dall'avvocato" in F.config()["status"]
    assert set(F.config()["burden_of"].values()) == {"accusa", "civile", "offesa", "amministrativo"}     # 79.19.40.6


def test_the_last_line_offers_at_most_three_items_and_nothing_when_nothing_is_left(state):
    ws = F.held(state)
    assert F.more(ws, []) == ("Posso approfondire anche: la linea principale (art. 901 c.c.); la linea subordinata "
                              "(art. 902 c.c.); l'art. 903 c.c.")
    assert F.more(ws, ["L1", "L2", "A1"]) == "Posso approfondire anche: l'art. 904 c.c.; i profili processuali."
    assert F.more(ws, ["L1", "L2", "A1", "A2"]) == "Posso approfondire anche: i profili processuali."
    assert F.more(ws, ["L1", "L2", "A1", "A2", "P"]) == ""
    assert F.more(ws, ["L1", "L2", "A2", "P"]) == "Posso approfondire anche: l'art. 903 c.c."     # no «c.c..»
    ws["items"] = ws["items"][:1]
    ws["procedure"] = ""
    call, _ = _writer("La difformità risulta dalla consegna (art. 901 c.c.).")
    got = F.turn("Approfondisci la linea principale", state, select_call=_no_call, write_call=call)
    assert got["answer"] == "La difformità risulta dalla consegna (art. 901 c.c.)."       # nothing left: no line


# --- any number of turns; the flow's hook ----------------------------------------------------------------------------------

def test_turns_follow_one_another_and_nothing_leaves_the_set(state):
    for n, message in enumerate(["Approfondisci l'art. 903 c.c.", "Approfondisci la linea subordinata",
                                 "Cosa devo provare?", "Approfondisci l'art. 904 c.c."], 2):
        call, _ = _writer("Risposta.")
        got = F.turn(message, state, select_call=_no_call, write_call=call)
        assert got["log"]["turn"] == n and got["log"]["set_size"] == 4
    assert [x["turn"] for x in F.held(state)["log"]] == [2, 3, 4, 5]
    assert [i["label"] for i in F.held(state)["items"]] == ["901 c.c.", "902 c.c.", "903 c.c.", "904 c.c."]


def test_the_flow_sends_a_later_message_to_the_working_set_only_with_the_flag(state, monkeypatch):
    monkeypatch.setattr(flow, "is_new_case", lambda message: False)
    monkeypatch.setattr(flow, "followup_turn", lambda message, st, t0: {"answer": "x", "kind": F.KIND, "state": st})
    old = []
    monkeypatch.setattr(flow, "parse_reply", lambda message, st: old.append(message) or (_ for _ in ()).throw(
        RuntimeError("the old path")))
    with pytest.raises(RuntimeError):
        flow.follow_up("Approfondisci la linea subordinata", state)          # off: the old path, as before
    monkeypatch.setenv(F.FLAG, "true")
    assert flow.follow_up("Approfondisci la linea subordinata", state)["kind"] == "followup"
    assert flow.follow_up("Parlami dell'art. 910 c.c.", state)["kind"] == "followup"      # a named article too
    bare = {k: v for k, v in state.items() if k != F.STATE_KEY}             # an opinion written without the flag
    with pytest.raises(RuntimeError):
        flow.follow_up("Approfondisci la linea subordinata", bare)
    assert len(old) == 2


def test_the_turn_is_a_reply_of_the_interaction(state, monkeypatch):
    monkeypatch.setattr(F, "write_subset", lambda st, ws, items, procedure, message, call=None, **k: {
        "text": "Risposta (art. 903 c.c.).", "cited_outside_subset": [], "outside_removed": [], "error": ""})
    monkeypatch.setattr(flow, "article_citations", lambda st, text: [])
    got = flow.followup_turn("Approfondisci l'art. 903 c.c.", state, 0.0)
    assert got["kind"] == "followup" and got["answer"].startswith("Risposta (art. 903 c.c.).")
    assert got["state"] is state and state["opinion_text"] == "Parere." and got["interaction"]["state"] == flow.ANSWERED
    from src.chatbot import api
    assert "followup" in api._INTERACTIVE_ANSWER_KINDS


# --- the re-read and the retrieval, on the flow's side ---------------------------------------------------------------------

def test_the_reread_links_the_touched_lines_once_and_rewrites_their_elements(state, monkeypatch):
    from src.rag import analysis_step, issue_records, line_step
    state["additions"] = ["una perizia stima la differenza in 9.000 euro"]
    linked = []

    def link(records, topics, refs, sents):
        linked.append((topics[0]["title"], [list(r) for r in refs], [s["text"] for s in sents][-1]))
        records["901 c.c."]["requisites"][1]["link"] = {"supporting": [sents[-1]["id"]], "contradicting": []}
        return {"topics": [], "total_ms": 1}
    monkeypatch.setattr(flow, "case_sentences", lambda st: st["sentences"] + [
        {"id": "S4", "text": st["additions"][0], "certainty": "accertato"}])
    monkeypatch.setattr(issue_records, "settle", lambda r, by_id: r.update(
        supporting=list((r.get("link") or {}).get("supporting", r.get("supporting") or []))))
    monkeypatch.setattr(analysis_step, "inputs", lambda st: {"marker": True})
    monkeypatch.setattr(line_step, "record_elements", lambda label, inp: [
        {"id": "r0", "eid": "A901cc:E1", "elemento": "la consegna di macchine difformi", "esito": "provato",
         "cita_fatti": []},
        {"id": "r1", "eid": "A901cc:E2", "elemento": "la differenza di valore", "esito": "provato", "cita_fatti": []}]
        if label == "901 c.c." and inp == {"marker": True} else [])
    got = flow.followup_reread(state, ["901 c.c.", "999 c.c."], link=link)
    assert linked == [(flow.FOLLOWUP_LINK_TOPIC, [["901 c.c."]], "una perizia stima la differenza in 9.000 euro")]
    assert list(got) == ["901 c.c."]
    assert got["901 c.c."][1] == {"id": "A901cc:E2", "testo": "la differenza di valore", "esito": "provato",
                                  "fatti": ["una perizia stima la differenza in 9.000 euro"],
                                  "manca": "il valore dei telai consegnati rispetto al campione"}
    assert state["analysis_step"]["analysis"]["elementi"]["901 c.c."][1]["esito"] == "provato"
    assert flow.followup_reread(state, ["999 c.c."], link=_no_call) == {}


def _row(number, text, rubrica="Rubrica"):
    return {"_article": (number, "c.c."), "s": {"name": number, "plain_text": text, "titolo_articolo": rubrica},
            "d": {"id": "CODICE_CIVILE", "name": "Codice Civile"}}


def test_the_retrieval_beyond_the_set_goes_through_grading_and_fit(state, monkeypatch):
    monkeypatch.setenv("APPLICABILITY_FIT", "true")
    fetched, graded, judged = [], [], []

    def fetch(refs):
        fetched.append(list(refs))
        return [_row("910", T910, "Macchine in prova"), _row("911", "Testo dell'art. 911."),
                _row("912", "Articolo abrogato.")]

    def grade(st, rows):
        graded.append([r["_article"][0] for r in rows])
        return [{**r, "_grade": {"910": 2, "911": 1}[r["_article"][0]]} for r in rows]

    def exempting(st, rows):                    # the grader leaves a user-named article ungraded, as in the first turn
        return list(rows)

    def judge(st, posture, labels, have):
        judged.append(list(labels))
        return {"910 c.c.": {"fit": "si", "state": "verified"}}
    got = flow.followup_expand(state, "Parlami degli artt. 910, 911, 912 e 913 c.c.",
                               ["910 c.c.", "911 c.c.", "912 c.c.", "913 c.c."], False, fetch=fetch,
                               search=_no_call, grade=grade, judge=judge)
    assert fetched == [[("910", "c.c."), ("911", "c.c."), ("912", "c.c."), ("913", "c.c.")]]
    assert graded == [["910", "911"]] and judged == [["910 c.c."]]            # the repealed one is not graded
    assert got["rows"] == [{"label": "910 c.c.", "rubrica": "Macchine in prova", "text": T910, "grade": 2, "fit": "si"}]
    assert (got["lacking"], got["abrogated"], got["not_passed"]) == (["913 c.c."], ["912 c.c."], ["911 c.c."])
    assert state["rows"][-1]["_article"] == ["910", "c.c."]
    named = flow.followup_expand(_state(), "Parlami dell'art. 910 c.c.", ["910 c.c."], False,
                                 fetch=lambda refs: [_row("910", T910, "Macchine in prova")], grade=exempting,
                                 judge=lambda st, posture, labels, have: {"910 c.c.": {"fit": "dipende",
                                                                                      "state": "verified"}})
    assert named["rows"] == [{"label": "910 c.c.", "rubrica": "Macchine in prova", "text": T910, "grade": None,
                              "fit": "dipende"}] and named["not_passed"] == []
    ws = {"items": [], "turn": 2}
    assert F.add_items(ws, named["rows"], 2)[0]["status"] == (
        "aggiunto al turno 2 dalla ricerca per la domanda dell'utente: articolo nominato dall'utente, giudizio di "
        "applicabilità: dipende")
    refused = flow.followup_expand(_state(), "Parlami dell'art. 910 c.c.", ["910 c.c."], False,
                                   fetch=lambda refs: [_row("910", T910)], grade=exempting,
                                   judge=lambda st, posture, labels, have: {"910 c.c.": {"fit": "no",
                                                                                        "state": "verified"}})
    # 79.19.40.1: refused by the fit -- its text for the turn's answer, never a row of the set
    assert refused["rows"] == [] and refused["not_passed"] == []
    assert refused["untied"] == [{"label": "910 c.c.", "rubrica": "Rubrica", "text": T910, "grade": None, "fit": "no"}]


def test_a_verified_no_keeps_a_grade_2_article_out_and_the_search_marks_what_the_set_holds(state, monkeypatch):
    monkeypatch.setenv("APPLICABILITY_FIT", "true")
    search = lambda question, k: [_row("904", T904), _row("910", T910), _row("911", "Testo dell'art. 911.")]
    grade = lambda st, rows: [{**r, "_grade": 2} for r in rows]
    judge = lambda st, posture, labels, have: {"910 c.c.": {"fit": "no", "state": "verified"},
                                               "911 c.c.": {"fit": "no", "state": "verified_weak"}}
    got = flow.followup_expand(state, "E il trasporto?", [], True, fetch=_no_call, search=search, grade=grade,
                               judge=judge)
    assert [r["label"] for r in got["rows"]] == ["911 c.c."]                 # a weak «no» removes nothing
    assert got["in_set"] == ["904 c.c."] and got["searched"] == ["904 c.c.", "910 c.c.", "911 c.c."]
    assert got["not_passed"] == [] and got["lacking"] == []                  # none of them was named


# --- 79.19.40.1 ------------------------------------------------------------------------------------------------------------

def test_a_named_article_the_fit_does_not_tie_to_the_facts_is_answered_from_its_text(state):
    expand = lambda st, message, named, free: {"rows": [], "untied": [
        {"label": "910 c.c.", "rubrica": "Macchine in prova", "text": T910, "grade": None, "fit": "no"}]}
    call, seen = _writer("Chi riceve macchine in prova le custodisce fino alla restituzione (art. 910 c.c.).")
    got = F.turn("Parlami dell'art. 910 c.c.", state, select_call=_no_call, write_call=call, expand=expand)
    # 79.19.40.2: the call receives the article's text and the question only -- no case, no facts, no lines
    human, system = seen[0][0][1].content, seen[0][0][0].content
    assert human == ("TESTI DEGLI ARTICOLI:\n\nARTICOLO: 910 c.c. — Macchine in prova\nSTATO: nominato dall'utente: "
                     f"illustrane il contenuto\n{T910}\n\nDOMANDA DELL'UTENTE:\nParlami dell'art. 910 c.c.")
    assert "Tessitura" not in human + system and "CASO" not in human
    assert system.startswith(F.config()["prompt_untied"][0]) and W.NO_RULINGS_RAIL in system
    parts = got["answer"].split("\n\n")
    assert parts[0] == F.config()["answers"]["untied"].format(article="910 c.c.") == (
        "L'art. 910 c.c. non è stato collegato ai fatti del caso descritto: la risposta ne illustra il contenuto, non "
        "la sua applicazione al caso.")
    assert parts[1] == "Chi riceve macchine in prova le custodisce fino alla restituzione (art. 910 c.c.)."
    assert len(F.held(state)["items"]) == 4                                  # it did not join the set
    assert {k: got["log"][k] for k in ("kept", "expanded", "added", "cited_outside_subset", "untied")} == {
        "kept": 1, "expanded": True, "added": 0, "cited_outside_subset": 0, "untied": ["910 c.c."]}
    assert "linea principale (art. 901 c.c.)" in parts[-1]                   # the whole set was set aside
    # the guards unchanged: a sentence citing another article goes
    call, _ = _writer("L'articolo impone la custodia (art. 910 c.c.). Si veda anche l'art. 901 c.c. sul campione.")
    got = F.turn("Parlami dell'art. 910 c.c.", state, select_call=_no_call, write_call=call, expand=expand)
    assert got["answer"].split("\n\n")[1] == "L'articolo impone la custodia (art. 910 c.c.)."
    # named with an article of the set: two calls, the set's with the case, the untied one without
    call, seen = _writer("Risposta.")
    F.turn("Parlami degli artt. 903 c.c. e 910 c.c.", state, select_call=_no_call, write_call=call, expand=expand)
    assert len(seen) == 2 and CASE in seen[0][0][1].content and T903 in seen[0][0][1].content
    assert CASE not in seen[1][0][1].content and T903 not in seen[1][0][1].content and T910 in seen[1][0][1].content


def test_a_mapping_that_returns_more_than_the_lines_is_capped_to_the_lines(state):
    everything = '{"ids": ["L1", "L2", "A1", "A2", "P"], "fuori": false, "fatto": ""}'
    got = F.select("Quali sono i punti deboli della mia posizione?", F.held(state), call=lambda m, t: everything)
    assert (got["ids"], got["capped"], got["how"]) == (["L1", "L2"], 3, "model")
    others = F.select("Quali sono i punti deboli?", F.held(state),
                      call=lambda m, t: '{"ids": ["L1", "A1", "A2"], "fuori": false}')
    assert others["ids"] == ["L1", "L2"] and others["capped"] == 2
    within = F.select("Il fornitore può sostituire i telai?", F.held(state),
                      call=lambda m, t: '{"ids": ["A1", "A2"], "fuori": false}')
    assert within["ids"] == ["A1", "A2"] and within["capped"] == 0            # no more than the lines: as mapped
    named = F.select("Per l'art. 904 c.c.: quali sono i punti deboli della mia posizione nel complesso?",
                     F.held(state), call=lambda m, t: everything)
    assert named["ids"] == ["L1", "L2", "A2"]                                # what the message names by code stays
    call, _ = _writer("Il punto debole è la differenza di valore (art. 901 c.c.).")
    turn = F.turn("Quali sono i punti deboli della mia posizione?", state, select_call=lambda m, t: everything,
                  write_call=call)
    assert turn["log"]["kept"] == 2 and turn["log"]["capped"] == 3
    assert turn["answer"].endswith("Posso approfondire anche: l'art. 903 c.c.; l'art. 904 c.c.; i profili processuali.")


def test_a_line_with_no_step_elements_takes_its_record_s_requisites_as_the_writer_s_material():
    s = _state()
    del s["analysis_step"]["analysis"]["elementi"]["902 c.c."]
    s["records"]["902 c.c."]["requisites"] = [
        {"id": "r0", "text": "la denuncia entro trenta giorni", "status": "provato", "supporting": ["S3"]},
        {"id": "r1", "text": "la consegna delle macchine", "status": "da provare", "supporting": [],
         "missing": "la data della consegna"}]
    F.build(s, _texts(), RENDERED)
    sub = F.held(s)["items"][1]
    assert [(e["testo"], e["esito"]) for e in sub["elements"]] == [("la denuncia entro trenta giorni", "provato"),
                                                                  ("la consegna delle macchine", "da_provare")]
    call, seen = _writer("Resta da provare la data della consegna (art. 902 c.c.).")
    F.turn("Cosa resta da provare per la linea subordinata?", s, select_call=_no_call, write_call=call,
           side=lambda st: "attore")
    assert "- la consegna delle macchine: da provare (manca: la data della consegna)" in seen[0][0][1].content
    bare = _state()                                                          # neither elements nor requisites:
    del bare["analysis_step"]["analysis"]["elementi"]["902 c.c."]            # the line's text alone is the material
    F.build(bare, _texts(), RENDERED)
    call, seen = _writer("Va provata la denuncia nei trenta giorni (art. 902 c.c.).")
    said = F.turn("Cosa resta da provare per la linea subordinata?", bare, select_call=_no_call, write_call=call,
                  side=lambda st: "attore")["answer"]
    assert T902 in seen[0][0][1].content and "ELEMENTI" not in seen[0][0][1].content
    assert "non sono stati letti" not in said and "elementi distinti" not in said


def test_a_fact_mapped_to_the_procedural_section_alone_recomputes_and_prints_it(state):
    asked = []
    new = "**Termini**\n- prescrizione ordinaria: 10 anni (art. 2946 c.c.), interrotta dalla diffida del 2 aprile"

    def procedure(st, message, fact):
        asked.append(fact)
        st["additions"] = list(st.get("additions") or []) + [fact]
        return {"rendered": new, "changed": True, "changes": []}
    only_p = lambda m, t: json.dumps({"ids": ["P"], "fuori": False, "fatto": "ho inviato una diffida il 2 aprile"})
    got = F.turn("Sui termini: ho inviato una diffida il 2 aprile.", state, select_call=only_p, write_call=_no_call,
                 reread=_no_call, procedure=procedure)
    assert asked == ["ho inviato una diffida il 2 aprile"] and F.held(state)["procedure"] == new
    assert got["answer"] == (
        "Fatto aggiunto al caso: «ho inviato una diffida il 2 aprile».\n"
        "I profili processuali sono stati ricalcolati con questo fatto.\n\n"
        f"**Profili processuali e termini**\n\n{new}\n\n"
        "Posso approfondire anche: la linea principale (art. 901 c.c.); la linea subordinata (art. 902 c.c.); "
        "l'art. 903 c.c.")
    assert got["log"]["procedure_recomputed"] is True and not got["log"]["writer_called"] and got["log"]["reread"] == []
    same = lambda st, message, fact: {"rendered": new, "changed": False}
    again = F.turn("Sui termini: ho inviato una diffida il 2 aprile.", state, select_call=only_p, write_call=_no_call,
                   procedure=same)
    assert "sono stati ricalcolati con questo fatto: non cambiano." in again["answer"]
    # a fact mapped to a line too is the lines' re-read, as before
    with_line = lambda m, t: json.dumps({"ids": ["L1", "P"], "fuori": False, "fatto": "ho inviato una diffida il 2 aprile"})
    call, _ = _writer("Risposta (art. 901 c.c.).")
    read = []
    F.turn("Sui termini: ho inviato una diffida il 2 aprile.", state, select_call=with_line, write_call=call,
           reread=lambda st, labels: read.append(labels) or {}, procedure=_no_call)
    assert read == [["901 c.c."]]


def test_the_flow_recomputes_the_section_on_the_first_turn_s_input_with_the_new_signals(state, monkeypatch):
    ws = F.held(state)
    assert flow.followup_procedure(state, "m", "un fatto") is None           # an opinion saved without the input
    ws["procedure_input"] = {"analysis": {"posture": {"rito": "civile"}, "offences": []}, "who": "Tessitura Blu attrice"}
    state["analysis"] = {"fact_signals": {"facts": {"events": []}, "terms": [{"id": "x"}]}}
    calls = []
    monkeypatch.setattr(flow, "recompute", lambda st: calls.append(list(st["additions"])) or ["termini"])
    monkeypatch.setattr(flow, "apply_reply", lambda st, parsed: (_ for _ in ()).throw(AssertionError("not a reply")))

    def render(analysis_p, who):
        assert who == "Tessitura Blu attrice" and analysis_p["posture"] == {"rito": "civile"}
        assert analysis_p["fact_signals"]["terms"] == [{"id": "x"}]          # the state's signals, as recomputed
        return "**Termini**\n- nuovo termine"
    got = flow.followup_procedure(state, "m", "un fatto", parse=lambda m, st: {}, render=render)
    assert calls == [["un fatto"]] and got == {"rendered": "**Termini**\n- nuovo termine", "changed": True,
                                               "changes": ["termini"]}
    applied = []
    monkeypatch.setattr(flow, "apply_reply", lambda st, parsed: applied.append(parsed) or st.setdefault(
        "additions", []).append("detto") or ["x"])
    flow.followup_procedure(state, "m", "un fatto", parse=lambda m, st: {"statements": ["detto"]}, render=render)
    assert applied == [{"statements": ["detto"]}] and len(calls) == 1         # the reply's own machinery, no second run
    assert flow.followup_procedure(state, "m", "f", parse=lambda m, st: {}, render=lambda a, w: "") is None


def test_the_flow_reads_the_side_from_the_frame_only(state, monkeypatch):
    from src.rag import case_frame
    assert flow.followup_side(state) == ""                                   # no frame held
    monkeypatch.setattr(case_frame, "held", lambda st: {"frame": {}})
    monkeypatch.setattr(case_frame, "bound", lambda st, field: {"ruolo": "imputato"}[field])
    assert flow.followup_side(state) == "imputato"
    monkeypatch.setattr(case_frame, "bound", lambda st, field: "sconosciuto")
    assert flow.followup_side(state) == ""
    monkeypatch.setattr(case_frame, "bound", lambda st, field: None)
    assert flow.followup_side(state) == ""


def test_the_copy_review_lists_the_note_and_the_follow_up_s_printed_texts():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import copy_export
    rows = {k: t for k, t, _ in copy_export.data_rows()}
    assert rows["data/opinion_note.note"] == N.note() and rows["data/opinion_note.closing"] == N.data()["closing"]
    assert rows["data/opinion_note.line_names.linea_principale"] == "la linea principale"
    for key, text in F.config()["answers"].items():
        if isinstance(text, str):
            assert rows[f"data/followup.answers.{key}"] == text
    assert rows["data/followup.answers.beyond_verb.one"] == "è stato aggiunto"
    assert not any(k.startswith("data/followup.prompt") or k.startswith("data/followup.labels") for k in rows)
    review = (Path(__file__).resolve().parent.parent / "docs" / "copy_review.md").read_text(encoding="utf-8")
    assert "`data/opinion_note.note`" in review and "`data/followup.answers.untied`" in review


# --- the two-turn count script -----------------------------------------------------------------------------------------------

def test_the_two_turn_script_counts_each_second_turn_from_the_same_working_set(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import followup_two_turn as script

    class Flow:
        def request_case_first(self, text):
            s = _state()
            F.build(s, _texts(), RENDERED)
            return {"answer": "Parere.", "kind": "answer", "state": s}

        def follow_up(self, message, st):
            got = F.turn(message, st, select_call=lambda m, t: '{"ids": ["L1"], "fuori": false, "fatto": ""}',
                         write_call=lambda m, t: "Risposta (art. 901 c.c.).",
                         expand=lambda s, m, named, free: {"rows": [], "lacking": list(named)})
            return {"answer": got["answer"], "kind": F.KIND, "state": st}
    for flag in ("OPINION_WRITER", "FOLLOWUP_NARROW", "OPINION_NOTE"):
        monkeypatch.setenv(flag, "")                                         # main() sets them: restored after the test
    out = tmp_path / "out.json"
    got = script.main(["--out", str(out), "--md", str(tmp_path / "out.md")], flow=Flow(), followup=F,
                      cases=[{"id": "civ_vizi_barca", "text": CASE}])
    rows = got["results"][0]["turns"]
    assert [r["kind"] for r in rows] == [k for k, _ in script.SECOND]
    assert all(r["turn"] == 2 and r["set_size"] == 4 and r["cited_outside_subset"] == 0 for r in rows)
    assert json.loads(out.read_text(encoding="utf-8"))["results"][0]["set_size"] == 4
    assert "articles cited outside the subset, total: 0 (must be 0)" in (tmp_path / "out.md").read_text(encoding="utf-8")
