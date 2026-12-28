"""79.19.40.77: rulings by issue, the passage by the model, every outcome article searched, the rulings logged whole.
Invented articles (9201-9203 c.p., 9101 c.c.), invented rulings, names and facts only: no real article text, no case
tried before, no graph, no model (every search and call a stub)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_choice as LC  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import rulings as R  # noqa: E402
from src.rag import rulings_by_issue as RI  # noqa: E402
from src.rag import verbose_logger  # noqa: E402
from src.rag import writer_plan as WP  # noqa: E402


@pytest.fixture
def logs(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: got.append((event, data)))
    return got


def _on(monkeypatch, *flags):
    for f in flags:
        monkeypatch.setenv(f, "true")


# --- the invented corpus ----------------------------------------------------------------------------------------------

LABEL = "9201 c.p."
ROWS = [{"_article": ("9201", "c.p."), "d": {"id": "CP"}, "s": {"name": "9201"}}]
# no sentence shares a noun with the element, none states a rule by the patterns: the sentence filters leave nothing
BARE_TEXT = ("La Corte territoriale ha esaminato gli atti del giudizio con la dovuta attenzione e senza omissioni. "
             "Nel merito la consegna materiale della merce al vettore non esaurisce gli obblighi assunti dal mittente. "
             "Le spese del grado seguono la soccombenza e sono liquidate come in dispositivo finale.")


def _ctx():
    return {"records": {LABEL: {"rubrica": "", "requisites": [
        {"id": "R1", "text": "occultamento fittizio del patrimonio", "status": "da provare", "kind": "requisito"}]}},
        "case": "Tizio affida la merce a Caio, vettore.", "candidates": [{"id": "step_aside", "contesta": []}],
        "assessment": {}}


def _ruling_row(i, section="50", act="S"):
    return {"ruling": f"RX{i}", "file_name": f"snpen@s{section}@a2024@n{i:05d}@t{act}.clean.pdf", "name": "",
            "document_number": "1", "date_enacted": "2024-03-0%d" % (i % 9 + 1), "linked": True,
            "section": f"SX{i}", "abstract": "consegna merce vettore"}


class Session:
    def __init__(self, rows, texts):
        self.rows, self.text_of, self.reads = rows, texts, []

    def run(self, query, **kw):
        if "CITES" in query:
            rows = self.rows
        else:
            self.reads.append(list(kw["ids"]))
            rows = [{"section": i, "plain_text": self.text_of.get(i, "")} for i in kw["ids"]]

        class Res:
            def data(self_inner):
                return rows
        return Res()


def _link(frase="P1.2"):
    seen = []

    def call(messages, max_tokens):
        seen.append(messages[-1].content)
        return {"P1": {"frase": frase, "elemento": "R1", "pertinenza": 2, "verso": "neutro"}}
    return seen, call


# --- part 2: RULINGS_PASSAGE_BY_MODEL ----------------------------------------------------------------------------------

def test_off_a_ruling_with_no_candidate_sentence_reaches_the_call_bare():
    seen, call = _link()
    rec = R.build(_ctx(), ROWS, Session([_ruling_row(1)], {"SX1": BARE_TEXT}), call=call)
    assert "(nessuna)" in seen[0] and "rescued" not in rec["log"] and R.RESCUE_EVENT not in rec["log"]
    assert rec["kept"][0]["passage"] == "" and "rescued" not in rec["kept"][0]
    assert "by_article" not in rec["log"]


def test_on_its_sentences_go_numbered_and_the_model_picks_the_passage(monkeypatch, logs):
    _on(monkeypatch, R.MODEL_FLAG)
    seen, call = _link("P1.2")
    rec = R.build(_ctx(), ROWS, Session([_ruling_row(1)], {"SX1": BARE_TEXT}), call=call)
    assert "[P1.1] La Corte territoriale" in seen[0] and "[P1.3] Le spese" in seen[0]
    picked = rec["kept"][0]
    assert picked["passage"].startswith("Nel merito la consegna") and picked["rescued"] is True
    assert not R.quotable(picked["passage"], _ctx()["records"][LABEL]["requisites"][0])   # the patterns would drop it
    got = rec["log"][R.RESCUE_EVENT]
    assert got["rulings"] == 1 and got["sentences"] == 3 and got["tokens"] > 0 and got["trimmed"] == 0
    assert got["by_article"] == {LABEL: {"rulings": 1, "sentences": 3}}
    assert any(e == R.RESCUE_EVENT for e, _ in logs)


def test_the_cap_and_the_window_around_the_article():
    text = " ".join(f"Frase numero {i} del testo della motivazione, scritta per la prova." for i in range(1, 30))
    text += " Ai sensi dell'art. 9201 c.p. la regola si applica anche al vettore. " + text
    got = R.numbered_sentences(text, LABEL, None, 4)
    assert len(got) == 4 and any("9201" in s for s in got)
    assert len(R.numbered_sentences(text, LABEL)) == R.PASSAGE_MAX_DEFAULT


def test_the_rescue_cap_setting(monkeypatch):
    monkeypatch.setenv(R.RESCUE_SETTING, "2")
    assert R.rescue_n() == 2
    monkeypatch.setenv(R.RESCUE_SETTING, "zero")
    assert R.rescue_n() == R.RESCUE_DEFAULT
    monkeypatch.setenv(R.RESCUE_SETTING, "-1")
    assert R.rescue_n() == R.RESCUE_DEFAULT


def test_the_material_is_kept_inside_the_context(monkeypatch):
    _on(monkeypatch, R.MODEL_FLAG)
    long_text = " ".join(f"Nel giudizio numero {i} la merce del mittente fu affidata al vettore per la consegna."
                         for i in range(1, 12))
    monkeypatch.setattr(R, "passage_budget_tokens", lambda: R.LINK_TOKENS + R._tokens(len(R._LINK_SYSTEM)) + 120)
    seen, call = _link("P1.1")
    rec = R.build(_ctx(), ROWS, Session([_ruling_row(1)], {"SX1": long_text}), call=call)
    got = rec["log"][R.RESCUE_EVENT]
    assert got["trimmed"] > 0 and got["sentences"] == R.rescue_n() - got["trimmed"]
    assert R._tokens(len(seen[0])) <= 120


def test_a_ruling_past_the_read_ones_has_its_text_read(monkeypatch):
    _on(monkeypatch, R.MODEL_FLAG)
    monkeypatch.setattr(R, "PRESELECT_PER_ARTICLE", 0)
    session = Session([_ruling_row(1)], {"SX1": BARE_TEXT})
    seen, call = _link("P1.2")
    rec = R.build(_ctx(), ROWS, session, call=call)
    assert ["SX1"] in session.reads and rec["kept"][0]["passage"].startswith("Nel merito")


# --- part 1: RULINGS_BY_ISSUE ----------------------------------------------------------------------------------------

ISSUE_TEXT = ("Il ricorrente lamenta la violazione della norma sul vettore. "
              "La responsabilità del vettore per la perdita della merce sussiste anche quando il mittente abbia "
              "omesso di dichiararne il valore. "
              "Tale principio esclude che la clausola di esonero operi contro il mittente in buona fede. "
              "Il ricorso va pertanto rigettato e le spese seguono la soccombenza.")
INADMISSIBLE_TEXT = ("Il ricorso è proposto per motivi non consentiti dalla legge in sede di legittimità. "
                     "La Corte dichiara inammissibile il ricorso e condanna il ricorrente al pagamento delle spese.")


def _issue_state(**extra):
    st = {"records": {LABEL: {"rubrica": "Perdita della merce affidata", "issue": "responsabilità del vettore",
                              "grade": 3, "requisites": []}},
          "analysis": {"frame": {"central_issue_candidates": [{"nome": "esonero del vettore"}]},
                       RI.MAP_ISSUES_KEY: ["clausola di esonero", "valore dichiarato"]},
          "sentences": [{"id": "S1", "text": "Caio, vettore, perse la merce di Tizio."},
                        {"id": "S2", "text": "Tizio non dichiarò il valore della merce."}],
          "rulings_record": {"kept": [{"id": "RX9", "article": LABEL, "estremi": "Cass. pen., Sez. 5, n. 9/2024",
                                       "passage": "Una massima già scelta per citazione dell'articolo."}],
                             "checked": True, "landmarks": {}},
          "rulings_check": {"kept": [], "dropped": []}}
    st.update(extra)
    return st


def _search_rows():
    """79.19.40.78: the words' index gives ruling ids and scores; the text is read on the sections (_section_rows)."""
    return [{"ruling": "RX2", "score": 9.0}, {"ruling": "RX2", "score": 8.0}, {"ruling": "RX3", "score": 12.0},
            {"ruling": "RX9", "score": 11.0}, {"ruling": "RX4", "score": 7.0}, {"ruling": "RX5", "score": 5.0}]


def _section_rows(ids=None):
    files = {"RX2": _ruling_row(2)["file_name"], "RX3": _ruling_row(3, section="70", act="O")["file_name"],
             "RX4": "nessun_nome.pdf", "RX5": _ruling_row(5)["file_name"], "RX9": _ruling_row(9)["file_name"]}
    texts = {"RX2": ISSUE_TEXT, "RX3": INADMISSIBLE_TEXT, "RX4": ISSUE_TEXT,
             "RX5": ISSUE_TEXT.replace("vettore", "spedizioniere"), "RX9": ISSUE_TEXT}
    out = []
    for rid in ids or list(files):
        if rid in files:
            out.append({"ruling": rid, "file_name": files[rid], "name": "", "date_enacted": None,
                        "section": f"{rid}-1", "section_name": "1", "heading": "", "plain_text": texts[rid]})
    return out


def _merged(ids=("RX3", "RX9", "RX2", "RX4", "RX5"), exclude=("RX9",)):
    return RI.merge_channels({"words": {r: 1.0 - i / 10 for i, r in enumerate(ids)}}, exclude)[0]


def _verified():
    return {"analysis": {"linea_principale": {"articolo": LABEL}}}


def test_off_nothing_runs_and_nothing_changes(monkeypatch):
    st = _issue_state()
    before = json.dumps(st, sort_keys=True, default=str)
    assert RI.attach(st, _verified(), "Caso.", search=lambda q, n: 1 / 0) is None
    assert json.dumps(st, sort_keys=True, default=str) == before


def test_the_issue_its_parts_and_the_query():
    parts = RI.issue_parts(_issue_state(), LABEL)
    assert parts["grading"] == ["responsabilità del vettore"] and parts["central"] == ["esonero del vettore"]
    assert parts["map"] == ["clausola di esonero", "valore dichiarato"] and parts["chosen"] == []
    assert RI.issue_text(parts).startswith("responsabilità del vettore; esonero del vettore")
    q = RI.query_text(parts)
    assert q.split() == list(dict.fromkeys(q.split())) and "vettore" in q and "del" not in q.split()
    assert len(q.split()) <= RI.QUERY_WORDS and not any(c in q for c in '+-&|!(){}[]^"~*?:\\/')


def test_on_the_chosen_path_the_chosen_titles_and_the_lawyers_words(monkeypatch):
    monkeypatch.setattr(LC, "chosen", lambda st: {"articles": [LABEL], "words": "puntare sulla buona fede del mittente",
                                                  "conclusion": "risarcimento integrale"})
    parts = RI.issue_parts(_issue_state(), LABEL)
    assert parts["chosen"] == ["Perdita della merce affidata", "puntare sulla buona fede del mittente",
                               "risarcimento integrale"]
    q = RI.query_text(parts)
    assert "buona" in q.split() and "risarcimento" in q.split() and "perdita" in q.split()


def test_candidates_kept_and_unparsed_out_an_inadmissibility_order_last():
    merged = _merged()
    cands, counts = RI.candidates(merged, _section_rows(), LABEL, 4, RI._stems("vettore merce"))
    assert [c["id"] for c in cands] == ["RX2", "RX5", "RX3"]
    assert counts["unparsed"] == 1 and counts["inadmissible_last"] == 1 and counts["read"] == 4
    assert cands[-1]["inadmissible_only"] and cands[0]["numbered"][1].startswith("La responsabilità del vettore")


def test_an_order_that_states_a_principle_is_not_ranked_last():
    rows = [{**_section_rows(["RX3"])[0], "plain_text": INADMISSIBLE_TEXT + " Il ricorso va dichiarato inammissibile, "
             "ma si enuncia il seguente principio di diritto sul vettore."}] + _section_rows(["RX2"])
    cands, _ = RI.candidates(_merged(("RX3", "RX2"), ()), rows, LABEL, 4, set())
    assert [c["id"] for c in cands] == ["RX3", "RX2"] and not cands[0]["inadmissible_only"]


def test_the_reply_read_at_most_two_rulings_and_three_sentences():
    cands, _ = RI.candidates(_merged(), _section_rows(), LABEL, 4, set())
    got, invalid = RI.picks({"pronunce": [{"pronuncia": "D1", "frasi": ["P3", "P2", "P2", "P9"]},
                                          {"pronuncia": "D7", "frasi": ["P1"]},
                                          {"pronuncia": "D2", "frasi": ["P1", "P2", "P3", "P4"]},
                                          {"pronuncia": "D3", "frasi": ["P1"]}]}, cands)
    assert [p["candidate"]["id"] for p in got] == ["RX2", "RX5"]
    assert got[0]["frasi"] == ["P2", "P3"] and got[1]["frasi"] == ["P1", "P2", "P3"]
    assert got[0]["passage"].startswith("La responsabilità") and "Tale principio" in got[0]["passage"]
    assert "D1.P9" in invalid and "D7" in invalid
    assert RI.picks({"pronunce": []}, cands) == ([], []) and RI.picks("nonsense", cands) == ([], [])


def _issue_call(reply):
    seen = []

    def call(messages, max_tokens):
        seen.append((messages[0].content, messages[-1].content, max_tokens))
        return reply
    return seen, call


def _check(*answers):
    seen = []

    def call(messages, max_tokens):
        seen.append(messages[-1].content)
        return "\n".join(json.dumps({"id": f"R{i}", "riguarda": a, "frase": "S1"}) for i, a in enumerate(answers, 1))
    return seen, call


def _no_meaning(text, k):
    return [], []


def test_on_the_issue_searched_one_call_then_the_check_and_the_kept_joined(monkeypatch, logs):
    _on(monkeypatch, RI.FLAG, R.FLAG)
    st = _issue_state()
    queries = []
    seen, call = _issue_call({"pronunce": [{"pronuncia": "D1", "frasi": ["P2", "P3"]},
                                           {"pronuncia": "D2", "frasi": ["P2"]}]})
    checks, check = _check("sì", "no")
    log = RI.attach(st, _verified(), "Caso.", search=lambda q, n: queries.append((q, n)) or _search_rows(), call=call,
                    check_call=check, meaning=_no_meaning, read_sections=_section_rows)
    assert queries and queries[0][1] == RI.FETCH_SECTIONS and "vettore" in queries[0][0]
    assert len(seen) == 1 and seen[0][0] == RI.SYSTEM and "QUESTIONE: responsabilità del vettore" in seen[0][1]
    assert "PRONUNCIA [D1] — Cass. pen., Sez. 5, n. 2/2024" in seen[0][1] and seen[0][2] == RI.CALL_TOKENS
    assert len(checks) == 1 and log["calls"] == 2 and log["searches"] == 1
    kept = st["rulings_record"]["kept"]
    assert [r["id"] for r in kept] == ["RX9", "RX2"] and kept[1]["channel"] == RI.CHANNEL
    assert kept[1]["frase"] == "S1" and kept[1]["issue"].startswith("responsabilità del vettore")
    one = log["outcomes"][0]
    assert one["to_writer"][0].startswith("Cass. pen., Sez. 5, n. 2/2024")
    assert one["found"]["excluded"] == 1 and len(one["sent"]) == 3 and one["tokens_in"] > 0
    assert st[RI.STATE_KEY] is log and any(e == RI.EVENT for e, _ in logs)


def test_on_no_principle_no_passage_and_the_rubrica_filter_never_applies(monkeypatch):
    _on(monkeypatch, RI.FLAG, R.FLAG)
    st = _issue_state()
    seen, call = _issue_call({"pronunce": []})
    log = RI.attach(st, _verified(), "Caso.", search=lambda q, n: _search_rows(), call=call,
                    check_call=lambda m, t: 1 / 0, meaning=_no_meaning, read_sections=_section_rows)
    assert log["outcomes"][0]["why"] == "nessun principio" and log["check"]["calls"] == 0
    assert [r["id"] for r in st["rulings_record"]["kept"]] == ["RX9"]
    # the spedizioniere ruling never names the rubrica's head noun, yet it is sent: no rubrica filter on the channel
    assert "Cass. pen., Sez. 5, n. 5/2024" in seen[0][1]


def test_on_a_failed_search_or_call_is_logged_and_nothing_is_added(monkeypatch):
    _on(monkeypatch, RI.FLAG, R.FLAG)
    st = _issue_state()
    st["analysis"].pop(RI.MAP_SIMS_KEY, None)
    log = RI.attach(st, _verified(), "Caso.")          # conftest: every default search refuses
    assert log["outcomes"][0]["why"] == "ricerca fallita" and len(st["rulings_record"]["kept"]) == 1
    log = RI.attach(st, _verified(), "Caso.", search=lambda q, n: _search_rows(), meaning=_no_meaning,
                    read_sections=_section_rows)         # the default call refuses
    assert log["outcomes"][0]["why"] == "chiamata fallita"


def test_on_without_a_rulings_check_nothing(monkeypatch):
    _on(monkeypatch, RI.FLAG, R.FLAG)
    st = _issue_state()
    st.pop("rulings_check")
    assert RI.attach(st, _verified(), "Caso.", search=lambda q, n: 1 / 0) is None


def test_the_writer_gets_them_under_their_own_lead_and_rule(monkeypatch):
    record = {"checked": True, "landmarks": {}, "kept": [
        {"id": "RX9", "article": LABEL, "estremi": "Cass. pen., Sez. 5, n. 9/2024", "passage": "Una massima per citazione.",
         "frase": "S1"},
        {"id": "RX2", "article": LABEL, "estremi": "Cass. pen., Sez. 5, n. 2/2024", "passage": "La responsabilità del "
         "vettore sussiste anche senza dichiarazione del valore.", "frase": "S2", "channel": "issue",
         "issue": "responsabilità del vettore"}]}
    assert [p["estremi"] for p in R.writer_passages(record)[LABEL]] == ["Cass. pen., Sez. 5, n. 9/2024"]
    on_issue = R.issue_passages(record)[LABEL]
    assert on_issue[0]["issue"] is True and on_issue[0]["questione"] == "responsabilità del vettore"
    t = {"label": LABEL, "text": "Testo inventato.", "sources": True,
         "passages": R.writer_passages(record)[LABEL] + on_issue}
    block = O.article_block(t)
    assert O.SOURCES_LEAD in block and O.ISSUE_LEAD.format(issue="responsabilità del vettore") in block
    assert block.index(O.SOURCES_LEAD) < block.index("PRONUNCE SULLA QUESTIONE")
    assert block.count("n. 2/2024") == 1 and block.count("n. 9/2024") == 1
    texts = [t]
    assert O.issue_given(texts) and O.case_rulings(texts) == {LABEL: ["Cass. pen., Sez. 5, n. 9/2024"]}
    assert O.ISSUE_RULE in O.system_text(True, issue_rulings=True)
    assert O.system_text(True) == O.system_text(True, issue_rulings=False) and O.ISSUE_RULE not in O.system_text(True)
    assert O.ISSUE_RULE not in O.system_text(False, issue_rulings=True)      # no rulings given: the rail as before


def test_annotate_adds_them_after_every_other_group(monkeypatch):
    monkeypatch.setattr(R, "reasoning", lambda: False)
    st = {"rulings_check": {}, "rulings_record": {"checked": True, "landmarks": {}, "kept": [
        {"id": "RX2", "article": LABEL, "estremi": "Cass. pen., Sez. 5, n. 2/2024", "passage": "La responsabilità del "
         "vettore sussiste.", "frase": "S1", "channel": "issue", "issue": "responsabilità del vettore"}]},
        "sentences": [{"id": "S1", "text": "Caio perse la merce."}], "records": {}}
    out = O.annotate([{"label": LABEL, "text": "Testo inventato."}], {}, None, st)
    assert out[0]["sources"] is True and out[0]["passages"][0]["issue"] and out[0]["passages"][0]["fatto"]
    assert "PRONUNCE SULLA QUESTIONE" in O.article_block(out[0])


def test_the_map_issues_are_kept_only_with_the_switch(monkeypatch):
    from src.rag import ruling_cards, source_tiers as ST, vote_pool as V
    monkeypatch.setattr(V, "idf_table", lambda d, db: ({}, 1.0))
    monkeypatch.setattr(V, "_similar_rulings", lambda s, t, i, k: ([], []))
    monkeypatch.setattr(V, "distinct_counts", lambda a, b: {})
    monkeypatch.setattr(V, "ruling_sims", lambda a, b: {"RX1": 0.9})
    monkeypatch.setattr(V, "_citations", lambda s, top: {})
    monkeypatch.setattr(V, "_card_refs", lambda: {})
    monkeypatch.setattr(V, "filter_areas", lambda a: [])
    monkeypatch.setattr(V, "filter_refs", lambda v, a, p, t: ({}, {}))
    monkeypatch.setattr(V, "vote_scores", lambda *a: {})
    monkeypatch.setattr(V, "vote_stats", lambda *a: {})

    class Store:
        cards = [{"id": "RX1", "issues": ["esonero del vettore"]}]
    monkeypatch.setattr(ruling_cards, "store", lambda: Store())
    off = {}
    ST.ruling_map(None, None, "db", "Caso.", "idx", off)
    assert RI.MAP_ISSUES_KEY not in off and off[V.SIMILAR_KEY] == ["RX1"]
    _on(monkeypatch, RI.FLAG)
    on = {}
    ST.ruling_map(None, None, "db", "Caso.", "idx", on)
    assert on[RI.MAP_ISSUES_KEY] == ["esonero del vettore"]


def test_the_hooks_sit_after_the_rulings_check_on_both_paths():
    import inspect
    src = inspect.getsource(flow._answer_finish)
    assert src.count("rulings_by_issue.attach(state, verified, case)") == 2
    for at in [i for i in range(len(src)) if src.startswith("rulings_by_issue.attach", i)]:
        assert src.rfind("writer_rulings_after_step(state, verified, all_rows, case)", 0, at) > 0
    assert src.index("rulings_by_issue.attach") < src.index("opinion_writer.write(")


# --- part 3: every outcome article searched -----------------------------------------------------------------------------

OTHER = "9202 c.p."


def test_outcomes_the_chosen_articles_only_on_the_chosen_path(monkeypatch):
    st = {"records": {LABEL: {}, OTHER: {}}}
    assert RI.outcome_labels(st, _verified()) == [LABEL]
    monkeypatch.setattr(WP, "chosen_list", lambda s: ["9203 c.p.", OTHER])
    assert RI.outcome_labels(st, _verified()) == ["9203 c.p.", OTHER]


def test_off_the_labels_as_they_are(monkeypatch):
    monkeypatch.setattr(WP, "chosen_list", lambda s: ["9203 c.p."])
    assert RI.with_outcomes({}, _verified(), [LABEL]) == ([LABEL], [])
    assert RI.records_for({}, ["9203 c.p."], []) == ({}, [])


def test_on_a_chosen_article_with_no_record_and_no_row_is_built_on_its_text(monkeypatch, logs):
    _on(monkeypatch, RI.ALL_FLAG)
    monkeypatch.setattr(WP, "chosen_list", lambda s: ["9203 c.p."])
    labels, added = RI.with_outcomes({"records": {LABEL: {}}}, _verified(), [LABEL])
    assert labels == [LABEL, "9203 c.p."] and added == ["9203 c.p."]
    asked = []
    row = {"_article": ("9203", "c.p."), "d": {"id": "CP"},
           "s": {"name": "9203", "titolo_articolo": "Esonero inventato",
                 "plain_text": "Il vettore risponde della perdita della merce affidata, salvo il caso fortuito."}}
    extra, read = RI.records_for({"records": {LABEL: {}}}, labels, [], fetch_rows=lambda need: asked.append(need)
                                 or [row])
    assert asked == [["9203 c.p."]] and read == [row]
    assert extra["9203 c.p."]["synthetic"] and extra["9203 c.p."]["rubrica"] == "Esonero inventato"
    assert all(q["id"].startswith("E") for q in extra["9203 c.p."]["requisites"])
    got = [d for e, d in logs if e == RI.ALL_EVENT]
    assert got[0]["added"] == ["9203 c.p."] and got[1]["synthesized"] == ["9203 c.p."]
    extra, read = RI.records_for({"records": {}}, ["9299 c.p."], [], fetch_rows=lambda need: [])
    assert extra == {} and read == []
    assert [d for e, d in logs if e == RI.ALL_EVENT][-1]["no_row"] == ["9299 c.p."]


def test_on_the_writer_rulings_build_covers_the_chosen_outcome(monkeypatch):
    _on(monkeypatch, RI.ALL_FLAG)
    monkeypatch.setattr(R, "enabled", lambda: True)
    monkeypatch.setattr(WP, "chosen_list", lambda s: ["9203 c.p."])
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": [LABEL], "general_part": [], "grade3": [],
                                                      "grade2": []})
    row = {"_article": ("9203", "c.p."), "d": {"id": "CP"}, "s": {"name": "9203", "plain_text": "Testo inventato."}}
    monkeypatch.setattr(O, "graph_rows", lambda labels: [row])
    seen = {}

    def build(ctx, rows):
        seen.update(records=list(ctx["records"]), rows=list(rows))
        return {"kept": [], "orientations": [], "landmarks": {}, "log": {}}
    st = {"records": {LABEL: {"grade": 3, "rubrica": "Inventata"}}, "sentences": []}
    flow.writer_rulings(st, _verified(), [], "Caso.", build=build, call=lambda m, t: "{}")
    assert seen["records"] == [LABEL, "9203 c.p."] and row in seen["rows"]
    assert st["rulings_check"]["articles"] == [LABEL, "9203 c.p."] and "9203 c.p." not in st["records"]


def test_on_after_the_step_the_outcome_not_seen_before_is_checked_now(monkeypatch):
    _on(monkeypatch, RI.ALL_FLAG)
    monkeypatch.setattr(R, "enabled", lambda: True)
    monkeypatch.setattr(WP, "chosen_list", lambda s: [OTHER])
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": [LABEL], "general_part": [], "grade3": [],
                                                      "grade2": []})
    seen = []

    def build(ctx, rows):
        seen.append(list(ctx["records"]))
        return {"kept": [], "orientations": [], "landmarks": {}, "log": {}}
    st = {"records": {LABEL: {"grade": 3}, OTHER: {"grade": 2}}, "sentences": [],
          "rulings_check": {"before_step": True, "articles": [LABEL], "kept": [], "dropped": []},
          "rulings_record": {"kept": [], "landmarks": {}, "checked": True}}
    flow.writer_rulings_after_step(st, _verified(), [], "Caso.", build=build, call=lambda m, t: "{}")
    assert seen == [[OTHER]] and st["rulings_check"]["after_step"] == [OTHER]


def test_off_after_the_step_nothing_more(monkeypatch):
    monkeypatch.setattr(R, "enabled", lambda: True)
    monkeypatch.setattr(WP, "chosen_list", lambda s: [OTHER])
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": [LABEL], "general_part": [], "grade3": [],
                                                      "grade2": []})
    st = {"records": {LABEL: {"grade": 3}, OTHER: {"grade": 2}}, "sentences": [],
          "rulings_check": {"before_step": True, "articles": [LABEL], "kept": [], "dropped": []},
          "rulings_record": {"kept": [], "landmarks": {}, "checked": True}}
    out = flow.writer_rulings_after_step(st, _verified(), [], "Caso.", build=lambda c, r: 1 / 0)
    assert out is st["rulings_record"]


# --- part 4: the rulings logged whole, each article's funnel ------------------------------------------------------------

def _printed(monkeypatch, event, data):
    lines = []
    monkeypatch.setattr("builtins.print", lambda msg, **k: lines.append(msg))
    verbose_logger._emit(event, data)
    return lines[0]


def test_off_the_rulings_events_are_cut_as_before(monkeypatch):
    line = _printed(monkeypatch, "rulings_for_record", {"articles": {"x" * 300: 1}})
    assert "| articles=" in line and len(line.split("articles=")[1]) <= 100


def test_on_the_rulings_events_are_printed_whole(monkeypatch):
    _on(monkeypatch, R.LOG_FLAG)
    line = _printed(monkeypatch, "rulings_for_record", {"articles": {"x" * 300: 1}})
    assert json.loads(line.split("] ", 1)[1]) == {"articles": {"x" * 300: 1}}
    assert "| " not in _printed(monkeypatch, RI.FUNNEL_EVENT, {"a": 1})
    other = _printed(monkeypatch, "fit_feed_unrelated", {"v": "y" * 300})
    assert "| v=" in other                                   # any other event as before


def test_on_each_article_stage_by_stage_by_channel(monkeypatch, logs):
    _on(monkeypatch, R.LOG_FLAG, R.MODEL_FLAG)
    seen, call = _link("P1.2")
    rec = R.build(_ctx(), ROWS, Session([_ruling_row(1), _ruling_row(2)], {"SX1": BARE_TEXT, "SX2": BARE_TEXT}),
                  call=call)
    a = rec["log"]["by_article"][LABEL]
    assert a["channel"] == "article" and a["found"] == 2 and a["shortlisted"] == 2 and a["rescued"] == 2
    assert a["shortlisted_with_sentence"] == 2 and a["after_pertinence"] == 2 and a["after_off_institution"] == 2
    assert a["kept"] == 2 and a["kept_with_passage"] == 1 and "filters" in a
    st = {}
    RI.record_funnel(st, rec, {"kept": [{"article": LABEL, "kind": "ruling"}],
                               "dropped": [{"article": LABEL, "kind": "ruling", "why": "nessun passaggio"}]})
    f = st[RI.FUNNEL_KEY][LABEL]["article"]
    assert f["after_check"] == 1 and f["check_dropped"] == {"nessun passaggio": 1}
    RI.issue_funnel(st, {"outcomes": [{"article": LABEL, "query": "vettore", "found": {"sections": 6, "rulings": 5},
                                       "sent": [1, 2], "picked": [1]}],
                         "check": {"kept": [{"article": LABEL}]}})
    assert st[RI.FUNNEL_KEY][LABEL]["issue"]["after_check"] == 1
    RI.log_funnel(st, [{"label": LABEL, "text": "t", "passages": [{"estremi": "a"}, {"estremi": "b", "issue": True}]}])
    assert st[RI.FUNNEL_KEY][LABEL]["to_writer"] == {"article": 1, "line": 0, "rule": 0, "issue": 1}
    assert [d for e, d in logs if e == RI.FUNNEL_EVENT][-1]["articles"][LABEL]["issue"]["sent"] == 2


def test_off_no_funnel_is_kept(monkeypatch):
    st = {}
    RI.record_funnel(st, {"log": {"by_article": {LABEL: {}}}}, {})
    RI.issue_funnel(st, {"outcomes": [{"article": LABEL}]})
    RI.log_funnel(st, [{"label": LABEL, "text": "t", "passages": [{"estremi": "a"}]}])
    assert st == {}


def test_the_switches_are_registered():
    import conftest
    for f in (RI.FLAG, RI.ALL_FLAG, R.MODEL_FLAG, R.LOG_FLAG):
        assert f in conftest.FLAGS
