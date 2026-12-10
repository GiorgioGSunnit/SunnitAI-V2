"""79.19.40.17: (A) a bare article request on the direct route answered from the article as loaded; (B) the same case
read the same way -- every model call before the writer deterministic, ties broken by article id, scripts/repeat_check.py;
(C) CAPO_GATE_STRONG_PASS off by default. Synthetic fixtures only (invented texts; the articles are the codes' own
numbers)."""
import os
from pathlib import Path

import pytest

for _k, _v in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
               ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(_k, _v)

from src.rag import article_answer as AA  # noqa: E402
from src.rag import law_currency  # noqa: E402
from src.rag.nodes import retrieval as RT  # noqa: E402
from src.rag.nodes import routing  # noqa: E402
from src.rag.nodes import synthesis as Y  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# --- A. the bare article request --------------------------------------------------------------------------------------

LAW = {"id": "DOC_ALFA", "name": "Codice Penale 2026", "description": "Raccolta aggiornata del codice, con note."}
# a long text: never cut (the old context kept 1,500 characters of a section)
TEXT = ("Chiunque, con artifizi o raggiri, inducendo taluno in errore, procura a sé o ad altri un ingiusto profitto "
        "con altrui danno, è punito con la reclusione da sei mesi a tre anni e con la multa da euro 51 a euro 1.032. "
        "Si applica la circostanza aggravante prevista dall'articolo 61, primo comma, numero 7. "
        + "Il fatto descritto resta punibile nei limiti indicati dal presente articolo. " * 25).strip()
ABSTRACT = "Sintesi editoriale dell'articolo, più lunga del suo testo e mai riportata come testo. " * 60


def _row(name, text, heading="", source="bm25", doc=None, abstract=""):
    s = {"name": name, "plain_text": text}
    if heading:
        s["titolo_articolo"] = heading
    if abstract:
        s["abstract"] = abstract
    return {"d": doc or LAW, "s": s, "_source": source}


def _rows():
    return [_row("640", TEXT, "Truffa", abstract=ABSTRACT),
            _row("640.0.0", "In vigore dal 1 gennaio 2020"),                     # its second stored copy
            _row("61.0.0", "Aggravano il reato, quando non ne sono elementi costitutivi, le circostanze seguenti.",
                 "Circostanze aggravanti comuni", source="crossref"),
            _row("640-quater.0.0", "Nei casi di cui agli articoli 640, secondo comma, si applica la confisca.",
                 "Applicabilità delle disposizioni sulla confisca"),           # not referred to by 640's text
            _row("m1", "Massima di una sentenza sulla truffa.", source="ruling_support",
                 doc={"id": "R1", "name": "Cassazione penale 2024", "document_type": "interpretation"})]


def _state(numbers=("640",), rows=None, law_id="DOC_ALFA", law_name="Codice Penale 2026"):
    rows = _rows() if rows is None else rows
    return {"query": "articolo 640 codice penale", "raw_query": "articolo 640 codice penale", "raw_result": rows,
            "article_request": {"numbers": list(numbers), "law_id": law_id, "law_name": law_name, "rows": rows[:2]}}


REPLY = ("Nell'articolo 640 del Codice Penale si punisce chi, con artifizi o raggiri, induce altri in errore. Il "
         "640-quater.0.0 del Codice Penale 2026 non serve qui. La pena è fino a euro 1.032 dal 4.5.2020. Vuole "
         "sapere altro?")


@pytest.fixture
def model(monkeypatch):
    seen = []

    def call(messages, max_tokens=None, **kw):
        seen.append({"messages": messages, "max_tokens": max_tokens})
        return REPLY
    monkeypatch.setattr(Y, "_call_chat", call)
    return seen


def test_a_the_answer_opens_with_the_article_as_loaded(model):
    out = Y.synthesize_answer(_state())["answer"]
    assert out.startswith(f"**Art. 640 c.p.** – Truffa\n\n{TEXT}\n\n")          # citation, heading, text in full
    assert "Sintesi editoriale" not in out and "In vigore dal" not in out          # never the abstract, nor the date
    assert out.count(TEXT) == 1                                                    # N and N.0.0: one article


def test_b_c_the_model_gets_the_text_labelled_as_that_article(model):
    Y.synthesize_answer(_state())
    system, human = model[0]["messages"][0].content, model[0]["messages"][1].content
    assert system == AA.EXPLAIN_SYSTEM
    assert f"{AA.ASKED_HEAD}: Art. 640 c.p. (Truffa)\nTesto dell'articolo:\n{TEXT}" in human
    assert "Raccolta aggiornata" not in human and "Sintesi editoriale" not in human and "640.0.0" not in human
    assert human.count(AA.ASKED_HEAD) == 1


def test_d_the_asked_article_s_citation_is_never_stripped(model):
    out = Y.synthesize_answer(_state())["answer"]
    assert "Nell'articolo 640 del Codice Penale si punisce" in out and "Nel del Codice" not in out


def test_e_only_the_articles_its_text_refers_to_come_along(model):
    res = Y.synthesize_answer(_state())
    human = model[0]["messages"][1].content
    assert f"{AA.RELATED_HEAD}: Art. 61 c.p. (Circostanze aggravanti comuni)" in human
    assert "confisca" not in human and "Massima" not in human                      # unrelated row, the ruling
    assert [r["_article"] for r in res["references"]] == [("640", "c.p."), ("61", "c.p.")]


def test_f_no_raw_label_reaches_the_user(model):
    out = Y.synthesize_answer(_state())["answer"]
    assert ".0.0" not in out and "Codice Penale 2026" not in out and "Fonti:" not in out
    assert "640-quater c.p. non serve qui" in out
    assert "euro 1.032" in out and "4.5.2020" in out                               # amounts and dates untouched
    assert not out.rstrip().endswith("?")


def test_g_an_article_the_law_does_not_hold_is_said_plainly_and_nothing_else(model):
    res = Y.synthesize_answer(_state(numbers=("999",)))
    assert res["answer"] == AA.NOT_FOUND.format(number="999", law="Codice Penale") and res["citations"] == []
    assert model == []                                                             # no model call
    assert routing.route_after_article_router({"article_router_fired": False,
                                               "article_request": {"numbers": ["999"], "law_id": "DOC_ALFA"}}) \
        == "not_found"
    assert routing.route_after_article_router({"article_router_fired": False}) == "pass"
    assert routing.route_after_article_router({"article_router_fired": True, "article_request": {"law_id": "x"}}) \
        == "fired"


def test_g_a_row_with_an_abstract_and_no_text_is_no_text(model):
    rows = [_row("640", "", "Truffa", abstract=ABSTRACT)]
    res = Y.synthesize_answer(_state(rows=rows))
    assert res["answer"].startswith("L'articolo 640 non risulta") and model == []


def test_h_the_sources_block_prints_as_in_the_opinion_path(model, monkeypatch):
    seen = []
    monkeypatch.setattr(law_currency, "block_for", lambda labels, rows, log=None, case="": seen.append(labels) or
                        "Fonti e aggiornamento\n- Codice penale: testo vigente")
    out = Y.synthesize_answer(_state())["answer"]
    assert out.endswith("Fonti e aggiornamento\n- Codice penale: testo vigente") and seen == [["640 c.p.", "61 c.p."]]


def test_h_with_the_block_off_nothing_is_added(model):
    out = Y.synthesize_answer(_state())["answer"]
    assert not law_currency.enabled() and "Fonti e aggiornamento" not in out


def test_the_rows_the_router_found_survive_a_later_reformulation(model):
    state = _state()
    state["raw_result"] = [_row("12", "Un altro testo.", doc={"id": "D9", "name": "Altra legge 2026"})]
    out = Y.synthesize_answer(state)["answer"]
    assert out.startswith("**Art. 640 c.p.** – Truffa")


def test_a_law_s_article_and_its_pieces():
    law = {"id": "DOC_L", "name": "Legge 241 1990 Procedimento Amministrativo"}
    rows = [_row("21-quinquies_1", "Per sopravvenuti motivi di pubblico interesse il provvedimento può essere revocato.",
                 doc=law),
            _row("21-quinquies_2", "La revoca determina la inidoneità del provvedimento a produrre ulteriori effetti.",
                 doc=law)]
    got = AA.article_of("21-quinquies", "DOC_L", rows)
    assert got["s"]["plain_text"].startswith("Per sopravvenuti motivi") and "inidoneità" in got["s"]["plain_text"]
    assert AA.citation("21-quinquies", law["name"]).startswith("Art. 21-quinquies ")


@pytest.mark.parametrize("message,refs,law,keywords,yes", [
    ("articolo 640 codice penale", [("640", "articolo 640")], "DOC_ALFA", False, True),
    ("art. 1453 c.c.", [("1453", "art. 1453")], "DOC_B", False, True),
    ("articolo 640 codice penale", [("640", "articolo 640")], "", False, False),        # the law not resolved
    ("pena per la truffa", [("640", "art. 640")], "DOC_ALFA", True, False),           # the keyword model's number
    ("Tizio ha venduto a Caio un orologio falso: si applica l'art. 640 c.p.?", [("640", "art. 640")], "DOC_ALFA",
     False, False),                                                                    # facts: no bare request
])
def test_the_router_names_a_bare_request(message, refs, law, keywords, yes):
    got = RT.article_request({"raw_query": message}, refs, law, keywords)
    assert bool(got) is yes
    if yes:
        # 79.19.40.18 (part 3): the request also carries the numbers as written and the law it names
        assert {k: got[k] for k in ("numbers", "law_id")} == {"numbers": [refs[0][0]], "law_id": law}
        assert got["asked"] == [refs[0][0]] and got["law_asked"]["text"]
        named = RT.request_named(got, [_row("640", TEXT)], None, "neo4j")
        assert named["law_name"] == ("Codice Penale 2026" if law == "DOC_ALFA" else "")


def test_the_text_references_are_its_own_code_s():
    text = ("Si applicano gli articoli 581 e 582, nonché l'art. 61; resta fermo l'articolo 186 del decreto legislativo "
            "n. 285/1992 e l'art. 640-bis.")
    assert RT.text_references(text) == ["581", "582", "61", "640-bis"]


def test_clean_labels():
    rows = [_row("640", TEXT)]
    assert AA.clean_labels("Il 640-quater.0.0 del Codice Penale 2026.", rows) == "Il 640-quater c.p."
    assert AA.clean_labels("Lo 2051.1 e il 36_3 del Codice Penale 2026 dal 1.2.2020.", rows) == \
        "Lo 2051 e il 36 c.p. dal 1.2.2020."
    assert AA.clean_labels("multa da euro 51 a euro 1.032 e 2.500 euro", rows) == \
        "multa da euro 51 a euro 1.032 e 2.500 euro"


# --- B4. scripts/repeat_check.py ---------------------------------------------------------------------------------------

def _trace(sid, arts):
    return {"sid": sid, "answers": [{"at": "x", "articles": arts}]}


def _art(label, channels, grade=None, line=""):
    fate = [{"stage": "line", "what": line, "why": ""}] if line else []
    return {"article": label, "channels": channels, "grade": grade, "fate": fate}


def test_repeat_check_counts_per_channel_graded_lines_and_lead(tmp_path, capsys):
    import json
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import repeat_check as RC
    one = _trace("s1", [_art("640 c.p.", ["vector·primary", "issues"], 3, "linea_principale"),
                        _art("646 c.p.", ["issues"], 2, "linea_subordinata"), _art("61 c.p.", ["vector·primary"])])
    two = _trace("s2", [_art("640 c.p.", ["vector·primary"], 3, "linea_subordinata"),
                        _art("646 c.p.", ["issues", "first_read·testo"], 3, "linea_principale")])
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(one), encoding="utf-8")
    b.write_text(json.dumps(two), encoding="utf-8")
    assert RC.main([str(a), str(b)]) == 0
    out = capsys.readouterr().out.splitlines()
    rows = {" ".join(x.split()[:-3]): x.split()[-3:] for x in out if len(x.split()) >= 4 and x.split()[-1].isdigit()}
    assert rows["vector·primary"] == ["2", "1", "1"] and rows["issues"] == ["2", "1", "1"]
    assert rows["first_read·testo"] == ["0", "1", "0"]
    assert rows["qualsiasi grado"] == ["2", "2", "2"] and rows["grado 3"] == ["1", "2", "1"]
    assert rows["articolo e tipo"] == ["2", "2", "0"] and rows["solo l'articolo"] == ["2", "2", "2"]
    assert out[-1] == "linea principale: run 1 640 c.p., run 2 646 c.p. -- diversa"
    assert RC.main([str(a)]) == 2 and RC.main([str(a), str(b), "--answer", "2"]) == 1


# --- B2. every call before the writer: temperature 0 and the fixed seed ------------------------------------------------

class _Model:
    def __init__(self):
        self.binds = []

    def bind(self, **kw):
        self.binds.append(kw)
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        return AIMessage(content="ok")


@pytest.fixture
def chat(monkeypatch):
    from src.rag import ai_chat
    m = _Model()
    monkeypatch.setattr(ai_chat, "chat_model", m)
    return m


def test_a_call_that_leaves_its_sampling_goes_at_temperature_0_with_the_seed(chat):
    from src.rag import ai_chat, deterministic_calls as DC
    from langchain_core.messages import HumanMessage
    ai_chat._call_chat([HumanMessage(content="x")], max_tokens=10)
    ai_chat._call_chat([HumanMessage(content="x")], temperature=0)
    assert chat.binds == [{"max_tokens": 10, "temperature": 0, "seed": DC.SEED}, {"temperature": 0, "seed": DC.SEED}]


def test_a_call_asking_a_temperature_keeps_it_and_the_switch_off_sends_no_seed(chat, monkeypatch):
    from src.rag import ai_chat
    from langchain_core.messages import HumanMessage
    ai_chat._call_chat([HumanMessage(content="x")], temperature=0.7)
    monkeypatch.setenv("DETERMINISTIC_CALLS", "false")
    ai_chat._call_chat([HumanMessage(content="x")], max_tokens=10)
    assert chat.binds == [{"temperature": 0.7}, {"max_tokens": 10}]


def test_the_case_frame_goes_as_the_graders(monkeypatch):
    from src.rag import case_frame, deterministic_calls as DC
    kw = case_frame.request_kwargs()
    assert kw["temperature"] == 0 and kw["seed"] == DC.SEED
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    monkeypatch.setenv("DETERMINISTIC_CALLS", "false")
    assert "seed" not in case_frame.request_kwargs() and case_frame.request_kwargs()["temperature"] == 0


# --- B3. ties broken by the article id ---------------------------------------------------------------------------------

def test_the_fusion_merges_break_ties_by_article_id():
    from src.rag import defensive_generation as dg
    a, b, c = ("640", "c.p."), ("61", "c.p."), ("1453", "c.c.")
    assert dg._fusion_best_rank_merge([a, c], [b]) == [b, a, c]                     # rank 1 twice: 61 c.p. first
    assert dg._fusion_best_rank_merge([b], [a, c]) == [b, a, c]                     # whatever the lists' order
    assert dg._fusion_merge_by_hits([a, c], [b, a]) == [a, b, c]                   # hits first, then best rank
    assert dg._fusion_merge_by_hits([c], [b]) == dg._fusion_merge_by_hits([b], [c]) == [c, b]   # code, then number


def test_the_weighted_rrf_breaks_ties_by_article_id():
    from src.rag import vote_pool
    a, b = ("640", "c.p."), ("61", "c.p.")
    assert vote_pool.weighted_rrf([a], [b], 1.0, 1.0) == vote_pool.weighted_rrf([b], [a], 1.0, 1.0) == [b, a]


def test_two_rows_of_one_fused_rank_by_article_id_an_unranked_row_keeps_its_place():
    from src.rag import interactive_flow as flow
    r1 = {"_article": ("640", "c.p."), "_fused_rank": 3}
    r2 = {"_article": ("61", "c.p."), "_fused_rank": 3}
    u1, u2 = {"_article": ("999", "c.p.")}, {"_article": ("1", "c.p.")}
    rows = [r1, r2, u1, u2]
    order = [r for _, r in sorted(((flow._rank_of(r, i), r) for i, r in enumerate(rows)), key=lambda x: x[0])]
    assert order == [r2, r1, u1, u2]
