"""18 Dec 2026: a pasted case with the request at its end still finds its template.

Such a request («... il tribunale lo condanna. Redigi l'atto opportuno») is under the floor as a whole and has no
opening, so the answer was «no template». Now the model names the act asked in one line (document_generation.asked_act)
and the search runs on that name with as_list: a list of two to five, never one template alone. One short call, only
where the answer was «no template». Switch: TEMPLATE_ASKED_ACT (default on). Invented requests, no case text.
"""
import numpy as np
import pytest

import src.rag.document_generation as DG
import src.rag.template_selection as TS

PEN, CIV, CON = "Codice di procedura penale", "Codice di procedura civile", "Contratti e Atti Stragiudiziali"
CAT = [
    {"filename": "pen__appello.docx", "label": "Atto di appello", "codice": PEN},
    {"filename": "pen__incidentale.docx", "label": "Appello incidentale", "codice": PEN},
    {"filename": "civ__appello.docx", "label": "Atto di citazione in appello", "codice": CIV},
    {"filename": "con__locazione.docx", "label": "Contratto di locazione", "codice": CON},
]
CASE = ("Alfa entra nel magazzino di Beta e ne porta via la merce. Il tribunale lo condanna a due anni. "
        "Assunte le vesti del difensore di Alfa, redigi l'atto opportuno.")
ACT = "Atto di appello dell'imputato avverso la sentenza di condanna (procedura penale)"


@pytest.fixture
def search(monkeypatch):
    """template_selection on the four-template catalog; `answers` maps a text to its four likenesses."""
    answers, asked = {}, []

    def embed(text, dims):
        asked.append(text)
        got = answers.get(text)
        return None if got is None else np.asarray(got, dtype=np.float32)

    monkeypatch.setattr(TS, "_load", lambda catalog: (np.eye(4, dtype=np.float32), [0, 1, 2, 3]))
    monkeypatch.setattr(TS, "_embed", embed)
    monkeypatch.setattr(TS, "OPENING", True)
    return answers, asked


def test_as_list_offers_two_at_least_where_the_request_itself_would_get_one_alone(search):
    answers, _ = search
    answers[ACT] = [0.9, 0.7, 0.66, 0.3]
    assert [i for i, _ in TS.select_templates(ACT, CAT)] == [0]
    assert [i for i, _ in TS.select_templates(ACT, CAT, as_list=True)] == [0, 1]


def test_as_list_finds_nothing_under_the_floor_and_searches_no_opening(search):
    answers, asked = search
    answers[ACT] = [0.5, 0.5, 0.5, 0.5]
    assert TS.select_templates(ACT, CAT, as_list=True) == []
    assert asked == [ACT]


def test_as_list_with_one_template_left_by_the_excluded_areas_offers_nothing(search):
    answers, _ = search
    answers[ACT] = [0.9, 0.8, 0.8, 0.8]
    cat = [dict(e, codice=CIV) if i else e for i, e in enumerate(CAT)]
    assert TS.select_templates(ACT, cat, {CIV}, as_list=True) == []


def test_as_list_without_an_answer_from_the_embedding_server_is_none(search):
    assert TS.select_templates(ACT, CAT, as_list=True) is None


@pytest.fixture
def chat(monkeypatch):
    """classify_system_template on the four-template catalog: `found` maps a searched text to what the search
    returns ([] when absent), `calls` records (text, as_list, excluded areas), `said` is the model's act."""
    calls, found, said = [], {}, {"act": ACT, "asked": 0}

    def select(message, catalog, exclude_codici=None, as_list=False):
        calls.append((message, as_list, exclude_codici))
        return found.get(message, [])

    def act(message):
        said["asked"] += 1
        return said["act"]

    monkeypatch.setattr(DG, "SYSTEM_TEMPLATES_CATALOG", CAT)
    monkeypatch.setattr(DG, "select_templates", select)
    monkeypatch.setattr(DG, "asked_act", act)
    monkeypatch.setattr(DG, "ASKED_ACT", True)
    return calls, found, said


def test_a_pasted_case_is_searched_on_the_act_the_model_names_and_offered_as_a_list(chat):
    calls, found, said = chat
    found[ACT] = [(0, 0.81), (1, 0.77)]
    got = DG.classify_system_template(CASE, "it", top_k=5)
    assert [r["key"] for r in got] == ["pen__appello", "pen__incidentale"]
    assert said["asked"] == 1
    assert calls[0][:2] == (CASE, False)
    assert calls[1][:2] == (ACT, True)


def test_the_procedure_the_act_names_rules_out_the_other_procedures(chat):
    calls, found, _ = chat
    found[ACT] = [(0, 0.81), (1, 0.77)]
    DG.classify_system_template(CASE, "it", top_k=5)
    assert calls[0][2] is None
    assert PEN not in calls[1][2] and CIV in calls[1][2]


def test_an_act_naming_no_procedure_rules_out_nothing(chat):
    calls, _, said = chat
    said["act"] = "Contratto di locazione ad uso abitativo"
    DG.classify_system_template(CASE, "it", top_k=5)
    assert calls[1] == ("Contratto di locazione ad uso abitativo", True, None)


def test_a_request_that_finds_its_template_is_not_read_by_the_model(chat):
    calls, found, said = chat
    found[CASE] = [(3, 0.9)]
    assert [r["key"] for r in DG.classify_system_template(CASE, "it", top_k=5)] == ["con__locazione"]
    assert said["asked"] == 0 and len(calls) == 1


def test_no_act_named_stays_no_template(chat):
    calls, _, said = chat
    said["act"] = None
    assert DG.classify_system_template(CASE, "it", top_k=5) == []
    assert len(calls) == 1


def test_the_second_search_failing_stays_no_template(chat):
    _, found, _ = chat
    found[ACT] = None
    assert DG.classify_system_template(CASE, "it", top_k=5) == []


def test_switched_off_the_model_is_not_asked(chat, monkeypatch):
    calls, found, said = chat
    found[ACT] = [(0, 0.81), (1, 0.77)]
    monkeypatch.setattr(DG, "ASKED_ACT", False)
    assert DG.classify_system_template(CASE, "it", top_k=5) == []
    assert said["asked"] == 0 and len(calls) == 1


def test_the_search_by_meaning_unavailable_goes_to_the_keyword_method_without_the_model(chat, monkeypatch):
    _, found, said = chat
    found[CASE] = None
    monkeypatch.setattr(DG, "_regex_match_catalog", lambda message: [])
    assert DG.classify_system_template(CASE, "it", top_k=5) == []
    assert said["asked"] == 0


@pytest.fixture
def model(monkeypatch):
    box = {"reply": "", "seen": None}

    def call(messages, max_tokens=None, **kw):
        box["seen"] = (messages[0].content, messages[1].content, max_tokens)
        if isinstance(box["reply"], Exception):
            raise box["reply"]
        return box["reply"]

    monkeypatch.setattr(DG, "_call_chat", call)
    return box


def test_asked_act_is_the_first_line_of_the_reply_without_its_quotes(model):
    model["reply"] = "\n«Atto di appello dell'imputato (procedura penale)».\nPerché la sentenza è di primo grado."
    assert DG.asked_act(CASE) == "Atto di appello dell'imputato (procedura penale)"
    assert model["seen"] == (DG.ASKED_ACT_SYSTEM, CASE, 60)


@pytest.mark.parametrize("reply", ["NESSUNO", "Nessuno.", "", "   ", "ok", RuntimeError("down")])
def test_asked_act_is_none_when_no_document_is_asked_or_the_call_fails(model, reply):
    model["reply"] = reply
    assert DG.asked_act(CASE) is None


def test_a_long_message_is_read_at_its_two_ends(model):
    model["reply"] = "Atto di citazione (procedura civile)"
    long = "Inizio del caso. " + "x" * 9000 + " Redigi l'atto opportuno."
    assert DG.asked_act(long)
    sent = model["seen"][1]
    assert sent.startswith("Inizio del caso.") and sent.endswith("Redigi l'atto opportuno.") and len(sent) < 6100


def test_the_switch_is_in_the_flags_table():
    from pathlib import Path
    flags = (Path(__file__).resolve().parents[1] / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `TEMPLATE_ASKED_ACT` | true |" in flags
