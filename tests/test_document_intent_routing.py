"""Regression tests for the document-request / calculation-request boundary.

A drafting request and a calculation request about the same subject share
almost all of their vocabulary: "contratto di locazione ... 400 euro al mese"
is a lease to be WRITTEN, "imposta di registro ... 400 euro al mese" is a tax
to be COMPUTED. The lexical calculator matcher scores topic overlap only, so it
cannot tell them apart (see the tripwire in
calculation_platform/tests/test_matcher_corpus.py). Three mechanisms keep that
blindness away from the user:

  1. /api/chat classifies generation intent BEFORE the RAG graph runs, so a
     drafting request never reaches the calculation gate on the chat path.
  2. The generation branch then calls the RAG graph itself, for the sources the
     draft will cite. That internal call runs with `skip_calculation=True`,
     because the gate would otherwise intercept it and the draft would come
     back with no sources and no citations.
  3. Document comparison (/api/generate) calls the graph the same way, and for
     a sharper reason: two calculators are themselves comparators and share the
     flow's opening verb.

Layers, from outermost in:

  section 0  the real FastAPI /api/chat route, with only external services
             stubbed — the one place the whole request is exercised;
  sections 1-2  the routing PREDICATE alone, in isolation from the endpoint;
  sections 3-3b  the two internal graph calls;
  section 4  the graph's entry router.
"""

import os
from types import SimpleNamespace

import pytest
import requests

os.environ.setdefault("NEO4J_URI", "bolt://localhost:7687")
os.environ.setdefault("NEO4J_USER", "neo4j")
os.environ.setdefault("NEO4J_PASSWORD", "test-password")

import src.rag.calculation as calculation


class _Response:
    def __init__(self, body, status_code=200):
        self._body = body
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    def json(self):
        return self._body


# The four messages the boundary has to get right. The first three are
# documents to be drafted; the fourth is a genuine calculation about the very
# same lease, and must stay on the calculation path.
IT_LEASE_DRAFT = "Redigi un contratto di locazione con un canone di 400 euro al mese."
EN_LEASE_DRAFT = "Create a rental contract with rent of $400 per month."
INVOICE_DRAFT = "Preparami una fattura con importo netto di 1000 euro e IVA al 22%."
GENUINE_CALCULATION = (
    "Calcola l'imposta di registro per un canone di 400 euro al mese."
)

DOCUMENT_REQUESTS = [
    pytest.param(IT_LEASE_DRAFT, id="it-lease-draft"),
    pytest.param(EN_LEASE_DRAFT, id="en-lease-draft"),
    pytest.param(INVOICE_DRAFT, id="invoice-draft"),
]


@pytest.fixture
def chat_api(monkeypatch):
    """The real /api/chat module, imported with inert LLM credentials."""
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    import src.chatbot.api as api

    # Every classifier in this module falls back to an LLM call for messages
    # its fast paths cannot settle. Stubbing it to abstain ("rag", the module's
    # own safe default) keeps these tests offline AND proves the deterministic
    # paths carry the decision on their own — an assertion that would be
    # vacuous if a live model were quietly supplying the answer.
    monkeypatch.setattr(api, "_call_chat", lambda *args, **kwargs: "rag")
    return api


def _enters_generation_branch(api, message: str) -> bool:
    """Evaluate the real /api/chat generation condition for `message`.

    v61: the intake decides (src/rag/intake.py): the generation branch runs on
    its route «generation» -- its rules here, the model out (conftest).
    """
    from src.rag import intake
    return intake.detect(message)["route"] == intake.GENERATION


def _retrieval_rows():
    """Neo4j rows as the graph really returns them.

    Three shapes in one result set, because the two consumers read different
    ones: `_raw_result_to_sections` (sources) wants a node with `properties`,
    and `_extract_citations` wants the `d`/`s` document and section rows.
    """
    return [
        {
            "n": {
                "labels": ["DocumentSection"],
                "properties": {
                    "heading": "Art. 1571 c.c.",
                    "text_it": "Nozione della locazione.",
                    "document_title": "Codice Civile",
                },
            }
        },
        {"d": {"id": "LEGAL_DOC::codice-civile", "name": "Codice Civile"}},
        {
            "s": {
                "id": "DOCUMENT_SECTION::codice-civile::art-1571",
                "name": "art-1571",
                "title": "Art. 1571",
                "text": "La locazione e il contratto col quale una parte si obbliga.",
            }
        },
    ]


# --- 0. Through the real /api/chat endpoint --------------------------------
# The tests in section 1 evaluate the routing PREDICATE in isolation; they say
# nothing about the endpoint around it. This one drives the actual FastAPI
# route: real request validation, real branch, real response model. Only the
# genuinely external services are replaced (Neo4j + the LLM behind rag_run,
# the LLM behind document generation, the session file, the SQL session).


@pytest.fixture
def chat_client(chat_api, monkeypatch, tmp_path):
    """A TestClient over the real app, with external services stubbed out.

    Anonymous on purpose: `current_user` being None skips the document-aware
    branch, which is the part that needs a populated database. The generation
    branch under test sits after it and does not.
    """
    from fastapi.testclient import TestClient
    from src.db.base import get_db

    # Sessions must not touch the real /opt/chatbot data file.
    monkeypatch.setattr(chat_api.chatbot, "_sessions", {})
    monkeypatch.setattr(
        chat_api.chatbot, "_sessions_file", str(tmp_path / "sessions.json")
    )

    chat_api.app.dependency_overrides[get_db] = lambda: None
    try:
        yield TestClient(chat_api.app)
    finally:
        chat_api.app.dependency_overrides.pop(get_db, None)


def test_chat_endpoint_routes_a_calculator_flavoured_draft_to_generation(
    chat_api, chat_client, monkeypatch
):
    """POST /api/chat with a drafting request full of calculator vocabulary.

    "contratto di locazione" + "400 euro al mese" scores 3 against
    legal_it.registration_tax_leases — auto-route strength. The reply must be
    the generated document, and no calculator may be consulted anywhere in the
    request.
    """
    captured = {}

    def fake_rag_run(query, **kwargs):
        captured["rag_kwargs"] = kwargs
        return {"raw_result": _retrieval_rows()}

    monkeypatch.setattr(chat_api, "rag_run", fake_rag_run)
    monkeypatch.setattr(
        chat_api,
        "generate_document",
        lambda *args, **kwargs: {
            "draft": "CONTRATTO DI LOCAZIONE\n\nTra le parti...",
            "case_details": {"canone": "400 euro al mese"},
            "doc_type": "rental_standard",
        },
    )
    # The empty local template catalog would otherwise resolve to "unknown" and
    # short-circuit into the clarification reply, never reaching generation.
    monkeypatch.setattr(
        chat_api, "classify_system_template", lambda *args, **kwargs: "rental_standard"
    )
    # Nothing in a generation turn may reach the calculation platform.
    monkeypatch.setattr(
        calculation.requests,
        "post",
        lambda url, **kwargs: pytest.fail(f"generation turn called the platform: {url}"),
    )

    response = chat_client.post("/api/chat", json={"message": IT_LEASE_DRAFT})

    assert response.status_code == 200
    body = response.json()
    # Chose generation...
    assert body["status_messages"] == ["generation_mode"]
    assert body["draft"].startswith("CONTRATTO DI LOCAZIONE")
    # ...and returned a document, not a computed figure.
    assert "imposta di registro" not in body["answer"].lower()
    assert "768" not in body["answer"]
    assert "calculation_result" not in body
    # The supporting retrieval inside that branch ran in retrieval-only mode.
    assert captured["rag_kwargs"]["skip_calculation"] is True


def test_chat_endpoint_keeps_an_ordinary_question_out_of_the_generation_branch(
    chat_api, chat_client, monkeypatch
):
    """The counterpart: a non-drafting message must reach the normal chat path.

    Guards against a fix that routes everything to generation and passes the
    test above for the wrong reason.
    """
    monkeypatch.setattr(
        chat_api,
        "generate_document",
        lambda *args, **kwargs: pytest.fail("a question must not be drafted"),
    )
    monkeypatch.setattr(
        chat_api.chatbot,
        "chat",
        lambda session_id, message, **kwargs: {
            "session_id": session_id,
            "answer": "L'imposta di registro sulle locazioni e il 2%.",
            "original_query": message,
            "resolved_query": message,
            "session_language": "it",
            "status_messages": [],
        },
    )

    response = chat_client.post(
        "/api/chat", json={"message": "Come funziona l'imposta di registro?"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status_messages"] == []
    assert body["draft"] == ""
    assert body["answer"].startswith("L'imposta di registro")


# --- 0b. The catalog has no template ---------------------------------------
# The frontend reacts to "generation_mode" by hiding the reply and requesting
# the file from /api/generate/download. A "no template" reply carrying that tag
# was therefore never shown, and the file endpoint drafted a document anyway
# with its own (older) template choice. 1 Oct 2026: a lawyer's question got a
# "Deposito delle investigazioni difensive" this way.
NO_TEMPLATE_REQUEST = "Scrivimi un testamento olografo."


def test_chat_no_template_reply_is_shown_not_turned_into_a_file(
    chat_api, chat_client, monkeypatch
):
    monkeypatch.setattr(chat_api, "classify_system_template", lambda *a, **k: [])
    monkeypatch.setattr(
        chat_api,
        "generate_document",
        lambda *a, **k: pytest.fail("nothing may be drafted without a template"),
    )

    response = chat_client.post("/api/chat", json={"message": NO_TEMPLATE_REQUEST})

    assert response.status_code == 200
    body = response.json()
    # Any tag but "generation_mode" renders as an ordinary answer, and a
    # non-empty generation_candidates would open the variant picker.
    assert body["status_messages"] == ["generation_no_template"]
    assert body["generation_candidates"] == []
    assert body["answer"] == chat_api._no_template_message("it")


def test_download_refuses_when_the_catalog_has_no_template(
    chat_api, chat_client, monkeypatch
):
    monkeypatch.setattr(chat_api, "classify_system_template", lambda *a, **k: [])
    monkeypatch.setattr(
        chat_api,
        "generate_document",
        lambda *a, **k: pytest.fail("nothing may be drafted without a template"),
    )

    response = chat_client.post(
        "/api/generate/download", json={"message": NO_TEMPLATE_REQUEST}
    )

    assert response.status_code == 400
    # `code` is what lets the frontend show this text instead of a toast.
    assert response.json() == {
        "detail": chat_api._no_template_message("it"),
        "code": "no_template",
    }


def test_file_endpoints_use_the_chats_template_selection(chat_api, monkeypatch):
    """Same selection as the chat (top_k > 1), never the older single-pick path."""
    calls = []

    def fake_classify(message, lang, top_k=1):
        calls.append(top_k)
        return [{"key": "best"}, {"key": "second"}]

    monkeypatch.setattr(chat_api, "classify_system_template", fake_classify)
    assert chat_api._pick_catalog_template(NO_TEMPLATE_REQUEST, "it") == "best"
    assert calls == [5]

    monkeypatch.setattr(chat_api, "classify_system_template", lambda *a, **k: [])
    assert chat_api._pick_catalog_template(NO_TEMPLATE_REQUEST, "it") == "unknown"


# --- 0c. The file endpoints accept what the chat accepted -------------------
# 18 Dec 2026: the chat offered templates for an exam-style request («Il
# candidato ... rediga l'atto ...»), the user picked one, and the file was
# refused with "Not a generation request": the endpoints' keyword check does
# not know the verb, and a picked template did not count.
EXAM_REQUEST = (
    "Alfa entra nel magazzino di Beta e ne porta via la merce. Il tribunale lo "
    "condanna a due anni. Il candidato, assunte le vesti del difensore di Alfa, "
    "rediga l'atto ritenuto opportuno."
)
PICKED = "penale__atto-di-appello"


@pytest.fixture
def drafting(chat_api, monkeypatch):
    """The catalog holds the picked template; retrieval and drafting are stubbed."""
    monkeypatch.setitem(chat_api.SYSTEM_TEMPLATES_BY_KEY, PICKED, {"label": "Atto di appello"})
    monkeypatch.setattr(chat_api, "rag_run", lambda query, **kwargs: {"raw_result": []})
    monkeypatch.setattr(
        chat_api,
        "generate_document",
        lambda message, doc_type, *a, **k: {"draft": "ATTO DI APPELLO", "case_details": {}, "doc_type": doc_type},
    )


def test_download_writes_the_file_of_a_picked_template(chat_api, chat_client, drafting):
    assert not chat_api.is_generation_request(EXAM_REQUEST)  # the keyword check alone refuses it

    response = chat_client.post(
        "/api/generate/download", json={"message": EXAM_REQUEST, "doc_type": PICKED}
    )

    assert response.status_code == 200
    assert "wordprocessingml" in response.headers["content-type"]


def test_file_endpoints_accept_the_request_the_chat_reads_as_drafting(
    chat_api, chat_client, drafting, monkeypatch
):
    """No pick sent: the chat's own reading of a drafting request (intake.act_requested) counts."""
    monkeypatch.setattr(chat_api, "classify_system_template", lambda *a, **k: [{"key": PICKED}])

    for path in ("/api/generate", "/api/generate/download"):
        assert chat_client.post(path, json={"message": EXAM_REQUEST}).status_code == 200, path


@pytest.mark.parametrize("body", [
    {"message": "Che cos'è l'appello incidentale?"},
    {"message": "Che cos'è l'appello incidentale?", "doc_type": "not-a-catalog-key"},
])
def test_file_endpoints_still_refuse_what_asks_for_no_document(chat_api, chat_client, drafting, body):
    for path in ("/api/generate", "/api/generate/download"):
        response = chat_client.post(path, json=body)
        assert response.status_code == 400, path
        assert response.json() == {"detail": "Not a generation request"}


# --- 1. Document requests reach the generation branch ----------------------
# Predicate-level: these exercise the routing decision itself, not the endpoint
# around it. The endpoint is covered in section 0.

@pytest.mark.parametrize("message", DOCUMENT_REQUESTS)
def test_document_requests_enter_the_generation_branch(chat_api, message):
    assert _enters_generation_branch(chat_api, message) is True


def test_english_draft_relies_on_the_generation_request_predicate(chat_api):
    """The two operands of the chat condition are not redundant.

    `_classify_top_level_intent` has no fast path for "create a ..." and its
    LLM fallback is abstaining here, so this message routes to generation only
    because `is_generation_request` recognises it. Dropping either operand — or
    "simplifying" the condition to just the classifier — silently breaks
    English drafting requests.
    """
    assert chat_api._classify_top_level_intent(EN_LEASE_DRAFT, "it") == "rag"
    assert chat_api.is_generation_request(EN_LEASE_DRAFT) is True


# --- 1b. Naming an act is not asking for it --------------------------------
# 1 Oct 2026: a lawyer's case story ending in a request for a defence strategy
# was drafted as a document, because "querela contro" anywhere in a message
# counted as a request. Questions and case stories name acts all the time.
CASE_STORIES_AND_QUESTIONS = [
    pytest.param(
        "Tizio, pilota professionista, durante una gara, taglia l'ultima curva prima del "
        "traguardo per superare Caio. Con tale manovra causa un incidente a Caio che si "
        "ribalta riportando lesioni con prognosi di 30 giorni. Caio sporge formale querela "
        "contro Tizio. Tizio riceve l'avviso ex art. 415bis cpp. Si reca quindi da voi per "
        "sapere quale sia la miglior strategia da adottare.",
        id="lawyer-strategy-415bis",
    ),
    pytest.param("Mi hanno licenziato, cosa posso fare?", id="dismissed-what-now"),
    pytest.param(
        "Ho ricevuto un atto di citazione: entro quando devo costituirmi?", id="citazione-deadline"
    ),
    pytest.param("Come funziona l'istanza di fallimento?", id="istanza-how"),
    pytest.param(
        "Vorrei un parere sul contratto di locazione che ho firmato.", id="opinion-not-contract"
    ),
    pytest.param("Fammi capire quale strategia adottare dopo la querela.", id="fammi-capire"),
]
# The other side: a document asked for by its name alone must still be drafted.
DOCUMENTS_REQUESTED_BY_NAME = [
    pytest.param("Querela contro Mario Rossi per diffamazione a mezzo stampa.", id="querela"),
    pytest.param("Nomina del difensore di fiducia per il procedimento n. 123/2026.", id="nomina"),
    pytest.param("Mi serve un ricorso per decreto ingiuntivo.", id="mi-serve"),
    pytest.param("Puoi prepararmi un ricorso per decreto ingiuntivo?", id="asked-as-a-question"),
]


@pytest.mark.parametrize("message", CASE_STORIES_AND_QUESTIONS)
def test_questions_and_case_stories_stay_out_of_generation(chat_api, message):
    assert _enters_generation_branch(chat_api, message) is False


@pytest.mark.parametrize("message", DOCUMENTS_REQUESTED_BY_NAME)
def test_documents_requested_by_name_still_enter_generation(chat_api, message):
    assert _enters_generation_branch(chat_api, message) is True


# --- 2. A genuine calculation is NOT diverted into generation --------------

def test_genuine_calculation_does_not_enter_the_generation_branch(chat_api):
    assert _enters_generation_branch(chat_api, GENUINE_CALCULATION) is False


def test_genuine_calculation_still_auto_routes_to_the_calculator(monkeypatch):
    """The calculation path is untouched: same gate, same threshold."""
    candidate = {
        "calculator_id": "legal_it.registration_tax_leases",
        "score": 3,
        "required_inputs": [{"name": "annual_rent", "type": "decimal"}],
    }
    calls = []

    def fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        return _Response({"status": "matched", "candidates": [candidate]})

    monkeypatch.setattr(calculation.requests, "post", fake_post)

    update = calculation.calculation_gate({"query": GENUINE_CALCULATION})

    assert update == {"calc_route": "calculate", "calculation_match": candidate}
    assert calls[0]["url"].endswith("/match")


# --- 3. Retrieval-only mode bypasses the gate ------------------------------

def test_retrieval_only_gate_never_consults_the_platform(monkeypatch):
    """`skip_calculation` short-circuits the gate node itself.

    No /match call at all: not merely "matched but ignored". The platform is
    the component that would name a calculator, so not asking it is what makes
    the bypass total — and it saves the round trip on every generation turn.
    """
    def fake_post(url, **kwargs):  # pragma: no cover - must never run
        pytest.fail(f"retrieval-only mode called the platform: {url}")

    monkeypatch.setattr(calculation.requests, "post", fake_post)

    assert calculation.calculation_gate(
        {"query": IT_LEASE_DRAFT, "skip_calculation": True}
    ) == {"calc_route": "normal"}


@pytest.mark.parametrize("message", DOCUMENT_REQUESTS)
def test_generation_retrieval_runs_in_retrieval_only_mode(chat_api, monkeypatch, message):
    """_run_generation_sync must ask the graph for retrieval, not for an answer,
    and must come back with the sources and citations the draft needs."""
    captured = {}

    def fake_rag_run(query, **kwargs):
        captured["query"] = query
        captured.update(kwargs)
        return {"raw_result": _retrieval_rows()}

    def fake_generate_document(message_, doc_type, lang, citations, *args, **kwargs):
        captured["citations"] = citations
        return {"draft": "BOZZA", "case_details": {}, "doc_type": doc_type}

    monkeypatch.setattr(chat_api, "rag_run", fake_rag_run)
    monkeypatch.setattr(chat_api, "generate_document", fake_generate_document)

    result = chat_api._run_generation_sync(message, "it", "rental_standard")

    assert captured["skip_calculation"] is True
    assert captured["query"] == message
    # The point of the bypass: retrieval actually produced citable material,
    # and it reached both the reply's source list and the drafting call.
    assert result["sources"] == ["Codice Civile"]
    assert [c["document_name"] for c in captured["citations"]] == ["Codice Civile"]


def test_generation_citations_are_extracted_from_rows_not_from_state(chat_api, monkeypatch):
    """Regression: `_extract_citations` takes result ROWS, not the graph state.

    Passing the state made this raise on its first key, and the handler that
    caught it reset `sources` to [] — so every uncached generation silently lost
    both its sources and its citations, whatever the calculation gate did.
    """
    warnings = []
    monkeypatch.setattr(
        chat_api.logger, "warning", lambda msg, *a, **k: warnings.append(msg % a)
    )
    monkeypatch.setattr(
        chat_api, "rag_run", lambda query, **kwargs: {"raw_result": _retrieval_rows()}
    )
    monkeypatch.setattr(
        chat_api,
        "generate_document",
        lambda *args, **kwargs: {
            "draft": "BOZZA",
            "case_details": {},
            "doc_type": "rental_standard",
        },
    )

    result = chat_api._run_generation_sync(IT_LEASE_DRAFT, "it", "rental_standard")

    assert result["sources"] == ["Codice Civile"]
    assert warnings == []  # retrieval must not have thrown at all


def test_generation_never_returns_a_calculator_result(chat_api, monkeypatch):
    """A drafting turn returns a draft, never a computed figure.

    The stub stands in for a calculation-shaped graph return (what an
    intercepted turn produces: an `answer`, no `raw_result`). Whatever the
    graph says, the generation branch's contract is a draft plus sources —
    there is no path by which a calculator's answer becomes the reply.
    """
    monkeypatch.setattr(
        chat_api,
        "rag_run",
        lambda query, **kwargs: {
            "answer": "Risultato: tax_due: 768.00",
            "calculation_result": {"tax_due": "768.00"},
            "raw_result": [],
        },
    )
    monkeypatch.setattr(
        chat_api,
        "generate_document",
        lambda *args, **kwargs: {
            "draft": "CONTRATTO DI LOCAZIONE",
            "case_details": {},
            "doc_type": "rental_standard",
        },
    )

    result = chat_api._run_generation_sync(IT_LEASE_DRAFT, "it", "rental_standard")

    assert result["draft"] == "CONTRATTO DI LOCAZIONE"
    assert "768.00" not in result["draft"]
    assert "calculation_result" not in result
    assert result["sources"] == []


def test_cached_sections_skip_retrieval_entirely(chat_api, monkeypatch):
    """The pre-existing shortcut still short-circuits before any graph call."""
    monkeypatch.setattr(
        chat_api,
        "rag_run",
        lambda *args, **kwargs: pytest.fail("cached sections must not re-run RAG"),
    )
    monkeypatch.setattr(
        chat_api,
        "generate_document",
        lambda *args, **kwargs: {
            "draft": "BOZZA",
            "case_details": {},
            "doc_type": "rental_standard",
        },
    )

    result = chat_api._run_generation_sync(
        IT_LEASE_DRAFT,
        "it",
        "rental_standard",
        cached_sections=[{"document_title": "Codice Civile"}],
    )

    assert result["sources"] == ["Codice Civile"]


# --- 3b. Document comparison is not a calculator comparison ----------------
# /api/generate routes a message containing a comparison verb to
# _run_comparison_sync, which asks the RAG graph to compare two UPLOADED
# DOCUMENTS and returns its answer as the draft, with its citations as the
# sources. One of the platform's calculators is itself a comparator
# ("confronto gas e luce") and its vocabulary starts with the same verb,
# so a document comparison can auto-route into a
# calculator: "Confronta 'offerta-gas-enel.pdf' e 'offerta-gas-eni.pdf'"
# scores 3 against business.confronto_gas_luce. That calculator takes an
# object_list, so the intercepted turn returns its candidate-collection prompt
# ("Descrivimi la prima offerta...") as the comparison draft, with no
# citations at all.
#
# Comparing two offers numerically IS a calculation; comparing two documents'
# text is not. The verb cannot separate them, so the endpoint's own routing
# decides, and this call has to hold it.
DOCUMENT_COMPARISON = "Confronta 'offerta-gas-enel.pdf' e 'offerta-gas-eni.pdf'"


def test_document_comparison_runs_in_retrieval_only_mode(chat_api, monkeypatch):
    captured = {}

    def fake_rag_run(query, **kwargs):
        captured["query"] = query
        captured.update(kwargs)
        return {
            "answer": "Le due offerte differiscono nel corrispettivo energia.",
            "citations": [{"document_name": "offerta-gas-enel.pdf", "sections": []}],
            "is_comparison": True,
        }

    monkeypatch.setattr(chat_api, "rag_run", fake_rag_run)

    result = chat_api._run_comparison_sync(DOCUMENT_COMPARISON, "it")

    assert captured["skip_calculation"] is True
    # The comparison flow still runs and still produces its own answer and
    # citations — the bypass must not cost the feature anything.
    assert result["answer"].startswith("Le due offerte differiscono")
    assert result["citations"] == [
        {"document_name": "offerta-gas-enel.pdf", "sections": []}
    ]
    assert result["is_comparison"] is True


def test_document_comparison_gate_never_consults_the_platform(monkeypatch):
    def fake_post(url, **kwargs):  # pragma: no cover - must never run
        pytest.fail(f"retrieval-only comparison called the platform: {url}")

    monkeypatch.setattr(calculation.requests, "post", fake_post)

    assert calculation.calculation_gate(
        {"query": DOCUMENT_COMPARISON, "skip_calculation": True}
    ) == {"calc_route": "normal"}


def test_unguarded_comparison_would_be_intercepted(monkeypatch):
    """Why the flag is needed, not just that it is set.

    With the real /match reply this message reaches the gate's auto-route
    threshold, so an unguarded comparison turn is handed to a comparator
    calculator and never reaches comparison_retrieval.
    """
    candidate = {
        "calculator_id": "business.confronto_gas_luce",
        "score": 3,
        "required_inputs": [{"name": "offerte", "type": "object_list"}],
    }
    monkeypatch.setattr(
        calculation.requests,
        "post",
        lambda url, **kwargs: _Response(
            {"status": "matched", "candidates": [candidate]}
        ),
    )

    assert calculation.calculation_gate({"query": DOCUMENT_COMPARISON}) == {
        "calc_route": "calculate",
        "calculation_match": candidate,
    }


# --- 4. Entry routing: skip_calculation is narrow -------------------------

def test_entry_router_sends_retrieval_only_turns_straight_to_retrieval():
    from src.rag.main import route_entry

    assert route_entry({"query": IT_LEASE_DRAFT, "skip_calculation": True}) == (
        "decompose_query"
    )


def test_entry_router_preserves_existing_precedence():
    from src.rag.main import route_entry

    pending = {"calculator_id": "legal_it.registration_tax_leases", "round": 1}
    # Ordinary chat turns are unaffected by the new flag's existence.
    assert route_entry({"query": GENUINE_CALCULATION}) == "calculation_gate"
    assert route_entry({"pending_calculation": pending}) == "calculation_node"
    assert route_entry({"awaiting_clarification": True}) == "rerank_from_clarification"
    assert route_entry({"skip_calculation": False}) == "calculation_gate"


def test_retrieval_only_does_not_consume_an_open_calculation():
    """A generation turn must not be read as the answer to a pending slot.

    Without this, "Redigi un contratto ... 400 euro al mese" arriving while a
    calculation waits for `annual_rent` would be mined for that value: the user
    asked for a document and would get a tax figure computed from a number they
    never offered as an answer. The pending calculation is left untouched for
    whichever later turn genuinely answers it.
    """
    from src.rag.main import route_entry

    assert route_entry(
        {
            "pending_calculation": {"calculator_id": "legal_it.registration_tax_leases"},
            "skip_calculation": True,
        }
    ) == "decompose_query"


def test_retrieval_only_still_allows_the_clarification_rerank():
    """The flag suppresses calculation, not the legal-RAG clarification path."""
    from src.rag.main import route_entry

    assert route_entry(
        {"awaiting_clarification": True, "skip_calculation": True}
    ) == "rerank_from_clarification"


def test_entry_router_is_wired_to_every_branch_it_can_return():
    """A branch the router can name but the graph has not mapped is a crash at
    runtime, on whichever turn first reaches it."""
    from src.rag.main import build_graph

    graph = build_graph(compile_graph=False)
    branches = graph.branches["__start__"]
    mapped = set(next(iter(branches.values())).ends)

    assert {
        "calculation_node",
        "rerank_from_clarification",
        "calculation_gate",
        "decompose_query",
    } <= mapped


def test_run_defaults_to_calculation_enabled(monkeypatch):
    """Only explicit retrieval-only callers get the bypass; chat keeps the gate."""
    import src.rag.main as rag_main

    captured = {}
    monkeypatch.setattr(
        rag_main,
        "_get_compiled_graph",
        lambda: SimpleNamespace(invoke=lambda state: captured.update(state) or state),
    )

    rag_main.run("Calcola l'IRPEF su 42000 euro")
    assert captured["skip_calculation"] is False

    captured.clear()
    rag_main.run("Redigi un contratto", skip_calculation=True)
    assert captured["skip_calculation"] is True


# --- Short topic questions are answered, not drafted as a strategy ------------

@pytest.mark.parametrize("message", [
    "contratto firmato sotto minaccia",
    "cause di nullità del contratto",
    "lasciare l'appartamento prima della fine del contratto",
    "Quali sono le cause di nullità del contratto?",
    "legittimo affidamento nella pubblica amministrazione",
])
def test_a_short_topic_is_a_question(chat_api, message):
    """15 Oct 2026: the classifier filed "contratto firmato sotto minaccia" as a
    case to defend, and the user got a strategy draft instead of art. 1434 c.c."""
    assert chat_api._is_topic_question(message)


@pytest.mark.parametrize("message", [
    "ho firmato un contratto sotto minaccia",                       # own facts
    "il mio inquilino non paga da tre mesi",                        # own facts
    "contratto firmato sotto minaccia: che strategia seguire?",     # asks for a strategy
    "contratto firmato sotto minaccia, cosa devo fare",             # asks what to do
    "come difendersi da un contratto firmato sotto minaccia",       # asks for a defence
    "Tizio firma un contratto di vendita dopo che Caio lo ha minacciato di rivelare un segreto",  # a case
])
def test_cases_and_strategy_requests_stay_with_the_classifier(chat_api, message):
    assert not chat_api._is_topic_question(message)


# --- Exam/defence phrasing bypasses the LLM classifier entirely -------------
#
# Round 10 (19 Oct): _classify_legal_intent truncates the message to 600
# characters before asking the LLM -- a long narrative's actual ask ("il
# candidato... rediga parere") routinely sits past that cutoff, so the LLM
# only ever saw the facts and defaulted to 'rag'. Two held-out exam cases
# showed this: one fell through to plain RAG instead of a defence strategy,
# another (penalty-clause dispute, lots of euro amounts) even reached the
# calculation gate and strong-matched an unrelated calculator. Fixed with a
# deterministic fast path on the FULL message, checked before the LLM call.
# Synthetic phrasings only here, never the held-out cases' own text.

@pytest.mark.parametrize("message", [
    "Il candidato, premessi brevi cenni sull'istituto, rediga motivato parere.",
    "Assuma il Candidato le vesti del difensore della società e prospetti la linea difensiva.",
    "Tizio chiede: assuma la difesa di Caio e indichi la strategia più efficace.",
    "Si prega di redigere parere su quanto segue.",
    # A long fact pattern (>600 chars) whose actual ask comes only at the end --
    # exactly the shape that used to get truncated away before reaching the LLM.
    ("Tizio e Caio stipulano un contratto. " * 40 + "Il candidato esponga la linea difensiva più efficace."),
])
def test_exam_defence_phrasing_bypasses_the_llm_classifier(chat_api, monkeypatch, message):
    def boom(*a, **k):
        raise AssertionError("the LLM must not be called for this phrasing")
    monkeypatch.setattr(chat_api, "_call_chat", boom)
    assert chat_api._classify_legal_intent(message, "it") == "defensive_draft"


def test_non_exam_phrasing_still_goes_through_the_llm_classifier(chat_api):
    """chat_api's own fixture stubs _call_chat to return "rag" -- proves the
    fast path did NOT fire here (it would return "defensive_draft" outright
    without needing the stub at all)."""
    assert chat_api._classify_legal_intent("Quali sono gli orari degli uffici comunali?", "it") == "rag"


# --- The shortcut is narrow; the classifier reads the end of long messages ----
#
# 19 Oct, later: the shortcut's bare "strategia" and "il candidato" sent ordinary
# questions to a defence draft. They now go to the LLM classifier, which reads
# the start and the end of a long message. Synthetic phrasings only.

@pytest.mark.parametrize("message", [
    "Qual è la strategia fiscale migliore per ridurre l'IRES di una srl?",
    "Il candidato sindaco può presentare due liste nello stesso comune?",
    "Posso assumere la difesa di un mio parente in un processo penale?",
])
def test_common_words_no_longer_force_a_defence_draft(chat_api, message):
    """chat_api's stub answers "rag": a "defensive_draft" here could only come
    from the shortcut."""
    assert chat_api._classify_legal_intent(message, "it") == "rag"


@pytest.mark.parametrize("message", [
    "Tizio chiede quale strategia difensiva adottare contro la contestazione.",
    "Il candidato illustri i presupposti della legittima difesa.",
    "Assunte le vesti del difensore di Caio, si indichino le eccezioni proponibili.",
])
def test_defence_phrasing_still_takes_the_shortcut(chat_api, monkeypatch, message):
    def boom(*a, **k):
        raise AssertionError("the LLM must not be called for this phrasing")
    monkeypatch.setattr(chat_api, "_call_chat", boom)
    assert chat_api._classify_legal_intent(message, "it") == "defensive_draft"


def test_the_classifier_reads_the_end_of_a_long_message(chat_api, monkeypatch):
    seen = []

    def fake(messages, **kwargs):
        seen.append(messages[-1].content)
        return "defensive_draft"

    monkeypatch.setattr(chat_api, "_call_chat", fake)
    message = "Tizio e Caio stipulano un contratto di appalto. " * 60 + "Come posso difendermi dalla richiesta?"
    assert chat_api._classify_legal_intent(message, "it") == "defensive_draft"
    assert seen[0].endswith("Come posso difendermi dalla richiesta?")
    assert seen[0].startswith("Tizio e Caio") and len(seen[0]) < len(message)
    assert chat_api._classifier_view("Breve domanda.") == "Breve domanda."


def test_the_calculation_gate_keeps_the_broad_list():
    """Not calculating is right for any strategy question, even when the
    shortcut no longer turns it into a defence draft."""
    from src.rag.calculation import _DEFENCE_REQUEST_RE, _NARRATIVE_DEFENCE_RE
    question = "Qual è la strategia fiscale migliore per ridurre l'IRES di una srl?"
    assert _NARRATIVE_DEFENCE_RE.search(question) and not _DEFENCE_REQUEST_RE.search(question)
