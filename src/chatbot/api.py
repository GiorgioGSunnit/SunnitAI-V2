"""FastAPI backend for the SunnitAI chatbot.

Endpoints:
    POST   /api/chat              — Send a message (creates session if needed)
    POST   /api/sessions          — Create a new session
    GET    /api/sessions          — List all sessions
    GET    /api/sessions/{id}     — Get session history
    DELETE /api/sessions/{id}     — Delete a session
    GET    /api/health            — Health check
    GET    /api/version           — The release this copy runs (the VERSION file, v77)
    GET    /api/documents         — List all documents with section counts
    GET    /api/documents/{id}/sections/{name} — Get full section content
"""

import asyncio
import contextvars
import io
import json
import logging
logging.getLogger("src.rag").setLevel(logging.INFO)
# Without this, src.chatbot.* inherits root (WARNING) and every logger.info in
# this module — generation/persist/correction diagnostics — is silently dropped.
logging.getLogger("src.chatbot").setLevel(logging.INFO)
import os
import re
import time
import urllib.parse
import uuid
from contextlib import asynccontextmanager
from functools import partial
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from .session import (
    ChatBot,
    SessionExpiredError,
    SessionNotFoundError,
    _generate_session_title,
    build_history_messages,
    last_pending_calculation,
    mark_document_session,
)
from ..db.base import get_db
from ..db import crud
from ..db.crud import delete_expired_sessions
from ..db.models import Tenant
from ..db.crud import find_user_document_by_name, get_user_document, find_expired_user_document_by_name, create_user_document, link_documents_to_conversation
from ..rag.main import run as rag_run, driver as neo4j_driver, NEO4J_DATABASE
from ..rag.verbose_logger import vlog
from ..rag import answer_log
from ..rag import progress
answer_log.install()        # v79.19.18: [sid=<session>] on an answer's every log line, its workers' too
from ..rag.document_generation import (
    DOCUMENT_TYPE_REGISTRY,
    SYSTEM_TEMPLATES_BY_KEY,
    _placeholder,
    _extract_docx_elements,
    _extract_pdf_elements,
    _fill_template_gaps,
    _apply_fill_to_docx,
    _build_docx_from_pdf_elements,
    _summarise_da_compilare,
    classify_document_type,
    classify_system_template,
    generate_document,
    is_generation_request,
    _call_chat,
)
from ..rag import feature_flags, protected_sources
from .. import state_paths
from ..rag.answer_processing import _extract_citations
from ..rag.prompts import legal_consultant_system_prefix, length_instruction
from langchain_core.messages import SystemMessage, HumanMessage
from .auth import get_current_user, require_user, create_access_token, verify_password, hash_password
from .billing import enforce_tenant_product_access, serialize_subscription
from . import opinion_export
from .user_store import (get_user_by_email, get_user_by_id,
    get_tenant_by_id, get_tenant_profile_full, upsert_tenant_profile,
    get_user_document_for_generation, create_studio_and_admin,
    create_user_with_invite, get_tenant_invite_code, update_user_profile,
    update_user_credentials, get_user_settings)

logger = logging.getLogger(__name__)


async def _background_doc_expiry_job():
    """Delete expired user documents once per hour."""
    while True:
        await asyncio.sleep(3600)
        try:
            from ..db.base import SessionLocal
            from ..db.crud import cleanup_expired_documents
            db = SessionLocal()
            try:
                count = cleanup_expired_documents(db)
                if count:
                    logger.info("Doc expiry job: removed %d expired document(s)", count)
            finally:
                db.close()
        except Exception as e:
            logger.warning("Doc expiry job failed: %s", e)


async def _background_session_expiry_job():
    """Delete expired conversations (document sessions past their TTL) once per hour.

    conversation_documents rows cascade-delete with the conversation (FK
    ON DELETE CASCADE, migration 0007), so no separate cleanup is needed there.
    """
    while True:
        await asyncio.sleep(3600)
        try:
            from ..db.base import SessionLocal
            db = SessionLocal()
            try:
                count = delete_expired_sessions(db)
                if count:
                    logger.info("Session expiry job: removed %d expired conversation(s)", count)
            finally:
                db.close()
        except Exception as e:
            logger.warning("Session expiry job failed: %s", e)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    from ..rag.cypher_logger import ensure_cypher_log_ready

    log_path = ensure_cypher_log_ready()
    logger.info("Cypher query log file: %s", log_path)
    # Section vectors are written by BE on upload (post_process step 3); BE's
    # scripts/backfill_embeddings_v2.py fills any gaps. V2 writes none.
    from ..rag import corpus_laws       # v79.9 (B2): the primary documents' names, cached for the missing-laws line
    asyncio.get_running_loop().run_in_executor(None, corpus_laws.warm)
    from ..rag import distinction_notes     # 79.19.40.25 (part 1c): a note's laws the corpus table cannot resolve, once
    asyncio.get_running_loop().run_in_executor(None, distinction_notes.startup_check)
    from ..rag import warm_up           # v79.19.36 (E): the IDF count and the rule-anchor queries, once, on boot
    asyncio.get_running_loop().run_in_executor(None, warm_up.run)
    expiry_task = asyncio.create_task(_background_doc_expiry_job())
    session_expiry_task = asyncio.create_task(_background_session_expiry_job())
    yield
    expiry_task.cancel()
    session_expiry_task.cancel()


# ---------------------------------------------------------------------------
# App & chatbot singleton
# ---------------------------------------------------------------------------

app = FastAPI(
    title="SunnitAI ChatBot API",
    description="RAG-powered chatbot over legal documents stored in a Neo4j knowledge graph.",
    version="1.0.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # custom response headers are invisible to the browser unless listed here
    expose_headers=["Content-Disposition", "X-Generation-Message"],
)


@app.exception_handler(SessionExpiredError)
async def _session_expired_handler(request, exc: SessionExpiredError):
    """Central 404 for any session load past its TTL.

    Covers every chatbot.get_session(...) call site uniformly, since most of
    them just check `if session is None` with no local try/except — this
    lets the expiry raised deeper in session.py reach the client without
    touching each call site individually.
    """
    return JSONResponse(status_code=404, content={"detail": "Session expired"})


from .routes.auth import router as auth_router
from .routes.totp import router as totp_router
from .routes.users import router as users_router
from .routes.documents import router as documents_router
from .routes.billing import router as billing_router
from .routes.admin import router as admin_router
from .tracking_ws import router as tracking_router
app.include_router(auth_router, prefix="/api")
app.include_router(totp_router, prefix="/api")
app.include_router(users_router, prefix="/api")
app.include_router(documents_router, prefix="/api")
app.include_router(billing_router, prefix="/api")
app.include_router(admin_router, prefix="/api")
app.include_router(tracking_router, prefix="/api")

chatbot = ChatBot()


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="The user's message")
    session_id: Optional[str] = Field(
        None,
        description="Session ID for multi-turn conversation. Omit to auto-create a new session.",
    )
    document_id: Optional[str] = Field(
        None,
        description="UUID of a user-uploaded document to analyse in this message. "
                    "Used when the user refers to a document without naming it explicitly.",
    )
    document_ids: Optional[List[str]] = Field(
        None,
        description="UUIDs of multiple user-uploaded documents. "
                    "Takes priority over document_id when both are supplied.",
    )
    choice: Optional[Dict[str, Any]] = Field(
        None,
        description="79.19.40.76 (LINE_OPTIONS): the card's selection -- {question_id: [option ids], other: text or "
                    "{question_id: text}}. The message carries the same choice in words; without it the message is "
                    "read as today.",
    )


DEFAULT_LOGO_PATH = "/opt/chatbot/assets/studio_logo.jpeg"
TENANT_LOGOS_BASE = state_paths.tenant_logos_dir()     # v77: /opt/chatbot/state/tenant_logos on the server
ALLOWED_LOGO_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MAX_LOGO_SIZE_BYTES = 5 * 1024 * 1024  # 5MB


class GenerateRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Free-text request describing the opposition case.")
    session_id: Optional[str] = Field(None, description="Session ID for context. Omit to auto-create.")
    studio_name: str = Field("", description="Legal studio or organization name for document header.")
    studio_logo_path: str = Field("", description="Absolute server path to logo image file.")
    doc_type: str = Field("", description="Pre-classified document type; skips classify_document_type if provided.")
    draft: str = Field("", description="Pre-generated draft text; skips generation if provided.")
    section_hint: str = ""


class GenerateResponse(BaseModel):
    draft: str
    case_details: dict
    sources: list
    session_id: str
    doc_type: str = ""


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    original_query: str
    resolved_query: str
    session_language: str = Field(
        default="it",
        description="Active session language code: it, en, or es.",
    )
    status_messages: list = Field(
        default_factory=list,
        description="Pipeline status lines (e.g. retrieval evaluation phase).",
    )
    citations: list = Field(
        default_factory=list,
        description="Structured citation list: [{document_name, document_id, sections}].",
    )

    # PROTECTED_PARAPHRASE_ENABLED: whatever path built them, a protected document's sources leave as references.
    @field_validator("citations")
    @classmethod
    def _protected_references_only(cls, value):
        return protected_sources.redact(value, "chat_response") if isinstance(value, list) else value

    awaiting_clarification: bool = Field(
        default=False,
        description="True when this turn's answer ends with a clarifying question and the "
        "next user message will be used to re-rank the previously retrieved sections "
        "instead of re-running retrieval.",
    )
    awaiting_summary_confirmation: bool = Field(
        default=False,
        description="True when this turn's answer ends with a request to confirm a proposed "
        "conversation summary, and the next user message will confirm/correct it instead "
        "of being treated as a new question.",
    )
    draft: str = Field(
        default="",
        description="Pre-generated draft — used by FE when user picks system template in picker.",
    )
    title: str = Field(
        default="Nuova conversazione",
        description="Auto-generated session title (set after first message).",
    )
    is_comparison: bool = Field(
        default=False,
        description="True when the answer was produced by the comparison retrieval path.",
    )
    generated_document_id: Optional[str] = Field(
        default=None,
        description="UUID of the saved generated document in user_documents. Present when generation_mode.",
    )
    generated_document_name: Optional[str] = Field(
        default=None,
        description="Original filename of the saved generated document.",
    )
    generation_candidates: list = Field(
        default_factory=list,
        description="Ranked candidate system templates ({key, label, codice, score}) when "
        "classify_system_template finds 2+ close matches; FE should prompt the user to pick one.",
    )
    article_citations: list = Field(
        default_factory=list,
        description="CASE_FIRST_SINGLE_SHOT (v60q): the articles the parere cites, which its body cites as references "
        "and never quotes -- [{id ('1062 c.c.'), number, code, rubrica, commi [{n, text}], status (its verdict, or its "
        "line: non applicabile / non trattata), reason, in_body, rows [{article, comma, requisite, status, "
        "supporting_sentence, contradicting_sentence}]: the record's rows, which the body no longer prints (v60r)}], in "
        "the order the parere first cites them, for the frontend to render on demand; empty on every other reply.",
    )
    version: Optional[str] = Field(
        default=None,
        description="v79.12.7 (item 8): the release that wrote a case-first answer («<semver>+<sha>», the VERSION file), "
        "for the frontend to render outside the text; null on every other reply. The body ends with «SunnitAI "
        "<version>» too while FOOTER_IN_BODY is on (the default), never when it is off.",
    )
    interaction: Optional[dict] = Field(
        default=None,
        description="INTERACTIVE_FLOW: the round of an interactive case -- {schema, version, state (topics_offered, "
        "frame_restated, answered), round (1, 2, 3 = the answer), topics [{n, title, anchor, articles, to_verify, "
        "answered}], facts [{kind: party|date|term, text, ...}], questions [{id, n, text, kind: date|yesno|transfer, "
        "about, articles, unlocks}], chosen, changes, actions, seconds}; null on every other reply.",
    )
    answer_id: Optional[str] = Field(
        default=None,
        description="v79.19.22: a case-first answer's id in its session (the parere, or a follow-up answer) -- for "
        "GET /api/opinion/{session_id}/{answer_id}.docx|.md; null on every other reply.",
    )
    answer_kind: Optional[str] = Field(
        default=None,
        description="v79.19.22: «opinion» (the case's first parere) or «follow_up» (an answer within its session); "
        "null on every other reply.",
    )


class SessionResponse(BaseModel):
    session_id: str
    created_at: str
    message_count: int
    title: str = "Nuova conversazione"


class LoginRequest(BaseModel):
    email: str
    password: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    email: str
    studio_name: str = ""
    subscription: Optional[dict] = None


class UserProfileResponse(BaseModel):
    user_id: str
    email: str
    role: str
    studio_name: str = ""
    first_name: str = ""
    last_name: str = ""
    tenant_id: str
    subscription: Optional[dict] = None


class UpdateProfileRequest(BaseModel):
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    display_name: Optional[str] = None
    professional_title: Optional[str] = None
    phone: Optional[str] = None


class CredentialsUpdateRequest(BaseModel):
    current_password: str
    new_password: Optional[str] = None
    username: Optional[str] = None


class RegisterStudioRequest(BaseModel):
    email: str
    password: str
    first_name: str
    last_name: str
    studio_name: str


class RegisterUserRequest(BaseModel):
    email: str
    password: str
    first_name: str
    last_name: str
    invite_code: str


class RegisterStudioResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    email: str
    studio_name: str
    invite_code: str


_PH_PATTERN = re.compile(r"\[[A-ZÀÁÂÄÉÈÊËÍÌÎÏÓÒÔÖÚÙÛÜ\s]+\](?:\s*\([^)]*\))?")

_DOC_FILENAMES = {
    "opposition_act": ("ATTO DI OPPOSIZIONE A DECRETO INGIUNTIVO", "ESCRITO DE OPOSICIÓN A DECRETO MONITORIO", "OPPOSITION TO PAYMENT ORDER", "atto_opposizione"),
    "rental_basic": ("CONTRATTO DI LOCAZIONE CON CEDOLARE SECCA", "CONTRATO DE ARRENDAMIENTO", "RENTAL AGREEMENT", "contratto_locazione_cedolare"),
    "rental_standard": ("CONTRATTO DI LOCAZIONE ABITATIVA", "CONTRATO DE ARRENDAMIENTO RESIDENCIAL", "RESIDENTIAL RENTAL AGREEMENT", "contratto_locazione_abitativa"),
    "rental_student": ("LOCAZIONE ABITATIVA PER STUDENTI UNIVERSITARI", "CONTRATO DE ARRENDAMIENTO PARA ESTUDIANTES", "STUDENT RENTAL AGREEMENT", "contratto_locazione_studenti"),
    "rental_transitional": ("LOCAZIONE ABITATIVA DI NATURA TRANSITORIA", "CONTRATO DE ARRENDAMIENTO TRANSITORIO", "TRANSITIONAL RENTAL AGREEMENT", "contratto_locazione_transitoria"),
    "rental_free_rent": ("CONTRATTO DI LOCAZIONE A CANONE LIBERO", "CONTRATO DE ARRENDAMIENTO A PRECIO LIBRE", "FREE RENT AGREEMENT", "contratto_locazione_canone_libero"),
    "rental_commercial": ("CONTRATTO DI LOCAZIONE AD USO COMMERCIALE", "CONTRATO DE ARRENDAMIENTO COMERCIAL", "COMMERCIAL LEASE AGREEMENT", "contratto_locazione_commerciale"),
    "rental_cancellation": ("DISDETTA CONTRATTO DI LOCAZIONE", "RESCISIÓN CONTRATO DE ARRENDAMIENTO", "RENTAL CANCELLATION NOTICE", "disdetta_locazione"),
    "insurance_cancellation": ("DISDETTA POLIZZA ASSICURATIVA", "RESCISIÓN PÓLIZA DE SEGUROS", "INSURANCE CANCELLATION NOTICE", "disdetta_polizza"),
    "insurance_declaration": ("DICHIARAZIONE SOSTITUTIVA DI POLIZZA ASSICURATIVA", "DECLARACIÓN SUSTITUTIVA DE PÓLIZA", "INSURANCE SUBSTITUTIVE DECLARATION", "dichiarazione_polizza"),
    "employment_dismissal_appeal": ("IMPUGNATIVA DI LICENZIAMENTO", "IMPUGNACIÓN DE DESPIDO", "DISMISSAL APPEAL", "impugnativa_licenziamento"),
    "employment_termination": ("LETTERA DI LICENZIAMENTO PER GIUSTA CAUSA", "CARTA DE DESPIDO POR CAUSA JUSTIFICADA", "TERMINATION LETTER FOR CAUSE", "lettera_licenziamento"),
    "franchising_contract": ("CONTRATTO DI FRANCHISING", "CONTRATO DE FRANQUICIA", "FRANCHISING AGREEMENT", "contratto_franchising"),
    "demand_letter": ("LETTERA DI DIFFIDA", "CARTA DE REQUERIMIENTO", "DEMAND LETTER", "lettera_diffida"),
    "appeal": ("RICORSO", "RECURSO", "APPEAL", "ricorso"),
    "power_of_attorney": ("PROCURA", "PODER NOTARIAL", "POWER OF ATTORNEY", "procura"),
    "sale_agreement": ("CONTRATTO DI COMPRAVENDITA", "CONTRATO DE COMPRAVENTA", "SALE AGREEMENT", "contratto_compravendita"),
    "verbale_assemblea": ("VERBALE DI ASSEMBLEA CONDOMINIALE", "ACTA DE JUNTA DE PROPIETARIOS", "CONDOMINIUM ASSEMBLY MINUTES", "verbale_assemblea"),
    "nota_contestazione": ("NOTA ALLA CONTESTAZIONE", "NOTA A LA CONTESTACIÓN", "NOTICE CONTESTING TRAFFIC VIOLATION", "nota_contestazione"),
    "comparison": ("CONFRONTO TRA DOCUMENTI", "COMPARACIÓN DE DOCUMENTOS", "DOCUMENT COMPARISON", "confronto_documenti"),
}




def _strip_markdown(text: str) -> str:
    text = re.sub(r'\*\*|__', '', text)
    text = re.sub(r'[*_]', '', text)
    return text


# ---------------------------------------------------------------------------
# Generation helpers
# ---------------------------------------------------------------------------

def _raw_result_to_sections(raw_result: list) -> list:
    """Convert raw Neo4j result records to flat dicts for _format_retrieved_sections."""
    sections = []
    seen: set = set()
    for record in raw_result:
        for value in record.values():
            if not isinstance(value, dict) or "properties" not in value:
                continue
            props = value["properties"]
            labels = value.get("labels", [])
            title = props.get("heading") or props.get("title") or ""
            text = props.get("text_en") or props.get("text_it") or props.get("text") or ""
            source = props.get("document_title") or props.get("document_id") or ""
            key = (title, source)
            if key in seen or not (title or text):
                continue
            seen.add(key)
            sections.append({"title": title, "text": text, "document_title": source, "labels": labels})
    return sections


def _merge_citations(a: list, b: list) -> list:
    """Merge two citation lists, deduplicating by document_id."""
    seen = set()
    merged = []
    for cit in a + b:
        did = cit.get("document_id")
        if did and did not in seen:
            seen.add(did)
            merged.append(cit)
        elif not did:
            merged.append(cit)
    return merged[:5]  # cap at 5 documents total


def _get_cached_sections(session) -> Optional[list]:
    """Return converted sections from the most recent RAG-backed assistant message (last 2 turns).

    The normal chat flow stores raw_result in metadata["references"]. A record is
    RAG-backed when its values are dicts containing a "properties" key.
    """
    if not session:
        return None
    assistant_msgs = [m for m in reversed(session.messages) if m.role == "assistant"]
    for msg in assistant_msgs[:2]:
        refs = (msg.metadata or {}).get("references") or []
        if refs and isinstance(refs[0], dict) and "properties" in refs[0]:
            sections = _raw_result_to_sections(refs)
            if sections:
                return sections
    return None


def _build_clarification_message() -> str:
    types_list = "\n".join(
        f"- **{entry['label']}**"
        for entry in DOCUMENT_TYPE_REGISTRY.values()
    )
    return (
        "Non ho capito che tipo di documento vuoi generare. "
        "Puoi specificare meglio la tua richiesta? I tipi di documento disponibili sono:\n\n"
        f"{types_list}\n\n"
        "Indica quale documento desideri e fornisci i dettagli necessari."
    )


def _no_template_message(lang: str) -> str:
    """The catalog has no template close enough to the request.

    Selection by meaning can tell this apart from not understanding the
    request, so it says so instead of listing the 20 legacy document types,
    and offers the two ways forward that exist.
    """
    if lang == "en":
        return ("I don't have a template for this document in the catalog. Try describing it in "
                "other words (the type of act and, if any, the procedure or code), or upload your "
                "own template and I will fill it in with the details you give me.")
    if lang == "es":
        return ("No tengo una plantilla para este documento en el catálogo. Intente describirlo con "
                "otras palabras (el tipo de acto y, si lo hay, el procedimiento o el código), o suba "
                "su propia plantilla y la completaré con los datos que me indique.")
    return ("Nel catalogo non ho un modello per questo documento. Prova a descriverlo con altre "
            "parole (il tipo di atto e, se c'è, la procedura o il codice), oppure carica un tuo "
            "modello: lo compilo io con i dati che mi indichi.")


def _no_template_response(lang: str) -> JSONResponse:
    """400 for a file request the catalog has no template for.

    `code` lets the frontend show `detail` to the user in place of its generic
    error toast; other 400s ("Not a generation request") carry no code and
    stay technical.
    """
    return JSONResponse(
        status_code=400,
        content={"detail": _no_template_message(lang), "code": "no_template"},
    )


def _file_request(request: "GenerateRequest") -> bool:
    """What the two file endpoints accept besides a comparison: a template picked
    from the chat's list (a catalog key), or a message that asks for a document
    - by the keyword check, or by the chat's own reading of a drafting request
    (intake.act_requested, which knows «rediga»).

    18 Dec 2026: the keyword check alone refused the file of a request the chat
    had just offered templates for («Il candidato ... rediga l'atto ...»).
    """
    from ..rag.intake import act_requested
    if (request.doc_type in SYSTEM_TEMPLATES_BY_KEY or is_generation_request(request.message)
            or act_requested(request.message)):
        return True
    logger.warning("file request refused: not a generation request (chars=%d, doc_type=%r)",
                   len(request.message), request.doc_type)
    return False


def _pick_catalog_template(message: str, lang: str) -> str:
    """Catalog key for a generation request that arrives without a chosen
    template, or "unknown" when the catalog has nothing close enough.

    Same selection as /api/chat (by meaning, keyword method as fallback), so
    the file endpoints can no longer pick a template the chat refused. When it
    offers several, the best one is used: the frontend requests a file without
    a choice only after the chat settled on a single template - a picker in
    the chat is answered with an explicit doc_type.
    """
    result = classify_system_template(message, lang, top_k=5)
    if isinstance(result, str):
        return result
    return result[0]["key"] if result else "unknown"


def _run_generation_sync(message: str, session_lang: str, doc_type: str, cached_sections: Optional[list] = None, studio_name: str = "", section_hint: str = "", case_record: str = "") -> dict:
    """case_record (v61): the case-first first read of a narrated case, the drafting call's context (intake.case_record)."""
    citations = None
    if cached_sections is not None:
        sources = sorted({s["document_title"] for s in cached_sections if s.get("document_title")})
    else:
        try:
            # Retrieval only: this call exists to collect the sources the draft
            # will cite, and the intent was already settled upstream. Left
            # unguarded, the calculation gate matches a drafting request on its
            # domain vocabulary alone ("contratto di locazione", "fattura ...
            # IVA") and answers with a tax figure instead of retrieving, so the
            # document would be generated with no sources and no citations.
            rag_state = rag_run(
                message, session_language=session_lang, skip_calculation=True
            )
            raw_result = rag_state.get("raw_result") or []
            retrieved_sections = _raw_result_to_sections(raw_result)
            sources = sorted({s["document_title"] for s in retrieved_sections if s.get("document_title")})
            # _extract_citations takes the Neo4j result ROWS, not the graph
            # state. Handing it the state made it iterate the state's keys and
            # raise on the first one, so this whole block threw on every
            # generation that actually retrieved something: `sources` was
            # computed and then discarded by the handler below, and the draft
            # was written with citations=None. Sources were never lost to the
            # calculation gate alone — they were lost every time.
            citations = _extract_citations(raw_result)
        except Exception as exc:
            logger.warning("RAG retrieval for generation failed: %s", exc)
            sources = []
    gen = generate_document(message, doc_type, session_lang, citations, studio_name, section_hint,
                            **({"case_record": case_record} if case_record else {}))
    return {"draft": gen["draft"], "case_details": gen["case_details"], "sources": sources, "doc_type": gen["doc_type"]}


def _run_comparison_sync(message: str, session_lang: str, cached_sections=None) -> dict:
    """Run a document comparison through the RAG graph, returning answer + citations.

    Retrieval-only, like the generation lookup above, and for a sharper reason:
    a calculator is itself a comparator ("confronto gas e luce") and shares
    this flow's opening verb, so the gate can auto-route a request to compare
    two uploaded files into it. Because the
    comparison's answer is returned as the draft, the caller would hand the
    user that calculator's candidate-collection prompt instead of a comparison,
    with no citations. Comparing two offers numerically is a calculation;
    comparing two documents' text is not, and the verb cannot tell them apart.
    """
    rag_state = rag_run(
        message, session_language=session_lang, skip_calculation=True
    )
    return {
        "answer": rag_state.get("answer", ""),
        "citations": rag_state.get("citations", []),
        "is_comparison": bool(rag_state.get("is_comparison")),
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/auth/login", response_model=AuthResponse)
async def login(request: LoginRequest, db: Session = Depends(get_db)):
    user = get_user_by_email(request.email)
    if not user or not user.get("is_active"):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    if not verify_password(request.password, user["hashed_password"]):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_access_token({
        "sub": str(user["id"]),
        "email": user["email"],
        "role": user["role"],
        "tenant_id": str(user["tenant_id"]),
    })
    tenant_uuid = uuid.UUID(str(user["tenant_id"]))
    tenant = db.query(Tenant).filter(Tenant.id == tenant_uuid).first()
    seats_used = crud.count_active_users_for_tenant(db, tenant_uuid)
    return AuthResponse(
        access_token=token,
        user_id=str(user["id"]),
        email=user["email"],
        studio_name=user.get("studio_name") or "",
        subscription=serialize_subscription(
            crud.get_tenant_subscription(db, tenant_uuid),
            tenant,
            seats_used=seats_used,
        ),
    )


@app.post("/api/auth/register/studio", response_model=RegisterStudioResponse)
async def register_studio(request: RegisterStudioRequest):
    existing = get_user_by_email(request.email)
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")
    hashed = hash_password(request.password)
    user = create_studio_and_admin(
        email=request.email,
        hashed_password=hashed,
        first_name=request.first_name,
        last_name=request.last_name,
        studio_name=request.studio_name,
    )
    token = create_access_token({
        "sub": user["id"],
        "email": user["email"],
        "role": user["role"],
        "tenant_id": user["tenant_id"],
    })
    return RegisterStudioResponse(
        access_token=token,
        user_id=user["id"],
        email=user["email"],
        studio_name=user["studio_name"],
        invite_code=user["invite_code"],
    )


@app.post("/api/auth/register", response_model=AuthResponse)
async def register_user(request: RegisterUserRequest):
    existing = get_user_by_email(request.email)
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")
    hashed = hash_password(request.password)
    try:
        user = create_user_with_invite(
            email=request.email,
            hashed_password=hashed,
            first_name=request.first_name,
            last_name=request.last_name,
            invite_code=request.invite_code,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    token = create_access_token({
        "sub": user["id"],
        "email": user["email"],
        "role": user["role"],
        "tenant_id": user["tenant_id"],
    })
    return AuthResponse(
        access_token=token,
        user_id=user["id"],
        email=user["email"],
        studio_name=user.get("studio_name") or "",
    )


@app.get("/api/auth/me", response_model=UserProfileResponse)
async def get_me(current_user: dict = Depends(require_user), db: Session = Depends(get_db)):
    user = get_user_by_id(current_user["sub"])
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    tenant_uuid = uuid.UUID(str(user["tenant_id"]))
    tenant = db.query(Tenant).filter(Tenant.id == tenant_uuid).first()
    seats_used = crud.count_active_users_for_tenant(db, tenant_uuid)
    return UserProfileResponse(
        user_id=str(user["id"]),
        email=user["email"],
        role=user["role"],
        studio_name=user.get("studio_name") or "",
        first_name=user.get("first_name") or "",
        last_name=user.get("last_name") or "",
        tenant_id=str(user["tenant_id"]),
        subscription=serialize_subscription(
            crud.get_tenant_subscription(db, tenant_uuid),
            tenant,
            seats_used=seats_used,
        ),
    )


@app.put("/api/auth/me", response_model=UserProfileResponse)
async def update_me(
    request: UpdateProfileRequest,
    current_user: dict = Depends(require_user),
    db: Session = Depends(get_db),
):
    try:
        user = update_user_profile(
            user_id=current_user["sub"],
            first_name=request.first_name,
            last_name=request.last_name,
            display_name=request.display_name,
            professional_title=request.professional_title,
            phone=request.phone,
        )
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        tenant_uuid = uuid.UUID(str(user["tenant_id"]))
        tenant = db.query(Tenant).filter(Tenant.id == tenant_uuid).first()
        seats_used = crud.count_active_users_for_tenant(db, tenant_uuid)
        return UserProfileResponse(
            user_id=str(user["id"]),
            email=user["email"],
            role=user["role"],
            studio_name=user.get("studio_name") or "",
            first_name=user.get("first_name") or "",
            last_name=user.get("last_name") or "",
            tenant_id=str(user["tenant_id"]),
            subscription=serialize_subscription(
                crud.get_tenant_subscription(db, tenant_uuid),
                tenant,
                seats_used=seats_used,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.put("/api/auth/me/credentials")
async def update_credentials(
    request: CredentialsUpdateRequest,
    current_user: dict = Depends(require_user),
):
    if not request.new_password and request.username is None:
        raise HTTPException(status_code=400, detail="Provide new_password and/or username")
    try:
        user = update_user_credentials(
            user_id=current_user["sub"],
            current_password=request.current_password,
            new_password=request.new_password,
            username=request.username,
        )
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        return {"ok": True}
    except ValueError as e:
        if "current_password_invalid" in str(e):
            raise HTTPException(status_code=401, detail="Current password is incorrect")
        if "new_password_too_short" in str(e):
            raise HTTPException(status_code=400, detail="New password must be at least 8 characters")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class TenantProfileUpdateRequest(BaseModel):
    legal_name: Optional[str] = None
    display_name: Optional[str] = None
    vat_number: Optional[str] = None
    phone: Optional[str] = None
    website: Optional[str] = None
    address_street: Optional[str] = None
    address_city: Optional[str] = None
    address_postal_code: Optional[str] = None
    address_country: Optional[str] = None
    document_expiry_hours: Optional[int] = None


@app.get("/api/tenant/profile")
async def get_tenant_profile(
    current_user: dict = Depends(require_user),
):
    tenant_id = current_user.get("tenant_id")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="No tenant associated with this account")
    profile = get_tenant_profile_full(tenant_id) or {}
    if "document_expiry_hours" not in profile or profile["document_expiry_hours"] is None:
        profile["document_expiry_hours"] = 24
    return profile


class UserTemplateRequest(BaseModel):
    doc_id: str = Field(..., description="UUID of the user's uploaded template")
    message: str = Field(..., min_length=1, description="Free-text describing what to fill in")
    session_id: Optional[str] = None


@app.post("/api/generate/from-user-template")
async def generate_from_user_template(
    request: UserTemplateRequest,
    current_user: dict = Depends(require_user),
    db: Session = Depends(get_db),
):
    """Fill a user's own uploaded template with data from their message.
    Returns a filled .docx file. PDFs are extracted and rewritten as .docx."""
    user_id = current_user["sub"]
    tenant_id = current_user.get("tenant_id")
    enforce_tenant_product_access(db, uuid.UUID(str(tenant_id)))

    doc_meta = get_user_document_for_generation(user_id, tenant_id, request.doc_id)
    if not doc_meta:
        raise HTTPException(status_code=404, detail="Template not found or access denied")

    storage_path = doc_meta["storage_path"]
    original_filename = doc_meta["original_filename"]

    if not os.path.exists(storage_path):
        raise HTTPException(status_code=500, detail="Template file not found on disk")

    session_id = request.session_id
    _uid = current_user["sub"]
    _tid = current_user.get("tenant_id")
    if not session_id:
        session = chatbot.create_session(user_id=_uid, tenant_id=_tid)
        session_id = session.session_id
    session = chatbot.get_session(session_id, user_id=_uid, db=db)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    session_lang = session.session_language
    session.add_message("user", request.message)

    carta_intestata = get_tenant_profile_full(tenant_id) if tenant_id else None

    ext = os.path.splitext(storage_path)[1].lower()
    is_pdf = ext == ".pdf"

    try:
        elements = _extract_pdf_elements(storage_path) if is_pdf else _extract_docx_elements(storage_path)
        if not elements:
            raise HTTPException(status_code=422, detail="Could not extract any text from the template")
        session_messages = [{"role": m.role, "content": m.content} for m in session.messages]
        fill_map = _fill_template_gaps(
            elements, request.message, carta_intestata, session_lang, session_messages,
            docx_path=None if is_pdf else storage_path,
        )

        if is_pdf:
            docx_bytes = _build_docx_from_pdf_elements(elements, fill_map)
        else:
            docx_bytes = _apply_fill_to_docx(storage_path, fill_map)

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("User template generation error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

    base_name = os.path.splitext(original_filename)[0]
    output_filename = f"{base_name}_compilato.docx"

    _missing = _summarise_da_compilare(fill_map, elements, session_lang)
    confirmation = _build_generation_confirmation(
        session_lang, _missing or None, getattr(fill_map, "inferred", None) or None
    )
    if is_pdf:
        conversion_note = {
            "it": " (il tuo PDF è stato convertito in DOCX)",
            "en": " (your PDF was converted to DOCX)",
            "es": " (tu PDF fue convertido a DOCX)",
        }.get(session_lang, " (il tuo PDF è stato convertito in DOCX)")
        confirmation = confirmation.rstrip(".") + conversion_note + "."
    session.add_message("assistant", confirmation, metadata={})

    return StreamingResponse(
        io.BytesIO(docx_bytes),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{output_filename}"'},
    )


@app.patch("/api/tenant/profile")
async def update_tenant_profile(
    request: TenantProfileUpdateRequest,
    current_user: dict = Depends(require_user),
):
    tenant_id = current_user.get("tenant_id")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="No tenant associated with this account")
    if current_user.get("role") not in ("admin", "superadmin"):
        raise HTTPException(status_code=403, detail="Only admins can update company settings")
    if request.document_expiry_hours is not None and request.document_expiry_hours not in (24, 48, 72):
        raise HTTPException(status_code=400, detail="document_expiry_hours must be 24, 48, or 72")
    fields = {k: v for k, v in request.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(status_code=400, detail="No fields provided")
    updated = upsert_tenant_profile(tenant_id, fields)
    if "document_expiry_hours" not in updated or updated["document_expiry_hours"] is None:
        updated["document_expiry_hours"] = 24
    return updated


@app.post("/api/tenant/logo")
async def upload_tenant_logo(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    """Upload (or replace) the studio's logo, used in generated document
    letterheads. One logo per tenant — re-uploading replaces the existing
    file. No FE UI yet."""
    tenant_id = current_user.get("tenant_id")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="No tenant associated with this account")

    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_LOGO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_LOGO_EXTENSIONS))}",
        )

    contents = await file.read()
    if len(contents) > MAX_LOGO_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="Logo file too large (max 5MB)")

    folder = os.path.join(TENANT_LOGOS_BASE, str(tenant_id))
    os.makedirs(folder, exist_ok=True)

    for existing_file in os.listdir(folder):
        try:
            os.remove(os.path.join(folder, existing_file))
        except OSError:
            pass

    logo_path = os.path.join(folder, f"logo{ext}")
    with open(logo_path, "wb") as f:
        f.write(contents)

    updated = upsert_tenant_profile(tenant_id, {"logo_path": logo_path})
    return {"logo_path": updated.get("logo_path")}


@app.get("/api/tenant/logo")
async def get_tenant_logo(
    current_user: dict = Depends(require_user),
):
    tenant_id = current_user.get("tenant_id")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="No tenant associated with this account")
    profile = get_tenant_profile_full(tenant_id)
    logo_path = profile.get("logo_path") if profile else None
    if not logo_path or not os.path.exists(logo_path):
        raise HTTPException(status_code=404, detail="No logo uploaded yet")
    return FileResponse(logo_path)


@app.get("/api/health")
def health_check():
    return {"status": "ok"}


@app.get("/api/version")
def version_check():
    """v77: the VERSION file (scripts/release.sh): «<semver>+<git short sha>»."""
    from .. import version
    return {"version": version.current()}


@app.get("/api/debug")
async def debug_check():
    """Check connectivity to LLM and Neo4j."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _debug_check_sync)


def _debug_check_sync() -> dict:
    """Synchronous debug checks (runs in thread pool to avoid blocking event loop)."""
    import os
    from dotenv import load_dotenv

    from ..rag.cypher_logger import get_cypher_log_path

    load_dotenv()

    checks = {}

    cypher_log = get_cypher_log_path()
    checks["cypher_log_path"] = cypher_log
    checks["cypher_log_exists"] = os.path.isfile(cypher_log)
    try:
        with open(cypher_log, "a", encoding="utf-8"):
            pass
        checks["cypher_log_writable"] = True
    except OSError as e:
        checks["cypher_log_writable"] = f"error: {e}"

    # Check Neo4j, through the app's own driver (rag/main.py): never a driver of its own per call
    try:
        uri = os.getenv("NEO4J_URI")
        user = os.getenv("NEO4J_USER")
        pwd = os.getenv("NEO4J_PASSWORD")
        checks["neo4j_config"] = {"uri": uri, "user": user, "password_set": bool(pwd)}
        with neo4j_driver.session(database=NEO4J_DATABASE) as session:
            result = session.run("RETURN 1 AS n").single()
            checks["neo4j"] = "ok" if result else "query returned nothing"
    except Exception as e:
        checks["neo4j"] = f"error: {e}"

    # Check LLM
    try:
        base_url = os.getenv("LLM_BASE_URL")
        model = os.getenv("LLM_MODEL")
        api_key = os.getenv("LLM_API_KEY")
        checks["llm_config"] = {
            "base_url": base_url,
            "model": model,
            "api_key_set": bool(api_key),
        }
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=model, api_key=api_key, base_url=base_url, temperature=0
        )
        resp = llm.invoke("Say hello in one word.")
        checks["llm"] = f"ok: {resp.content[:100]}"
    except Exception as e:
        checks["llm"] = f"error: {e}"

    # Check embeddings
    try:
        from ..rag.ai_chat import embedding_model
        test = embedding_model.embed_query("test")
        checks["embeddings"] = f"ok: dim={len(test)}"
    except Exception as e:
        checks["embeddings"] = f"error: {e}"

    return checks


@app.get("/api/documents")
def list_documents():
    """List all Document nodes with their section counts."""
    try:
        with neo4j_driver.session(database=NEO4J_DATABASE) as session:
            result = session.run(
                "MATCH (d:Document)-[:CONTAINS]->(s:Section) "
                "RETURN d.name AS document_name, d.id AS document_id, count(s) AS section_count "
                "ORDER BY d.name"
            )
            documents = [
                {
                    "document_name": r["document_name"],
                    "document_id": r["document_id"],
                    "section_count": r["section_count"],
                }
                for r in result
            ]
    except Exception as e:
        logger.error("list_documents error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    return {"documents": documents}


@app.get("/api/documents/{document_id}/sections/{section_name}")
def get_section(document_id: str, section_name: str):
    """Return full content of a specific section."""
    decoded_doc_id = urllib.parse.unquote(document_id)
    decoded_section = urllib.parse.unquote(section_name)
    parts = decoded_doc_id.split("::")
    doc_hash = parts[1] if len(parts) >= 2 else decoded_doc_id
    try:
        with neo4j_driver.session(database=NEO4J_DATABASE) as session:
            result = session.run(
                "MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(s:Section) "
                # an old answer's link to a Section renamed by scripts/rename_odd_sections.py
                "WHERE s.name = $section_name OR s.name_before_rename = $section_name "
                "RETURN d.name AS document_name, d.document_type AS document_type, s.name AS section_name, "
                "s.abstract AS abstract, s.plain_text AS plain_text "
                "LIMIT 1",
                doc_id=decoded_doc_id,
                section_name=decoded_section,
            )
            row = result.single()
    except Exception as e:
        logger.error("get_section error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    if not row:
        raise HTTPException(status_code=404, detail="Section not found")
    if protected_sources.enabled() and protected_sources.classify(
            decoded_doc_id, row["document_type"], row["document_name"], [row["plain_text"], row["abstract"]]):
        # PROTECTED_PARAPHRASE_ENABLED: a protected document's section is shown by reference only.
        return {"document_name": row["document_name"],
                "section_name": protected_sources.redact_section({"name": row["section_name"]})["name"],
                "abstract": "", "plain_text": "", "protected": True}
    return {
        "document_name": row["document_name"],
        "section_name": row["section_name"],
        "abstract": protected_sources.strip_notices(row["abstract"]) if protected_sources.enabled() else row["abstract"] or "",
        "plain_text": protected_sources.strip_notices(row["plain_text"]) if protected_sources.enabled() else row["plain_text"] or "",
    }


@app.post("/api/sessions", response_model=SessionResponse)
def create_session(current_user: dict = Depends(require_user), db: Session = Depends(get_db)):
    enforce_tenant_product_access(db, uuid.UUID(str(current_user["tenant_id"])))
    session = chatbot.create_session(
        user_id=current_user["sub"],
        tenant_id=current_user.get("tenant_id"),
    )
    return SessionResponse(
        session_id=session.session_id,
        created_at=session.created_at,
        message_count=0,
        title=session.title,
    )


@app.get("/api/sessions")
def list_sessions(current_user: dict = Depends(require_user), db: Session = Depends(get_db)):
    enforce_tenant_product_access(db, uuid.UUID(str(current_user["tenant_id"])))
    return chatbot.list_sessions(user_id=current_user["sub"], db=db)


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str, current_user: dict = Depends(require_user), db: Session = Depends(get_db)):
    enforce_tenant_product_access(db, uuid.UUID(str(current_user["tenant_id"])))
    session = chatbot.get_session(session_id, user_id=current_user["sub"], db=db)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    view = _protected_session_view(session.to_dict())
    from ..rag import line_options      # 79.19.40.76 (LINE_OPTIONS): the open card, answerable again
    pending = line_options.pending_card(session.anchors) if line_options.enabled() else None
    return {**view, "pending_interaction": pending} if pending else view


# ── v79.19.22: the answer's progress (server-sent events) and the opinion's export ─────────────────────────────
PROGRESS_WAIT_S = 60.0          # a stream waits this long for its answer to start (subscribed before /api/chat)
PROGRESS_MAX_S = 1800.0         # one stream at most this long
PROGRESS_POLL_S = 0.25
PROGRESS_KEEPALIVE_S = 15.0
DOCX_MEDIA = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


@app.get("/api/chat/progress/{session_id}")
def chat_progress(session_id: str, current_user: dict = Depends(require_user), db: Session = Depends(get_db)):
    """v79.19.22: the progress of the session's answer as server-sent events -- «event: progress» frames, data
    {"type": "progress", "stage", "label_it", "detail", "seq"} (src/rag/progress.py), the answer in progress replayed
    from its first event, else the next one to start (a client subscribes just before POST /api/chat); the stream ends
    after «done», or with no answer started within PROGRESS_WAIT_S. Kept in memory for the answer's lifetime, never in
    Postgres. Only the session's own user: 404 for any other."""
    enforce_tenant_product_access(db, uuid.UUID(str(current_user["tenant_id"])))
    user_id = str(current_user["sub"])
    session = chatbot.get_session(session_id, user_id=user_id, db=db)
    known = progress.snapshot(session_id)
    if session is None or (known and known["user"] and known["user"] != user_id):
        raise HTTPException(status_code=404, detail="Session not found")
    logger.info("%sprogress: stream opened", answer_log.prefix(session_id))
    return StreamingResponse(_progress_stream(session_id, user_id), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "Connection": "keep-alive",
                                      "X-Accel-Buffering": "no"})


async def _progress_stream(session_id: str, user_id: str):
    first = progress.snapshot(session_id)
    target = first["answer"] if first and not first["done"] else int((first or {}).get("answer") or 0) + 1
    sent, t0 = 0, time.time()
    last = t0
    yield ": progress\n\n"
    while time.time() - t0 < PROGRESS_MAX_S:
        snap = progress.snapshot(session_id)
        if snap and snap["answer"] >= target and snap["user"] in ("", user_id):
            if snap["answer"] > target:             # a newer answer started meanwhile: that one
                target, sent = snap["answer"], 0
            for event in snap["events"][sent:]:
                yield f"event: progress\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                last = time.time()
            sent = len(snap["events"])
            if snap["done"]:
                logger.info("%sprogress: stream closed after %d events", answer_log.prefix(session_id), sent)
                return
        elif time.time() - t0 > PROGRESS_WAIT_S:
            logger.info("%sprogress: no answer started, stream closed", answer_log.prefix(session_id))
            return
        if time.time() - last > PROGRESS_KEEPALIVE_S:
            yield ": keep-alive\n\n"
            last = time.time()
        await asyncio.sleep(PROGRESS_POLL_S)


def _opinion_answer(session_id: str, answer_id: str, current_user: dict, db: Session):
    """(the answer's message, the case) of the requesting user's session, else 404."""
    enforce_tenant_product_access(db, uuid.UUID(str(current_user["tenant_id"])))
    session = chatbot.get_session(session_id, user_id=current_user["sub"], db=db)
    found = opinion_export.find_answer(session, answer_id) if session is not None else None
    if found is None:
        raise HTTPException(status_code=404, detail="Answer not found")
    return found


def _export_profile(current_user: dict) -> Optional[dict]:
    """The tenant's profile for the letterhead (as document generation reads it); None when unreadable."""
    try:
        tenant_id = current_user.get("tenant_id")
        return get_tenant_profile_full(tenant_id) if tenant_id else None
    except Exception:           # noqa: BLE001 -- no letterhead rather than no export
        logger.warning("opinion export: tenant profile not read", exc_info=True)
        return None


def _attachment(name: str) -> dict:
    return {"Content-Disposition": f"attachment; filename=\"{name}\"; filename*=UTF-8''{urllib.parse.quote(name)}"}


@app.get("/api/opinion/{session_id}/{answer_id}.docx")
def export_opinion_docx(session_id: str, answer_id: str, current_user: dict = Depends(require_user),
                        db: Session = Depends(get_db)):
    """v79.19.22: a case-first answer (the parere or a follow-up answer) as .docx -- the tenant's letterhead, its
    sections as headings and paragraphs, §5 «Profili processuali e termini» as a list, the rulings as quotes with their
    estremi (opinion_export). 404 unless the answer is in the requesting user's session."""
    message, case = _opinion_answer(session_id, answer_id, current_user, db)
    data = opinion_export.build_docx(message.content, _export_profile(current_user), case,
                                     (message.metadata or {}).get("answer_client") or "")      # 79.19.38 (C3)
    logger.info("%sopinion export: docx %s (%d bytes)", answer_log.prefix(session_id), answer_id, len(data))
    return Response(content=data, media_type=DOCX_MEDIA, headers=_attachment(opinion_export.filename(case, "docx")))


@app.get("/api/opinion/{session_id}/{answer_id}.md")
def export_opinion_md(session_id: str, answer_id: str, current_user: dict = Depends(require_user),
                      db: Session = Depends(get_db)):
    """v79.19.22: the same answer as markdown (opinion_export.build_md). 404 unless it is the requesting user's."""
    message, case = _opinion_answer(session_id, answer_id, current_user, db)
    text = opinion_export.build_md(message.content, _export_profile(current_user), case,
                                   (message.metadata or {}).get("answer_client") or "")        # 79.19.38 (C3)
    logger.info("%sopinion export: md %s", answer_log.prefix(session_id), answer_id)
    return Response(content=text.encode("utf-8"), media_type="text/markdown; charset=utf-8",
                    headers=_attachment(opinion_export.filename(case, "md")))


def _protected_session_view(data: dict) -> dict:
    """PROTECTED_PARAPHRASE_ENABLED: the saved messages' sources (citations, the sections a clarification
    re-ranks) as references for a protected document. The saved session keeps them: the re-rank needs the text."""
    if not protected_sources.enabled():
        return data
    messages = []
    for m in data.get("messages") or []:
        if isinstance(m, dict) and (m.get("citations") or m.get("pending_sections")):
            m = {**m}
            if isinstance(m.get("citations"), list):
                m["citations"] = protected_sources.redact(m["citations"], "session_history")
            if isinstance(m.get("pending_sections"), list):
                m["pending_sections"] = protected_sources.redact_flat(m["pending_sections"])
        messages.append(m)
    return {**data, "messages": messages}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str, current_user: dict = Depends(require_user), db: Session = Depends(get_db)):
    enforce_tenant_product_access(db, uuid.UUID(str(current_user["tenant_id"])))
    if not chatbot.delete_session(session_id, user_id=current_user["sub"]):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "deleted", "session_id": session_id}


def _persist_generated_docx(
    draft: str,
    doc_type: str,
    user_id: str,
    tenant_id: str,
    case_details: dict | None = None,
) -> tuple:
    """Save draft as a DOCX file on disk and create a user_documents record.
    Applies full letterhead (logo, studio name, address) if tenant profile exists.
    Uses case_details to build a meaningful filename (e.g. includes client name).
    Returns (document_id_str, original_filename) or (None, None) on failure."""
    try:
        from docx import Document as _DocxDoc
        from docx.shared import Inches, Pt, RGBColor
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        import io as _io
        from ..db.base import SessionLocal as _SL
        from ..constants import PRIVATE_DOCS_BASE as _BASE

        _catalog_entry = SYSTEM_TEMPLATES_BY_KEY.get(doc_type)
        if _catalog_entry:
            _label = _catalog_entry.get("label") or _catalog_entry.get("tipo_atto", "Documento")
        else:
            _label = doc_type.replace("_", " ").replace("-", " ").title() if doc_type else "Documento"
        _slug = re.sub(r"[^a-z0-9]+", "_", _label.lower()).strip("_")

        # Build meaningful filename from case_details — include client/subject name
        _name_suffix = ""
        if case_details:
            # Try common name fields in priority order
            _name_candidate = (
                case_details.get("conduttore") or
                case_details.get("nome_assistito") or
                case_details.get("nome_difensore") or
                case_details.get("debitore") or
                case_details.get("cliente") or
                case_details.get("nome") or
                case_details.get("richiedente") or
                case_details.get("locatore") or
                ""
            )
            # Only use if it's a real value, not a placeholder
            if _name_candidate and "[DA COMPILARE]" not in _name_candidate:
                # Sanitize: keep only letters, numbers, spaces; truncate to 30 chars
                _clean = re.sub(r"[^a-zA-Z0-9\s]", "", _name_candidate).strip()[:30]
                _clean_slug = re.sub(r"\s+", "_", _clean).lower()
                if _clean_slug:
                    _name_suffix = f"_{_clean_slug}"

        _filename = f"{_slug}{_name_suffix}.docx"

        _doc = _DocxDoc()
        _ph = "[DA COMPILARE]"

        # ── Letterhead ────────────────────────────────────────────────────
        _tenant_profile = get_tenant_profile_full(tenant_id) if tenant_id else None
        if _tenant_profile:
            _logo_path = _tenant_profile.get("logo_path") or ""
            if _logo_path and os.path.exists(_logo_path):
                _logo_para = _doc.add_paragraph()
                _logo_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _logo_run = _logo_para.add_run()
                _logo_run.add_picture(_logo_path, width=Inches(2.5))
                _logo_para.paragraph_format.space_after = Pt(12)

            _name_val = _tenant_profile.get("legal_name") or _tenant_profile.get("display_name") or _ph
            _name_para = _doc.add_paragraph()
            _name_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _name_run = _name_para.add_run(_name_val)
            _name_run.bold = True
            _name_run.font.size = Pt(11)

            _addr_parts = [
                _tenant_profile.get("address_street") or _ph,
                f"{_tenant_profile.get('address_postal_code') or _ph} {_tenant_profile.get('address_city') or _ph}",
                _tenant_profile.get("address_country") or _ph,
            ]
            _addr_para = _doc.add_paragraph(", ".join(_addr_parts))
            _addr_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

            _contact_para = _doc.add_paragraph(
                f"Tel: {_tenant_profile.get('phone') or _ph}  |  Web: {_tenant_profile.get('website') or _ph}"
            )
            _contact_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

            _vat_para = _doc.add_paragraph(f"P.IVA: {_tenant_profile.get('vat_number') or _ph}")
            _vat_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

            _sep_para = _doc.add_paragraph()
            _sep_para.paragraph_format.space_before = Pt(6)
            _sep_run = _sep_para.add_run("─" * 60)
            _sep_run.font.size = Pt(8)
            _sep_run.font.color.rgb = RGBColor(180, 180, 180)
            _sep_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _sep_para.paragraph_format.space_after = Pt(12)

        # ── Document title ────────────────────────────────────────────────
        _title_para = _doc.add_paragraph()
        _title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _title_run = _title_para.add_run(_label)
        _title_run.bold = True
        _title_run.font.size = Pt(14)
        _doc.add_paragraph()

        # ── Draft content ─────────────────────────────────────────────────
        for _line in _strip_markdown(draft).split("\n"):
            _doc.add_paragraph(_line)

        _folder = os.path.join(_BASE, tenant_id, user_id)
        os.makedirs(_folder, exist_ok=True)
        _storage_path = os.path.join(_folder, f"{uuid.uuid4()}.docx")
        _buf = _io.BytesIO()
        _doc.save(_buf)
        _raw = _buf.getvalue()
        with open(_storage_path, "wb") as _f:
            _f.write(_raw)

        _db = _SL()
        try:
            _rec = create_user_document(
                _db,
                user_id=uuid.UUID(user_id),
                tenant_id=uuid.UUID(tenant_id),
                original_filename=_filename,
                storage_path=_storage_path,
                file_size_bytes=len(_raw),
                scope="personal",
                document_role="generated",
                expires_at=None,
            )
            return str(_rec.id), _filename
        finally:
            _db.close()
    except Exception as _exc:
        logger.warning("_persist_generated_docx failed: %s", _exc)
        return None, None


def _missing_generated_fields(result: Optional[Dict[str, Any]], lang: str) -> Optional[List[str]]:
    """Which fields the generated document still needs, for the chat message.

    Filling a user's own template produces a fill_map whose blanks
    _summarise_da_compilare reads back. Generation writes free text, so there is
    no map to inspect - but the catalog entry's own `fields` carry the same
    information: extract_system_template_fields returns each one with the value
    found in the request, or empty when the user never gave it, and those are
    exactly the ones the model had to leave as a placeholder.
    """
    if not isinstance(result, dict):
        return None
    details = result.get("case_details")
    if not isinstance(details, dict) or not details:
        return None
    # No placeholder left in the document means nothing to report, whatever the
    # extraction thought was missing.
    if _placeholder(lang) not in (result.get("draft") or ""):
        return None
    missing = [
        str(name).replace("_", " ").strip()
        for name, value in details.items()
        if not str(value or "").strip()
    ]
    return missing[:12] or None


def _document_cut_note(lang: str, read_chars: int, total_chars: int) -> str:
    """Tell the user an answer was written from only the start of their document.

    The model is told the text was cut; without this the user never was, and
    took an answer about the first pages as an answer about the whole file.
    """
    pct = max(1, min(99, round(100 * read_chars / total_chars)))
    if lang == "en":
        return (
            f"\n\n---\n**Note:** this document is longer than I can read at once. "
            f"I read roughly the first {pct}% of the text, so this answer does not "
            "take the rest into account. If your question concerns that part, paste "
            "the passage here or upload that section as a separate file."
        )
    if lang == "es":
        return (
            f"\n\n---\n**Nota:** el documento es más largo de lo que puedo leer de una vez. "
            f"He leído aproximadamente el primer {pct}% del texto, así que esta respuesta "
            "no tiene en cuenta el resto. Si su pregunta se refiere a esa parte, pegue aquí "
            "el fragmento o cargue esa sección como archivo separado."
        )
    return (
        f"\n\n---\n**Nota:** il documento è più lungo di quanto posso leggere in una volta. "
        f"Ho letto circa il primo {pct}% del testo, quindi questa risposta non tiene conto "
        "della parte restante. Se la domanda riguarda quella parte, incolla qui il passaggio "
        "o carica quella sezione come file separato."
    )


def _build_generation_confirmation(
    lang: str,
    missing_fields: Optional[List[str]] = None,
    inferred_fields: Optional[List[str]] = None,
) -> str:
    if lang == "es":
        base = "He generado el documento solicitado."
        suffix_tpl = " Los siguientes campos deben completarse manualmente: {fields}."
        inferred_tpl = " He deducido estos campos del contexto — verifícalos: {fields}."
    elif lang == "en":
        base = "I have generated the requested document."
        suffix_tpl = " The following fields need to be filled in manually: {fields}."
        inferred_tpl = " I inferred these fields from context — please verify them: {fields}."
    else:
        base = "Ho generato il documento richiesto."
        suffix_tpl = " I seguenti campi devono essere compilati manualmente: {fields}."
        inferred_tpl = " Ho dedotto dal contesto questi campi — verificali: {fields}."
    out = base
    if missing_fields:
        out += suffix_tpl.format(fields=", ".join(missing_fields))
    if inferred_fields:
        out += inferred_tpl.format(fields=", ".join(inferred_fields))
    return out


@app.post("/api/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest, current_user: Optional[dict] = Depends(get_current_user), db: Session = Depends(get_db)):
    """Generate a legal document draft from a free-text request.

    Classifies the document type, extracts case details, retrieves relevant sections
    from the knowledge base, and returns a structured draft.
    """
    is_comparison_request = bool(re.search(
        r'\b(confronta\b|confronto\s+(tra|fra|dei|di|delle|degli)\b|differenze?\s+tra\b|compara\b|paragona\b|versus\b|vs\.?)\b',
        request.message, re.IGNORECASE
    )) or request.doc_type == "comparison"

    if not is_comparison_request and not _file_request(request):
        raise HTTPException(status_code=400, detail="Not a generation request")

    if current_user:
        enforce_tenant_product_access(db, uuid.UUID(str(current_user["tenant_id"])))

    session_id = request.session_id
    _uid = current_user["sub"] if current_user else None
    _tid = current_user.get("tenant_id") if current_user else None
    if not session_id:
        session = chatbot.create_session(user_id=_uid, tenant_id=_tid)
        session_id = session.session_id

    session = chatbot.get_session(session_id, user_id=_uid, db=db)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    session_lang = session.session_language

    if current_user and not request.studio_name:
        _profile = get_user_by_id(current_user["sub"])
        if _profile:
            request = request.model_copy(update={"studio_name": _profile.get("studio_name") or ""})

    if is_comparison_request:
        doc_type = "comparison"
    else:
        doc_type = classify_document_type(request.message, session_lang)
        if doc_type == "unknown":
            doc_type = _pick_catalog_template(request.message, session_lang)
        if doc_type == "unknown":
            clarification = _no_template_message(session_lang)
            session.add_message("user", request.message)
            session.add_message("assistant", clarification)
            return GenerateResponse(
                session_id=session_id, draft=clarification, case_details={}, sources=[], doc_type="unknown"
            )

    cached = _get_cached_sections(session)
    session.add_message("user", request.message)

    try:
        loop = asyncio.get_event_loop()
        if is_comparison_request:
            comparison_result = await loop.run_in_executor(
                None, partial(_run_comparison_sync, request.message, session_lang, cached)
            )
            result = {
                "draft": comparison_result.get("answer", ""),
                "case_details": {},
                "sources": comparison_result.get("citations", []),
                "doc_type": "comparison",
                "studio_name": request.studio_name,
            }
        else:
            result = await loop.run_in_executor(
                None, partial(_run_generation_sync, request.message, session_lang, doc_type, cached, request.studio_name, request.section_hint)
            )
    except Exception as exc:
        logger.error("Generation error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

    session.add_message(
        "assistant",
        _build_generation_confirmation(
            session_lang, _missing_generated_fields(result, session_lang)
        ),
        metadata={"sources": result.get("sources", [])},
    )
    return GenerateResponse(session_id=session_id, **result)


@app.post("/api/generate/download")
async def generate_download(request: GenerateRequest, current_user: Optional[dict] = Depends(get_current_user), db: Session = Depends(get_db)):
    """Generate opposition act and return as a downloadable .docx file."""
    try:
        from docx import Document
        from docx.shared import Cm, Inches, Pt, RGBColor
        from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
    except ImportError:
        raise HTTPException(
            status_code=503,
            detail="python-docx is not installed. Add 'python-docx>=1.1.0' to pyproject.toml and reinstall.",
        )

    is_comparison_request = bool(re.search(
        r'\b(confronta\b|confronto\s+(tra|fra|dei|di|delle|degli)\b|differenze?\s+tra\b|compara\b|paragona\b|versus\b|vs\.?)\b',
        request.message, re.IGNORECASE
    )) or request.doc_type == "comparison"

    # 79.19.40.37 (4.3): the act's variants picked in the frontend's picker -- it posts the narrated request, which
    # is no generation request by its words (400 before); the session's kept brief is the generator's input instead
    _act_pend = None
    from ..rag.act_drafting import drafting_on as _act_drafting_on
    from ..rag.request_blueprint import enabled as _request_types_on
    # 79.19.40.41 (part 1): the kept brief drafts only with ACT_DRAFTING on (off: as with REQUEST_TYPES off)
    if not is_comparison_request and request.session_id and request.doc_type and _request_types_on() \
            and _act_drafting_on():
        _act_pend = _act_pending(chatbot.get_session(request.session_id,
                                                     user_id=current_user["sub"] if current_user else None, db=db))
        if _act_pend and request.doc_type not in {c.get("key") for c in _act_pend.get("candidates") or []}:
            _act_pend = None
    if not is_comparison_request and not _act_pend and not _file_request(request):
        raise HTTPException(status_code=400, detail="Not a generation request")

    if current_user:
        enforce_tenant_product_access(db, uuid.UUID(str(current_user["tenant_id"])))

    session_id = request.session_id
    _uid = current_user["sub"] if current_user else None
    _tid = current_user.get("tenant_id") if current_user else None
    if not session_id:
        session = chatbot.create_session(user_id=_uid, tenant_id=_tid)
        session_id = session.session_id
    session = chatbot.get_session(session_id, user_id=_uid, db=db)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    session_lang = session.session_language

    if current_user and not request.studio_name:
        _profile = get_user_by_id(current_user["sub"])
        if _profile:
            request = request.model_copy(update={"studio_name": _profile.get("studio_name") or ""})

    if is_comparison_request:
        doc_type = "comparison"
    elif request.doc_type and (
        request.doc_type in SYSTEM_TEMPLATES_BY_KEY
        or request.doc_type in {"comparison"}
    ):
        doc_type = request.doc_type
    else:
        doc_type = classify_document_type(request.message, session_lang)
        if doc_type == "unknown":
            doc_type = _pick_catalog_template(request.message, session_lang)
        if doc_type == "unknown":
            # The chat answers this case itself (status "generation_no_template")
            # and the frontend does not ask for a file then, so reaching here
            # means a caller skipped the chat's answer.
            logger.warning("generate_download: no catalog template for the request; refused")
            return _no_template_response(session_lang)
    cached = _get_cached_sections(session)

    loop = asyncio.get_event_loop()
    if is_comparison_request and not request.draft:
        comparison_result = await loop.run_in_executor(
            None, partial(_run_comparison_sync, request.message, session_lang)
        )
        request = request.model_copy(update={"draft": comparison_result.get("answer", "")})

    try:
        if request.draft:
            result = {"draft": request.draft, "doc_type": doc_type, "sources": []}
        elif _act_pend:
            from ..rag import act_drafting as _act_drafting
            _act_step = await loop.run_in_executor(None, partial(
                _act_drafting.from_pending, _act_pend, doc_type,
                _act_generator(session_lang, cached, request.studio_name), SYSTEM_TEMPLATES_BY_KEY))
            result = {"draft": _act_step["draft"], "doc_type": doc_type, "sources": _act_step["sources"],
                      "case_details": _act_step["case_details"]}
        else:
            result = await loop.run_in_executor(
                None, partial(_run_generation_sync, request.message, session_lang, doc_type, cached, "", request.section_hint)
            )
    except ValueError as exc:
        logger.warning("Generation catalog miss for doc_type=%r: %s", doc_type, exc)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("Generation error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

    lang_idx = {"it": 0, "es": 1, "en": 2}.get(session_lang, 0)
    _catalog_entry = SYSTEM_TEMPLATES_BY_KEY.get(doc_type)
    if _catalog_entry:
        doc_title = _catalog_entry.get("label") or _catalog_entry.get("tipo_atto", "Documento")
        _slug = re.sub(r"[^a-z0-9]+", "_", doc_title.lower()).strip("_")
        filename = f"{_slug}.docx"
    elif doc_type in _DOC_FILENAMES:
        doc_info = _DOC_FILENAMES[doc_type]
        doc_title = doc_info[lang_idx]
        filename = f"{doc_info[3]}.docx"
    else:
        logger.error(
            "generate_download: doc_type=%r not in SYSTEM_TEMPLATES_BY_KEY or _DOC_FILENAMES "
            "— catalog key mismatch. Returning 400.",
            doc_type,
        )
        raise HTTPException(
            status_code=400,
            detail=_build_clarification_message(),
        )
    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    tenant_profile = None
    if current_user and current_user.get("tenant_id"):
        tenant_profile = get_tenant_profile_full(current_user["tenant_id"])

    if tenant_profile:
        ph = _placeholder(session_lang)

        logo_path_val = tenant_profile.get("logo_path") or ""
        if logo_path_val and os.path.exists(logo_path_val):
            logo_para = doc.add_paragraph()
            logo_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            logo_run = logo_para.add_run()
            logo_run.add_picture(logo_path_val, width=Inches(2.5))
            # Space after logo before studio name
            logo_para.paragraph_format.space_after = Pt(12)

        name_val = tenant_profile.get("legal_name") or tenant_profile.get("display_name") or ph
        name_para = doc.add_paragraph()
        name_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        name_run = name_para.add_run(name_val)
        name_run.bold = True
        name_run.font.size = Pt(11)

        address_parts = [
            tenant_profile.get("address_street") or ph,
            f"{tenant_profile.get('address_postal_code') or ph} {tenant_profile.get('address_city') or ph}",
            tenant_profile.get("address_country") or ph,
        ]
        address_para = doc.add_paragraph(", ".join(address_parts))
        address_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

        contact_para = doc.add_paragraph(
            f"Tel: {tenant_profile.get('phone') or ph}  |  Web: {tenant_profile.get('website') or ph}"
        )
        contact_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

        vat_para = doc.add_paragraph(f"P.IVA: {tenant_profile.get('vat_number') or ph}")
        vat_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Separator line and spacing before document title
        sep_para = doc.add_paragraph()
        sep_para.paragraph_format.space_before = Pt(6)
        sep_run = sep_para.add_run("─" * 60)
        sep_run.font.size = Pt(8)
        sep_run.font.color.rgb = RGBColor(180, 180, 180)
        sep_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sep_para.paragraph_format.space_after = Pt(12)

    title_para = doc.add_paragraph()
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title_para.add_run(doc_title)
    title_run.bold = True
    title_run.font.size = Pt(14)
    doc.add_paragraph()

    for line in _strip_markdown(result["draft"]).split("\n"):
        para = doc.add_paragraph()
        parts = _PH_PATTERN.split(line)
        matches = _PH_PATTERN.findall(line)
        for i, part in enumerate(parts):
            if part:
                para.add_run(part)
            if i < len(matches):
                hl_run = para.add_run(matches[i])
                hl_run.font.highlight_color = WD_COLOR_INDEX.YELLOW

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)

    # Persist the generated document. Without this the file only ever existed as
    # an in-memory blob on the client: it vanished on page refresh, never showed
    # up in the user's documents folder, and the correction flow had no
    # generated_document_id to target. Any failure here is logged and swallowed —
    # it must never block the download the user is waiting on.
    #
    # The FE only calls this endpoint when /api/chat returned no
    # generated_document_id (its fallback path), so this does not double-persist.
    # The guard below covers the case anyway.
    # The message is also returned as a header: this endpoint answers with the
    # file itself, so the frontend had nothing to show and fell back to its own
    # hardcoded line, which cannot mention the fields still to fill in.
    _dl_message = _build_generation_confirmation(
        session_lang, _missing_generated_fields(result, session_lang)
    )

    _dl_prev = (session.messages[-1].metadata or {}) if session.messages else {}
    if _uid and _tid and not _dl_prev.get("generated_document_id"):
        try:
            from ..constants import PRIVATE_DOCS_BASE as _DL_BASE
            _dl_bytes = buf.getvalue()          # does not move the stream position
            _dl_folder = os.path.join(_DL_BASE, _tid, _uid)
            os.makedirs(_dl_folder, exist_ok=True)
            _dl_storage = os.path.join(_dl_folder, f"{uuid.uuid4()}.docx")
            with open(_dl_storage, "wb") as _df:
                _df.write(_dl_bytes)
            _dl_rec = create_user_document(
                db,
                user_id=uuid.UUID(_uid),
                tenant_id=uuid.UUID(_tid),
                original_filename=filename,
                storage_path=_dl_storage,
                file_size_bytes=len(_dl_bytes),
                scope="personal",
                document_role="generated",
                expires_at=None,
            )
            session.add_message(
                "assistant",
                _dl_message,
                metadata={
                    "generated_document_id": str(_dl_rec.id),
                    "generated_document_name": filename,
                },
            )
            chatbot._save_sessions()
            logger.info(
                "generate_download: persisted doc_id=%s name=%r size=%d",
                _dl_rec.id, filename, len(_dl_bytes),
            )
        except Exception as _dl_exc:
            logger.warning("generate_download: failed to persist document: %s", _dl_exc)

    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            # percent-encoded: headers are ASCII only, the message is Italian
            "X-Generation-Message": urllib.parse.quote(_dl_message),
        },
    )


# ---------------------------------------------------------------------------
# Document-aware intent detection helper
# ---------------------------------------------------------------------------

import re as _re_doc

# Two patterns:
# 1. Filenames inside quotes (single or double) — captures spaces and special chars
# 2. Filenames without quotes — word chars and hyphens only
# Two quoted patterns:
# 1. Quoted with extension — most reliable
# 2. Quoted without extension — only if name is >= 5 chars (avoids matching
#    short quoted strings like "ok", "sì", article references etc.)
_FILENAME_QUOTED_RE = _re_doc.compile(
    r'"([^"<>\n]+?\.(?:pdf|docx?|txt))"', _re_doc.IGNORECASE
)
_FILENAME_QUOTED_NO_EXT_RE = _re_doc.compile(
    r'"([A-Za-z][^"<>\n]{4,}?)"', _re_doc.IGNORECASE
)
_FILENAME_BARE_RE = _re_doc.compile(
    r'\b([\w][\w\-]*\.(?:pdf|docx?|txt))\b', _re_doc.IGNORECASE
)

# Words that strongly signal "I want to READ this document"
_ANALYSE_SIGNALS = {
    # Italian — verb forms
    "riassumi", "riassumimi", "analizza", "analizzami", "spiegami",
    "interpreta", "interpretami", "estrai", "dimmi", "descrivimi",
    "cosa dice", "cosa prevede", "cosa contiene", "cosa stabilisce",
    "chi sono le parti", "qual è", "quali sono", "come funziona",
    # Italian — noun forms (e.g. "fammi un riassunto", "voglio un'analisi")
    "riassunto", "analisi", "sintesi", "estratto", "riepilogo",
    "fammi un", "dammi un", "vorrei un", "vorrei sapere",
    # English
    "summarise", "summarize", "explain", "what does", "who are",
    "summary", "analysis", "extract", "tell me",
    # Spanish/French
    "résume", "explique", "analiza",
}

# Words that strongly signal "I want to GENERATE a document FROM this"
_GENERATE_SIGNALS = {
    "compila", "compilami", "riempi", "riempimi", "usa", "usalo", "usala",
    "usa questo", "usa questa", "genera con", "crea con", "usa come template",
    "usa come modello", "fill", "use this", "use as template",
    # Duplication / copy-with-changes — very common for form workflows
    "duplica", "duplicami", "copia", "copiami",
    "fanne una copia", "fai una copia", "fammi una copia",
    "stesso modulo", "stesso documento", "stessa richiesta",
    "uguale ma con", "uguale con", "identico ma con",
    # Generation verbs
    "generami", "genera", "rigenerami", "rigenera",
    "rifai", "rifammi", "ricreami", "ricrea",
    # Data substitution signals
    "modifica i dati", "cambia i dati", "aggiorna i dati", "sostituisci i dati",
    "con i miei dati", "con i dati di", "con i dati del", "con i dati della",
    "cambia il nome", "cambia solo il nome", "sostituisci il nome", "aggiorna il nome",
    "cambia nome", "cambia cognome", "cambia il cognome",
    "con nome", "con cognome",
    # English equivalents
    "generate", "regenerate", "duplicate", "copy with", "same form", "same document",
    "change the data", "update the data", "replace the data",
    "with my details", "with the details of",
}


# Words that signal "fix the document you just made for me" rather than
# "make me a new one". Deliberately excludes creation verbs (genera, crea,
# duplica) so a genuine new-document request still falls through.
_CORRECTION_SIGNALS = {
    "correggi", "correggimi", "correzione",
    "cambia", "cambiami", "modifica", "modificami",
    "aggiorna", "aggiornami", "sostituisci", "rimpiazza",
    "rifallo", "rifammelo", "ho sbagliato", "è sbagliato", "e sbagliato",
    "non è corretto", "non e corretto",
    "correct", "fix", "change", "update", "replace", "redo",
}


# Words that used to signal the user wants a defensive draft built against an
# uploaded judicial document (comparsa di risposta, memoria difensiva,
# opposizione, ...), rather than a plain read/summary of it.
# "contesto" (the noun "context") was deliberately excluded — as a bare
# substring it would hit far more often on ordinary analyse/RAG questions
# ("in questo contesto...") than on the verb "(io) contesto" (I dispute).
# Superseded by _classify_legal_intent (LLM-based); kept here for reference.
# _DEFENSIVE_TRIGGERS = [
#     "controcausa", "comparsa di risposta", "memoria difensiva",
#     "atto di difesa", "prepara la difesa", "scrivi la difesa",
#     "redigi la difesa", "difendimi", "difendi il caso",
#     "risposta alla citazione", "opposizione al decreto",
#     "atto di opposizione", "ricorso contro", "impugno",
#     "mi difendo", "difesa del caso",
#     "strategia difensiva", "definisci la strategia", "strategia legale",
#     "analisi del caso", "analizza il caso", "valuta il caso",
#     "generami una strategia", "prepara una strategia",
# ]


def _is_correction_request(message: str) -> bool:
    """True if the message reads as a correction to an existing document.

    Requires an explicit change verb — continuation words alone ("anche",
    "invece") are too common to be safe. An analyse intent wins, so
    "spiegami anche ..." is never treated as a correction.
    """
    lower = message.lower()
    if any(s in lower for s in _ANALYSE_SIGNALS):
        return False
    return any(s in lower for s in _CORRECTION_SIGNALS)


def _find_last_generated_doc(session, max_lookback: int = 12):
    """Return (doc_id, doc_name) for the most recent generated document in the
    session, or (None, None).

    Only the last `max_lookback` messages are scanned so a generation from much
    earlier in a long conversation is not mistaken for the correction target.
    """
    if session is None:
        return None, None
    for msg in reversed(session.messages[-max_lookback:]):
        meta = msg.metadata or {}
        doc_id = meta.get("generated_document_id")
        if doc_id:
            return doc_id, meta.get("generated_document_name")
    return None, None


def _next_version_filename(name: str) -> str:
    """'X_compilato.docx' → 'X_compilato_v2.docx' → 'X_compilato_v3.docx'."""
    base, ext = os.path.splitext(name)
    m = re.match(r'^(.*)_v(\d+)$', base)
    if m:
        return f"{m.group(1)}_v{int(m.group(2)) + 1}{ext}"
    return f"{base}_v2{ext}"


# Comparison verbs, mirroring the fast path in _classify_top_level_intent. Decides
# whether several attached documents mean "compare these" or merely "several files
# are attached and my question is about one of them".
_COMPARISON_VERB_RE = re.compile(
    r'\b(confronta|paragona|compara|compare|versus|vs\.?)\b'
    r'|confronto\s+(tra|fra|dei|di|delle|degli)\b'
    r'|differenze?\s+(tra|fra|dei|di)\b',
    re.IGNORECASE,
)

# Meta-words for the artifact itself. Safe with any determiner, since
# nobody asks a general legal question about "the file". Determiners
# include preposizioni articolate ("dal documento", "nel file") — those
# are how users actually phrase it and the bare-article list missed them.
_DET = (r"(?:quest[oa]|quell[oa]|quel|il|lo|la"
        r"|d[ae]l|nel|sul|al|d[ae]llo|nello|sullo|allo"
        r"|d[ae]lla|nella|sulla|alla)\s+|l['’]\s*")
_ANAPHORIC_DOC_RE = re.compile(
    r"(?:" + _DET + r")(?:file|document[oi]|modul[oi]|allegat[oi]|pdf)\b"
    r"|\b(?:this|that|the)\s+(?:file|document|attachment)\b",
    re.IGNORECASE,
)
# These nouns also name real legal concepts, so a bare article is not
# enough: "il contratto di locazione richiede la forma scritta?" is a
# corpus question, not a reference to an upload. Require a demonstrative.
_ANAPHORIC_CONTENT_RE = re.compile(
    r"\b(?:quest[oa]|quell[oa]|quel)\s+"
    r"(?:contratt[oi]|att[oi]|ricors[oi]|verbal[ei]|sentenz[ae]|fattur[ae]|"
    r"istanz[ae]|memori[ae]|certificat[oi]|test[oi])\b",
    re.IGNORECASE,
)
# Upload references, in the two shapes users actually write: the verb
# form ("che ho appena caricato") and the participle attached to the noun
# ("dal documento caricato"). Near-certain references either way.
_UPLOAD_REF_RE = re.compile(
    r"\b(?:ti\s+)?ho\s+(?:appena\s+)?(?:caricato|allegato|inviato|mandato)\b"
    r"|\bappena\s+(?:caricat|allegat|inviat)[oa]\b"
    r"|\b(?:documento|file|contratto|atto|modulo|pdf|allegato"
    r"|fattura|sentenza|istanza|memoria|relazione|perizia)\s+"
    r"(?:che\s+ho\s+)?(?:appena\s+)?(?:caricat|allegat|inviat)[oiae]\b"
    r"|\b(?:just\s+)?(?:uploaded|attached)\b",
    re.IGNORECASE,
)


def _refers_to_upload(message: str) -> bool:
    """The message names a file or points at an upload (the document branch's own tests: a filename, «questo
    documento», «ho caricato») -- INTERACTIVE_FLOW: a narrative case that does is analysed with the file's text."""
    return bool(_detect_document_intent(message or "") or _ANAPHORIC_DOC_RE.search(message or "")
                or _ANAPHORIC_CONTENT_RE.search(message or "") or _UPLOAD_REF_RE.search(message or ""))


def _detect_document_intent(message: str) -> list:
    """
    Return all filenames mentioned in the message as a list.
    Priority:
      1. Quoted strings with file extension (.pdf, .docx, .txt) — most reliable
      2. Bare word filenames with extension
      3. Quoted strings WITHOUT extension — only used as fallback when (1) and (2)
         find nothing, to handle cases like "documento X" without .pdf suffix.
         These are passed to the fuzzy DB lookup which confirms if they match a real file.
    """
    seen = set()
    result = []

    # Step 1: quoted with extension
    for m in _FILENAME_QUOTED_RE.findall(message):
        clean = m.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            result.append(clean)

    # Step 2: bare with extension (on message with quoted filenames removed)
    _msg_without_quoted = _FILENAME_QUOTED_RE.sub("", message)
    for m in _FILENAME_BARE_RE.findall(_msg_without_quoted):
        clean = m.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            result.append(clean)

    # Step 3: quoted without extension — only if steps 1+2 found nothing
    # This handles "documento X" references where user omitted the extension
    if not result:
        for m in _FILENAME_QUOTED_NO_EXT_RE.findall(message):
            clean = m.strip()
            # Skip very common Italian words and short strings
            _SKIP = {"documento", "file", "atto", "contratto", "sì", "no",
                     "ok", "vero", "falso", "questo", "quello", "testo"}
            if clean and clean.lower() not in seen and clean.lower() not in _SKIP:
                seen.add(clean.lower())
                result.append(clean)

    return result


def _classify_doc_intent(
    message: str, session_lang: str, filename: str = "", default: str = "rag"
) -> str:
    """
    Given a message that references an uploaded document, decide whether the
    user wants to:
      - 'analyse'  → read, summarise, extract info from the document
      - 'generate' → use the document as a template to produce a new one
      - 'rag'      → the file mention was incidental; treat as normal RAG query

    Uses signal words first (fast, no LLM). Falls back to a single LLM call
    only when signals are ambiguous.
    """
    lower = message.lower()

    try:
        _intent = _classify_legal_intent(message, session_lang)
        if _intent == "defensive_draft":
            return "defensive_draft"
    except Exception:
        pass

    analyse_hit = any(s in lower for s in _ANALYSE_SIGNALS)
    generate_hit = any(s in lower for s in _GENERATE_SIGNALS)

    if analyse_hit and not generate_hit:
        return "analyse"
    if generate_hit and not analyse_hit:
        return "generate"

    # Ambiguous or no signal — ask the LLM
    system = (
        "Sei un classificatore di intenzioni. L'utente ha menzionato un documento caricato. "
        "Rispondi con UNA SOLA parola:\n"
        "- 'analyse' se l'utente vuole leggere, riassumere o estrarre informazioni dal documento\n"
        "- 'generate' se l'utente vuole usare il documento come template per generarne uno nuovo, "
        "compilarlo con dati diversi, duplicarlo con modifiche, creare una copia con dati aggiornati, "
        "o produrre un nuovo documento simile con informazioni diverse\n"
        "- 'rag' se la menzione del file è incidentale e la domanda riguarda altro\n"
        "Rispondi SOLO con una di queste tre parole."
    )
    _human = message
    if filename:
        _human += f"\nNome file: {filename}"
    try:
        result = _call_chat(
            [SystemMessage(content=system), HumanMessage(content=_human)],
            max_tokens=5,
        ).strip().lower()
        if result in ("analyse", "generate", "rag"):
            return result
    except Exception:
        pass
    return default


def _classify_top_level_intent(message: str, session_lang: str) -> str:
    """
    Classify the top-level intent of a message as one of:
      - 'generate'  → user wants a legal document created from scratch
      - 'compare'   → user wants to compare two specific uploaded documents
      - 'rag'       → question, analysis, or anything else

    Strategy:
    1. Fast path: strong unambiguous generation triggers (no LLM needed)
    2. Fast path: explicit comparison — must have comparison verb AND two quoted names
    3. LLM call only for ambiguous cases that have some signal
    4. Default to 'rag' when uncertain
    """
    lower = message.lower()

    # ── Fast path: strong generation triggers ─────────────────────────────
    _GEN_STRONG = [
        "redigimi", "generami", "scrivimi", "preparami", "creami",
        # "fammi" only with an article: "fammi capire / sapere" is a question
        "fammi un", "fammi una", "fammi il ", "fammi la ", "fammi l'",
        "elaborami", "stendimi", "formulami", "producimi",
        "scrivi un", "scrivi una", "redigi un", "redigi una",
        "genera un", "genera una", "crea un", "crea una",
        "prepara un", "prepara una",
        "scrivi atto", "scrivi contratto", "scrivi memoria", "scrivi ricorso",
        "scrivi istanza", "scrivi diffida", "scrivi dichiarazione",
        "redigi atto", "redigi contratto", "redigi memoria", "redigi ricorso",
        "genera atto", "genera documento", "genera contratto",
        "draft a", "draft an", "write a contract", "write a letter",
        "redacta un", "redacta una",
        "ho bisogno di un contratto", "ho bisogno di una lettera",
        "ho bisogno di un atto", "ho bisogno di una memoria",
        "voglio un contratto", "voglio una lettera", "voglio un atto",
        "vorrei un contratto", "vorrei una lettera", "vorrei un atto",
    ]
    if any(t in lower for t in _GEN_STRONG):
        return "generate"

    # ── Fast path: comparison — verb AND two quoted document names ─────────
    _has_comparison_verb = bool(re.search(
        r'\b(confronta|paragona|compara|compare|versus|vs\.?)\b'
        r'|confronto\s+(tra|fra|dei|di|delle|degli)\b'
        r'|differenze?\s+(tra|fra|dei|di)\b',
        message, re.IGNORECASE
    ))
    _quoted_names = re.findall(r'"[^"]{3,}"', message)
    if _has_comparison_verb and len(_quoted_names) >= 2:
        return "compare"

    # ── No signal at all → RAG immediately, no LLM call ───────────────────
    _has_any_signal = bool(re.search(
        r'\b(scrivi|redigi|genera|crea|prepara|elabora|formula|'
        r'stendi|produce|draft|write|create|voglio|vorrei|'
        r'ho bisogno|confronta|paragona|compara|differenze)\b',
        message, re.IGNORECASE
    ))
    if not _has_any_signal:
        return "rag"

    # ── LLM fallback for ambiguous cases ──────────────────────────────────
    system = (
        "Sei un classificatore di intenzioni per un assistente legale italiano. "
        "Classifica il messaggio in UNA di queste categorie:\n\n"
        "- 'generate': l'utente vuole creare un documento legale da zero "
        "(contratto, memoria difensiva, atto, ricorso, istanza, nomina, ecc.)\n"
        "- 'compare': l'utente vuole confrontare DUE documenti specifici già "
        "caricati — richiede esplicitamente due nomi di file tra virgolette\n"
        "- 'rag': domanda su temi legali, analisi, spiegazione, o qualsiasi "
        "altro caso\n\n"
        "REGOLE IMPORTANTI:\n"
        "- Parole come 'confronto', 'differenze', 'paragone' usate in contesto "
        "legale generico (es. 'disponibile ad ogni confronto') NON sono richieste "
        "di confronto documenti → usa 'rag'\n"
        "- Solo 'generate' quando l'utente vuole un documento NUOVO creato per lui\n"
        "- In caso di dubbio usa 'rag'\n\n"
        "Rispondi SOLO con una parola: generate, compare, o rag."
    )
    try:
        result = _call_chat(
            [SystemMessage(content=system), HumanMessage(content=_classifier_view(message))],
            max_tokens=5,
        ).strip().lower()
        if result in ("generate", "compare", "rag"):
            return result
    except Exception:
        pass
    return "rag"


# A short message that names a legal topic, with no facts of the user's own and
# no request for a strategy, is a question, whatever the classifier says: on 15
# Oct 2026 "contratto firmato sotto minaccia" got a full strategy draft instead
# of an answer on art. 1434 c.c. Ambiguous words ("sono", "ci") are not taken as
# first person; anything longer or with own facts is left to the classifier.
# v61: the rule moved to src/rag/intake.py (topic_question; TOPIC_MAX_WORDS and its patterns there).


def _is_topic_question(message: str) -> bool:
    """v61: the rule lives in the intake (intake.topic_question), which applies it."""
    from ..rag import intake
    return intake.topic_question(message)


_CLASSIFY_HEAD_CHARS = 400
_CLASSIFY_TAIL_CHARS = 800


def _classifier_view(message: str) -> str:
    """What the intent classifiers read: the whole message when short, else
    its start and its end. It used to read only the first 600 characters, and
    a long fact pattern's actual ask ("…come posso difendermi?", "…rediga
    parere") comes at the end."""
    message = message or ""
    if len(message) <= _CLASSIFY_HEAD_CHARS + _CLASSIFY_TAIL_CHARS:
        return message
    return f"{message[:_CLASSIFY_HEAD_CHARS]}\n[…]\n{message[-_CLASSIFY_TAIL_CHARS:]}"


def _routed_intent(message: str, legal_intent: str, pending_calculation: Optional[dict] = None) -> str:
    """ROUTER_ENABLED (src/rag/query_router.py): the request's route, logged with its reasons. The intents
    that decided before keep precedence -- a defensive draft, a generation, a calculation still collecting
    inputs or one the message asks for; a "rag" request the router reads as a narrative (a fact pattern
    with a request for action or a parere) goes to the strategy pipeline. Direct and ccnl requests keep
    the RAG path, tagged. Unchanged with the flag off."""
    from ..rag import query_router

    if not query_router.enabled():
        return legal_intent
    try:
        route = query_router.classify(message)
    except Exception as exc:
        logger.warning("chat: router failed, intent kept: %s", exc)
        return legal_intent
    intent = legal_intent
    if legal_intent == "rag" and route["route"] == "narrative":
        if pending_calculation or query_router.asks_calculation(message):
            logger.info("chat: route=narrative, but a calculation keeps precedence")
        else:
            intent = "defensive_draft"
    logger.info("chat: route=%s intent=%s->%s reasons=%s", route["route"], legal_intent, intent,
                "; ".join(route["reasons"]))
    vlog("chat_route", {"route": route["route"], "intent_before": legal_intent, "intent": intent})
    return intent


def _case_first_answer(result: dict) -> bool:
    """v77: a case-first answer -- a single-shot parere (kind «answer») or the parere written again («regenerate»), a
    topic answer of the rounds («answer», «deepen»): it ends with the version's footer and goes to the held-out set.
    The help text, round 1's questions, a document request are not answers."""
    return result.get("kind") in _INTERACTIVE_ANSWER_KINDS and bool((result.get("answer") or "").strip())


def _interactive_reply(session, session_id: str, message: str, result: dict, mode: str,
                       user_meta: Optional[dict] = None, case: Optional[str] = None) -> "ChatResponse":
    """INTERACTIVE_FLOW: the turn recorded in the session (its state in the anchors, the messages tagged with the
    round), the summarization contract honoured as the defensive branch does, the reply with its interaction field.
    v77: a case-first answer ends with «SunnitAI <version>» and is saved to the held-out set (heldout.save: the
    prompt, the upload's text when it is the case, the intake, the answer)."""
    from ..rag import interactive_flow
    answer_version = None
    if _case_first_answer(result):
        from .. import version
        from . import heldout
        from ..rag import intake as intake_mod
        # v79.12.7 (item 8): the version as the response's metadata; the footer in the body only under FOOTER_IN_BODY
        answer_version = version.current()
        result = {**result, "answer": interactive_flow.with_version(result.get("answer") or ""),
                  "version": answer_version}
        read = (user_meta or {}).get("intake") or (intake_mod.log_view((result.get("state") or {}).get("intake"))
                                                   if (result.get("state") or {}).get("intake") else {})
        heldout.save(session_id, message, result, mode, read, case)
    session.anchors = interactive_flow.store(session.anchors, result["state"])
    answer_log.note_state(result.get("state"))         # v79.19.18: the answer's summary line reads it
    # v79.19.22: the parere and each follow-up answer get an id in the session -- the export endpoints find them by it
    answer_id = uuid.uuid4().hex if answer_version else None
    answer_kind = ("follow_up" if mode == "follow_up" else "opinion") if answer_id else None
    # 79.19.38 (C3): the client(s) the opinion is for -- the exports' title line («Parere legale per …»)
    answer_client = ""
    if answer_id:
        try:
            answer_client = interactive_flow.opinion_client(result.get("state") or {})
        except Exception:       # noqa: BLE001 -- no name read: the title line without it
            answer_client = ""
    session.add_message("user", message, metadata={"type": "interactive", **(user_meta or {})})
    if user_meta and user_meta.get("document_id"):
        mark_document_session(session)
    if len(session.messages) == 1:
        session.title = _generate_session_title(message)
    session.add_message("assistant", result["answer"], metadata={
        "type": "interactive", "kind": result.get("kind"),
        **({"version": answer_version} if answer_version else {}),                  # v79.12.7 (item 8)
        **({"answer_id": answer_id, "answer_kind": answer_kind} if answer_id else {}),  # v79.19.22
        **({"answer_client": answer_client} if answer_client else {}),                # 79.19.38 (C3)
        **({"citations": result["citations"]} if result.get("citations") else {}),
        **({"article_citations": result["article_citations"]} if result.get("article_citations") else {}),
        **({"act_pending": result["act_pending"]} if result.get("act_pending") else {}),      # 79.19.40.39 (2f)
        **({"interaction": result["interaction"]} if result.get("interaction") and _session_keys_kept() else {})})
    if result.get("interaction") and _card_keys_kept():     # 79.19.40.76 (LINE_OPTIONS): the card kept on its message
        session.messages[-1].metadata = {**(session.messages[-1].metadata or {}), "interaction": result["interaction"]}
    if result.get("kind") == "line_offer" and _card_keys_kept() and session.expires_at is not None:
        # 79.19.40.76 (LINE_OPTIONS): a paused answer kept 30 days, a document's conversation too
        from datetime import datetime as _dt, timedelta as _td, timezone as _tz
        from ..rag import line_options as _line_options
        _when = session.expires_at if session.expires_at.tzinfo else session.expires_at.replace(tzinfo=_tz.utc)
        session.expires_at = max(_when, _dt.now(_tz.utc) + _td(days=_line_options.RETAIN_DAYS))
    confirmation = session._summarize_if_needed()
    if confirmation:
        session.add_message("assistant", confirmation, metadata={
            "awaiting_summary_confirmation": True,
            "pending_summary": {"text": session._pending_summary, "covers_turns": session._pending_summary_covers},
            "type": "summary_confirmation",
        })
    session._dirty = True
    chatbot._save_sessions()
    from ..rag import legal_check as _legal_check   # 79.19.40.68 (F, LEGAL_CHECK): record-only, the answer as it is
    offer = result.get("kind") == "line_offer"      # 79.19.40.69 (LINE_CHOICE): a question, no answer to record
    if _legal_check.enabled() and not offer:
        try:
            _legal_check.run(result.get("state"))
        except Exception:                           # noqa: BLE001 -- never the answer's
            logger.warning("legal_check: not run", exc_info=True)
    from ..rag import run_record as _run_record     # 79.19.40.62 (RUN_RECORD): the answer's record, one JSON line
    if _run_record.enabled() and not offer:
        _run_record.emit(result.get("state"), result["answer"])
    from ..rag import fit_passage as _fit_passage   # 79.19.40.66 (WRITER_FIT_PASSAGE): the passages' counts, one line
    if _fit_passage.enabled() and not offer:
        _fit_passage.emit(result.get("state"), result["answer"])
    vlog("interactive_turn", {"session_id": session_id, "mode": mode, "kind": result.get("kind"),
                              "state": (result.get("interaction") or {}).get("state"),
                              "version": (result.get("interaction") or {}).get("version")})
    return ChatResponse(
        session_id=session_id, answer=result["answer"], citations=result.get("citations") or [],
        original_query=message, resolved_query=message, session_language=session.session_language,
        status_messages=[f"interactive_{mode}"], awaiting_summary_confirmation=bool(confirmation),
        title=session.title, interaction=result.get("interaction"),
        article_citations=result.get("article_citations") or [], version=answer_version,
        answer_id=answer_id, answer_kind=answer_kind)                                   # v79.19.22


async def _interactive_follow_up(session_id: str, message: str, uid: Optional[str], db: Session,
                                 choice: Optional[dict] = None) -> Optional["ChatResponse"]:
    """INTERACTIVE_FLOW: a reply within the session's open interaction, or None (none open, or a message it does not
    hold: the old path). Any failure is logged with its traceback and the old path answers."""
    from ..rag import interactive_flow
    session = chatbot.get_session(session_id, user_id=uid, db=db)
    state = interactive_flow.active(session.anchors) if session is not None else None
    if state is None:
        if session is not None:         # 79.19.40.76 (LINE_OPTIONS): a reply to a card whose state is gone
            return _card_gone_reply(session, session_id, message, choice)
        return None
    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, partial(interactive_flow.follow_up, message, state,
                                                          **({"choice": choice} if choice else {})))
    except Exception as exc:
        logger.error("chat: interactive follow-up failed, the old path answers: %s", exc, exc_info=True)
        return None
    if result is None:
        return None
    if result.get("document"):          # v60 (H): the document asked for in the user's own words
        if result.get("kind") == "document_request":
            session.anchors = interactive_flow.store(session.anchors, result["state"])
            return _interactive_document(session, session_id, message, uid, session.tenant_id, force=True)
        _interactive_reply(session, session_id, message, result, "follow_up")
        return _interactive_document(session, session_id, message, uid, session.tenant_id, force=True,
                                     record_user=False)
    return _interactive_reply(session, session_id, message, result, "follow_up",
                              user_meta={"choice": choice} if choice and _card_keys_kept() else None)


def _card_keys_kept() -> bool:
    from ..rag import line_options
    return line_options.enabled()


def _card_gone_reply(session, session_id: str, message: str, choice: Optional[dict]) -> Optional["ChatResponse"]:
    """79.19.40.76 (LINE_OPTIONS): the card answered (a choice, or a reply to the last message's open card) and the
    conversation's state gone -- line_options.GONE_TEXT and the action «restart_case» with the case's first message.
    None otherwise (the old path)."""
    from ..rag import line_options
    if not line_options.gone(choice, session.messages, message):
        return None
    first = next((m.content for m in session.messages if m.role == "user"), "")
    field = line_options.gone_field(first)
    session.add_message("user", message, metadata={"type": "interactive", **({"choice": choice} if choice else {})})
    session.add_message("assistant", line_options.GONE_TEXT, metadata={"type": "interactive", "kind": "card_gone",
                                                                       "interaction": field})
    session._dirty = True
    chatbot._save_sessions()
    vlog("line_options", {"step": "gone", "session_id": session_id, "choice": bool(choice)})
    return ChatResponse(session_id=session_id, answer=line_options.GONE_TEXT, original_query=message,
                        resolved_query=message, session_language=session.session_language,
                        status_messages=["card_gone"], title=session.title, interaction=field)


def _interactive_on() -> bool:
    """INTERACTIVE_FLOW (the rounds) or CASE_FIRST_SINGLE_SHOT (v60k: one parere): a narrative case goes to
    interactive_flow."""
    from ..rag import interactive_flow
    return interactive_flow.turns_on()


# --- v61: the intake (src/rag/intake.py) -- what the request wants, read once, before the route decision ---------------

def _expects_upload(request: "ChatRequest", current_user: Optional[dict]) -> bool:
    """The request carries a document (its id or ids, a file named or pointed at): the intake waits for the file's text,
    read where the document branch finds the file."""
    return bool(current_user and (request.document_id or request.document_ids or _refers_to_upload(request.message)))


def _is_deepdive(message: str) -> bool:
    low = (message or "").strip().lower()
    return low.startswith("deepdive:") or low.startswith("approfondisci:")


async def _request_intake(box: dict, message: str, session, upload: str = "", refers: bool = False,
                          upload_role: str = "") -> dict:
    """The request's intake (intake.request_intake: the rules, then one model call for the fields they leave empty; it
    logs [VERBOSE:intake]), once per request: the first call reads it, box keeps it, a later call returns it. v73: the
    sims call the same function with the same inputs (interactive_flow.request_case_first)."""
    if "intake" in box:
        return box["intake"]
    from ..rag import intake
    settled = box.get("settled")    # 79.19.40.49 (part 2): the reply to the confirmation question -- a first turn
    history = [] if settled else [{"role": m.role, "content": m.content}
                                  for m in (getattr(session, "messages", None) or [])]
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, partial(intake.request_intake, message, upload, history,
                                                      refers_to_upload=refers, upload_role=upload_role or "",
                                                      **({"settled": settled} if settled else {})))
    result = _confirm_once(result, session)
    box["intake"], box["upload"] = result, upload or ""
    return result


def _upload_text(doc, extract) -> str:
    """The text of the request's document, for the intake ("" when the file is missing or unreadable)."""
    import os as _os
    try:
        return (extract(doc.storage_path) or "") if _os.path.exists(doc.storage_path) else ""
    except Exception as exc:
        logger.warning("chat: the intake could not read %s: %s", doc.storage_path, exc)
        return ""


def _out_of_scope_reply(session, session_id: str, message: str, intake_result: dict) -> "ChatResponse":
    """v61: the copy for a request no route answers -- case law (ricerca_giurisprudenza), a tax or an insolvency matter
    (out of the corpus)."""
    from ..rag import intake
    from ..rag import interaction_copy as C
    if intake_result.get("deliverable") == "ricerca_giurisprudenza":
        answer = C.CASE_LAW_OUT_OF_SCOPE
    else:
        rito = intake_result.get("rito") or ""
        answer = C.OUT_OF_CORPUS_MATTER.format(materia=C.OUT_OF_CORPUS_MATTERS.get(rito, rito))
    session.add_message("user", message, metadata={"intake": intake.log_view(intake_result)})
    if len(session.messages) == 1:
        session.title = _generate_session_title(message)
    session.add_message("assistant", answer, metadata={"type": "out_of_scope"})
    chatbot._save_sessions()
    return ChatResponse(session_id=session_id, answer=answer, original_query=message, resolved_query=message,
                        session_language=session.session_language, status_messages=["out_of_scope"],
                        title=session.title)


async def _interactive_start(session, session_id: str, message: str, lang: str, case: Optional[str] = None,
                             user_meta: Optional[dict] = None, intake: Optional[dict] = None) -> Optional["ChatResponse"]:
    """INTERACTIVE_FLOW: round 1 of a narrative case, or None on any failure (logged; the single-shot path then).
    case: an upload's text -- the case, the message its request (the angle); default the message is the case. v60k
    (CASE_FIRST_SINGLE_SHOT): the complete parere instead (interactive_flow.single_shot), round 1 run inside it. v61:
    the request's intake goes into the case's state (state["intake"]) and onto the user's message."""
    from ..rag import interactive_flow
    from ..rag import intake as intake_mod
    if intake is not None:
        user_meta = {**(user_meta or {}), "intake": intake_mod.log_view(intake)}
    source = "upload+message" if case is not None else "message"
    text, request = interactive_flow.entry_args(message, case)        # v73: the sims' own (request_case_first)
    vlog("interactive", {"round": "single_shot" if interactive_flow.single_shot_enabled() else 1,
                         "session_id": session_id, "case_source": source,
                         "case_chars": len(text or "") + (len(message or "") if case is not None else 0),
                         "message_length": len(message or "")})
    if interactive_flow.single_shot_enabled() or interactive_flow.request_form({"intake": intake or {}}) \
            == interactive_flow.FORM_ISTITUTI:          # 79.19.40.37: the institutes form is one answer, no rounds
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None, partial(interactive_flow.single_shot, text, lang, request, intake=intake))
        except Exception as exc:
            logger.error("chat: single-shot case-first failed, the single-shot pipeline answers: %s", exc, exc_info=True)
            return None
        return _interactive_reply(session, session_id, message, result, "single_shot", user_meta, case)
    try:
        loop = asyncio.get_event_loop()
        reply, field, state = await loop.run_in_executor(
            None, partial(interactive_flow.start, text, lang, request, intake=intake))
    except Exception as exc:
        logger.error("chat: interactive round 1 failed, the single-shot pipeline answers: %s", exc, exc_info=True)
        return None
    return _interactive_reply(session, session_id, message,
                              {"answer": reply, "interaction": field, "state": state, "kind": "round1"}, "round1",
                              user_meta)


async def _interactive_upload_case(session, session_id: str, message: str, lang: str, doc, upload: str,
                                   intake: Optional[dict] = None) -> Optional["ChatResponse"]:
    """INTERACTIVE_FLOW, the document branch: round 1 (or the single shot) on the upload's text + the message -- the file
    the case, the message the angle. v61: the intake decided it is a case whose case is the upload (intake case_in;
    before, the branch's own classifier, the narrative check or the legal intent did). None: the file has no text, or
    round 1 failed -- the document branch goes on."""
    if not (upload or "").strip():
        return None
    vlog("interactive_upload_check", {"session_id": session_id, "case": "intake",
                                      "case_chars": len(upload) + len(message or "")})
    return await _interactive_start(session, session_id, message, lang, case=upload, intake=intake, user_meta={
        "document_id": str(doc.id), "document_name": doc.original_filename, "document_role": doc.document_role})


# --- 79.19.40.37 (REQUEST_TYPES): an act asked on a case or a document (route «act_case»), steps 3 and 4 ------------

_ACT_FAILED = "Si è verificato un errore nella redazione dell'atto. Riprova."     # 79.19.40.37: «bozza»


def _session_keys_kept() -> bool:
    """79.19.40.73 (E, SESSION_METADATA_KEPT): the reply's interaction field kept in its message's metadata."""
    from ..rag import feature_flags
    from ..rag.interactive_flow import SESSION_METADATA_FLAG
    return feature_flags.enabled(SESSION_METADATA_FLAG, False)


def _session_gone_reply(session_id: str, message: str, uid, tid, db,
                        choice: Optional[dict] = None) -> Optional["ChatResponse"]:
    """79.19.40.74 (6, SESSION_RESUME): a reply to a conversation the server no longer holds -- read back from the stored
    copy when it can be (chatbot.session); else, never a 404, a new conversation answering SESSION_GONE_TEXT (or
    SESSION_EXPIRED_TEXT past its TTL). None when the conversation is there (or the switch is off)."""
    from ..rag import feature_flags
    from ..rag.interactive_flow import SESSION_EXPIRED_TEXT, SESSION_GONE_TEXT, SESSION_RESUME_FLAG
    if not session_id or not feature_flags.enabled(SESSION_RESUME_FLAG, False):
        return None
    try:
        if chatbot.get_session(session_id, user_id=uid, db=db) is not None:
            return None
        text, why = SESSION_GONE_TEXT, "not_found"
    except SessionExpiredError:
        text, why = SESSION_EXPIRED_TEXT, "expired"
    fresh = chatbot.create_session(user_id=uid, tenant_id=tid)
    fresh.add_message("user", message)
    fresh.add_message("assistant", text)
    vlog("session_gone", {"session_id": session_id, "why": why, "new_session_id": fresh.session_id})
    from ..rag import line_options      # 79.19.40.76 (LINE_OPTIONS): a card's reply -- the restart offered (no message
    field = line_options.gone_field("") if choice and line_options.enabled() else None   # kept: the client's own)
    return ChatResponse(session_id=fresh.session_id, answer=text, original_query=message, resolved_query=message,
                        session_language=fresh.session_language, status_messages=["session_gone"],
                        **({"interaction": field} if field else {}))


def _act_pending(session) -> Optional[dict]:
    """The act's variants question still open: the last assistant message's «act_pending» (the brief, the premise, the
    choice, the candidates, the grounds already written), with REQUEST_TYPES on; None otherwise."""
    from ..rag import request_blueprint
    if session is None or not request_blueprint.enabled():
        return None
    last = next((m for m in reversed(session.messages or []) if m.role == "assistant"), None)
    pending = (last.metadata or {}).get("act_pending") if last is not None else None
    return pending if isinstance(pending, dict) and pending.get("brief") else None


def _act_generator(lang: str, cached: Optional[list], studio_name: str = ""):
    """generate(message, key) for act_drafting: today's generation (_run_generation_sync), given the brief."""
    def generate(message: str, key: str) -> dict:
        return _run_generation_sync(message, lang, key, cached, studio_name)
    return generate


def _act_record(session, session_id: str, message: str, answer: str, status: str, step: dict, prep: dict,
                uid: Optional[str], tid: Optional[str], user_meta: Optional[dict]) -> "ChatResponse":
    """The act's turn in the session and its reply: the docx saved when there is a draft and a user; a template's
    variants kept in the assistant message («act_pending»), listed in the answer's text and in generation_candidates."""
    draft = str(step.get("draft") or "")
    doc_id, doc_name = None, None
    if draft and uid and tid:
        doc_id, doc_name = _persist_generated_docx(_strip_markdown(draft), step.get("doc_type") or
                                                   str((prep.get("brief") or {}).get("atto") or "atto"), uid, tid,
                                                   case_details=step.get("case_details") or None)
    if draft and status == "act_mode" and doc_id:
        status = "generation_mode"      # the FE shows this answer's text with the file (no second request)
    session.add_message("user", message, metadata=user_meta or None)
    if len(session.messages) == 1:
        session.title = _generate_session_title(message)
    choice = prep.get("choice") or {}
    session.add_message("assistant", answer, metadata={
        "type": "act", "act_used": step.get("used") or "", "act_choice": {
            "source": choice.get("source"), "acts": [a.get("name") for a in choice.get("acts") or []]},
        **({"act_pending": step["pending"]} if step.get("pending") else
           {"act_pending": step["kept"]} if step.get("kept") else {}),     # 79.19.40.52 (part 1): the others kept
        **({"sources": step["sources"]} if step.get("sources") else {}),
        **({"generated_document_id": doc_id, "generated_document_name": doc_name} if doc_id else {})})
    session._dirty = True
    chatbot._save_sessions()
    return ChatResponse(session_id=session_id, answer=answer, original_query=message, resolved_query=message,
                        session_language=session.session_language, status_messages=[status], title=session.title,
                        draft=draft, generated_document_id=doc_id, generated_document_name=doc_name,
                        generation_candidates=list(step.get("candidates") or []))


async def _act_case(session, session_id: str, message: str, lang: str, intake: dict, case: Optional[str] = None,
                    uid: Optional[str] = None, tid: Optional[str] = None,
                    user_meta: Optional[dict] = None) -> Optional["ChatResponse"]:
    """Route «act_case»: the analysis as for an opinion (interactive_flow.single_shot, the «atto» form), the brief and
    the act chosen (act_drafting.prepared), then the act on a catalogue template or on the skeleton (on_template).
    79.19.40.41 (part 1): reached only with ACT_DRAFTING on (request_blueprint.applied routes «atto» with a case to the
    opinion when it is off); off here as well: None (the caller's own route).
    None on a failure (logged): the caller answers with _ACT_FAILED (the document branch first goes on with its
    own paths)."""
    from ..rag import act_drafting, interactive_flow
    from ..rag import intake as intake_mod
    user_meta = {**(user_meta or {}), "intake": intake_mod.log_view(intake)}
    text, req = interactive_flow.entry_args(message, case)
    if not act_drafting.drafting_on():
        return None
    vlog("act_case", {"session_id": session_id, "case_source": "upload+message" if case is not None else "message",
                      "case_chars": len(text or "")})
    loop = asyncio.get_event_loop()
    try:
        prep = await loop.run_in_executor(None, partial(interactive_flow.single_shot, text, lang, req, intake=intake))
    except Exception as exc:
        logger.error("chat: the act's analysis failed, today's generation route answers: %s", exc, exc_info=True)
        return None
    if not isinstance(prep, dict) or prep.get("kind") != "act":
        # the analysis stopped before its answer (a question, a refusal): its reply, as for an opinion
        return _interactive_reply(session, session_id, message, prep, "single_shot", user_meta, case)
    if prep.get("not_drafted"):         # 79.19.40.40 (part 3d): a defence with no ground of its own -- no act
        # 79.19.40.41 (part 2e): kept pending -- the next message is read as the defence line the user indicates
        return _act_record(session, session_id, message, prep["answer"], "act_not_drafted",
                           {"used": "", "pending": prep.get("pending")}, prep, uid, tid, user_meta)
    if prep.get("answer"):              # no act chosen: the premise, the candidates, the question
        # 79.19.40.39 (part 2c): the question kept with the answer -- the next reply is read first as its answer
        return _act_record(session, session_id, message, prep["answer"], "act_question",
                           {"used": "", "pending": act_drafting.pending_of(prep, act_drafting.STAGE_QUESTION)}, prep,
                           uid, tid, user_meta)
    try:
        step = await loop.run_in_executor(None, partial(
            act_drafting.on_template, prep, lambda q: classify_system_template(q, lang, top_k=5),
            _act_generator(lang, _get_cached_sections(session)), SYSTEM_TEMPLATES_BY_KEY))
    except Exception as exc:
        logger.error("chat: the act's drafting failed: %s", exc, exc_info=True)
        return None
    answer = act_drafting.compose(prep, step["body"], step["line"], step.get("head") or "")
    return _act_record(session, session_id, message, answer, "act_variants" if step.get("pending") else "act_mode",
                       step, prep, uid, tid, user_meta)


# --- 79.19.40.49 (part 2, REQUEST_CONFIRM): the reading not certain -- one question, its reply settles «asked» -----------

_CONFIRM_TURN: "contextvars.ContextVar[Optional[dict]]" = contextvars.ContextVar("request_confirm_turn", default=None)


def _confirm_asked(session) -> bool:
    """The confirmation question already asked in this session (an assistant message of type «request_confirm»)."""
    return any(m.role == "assistant" and (m.metadata or {}).get("type") == "request_confirm"
               for m in (getattr(session, "messages", None) or []))


def _confirm_once(result: dict, session) -> dict:
    """The intake's route to the question, unless the session was asked it already: then the recipe's own route
    («route_unconfirmed»), logged request_confirm_skipped."""
    from ..rag import request_blueprint
    if result.get("route") != request_blueprint.ROUTE_CONFIRM or not _confirm_asked(session):
        return result
    out = dict(result)
    out["route"] = out.get("route_unconfirmed")
    vlog("request_confirm_skipped", {"why": (out.get("confirm") or {}).get("why"), "reason": "already asked",
                                     "route": out["route"]})
    return out


def _confirm_pending(session) -> Optional[dict]:
    """The question still open: the last assistant message's «request_confirm» (the first message, its documents,
    why, the reading before)."""
    last = next((m for m in reversed(getattr(session, "messages", None) or []) if m.role == "assistant"), None)
    pending = (last.metadata or {}).get("request_confirm") if last is not None else None
    return pending if isinstance(pending, dict) and pending.get("message") else None


def _confirm_reply(session, session_id: str, message: str, intake: dict, request: "ChatRequest",
                   user_meta: Optional[dict] = None) -> "ChatResponse":
    """The question (request_blueprint.CONFIRM_QUESTION) as the answer's text and as the interactive card's one
    question («interaction»: kind «scelta», its choices and free text); nothing else runs. The first message and its
    documents are kept with the assistant message, for the reply's turn (_confirm_settled)."""
    from ..rag import intake as intake_mod, request_blueprint
    conf = dict(intake.get("confirm") or {})
    why = list(conf.get("why") or [])
    act = str((conf.get("act") or {}).get("name") or "")
    vlog(request_blueprint.CONFIRM_ASKED_EVENT, {"why": why, "asked_before": conf.get("asked"),
                                                 "also": list(conf.get("also") or []), "act": act or None,
                                                 "route_unconfirmed": intake.get("route_unconfirmed")})
    answer = request_blueprint.CONFIRM_QUESTION
    session.add_message("user", message, metadata={"intake": intake_mod.log_view(intake), **(user_meta or {})})
    if len(session.messages) == 1:
        session.title = _generate_session_title(message)
    session.add_message("assistant", answer, metadata={"type": "request_confirm", "request_confirm": {
        "message": message, "document_id": request.document_id, "document_ids": list(request.document_ids or []),
        "why": why, "asked_before": conf.get("asked"), "act": act}})
    session._dirty = True
    chatbot._save_sessions()
    return ChatResponse(session_id=session_id, answer=answer, original_query=message, resolved_query=message,
                        session_language=session.session_language, status_messages=["request_confirm"],
                        title=session.title, interaction=request_blueprint.confirm_card(why))


def _confirm_settled(session, request: "ChatRequest", box: dict) -> "ChatRequest":
    """The reply to an open question, read only as its answer (request_blueprint.confirm_answer): box «settled» (the
    intake's «asked» and act), logged request_confirm; the request goes on as the first turn it was -- the first message
    and its documents. The request unchanged when no question is open."""
    from ..rag import request_blueprint
    pending = _confirm_pending(session) if session is not None else None
    if not pending:
        return request
    reply = request.message
    settled = request_blueprint.confirm_answer(reply)
    vlog(request_blueprint.CONFIRM_EVENT, {
        "why": list(pending.get("why") or []), "asked_before": pending.get("asked_before"),
        "asked_after": settled["asked"], "act": settled["act"].get("name") or None, "reply_chars": len(reply or ""),
        **({} if settled["settled"] else {"unsettled": request_blueprint.CONFIRM_UNSETTLED})})
    box["settled"] = settled
    _CONFIRM_TURN.set({"session": session, "message": pending["message"], "reply": reply})
    return request.model_copy(update={"message": pending["message"],
                                      "document_id": request.document_id or pending.get("document_id"),
                                      "document_ids": request.document_ids or pending.get("document_ids") or None})


def _confirm_turn_restored() -> None:
    """After the reply's turn: the user message it added (the first message again) holds the reply's own text, so the
    conversation reads question, reply, answer."""
    turn = _CONFIRM_TURN.get()
    if not turn:
        return
    _CONFIRM_TURN.set(None)
    session = turn["session"]
    msgs = list(getattr(session, "messages", None) or [])
    at = max((i for i, m in enumerate(msgs) if m.role == "assistant"
              and (m.metadata or {}).get("type") == "request_confirm"), default=-1)
    for m in msgs[at + 1:]:
        if m.role == "user" and m.content == turn["message"]:
            m.content = turn["reply"]
            m.metadata = {**(m.metadata or {}), "request_confirm_reply": True}
            session._dirty = True
            chatbot._save_sessions()
            return


def _ask_case_reply(session, session_id: str, message: str, intake: dict) -> "ChatResponse":
    """79.19.40.39 (part 2c, REQUEST_TYPES): a parere asked with no case and no pending question -- no opinion; one
    line asking for what is needed (request_blueprint.ASK_CASE)."""
    from ..rag import intake as intake_mod, request_blueprint
    answer = request_blueprint.ASK_CASE
    vlog("ask_case", {"session_id": session_id, "message_length": len(message or "")})
    session.add_message("user", message, metadata={"intake": intake_mod.log_view(intake)})
    if len(session.messages) == 1:
        session.title = _generate_session_title(message)
    session.add_message("assistant", answer, metadata={"type": "ask_case"})
    session._dirty = True
    chatbot._save_sessions()
    return ChatResponse(session_id=session_id, answer=answer, original_query=message, resolved_query=message,
                        session_language=session.session_language, status_messages=["ask_case"],
                        title=session.title)


async def _act_variant_turn(session, session_id: str, message: str, uid: Optional[str],
                            tid: Optional[str]) -> Optional["ChatResponse"]:
    """4.3: the answer to the act's variants question -- the template picked by its number or name, generated from the
    brief kept with the conversation; no analysis again. None: no question open, or the message picks none.
    79.19.40.39 (part 2c): a reply to a pending question is read first as its answer -- the variants' number or name,
    the act's name or number for the open act question, «sì» or an act's name for an opinion's offer
    (act_drafting.answered); naming none, it is a new request only when it brings its own case
    (request_blueprint._narrates), else the question is asked again (the offer: the reply goes on as any message).
    79.19.40.52 (part 1, ACT_PICK_TEMPLATE): after an act drafted on the best template, the others kept
    (STAGE_ALTERNATIVES) -- a message naming one drafts it from the kept brief; naming none, it goes on as any message."""
    from ..rag import act_drafting, request_blueprint
    pending = _act_pending(session)
    if not pending:
        return None
    stage = str(pending.get("stage") or act_drafting.STAGE_VARIANTS)
    lang = session.session_language
    loop = asyncio.get_event_loop()
    if stage == act_drafting.STAGE_DEFENCE:
        # 79.19.40.41 (part 2e): the reply after act_not_drafted is the defence line; the act is drafted on it from the
        # same brief. A reply that indicates none is asked once more; then (or a case of its own) a new request.
        line = act_drafting.defence_answer(pending, message)
        if line is None:
            if pending.get("reasked") or request_blueprint._narrates(message):
                return None
            vlog("act_pending_reask", {"session_id": session_id, "stage": stage})
            return _act_record(session, session_id, message, act_drafting.reask(pending), "act_not_drafted",
                               {"used": "", "pending": {**pending, "reasked": True}},
                               {"choice": pending.get("choice") or {}}, uid, tid, None)
        prep = act_drafting.from_defence(pending, line)
        if prep.get("answer"):          # no act in the choice: the act question, kept pending
            return _act_record(session, session_id, message, prep["answer"], "act_question",
                               {"used": "", "pending": act_drafting.pending_of(prep, act_drafting.STAGE_QUESTION)},
                               prep, uid, tid, None)
        try:
            step = await loop.run_in_executor(None, partial(
                act_drafting.on_template, prep, lambda q: classify_system_template(q, lang, top_k=5),
                _act_generator(lang, _get_cached_sections(session)), SYSTEM_TEMPLATES_BY_KEY))
        except Exception as exc:
            logger.error("chat: the act on the user's defence line failed: %s", exc, exc_info=True)
            return None
        answer = act_drafting.compose(prep, step["body"], step["line"], step.get("head") or "")
        return _act_record(session, session_id, message, answer, "act_variants" if step.get("pending") else
                           "act_mode", step, prep, uid, tid, None)
    if stage not in (act_drafting.STAGE_VARIANTS, act_drafting.STAGE_ALTERNATIVES):
        act = act_drafting.answered(pending, message)
        if act is None:
            if stage == act_drafting.STAGE_OFFER or pending.get("reasked") or request_blueprint._narrates(message):
                return None         # the offer, a question already asked twice, or a case of its own: a new request
            vlog("act_pending_reask", {"session_id": session_id, "stage": stage})
            return _act_record(session, session_id, message, act_drafting.reask(pending), "act_question",
                               {"used": "", "pending": {**pending, "reasked": True}},
                               {"choice": pending.get("choice") or {}}, uid, tid, None)
        prep = act_drafting.from_answer(pending, act)
        try:
            step = await loop.run_in_executor(None, partial(
                act_drafting.on_template, prep, lambda q: classify_system_template(q, lang, top_k=5),
                _act_generator(lang, _get_cached_sections(session)), SYSTEM_TEMPLATES_BY_KEY))
        except Exception as exc:
            logger.error("chat: the act from the pending question failed: %s", exc, exc_info=True)
            return None
        answer = act_drafting.compose(prep, step["body"], step["line"], step.get("head") or "")
        return _act_record(session, session_id, message, answer, "act_variants" if step.get("pending") else
                           "act_mode", step, prep, uid, tid, None)
    pick = act_drafting.picked(pending, message)
    if pick is None:
        if stage == act_drafting.STAGE_ALTERNATIVES:    # 79.19.40.52 (part 1): the act is drafted -- no question open
            return None
        if pending.get("reasked") or request_blueprint._narrates(message):
            return None
        vlog("act_pending_reask", {"session_id": session_id, "stage": stage})
        return _act_record(session, session_id, message, act_drafting.reask(pending), "act_variants",
                           {"used": "", "pending": {**pending, "reasked": True},
                            "candidates": pending.get("candidates") or []},
                           {"choice": pending.get("choice") or {}}, uid, tid, None)
    try:
        step = await loop.run_in_executor(None, partial(
            act_drafting.from_pending, pending, pick["key"], _act_generator(lang, _get_cached_sections(session)),
            SYSTEM_TEMPLATES_BY_KEY))
    except Exception as exc:
        logger.error("chat: the act's variant failed: %s", exc, exc_info=True)
        return None
    prep = {"choice": pending.get("choice") or {}, "premise": pending.get("premise") or "",
            "brief": pending["brief"]}
    answer = act_drafting.compose(prep, step["body"], step["line"], step.get("head") or "")
    return _act_record(session, session_id, message, answer, "act_mode", step, prep, uid, tid, None)


# INTERACTIVE_FLOW: the document asked for after a topic answer ("genera il documento", "bozza") -- a short message
_INTERACTIVE_DOCUMENT_RE = re.compile(
    r"\b(?:genera\w*|crea\w*|prepar\w*|redig\w*|scriv\w*|produc\w*|esporta\w*|scarica\w*|fammi|vorrei|voglio|dammi)\b"
    r"[^.?!]{0,40}?\b(?:documento|bozza|docx|file word|word)\b"
    r"|^\W*(?:(?:la|il|una|un)\s+)?(?:bozza|documento)\W*$",
    re.IGNORECASE)
_INTERACTIVE_ANSWER_KINDS = ("answer", "deepen", "regenerate", "followup")     # 79.19.40: a follow-up turn's


def _asks_interactive_document(message: str) -> bool:
    from ..rag import interactive_flow
    return len(message or "") < interactive_flow.NEW_CASE_CHARS and bool(_INTERACTIVE_DOCUMENT_RE.search(message or ""))


def _interactive_document(session, session_id: str, message: str, uid: Optional[str],
                          tid: Optional[str], force: bool = False, record_user: bool = True) -> Optional["ChatResponse"]:
    """INTERACTIVE_FLOW: the document of the session's last topic answer (its text as the draft, a DOCX when the user
    is known), when the interaction is answered and the message asks for the document; None otherwise (no answer
    yet, another message: the paths below). Never a fresh single-shot draft."""
    from ..rag import interactive_flow
    state = interactive_flow.active(session.anchors) if session is not None else None
    if not state or state.get("state") != interactive_flow.ANSWERED or not (force or _asks_interactive_document(message)):
        return None
    last = next((m for m in reversed(session.messages) if m.role == "assistant"
                 and (m.metadata or {}).get("type") == "interactive"
                 and (m.metadata or {}).get("kind") in _INTERACTIVE_ANSWER_KINDS), None)
    if last is None:
        return None
    from .. import version
    draft = version.strip_footer(last.content)          # v77: the footer stays in the chat, not in the document
    citations = (last.metadata or {}).get("citations") or []
    doc_id, doc_name = (_persist_generated_docx(draft=draft, doc_type="defensive_parere", user_id=uid, tenant_id=tid)
                        if uid and tid else (None, None))
    vlog("interactive", {"round": "document", "session_id": session_id, "docx": bool(doc_id),
                         "answer_chars": len(draft or "")})
    answer = "⚖️ **BOZZA DOCUMENTO** *(richiede revisione da parte dell'avvocato)*\n\n" + draft
    if record_user:
        session.add_message("user", message, metadata={"type": "interactive"})
    session.add_message("assistant", answer, metadata={
        "type": "interactive", "kind": "document",
        **({"citations": citations} if citations else {}),
        **({"generated_document_id": doc_id, "generated_document_name": doc_name} if doc_id else {})})
    session._dirty = True
    chatbot._save_sessions()
    return ChatResponse(
        session_id=session_id, answer=answer, citations=citations, original_query=message, resolved_query=message,
        session_language=session.session_language, status_messages=["interactive_document"], title=session.title,
        generated_document_id=doc_id, generated_document_name=doc_name)


def _classify_legal_intent(message: str, session_lang: str) -> str:
    """
    Classification of a message with NO document attached, deciding
    whether the user wants:
      - 'defensive_draft' → a legal/defensive strategy analysis built from the
        facts described in the message itself, no uploaded document needed
      - 'generate'        → a new legal document drafted from scratch
      - 'rag'             → a question, or anything else

    Round 10 (19 Oct): a deterministic fast path now runs first
    (_NARRATIVE_DEFENCE_RE, shared with src/rag/calculation.py's own guard)
    for exam/defence phrasing ("il candidato", "assuma le vesti del
    difensore", "rediga parere", "linea difensiva", "strategia", "assuma la
    difesa"). Two held-out cases showed why a pure LLM call isn't enough on
    its own: the call truncates the message to 600 characters before
    asking (below), and a long fact pattern's actual ask ("il candidato...
    rediga parere") routinely sits past that cutoff, so the LLM only ever
    saw the facts and defaulted to 'rag' -- which then either fell through
    to plain RAG, or (worse) reached the calculation gate, where a
    narrated dispute's own euro amounts and deadlines could strong-match an
    unrelated calculator. The fast path runs on the full message and, when
    it matches, is trusted outright: these phrasings are unambiguous enough
    that asking the LLM at all would only add a chance to get it wrong.
    Still a single LLM call otherwise, same as before -- any failure (LLM
    error, unparseable reply) is caught here and defaults to 'rag', so
    callers never need to guard this call themselves.

    19 Oct, later: the shortcut uses calculation._DEFENCE_REQUEST_RE, a
    narrower list than the calculation gate's (bare "strategia" and "il
    candidato" sent "Qual è la strategia fiscale migliore…" to a defence
    draft), and the LLM now reads the start and the end of a long message
    (_classifier_view), where a fact pattern's actual ask sits.
    """
    from ..rag.calculation import _DEFENCE_REQUEST_RE

    if _DEFENCE_REQUEST_RE.search(message or ""):
        return "defensive_draft"
    system = (
        "Sei un classificatore di intenzioni per un assistente legale italiano. "
        "L'utente NON ha allegato nessun documento. Classifica il messaggio in UNA "
        "di queste categorie:\n\n"
        "- 'defensive_draft': l'utente descrive una situazione o controversia e "
        "chiede una strategia difensiva, un'analisi del caso, o una valutazione "
        "legale basata sui fatti che racconta (es. 'ho subito un incidente, cosa "
        "posso fare', 'il mio inquilino non paga, come mi difendo')\n"
        "- 'generate': l'utente vuole creare un documento legale da zero "
        "(contratto, memoria, atto, ricorso, istanza, nomina, ecc.) senza "
        "chiedere un'analisi del caso\n"
        "- 'rag': domanda generica su temi legali, spiegazione, o qualsiasi "
        "altro caso\n\n"
        "In caso di dubbio usa 'rag'.\n"
        "Rispondi SOLO con una parola: defensive_draft, generate, o rag."
    )
    try:
        result = _call_chat(
            [SystemMessage(content=system), HumanMessage(content=_classifier_view(message))],
            max_tokens=5,
        ).strip().lower()
        if result in ("defensive_draft", "generate", "rag"):
            return result
    except Exception:
        pass
    return "rag"


# --- Keep-alive for long answers (23 Oct 2026) -----------------------------------------------
# Production reaches this API through a Vercel rewrite, which cancels a request when the server
# has sent nothing for 120 seconds (Vercel's fixed CDN origin timeout, the same on every plan).
# A strategy takes about 125-145 s and only then replies: the PM's question of 23 Oct, 09:28,
# was answered on the server after 142 s while the page had already shown "Si è verificato un
# errore durante la richiesta". With CHAT_KEEPALIVE_ENABLED, a reply not ready after
# _KEEPALIVE_GRACE_SECONDS is streamed: a space at once and every _KEEPALIVE_INTERVAL_SECONDS,
# then the usual JSON (JSON allows leading whitespace, so the page parses it unchanged). Quick
# replies and early errors (login, access, a missing session) keep their normal status codes;
# once streaming, the status is already 200, so a late failure becomes a normal reply carrying
# the usual error text -- as the pipelines' own errors already do.
_KEEPALIVE_FLAG = "CHAT_KEEPALIVE_ENABLED"
_KEEPALIVE_GRACE_SECONDS = 10.0
_KEEPALIVE_INTERVAL_SECONDS = 20.0
_LATE_ERROR_ANSWER = ("Si è verificato un errore durante l'elaborazione della domanda. "
                      "Riprova tra qualche istante.")


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, current_user: Optional[dict] = Depends(get_current_user),
               db: Session = Depends(get_db)):
    """Send a message and get a response (_chat_impl), kept alive past Vercel's 120 s when
    CHAT_KEEPALIVE_ENABLED (see above)."""
    if not feature_flags.enabled(_KEEPALIVE_FLAG):
        return await _chat_impl(request, current_user, db)
    from ..db.base import SessionLocal

    # Its own session: the injected one is closed when this function returns, which for a
    # streamed reply is long before the answer is ready.
    own_db = SessionLocal()
    task = asyncio.ensure_future(_chat_impl(request, current_user, own_db))
    task.add_done_callback(lambda _done: own_db.close())
    done, _ = await asyncio.wait({task}, timeout=_KEEPALIVE_GRACE_SECONDS)
    if done:
        return task.result()
    return StreamingResponse(_keepalive_body(task, request), media_type="application/json")


async def _keepalive_body(task: "asyncio.Future", request: ChatRequest):
    """A space now and every _KEEPALIVE_INTERVAL_SECONDS while the answer is prepared, then
    the reply's JSON -- or, if it failed after the reply had started, a normal reply carrying
    the usual error text."""
    yield b" "
    while not task.done():
        await asyncio.wait({task}, timeout=_KEEPALIVE_INTERVAL_SECONDS)
        if not task.done():
            yield b" "
    try:
        result = task.result()
        payload = jsonable_encoder(result if isinstance(result, ChatResponse) else ChatResponse.model_validate(result))
    except Exception as exc:
        logger.error("chat (kept alive): failed after the reply had started: %s", exc,
                     exc_info=not isinstance(exc, HTTPException))
        payload = jsonable_encoder(ChatResponse(session_id=request.session_id or "", answer=_LATE_ERROR_ANSWER,
                                                original_query=request.message, resolved_query=request.message))
    yield json.dumps(payload, ensure_ascii=False).encode("utf-8")


async def _chat_impl(request: ChatRequest, current_user: Optional[dict], db: Session) -> ChatResponse:
    """v79.19.18: the answer (_chat_answer), then its summary line -- one per answer, prefixed [sid=<session>]
    (answer_log.log_summary: a case-first answer's from its state, the others' fields «-»). Logging only."""
    response = None
    try:
        response = await _chat_answer(request, current_user, db)
    finally:                    # v79.19.22: the progress' «done», on every way out (logging and display only)
        _confirm_turn_restored()        # 79.19.40.49 (part 2): the reply's own text in its turn
        progress.finish(getattr(response, "session_id", None) or answer_log.SID.get() or request.session_id)
    try:
        answer_log.log_summary(getattr(response, "session_id", None) or request.session_id, request.message)
    except Exception:           # noqa: BLE001 -- a log line never fails an answer
        logger.debug("chat: the answer's summary line not logged", exc_info=True)
    return response


async def _chat_answer(request: ChatRequest, current_user: Optional[dict], db: Session) -> ChatResponse:
    """Send a message and get a response.

    If session_id is provided, continues the conversation.
    If omitted, a new session is created automatically.
    If the message is a generation request, redirects to the opposition act generation flow.
    """
    if current_user:
        enforce_tenant_product_access(db, uuid.UUID(str(current_user["tenant_id"])))

    session_id = request.session_id
    _uid = current_user["sub"] if current_user else None
    _tid = current_user.get("tenant_id") if current_user else None
    if not session_id:
        session = chatbot.create_session(user_id=_uid, tenant_id=_tid)
        session_id = session.session_id
    else:                               # 79.19.40.74 (6, SESSION_RESUME): never a 404 for a conversation gone
        _gone = _session_gone_reply(session_id, request.message, _uid, _tid, db, request.choice)
        if _gone is not None:
            return _gone
    answer_log.bind(session_id)         # v79.19.18: every log line of this answer prefixed [sid=<session>]
    from ..rag import channel_guard as _channel_guard, reading_store as _reading_store
    _reading_store.end(answer_log.clean_sid(session_id))     # 79.19.40.18: nothing left from the session's last request
    _channel_guard.taken(answer_log.clean_sid(session_id))
    progress.start(session_id, _uid)    # v79.19.22: the answer's progress, read by GET /api/chat/progress/{session_id}

    _req_start = time.time()
    vlog("request_start", {"session_id": session_id, "message_length": len(request.message)})
    from ..rag import run_record as _run_record     # 79.19.40.62 (RUN_RECORD): the switches read from here on
    if _run_record.enabled():
        _run_record.begin()

    from ..rag import intake as _intake_mod
    _intake_box: dict = {}          # v61: the request's intake, read once (_request_intake)
    _case_first_tried = False       # v61: the case-first flow already ran on this request (and failed)
    from ..rag.request_blueprint import ROUTE_ACT as _ROUTE_ACT, ROUTE_ASK as _ROUTE_ASK, \
        enabled as _request_types_on
    from ..rag.request_blueprint import ROUTE_CONFIRM as _ROUTE_CONFIRM, confirm_on as _confirm_on
    from ..rag.act_drafting import drafting_on as _act_drafting_on
    if _request_types_on() and _confirm_on():   # 79.19.40.49 (part 2): the reply to the question, read as its answer
        request = _confirm_settled(chatbot.get_session(session_id, user_id=_uid, db=db), request, _intake_box)
    if _request_types_on() and _act_drafting_on():     # 79.19.40.41 (part 1): only with ACT_DRAFTING on
        # 79.19.40.37 (4.3): the act's variants question answered -- generated from the kept brief, no analysis
        _act_reply = await _act_variant_turn(chatbot.get_session(session_id, user_id=_uid, db=db), session_id,
                                             request.message, _uid, _tid)
        if _act_reply is not None:
            return _act_reply
    # ── INTERACTIVE_FLOW: a reply within an open interactive case (a topic, an answer, "procedi") ──
    # Only a session holding a live interactive state; anything it does not hold falls through unchanged.
    # v60k: CASE_FIRST_SINGLE_SHOT too -- the case answered in one parere, its follow-ups updating it
    if _interactive_on():
        # the document asked for after a topic answer wraps that answer (never a fresh single-shot)
        _int_session = chatbot.get_session(session_id, user_id=_uid, db=db)
        _interactive = _interactive_document(_int_session, session_id, request.message, _uid, _tid)
        if _interactive is not None:
            return _interactive
        _interactive = await _interactive_follow_up(session_id, request.message, _uid, db, request.choice)
        if _interactive is not None:
            return _interactive
        # v61: the intake decides the route (src/rag/intake.py). A parere starts the case-first flow here, ahead of
        # every route below (journal 15:28:02: route='document' | intent='defensive_draft' ran the single-shot); a
        # request that carries a document waits for the file's text -- the document branch reads the intake there
        # (no file found: the intake on the message alone, after it).
        if _int_session is not None and not _asks_interactive_document(request.message) \
                and not _is_deepdive(request.message):
            if _expects_upload(request, current_user):
                vlog("interactive_deferred", {"session_id": session_id, "why": "the request carries a document"})
            else:
                _intake = await _request_intake(_intake_box, request.message, _int_session)
                if _intake["route"] == _ROUTE_CONFIRM:     # 79.19.40.49 (part 2): one question, nothing else
                    return _confirm_reply(_int_session, session_id, request.message, _intake, request)
                if _intake["route"] == _intake_mod.CASE_FIRST:
                    _case_first_tried = True
                    _interactive = await _interactive_start(_int_session, session_id, request.message,
                                                            _int_session.session_language, intake=_intake)
                    if _interactive is not None:
                        return _interactive
                elif _intake["route"] == _ROUTE_ASK:        # 79.19.40.39 (part 2c): no case, no opinion
                    return _ask_case_reply(_int_session, session_id, request.message, _intake)
                elif _intake["route"] == _ROUTE_ACT:        # 79.19.40.37 (REQUEST_TYPES): an act on the case
                    _case_first_tried = True
                    _act_reply = await _act_case(_int_session, session_id, request.message,
                                                 _int_session.session_language, _intake, uid=_uid, tid=_tid)
                    if _act_reply is not None:
                        return _act_reply

    # ── Deepdive: user clicked a deepdive link from a defensive draft ──────
    # Checked on the raw request.message, ahead of every other branch
    # (including the document-aware one below) and before any query
    # rewriting happens elsewhere in the pipeline — a deepdive request
    # doesn't need a document attached, just the prior draft in chat history.
    _msg_lower = request.message.strip().lower()
    if _msg_lower.startswith("deepdive:") or _msg_lower.startswith("approfondisci:"):
        _topic = request.message.split(":", 1)[1].strip().replace("-", " ")
        _session = chatbot.get_session(session_id, user_id=_uid, db=db)
        if _session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        _session_lang = _session.session_language

        from ..rag.defensive_generation import generate_deepdive_analysis

        _prior_for_deepdive = build_history_messages(_session)

        try:
            loop = asyncio.get_event_loop()
            _deepdive_answer = await loop.run_in_executor(
                None,
                partial(generate_deepdive_analysis, _topic, _prior_for_deepdive, _session_lang),
            )
        except Exception as _exc:
            logger.error("chat: deepdive analysis failed: %s", _exc, exc_info=True)
            _deepdive_answer = "Si è verificato un errore nell'approfondimento. Riprova."

        _session.add_message("user", request.message)
        if len(_session.messages) == 1:
            _session.title = _generate_session_title(request.message)
        _session.add_message("assistant", _deepdive_answer)

        # Honour the summarization contract — same as the normal flow
        _confirmation_q = _session._summarize_if_needed()
        if _confirmation_q:
            _session.add_message("assistant", _confirmation_q, metadata={
                "awaiting_summary_confirmation": True,
                "pending_summary": {
                    "text": _session._pending_summary,
                    "covers_turns": _session._pending_summary_covers,
                },
                "type": "summary_confirmation",
            })

        chatbot._save_sessions()
        return ChatResponse(
            session_id=session_id,
            answer=_deepdive_answer,
            citations=[],
            original_query=request.message,
            resolved_query=_topic,
            session_language=_session_lang,
            status_messages=["defensive_deepdive_mode"],
            awaiting_summary_confirmation=bool(_confirmation_q),
            title=_session.title,
        )

    # ── Document-aware branch ─────────────────────────────────────────────
    # Detects filename(s) in the message and routes to analyse, compare,
    # or generate — before the generation and RAG paths.
    if current_user:
        import os as _os
        from ..utils.document import extract_text_from_file as _extract
        from ..utils.document import document_char_limit as _doc_char_limit
        from ..db.base import get_db as _get_db

        _mentioned_names = _detect_document_intent(request.message)

        # ── Correction branch ─────────────────────────────────────────────
        # "correggi il nome", "cambia anche l'indirizzo" — the user is iterating
        # on a document we just generated. Fill from that generated file so the
        # earlier changes survive; re-filling the original template would discard
        # them. Must run before the anaphoric fallback below, which resolves
        # "questo documento" to the ORIGINAL upload, not the generated copy.
        # Falls through untouched when any gate fails.
        if not _mentioned_names and _is_correction_request(request.message):
            _corr_session = chatbot.get_session(session_id, user_id=_uid, db=db)
            _corr_prev_id, _corr_prev_name = _find_last_generated_doc(_corr_session)
            if _corr_prev_id and _uid and _tid:
                _corr_db_gen = _get_db()
                _corr_db = next(_corr_db_gen)
                try:
                    _corr_doc = get_user_document(
                        _corr_db, uuid.UUID(_corr_prev_id),
                        uuid.UUID(_uid), uuid.UUID(_tid),
                    )
                finally:
                    try:
                        _corr_db_gen.close()
                    except Exception:
                        pass

                if _corr_doc and _os.path.exists(_corr_doc.storage_path):
                    _corr_lang = _corr_session.session_language
                    _corr_carta = get_tenant_profile_full(_tid)
                    _corr_msgs = [
                        {"role": m.role, "content": m.content}
                        for m in _corr_session.messages
                    ]
                    _corr_failed = None
                    try:
                        # Generated documents are always DOCX — no PDF path here.
                        _corr_elements = _extract_docx_elements(_corr_doc.storage_path)
                        if not _corr_elements:
                            raise ValueError("Nessun elemento estratto dal documento generato.")
                        _corr_map = _fill_template_gaps(
                            _corr_elements, request.message, _corr_carta,
                            _corr_lang, _corr_msgs,
                            docx_path=_corr_doc.storage_path,
                            correction_mode=True,
                        )
                        logger.info(
                            "chat: correction fill src_doc=%s elements=%d changed=%d map=%r",
                            _corr_prev_id, len(_corr_elements), len(_corr_map),
                            {k: (v[:80] + "…" if len(v) > 80 else v)
                             for k, v in sorted(_corr_map.items())[:25]},
                        )
                        _corr_bytes = _apply_fill_to_docx(_corr_doc.storage_path, _corr_map)
                    except Exception as _corr_exc:
                        logger.error(
                            "chat: correction fill failed for doc %s: %s",
                            _corr_prev_id, _corr_exc, exc_info=True,
                        )
                        _corr_failed = (
                            "Si è verificato un errore durante la correzione del documento. "
                            "Riprova tra qualche istante."
                        )

                    if _corr_failed:
                        _corr_session.add_message("user", request.message)
                        _corr_session.add_message("assistant", _corr_failed)
                        chatbot._save_sessions()
                        return ChatResponse(
                            session_id=session_id,
                            answer=_corr_failed,
                            original_query=request.message,
                            resolved_query=request.message,
                            session_language=_corr_lang,
                            status_messages=["generation_mode"],
                            title=_corr_session.title,
                        )

                    _corr_outname = _next_version_filename(
                        _corr_prev_name or _corr_doc.original_filename
                    )
                    _corr_new_id, _corr_new_name = None, None
                    try:
                        from ..constants import PRIVATE_DOCS_BASE as _CORR_BASE
                        _corr_folder = _os.path.join(_CORR_BASE, _tid, _uid)
                        _os.makedirs(_corr_folder, exist_ok=True)
                        _corr_storage = _os.path.join(_corr_folder, f"{uuid.uuid4()}.docx")
                        with open(_corr_storage, "wb") as _cf:
                            _cf.write(_corr_bytes)
                        _corr_db_gen2 = _get_db()
                        _corr_db2 = next(_corr_db_gen2)
                        try:
                            _corr_rec = create_user_document(
                                _corr_db2,
                                user_id=uuid.UUID(_uid),
                                tenant_id=uuid.UUID(_tid),
                                original_filename=_corr_outname,
                                storage_path=_corr_storage,
                                file_size_bytes=len(_corr_bytes),
                                scope="personal",
                                document_role="generated",
                                expires_at=None,
                            )
                            _corr_new_id = str(_corr_rec.id)
                            _corr_new_name = _corr_outname
                        finally:
                            try:
                                _corr_db_gen2.close()
                            except Exception:
                                pass
                    except Exception as _corr_persist_exc:
                        logger.warning(
                            "chat: failed to persist corrected doc: %s", _corr_persist_exc
                        )

                    _corr_missing = _summarise_da_compilare(
                        _corr_map, _corr_elements, _corr_lang
                    )
                    _corr_answer = _build_generation_confirmation(
                        _corr_lang, _corr_missing or None,
                        getattr(_corr_map, "inferred", None) or None,
                    )
                    _corr_session.add_message("user", request.message)
                    if len(_corr_session.messages) == 1:
                        _corr_session.title = _generate_session_title(request.message)
                    _corr_session.add_message(
                        "assistant",
                        _corr_answer,
                        metadata=(
                            {
                                "generated_document_id": _corr_new_id,
                                "generated_document_name": _corr_new_name,
                            }
                            if _corr_new_id else {}
                        ),
                    )
                    chatbot._save_sessions()
                    return ChatResponse(
                        session_id=session_id,
                        answer=_corr_answer,
                        original_query=request.message,
                        resolved_query=request.message,
                        session_language=_corr_lang,
                        status_messages=["generation_mode"],
                        title=_corr_session.title,
                        generated_document_id=_corr_new_id,
                        generated_document_name=_corr_new_name,
                    )

        if not _mentioned_names and (
            _ANAPHORIC_DOC_RE.search(request.message)
            or _ANAPHORIC_CONTENT_RE.search(request.message)
            or _UPLOAD_REF_RE.search(request.message)
        ):
            _anaphoric_session = chatbot.get_session(session_id, user_id=_uid, db=db)
            if _anaphoric_session:
                for _prev_msg in reversed(_anaphoric_session.messages):
                    _doc_name = (_prev_msg.metadata or {}).get("document_name")
                    if _doc_name:
                        _mentioned_names = [_doc_name]
                        break

        # Fallback: if no filename detected but FE passed an explicit document_id,
        # treat it as a single-document analyse request
        if not _mentioned_names and request.document_id:
            _db_gen2 = _get_db()
            _db2 = next(_db_gen2)
            try:
                _explicit_doc = get_user_document(
                    _db2,
                    uuid.UUID(request.document_id),
                    uuid.UUID(_uid),
                    uuid.UUID(_tid),
                )
            finally:
                try:
                    _db_gen2.close()
                except Exception:
                    pass
            if _explicit_doc:
                _mentioned_names = [_explicit_doc.original_filename]

        # Explicit multi-doc list: look up each UUID directly and add filenames
        if request.document_ids:
            _db_gen_ids = _get_db()
            _db_ids = next(_db_gen_ids)
            try:
                for _did in request.document_ids:
                    try:
                        _edoc = get_user_document(
                            _db_ids,
                            uuid.UUID(_did),
                            uuid.UUID(_uid),
                            uuid.UUID(_tid),
                        )
                        if _edoc and _edoc.original_filename not in _mentioned_names:
                            _mentioned_names.append(_edoc.original_filename)
                    except (ValueError, Exception):
                        pass
            finally:
                try:
                    _db_gen_ids.close()
                except Exception:
                    pass

        if _mentioned_names:
            _db_gen = _get_db()
            _db = next(_db_gen)
            try:
                _matched_docs = []
                _not_found = []
                for _name in _mentioned_names:
                    _doc = find_user_document_by_name(
                        _db,
                        uuid.UUID(_uid),
                        uuid.UUID(_tid),
                        _name,
                    )
                    if _doc:
                        # Avoid duplicates if two filename mentions resolve to same doc
                        if not any(d.id == _doc.id for d in _matched_docs):
                            _matched_docs.append(_doc)
                    else:
                        _not_found.append(_name)
            finally:
                try:
                    _db_gen.close()
                except Exception:
                    pass

            # ── Expiry check ──────────────────────────────────────────────
            # If filename(s) were mentioned but no live doc found, check if
            # any of them exist but are expired — return a clear message
            # instead of falling through to RAG or document_id fallback.
            if not _matched_docs and _not_found:
                _db_exp_gen = _get_db()
                _db_exp = next(_db_exp_gen)
                _expired_msgs = []
                try:
                    for _exp_name in _not_found:
                        _exp_doc = find_expired_user_document_by_name(
                            _db_exp,
                            uuid.UUID(_uid),
                            uuid.UUID(_tid),
                            _exp_name,
                        )
                        if _exp_doc and _exp_doc.expires_at:
                            _exp_date = _exp_doc.expires_at.strftime("%d/%m/%Y")
                            _expired_msgs.append(
                                f"Il documento «{_exp_doc.original_filename}» "
                                f"è scaduto il {_exp_date}. "
                                f"Per continuare l'analisi è necessario caricarlo di nuovo."
                            )
                finally:
                    try:
                        _db_exp_gen.close()
                    except Exception:
                        pass

                if _expired_msgs:
                    _session = chatbot.get_session(session_id, user_id=_uid, db=db)
                    if _session is None:
                        raise HTTPException(status_code=404, detail="Session not found")
                    _exp_answer = "\n\n".join(_expired_msgs)
                    _session.add_message("user", request.message)
                    _session.add_message("assistant", _exp_answer)
                    return ChatResponse(
                        session_id=session_id,
                        answer=_exp_answer,
                        original_query=request.message,
                        resolved_query=request.message,
                        session_language=_session.session_language,
                        status_messages=["document_expired"],
                    )

            if _matched_docs:
                _session = chatbot.get_session(session_id, user_id=_uid, db=db)
                if _session is None:
                    raise HTTPException(status_code=404, detail="Session not found")
                _session_lang = _session.session_language
                _doc_settings = get_user_settings(_uid) if _uid else {"tone": 2, "standing": 2, "response_length": 2}

                _lang_note = {
                    "es": "Rispondi in spagnolo.",
                    "en": "Reply in English.",
                }.get(_session_lang, "Rispondi in italiano.")

                _MAX_CHARS_PER_DOC = 50_000  # full doc — windowing handles truncation
                # Record which documents this conversation uses, so "the files of
                # this case" becomes a query rather than a replay of the message
                # history. Runs before the comparison gate below, which narrows
                # _matched_docs to one — every attached document should be linked,
                # not just the one this particular question is about.
                # Best-effort: bookkeeping must never break the answer.
                if _uid and _tid:
                    try:
                        _link_gen = _get_db()
                        _link_db = next(_link_gen)
                        try:
                            _n_linked = link_documents_to_conversation(
                                _link_db,
                                uuid.UUID(session_id),
                                [d.id for d in _matched_docs],
                                uuid.UUID(_uid),
                                uuid.UUID(_tid),
                            )
                            if _n_linked:
                                logger.info(
                                    "chat: linked %d document(s) to conversation %s",
                                    _n_linked, session_id,
                                )
                        finally:
                            try:
                                _link_gen.close()
                            except Exception:
                                pass
                    except Exception as _link_exc:
                        logger.warning(
                            "chat: could not link documents to conversation: %s", _link_exc
                        )


                # The document the request is about: the one the user named, otherwise the newest upload.
                _typed_names = _detect_document_intent(request.message)
                _named_docs = [
                    d for d in _matched_docs
                    if any(t.lower() in d.original_filename.lower() for t in _typed_names)
                ]
                if len(_named_docs) == 1:
                    _primary_doc = _named_docs[0]           # user named one explicitly
                else:
                    _primary_doc = max(                     # otherwise the newest upload
                        _matched_docs,
                        key=lambda d: (d.uploaded_at is not None, d.uploaded_at or 0),
                    )
                # v61: the intake, with that document's text -- it decides what the branch does (below). The message
                # is about the file when it names or points at it, or the page sent the file as this message's own
                # (document_id: before, an analyse request by default)
                _upload = _upload_text(_primary_doc, _extract)
                _intake = await _request_intake(_intake_box, request.message, _session, _upload,
                                                refers=_refers_to_upload(request.message) or bool(request.document_id),
                                                upload_role=getattr(_primary_doc, "document_role", "") or "")
                if _intake["route"] == _ROUTE_CONFIRM:     # 79.19.40.49 (part 2): one question, nothing else
                    return _confirm_reply(_session, session_id, request.message, _intake, request, user_meta={
                        "document_id": str(_primary_doc.id), "document_name": _primary_doc.original_filename,
                        "document_role": _primary_doc.document_role})

                # Several attached documents only mean "compare them" when the user
                # asked to. The panel now sends every attached file on every message,
                # so without this a question about one document ("riassumi il
                # contratto") would be answered with a comparison of all of them.
                # Narrow to the best single candidate instead. v61: a comparison
                # only when the intake reads a review of the documents.
                if len(_matched_docs) >= 2 and not (_COMPARISON_VERB_RE.search(request.message)
                                                    and _intake["route"] == _intake_mod.DOCUMENT):
                    _chosen_doc = _primary_doc
                    logger.info(
                        "chat: %d documents attached, no comparison intent - using %r",
                        len(_matched_docs), _chosen_doc.original_filename,
                    )
                    _matched_docs = [_chosen_doc]

                # ── TWO OR MORE DOCS → comparison path ────────────────────
                if len(_matched_docs) >= 2:
                    _compare_citations: list = []
                    _doc_texts = []
                    _missing = []
                    for _doc in _matched_docs:
                        if not _os.path.exists(_doc.storage_path):
                            _missing.append(_doc.original_filename)
                            continue
                        try:
                            _text = _extract(_doc.storage_path)
                            if _text and _text.strip():
                                _doc_texts.append((_doc.original_filename, _text[:_MAX_CHARS_PER_DOC]))
                            else:
                                _missing.append(_doc.original_filename)
                        except Exception as _exc:
                            logger.warning(
                                "chat: failed to extract text from %s: %s",
                                _doc.storage_path, _exc,
                            )
                            _missing.append(_doc.original_filename)

                    if not _doc_texts:
                        answer = (
                            "Non riesco a estrarre il testo dai documenti indicati. "
                            "Prova a ricaricarli."
                        )
                    elif len(_doc_texts) == 1:
                        answer = (
                            f"Non riesco a trovare o leggere il documento "
                            f"'{_missing[0]}'. Puoi ricaricarlo?"
                        )
                    else:
                        # Sequential extraction: one LLM call per document to extract
                        # only the relevant section, then a final call to compare.
                        # This keeps every call within the 10k token context limit
                        # regardless of document size.
                        _CHUNK = 3_000  # chars per doc chunk (~750 tokens)

                        _WINDOW = 500

                        def _get_dynamic_windows(text: str, keywords: list) -> str:
                            """
                            Heading-aware extraction:
                            1. Split document into named article/section blocks
                            2. Return blocks whose heading or body contains a keyword
                            3. Fall back to keyword-window approach if no headings found
                            """
                            import re as _re

                            # Match article/section headings in Italian legal docs.
                            # Handles: ART. 6, Art. 6, ARTICOLO 6, 6., 6.1, SEZIONE 5
                            # with various dash types (-, –, —) and trailing text.
                            # Only match explicit ART./ARTICOLO headings — avoids
                            # false positives from postcodes, isolated numbers, etc.
                            _HEADING_RE = _re.compile(
                                r'ART(?:ICOLO)?\.?\s*\d+\w*'
                                r'(?:\s*[\-–—]\s*[A-ZÀÈÌÒÙ][^\n]{0,80})?'
                                r'(?:\s{2,}|\n)',
                                _re.IGNORECASE
                            )

                            _matches = list(_HEADING_RE.finditer(text))
                            _blocks = []
                            for i, m in enumerate(_matches):
                                h_start = m.start()
                                h_end = m.end()
                                b_end = _matches[i + 1].start() if i + 1 < len(_matches) else len(text)
                                heading = m.group().strip()
                                body = text[h_end:b_end].strip()
                                # Count keyword hits in this block
                                combined = (heading + " " + body).lower()
                                hits = sum(combined.count(kw.lower()) for kw in keywords)
                                _blocks.append((h_start, hits, heading, body))

                            # Stem Italian keywords to first 7 chars for fuzzy matching.
                            # Use 7 chars minimum to avoid false positives from short stems
                            # (e.g. 'manage' matching 'managed operations' in preambles).
                            # Only keep stems from keywords >= 7 chars long.
                            _GENERIC_STEMS = {
                                'manage', 'gestio', 'clause', 'claus', 'breach',
                                'penalt', 'paymen', 'remune',
                            }
                            _stems = list({
                                kw[:7].lower()
                                for kw in keywords
                                if len(kw) >= 7 and kw[:7].lower() not in _GENERIC_STEMS
                            })
                            # Always include these high-signal Italian legal stems
                            _stems += ['compenso', 'corrispo', 'pagamen', 'inadem',
                                       'risoluz', 'recesso', 'sanzion', 'penale']
                            _stems = list(set(_stems))

                            def _hits(text_lower: str) -> int:
                                return sum(text_lower.count(s) for s in _stems)

                            if _blocks:
                                _relevant = []
                                for pos, _, heading, body in _blocks:
                                    heading_lower = heading.lower()
                                    body_lower = body.lower()
                                    heading_hits = _hits(heading_lower)
                                    body_hits = _hits(body_lower)
                                    total = heading_hits + body_hits
                                    if total == 0:
                                        continue
                                    # Exclude blocks where keywords appear only incidentally:
                                    # heading has no keyword hit AND density is < 1 per 300 chars
                                    density = body_hits / max(len(body), 1) * 300
                                    if heading_hits == 0 and density < 1.0:
                                        continue
                                    _relevant.append((pos, total, f"{heading}\n{body[:800]}"))
                                if _relevant:
                                    # Sort by hit density (hits per char) not raw hits,
                                    # so long preamble blocks don't outrank short precise articles
                                    _relevant.sort(key=lambda x: (
                                        -(_hits(x[2].lower()) / max(len(x[2]), 1)),
                                        x[0]
                                    ))
                                    return "\n\n---\n\n".join(
                                        block for _, _, block in _relevant
                                    )[:4_000]

                            # Fallback: stem-based keyword-window search
                            _wins = []
                            _seen = []
                            _text_lower = text.lower()
                            for stem in _stems:
                                idx = 0
                                while True:
                                    idx = _text_lower.find(stem, idx)
                                    if idx == -1:
                                        break
                                    s = max(0, idx - 200)
                                    e = min(len(text), idx + _WINDOW)
                                    if not any(max(s, a) < min(e, b) for a, b in _seen):
                                        _wins.append((s, text[s:e].strip()))
                                        _seen.append((s, e))
                                    idx += len(stem)
                            _wins.sort(key=lambda x: x[0])
                            return "\n\n---\n\n".join(w for _, w in _wins)[:4_000]

                        try:
                            loop = asyncio.get_event_loop()

                            # ── Call 1: extract search terms from the user's question ──
                            # Tiny call — just needs 5-8 Italian legal keywords to search for.
                            _kw_system = (
                                "Sei un assistente legale italiano. "
                                "Data una domanda su documenti legali, restituisci "
                                "una lista di 6-10 parole chiave italiane (e inglesi se il "
                                "documento potrebbe essere in inglese) da cercare nei documenti "
                                "per trovare le clausole rilevanti. "
                                "Restituisci SOLO le parole chiave separate da virgola, "
                                "senza testo aggiuntivo. "
                                "Esempio: corrispettivo, pagamento, fattura, inadempimento, risoluzione"
                            )
                            _kw_human = f"Domanda: {request.message}"

                            _kw_raw = await loop.run_in_executor(
                                None,
                                partial(
                                    _call_chat,
                                    [
                                        SystemMessage(content=_kw_system),
                                        HumanMessage(content=_kw_human),
                                    ],
                                    80,
                                ),
                            )
                            _keywords = [
                                k.strip()
                                for k in _kw_raw.replace("\n", ",").split(",")
                                if k.strip() and len(k.strip()) > 2
                            ]
                            logger.warning(
                                "chat: multi-doc comparison keywords for question %r: %r",
                                request.message[:60], _keywords,
                            )

                            # ── RAG lookup: ground the comparison in the legal corpus ──
                            # Best-effort: a failure here must never block the comparison.
                            _compare_citations: list = []
                            try:
                                _compare_query = request.message
                                _all_doc_text = " ".join(t for _, t in _doc_texts)[:3000]
                                from ..rag.doc_lookup import _extract_article_references
                                _compare_refs = _extract_article_references(_all_doc_text)
                                if _compare_refs:
                                    _compare_query += " articoli " + ", ".join(r for r, _ in _compare_refs[:5])
                                _rag_compare = await loop.run_in_executor(None, partial(
                                    rag_run, _compare_query,
                                    session_language=_session_lang, skip_calculation=True
                                ))
                                _compare_citations = _extract_citations(_rag_compare.get("raw_result", []))
                            except Exception as _rag_compare_exc:
                                logger.warning(
                                    "chat: RAG lookup for document comparison failed: %s",
                                    _rag_compare_exc,
                                )

                            # ── Keyword search (no LLM) ───────────────────────────────
                            _doc_extracts = []
                            for fname, text in _doc_texts:
                                _windows = _get_dynamic_windows(text, _keywords)
                                if not _windows:
                                    # Fallback: first 2000 chars if no keyword hits
                                    _windows = text[:2_000]
                                _doc_extracts.append((fname, _windows))

                            # ── Call 2: comparison ────────────────────────────────────
                            # The model cannot reliably acknowledge verbatim context.
                            # Instead: present the extracted windows directly as the answer,
                            # then ask the model to write only a brief concluding comparison
                            # sentence — not to search or summarise the extracts.
                            _extract_block = "\n\n".join(
                                f"**{fname}**\n\n{extract}"
                                for fname, extract in _doc_extracts
                            )
                            _compare_system = (
                                legal_consultant_system_prefix(
                                    _session_lang,
                                    tone=_doc_settings["tone"],
                                    standing=_doc_settings["standing"],
                                ) + " "
                                "Ti vengono forniti due blocchi di testo già estratti da documenti "
                                "legali. Sintetizza "
                                "le principali differenze tra i due documenti relativamente alla "
                                "domanda dell'utente. "
                                "Non ripetere il contenuto degli estratti — solo le differenze chiave. "
                                + _lang_note
                                + "\n\n" + length_instruction(_doc_settings["response_length"])
                            )
                            if _compare_citations:
                                _citations_text = protected_sources.citation_lines(_compare_citations, 300)
                                _compare_system = protected_sources.with_rule(
                                    _compare_system + "\n\nNormativa di riferimento dal corpus legale:\n"
                                    + _citations_text
                                )
                            _compare_human = (
                                "\n\n".join(
                                    f"DOCUMENTO {i+1} — {fname}:\n{extract}"
                                    for i, (fname, extract) in enumerate(_doc_extracts)
                                )
                                + f"\n\nDomanda: {request.message}"
                            )

                            try:
                                _summary = await loop.run_in_executor(
                                    None,
                                    partial(
                                        _call_chat,
                                        [
                                            SystemMessage(content=_compare_system),
                                            HumanMessage(content=_compare_human),
                                        ],
                                        2500,
                                    ),
                                )
                            except Exception:
                                _summary = ""
                            if _summary and _compare_citations:
                                # PROTECTED_PARAPHRASE_ENABLED: no sentence copied from a protected source.
                                _summary, _ = await loop.run_in_executor(None, partial(
                                    protected_sources.enforce, _summary,
                                    texts=protected_sources.citation_texts(_compare_citations),
                                    stage="document_compare"))

                            # Chat answer: show only the summary — clause extraction stays server-side
                            _doc_names = " e ".join(f"«{f}»" for f, _ in _doc_extracts)
                            if _summary:
                                answer = _summary
                            else:
                                answer = (
                                    f"Ho analizzato i documenti {_doc_names} "
                                    "ma non è stato possibile generare una sintesi. "
                                    "Prova a riformulare la domanda."
                                )
                        except Exception as _exc:
                            _exc_str = str(_exc)
                            if "maximum context length" in _exc_str or "input_tokens" in _exc_str or "400" in _exc_str:
                                logger.warning("chat: multi-doc comparison context overflow: %s", _exc)
                                answer = (
                                    "I documenti selezionati sono troppo lunghi per essere confrontati insieme. "
                                    "Prova a fare domande più specifiche su singole clausole, "
                                    "oppure carica versioni più brevi dei documenti."
                                )
                            else:
                                logger.error(
                                    "chat: multi-doc comparison LLM call failed: %s",
                                    _exc, exc_info=True,
                                )
                                answer = (
                                    "Si è verificato un errore durante il confronto dei documenti. "
                                    "Riprova tra qualche istante."
                                )

                    _session.add_message("user", request.message, metadata={
                        "documents": [{"document_id": str(d.id), "document_name": d.original_filename} for d in _matched_docs],
                        "document_role": _matched_docs[0].document_role,
                    })
                    mark_document_session(_session)
                    if len(_session.messages) == 1:
                        _session.title = _generate_session_title(request.message)
                    _session.add_message(
                        "assistant", answer,
                        metadata={"citations": _compare_citations} if _compare_citations else {},
                    )
                    chatbot._save_sessions()
                    return ChatResponse(
                        session_id=session_id,
                        answer=answer,
                        original_query=request.message,
                        resolved_query=request.message,
                        session_language=_session_lang,
                        status_messages=["document_analyse_mode"],
                        title=_session.title,
                    )

                # ── ONE DOC → analyse or generate ─────────────────────────
                _matched_doc = _matched_docs[0]
                # v61: the intake decides (before: _classify_doc_intent, then the upload-case check)
                doc_intent = _intake_mod.doc_intent(_intake)
                if feature_flags.enabled("ROUTER_ENABLED"):     # tagged only: a document keeps its path
                    logger.info("chat: route=document intent=%s", doc_intent)
                    vlog("chat_route", {"route": "document", "intent": doc_intent})
                if _intake["route"] == _ROUTE_ACT and not _case_first_tried:     # 79.19.40.37: an act on the file
                    _case_first_tried = True
                    _act_reply = await _act_case(
                        _session, session_id, request.message, _session_lang, _intake,
                        case=_upload if _intake.get("case_in") == "upload" and (_upload or "").strip() else None,
                        uid=_uid, tid=_tid, user_meta={"document_id": str(_matched_doc.id),
                                                       "document_name": _matched_doc.original_filename,
                                                       "document_role": _matched_doc.document_role})
                    if _act_reply is not None:
                        return _act_reply
                if _interactive_on() and _intake["route"] == _intake_mod.CASE_FIRST:
                    _case_first_tried = True
                    if _intake.get("case_in") == "upload":
                        _interactive = await _interactive_upload_case(
                            _session, session_id, request.message, _session_lang, _matched_doc, _upload, _intake)
                    else:
                        _interactive = await _interactive_start(_session, session_id, request.message,
                                                                _session_lang, intake=_intake)
                    if _interactive is not None:
                        return _interactive

                if doc_intent == "generate":
                    # User wants to fill/duplicate their own uploaded document.
                    # Bypass the from-scratch template picker and generate directly.
                    if not _os.path.exists(_matched_doc.storage_path):
                        _fill_err = (
                            "Non riesco a trovare il file sul server. "
                            "Prova a caricarlo di nuovo."
                        )
                        _session.add_message("user", request.message, metadata={
                            "document_id": str(_matched_doc.id),
                            "document_name": _matched_doc.original_filename,
                            "document_role": _matched_doc.document_role,
                        })
                        mark_document_session(_session)
                        if len(_session.messages) == 1:
                            _session.title = _generate_session_title(request.message)
                        _session.add_message("assistant", _fill_err)
                        chatbot._save_sessions()
                        return ChatResponse(
                            session_id=session_id,
                            answer=_fill_err,
                            original_query=request.message,
                            resolved_query=request.message,
                            session_language=_session_lang,
                            status_messages=["generation_mode"],
                            title=_session.title,
                        )
                    _fill_ext = _os.path.splitext(_matched_doc.storage_path)[1].lower()
                    _fill_is_pdf = _fill_ext == ".pdf"
                    _fill_carta = get_tenant_profile_full(_tid) if _tid else None
                    _fill_session_msgs = [{"role": m.role, "content": m.content} for m in _session.messages]

                    # ── RAG lookup: ground the fill in the legal corpus ──────
                    # Best-effort: a failure here must never block generation.
                    loop = asyncio.get_event_loop()
                    _tmpl_citations: list = []
                    try:
                        _tmpl_rag = await loop.run_in_executor(None, partial(
                            rag_run, request.message,
                            session_language=_session_lang, skip_calculation=True
                        ))
                        _tmpl_citations = _extract_citations(_tmpl_rag.get("raw_result", []))
                    except Exception as _tmpl_rag_exc:
                        logger.warning(
                            "chat: RAG lookup for user-template fill failed: %s",
                            _tmpl_rag_exc,
                        )

                    try:
                        _fill_elements = (
                            _extract_pdf_elements(_matched_doc.storage_path) if _fill_is_pdf
                            else _extract_docx_elements(_matched_doc.storage_path)
                        )
                        if not _fill_elements:
                            raise ValueError("Nessun elemento estratto dal documento.")
                        _fill_map = _fill_template_gaps(
                            _fill_elements, request.message, _fill_carta,
                            _session_lang, _fill_session_msgs,
                            docx_path=None if _fill_is_pdf else _matched_doc.storage_path,
                            citations=_tmpl_citations,
                        )
                        if _fill_is_pdf:
                            _fill_bytes = _build_docx_from_pdf_elements(_fill_elements, _fill_map)
                        else:
                            _fill_bytes = _apply_fill_to_docx(_matched_doc.storage_path, _fill_map)
                    except Exception as _fill_exc:
                        logger.error("chat: user-template fill failed: %s", _fill_exc, exc_info=True)
                        _fill_err = (
                            "Si è verificato un errore durante la generazione del documento. "
                            "Riprova tra qualche istante."
                        )
                        _session.add_message("user", request.message, metadata={
                            "document_id": str(_matched_doc.id),
                            "document_name": _matched_doc.original_filename,
                            "document_role": _matched_doc.document_role,
                        })
                        mark_document_session(_session)
                        if len(_session.messages) == 1:
                            _session.title = _generate_session_title(request.message)
                        _session.add_message("assistant", _fill_err)
                        chatbot._save_sessions()
                        return ChatResponse(
                            session_id=session_id,
                            answer=_fill_err,
                            original_query=request.message,
                            resolved_query=request.message,
                            session_language=_session_lang,
                            status_messages=["generation_mode"],
                            title=_session.title,
                        )
                    # Persist the filled document as a new user_document record
                    _fill_base = _os.path.splitext(_matched_doc.original_filename)[0]
                    _fill_outname = f"{_fill_base}_compilato.docx"
                    _fill_doc_id, _fill_doc_name = None, None
                    if _uid and _tid:
                        try:
                            from ..constants import PRIVATE_DOCS_BASE as _FILL_BASE
                            _fill_folder = _os.path.join(_FILL_BASE, _tid, _uid)
                            _os.makedirs(_fill_folder, exist_ok=True)
                            _fill_storage = _os.path.join(_fill_folder, f"{uuid.uuid4()}.docx")
                            with open(_fill_storage, "wb") as _ff:
                                _ff.write(_fill_bytes)
                            _fill_db_gen = _get_db()
                            _fill_db = next(_fill_db_gen)
                            try:
                                _fill_rec = create_user_document(
                                    _fill_db,
                                    user_id=uuid.UUID(_uid),
                                    tenant_id=uuid.UUID(_tid),
                                    original_filename=_fill_outname,
                                    storage_path=_fill_storage,
                                    file_size_bytes=len(_fill_bytes),
                                    scope="personal",
                                    document_role="generated",
                                    expires_at=None,
                                )
                                _fill_doc_id = str(_fill_rec.id)
                                _fill_doc_name = _fill_outname
                            finally:
                                try:
                                    _fill_db_gen.close()
                                except Exception:
                                    pass
                        except Exception as _persist_exc:
                            logger.warning("chat: failed to persist filled doc: %s", _persist_exc)
                    _fill_missing = _summarise_da_compilare(_fill_map, _fill_elements, _session_lang)
                    _fill_confirmation = _build_generation_confirmation(
                        _session_lang, _fill_missing or None,
                        getattr(_fill_map, "inferred", None) or None,
                    )
                    _session.add_message("user", request.message, metadata={
                        "document_id": str(_matched_doc.id),
                        "document_name": _matched_doc.original_filename,
                        "document_role": _matched_doc.document_role,
                    })
                    mark_document_session(_session)
                    if len(_session.messages) == 1:
                        _session.title = _generate_session_title(request.message)
                    _session.add_message(
                        "assistant",
                        _fill_confirmation,
                        metadata={
                            **({"generated_document_id": _fill_doc_id, "generated_document_name": _fill_doc_name} if _fill_doc_id else {}),
                            **({"citations": _tmpl_citations} if _tmpl_citations else {}),
                        },
                    )
                    chatbot._save_sessions()
                    return ChatResponse(
                        session_id=session_id,
                        answer=_fill_confirmation,
                        original_query=request.message,
                        resolved_query=request.message,
                        session_language=_session_lang,
                        status_messages=["generation_mode"],
                        title=_session.title,
                        generated_document_id=_fill_doc_id,
                        generated_document_name=_fill_doc_name,
                    )

                elif doc_intent == "analyse":
                    _doc_citations: list = []
                    if not _os.path.exists(_matched_doc.storage_path):
                        answer = (
                            "Non riesco a trovare il file sul server. "
                            "Prova a caricarlo di nuovo."
                        )
                    else:
                        try:
                            _text = _extract(_matched_doc.storage_path)
                        except Exception as _exc:
                            _text = None
                            logger.warning(
                                "chat: failed to extract text from %s: %s",
                                _matched_doc.storage_path, _exc,
                            )

                        if not _text or not _text.strip():
                            answer = (
                                f"Il documento '{_matched_doc.original_filename}' "
                                "non contiene testo estraibile."
                            )
                        else:
                            _read_chars = _doc_char_limit()
                            _truncated = _text[:_read_chars]
                            _was_cut = len(_text) > _read_chars

                            # ── RAG lookups: ground the analysis in the legal corpus ──
                            # Two sequential calls (not parallel) to avoid overloading
                            # the inference server. Best-effort: a failure here must
                            # never block the document answer.
                            loop = asyncio.get_event_loop()
                            _doc_citations: list = []
                            try:
                                _rag1 = await loop.run_in_executor(None, partial(
                                    rag_run, request.message,
                                    session_language=_session_lang, skip_calculation=True
                                ))
                                _doc_citations = _extract_citations(_rag1.get("raw_result", []))
                            except Exception as _rag1_exc:
                                logger.warning(
                                    "chat: RAG lookup (question) for document analyse failed: %s",
                                    _rag1_exc,
                                )

                            from ..rag.doc_lookup import _extract_article_references
                            _doc_article_refs = _extract_article_references(_truncated[:3000])
                            if _doc_article_refs:
                                _doc_query = "articoli " + ", ".join(r for r, _ in _doc_article_refs[:5])
                                try:
                                    _rag2 = await loop.run_in_executor(None, partial(
                                        rag_run, _doc_query,
                                        session_language=_session_lang, skip_calculation=True
                                    ))
                                    _doc_citations = _merge_citations(
                                        _doc_citations, _extract_citations(_rag2.get("raw_result", []))
                                    )
                                except Exception as _rag2_exc:
                                    logger.warning(
                                        "chat: RAG lookup (article refs) for document analyse failed: %s",
                                        _rag2_exc,
                                    )

                            _system = (
                                legal_consultant_system_prefix(
                                    _session_lang,
                                    tone=_doc_settings["tone"],
                                    standing=_doc_settings["standing"],
                                ) + " "
                                "L'utente ti ha fornito il testo di un documento privato "
                                f"('{_matched_doc.original_filename}'). "
                                "Rispondi alla domanda dell'utente basandoti principalmente "
                                "sul contenuto del documento. "
                                "Non inventare fatti non presenti nel testo. "
                                "Se l'informazione richiesta non è nel documento, dillo chiaramente. "
                                "Rispondi in modo conversazionale e naturale — non usare JSON, "
                                "non aggiungere intestazioni non necessarie. "
                                "STRUTTURA MODULI ITALIANI: nei moduli italiani alcune frasi fisse "
                                "sono etichette di campo — il valore segue immediatamente sulla stessa riga "
                                "(e può essere anch'esso in maiuscolo). "
                                "Etichette comuni: 'COGNOME E NOME', 'COGNOME', 'NOME', "
                                "'DATA E LUOGO DI NASCITA', 'DATA DI NASCITA', 'LUOGO DI NASCITA', "
                                "'RESIDENZA', 'DOMICILIO', 'CODICE FISCALE', 'FIRMA', 'DATA', "
                                "'IL SOTTOSCRITTO', 'LA SOTTOSCRITTA', 'INDIRIZZO', 'COMUNE', 'PROVINCIA'. "
                                "Anche un testo seguito da ':' è sempre un'etichetta. "
                                "Esempi: 'COGNOME E NOME <cognome> <nome>' → nome: <cognome> <nome>; "
                                "'DATA E LUOGO DI NASCITA <giorno> <mese> <anno> - <luogo>' → nato il <GG/MM/AAAA> a <luogo>; "
                                "'RESIDENZA <via> <numero>' → residente in <via> <numero>; "
                                "'NOME: <nome>' → nome: <nome> (<nome> è il valore, non l'etichetta). "
                                "Non includere mai l'etichetta del campo come parte del valore quando rispondi. "
                                + _lang_note
                                + "\n\n" + length_instruction(_doc_settings["response_length"])
                            )
                            if _doc_citations:
                                _citations_text = protected_sources.citation_lines(_doc_citations, 300)
                                _system = protected_sources.with_rule(
                                    _system
                                    + "\n\nNormativa di riferimento trovata nel corpus legale "
                                    "(usa queste fonti per contestualizzare la risposta e cita gli articoli pertinenti):\n"
                                    + _citations_text
                                )
                            _human = (
                                f"Documento:\n\n{_truncated}"
                                + ("\n\n[Il documento è stato troncato per limiti di lunghezza.]"
                                   if _was_cut else "")
                                + f"\n\nDomanda dell'utente: {request.message}"
                            )
                            try:
                                loop = asyncio.get_event_loop()
                                answer = await loop.run_in_executor(
                                    None,
                                    partial(
                                        _call_chat,
                                        [
                                            SystemMessage(content=_system),
                                            HumanMessage(content=_human),
                                        ],
                                        2500,
                                    ),
                                )
                            except Exception as _exc:
                                _exc_str = str(_exc)
                                if "maximum context length" in _exc_str or "input_tokens" in _exc_str or "400" in _exc_str:
                                    logger.warning("chat: document analyse context overflow: %s", _exc)
                                    answer = (
                                        "Il documento è troppo lungo per essere analizzato interamente. "
                                        "Prova a fare una domanda più specifica su una sezione particolare."
                                    )
                                else:
                                    logger.error(
                                        "chat: document analyse LLM call failed: %s",
                                        _exc, exc_info=True,
                                    )
                                    answer = (
                                        "Si è verificato un errore durante l'analisi del documento. "
                                        "Riprova tra qualche istante."
                                    )
                            else:
                                if _doc_citations:
                                    # PROTECTED_PARAPHRASE_ENABLED: no sentence copied from a protected source.
                                    answer, _ = await loop.run_in_executor(None, partial(
                                        protected_sources.enforce, answer,
                                        texts=protected_sources.citation_texts(_doc_citations),
                                        stage="document_analysis"))
                                if _was_cut:
                                    answer += _document_cut_note(
                                        _session_lang, _read_chars, len(_text),
                                    )

                    _session.add_message("user", request.message, metadata={
                        "document_id": str(_matched_doc.id),
                        "document_name": _matched_doc.original_filename,
                        "document_role": _matched_doc.document_role,
                    })
                    mark_document_session(_session)
                    if len(_session.messages) == 1:
                        _session.title = _generate_session_title(request.message)
                    _session.add_message(
                        "assistant", answer,
                        metadata={"citations": _doc_citations} if _doc_citations else {},
                    )
                    chatbot._save_sessions()
                    return ChatResponse(
                        session_id=session_id,
                        answer=answer,
                        citations=_doc_citations,
                        original_query=request.message,
                        resolved_query=request.message,
                        session_language=_session_lang,
                        status_messages=["document_analyse_mode"],
                        title=_session.title,
                    )

                elif doc_intent == "defensive_draft":
                    # User wants a defensive document drafted against an
                    # uploaded judicial document (comparsa di risposta,
                    # opposizione, memoria difensiva, ...). Full pipeline:
                    # classify proceeding -> RAG for counter-articles -> draft.
                    from ..rag.defensive_generation import run_defensive_pipeline

                    _doc_citations: list = []
                    _def_doc_id, _def_doc_name = None, None

                    if not _os.path.exists(_matched_doc.storage_path):
                        answer = (
                            "Non riesco a trovare il file sul server. "
                            "Prova a caricarlo di nuovo."
                        )
                    else:
                        try:
                            _text = _extract(_matched_doc.storage_path)
                        except Exception as _exc:
                            _text = None
                            logger.warning(
                                "chat: defensive_draft extract failed for %s: %s",
                                _matched_doc.storage_path, _exc,
                            )

                        if not _text or not _text.strip():
                            answer = (
                                f"Il documento '{_matched_doc.original_filename}' "
                                "non contiene testo estraibile."
                            )
                        else:
                            loop = asyncio.get_event_loop()
                            try:
                                _def_result = await loop.run_in_executor(
                                    None,
                                    partial(
                                        run_defensive_pipeline,
                                        _text, request.message, _session_lang,
                                    ),
                                )
                            except Exception as _exc:
                                logger.error(
                                    "chat: defensive_draft pipeline failed: %s",
                                    _exc, exc_info=True,
                                )
                                answer = (
                                    "Si è verificato un errore nella generazione del "
                                    "documento difensivo. Riprova tra qualche istante."
                                )
                            else:
                                _doc_citations = _def_result["citations"]
                                _def_proceeding = _def_result["proceeding"]

                                _def_doc_id, _def_doc_name = _persist_generated_docx(
                                    draft=_def_result["draft"],
                                    doc_type=f"defensive_{_def_proceeding.get('proceeding_subtype', 'draft')}",
                                    user_id=_uid,
                                    tenant_id=_tid,
                                    case_details=_def_proceeding,
                                )

                                answer = (
                                    "⚖️ **BOZZA DOCUMENTO DIFENSIVO** "
                                    "*(richiede revisione da parte dell'avvocato)*\n\n"
                                    + _def_result["draft"]
                                )

                    _session.add_message("user", request.message, metadata={
                        "document_id": str(_matched_doc.id),
                        "document_name": _matched_doc.original_filename,
                        "document_role": _matched_doc.document_role,
                    })
                    mark_document_session(_session)
                    if len(_session.messages) == 1:
                        _session.title = _generate_session_title(request.message)
                    _session.add_message(
                        "assistant", answer,
                        metadata={
                            **({"citations": _doc_citations} if _doc_citations else {}),
                            **({"generated_document_id": _def_doc_id, "generated_document_name": _def_doc_name} if _def_doc_id else {}),
                        },
                    )
                    chatbot._save_sessions()
                    return ChatResponse(
                        session_id=session_id,
                        answer=answer,
                        citations=_doc_citations,
                        original_query=request.message,
                        resolved_query=request.message,
                        session_language=_session_lang,
                        status_messages=["defensive_draft_mode"],
                        title=_session.title,
                        generated_document_id=_def_doc_id,
                        generated_document_name=_def_doc_name,
                    )
                # ── RAG intent: fall through to normal pipeline ────────────

            elif _not_found:
                # Filenames mentioned but no matching document found in user_documents.
                # Fall through to RAG — corpus may have something relevant.
                logger.info(
                    "chat: filename(s) %r mentioned but not found in user_documents "
                    "— falling through to RAG",
                    _not_found,
                )

    # ── v61: the intake's route (no document, or the branch above fell through) ──────────
    # The intake replaces the legal-intent classifier, the router's upgrade and the generation check as the decision;
    # the routes below are the ones they chose among, unchanged.
    _session = chatbot.get_session(session_id, user_id=_uid, db=db)
    if _session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    _session_lang = _session.session_language
    _intake = await _request_intake(_intake_box, request.message, _session)
    _route = _intake["route"]
    if _route == _ROUTE_CONFIRM:            # 79.19.40.49 (part 2): one question, nothing else
        return _confirm_reply(_session, session_id, request.message, _intake, request)
    if _route == _ROUTE_ASK:                # 79.19.40.39 (part 2c): no case and no pending question -- ask for it
        return _ask_case_reply(_session, session_id, request.message, _intake)
    if _route == _ROUTE_ACT:
        # 79.19.40.37 (REQUEST_TYPES): an act on a narrated case -- the analysis, the brief, the act; a failure (here or
        # above) answers with the error line, never today's generation route (whose «no template» copy is never given
        # when a case or a document is)
        if not _case_first_tried:
            _act_reply = await _act_case(_session, session_id, request.message, _session_lang, _intake,
                                         uid=_uid, tid=_tid)
            if _act_reply is not None:
                return _act_reply
        return _act_record(_session, session_id, request.message, _ACT_FAILED, "act_error", {"used": ""}, {},
                           _uid, _tid, {"intake": _intake_mod.log_view(_intake)})
    if _route == _intake_mod.CASE_FIRST and _interactive_on() and not _case_first_tried:
        # INTERACTIVE_FLOW: a case in rounds or single shot; only a failure keeps the single-shot pipeline below.
        _interactive = await _interactive_start(_session, session_id, request.message, _session_lang, intake=_intake)
        if _interactive is not None:
            return _interactive
    if _route == _intake_mod.OUT_OF_SCOPE:
        return _out_of_scope_reply(_session, session_id, request.message, _intake)
    if _route == _intake_mod.CASE_FIRST:
        # Use message text as source — no document required
        from ..rag.defensive_generation import run_defensive_pipeline
        try:
            loop = asyncio.get_event_loop()
            _def_result = await loop.run_in_executor(
                None,
                partial(run_defensive_pipeline, request.message, request.message, _session_lang)
            )
            answer = (
                "⚖️ **BOZZA STRATEGIA DIFENSIVA** *(richiede revisione da parte dell'avvocato)*\n\n"
                + _def_result["draft"]
            )
            _doc_citations = _def_result["citations"]
            _def_doc_id, _def_doc_name = None, None  # no DOCX for text-only flow
        except Exception as _exc:
            logger.error("chat: defensive_draft (no-doc) failed: %s", _exc, exc_info=True)
            answer = "Si è verificato un errore nella generazione della strategia. Riprova."
            _doc_citations = []

        _session.add_message("user", request.message)
        if len(_session.messages) == 1:
            _session.title = _generate_session_title(request.message)
        _session.add_message("assistant", answer, metadata={"citations": _doc_citations} if _doc_citations else {})
        _confirmation_q = _session._summarize_if_needed()
        if _confirmation_q:
            _session.add_message("assistant", _confirmation_q, metadata={
                "awaiting_summary_confirmation": True,
                "pending_summary": {"text": _session._pending_summary, "covers_turns": _session._pending_summary_covers},
                "type": "summary_confirmation",
            })
        chatbot._save_sessions()
        return ChatResponse(
            session_id=session_id,
            answer=answer,
            citations=_doc_citations,
            original_query=request.message,
            resolved_query=request.message,
            session_language=_session_lang,
            status_messages=["defensive_draft_mode"],
            awaiting_summary_confirmation=bool(_confirmation_q),
            title=_session.title,
        )

    if _route == _intake_mod.GENERATION:
        session = chatbot.get_session(session_id, user_id=_uid, db=db)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        session_lang = session.session_language
        # A generation turn must not silently drop a calculation that is still
        # collecting inputs: this branch returns without ever reaching the RAG
        # graph, and session.py looks for pending_calculation only on the last
        # assistant message. Carrying it across is safe — calculation_node
        # escapes to normal RAG when the next message turns out not to answer
        # the open slot.
        _pending_calc = last_pending_calculation(session)
        _carry_calc = {"pending_calculation": _pending_calc} if _pending_calc else {}
        doc_type = classify_document_type(request.message, session_lang)
        _no_template = False   # the catalog was searched and has nothing close enough
        if doc_type == "unknown":
            _template_result = classify_system_template(request.message, session_lang, top_k=5)
            logger.info("DEBUG picker: top_k=5 result: %s", _template_result)
            if isinstance(_template_result, str):
                # Defensive: classify_system_template(top_k>1) is documented to always
                # return a list, but if it ever returns a string, treat it as a single
                # match and skip the picker logic entirely.
                doc_type = _template_result
            elif len(_template_result) >= 2:
                _variant_prompt = "Quale variante preferisci?"
                session.add_message("user", request.message)
                if len(session.messages) == 1:
                    session.title = _generate_session_title(request.message)
                session.add_message("assistant", _variant_prompt, metadata=_carry_calc or None)
                chatbot._save_sessions()
                return ChatResponse(
                    session_id=session_id,
                    answer=_variant_prompt,
                    original_query=request.message,
                    resolved_query=request.message,
                    session_language=session_lang,
                    status_messages=["Quale variante preferisci?"],
                    title=session.title,
                    generation_candidates=_template_result,
                )
            elif len(_template_result) == 1:
                doc_type = _template_result[0]["key"]
            else:
                doc_type = "unknown"
                _no_template = True
        if doc_type == "unknown":
            clarification = (_no_template_message(session_lang) if _no_template
                             else _build_clarification_message())
            session.add_message("user", request.message)
            if len(session.messages) == 1:
                session.title = _generate_session_title(request.message)
            session.add_message("assistant", clarification, metadata=_carry_calc or None)
            chatbot._save_sessions()
            # Not "generation_mode": on that tag the frontend hides this reply
            # and requests the file itself (/api/generate/download), which would
            # draft a document the catalog has no template for. Any other tag
            # is shown as an ordinary answer.
            return ChatResponse(
                session_id=session_id,
                answer=clarification,
                original_query=request.message,
                resolved_query=request.message,
                session_language=session_lang,
                status_messages=["generation_no_template" if _no_template
                                 else "generation_clarification"],
                title=session.title,
            )
        cached = _get_cached_sections(session)
        session.add_message("user", request.message, metadata={"intake": _intake_mod.log_view(_intake)})
        if len(session.messages) == 1:
            session.title = _generate_session_title(request.message)
        try:
            loop = asyncio.get_event_loop()
            # v61: an atto on a narrated case is drafted with the case-first record of it (the first read)
            _record = ""
            if _intake.get("facts"):
                _record = await loop.run_in_executor(None, partial(
                    _intake_mod.case_record, request.message, _intake_box.get("upload") or "", session_lang))
                vlog("generation_case_record", {"session_id": session_id, "chars": len(_record)})
            gen_result = await loop.run_in_executor(
                None, partial(_run_generation_sync, request.message, session_lang, doc_type, cached,
                              case_record=_record)
            )
        except Exception as exc:
            logger.error("Generation error: %s", exc, exc_info=True)
            raise HTTPException(status_code=500, detail=str(exc))
        gen_result["draft"] = _strip_markdown(gen_result["draft"])
        _gen_doc_id, _gen_doc_name = None, None
        logger.info("chat: generation complete doc_type=%r uid=%r tid=%r draft_len=%d",
                    doc_type, _uid, _tid, len(gen_result["draft"]))
        if _uid and _tid:
            _gen_doc_id, _gen_doc_name = _persist_generated_docx(
                gen_result["draft"], doc_type, _uid, _tid,
                case_details=gen_result.get("case_details"),
            )
            logger.info("chat: persist result doc_id=%r name=%r", _gen_doc_id, _gen_doc_name)
        else:
            logger.warning("chat: skipping persist — uid=%r tid=%r", _uid, _tid)
        _confirmation = _build_generation_confirmation(
            session_lang, _missing_generated_fields(gen_result, session_lang)
        )
        session.add_message(
            "assistant",
            _confirmation,
            metadata={
                "sources": gen_result["sources"],
                **_carry_calc,
                **({"generated_document_id": _gen_doc_id, "generated_document_name": _gen_doc_name} if _gen_doc_id else {}),
            },
        )
        chatbot._save_sessions()
        return ChatResponse(
            session_id=session_id,
            answer=_confirmation,
            original_query=request.message,
            resolved_query=request.message,
            session_language=session_lang,
            status_messages=["generation_mode"],
            title=session.title,
            draft=gen_result["draft"],
            generated_document_id=_gen_doc_id,
            generated_document_name=_gen_doc_name,
        )

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None, partial(chatbot.chat, session_id, request.message,
                          user_id=current_user.get("sub") if current_user else None,
                          tenant_id=current_user.get("tenant_id") if current_user else None,
                          intake=_intake_mod.log_view(_intake))
        )
    except SessionExpiredError:
        raise HTTPException(status_code=404, detail="Session expired")
    except SessionNotFoundError:
        raise HTTPException(status_code=404, detail="Session not found")
    except PermissionError:
        raise HTTPException(status_code=403, detail="This session does not belong to your account")
    except Exception as e:
        logger.error("Chat error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    vlog("request_end", {"session_id": session_id, "message_length": len(request.message)}, (time.time() - _req_start) * 1000)
    return ChatResponse(**result)


# ---------------------------------------------------------------------------
# Server runner
# ---------------------------------------------------------------------------

def start_server(host: str = "0.0.0.0", port: int = 8000):
    """Start the FastAPI server with uvicorn."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)
