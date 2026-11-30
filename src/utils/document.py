"""Extract plain text from user-uploaded documents (PDF, DOCX, TXT)."""

import os

from ..constants import SUPPORTED_EXTENSIONS
from ..rag import context_budget


def document_char_limit() -> int:
    """Characters of an uploaded document sent to the model in one call.

    40,000 is ~26 pages at the 1,520 chars/page measured on legal PDFs and
    ~11-13k tokens, which fits the 20k-token serving context beside the prompt
    and a 2,500-token answer (document questions carry no chat history). Read
    per call so DOCUMENT_TEXT_CHARS in .env applies when the context changes.
    v79.19.24: unset, sized from CONTEXT_BUDGET (context_budget.scaled, the
    2,500-token answer fixed): 72,949 at 32,768; 40,000 at 20,000.
    """
    return int(os.environ.get("DOCUMENT_TEXT_CHARS") or context_budget.scaled(40000, fixed=2500))


def extract_text_from_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return _extract_pdf(path)
    if ext == ".docx":
        return _extract_docx(path)
    if ext == ".txt":
        return _extract_txt(path)
    raise ValueError(f"Unsupported file type: {ext}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}")


def _extract_pdf(path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip()


def _extract_docx(path: str) -> str:
    from docx import Document
    doc = Document(path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs).strip()


def _extract_txt(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read().strip()
