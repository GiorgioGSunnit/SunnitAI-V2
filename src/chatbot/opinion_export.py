"""v79.19.22: a case-first answer (the parere, or a follow-up answer in its session) exported as .docx or .md --
GET /api/opinion/{session_id}/{answer_id}.docx|.md (src/chatbot/api.py). Formatting only: the text is the answer's as
the session saved it.

  find_answer(session, answer_id)   (the assistant message whose metadata carries answer_id, the case text) or None
  blocks(text)                      the answer read as blocks: heading (level 2: «**N. Title**», a rulings section's
                                    title; level 3: «Art. <label>:» in the rulings), paragraph (inline «**bold**»,
                                    «*italic*» kept as runs), item (a list item: every line of «5. Profili processuali e
                                    termini», a «- » line anywhere), quote (a ruling: its passage and its estremi)
  build_docx(text, profile, case)   bytes -- the tenant's letterhead as api._persist_generated_docx draws it (logo, the
                                    studio's name, address, contacts, P.IVA, the rule), the title, the blocks
  build_md(text, profile, case)     str -- the same, in markdown («## », «- », «> »)
  filename(case, ext)               «parere-<the case's first words>.<ext>»
  with_title(text, client)          79.19.38 (C3): the text with its title line «Parere legale per <client>» first --
                                    the writer's own when it wrote one, else added (a failed writer's page, a reply
                                    with none); build_docx / build_md take it
"""

import io
import os
import re
import unicodedata
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

PROCEDURE_TITLE = "Profili processuali e termini"           # plan_then_write.SECTION_TITLES[4], §5 of the opinion
RULINGS_TITLES = ("Pronunce sulle norme applicate", "Orientamenti sui punti controversi",
                  "Pronunce di riferimento indicate dal consulente")   # rulings.SECTION_TITLES
TITLE = "Parere"
PLACEHOLDER = "[DA COMPILARE]"
CASE_WORDS = 8

_BOLD_LINE = re.compile(r"^\s*\*\*([^*\n]+?)\*\*\s*:?\s*$")
_MD_HEADING = re.compile(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$")
_ITEM = re.compile(r"^\s*(?:[-•*]|\d+[.)])\s+(.*)$")
_ARTICLE = re.compile(r"^\s*Art\.\s+(.+?):\s*$")
_RULING = re.compile(r"^\s*-\s+(.+?)(?:,\s*passaggio della motivazione:\s*«(.+)»)?\.?\s*$")
_INLINE = re.compile(r"(\*\*[^*]+\*\*|__[^_]+__|\*[^*\s][^*]*\*|_[^_\s][^_]*_)")
# 79.19.38 (C3): the opinion's title line, as the writer writes it («**Parere legale per Pio e Esposito**»)
TITLE_LINE = "Parere legale per {client}"
TITLE_LINE_BARE = "Parere legale"
_TITLE_LINE_RE = re.compile(r"^[\s#*_]*parere\s+legale\b", re.IGNORECASE)


def with_title(text: str, client: str = "") -> str:
    """79.19.38 (C3): the answer with its title line first -- unchanged when its first line with text is one
    («Parere legale …», bold or a heading); else «**Parere legale per <client>**» (TITLE_LINE; TITLE_LINE_BARE with no
    client known) added above it: every export carries it, the writer's failed call (the page) and a reply without one
    included."""
    first = next((line for line in str(text or "").splitlines() if line.strip()), "")
    if _TITLE_LINE_RE.match(first):
        return text
    name = " ".join(str(client or "").split())
    title = TITLE_LINE.format(client=name) if name else TITLE_LINE_BARE
    return f"**{title}**\n\n{str(text or '').lstrip()}"


def find_answer(session: Any, answer_id: str) -> Optional[Tuple[Any, str]]:
    """(the assistant message carrying answer_id, the case: the session's first user message) or None."""
    messages = list(getattr(session, "messages", None) or [])
    for m in messages:
        meta = getattr(m, "metadata", None) or {}
        if getattr(m, "role", "") == "assistant" and answer_id and meta.get("answer_id") == answer_id \
                and meta.get("answer_kind") in ("opinion", "follow_up"):
            case = next((u.content for u in messages if getattr(u, "role", "") == "user" and u.content), "")
            return m, case
    return None


def _section(title: str) -> str:
    """«procedure» for §5, «rulings» for the rulings' first section, «orientations» for the other two, "" otherwise."""
    bare = re.sub(r"^\d+\.\s*", "", title).strip().rstrip(":")
    if bare.lower() == PROCEDURE_TITLE.lower():
        return "procedure"
    if bare == RULINGS_TITLES[0]:
        return "rulings"
    if bare in RULINGS_TITLES[1:]:
        return "orientations"
    return ""


def blocks(text: str) -> List[Dict[str, Any]]:
    """The answer as blocks: {"kind": "heading", "text", "level"}, {"kind": "paragraph", "text"}, {"kind": "item",
    "text"}, {"kind": "quote", "text" (the passage, may be ""), "cite" (the ruling's estremi)}."""
    out: List[Dict[str, Any]] = []
    section, para = "", []

    def flush() -> None:
        if para:
            out.append({"kind": "paragraph", "text": " ".join(x.strip() for x in para)})
            para.clear()
    for raw in str(text or "").splitlines():
        line = raw.rstrip()
        if not line.strip():
            flush()
            continue
        head = _BOLD_LINE.match(line) or _MD_HEADING.match(line)
        if head:
            flush()
            title = head.group(1).strip().strip("*").strip()
            if section == "procedure" and not _section(title) and not re.match(r"^\d+\.", title):
                out.append({"kind": "heading", "text": title, "level": 3})     # §5's own block titles: still §5
                continue
            section = _section(title)
            out.append({"kind": "heading", "text": title, "level": 2})
            continue
        if section == "rulings":
            art, ruling = _ARTICLE.match(line), _RULING.match(line)
            if art:
                flush()
                out.append({"kind": "heading", "text": f"Art. {art.group(1).strip()}", "level": 3})
                continue
            if ruling:
                flush()
                out.append({"kind": "quote", "text": (ruling.group(2) or "").strip(), "cite": ruling.group(1).strip()})
                continue
        item = _ITEM.match(line)
        if section == "procedure" or item:
            flush()
            out.append({"kind": "item", "text": (item.group(1) if item else line).strip()})
            continue
        para.append(line)
    flush()
    return out


def runs(text: str) -> List[Tuple[str, bool, bool]]:
    """A paragraph's inline markdown as (text, bold, italic) runs; the marks themselves dropped."""
    out: List[Tuple[str, bool, bool]] = []
    for part in _INLINE.split(text or ""):
        if not part:
            continue
        if (part.startswith("**") and part.endswith("**")) or (part.startswith("__") and part.endswith("__")):
            out.append((part[2:-2], True, False))
        elif len(part) > 2 and part[0] == part[-1] and part[0] in "*_":
            out.append((part[1:-1], False, True))
        else:
            out.append((part, False, False))
    return out


def plain(text: str) -> str:
    return "".join(t for t, _, _ in runs(text))


def _case_line(case: str) -> str:
    words = " ".join(str(case or "").split()).split(" ")
    head = " ".join(words[:CASE_WORDS * 3])
    return head + ("…" if len(words) > CASE_WORDS * 3 else "")


def filename(case: str, ext: str) -> str:
    """«parere-<the case's first words, ascii, hyphenated>.<ext>»; «parere.<ext>» with no case."""
    folded = unicodedata.normalize("NFKD", str(case or "")).encode("ascii", "ignore").decode("ascii").lower()
    words = re.findall(r"[a-z0-9]+", folded)[:CASE_WORDS]
    return f"parere-{'-'.join(words)}.{ext}" if words else f"parere.{ext}"


def _letterhead_lines(profile: Optional[Dict[str, Any]]) -> List[str]:
    if not profile:
        return []
    p = profile
    return [p.get("legal_name") or p.get("display_name") or PLACEHOLDER,
            ", ".join([p.get("address_street") or PLACEHOLDER,
                       f"{p.get('address_postal_code') or PLACEHOLDER} {p.get('address_city') or PLACEHOLDER}",
                       p.get("address_country") or PLACEHOLDER]),
            f"Tel: {p.get('phone') or PLACEHOLDER}  |  Web: {p.get('website') or PLACEHOLDER}",
            f"P.IVA: {p.get('vat_number') or PLACEHOLDER}"]


def build_docx(text: str, profile: Optional[Dict[str, Any]], case: str = "", client: str = "") -> bytes:
    """The answer as a .docx: the letterhead (as api._persist_generated_docx draws it), the title, the case's first
    words and the date, then the blocks -- headings, paragraphs, §5 as a bulleted list, each ruling as a quote with its
    estremi. 79.19.38 (C3): the blocks open on the title line (with_title)."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    lines = _letterhead_lines(profile)
    if lines:
        logo = (profile or {}).get("logo_path") or ""
        if logo and os.path.exists(logo):
            para = doc.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.add_run().add_picture(logo, width=Inches(2.5))
            para.paragraph_format.space_after = Pt(12)
        for n, line in enumerate(lines):
            para = doc.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = para.add_run(line)
            if n == 0:
                run.bold, run.font.size = True, Pt(11)
        rule = doc.add_paragraph()
        rule.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rule.paragraph_format.space_before, rule.paragraph_format.space_after = Pt(6), Pt(12)
        run = rule.add_run("─" * 60)
        run.font.size, run.font.color.rgb = Pt(8), RGBColor(180, 180, 180)
    doc.add_heading(TITLE, level=1)
    if case:
        doc.add_paragraph().add_run(f"Sul caso: {_case_line(case)}").italic = True
    doc.add_paragraph(date.today().strftime("%d/%m/%Y"))
    for b in blocks(with_title(text, client)):
        if b["kind"] == "heading":
            doc.add_heading(b["text"], level=b["level"])
        elif b["kind"] == "item":
            _add_runs(doc.add_paragraph(style="List Bullet"), b["text"])
        elif b["kind"] == "quote":
            para = doc.add_paragraph(style="Quote")
            if b["text"]:
                para.add_run(f"«{b['text']}»").italic = True
                para.add_run(" — ")
            para.add_run(b["cite"]).bold = True
        else:
            _add_runs(doc.add_paragraph(), b["text"])
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _add_runs(para: Any, text: str) -> None:
    for t, bold, italic in runs(text):
        run = para.add_run(t)
        run.bold, run.italic = bold or None, italic or None


def build_md(text: str, profile: Optional[Dict[str, Any]], case: str = "", client: str = "") -> str:
    """The same as markdown: the letterhead's lines, «# Parere», the case and the date, «## » sections, «### Art. …»,
    «- » items, «> «passage» — estremi» quotes. 79.19.38 (C3): the blocks open on the title line (with_title)."""
    out: List[str] = []
    lines = _letterhead_lines(profile)
    if lines:
        out += [f"**{lines[0]}**  "] + [f"{x}  " for x in lines[1:-1]] + [lines[-1], "", "---", ""]
    out += [f"# {TITLE}", ""]
    if case:
        out += [f"*Sul caso: {_case_line(case)}*", ""]
    out += [date.today().strftime("%d/%m/%Y"), ""]
    previous = ""
    for b in blocks(with_title(text, client)):
        if b["kind"] != "item" and previous == "item":
            out.append("")
        if b["kind"] == "heading":
            out += [f"{'#' * b['level']} {b['text']}", ""]
        elif b["kind"] == "item":
            out.append(f"- {b['text']}")
        elif b["kind"] == "quote":
            out += [f"> «{b['text']}» — {b['cite']}" if b["text"] else f"> {b['cite']}", ""]
        else:
            out += [b["text"], ""]
        previous = b["kind"]
    return "\n".join(out).rstrip() + "\n"
