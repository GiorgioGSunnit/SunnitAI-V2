"""v79.19.22: a case-first answer exported -- GET /api/opinion/{session_id}/{answer_id}.docx and .md (src/chatbot/
opinion_export.py): the opinion's sections as headings and paragraphs, «5. Profili processuali e termini» as a list,
«Pronunce sulle norme applicate» as quotes with their estremi, the tenant's letterhead; 404 unless the answer is the
requesting user's; the parere and every follow-up answer of the session (answer_id / answer_kind on the reply, kept in
the saved session). Synthetic fixtures only (an invented case, an invented studio, invented ruling numbers).
"""

import io
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402
from docx import Document  # noqa: E402

from src.chatbot import opinion_export as X  # noqa: E402
from src.chatbot.session import ChatSession, Message  # noqa: E402

USER_A = {"sub": "00000000-0000-0000-0000-00000000000a", "tenant_id": "00000000-0000-0000-0000-0000000000f1"}
USER_B = {"sub": "00000000-0000-0000-0000-00000000000b", "tenant_id": "00000000-0000-0000-0000-0000000000f1"}
PROFILE = {"legal_name": "Studio Legale Ferri Neri (inventato)", "address_street": "Via dei Tigli 4",
           "address_postal_code": "00100", "address_city": "Roma", "address_country": "Italia", "phone": "06 000000",
           "website": "studio.example", "vat_number": "00000000000", "logo_path": ""}
CASE = ("Ho comprato da Rocco Ferri un'auto usata per 9.000 euro; dopo una settimana il motore si rompe e il meccanico "
        "dice che il difetto c'era già. Che cosa posso fare?")
OPINION = """La vendita dell'auto usata tra privati ricade nella garanzia per i vizi della cosa venduta.

**1. Qualificazione**

Il difetto del motore esisteva al momento della consegna: è un **vizio** che rende la cosa inidonea all'uso.

**2. Linea principale e subordinata**

L'acquirente può chiedere la risoluzione del contratto o la riduzione del prezzo; in subordine il risarcimento.

**5. Profili processuali e termini**

**Termini**

- Denuncia dei vizi: entro otto giorni dalla scoperta (art. 1495 c.c.).
- Prescrizione dell'azione: un anno dalla consegna (art. 1495 c.c.).

**Pronunce sulle norme applicate**

Art. 1490 c.c.:
- Cass. civ., Sez. II, n. 1001/2025, passaggio della motivazione: «Il venditore è tenuto a garantire che la cosa venduta sia immune da vizi.».
- Cass. civ., Sez. II, n. 1002/2025.

Corpus giurisprudenziale disponibile: Cassazione 2025–2026.

SunnitAI 79.19.22+0000000"""
FOLLOW_UP = """**Aggiornamento**

Se il venditore conosceva il vizio, l'acquirente ha diritto anche al risarcimento del danno.

**5. Profili processuali e termini**

- La denuncia resta dovuta entro otto giorni dalla scoperta."""


def test_the_blocks_headings_the_procedure_list_and_the_rulings_as_quotes():
    got = X.blocks(OPINION)
    heads = [(b["text"], b["level"]) for b in got if b["kind"] == "heading"]
    assert heads == [("1. Qualificazione", 2), ("2. Linea principale e subordinata", 2),
                     ("5. Profili processuali e termini", 2), ("Termini", 3), ("Pronunce sulle norme applicate", 2),
                     ("Art. 1490 c.c.", 3)]
    assert [b["text"] for b in got if b["kind"] == "item"] == [
        "Denuncia dei vizi: entro otto giorni dalla scoperta (art. 1495 c.c.).",
        "Prescrizione dell'azione: un anno dalla consegna (art. 1495 c.c.)."]
    assert [(b["text"], b["cite"]) for b in got if b["kind"] == "quote"] == [
        ("Il venditore è tenuto a garantire che la cosa venduta sia immune da vizi.",
         "Cass. civ., Sez. II, n. 1001/2025"), ("", "Cass. civ., Sez. II, n. 1002/2025")]
    assert X.runs("è un **vizio** che") == [("è un ", False, False), ("vizio", True, False), (" che", False, False)]
    assert X.filename(CASE, "docx") == "parere-ho-comprato-da-rocco-ferri-un-auto-usata.docx"


@pytest.fixture
def client(monkeypatch, tmp_path):
    import src.chatbot.api as api
    from fastapi.testclient import TestClient
    from src.db.base import get_db
    monkeypatch.setattr(api.chatbot, "_sessions", {})
    monkeypatch.setattr(api.chatbot, "_sessions_file", str(tmp_path / "sessions.json"))
    monkeypatch.setattr(api.chatbot, "_save_sessions", lambda *a, **k: None)
    monkeypatch.setattr(api, "enforce_tenant_product_access", lambda *a: None)
    monkeypatch.setattr(api, "get_tenant_profile_full", lambda tenant_id: dict(PROFILE))
    who = {"user": USER_A}
    api.app.dependency_overrides[get_db] = lambda: None
    api.app.dependency_overrides[api.require_user] = lambda: who["user"]
    session = api.chatbot.create_session(user_id=USER_A["sub"], tenant_id=USER_A["tenant_id"])
    session.add_message("user", CASE, metadata={"type": "interactive"})
    session.add_message("assistant", OPINION, metadata={"type": "interactive", "kind": "answer",
                                                         "answer_id": "a1", "answer_kind": "opinion"})
    session.add_message("user", "E se il venditore sapeva del difetto?", metadata={"type": "interactive"})
    session.add_message("assistant", FOLLOW_UP, metadata={"type": "interactive", "kind": "regenerate",
                                                           "answer_id": "a2", "answer_kind": "follow_up"})
    session.add_message("assistant", "Una domanda di chiarimento.", metadata={"type": "interactive", "kind": "flow_help"})
    try:
        yield api, TestClient(api.app), who, session.session_id
    finally:
        api.app.dependency_overrides.pop(get_db, None)
        api.app.dependency_overrides.pop(api.require_user, None)


def test_the_docx_is_valid_with_its_headings_list_quotes_and_letterhead(client):
    _, http, _, sid = client
    r = http.get(f"/api/opinion/{sid}/a1.docx")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    assert 'filename="parere-ho-comprato-da-rocco-ferri-un-auto-usata.docx"' in r.headers["content-disposition"]
    doc = Document(io.BytesIO(r.content))
    paras = doc.paragraphs
    assert paras[0].text == PROFILE["legal_name"] and paras[0].runs[0].bold
    assert any("Via dei Tigli 4" in p.text for p in paras[:5])
    headings = [(p.style.name, p.text) for p in paras if p.style.name.startswith("Heading")]
    # 79.19.38 (C3): the answer had no title line -- the export adds «Parere legale» (no client in its metadata)
    assert headings == [("Heading 1", "Parere"), ("Heading 2", "Parere legale"), ("Heading 2", "1. Qualificazione"),
                        ("Heading 2", "2. Linea principale e subordinata"),
                        ("Heading 2", "5. Profili processuali e termini"), ("Heading 3", "Termini"),
                        ("Heading 2", "Pronunce sulle norme applicate"), ("Heading 3", "Art. 1490 c.c.")]
    assert [p.text for p in paras if p.style.name == "List Bullet"] == [
        "Denuncia dei vizi: entro otto giorni dalla scoperta (art. 1495 c.c.).",
        "Prescrizione dell'azione: un anno dalla consegna (art. 1495 c.c.)."]
    quotes = [p for p in paras if p.style.name == "Quote"]
    assert quotes[0].text == ("«Il venditore è tenuto a garantire che la cosa venduta sia immune da vizi.» — "
                              "Cass. civ., Sez. II, n. 1001/2025")
    assert quotes[0].runs[0].italic and quotes[0].runs[-1].bold and quotes[1].text == "Cass. civ., Sez. II, n. 1002/2025"
    body = "\n".join(p.text for p in paras)
    assert "**" not in body and "Il difetto del motore esisteva" in body and "vizio" in body


def test_the_markdown_export(client):
    _, http, _, sid = client
    r = http.get(f"/api/opinion/{sid}/a1.md")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/markdown")
    text = r.text
    assert text.startswith(f"**{PROFILE['legal_name']}**")
    for line in ("# Parere", "## 5. Profili processuali e termini", "### Termini",
                 "- Denuncia dei vizi: entro otto giorni dalla scoperta (art. 1495 c.c.).",
                 "## Pronunce sulle norme applicate", "### Art. 1490 c.c.",
                 "> «Il venditore è tenuto a garantire che la cosa venduta sia immune da vizi.» — Cass. civ., Sez. II, "
                 "n. 1001/2025", "> Cass. civ., Sez. II, n. 1002/2025"):
        assert line in text.splitlines()


def test_a_follow_up_answer_exports_too(client):
    _, http, _, sid = client
    r = http.get(f"/api/opinion/{sid}/a2.docx")
    assert r.status_code == 200
    doc = Document(io.BytesIO(r.content))
    assert [p.text for p in doc.paragraphs if p.style.name == "List Bullet"] == [
        "La denuncia resta dovuta entro otto giorni dalla scoperta."]


def test_404_for_another_user_an_unknown_answer_or_one_that_is_no_answer(client):
    _, http, who, sid = client
    assert http.get(f"/api/opinion/{sid}/nope.docx").status_code == 404
    who["user"] = USER_B
    assert http.get(f"/api/opinion/{sid}/a1.docx").status_code == 404
    assert http.get(f"/api/opinion/{sid}/a1.md").status_code == 404


def test_the_reply_carries_the_answer_id_and_kind_and_the_saved_session_keeps_them(client, monkeypatch):
    """_interactive_reply: the parere «opinion», a follow-up «follow_up», each with its own id; a reply that is no
    answer (the help text) gets none. Message.to_dict / the reload keep them (the history the frontend reads)."""
    api, _, _, _ = client
    from src.rag import interactive_flow as flow
    import src.chatbot.heldout as heldout
    monkeypatch.setattr(heldout, "save", lambda *a, **k: None)
    session = api.chatbot.create_session(user_id=USER_A["sub"], tenant_id=USER_A["tenant_id"])
    state = {"mode": "single_shot", "state": flow.ANSWERED, "created": "x", "version": 1}
    first = api._interactive_reply(session, session.session_id, CASE,
                                   {"answer": OPINION, "state": state, "kind": "answer"}, "single_shot")
    again = api._interactive_reply(session, session.session_id, "E se sapeva?",
                                   {"answer": FOLLOW_UP, "state": state, "kind": "regenerate"}, "follow_up")
    help_ = api._interactive_reply(session, session.session_id, "Come funziona?",
                                   {"answer": "Aiuto.", "state": state, "kind": "flow_help"}, "follow_up")
    assert first.answer_kind == "opinion" and again.answer_kind == "follow_up" and help_.answer_id is None
    assert first.answer_id and again.answer_id and first.answer_id != again.answer_id
    saved = [m.to_dict() for m in session.messages if m.role == "assistant"]
    assert [(m.get("answer_id"), m.get("answer_kind")) for m in saved][:2] == [(first.answer_id, "opinion"),
                                                                               (again.answer_id, "follow_up")]
    back = ChatSession.from_dict(session.to_dict())               # the reload (sessions.json, Postgres) keeps them
    assert [((m.metadata or {}).get("answer_id"), (m.metadata or {}).get("answer_kind")) for m in back.messages
            if m.role == "assistant"][:2] == [(first.answer_id, "opinion"), (again.answer_id, "follow_up")]
    assert Message("assistant", "x", metadata={"answer_id": "z", "answer_kind": "opinion"}).to_dict()["answer_id"] == "z"
