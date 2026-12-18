"""79.19.40.35.1 (NOTE_REQUIRED_FACTS, default false; with NOTE_FACTS_CHECK on): a note listed in
data/distinction_note_facts.json is judged in the same facts call with its required facts (F1, F2, …), and applies only
when every listed fact has a sentence of the case. Synthetic notes, facts and sentences; no model, no graph."""

import json
import os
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

from src.rag import distinction_notes as DN  # noqa: E402

NOTES = [
    {"id": "alfa", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Alfa o Beta",
     "groups": [["901 c.c."]], "fetch": ["911 c.c."], "text": "Testo inventato della nota alfa."},
    {"id": "beta", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Gamma",
     "groups": [["901 c.c."]], "fetch": ["940 c.c."], "text": "Testo inventato della nota beta."},
]
SENTENCES = [{"id": "S1", "text": "Alfa ha comprato un oggetto inventato.", "source": "messaggio"},
             {"id": "S2", "text": "Lo ha comprato per conto di Beta.", "source": "messaggio"},
             {"id": "S3", "text": "Parte assistita assunta: Alfa", "source": "sistema"}]
FACTS = {"_about": "sintetico", "status": "bozza",
         "notes": {"alfa": {"facts": ["Fatto inventato uno.", "Fatto inventato due."]}}}


@pytest.fixture
def notes(monkeypatch, tmp_path):
    monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in NOTES])
    monkeypatch.setattr(DN, "case_rito", lambda state: "civile")
    path = tmp_path / "facts.json"
    path.write_text(json.dumps(FACTS, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(DN, "REQUIRED_FILE", str(path))
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    return path


def _model(monkeypatch, reply):
    seen = []

    def call(messages, max_tokens):
        seen.append({"system": messages[0].content, "user": messages[1].content, "tokens": max_tokens})
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(DN, "_facts_call", call)
    return seen


def _logs(monkeypatch):
    got = []
    monkeypatch.setattr(DN, "_log", lambda event, data: got.append((event, data)))
    return got


def _inp():
    norm = {"article": "901 c.c.", "rubrica": "Rubrica 901 c.c.", "text": "Testo dell'art. 901 c.c.", "elements": [],
            "periods": [], "fit": "si", "remedy": False}
    return {"frame": {}, "norms": [norm], "graded": [{"article": "901 c.c.", "grade": 3}], "places": {},
            "settled_charge": "", "institution_claim": {}, "contract_type": {}, "sentences": SENTENCES[:2],
            "questions": [], "side": "attore", "claimant": True, "charge": ""}


def _state():
    return {"sentences": [dict(s) for s in SENTENCES]}


def test_the_switch_is_off_by_default_needs_the_facts_check_and_is_documented(monkeypatch):
    assert DN.REQUIRED_FLAG == "NOTE_REQUIRED_FACTS" and not DN.required_on()
    monkeypatch.setenv("NOTE_REQUIRED_FACTS", "true")
    assert not DN.required_on()                                     # alone it does nothing
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    assert DN.required_on()
    assert "`NOTE_REQUIRED_FACTS`" in (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    review = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    assert "`distinction_notes.REQUIRED_RULE`" in review and "data/distinction_note_facts[" in review


def test_the_data_file_lists_only_the_notes_file_s_ids_and_is_a_draft():
    data = json.loads((ROOT / "data" / "distinction_note_facts.json").read_text(encoding="utf-8"))
    ids = {str(n["id"]) for n in json.loads((ROOT / "data" / "distinction_notes.json").read_text(encoding="utf-8"))}
    assert data["status"] == "bozza" and set(data["notes"]) <= ids
    assert all(isinstance(v["facts"], list) and v["facts"] for v in data["notes"].values())


def test_off_the_call_is_35_s(notes, monkeypatch):
    seen = _model(monkeypatch, '[{"id": "N1", "riguarda": "sì", "frase": "S1"}, {"id": "N2", "riguarda": "no"}]')
    out = DN.apply(_state(), _inp())
    assert out["applied"] == ["alfa"]
    assert seen[0]["system"] == DN.FACTS_SYSTEM and DN.REQUIRED_HEAD not in seen[0]["user"]
    assert seen[0]["tokens"] == DN.FACTS_TOKENS[0] + 2 * DN.FACTS_TOKENS[1]


def test_on_a_listed_note_is_sent_with_its_facts_and_the_rule(notes, monkeypatch):
    monkeypatch.setenv("NOTE_REQUIRED_FACTS", "true")
    seen = _model(monkeypatch, "[]")
    DN.apply(_state(), _inp())
    user = seen[0]["user"]
    assert seen[0]["system"] == DN.FACTS_SYSTEM + "\n" + DN.REQUIRED_RULE
    assert (f"Testo inventato della nota alfa.\n{DN.REQUIRED_HEAD}\nF1 Fatto inventato uno.\nF2 Fatto inventato due."
            in user)
    assert "Testo inventato della nota beta.\n\n" in user or user.endswith("Testo inventato della nota beta.")
    assert seen[0]["tokens"] == DN.FACTS_TOKENS[0] + 2 * DN.FACTS_TOKENS[1] + 2 * DN.REQUIRED_TOKENS


def test_a_listed_note_applies_only_when_every_fact_has_a_sentence(notes, monkeypatch):
    monkeypatch.setenv("NOTE_REQUIRED_FACTS", "true")
    logs = _logs(monkeypatch)
    _model(monkeypatch, '[{"id": "N1", "riguarda": "sì", "frase": "S1", "fatti": {"F1": "S1", "F2": null}},'
                        ' {"id": "N2", "riguarda": "sì", "frase": "S2"}]')
    out = DN.apply(_state(), _inp())
    assert out["applied"] == ["beta"]                                # beta is not listed: judged as today
    assert out["why"]["alfa"] == "controllo dei fatti: fatto non enunciato: F2"
    facts = [d for e, d in logs if e == DN.FACTS_EVENT][0]
    assert facts["required"] == {"alfa": {"F1": "S1", "F2": ""}} and facts["not_listed"] == ["beta"]
    _model(monkeypatch, '[{"id": "N1", "riguarda": "sì", "frase": "S1", "fatti": [{"id": "F1", "frase": "S1"},'
                        ' {"fatto": "F2", "frase": "S2"}]}, {"id": "N2", "riguarda": "no"}]')
    out = DN.apply(_state(), _inp())
    assert out["applied"] == ["alfa"] and out["facts"]["alfa"] == "sì"


def test_a_fact_on_an_unknown_or_system_sentence_or_no_facts_is_not_stated(notes, monkeypatch):
    monkeypatch.setenv("NOTE_REQUIRED_FACTS", "true")
    for fatti in ('{"F1": "S1", "F2": "S9"}', '{"F1": "S1", "F2": "S3"}', 'null', '{"F1": "S1", "F7": "S2"}'):
        _model(monkeypatch, f'[{{"id": "N1", "riguarda": "sì", "frase": "S1", "fatti": {fatti}}}]')
        out = DN.apply(_state(), _inp())
        assert "alfa" not in out["applied"]
        assert out["why"]["alfa"] == "controllo dei fatti: fatto non enunciato: F2" or \
            out["why"]["alfa"] == "controllo dei fatti: fatto non enunciato: F1, F2"


def test_a_no_stays_a_no_whatever_the_facts(notes, monkeypatch):
    monkeypatch.setenv("NOTE_REQUIRED_FACTS", "true")
    _model(monkeypatch, '[{"id": "N1", "riguarda": "no", "frase": null, "fatti": {"F1": "S1", "F2": "S2"}}]')
    out = DN.apply(_state(), _inp())
    assert out["why"]["alfa"] == "controllo dei fatti: no"


def test_a_failed_call_applies_no_note_as_today(notes, monkeypatch):
    monkeypatch.setenv("NOTE_REQUIRED_FACTS", "true")
    _model(monkeypatch, RuntimeError("giù"))
    out = DN.apply(_state(), _inp())
    assert out["applied"] == [] and out["why"]["alfa"] == "controllo dei fatti: chiamata fallita"


def test_an_unreadable_file_is_as_off_and_logged(notes, monkeypatch):
    monkeypatch.setenv("NOTE_REQUIRED_FACTS", "true")
    notes.write_text("{non json", encoding="utf-8")
    logs = _logs(monkeypatch)
    seen = _model(monkeypatch, '[{"id": "N1", "riguarda": "sì", "frase": "S1"}]')
    out = DN.apply(_state(), _inp())
    assert out["applied"] == ["alfa"] and seen[0]["system"] == DN.FACTS_SYSTEM
    facts = [d for e, d in logs if e == DN.FACTS_EVENT][0]
    assert facts["required_file"] == "illeggibile" and "required" not in facts


def test_the_answers_are_kept_apart_from_35_s(notes, monkeypatch):
    state = _state()
    _model(monkeypatch, '[{"id": "N1", "riguarda": "sì", "frase": "S1"}]')
    assert DN.apply(state, _inp())["applied"] == ["alfa"]
    monkeypatch.setenv("NOTE_REQUIRED_FACTS", "true")
    seen = _model(monkeypatch, '[{"id": "N1", "riguarda": "sì", "frase": "S1", "fatti": {"F1": "S1"}}]')
    out = DN.apply(state, _inp())
    assert len(seen) == 1 and out["applied"] == []                  # judged again, with its facts
    seen = _model(monkeypatch, RuntimeError("never called"))
    assert DN.apply(state, _inp())["applied"] == [] and seen == []  # the same case: kept


def test_required_reply_reads_an_object_or_a_list():
    got = DN.required_reply('[{"id": "N1", "fatti": {"F1": "s2", "f2": "S1 (la prima)"}},'
                            ' {"id": "N2", "fatti": [{"id": "F1", "frase": null}]}]',
                            {"N1": 2, "N2": 1}, {"S1", "S2"})
    assert got == {"N1": {"F1": "S2", "F2": "S1"}, "N2": {"F1": ""}}
