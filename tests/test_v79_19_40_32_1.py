"""79.19.40.32.1 (NOTE_FACTS_CHECK, default false): a distinction note applies only when the case tells its situation --
of the notes that fit by their articles and the rito, one batched call a case keeps the ones answered «sì» with an S-id
the case holds, before «yields_to» and the limit. Synthetic notes, invented article numbers; no model, no graph."""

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
    {"id": "delta", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Epsilon",
     "groups": [["901 c.c."]], "fetch": ["950 c.c."], "text": "Testo inventato della nota delta."},
]
SENTENCES = [{"id": "S1", "text": "Alfa ha comprato un bene per conto di Beta.", "source": "messaggio"},
             {"id": "S2", "text": "Parte assistita assunta: Alfa", "source": "sistema"}]


@pytest.fixture
def notes(monkeypatch):
    monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in NOTES])
    monkeypatch.setattr(DN, "case_rito", lambda state: "civile")
    monkeypatch.setenv("DISTINCTION_NOTES", "all")
    return NOTES


def _model(monkeypatch, reply):
    """The check's call replaced: «reply» a string, or an exception to raise; the calls seen are returned."""
    seen = []

    def call(messages, max_tokens):
        seen.append({"system": messages[0].content, "user": messages[1].content, "tokens": max_tokens})
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(DN, "_facts_call", call)
    return seen


def _inp():
    norm = {"article": "901 c.c.", "rubrica": "Rubrica 901 c.c.", "text": "Testo dell'art. 901 c.c.", "elements": [],
            "periods": [], "fit": "si", "remedy": False}
    return {"frame": {}, "norms": [norm], "graded": [{"article": "901 c.c.", "grade": 3}], "places": {},
            "settled_charge": "", "institution_claim": {}, "contract_type": {}, "sentences": SENTENCES[:1],
            "questions": [], "side": "attore", "claimant": True, "charge": ""}


def _state():
    return {"sentences": [dict(s) for s in SENTENCES]}


YES_NO = '[{"id": "N1", "riguarda": "sì", "frase": "S1"}, {"id": "N2", "riguarda": "no", "frase": null}]'


def test_the_switch_is_off_by_default_and_documented(monkeypatch):
    assert DN.FACTS_FLAG == "NOTE_FACTS_CHECK" and not DN.facts_check_on()
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    assert DN.facts_check_on()
    assert "`NOTE_FACTS_CHECK`" in (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "`distinction_notes.FACTS_SYSTEM`" in (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")


def test_off_no_call_and_the_choice_is_the_articles_alone(notes, monkeypatch):
    seen = _model(monkeypatch, RuntimeError("never called"))
    state = _state()
    out = DN.apply(state, _inp())
    assert out["applied"] == ["alfa", "beta"] and seen == []       # 79.19.40.32: the first two that fit
    assert "distinction_facts" not in state and "facts" not in out
    assert DN.prefetch(_state(), ["901 c.c."]) == ["911 c.c.", "940 c.c.", "950 c.c."]


def test_a_note_applies_only_when_the_case_tells_its_situation(notes, monkeypatch):
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in NOTES[:2]])
    seen = _model(monkeypatch, YES_NO)
    out = DN.apply(_state(), _inp())
    assert out["applied"] == ["alfa"] and out["writer"] == ["911 c.c."]         # beta's article is not handed over
    assert out["why"]["beta"] == "controllo dei fatti: no"
    assert out["facts"] == {"alfa": "sì", "beta": "no"}
    assert len(seen) == 1 and seen[0]["system"] == DN.FACTS_SYSTEM
    assert seen[0]["tokens"] == DN.FACTS_TOKENS[0] + 2 * DN.FACTS_TOKENS[1]


def test_the_message_holds_the_case_s_sentences_and_each_note(notes, monkeypatch):
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    seen = _model(monkeypatch, "[]")
    DN.apply(_state(), _inp())
    user = seen[0]["user"]
    assert "S1 Alfa ha comprato un bene per conto di Beta." in user
    assert "Parte assistita assunta" not in user                      # the system's own sentences are no fact
    assert "[N1] «Alfa o Beta»\nTesto inventato della nota alfa." in user and "[N3] «Epsilon»" in user
    assert "N1, N2, N3" in user


def test_a_yes_needs_a_sentence_the_case_holds(notes, monkeypatch):
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    _model(monkeypatch, '[{"id": "N1", "riguarda": "sì", "frase": null}, {"id": "N2", "riguarda": "sì", "frase": "S9"},'
                        ' {"id": "N3", "riguarda": "Sì.", "frase": "s1"}]')
    out = DN.apply(_state(), _inp())
    assert out["applied"] == ["delta"]
    assert out["why"]["alfa"] == out["why"]["beta"] == "controllo dei fatti: frase non valida"
    _model(monkeypatch, '[{"id": "N1", "riguarda": "sì", "frase": "S2"}]')         # S2 is the system's: not the case's
    assert DN.apply(_state(), _inp())["applied"] == []


def test_a_failed_call_or_no_answer_applies_no_note(notes, monkeypatch):
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    _model(monkeypatch, RuntimeError("giù"))
    out = DN.apply(_state(), _inp())
    assert out["applied"] == [] and out["why"]["alfa"] == "controllo dei fatti: chiamata fallita"
    assert out["block"] == ""
    _model(monkeypatch, '[{"id": "N2", "riguarda": "sì", "frase": "S1"}, {"id": "N7", "riguarda": "sì", "frase": "S1"}]')
    out = DN.apply(_state(), _inp())
    assert out["applied"] == ["beta"] and out["why"]["alfa"] == "controllo dei fatti: non risposto"


def test_a_case_with_no_sentence_makes_no_call(notes, monkeypatch):
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    seen = _model(monkeypatch, YES_NO)
    out = DN.apply({"sentences": [dict(SENTENCES[1])]}, _inp())
    assert out["applied"] == [] and seen == []
    assert out["why"]["alfa"] == "controllo dei fatti: nessuna frase del caso"


def test_one_call_a_case_the_prefetch_then_the_choice(notes, monkeypatch):
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    seen = _model(monkeypatch, YES_NO)
    state = {**_state(), "records": {"901 c.c.": {"grade": 1}}}
    assert DN.prefetch(state, []) == ["911 c.c."]                    # only the note the case tells: alfa's article
    assert state["distinction_prefetch"]["notes"] == ["alfa"]
    out = DN.apply(state, _inp())
    assert out["applied"] == ["alfa"] and len(seen) == 1             # the answers kept in the state
    state["sentences"][0]["text"] = "Alfa ha venduto il bene a Gamma."
    DN.apply(state, _inp())
    assert len(seen) == 2                                            # another case text: asked again


def test_a_refused_note_takes_no_place_and_nothing_yields_to_it(notes, monkeypatch):
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    _model(monkeypatch, '[{"id": "N1", "riguarda": "no"}, {"id": "N2", "riguarda": "sì", "frase": "S1"}, '
                        '{"id": "N3", "riguarda": "sì", "frase": "S1"}]')
    assert DN.apply(_state(), _inp())["applied"] == ["beta", "delta"]         # the limit of two counts the kept ones
    yielding = [dict(NOTES[0]), {**NOTES[1], "yields_to": ["alfa"]}]
    monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in yielding])
    _model(monkeypatch, '[{"id": "N1", "riguarda": "no"}, {"id": "N2", "riguarda": "sì", "frase": "S1"}]')
    out = DN.apply(_state(), _inp())
    assert out["applied"] == ["beta"] and "yielded" not in out          # alfa refused: beta does not yield to it
    _model(monkeypatch, '[{"id": "N1", "riguarda": "sì", "frase": "S1"}, {"id": "N2", "riguarda": "sì", "frase": "S1"}]')
    out = DN.apply(_state(), _inp())
    assert out["applied"] == ["alfa"] and out["why"]["beta"] == "cede a «alfa»"


def test_the_check_is_logged(notes, monkeypatch):
    monkeypatch.setenv("NOTE_FACTS_CHECK", "true")
    monkeypatch.setattr(DN, "notes", lambda: [dict(n) for n in NOTES[:2]])
    _model(monkeypatch, YES_NO)
    got = []
    monkeypatch.setattr(DN, "_log", lambda event, data: got.append((event, data)))
    DN.apply(_state(), _inp())
    event, data = got[0]
    assert event == DN.FACTS_EVENT == "distinction_notes_facts"
    assert data["judged"] == ["alfa", "beta"] and data["yes"] == {"alfa": "S1"} and data["no"] == {"beta": "no"}
    assert data["calls"] == 1 and data["error"] == ""
