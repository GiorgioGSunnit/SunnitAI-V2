"""79.19.40.33 (part 0b): the live template selection merged -- TEMPLATE_SELECT_OPENING (default on, as on live): when
the whole request finds no template, its opening (the act asked, without the story) is searched alone and two to five
templates are offered; one found: nothing offered; off: the whole request alone. A synthetic catalogue (invented
template names, hand-made vectors); no embedding server, no catalogue file.
"""

import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.rag import template_selection as T  # noqa: E402

E = np.eye(10, dtype=np.float32)
REQUEST = "Scrivi una querela per Ugo Neri che ha pubblicato frasi false sul mio conto in un forum"
OPENING = "Scrivi una querela"


def _unit(v):
    return v / np.linalg.norm(v)


def _catalogue(monkeypatch, labels, vectors, seen):
    cat = [{"filename": f"t{i}.docx", "label": label, "codice": "PEN" if "querela" in label.lower() else "CIV"}
           for i, label in enumerate(labels)]
    monkeypatch.setattr(T, "_load", lambda c: (np.stack(vectors), list(range(len(labels)))))

    def embed(text, dims):
        seen.append(text)
        return E[0] if text == OPENING else E[9]        # the opening points at the querele, the story at nothing
    monkeypatch.setattr(T, "_embed", embed)
    monkeypatch.setattr(T, "OPENING", True)
    return cat


THREE = ["Querela per diffamazione", "Querela per minaccia", "Querela per molestie", "Atto di citazione per danni",
         "Contratto di locazione abitativa"]
THREE_V = [_unit(3 * E[0] + E[1]), _unit(3 * E[0] + E[2]), _unit(3 * E[0] + E[3]), E[4], E[5]]


def test_the_whole_request_finds_nothing_and_the_opening_finds_three(monkeypatch):
    seen = []
    cat = _catalogue(monkeypatch, THREE, THREE_V, seen)
    got = T.select_templates(REQUEST, cat)
    assert sorted(i for i, _ in got) == [0, 1, 2] and seen == [REQUEST, OPENING]


def test_the_opening_is_the_act_without_the_story():
    sets = T.name_sets([{"label": x} for x in THREE])
    assert T.opening(REQUEST, sets) == OPENING
    assert T.opening("Vorrei un contratto di locazione per un appartamento a Lecce", sets) == \
        "Vorrei un contratto di locazione"
    assert T.opening("Buongiorno, mi serve aiuto con un vicino rumoroso", sets) is None


def test_the_opening_finds_one_only_and_nothing_is_offered(monkeypatch):
    seen = []
    labels = ["Querela per diffamazione", "Atto di citazione per danni", "Contratto di locazione abitativa"]
    cat = _catalogue(monkeypatch, labels, [_unit(3 * E[0] + E[1]), E[4], E[5]], seen)
    assert T.select_templates(REQUEST, cat) == [] and seen == [REQUEST, OPENING]


def test_the_opening_offers_at_most_five(monkeypatch):
    labels = [f"Querela per reato numero {n}" for n in range(7)] + ["Atto di citazione"]
    vectors = [_unit(3 * E[0] + 0.01 * E[1 + n % 3]) for n in range(7)] + [E[4]]
    cat = _catalogue(monkeypatch, labels, vectors, [])
    assert len(T.select_templates(REQUEST, cat)) == 5


def test_a_request_that_finds_a_template_is_not_searched_again(monkeypatch):
    seen = []
    cat = _catalogue(monkeypatch, THREE, THREE_V, seen)
    monkeypatch.setattr(T, "_embed", lambda text, dims: (seen.append(text), E[4])[1])
    assert T.select_templates(REQUEST, cat) == [(3, 1.0)] and seen == [REQUEST]


def test_off_the_whole_request_alone(monkeypatch):
    seen = []
    cat = _catalogue(monkeypatch, THREE, THREE_V, seen)
    monkeypatch.setattr(T, "OPENING", False)
    assert T.select_templates(REQUEST, cat) == [] and seen == [REQUEST]


@pytest.mark.parametrize("value, on", [(None, True), ("true", True), ("false", False), ("0", False), ("off", False),
                                       ("no", False)])
def test_the_switch_is_on_by_default(monkeypatch, value, on):
    import importlib
    if value is None:
        monkeypatch.delenv("TEMPLATE_SELECT_OPENING", raising=False)
    else:
        monkeypatch.setenv("TEMPLATE_SELECT_OPENING", value)
    try:
        assert importlib.reload(T).OPENING is on
    finally:
        monkeypatch.delenv("TEMPLATE_SELECT_OPENING", raising=False)
        importlib.reload(T)


def test_the_switch_is_documented():
    assert "| `TEMPLATE_SELECT_OPENING` | **true**" in (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
