"""8 Dec 2026 review of 79.19.39.1 (Antonelo's rows 196-199; rows 196-197 are tested in test_v79_19_39 /
test_v79_19_39_1). Row 199: a ruling reference the checks take out of a sentence (rulings_ungrounded, rulings_stripped)
leaves no lead-in without its object («…, come espresso dalla») and does not take the sentence's full stop with it.
Synthetic fixtures only (invented names and facts); no model, no graph, no database.
"""

import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pytest  # noqa: E402

from src.rag import opinion_writer as O  # noqa: E402

R = "Cass. pen., Sez. 2, n. 4321/2025"
PASSAGE_646 = "Il reato di appropriazione indebita si configura quando l'agente si appropria della cosa mobile altrui."


@pytest.mark.parametrize("sentence,now", [
    ("La chiusura del cancello è un atto lecito, come espresso dalla Cass. pen., Sez. 2, n. 4321/2025.",
     "La chiusura del cancello è un atto lecito."),
    ("La chiusura del cancello è un atto lecito, come ribadito in Cass. pen., Sez. 2, n. 4321/2025.",
     "La chiusura del cancello è un atto lecito."),
    ("Come chiarito dalla Cass. pen., Sez. 2, n. 4321/2025, la chiusura del cancello è un atto lecito.",
     "La chiusura del cancello è un atto lecito."),
])
def test_row199_an_ungrounded_ruling_leaves_no_lead_in_and_keeps_the_full_stop(sentence, now):
    text, log = O.checks(sentence, [], "", None, rulings=[R], passages={R: PASSAGE_646})
    assert [x["estremi"] for x in log["rulings_ungrounded"]] == [R]
    assert text.strip() == now


def test_row199_a_stripped_ruling_not_given_the_same():
    text, log = O.checks("La chiusura del cancello è un atto lecito, come affermato dalla Cass. civ. n. 777/2024.",
                         [], "", None)
    assert log["rulings_stripped"] and text.strip() == "La chiusura del cancello è un atto lecito."


def test_row199_a_kept_citation_and_an_ordinary_preposition_are_untouched():
    on = "L'appropriazione della cosa mobile altrui integra il reato, come espresso dalla Cass. pen., Sez. 2, n. 4321/2025."
    text, log = O.checks(on, [], "", None, rulings=[R], passages={R: PASSAGE_646})
    assert "4321/2025" in text and "come espresso dalla" in text and log["rulings_ungrounded"] == []
    plain = "Il termine decorre dalla consegna, come previsto dalla legge."
    text, _ = O.checks(plain, [], "", None)
    assert text.strip() == plain
