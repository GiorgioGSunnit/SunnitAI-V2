"""Rows 114-115 of the 28 Nov 2026 review of 79.19.9 (strategy_review_v79199_28nov.md):
  row 114  the topic cap keeps a special-law topic holding a row graded 3, as the topic order does
           (topic_groups.capped, topic_groups.py:209);
  row 115  the opinion writer's code checks: the bare words «prescrizione» / «decadenza» are no term; a sentence may
           cite the articles the rendered procedural section names; a term or date the case text or a given article
           states word for word is not marked «[da verificare]».
Made-up sentences; no model, no database."""

import os

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

from src.rag import opinion_writer as ow  # noqa: E402
from src.rag import topic_groups  # noqa: E402


# --- row 114: the topic cap ---------------------------------------------------------------------------------------------

def _t(name, primary, best):
    return {"title": name, "primary": primary, "best_grade": best}


def test_a_special_law_topic_graded_3_is_kept_when_six_code_topics_fill_the_cap():
    codes = [_t(f"codice {i}", True, 2) for i in range(topic_groups.TOPICS_MAX)]
    charge, side = _t("legge speciale, grado 3", False, 3), _t("legge speciale, grado 2", False, 2)
    kept, spilled = topic_groups.capped(codes + [charge, side])
    assert charge in kept and side in spilled and all(t in kept for t in codes)


def test_with_room_left_the_cap_is_as_before():
    # v79.19.12 (item 5): TOPICS_MAX 8 -- three code topics leave five special places (6: three)
    codes = [_t(f"codice {i}", True, 2) for i in range(3)]
    specials = [_t(f"legge {i}", False, 2) for i in range(7)]
    kept, spilled = topic_groups.capped(codes + specials)
    assert topic_groups.TOPICS_MAX == 8 and kept == codes + specials[:5] and spilled == specials[5:]


def test_a_graded_3_special_topic_takes_one_of_the_special_places():
    codes = [_t(f"codice {i}", True, 2) for i in range(topic_groups.TOPICS_MAX - 2)]      # two special places left
    specials = [_t("legge a", False, 2), _t("legge b", False, 3), _t("legge c", False, 2), _t("legge d", False, 2)]
    kept, spilled = topic_groups.capped(codes + specials)
    assert specials[1] in kept and len(kept) == topic_groups.TOPICS_MAX and spilled == specials[2:]


# --- row 115: the opinion writer's checks ------------------------------------------------------------------------------

RENDERED = ("**Termini**\n\nIl termine per l'opposizione è di quaranta giorni dalla notifica (art. 641 c.p.c.). "
            "Rito: procedimento sommario.")
GIVEN = ["1495 c.c.", "1490 c.c."]
CASE = "Tizio ha concluso il contratto il 10 gennaio 2023 e ha pagato per due anni."
ARTICLE = "Il compratore decade dal diritto alla garanzia, se non denunzia i vizi al venditore entro otto giorni dalla scoperta."
KNOWN = CASE + "\n" + ARTICLE


def _run(sentence, known=KNOWN):
    return ow.checks(sentence, GIVEN, RENDERED, None, known=known)


def test_a_date_and_a_duration_the_case_states_are_not_marked():
    text, log = _run("Il contratto è stato concluso il 10 gennaio 2023 e l'assistito ha pagato per due anni.")
    assert ow.VERIFY_MARK not in text and log["terms_flagged"] == []


def test_a_sentence_citing_an_article_of_the_procedural_block_only_is_removed():
    # 79.19.38.1 (row 155): check 1 against the material given -- the procedural block is printed as section 5, an
    # article it names and no group holds is no longer citable in the prose (28 Nov: it was)
    text, log = _run("L'opposizione va proposta ai sensi dell'art. 641 c.p.c. nel termine indicato.")
    assert "641 c.p.c." not in text and log["articles_removed"][0]["articles"] == ["641 c.p.c."]


def test_a_term_a_given_article_states_is_not_marked():
    text, log = _run("Ai sensi dell'art. 1495 c.c. il compratore decade se non denuncia i vizi entro otto giorni dalla scoperta.")
    assert ow.VERIFY_MARK not in text and log["terms_flagged"] == []


def test_the_bare_word_prescrizione_is_no_term():
    text, log = _run("Resta ferma la prescrizione del diritto, da valutare.")
    assert ow.VERIFY_MARK not in text and log["terms_flagged"] == []


def test_a_term_nobody_states_is_still_marked():
    text, log = _run("Il ricorso va proposto entro novanta giorni.")
    assert text.endswith(ow.VERIFY_MARK) and log["terms_flagged"][0]["terms"] == ["entro novanta giorni"]


def test_an_article_given_nowhere_is_still_removed():
    text, log = _run("Si applica l'art. 2043 c.c. al caso.\nIl venditore risponde ai sensi dell'art. 1490 c.c.")
    assert "2043" not in text and "1490 c.c." in text and log["articles_removed"][0]["articles"] == ["2043 c.c."]


def test_without_known_text_a_date_is_taken_out():
    # v79.19.31: a date neither the case nor the block holds is removed (was: marked)
    text, log = _run("Il contratto è stato concluso il 10 gennaio 2023.", known="")
    assert text == "Il contratto è stato concluso." and log["date_removed"][0]["dates"] == ["10 gennaio 2023"]


def test_write_hands_the_case_and_the_given_texts_to_the_checks():
    rows = [{"_article": ("1495", "c.c."), "s": {"plain_text": ARTICLE, "titolo_articolo": "Termini e condizioni"}}]
    state = {"records": {"1495 c.c.": {"grade": 3, "dropped": None, "rubrica": "Termini e condizioni"}}}
    reply = ("Il contratto è stato concluso il 10 gennaio 2023. Ai sensi dell'art. 1495 c.c. i vizi vanno denunciati "
             "entro otto giorni dalla scoperta. Il ricorso va proposto entro novanta giorni.")
    out = ow.write(state, None, rows, CASE, "", call=lambda messages, max_tokens: reply)
    assert out["text"].count(ow.VERIFY_MARK) == 1 and out["text"].endswith(ow.VERIFY_MARK)
    assert [t["terms"] for t in out["checks"]["terms_flagged"]] == [["entro novanta giorni"]]
