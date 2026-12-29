"""79.19.40.80: small fixes for the separate writer -- PLAN_NOTE_NEUTRAL, WRITER_NO_LETTER, WRITER_NO_CLIENT_LIST,
POST_CHECKS_GENTLE, HEADER_CLEAN, LISTS_SAME_CODE, RULINGS_QUERY_PER_ARTICLE, RULINGS_PASSAGE_CHARS, NOTE_REASK. Each
switch off by default. Invented articles (9100+ c.c., 9200+ c.p., 9300+ c.p.c., 9400 c.p.p.), invented names, rulings and
facts only; no model, no graph, no network.
"""
import inspect
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from src.rag import client_stance as CS, header_clean as HC, line_choice, lists_same_code as LS  # noqa: E402
from src.rag import note_reask as NR, opinion_note, opinion_writer as O, post_gentle as PG  # noqa: E402
from src.rag import rulings_by_issue as RI, verbose_logger, writer_plan as WP, writer_tidy as WT  # noqa: E402


@pytest.fixture
def logs(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: got.append((event, data)))
    return got


def _on(monkeypatch, *flags):
    for f in flags:
        monkeypatch.setenv(f, "true")


# --- 1. PLAN_NOTE_NEUTRAL -------------------------------------------------------------------------------------------------

def _stance(monkeypatch, valore="resiste", chosen=("9100 c.c.",)):
    monkeypatch.setattr(CS, "enabled", lambda: True)
    monkeypatch.setattr(CS, "verified", lambda st: {"valore": valore, "verified": True})
    monkeypatch.setattr(CS, "own_defence", lambda o, st: False)
    monkeypatch.setattr(CS, "counterparty", lambda st: "Beta s.r.l.")
    monkeypatch.setattr(line_choice, "chosen", lambda st: {"articles": list(chosen)} if chosen else {})
    return {"outcomes": [{"lead": "9100 c.c."}, {"lead": "9101 c.c."}]}


def test_off_every_resisting_outcome_keeps_the_old_line(monkeypatch, logs):
    plan = _stance(monkeypatch)
    CS.on_plan(plan, {})
    assert [o[CS.PLAN_KEY] for o in plan["outcomes"]] == [CS.RESISTS_LINE, CS.RESISTS_LINE]


def test_on_the_lawyer_s_chosen_article_gets_the_neutral_note_the_others_unchanged(monkeypatch, logs):
    _on(monkeypatch, CS.NEUTRAL_FLAG)
    plan = _stance(monkeypatch)
    CS.on_plan(plan, {})
    assert [o[CS.PLAN_KEY] for o in plan["outcomes"]] == [CS.NEUTRAL_LINE, CS.RESISTS_LINE]
    assert CS.NEUTRAL_LINE.startswith("Norma indicata dal difensore. Stabilisci dai fatti se l'assistito la invoca")
    logged = [d for e, d in logs if e == CS.EVENT][0]["outcomes"]
    assert logged[0]["line"] == CS.NEUTRAL and logged[1]["line"] == "resiste"
    # still a note not to be reported: printed through plan_line as every stance line
    assert CS.NEUTRAL_LINE in CS.plan_line(plan["outcomes"][0])


def test_on_an_advancing_client_and_no_choice_are_unchanged(monkeypatch, logs):
    _on(monkeypatch, CS.NEUTRAL_FLAG)
    plan = _stance(monkeypatch, valore="propone")
    CS.on_plan(plan, {})
    assert all(o[CS.PLAN_KEY].startswith("L'assistito invoca questa norma") for o in plan["outcomes"])
    plan = _stance(monkeypatch, chosen=())
    CS.on_plan(plan, {})
    assert [o[CS.PLAN_KEY] for o in plan["outcomes"]] == [CS.RESISTS_LINE, CS.RESISTS_LINE]


# --- 2, 3. WRITER_NO_LETTER, WRITER_NO_CLIENT_LIST ------------------------------------------------------------------------

LETTER = ("Caro Collega,\n\ninvio il parere richiesto sul caso di Lia Verdi.\n\n## ESITO 1\nLa clausola opera "
          "(art. 9100 c.c.).\n\nCordialmente")


def test_off_no_rule_and_the_letter_left(monkeypatch, logs):
    assert WT.rules("una nota") == "" and WT.apply(LETTER) == LETTER and not logs


def test_the_salutation_the_opening_and_the_closing_are_removed_and_logged(monkeypatch, logs):
    _on(monkeypatch, WT.NO_LETTER_FLAG)
    assert WT.apply(LETTER) == "## ESITO 1\nLa clausola opera (art. 9100 c.c.)."
    removed = [d for e, d in logs if e == WT.EVENT][0]["removed"]
    assert [r["what"] for r in removed] == ["salutation", "opening", "closing"]


@pytest.mark.parametrize("text, kept", [
    ("Gentile Avvocato,\ntrasmetto le mie valutazioni.\n\nLa clausola opera.", "La clausola opera."),
    ("Caro Collega,\n\n## Premessa\nInvio il quadro.", "## Premessa\nInvio il quadro."),
    ("Invio il parere.\n\nLa clausola opera.", "Invio il parere.\n\nLa clausola opera."),     # no salutation: kept
    ("Caro Collega, la clausola opera.\n\nIl termine decorre.", "Caro Collega, la clausola opera.\n\nIl termine decorre."),
    ("La clausola opera.\n\nResto a disposizione.\nCordiali saluti.", "La clausola opera.\n\nResto a disposizione."),
])
def test_only_a_letter_s_own_parts_go(monkeypatch, text, kept):
    _on(monkeypatch, WT.NO_LETTER_FLAG)
    assert WT.apply(text) == kept


def test_the_rules_lines_each_with_its_switch(monkeypatch):
    _on(monkeypatch, WT.NO_LETTER_FLAG)
    assert WT.rules("") == WT.NO_LETTER_RULE and "non è una lettera" in WT.NO_LETTER_RULE
    _on(monkeypatch, WT.NO_CLIENT_LIST_FLAG)
    assert WT.rules("") == WT.NO_LETTER_RULE                     # no note in the prompt: no client-list line
    assert WT.rules("Chiedere: la data") == WT.NO_LETTER_RULE + WT.NO_CLIENT_LIST_RULE
    assert "al massimo tre" in WT.NO_CLIENT_LIST_RULE and "cambierebbero la conclusione" in WT.NO_CLIENT_LIST_RULE
    src = inspect.getsource(O.write)
    assert "rules59 += writer_tidy.rules(note)" in src and "raw = writer_tidy.apply(raw)" in src


# --- 4. POST_CHECKS_GENTLE ------------------------------------------------------------------------------------------------

RULED = "La clausola opera di diritto (Cass. civ., Sez. II, n. 9999/2021). Il termine decorre dalla diffida."
RULED_BARE = "Come afferma Cass. civ., Sez. II, n. 9999/2021, la clausola opera. Il termine decorre dalla diffida."
OUTSIDE = "La clausola opera di diritto (art. 9100 c.c.). Si applica anche l'art. 9300 c.p.c. al recesso."


def _checks(text, gentle):
    return O.checks(text, ["9100 c.c."], "", None, **({"gentle": True} if gentle else {}))


def test_a_ruling_in_brackets_goes_with_its_brackets_never_a_hole():
    text, log = _checks(RULED, True)
    assert text == "La clausola opera di diritto. Il termine decorre dalla diffida."
    assert log["rulings_stripped"]


def test_a_ruling_outside_brackets_takes_its_whole_sentence():
    text, log = _checks(RULED_BARE, True)
    assert text == "Il termine decorre dalla diffida."
    assert log["ruling_sentence_removed"][0]["gentle"] is True and log["rulings_stripped"]


def test_an_article_outside_the_input_is_kept_and_marked():
    text, log = _checks(OUTSIDE, True)
    assert "Si applica anche l'art. 9300 c.p.c. al recesso. [da verificare]" in text
    assert log["articles_removed"][0]["gentle"] == PG.KEPT
    plain, plain_log = _checks(OUTSIDE, False)
    assert "9300" not in plain and "gentle" not in plain_log["articles_removed"][0]


def test_gentle_only_when_the_separate_writer_wrote(monkeypatch):
    used = {"writer_model": {"used": True, "fell_back": False, "calls": [{"call": "main", "fallback": False}]}}
    assert not PG.applies(used)                                   # switch off
    _on(monkeypatch, PG.FLAG)
    assert PG.applies(used)
    assert not PG.applies({"writer_model": {"used": True, "fell_back": True, "calls": [{"fallback": True}]}})
    assert not PG.applies({"writer_model": {"used": False, "calls": []}}) and not PG.applies({})
    assert '**({"gentle": True} if post_gentle.applies(state) else {})' in inspect.getsource(O.write)


# --- 5. HEADER_CLEAN ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("given, shown", [
    ("difensore di Tizia e Caia", "Tizia e Caia"), ("genitori di Caio", "i genitori di Caio"),
    ("difensore dei genitori di Caio", "i genitori di Caio"), ("avvocato della società Alfa", "la società Alfa"),
    ("Mario Rossi", "Mario Rossi"), ("il lavoratore", "il lavoratore"), ("eredi di Mevio", "gli eredi di Mevio")])
def test_the_client_as_the_header_names_it(monkeypatch, given, shown):
    assert HC.name(given) == given                                  # off: as given
    _on(monkeypatch, HC.FLAG)
    assert HC.name(given) == shown


def test_the_header_with_no_side_gets_the_frame_s_role(monkeypatch):
    monkeypatch.setattr(CS, "enabled", lambda: True)
    monkeypatch.setattr(CS, "_client", lambda st: "genitori di Caio")
    monkeypatch.setattr(CS, "verified", lambda st: None)
    from src.rag import case_frame
    monkeypatch.setattr(case_frame, "bound", lambda st, field, *a: "ricorrente" if field == "ruolo" else None)
    assert CS.header({}) == "Il parere è scritto per genitori di Caio."               # off: as before
    _on(monkeypatch, HC.FLAG)
    assert CS.header({}) == "Il parere è scritto per i genitori di Caio, ricorrente."
    monkeypatch.setattr(case_frame, "bound", lambda st, field, *a: "sconosciuto" if field == "ruolo" else None)
    assert CS.header({}) == "Il parere è scritto per i genitori di Caio."              # no role: as it is


# --- 6. LISTS_SAME_CODE ---------------------------------------------------------------------------------------------------

BODY = "Il reato di maltrattamenti (art. 9200 c.p.) è contestato; la difesa invoca l'art. 9201 c.p."


def test_the_closing_lists_only_the_exact_article_and_code(monkeypatch, logs):
    lines = [("linea_principale", "9200 c.p."), ("linea_subordinata", "9400 c.p.p.")]
    assert LS.enabled() is False
    _on(monkeypatch, LS.FLAG)
    kept_lines, kept_articles = LS.for_closing(lines, ["9201 c.p.", "9200 c.p.p."], BODY, {})
    assert kept_lines == [("linea_principale", "9200 c.p.")] and kept_articles == ["9201 c.p."]
    st = {}
    LS.keep_plan(st, {"outcomes": [{"lead": "9400 c.p.p.", "companions": []}]})
    kept_lines, _ = LS.for_closing(lines, [], BODY, st)
    assert kept_lines == lines                                       # in the plan: kept
    assert [d["where"] for e, d in logs if e == LS.EVENT][0] == "approfondire_linee"


def test_istituti_in_gioco_reads_the_body_without_its_own_section(monkeypatch):
    _on(monkeypatch, LS.FLAG)
    text = ("## Istituti in gioco\nDiritto processuale:\n- Termini (art. 9400 c.p.p.)\n\n## ESITO 1\n" + BODY)
    assert LS.for_opening(text, ["9200 c.p.", "9400 c.p.p."], []) == ["9200 c.p."]
    assert LS.for_opening(text, ["9400 c.p.p."], []) == list(LS.NONE_GIVEN)       # none left: nothing passes
    out, _ = O.istituti_items(text, LS.for_opening(text, ["9200 c.p.", "9400 c.p.p."], []), (O.OPENING_TITLE,))
    assert "9400 c.p.p." not in out.split("## ESITO 1")[0]


def test_the_closing_line_wiring(monkeypatch):
    assert "lists_same_code.for_closing(lines, articles, text, state)" in inspect.getsource(opinion_note.apply)
    assert "lists_same_code.for_opening(text, given" in inspect.getsource(O.write)


# --- 7. RULINGS_QUERY_PER_ARTICLE -----------------------------------------------------------------------------------------

def _rstate():
    return {"records": {"9100 c.c.": {"rubrica": "Clausola risolutiva espressa"},
                        "9101 c.c.": {"rubrica": "Diffida ad adempiere"}},
            "analysis": {"frame": {"central_issue_candidates": [
                {"nome": "risoluzione del contratto per inadempimento", "codice": "c.c."},
                {"nome": "risoluzione per mutuo dissenso", "codice": "c.p."},
                {"nome": "diffida e termine essenziale", "codice": ""}]}}}


def test_each_article_s_query_is_its_rubrica_and_the_frame_issues_that_mention_it():
    q = RI.article_query(_rstate(), "9100 c.c.")
    assert q["rubrica"] == "Clausola risolutiva espressa"
    assert q["issues"] == ["risoluzione del contratto per inadempimento"]     # the c.p. issue: another code
    assert q["text"] == "Clausola risolutiva espressa; risoluzione del contratto per inadempimento"
    assert RI.article_query(_rstate(), "9101 c.c.")["issues"] == ["diffida e termine essenziale"]


def test_on_both_searches_run_on_the_article_s_query_logged(monkeypatch, logs):
    seen = {}

    def meaning(text, k):
        seen.setdefault("meaning", []).append(text)
        return [], []

    def search(query, fetch):
        seen.setdefault("words", []).append(query)
        return []
    args = dict(case="Il caso di Lia Verdi.", search=search, meaning=meaning, read_sections=lambda ids: [],
                call=lambda m, t: {"pronunce": []})
    RI.outcome_job(_rstate(), "9100 c.c.", **args)
    off_meaning = seen["meaning"][-1]
    assert "Clausola risolutiva" not in off_meaning
    _on(monkeypatch, RI.PER_ARTICLE_FLAG)
    one, _ = RI.outcome_job(_rstate(), "9100 c.c.", **args)
    assert seen["meaning"][-1] == "Clausola risolutiva espressa; risoluzione del contratto per inadempimento"
    assert "clausola" in seen["words"][-1] and one["meaning_on"] == "articolo"
    q = [d for e, d in logs if e == RI.QUERY_EVENT]
    assert q == [{"article": "9100 c.c.", "query": seen["meaning"][-1],
                  "issues": ["risoluzione del contratto per inadempimento"]}]


# --- 8. RULINGS_PASSAGE_CHARS ---------------------------------------------------------------------------------------------

PASSAGE = ("La clausola risolutiva espressa attribuisce al contraente il diritto potestativo di risolvere il contratto. "
           "La dichiarazione di volersene avvalere è recettizia e produce l'effetto dal momento in cui giunge "
           "all'altra parte. Il giudice accerta soltanto il presupposto dell'inadempimento indicato.")


def test_unset_the_passage_is_cut_as_before(monkeypatch):
    from src.rag.rulings import principio
    monkeypatch.delenv(RI.PASSAGE_CHARS_SETTING, raising=False)
    assert RI.passage_chars() is None and RI.passage_text(PASSAGE * 3) == principio(PASSAGE * 3)


@pytest.mark.parametrize("raw", ["molti", "0", "-3", " "])
def test_a_bad_setting_is_unset(monkeypatch, raw):
    monkeypatch.setenv(RI.PASSAGE_CHARS_SETTING, raw)
    assert RI.passage_chars() is None


def test_set_the_cap_is_the_setting_cut_at_a_sentence_end(monkeypatch):
    two = PASSAGE.split(" Il giudice")[0]
    monkeypatch.setenv(RI.PASSAGE_CHARS_SETTING, str(len(two) + 20))
    assert RI.passage_text(PASSAGE) == two                          # the third sentence does not fit: cut after two
    monkeypatch.setenv(RI.PASSAGE_CHARS_SETTING, "1200")
    assert RI.passage_text(PASSAGE) == PASSAGE
    monkeypatch.setenv(RI.PASSAGE_CHARS_SETTING, "60")              # no sentence end inside: at a word, with «…»
    assert RI.passage_text(PASSAGE).endswith("…") and len(RI.passage_text(PASSAGE)) <= 60
    assert "passage_text(p['text'])" in inspect.getsource(O.article_block)


# --- 9. NOTE_REASK --------------------------------------------------------------------------------------------------------

LABEL = "9201 c.p."
PLAN = {"outcomes": [{"lead": LABEL, "label": "linea principale", "facts": [], "companions": []}]}
DRAFT = f"## ESITO 1 — linea principale — art. {LABEL}\nL'art. {LABEL} si applica ai fatti.\n"
NOTE = "NOTA DI ORIENTAMENTO: distinguere l'art. 9201 c.p. dall'art. 9202 c.p.; Chiedere: la data del fatto."


def _writer(*drafts):
    seen = []

    def call(messages, max_tokens):
        seen.append(messages[-1].content)
        return drafts[len(seen) - 1]
    return seen, call


def _messages():
    return [SystemMessage(content="s"), HumanMessage(content="Scrivi.")]


def test_a_note_article_never_mentioned_makes_the_single_reask(logs):
    seen, call = _writer(DRAFT + "L'art. 9202 c.p. non rileva perché manca la violenza.")
    out = WP.run_check(PLAN, DRAFT, _messages(), 100, call, note=NOTE)
    assert len(seen) == 1 and NR.REASK_LINE.format(article="9202 c.p.") in seen[0]
    assert seen[0].startswith("Scrivi.\n\nScrivi di nuovo il parere intero")
    assert out["note_missing_first"] == ["9202 c.p."] and out["note_missing"] == []
    assert [d for e, d in logs if e == NR.EVENT] == [{"articles": ["9202 c.p."], "reasked": True,
                                                      "still_missing": []}]


def test_the_note_line_joins_an_existing_reask_and_no_second_one(logs):
    plan = {"outcomes": PLAN["outcomes"] + [{"lead": "9202 c.p.", "label": "linea subordinata", "facts": [],
                                             "companions": []}]}
    seen, call = _writer(DRAFT)
    out = WP.run_check(plan, DRAFT, _messages(), 100, call, note=NOTE + " Si veda anche l'art. 9203 c.p.")
    assert len(seen) == 1 and "manca la sezione per" in seen[0] and "richiama l'art. 9203 c.p." in seen[0]
    assert "richiama l'art. 9202 c.p." in seen[0] and out["note_missing"] == ["9202 c.p.", "9203 c.p."]


def test_no_note_or_every_article_mentioned_asks_nothing(logs):
    seen, call = _writer()
    out = WP.run_check(PLAN, DRAFT, _messages(), 100, call)
    assert out["reasked"] is False and "note_missing" not in out and seen == []
    out = WP.run_check(PLAN, DRAFT + "L'art. 9202 c.p. non rileva.", _messages(), 100, call, note=NOTE)
    assert out["reasked"] is False and out["note_missing"] == [] and not [e for e, _ in logs if e == NR.EVENT]
    assert '**({"note": note} if note_reask.enabled() and note else {})' in inspect.getsource(O.write)


def test_every_new_string_has_its_copy_row():
    rows = (ROOT / "scripts" / "copy_export.py").read_text(encoding="utf-8")
    for mod, name in (("client_stance", "NEUTRAL_LINE"), ("writer_tidy", "NO_LETTER_RULE"),
                      ("writer_tidy", "NO_CLIENT_LIST_RULE"), ("header_clean", "HEADER_ROLE"),
                      ("note_reask", "REASK_LINE"), ("note_reask", "REASK_ALONE")):
        assert f'("{mod}", "{name}"' in rows
