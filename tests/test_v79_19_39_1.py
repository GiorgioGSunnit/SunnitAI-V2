"""79.19.39.1 (Flav, 7 Dec 2026) -- on 79.19.39 (460d398):

  best of two  WRITER_BEST_OF_TWO (default on): the writer's call made twice at once on the same messages; each draft
               through the same checks, scored (articles_removed, rulings_ungrounded, references_removed, rito_removed,
               procedibilita_removed, repetition_removed, pena_flagged, terms_flagged); the lower total kept, a tie the
               first; logged writer_pick.
  scope        OPINION_SCOPE (default on): full / limited / none after the checks, from the answer's own signals
               (opinion_scope.reasons); limited -- the sections on verified lines kept, the rest one block
               «Verificato con le fonti disponibili» / «Non verificabile», the title «Parere legale (limitato) per …»;
               none -- the framing, the articles found, «Un parere completo richiede: …». data/opinion_scope.json.

Every text below is this file's own: the articles in the shape of the law, the case sentences invented. No model, no
graph.
"""

import os
import sys
import threading
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from src.rag import ai_chat  # noqa: E402
from src.rag import opinion_scope as S  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import procedural_facts as P  # noqa: E402

ART_1453 = ("Nei contratti con prestazioni corrispettive, quando uno dei contraenti non adempie le sue obbligazioni, "
            "l'altro può a sua scelta chiedere l'adempimento o la risoluzione del contratto.")
ART_1455 = "Il contratto non si può risolvere se l'inadempimento di una delle parti ha scarsa importanza."
ROWS = [{"_article": ("1453", "c.c."), "s": {"plain_text": ART_1453, "titolo_articolo": "Risolubilità del contratto"}},
        {"_article": ("1455", "c.c."), "s": {"plain_text": ART_1455, "titolo_articolo": "Importanza dell'inadempimento"}}]
CASE = ("Mario Rossi ha venduto una partita di legname a Caio, che non ha pagato il prezzo. Mario chiede come "
        "ottenere la risoluzione del contratto per inadempimento.")
CLEAN = ("**Parere legale per Mario Rossi**\n\n**1. Qualificazione**\n\nIl contratto è una vendita; l'inadempimento "
         "di Caio rileva ai sensi dell'art. 1453 c.c.\n\n**2. Linea principale**\n\nMario può chiedere la risoluzione "
         "(art. 1453 c.c.), purché l'inadempimento non abbia scarsa importanza (art. 1455 c.c.).\n\n**3. Rischi**\n\n"
         "Caio potrebbe sostenere di aver pagato in parte.")
DIRTY = CLEAN + "\n\nSi aggiunga l'art. 2043 c.c. per il danno."          # an article outside the material: removed


def _state(fit="si", fit_state="verified", **extra):
    return {"records": {"1453 c.c.": {"grade": 3, "rubrica": "Risolubilità del contratto"},
                        "1455 c.c.": {"grade": 3, "rubrica": "Importanza dell'inadempimento"}},
            "client": {"name": "Mario Rossi"},
            "posture": {"role": "attore", "rito": "civile"},
            "frame": {"parti": [{"nome": "Mario Rossi", "lato": "cliente"}, {"nome": "Caio", "lato": "controparte"}]},
            "applicability": {"verdicts": {"1453 c.c.": {"fit": fit, "state": fit_state}}}, **extra}


def _verified(lead="1453 c.c.", sub=None, **extra):
    a = {"linea_principale": {"articolo": lead, "stato": "verificata"} if lead else {"articolo": None},
         "linea_subordinata": {"articolo": sub, "stato": "verificata"} if sub else None}
    return {"status": "ok", "analysis": {**a, **extra.pop("analysis", {})},
            "rubriche": {"1453 c.c.": "Risolubilità del contratto", "1455 c.c.": "Importanza dell'inadempimento"},
            **extra}


class _Calls:
    """A writer stand-in: the replies in order of arrival (thread-safe), each call's messages kept."""

    def __init__(self, *replies):
        self.replies, self.messages, self.lock = list(replies), [], threading.Lock()

    def __call__(self, messages, max_tokens):
        with self.lock:
            self.messages.append(messages)
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def no_scope(monkeypatch):
    monkeypatch.setenv("OPINION_SCOPE", "false")


# --- best of two ------------------------------------------------------------------------------------------------------

def test_two_calls_on_the_same_messages_and_the_lower_score_is_kept(no_scope):
    calls = _Calls(DIRTY, CLEAN)
    out = O.write(_state(), _verified(), ROWS, CASE, "", call=calls)
    assert len(calls.messages) == 2 and calls.messages[0] == calls.messages[1]       # identical material
    pick = out["writer_pick"]
    assert sorted(d["score"] for d in pick["drafts"]) == [0, 1]
    assert pick["drafts"][pick["picked"]]["score"] == 0 and not pick["tie"] and not pick["same"]
    assert "2043" not in out["text"] and out["checks"]["articles_removed"] == []
    assert out["raw"] == CLEAN
    dirty = next(d for d in pick["drafts"] if d["score"] == 1)
    assert dirty["counts"]["articles_removed"] == 1 and sum(dirty["counts"].values()) == 1


def test_a_tie_keeps_the_first_and_two_identical_replies_say_so(no_scope):
    out = O.write(_state(), _verified(), ROWS, CASE, "", call=_Calls(CLEAN))
    assert out["writer_pick"]["picked"] == 0 and out["writer_pick"]["tie"] and out["writer_pick"]["same"]


def test_a_failed_draft_is_never_kept_while_the_other_has_text(no_scope):
    out = O.write(_state(), _verified(), ROWS, CASE, "", call=_Calls(RuntimeError("down"), CLEAN))
    pick = out["writer_pick"]
    assert out["text"] and out["error"] == "" and pick["drafts"][pick["picked"]]["error"] == ""
    assert [d["score"] for d in pick["drafts"]].count(None) == 1
    out = O.write(_state(), _verified(), ROWS, CASE, "", call=_Calls(RuntimeError("down")))
    assert out["text"] == "" and out["error"].startswith("RuntimeError")


def test_the_score_counts_every_key_the_brief_names():
    log = {k: [{}] for k in O.SCORE_KEYS}
    log["terms_unknown"] = [{}, {}]             # logged only, never printed: not scored
    assert O.draft_score(log) == (8, {k: 1 for k in O.SCORE_KEYS})
    assert set(O.SCORE_KEYS) == {"articles_removed", "rulings_ungrounded", "references_removed", "rito_removed",
                                 "procedibilita_removed", "repetition_removed", "pena_flagged", "terms_flagged"}


def test_off_one_call_and_no_pick(monkeypatch, no_scope):
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")
    calls = _Calls(CLEAN)
    out = O.write(_state(), _verified(), ROWS, CASE, "", call=calls)
    assert len(calls.messages) == 1 and "writer_pick" not in out and out["text"]


def test_a_reply_cut_at_its_token_limit_is_marked_on_its_own_draft(no_scope):
    def call(messages, max_tokens):
        ai_chat.last_reply.finish_reason = "length"
        return CLEAN
    out = O.write(_state(), _verified(), ROWS, CASE, "", call=call)
    assert out["cut"] is True and all(d["cut"] for d in out["writer_pick"]["drafts"])
    out = O.write(_state(), _verified(), ROWS, CASE, "", call=_Calls(CLEAN))
    assert out["cut"] is False


# --- the scope: full ------------------------------------------------------------------------------------------------

def _out(text=CLEAN, **extra):
    return {"text": text, "error": "", "cut": False, "line_rulings_given": {"1453 c.c.": ["Cass. civ., n. 1/2025"]},
            "texts": [{"label": "1453 c.c.", "rubrica": "Risolubilità del contratto"},
                      {"label": "1455 c.c.", "rubrica": "Importanza dell'inadempimento"}], **extra}


def test_full_when_no_reason_stands_and_the_text_is_left_alone():
    out = _out()
    log = S.apply(_state(), _verified(), out, CASE)
    assert log["scope"] == S.FULL and log["reasons"] == [] and out["text"] == CLEAN
    assert "text_before_scope" not in out


def test_the_flag_off_leaves_the_writer_s_text(monkeypatch):
    monkeypatch.setenv("OPINION_SCOPE", "false")
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")
    out = O.write(_state(fit="no"), _verified(), ROWS, CASE, "", call=_Calls(CLEAN))
    assert "opinion_scope" not in out and out["text"].startswith("**Parere legale per Mario Rossi**")


# --- the reasons, one by one ------------------------------------------------------------------------------------------

def _codes(state=None, verified=None, out=None, case=CASE):
    found, _ = S.reasons(state if state is not None else _state(), verified if verified is not None else _verified(),
                         out if out is not None else _out(), case)
    return [r["code"] for r in found]


def test_the_lead_from_a_fallback_or_with_a_fit_no_or_unverified():
    assert _codes(verified=_verified(analysis={"fallback_skipped_reason": "line_step_fallback"})) == ["lead_fallback"]
    assert _codes(verified={**_verified(), "status": "timeout"}) == ["lead_fallback", "step_failed"]
    rubrica = _verified(analysis={"linea_principale": {"articolo": "1453 c.c.", "stato": "rubrica_del_quadro"}})
    assert _codes(verified=rubrica) == ["lead_fallback"]
    claim = _verified(analysis={"linea_principale": {"articolo": "1453 c.c.", "stato": "rubrica_del_quadro",
                                                     "regola": "institution_claim"}})
    assert _codes(verified=claim) == []                 # the old step's claim leading: no fallback
    assert _codes(state=_state(fit="no")) == ["lead_fit_no"]
    assert _codes(state=_state(fit="si", fit_state="unverified")) == ["lead_unverified"]
    assert _codes(state=_state(applicability={})) == ["lead_unverified"]          # never judged
    assert _codes(state=_state(fit="dipende")) == []                               # a verified «dipende» stands
    assert _codes(verified=_verified(lead=None), out=_out(line_rulings_given={})) == ["no_lead"]
    found, _ = S.reasons(_state(fit="no"), _verified(), _out(), CASE)
    assert found[0]["text"] == ("secondo il giudizio di applicabilità, l'art. 1453 c.c. (Risolubilità del contratto) "
                                "non si adatta ai fatti del caso") and found[0]["label"] == "1453 c.c."


def test_a_law_the_case_names_that_the_corpus_does_not_hold():
    case = CASE + " Il contratto richiama la legge 431/1998 e la legge 104/1992."
    found, _ = S.reasons(_state(), _verified(), _out(), case)
    assert [(r["code"], r.get("law")) for r in found] == [("law_absent", "legge 104/1992")]
    assert found[0]["text"] == "legge 104/1992, citata nel caso, non è tra le fonti disponibili"
    assert S.laws_absent("la L. 69/2019 e il d.lgs. 81/2015") == []
    assert S.laws_absent("la legge n. 9999") == ["legge n. 9999"]       # no year, no expected law of that number


def test_no_claim_and_no_map_row_for_the_matter():
    plain = "Mario Rossi ha prestato una bicicletta a Caio, che non la restituisce."
    assert _codes(case=plain) == ["no_claim_no_map"]
    claimed = _verified(analysis={"institution_claim": {"istituto": "comodato", "articles": ["1803 c.c."]}})
    assert _codes(verified=claimed, case=plain) == []
    assert S.mapped(CASE, _verified()) != []            # «inadempimento»: a row of the matter map
    assert S.mapped(CASE, _verified(frame_matters=[{"matter": "penale"}])) == []     # of another matter: no row


def test_the_step_cut_the_writer_failed_or_cut():
    assert _codes(state=_state(analysis_step={"line_step": {"truncated": True}})) == ["step_cut"]
    found, _ = S.reasons(_state(analysis_step={"line_step": {"truncated": True}}), _verified(), _out(), CASE)
    assert found[0]["where"] == S.LOG        # 8 Dec (row 197): logged; the opinion is not limited for it
    assert _codes(out=_out(cut=True)) == ["writer_cut"]
    assert _codes(out=_out(text="", error="RuntimeError: down")) == ["writer_failed"]


def test_more_marks_than_the_threshold():
    four = CLEAN + (" " + S.VERIFY_MARK) * 4
    assert S.marks_max() == 4 and _codes(out=_out(text=four)) == []
    found, _ = S.reasons(_state(), _verified(), _out(text=four + " " + S.VERIFY_MARK), CASE)
    assert [r["code"] for r in found] == ["marks"] and found[0]["count"] == 5
    assert found[0]["text"] == "5 passaggi del parere restano da verificare"


def _offence(reading):
    return {"640": {"rubrica": "Truffa", "shown": True,
                    "facts": {"procedibilita": True, "querela": True, "ufficio_esito": P.DA_PROVARE,
                              "ufficio_condizioni": [{"text": "se il fatto è commesso a danno dello Stato",
                                                      "reading": reading}]}}}


def test_an_open_procedibility_line_is_for_section_5_and_leaves_the_opinion_whole():
    state = _state(offence_procedure=_offence(P.DA_PROVARE))
    found, _ = S.reasons(state, _verified(), _out(), CASE)
    assert [(r["code"], r["where"], r["text"]) for r in found] == [
        ("procedibility_open", S.PROCEDURE,
         "la procedibilità del reato dell'art. 640 c.p. (Truffa) dipende da fatti da verificare")]
    out = _out()
    log = S.apply(state, _verified(), out, CASE)
    assert log["scope"] == S.FULL and out["text"] == CLEAN and log["notes"] == {S.SOURCES: []}
    assert _codes(state=_state(offence_procedure=_offence(P.NOT_SHOWN))) == []        # «salvo i casi»: closed
    hidden = _offence(P.DA_PROVARE)
    hidden["640"]["shown"] = False                          # §5 prints no procedibilità: none read
    assert _codes(state=_state(offence_procedure=hidden)) == []


def test_no_ruling_on_any_line_is_a_note_line_in_the_sources():
    found, _ = S.reasons(_state(), _verified(sub="1455 c.c."), _out(line_rulings_given={}), CASE)
    assert [(r["code"], r["where"]) for r in found] == [("no_line_rulings", S.SOURCES)]
    assert found[0]["text"] == ("nessuna pronuncia tra le fonti riguarda le linee del parere (art. 1453 c.c. "
                                "(Risolubilità del contratto), art. 1455 c.c. (Importanza dell'inadempimento))")
    out = _out(line_rulings_given={})
    log = S.apply(_state(), _verified(), out, CASE)
    note = ("Nota: nessuna pronuncia tra le fonti riguarda la linea del parere (art. 1453 c.c. (Risolubilità del "
            "contratto)).")
    assert log["scope"] == S.FULL and out["text"] == CLEAN and log["notes"] == {S.SOURCES: [note]}
    answer = "Prosa.\n\n**Altre pronunce**\n\n- Cass. civ., n. 1/2025.\n\nCorpus giurisprudenziale disponibile: Cassazione 2025."
    assert S.with_notes(answer, log) == ("Prosa.\n\n**Altre pronunce**\n\n- Cass. civ., n. 1/2025.\n\n" + note
                                         + "\n\nCorpus giurisprudenziale disponibile: Cassazione 2025.")
    assert S.with_notes(S.with_notes(answer, log), log) == S.with_notes(answer, log)        # once
    assert S.with_notes("Prosa.", log) == "Prosa.\n\n**Pronunce sulle norme applicate**\n\n" + note
    assert S.with_notes("Prosa.", {"notes": {}}) == "Prosa."


def test_the_marks_are_logged_only_and_no_claim_no_map_counts_only_beside_an_unverified_lead():
    many = _out(text=CLEAN + (" " + S.VERIFY_MARK) * 5)
    log = S.apply(_state(), _verified(), many, CASE)
    assert log["scope"] == S.FULL and [(r["code"], r["where"]) for r in log["reasons"]] == [("marks", S.LOG)]
    plain = "Mario Rossi ha prestato una bicicletta a Caio, che non la restituisce."
    found, _ = S.reasons(_state(), _verified(), _out(), plain)
    assert [(r["code"], r["where"]) for r in found] == [("no_claim_no_map", S.LOG)]
    found, _ = S.reasons(_state(fit="no"), _verified(), _out(), plain)
    assert [(r["code"], r["where"]) for r in found] == [("lead_fit_no", S.OPINION), ("no_claim_no_map", S.OPINION)]


# --- limited ----------------------------------------------------------------------------------------------------------

def test_with_the_lead_standing_every_section_stays_and_the_block_closes_the_opinion():
    text = CLEAN + "\n\n**4. Risposte**\n\nSì.\n\n**5. Conclusione**\n\nAgire."
    out = _out(text=text, cut=True)
    log = S.apply(_state(), _verified(), out, CASE)
    assert log["scope"] == S.LIMITED and log["replaced"] == []
    assert log["kept"] == ["**1. Qualificazione**", "**2. Linea principale**", "**3. Rischi**", "**4. Risposte**",
                           "**5. Conclusione**"]
    assert out["text"].startswith("**Parere legale (limitato) per Mario Rossi**\n\n**1. Qualificazione**")
    assert "Caio potrebbe sostenere" in out["text"] and "Parere legale per Mario Rossi" not in out["text"]
    assert out["text"].endswith(
        "**Verificato con le fonti disponibili**\n\n- Art. 1453 c.c. (Risolubilità del contratto): linea principale, "
        "verificata sui fatti del caso; pronunce sulla linea tra le fonti: 1.\n\n**Non verificabile**\n\n"
        "- L'analisi non ha potuto essere completata con le fonti disponibili.")     # row 197 (addendum)
    assert out["text_before_scope"] == text


def test_only_a_section_arguing_the_unverified_lead_goes():
    text = ("**1. Qualificazione**\n\nLa vendita rileva ai sensi dell'art. 1453 c.c. e dell'art. 1455 c.c.\n\n"
            "**2. Linea subordinata**\n\nL'inadempimento è grave (art. 1455 c.c.).\n\n**3. Rischi**\n\nCaio può opporsi.")
    out = _out(text=text)
    log = S.apply(_state(fit="no"), _verified(sub="1455 c.c."), out, CASE)
    assert log["scope"] == S.LIMITED and log["lines"] == {"ok": ["1455 c.c."], "bad": ["1453 c.c."]}
    assert log["replaced"] == ["**1. Qualificazione**"]
    assert log["kept"] == ["**2. Linea subordinata**", "**3. Rischi**"]
    assert out["text"].startswith("**Parere legale (limitato) per Mario Rossi**\n\n**Verificato con le fonti")
    assert "- Art. 1455 c.c. (Importanza dell'inadempimento): linea subordinata, verificata" in out["text"]
    assert ("**Non verificabile**\n\n- Secondo il giudizio di applicabilità, l'art. 1453 c.c. (Risolubilità del "
            "contratto) non si adatta ai fatti del caso.") in out["text"]


def test_a_section_arguing_a_law_the_corpus_does_not_hold_goes():
    case = CASE + " Il contratto richiama la legge 104/1992."
    text = ("**1. Linea**\n\nLa risoluzione (art. 1453 c.c.).\n\n**2. Agevolazioni**\n\nSpettano i permessi della "
            "legge n. 104 del 1992.\n\n**3. Rischi**\n\nNessuno.")
    out = _out(text=text)
    log = S.apply(_state(), _verified(), out, case)
    assert [r["code"] for r in log["reasons"]] == ["law_absent"] and log["scope"] == S.LIMITED
    assert log["replaced"] == ["**2. Agevolazioni**"] and log["kept"] == ["**1. Linea**", "**3. Rischi**"]
    assert S.cites_law("la l. 104/92", [("104", "1992")]) and not S.cites_law("la legge 104/2001", [("104", "1992")])


def test_the_export_keeps_the_limited_title():
    from src.chatbot import opinion_export
    out = _out(cut=True)
    S.apply(_state(), _verified(), out, CASE)
    assert out["text"].startswith("**Parere legale (limitato)")
    assert opinion_export.with_title(out["text"], "Mario Rossi") == out["text"]


# --- none ---------------------------------------------------------------------------------------------------------------

def test_none_the_framing_the_articles_found_and_what_a_full_opinion_needs():
    out = _out(line_rulings_given={})
    log = S.apply(_state(fit="si", fit_state="unverified"), _verified(), out, CASE)
    assert log["scope"] == S.NONE
    assert out["text"] == (
        "**Parere legale (limitato) per Mario Rossi**\n\n**Inquadramento**\n\n"
        "Assistito: Mario Rossi; posizione: attore; materia: civile.\nControparte: Caio.\n\n"
        "**Articoli individuati**\n\n"
        "- Art. 1453 c.c. (Risolubilità del contratto): linea principale, non verificata sui fatti del caso.\n"
        "- Art. 1455 c.c. (Importanza dell'inadempimento).\n\n"
        "**Un parere completo richiede:**\n\n"
        "- La verifica dell'art. 1453 c.c. (Risolubilità del contratto) sui fatti del caso.")
    assert log["notes"][S.SOURCES]                          # the sources' note stays a note


def test_a_failed_writer_gives_the_none_answer_not_an_empty_text():
    out = O.write(_state(), _verified(), ROWS, CASE, "", call=_Calls(RuntimeError("down")))
    assert out["opinion_scope"]["scope"] == S.NONE and out["error"].startswith("RuntimeError")
    assert [r["code"] for r in out["opinion_scope"]["reasons"]][:1] == ["writer_failed"]
    assert out["text"].startswith("**Parere legale (limitato) per Mario Rossi**")
    assert out["text"].endswith("**Un parere completo richiede:**\n\n- La stesura del parere.")


def test_the_written_opinion_goes_through_the_scope(monkeypatch):
    out = O.write(_state(), _verified(), ROWS, CASE, "", call=_Calls(DIRTY, CLEAN))
    assert out["opinion_scope"]["scope"] == S.FULL and out["text"].startswith("**Parere legale per Mario Rossi**")
    assert out["opinion_scope"]["notes"][S.SOURCES][0].startswith("Nota: nessuna pronuncia")    # the material had none
    out = O.write(_state(fit="no"), _verified(sub="1455 c.c."), ROWS, CASE, "", call=_Calls(CLEAN))
    assert out["opinion_scope"]["scope"] == S.LIMITED
    assert out["text"].startswith("**Parere legale (limitato) per Mario Rossi**")
    assert out["text_before_scope"].startswith("**Parere legale per Mario Rossi**")


def test_the_data_holds_every_reason_s_two_lines_and_its_place():
    data = S.data()
    assert data["marks_max"] == 4 and data["notes"]["sources"] == "Nota: {text}."
    where = {"lead_fallback": S.OPINION, "no_lead": S.OPINION, "lead_fit_no": S.OPINION, "lead_unverified": S.OPINION,
             "law_absent": S.OPINION, "no_claim_no_map": S.OPINION, "step_failed": S.OPINION, "step_cut": S.LOG,
             "writer_failed": S.OPINION, "writer_cut": S.OPINION, "marks": S.LOG, "procedibility_open": S.PROCEDURE,
             "no_line_rulings": S.SOURCES}
    for code, place in where.items():
        spec = data["reasons"][code]
        assert spec["text"] and spec["needs"] and spec["where"] == place, code
    assert data["reasons"]["no_claim_no_map"]["only_with_lead"] is True


# --- the second draft's temperature -------------------------------------------------------------------------------------

def test_the_second_draft_goes_at_temperature_0_4_the_first_as_before(no_scope):
    seen, lock = [], threading.Lock()

    def call(messages, max_tokens):
        with lock:
            seen.append(O.draft_temperature())
        return CLEAN
    out = O.write(_state(), _verified(), ROWS, CASE, "", call=call)
    assert sorted(seen, key=str) == [0.4, None] and O.SECOND_DRAFT_TEMPERATURE == 0.4
    assert [d["temperature"] for d in out["writer_pick"]["drafts"]] == [None, 0.4]
    assert O.draft_temperature() is None                    # reset on this thread


def test_the_default_call_sends_the_second_draft_s_temperature_with_the_seed(monkeypatch):
    from src.rag import defensive_generation as dg
    from src.rag import deterministic_calls
    sent, lock = [], threading.Lock()

    def chat(messages, max_tokens=None, **kwargs):
        with lock:
            sent.append(kwargs)
        return CLEAN
    monkeypatch.setattr(dg, "_call_chat", chat)
    O.writer_drafts(None, [], 2)
    got = sorted((k["temperature"], k.get("seed")) for k in sent)
    assert got == [(0, deterministic_calls.SEED), (0.4, deterministic_calls.SEED)]
    monkeypatch.setenv("DETERMINISTIC_CALLS", "false")
    sent.clear()
    O.writer_drafts(None, [], 2)
    assert sorted(str(k.get("temperature")) for k in sent) == ["0.4", "None"]


# --- the flow: an opinion the checks left empty prints the none answer, not the page ----------------------------------

def test_in_the_flow_a_writer_left_without_prose_prints_the_none_answer(monkeypatch, tmp_path):
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import _fixture_79_15_0 as H  # noqa: E402
    import test_v79_19_9 as N  # noqa: E402
    monkeypatch.setattr(O, "_default_call", lambda messages, max_tokens: "Si applica l'art. 2043 c.c.")
    run = H.run(monkeypatch, tmp_path, N._case(CASE_ID="v7919391_none", ENV={"OPINION_WRITER": "true"}))
    op = run["state"]["opinion_writer"]
    assert op["text_before_scope"] == "" and op["opinion_scope"]["scope"] == S.NONE
    assert op["writer_pick"]["drafts"][0]["counts"]["articles_removed"] == 1
    assert run["answer"].startswith("**Parere legale (limitato)") and "**Un parere completo richiede:**" in run["answer"]
    assert "**5. Profili processuali e termini**" in run["answer"]          # the code-made section follows, as always
    assert [e for e, _, _ in run["events"] if e == "interactive_opinion_page_skipped"]
    logged = next(x for e, x, _ in run["events"] if e == "interactive_opinion_writer")
    assert logged["opinion_scope"]["scope"] == S.NONE and logged["writer_pick"]["same"]
    for note in op["opinion_scope"]["notes"][S.SOURCES]:                    # a sources note, in the answer once
        assert run["answer"].count(note) == 1


def test_a_special_law_line_is_on_its_section_by_its_citation_too():
    label = "3 Disciplina Organica dei Contratti di Lavoro 2026"
    for written in ("art. 3 d.lgs. 81/2015", "l'articolo 3 del d.lgs. n. 81/2015", "art. 3 Disciplina Organica dei "
                    "Contratti di Lavoro", "art. 3 del codice dei contratti di lavoro"):
        assert S.cites_line(written, label), written
    for written in ("art. 3 c.c.", "art. 30 d.lgs. 81/2015", "art. 3 d.lgs. 206/2005", "art. 3-bis d.lgs. 81/2015"):
        assert not S.cites_line(written, label), written
    assert S.cites_line("ai sensi dell'art. 1453 c.c.", "1453 c.c.") and not S.cites_line("art. 1453 c.p.", "1453 c.c.")
    assert S.cites_line("art. 133 Codice del Consumo", "133 Codice del Consumo 2026")
    text = "**1. Mansioni**\n\nIl mutamento di mansioni è regolato dall'art. 3 d.lgs. 81/2015.\n\n**2. Rischi**\n\nNessuno."
    _, kept, replaced = S.limited_text(text, {"ok": [], "bad": [label]}, [], "", {}, {label: "principale"})
    assert replaced == ["**1. Mansioni**"] and kept == ["**2. Rischi**"]


def test_sections_headed_with_hashes_and_their_numbered_sub_questions():
    text = ("**Parere legale per Mario Rossi**\n\n### **1. Qualificazione**\n\nVendita (art. 1453 c.c.).\n\n"
            "### **2. Risposte**\n\n#### **1. Quali rimedi?**\n\nLa risoluzione (art. 1455 c.c.).\n\n"
            "#### **2. Contro chi?**\n\nContro Caio (art. 1453 c.c.).\n\n### **3. Rischi**\n\nNessuno.")
    assert [h for h, _ in S.units(S.split_title(text)[1])] == ["### **1. Qualificazione**", "### **2. Risposte**",
                                                               "### **3. Rischi**"]
    out = _out(text=text)
    log = S.apply(_state(fit="no"), _verified(sub="1455 c.c."), out, CASE)
    assert log["replaced"] == ["### **1. Qualificazione**", "### **2. Risposte**"] and log["kept"] == ["### **3. Rischi**"]
    assert "#### **2. Contro chi?**" not in out["text"]          # the sub-question went with its section
    assert [h for h, _ in S.units("Testo senza titoli.\n\n1. un elenco\n2. numerato")] == [""]


def test_the_opening_before_the_first_section_stays_and_a_text_without_sections_is_one_section():
    text = ("**Parere legale per Mario Rossi**\n\n**Data di riferimento: 7 dicembre 2026**\n\n"
            "**1. Linea**\n\nLa risoluzione (art. 1453 c.c.).\n\n**2. Rischi**\n\nNessuno.")
    out = _out(text=text)
    log = S.apply(_state(fit="no"), _verified(sub="1455 c.c."), out, CASE)
    assert log["kept"] == ["(testo iniziale)", "**2. Rischi**"] and log["replaced"] == ["**1. Linea**"]
    assert "**Data di riferimento: 7 dicembre 2026**" in out["text"]
    out = _out(text="Mario può agire (art. 1453 c.c.).\n\nCaio potrebbe opporsi.")
    log = S.apply(_state(fit="no"), _verified(sub="1455 c.c."), out, CASE)     # no section, the lead argued: replaced
    assert log["replaced"] == ["(testo iniziale)"] and "Mario può agire" not in out["text"]
