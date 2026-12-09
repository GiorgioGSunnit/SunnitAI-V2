"""79.19.40.5 (Flav, 9 Dec 2026) -- on c64e032:

  1  One side per conversation: read from the frame at the first turn (interactive_flow.opinion_answer,
     followup.settle_side) and kept with the session (state["conversation_side"]); every follow-up kind -- a line, a
     question, the proof -- receives it in its material («PARTE ASSISTITA»); a side a message states replaces it.
  2  By code: imputato / persona offesa only on a penal view, attore / convenuto only on a civil one (followup.SIDE_VIEW,
     followup.views); a side that does not fit is unknown.
  3  Unknown side: any follow-up asks which party is assisted before writing, once per conversation.
  4  OPINION_NOTE: the top note names the party the opinion is written for (data/opinion_note.json «party»).
  5  Carried from 4747491 with its tests: row 192 -- a precluded rito's sentence removed where it opened its paragraph.
  6  An accused's proof turn on three kept lines: each line reaches the writer -- one without a text, one whose open
     elements are «contestato».

Invented articles (901-912 c.c., 951-953 c.p.), sentences and replies only; no model, no graph.
"""
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from src.rag import followup as F  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import lawyer_method as M  # noqa: E402
from src.rag import opinion_note as N  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from test_v79_19_40_followup import RENDERED, T901, T903, _no_call, _state, _texts, _writer  # noqa: E402


def _session(role="", matters=None):
    s = _state()
    if matters is not None:
        s["frame_matters"] = matters
    F.build(s, _texts(), RENDERED)
    F.settle_side(s, lambda st: role)
    return s


def _human(seen, n=0):
    return seen[n][0][1].content


# --- item 2: the view, by code ------------------------------------------------------------------------------------------------

def test_the_view_is_the_frame_s_matters_else_the_lines_else_the_posture():
    s = _state()
    assert F.views(s) == ["civile"]                                     # the lines: 901, 902 c.c.
    s["frame_matters"] = [{"matter": "penale", "charge": "951 c.p."}, {"matter": "civile", "pretesa": "danni"}]
    assert F.views(s) == ["penale", "civile"]
    s["frame_matters"] = [{"matter": "lavoro"}]
    assert F.views(s) == ["civile"]                                     # any matter but the penal one is civil
    s["frame_matters"] = []
    s["analysis_step"]["analysis"]["linea_principale"] = {"articolo": "951 c.p."}
    s["analysis_step"]["analysis"]["linee_subordinate"] = []
    s["analysis_step"]["analysis"]["linea_subordinata"] = None
    assert F.views(s) == ["penale"]
    assert F.views({"posture": {"family": "penale"}}) == ["penale"] and F.views({}) == []


def test_a_side_fits_only_its_own_view():
    assert F.SIDE_VIEW == {"imputato": "penale", "persona_offesa": "penale", "attore": "civile", "convenuto": "civile",
                           "ricorrente": "amministrativo", "resistente": "amministrativo"}       # 79.19.40.6 (item 2)
    assert F.fits("imputato", ["penale"]) and F.fits("persona_offesa", ["penale", "civile"])
    assert not F.fits("imputato", ["civile"]) and not F.fits("attore", ["penale"])
    assert F.fits("attore", ["penale", "civile"]) and F.fits("convenuto", [])      # no view known: nothing contradicts
    assert not F.fits("sconosciuto", []) and not F.fits("", ["civile"])


def test_a_frame_side_that_does_not_fit_the_view_is_unknown(monkeypatch):
    events = []
    monkeypatch.setattr(F, "_log", lambda event, data: events.append((event, dict(data))))
    s = _session("imputato")                                            # civil lines
    assert {k: s[F.SIDE_KEY][k] for k in ("role", "source", "frame", "unfit", "views", "asked")} == {
        "role": "", "source": "frame", "frame": "imputato", "unfit": "imputato", "views": ["civile"], "asked": False}
    assert events[-1][0] == "conversation_side" and events[-1][1]["event"] == "read"
    penal = _session("attore", [{"matter": "penale"}])
    assert penal[F.SIDE_KEY]["role"] == "" and penal[F.SIDE_KEY]["unfit"] == "attore"
    assert _session("persona_offesa", [{"matter": "penale"}])[F.SIDE_KEY]["role"] == "persona_offesa"


# --- item 1: one side per conversation, in every kind's material ---------------------------------------------------------------

def test_the_side_is_read_once_and_kept_with_the_session():
    s = _session("attore")
    reads = []
    assert F.settle_side(s, lambda st: reads.append(1) or "convenuto")["role"] == "attore" and reads == []
    call, _ = _writer("Risposta (art. 903 c.c.).")
    got = F.turn("Approfondisci l'art. 903 c.c.", s, select_call=_no_call, write_call=call,
                 side=lambda st: reads.append(1) or "convenuto")
    assert reads == [] and got["log"]["side"] == "attore" and got["log"]["side_source"] == "frame"


def test_the_first_turn_reads_the_side_from_the_frame_with_either_flag(monkeypatch):
    s = _state()
    s["opinion_writer"]["text"] = "La fornitura è difforme (art. 901 c.c.)."
    monkeypatch.setattr(flow, "step_aside_answer", lambda state, draft, rows, case, rendered: draft)
    monkeypatch.setattr(flow, "followup_side", lambda st: "attore")
    plain = dict(s)
    flow.opinion_answer(plain, "", [], "", "")
    assert F.SIDE_KEY not in plain                                      # both flags off: nothing read
    monkeypatch.setenv(F.FLAG, "true")
    on = dict(s)
    flow.opinion_answer(on, "", [], "", "")
    assert on[F.SIDE_KEY]["role"] == "attore" and on[F.SIDE_KEY]["source"] == "frame"


def test_every_kind_receives_the_side_in_its_material_and_the_untied_article_none():
    s = _session("attore")
    # a line
    call, seen = _writer("La difformità risulta dalla consegna (art. 901 c.c.).")
    F.turn("Approfondisci la linea principale", s, select_call=_no_call, write_call=call)
    assert "PARTE ASSISTITA: attore (chi propone la domanda)\n\nDOMANDA DELL'UTENTE:\nApprofondisci la linea" in _human(seen)
    # a free question (the mapping call)
    call, seen = _writer("Lo scioglimento è possibile (art. 903 c.c.).")
    F.turn("Posso sciogliermi dal contratto?", s, select_call=lambda m, n: '{"ids": ["A1"]}', write_call=call)
    assert "PARTE ASSISTITA: attore (chi propone la domanda)\n\nDOMANDA DELL'UTENTE:\nPosso sciogliermi" in _human(seen)
    # the proof
    call, seen = _writer("Resta da provare la differenza di valore (art. 901 c.c.).")
    F.turn("Cosa devo provare?", s, select_call=_no_call, write_call=call)
    assert "PARTE ASSISTITA: attore (chi propone la domanda)" in _human(seen)
    # an article the fit did not tie to the facts: its text and the question only, as on 79.19.40.2
    call, seen = _writer("L'articolo regola la custodia (art. 910 c.c.).")
    expand = lambda st, message, named, free: {"rows": [], "untied": [{"label": "910 c.c.", "text": "Testo 910."}]}
    F.turn("Parlami dell'art. 910 c.c.", s, select_call=_no_call, write_call=call, expand=expand)
    assert "PARTE ASSISTITA" not in _human(seen) and "CASO" not in _human(seen)
    assert [x["side"] for x in F.held(s)["log"]] == ["attore"] * 4


def test_a_side_the_user_states_replaces_the_conversation_s():
    s = _session("attore")
    call, seen = _writer("Risposta (art. 901 c.c.).")
    got = F.turn("Il mio cliente è il convenuto: approfondisci la linea principale", s, select_call=_no_call,
                 write_call=call)
    assert got["log"]["side"] == "convenuto" and got["log"]["side_source"] == "user"
    assert got["log"]["side_stated"] == "convenuto" and "PARTE ASSISTITA: convenuto (chi resiste alla domanda)" in _human(seen)
    F.turn("Approfondisci l'art. 903 c.c.", s, select_call=_no_call, write_call=call)
    assert "PARTE ASSISTITA: convenuto" in _human(seen, 1)              # kept for the next turns
    # item 2: a stated side that does not fit the view is unknown -- and the question was not asked yet: asked now
    got = F.turn("Approfondisci l'art. 903 c.c., assisto l'imputato", s, select_call=_no_call, write_call=_no_call)
    assert got["log"]["side"] == "" and got["log"]["side_unfit"] == "imputato" and got["log"]["asked_side"]
    assert got["answer"] == ("Per rispondere occorre sapere quale parte è assistita: chi propone la domanda (attore) o "
                             "chi vi resiste (convenuto)?")


# --- item 3: an unknown side is asked for once --------------------------------------------------------------------------------

def test_an_unknown_side_is_asked_once_before_any_writing_and_the_reply_answers_the_turn():
    s = _session("")
    got = F.turn("Approfondisci la linea principale", s, select_call=_no_call, write_call=_no_call, reread=_no_call,
                 expand=_no_call)
    assert got["answer"] == ("Per rispondere occorre sapere quale parte è assistita: chi propone la domanda (attore) o "
                             "chi vi resiste (convenuto)?")
    assert got["written"] is None and got["log"]["asked_side"] and got["log"]["kept"] == 0
    assert F.held(s)["pending"]["message"] == "Approfondisci la linea principale"
    call, seen = _writer("La difformità risulta dalla consegna (art. 901 c.c.).")
    answered = F.turn("Assisto l'attore.", s, select_call=_no_call, write_call=call)
    human = _human(seen)
    assert T901 in human and T903 not in human                          # the turn asked on: the leading line
    assert human.endswith("PARTE ASSISTITA: attore (chi propone la domanda)\n\nDOMANDA DELL'UTENTE:\n"
                          "Approfondisci la linea principale")              # its question, not the reply
    assert answered["log"]["pending_answered"] and answered["log"]["reply"] == "Assisto l'attore."
    assert answered["log"]["side"] == "attore" and "pending" not in F.held(s)


def test_a_reply_that_states_no_side_answers_the_turn_with_the_side_unknown_and_nothing_is_asked_again():
    s = _session("")
    F.turn("Cosa devo provare?", s, select_call=_no_call, write_call=_no_call)
    call, seen = _writer("Resta da provare la differenza di valore (art. 901 c.c.).")
    got = F.turn("Non lo so.", s, select_call=_no_call, write_call=call)
    human, system = _human(seen), seen[0][0][0].content
    assert got["log"]["pending_answered"] and got["log"]["side"] == "" and not got["log"]["asked_side"]
    assert "PARTE ASSISTITA: non indicata dall'utente\n\nDOMANDA DELL'UTENTE:\nCosa devo provare?" in human
    assert system.startswith(F.config()["proof"]["ignota"]["system"][0])
    assert got["answer"].split("\n\n")[0] == F.config()["answers"]["burden_view_civile"]     # the view's line
    assert got["log"]["burden"] == "ignota"
    call, seen = _writer("Lo scioglimento è possibile (art. 903 c.c.).")
    later = F.turn("Approfondisci l'art. 903 c.c.", s, select_call=_no_call, write_call=call)
    assert not later["log"]["asked_side"] and "PARTE ASSISTITA: non indicata dall'utente" in _human(seen)


def test_a_reply_that_asks_something_new_drops_the_pending_turn():
    s = _session("")
    F.turn("Approfondisci la linea principale", s, select_call=_no_call, write_call=_no_call)
    call, seen = _writer("Lo scioglimento è possibile (art. 903 c.c.).")
    got = F.turn("Approfondisci l'art. 903 c.c.", s, select_call=_no_call, write_call=call)
    assert got["log"]["pending_dropped"] and not got["log"]["pending_answered"] and not got["log"]["asked_side"]
    assert _human(seen).endswith("DOMANDA DELL'UTENTE:\nApprofondisci l'art. 903 c.c.") and T903 in _human(seen)
    assert F.side_reply("Preferisco non dirlo.", F.held(s)) and not F.side_reply("Cosa devo provare?", F.held(s))
    assert not F.side_reply("Approfondisci la linea principale", F.held(s))


def test_the_question_lists_the_sides_of_the_view():
    assert F.ask_side(["penale"], True) == ("Per dire che cosa va provato occorre sapere quale parte è assistita: "
                                            "l'imputato o indagato o la persona offesa?")
    assert F.ask_side([], False) == ("Per rispondere occorre sapere quale parte è assistita: l'imputato o indagato, la "
                                     "persona offesa, chi propone la domanda (attore) o chi vi resiste (convenuto)?")


def test_a_session_saved_before_keeps_the_side_a_message_stated():
    s = _state()
    F.build(s, _texts(), RENDERED)
    F.held(s)["side"] = "convenuto"                                     # 79.19.40.3-.4's working set
    call, seen = _writer("Risposta (art. 903 c.c.).")
    got = F.turn("Approfondisci l'art. 903 c.c.", s, select_call=_no_call, write_call=call, side=lambda st: "")
    assert got["log"]["side"] == "convenuto" and got["log"]["side_source"] == "user"


# --- item 4: the note names the party ------------------------------------------------------------------------------------------

def test_the_note_names_the_party_the_opinion_is_written_for():
    d = N.data()
    assert "da approvare dall'avvocato" in d["status"] and "{party}" in d["party"]
    s = _session("attore")
    log = {}
    out = N.apply("La fornitura è difforme (art. 901 c.c.).", s, log)
    assert out.split("\n\n")[0] == (N.note() + " Il parere è scritto per l'attore (chi propone la domanda).")
    assert log["party"] == "attore"
    unknown = _session("imputato")                                      # does not fit the civil view
    assert N.apply("Testo.", unknown).split("\n\n")[0] == N.note() + " " + d["party_unknown"]
    assert N.party(_session("persona_offesa", [{"matter": "penale"}]))[1] == \
        "Il parere è scritto per la persona offesa dal reato."


def test_the_copy_review_lists_the_party_and_the_question_texts():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import copy_export
    rows = {k: t for k, t, _ in copy_export.data_rows()}
    assert rows["data/opinion_note.party"] == N.data()["party"]
    assert rows["data/opinion_note.party_names.attore"] == "l'attore (chi propone la domanda)"
    assert rows["data/followup.answers.ask_side"] == F.config()["answers"]["ask_side"]
    assert rows["data/followup.ask_side_names.imputato"] == "l'imputato o indagato"


# --- item 6: an accused's proof turn on three lines ----------------------------------------------------------------------------

def _three_lines():
    el = lambda art, i, text, esito, facts=(): {"id": f"r{i}", "eid": f"{art}:E{i}", "elemento": text, "esito": esito,
                                                "cita_fatti": list(facts)}
    s = _state()
    s["sentences"] = [{"id": "S1", "text": "Il cliente era nel negozio alle 18."},
                      {"id": "S2", "text": "La merce è stata trovata nella sua borsa."}]
    s["records"] = {}
    s["frame_matters"] = [{"matter": "penale", "charge": "951 c.p."}]
    s["analysis_step"] = {"status": "ok", "analysis": {
        "linea_principale": {"articolo": "951 c.p."}, "linea_subordinata": None,
        "linee_subordinate": [{"articolo": "952 c.p."}, {"articolo": "953 c.p."}], "linea_difensiva": None,
        "elementi": {"951 c.p.": [el("951", 1, "la sottrazione", "provato", ["S2"]),
                                  el("951", 2, "il fine di profitto", "da_provare")],
                     "952 c.p.": [el("952", 1, "la violenza sulle cose", "contestato", ["S1"]),
                                  el("952", 2, "il valore della merce", "escluso")],
                     "953 c.p.": [el("953", 1, "il possesso della merce", "da_provare")]}}}
    s["opinion_writer"] = {"articles": ["951 c.p.", "952 c.p.", "953 c.p."]}
    texts = [{"label": "951 c.p.", "rubrica": "Sottrazione", "text": "Testo 951.", "status": "linea principale"},
             {"label": "952 c.p.", "rubrica": "Violenza", "text": "Testo 952.", "status": "linea subordinata"},
             {"label": "953 c.p.", "rubrica": "Possesso", "text": "", "status": "linea subordinata"}]
    F.build(s, texts, "")
    F.settle_side(s, lambda st: "imputato")
    return s


def test_each_of_three_kept_lines_reaches_the_writer_on_an_accused_s_proof_turn():
    s = _three_lines()
    reply = ("Sul fine di profitto l'accusa non ha prove (art. 951 c.p.). La violenza resta da provare (art. 952 c.p.). "
             "Il possesso non risulta (art. 953 c.p.).")
    call, seen = _writer(reply)
    got = F.turn("Cosa devo provare?", s, select_call=_no_call, write_call=call)
    human = _human(seen)
    for block in ("ARTICOLO: 951 c.p. — Sottrazione\nSTATO: linea principale\nELEMENTI:\n"
                  "- la sottrazione: provato (fatti: «La merce è stata trovata nella sua borsa.»)\n"
                  "- il fine di profitto: da provare dall'accusa\nTesto 951.",
                  "ARTICOLO: 952 c.p. — Violenza\nSTATO: linea subordinata\nELEMENTI:\n"
                  "- la violenza sulle cose: contestato, da provare dall'accusa (fatti: «Il cliente era nel negozio "
                  "alle 18.»)\n- il valore della merce: escluso\nTesto 952.",
                  "ARTICOLO: 953 c.p. — Possesso\nSTATO: linea subordinata\nELEMENTI:\n"
                  "- il possesso della merce: da provare dall'accusa\n" + F.config()["labels"]["text_missing"]):
        assert block in human
    assert got["written"]["given"] == ["951 c.p.", "952 c.p.", "953 c.p."]
    assert got["answer"].split("\n\n")[1] == reply                      # the sentence on 953 c.p. is not removed
    assert got["log"]["kept"] == 3 and got["log"]["outside_removed"] == 0


def test_a_contested_element_carries_what_is_missing_for_a_penal_side():
    items = [{"testo": "la violenza", "esito": "contestato", "fatti": [], "manca": "la perizia sui sigilli."}]
    open_ = F.config()["proof"]["accusa"]["open"]
    assert F.element_lines(items, missing=True, open_label=open_) == [
        "- la violenza: contestato, da provare dall'accusa (manca: la perizia sui sigilli)"]
    assert F.element_lines(items, missing=True, open_label="da provare dall'accusa") == ["- la violenza: contestato"]
    assert F.element_lines(items) == ["- la violenza: contestato"]


# --- item 5: row 192, carried from 4747491 with its tests -----------------------------------------------------------------------

@pytest.fixture
def rites():
    got = M.rite_statuses("reclusione da sei a dodici anni", "609-bis")         # the patteggiamento precluded (row 193)
    assert any(r["id"] == "patteggiamento" and r["status"] == M.PRECLUDED for r in got)
    return got


def test_the_next_sentence_opens_the_paragraph(rites):
    prose = ("**Riti alternativi**\nIl patteggiamento è la strada più rapida. Tuttavia, il giudizio abbreviato resta "
             "percorribile.\nAltro paragrafo.")
    text, log = O.checks(prose, [], "", None, rites=rites)
    assert text == "**Riti alternativi**\nIl giudizio abbreviato resta percorribile.\nAltro paragrafo."
    assert log["rito_removed"][0]["next_opens"] == {"was": "Tuttavia, il giudizio abbreviato resta percorribile.",
                                                    "now": "Il giudizio abbreviato resta percorribile."}


def test_a_sentence_referring_back_to_the_removed_one_goes_with_it(rites):
    prose = ("Il patteggiamento è la strada più rapida. In tal caso la pena sarebbe ridotta. Tale rito richiede il "
             "consenso del pubblico ministero. In alternativa, va valutato il giudizio abbreviato.")
    text, log = O.checks(prose, [], "", None, rites=rites)
    assert text == "Va valutato il giudizio abbreviato."
    assert [bool(e.get("follows")) for e in log["rito_removed"]] == [False, True, True]


def test_the_list_marker_stays_and_a_removal_inside_the_paragraph_changes_nothing_else(rites):
    text, _ = O.checks("- Il patteggiamento è la strada più rapida. Ciò nonostante, l'abbreviato resta.", [], "", None,
                       rites=rites)
    assert text == "- L'abbreviato resta."
    prose = "La difesa valuterà i riti. Il patteggiamento è la strada più rapida. Tuttavia, l'abbreviato resta."
    text, log = O.checks(prose, [], "", None, rites=rites)
    assert text == "La difesa valuterà i riti. Tuttavia, l'abbreviato resta." and "next_opens" not in log["rito_removed"][0]


def test_paragraph_opening():
    assert O.paragraph_opening("è comunque ammesso il giudizio abbreviato.") == "È comunque ammesso il giudizio abbreviato."
    assert O.paragraph_opening("Peraltro, **la difesa** può chiedere l'abbreviato.") == "**La difesa** può chiedere l'abbreviato."
    assert O.paragraph_opening("Ciò consentirebbe una riduzione.") == ""
    assert O.paragraph_opening("Anche se la pena è alta, l'abbreviato resta.") == "Anche se la pena è alta, l'abbreviato resta."


def test_the_follow_up_s_writer_runs_the_same_check(rites):
    s = _session("attore")
    s["rites"] = rites
    call, _ = _writer("Il patteggiamento è la strada più rapida. Tuttavia, la difformità resta (art. 901 c.c.).")
    got = F.turn("Approfondisci la linea principale", s, select_call=_no_call, write_call=call)
    assert got["answer"].split("\n\n")[0] == "La difformità resta (art. 901 c.c.)."
    assert got["written"]["checks"]["rito_removed"][0]["next_opens"]["now"] == "La difformità resta (art. 901 c.c.)."


# --- item 7: the rerun script reports the side of every turn ---------------------------------------------------------------------

def test_the_two_turn_script_reports_the_side_of_every_turn_and_answers_the_side_question(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import followup_two_turn as script
    from test_v79_19_40_followup import CASE

    class Flow:
        def __init__(self, role):
            self.role = role

        def request_case_first(self, text):
            s = _session(self.role)
            return {"answer": N.note() + "\n\nParere.", "kind": "answer", "state": s}

        def follow_up(self, message, st):
            got = F.turn(message, st, select_call=lambda m, t: '{"ids": ["L1"], "fuori": false, "fatto": ""}',
                         write_call=lambda m, t: "Risposta (art. 901 c.c.).",
                         expand=lambda s, m, named, free: {"rows": [], "lacking": list(named)})
            return {"answer": got["answer"], "kind": F.KIND, "state": st}
    for flag in ("OPINION_WRITER", "FOLLOWUP_NARROW", "OPINION_NOTE"):
        monkeypatch.setenv(flag, "")
    assert [c["id"] for c in script.EXTRA_CASES] == ["pen_offesa_tre_linee"]
    unknown = script.main(["--out", str(tmp_path / "u.json"), "--md", str(tmp_path / "u.md"), "--only", "linea,prova"],
                          flow=Flow(""), followup=F, cases=[{"id": "civ_vizi_barca", "text": CASE}])
    rows = unknown["results"][0]["turns"]
    assert unknown["results"][0]["side"]["role"] == "" and all(r["asked_side"] and r["side"] == "" for r in rows)
    assert all(r["reply"]["message"] == "Non lo so." and r["reply"]["pending_answered"] and r["reply"]["side"] == ""
               for r in rows)
    assert rows[1]["reply"]["burden"] == "ignota"
    known = script.main(["--out", str(tmp_path / "k.json"), "--md", str(tmp_path / "k.md"), "--only", "prova"],
                        flow=Flow("attore"), followup=F, cases=[{"id": "civ_vizi_barca", "text": CASE}])
    row = known["results"][0]["turns"][0]
    assert (row["side"], row["side_source"], row["asked_side"], row["burden"]) == ("attore", "frame", False, "civile")
    assert "reply" not in row
    md = (tmp_path / "k.md").read_text(encoding="utf-8")
    assert "| civ_vizi_barca | attore (frame; attore; civile; -) |" in md and "| civ_vizi_barca | prova | attore |" in md
