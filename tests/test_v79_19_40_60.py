"""79.19.40.60: SENTENCES_WHOLE, JUDGING_FIXED, CLIENT_POSITION_ALWAYS, COMPANION_BY_LIFT, OUTCOMES_NEED_FACT,
FOUND_LISTED_NARROW, WRITER_LENGTH -- each behind its own switch, default off -- and two repairs (pena_flagged by the
handed article's own figures, JSON log lines whole). Invented parties, cases, notes, rulings and drafts: no real note,
no test case."""
import json
import re
import time

import pytest

from src.rag import article_groups as AG
from src.rag import client_position as CP
from src.rag import companion_lift as CL
from src.rag import defensive_generation as DG
from src.rag import distinction_notes as DN
from src.rag import facts_established as FE
from src.rag import found_listed as FL
from src.rag import issue_records as IR
from src.rag import judging_fixed as JF
from src.rag import opinion_writer as O
from src.rag import secondary_argued as SA
from src.rag import verbose_logger
from src.rag import writer_length as WL
from src.rag import writer_plan as WP

NEW = ("SENTENCES_WHOLE", "JUDGING_FIXED", "CLIENT_POSITION_ALWAYS", "COMPANION_BY_LIFT", "OUTCOMES_NEED_FACT",
       "FOUND_LISTED_NARROW", "WRITER_LENGTH")
ON59 = ("CLIENT_POSITION", "CASE_GETS_OPINION", "FACTS_ESTABLISHED", "ARTICLES_IN_GROUPS", "WRITER_PLAN",
        "FOUND_LISTED")


@pytest.fixture
def vlogged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


def _one(vlogged, event):
    got = [d for e, d in vlogged if e == event]
    assert len(got) == 1, (event, [e for e, _ in vlogged])
    return got[0]


# --- part 1: SENTENCES_WHOLE ------------------------------------------------------------------------------------------

LONG = ("Il giorno dieci marzo Piero Vanni ha consegnato all'officina di Bruno Galli la propria auto per una revisione "
        "completa del motore, dei freni e dell'impianto elettrico, concordando un prezzo di duemila euro da pagare alla "
        "riconsegna, e l'officina ha trattenuto l'auto per tre settimane senza dare notizie, mentre Piero Vanni "
        "telefonava ogni giorno chiedendo quando sarebbe stata pronta; alla riconsegna Bruno Galli ha preteso "
        "quattromila euro, sostenendo che erano stati necessari lavori ulteriori mai autorizzati per iscritto, e ha "
        "rifiutato di restituire l'auto finché il prezzo maggiorato non fosse stato pagato per intero: la vettura è "
        "tuttora ferma nel piazzale dell'officina e il fermo è costato a Piero Vanni il noleggio di un'altra auto.")


def test_pieces_add_up_to_the_sentence():
    assert 690 <= len(LONG) <= 760
    got = IR.pieces_of(LONG)
    assert len(got) >= 3 and " ".join(got) == LONG
    assert all(len(p) <= IR.SENTENCE_CHARS for p in got)
    # cut at clause boundaries: each piece but the last ends on a mark or before a connective
    assert all(re.search(r"[;:,]$", p) for p in got[:-1])


def test_pieces_of_short_sentence_unchanged():
    s = "Piero Vanni ha pagato il prezzo pattuito."
    assert IR.pieces_of(s) == [s]


def _case():
    return LONG + "\nPiero Vanni chiede se può riavere l'auto senza pagare."


def test_fact_after_260_is_found(monkeypatch):
    monkeypatch.delenv(IR.WHOLE_FLAG, raising=False)
    off = IR.sentences(_case())
    assert "noleggio" not in " ".join(s["text"] for s in off)            # .59: cut at 260
    monkeypatch.setenv(IR.WHOLE_FLAG, "true")
    on = IR.sentences(_case())
    assert "noleggio di un'altra auto" in " ".join(s["text"] for s in on)
    pieces = [s for s in on if s["part_of"] == 1]
    assert len(pieces) >= 3 and " ".join(s["text"] for s in pieces) == LONG
    assert [s["id"] for s in on] == [f"S{i}" for i in range(1, len(on) + 1)]
    assert on[-1]["part_of"] == 2 and on[-1]["text"] == off[-1]["text"]


def test_short_case_same_ids_and_texts(monkeypatch):
    case = "Piero Vanni ha pagato il prezzo pattuito.\nBruno Galli non ha restituito l'auto."
    monkeypatch.delenv(IR.WHOLE_FLAG, raising=False)
    off = [(s["id"], s["text"]) for s in IR.sentences(case)]
    monkeypatch.setenv(IR.WHOLE_FLAG, "true")
    assert [(s["id"], s["text"]) for s in IR.sentences(case)] == off


def test_name_in_sibling_piece_passes():
    pieces = IR.pieces_of(LONG)
    dicts = [{"id": f"S{i}", "text": p, "source": "caso", "part_of": 1} for i, p in enumerate(pieces, 1)]
    late = next(d for d in dicts if "Bruno Galli" not in d["text"] and "Piero Vanni" not in d["text"]) \
        if any("Bruno Galli" not in d["text"] and "Piero Vanni" not in d["text"] for d in dicts) else dicts[-1]
    assert IR.whole_text(dicts, late["id"]) == LONG
    assert [d["id"] for d in IR.siblings(dicts, late["id"])] == [d["id"] for d in dicts]
    wholes = CP.whole_of(dicts)
    assert CP.names_party(wholes[late["id"]], "Bruno Galli", [])
    # the proceeding cited by a piece that names neither party passes on its sibling pieces
    sents = [(d["id"], d["text"]) for d in dicts]
    reply = {"procedimenti": [{"id": "P1", "tipo": "causa_civile", "promosso_da": "Bruno Galli",
                               "contro": "Piero Vanni", "stato": "pendente", "frase": late["id"]}]}
    a = CP.reading_a(reply, "Piero Vanni", sents, wholes, [])
    assert a["position"] == "resistente" and not a["dropped"]
    b = CP.reading_a(reply, "Piero Vanni", [(late["id"], "Il fermo continua da giorni.")], {}, [])
    assert b["position"] == "" and b["dropped"]


def test_sentences_logged_once(monkeypatch, vlogged):
    monkeypatch.setenv(IR.WHOLE_FLAG, "true")
    sents = IR.sentences(_case())
    st = {}
    IR.log_pieces(st, _case(), sents)
    IR.log_pieces(st, _case(), sents)
    got = _one(vlogged, IR.PIECES_EVENT)
    assert got["sentences_before"] == 2 and got["pieces_after"] == len(sents) and got["long_sentences"] == 1
    assert got["chars_beyond_cap_before"] == len(LONG) - IR.SENTENCE_CHARS
    assert got["readers_changed"] == list(IR.READERS_CHANGED)


def test_split_parts_off_is_cut(monkeypatch):
    monkeypatch.delenv(IR.WHOLE_FLAG, raising=False)
    assert IR.split_parts(LONG) == [(LONG[:IR.SENTENCE_CHARS], 1, 1)]


# --- part 2: JUDGING_FIXED --------------------------------------------------------------------------------------------

@pytest.fixture
def fixed_on(monkeypatch):
    monkeypatch.setenv(JF.FLAG, "true")
    JF.begin()
    yield
    JF._LAST[0] = None
    JF._RUN.set(None)


def test_fixed_kwargs_judging_and_writer(fixed_on):
    from src.rag.deterministic_calls import SEED
    assert JF.fixed_kwargs({"temperature": 0.7, "max_tokens": 9}, "thesis") == {"temperature": 0, "seed": SEED,
                                                                                "max_tokens": 9}
    assert JF.fixed_kwargs({"temperature": 0.3}, "writer") == {"temperature": 0.3}


def test_fixed_kwargs_off(monkeypatch):
    monkeypatch.delenv(JF.FLAG, raising=False)
    assert JF.fixed_kwargs({"temperature": 0.7}, "fit") == {"temperature": 0.7}


def test_thesis_sampling_fixed(monkeypatch, fixed_on):
    from src.rag import lawyer_method as LM
    monkeypatch.setattr(LM, "deterministic", lambda: False)
    assert LM.sampling() == (1, 0.0)


def test_observe_and_log_once(fixed_on, vlogged):
    from src.rag.deterministic_calls import SEED
    JF.observe({"temperature": 0, "seed": SEED, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
               "fit")
    JF.observe({"temperature": 0, "seed": SEED}, "frame")
    JF.timeout("note_facts", ["n1"], True, True)
    st = {}
    rec = JF.log_once(st)
    assert list(rec["calls"]) == ["fit", "frame"]
    assert rec["calls"]["fit"] == {"temperature": 0, "seed": SEED, "thinking": False}
    assert rec["timeouts"] == [{"step": "note_facts", "items": ["n1"], "retried": True, "recovered": True}]
    assert rec["unstable_left"] == JF.UNSTABLE_LEFT
    assert _one(vlogged, JF.EVENT) == rec
    assert not [e for e, _ in vlogged if e == JF.UNJUDGED_EVENT]          # recovered: no line of its own


def test_unjudged_line_of_its_own(fixed_on, vlogged):
    JF.timeout("grading", ["1490 c.c.", "1491 c.c."], True, False, ["1491 c.c."])
    assert _one(vlogged, JF.UNJUDGED_EVENT) == {"step": "grading", "unjudged": ["1491 c.c."], "retried": True}


def test_call_type_by_module():
    def frame_in(mod, name="f"):
        g = {"__name__": f"src.rag.{mod}"}
        exec(f"import sys\ndef {name}():\n    return sys._getframe(0)", g)
        return g[name]()
    assert JF.call_type(frame_in("applicability")) == "fit"
    assert JF.call_type(frame_in("opinion_writer", "write")) == "writer"
    assert JF.call_type(frame_in("opinion_writer", "claim_check")) == "post_writer_checks"


def _grader(monkeypatch, delays, fail=()):
    """Two batches; the first slower, so the second arrives first."""
    monkeypatch.setattr(DG, "graded_batches", lambda order, texts, case, system: [{"1490 c.c.": "a"},
                                                                                  {"1491 c.c.": "b"}])
    asked = []

    def batch(case, group, retry, system, issues):
        label = next(iter(group))
        asked.append((label, retry))
        time.sleep(delays.get(label, 0))
        if label in fail and (not retry or fail[label] == "always"):
            raise TimeoutError("late")
        return {label: {"grade": 2, "why": label}}, ""
    monkeypatch.setattr(DG, "_graded_batch", batch)
    return asked


@pytest.mark.parametrize("delays", [{"1490 c.c.": 0.2}, {"1491 c.c.": 0.2}])
def test_grader_merge_stable(monkeypatch, fixed_on, delays):
    _grader(monkeypatch, delays)
    got, ungraded = DG._graded_verdicts("Caso.", {"1490 c.c.": "a", "1491 c.c.": "b"})
    assert list(got) == [DG._applicability_key("1490 c.c."), DG._applicability_key("1491 c.c.")]
    assert ungraded == []


def test_grader_timed_out_batch_retried_once_and_logged(monkeypatch, fixed_on, vlogged):
    asked = _grader(monkeypatch, {}, fail={"1491 c.c.": "once"})
    got, ungraded = DG._graded_verdicts("Caso.", {"1490 c.c.": "a", "1491 c.c.": "b"})
    assert ungraded == [] and asked.count(("1491 c.c.", True)) == 1
    rec = JF.log_once({})
    assert rec["timeouts"] == [{"step": "grading", "items": ["1491 c.c."], "retried": True, "recovered": True}]


def test_grader_still_late_logged_unjudged(monkeypatch, fixed_on, vlogged):
    asked = _grader(monkeypatch, {}, fail={"1491 c.c.": "always"})
    _, ungraded = DG._graded_verdicts("Caso.", {"1490 c.c.": "a", "1491 c.c.": "b"})
    assert ungraded == ["1491 c.c."] and asked.count(("1491 c.c.", True)) == 1
    assert _one(vlogged, JF.UNJUDGED_EVENT)["unjudged"] == ["1491 c.c."]


def test_rulings_tie_key(fixed_on, monkeypatch):
    from src.rag import rulings as R
    q = "MATCH (d) RETURN d ORDER BY d.date DESC LIMIT 5"
    assert R.TIE_KEY in R.tied(R.FETCH_QUERY) and R.tied(R.tied(R.FETCH_QUERY)) == R.tied(R.FETCH_QUERY)
    monkeypatch.delenv(JF.FLAG)
    assert R.tied(R.FETCH_QUERY) == R.FETCH_QUERY and R.tied(q) == q


def test_retry_budget_floor():
    assert JF.retry_budget(-3) == JF.RETRY_MIN_S and JF.retry_budget(40) == 40


# --- part 3: CLIENT_POSITION_ALWAYS -----------------------------------------------------------------------------------

@pytest.fixture
def side_on(monkeypatch):
    monkeypatch.setenv("CLIENT_POSITION", "true")
    monkeypatch.setenv(CP.ALWAYS_FLAG, "true")


@pytest.mark.parametrize("text,kind", [
    ("Scrivi il parere nelle vesti del legale di Marco Riva.", "vesti"),
    ("Assumi la difesa di Marco Riva nel giudizio.", "difesa"),
    ("Il parere è reso nell'interesse di Marco Riva.", "interesse"),
    ("Sei il legale di Marco Riva.", "legale"),
    ("Marco Riva si è rivolto a un avvocato per un consiglio.", "si_rivolge"),
    ("Marco Riva si rivolge a un legale di fiducia.", "si_rivolge"),
    ("Parere per Marco Riva sulla vicenda.", "parere_per")])
def test_client_from_each_pattern(text, kind, monkeypatch):
    monkeypatch.setattr(CP, "frame_parties", lambda state: [])
    dicts = [{"id": "S1", "text": "Marco Riva ha comprato un'auto da Teresa Pini.", "source": "caso"},
             {"id": "R1", "text": text, "source": "richiesta"}]
    assert CP.client_by_code({"text": ""}, dicts) == ("Marco Riva", kind)


def test_client_role_noun_mapped(monkeypatch):
    parties = [{"nome": "Edil Nord S.r.l."}, {"nome": "Gina Sala"}]
    monkeypatch.setattr(CP, "frame_parties", lambda state: parties)
    dicts = [{"id": "S1", "text": "Gina Sala ha affidato i lavori di ristrutturazione all'appaltatore Edil Nord S.r.l.",
              "source": "caso"},
             {"id": "R1", "text": "Sei il legale dell'appaltatore.", "source": "richiesta"}]
    assert CP.client_by_code({"text": ""}, dicts) == ("Edil Nord S.r.l.", "legale:appaltatore")


def test_client_by_model_needs_the_name_in_the_quote():
    dicts = [{"id": "S1", "text": "Marco Riva ha comprato un'auto.", "source": "caso"},
             {"id": "S2", "text": "L'auto si è guastata.", "source": "caso"}]
    good = CP.client_by_model(dicts, lambda m, t: json.dumps({"assistito": "Marco Riva", "frase": "S1"}))
    bad = CP.client_by_model(dicts, lambda m, t: json.dumps({"assistito": "Marco Riva", "frase": "S2"}))
    assert good[0] == "Marco Riva" and bad[0] == "" and bad[1]["ok"] is False


SENTS3 = [("S1", "La Procura ha iscritto Marco Riva nel registro degli indagati per lesioni."),
          ("S2", "Teresa Pini dice di essere stata spinta da Marco Riva durante una lite."),
          ("S3", "Marco Riva ha ricevuto un'ordinanza del Comune che gli impone di demolire una tettoia."),
          ("S4", "Marco Riva vorrebbe fare causa a Teresa Pini per il prezzo non pagato.")]


def _a(reply):
    return CP.reading_a(reply, "Marco Riva", SENTS3, {}, [])


def test_reading_a_criminal_unnamed_prosecutor():
    got = _a({"procedimenti": [{"id": "P1", "tipo": "procedimento_penale", "promosso_da": "",
                                "contro": "Marco Riva", "stato": "pendente", "frase": "S1"}]})
    assert got["position"] == "accusato" and not got["dropped"]


def test_reading_a_conduct_outside_a_proceeding():
    mine = _a({"condotte": [{"autore": "Marco Riva", "offeso": "Teresa Pini", "frase": "S2"}]})
    assert mine["position"] == "accusato"
    suffered = CP.reading_a({"condotte": [{"autore": "Teresa Pini", "offeso": "Marco Riva", "frase": "S2"}]},
                            "Marco Riva", SENTS3, {}, [])
    assert suffered["position"] == "offeso"


def test_reading_a_would_sue():
    got = _a({"pretese": [{"chi_pretende": "Marco Riva", "verso_chi": "Teresa Pini", "frase": "S4"}]})
    assert got["position"] == "promotore"


def test_reading_a_authority_procedure_is_a_fact():
    got = _a({"procedimenti": [{"id": "P1", "tipo": "procedura_autorita", "promosso_da": "Comune",
                                "contro": "Marco Riva", "stato": "pendente", "frase": "S3"}]})
    assert got["position"] == "" and got["dropped"][0]["why"] == CP.DROP_AUTHORITY


@pytest.mark.parametrize("a,b,b_ok,c,want", [
    ("accusato", "accusato", True, None, ("accusato", "agree")),
    ("", "offeso", True, None, ("offeso", "b_only")),
    ("", "offeso", False, None, ("", "undetermined")),
    ("accusato", "offeso", True, "offeso", ("offeso", "majority")),
    ("accusato", "offeso", True, "accusato", ("accusato", "majority")),
    ("accusato", "offeso", True, None, ("offeso", "low_confidence")),
    ("accusato", "", False, None, ("accusato", "a_only"))])
def test_decide(a, b, b_ok, c, want):
    assert CP.decide(a, b, b_ok, c) == want


def _always(monkeypatch, replies, sents=SENTS3, client="Marco Riva"):
    dicts = [{"id": i, "text": t, "source": "caso"} for i, t in sents]
    monkeypatch.setattr(CP, "sentence_dicts", lambda state: dicts)
    monkeypatch.setattr(CP, "frame_parties", lambda state: [])
    # 79.19.40.61: the request's client by client_from_request; Reading B's question built per area (system_b)
    monkeypatch.setattr(CP, "client_from_request",
                        lambda state, d: {"client": client, "kind": "legale", "role": ""} if client else {})
    monkeypatch.setattr(CP, "client_name", lambda state: "")
    asked = []

    def call(m, t):
        system = m[0].content
        which = "A" if system == CP.SYSTEM_A else "B" if system.startswith(CP.SYSTEM_B_HEAD) else "C" \
            if system == CP.SYSTEM_C \
            else "N"
        asked.append(which)
        return json.dumps(replies.get(which, {}))
    st = {}
    rec = CP.run_always(st, call)
    return st, rec, asked


A_ACC = {"procedimenti": [{"id": "P1", "tipo": "procedimento_penale", "promosso_da": "",
                           "contro": "Marco Riva", "stato": "pendente", "frase": "S1"}]}


@pytest.mark.parametrize("replies,want,by,asked_c", [
    ({"A": A_ACC, "B": {"posizione": "accusato", "frase": "S1"}}, "accusato", "agree", False),
    ({"A": {}, "B": {"posizione": "offeso", "frase": "S2"}}, "offeso", "b_only", False),
    ({"A": A_ACC, "B": {"posizione": "offeso", "frase": "S2"}, "C": {"posizione": "accusato", "frase": "S1"}},
     "accusato", "majority", True),
    ({"A": A_ACC, "B": {"posizione": "offeso", "frase": "S2"}, "C": {"posizione": "promotore", "frase": "S4"}},
     "offeso", "low_confidence", True)])
def test_run_always_decides(side_on, monkeypatch, vlogged, replies, want, by, asked_c):
    st, rec, asked = _always(monkeypatch, replies)
    assert rec["position"] == want and rec["decided_by"] == by and ("C" in asked) == asked_c
    got = _one(vlogged, CP.EVENT)
    assert set(got) >= {"client", "client_from", "reading_a", "reading_b", "reading_c", "checks", "decided_by",
                        "position", "role", "side", "seconds"}
    line = CP.side_line(st)
    assert line.startswith("Il parere è scritto per Marco Riva")
    assert ("incertezza" in line) == (by == "low_confidence")


def test_run_always_no_client(side_on, monkeypatch, vlogged):
    st, rec, asked = _always(monkeypatch, {"N": {"assistito": "", "frase": ""}}, client="")
    assert rec["decided_by"] == "no_client" and asked == ["N"]
    assert CP.side_line(st) == CP.SIDE_LINE_NO_CLIENT and CP.writer_rule(st) == CP.NO_CLIENT_RULE
    assert _one(vlogged, CP.EVENT)["position"] == CP.NO_CLIENT


def test_run_always_undetermined(side_on, monkeypatch):
    st, rec, _ = _always(monkeypatch, {"A": {}, "B": {}})
    assert rec["position"] == CP.UNDETERMINED and CP.side_line(st).startswith("Il parere è scritto per Marco Riva;")


def test_side_line_off(monkeypatch):
    monkeypatch.setenv("CLIENT_POSITION", "true")
    monkeypatch.delenv(CP.ALWAYS_FLAG, raising=False)
    st = {CP.KEY: {"client": "Marco Riva", "position": "accusato", "decided_by": "agree"}}
    assert CP.side_line(st) == "" and CP.writer_rule(st) == ""


# --- part 4: COMPANION_BY_LIFT ----------------------------------------------------------------------------------------

NOTE4 = {"id": "nota_v", "lead": ["1490 c.c."], "fetch": ["1495 c.c.", "1492 c.c."], "text": "Nota inventata."}


@pytest.fixture
def lift_on(monkeypatch):
    monkeypatch.setenv("ARTICLES_IN_GROUPS", "true")
    monkeypatch.setenv(CL.FLAG, "true")
    monkeypatch.setattr(SA, "applied_notes", lambda state: [dict(NOTE4)])
    import src.rag.must_use as MU
    monkeypatch.setattr(MU, "client_line", lambda verified, state=None: ("1490 c.c.", "test"))
    monkeypatch.setattr(SA, "subordinate_labels", lambda state, verified: [])
    monkeypatch.setattr(CL, "_COUNTS", {})
    monkeypatch.setattr(CL, "_TOTALS", {})


def test_judge():
    assert CL.judge(0.5, 0.4) == (1.25, False)        # cited everywhere: dropped
    assert CL.judge(0.2, 0.02) == (10.0, True)        # modest share, high lift: kept
    assert CL.judge(0.1, 0.001)[1] is False           # under the share floor
    assert CL.judge(0.5, None) == (None, False)       # no base share: not kept


def _counts():
    n = {"1491": 400, "1494": 20, "1495": 900, "1492": 5}
    calls = []

    def run(query, **p):
        calls.append(query)
        if query == CL.AREA_QUERY:
            return [{"n": 1000}]
        return [{"n": n[p["article"]]}]
    return run, calls


def test_lift_keeps_modest_share_high_lift(lift_on, monkeypatch, vlogged):
    st = {"co_cited_lines": [{"lead": "1490 c.c.", "rulings": 20, "anchors": [["1491 c.c.", 10], ["1494 c.c.", 4],
                                                                              ["1495 c.c.", 12]]}],
          "analysis": {"area": "civile"}}
    run, calls = _counts()
    out = CL.prepare(st, None, [], query=lambda lead: {}, run=run)
    assert out["counts"] == 3 and calls.count(CL.AREA_QUERY) == 1
    got = AG.groups(st, None)
    arts = [(e["article"], e["from"]) for e in got["companions"]]
    assert ("1494 c.c.", "co_citato") in arts and not any(a == "1491 c.c." for a, _ in arts)
    assert ("1495 c.c.", "nota") in arts and ("1492 c.c.", "nota") in arts         # note companions always kept
    cand = {c["article"]: c for c in got["candidates"]}
    assert cand["1491 c.c."] == {"main": "1490 c.c.", "article": "1491 c.c.", "share": 0.5, "base_share": 0.4,
                                 "lift": 1.25, "kept": False}
    assert cand["1494 c.c."]["kept"] and cand["1494 c.c."]["lift"] == 10.0
    AG.log({}, got, [], {}, [])
    per = _one(vlogged, AG.EVENT)
    assert {"article", "share", "base_share", "lift", "kept"} <= set(per["candidates"]["1490 c.c."][0])
    assert "lift_seconds" in per


def test_lift_counts_cached(lift_on):
    run, calls = _counts()
    CL.base_share("1491 c.c.", "1490 c.c.", run)
    CL.base_share("1491 c.c.", "1490 c.c.", run)
    assert len(calls) == 2


def test_lift_outcome_leads_read(lift_on, monkeypatch):
    monkeypatch.setattr(SA, "subordinate_labels", lambda state, verified: ["1453 c.c."])
    st = {"co_cited_lines": [{"lead": "1490 c.c.", "rulings": 20, "anchors": []}], "analysis": {"area": "civile"}}
    read = []

    def query(lead):
        read.append(lead)
        return {"lead": lead, "rulings": 10, "anchors": [["1454 c.c.", 5]]}
    def run(q, **p):
        return [{"n": 1000}] if q == CL.AREA_QUERY else [{"n": 10}]
    out = CL.prepare(st, None, [], query=query, run=run)
    assert read == ["1453 c.c."] and out["leads_read"] == ["1453 c.c."]
    assert set(st["companion_lift_seconds"]) >= {"anchors_s", "base_s"}
    got = AG.groups(st, None)
    assert ("1454 c.c.", "co_citato") in [(e["article"], e["from"]) for e in got["companions"]]


def test_lift_off_is_59(monkeypatch):
    monkeypatch.setenv("ARTICLES_IN_GROUPS", "true")
    monkeypatch.delenv(CL.FLAG, raising=False)
    st = {CL.OUTCOMES_KEY: [{"lead": "x"}], "co_cited_lines": [{"lead": "y"}]}
    assert CL.logs(st) == [{"lead": "y"}] and CL.prepare(st, None, []) is None


# --- part 5: OUTCOMES_NEED_FACT ---------------------------------------------------------------------------------------

def _branch(bid, when, lead, label):
    return {"id": bid, "label": label, "when": when, "lead": lead}


NOTE5 = {"id": "nota_p", "lead": [], "fetch": [], "text": "Nota inventata.",
         "branches": [_branch("a", ["Fatto A1."], "640 c.p.", "Truffa"),
                      _branch("b", ["Fatto B1."], "646 c.p.", "Appropriazione"),
                      _branch("c", ["Fatto C1."], "624 c.p.", "Furto")]}


@pytest.fixture
def need_on(monkeypatch):
    monkeypatch.setenv("WRITER_PLAN", "true")
    monkeypatch.setenv(WP.NEED_FACT_FLAG, "true")
    monkeypatch.setattr(SA, "applied_notes", lambda state: [dict(NOTE5)])
    monkeypatch.setattr(DN, "branches_of", lambda note: list(note.get("branches") or []))


def _state5(met):
    return {DN.BRANCHES_KEY: {"per_note": {"nota_p": {"chosen": None, "branches": {
        b: {"when": w} for b, w in met.items()}}}}}


def test_branch_without_fact_not_written(need_on):
    plan = WP.build(_state5({"a": {"W1": "no"}, "b": {"W1": "S2"}, "c": {"W1": "no"}}), None, [])
    assert [o["lead"] for o in plan["outcomes"]] == ["646 c.p."]         # the met one first; both unmet out
    assert sorted(d["lead"] for d in plan["dropped_outcomes"]) == ["624 c.p.", "640 c.p."]
    assert {d["why"] for d in plan["dropped_outcomes"]} == {WP.DROP_NO_FACT}


def test_first_outcome_always_written(need_on):
    plan = WP.build(_state5({"a": {"W1": "no"}, "b": {"W1": "no"}, "c": {"W1": "no"}}), None, [])
    assert len(plan["outcomes"]) == 1 and len(plan["dropped_outcomes"]) == 2


def test_need_fact_off_is_59(monkeypatch, need_on):
    monkeypatch.delenv(WP.NEED_FACT_FLAG)
    plan = WP.build(_state5({"a": {"W1": "no"}, "b": {"W1": "no"}, "c": {"W1": "no"}}), None, [])
    assert len(plan["outcomes"]) == 3 and "dropped_outcomes" not in plan
    assert WP.rule(plan) == WP.RULE


def test_subordinate_needs_grounded_fit():
    st = {"applicability": {"judgments": [{"article": "646 c.p.", "fit": "si", "cita_fatti": ["S3"]},
                                          {"article": "624 c.p.", "fit": "si", "cita_fatti": []}]}}
    assert WP.fit_grounded(st, "646 c.p.") and not WP.fit_grounded(st, "624 c.p.")
    outs = [{"lead": "640 c.p.", "label": "x"}, {"lead": "646 c.p.", "label": WP.LINE_LABEL["sub"]},
            {"lead": "624 c.p.", "label": WP.LINE_LABEL["sub"]}]
    kept, dropped = WP.need_filter(outs, st)
    assert [o["lead"] for o in kept] == ["640 c.p.", "646 c.p."]
    assert dropped == [{"lead": "624 c.p.", "why": WP.DROP_NO_FIT}]


def test_no_esito_heading_triggers_reask(need_on):
    plan = WP.build(_state5({"a": {"W1": "S1"}, "b": {"W1": "S2"}, "c": {"W1": "S3"}}), None, [])
    assert WP.RULE_HEADINGS in WP.rule(plan)
    from langchain_core.messages import HumanMessage
    body = " ".join(f"art. {o['lead']} testo." for o in plan["outcomes"])     # every lead cited, no heading
    asked = []

    def call(m, t):
        asked.append(m[-1].content)
        return "\n\n".join(f"ESITO {n} — x — art. {o['lead']}\n\nTesto." for n, o in enumerate(plan["outcomes"], 1))
    got = WP.run_check(plan, body, [HumanMessage(content="Scrivi.")], 100, call)
    assert got["reasked"] and WP.REASK_LAYOUT in asked[0]
    assert got["layout_found"] is True and got["layout_found_first"] is False


def test_esito_heading_present_no_reask(need_on):
    plan = WP.build(_state5({"a": {"W1": "S1"}, "b": {"W1": "S2"}, "c": {"W1": "S3"}}), None, [])
    body = "\n\n".join(f"**ESITO {n} — x — art. {o['lead']}**\n\nTesto." for n, o in enumerate(plan["outcomes"], 1))
    got = WP.run_check(plan, body, [], 100, lambda m, t: pytest.fail("asked again"))
    assert not got["reasked"] and got["layout_found"] is True


# --- part 6: FOUND_LISTED_NARROW --------------------------------------------------------------------------------------

def _ruling(n, passage=""):
    return {"id": f"r{n}", "estremi": f"Cass. civ., Sez. 2, n. {n}/2021", "passage": passage}


@pytest.fixture
def narrow_on(monkeypatch):
    monkeypatch.setenv("FOUND_LISTED", "true")
    monkeypatch.setenv(FL.NARROW_FLAG, "true")


def test_narrow_no_other_norms(narrow_on):
    work = {"mains": ["1490 c.c."], "companions": {}}
    got = FL.norms_block("Art. 1490 c.c.", ["1490 c.c.", "2043 c.c."], work, [], {})
    assert FL.GROUP_OTHER not in got["text"] and FL.GROUP_ALL not in got["text"]
    assert "2043" not in got["text"] and "1490" in got["text"]


def test_narrow_passages_first_bare_capped(narrow_on, monkeypatch):
    monkeypatch.setenv("RULINGS_LISTED_PER_ARTICLE", "2")
    monkeypatch.setenv(FL.BARE_SETTING, "1")
    after = {"1490 c.c.": [_ruling(1), _ruling(2), _ruling(3, "Passo tre."), _ruling(4, "Passo quattro."),
                           _ruling(5, "Passo cinque.")],
             "1491 c.c.": []}
    got = FL.rulings_block(after, {"mains": ["1490 c.c.", "1491 c.c."], "companions": {}}, [])
    lines = [x for x in got["text"].splitlines() if x.startswith("- ")]
    assert [re.search(r"n\. (\d+)/", x).group(1) for x in lines] == ["3", "4", "1"]
    assert got["with_passage"] == 2 and got["without_passage"] == 1
    assert "1491" not in got["text"]                                         # no empty heading


def test_narrow_no_empty_group_heading(narrow_on):
    work = {"mains": ["1490 c.c.", "1453 c.c."], "companions": {}}
    got = FL.norms_block("Art. 1490 c.c.", ["1490 c.c."], work, [], {})
    assert got["text"].count("**") == 2 and "1453" not in got["text"]


def test_narrow_off_is_59(monkeypatch):
    monkeypatch.setenv("FOUND_LISTED", "true")
    monkeypatch.delenv(FL.NARROW_FLAG, raising=False)
    got = FL.norms_block("Art. 1490 c.c.", ["1490 c.c.", "2043 c.c."], {"mains": ["1490 c.c."], "companions": {}},
                         [], {})
    assert FL.GROUP_ALL in got["text"] and "2043" in got["text"]


# --- part 7: WRITER_LENGTH --------------------------------------------------------------------------------------------

@pytest.fixture
def length_on(monkeypatch):
    monkeypatch.setenv(WL.FLAG, "true")


def test_words_sent_parsed():
    assert WL.words_sent("Scrivi. Massimo 2.000 parole.") == 2000 and WL.words_sent("Scrivi.") is None


def test_logged_limit_equals_setting(length_on, monkeypatch, vlogged):
    monkeypatch.setenv("WRITER_MAX_WORDS", "2000")
    system = O.with_words("Scrivi il parere. " + O.words_limit(O.MAX_WORDS))
    rec = WL.log({}, system, {"finish_reason": "stop", "tokens_in": 10, "tokens_out": 50, "max_tokens": 3000},
                 "Testo " * 40, {"thinking": False})
    assert rec["words_limit_sent"] == rec["words_setting"] == 2000
    assert rec["finish_reason"] == "stop" and rec["tokens_out"] == 50 and rec["body_words"] == 40
    assert _one(vlogged, WL.EVENT) == rec


def test_thinking_does_not_eat_the_reply(length_on, monkeypatch):
    from src.rag import ai_chat
    monkeypatch.setattr(WL, "thinking_asked", lambda: True)
    monkeypatch.setenv(WL.THINKING_SETTING, "4000")
    assert WL.sent_tokens(3000) == 3000 + 4000 - ai_chat.THINKING_EXTRA_TOKENS
    sent = []
    seen = [{"finish_reason": "length", "tokens_out": 3000 + 4000}, {"finish_reason": "stop", "tokens_out": 9000}]

    def fn(m, cap):
        sent.append(cap)
        return "Risposta breve." if len(sent) == 1 else "Risposta intera. " * 100
    monkeypatch.setattr(O, "reply_seen", lambda: seen[len(sent) - 1])
    raw, info = WL.call(fn, [], 3000, True)
    assert info["retried"] and raw.startswith("Risposta intera")
    # the retry's cap leaves the reply its whole 3000 on top of the reasoning taken
    reasoning = info["reasoning_tokens_first"]
    assert info["retry_max_tokens"] == 3000 + int(reasoning * WL.REASONING_MARGIN) - 4000
    assert sent[1] - (sent[1] - info["retry_max_tokens"]) >= 3000


def test_no_thinking_no_retry(length_on, monkeypatch):
    monkeypatch.setattr(WL, "thinking_asked", lambda: False)
    monkeypatch.setattr(O, "reply_seen", lambda: {"finish_reason": "length", "tokens_out": 3000})
    raw, info = WL.call(lambda m, cap: "x", [], 3000, True)
    assert raw == "x" and not info["retried"]
    assert WL.sent_tokens(3000) == 3000


def test_outcome_min_words(monkeypatch, need_on):
    plan = {"outcomes": [{"lead": "x"}]}
    monkeypatch.setenv(WP.MIN_WORDS_SETTING, "300")
    monkeypatch.delenv(WL.FLAG, raising=False)
    assert "300" not in WP.rule(plan)                                       # only with WRITER_LENGTH
    monkeypatch.setenv(WL.FLAG, "true")
    assert WP.RULE_MIN_WORDS.format(n=300) in WP.rule(plan)
    monkeypatch.setenv(WP.MIN_WORDS_SETTING, "0")
    assert "parole" not in WP.rule(plan).replace(WP.RULE, "")


# --- repairs ----------------------------------------------------------------------------------------------------------

def test_article_days_reads_own_figures():
    days = FE.article_days(["Chiunque ... è punito con la reclusione da sei mesi a tre anni."])
    assert 180 in days and 1080 in days


def test_json_events_not_cut(capsys):
    big = {"readers_changed": ["x" * 300] * 3, "nested": {"a": "y" * 500}}
    verbose_logger._emit("sentences", big)
    line = next(x for x in capsys.readouterr().out.splitlines() if "[VERBOSE:sentences]" in x)
    assert json.loads(line.split("[VERBOSE:sentences] ", 1)[1]) == big
    for e in ("sentences", "judging_fixed", "judging_unjudged", "writer_call", "client_position", "writer_plan"):
        assert e in verbose_logger.JSON_EVENTS


# --- end to end: the fixture's answer, each switch alone (with its .59 prerequisite), all seven, all off -------------

import _fixture_79_15_0 as H                       # noqa: E402
import test_v79_15_0_fixture_civil as CIVIL        # noqa: E402
import test_v79_15_0_fixture_penal as PENAL        # noqa: E402

E2E_NOTES = {"civil": [{"id": "caparra", "status": "draft", "rito": ["civile"], "min_groups": 1, "title": "Caparra",
                        "groups": [["1385 c.c."]], "fetch": ["1453 c.c."], "facts": ["Una caparra fu versata."],
                        "branches": [_branch("recesso", ["Si recede."], "1385 c.c.", "Recesso"),
                                     _branch("risoluzione", ["Si chiede la risoluzione."], "1453 c.c.", "Risoluzione")],
                        "text": "Testo inventato."}],
             "penal": [{"id": "cassa", "status": "draft", "rito": ["penale"], "min_groups": 1, "title": "Cassa",
                        "groups": [["646 c.p.", "624 c.p."]], "fetch": ["62-bis c.p."], "facts": ["Denaro trattenuto."],
                        "branches": [_branch("app", ["Lo aveva già."], "646 c.p.", "Appropriazione"),
                                     _branch("furto", ["Lo ha preso."], "624 c.p.", "Furto")],
                        "text": "Linea principale: art. 646 c.p."}]}
BASE = {"DISTINCTION_NOTES": "all", "NOTE_FACTS_EACH": "true", "NOTE_BRANCHES": "true", "LINE_STEP": "true",
        "NOTES_DIR_LOAD": "true", "OPINION_WRITER": "true", "REQUEST_TYPES": "true"}
NEEDS = {"CLIENT_POSITION_ALWAYS": ("CLIENT_POSITION",), "COMPANION_BY_LIFT": ("ARTICLES_IN_GROUPS",),
         "OUTCOMES_NEED_FACT": ("WRITER_PLAN",), "FOUND_LISTED_NARROW": ("FOUND_LISTED",)}
OWN_EVENTS = {"SENTENCES_WHOLE": IR.PIECES_EVENT, "JUDGING_FIXED": JF.EVENT, "WRITER_LENGTH": WL.EVENT}
SIDE_STARTS = ("Il parere è scritto per", CP.SIDE_LINE_NO_CLIENT)


def _judge(messages, max_tokens):
    h = messages[-1].content
    sid = re.search(r"^(S\d+) ", h, re.MULTILINE).group(1)
    out = []
    for block in h.split("\n\n[")[1:]:
        obj = {"nota": re.match(r"(?:Nota|Note) ([A-Z])\]", block).group(1)}
        for key, _ in re.findall(r"^([FN]\d|B\d+\.W\d+) (.+)$", block, re.MULTILINE):
            obj[key] = "no" if key.startswith("N") else sid
        out.append(obj)
    return json.dumps(out)


def _run(name, flags, monkeypatch, tmp_path):
    where = tmp_path / "note"
    where.mkdir()
    (where / "a.json").write_text(json.dumps(E2E_NOTES[name], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("NOTES_DIR", str(where))
    DN._DIR_MERGED.clear()
    monkeypatch.setattr(DN, "data_notes", lambda: [])
    monkeypatch.setattr(DN, "_facts_call", _judge)
    asked = []

    def call(m, t):
        asked.append([x.content for x in m])
        return "## 1. Linea principale\n\nTesto inventato sul caso. " * 3
    monkeypatch.setattr(O, "_default_call", call)
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "none"))
    JF._LAST[0] = None
    case = CIVIL if name == "civil" else PENAL

    class C:
        pass
    c = C()
    for k in dir(case):
        if not k.startswith("__"):
            setattr(c, k, getattr(case, k))
    c.ENV = {**dict(getattr(case, "ENV", None) or {}), **BASE, **{f: "true" for f in flags}}
    run = H.run(monkeypatch, tmp_path, c)
    return run, asked


def _with_needs(new):
    return tuple(dict.fromkeys([x for f in new for x in NEEDS.get(f, ())] + list(new)))


@pytest.mark.parametrize("name", ["civil", "penal"])
@pytest.mark.parametrize("new", [()] + [(f,) for f in NEW] + [NEW])
def test_e2e_each_switch(name, new, monkeypatch, tmp_path):
    flags = _with_needs(new)
    run, asked = _run(name, flags, monkeypatch, tmp_path)
    events = run["events"]
    seen = [e for e, _, _ in events]
    for f, event in OWN_EVENTS.items():
        if f in new:
            assert seen.count(event) >= 1, (f, event)
        else:
            assert event not in seen, (f, event)
    assert JF.UNJUDGED_EVENT not in seen
    answer = str(run["answer"])
    if "JUDGING_FIXED" in new:
        assert seen.count(JF.EVENT) == 1
        rec = next(d for e, d, _ in events if e == JF.EVENT)
        assert all(v["temperature"] in (0, None) for k, v in rec["calls"].items() if k != "writer")
    if "SENTENCES_WHOLE" in new:
        assert seen.count(IR.PIECES_EVENT) == 1
    if "CLIENT_POSITION_ALWAYS" in new:
        assert sum(answer.count(s) for s in SIDE_STARTS) == 1, answer[:400]
        assert CP.NOT_ESTABLISHED not in answer
        rec = next(d for e, d, _ in events if e == CP.EVENT)
        assert "decided_by" in rec
    else:
        assert CP.SIDE_LINE_NO_CLIENT not in answer and "Il parere è scritto per" not in answer
    if "COMPANION_BY_LIFT" in new:
        rec = next((d for e, d, _ in events if e == AG.EVENT), None)
        assert rec is None or "lift_seconds" in rec or (rec.get("why") and not rec["mains"])
    if "OUTCOMES_NEED_FACT" in new:
        rec = next((d for e, d, _ in events if e == WP.EVENT), None)
        assert rec is None or "dropped_outcomes" in rec
    if "FOUND_LISTED_NARROW" in new:
        assert FL.GROUP_OTHER not in answer and FL.GROUP_ALL not in answer
        rec = next((d for e, d, _ in events if e == FL.EVENT), None)
        assert rec is None or rec.get("narrow") is True
    if "WRITER_LENGTH" in new:
        rec = next(d for e, d, _ in events if e == WL.EVENT)
        assert rec["words_limit_sent"] == rec["words_setting"]
    if not new:
        for e in (JF.EVENT, IR.PIECES_EVENT, WL.EVENT):
            assert e not in seen
