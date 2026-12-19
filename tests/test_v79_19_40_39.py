"""79.19.40.39 -- search finds, the fit check decides, the writer uses what the fit check approved. Part 1: the fit's
feed after the line step (GENERAL_PART_GATE, FIT_GRADE2, FIT_SAME_UNIT, NAME_STEP_BY_MEANING, WRITER_APPROVED,
FIT_MAX_VERDICTS) and no silent loss; part 2: repairs under REQUEST_TYPES (generic act names, the client's settled
role, the reply to a pending question, the act's labels and articles, the appended grounds' place, the opinion's offer
of the act, the rulings passed to the brief); part 3: the scanned quote by similarity, one source for the role, the
investigation kinds. Synthetic fixtures only: invented names (Alfa, Beta, Caio, Tizio, Mevio), invented articles and
laws, no real matter, no model, no graph.
"""

import os
import sys
import time
import threading
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

import conftest  # noqa: E402
from src.rag import act_drafting as AD  # noqa: E402
from src.rag import analysis_step as AS  # noqa: E402
from src.rag import applicability as AP  # noqa: E402
from src.rag import case_frame as CF  # noqa: E402
from src.rag import fit_feed as FF  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import read_procedural as RP  # noqa: E402
from src.rag import request_blueprint as RB  # noqa: E402
from src.rag import verbose_logger  # noqa: E402


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.setenv("ACT_DRAFTING", "true")   # 79.19.40.41: drafting from a case is its own switch


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


def _row(label, text="Testo sintetico dell'articolo."):
    num, code = flow._parse_label(label)
    return {"_article": (num, code), "s": {"name": num, "plain_text": text, "titolo_articolo": f"Rubrica {num}"},
            "d": {"name": "Codice civile", "id": "doc-cc"}}


SENTS = [{"id": "S1", "text": "Alfa consegna a Beta merce difettosa.", "certainty": "certo", "source": "caso"},
         {"id": "S2", "text": "Beta chiede il risarcimento del danno.", "certainty": "certo", "source": "caso"}]


def _verdict(fit, state="verified"):
    return {"fit": fit, "state": state, "failing": "", "why": "", "contradicts": []}


# --- the switches ---------------------------------------------------------------------------------------------------------

def test_switches_and_defaults():
    assert {"GENERAL_PART_GATE", "FIT_GRADE2", "FIT_SAME_UNIT", "NAME_STEP_BY_MEANING", "WRITER_APPROVED"} <= \
        conftest.FLAGS
    assert FF.general_part_gate_on() is True            # the gate as today
    assert not (FF.grade2_on() or FF.same_unit_on() or FF.name_step_on() or FF.approved_on() or FF.bound_on())
    assert (FF.same_unit_k(), FF.name_step_k(), FF.approved_cap(), FF.must_address_n(), FF.max_verdicts()) == \
        (4, 3, 15, 8, 60)
    assert CF.quote_match_min() == 0.9


def test_all_off_nothing_changes():
    state = {"records": {"1001 c.c.": {"grade": 2}}, "general_part_open": ["40 c.p."]}
    assert FF.after_line(state, None, {}, [], set()) == []
    assert "fit_feed" not in state and "fit_budget" not in state
    assert FF.first_labels(state, ["1001 c.c.", "40 c.p."]) == ["1001 c.c.", "40 c.p."]
    material = {"lines": ["1001 c.c."], "grade2": [], "grade2_withheld": ["1002 c.c."]}
    assert FF.writer_material(state, material) == material
    assert FF.must_address(state, material) == []


# --- 1a, 1f: the bound and the order -----------------------------------------------------------------------------------------

def test_1a_the_gate_open_general_part_held_back_from_the_first_fit(monkeypatch):
    monkeypatch.setenv("GENERAL_PART_GATE", "false")
    state = {"general_part_open": ["40 c.p."]}
    assert FF.first_labels(state, ["1001 c.c.", "40 c.p."]) == ["1001 c.c."]
    assert state["fit_budget"]["judged"] == 1


def test_1f_the_feed_order_and_the_bound(monkeypatch, logged):
    monkeypatch.setenv("FIT_GRADE2", "true")
    monkeypatch.setenv("NAME_STEP_BY_MEANING", "true")
    monkeypatch.setenv("GENERAL_PART_GATE", "false")
    monkeypatch.setenv("FIT_MAX_VERDICTS", "5")
    records = {"2001 c.c.": {"grade": 2}, "3001 c.c.": {"grade": 3}, "2002 c.c.": {"grade": 2}}
    state = {"records": records, "sentences": SENTS, "general_part_open": ["41 c.p."],
             "first_read_search": {"hits": {"vizio della cosa": []}, "claims": {"vizio della cosa": "merce difettosa"},
                                   "codes": ["c.c."], "laws": []}}
    rows = [_row(x) for x in list(records) + ["41 c.p.", "4001 c.c.", "4002 c.c."]]
    seen = []

    def judge(st, posture, labels, have):
        seen.extend(labels)
        return {x: _verdict("si") for x in labels}

    FF.after_line(state, None, {}, rows, set(), judge=judge,
                  nearest=lambda q, codes, names, n: [("4001", "c.c."), ("4002", "c.c.")])
    # grade 3, then grade 2, then the name step by meaning, then the general part -- cut at 5
    assert seen == ["3001 c.c.", "2001 c.c.", "2002 c.c.", "4001 c.c.", "4002 c.c."]
    assert state["fit_budget"]["left_out"] == [{"article": "41 c.p.", "source": FF.SRC_GENERAL}]
    assert [e for e, _ in logged].count("fit_budget") == 1
    assert state["name_step"]["institutes"][0]["by"] == "meaning"
    assert state["name_step"]["institutes"][0]["verdicts"] == {"4001 c.c.": "si", "4002 c.c.": "si"}


def test_1f_sixty_candidates_eight_calls_in_two_waves(monkeypatch):
    """Part 1's cost: 60 candidates -> ceil(60 / batch 8) = 8 fit calls, 4 at once -> two waves (the seconds about two
    calls' latency); a stub of known latency stands for the model."""
    monkeypatch.setenv("FIT_GRADE2", "true")
    latency = 0.05
    calls = []
    lock = threading.Lock()

    def stub(messages, kwargs):
        with lock:
            calls.append(time.time())
        time.sleep(latency)
        return '{"giudizi": []}'

    monkeypatch.setattr(AP, "_default_call", stub)
    labels = [f"{5000 + i} c.c." for i in range(60)]
    state = {"records": {x: {"grade": 2} for x in labels}, "sentences": SENTS}
    t0 = time.time()
    FF.after_line(state, None, {"role": ""}, [_row(x) for x in labels], set())
    seconds = time.time() - t0
    assert len(calls) == 8
    assert state["fit_budget"]["judged"] == 60 and state["fit_budget"]["left_out"] == []
    assert seconds < 8 * latency + 2.0


def test_1f_past_the_bound_nothing_is_judged_or_delivered(monkeypatch):
    monkeypatch.setenv("FIT_GRADE2", "true")
    monkeypatch.setenv("WRITER_APPROVED", "true")
    labels = [f"{6000 + i} c.c." for i in range(70)]
    state = {"records": {x: {"grade": 2} for x in labels}, "sentences": SENTS}
    FF.after_line(state, None, {}, [_row(x) for x in labels], set(),
                  judge=lambda st, p, ls, h: {x: _verdict("si") for x in ls})
    assert len(state["fit_budget"]["left_out"]) == 10
    out = FF.writer_material(state, {"lines": [], "grade2": labels})
    left = {x["article"] for x in state["fit_budget"]["left_out"]}
    assert not left & set(out["approved"])


# --- 1b ---------------------------------------------------------------------------------------------------------------------

def test_1b_a_withheld_grade2_delivered_on_si_or_dipende_and_the_rest_named(monkeypatch):
    monkeypatch.setenv("FIT_GRADE2", "true")
    state = {"applicability": {"verdicts": {"7001 c.c.": _verdict("si"), "7002 c.c.": _verdict("dipende"),
                                            "7003 c.c.": _verdict("no")}}}
    out = FF.writer_material(state, {"lines": [], "grade2": [], "grade2_withheld": ["7001 c.c.", "7002 c.c.",
                                                                                     "7003 c.c.", "7004 c.c."]})
    assert out["grade2"] == ["7001 c.c.", "7002 c.c."]
    assert out["grade2_withheld"] == ["7003 c.c.", "7004 c.c."]
    assert out["grade2_withheld_why"] == {"7003 c.c.": "giudizio: no", "7004 c.c.": "non giudicato"}


# --- 1c ---------------------------------------------------------------------------------------------------------------------

UNIT_ROWS = [{"unit": "u1", "level": "SEZIONE", "unit_name": "Sezione I", "name": n, "heading": h}
             for n, h in (("8001", "Fatto principale"), ("8002", "Causa di esclusione"), ("8003", "Riduzione"),
                          ("8004", "Estinzione"))] + \
    [{"unit": "u2", "level": "CAPO", "unit_name": "Capo I", "name": n, "heading": "Altro"} for n in ("8001", "8009")]


def test_1c_the_smallest_unit_and_one_call_by_numbers(monkeypatch, logged):
    monkeypatch.setenv("FIT_SAME_UNIT", "true")
    unit = FF.smallest_unit(UNIT_ROWS, "8001")
    assert unit["level"] == "SEZIONE" and [h["number"] for h in unit["headings"]] == ["8002", "8003", "8004"]
    asked = []

    def call(messages):
        asked.append(messages)
        return '{"scelte": ["R1", "R3", "R9"]}'

    state = {"sentences": SENTS, "applicability": {"verdicts": {"8004 c.c.": _verdict("si")}}}
    got = FF.same_unit(state, "8001 c.c.", {flow._key(("8001", "c.c.")): _row("8001 c.c.")},
                       query=lambda doc, num: UNIT_ROWS, call=call)
    assert got == ["8002 c.c.", "8004 c.c."]                    # R9 is no heading: dropped
    assert len(asked) == 1 and "R1 art. 8002" in asked[0][1].content
    log = dict(logged)["same_unit"]
    assert log["headings_n"] == 3 and log["already_present"] == ["8004 c.c."] and log["unit"] == "SEZIONE Sezione I"


def test_1c_an_invalid_reply_adds_nothing_and_the_call_owns_its_format():
    state = {"sentences": SENTS}
    assert FF.same_unit(state, "8001 c.c.", {flow._key(("8001", "c.c.")): _row("8001 c.c.")},
                        query=lambda doc, num: UNIT_ROWS, call=lambda m: "nessuna") == []
    assert state["same_unit"]["why"] == "risposta non valida"
    assert FF.same_unit_kwargs()["response_format"] == {"type": "json_object"}
    assert "response_format" not in AP.base_kwargs()


# --- 1d ---------------------------------------------------------------------------------------------------------------------

def test_1d_by_word_when_the_word_match_kept_one_by_meaning_when_all_refused(monkeypatch):
    monkeypatch.setenv("NAME_STEP_BY_MEANING", "true")
    state = {"first_read_search": {"hits": {"vendita": ["1470 c.c."], "garanzia": ["1490 c.c."], "recesso": []},
                                   "claims": {"garanzia": "la merce era difettosa"}, "codes": ["c.c."], "laws": []},
             "applicability": {"verdicts": {"1490 c.c.": _verdict("no")}}}
    queries = []

    def nearest(query, codes, names, n):
        queries.append((query, tuple(codes), n))
        return [("1495", "c.c."), ("1492", "c.c."), ("1494", "c.c."), ("1497", "c.c.")]

    got = FF.name_step(state, nearest)
    by = {e["name"]: e for e in state["name_step"]["institutes"]}
    assert by["vendita"]["by"] == "word"
    assert by["garanzia"]["by"] == "meaning" and by["garanzia"]["candidates"] == ["1495 c.c.", "1492 c.c.",
                                                                                   "1494 c.c."]
    assert by["recesso"]["by"] == "meaning"
    assert queries[0] == ("garanzia. la merce era difettosa", ("c.c.",), 3)
    assert ("1495 c.c.", "garanzia") in got


# --- 1e ---------------------------------------------------------------------------------------------------------------------

def test_1e_lines_first_si_before_dipende_by_rank_and_the_cap(monkeypatch, logged):
    monkeypatch.setenv("WRITER_APPROVED", "true")
    monkeypatch.setenv("WRITER_APPROVED_CAP", "3")
    state = {"records": {"9003 c.c.": {"rerank": 2}, "9002 c.c.": {"rerank": 1}, "9004 c.c.": {"rerank": 3},
                         "9005 c.c.": {"rerank": 4}},
             "applicability": {"verdicts": {"9002 c.c.": _verdict("dipende"), "9003 c.c.": _verdict("si"),
                                            "9004 c.c.": _verdict("si"), "9005 c.c.": _verdict("si", "unverified"),
                                            "9001 c.c.": _verdict("si")}}}
    out = FF.writer_material(state, {"lines": ["9001 c.c."], "grade2": ["9002 c.c.", "9004 c.c."],
                                     "grade3": ["9003 c.c.", "9005 c.c."], "general_part": []})
    assert out["approved"] == ["9003 c.c.", "9004 c.c.", "9002 c.c."]
    assert out["grade2"] == [] and out["grade3"] == []
    assert out["approved_fit"] == {"9003 c.c.": "si", "9004 c.c.": "si", "9002 c.c.": "dipende"}
    assert state["writer_approved"]["not_approved"] == 1
    assert FF.must_address(state, out) == ["9001 c.c.", "9003 c.c.", "9004 c.c."]


def test_1e_duty_argued_set_aside_ignored_and_the_repair_placed():
    text = ("## Analisi\n\nL'art. 9001 c.c. si applica: la merce era difettosa.\n\nL'art. 9003 c.c. non si applica "
            "perché manca il contratto.\n\n## Conclusioni\n\nSi conclude.")
    got = FF.duty(text, ["9001 c.c.", "9003 c.c.", "9004 c.c."])
    assert got["argued"] == ["9001 c.c."] and got["set_aside"] == ["9003 c.c."] and got["ignored"] == ["9004 c.c."]
    placed = FF.placed(text, "L'art. 9004 c.c. non rileva perché manca il danno.")
    assert placed.index(FF.REPAIR_HEAD) < placed.index("## Conclusioni")
    assert "Articoli da trattare" in FF.must_block(["9001 c.c."])


# --- 1g: every article of a synthetic pool ends with a fate ------------------------------------------------------------------

def test_1g_every_pool_article_has_a_fate(logged):
    state = {
        "retrieved": ["101 c.c.", "102 c.c.", "103 c.c.", "104 c.c.", "105 c.c.", "106 c.c.", "107 c.c.", "108 c.c.",
                      "109 c.c.", "110 c.c.", "111 c.c.", "112 c.c."],
        "applicability": {"verdicts": {"101 c.c.": _verdict("si")}, "not_judged": ["102 c.c."],
                          "judgments": [{"article": "110 c.c.", "state": "skipped",
                                         "reason": "testo dell'articolo mancante"}]},
        "gate_of": {"103 c.c.": "grading", "104 c.c.": "general_part_gate"},
        "pool_fates": {"105 c.c.": {"step": "prune_abrogated", "why": "abrogato"}},
        "fit_budget": {"limit": 1, "judged": 1, "left_out": [{"article": "106 c.c.", "source": "grado_2"}]},
        "fit_feed": {"skipped": [{"article": "107 c.c.", "why": "escluso (abrogato o rimosso)"}],
                     "no_text": ["108 c.c."], "sources": {}},
        "records": {"109 c.c.": {"dropped": "grado 1"}, "111 c.c.": {"grade": 2}},
        "round1_graded": {"112 c.c.": 1},
    }
    got = FF.log_fates(state)
    assert set(got) == set(state["retrieved"]) - {"101 c.c."}
    assert all(v["why"] != FF.FATE_UNRECORDED and v["step"] for v in got.values())
    assert state["block_counters"]["pool_fates_unrecorded"] == 0
    assert [e for e, _ in logged].count("article_fate") == 11
    assert got["103 c.c."]["why"] == "voto 0 della graduazione"
    assert got["106 c.c."]["step"] == "fit_budget"


def test_1g_an_article_no_step_recorded_is_counted():
    state = {"retrieved": ["120 c.c."]}
    assert FF.log_fates(state)["120 c.c."]["why"] == FF.FATE_UNRECORDED
    assert state["block_counters"]["pool_fates_unrecorded"] == 1


# --- 2a ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("ending", ["Si rediga l'atto ritenuto più idoneo.", "Si rediga l'atto più adeguato.",
                                    "Si rediga l'atto giudiziale più adeguato.", "Si rediga l'atto necessario.",
                                    "Si rediga l'atto idoneo."])
def test_2a_generic_phrases_are_no_act_name(ending):
    assert RB.act_reading(ending) == {"named": False, "name": ""}


def test_2a_a_real_name_stays_named():
    assert RB.act_reading("Si rediga l'atto di citazione.")["named"] is True


# --- 2b / 3b: the settled role ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,name,kind", [
    ("Delta S.r.l. è stata citata in giudizio da Gamma.", "Delta S.r.l.", "defence"),
    ("Gamma ha convenuto Delta S.r.l. davanti al Tribunale.", "Delta S.r.l.", "defence"),
    ("A Caio è stato notificato un decreto ingiuntivo.", "Caio", "defence"),
    ("Il Comune ha irrogato una sanzione nei confronti della società Omega.", "Omega", "defence"),
    ("Mevio, imputato del reato, chiede un parere.", "Mevio", "defence"),
    ("Tizio intende citare in giudizio Caio per i danni.", "Tizio", "claim"),
])
def test_2b_what_the_case_says_is_done_to_or_by_the_client(text, name, kind):
    got = RB.role_evidence(text, name)
    assert got[kind] and not got["defence" if kind == "claim" else "claim"]


def _state(client, text, family="civile", role="attore"):
    return {"intake": {"blueprint": {"client": client}}, "posture": {"family": family, "role": role},
            "text": text}


def test_2b_a_client_with_a_claim_against_is_never_attore(on, logged):
    state = _state("Delta S.r.l.", "Gamma ha citato in giudizio Delta S.r.l. per il prezzo; Delta S.r.l. ha chiesto "
                   "una perizia.")
    got = RB.settle_role(state, state["text"])
    assert got["role"] == "convenuto" and got["side"] == AS.SIDE_DEFENCE and got["by"] == RB.BY_TEXT
    assert state["posture"]["role"] == "convenuto"
    assert dict(logged)[RB.ROLE_EVENT]["was"] == "attore"


def test_2b_penal_convicted_appealing_is_the_defence(on):
    state = _state("Tizio", "Tizio ha impugnato la sentenza che lo ha condannato per lesioni.", "penale", "")
    assert RB.settle_role(state, state["text"])["role"] == "imputato"


def test_2b_never_neutro_with_a_blueprint_client(on):
    state = _state("Alfa", "Alfa e Beta hanno firmato un contratto.", "civile", "")
    got = RB.settle_role(state, state["text"])
    assert got["role"] in ("attore", "convenuto") and got["side"] in (AS.SIDE_CLAIMANT, AS.SIDE_DEFENCE)
    assert AS.client_side({}, "Alfa", [], got["side"])[0] != AS.SIDE_NEUTRAL


def test_2b_off_or_no_client_nothing_settled(monkeypatch):
    state = _state("Delta", "Gamma ha citato Delta.")
    assert RB.settle_role(state, state["text"]) is None and RB.settled_role(state) == {}
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.setenv("ACT_DRAFTING", "true")   # 79.19.40.41: drafting from a case is its own switch
    state = _state(RB.UNKNOWN, "Gamma ha citato Delta.")
    assert RB.settle_role(state, state["text"]) is None


def test_3b_the_side_the_header_and_the_roles_read_the_settled_role(on):
    state = _state("Delta", "Gamma ha citato in giudizio Delta.")
    RB.settle_role(state, state["text"])
    frame = {"ruolo": {"valore": "attore", "intake": "attore"}}
    assert AS.client_side(frame, "Delta", ["attore"], "difesa") == (AS.SIDE_DEFENCE, "ruolo stabilito")
    roles = flow.client_roles(state)            # the settled role in the frame's words (its synonyms), no other
    assert roles[0] == "convenuto" and "attore" not in roles
    assert flow.followup_side(state) == "convenuto"


def test_2b_no_qualification_heavier_than_the_charge(on, monkeypatch):
    from src.rag import posture as P
    pena = {"10 c.p.": 5.0, "11 c.p.": 12.0, "12 c.p.": 3.0}
    monkeypatch.setattr(P, "max_pena", lambda label, rows: pena.get(label))
    state = _state("Tizio", "Tizio è stato rinviato a giudizio.", "penale", "")
    RB.settle_role(state, state["text"])
    assert RB.heavier_than_charge(state, ["11 c.p.", "12 c.p.", "13 c.p."], [], "10 c.p.") == ["11 c.p."]
    claimant = _state("Tizio", "Tizio intende querelare Caio.", "penale", "")
    RB.settle_role(claimant, claimant["text"])
    assert RB.heavier_than_charge(claimant, ["11 c.p."], [], "10 c.p.") == []


# --- 2c ---------------------------------------------------------------------------------------------------------------------

PENDING = {"stage": AD.STAGE_QUESTION, "brief": {"atto": "", "motivi": []}, "premise": "Premessa.",
           "choice": {"source": AD.SOURCE_ASKED, "acts": [
               {"name": "comparsa di costituzione", "article": "167 c.p.c.", "why": "il cliente è convenuto"},
               {"name": "atto di appello", "article": "342 c.p.c.", "why": "la sentenza è di primo grado"}]}}


@pytest.mark.parametrize("reply,name,by", [
    ("2", "atto di appello", "numero"), ("il primo", "comparsa di costituzione", "numero"),
    ("la comparsa di costituzione", "comparsa di costituzione", "nome"),
    ("un ricorso per decreto ingiuntivo", "ricorso per decreto ingiuntivo", "nome dell'atto")])
def test_2c_the_reply_read_first_as_the_answer(on, reply, name, by):
    got = AD.answered(PENDING, reply)
    assert got["name"] == name and got["by"] == by


def test_2c_no_answer_and_the_question_again(on):
    assert AD.answered(PENDING, "non saprei") is None
    assert AD.answered(PENDING, "sì") is None                # two acts: «sì» names none
    assert AD.REASK_LEAD in AD.reask(PENDING) and "atto di appello" in AD.reask(PENDING)


def test_2c_the_answer_becomes_the_act_s_prep(on):
    prep = AD.from_answer(PENDING, AD.answered(PENDING, "2"))
    assert prep["brief"]["atto"] == "atto di appello" and prep["brief"]["atto_articolo"] == "342 c.p.c."
    assert prep["choice"]["act"]["name"] == "atto di appello" and prep["choice"]["source"] == AD.SOURCE_TABLE
    assert prep["material"] == {}


def test_2c_no_case_no_pending_question_no_opinion(on):
    from src.rag import intake
    out = RB.applied({"deliverable": "parere", "route": intake.CASE_FIRST}, "Mi serve un parere, per favore.",
                     call=lambda m: '{"asked": "parere", "also": [], "sentence": "S1"}')
    assert out["blueprint"]["given"] == "niente" and out["route"] == RB.ROUTE_ASK
    assert RB.ASK_CASE


# --- 2d ---------------------------------------------------------------------------------------------------------------------

def test_2d_no_internal_labels_and_only_given_articles():
    log = {}
    text = AD.labels_out("Ai sensi dell'art. 112.0.0 c.p.c. (S3, S4) e della sezione 24.0.0 si chiede.", log)
    assert "112.0.0" not in text and "S3" not in text and "24.0.0" not in text and "art. 112 c.p.c." in text
    assert log.get("labels_removed")
    kept, removed = AD.articles_only("Si applica l'art. 2043 c.c. al caso. Rileva anche l'art. 1218 c.c. nel merito.",
                                     ["2043 c.c."])
    assert "2043" in kept and "1218" not in kept and removed
    assert AD.FACTS_FIXED.startswith("I fatti della scheda sono fissi")


# --- 2e ---------------------------------------------------------------------------------------------------------------------

def test_2e_the_grounds_alone_before_the_conclusions_else_before_the_signature():
    assert AD.grounds_only("## Motivi\n\nPrimo motivo.\n\n## Conclusioni\n\nAltro.") == "Primo motivo."
    draft = "ATTO\n\nFatto.\n\nCONCLUSIONI\n\nVoglia il giudice accogliere.\n\nAvv. [DA COMPILARE]"
    text, where = AD.place_grounds(draft, "Primo motivo.")
    assert where == AD.AT_CONCLUSIONS and text.index("Primo motivo.") < text.index("CONCLUSIONI")
    draft = "ATTO\n\nFatto.\n\nAltro fatto.\n\nLuogo, data\n\nAvv. [DA COMPILARE]"
    text, where = AD.place_grounds(draft, "Primo motivo.")
    assert where == AD.AT_SIGNATURE and text.index("Primo motivo.") < text.index("Luogo, data")


# --- 2f ---------------------------------------------------------------------------------------------------------------------

CASE = ("Alfa, titolare di una ditta, ha ricevuto da Beta una fornitura di merce difettosa il 3 marzo. Beta ora pretende "
        "il pagamento del prezzo e minaccia di agire in giudizio. ")


@pytest.mark.parametrize("ending", ["Si indichi la soluzione e l'atto più adeguato.",
                                    "Il candidato individui la soluzione e rediga l'atto giudiziale più adeguato.",
                                    "Si rediga un parere e l'atto più adeguato."])
def test_2f_the_solution_and_an_unnamed_act_is_a_parere_also_atto(on, ending):
    got = RB.read(CASE + ending, "", {}, call=lambda m: "{}", log=False)
    assert got["asked"] == "parere" and got["also"][:1] == ["atto"]


def test_2f_a_named_act_or_an_act_alone_unchanged(on):
    assert RB.read(CASE + "Si rediga l'atto di citazione.", "", {}, call=lambda m: "{}", log=False)["asked"] == "atto"
    assert RB.read(CASE + "Si rediga l'atto ritenuto più idoneo.", "", {}, call=lambda m: "{}",
                   log=False)["asked"] == "atto"


def test_2f_the_offer_line_names_the_act_only_when_the_table_gives_one(on):
    one = {"acts": [{"name": "comparsa di costituzione", "article": "167 c.p.c.", "why": ""}]}
    assert "comparsa di costituzione" in AD.offer_line(one)
    assert AD.offer_line(PENDING["choice"]) == AD.OFFER_LINE
    pending = AD.pending_of({"brief": {"atto": ""}, "choice": one, "premise": ""}, AD.STAGE_OFFER)
    assert AD.answered(pending, "sì")["name"] == "comparsa di costituzione"
    assert AD.answered(pending, "Sì, procedi pure")["name"] == "comparsa di costituzione"
    state = {"intake": {"blueprint": {"asked": "parere", "also": ["atto"]}}}
    assert flow.offers_act(state)
    assert not flow.offers_act({"intake": {"blueprint": {"asked": "parere", "also": []}}})


# --- 2g ---------------------------------------------------------------------------------------------------------------------

def test_2g_the_line_s_rulings_passed_on_to_the_brief(monkeypatch, logged):
    from src.rag import rulings
    monkeypatch.setattr(rulings, "line_fixed_set", lambda record, article, same: {
        "handed": [{"estremi": "Cass. civ., sez. II, 1 gennaio 2031, n. 1"}]})
    monkeypatch.setattr(AD, "_lines", lambda verified, defence=False: [   # .39.1 (part 4c): the defence argument
        ("principale", {"articolo": "1490 c.c.", "tesi": "vizi", "cita_fatti": []})])
    state = {"rulings_check": {}, "rulings_record": {"kept": [], "line_pool": {"1490 c.c.": []},
                                                     "on_rule_pool": {"1490 c.c.": [
                                                         {"estremi": "Cass. civ., sez. III, 2 febbraio 2031, n. 2"}]}},
             "posture": {}, "sentences": []}
    b = AD.brief(state, {})
    assert b["motivi"][0]["pronunce"] == ["Cass. civ., sez. II, 1 gennaio 2031, n. 1",
                                          "Cass. civ., sez. III, 2 febbraio 2031, n. 2"]
    assert dict(logged)["act_brief"]["rulings_from"] == {"kept": 0, "line": 1, "on_rule": 1}


# --- 3a ---------------------------------------------------------------------------------------------------------------------

def test_3a_the_quote_found_by_similarity_on_a_scan(logged):
    text = "Il Tribunale ha di-\nchiarato la nul1ità del contratto stipu1ato il 3 marzo 2031 tra le parti."
    assert CF.scan_found(text, "ha dichiarato la nullità del contratto stipulato il 3 marzo 2031")
    log = dict(logged)["frame_quote_match"]
    assert log["passed"] and log["score"] >= 0.9 and log["min"] == 0.9


def test_3a_a_number_never_passes_by_similarity():
    text = "Violazione degli artt. 12 e 13 del D.Lgs. 41/2031 accertata dalla polizia."
    assert not CF.scan_found(text, "Violazione degli artt. 12 e 13 del D.Lgs. 47/2031 accertata dalla polizia")
    assert CF.scan_found(text, "Violazione degli artt. 12 e 13 del D.Lgs. 4 1/2031 accertata dalla polizia")


def test_3a_the_minimum_is_a_setting(monkeypatch):
    monkeypatch.setenv("QUOTE_MATCH_MIN", "0.99")
    assert CF.quote_match_min() == 0.99
    monkeypatch.setenv("QUOTE_MATCH_MIN", "2")
    assert CF.quote_match_min() == 0.9


# --- 3c ---------------------------------------------------------------------------------------------------------------------

def test_3c_the_closed_list_of_investigation_kinds():
    assert RP.kind_of("perquisizione") == "perquisizione" and RP.kind_of("Sequestro") == "sequestro"
    assert RP.kind_of("udienza") == RP.KIND_OTHER
    assert "perquisizione" in RP.SYSTEM and "«tipo»" in RP.SYSTEM


def test_3c_each_kind_feeds_the_search():
    events = [{"kind": RP.KIND_OTHER, "quote": f"q{i}"} for i in range(4)] + \
        [{"kind": "perquisizione", "quote": "p"}, {"kind": "sequestro", "quote": "s"}]
    got = RP.kinds_first(events, 3)
    assert {e["kind"] for e in got[:3]} >= {"perquisizione", "sequestro"}
    assert RP.query_of({"quote": "fu perquisita l'auto", "institute": "perquisizione", "kind": "perquisizione"}) \
        .endswith(dict(RP.INVESTIGATION_KINDS)["perquisizione"])
    assert RP.kinds_first(events, 10) == events


# --- 2c / 2f: the API's turns --------------------------------------------------------------------------------------------------

class _Session:
    def __init__(self, messages=()):
        self.messages = list(messages)
        self.session_language, self.title, self._dirty, self.anchors = "it", "t", False, {}

    def add_message(self, role, content, metadata=None):
        from types import SimpleNamespace
        self.messages.append(SimpleNamespace(role=role, content=content, metadata=metadata))

    def _summarize_if_needed(self):
        return None


@pytest.fixture
def api(monkeypatch):
    import src.chatbot.api as api
    monkeypatch.setattr(api.chatbot, "_save_sessions", lambda *a, **k: None)
    monkeypatch.setattr(api, "vlog", lambda *a, **k: None)
    monkeypatch.setattr(api, "_get_cached_sections", lambda s: [])
    return api


def _asked(pending):
    from types import SimpleNamespace
    return _Session([SimpleNamespace(role="user", content="caso", metadata=None),
                     SimpleNamespace(role="assistant", content="domanda", metadata={"act_pending": pending})])


def _never(*a, **k):
    raise AssertionError("not called")


def test_api_2c_the_number_drafts_the_act_from_the_kept_brief(api, monkeypatch, on):
    import asyncio
    monkeypatch.setattr(flow, "single_shot", _never)
    seen = []
    monkeypatch.setattr(AD, "on_template", lambda prep, classify, gen, catalog: seen.append(prep) or {
        "used": AD.USED_SKELETON, "body": "ATTO", "line": "", "draft": "ATTO", "pending": None, "candidates": []})
    got = asyncio.run(api._act_variant_turn(_asked(dict(PENDING, brief={"atto": "", "motivi": [], "fatti": []})),
                                            "sid", "2", None, None))
    assert seen[0]["brief"]["atto"] == "atto di appello" and got.status_messages == ["act_mode"]
    assert "ATTO" in got.answer


def test_api_2c_no_answer_no_case_asked_again_once_then_a_new_request(api, monkeypatch, on):
    import asyncio
    monkeypatch.setattr(AD, "on_template", _never)
    session = _asked(dict(PENDING))
    got = asyncio.run(api._act_variant_turn(session, "sid", "non saprei", None, None))
    assert got.status_messages == ["act_question"] and AD.REASK_LEAD in got.answer
    assert session.messages[-1].metadata["act_pending"]["reasked"] is True
    assert asyncio.run(api._act_variant_turn(session, "sid", "non saprei", None, None)) is None


def test_api_2c_a_reply_with_its_own_case_is_a_new_request(api, monkeypatch, on):
    import asyncio
    monkeypatch.setattr(AD, "on_template", _never)
    story = ("Caio aveva prestato a Mevio la sua auto il 2 aprile. Mevio la restituiva danneggiata e si rifiutava di "
             "pagare la riparazione. Cosa può fare Caio?")
    assert asyncio.run(api._act_variant_turn(_asked(dict(PENDING)), "sid", story, None, None)) is None


def test_api_2f_the_offer_si_drafts_other_replies_go_on(api, monkeypatch, on):
    import asyncio
    one = {"source": AD.SOURCE_TABLE, "acts": [{"name": "comparsa di costituzione", "article": "167 c.p.c.",
                                                "why": "il cliente è convenuto"}]}
    pending = AD.pending_of({"brief": {"atto": "", "motivi": []}, "choice": one, "premise": ""}, AD.STAGE_OFFER)
    seen = []
    monkeypatch.setattr(AD, "on_template", lambda prep, classify, gen, catalog: seen.append(prep) or {
        "used": AD.USED_SKELETON, "body": "ATTO", "line": "", "draft": "ATTO", "pending": None, "candidates": []})
    assert asyncio.run(api._act_variant_turn(_asked(pending), "sid", "Quali sono i termini?", None, None)) is None
    got = asyncio.run(api._act_variant_turn(_asked(pending), "sid", "sì", None, None))
    assert seen[0]["brief"]["atto"] == "comparsa di costituzione" and got.status_messages == ["act_mode"]


def test_api_2f_the_opinion_keeps_its_offer(api, on):
    session = _Session()
    result = {"answer": "Parere.\n\nSe vuoi, posso redigere l'atto.", "kind": "answer", "state": {},
              "act_pending": {"stage": AD.STAGE_OFFER, "brief": {"atto": ""}, "choice": {}, "premise": ""}}
    api._interactive_reply(session, "sid", "caso", result, "single_shot")
    assert session.messages[-1].metadata["act_pending"]["stage"] == AD.STAGE_OFFER
    assert api._act_pending(session)["stage"] == AD.STAGE_OFFER


def test_api_2c_the_ask_reply(api, on):
    session = _Session()
    got = api._ask_case_reply(session, "sid", "Mi serve un parere.", {"route": RB.ROUTE_ASK})
    assert got.answer == RB.ASK_CASE and got.status_messages == ["ask_case"]
    assert session.messages[-1].metadata == {"type": "ask_case"}


def test_2f_act_offer_the_line_and_the_pending_from_the_kept_material(on, monkeypatch):
    one = {"source": AD.SOURCE_TABLE, "acts": [{"name": "comparsa di costituzione", "article": "167 c.p.c.",
                                                "why": "il cliente è convenuto"}]}
    monkeypatch.setattr(AD, "prepared", lambda state, seconds=0.0: {"brief": {"atto": "comparsa di costituzione"},
                                                                    "choice": one, "premise": "P", "state": state})
    state = {"intake": {"blueprint": {"asked": "parere", "also": ["atto"]}}, "act_material": {"case": "x"}}
    got = flow.act_offer(state)
    assert "comparsa di costituzione" in got["line"] and got["pending"]["stage"] == AD.STAGE_OFFER
    assert flow.act_offer({"intake": {"blueprint": {"asked": "parere", "also": ["atto"]}}}) is None


def test_the_same_unit_call_is_seen_by_the_format_test():
    import re
    text = (ROOT / "src" / "rag" / "fit_feed.py").read_text(encoding="utf-8")
    assert re.search(r"^def (same_unit_kwargs)\(\)\s*->", text, re.MULTILINE)


def test_3c_the_instruction_lists_every_kind_and_names_no_article():
    import re
    for kind, words in RP.INVESTIGATION_KINDS:
        assert f"{kind} ({words})" in RP.SYSTEM
    assert not re.search(r"\bart(?:t)?\.\s*\d|\b\d+\s*c\.p", RP.SYSTEM)
