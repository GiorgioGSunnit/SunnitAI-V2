"""79.19.40.74: grading, gate, the client's stance, skip rule, marker -- the grader's wider texts (GRADE_TEXT_WIDE), a
verified fit «sì» admits a grade-2 article (FIT_SI_ADMITS), a weak or foreign charge not fixed as the lead
(CHARGE_GUARD), who invokes the rule and who must prove it (CLIENT_STANCE), the request's articles offered instead of
skipping the question and a reply to a conversation gone (LINE_CHOICE, SESSION_RESUME), a term in digits matched to
the same term in words (PROCEDURAL_NOTE). Invented articles (9100-9109 c.c., 9200-9202 c.p., 9300 c.p.c.), names,
dates and facts only; every call a stub."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from src.rag import analysis_step as A  # noqa: E402
from src.rag import case_frame  # noqa: E402
from src.rag import chosen_support as CS  # noqa: E402
from src.rag import client_line as CL  # noqa: E402
from src.rag import client_stance as ST  # noqa: E402
from src.rag import defensive_generation as D  # noqa: E402
from src.rag import fit_not_veto as FNV  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_choice as LC  # noqa: E402
from src.rag import line_step as LS  # noqa: E402
from src.rag import opinion_note as ON  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import verbose_logger  # noqa: E402
from src.rag import writer_plan as WP  # noqa: E402

import test_v79_19_40_69 as T69  # noqa: E402
import test_v79_19_40_71 as T71  # noqa: E402


@pytest.fixture
def logs(monkeypatch):
    got = []
    stub = lambda event, data=None, *a, **k: got.append((event, data))     # noqa: E731
    monkeypatch.setattr(verbose_logger, "vlog", stub)
    monkeypatch.setattr(D, "vlog", stub)
    return got


# --- 1. GRADE_TEXT_WIDE ------------------------------------------------------------------------------------------------

def test_1_off_400_and_2000_on_1200_and_6000(monkeypatch):
    assert (D.graded_text_chars(), D.graded_case_chars()) == (400, 2000)
    monkeypatch.setenv("GRADE_TEXT_WIDE", "true")
    assert (D.graded_text_chars(), D.graded_case_chars()) == (1200, 6000)


LONG_ARTICLE = " ".join(f"{i}. Il custode della cosa altrui risponde del danno numero {i} nei confronti del proprietario, "
                        "salvo che provi il caso fortuito o la forza maggiore." for i in range(1, 16))      # invented


def test_1_the_article_kept_to_1200_at_a_boundary_and_marked(monkeypatch):
    off = D._graded_texts({"9100 c.c.": LONG_ARTICLE}, {})["9100 c.c."]
    monkeypatch.setenv("GRADE_TEXT_WIDE", "true")
    on = D._graded_texts({"9100 c.c.": LONG_ARTICLE}, {})["9100 c.c."]
    body_off, body_on = off.split("Testo: ", 1)[1], on.split("Testo: ", 1)[1]
    assert len(body_off) <= 480 < len(body_on) <= 1300 < len(LONG_ARTICLE)
    assert "[…]" in body_on and body_on.startswith("1. Il custode")
    assert D._sent_entry("9100 c.c.", on) == {"article": "9100 c.c.", "chars": len(body_on), "cut": True}


CASE_LONG = "".join(f"Il {i} marzo 2030 Alfa Rossi consegna un quadro a Beta Bianchi. " for i in range(1, 121))


def test_1_the_case_kept_to_6000_and_logged(monkeypatch, logs):
    off = D._graded_case(CASE_LONG, "", None)
    assert CASE_LONG[:2000] in off and CASE_LONG[:2001] not in off and not logs
    monkeypatch.setenv("GRADE_TEXT_WIDE", "true")
    on = D._graded_case(CASE_LONG, "", None)
    assert CASE_LONG[:6000] in on and CASE_LONG[:6001] not in on
    assert ("grade_case_sent", {"chars": 6000, "whole": len(CASE_LONG), "cut": True}) in logs
    short = D._graded_case("Alfa Rossi consegna un quadro.", "", None, issues=["custodia"])
    assert short.startswith("Alfa Rossi consegna un quadro.\n\nQuestioni del caso:\nQ1. custodia")
    assert ("grade_case_sent", {"chars": 30, "whole": 30, "cut": False}) in logs


def test_1_each_graded_call_logs_what_it_sent_batches_unchanged(monkeypatch, logs):
    texts = {"9100 c.c.": "Rubrica: Custodia\nTesto: Il custode risponde.",
             "9101 c.c.": "Rubrica: Restituzione\nTesto: La cosa si restituisce, salvo patto contrario. […]"}
    seen = []
    reply = '[{"a": "A1", "voto": 3, "perche": "x"}, {"a": "A2", "voto": 1, "perche": "y"}]'
    monkeypatch.setattr(D, "_chat", lambda messages, **k: seen.append(k) or reply)
    got, problem = D._graded_batch("Caso.", texts, system="s")
    assert problem == "" and set(got) == {"9100 c.c.", "9101 c.c."} and not logs
    monkeypatch.setenv("GRADE_TEXT_WIDE", "true")
    got, problem = D._graded_batch("Caso.", texts, retry=True, system="s")
    assert problem == "" and len(seen) == 2 and seen[0]["max_tokens"] == seen[1]["max_tokens"]
    sent = next(d for e, d in logs if e == "grade_text_sent")
    assert sent == {"first": "9100 c.c.", "retry": True, "case_chars": 5, "articles": [
        {"article": "9100 c.c.", "chars": len("Il custode risponde."), "cut": False},
        {"article": "9101 c.c.", "chars": len("La cosa si restituisce, salvo patto contrario. […]"), "cut": True}]}


# --- 2. FIT_SI_ADMITS --------------------------------------------------------------------------------------------------

def _si_state():
    """T71's ranked state; 9107 c.c. graded 2 at rank 140 (beyond the top 30) with a verified fit «sì»; 9108 c.c. the
    same with a weak «sì»."""
    st = T71._ranked_state()
    st["records"].update({"9107 c.c.": {"grade": 2}, "9108 c.c.": {"grade": 2}})
    st["retrieval_top"] = [{"article": "9107 c.c.", "rank": 140}, {"article": "9108 c.c.", "rank": 141}]
    st["applicability"]["judgments"] += [
        {"article": "9107 c.c.", "fit": "si", "state": "verified", "verified": True, "cita_fatti": ["S1"]},
        {"article": "9108 c.c.", "fit": "si", "state": "verified_weak", "verified": True, "cita_fatti": []}]
    return st


@pytest.fixture
def veto_on(monkeypatch):
    monkeypatch.setenv("FIT_NOT_VETO", "true")


def test_2_off_and_without_fit_not_veto_nothing_changes(monkeypatch, veto_on):
    st = _si_state()
    assert "9107 c.c." not in FNV.admitted(st) and FNV.si_admits() is False
    monkeypatch.setenv("FIT_SI_ADMITS", "true")
    monkeypatch.setenv("FIT_NOT_VETO", "false")
    assert FNV.si_admits() is False and FNV.admitted(st) == {}


def test_2_a_verified_si_admits_a_grade_2_whatever_its_rank(monkeypatch, veto_on):
    monkeypatch.setenv("FIT_SI_ADMITS", "true")
    got = FNV.admitted(_si_state())
    assert got["9107 c.c."] == {"grade": 2, "rank": 140, "why": FNV.WHY_SI, "fit_si": True}
    assert "9108 c.c." not in got                   # a weak «sì» is none
    assert FNV.verified_si({"applicability": {"verdicts": {"9108 c.c.": {"fit": "si", "state": "verified"}}}},
                           "9108 c.c.")             # the second judge's verdict first


def test_2_with_line_ranked_offered_after_the_grade_3_within_four(monkeypatch, veto_on):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("LINE_RANKED", "true")
    st = _si_state()
    for label in ("9101 c.c.", "9104 c.c."):
        st["records"][label]["grade"] = 2            # one grade-3 line left after the lead
    before = LC.ranked_lines(st, T71._ranked_verified(subs=[]))
    assert [x["articles"] for x in before] == [["9100 c.c."], ["9102 c.c."]]
    monkeypatch.setenv("FIT_SI_ADMITS", "true")
    got = LC.ranked_lines(st, T71._ranked_verified(subs=[]))
    # 9104 (rank 2) and 9107 (rank 140) both graded 2 with a verified «sì»: by rank, after the grade-3 one
    assert [x["articles"] for x in got] == [["9100 c.c."], ["9102 c.c."], ["9104 c.c."], ["9107 c.c."]]
    assert [x["from"] for x in got[2:]] == [LC.FROM_FIT_SI] * 2 and got[3]["grade"] == 2
    full = _si_state()                               # four already: no room
    assert len(LC.ranked_lines(full, T71._ranked_verified(subs=[]))) == LC.RANKED_MAX_LINES
    assert ["9107 c.c."] not in [x["articles"] for x in LC.ranked_lines(full, T71._ranked_verified(subs=[]))]


# --- 4. CHARGE_GUARD ---------------------------------------------------------------------------------------------------

FACTS74 = ("Gamma Verdi ha preso un quadro dalla galleria di Epsilon Gialli. "
           "Delta Neri ha ricevuto il quadro sapendo da dove veniva.")               # invented


def _accused(**over):
    frame = {"rito": {"valore": "penale"}, "ruolo": {"valore": "imputato"}, "cliente": {"nome": "Gamma Verdi"}}
    norms = [{"article": a, "rubrica": f"Rubrica {a}", "text": f"Testo dell'art. {a}."}
             for a in ("9200 c.p.", "9201 c.p.", "9202 c.p.")]
    inp = A.make_input(frame, norms, FACTS74, ["Come posso difendermi?"], "Gamma Verdi")
    inp.update(graded=[{"article": a, "grade": g} for a, g in (("9200 c.p.", 1), ("9201 c.p.", 3), ("9202 c.p.", 2))],
               places={}, settled_charge="9200 c.p.", aliases={}, contract_type={}, frame_charged=["9200 c.p."],
               frame_charge=["9200 c.p."])
    inp.update(over)
    return inp


def _guard_state(grade=1, fit=None, said=None):
    st = {"records": {"9200 c.p.": {"grade": grade}}, "applicability": {"judgments": [
        {"article": "9200 c.p.", "fit": fit, "verified": True}] if fit else []}}
    if said is not None:
        st["frame"] = {"frame": {
            "cliente": {"nome": "Gamma Verdi"},
            "parti": [{"nome": "Gamma Verdi", "lato": "cliente"}, {"nome": "Delta Neri", "lato": "controparte"}],
            "addebito_o_domanda": {"articolo": "9200 c.p.", "citazione": [said]}}, case_frame.SETTLED: True}
    return st


def test_4_off_nothing_read(monkeypatch, logs):
    assert LS.guard_on() is False and LS.guard_input(_guard_state(), {"frame_charge": ["9200 c.p."]}) == {}
    assert not logs


def test_4_a_charge_graded_1_with_no_verified_fit_is_guarded(monkeypatch, logs):
    monkeypatch.setenv("CHARGE_GUARD", "true")
    got = LS.guard_input(_guard_state(), {"frame_charge": ["9200 c.p."]})
    assert got == {"article": "9200 c.p.", "why": LS.GUARD_GRADE, "grade": 1, "fit": ""}
    assert ("charge_guard", got) in logs
    assert LS.guard_input(_guard_state(fit="si"), {"frame_charge": ["9200 c.p."]}) == {}     # a verified fit: held
    assert LS.guard_input(_guard_state(grade=2), {"frame_charge": ["9200 c.p."]}) == {}      # grade 2: held
    assert LS.guard_input(_guard_state(), {"settled_charge": "9200 c.p."})["why"] == LS.GUARD_GRADE
    assert LS.guard_input(_guard_state(), {}) == {}                                          # no charge


def test_4_a_charge_brought_against_another_party_is_guarded(monkeypatch):
    monkeypatch.setenv("CHARGE_GUARD", "true")
    monkeypatch.setattr(case_frame, "enabled", lambda: True)
    st = _guard_state(grade=3, said="Delta Neri è accusato di avere ricevuto il quadro.")
    got = LS.guard_input(st, {"frame_charge": ["9200 c.p."]})
    assert got["why"] == LS.GUARD_NOT_CLIENT and got["against"] == ["Delta Neri"]
    mine = _guard_state(grade=3, said="Gamma Verdi e Delta Neri sono accusati del furto del quadro.")
    assert LS.guard_input(mine, {"frame_charge": ["9200 c.p."]}) == {}         # the client named: the client's charge


def test_4_guarded_the_charge_is_a_hint_not_the_fixed_lead(monkeypatch):
    inp = _accused()
    cands, others = LS.line_candidates(inp)
    fixed = LS.fixed_charge(inp, cands)
    assert fixed["fixed"] and fixed["article"] == "9200 c.p."                    # as .73
    inp[LS.GUARD_KEY] = {"article": "9200 c.p.", "why": LS.GUARD_GRADE}
    fixed = LS.fixed_charge(inp, cands)
    assert fixed["fixed"] is False and fixed["why"] == "guard" and fixed["article"] == "9200 c.p."
    text = LS.human_text(inp, cands, others)
    assert LS.GUARD_HINT.format(id=fixed["id"], article="9200 c.p.") in text
    assert "addebito definito" not in text.split("FATTI DEL CASO")[0]


@pytest.mark.parametrize("guarded", [False, True])
def test_4_guarded_the_step_chooses_and_the_charge_is_never_forced(monkeypatch, guarded):
    monkeypatch.setattr(LS, "offence", lambda label: str(label).endswith(" c.p."))    # the invented ones offences
    inp = _accused()
    if guarded:
        inp[LS.GUARD_KEY] = {"article": "9200 c.p.", "why": LS.GUARD_GRADE}
    cands, _ = LS.line_candidates(inp)
    other = next(c for c in cands if c["article"] == "9201 c.p.")
    seen = []

    def call(messages, kwargs):
        seen.append(messages)
        return json.dumps([{"id": other["id"], "ruolo": "linea", "perché": "Le frasi lo sostengono."},
                           {"id": "C1", "ruolo": "esclusa", "perché": "Il grado è basso."}])
    res = LS.analyse(inp, call=call)
    lead = "9201 c.p." if guarded else "9200 c.p."          # off: the charge fixed and forced, as .73
    assert len(seen) == 1 and res["analysis"]["linea_principale"]["articolo"] == lead
    assert A.view(res, inp)["analysis"]["linea_principale"]["articolo"] == lead      # not put back as the lead


def test_4_a_note_road_candidate_carries_its_article_text(monkeypatch):
    monkeypatch.setenv("CHARGE_GUARD", "true")
    st = {"rows": [{"_article": ["9202", "c.p."], "s": {"plain_text": "Chiunque  riceve cose di provenienza  illecita."}}]}
    norms = [{"article": "9202 c.p.", "text": ""}, {"article": "9201 c.p.", "text": "Testo."}]
    texts = LS.empty_norm_texts(st, norms)
    assert texts == {"9202 c.p.": "Chiunque riceve cose di provenienza illecita."}
    inp = _accused(note_texts=texts)
    cand = LS._candidate({"article": "9202 c.p.", "text": ""}, "C9", LS.NOTE_ROAD_PREFIX, 2, inp)
    assert cand["text"] == "Chiunque riceve cose di provenienza illecita." and cand["text_chars"] > 0
    assert LS._candidate({"article": "9202 c.p.", "text": ""}, "C9", "grado 2", 2, inp)["text"] == ""


# --- 5. CLIENT_STANCE --------------------------------------------------------------------------------------------------

C1 = "Banca Gamma chiede a Tizio Neri la restituzione delle somme versate per errore."                     # invented
C2 = "Tizio Neri sostiene di avere ricevuto le somme per un accordo verbale."                             # invented
C3 = "Assisto Tizio Neri, che vuole opporsi alla domanda."                                                # invented
CASE5 = f"{C1} {C2} {C3}"


def _sents(text=CASE5, parts=(C1, C2, C3)):
    out = []
    for i, p in enumerate(parts, 1):
        start = text.index(p)
        out.append({"id": f"S{i}", "text": p, "start": start, "reach": start + len(p)})
    return out


@pytest.fixture
def stance_on(monkeypatch):
    monkeypatch.setenv("CLIENT_LINE", "true")
    monkeypatch.setenv("CLIENT_STANCE", "true")
    monkeypatch.setattr(case_frame, "enabled", lambda: True)


def test_5_off_and_without_client_line_nothing_asked(monkeypatch):
    assert ST.enabled() is False and ST.prompt_addition(True) == "" and ST.prompt_addition(False) == ""
    monkeypatch.setenv("CLIENT_STANCE", "true")
    assert ST.enabled() is False                      # needs CLIENT_LINE
    system = case_frame.build_numbers_messages(_sents())[0].content
    assert system == case_frame.NUMBERS_SYSTEM and ST.FIELD not in system


def test_5_the_frame_prompt_asks_one_more_key(stance_on):
    assert case_frame.build_numbers_messages(_sents())[0].content == case_frame.NUMBERS_SYSTEM + ST.PROMPT_NUMBERS
    assert case_frame.build_messages(CASE5)[0].content.endswith(ST.PROMPT_QUOTE)


def test_5_by_numbers_the_ids_must_be_case_sentences(stance_on):
    got = ST.read_reply({ST.FIELD: {"valore": "resiste", "frasi": ["S1", "S3"]}}, CASE5, _sents())
    assert got == {"valore": ST.RESISTS, "verified": True, "quote": f"{C1} {C3}", "ids": ["S1", "S3"], "why": ""}
    bad = ST.read_reply({ST.FIELD: {"valore": "resiste", "frasi": ["S1", "S9"]}}, CASE5, _sents())
    assert bad["verified"] is False and bad["why"] == ST.WHY_BAD_ID
    none = ST.read_reply({ST.FIELD: {"valore": "propone", "frasi": []}}, CASE5, _sents())
    assert none["verified"] is False and none["why"] == ST.WHY_NO_GROUND
    assert ST.read_reply({ST.FIELD: {"valore": "attore", "frasi": ["S1"]}}, CASE5, _sents())["valore"] == ST.ADVANCES
    assert ST.read_reply({ST.FIELD: {"valore": "forse", "frasi": ["S1"]}}, CASE5, _sents())["why"] == ST.WHY_VALUE
    assert ST.read_reply({ST.FIELD: None}, CASE5, _sents())["why"] == ST.WHY_NONE


def test_5_by_quote_the_quote_must_be_in_the_text(stance_on):
    got = ST.read_reply({ST.FIELD: {"valore": "resiste", "frase": f"«{C3}»"}}, CASE5)
    assert got["verified"] and got["quote"] == C3
    bad = ST.read_reply({ST.FIELD: {"valore": "resiste", "frase": "«Tizio Neri ha confessato.»"}}, CASE5)
    assert bad["verified"] is False and bad["why"] == ST.WHY_QUOTE


def _stance_state(valore="resiste", verified=True, client="Tizio Neri"):
    st = {"text": CASE5, "frame": {"frame": {
        "cliente": {"nome": "Tizio Neri", "citazione": [C3]},
        "parti": [{"nome": "Tizio Neri", "lato": "cliente"}, {"nome": "Banca Gamma", "lato": "controparte"}]},
        case_frame.SETTLED: True, ST.KEY: {"valore": valore, "verified": verified, "quote": C3, "ids": ["S3"],
                                           "why": ""}}}
    st[CL.KEY] = {"passed": True, "nome": client, "ruolo": "convenuto", "how": "caso", "frase": C3}
    return st


def _plan():
    return {"outcomes": [{"label": "esito principale", "lead": "9102 c.c.", "facts": []},
                         {"label": WP.LINE_LABEL_DEFENCE, "lead": "9105 c.c.", "facts": []}]}


def test_5_resists_each_outcome_its_line_the_own_defence_none(stance_on, logs):
    st = _stance_state()
    plan = WP._stance(_plan(), st)
    assert plan["outcomes"][0][ST.PLAN_KEY] == ST.RESISTS_LINE and ST.PLAN_KEY not in plan["outcomes"][1]
    text = WP.block(plan)
    assert ST.PLAN_PREFIX.format(line=ST.RESISTS_LINE) in text and text.count("chi invoca la norma") == 1
    rec = next(d for e, d in logs if e == ST.EVENT and d.get("where") == "plan")
    assert rec["stance"] == ST.RESISTS and rec["outcomes"][1]["why"] == ST.DEFENCE


def test_5_advances_the_line_names_the_counterparty(stance_on):
    st = _stance_state(valore="propone")
    plan = WP._stance(_plan(), st)
    assert plan["outcomes"][0][ST.PLAN_KEY] == ST.ADVANCES_LINE.format(controparte="Banca Gamma")
    del st["frame"]["frame"]["parti"]
    assert ST.line_for(ST.verified(st), st) == ST.ADVANCES_LINE.format(controparte=ST.COUNTERPARTY_DEFAULT)


@pytest.mark.parametrize("change", ["unverified", "other_client", "no_stance"])
def test_5_no_verified_stance_no_line_and_no_side_in_the_header(stance_on, change):
    st = _stance_state(verified=change != "unverified", client="Banca Gamma" if change == "other_client"
                       else "Tizio Neri")
    if change == "no_stance":
        del st["frame"][ST.KEY]
    assert ST.verified(st) is None
    plan = WP._stance(_plan(), st)
    assert not any(ST.PLAN_KEY in o for o in plan["outcomes"]) and "chi invoca" not in WP.block(plan)
    shown = "Banca Gamma" if change == "other_client" else "Tizio Neri"
    assert ST.header(st) == ST.HEADER_NONE.format(client=shown)
    assert ST.requirement_rule(st) == ST.RULE_NO_STANCE


def test_5_the_header_follows_the_verified_answer(stance_on, monkeypatch):
    assert ST.header(_stance_state()) == ST.HEADER_RESISTS.format(client="Tizio Neri")
    assert ST.header(_stance_state(valore="propone")) == ST.HEADER_ADVANCES.format(client="Tizio Neri")
    from src.rag import followup
    monkeypatch.setattr(followup, "settle_side", lambda state: {"role": "attore"})
    assert ON.party(_stance_state())[1] == ST.HEADER_RESISTS.format(client="Tizio Neri")
    nobody = _stance_state()
    nobody["frame"]["frame"]["cliente"] = {}
    nobody[CL.KEY] = {"passed": False}
    assert ON.party(nobody)[1] == str(ON.data().get("party_unknown") or "").strip()
    assert flow.side_only_line(_stance_state(), {"role": "attore"}) == ""      # the side never from the role tables


def test_5_the_requirement_rule_read_with_the_stance(stance_on, monkeypatch):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("CHOSEN_SUPPORT", "true")
    st = _stance_state()
    st[LC.KEY] = {"status": LC.STATUS_CHOSEN, "choice": {"how": LC.HOW_CLICKED, "line": "L1",
                                                         "articles": ["9102 c.c."]}}
    assert CS.rule(st) == CS.RULE + ST.RULE
    monkeypatch.setenv("CLIENT_STANCE", "false")
    assert CS.rule(st) == CS.RULE


def test_5_read_keeps_the_stance_on_the_frame_result(stance_on, monkeypatch, logs):
    result = {}
    ST.on_read(result, {ST.FIELD: {"valore": "resiste", "frasi": ["S3"]}}, CASE5, _sents())
    assert result[ST.KEY]["verified"] and result[ST.KEY]["ids"] == ["S3"]
    assert any(e == ST.EVENT and d["where"] == "frame" for e, d in logs)


def test_5_prompt_hash_unchanged_off(monkeypatch):
    off = case_frame.prompt_hash()
    monkeypatch.setenv("CLIENT_LINE", "true")
    assert case_frame.prompt_hash() == off
    monkeypatch.setenv("CLIENT_STANCE", "true")
    assert case_frame.prompt_hash() != off


# --- 6. LINE_CHOICE: the request's articles offered; SESSION_RESUME -------------------------------------------------

def _lines(*groups):
    return [{"articles": list(g), "sentence": None, "why": "", "fact": "", "from": LC.FROM_GRADE3} for g in groups]


def test_6_named_articles_offered_after_the_stated_charge(monkeypatch):
    monkeypatch.setattr(LC, "stated_articles", lambda state: ["9200 c.p."])
    lines = _lines(["9201 c.p."], ["9200 c.p."], ["9202 c.p."])
    got, log = LC.with_named({}, lines, ["9203 c.p."], 4)
    assert [x["articles"] for x in got] == [["9201 c.p."], ["9200 c.p."], ["9203 c.p."], ["9202 c.p."]]
    assert got[2]["fact"] == LC.NAMED_FACT and got[2]["from"] == LC.FROM_NAMED and log["at"] == 3


def test_6_no_stated_line_the_named_first_and_the_cap_kept(monkeypatch):
    monkeypatch.setattr(LC, "stated_articles", lambda state: [])
    lines = _lines(["9100 c.c."], ["9101 c.c."], ["9102 c.c."], ["9104 c.c."])
    got, log = LC.with_named({}, lines, ["9106 c.c."], 4)
    assert [x["articles"] for x in got] == [["9106 c.c."], ["9100 c.c."], ["9101 c.c."], ["9102 c.c."]]
    assert log["offered"] == ["9106 c.c."]
    same, log = LC.with_named({}, lines, ["9101 c.c."], 4)             # already offered: nothing added
    assert same == lines and log["already"] == ["9101 c.c."]


def test_6_the_request_s_article_no_longer_skips_the_question(monkeypatch):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setattr(LC, "request_articles", lambda state: ["9105 c.c."])
    applied = []
    monkeypatch.setattr(LC, "apply", lambda *a, **k: applied.append(a))
    st = T69._state()
    st.pop("last_answer", None)
    LC.after_step(st, [1], {"all_rows": []})
    assert not applied and (st.get(LC.KEY) or {}).get("choice", {}).get("how") != LC.HOW_SKIPPED
    import inspect
    assert "HOW_SKIPPED, \"line\": \"\", \"articles\": named" not in inspect.getsource(LC.after_step)


def _bot(tmp_path, monkeypatch, stored):
    from src.chatbot import session as S
    path = tmp_path / "sessions.json"
    path.write_text(json.dumps({"sessions": stored}), encoding="utf-8")
    monkeypatch.setattr(S, "SESSIONS_FILE", str(path))
    return S, S.ChatBot()


def _stored(sid, user=None, expires=None):
    from src.chatbot.session import ChatSession
    s = ChatSession(session_id=sid, created_at="2026-12-28T00:00:00+00:00", user_id=user)
    s.add_message("user", "Caso di Alfa Rossi.")
    d = s.to_dict()
    if expires:
        d["expires_at"] = expires
    return d


def test_6_off_a_restart_loses_the_anonymous_conversation(tmp_path, monkeypatch):
    S, bot = _bot(tmp_path, monkeypatch, [_stored("s-74")])
    assert bot.get_session("s-74") is None


def test_6_on_the_stored_conversation_read_back_at_start_and_on_a_miss(tmp_path, monkeypatch):
    monkeypatch.setenv("SESSION_RESUME", "true")
    S, bot = _bot(tmp_path, monkeypatch, [_stored("s-74"), _stored("s-user", user="u1"),
                                          _stored("s-old", expires="2020-01-01T00:00:00+00:00")])
    got = bot.get_session("s-74")
    assert got is not None and got.messages[0].content == "Caso di Alfa Rossi."
    assert bot.get_session("s-user") is None                         # a user's conversation: Postgres, as before
    with pytest.raises(S.SessionExpiredError):
        bot.get_session("s-old")
    bot.create_session()                                              # the first save keeps the stored one
    kept = json.loads(Path(S.SESSIONS_FILE).read_text(encoding="utf-8"))["sessions"]
    assert "s-74" in [d["session_id"] for d in kept]
    other = json.loads(Path(S.SESSIONS_FILE).read_text(encoding="utf-8"))
    other["sessions"].append(_stored("s-later"))                     # another worker's, written after this start
    Path(S.SESSIONS_FILE).write_text(json.dumps(other), encoding="utf-8")
    assert bot.get_session("s-later") is not None
    assert bot.get_session("s-none") is None


class _FakeSession:
    def __init__(self, sid):
        self.session_id, self.session_language, self.messages = sid, "it", []

    def add_message(self, role, content, **k):
        self.messages.append((role, content))


class _FakeBot:
    def __init__(self, found=None, expired=False):
        self.found, self.expired, self.made = found, expired, []

    def get_session(self, sid, user_id=None, db=None):
        from src.chatbot.session import SessionExpiredError
        if self.expired:
            raise SessionExpiredError(sid)
        return self.found

    def create_session(self, user_id=None, tenant_id=None):
        self.made.append(_FakeSession(f"new-{len(self.made)}"))
        return self.made[-1]


@pytest.mark.parametrize("expired", [False, True])
def test_6_a_conversation_gone_answered_never_a_404(monkeypatch, logs, expired):
    from src.chatbot import api
    bot = _FakeBot(expired=expired)
    monkeypatch.setattr(api, "chatbot", bot)
    monkeypatch.setattr(api, "vlog", lambda e, d=None, *a, **k: logs.append((e, d)))
    assert api._session_gone_reply("s-gone", "2", None, None, None) is None        # off: as before
    monkeypatch.setenv("SESSION_RESUME", "true")
    got = api._session_gone_reply("s-gone", "2", None, None, None)
    text = flow.SESSION_EXPIRED_TEXT if expired else flow.SESSION_GONE_TEXT
    assert got.answer == text and got.session_id == "new-0" and got.status_messages == ["session_gone"]
    assert bot.made[0].messages == [("user", "2"), ("assistant", text)]
    assert ("session_gone", {"session_id": "s-gone", "why": "expired" if expired else "not_found",
                             "new_session_id": "new-0"}) in logs
    monkeypatch.setattr(api, "chatbot", _FakeBot(found=_FakeSession("s-here")))
    assert api._session_gone_reply("s-here", "2", None, None, None) is None


# --- 7. PROCEDURAL_NOTE: digits and words ------------------------------------------------------------------------------

KNOWN7 = "Art. 9300 c.p.c.: il ricorso si propone nel termine di decadenza di sessanta giorni dalla notificazione."


def test_7_digits_and_words_one_number():
    assert O.digits_norm("sessanta giorni") == O.digits_norm("60 giorni")
    known = O.digits_norm(KNOWN7)
    assert O.term_known_as_number("entro 60 giorni", known)
    assert not O.term_known_as_number("entro 600 giorni", known)
    assert not O.term_known_as_number("entro 6 giorni", known)
    assert not O.term_known_as_number("entro 60 mesi", known)


def test_7_the_term_in_the_material_in_words_is_not_marked(monkeypatch):
    text = "Il ricorso va proposto entro 60 giorni (art. 9300 c.p.c.)."
    off, _ = O.checks(text, ["9300 c.p.c."], "", None, known=KNOWN7)
    assert off.endswith(O.VERIFY_MARK)
    monkeypatch.setenv("PROCEDURAL_NOTE", "true")
    on, log = O.checks(text, ["9300 c.p.c."], "", None, known=KNOWN7)
    assert O.VERIFY_MARK not in on and log["terms_known_as_number"][0]["terms"] == ["entro 60 giorni"]
    other, _ = O.checks("Il ricorso va proposto entro 90 giorni (art. 9300 c.p.c.).", ["9300 c.p.c."], "", None,
                        known=KNOWN7)
    assert other.endswith(O.VERIFY_MARK)


# --- copy --------------------------------------------------------------------------------------------------------------

def test_copy_rows_for_the_new_strings():
    copy_doc = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for name in ("GUARD_HINT", "NAMED_FACT", "SESSION_GONE_TEXT", "SESSION_EXPIRED_TEXT", "ADVANCES_LINE",
                 "RESISTS_LINE", "HEADER_RESISTS", "HEADER_ADVANCES", "HEADER_NONE", "PROMPT_NUMBERS", "PROMPT_QUOTE",
                 "RULE_NO_STANCE", "COUNTERPARTY_DEFAULT", "PLAN_PREFIX"):
        assert name in copy_doc, name
