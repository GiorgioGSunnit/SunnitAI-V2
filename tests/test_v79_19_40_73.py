"""79.19.40.73: remaining system defects -- the printed procedural section from article texts only (PROCEDURAL_TEXT_ONLY),
one client and one side (CLIENT_LOCK), the post-writer checks as table E (POST_CHECKS_RECORD), each ruling passage once
under an outcome article (RULINGS_BY_OUTCOME), the session's open questions through a reload (SESSION_METADATA_KEPT).
Invented articles (9100-9109 c.c., 9200 c.p., 9300 c.p.c.), names, dates and facts only; every call a stub."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from src.rag import act_drafting  # noqa: E402
from src.rag import case_frame  # noqa: E402
from src.rag import client_line as CL  # noqa: E402
from src.rag import client_lock as LK  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_choice as LC  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import post_checks as PC  # noqa: E402
from src.rag import procedural_print as PP  # noqa: E402
from src.rag import rulings as R  # noqa: E402
from src.rag import verbose_logger  # noqa: E402

import test_v79_19_40_69 as T69  # noqa: E402
from test_v79_19_40_69 import finish, opinion_path  # noqa: E402,F401


@pytest.fixture
def logs(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: got.append((event, data)))
    return got


# --- A. PROCEDURAL_TEXT_ONLY -------------------------------------------------------------------------------------------

BLOCK = ("**Mediazione**\n\nMediazione obbligatoria (art. 9301 c.p.c.): la materia è la custodia, il suo esperimento è "
         "condizione di procedibilità della domanda.\n\n**Competenza**\n\nCause relative alla custodia: giudice del luogo "
         "(art. 9300 c.p.c.).\n\n**Termini**\n\n- restituzione: termine di 10 anni DECORSO (art. 9104 c.c.).\n\n"
         "**Procedibilità e competenza**\n\n- Furto di custodia (art. 9200 c.p.): procedibile a querela della persona "
         "offesa (testo); competenza: giudice di pace (art. 9300 c.p.c.); pena: reclusione fino a un anno (co. 1); "
         "d'ufficio se la cosa è pubblica (co. 2: non risulta) — esito: procedibile a querela (nessuna condizione).\n"
         "- Danneggiamento di custodia (art. 9203 c.p.): procedibile a querela della persona offesa (testo).")


def test_only_the_article_text_items_of_the_material_are_printed():
    text, log = PP.printed(BLOCK, ["9200 c.p.", "9100 c.c."])
    assert text == ("**Procedibilità e competenza**\n\n- Furto di custodia (art. 9200 c.p.): procedibile a querela "
                    "della persona offesa (testo); pena: reclusione fino a un anno (co. 1); d'ufficio se la cosa è "
                    "pubblica (co. 2).")
    assert len(log["kept"]) == 1 and len(log["dropped"]) == 4 and not log["omitted"]
    assert "Mediazione" not in text and "DECORSO" not in text and "giudice di pace" not in text


def test_nothing_left_the_section_is_omitted():
    text, log = PP.printed(BLOCK, ["9100 c.c."])
    assert text == "" and log["omitted"]
    assert O.final_text("Parere.", text, "", note=False) == "Parere."


def test_the_computed_intervals_are_printed():
    block = "INTERVALLI (calcolati):\n- dal 3 marzo 2030 (S1) al 15 giugno 2031 (S2): 1 anno, 3 mesi e 12 giorni"
    text, log = PP.printed(BLOCK, [], block)
    assert text == PP.INTERVALS_TITLE + "\n\n- dal 3 marzo 2030 (S1) al 15 giugno 2031 (S2): 1 anno, 3 mesi e 12 giorni"
    assert log["intervals"] == 1


def test_a_reviewed_item_is_printed_as_the_table_writes_it(monkeypatch):
    monkeypatch.setattr(PP, "reviewed", lambda: [(PP._fold("Mediazione"), PP._fold("Mediazione obbligatoria"))])
    text, log = PP.printed(BLOCK, [])
    assert text.startswith("**Mediazione**\n\nMediazione obbligatoria (art. 9301 c.p.c.): la materia è la custodia")
    assert log["reviewed"] and "Competenza" not in text


def test_the_reviewed_file_lists_none_today():
    PP._reviewed_file.cache_clear()
    assert PP.reviewed() == []
    data = json.loads((ROOT / "data" / "procedural_reviewed.json").read_text(encoding="utf-8"))
    assert data["items"] == []


def test_apply_off_none_on_the_state_s_material(monkeypatch, logs):
    st = {"opinion_writer": {"articles": ["9200 c.p."]}, "intervals": {"block": ""}}
    assert PP.apply(st, BLOCK) is None and PP.KEY not in st
    monkeypatch.setenv("PROCEDURAL_TEXT_ONLY", "true")
    got = PP.apply(st, BLOCK)
    assert got.startswith("**Procedibilità e competenza**") and st[PP.KEY]["kept"]
    assert any(e == PP.EVENT for e, _ in logs)


def test_the_printed_section_has_no_table_note(monkeypatch):
    monkeypatch.setenv("PROCEDURAL_NOTE", "true")
    on = O.final_text("Parere.", "**Termini**\n\n- x (testo).", "", note=False)
    assert O.PROCEDURAL_NOTE_TEXT not in on and on.endswith("**Termini**\n\n- x (testo).")
    assert O.PROCEDURAL_NOTE_TEXT in O.final_text("Parere.", "**Termini**\n\n- x (testo).")


def test_opinion_answer_prints_the_filtered_section(monkeypatch):
    monkeypatch.setenv("PROCEDURAL_TEXT_ONLY", "true")
    seen = {}
    monkeypatch.setattr(flow, "step_aside_answer", lambda st, draft, rows, case, rendered: seen.setdefault(
        "draft", draft))
    st = {"opinion_writer": {"text": "## ESITO 1\n\nTesto.", "articles": ["9200 c.p."]}}
    flow.opinion_answer(st, "", [], "Caso.", BLOCK)
    assert "Furto di custodia (art. 9200 c.p.)" in seen["draft"] and "Mediazione" not in seen["draft"]


def test_opinion_answer_off_prints_the_block_as_before(monkeypatch):
    seen = {}
    monkeypatch.setattr(flow, "step_aside_answer", lambda st, draft, rows, case, rendered: seen.setdefault(
        "draft", draft))
    flow.opinion_answer({"opinion_writer": {"text": "Testo.", "articles": []}}, "", [], "Caso.", BLOCK)
    assert seen["draft"] == O.final_text("Testo.", BLOCK, "")


# --- B. CLIENT_LOCK ----------------------------------------------------------------------------------------------------

@pytest.fixture
def lock_on(monkeypatch):
    monkeypatch.setenv("CLIENT_LOCK", "true")
    monkeypatch.setenv("CLIENT_LINE", "true")


def _bank_state():
    return {
        CL.KEY: {"passed": True, "nome": "Banca Gamma", "ruolo": "attore", "how": "caso", "frase": "…"},
        "analysis": {"parte_assistita": "l'istituto mutuante",
                     "fact_signals": {"facts": {
                         "parties": [{"name": "Tizio", "role": "privato, consumatore"},
                                     {"name": "Banca Gamma", "role": "controparte, impresa"},
                                     {"name": "l'istituto mutuante", "role": "cliente, consumatore"}],
                         "client_side": "l'istituto mutuante (cliente, consumatore)"}}},
        "client": {"name": "l'istituto mutuante", "how": "dal caso"},
        "role_settled": {"client": "l'istituto mutuante", "role": "convenuto", "by": "posizione"},
        "posture": {"role": "convenuto"}}


def test_off_nothing_read_nothing_changed():
    st = _bank_state()
    before = copy.deepcopy(st)
    assert LK.enforce(st, "prepare") is None and st == before
    assert LK.client(st, "Tizio", "settle_client") == "Tizio"


def test_the_established_client_is_merged_and_kept_on_its_side(lock_on, logs):
    st = _bank_state()
    held = LK.enforce(st, "prepare")
    parties = st["analysis"]["fact_signals"]["facts"]["parties"]
    assert parties == [{"name": "Tizio", "role": "privato, consumatore"},
                       {"name": "Banca Gamma", "role": "cliente, impresa"}]
    assert st["analysis"]["fact_signals"]["facts"]["client_side"] == "Banca Gamma (cliente, impresa)"
    assert st["analysis"]["parte_assistita"] == "Banca Gamma" and st["client"]["name"] == "Banca Gamma"
    assert st["role_settled"]["client"] == "Banca Gamma" and st["role_settled"]["client_described"] == \
        "l'istituto mutuante"
    assert st["role_settled"]["role"] == "attore" and st["posture"]["role"] == "attore"
    assert held["aliases"] == ["l'istituto mutuante"] and held["ruolo"] == "attore"
    got = next(d for e, d in logs if e == LK.EVENT)
    assert got["merged"] == ["l'istituto mutuante"] and {o["field"] for o in got["overrides"]} >= {
        "parti", "parte_assistita", "client", "role_settled.client", "role_settled.role", "posture.role"}


def test_a_named_party_tagged_client_loses_the_tag(lock_on):
    st = _bank_state()
    st["analysis"]["fact_signals"]["facts"]["parties"][0]["role"] = "cliente, privato"
    LK.enforce(st, "prepare")
    assert st["analysis"]["fact_signals"]["facts"]["parties"][0] == {"name": "Tizio", "role": "privato"}


def test_a_later_step_cannot_move_the_client_or_its_side(lock_on):
    st = _bank_state()
    LK.enforce(st, "prepare")
    assert LK.client(st, "Tizio", "settle_client") == "Banca Gamma"
    st["posture"]["role"] = "convenuto"                         # a later step's reading
    st["analysis"]["fact_signals"]["facts"]["parties"].append({"name": "la banca", "role": "cliente"})
    copy_of = copy.deepcopy(st["analysis"])
    LK.enforce(st, "finish", (copy_of,))
    assert st["posture"]["role"] == "attore"
    assert [p["name"] for p in copy_of["fact_signals"]["facts"]["parties"]] == ["Tizio", "Banca Gamma"]
    assert [o["field"] for o in st[LK.KEY]["overridden"] if o["where"] == "finish"].count("posture.role") == 1


def test_the_lawyer_s_answer_establishes_and_replaces(lock_on, logs):
    st = _bank_state()
    st[CL.KEY] = {"passed": False, "nome": "Banca Gamma"}
    st["answered"] = {"parte_assistita": "Tizio"}
    held = LK.enforce(st, "prepare")
    assert held["nome"] == "Tizio" and held["how"] == LK.HOW_LAWYER and held["ruolo"] == "convenuto"   # posture's
    st[CL.KEY] = {"passed": True, "nome": "Banca Gamma", "how": "avvocato"}
    assert LK.lock(st)["nome"] == "Banca Gamma"
    assert any(e == LK.EVENT and d.get("step") == "relocked" for e, d in logs)


def test_no_client_established_nothing_locked(lock_on):
    st = _bank_state()
    st[CL.KEY] = {"passed": False, "nome": "Banca Gamma", "why": CL.WHY_NOT_SHOWN}
    assert LK.enforce(st, "prepare") is None and st["posture"]["role"] == "convenuto"


def test_the_check_runs_when_not_yet_run(lock_on, monkeypatch):
    st = _bank_state()
    st.pop(CL.KEY)
    monkeypatch.setattr(CL, "check", lambda s: s.setdefault(CL.KEY, {"passed": True, "nome": "Banca Gamma",
                                                                       "ruolo": "attore", "how": "caso"}))
    assert LK.established(st) == {"nome": "Banca Gamma", "how": LK.HOW_CASE, "ruolo": "attore"}


def test_the_flow_calls_the_lock():
    import inspect
    prep = inspect.getsource(flow._answer_prepare)
    fin = inspect.getsource(flow._answer_finish)
    assert 'client_lock.enforce(state, "prepare")' in prep and 'client_lock.client(state, client, "settle_client")' \
        in prep and 'client_lock.enforce(state, "posture", (analysis,))' in prep
    assert prep.index('client_lock.enforce(state, "prepare")') < prep.index('analysis = _restored_analysis(')
    assert 'client_lock.enforce(state, "finish", (analysis,))' in fin


# --- C. POST_CHECKS_RECORD ---------------------------------------------------------------------------------------------

REC = {"cited": {O._key("9105 c.c."), O._key("9106 c.c.")}}
CASE = "Il 3 marzo 2030 Tizio consegna la cosa a Caio."


def test_off_by_default():
    assert PC.enabled() is False and PC.context({}) is None


def test_a_graded_or_retrieved_article_outside_the_material_is_recorded_a_never_retrieved_one_removed():
    text, log = O.checks("Il depositario risponde (art. 9100 c.c.). Lo conferma l'art. 9105 c.c. Così l'art. 9105 "
                         "c.c. e l'art. 9199 c.c.", ["9100 c.c."], "", None, record=REC)
    assert text == "Il depositario risponde (art. 9100 c.c.). Lo conferma l'art. 9105 c.c."
    assert log["articles_removed"] == [{"articles": ["9105 c.c.", "9199 c.c."],
                                        "sentence": "Così l'art. 9105 c.c. e l'art. 9199 c.c."}]
    assert log["post_checks"] == [{"check": "articles_removed", "action": PC.RECORDED,
                                   "sentence": "Lo conferma l'art. 9105 c.c.", "articles": ["9105 c.c."]}]


def test_cited_ok_holds_records_retrieved_and_chosen(monkeypatch):
    monkeypatch.setenv("LINE_CHOICE", "true")
    st = {"records": {"9105 c.c.": {"grade": 1}}, "retrieved": ["9106 c.c."]}
    st = T69_chosen(st, ["9107 c.c."])
    got = PC.cited_ok(st, ["9108 c.c."])
    assert got == {O._key(x) for x in ("9105 c.c.", "9106 c.c.", "9107 c.c.", "9108 c.c.")}


def T69_chosen(st, arts):
    st[LC.KEY] = {"status": LC.STATUS_CHOSEN, "choice": {"how": "typed", "line": "", "articles": list(arts),
                                                         "words": "", "conclusion": ""}}
    return st


def test_a_claim_judged_no_is_recorded():
    s = "Il depositario risponde sempre (art. 9100 c.c.)."
    off, _ = O.checks(s, ["9100 c.c."], "", None, drop=[s])
    on, log = O.checks(s, ["9100 c.c."], "", None, drop=[s], record=REC)
    assert off == "" and on == s and log["claim_removed"] == [] and log["post_checks"][0]["check"] == "claim_removed"


def test_case_law_without_a_ruling_is_marked():
    s = "La giurisprudenza ritiene che il depositario risponda della perdita."
    off, _ = O.checks(s, [], "", None, caselaw=True)
    on, log = O.checks(s, [], "", None, caselaw=True, record=REC)
    assert off == "" and on == f"{s} {O.VERIFY_MARK}"
    assert log["caselaw_removed"] == [] and log["post_checks"][0]["action"] == PC.MARKED


def test_a_sentence_leaning_on_an_invented_ruling_keeps_its_rule_marked_the_citation_out():
    s = ("Il depositario risponde della perdita, come chiarito dalla Cassazione nella sentenza Cass. civ., Sez. 3, "
         "n. 4321/2025 (art. 9100 c.c.).")
    off, log_off = O.checks(s, ["9100 c.c."], "", None)
    on, log = O.checks(s, ["9100 c.c."], "", None, record=REC)
    acted = [k for k in ("ruling_clause_removed", "ruling_sentence_removed", "unbounded_removed") if log_off[k]]
    assert log_off["rulings_stripped"] and log["rulings_stripped"] and acted
    assert "4321" not in on and on.endswith(O.VERIFY_MARK) and "Il depositario risponde della perdita" in on
    assert [e["check"] for e in log["post_checks"]] == acted[:1]
    assert all(not log[k] for k in acted)


def test_a_stripped_citation_with_nothing_leaning_on_it_is_not_marked():
    s = "Il depositario risponde della perdita (art. 9100 c.c.; Cass. civ., Sez. 3, n. 4321/2025)."
    off, _ = O.checks(s, ["9100 c.c."], "", None)
    on, log = O.checks(s, ["9100 c.c."], "", None, record=REC)
    assert on == off and log["post_checks"] == []


def test_dates_and_figures_unknown_are_marked_not_cut():
    s = "Il depositario doveva restituire la cosa il 9 aprile 2031."
    ctx_off, log_off = O.checks(s, [], "", None, dated=CASE)
    on, log = O.checks(s, [], "", None, dated=CASE, record=REC)
    assert log_off["date_removed"] and on == f"{s} {O.VERIFY_MARK}" and log["date_removed"] == []
    f = "La prescrizione del diritto è di 7 anni."
    fig = O.figures_context("", CASE, CASE)
    on2, log2 = O.checks(f, [], "", None, dated=CASE, figures=fig, record=REC)
    assert on2 == f"{f} {O.VERIFY_MARK}" and log2["figure_removed"] == []
    assert [e["check"] for e in log2["post_checks"]] == ["figure_removed"]


def test_the_article_texts_count_as_known_for_the_writer():
    import inspect
    src = inspect.getsource(O.write)
    assert "record73 = post_checks.context(state, line_labels(verified))" in src
    assert 'dated += "\\n" + texts73' in src and '(f"\\n{texts73}" if texts73 else "")' in src


def test_a_term_with_no_table_and_a_precluded_rite_are_marked(monkeypatch):
    s = "La domanda va proposta entro 30 giorni dalla consegna."
    off, _ = O.checks(s, [], "", None, no_terms=True)
    on, log = O.checks(s, [], "", None, no_terms=True, record=REC)
    assert off == "" and on == f"{s} {O.VERIFY_MARK}" and log["terms_removed"] == [] and log["terms_flagged"] == []
    monkeypatch.setattr(O, "offers_precluded", lambda sentence, rites: ["abbreviato"] if "abbreviato" in sentence
                        else [])
    r = "Conviene chiedere il rito abbreviato."
    off_r, _ = O.checks(r, [], "", None, rites=[{"x": 1}])
    on_r, log_r = O.checks(r, [], "", None, rites=[{"x": 1}], record=REC)
    assert off_r == "" and on_r == f"{r} {O.VERIFY_MARK}" and log_r["rito_removed"] == []


def test_a_lettered_point_s_body_is_recorded_when_its_heading_goes():
    text = "**A) Sul punto (art. 9199 c.c.)**\nIl depositario risponde della perdita della cosa."
    off, log_off = O.checks(text, [], "", None)
    on, log = O.checks(text, [], "", None, record=REC)
    assert log_off["letter_body_removed"] and "Il depositario risponde" not in off
    assert "Il depositario risponde della perdita della cosa." in on and log["letter_body_removed"] == []
    assert any(e["check"] == "letter_body_removed" for e in log["post_checks"])


def test_points_answers_kept_when_the_section_cites_a_chosen_article():
    text = ("## ESITO 1\n\nTesto.\n\n## Risposte ai punti da verificare\n\nIl depositario risponde (art. 9100 c.c.).\n\n"
            "## VALUTAZIONE\n\nRegge.")
    kept = []
    out, removed = O.points_answers_out(text, keep={O._key("9100 c.c.")}, kept=kept)
    assert out == text and removed == [] and kept == ["## Risposte ai punti da verificare"]
    out2, removed2 = O.points_answers_out(text, keep={O._key("9101 c.c.")})
    assert removed2 and "Risposte ai punti" not in out2
    assert O.points_answers_out(text) == (out2, removed2)


def test_the_main_material_counts_as_given_for_the_other_side():
    given = {"lines": ["9100 c.c."], "grade3": ["9101 c.c."], "other_side": ["9102 c.c."],
             "other_side_why": {"9102 c.c.": "x"}, "status_of": {"9100 c.c.": "y"}}
    assert PC.material_labels(given) == ["9100 c.c.", "9101 c.c."]
    import inspect
    src = inspect.getsource(O.other_side_section)
    assert "allowed73 = articles + [x for x in post_checks.material_labels(given) if x not in articles]" in src


def test_the_protected_articles_the_lawyer_s_else_the_line_s(monkeypatch):
    verified = {"analysis": {"linea_principale": {"articolo": "9100 c.c."},
                             "linee_subordinate": [{"articolo": "9101 c.c."}]}}
    assert PC.protected({}, verified) == {O._key("9100 c.c."), O._key("9101 c.c.")}
    monkeypatch.setenv("LINE_CHOICE", "true")
    assert PC.protected(T69_chosen({}, ["9105 c.c."]), verified) == {O._key("9105 c.c.")}


def test_the_step_aside_check_counts_handed_articles_as_own_and_tidies_headings(monkeypatch):
    from src.rag import rule_statements
    seen = {}

    def check(x, src, own, rules_log):
        seen["own"] = list(own)
        if "9108" in x:
            rules_log.append({"reason": "senza fonte", "sentence": "L'art. 9108 c.c. si applica."})
            return x.replace("L'art. 9108 c.c. si applica.", "")
        return x
    monkeypatch.setattr(rule_statements, "check_declared", check)
    draft = ("### ESITO 2 — art. 9108 c.c.\n\nIl depositario risponde.\n\n**Norma applicata:**\n\nL'art. 9108 c.c. si applica.\n\n"
             "**Posizione dell'assistito:**\n\nTesto della posizione.")
    st = {"opinion_writer": {"articles": ["9108 c.c."]}, "records": {}}
    off = flow.step_aside_answer(copy.deepcopy(st), draft, [], "Caso.")
    assert "**Norma applicata:**" in off and "9108 c.c." not in seen["own"]
    monkeypatch.setenv("POST_CHECKS_RECORD", "true")
    on = flow.step_aside_answer(copy.deepcopy(st), draft, [], "Caso.")
    assert "9108 c.c." in seen["own"] and "**Norma applicata:**" not in on and "**Posizione dell'assistito:**" in on


def test_the_empty_label_is_removed_with_it():
    lines = "Il depositario risponde.\n\n**Norma applicata:**\n\n**Posizione dell'assistito:**\n\nTesto."
    assert act_drafting.heading_tidy(lines) == "Il depositario risponde.\n\n**Posizione dell'assistito:**\n\nTesto."


# --- D. RULINGS_BY_OUTCOME ---------------------------------------------------------------------------------------------

P1 = "Il vincolo di destinazione dei beni opera solo per i debiti estranei ai bisogni della famiglia."
P2 = "La costituzione del vincolo richiede l'atto pubblico."
P3 = "Il conduttore deve restituire la cosa locata nello stato in cui l'ha ricevuta."


def _kept():
    return [{"article": "9101 c.c.", "estremi": "Cass. civ., Sez. 1, n. 1111/2025", "passage": P1},
            {"article": "9101 c.c.", "estremi": "Cass. civ., Sez. 1, n. 2222/2025", "passage": P2},
            {"article": "9100 c.c.", "estremi": "Cass. civ., Sez. 1, n. 1111/2025", "passage": P1},
            {"article": "9101 c.c.", "estremi": "Cass. civ., Sez. 5, n. 1112/2025", "passage": P1},   # twin
            {"article": "9109 c.c.", "estremi": "Cass. civ., Sez. 3, n. 3333/2025", "passage": P3}]


def test_a_passage_once_under_the_first_outcome_article_and_others_only_on_outcomes(logs):
    mine, rest, log = R.once_by_outcome([], _kept(), ["9100 c.c.", "9101 c.c."], lambda a, b: a == b)
    assert [(r["article"], r["estremi"]) for r in rest] == [("9100 c.c.", "Cass. civ., Sez. 1, n. 1111/2025"),
                                                             ("9101 c.c.", "Cass. civ., Sez. 1, n. 2222/2025")]
    assert log["not_outcome"] == [{"estremi": "Cass. civ., Sez. 3, n. 3333/2025", "article": "9109 c.c."}]
    assert log["repeated"][0]["printed_under"] == "9100 c.c."


def test_the_used_ruling_wherever_its_article_once():
    kept = _kept()
    mine, rest, _ = R.once_by_outcome([kept[4], kept[0]], kept[1:4], ["9100 c.c."], lambda a, b: a == b)
    assert [r["estremi"] for r in mine] == ["Cass. civ., Sez. 3, n. 3333/2025", "Cass. civ., Sez. 1, n. 1111/2025"]
    assert rest == []           # P1 printed already; P2 is on a consultation article


def test_section_text_with_outcomes_and_as_before_without():
    rec = {"kept": _kept()}
    used = ["Cass. civ., Sez. 1, n. 2222/2025"]
    on = R.section_text(rec, used=used, outcomes=["9100 c.c.", "9101 c.c."], same=lambda a, b: a == b)
    assert on.count("n. 1111/2025") == 1 and "n. 1112/2025" not in on and "3333/2025" not in on
    assert on.index(R.SECTION_TITLES["rulings"]) < on.index(R.SECTION_TITLES["others"])
    off = R.section_text(rec, used=used)
    assert off.count("n. 1111/2025") == 2 and "3333/2025" in off


def test_the_outcome_articles_the_plan_s_else_the_lines():
    from src.rag import writer_plan
    assert flow.outcome_articles({writer_plan.KEY: {"outcomes": [{"lead": "9101 c.c."}, {"lead": "9100 c.c."}]},
                                  "opinion_writer": {"lines": ["9105 c.c."]}}) == ["9101 c.c.", "9100 c.c."]
    assert flow.outcome_articles({"opinion_writer": {"lines": ["9105 c.c."]}}) == ["9105 c.c."]


def test_step_aside_prints_by_outcome_only_with_the_switch():
    import inspect
    src = inspect.getsource(flow.step_aside_answer)
    assert "rulings_mod.by_outcome_on()" in src and "outcomes=outcome_articles(state)" in src


# --- E. SESSION_METADATA_KEPT ------------------------------------------------------------------------------------------

def _round_trip(session):
    from src.chatbot.session import ChatSession
    return ChatSession.from_dict(json.loads(json.dumps(session.to_dict())))


def _session():
    from src.chatbot.session import ChatSession
    return ChatSession(session_id="s-73", created_at="2026-12-28T00:00:00+00:00")


META = {"type": "interactive", "kind": "line_offer", "interaction": {"questions": [{"id": "linea"}]},
        "act_pending": {"brief": "x"}, "request_confirm": {"first": "y"}}


def test_the_open_questions_metadata_survives_a_reload(monkeypatch):
    s = _session()
    s.add_message("assistant", "domanda", metadata=dict(META))
    assert _round_trip(s).messages[0].metadata == {"type": "interactive"}           # off: as before
    monkeypatch.setenv("SESSION_METADATA_KEPT", "true")
    assert _round_trip(s).messages[0].metadata == META


def test_the_reply_s_interaction_kept_in_its_message():
    import inspect
    from src.chatbot import api
    src = inspect.getsource(api._interactive_reply)
    assert '**({"interaction": result["interaction"]} if result.get("interaction") and _session_keys_kept() else {})' \
        in src


def test_a_paused_line_choice_resumes_after_a_restart(monkeypatch, opinion_path, finish):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("SESSION_METADATA_KEPT", "true")
    st, _ = T69._paused()
    st["state"] = flow.FRAME_CONFIRMED
    st["schema"] = flow.SCHEMA
    flow.touch(st, "test")
    offer = LC.offer_result(st, 0.0)
    s = _session()
    s.anchors = flow.store(s.anchors, st)
    s.add_message("assistant", offer["answer"], metadata={"type": "interactive", "kind": offer["kind"],
                                                          "interaction": offer["interaction"]})
    LC._MEMORY.clear()                                  # another process, another worker: nothing in memory
    loaded = _round_trip(s)
    assert loaded.messages[0].metadata["interaction"]["questions"][0]["id"] == "linea"
    again = flow.active(loaded.anchors)
    assert again is not None and again is not st and again["state"] == flow.LINE_OFFERED
    monkeypatch.setattr(flow, "is_new_case", lambda m: False)
    got = flow.follow_up("2", again)
    assert got == {"answer": "PARERE SCRITTO", "kind": "answer"}
    assert finish["ctx"]["verified"]["analysis"]["linea_principale"]["articolo"] == "9101 c.c."


def test_a_paused_client_question_resumes_after_a_restart(monkeypatch, opinion_path, finish):
    monkeypatch.setenv("LINE_CHOICE", "true")
    monkeypatch.setenv("CLIENT_LINE", "true")
    st = T69._state()
    st["mode"] = "single_shot"
    st[LC.KEY] = {"status": LC.STATUS_CLIENT, "numbers": [1], "client_asked": 0,
                  "client_question": {"id": "parte_assistita", "kind": "party", "text": "Chi assisti?",
                                      "free_text": True, "names": ["Tizio", "Caio"],
                                      "choices": [{"id": "Tizio", "label": "Tizio"}, {"id": "Caio", "label": "Caio"}]}}
    st["state"] = flow.LINE_OFFERED
    st["schema"] = flow.SCHEMA
    flow.touch(st, "test")
    s = _session()
    s.anchors = flow.store(s.anchors, st)
    LC._MEMORY.clear()
    again = flow.active(_round_trip(s).anchors)
    written = {}
    monkeypatch.setattr(flow, "write_answer", lambda state, numbers: written.setdefault("n", numbers) and
                        ("PARERE SCRITTO", []))
    monkeypatch.setattr(flow, "is_new_case", lambda m: False)
    got = flow.follow_up("Assisto Caio", again)
    assert got == {"answer": "PARERE SCRITTO", "kind": "answer"} and written["n"] == [1]
    assert again["answered"]["parte_assistita"] == "Caio" and again[CL.KEY]["how"] == "avvocato"


# --- copy --------------------------------------------------------------------------------------------------------------

def test_copy_rows_for_the_new_strings():
    copy_doc = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    assert "INTERVALS_TITLE" in copy_doc
