"""79.19.38 (Flav, 4 Dec 2026) -- on 76d868b (79.19.37.1 and its addendum):

  B. never a guessed article at the top -- READ_TWICE (default off since B2, 4 Dec): the first read made twice in
     parallel (same prompt, two calls), institutions and hypotheses the union (case_read.pair); a charge from the read
     settled only when both readings name the same article (posture.choose_charge), otherwise none (rule
     «readings_disagree») and each reading's offence a candidate of the line step (road «ipotesi di una lettura del
     caso») with its fit verdict (fit_charged_topup); logged first_read_pair {agree, charges, institutions_union, …};
  C. the writer, three mechanical things: (1) a ruling's case sentence quoted in place of its S-id; (2) a ruling
     sentence or passage the prose repeats cut to the first, the computed section's «il caso non dice …» lines one
     line listing the items (logged repetition_removed); (3) the title line «Parere legale per …» on every export.

Synthetic fixtures only (invented parties and facts); no model, no graph.
"""

import io
import json
import os
import sys
import time
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pytest  # noqa: E402

from src.chatbot import opinion_export as X  # noqa: E402
from src.rag import analysis_step as A  # noqa: E402
from src.rag import applicability, case_read, posture  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import line_step as L  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
import test_v79_10_5 as T105  # noqa: E402
import test_v79_19_33 as T33  # noqa: E402
import test_v79_19_37_1 as T371  # noqa: E402


@pytest.fixture(autouse=True)
def _line_list_of_79_19_40_20(monkeypatch):
    """79.19.40.21: these tests read the line step's list before LINE_LIST_ORDER (the roads' order, an R record may
    lead, the rito's articles and a «no» listed as before)."""
    monkeypatch.setenv("LINE_LIST_ORDER", "false")



@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(flow, "_log", lambda event, data: got.append((event, data)))
    monkeypatch.setattr(A, "_log", lambda event, data: got.append((event, data)))
    return got


THEFT = {"line": "principale", "claim": "Il collega ha sottratto la bicicletta.", "institutions": ["furto"],
         "rubricated": ["Furto"], "party": "Marta Neri"}
MISAPPROPRIATION = {"line": "principale", "claim": "Il collega si è appropriato della bicicletta prestata.",
                    "institutions": ["appropriazione indebita"], "rubricated": ["Appropriazione indebita"],
                    "party": "Marta Neri"}
THREAT = {"line": "subordinata", "claim": "Il collega ha minacciato Marta Neri.", "institutions": ["minaccia"],
          "rubricated": ["Minaccia"], "party": "Marta Neri"}


def _read(*hyps, alternatives=()):
    return {"client": {"name": "Marta Neri", "role": "persona offesa"}, "clients": [], "goal": "Riavere la bicicletta.",
            "facts": ["Marta Neri presta la bicicletta al collega."], "unknown": ["la data della vendita"],
            "parties": [{"name": "Marta Neri", "role": "persona offesa"}], "alternatives": list(alternatives),
            "hypotheses": [dict(h) for h in hyps]}


# --- B. the pair -------------------------------------------------------------------------------------------------------------

def test_the_pair_is_the_union_each_hypothesis_one_reading_named_marked_with_it():
    one = _read(THEFT, THREAT, alternatives=[{"name": "truffa", "rubricated": "Truffa", "why": "", "facts": "no"}])
    two = _read(MISAPPROPRIATION, THREAT)
    two["parties"].append({"name": "Negozio dell'usato", "role": "acquirente"})
    got = case_read.pair(one, two)
    assert [(h["institutions"], h.get("readings")) for h in got["hypotheses"]] == [
        (["furto"], [1]), (["minaccia"], None), (["appropriazione indebita"], [2])]
    assert [case_read.readings_of(h) for h in got["hypotheses"]] == [[1], [1, 2], [2]]
    assert got["alternatives"] == [{"name": "truffa", "rubricated": "Truffa", "why": "", "facts": "no", "readings": [1]}]
    assert [p["name"] for p in got["parties"]] == ["Marta Neri", "Negozio dell'usato"]
    assert got["facts"] == one["facts"] and got["unknown"] == one["unknown"]          # the first's, never doubled
    assert got["pair"] == {"n": 2, "hypotheses": [2, 2, 3], "identical": False}
    names = [x["name"] for x in flow.read_institutions(got, 99)]
    # 79.19.38 addendum (B1 (2)): the institution both readings name searched first, then the rest of the union
    assert names[:3] == ["minaccia", "furto", "appropriazione indebita"] and "truffa" in names


def test_two_same_readings_are_the_read_itself_and_one_reading_alone_is_a_single_read():
    same = case_read.pair(_read(THEFT), _read(THEFT))
    assert same["hypotheses"] == [THEFT] and same["pair"]["identical"] is True
    # 79.19.38 addendum (B1 (3)): the other timed out or failed -- this one a single read, as before READ_TWICE
    alone = case_read.pair({}, _read(MISAPPROPRIATION), ("timeout", ""))
    assert alone["hypotheses"] == [MISAPPROPRIATION] and alone["pair"] == {
        "n": 1, "single": True, "missing": "timeout", "hypotheses": [0, 1, 1], "identical": False}
    assert case_read.pair({}, {}) == {}


def test_read_twice_runs_two_calls_in_parallel_and_pairs_them(monkeypatch):
    import threading
    calls, lock = [], threading.Lock()

    def reader(text, request, lang):
        with lock:
            calls.append(time.time())
            n = len(calls)
        time.sleep(0.2)
        return _read(THEFT) if n == 1 else _read(MISAPPROPRIATION)
    monkeypatch.setenv("READ_TWICE", "true")
    t0 = time.time()
    pending = case_read.start("caso", reader=reader)
    assert isinstance(pending, case_read.PairedPending)
    got = pending.result()
    assert len(calls) == 2 and time.time() - t0 < 0.38                      # in parallel: no wall time
    assert {tuple(h["institutions"]) for h in got["hypotheses"]} == {("furto",), ("appropriazione indebita",)}
    assert pending.ms is not None and not pending.timed_out and pending.result() is got
    monkeypatch.setenv("READ_TWICE", "false")
    assert isinstance(case_read.start("caso", reader=lambda *a: {}), case_read.Pending)
    assert "READ_TWICE" in __import__("conftest").FLAGS


def test_read_twice_ships_off_and_the_first_read_waits_30_seconds(monkeypatch):
    # 4 Dec (after B2): the flag kept, off by default; READ_SECONDS 30 (was 20)
    assert case_read.read_twice() is False and case_read.READ_SECONDS == 30.0
    assert isinstance(case_read.start("caso", reader=lambda *a: {}), case_read.Pending)
    monkeypatch.setenv("READ_TWICE", "true")
    assert case_read.read_twice() is True


def test_the_pair_is_bounded_as_one_read(monkeypatch):
    monkeypatch.setenv("READ_TWICE", "true")
    monkeypatch.setattr(case_read, "READ_SECONDS", 0.15)
    slow = case_read.start("caso", reader=lambda *a: time.sleep(0.6) or _read(THEFT))
    t0 = time.time()
    assert slow.result() == {} and slow.timed_out and time.time() - t0 < 0.5      # 79.19.40.18: 2 x READ_SECONDS


# --- B. the charge ---------------------------------------------------------------------------------------------------------

def _state(monkeypatch, read, case="Marta Neri presta la bicicletta al collega, che la vende a un negozio."):
    state = T105._penal_state(monkeypatch, case)
    state["read"] = read
    state["rows"] = [T105._row("624", "c.p.", "furto", "Furto"),
                     T105._row("646", "c.p.", "appropriazione indebita", "Appropriazione indebita"),
                     T105._row("612", "c.p.", "minaccia", "Minaccia")]
    state["records"] = {
        "624 c.p.": {"rubrica": "Furto", "requisites": [T105._req(1, "si impossessa della cosa mobile altrui")]},
        "646 c.p.": {"rubrica": "Appropriazione indebita", "decomposed_for": posture.READ_CANDIDATE_WHY,
                     "requisites": [T105._req(2, "si appropria della cosa altrui di cui ha il possesso"),
                                    T105._req(3, "per procurarsi un ingiusto profitto")]},
        "612 c.p.": {"rubrica": "Minaccia", "requisites": [T105._req(4, "minaccia ad altri un ingiusto danno",
                                                                     "da provare")]}}
    return state


def test_two_readings_naming_the_same_article_settle_it(monkeypatch, events):
    state = _state(monkeypatch, case_read.pair(_read(MISAPPROPRIATION, THREAT), _read(MISAPPROPRIATION)))
    out = posture.mark_sides(state, T105.IMPUTATO)
    assert state["charge"] == {"article": "646 c.p.", "rule": "read_hypothesis"} and out["charged"][0] == "646 c.p."
    log = next(d for e, d in events if e == "first_read_pair")
    assert (log["agree"], log["charges"], log["decides"], log["readings"]) == (True, ["646 c.p.", "646 c.p."], True, [])
    assert log["institutions_union"] == ["appropriazione indebita", "minaccia"] and log["not_searched"] == []


def test_two_readings_apart_settle_nothing_and_each_offence_is_a_candidate(monkeypatch, events):
    # the union's best (646: two elements integrato) would have been the charge on 79.19.37.1
    state = _state(monkeypatch, case_read.pair(_read(THEFT), _read(MISAPPROPRIATION)))
    out = posture.mark_sides(state, T105.IMPUTATO)
    assert state["charge"] == {"article": "", "rule": posture.READ_DISAGREE_RULE,
                               "readings": ["624 c.p.", "646 c.p."]}
    assert out["charged"] == [] and not any(r.get("charged") for r in state["records"].values())
    assert not state["records"]["646 c.p."].get("unprinted")                 # a reading's offence: printed
    log = next(d for e, d in events if e == "first_read_pair")
    assert (log["agree"], log["charges"], log["readings"]) == (False, ["624 c.p.", "646 c.p."], ["624 c.p.", "646 c.p."])
    assert next(d for e, d in events if e == "charge_rule")["readings"] == ["624 c.p.", "646 c.p."]
    assert A.inputs(state)["read_charges"] == ["624 c.p.", "646 c.p."]


def test_one_reading_alone_decides_as_a_single_read(monkeypatch, events):
    # 79.19.38 addendum (B1 (3)): one reading timed out -- the other counts as a single reading (on 79.19.38: no charge)
    state = _state(monkeypatch, case_read.pair(_read(MISAPPROPRIATION), {}, ("", "timeout")))
    posture.mark_sides(state, T105.IMPUTATO)
    assert state["charge"] == {"article": "646 c.p.", "rule": "read_hypothesis"}
    log = next(d for e, d in events if e == "first_read_pair")
    assert (log["single"], log["missing"], log["agree"], log["decides"]) == (True, "timeout", None, True)


def test_a_rubrica_match_needs_both_readings_too(monkeypatch, events):
    theft, misappropriation = dict(THEFT, institutions=["sottrazione"]), dict(MISAPPROPRIATION, institutions=["abuso"])
    state = _state(monkeypatch, case_read.pair(_read(theft), _read(misappropriation)))     # no row for either: rubrica
    posture.mark_sides(state, T105.IMPUTATO)
    assert state["charge"]["rule"] == posture.READ_DISAGREE_RULE
    assert next(d for e, d in events if e == "first_read_pair")["charges"] == ["624 c.p.", "646 c.p."]
    state = _state(monkeypatch, case_read.pair(_read(theft), _read(dict(theft, claim="Altro"))))
    posture.mark_sides(state, T105.IMPUTATO)
    # 79.19.38 addendum (B1 (1)): both readings' own names designate 624 c.p. -- agreed, the hypothesis rule's charge
    assert state["charge"] == {"article": "624 c.p.", "rule": "read_hypothesis"}


def test_the_users_article_decides_and_the_pair_is_logged_all_the_same(monkeypatch, events):
    state = _state(monkeypatch, case_read.pair(_read(THEFT), _read(MISAPPROPRIATION)),
                   case="Il PM contesta al collega l'art. 646 c.p. per la bicicletta di Marta Neri.")
    posture.mark_sides(state, T105.IMPUTATO)
    assert state["charge"] == {"article": "646 c.p.", "rule": "user_article"}
    log = next(d for e, d in events if e == "first_read_pair")
    assert (log["agree"], log["decides"], log["readings"]) == (False, False, [])


def test_an_unpaired_read_is_79_19_37_1_s(monkeypatch, events):
    state = _state(monkeypatch, _read(THEFT, MISAPPROPRIATION))
    posture.mark_sides(state, T105.IMPUTATO)
    assert state["charge"] == {"article": "646 c.p.", "rule": "read_hypothesis"}
    assert not [d for e, d in events if e == "first_read_pair"]


def test_each_reading_s_offence_is_judged_by_the_fit(monkeypatch, events):
    monkeypatch.setattr(applicability, "enabled", lambda: True)
    state = T371._fit_state()
    for rec in state["records"].values():
        rec.pop("charged", None)
    state["charge"] = {"article": "", "rule": posture.READ_DISAGREE_RULE, "readings": ["646 c.p.", "624 c.p."]}
    asked = []

    def judge(norms, facts, role, **kw):
        asked.append([n["article"] for n in norms])
        return {"judgments": [{"article": n["article"], "fit": "si", "verified": True, "state": "verified"}
                              for n in norms]}
    assert flow.fit_charged_topup(state, {"role": "persona offesa"}, [], judge=judge) == ["646 c.p."]
    assert asked == [["646 c.p."]]          # 624 c.p. already judged


# --- B. the line step: each reading's offence a candidate ------------------------------------------------------------------

def test_a_penal_view_with_the_readings_apart_offers_each_reading_s_offence(events):
    inp = T371._victim_inp()
    inp.update(settled_charge="", settled_charge_rule=posture.READ_DISAGREE_RULE, read_charges=["624 c.p.", "646 c.p."],
               frame={**inp["frame"], "rito": {}})            # no rito verified: the readings' article reads the frame
    cands, others = L.line_candidates(inp)
    road = L.config()["roads"]["read_charge"]
    assert [(c["id"], c["article"], c["road"]) for c in cands][:2] == [("C1", "624 c.p.", road), ("C2", "646 c.p.", road)]
    assert L.candidate_order(inp)["frame"] == "penale" and L.fixed_charge(inp, cands) == {}
    assert "già fissato" not in L.human_text(inp, cands, others)
    reply = [{"id": "C2", "ruolo": "linea", "perché": "La bicicletta era stata prestata."},
             {"id": "C1", "ruolo": "subordinata", "perché": "Se il prestito non è provato."}]
    import test_v79_19_36 as T36
    call, _ = T36._replies(json.dumps(reply))
    res = L.analyse(inp, call=call)
    assert res["status"] == "ok" and res["analysis"]["linea_principale"]["articolo"] == "646 c.p."
    assert [x["articolo"] for x in res["analysis"][A.SUBORDINATES]] == ["624 c.p."]


def test_a_reading_s_offence_carries_its_fit_verdict():
    inp = T371._victim_inp(fit_no=True)
    inp.update(settled_charge="", read_charges=["646 c.p.", "624 c.p."])
    cands, _ = L.line_candidates(inp)
    assert cands[0]["article"] == "646 c.p." and cands[0]["fit_no"]           # a verified «no»: «subordinata» at most


# --- C1. the ruling's case sentence, quoted ------------------------------------------------------------------------------

def test_a_ruling_carries_its_case_sentence_quoted_not_its_s_id(monkeypatch):
    _, seen = T33._write(monkeypatch, "La servitù è sorta (art. 1062 c.c.).")
    assert f"«{T33.P1}» (riguarda la frase del caso «{T33.SENTENCES[1][1]}»)" in seen["human"]
    assert "(riguarda S" not in seen["human"]
    assert O.ruling_ref({"frase": "S9", "fatto": ""}) == "" and O.ruling_ref({"frase": "S2"}) == " (riguarda S2)"


# --- C2. repetition ------------------------------------------------------------------------------------------------------

RULING = "Cass. pen., Sez. 3, n. 7001/2026"
PASSAGE = ("Il reato si configura anche in assenza di un contatto fisico diretto, purché sia lesa la libertà di "
           "autodeterminazione della vittima.")
PROSE = ("**1. Qualificazione**\n\nIl fatto integra il reato (art. 609-bis c.p.). La Cassazione ha chiarito che il reato "
         "si configura anche senza contatto fisico (Cass. pen., Sez. 3, n. 7001/2026). Questo principio è applicabile al "
         "caso, in quanto Bruno Galli ha agito con violenza.\n\n**3. Risposte**\n\n**a) Che reato è?**\nIl caso non "
         "precisa gli atti. La Cassazione ha chiarito che il reato si configura anche senza contatto fisico (Cass. pen., "
         "Sez. 3, n. 7001/2026). Questo principio è applicabile al caso, in quanto Bruno Galli ha agito con violenza. "
         "Resta da verificare l'età della vittima.")


def test_a_repeated_ruling_sentence_and_the_sentence_repeated_with_it_are_cut_to_the_first():
    text, removed = O.repeated_rulings(PROSE, [RULING], [PASSAGE])
    assert text.count("n. 7001/2026") == 1 and text.count("Questo principio è applicabile") == 1
    assert "Il caso non precisa gli atti. Resta da verificare l'età della vittima." in text
    assert len(removed) == 2 and removed[0].startswith("La Cassazione ha chiarito")
    assert text.startswith("**1. Qualificazione**\n\nIl fatto integra il reato")


def test_a_passage_quoted_twice_is_cut_and_other_repeats_are_left_alone():
    prose = (f"Come insegna la Corte, «{PASSAGE}» Il reato sussiste.\n\nIn sintesi, «{PASSAGE}»\n\n"
             "Il reato sussiste. Il reato sussiste.")
    text, removed = O.repeated_rulings(prose, [], [PASSAGE])
    assert text.count(PASSAGE) == 1 and len(removed) == 1
    assert text.endswith("Il reato sussiste. Il reato sussiste.")         # no ruling: never touched
    assert O.repeated_rulings("Nessuna pronuncia.", [RULING], [PASSAGE]) == ("Nessuna pronuncia.", [])
    # the article's own words a passage quotes are the article's: quoted twice, never cut
    law = "Chiunque cagiona un perdurante e grave stato di ansia o di paura è punito."
    passage = f"Il delitto si caratterizza per un evento di «perdurante e grave stato di ansia o di paura» nella vittima."
    twice = ("La difesa nega un «perdurante e grave stato di ansia o di paura». Più avanti: la difesa nega un "
             "«perdurante e grave stato di ansia o di paura» in Carla Riva.")
    assert O.repeated_rulings(twice, [], [passage], [law]) == (twice, [])
    assert len(O.repeated_rulings(twice, [], [passage])[1]) == 1           # with no article text: read as the passage


def test_the_writer_logs_the_repetition_removed(monkeypatch):
    sentence = (f"Come afferma {T33.R1}, conta lo stato dei luoghi al momento in cui i fondi hanno cessato di "
                f"appartenere allo stesso proprietario.")
    out, _ = T33._write(monkeypatch, f"{sentence}\n\n**3. Risposte**\n\n{sentence}")
    assert out["text"].count("4321/2025") == 1 and out["checks"]["repetition_removed"] == [sentence]


RENDERED = ("**Termini**\n\n"
            "- prescrizione ordinaria (diritti da contratto): termine di 10 anni dal giorno in cui il diritto può essere "
            "fatto valere — da verificare: il caso non dice le date da cui decorre (art. 2946 c.c.).\n"
            "- querela: termine di 3 mesi dalla notizia del fatto che costituisce il reato — da verificare: il caso non "
            "dice le date da cui decorre (art. 124 c.p.).\n\n"
            "**Procedibilità e competenza**\n\n"
            "- Furto (art. 624 c.p.): procedibile a querela della persona offesa.\n"
            "- Da verificare: il caso non dice la data del fatto. Da essa decorre la prescrizione del reato (art. 157 "
            "c.p.).\n"
            "- denuncia delle difformità e dei vizi dell'opera (appalto) (art. 1667 c.c.): da verificare: il caso non "
            "dice un'opera compiuta o consegnata.")


def test_the_computed_section_s_open_points_are_one_line_listing_the_items():
    text, log = flow.unknown_once(RENDERED)
    lines = text.split("\n")
    assert lines[2] == ("- prescrizione ordinaria (diritti da contratto): termine di 10 anni dal giorno in cui il "
                        "diritto può essere fatto valere (art. 2946 c.c.).")
    assert lines[3] == ("- Da verificare, il caso non dice: le date da cui decorre — prescrizione ordinaria (diritti "
                        "da contratto) (art. 2946 c.c.), querela (art. 124 c.p.); la data del fatto — da essa decorre "
                        "la prescrizione del reato (art. 157 c.p.); un'opera compiuta o consegnata — denuncia delle "
                        "difformità e dei vizi dell'opera (appalto) (art. 1667 c.c.).")
    assert lines[4] == "- querela: termine di 3 mesi dalla notizia del fatto che costituisce il reato (art. 124 c.p.)."
    assert text.count("il caso non dice") == 1 and "- Furto (art. 624 c.p.): procedibile a querela" in text
    assert log["facts"] == ["le date da cui decorre", "la data del fatto", "un'opera compiuta o consegnata"]
    assert len(log["lines"]) == 4


def test_one_open_point_is_left_as_it_is():
    one = "- querela: termine di 3 mesi — da verificare: il caso non dice le date da cui decorre (art. 124 c.p.)."
    assert flow.unknown_once(one) == (one, {})
    tail = ("Da verificare: il caso non dice quale domanda dell'art. 2653 c.c. si propone sull'immobile.\n"
            "- usucapione (art. 1158 c.c.): da verificare: il caso non dice il possesso.")
    text, _ = flow.unknown_once(tail)
    assert text == ("Da verificare, il caso non dice: quale domanda dell'art. 2653 c.c. si propone sull'immobile; "
                    "il possesso — usucapione (art. 1158 c.c.).")


# --- C3. the title line on every export ------------------------------------------------------------------------------------

def test_the_title_line_is_the_writer_s_or_added():
    own = "**Parere legale per Bruno Galli**\n\n**1. Qualificazione**\n\nTesto."
    assert X.with_title(own, "Altro") == own
    page = "**1. Qualificazione giuridica dei fatti**\n\nTesto."
    assert X.with_title(page, "Marta Neri").startswith("**Parere legale per Marta Neri**\n\n**1. Qualificazione")
    assert X.with_title(page, "").startswith("**Parere legale**\n\n")


def test_both_exports_carry_the_title_line_on_the_fallback_page(monkeypatch):
    page = "**1. Qualificazione giuridica dei fatti**\n\nIl collega ha venduto la bicicletta."
    md = X.build_md(page, None, "Marta Neri presta la bicicletta.", "Marta Neri")
    assert "## Parere legale per Marta Neri" in md and md.index("Parere legale per") < md.index("1. Qualificazione")
    from docx import Document
    doc = Document(io.BytesIO(X.build_docx(page, None, "Marta Neri presta la bicicletta.", "Marta Neri")))
    heads = [p.text for p in doc.paragraphs if p.style.name.startswith("Heading")]
    assert heads[:3] == ["Parere", "Parere legale per Marta Neri", "1. Qualificazione giuridica dei fatti"]
    assert X.build_md("**Parere legale per Bruno Galli**\n\nTesto.", None, "", "").count("Parere legale") == 1


def test_the_opinion_names_its_clients(monkeypatch):
    monkeypatch.setattr(flow, "clients_of", lambda s: [{"name": "Bruno Galli"}, {"name": "Carla Riva"},
                                                       {"name": "Dino Sala"}])
    assert flow.opinion_client({}) == "Bruno Galli, Carla Riva e Dino Sala"
    monkeypatch.setattr(flow, "clients_of", lambda s: [])
    monkeypatch.setattr(flow, "client_of", lambda s: "Marta Neri")
    assert flow.opinion_client({}) == "Marta Neri"
