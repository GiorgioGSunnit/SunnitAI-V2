"""79.19.40.41 -- one new switch and five repairs. Part 1 (ACT_DRAFTING, default off): with REQUEST_TYPES on and the
switch off a request sorted «atto» with a case is answered with the opinion, which names the act that fits and says
drafting from the case is not active yet -- no template, no variants question, no act_pending; a template request with
no case goes as with REQUEST_TYPES off. 2a: a law written with its date or «n.» is that act, a list of articles before
«del/della» belongs to it, a penal law's offence is computed and the riti follow the most serious. 2b: the writer gets
the charged articles as a fixed block. 2c: the role call lists no «none» item, is capped, and keeps a cut reply's
complete items. 2d: a defence ground is any delivered «sì»/«dipende» that is not the charge or an aggravating
circumstance. 2e: after act_not_drafted the next message is the defence line. Synthetic fixtures only: invented names
(Alfa, Beta, Caio, Gamma), invented facts, no real matter, no model, no graph.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from src.rag import act_drafting as AD  # noqa: E402
from src.rag import case_frame as CF  # noqa: E402
from src.rag import intake as IN  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import lawyer_method as LM  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import posture as P  # noqa: E402
from src.rag import request_blueprint as RB  # noqa: E402
from src.rag import verbose_logger  # noqa: E402


@pytest.fixture
def logged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


def _events(logged, name):
    return [d for e, d in logged if e == name]


def _never(*a, **k):
    raise AssertionError("not expected")


@pytest.fixture
def types_only(monkeypatch):
    """REQUEST_TYPES on, ACT_DRAFTING off (its default)."""
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.delenv("ACT_DRAFTING", raising=False)


@pytest.fixture
def drafting(monkeypatch):
    monkeypatch.setenv("REQUEST_TYPES", "true")
    monkeypatch.setenv("ACT_DRAFTING", "true")


# --- Part 1: ACT_DRAFTING ---------------------------------------------------------------------------------------------

def test_part1_the_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv("ACT_DRAFTING", raising=False)
    assert AD.drafting_on() is False


def _routed(monkeypatch, asked, given, also=()):
    bp = {"asked": asked, "also": list(also), "given": given, "act": {"named": False, "name": ""},
          "request_sentences": ["S1"], "client": "Alfa", "stage": "pre_filing", "by": "rule"}
    monkeypatch.setattr(RB, "read", lambda *a, **k: dict(bp))
    base = {"deliverable": "parere", "route": IN.CASE_FIRST, "rito": "civile"}
    return RB.applied(dict(base), "x", "testo" if given in ("documento", "entrambi") else "")


@pytest.mark.parametrize("given", ["caso", "documento", "entrambi"])
def test_part1_off_an_act_with_a_case_is_routed_to_the_opinion(types_only, monkeypatch, given):
    got = _routed(monkeypatch, "atto", given)
    assert got["route"] == IN.CASE_FIRST and got["form"] == "parere" and got["deliverable"] == "parere"
    assert got["route"] != RB.ROUTE_ACT and got.get("act_drafting") is False


@pytest.mark.parametrize("given", ["caso", "documento"])
def test_part1_on_the_act_route_as_in_40(drafting, monkeypatch, given):
    got = _routed(monkeypatch, "atto", given)
    assert (got["route"], got["form"], got["deliverable"]) == (RB.ROUTE_ACT, "atto", "atto")


def test_part1_off_a_template_request_with_no_case_goes_as_with_request_types_off(types_only, monkeypatch):
    got = _routed(monkeypatch, "atto", "niente")
    assert got["route"] == IN.GENERATION and got["form"] == RB.TODAY


def test_part1_off_the_flow_keeps_no_act_form_and_offers_nothing(types_only):
    state = {"intake": {"form": "atto", "blueprint": {"asked": "atto", "also": []}}}
    assert flow.request_form(state) == "" and flow.names_act(state) is True
    offer = {"intake": {"blueprint": {"asked": "parere", "also": ["atto"]}}, "act_material": {}}
    assert flow.offers_act(offer) is False and flow.act_offer(offer) is None and flow.names_act(offer) is True


def test_part1_on_nothing_is_named_the_act_is_drafted(drafting):
    state = {"intake": {"form": "atto", "blueprint": {"asked": "atto", "also": []}}}
    assert flow.request_form(state) == "atto" and flow.names_act(state) is False


def _named_state(act=None, posture=None):
    return {"intake": {"blueprint": {"asked": "atto", "also": [], "act": act or {"named": False, "name": ""}}},
            "posture": posture or {"family": "civile", "role": "terzo", "stage": "pre_filing"}}


def test_part1_the_act_named_in_the_request(types_only, logged):
    text = AD.named_section(_named_state({"named": True, "name": "Atto di citazione"}))
    assert text.startswith(AD.NAMED_HEAD) and "Atto di citazione, come indicato nella richiesta." in text
    assert text.rstrip().endswith(AD.NOT_ACTIVE)
    (data,) = _events(logged, AD.ACT_EVENT)
    assert data["on"] is False and data["asked"] == "atto" and data["act_named"] == ["Atto di citazione"]


def test_part1_the_table_s_one_act_with_its_article_and_reason(types_only, monkeypatch, logged):
    one = {"name": "Atto Alfa", "article": "1 c.p.c.", "why": "ragione Beta"}
    monkeypatch.setattr(AD, "choose", lambda bp, posture, case: {"source": AD.SOURCE_TABLE, "rows_matched": [3],
                                                                 "acts": [one], "act": one})
    text = AD.named_section(_named_state())
    assert "Atto Alfa (1 c.p.c.): ragione Beta" in text and AD.NOT_ACTIVE in text
    assert _events(logged, AD.ACT_EVENT)[0]["table_rows"] == [3]


def test_part1_several_acts_are_named_and_none_gives_only_the_line(types_only, monkeypatch):
    acts = [{"name": "Atto Alfa", "article": "", "why": ""}, {"name": "Atto Beta", "article": "", "why": ""}]
    monkeypatch.setattr(AD, "choose", lambda bp, posture, case: {"source": AD.SOURCE_ASKED, "rows_matched": [1, 2],
                                                                 "acts": acts, "act": None})
    text = AD.named_section(_named_state())
    assert "Atto Alfa" in text and "Atto Beta" in text and AD.NOT_ACTIVE in text
    monkeypatch.setattr(AD, "choose", lambda bp, posture, case: {"source": AD.SOURCE_ASKED, "rows_matched": [],
                                                                 "acts": [], "act": None})
    text = AD.named_section(_named_state())
    assert AD.NOT_ACTIVE in text and "Atto Alfa" not in text


def _single_shot_env(monkeypatch, blueprint, material=None):
    seen = {}

    def take(state, read, message, request=""):
        state["intake"] = {"form": "atto", "blueprint": dict(blueprint)}
        state["questions"] = []
    monkeypatch.setattr(flow, "take_intake", take)
    monkeypatch.setattr(flow, "apply_stated", lambda *a, **k: None)
    monkeypatch.setattr(flow, "apply_intake_client", lambda *a, **k: None)
    monkeypatch.setattr(flow, "prepare_side", lambda st: None)
    monkeypatch.setattr(flow, "covered_topics", lambda st: [])

    def write(state, numbers):
        if material is not None:
            state["act_material"] = material
        return "Il parere sul caso di Alfa.", []
    monkeypatch.setattr(flow, "write_answer", write)
    monkeypatch.setattr(AD, "prepared", _never)
    return seen


def test_part1_off_single_shot_answers_with_the_opinion_naming_the_act(types_only, monkeypatch, logged):
    _single_shot_env(monkeypatch, {"asked": "atto", "also": [], "act": {"named": True, "name": "Atto di appello"}},
                     material={"case": "Alfa è stato condannato."})
    got = flow.single_shot("Alfa è stato condannato. Si rediga l'atto di appello.", "it", intake={"form": "atto"})
    assert got["kind"] == "answer" and "act_pending" not in got
    answer = got["answer"]
    assert answer.startswith("Il parere sul caso di Alfa.") and AD.NAMED_HEAD in answer
    assert "Atto di appello, come indicato nella richiesta." in answer and AD.NOT_ACTIVE in answer
    assert "act_material" not in got["state"] and not _events(logged, "act_template")


def test_part1_off_an_opinion_with_also_atto_names_it_and_offers_nothing(types_only, monkeypatch):
    _single_shot_env(monkeypatch, {"asked": "parere", "also": ["atto"], "act": {"named": True, "name": "Ricorso"}},
                     material={})
    got = flow.single_shot("Un caso di Beta.", "it", intake={})
    assert "act_pending" not in got and "Ricorso, come indicato nella richiesta." in got["answer"]
    assert AD.OFFER_LINE not in got["answer"] and "Se vuoi, posso redigere" not in got["answer"]


@pytest.fixture
def api(monkeypatch):
    import src.chatbot.api as api
    monkeypatch.setattr(api.chatbot, "_save_sessions", lambda *a, **k: None)
    monkeypatch.setattr(api, "vlog", lambda *a, **k: None)
    monkeypatch.setattr(api, "_get_cached_sections", lambda s: [])
    return api


class _Session:
    def __init__(self, messages=()):
        self.messages = list(messages)
        self.session_language, self.title, self._dirty, self.anchors = "it", "t", False, {}

    def add_message(self, role, content, metadata=None):
        self.messages.append(SimpleNamespace(role=role, content=content, metadata=metadata))


def test_part1_off_the_act_route_drafts_nothing(api, monkeypatch, types_only):
    monkeypatch.setattr(flow, "single_shot", _never)
    session = _Session()
    assert asyncio.run(api._act_case(session, "sid", "un caso narrato", "it", {"route": RB.ROUTE_ACT})) is None
    assert session.messages == []


def test_part1_off_a_kept_question_is_not_read_as_its_answer(api, monkeypatch, types_only):
    pending = {"stage": AD.STAGE_OFFER, "brief": {"atto": "x"}, "premise": "", "choice": {}, "candidates": []}
    session = _Session([SimpleNamespace(role="assistant", content="parere", metadata={"act_pending": pending})])
    monkeypatch.setattr(api.chatbot, "get_session", lambda *a, **k: session)
    seen = []
    monkeypatch.setattr(api, "_act_variant_turn", lambda *a, **k: seen.append(a))
    src = (ROOT / "src" / "chatbot" / "api.py").read_text(encoding="utf-8")
    assert "if _request_types_on() and _act_drafting_on():" in src       # the variants turn only with drafting on
    assert "_request_types_on() \\\n            and _act_drafting_on():" in src     # the download's kept brief too


# --- 2a: the charge's law ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["322 e 323 del d.lgs. 12 gennaio 2019, n. 14", "artt. 322 e 323 d.lgs. n. 14/2019",
                                   "322 e 323 d.lgs. 14/2019"])
def test_part2a_the_act_s_number_is_the_one_after_n(value):
    got = CF.value_articles(value)
    assert [(a["number"], a["code"]) for a in got] == [("322", "dlgs14/2019"), ("323", "dlgs14/2019")]
    assert all(CF.is_penal(a) for a in got)


def test_part2a_a_single_dated_article():
    got = CF.parse_article("322 d.lgs. 12 gennaio 2019, n. 14")
    assert (got["number"], got["code"], got["rest"]) == ("322", "dlgs14/2019", "d.lgs. 14/2019")


@pytest.mark.parametrize("value, want", [
    ("640 c.p. e 61 n. 5 c.p.", [("640", "cp"), ("61", "cp")]),
    ("artt. 640 e 648 c.p.", [("640", "cp"), ("648", "cp")]),
    ("73, comma 5, d.P.R. 309/1990", [("73", "dpr309/1990")]),
    ("2 e 8 del decreto legislativo 10 marzo 2000, n. 74", [("2", "dlgs74/2000"), ("8", "dlgs74/2000")]),
])
def test_part2a_a_part_number_is_no_article_and_a_list_takes_its_law(value, want):
    assert [(a["number"], a["code"]) for a in CF.value_articles(value)] == want


PENAL = {"rito": "penale"}
ROW_322 = {"_article": ("322", "d.lgs. 14/2019"),
           "s": {"plain_text": "È punito con la reclusione da tre a dieci anni l'imprenditore che ha distratto i beni."}}
ROW_323 = {"_article": ("323", "d.lgs. 14/2019"),
           "s": {"plain_text": "È punito con la reclusione da sei mesi a due anni l'imprenditore che ha aggravato il "
                               "proprio dissesto."}}


def test_part2a_a_penal_law_s_article_is_an_offence():
    assert flow.lead_offence("322 d.lgs. 14/2019", PENAL) and flow.special_offence("322 d.lgs. 14/2019")
    assert not flow.special_offence("2043 c.c.") and not flow.special_offence("405 c.p.p.")
    assert not flow.lead_offence("322 d.lgs. 14/2019", {"rito": "civile"})


def test_part2a_the_pena_from_its_own_text_and_the_riti_on_the_most_serious():
    pena, number = LM.charge_pena("322 d.lgs. 14/2019", [ROW_322])
    assert "da tre a dieci anni" in pena and number == ""        # never a c.p. number for the c.p.'s lists
    assert P.heaviest(["323 d.lgs. 14/2019", "322 d.lgs. 14/2019"], [ROW_322, ROW_323]) == "322 d.lgs. 14/2019"
    posture = {**PENAL, "prior_decisions": [{"outcome": "contestazione",
                                             "articles": ["323 d.lgs. 14/2019", "322 d.lgs. 14/2019"]}]}
    got = LM.charge_rites({}, [ROW_322, ROW_323], posture)
    assert got and got[0]["charge"] == "322 d.lgs. 14/2019" and "dieci anni" in got[0]["pena"]


# --- 2b: the charged articles, a fixed block -------------------------------------------------------------------------------

def test_part2b_the_block_lists_only_the_charge_and_its_rule(monkeypatch):
    monkeypatch.setattr(CF, "charges", lambda st: ["322 d.lgs. 14/2019", "2043 c.c."])
    state = {"posture": {"rito": "penale"}, "records": {"62 c.p.": {"side": "threat", "side_why": "letto"}}}
    labels = O.charged_labels(state)
    assert labels == ["322 d.lgs. 14/2019"]               # a civil article and a read record are not the charge
    block = O.charged_block(labels)
    assert block.startswith(O.CHARGED_LEAD) and "- art. 322 d.lgs. 14/2019" in block and O.CHARGED_RULE in block
    assert O.charged_labels({"posture": {"rito": "civile"}}) == [] and O.charged_block([]) == ""


# --- 2c: the role call on a long document ---------------------------------------------------------------------------------

LONG = " ".join(f"Nella pagina {i} si legge che a Caio è contestato un fatto diverso." for i in range(1, 60))


def test_part2c_the_instruction_lists_no_none_and_holds_the_cap():
    text = RB.role_system()
    assert "- none" not in text and str(RB.ROLE_MAX_ITEMS) in text and "{" in text and "{{" not in text


def test_part2c_none_items_are_ignored_and_the_list_capped():
    many = {"frasi": [{"id": f"S{i}", "tipo": "none" if i % 2 else "charge_against_client"} for i in range(1, 50)]}
    got = RB.role_by_numbers(LONG, "Caio", call=lambda m: json.dumps(many))
    assert len(got["ids"]) == RB.ROLE_MAX_ITEMS and set(got["kinds"].values()) == {"charge_against_client"}
    assert not got["dropped"] and got["capped"] > 0


def test_part2c_a_reply_cut_by_its_length_keeps_its_complete_items():
    cut = '{"frasi": [{"id": "S1", "tipo": "charge_against_client"}, {"id": "S2", "tipo": "client_cla'

    class LengthFinishReasonError(Exception):
        completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=cut))])

    def boom(messages):
        raise LengthFinishReasonError()
    got = RB.role_by_numbers(LONG, "Caio", call=boom)
    assert got["ids"] == ["S1"] and got["cut"] == "LengthFinishReasonError" and "error" not in got
    plain = RB.role_by_numbers(LONG, "Caio", call=lambda m: cut)
    assert plain["ids"] == ["S1"] and plain["salvaged"] == 1


def test_part2c_another_failure_is_still_a_failure():
    def boom(messages):
        raise TimeoutError()
    assert RB.role_by_numbers(LONG, "Caio", call=boom)["error"] == "chiamata fallita: TimeoutError"


# --- 2d: the defence's grounds --------------------------------------------------------------------------------------------

VERIFIED = {"analysis": {"linea_principale": {"articolo": "640 c.p.", "stato": "verificata", "tesi": "truffa"},
                         "linea_subordinata": {"articolo": "61 c.p.", "stato": "verificata",
                                               "tesi": "le aggravanti rafforzano l'addebito"}},
            "relabel": {"applied": True, "accusa": {"articolo": "640 c.p."}, "difesa": {"articolo": ""}, "accuse": []}}


def _defence_state(approved):
    state = {"posture": {"family": "penale", "rito": "penale", "role": "imputato"}, "sentences": [],
             "intake": {"blueprint": {"client": "Caio"}},
             "records": {"62 c.p.": {"rubrica": "Circostanze attenuanti comuni"},
                         "625 c.p.": {"rubrica": "Circostanze aggravanti"},
                         "52 c.p.": {"rubrica": "Difesa legittima"}},
             "writer_approved": {"si": list(approved), "dipende": [], "procedural": ["405 c.p.p."]}}
    RB.settle_role(state, "Caio è stato rinviato a giudizio per truffa.")
    return state


def test_part2d_the_first_delivered_ground_leads(drafting):
    b = AD.brief(_defence_state(["640 c.p.", "625 c.p.", "62 c.p.", "52 c.p."]), {"verified": VERIFIED})
    assert b["difesa"]["norma"] == "62 c.p." and b["difesa"]["tesi"] == "Circostanze attenuanti comuni"
    norms = [g["norma"] for g in b["motivi"]]
    assert norms[0] == "62 c.p." and "61 c.p." not in norms and "625 c.p." not in norms and "640 c.p." not in norms
    assert b["motivi"][0]["via"] == "principale" and "405 c.p.p." not in norms
    assert "Linea della difesa: Circostanze attenuanti comuni (62 c.p.)" in AD.premise(b)


def test_part2d_with_none_the_act_is_not_drafted(drafting):
    b = AD.brief(_defence_state(["640 c.p.", "625 c.p."]), {"verified": VERIFIED})
    assert b["difesa"] is None and AD.PREMISE_NO_DEFENCE in AD.premise(b)


def test_part2d_aggravating_by_table_or_rubrica_never_mitigating():
    state = {"records": {"625 c.p.": {"rubrica": "Circostanze aggravanti"}}}
    assert AD.aggravating(state, "61 c.p.") and AD.aggravating(state, "577 c.p.") and AD.aggravating(state, "625 c.p.")
    assert not AD.aggravating(state, "62 c.p.") and not AD.aggravating(state, "62-bis c.p.")


# --- 2e: the defence line after act_not_drafted ---------------------------------------------------------------------------

def _not_drafted(monkeypatch):
    b = {"atto": "Atto di appello", "lato": "difesa", "addebito": ["640 c.p."], "difesa": None, "linea": None,
         "motivi": [], "subordinata": [], "approvati": ["62 c.p."]}
    choice = {"source": AD.SOURCE_TABLE, "rows_matched": [0], "acts": [{"name": "Atto di appello"}],
              "act": {"name": "Atto di appello"}}
    monkeypatch.setattr(AD, "brief", lambda state, material: dict(b))
    monkeypatch.setattr(AD, "choose", lambda bp, posture, case: choice)
    return AD.prepared({"posture": {}, "intake": {"blueprint": {}}})


def test_part2e_the_not_drafted_answer_keeps_the_defence_question(monkeypatch, logged):
    prep = _not_drafted(monkeypatch)
    assert prep["not_drafted"] and prep["pending"]["stage"] == AD.STAGE_DEFENCE
    assert prep["pending"]["brief"]["addebito"] == ["640 c.p."]


@pytest.mark.parametrize("reply, norma, tesi", [
    ("art. 62 n. 6 c.p., il danno è stato risarcito prima del giudizio", "62 c.p.", True),
    ("Sosterrei che Caio non sapeva della falsità dei documenti", "", True),
])
def test_part2e_the_reply_is_read_as_the_defence_line(monkeypatch, reply, norma, tesi):
    pending = _not_drafted(monkeypatch)["pending"]
    got = AD.defence_answer(pending, reply)
    assert got is not None and got["norma"].startswith(norma) and bool(got["tesi"]) is tesi


@pytest.mark.parametrize("reply", ["sì", "no", "non so", "boh", "", "ok"])
def test_part2e_a_reply_that_indicates_none_is_none(monkeypatch, reply):
    assert AD.defence_answer(_not_drafted(monkeypatch)["pending"], reply) is None


def test_part2e_the_act_is_drafted_on_the_line_from_the_same_brief(monkeypatch, logged):
    pending = _not_drafted(monkeypatch)["pending"]
    prep = AD.from_defence(pending, {"norma": "62 c.p.", "tesi": "danno risarcito"})
    b = prep["brief"]
    assert b["difesa"] == {"norma": "62 c.p.", "tesi": "danno risarcito", "fatti": []}
    assert b["motivi"][0]["norma"] == "62 c.p." and "62 c.p." not in b["approvati"]
    assert "Linea della difesa: danno risarcito (62 c.p.)" in prep["premise"] and prep["answer"] == ""
    thesis = AD.from_defence(pending, {"norma": "", "tesi": "Caio era altrove"})
    assert "Linea della difesa: Caio era altrove." in thesis["premise"]


def test_part2e_api_the_line_drafts_and_none_is_asked_once_more(api, monkeypatch, drafting):
    pending = _not_drafted(monkeypatch)["pending"]
    session = _Session([SimpleNamespace(role="assistant", content="premessa", metadata={"act_pending": pending})])
    monkeypatch.setattr(flow, "single_shot", _never)
    first = asyncio.run(api._act_variant_turn(session, "sid", "non so", None, None))
    assert first.status_messages == ["act_not_drafted"] and first.answer == AD.REASK_DEFENCE
    assert session.messages[-1].metadata["act_pending"]["reasked"] is True
    assert asyncio.run(api._act_variant_turn(session, "sid", "boh", None, None)) is None     # asked once only
    seen = []
    monkeypatch.setattr(AD, "on_template", lambda prep, classify, generate, catalog, **k: seen.append(prep) or {
        "used": AD.USED_TEMPLATE, "body": "ATTO", "line": "", "pending": None})
    session2 = _Session([SimpleNamespace(role="assistant", content="premessa", metadata={"act_pending": pending})])
    got = asyncio.run(api._act_variant_turn(session2, "sid", "art. 62 n. 6 c.p., il danno è stato risarcito", None,
                                            None))
    assert got.status_messages == ["act_mode"] and "ATTO" in got.answer
    assert seen and seen[0]["brief"]["difesa"]["norma"].startswith("62") and seen[0]["brief"]["addebito"] == ["640 c.p."]


# --- the whole build ------------------------------------------------------------------------------------------------------

def test_docs_and_copy_rows():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `ACT_DRAFTING`" in flags
    limits = (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
    assert "79.19.40.41" in limits
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for text in (AD.NAMED_HEAD, AD.NOT_ACTIVE, AD.NAMED_SEVERAL[:30], O.CHARGED_LEAD, O.CHARGED_RULE[:60],
                 AD.REASK_DEFENCE[:50], AD.PREMISE_DEFENCE_THESIS[:18]):
        assert text in copy, text
    assert "79.19.40.41" in copy


def test_the_protected_files_are_unchanged():
    import subprocess
    got = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "data/distinction_notes.json",
                          "data/distinction_note_facts.json", "data/act_by_stage.json"], cwd=ROOT)
    assert got.returncode == 0
