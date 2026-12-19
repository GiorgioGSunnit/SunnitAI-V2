"""79.19.40.39.1 -- repairs only (no new switch). Part 1: the procedural search's articles, which the fit does not
judge, reach the writer as their own group under WRITER_APPROVED; part 2: the client's role read from the case even
when the intake has one, a conviction fixing the accused, the party the reader assists as its lawyer, no «Chi
assisti» inside the opinion; part 3: the scanned quote's alignment tolerant of a scan, a description asked again by
sentence id; part 4: the act's brief carries the delivered articles, no placeholder printed, the grounds on the
client's side, the rulings' two sources counted; part 5: the duty in the institutes form, «Altri articoli considerati»
once per text and never the line, every pool article's fate recorded, fit_feed's seconds by phase. Synthetic fixtures
only: invented names (Alfa, Beta, Caio, Tizio, Mevio, Delta), invented facts and rulings, no real matter, no model,
no graph.
"""

import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

import test_v79_19_33 as R33  # noqa: E402
from src.rag import act_drafting as AD  # noqa: E402
from src.rag import case_frame as CF  # noqa: E402
from src.rag import fit_feed as FF  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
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


def _verdict(fit, state="verified"):
    return {"fit": fit, "state": state, "failing": "", "why": "", "contradicts": []}


def _events(logged, name):
    return [d for e, d in logged if e == name]


# --- Part 1: the procedural articles reach the writer ------------------------------------------------------------------------

def _proc_state():
    return {"records": {"9001 c.c.": {"grade": 3}, "700 c.p.c.": {"grade": 3}, "702 c.p.c.": {"grade": 2},
                        "703 c.p.c.": {"grade": 1}},
            "applicability": {"verdicts": {"9001 c.c.": _verdict("si")}, "not_judged": ["700 c.p.c.", "702 c.p.c."]},
            "procedural_search": {"places": {"placed": [{"article": "700 c.p.c.", "why": "cap"},
                                                        {"article": "703 c.p.c.", "why": "gate"}],
                                             "in_cap": ["702 c.p.c."], "over_limit": []}}}


def test_part1_a_procedural_article_placed_and_not_judged_reaches_the_writer_s_material(monkeypatch, logged):
    monkeypatch.setenv("WRITER_APPROVED", "true")
    monkeypatch.setenv("WRITER_APPROVED_CAP", "0")          # outside the cap
    state = _proc_state()
    out = FF.writer_material(state, {"lines": ["9001 c.c."], "grade3": ["700 c.p.c."], "grade2": ["702 c.p.c."],
                                     "general_part": []})
    assert out["procedural"] == ["700 c.p.c.", "702 c.p.c."]
    assert out["approved"] == [] and out["grade3"] == [] and out["grade2"] == []
    assert state["writer_approved"]["procedural"] == ["700 c.p.c.", "702 c.p.c."]
    assert state["writer_approved"]["procedural_left"] == [{"article": "703 c.p.c.", "why": "voto 1"}]
    assert FF.must_address(state, out) == ["9001 c.c."]     # never in WRITER_MUST_ADDRESS
    assert O.tier_of("700 c.p.c.", out) == O.TIER_CONFIRMED and O.tier_of("702 c.p.c.", out) == O.TIER_POSSIBLE


def test_part1_off_the_procedural_group_is_not_built(monkeypatch):
    state = _proc_state()
    out = FF.writer_material(state, {"lines": ["9001 c.c."], "grade3": ["700 c.p.c."], "grade2": [],
                                     "general_part": []})
    assert "procedural" not in out and out["grade3"] == ["700 c.p.c."]


def test_part1_the_writer_is_given_the_procedural_article_s_text(monkeypatch):
    monkeypatch.setenv("WRITER_APPROVED", "true")
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1062 c.c."], "general_part": [], "grade3": ["1051 c.c."],
                                                      "grade2": [], "grade2_why": {}, "grade2_withheld": []})
    state = {**R33._state(), "procedural_search": {"places": {"placed": [{"article": "1051 c.c.", "why": "cap"}],
                                                              "in_cap": [], "over_limit": []}}}
    seen = {}

    def call(messages, max_tokens):
        seen.update(human=messages[-1].content)
        return "La servitù (art. 1062 c.c.) e il passaggio (art. 1051 c.c.)."
    out = O.write(state, {"analysis": {"linea_principale": {"articolo": "1062 c.c.", "stato": "verificata"}}},
                  R33.ROWS, "Il caso di Carlo Mori.", "", call=call)
    assert "1051 c.c." in out["articles"] and "Passaggio coattivo" in seen["human"]


# --- Part 2: the client's role ---------------------------------------------------------------------------------------------

def _state(client, text, family="civile", role="attore", **extra):
    return {"intake": {"blueprint": {"client": client}}, "posture": {"family": family, "role": role, **extra},
            "text": text}


def test_part2_a_conviction_and_an_appeal_request_fix_the_accused_over_the_intake(on, logged):
    text = ("Il Tribunale di Alfa con sentenza del 3 marzo 2031 ha condannato Caio per lesioni. Si rediga l'atto di "
            "appello.")
    state = _state("Caio", text, "penale", "persona_offesa", prior_decisions=[{"outcome": "condanna"}])
    got = RB.settle_role(state, text)
    assert got["role"] == "imputato" and got["side"] == "difesa" and got["by"] == RB.BY_CONVICTION
    log = _events(logged, RB.ROLE_EVENT)[-1]
    assert log["intake"] == "persona_offesa" and log["won"] == "lettura" and log["overrode"] == "persona_offesa"


def test_part2_a_conviction_alone_in_the_narrative_with_no_appeal_asked_is_not_the_rule(on):
    text = "La Corte d'appello ha confermato la condanna di Beta. Alfa chiede come ottenere il risarcimento."
    state = _state("Alfa", text, "penale", "persona_offesa")
    assert RB.settle_role(state, text)["by"] != RB.BY_CONVICTION


def test_part2_a_claim_for_damages_against_the_client_is_the_defence(on):
    text = "Beta chiede a Delta il risarcimento dei danni causati dall'infiltrazione."
    state = _state("Delta", text, "civile", "attore")
    got = RB.settle_role(state, text)
    assert got["role"] == "convenuto" and got["by"] == RB.BY_TEXT and got["overrode"] == "attore"


def test_part2_a_client_reported_for_its_own_conduct_is_in_a_penal_matter(on, logged):
    text = "Caio è stato denunciato da Beta per la propria condotta alla guida."
    state = _state("Caio", text, "civile", "convenuto")
    got = RB.settle_role(state, text)
    assert (got["role"], got["family"], got["family_was"]) == ("imputato", "penale", "civile")
    assert state["posture"]["family"] == "penale"


def test_part2_the_words_for_the_client_are_read_with_no_name(on):
    text = "Il mio assistito è stato rinviato a giudizio per truffa."
    state = _state(RB.UNKNOWN, text, "penale", "")
    got = RB.settle_role(state, text)
    assert got["role"] == "imputato" and got["client"] == ""


def test_part2_a_second_call_never_reads_the_first_call_s_role_as_the_intake_s(on, logged):
    text = "Alfa e Beta hanno firmato un contratto."
    state = _state("Alfa", text, "civile", "")
    first = RB.settle_role(state, text)
    second = RB.settle_role(state, text)
    assert first["by"] == second["by"] == RB.BY_READING and second["was"] == ""


@pytest.mark.parametrize("message,client", [
    ("Assunte le vesti del legale di Mevio, si rediga l'atto. Mevio e Beta litigano per il confine.", "Mevio"),
    ("Quale difensore di Caio, il candidato rediga il ricorso. Caio fu sanzionato.", "Caio"),
    ("Difensore di Tizio. Tizio, Beta e Gamma sono soci; Beta e Gamma escludono Tizio.", "Tizio"),
    ("In qualità di avvocato di Delta, indichi la strategia. Delta ha ricevuto una diffida.", "Delta"),
])
def test_part2_the_party_the_reader_assists_is_the_client(message, client):
    got = RB.client_named(message)
    assert got["name"] == client and got.get("lawyer")
    assert RB.client_of(message, {"client": {"name": "Beta e Gamma"}}) == client


def test_part2_another_party_s_lawyer_in_the_story_is_not_the_reader():
    message = "Alfa riceve una lettera. Il legale di Beta ha inviato una diffida ad Alfa. Si rediga la risposta."
    assert RB.client_named(message)["name"] == ""


def test_part2_the_assisted_party_question_never_inside_the_opinion():
    state = {"questions": [{"id": "parte_assistita", "family": "parte_assistita", "text": "Chi assisti in questo "
                            "caso: Alfa o Beta?"}, {"id": "q2", "text": "Quando è stato firmato il contratto?"}]}
    assert O.engine_questions(state) == ["Quando è stato firmato il contratto?"]
    text = ("## Punti da chiarire\n\n- Chi assisti in questo caso: Alfa o Beta?\n- Quando è stato firmato il "
            "contratto?\n\n## Conclusioni\n\nSi conclude.")
    out, gone = O.assisted_question_out(text)
    assert "Chi assisti" not in out and "Quando è stato firmato" in out and gone


# --- Part 3: the scanned quote ---------------------------------------------------------------------------------------------

QUOTE = "il sig. Alfa veniva tratto a giudizio per rispondere del reato di truffa aggravata ai danni della società Beta"


@pytest.mark.parametrize("fault,scanned", [
    ("a word split in two", QUOTE.replace("rispondere", "rispon dere")),
    ("a split word with a look-alike in a piece", QUOTE.replace("rispondere", "rispon dcre")),
    ("two words joined", QUOTE.replace("tratto a", "trattoa")),
    ("three words joined", QUOTE.replace("ai danni della", "aidannidella")),
    ("a line-break hyphen", QUOTE.replace("aggravata", "aggra-\nvata")),
    ("a hyphen and a space", QUOTE.replace("aggravata", "aggra- vata")),
    ("a look-alike in a short word", QUOTE.replace("del reato", "dcl reato")),
    ("u for n in a short word", QUOTE.replace("giudizio per", "giudizio pcr")),
    ("two look-alikes in a long word", QUOTE.replace("aggravata", "aggrauala")),
    ("a dropped space", QUOTE.replace("di truffa", "ditruffa")),
    ("a doubled space", QUOTE.replace("di truffa", "di  truffa")),
    ("a doubled punctuation mark", QUOTE.replace("sig.", "sig..")),
    ("a punctuation mark and no space", QUOTE.replace("giudizio per", "giudizio,per")),
])
def test_part3_each_scan_fault_passes(fault, scanned, logged):
    text = f"Premesso che {scanned} come risulta dagli atti."
    assert CF.scan_found(text, QUOTE), fault
    assert _events(logged, "frame_quote_match")[-1]["aligned"]


@pytest.mark.parametrize("change,quote", [
    ("a conjunction changed", QUOTE.replace("del reato di truffa", "del reato o di truffa")),
    ("a word changed", QUOTE.replace("per rispondere", "per non rispondere")),
    ("a short word changed", QUOTE.replace("della società", "dalla società")),
])
def test_part3_a_changed_word_still_fails(change, quote):
    assert not CF.scan_found(f"Premesso che {QUOTE} come risulta dagli atti.", quote), change


def test_part3_the_protections_stay():
    text = "Il contratto non prevedeva il pagamento di una penale per il ritardo nella consegna dei beni."
    assert not CF.scan_found(text, "prevedeva il pagamento di una penale per il ritardo nella consegna dei beni")
    assert not CF.scan_found(text, "prevedeva il pagamento o la penale per il ritardo nella consegna dei beni")
    text = "Il termine di 30 giorni decorre dalla notifica dell'atto di citazione alla parte."
    assert not CF.scan_found(text, "Il termine di 60 giorni decorre dalla notifica dell'atto di citazione alla parte")


def test_part3_where_the_alignment_stopped_is_logged(logged):
    text = "Premesso che il sig. Alfa veniva tratto a giudizio per rispondere del reato di furto come risulta."
    assert not CF.scan_found(text, "il sig. Alfa veniva tratto a giudizio per rispondere del reato di frode")
    log = _events(logged, "frame_quote_match")[-1]
    if log["score"] >= log["min"]:
        assert log["stopped"]["quote_word"] == "frode"


TEXT_3 = "Alfa e Beta stipulano un contratto di appalto. Beta non paga il corrispettivo."


def test_part3_a_description_is_asked_again_by_sentence_id(logged):
    frame = {"istituto": {"testo": "contratto di appalto", "frase": "Il documento fa riferimento a un accordo"}}
    calls = []

    def call(messages, kwargs):
        calls.append(messages[0].content)
        if messages[0].content == CF.QUOTE_REASK_SYSTEM:
            assert "S1 Alfa e Beta stipulano" in messages[-1].content
            return '{"1": "S1"}'
        return json.dumps(frame, ensure_ascii=False)
    result = CF.read(TEXT_3, call=call)
    assert calls.count(CF.QUOTE_REASK_SYSTEM) == 1
    assert "istituto" in result["verified"]
    assert result["frame"]["istituto"]["frase"] == "Alfa e Beta stipulano un contratto di appalto."
    log = _events(logged, CF.QUOTE_REASK_EVENT)[-1]
    assert log["fields"] == ["istituto"] and log["placed"] == ["istituto"] and log["ids"] == {"1": "S1"}


def test_part3_a_quote_of_the_text_is_never_asked_again():
    frame = {"istituto": {"testo": "contratto di appalto", "frase": "«stipulano un contratto di appalto»"}}
    assert CF.described_quotes(frame, TEXT_3) == []
    frame = {"istituto": {"testo": "contratto di appalto", "frase": "Il documento fa riferimento a un accordo"}}
    assert [d["field"] for d in CF.described_quotes(frame, TEXT_3)] == ["istituto"]


# --- Part 4: acts ----------------------------------------------------------------------------------------------------------

def test_part4a_the_brief_carries_every_delivered_article_and_the_removal_never_renumbers():
    state = {"posture": {}, "sentences": [], "applicability": {"verdicts": {"52 c.p.": _verdict("si"),
                                                                            "62 c.p.": _verdict("dipende"),
                                                                            "61 c.p.": _verdict("no")}},
             "writer_approved": {"si": ["52 c.p."], "dipende": ["62 c.p."], "procedural": ["405 c.p.p."]}}
    b = AD.brief(state, {})
    assert b["approvati"] == ["52 c.p.", "62 c.p.", "405 c.p.p."]
    allowed = AD._given_norms(b)
    text = ("La difesa invoca la legittima difesa ai sensi dell'art. 52 c.p. Ricorre l'attenuante dell'art. 62 c.p. "
            "Si richiama l'art. 99 c.p. sulla recidiva.")
    out, removed = AD.articles_only(text, allowed)
    assert "art. 52 c.p." in out and "art. 62 c.p." in out
    assert "99" not in out and "recidiva" not in out and removed[0]["articles"] == ["99 c.p."]


def test_part4b_no_placeholder_no_empty_heading_and_the_alternatives_renumbered():
    text = ("## Motivi in diritto\n\n### Primo motivo\n\nLa condotta è scriminata (art. 52 c.p.).\n*Fatti:* [NESSUNO]\n"
            "**Pronunce:** nessuna\n\n### Secondo motivo\n\n## Conclusioni\n\nSi chiede:\n2. di assolvere l'imputato;\n"
            "3. in subordine, di riconoscere le attenuanti.\n\n## Richieste istruttorie\n\nOvvero, si chiede l'esame "
            "del teste Mevio; pronunce: nessuna.")
    log = {}
    out = AD.act_tidy(text, log)
    assert "[NESSUNO]" not in out and "Pronunce" not in out and "nessuna" not in out
    assert "### Secondo motivo" not in out and "### Primo motivo" in out
    assert "1. di assolvere" in out and "2. in subordine" in out
    assert "Si chiede l'esame del teste Mevio" in out
    assert log["placeholders_removed"] and log["empty_headings_removed"] == ["### Secondo motivo"]


def test_part4b_the_brief_prints_no_empty_field():
    b = {"motivi": [{"via": "principale", "norma": "52 c.p.", "tesi": "", "fatti": [], "pronunce": []}]}
    text = AD.brief_text(b)
    assert "norma: 52 c.p." in text and "pronunce" not in text and "fatti" not in text and "tesi" not in text


VERIFIED_ACCUSED = {"analysis": {"linea_principale": {"articolo": "640 c.p.", "stato": "verificata",
                                                      "tesi": "truffa"},
                                 "linea_difensiva": {"articolo": "52 c.p.", "stato": "verificata",
                                                     "tesi": "legittima difesa"}},
                    "relabel": {"applied": True, "accusa": {"articolo": "640 c.p."},
                                "difesa": {"articolo": "52 c.p."}, "accuse": []}}


def _accused_state():
    return {"posture": {"family": "penale", "role": "imputato"}, "sentences": [],
            "intake": {"blueprint": {"client": "Caio"}}}


def test_part4c_the_brief_and_the_premise_follow_the_defence(on):
    state = _accused_state()
    RB.settle_role(state, "Caio è stato rinviato a giudizio per truffa.")
    b = AD.brief(state, {"verified": VERIFIED_ACCUSED})
    assert b["linea"]["norma"] == "52 c.p." and b["addebito"] == ["640 c.p."] and b["lato"] == "difesa"
    assert all(g["norma"] != "640 c.p." for g in b["motivi"])
    premise = AD.premise(b)
    # 79.19.40.40 (part 3d): the premise prints the charge to contest, then the defence's ground -- never a «Linea scelta»
    assert "52 c.p." in premise and "Addebito da contrastare: 640 c.p." in premise and "Linea scelta" not in premise
    assert "Addebito da contrastare: 640 c.p." in AD.brief_text(b)


def test_part4c_the_side_check_reads_the_prosecution_s_line_as_a_defect():
    b = {"lato": "difesa", "addebito": ["640 c.p."]}
    assert AD.side_defects(b, "", "Linea scelta: truffa (art. 640 c.p.).")
    assert AD.side_defects(b, "Il reato di cui all'art. 640 c.p. è integrato in ogni suo elemento.")
    assert not AD.side_defects(b, "Il fatto non integra il reato di cui all'art. 640 c.p.")
    assert not AD.side_defects({"addebito": ["640 c.p."]}, "Il reato di cui all'art. 640 c.p. è integrato.")


def test_part4c_a_draft_on_the_prosecution_s_line_is_asked_again_once(logged):
    b = {"atto": "Atto di appello", "lato": "difesa", "addebito": ["640 c.p."],
         "motivi": [{"via": "principale", "norma": "52 c.p.", "tesi": "", "fatti": [], "pronunce": []}]}
    seen = []

    def call(messages, max_tokens):
        seen.append(messages[0].content)
        if len(seen) == 1:
            return "## In diritto\n\nIl reato di cui all'art. 640 c.p. è integrato."
        return "## In diritto\n\nLa condotta è scriminata dall'art. 52 c.p."
    out = AD.write_act(b, "Atto di appello", call, only=["diritto"])
    assert len(seen) == 2 and "Attenzione: l'atto è scritto per la difesa" in seen[1]
    assert "52 c.p." in out["text"] and "640" not in out["text"]
    log = _events(logged, AD.SIDE_CHECK_EVENT)[-1]
    assert log["reasked"] and log["failed"] and log["still"] == []


def _ruling(i, article, sentence):
    return {"id": f"f{i}", "article": article, "estremi": f"Cass. pen., Sez. V, n. {8100 + i}/2031", "su": False,
            "date": "2031-01-01", "number": 8100 + i, "sentence": sentence, "passage": sentence}


def test_part4d_the_rulings_of_a_line_counted_by_source(monkeypatch, logged):
    """The synthetic count the report gives: two rulings on the line, one kept on the case, one only on the rule."""
    monkeypatch.setenv("RULINGS_LINE_FIXED", "true")
    monkeypatch.setenv("RULINGS_ON_LINES", "true")
    monkeypatch.setattr(AD, "_lines", lambda verified, defence=False: [
        ("principale", {"articolo": "52 c.p.", "tesi": "legittima difesa", "cita_fatti": []})])
    state = {"posture": {}, "sentences": [], "rulings_check": {},
             "rulings_record": {"kept": [{"id": "f1", "article": "52 c.p.", "estremi": "Cass. pen., Sez. V, n. "
                                          "8101/2031", "frase": "S1"}],
                                "line_pool": {"52 c.p.": [_ruling(1, "52 c.p.", "La difesa deve essere proporzionata."),
                                                          _ruling(2, "52 c.p.", "Il pericolo deve essere attuale.")]},
                                "on_rule_pool": {"52 c.p.": [_ruling(3, "52 c.p.", "L'offesa deve essere ingiusta.")]}}}
    b = AD.brief(state, {})
    got = _events(logged, "act_brief")[-1]
    assert got["rulings_from"] == {"kept": 1, "line": 1, "on_rule": 1} and got["rulings"] == 3
    assert len(b["motivi"][0]["pronunce"]) == 3


# --- Part 5 ------------------------------------------------------------------------------------------------------------------

def test_part5a_the_duty_runs_in_the_institutes_form(monkeypatch, on, logged):
    monkeypatch.setenv("WRITER_APPROVED", "true")
    monkeypatch.setenv("WRITER_MUST_ADDRESS_FORM", "8")     # 79.19.40.40 (part 3c): the form's own number (default 0)
    monkeypatch.setattr(O, "material", lambda st, v: {"lines": ["1062 c.c."], "general_part": [], "grade3": [],
                                                      "grade2": [], "grade2_why": {}, "grade2_withheld": []})
    state = {**R33._state(), "request_form": "istituti", "intake": {"form": "istituti", "blueprint": {"also": []}},
             "applicability": {"verdicts": {"1062 c.c.": _verdict("si")}}}
    seen = {}

    def call(messages, max_tokens):
        seen.update(system=messages[0].content)
        return "## Istituti di diritto sostanziale\n\n**Servitù** La servitù per destinazione (art. 1062 c.c.)."
    O.write(state, {"analysis": {"linea_principale": {"articolo": "1062 c.c.", "stato": "verificata"}}},
            R33.ROWS, "Il caso di Carlo Mori.", "", call=call)
    assert seen["system"].endswith(FF.MUST_ADDRESS_RULE_FORM)
    cover = _events(logged, "writer_coverage")[-1]
    assert cover["must_address"] == ["1062 c.c."] and cover["argued"] == ["1062 c.c."] and cover["form"] == "istituti"


def test_part5b_the_repair_lists_each_text_once_and_never_the_line():
    assert FF.repair_list(["52 c.p.", "52 Codice penale", "640 c.p.", "62 c.p."], ["640 c.p."]) == ["52 c.p.", "62 c.p."]
    added = ("L'art. 52 c.p. non rileva perché manca l'aggressione.\nL'art. 52 Codice penale non rileva.\n"
             "L'art. 640 c.p. resta l'addebito.\nL'art. 62 c.p. non si applica perché il danno non è lieve.")
    kept, dropped = FF.repair_lines(added, ["52 c.p.", "62 c.p."], ["640 c.p."])
    assert kept.split("\n") == ["L'art. 52 c.p. non rileva perché manca l'aggressione.",
                                "L'art. 62 c.p. non si applica perché il danno non è lieve."]
    assert len(dropped) == 2


def test_part5b_the_duty_reads_an_article_by_its_text_whatever_its_law_s_name():
    got = FF.duty("La legittima difesa (art. 52 Codice penale) ricorre.", ["52 c.p."])
    assert got["argued"] == ["52 c.p."] and got["ignored"] == []


def test_part5c_procedural_and_ungraded_articles_have_a_fate():
    state = {"retrieved": ["700 c.p.c.", "701 c.p.c.", "130 c.c.", "131 c.c.", "132 c.c."],
             "records": {"130 c.c.": {"grade": 3}}, "round1_graded": {"130 c.c.": 3, "131 c.c.": 2},
             "procedural_search": {"places": {"placed": [], "in_cap": [], "over_limit": ["132 c.c."]}},
             "applicability": {"verdicts": {}}}
    got = FF.log_fates(state)
    assert got["700 c.p.c."] == {"step": "fit", "why": "procedura: non giudicato"}
    assert got["701 c.p.c."]["why"] == "procedura: non giudicato"
    assert got["131 c.c."] == {"step": "records", "why": "voto 2, nessuna scheda"}
    assert got["132 c.c."]["step"] == "procedural_places"
    assert state["block_counters"]["pool_fates_unrecorded"] == 0


def test_part5d_the_seconds_by_phase_and_the_calls_logged(monkeypatch, logged):
    monkeypatch.setenv("FIT_GRADE2", "true")
    state = {"records": {"9101 c.c.": {"grade": 2}}, "applicability": {"verdicts": {}}}
    rows = [{"_article": ("9101", "c.c."), "s": {"name": "9101", "plain_text": "Testo sintetico."},
             "d": {"name": "Codice civile", "id": "doc-cc"}}]

    def judge(st, posture, labels, have):
        st["fit_calls_last"] = [{"batch": 0, "norms": 1, "seconds": 20.0, "status": "timeout", "retried": True,
                                 "deadline_s": 20}, {"batch": 0, "retry": True, "norms": 1, "seconds": 3.1,
                                                     "status": "ok", "deadline_s": 20}]
        return {x: _verdict("si") for x in labels}
    FF.after_line(state, None, {}, rows, set(), judge=judge)
    feed = _events(logged, "fit_feed")[-1]
    assert "judge" in feed["phases"] and [c["status"] for c in feed["calls"]] == ["timeout", "ok"]
    assert feed["calls"][0]["retried"] and feed["calls"][0]["deadline_s"] == 20


# --- for the whole build --------------------------------------------------------------------------------------------------

def test_docs_and_copy_rows():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "79.19.40.39.1" in flags
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for text in (FF.MUST_ADDRESS_RULE_FORM.strip()[:60], CF.QUOTE_REASK_SYSTEM[:60], AD.CHARGE_LINE[:20],
                 AD.DELIVERED_LINE[:30], AD.DEFENCE_REASK.strip()[:60]):
        assert text in copy, text
