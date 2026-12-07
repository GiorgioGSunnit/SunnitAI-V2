"""79.19.37 (Flav, 3 Dec, after the three-levers analysis) -- on 3d31a3e:

  A  confident errors (lever 2), three code checks:
     1  a d'ufficio condition is «provato» only when a circumstance it names (the article's own list) is stated by a
        certain fact; else «a querela; d'ufficio solo se ricorre …: da verificare» -- the why never in the answer;
     2  the rite table rendered for every accused; a sentence proposing a rito, 131-bis or the patteggiamento the
        table precludes removed («rito_removed»);
     3  the pena and the prescription printed by code (art. 157 c.p.); a figure of the writer's the article does not
        give flagged «[da verificare]» («pena_flagged»);
  B  the count of the articles that limit another (scripts/limiting_articles.py) -- not wired: c.p. and c.p.p. exceed
     5% of their articles;
  C  scripts/writer_replay.py -- the writer on saved material, lines and fit-confirmed «Confermati» only, two drafts
     for a blind round;
  D  scripts/step_replay.py --repeat -- one saved prompt N times idle, then N times under load.

Synthetic fixtures only (invented article texts, parties and facts); no model, no graph.
"""

import json
import os
import sys
import threading
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402

from src.rag import interaction_copy as C  # noqa: E402
from src.rag import issue_records  # noqa: E402
from src.rag import lawyer_method as LM  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import procedural_facts as pf  # noqa: E402
from src.rag import render_computed as RC  # noqa: E402

# an invented offence text: a list of circumstances in its second part, one in brackets (repealed), one excepted
ARTICLE = ("Chiunque altera un recinto altrui è punito con la reclusione da sei mesi a tre anni. La pena è della "
           "reclusione da uno a cinque anni: 1. se il fatto è commesso a danno di un ente pubblico o di una scuola "
           "comunale (3); 2. se il fatto è commesso con un mezzo meccanico pesante; [2-bis. se il fatto è commesso di "
           "notte;] 2-ter. se il fatto è commesso con strumenti informatici. Il delitto è punibile a querela della "
           "persona offesa, salvo che ricorra taluna delle circostanze previste dal secondo comma, a eccezione di "
           "quella di cui al numero 2-ter).")
COND = ("ricorra taluna delle circostanze previste dal secondo comma, a eccezione di quella di cui al numero "
        "2-ter)")
MONEY = {"id": "S2", "certainty": "accertato", "source": "caso",
         "text": "Rino ha versato a Dario quattromila euro per un recinto mai costruito."}
SCHOOL = {"id": "S4", "certainty": "accertato", "source": "caso",
          "text": "Il recinto danneggiato apparteneva alla scuola comunale, un ente pubblico del paese."}


# --- A1: «provato» only on a named circumstance ------------------------------------------------------------------------------

def test_a_condition_names_the_circumstances_of_the_list_it_refers_to():
    got = pf.named_circumstances(COND, [(None, ARTICLE)])
    assert [c["label"] for c in got] == ["n. 1", "n. 2"]            # 2-bis in brackets, 2-ter excepted
    assert got[0]["text"].startswith("se il fatto è commesso a danno di un ente pubblico") and "(3)" not in got[0]["text"]
    split = pf.named_circumstances(COND, [(1, "Chiunque altera un recinto altrui è punito con la reclusione fino a un "
                                              "anno."),
                                          (2, "La pena è della reclusione da uno a cinque anni: 1) se il fatto è "
                                              "commesso a danno di un ente pubblico; 2) se il fatto è commesso con "
                                              "un mezzo meccanico pesante."),
                                          (3, "Il delitto è punibile a querela della persona offesa, salvo che "
                                              "ricorra taluna delle circostanze previste dal secondo comma.")])
    assert [c["label"] for c in split] == ["co. 2, n. 1", "co. 2, n. 2"]
    # a condition naming no comma names itself; one naming another article's circumstances resolves to none here
    assert pf.named_circumstances("se il fatto è commesso con violenza alla persona", [(None, ARTICLE)]) == [
        {"label": "", "text": "se il fatto è commesso con violenza alla persona"}]
    # one comma in the text: the article's numbered list, whatever comma the condition names
    assert [c["label"] for c in pf.named_circumstances("ricorre taluna delle circostanze del terzo comma",
                                                       [(None, ARTICLE)])] == ["n. 1", "n. 2", "n. 2-ter"]
    assert pf.named_circumstances("ricorre taluna delle circostanze del quarto comma", [(1, "a"), (2, "b")]) == []


def test_a_circumstance_is_matched_by_a_fact_naming_it():
    named = pf.named_circumstances(COND, [(None, ARTICLE)])
    assert pf.circumstance_match(named, [MONEY]) is None              # a fact about the money names none
    hit = pf.circumstance_match(named, [MONEY, SCHOOL])
    assert hit["label"] == "n. 1" and hit["fatto"] == "S4"
    # a listed circumstance needs one sentence; the condition itself may sit in two facts
    split = [{"id": "S5", "text": "Il proprietario del recinto è un ente."}, {"id": "S6", "text": "Lì c'era la scuola."}]
    assert pf.circumstance_match(named, split) is None
    assert pf.circumstance_match(named, [{"id": "S7", "text": "Il recinto è di un ente pubblico."}])["label"] == "n. 1"
    own = [{"label": "", "text": "il fatto è commesso con armi quando la vittima è invalida"}]
    two = [{"id": "S1", "text": "Tizio ha colpito Caio con armi in strada."},
           {"id": "S2", "text": "Caio ha settantotto anni ed è invalido."}]
    assert pf.circumstance_match(own, two)["fatto"] == "S1, S2"


def _condition(supporting):
    return {"kind": "procedibilita", "text": COND, "facts_status": "da provare",
            "circostanze": pf.named_circumstances(COND, [(None, ARTICLE)]),
            "link": {"supporting": supporting, "contradicting": []}}


def test_settle_keeps_provato_only_on_a_named_circumstance():
    by_id = {"S2": dict(MONEY), "S4": dict(SCHOOL)}
    money = _condition(["S2"])
    issue_records.settle(money, by_id)
    assert money["status"] == "da provare" and money["why"] == issue_records.NO_CIRCUMSTANCE_WHY
    assert "circostanza" not in money
    school = _condition(["S2", "S4"])
    issue_records.settle(school, by_id)
    assert school["status"] == "provato" and school["circostanza"]["label"] == "n. 1"
    assert school["circostanza"]["fatto"] == "S4"


def test_the_record_s_conditions_carry_the_circumstances_they_name():
    row = {"_article": ("635", "c.p."), "s": {"plain_text": ARTICLE}}
    conds = issue_records._conditions(row)
    assert conds and conds[0]["kind"] == "procedibilita"
    assert [c["label"] for c in conds[0]["circostanze"]] == ["n. 1", "n. 2"]


def _facts(status, circ=None, why="lo dice il caso (S2, accertato)"):
    cond = {"comma": "testo", "opener": "se", "text": COND}
    facts = {"querela": True, "querela_comma": "testo", "procedibilita": "a querela della persona offesa (testo)",
             "ufficio_condizioni": [cond], "pena": "reclusione da sei mesi a tre anni (testo)"}
    rec = {"text": COND, "status": status, "why": why, **({"circostanza": circ} if circ else {})}
    return pf.with_statuses(facts, [rec])


def test_the_block_says_da_verificare_unless_a_circumstance_is_proved():
    # 79.19.39 (row 195, addendum): a «da provare» no case sentence bears on is not shown -- a querela save that case;
    # one a sentence bears on is open, the sentence quoted; never «d'ufficio solo se …: da verificare»
    none = pf.procedibilita_text(_facts("da provare"))
    assert none == ("procedibile a querela della persona offesa (testo); salvo i casi di procedibilità d'ufficio "
                    "(testo: ricorre taluna delle circostanze previste dal secondo comma, a eccezione di quella di cui "
                    "al numero 2-ter)), che i fatti esposti non evidenziano")
    assert pf.procedibilita_text(_facts("non risulta")) == ("procedibile a querela della persona offesa (testo; nessuno "
                                                            "dei casi di procedibilità d'ufficio ricorre nei fatti)")
    facts = {"querela": True, "querela_comma": "testo", "ufficio_condizioni": [{"comma": "testo", "opener": "se",
                                                                              "text": COND}]}
    open_ = pf.procedibilita_text(pf.with_statuses(facts, [{"text": COND, "status": "da provare", "supporting": ["S2"]}],
                                                   {"S2": "Il cancello era dell'ente."}))
    assert open_ == ("procedibilità: d'ufficio se ricorra taluna delle circostanze previste dal secondo comma, a "
                     "eccezione di quella di cui al numero 2-ter) (testo) — da verificare sul fatto «Il cancello era "
                     "dell'ente»; altrimenti a querela della persona offesa (testo)")
    assert not hasattr(C, "PROCEDURE_TO_VERIFY") and "solo se" not in none + open_
    proved = pf.procedibilita_text(_facts("provato", {"label": "n. 1", "text": "se il fatto è commesso a danno di un "
                                                                               "ente pubblico", "fatto": "S4"}))
    assert proved == ("procedibile d'ufficio (testo: ricorre taluna delle circostanze previste dal secondo comma, a "
                      "eccezione di quella di cui al numero 2-ter), per la circostanza del n. 1 («se il fatto è commesso "
                      "a danno di un ente pubblico»))")
    assert "lo dice il caso" not in proved


def test_the_why_never_reaches_the_answer():
    offences = {"635": {"rubrica": "Alterazione di recinto",
                        "facts": _facts("provato", {"label": "n. 1", "text": "se il fatto è commesso a danno di un ente "
                                                                             "pubblico", "fatto": "S4"})}}
    log = []
    text = pf.reconcile_prose("L'alterazione di recinto (art. 635 c.p.) è procedibile a querela della persona offesa.",
                              offences, log)
    assert "procedibile d'ufficio" in text and "per la circostanza del n. 1" in text
    assert "lo dice il caso" not in text and "S4" not in text and log
    framed = pf.settled_by_frame({"querela": True, "ufficio_condizioni": [
        {"comma": "co. 2", "text": "ricorre la circostanza di cui al numero 11 dell'articolo 61", "status": "da provare"}]},
        {"ruolo": {"valore": "persona_offesa"}, "parti": [{"nome": "Ugo", "lato": "controparte",
                                                            "ruolo_nel_fatto": "dipendente del negozio"}]})
    assert framed["ufficio_condizioni"][0]["circostanza"]["label"] == "art. 61, n. 11 c.p."
    assert pf.circumstance_words(framed["ufficio_condizioni"][0]["circostanza"]) == "la circostanza dell'art. 61, n. 11 c.p."


# --- A3: the pena and the prescription by code -------------------------------------------------------------------------------

def test_the_prescription_is_art_157_s_and_printed_in_the_line():
    assert pf.prescription("635", "reclusione da sei mesi a tre anni (co. 1)") == (
        "6 anni dal fatto (art. 157 c.p.); con l'interruzione non oltre 7 anni e 6 mesi (art. 161, co. 2, c.p., salvo "
        "recidiva)")
    assert pf.prescription_years("572", "reclusione da tre a sette anni (co. 1)") == 14.0      # co. 6: doubled
    assert "art. 157, co. 6, c.p.: termini raddoppiati" in pf.prescription("572", "reclusione da tre a sette anni")
    assert pf.prescription_years("635", "reclusione da due a otto anni") == 8.0
    assert pf.prescription_years("700", "arresto fino a un anno") == 4.0                        # a contravvenzione
    assert pf.prescription("575", "ergastolo") == "il reato non si prescrive (art. 157, co. 8, c.p.)"
    assert pf.prescription("635", "") == "" and pf.prescription_doubled("452-quater")
    assert not pf.prescription_doubled("582") and pf.prescription_doubled("600-bis")
    line = pf.line("635", "Alterazione di recinto", _facts("da provare"))
    assert "; prescrizione: 6 anni dal fatto (art. 157 c.p.)" in line


def test_by_number_reads_every_pena_of_the_text():
    rows = [{"_article": ("635", "c.p."), "s": {"plain_text": ARTICLE}}]
    facts = pf.by_number(rows)["635"]
    assert facts["pene"] == [[0.5, 3.0], [1.0, 5.0]]


OFFENCES = {"635": {"rubrica": "Alterazione di recinto", "facts": {"pena": "reclusione da sei mesi a tre anni (co. 1)",
                                                                   "pene": [[0.5, 3.0], [1.0, 5.0]]}},
            "572": {"rubrica": "Maltrattamenti contro familiari", "facts": {"pena": "reclusione da tre a sette anni"}}}


def test_a_figure_the_article_does_not_give_is_flagged():
    text, log = O.checks("L'alterazione di recinto (art. 635 c.p.) è punita con la reclusione da quattro a nove anni.\n"
                         "Con l'aggravante del secondo comma la pena è della reclusione da uno a cinque anni (art. 635 "
                         "c.p.).\nPer i reati puniti con la reclusione fino a cinque anni si procede con citazione "
                         "diretta.\nLa prescrizione dei maltrattamenti è di dieci anni.\nLa prescrizione dei "
                         "maltrattamenti è di quattordici anni.", ["635 c.p.", "572 c.p."], "", None, offences=OFFENCES)
    lines = text.split("\n")
    assert lines[0].endswith(O.VERIFY_MARK) and lines[3].endswith(O.VERIFY_MARK)
    # the aggravated comma's range, a class rule, the doubled term (572: art. 157, co. 6) -- none flagged for the pena
    assert [x["sentence"][:40] for x in log["pena_flagged"]] == ["L'alterazione di recinto (art. 635 c.p.)",
                                                                  "La prescrizione dei maltrattamenti è di "]
    assert "dieci anni" in log["pena_flagged"][1]["sentence"]
    kinds = [i["kind"] for x in log["pena_flagged"] for i in x["issues"]]
    assert kinds == ["pena", "prescrizione"]
    assert log["pena_flagged"][0]["issues"][0]["said"] == [4.0, 9.0]
    # a bare «pena da … a …» is read as a detention; a sentence naming no offence is left alone
    assert O.figure_issues("(alterazione di recinto), con pena da quattro a nove anni.", OFFENCES)
    assert O.figure_issues("La pena è della reclusione da quattro a nove anni.", OFFENCES) == []


# --- A2: the rite table for every accused, and the rito it precludes --------------------------------------------------------

def test_131_bis_is_in_the_table_on_the_minimum_and_co_3_s_list():
    by = lambda pena, n: {x["id"]: x for x in LM.rite_statuses(pena, n)}     # noqa: E731
    heavy = by("reclusione da tre a sette anni (co. 1)", "635")["particolare_tenuita"]
    assert heavy["status"] == LM.PRECLUDED and heavy["why"] == "min_edittale"
    assert heavy["line"] == ("Particolare tenuità del fatto (art. 131-bis c.p.): esclusa, il minimo edittale del reato "
                             "contestato supera 2 anni.")
    light = by("reclusione da sei mesi a tre anni (co. 1)", "635")["particolare_tenuita"]
    assert light["status"] == LM.POSSIBLE and light["line"].startswith("Particolare tenuità del fatto (art. 131-bis c.p.):"
                                                                       " possibile")
    listed = by("reclusione da un anno a sei anni e sei mesi", "612-bis")["particolare_tenuita"]
    assert listed["status"] == LM.PRECLUDED and listed["why"] == "excluded_listed"
    assert "art. 131-bis, co. 3, c.p." in listed["line"]
    assert by("", "635")["particolare_tenuita"]["status"] == LM.TO_VERIFY_RITE
    assert LM.rite_of("chiedere la non punibilità ex art. 131-bis c.p.") == "particolare_tenuita"


def test_every_accused_gets_the_rite_table():
    rites = LM.rite_statuses("reclusione da tre a sette anni (co. 1)", "572")
    accused = {"role": "indagato", "stage": "indagini", "rito": "penale"}
    title, body = RC.accused_rites(accused, rites)
    assert title == "Riti alternativi" and "messa alla prova (art. 168-bis c.p.): preclusa" in body
    assert "Particolare tenuità del fatto (art. 131-bis c.p.): esclusa" in body
    assert RC.accused_rites({**accused, "role": "persona_offesa"}, rites) is None
    assert RC.accused_rites({**accused, "stage": "impugnazione"}, rites) is None
    assert RC.accused_rites(accused, []) is None
    assert RC.accused_rites(accused, rites, shown=[("Riti alternativi", body)]) is None      # the trial's block


def test_the_procedural_section_holds_the_table_once_for_an_accused():
    rites = LM.rite_statuses("reclusione da tre a sette anni (co. 1)", "572")
    count = lambda posture: RC.render({"posture": posture, "rites": rites}).count("**Riti alternativi**")   # noqa: E731
    assert count({"role": "indagato", "stage": "indagini", "rito": "penale"}) == 1          # before: none
    assert count({"role": "imputato", "stage": "primo_grado", "rito": "penale"}) == 1       # the trial's, not twice
    assert count({"role": "persona_offesa", "stage": "indagini", "rito": "penale"}) == 0


def test_a_sentence_proposing_a_precluded_rito_is_removed():
    rites = LM.rite_statuses("reclusione da tre a sette anni (co. 1)", "572")
    text, log = O.checks("Si potrà chiedere la sospensione del procedimento con messa alla prova. La messa alla prova "
                         "è preclusa dal massimo edittale. Il giudizio abbreviato riduce la pena di un terzo. Si può "
                         "invocare la particolare tenuità del fatto.", [], "", None, rites=rites)
    assert "Si potrà chiedere" not in text and "è preclusa" in text and "abbreviato" in text
    assert "particolare tenuità" not in text
    assert [x["rites"] for x in log["rito_removed"]] == [["messa_alla_prova"], ["particolare_tenuita"]]
    assert O.checks("Si potrà chiedere la messa alla prova.", [], "", None)[1]["rito_removed"] == []   # no table


# --- B: the count, not wired -------------------------------------------------------------------------------------------------

def test_the_limiting_articles_are_counted_per_document():
    import limiting_articles as B
    got = B.count([{"name": "10", "text": "Il possessore di buona fede acquista la cosa.", "levels": ["CAPO"]},
                   {"name": "11.0.0", "text": "Le disposizioni degli articoli precedenti non si applicano ai beni "
                                              "iscritti in pubblici registri.", "levels": ["CAPO"]},
                   {"name": "11.1.0", "text": "", "levels": []},
                   {"name": "12", "text": "Salvo quanto disposto dall'articolo 10, il termine è di un anno.", "levels": []},
                   {"name": "nota", "text": "non si applica", "levels": []}])
    assert got["articles"] == 3 and got["limiting"] == 2 and got["limiting_in_unit"] == 1
    assert got["naming_an_article"] == 2 and got["share"] == round(2 / 3, 4) and B.THRESHOLD == 0.05


# --- C: the writer on saved material -----------------------------------------------------------------------------------------

def _dump(path, system, user, reply, stage="other__default_call", max_tokens=3000):
    path.write_text(f"stage: {stage}\ncall: 30 (thread MainThread)\nmax_tokens: {max_tokens}\ntemperature: 0\n\n"
                    f"===== SYSTEM =====\n{system}\n\n===== USER =====\n{user}\n\n===== REPLY =====\n{reply}\n\n"
                    f"===== RAW REPLY =====\n{reply}\n", encoding="utf-8")


def _block(label, status):
    return f"ARTICOLO: {label} — Rubrica {label}\nSTATO: {status}\nTesto dell'art. {label}."


WRITER_USER = "\n\n".join([
    "CASO:\nRino ha alterato il recinto della scuola comunale.", "TESTI DEGLI ARTICOLI:",
    "LINEE:\n\n" + _block("635 c.p.", "linea verificata (principale)"),
    "CONFERMATI:\n\n" + "\n\n".join([_block("2043 c.c.", "grado 3"), _block("1170 c.c.", "grado 2, confermato dal giudizio"),
                                     _block("1171 c.c.", "grado 2, vicino a una linea")]),
    "POSSIBILI:\n\n" + _block("1172 c.c.", "grado 2"),
    "Profili processuali (calcolati):\n**Termini**\n\n- querela entro tre mesi (art. 124 c.p.)."])


def test_the_writer_replay_keeps_the_lines_and_the_fit_confirmed_and_writes_two_blind_drafts(tmp_path):
    import writer_replay as W
    assert O.system_text(False).startswith(W.WRITER_LEAD)
    cases = tmp_path / "cases"
    (cases / "sint_recinto" / "llm").mkdir(parents=True)
    (cases / "sint_recinto.json").write_text(json.dumps({"applicability": {"judgments": [
        {"article": "2043 c.c.", "fit": "si", "verified": True}, {"article": "1171 c.c.", "fit": "no", "verified": True}]}}),
        encoding="utf-8")
    _dump(cases / "sint_recinto" / "llm" / "01_other_read.txt", "Leggi il caso.", "CASO:\nx", "{}", "other_read")
    _dump(cases / "sint_recinto" / "llm" / "30_other__default_call.txt", O.system_text(False), WRITER_USER,
          "La bozza completa cita l'art. 1172 c.c. e l'art. 635 c.p.")
    seen = []

    def call(messages, max_tokens):
        seen.append((messages, max_tokens))
        return "La bozza ridotta cita l'art. 635 c.p. e l'art. 1172 c.c."
    drafts, key = W.main([str(tmp_path / "out"), str(cases), "--cap", "8"], call=call)
    got = drafts["sint_recinto"]
    assert got["kept"] == ["635 c.p.", "2043 c.c.", "1170 c.c."] and got["dropped"] == ["1171 c.c.", "1172 c.c."]
    sent = seen[0][0][1].content
    assert "ARTICOLO: 1172 c.c." not in sent and "POSSIBILI:" not in sent and "ARTICOLO: 2043 c.c." in sent
    assert sent.index("LINEE:") < sent.index("CONFERMATI:") and "Profili processuali (calcolati):" in sent
    assert seen[0][0][0].content == O.system_text(False) and seen[0][1] == O.MAX_TOKENS
    # each draft checked with its own message's articles: 1172 c.c. was not given to the reduced call
    assert "1172" in got["full"] and "1172" not in got["reduced"].split("**5.")[0]
    assert "querela entro tre mesi" in got["full"] and "querela entro tre mesi" in got["reduced"]
    assert set(key["sint_recinto"].values()) == {"completo", "ridotto"}
    blind = (tmp_path / "out" / "blind" / "sint_recinto.md").read_text(encoding="utf-8")
    assert "## Bozza A" in blind and "## Bozza B" in blind and "ridotto" not in blind and "completo" not in blind
    assert json.loads((tmp_path / "out" / "key.json").read_text())["sint_recinto"] == key["sint_recinto"]
    capped = W.reduced_message(WRITER_USER, {"2043 c.c."}, cap=2)
    assert capped[1] == ["635 c.p.", "2043 c.c."]


# --- D: the server's repeatability -------------------------------------------------------------------------------------------

def test_the_repeat_sends_one_prompt_idle_then_under_load(tmp_path):
    import step_replay as S
    llm = tmp_path / "llm"
    llm.mkdir()
    _dump(llm / "01_other_read.txt", "Leggi il caso.", "CASO:\nRino ha alterato un recinto.", "{}", "other_read", 2200)
    _dump(llm / "08_applicability.txt", "Giudica.", "NORME: 635 c.p.", "[]", "applicability", 1500)
    busy = threading.Event()
    lock = threading.Lock()
    measured = []

    def call(messages, kwargs):
        text = messages[-1].content
        if "Rino" not in text:          # a load call
            busy.set()
            return "[]"
        with lock:
            measured.append(kwargs)
        return "lettura B" if busy.is_set() else "lettura A"
    got = S.main([str(tmp_path / "out.json"), "--repeat", "3", "--dump", str(llm / "01_other_read.txt"), "--load", "2"],
                 call=call)
    s = got["summary"]
    assert s["idle"] == {"calls": 3, "errors": 0, "distinct": 1, "same_as_first_idle": 3}
    assert s["load"]["distinct"] == 1 and s["load"]["same_as_first_idle"] == 0 and not s["idle_vs_load_same"]
    assert s["load_calls_beside"] >= 1 and s["load_threads"] == 2
    assert measured[0]["max_tokens"] == 2200 and measured[0]["temperature"] == 0 and measured[0].get("seed") == 7919
    assert json.loads((tmp_path / "out.json").read_text())["summary"] == s
