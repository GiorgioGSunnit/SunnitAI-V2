"""79.19.40.10 (9-10 Dec brief):

  1  The matters out of the corpus are data (data/out_of_corpus_matters.json, src/rag/out_of_corpus.py), contents
     unchanged (tributario, fallimentare); the process setting OUT_OF_CORPUS_LIFT lifts one matter -- a parere on it
     takes the case-first route, the other matter still gets the copy.
  3  A case on the lifted matter with no map row the case's words name, or no ruling linked to its lines' articles,
     carries one line printed by code under the opinion (data «statutes_only», a draft for the lawyer).

Synthetic messages, invented article numbers (951-953 of the laws named), the graph count stubbed; no model, no graph.
"""
import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from src.rag import intake  # noqa: E402
from src.rag import interaction_copy as C  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import opinion_note as N  # noqa: E402
from src.rag import out_of_corpus as O  # noqa: E402

TAX = ("L'Agenzia delle Entrate ha notificato a Tizio un avviso di accertamento IRPEF per il 2021 basato sulle spese "
       "sostenute. Tizio sostiene di aver usato risparmi degli anni precedenti. Come contestarlo?")
INSOLVENCY = ("La Beta S.r.l. è stata dichiarata fallita e il curatore fallimentare chiede la restituzione dei pagamenti "
              "ricevuti dal fornitore nei sei mesi prima. Sono il legale del fornitore: come difenderlo?")
ACT = ("AGENZIA DELLE ENTRATE. AVVISO DI ACCERTAMENTO ai fini IRPEF anno d'imposta 2021, notificato a Caio Verdi. "
       "L'Ufficio ridetermina il reddito complessivo sulla base delle spese sostenute. Avverso il presente atto è "
       "ammesso ricorso alla Corte di giustizia tributaria di primo grado.")
LAW = "Accertamento delle Imposte sui Redditi 2026"


def rules(message, upload=""):
    return intake.request_intake(message, upload, [], refers_to_upload=bool(upload))


# --- item 1: the list as data, one matter lifted -----------------------------------------------------------------------

def test_the_list_moved_to_data_with_its_contents_unchanged():
    data = json.loads((ROOT / "data" / "out_of_corpus_matters.json").read_text(encoding="utf-8"))
    assert data["matters"] == {"tributario": "tributaria", "fallimentare": "fallimentare (crisi d'impresa e insolvenza)"}
    assert intake.OUT_OF_CORPUS == ("tributario", "fallimentare")
    assert C.OUT_OF_CORPUS_MATTERS == data["matters"] == O.matters()
    assert data["lift_setting"] == O.LIFT_SETTING == "OUT_OF_CORPUS_LIFT"
    assert "OUT_OF_CORPUS_MATTERS = {" not in (ROOT / "src" / "rag" / "interaction_copy.py").read_text(encoding="utf-8")


def test_unset_both_matters_keep_the_out_of_corpus_copy():
    assert O.lifted() == "" and O.excluded() == ("tributario", "fallimentare")
    assert rules(TAX)["route"] == rules(INSOLVENCY)["route"] == intake.OUT_OF_SCOPE


@pytest.mark.parametrize("lift, case, other", [("tributario", TAX, INSOLVENCY), ("fallimentare", INSOLVENCY, TAX)])
def test_the_setting_lifts_one_matter_for_the_process(monkeypatch, lift, case, other):
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", lift)
    assert O.lifted() == lift and lift not in O.excluded()
    got = rules(case)
    assert got["rito"] == lift and got["deliverable"] == "parere" and got["route"] == intake.CASE_FIRST
    assert rules(other)["route"] == intake.OUT_OF_SCOPE         # the other matter: still the copy


def test_a_lifted_tax_parere_on_an_upload_goes_to_the_case_first_branch(monkeypatch):
    on_act = "Il mio cliente ha ricevuto l'atto allegato: come difenderlo?"
    before = rules(on_act, ACT)
    assert before["route"] == intake.OUT_OF_SCOPE and intake.doc_intent(before) == "rag"
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", "tributario")
    after = rules(on_act, ACT)
    assert after["route"] == intake.CASE_FIRST and after["case_in"] == "upload"
    assert intake.doc_intent(after) == "defensive_draft"


def test_an_act_to_draft_on_a_tax_matter_is_routed_the_same_lifted_or_not(monkeypatch):
    ask = "Redigi il ricorso contro l'avviso di accertamento allegato."
    before = rules(ask, ACT)
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", "tributario")
    after = rules(ask, ACT)
    assert before["deliverable"] == after["deliverable"] == "atto"
    assert before["route"] == after["route"] == intake.GENERATION


@pytest.mark.parametrize("value", ["", "  ", "penale", "true", "tributario,fallimentare"])
def test_a_value_the_list_does_not_hold_lifts_nothing(monkeypatch, value):
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", value)
    assert O.lifted() == "" and O.excluded() == ("tributario", "fallimentare")
    assert rules(TAX)["route"] == intake.OUT_OF_SCOPE


def test_the_setting_is_read_case_and_space_insensitive(monkeypatch):
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", " Tributario ")
    assert O.lifted() == "tributario"


def test_the_lift_is_no_flag_the_flag_count_is_unchanged():
    import conftest
    assert "OUT_OF_CORPUS_LIFT" not in conftest.FLAGS


# --- item 3: the statutes-only line --------------------------------------------------------------------------------------

def _state(rito="tributario", lines=("951 " + LAW,)):
    analysis = {"linea_principale": {"articolo": lines[0], "tesi": "L'avviso non è motivato."},
                "linee_subordinate": [{"articolo": x} for x in lines[1:]], "linea_difensiva": None, "elementi": {}}
    rows = [{"_article": flow._parse_label(x), "s": {"name": x.split(" ")[0]}, "d": {"id": f"doc-{i}"}}
            for i, x in enumerate(lines)]
    return {"intake": {"rito": rito}, "frame_matters": [{"matter": rito}],
            "analysis_step": {"status": "ok", "analysis": analysis}, "rows": rows,
            "opinion_writer": {"articles": list(lines)}}


def _count(n):
    seen = []

    def count(units):
        seen.append([dict(u) for u in units])
        return {u["label"]: n for u in units}
    return count, seen


def test_not_lifted_or_another_matter_no_line(monkeypatch):
    count, seen = _count(0)
    assert O.statutes_only(_state(), TAX, count=count) == ""
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", "fallimentare")
    assert O.statutes_only(_state("tributario"), TAX, count=count) == "" and seen == []


def test_a_map_row_and_a_linked_ruling_no_line(monkeypatch):
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", "tributario")
    count, seen = _count(2)
    log = {}
    assert O.statutes_only(_state(), TAX, log, count=count) == ""
    assert seen == [[{"label": "951 " + LAW, "doc": "doc-0", "num": "951"}]]
    assert log["map_rows"] == ["accertamento_tributario"] and log["why"] == "" and log["rulings"] == {"951 " + LAW: 2}


def test_no_ruling_linked_to_the_lines_the_line_says_so(monkeypatch):
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", "tributario")
    count, _ = _count(0)
    log = {}
    line = O.statutes_only(_state(), TAX, log, count=count)
    d = O.data()
    assert line == d["statutes_only"].format(materia="tributaria", why=d["statutes_only_why"]["no_ruling"])
    assert line.startswith("Per la materia tributaria il parere si fonda sul solo testo delle norme")
    assert log["why"] == "no_ruling" and log["status"].startswith("bozza")


def test_no_map_row_the_case_names_the_line_says_so(monkeypatch):
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", "tributario")
    count, _ = _count(3)
    words = "Tizio ha ricevuto una lettera dell'ufficio sulle imposte del 2021. Come rispondere?"
    log = {}
    line = O.statutes_only(_state(), words, log, count=count)
    assert log["map_rows"] == [] and log["why"] == "no_map_row"
    assert O.data()["statutes_only_why"]["no_map_row"] in line


def test_insolvency_has_no_map_row_its_row_is_on_rework(monkeypatch):
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", "fallimentare")
    count, _ = _count(0)
    log = {}
    line = O.statutes_only(_state("fallimentare", ("952 Codice della crisi d'impresa e dell'insolvenza 2026",)),
                           INSOLVENCY, log, count=count)
    assert log["map_rows"] == [] and log["why"] == "both"
    assert line.startswith("Per la materia fallimentare (crisi d'impresa e insolvenza)")


def test_no_line_read_counts_as_no_ruling(monkeypatch):
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", "tributario")
    s = _state()
    s["analysis_step"] = {}
    count, seen = _count(5)
    log = {}
    assert O.statutes_only(s, TAX, log, count=count) and log["why"] == "no_ruling" and seen == []


def test_the_frame_matter_alone_is_enough(monkeypatch):
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", "tributario")
    s = _state()
    s["intake"] = {"rito": "sconosciuto"}
    assert O.case_matter(s) == "tributario"
    s["frame_matters"] = [{"matter": "civile"}]
    assert O.case_matter(s) == ""


def _opinion(monkeypatch, state, linked):
    monkeypatch.setattr(flow, "step_aside_answer", lambda st, draft, rows, case, rendered: draft)
    monkeypatch.setattr(O, "linked_rulings", lambda units: {u["label"]: linked for u in units})
    state["opinion_writer"]["text"] = "L'avviso non indica le ragioni della rettifica (art. 951 " + LAW + ")."
    return flow.opinion_answer(state, "", [], TAX, "")


def test_the_opinion_carries_the_line_under_its_text(monkeypatch):
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", "tributario")
    s = _state()
    text = _opinion(monkeypatch, s, 0)
    assert text.endswith(s["statutes_only"]) and s["statutes_only"].startswith("Per la materia tributaria")
    assert text.count("solo testo delle norme") == 1


def test_with_opinion_note_the_line_sits_before_the_closing_line(monkeypatch):
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", "tributario")
    monkeypatch.setenv(N.FLAG, "true")
    s = _state()
    text = _opinion(monkeypatch, s, 0)
    parts = text.split("\n\n")
    assert parts[-2] == s["statutes_only"] and parts[-1].startswith("È possibile chiedere di approfondire")
    assert text.count("solo testo delle norme") == 1


def test_the_opinion_with_rulings_or_not_lifted_carries_no_line(monkeypatch):
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", "tributario")
    s = _state()
    assert "solo testo delle norme" not in _opinion(monkeypatch, s, 4) and "statutes_only" not in s
    monkeypatch.delenv("OUT_OF_CORPUS_LIFT")
    s = _state()
    assert "solo testo delle norme" not in _opinion(monkeypatch, s, 0) and "statutes_only" not in s


def test_a_failed_count_prints_no_line_and_the_opinion_goes_on(monkeypatch):
    monkeypatch.setenv("OUT_OF_CORPUS_LIFT", "tributario")
    s = _state()
    monkeypatch.setattr(flow, "step_aside_answer", lambda st, draft, rows, case, rendered: draft)

    def broken(units):
        raise RuntimeError("no graph")
    monkeypatch.setattr(O, "linked_rulings", broken)
    s["opinion_writer"]["text"] = "Testo del parere."
    assert flow.opinion_answer(s, "", [], TAX, "") == "Testo del parere." and "statutes_only" not in s


def test_the_texts_are_drafts_for_the_lawyer_and_in_the_copy_review():
    d = O.data()
    assert d["statutes_only_status"] == "bozza — da approvare dall'avvocato"
    assert "{materia}" in d["statutes_only"] and "{why}" in d["statutes_only"]
    assert set(d["statutes_only_why"]) == {"no_map_row", "no_ruling", "both"}
    sys.path.insert(0, str(ROOT / "scripts"))
    import copy_export
    rows = {k: t for k, t, _ in copy_export.data_rows()}
    assert rows["data/out_of_corpus_matters.statutes_only"] == d["statutes_only"]
    assert rows["data/out_of_corpus_matters.matters.tributario"] == "tributaria"
    assert rows["data/out_of_corpus_matters.statutes_only_why.both"] == d["statutes_only_why"]["both"]


def test_the_map_matters_are_rows_of_the_taxonomy():
    taxonomy = json.loads((ROOT / "data" / "matter_taxonomy.json").read_text(encoding="utf-8"))
    ids = {m["id"]: m["area"] for m in taxonomy["matters"]}
    own = O.data()["map_matters"]
    assert set(own) == set(O.matters())
    assert all(mid in ids for mids in own.values() for mid in mids)
    assert {ids[m] for m in own["tributario"]} == {"tributario"}
