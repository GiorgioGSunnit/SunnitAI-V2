"""v79.19.35.1 (Flav, 2 Dec) -- the writer's material in three labelled groups («Linee», «Confermati», «Possibili»: an
accused's general-part article below grade 3 handed over among the «Possibili»), TIERS_RULE, writer_cited_tiers; the
grade-1 / ungraded withholding and the general-part gate back on (test_v79_19_35); NO_ROAD_TOP_N 2; row 138: a
citation standing alone on its line grounded on the sentence before it; the analysis step's shorter reply (the
affermazioni di diritto as at most three period ids, the elements without their article); the recall keeping every
failed step call; scripts/step_replay.py. Synthetic fixtures only; no model, no graph.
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
sys.path.insert(0, str(ROOT / "scripts"))

from src.rag import analysis_step as A  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402


# --- the three groups ------------------------------------------------------------------------------------------------

def _state():
    return {"records": {"901 c.c.": {"grade": 3}, "902 c.c.": {"grade": 3}, "950 c.c.": {"grade": 2, "rerank": 4},
                        "951 c.c.": {"grade": 2, "rerank": 1}, "952 c.c.": {"grade": 2, "rerank": 9},
                        "53 c.p.": {"grade": 2}, "54 c.p.": {"grade": 3}, "960 c.c.": {"grade": 1}}}


def _verified():
    return {"analysis": {"linea_principale": {"articolo": "901 c.c."}},
            "general_part": {"side": "difesa", "records": [{"article": "54 c.p.", "grade": 3},
                                                           {"article": "53 c.p.", "grade": 2}]}}


def test_each_article_of_the_material_has_its_group():
    m = O.material(_state(), _verified())
    assert m["lines"] == ["901 c.c."] and m["general_part"] == ["54 c.p."]
    assert m["grade3"] == ["902 c.c."] and m["general_part_possible"] == ["53 c.p."]
    assert m["no_road_top"]["kept"] == ["951 c.c.", "950 c.c."] and m["grade2_withheld"] == ["952 c.c."]
    tiers = {x: O.tier_of(x, m) for x in ("901 c.c.", "902 c.c.", "54 c.p.", "951 c.c.", "950 c.c.", "53 c.p.",
                                          "952 c.c.", "960 c.c.")}
    assert tiers == {"901 c.c.": "Linee", "902 c.c.": "Confermati", "54 c.p.": "Confermati", "951 c.c.": "Possibili",
                     "950 c.c.": "Possibili", "53 c.p.": "Possibili", "952 c.c.": "", "960 c.c.": ""}
    assert O.status_line("53 c.p.", m, _verified(), _state()) == "parte generale, grado 2"
    assert O.article_labels(_state(), _verified())[-1] == "53 c.p."


def test_a_road_puts_a_grade_2_record_among_the_confermati():
    state = _state()
    state["records"]["903 c.c."] = {"grade": 2}                  # within GRADE2_NEAR of the line 901
    m = O.material(state, _verified())
    assert m["grade2_why"]["903 c.c."] == O.GRADE2_ROADS["near"] and O.tier_of("903 c.c.", m) == "Confermati"


def test_the_message_hands_the_articles_over_in_three_labelled_groups_and_the_rule_says_how():
    texts = [{"label": "951 c.c.", "text": "Testo 951.", "tier": "Possibili"},
             {"label": "901 c.c.", "text": "Testo 901.", "tier": "Linee"},
             {"label": "902 c.c.", "text": "Testo 902.", "tier": "Confermati"}]
    msg = O.human_message("Il caso.", texts, "")
    assert msg.index("LINEE:") < msg.index("ARTICOLO: 901 c.c.") < msg.index("CONFERMATI:") \
        < msg.index("ARTICOLO: 902 c.c.") < msg.index("POSSIBILI:") < msg.index("ARTICOLO: 951 c.c.")
    assert "LINEE:" not in O.human_message("Il caso.", [{"label": "901 c.c.", "text": "Testo 901."}], "")
    assert O.TIERS_RULE in O.SYSTEM and "mai come linea" in O.TIERS_RULE
    assert O.TIERS_RULE in O.system_text(False) and O.TIERS_RULE in O.system_text(True, two_parts=True)


def test_each_cited_article_is_logged_with_its_group():
    m = O.material(_state(), _verified())
    text = "La linea è l'art. 901 c.c.; si veda anche l'art. 951 c.c. e l'art. 696 c.p.c."
    assert O.writer_cited_tiers(text, m) == {"901 c.c.": "Linee", "951 c.c.": "Possibili",
                                             "696 c.p.c.": "nessun gruppo"}


# --- row 138: a citation alone on its line ----------------------------------------------------------------------------

R = "Cass. civ., Sez. 2, n. 1234/2025"
PASSAGE = "Il compratore ha diritto alla risoluzione quando i vizi rendono la cosa inidonea all'uso cui è destinata."


def test_a_citation_alone_on_its_line_is_grounded_on_the_sentence_before_it():
    prose = ("Il compratore può chiedere la risoluzione perché i vizi rendono la barca inidonea all'uso.\n"
             f"- {R};")
    text, log = O.checks(prose, ["1490 c.c."], "", None, rulings=[R], passages={R: PASSAGE})
    assert log["rulings_ungrounded"] == [] and log["rulings_cited"] == [R] and "1234/2025" in text
    bracket = f"Il compratore può chiedere la risoluzione perché i vizi rendono la barca inidonea all'uso. ({R})."
    text, log = O.checks(bracket, ["1490 c.c."], "", None, rulings=[R], passages={R: PASSAGE})
    assert log["rulings_ungrounded"] == [] and log["rulings_cited"] == [R]


def test_a_citation_alone_after_an_unrelated_sentence_is_still_stripped():
    prose = "Conviene tentare una mediazione prima del giudizio.\n" f"- {R};"
    text, log = O.checks(prose, ["1490 c.c."], "", None, rulings=[R], passages={R: PASSAGE})
    assert [x["estremi"] for x in log["rulings_ungrounded"]] == [R] and "1234/2025" not in text


# --- the step's shorter reply -----------------------------------------------------------------------------------------

def _m():
    periods = {"901 c.c.": {"A901cc.1": {"text": "Il delegato risponde verso il terzo."},
                            "A901cc.2": {"text": "La ratifica ha effetto retroattivo."}},
               "902 c.c.": {"A902cc.1": {"text": "La delega richiede la forma scritta."}}}
    return {"periods": periods, "all_periods": {i: label for label, ps in periods.items() for i in ps},
            "labels": list(periods)}


def test_a_law_statement_is_a_period_s_id_its_text_the_period_s_own_at_most_three():
    counters = A.empty_counters()
    reply = {"affermazioni_di_diritto": ["A901cc.1", "A901cc.1", "A999cc.4", "A901cc.2", "A902cc.1", "A902cc.1"]}
    got = A._law_statements(reply, _m(), counters)
    assert [g["testo"] for g in got] == ["Il delegato risponde verso il terzo.", "La ratifica ha effetto retroattivo."]
    assert [g["articoli"] for g in got] == [["901 c.c."], ["901 c.c."]]           # the first three ids, each once
    assert counters["analysis_bad_aid"] == 1 and counters["law_statements_kept"] == 2


def test_the_prompt_asks_for_ids_only_and_no_article_restated_in_the_elements():
    system = A.prompt_system()
    assert "al più 3 id di periodi" in system and "solo gli id" in system
    assert '"affermazioni_di_diritto": ["<id periodo>"]' in system
    assert '{"elemento": "<id elemento>", "esito": "da_provare", "cita_fatti": []}' in system
    assert A.config()["law_statements"]["max"] == 3 and A.config()["max_tokens"] == 3000     # the cap unchanged


# --- the recall keeps every failed call; the replay ------------------------------------------------------------------

def test_the_recall_keeps_a_timed_out_step_call_with_its_prompt():
    import retrieval_recall as RR
    call = {"status": "timeout", "error": "oltre 59.9 s", "prompt": [{"role": "system", "content": "S"}]}
    held = {"state": {"analysis_step": {"status": "timeout", "calls": [call, {"status": "ok"}]}}, "verified": None}
    out = RR.writer_view(held, True, O)
    assert out["analysis_step"]["failed"] == [call] and out["analysis_step"]["malformed"] == []


def test_the_step_replay_sends_the_saved_prompt_before_and_today_s_system_text_after(tmp_path):
    import step_replay
    prompt = [{"role": "system", "content": "VECCHIO SISTEMA"}, {"role": "user", "content": "FATTI E NORME"}]
    recall = {"results": [{"id": "case_a", "round1": {"writer": {"analysis_step": {
        "malformed": [{"status": "malformed", "error": "no JSON", "prompt": prompt}]}}}},
        {"id": "case_b", "round1": {"writer": {"analysis_step": {"failed": []}}}}]}
    path = tmp_path / "recall.json"
    path.write_text(json.dumps(recall), encoding="utf-8")
    seen = []

    def call(messages, kwargs):
        seen.append([m.content for m in messages])
        if messages[0].content == "VECCHIO SISTEMA":
            return '{"linea_principale": {"articolo": "901cc", "tesi": "Il delegato risponde verso il te', \
                "length", 900, 3000                    # cut inside the first object, as the .35 replies
        return '{"linea_principale": {"articolo": "901cc"}, "affermazioni_di_diritto": ["A901cc.1"]}', "stop", 900, 60
    rows = step_replay.main([str(tmp_path / "out.json"), str(path)], call=call)
    assert seen[0] == ["VECCHIO SISTEMA", "FATTI E NORME"] and seen[1] == [A.prompt_system(), "FATTI E NORME"]
    assert [r["case"] for r in rows] == ["case_a"]
    b, a = rows[0]["before"], rows[0]["after"]
    assert (b["complete"], b["parsed"]) == (False, False) and (a["complete"], a["parsed"], a["lead"]) == (True, True, "901cc")
    assert a["tokens_out"] == 60 and json.loads((tmp_path / "out.json").read_text())["rows"][0]["case"] == "case_a"
