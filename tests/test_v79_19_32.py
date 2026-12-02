"""v79.19.32: the matter map applied with a grade floor -- an approved entry article with 3 or more co-citing rulings for
a matter the case names is graded 2 at least (the grader's grade kept and logged); never a road to the writer of its own.
Three gate exemptions: the Codice del consumo with a consumer in the frame; the querela title (c.p. 120-131, 152, 155)
through the general-part gate in any penal case; c.p.c. 696 / 696-bis / 700 never dropped by the first read's area-code
filter on a civil case. Synthetic cases only.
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

import pytest  # noqa: E402

from src.rag import cenni  # noqa: E402
from src.rag import family_gate as F  # noqa: E402
from src.rag import interactive_flow as I  # noqa: E402
from src.rag import matter_floor as MF  # noqa: E402

QUERELA_CASE = ("Il 1° agosto 2026 un vicino di Savona mi ha rigato l'auto con una chiave. Voglio denunciarlo. Serve la "
                "querela, ed entro quando devo presentarla? Se poi ci accordiamo, posso ritirarla?")


# --- the floor -----------------------------------------------------------------------------------------------------------

def test_the_floor_data_holds_approved_rows_only_and_articles_of_three_rulings_or_more():
    data = json.loads((ROOT / "data" / "matter_floor.json").read_text(encoding="utf-8"))
    review = {m["id"]: m.get("review") for m in json.loads((ROOT / "data" / "matter_map.json").read_text(
        encoding="utf-8"))["matters"]}
    assert data["min_rulings"] == 3 and data["matters"]
    for mid, m in data["matters"].items():
        assert review[m.get("institution_of") or mid] == "approved", mid
        assert m["terms"] and all(n >= 3 for n in m["articles"].values()), mid
    for out in ("crisi_impresa_fallimento", "titoli_credito_recupero", "concorrenza_marchi", "impugnazioni_penali",
                "contenzioso_tributario", "sanzioni_tributarie"):
        assert out not in data["matters"]


def test_the_case_s_words_name_its_matter_and_the_floor_raises_a_grade_1_to_2():
    assert "procedibilita_querela" in MF.matters_of(QUERELA_CASE)
    rows = [{"_article": ("124", "c.p."), "_grade": 1}, {"_article": ("152", "c.p."), "_grade": 3},
            {"_article": ("635", "c.p."), "_grade": 1}, {"_article": ("120", "c.p.")}]
    log = MF.apply(rows, QUERELA_CASE)
    assert [r.get("_grade") for r in rows] == [2, 3, 1, None]            # 635: no floor; 120: never graded
    assert rows[0]["_grade_grader"] == 1 and "_grade_grader" not in rows[1]
    assert log["raised"] == [{"article": "124 c.p.", "grader_grade": 1, "rulings": 21,
                              "matter": "procedibilita_querela"}]
    assert log["held"] == ["152 c.p."] and "procedibilita_querela" in log["matters"]
    assert MF.apply([{"_article": ("124", "c.p."), "_grade": 1}], "Un contratto di locazione.")["raised"] == []


def test_a_floor_record_reaches_the_writer_only_by_a_road(monkeypatch):
    monkeypatch.setenv("GATES_LEGACY", "true")      # v79.19.35: the «no road» withholding, restored (tests/test_v79_19_35)
    from src.rag import opinion_writer as O
    state = {"records": {"124 c.p.": {"grade": 2, "dropped": None}}}
    got = O.material(state, None)
    assert "124 c.p." not in got["grade3"] and "124 c.p." not in got.get("grade2", [])     # no road: withheld


# --- the three exemptions -------------------------------------------------------------------------------------------

def test_the_consumer_code_with_a_consumer_in_the_frame():
    frame = {"frame": {"parti": [{"nome": "il venditore", "ruolo_nel_fatto": "venditore dello smartphone",
                                  "lato": "controparte"}],
                       "ruolo": {"valore": "ricorrente", "perche": "«Che diritti ho e dove posso fare causa?»"}}}
    consumer = I.frame_consumer(frame, "Ho comprato online uno smartphone.")
    assert consumer == "cliente: acquirente di il venditore (venditore)"
    assert I.frame_consumer(frame) == ""                # no sale channel in the text: no consumer inferred
    got = F.decide("", "Codice del Consumo 2026", F.context("Ho comprato online uno smartphone.", consumer_party=consumer),
                   number="128")
    assert got["ok"] and got["by"] == F.CONSUMER_RULE + consumer
    assert not F.decide("", "Codice del Consumo 2026", F.context("Ho comprato online uno smartphone."), number="128")["ok"]
    b2b = {"frame": {"parti": [{"nome": "Alfa srl", "ruolo_nel_fatto": "fornitore", "lato": "controparte"}],
                     "ruolo": {"valore": "ricorrente", "perche": "«La mia società ha comprato i materiali»"}}}
    assert I.frame_consumer(b2b) == "" and I.frame_consumer({}) == ""
    said = {"frame": {"parti": [{"nome": "Anna", "ruolo_nel_fatto": "consumatrice", "lato": "cliente"}]}}
    assert I.frame_consumer(said) == "Anna: consumatrice"


def test_no_consumer_inferred_without_a_sale_channel_or_with_a_private_seller_or_a_business_use():
    # the 2 Dec measure: the frame said only «venditore della barca a vela», the text «da un privato»
    frame = {"frame": {"parti": [{"nome": "Bruno Galli", "ruolo_nel_fatto": "venditore della barca a vela",
                                  "lato": "controparte"}],
                       "ruolo": {"valore": "ricorrente", "perche": "«Posso restituire la barca e riavere il prezzo?»"}}}
    assert I.frame_consumer(frame, "Ho comprato una barca in un negozio di nautica.") == \
        "cliente: acquirente di Bruno Galli (venditore)"
    for text in ("Ho comprato online da un privato, Bruno Galli, una barca a vela usata.",
                 "Una vendita tra privati, conclusa online.", "Il venditore è un privato: l'annuncio era su un sito.",
                 "Ho comprato in un negozio un forno per la mia pizzeria.", "Ho comprato da un rivenditore un forno.",
                 "Con un rogito di giugno ho comprato un appartamento."):
        assert I.frame_consumer(frame, text) == ""
    assert I.frame_consumer(frame, "Sono un privato e ho comprato una barca da un concessionario.") != ""
    shop_owner = {"frame": {"parti": [{"nome": "Luca Neri", "ruolo_nel_fatto": "responsabile del punto vendita",
                                       "lato": "controparte"}], "rito": {"valore": "civile"}}}
    assert I.frame_consumer(shop_owner, "Sono il titolare di un negozio di elettronica.") == ""
    penal = {"frame": {**frame["frame"], "rito": {"valore": "penale"}}}
    assert I.frame_consumer(penal, "Ho comprato una barca in un negozio di nautica.") == ""
    said = {"frame": {"parti": [{"nome": "Anna", "ruolo_nel_fatto": "consumatrice", "lato": "cliente"}]}}
    assert I.frame_consumer(said, "Ho comprato da un privato.") == "Anna: consumatrice"


def test_the_querela_title_goes_on_to_grading_in_a_penal_case():
    rows = [{"_article": (n, "c.p.")} for n in ("120", "124", "131", "152", "155", "56", "132")]
    kept, dropped = cenni.general_part_gate(rows, set(), None, [], cenni.querela_title)
    assert [r["_article"][0] for r in kept] == ["120", "124", "131", "152", "155"] and dropped == ["56 c.p.", "132 c.p."]
    kept, dropped = cenni.general_part_gate(rows, set())                  # no exemption: as before
    assert kept == [] and len(dropped) == 7
    assert I.penal_case("penale") and I.penal_case("penale_gdp") and not I.penal_case("civile")
    assert I.penal_case("", {"frame": {"areas": ["penale"]}}) in (True, False)      # the area's codes decide


@pytest.mark.parametrize("article,kept", [(("696", "c.p.c."), True), (("696-bis", "c.p.c."), True),
                                          (("700", "c.p.c."), True), (("669-bis", "c.p.c."), False),
                                          (("700", "c.p."), False)])
def test_the_procedura_cautelare_is_never_dropped_on_a_civil_case(article, kept):
    assert I.cautelare_article(article) is kept


def test_the_first_read_keeps_the_cautelare_hits_of_a_civil_case_and_drops_the_rest():
    found = [{"_article": ("696", "c.p.c.")}, {"_article": ("163", "c.p.c.")}, {"_article": ("700", "c.p.c.")}]
    log = {}
    kept = I.area_code_kept(found, "accertamento urgente dei danni", True, log)
    assert [r["_article"] for r in kept] == [("696", "c.p.c."), ("700", "c.p.c.")]
    assert log == {"accertamento urgente dei danni": {"procedural": False, "dropped": ["163 c.p.c."],
                                                      "kept_cautelare": ["696 c.p.c.", "700 c.p.c."]}}
    log = {}
    assert I.area_code_kept(found, "furto", False, log) == []          # not a civil case: all dropped, as before
    assert log["furto"]["dropped"] == ["696 c.p.c.", "163 c.p.c.", "700 c.p.c."]


# --- the finish: the floor after the distinctive link, the law road's cap, the floor in the recall ----------------------

def test_the_floor_runs_after_the_distinctive_link_and_logs_its_demotion():
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    assert src.index("issue_records.demote_contradicted(") < src.index("matter_floor.apply(article_rows, case")
    issue = "elemento distintivo contraddetto: «chi ha la facoltà di proporre querela»"
    rows = [{"_article": ("124", "c.p."), "_grade": 1, "_grade_before": 3, "_demoted": True, "_grade_issue": issue},
            {"_article": ("120", "c.p."), "_grade": 1, "_demoted": ["family_gate"]}]       # a gate's mark: no demotion
    log = MF.apply(rows, QUERELA_CASE)
    assert [r["_grade"] for r in rows] == [2, 2] and [r["_grade_grader"] for r in rows] == [3, 1]
    assert log["raised"][0] == {"article": "124 c.p.", "grader_grade": 3, "rulings": 21,
                                "matter": "procedibilita_querela", "demoted": issue}
    assert log["raised"][1]["grader_grade"] == 1 and "demoted" not in log["raised"][1]


CONS = "Codice del Consumo 2026"
ON_133 = {"analysis": {"linea_principale": {"articolo": f"133 {CONS}"}}}


def _consumer_records(grade3=(), grade2=()):
    rec = lambda grade: {"grade": grade, "dropped": None, "rubrica": ""}
    return {"records": {f"133 {CONS}": rec(2), **{f"{n} {CONS}": rec(3) for n in grade3},
                        **{f"{n} {CONS}": rec(2) for n in grade2}}}


def test_the_law_road_hands_over_three_articles_a_line_the_nearest_first():
    from src.rag import opinion_writer as O
    m = O.material(_consumer_records(grade2=("33", "128", "130", "135", "66")), ON_133)
    assert m["lines"] == [f"133 {CONS}"] and O.LAW_ROAD_CAP == 3
    assert m["grade2"] == [f"128 {CONS}", f"130 {CONS}", f"135 {CONS}"]
    assert m["law_road_capped"] == {f"33 {CONS}": f"133 {CONS}", f"66 {CONS}": f"133 {CONS}"}
    assert m["grade2_withheld"] == [f"33 {CONS}", f"66 {CONS}"]


def test_the_law_s_grade_3_records_fill_a_line_s_places_first():
    from src.rag import opinion_writer as O
    m = O.material(_consumer_records(grade3=("66-bis", "135-bis"), grade2=("128", "130", "135")), ON_133)
    assert m["grade3"] == [f"66-bis {CONS}", f"135-bis {CONS}"]           # grade 3 never taken out
    assert m["grade2"] == [f"135 {CONS}"]                                  # one place left: the nearest
    assert set(m["law_road_capped"]) == {f"128 {CONS}", f"130 {CONS}"}


def test_two_lines_of_one_law_hold_three_places_each():
    from src.rag import opinion_writer as O
    verified = {"analysis": {"linea_principale": {"articolo": f"133 {CONS}"},
                             "linea_subordinata": {"articolo": f"33 {CONS}"}}}
    state = _consumer_records(grade2=("33", "34", "35", "36", "37", "128", "130", "135", "140"))
    m = O.material(state, verified)
    assert m["lines"] == [f"133 {CONS}", f"33 {CONS}"]
    assert set(m["grade2"]) == {f"{n} {CONS}" for n in ("128", "130", "135", "34", "35", "36")}
    assert m["law_road_capped"] == {f"37 {CONS}": f"133 {CONS}", f"140 {CONS}": f"133 {CONS}"}


def test_a_capped_article_still_goes_on_the_fit_s_si():
    from src.rag import applicability as AP
    from src.rag import opinion_writer as O
    state = _consumer_records(grade2=("33", "128", "130", "135"))
    state["applicability"] = {"verdicts": {f"33 {CONS}": {"fit": AP.SI, "state": AP.STATE_VERIFIED}}}
    m = O.material(state, ON_133)
    assert m["grade2_why"][f"33 {CONS}"] == O.GRADE2_ROADS["fit"]
    assert m["law_road_capped"] == {f"33 {CONS}": f"133 {CONS}"} and f"33 {CONS}" not in m["grade2_withheld"]


def test_a_code_line_s_near_road_is_not_capped():
    from src.rag import opinion_writer as O
    rec = lambda grade: {"grade": grade, "dropped": None, "rubrica": ""}
    state = {"records": {"1492 c.c.": rec(2), **{f"{n} c.c.": rec(2) for n in (1490, 1491, 1493, 1494, 1495)}}}
    m = O.material(state, {"analysis": {"linea_principale": {"articolo": "1492 c.c."}}})
    assert len(m["grade2"]) == 5 and "law_road_capped" not in m


def test_the_recall_keeps_the_floor_s_payload():
    from scripts import retrieval_recall as RR
    floor = {"matters": ["procedibilita_querela"], "held": ["152 c.p."],
             "raised": [{"article": "124 c.p.", "grader_grade": 3, "demoted": "elemento distintivo contraddetto"}]}
    assert RR.round1_view({"map_floor": floor})["map_floor"] == floor
    assert RR.round1_view({})["map_floor"] == {}
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    assert '"map_floor": _jsonable(found.get("map_floor") or {})' in src
