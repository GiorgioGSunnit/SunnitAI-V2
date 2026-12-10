"""v79.19.15 Part A (the three measured cuts and the rito line) and Part B (the fit as the writer's second judge) --
branch v79.19, on the .15 commit. Synthetic fixtures only (invented names and facts, archive names); no model, no
database.
"""

import os
import sys
from pathlib import Path

import pytest

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from src.rag import opinion_writer as O, rito_procedure as RP  # noqa: E402
from src.rag.analysis_step import SIDE_DEFENCE  # noqa: E402

RCS = "Riti Civili Semplificati 2026"


def _rec(grade, *kept):
    return {"grade": grade, "dropped": None, "rubrica": "", "kept": [f"grado {grade}", *kept]}


@pytest.fixture(autouse=True)
def _gates_legacy(monkeypatch):
    """v79.19.35: this module pins the writer's grade-2 roads (the «no road» withholding) -- GATES_LEGACY restores
    them (the default, without them: tests/test_v79_19_35.py)."""
    monkeypatch.setenv("GATES_LEGACY", "true")


# --- Part A 2: an accused's general part at grade 3 only ---------------------------------------------------------------

def test_the_general_part_goes_to_the_writer_at_grade_3_only_and_by_no_other_road():
    state = {"records": {"582 c.p.": _rec(3), "52 c.p.": _rec(3), "55 c.p.": _rec(2), "133 c.p.": _rec(2)}}
    verified = {"analysis": {"linea_principale": {"articolo": "582 c.p."}},
                "general_part": {"side": SIDE_DEFENCE, "records": [{"article": "52 c.p.", "grade": 3},
                                                                   {"article": "55 c.p.", "grade": 2},
                                                                   {"article": "133 c.p.", "grade": 2}]}}
    m = O.material(state, verified)
    assert m["lines"] == ["582 c.p."] and m["general_part"] == ["52 c.p."]
    assert m["general_part_withheld"] == ["55 c.p.", "133 c.p."]
    assert m["grade2"] == [] and "55 c.p." not in m["grade2_withheld"]      # 55: three from 52, still not given
    # v79.19.35.1 (Flav, the tiers): the general part below grade 3 handed over among the «Possibili»
    assert O.article_labels(state, verified) == ["582 c.p.", "52 c.p.", "55 c.p.", "133 c.p."]
    assert state["records"]["55 c.p."]["grade"] == 2                       # the records unchanged


# --- Part A 3: «reato identificato» only for an offence the frame charges ---------------------------------------------

def test_the_identified_offence_road_only_for_an_offence_the_frame_charges(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")
    records = {"612-bis c.p.": _rec(3), "572 c.p.": _rec(2, "reato identificato"),
               "387-bis c.p.": _rec(2, "reato identificato")}
    verified = {"analysis": {"linea_principale": {"articolo": "612-bis c.p."}}}
    state = {"records": records, "case_frame": {"frame": {"addebiti": [{"label": "612-bis c.p."},
                                                                         {"label": "572 c.p."}]}}}
    m = O.material(state, verified)
    assert m["grade2_why"] == {"572 c.p.": "reato identificato"} and m["grade2_withheld"] == ["387-bis c.p."]
    monkeypatch.setenv("CASE_FRAME", "false")                 # no frame: no offence charged, the road closed
    m = O.material(state, verified)
    assert m["grade2"] == [] and m["grade2_withheld"] == ["572 c.p.", "387-bis c.p."]
    rec = _rec(2, "reato identificato")
    assert O.grade2_road("387-bis c.p.", rec, []) == "reato identificato"      # a 79.19.13 caller: as before


# --- Part A 4: the opposition to an administrative sanction is the civil rito -----------------------------------------

def test_an_ordinanza_ingiunzione_opposition_is_the_civil_rito_with_art_6_dlgs_150_2011():
    text = ("Alla ditta di Paolo Ferri la polizia locale ha contestato un'insegna senza autorizzazione; otto mesi dopo "
            "gli è stata notificata un'ordinanza-ingiunzione di 2.000 euro. Come può opporsi?")
    nome = "opposizione a sanzione amministrativa (art. 6 d.lgs. 150/2011)"
    assert RP.rito_of("amministrativo", text) == ("civile", f"quadro + {nome}")
    assert RP.rito_of("", "Il prefetto mi ha notificato un'ordinanza ingiunzione: posso fare opposizione?") == \
        ("civile", nome)                                         # no rito read: the words decide
    assert RP.articles("civile", text) == [(f"6 {RCS}", "opposizione a sanzione amministrativa"),
                                           (f"7 {RCS}", "sanzioni amministrative e opposizione")]   # v79.19.30: the
    # matter map's approved «sanzioni amministrative» rite (d.lgs. 150/2011 artt. 6, 7)
    building = "Il Comune ha notificato a Lia Conti un'ordinanza-ingiunzione per un abuso edilizio sul terrazzo."
    assert RP.rito_of("amministrativo", building) == ("amministrativo", "quadro")    # art. 133 c.p.a.: the TAR's
    assert f"6 {RCS}" not in [x for x, _ in RP.articles("civile", building)]
    permit = "Il Comune ha negato a Ugo Sala il permesso di costruire senza il preavviso di rigetto."
    assert RP.rito_of("amministrativo", permit) == ("amministrativo", "quadro")
    assert RP.rito_of("penale", text)[0] == "penale"            # a penal rito never moves by it
    assert [p["id"] for p in RP.table()["riti_da_procedimento"]] == ["opposizione_sanzione_amministrativa"]


# --- Part B: the fit as the writer's second judge -----------------------------------------------------------------------

import json  # noqa: E402

from src.rag import applicability as AP, interactive_flow as flow  # noqa: E402

ART_640 = ("Chiunque, con artifizi o raggiri, inducendo taluno in errore, procura a sé o ad altri un ingiusto profitto con "
           "altrui danno, è punito con la reclusione da sei mesi a tre anni.")
FACTS = [{"id": "S1", "text": "Gino Barbieri ha venduto a Elsa Moro un'auto usata dichiarando un chilometraggio falso.",
          "certainty": "certo"},
         {"id": "S2", "text": "Elsa Moro ha pagato 9.000 euro.", "certainty": "certo"},
         {"id": "S3", "text": "Il cliente è il venditore.", "certainty": AP.ASSUMED}]
NORM = {"article": "640 c.p.", "text": ART_640, "rubrica": "Truffa"}


def _item(**kw):
    return {"articolo": "640 c.p.", "fit": "no", "perche": "Non risulta.", "cita_norma": [], "cita_fatti": [],
            "condizione": "", "ambito": "fattispecie", **kw}


def test_an_id_and_an_s_id_is_verified():
    got = AP.verdict_state(_item(cita_fatti=["S2"]), NORM, FACTS)
    assert got["state"] == AP.STATE_VERIFIED and got["failing"] == "" and not got["quote"]
    assert AP.verdict_state(_item(articolo="Art. 640 c.p. (Truffa)", cita_fatti="S1, S9"), NORM, FACTS)["state"] == \
        AP.STATE_VERIFIED                                       # the id in any spelling; one known S-id is enough


def test_an_id_and_a_six_word_quote_is_verified_after_normalisation():
    perche = "Gli ARTIFIZI o raggiri, inducendo taluno in errore: mancano nei fatti."      # 6 words of the article
    got = AP.verdict_state(_item(perche=perche), NORM, FACTS)
    assert got["state"] == AP.STATE_VERIFIED and got["quote"]
    perche = "Elsa Moro ha pagato 9000 euro, nessun raggiro"                              # 5 words of the case: weak
    assert AP.verdict_state(_item(perche=perche), NORM, FACTS, case_text=FACTS[1]["text"])["state"] == AP.STATE_WEAK
    perche = "Elsa Moro ha pagato 9.000 euro senza raggiri"         # «9.000» is two words: six of the case's text
    assert AP.verdict_state(_item(perche=perche), NORM, FACTS, case_text=FACTS[1]["text"])["state"] == \
        AP.STATE_VERIFIED


def test_the_id_only_is_weak_and_names_the_failing_field_an_assumption_is_no_fact():
    got = AP.verdict_state(_item(cita_fatti=["S3"]), NORM, FACTS)               # S3: the system's assumption
    assert got["state"] == AP.STATE_WEAK and got["failing"] == "cita_fatti+perche"
    assert got["why"].startswith("cita_fatti mancante")
    assert AP.verdict_state(_item(cita_fatti=["S7"], perche=""), NORM, FACTS)["why"] == \
        "cita_fatti: fatto inesistente: S7; perché mancante"


def test_no_id_is_unverified_and_ignored():
    got = AP.verdict_state(_item(articolo="641 c.p.", cita_fatti=["S2"]), NORM, FACTS)
    assert got["state"] == AP.STATE_UNVERIFIED and got["failing"] == "articolo"
    assert AP.verdict_state(_item(articolo="??", cita_norma=["A640cp.1"], cita_fatti=["S2"]), NORM, FACTS)["state"] \
        == AP.STATE_VERIFIED                                    # the period ids it cites are the article's id
    assert AP.verdict_state(_item(fit="forse"), NORM, FACTS)["failing"] == "fit"
    assert AP.verdict_state(None, NORM, FACTS, missing="chiamata fallita")["failing"] == "giudizio"
    assert not AP.counts_for_no({"fit": "no", "state": AP.STATE_UNVERIFIED}, 2)


def test_judge_gives_every_verdict_its_state_and_counts_them():
    norms = [NORM, {"article": "646 c.p.", "text": "Chiunque, per procurare a sé o ad altri un ingiusto profitto, si "
                    "appropria il denaro o la cosa mobile altrui di cui abbia, a qualsiasi titolo, il possesso, è "
                    "punito.", "rubrica": "Appropriazione indebita"},
             {"article": "2043 c.c.", "text": "Qualunque fatto doloso o colposo che cagiona ad altri un danno ingiusto, "
              "obbliga colui che ha commesso il fatto a risarcire il danno.", "rubrica": "Risarcimento"}]
    reply = {"giudizi": [_item(fit="si", perche="Il venditore ha usato artifizi.", cita_fatti=["S1"]),
                         _item(articolo="646", perche="Manca il possesso."),          # a bare number: no id
                         _item(articolo="2043 c.c.", fit="si", perche="Il danno.")]}
    res = AP.judge(norms, FACTS, "venditore", call=lambda messages, kwargs: json.dumps(reply))
    states = {r["article"]: (r["state"], r["failing"]) for r in res["judgments"]}
    assert states == {"640 c.p.": (AP.STATE_VERIFIED, ""), "646 c.p.": (AP.STATE_UNVERIFIED, "articolo"),
                      "2043 c.c.": (AP.STATE_WEAK, "cita_fatti+perche")}
    c = res["counters"]
    assert (c["fit_state_verified"], c["fit_state_weak"], c["fit_state_unverified"]) == (1, 1, 1)
    assert res["by_failing"] == {"articolo": 1, "cita_fatti+perche": 1}
    assert AP.second_judge(res)["640 c.p."] == {"fit": "si", "state": AP.STATE_VERIFIED, "failing": "",
                                                "why": "cita_fatti: S1", "contradicts": False}


def _judged(verdicts, protected=()):
    return {"verdicts": {a: {"fit": v[0], "state": v[1], "failing": "", "why": "", "contradicts": len(v) > 2 and v[2]}
                         for a, v in verdicts.items()},
            "protected": list(protected)}


def test_the_writers_material_a_no_that_counts_out_a_verified_si_in_a_line_never():
    V, W = AP.STATE_VERIFIED, AP.STATE_WEAK
    records = {"2043 c.c.": _rec(3), "1490 c.c.": _rec(3), "1494 c.c.": _rec(3), "2045 c.c.": _rec(2),
               "2046 c.c.": _rec(2), "1495 c.c.": _rec(2), "1218 c.c.": _rec(2), "2697 c.c.": _rec(2),
               "1176 c.c.": _rec(2)}
    verified = {"analysis": {"linea_principale": {"articolo": "2043 c.c."}}}
    state = {"records": records, "applicability": _judged({
        "2043 c.c.": ("no", V),          # a line: never out
        "1490 c.c.": ("no", V),          # grade 3, verified: stays (guard 1)
        "1494 c.c.": ("no", W),          # grade 3, weak: stays
        "2045 c.c.": ("no", V),          # grade 2 near the line, verified: out
        "2046 c.c.": ("no", W),          # grade 2 near the line, weak: stays (release: a weak verdict never removes)
        "1495 c.c.": ("no", V),          # grade 2, no road: the road rule withholds it, not the fit
        "1218 c.c.": ("si", V),          # grade 2, no road: the fit's
        "2697 c.c.": ("si", W)})}        # a weak «sì» confirms nothing
    m = O.material(state, verified)
    assert m["lines"] == ["2043 c.c."] and m["grade3"] == ["1490 c.c.", "1494 c.c."]
    assert m["fit_rejected"] == ["2045 c.c."] and m["fit_confirmed"] == ["1218 c.c."]
    assert m["grade2_why"] == {"2046 c.c.": "vicino a una linea", "1218 c.c.": "confermato dal giudizio di applicabilità"}
    assert m["grade2_withheld"] == ["1495 c.c.", "2697 c.c.", "1176 c.c."]
    assert set(records) == {"2043 c.c.", "1490 c.c.", "1494 c.c.", "2045 c.c.", "2046 c.c.", "1495 c.c.", "1218 c.c.",
                            "2697 c.c.", "1176 c.c."}
    # a protected article (the frame's charge, a named one) stays, logged
    state["applicability"]["protected"] = ["2045 c.c."]
    m = O.material(state, verified)
    assert "2045 c.c." in m["grade2"] and m["fit_protected_kept"] == ["2045 c.c."]
    assert "fit_rejected" not in m
    # no verdicts (the page's path): nothing moves, no key added
    m = O.material({"records": records}, verified)
    assert not {"fit_rejected", "fit_confirmed", "fit_protected_kept"} & set(m)
    assert m["grade3"] == ["1490 c.c.", "1494 c.c."] and m["grade2"] == ["2045 c.c.", "2046 c.c."]


def test_the_release_fit_guards_grade_3_weak_never_procedure_never():
    V, W = AP.STATE_VERIFIED, AP.STATE_WEAK
    # (1) a verified «no» never removes a grade-3 record; it still removes a grade-2 substantive one
    assert not AP.counts_for_no({"fit": "no", "state": V}, 3) and AP.counts_for_no({"fit": "no", "state": V}, 2)
    # (2) a verified_weak verdict never removes anything, at any grade
    assert not any(AP.counts_for_no({"fit": "no", "state": W}, g) for g in (3, 2, 1, None))
    # (3) a procedure article is never removed: the procedural codes, d.lgs. 150/2011, d.lgs. 274/2000, the rito's road
    assert not AP.counts_for_no({"fit": "no", "state": V}, 2, procedure=True)
    for label in ("414 c.p.c.", "464-bis c.p.p.", "29 c.p.a.", "6 Riti Civili Semplificati 2026", "6 d.lgs. 150/2011",
                  "34 Competenza Penale del Giudice di Pace 2026", "4 d.lgs. 274/2000"):
        assert O.procedure_article(label), label
    assert O.procedure_article("1137 c.c.", _rec(2, "procedura del rito: impugnazione delle delibere"))
    for label in ("1137 c.c.", "612 c.p.", "3 d.lgs. 23/2015", "27 Locazioni di Immobili Urbani 2026"):
        assert not O.procedure_article(label, _rec(2)), label
    records = {"409 c.p.c.": _rec(3), "414 c.p.c.": _rec(2, "procedura del rito: rito del lavoro"),
               "416 c.p.c.": _rec(2, "procedura del rito: rito del lavoro"), "410 c.p.c.": _rec(2),
               "2118 c.c.": _rec(3), "2119 c.c.": _rec(2)}
    verified = {"analysis": {"linea_principale": {"articolo": "409 c.p.c."}}}
    state = {"records": records, "applicability": _judged({
        "414 c.p.c.": ("no", W), "416 c.p.c.": ("no", V),     # the rito's road: never removed, whatever the verdict
        "410 c.p.c.": ("no", V),                              # a code of procedure near the line: never removed
        "2119 c.c.": ("no", V, True)})}                       # substantive, verified: out (even if it contradicts)
    verified["analysis"]["linea_subordinata"] = {"articolo": "2118 c.c."}
    m = O.material(state, verified)
    assert m["grade2_why"] == {"414 c.p.c.": "procedura del rito", "416 c.p.c.": "procedura del rito",
                               "410 c.p.c.": "vicino a una linea"}
    assert m["fit_rejected"] == ["2119 c.c."]
    # a verified «sì» never hands a procedure article over by the fit's road
    records["420 c.p.c."] = _rec(2)
    records["1176 c.c."] = _rec(2)
    state["applicability"] = _judged({"420 c.p.c.": ("si", V), "1176 c.c.": ("si", V)})
    m = O.material(state, {"analysis": {"linea_principale": {"articolo": "2118 c.c."}}})
    assert "420 c.p.c." in m["grade2_withheld"] and m["fit_confirmed"] == ["1176 c.c."]
    got = AP.second_judge({"judgments": [{"article": "14 L. 689/1981", "fit": "no", "state": V,
                                          "reason": AP.CONTRADICTS + ": contestata, notificata"},
                                         {"article": "22 L. 689/1981", "fit": "no", "state": V, "reason": ""}]})
    assert got["14 L. 689/1981"]["contradicts"] is True and got["22 L. 689/1981"]["contradicts"] is False


def test_with_the_writer_on_the_fit_moves_no_record_and_keeps_its_verdicts(monkeypatch):
    monkeypatch.setenv("OPINION_WRITER", "true")
    state = {"records": {"640 c.p.": _rec(2), "641 c.p.": _rec(3)},
             "topics": [{"title": "Truffa", "articles": ["640 c.p."]}]}
    reply = {"giudizi": [_item(cita_fatti=["S2"])]}
    real = AP.judge
    monkeypatch.setattr(AP, "judge", lambda norms, facts, role="", **k: real(
        norms, facts, role, call=lambda messages, kwargs: json.dumps(reply), frame_context=k.get("frame_context", ""),
        case_text=k.get("case_text", "")))
    monkeypatch.setattr(flow, "case_sentences", lambda state: FACTS)
    rows = [{"_article": ("640", "c.p."), "s": {"plain_text": ART_640, "titolo_articolo": "Truffa"}}]
    dead: set = set()
    removed = flow.applicability_fit(state, {"role": "venditore"}, rows, dead)
    assert removed == set() and dead == set() and "640 c.p." in state["records"] and state["topics"][0]["articles"]
    assert state["applicability"]["judge"] == "writer" and not state.get("fit_removed")
    assert state["applicability"]["verdicts"]["640 c.p."]["state"] == AP.STATE_VERIFIED
    assert state["block_counters"]["fit_removed"] == 0 and state["block_counters"]["fit_state_verified"] == 1
    m = O.material(state, {"analysis": {"linea_principale": {"articolo": "641 c.p."}}})
    assert m["fit_rejected"] == ["640 c.p."] and m["grade2"] == []      # out of the writer's material only
    # the writer off: the page's path as 79.15.0 (its own verification, its removal)
    monkeypatch.setenv("OPINION_WRITER", "false")
    state2 = {"records": {"640 c.p.": _rec(3)}, "topics": [{"title": "Truffa", "articles": ["640 c.p."]}]}
    flow.applicability_fit(state2, {"role": "venditore"}, rows, set())
    assert state2["applicability"].get("judge") is None



@pytest.fixture(autouse=True)
def _fit_withholds(monkeypatch):
    """79.19.40.16 (item 1): these tests pin the fit's «no» that withholds -- FIT_WITHHOLD true, the earlier default."""
    monkeypatch.setenv("FIT_WITHHOLD", "true")
