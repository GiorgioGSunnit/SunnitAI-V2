"""v79.19.30 (1 Dec review, class 4): a d'ufficio condition the case frame settles is «provato» -- an employee of the
offended party settles art. 61 n. 11, a charged 625 c.p. settles 625 (with the numbers the condition names) --, the
block's verdict follows, and an opinion sentence calling that offence «a querela» is rewritten «procedibile d'ufficio».
The facts are those the 1 Dec diagnostic read on the synthetic analogue pen_dipendente_vendita (the graph's 646 and 624
conditions); no real case.
"""

import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag import procedural_facts as PF  # noqa: E402

COND_646 = ("ricorre la circostanza indicata nel capoverso precedente o taluna delle circostanze indicate nel n. 11 "
            "dell'articolo 61.")
COND_624 = [("la persona offesa è incapace, per età o per infermità"),
            ("ricorre taluna delle circostanze di cui all'articolo 625, numeri 7, salvo che il fatto sia commesso su cose "
             "esposte alla pubblica fede, e 7-bis)")]
FRAME = {"parti": [{"nome": "Luca Neri", "lato": "controparte",
                    "ruolo_nel_fatto": "responsabile del punto vendita che ha preso merce dal magazzino e l'ha rivenduta"}],
         "ruolo": {"valore": "persona_offesa"}}


def _facts(conds):
    return {"querela": True, "querela_comma": "co. 3", "procedibilita": "a querela della persona offesa (co. 3)",
            "ufficio_condizioni": [{"comma": "co. 3", "opener": "se", "text": c, "status": "da provare", "why": "x"}
                                   for c in conds], "ufficio_esito": "da provare",
            "querela_termine": "tre mesi (art. 124 c.p.)"}


def test_an_employee_in_the_frame_settles_61_n_11_and_the_verdict_turns_d_ufficio():
    got = PF.settled_by_frame(_facts([COND_646]), FRAME)
    cond = got["ufficio_condizioni"][0]
    assert cond["status"] == "provato" and cond["by"] == "frame" and "responsabile del punto vendita" in cond["why"]
    assert got["ufficio_esito"] == "provato"
    line = PF.line("646", "Appropriazione indebita", got)
    # 79.19.39 (row 195): the proved condition named, the frame's reading after it; no querela term
    assert "procedibile d'ufficio (co. 3: ricorre la circostanza indicata" in line and "responsabile del punto " \
        "vendita" in line and "querela entro" not in line and "da verificare" not in line
    # furto's own conditions (incapacity; 625 nn. 7 and 7-bis) are not the employment: a querela, as its text says
    furto = PF.settled_by_frame(_facts(COND_624), FRAME)
    assert furto["ufficio_esito"] == "da provare" and all(c["status"] == "da provare"
                                                          for c in furto["ufficio_condizioni"])


def test_no_relation_in_the_frame_or_an_accused_client_s_side_read_as_the_frame_has_it():
    stranger = {**FRAME, "parti": [{"nome": "Ignoto", "lato": "controparte", "ruolo_nel_fatto": "cliente del negozio"}]}
    assert PF.settled_by_frame(_facts([COND_646]), stranger)["ufficio_esito"] == "da provare"
    accused = {"parti": [{"nome": "Mario", "lato": "cliente", "ruolo_nel_fatto": "dipendente del magazzino"}],
               "ruolo": {"valore": "indagato"}}
    assert PF.settled_by_frame(_facts([COND_646]), accused)["ufficio_esito"] == "provato"


def test_625_is_settled_only_by_a_charge_naming_one_of_the_condition_s_numbers():
    assert PF.frame_reason(COND_624[1], {}, ["625 c.p."], "furto aggravato dall'art. 625 n. 2") == ""
    assert "625 n. 7" in PF.frame_reason(COND_624[1], {}, ["625 c.p."], "furto aggravato ex art. 625 n. 7")
    assert PF.frame_reason("ricorre taluna delle circostanze di cui all'articolo 625", {}, ["625 c.p."])
    assert PF.frame_reason(COND_624[1], {}, [], "art. 625 n. 7") == ""        # no charge, nothing settled


def test_an_opinion_sentence_calling_the_offence_a_querela_is_rewritten():
    offences = {"646": {"rubrica": "Appropriazione indebita", "facts": PF.settled_by_frame(_facts([COND_646]), FRAME)},
                "624": {"rubrica": "Furto", "facts": _facts(COND_624)}}
    text = ("Luca Neri ha commesso furto (art. 624 c.p.) e appropriazione indebita (art. 646 c.p.).\n"
            "Il furto e l'appropriazione indebita sono reati a querela di parte, da presentare entro tre mesi.\n"
            "Il furto è procedibile a querela della persona offesa.\n"
            "L'appropriazione indebita è procedibile d'ufficio.")
    log = []
    out = PF.reconcile_prose(text, offences, log)
    lines = out.split("\n")
    assert lines[0] == text.split("\n")[0]
    assert lines[1].startswith("Quanto alla procedibilità: furto (art. 624 c.p.) è procedibile a querela della persona "
                               "offesa; appropriazione indebita (art. 646 c.p.) è procedibile d'ufficio: ricorre")
    assert "reati a querela" not in out and lines[2:] == text.split("\n")[2:]
    assert len(log) == 1 and log[0]["articles"] == ["646 c.p."]
    assert PF.reconcile_prose(text, {"624": offences["624"]}, []) == text     # no proved condition: nothing changes
