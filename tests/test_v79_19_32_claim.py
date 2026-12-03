"""v79.19.32 (institution_claim): a civil / labour / administrative frame's verified institution names its claim
article (data/institution_claims.json) and that article leads -- already leading: as it is; the subordinate line: the
two swapped; else it leads (FALLBACK_LINE, every element «da_provare») and the step's leading line becomes the
subordinate. Never for a penal frame, never over the frame's own text-named addebito / domanda article; the remedy /
general-part set never leads. Logged institution_claim with the article and the quote that verified the institution.
The model is faked at its source (tests/test_v79_15_0_analysis.py's sealing). Synthetic facts and invented names; the
article texts are statutory (1051, 1062 c.c.).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pytest  # noqa: E402

import test_v79_15_0_analysis as T  # noqa: E402  (its autouse sealing fixture is re-exported below)
from src.rag import analysis_step as A  # noqa: E402

_sealed = T._sealed

ART_1062 = ("La destinazione del padre di famiglia ha luogo quando consta, mediante qualunque genere di prova, che due "
            "fondi, attualmente divisi, sono stati posseduti dallo stesso proprietario, e che questi ha posto o lasciato "
            "le cose nello stato dal quale risulta la servitù.\nSe i due fondi cessarono di appartenere allo stesso "
            "proprietario, senza alcuna disposizione relativa alla servitù, questa s'intende stabilita attivamente e "
            "passivamente a favore e sopra ciascuno dei fondi separati.")
E1062 = ["due fondi, attualmente divisi, sono stati posseduti dallo stesso proprietario",
         "questi ha posto o lasciato le cose nello stato dal quale risulta la servitù",
         "i due fondi cessarono di appartenere allo stesso proprietario senza alcuna disposizione relativa alla servitù"]
ART_1051 = ("Il proprietario, il cui fondo è circondato da fondi altrui, e che non ha uscita sulla via pubblica né può "
            "procurarsela senza eccessivo dispendio o disagio, ha diritto di ottenere il passaggio sul fondo vicino per "
            "la coltivazione e il conveniente uso del proprio fondo.")
E1051 = ["il fondo è circondato da fondi altrui",
         "non ha uscita sulla via pubblica né può procurarsela senza eccessivo dispendio o disagio"]
T.ELEMENTS["1062 c.c."], T.ELEMENTS["1051 c.c."] = E1062, E1051
SENTENCES = [
    "Il fondo di Carlo Mori e quello di Elena Fabbri appartenevano entrambi al padre di Carlo fino al 2012.",    # S1
    "Il padre aveva costruito un vialetto lastricato che attraversa il fondo oggi di Elena Fabbri.",           # S2
    "Nel 2012 i fondi sono stati divisi tra gli eredi senza alcuna clausola sul vialetto.",                    # S3
    "Elena Fabbri ha chiuso il vialetto con un cancello nel marzo 2026.",                                      # S4
]
QUOTE = ["Il padre aveva costruito un vialetto lastricato che attraversa il fondo oggi di Elena Fabbri."]
FRAME = {
    "parti": [{"nome": "Carlo Mori", "ruolo_nel_fatto": "proprietario del fondo dominante", "lato": "cliente"},
              {"nome": "Elena Fabbri", "ruolo_nel_fatto": "proprietaria del fondo servente", "lato": "controparte"}],
    "cliente": {"nome": "Carlo Mori", "perche": "«Assisto Carlo Mori»"},
    "ruolo": {"valore": "attore", "intake": "attore", "perche": "«vuole riaprire il vialetto»"},
    "rito": {"valore": "civile", "intake": "civile", "perche": "«servitù di passaggio»"},
    "istituto": {"testo": "destinazione del padre di famiglia", "frase": "«" + QUOTE[0] + "»", "citazione": QUOTE},
    "quesiti": ["Carlo Mori può far riaprire il vialetto?"]}
NORMS = [T._norm("1051 c.c.", ART_1051, "Passaggio coattivo", E1051, "P"),
         T._norm("1062 c.c.", ART_1062, "Destinazione del padre di famiglia", E1062, "D")]


def _inp(frame=FRAME, norms=NORMS):
    return A.make_input(frame, norms, T._sents(SENTENCES), frame.get("quesiti") or [], client="Carlo Mori",
                        client_roles=["attore"])


LINE_1051 = T._line("1051 c.c.", E1051[0], "Carlo Mori ha diritto al passaggio.", ["S2"], ["A1051cc.1"])
LINE_1062 = T._line("1062 c.c.", E1062[0], "La servitù è sorta per destinazione del padre di famiglia.", ["S1"],
                    ["A1062cc.1"])
ELS = [T._el("1051 c.c.", E1051[0], "da_provare"), T._el("1051 c.c.", E1051[1], "da_provare"),
       T._el("1062 c.c.", E1062[0], "provato", ["S1"]), T._el("1062 c.c.", E1062[1], "provato", ["S2"]),
       T._el("1062 c.c.", E1062[2], "provato", ["S3"])]


# --- the register and the claim ---------------------------------------------------------------------------------------

def test_the_verified_institution_names_its_claim_article():
    claim = _inp()["institution_claim"]
    assert claim == {"istituto": "destinazione del padre di famiglia", "entry": "destinazione del padre di famiglia",
                     "quote": QUOTE, "articles": ["1062 c.c."], "not_fitted": [], "via_rule": [],
                     "key": "istituto"}                     # v79.19.34: the key that fired
    names = {e["name"]: e["articles"] for e in A.institution_claims()}
    # v79.19.36 (hole 2): 70 -- «appalto: risoluzione dopo la diffida»
    assert len(names) == 70 and names["usucapione di servitù"] == ["1061 c.c.", "1158 c.c."]
    assert names["licenziamento illegittimo"] == ["18 L. 300/1970", "3 d.lgs. 23/2015", "2 L. 604/1966"]


@pytest.mark.parametrize("istituto, entry", [
    ("usucapione della servitù di passaggio", "usucapione di servitù"),
    ("usucapione del fondo", "usucapione"),
    ("risoluzione del contratto per inadempimento mediante diffida ad adempiere", "diffida ad adempiere"),
    ("risoluzione del contratto per inadempimento", "risoluzione per inadempimento"),
    ("nullità della delibera condominiale", "impugnazione delibera condominiale"),
    ("licenziamento per giusta causa", "licenziamento per giusta causa"),
    ("licenziamento disciplinare illegittimo", "licenziamento illegittimo"),
    ("opposizione all'ordinanza-ingiunzione", "opposizione a sanzione amministrativa"),
    ("opposizione al decreto ingiuntivo", "opposizione a decreto ingiuntivo"),
    ("annullamento d'ufficio del permesso", "annullamento d'ufficio"),
    ("garanzia per i vizi dell'opera appaltata", "difformità e vizi (appalto)"),
    ("garanzia per i vizi della cosa venduta", "garanzia per vizi (vendita)"),
    ("disconoscimento di paternità", "disconoscimento"),
    ("nullità del contratto", "nullità"),
])
def test_the_register_takes_the_more_specific_institution_first(istituto, entry):
    frame = {**FRAME, "istituto": {"testo": istituto, "citazione": QUOTE}}
    assert A.claim_entry(frame)[1]["name"] == entry


def test_a_resolution_is_the_condominium_s_or_the_company_s_by_the_frame_s_own_words():
    # the 2 Dec measure: «delibera assembleare» of a condominium had claimed 2377 c.c. (the company's resolution)
    condo = {**FRAME, "parti": [{"nome": "condomini", "ruolo_nel_fatto": "", "lato": "controparte"}],
             "rito": {"valore": "civile", "intake": "civile",
                      "citazione": ["Sono proprietaria di un appartamento in un condominio di dodici unità."]},
             "istituto": {"testo": "delibera assembleare", "citazione": ["All'assemblea del 6 ottobre 2026..."]}}
    assert A.claim_entry(condo)[1]["articles"] == ["1137 c.c."]
    millesimi = {**condo, "parti": [], "rito": None,
                 "istituto": {"testo": "deliberazione assembleare e sua impugnabilità",
                              "citazione": ["L'assemblea ha deliberato, con il voto di un terzo dei millesimi."]}}
    assert A.claim_entry(millesimi)[1]["articles"] == ["1137 c.c."]
    company = {**FRAME, "parti": [{"nome": "socio al 30%", "ruolo_nel_fatto": "socio al 30% di una srl di Parma",
                                   "lato": "cliente"}],
               "istituto": {"testo": "impugnazione di delibera", "citazione": ["la delibera che ha approvato il bilancio"]}}
    assert A.claim_entry(company)[1]["articles"] == ["2377 c.c."]
    neither = {**FRAME, "istituto": {"testo": "delibera assembleare", "citazione": QUOTE}}
    assert A.claim_entry(neither)[1] is None


def test_a_special_law_s_article_by_its_number_and_its_law():
    assert A.claim_article("18 Statuto dei Lavoratori 2026", "18 L. 300/1970")
    assert A.claim_article("34 Locazioni di Immobili Urbani 2026", "34 L. 392/1978")
    assert A.claim_article("36 Costituzione", "36 Cost.") and A.claim_article("658 c.p.c.", "658 c.p.c.")
    assert not A.claim_article("19 Statuto dei Lavoratori 2026", "18 L. 300/1970")
    assert not A.claim_article("18 Locazioni di Immobili Urbani 2026", "18 L. 300/1970")


def test_no_claim_for_a_penal_frame_no_institution_or_one_the_register_does_not_name():
    penal = {**FRAME, "rito": {"valore": "penale", "intake": "penale", "perche": "«denuncia»"}}
    assert _inp(frame=penal)["institution_claim"] == {}
    assert _inp(frame={k: v for k, v in FRAME.items() if k != "istituto"})["institution_claim"] == {}
    other = {**FRAME, "istituto": {"testo": "comunione ereditaria", "citazione": QUOTE}}
    assert _inp(frame=other)["institution_claim"] == {}
    gone = _inp(norms=NORMS[:1])["institution_claim"]
    assert gone["articles"] == [] and gone["not_fitted"] == ["1062 c.c."]


def test_a_never_lead_article_leads_only_through_its_institution():
    norms = NORMS + [T._norm("1453 c.c.", T.ART_1453, "Risolubilità del contratto per inadempimento", T.E1453, "T")]
    plain = _inp(norms=norms)
    assert next(n for n in plain["norms"] if n["article"] == "1453 c.c.")["remedy"]       # by grade: never
    frame = {**FRAME, "istituto": {"testo": "risoluzione del contratto per inadempimento", "citazione": QUOTE}}
    inp = _inp(frame=frame, norms=norms)
    assert not next(n for n in inp["norms"] if n["article"] == "1453 c.c.")["remedy"]
    assert inp["institution_claim"]["articles"] == ["1453 c.c."] and inp["institution_claim"]["via_rule"] == ["1453 c.c."]
    line = T._line("1453 c.c.", T.E1453[0], "Il contratto si risolve.", ["S4"], ["A1453cc.1"])
    a = A.analyse(inp, call=T._Model(T._reply(line)))["analysis"]
    assert a["linea_principale"]["articolo"] == "1453 c.c." and a["linea_principale"]["stato"] == A.VERIFIED
    assert a["institution_claim"]["outcome"] == "already_leading"


def test_the_taxonomy_s_institution_is_floored_by_its_own_words():
    from src.rag import matter_floor as MF
    case = ("I due fondi appartenevano a un unico proprietario, che aveva lastricato il vialetto. Dopo il frazionamento "
            "il nuovo vicino lo ha chiuso.")
    assert "destinazione_padre_famiglia" in MF.matters_of(case)
    rows = [{"_article": ("1062", "c.c."), "_grade": 1}]
    log = MF.apply(rows, case)
    assert rows[0]["_grade"] == 2 and log["raised"][0]["matter"] == "destinazione_padre_famiglia"


# --- the lines --------------------------------------------------------------------------------------------------------

def test_the_claim_article_leads_ahead_of_the_step_s_line():
    model = T._Model(T._reply(LINE_1051, elementi=ELS), T._reply(LINE_1051, elementi=ELS))
    res = A.analyse(_inp(), call=model)
    a = res["analysis"]
    assert len(model.seen) == 2                     # re-asked once: «uno di questi è la linea principale»
    assert "poggia su art. 1062 c.c." in model.seen[1]["messages"][-1].content
    assert a["linea_principale"]["articolo"] == "1062 c.c." and a["linea_principale"]["stato"] == A.FALLBACK_LINE
    assert a["linea_principale"]["regola"] == "institution_claim"
    assert a["linea_subordinata"]["articolo"] == "1051 c.c."
    assert {e["esito"] for e in a["elementi"]["1062 c.c."]} == {"da_provare"}
    log = a["institution_claim"]
    assert log["outcome"] == "led" and log["article"] == "1062 c.c." and log["quote"] == QUOTE
    assert log["before"] == ["1051 c.c."] and log["after"] == ["1062 c.c.", "1051 c.c."]
    assert res["counters"]["analysis_institution_claim"] == 1


def test_a_verified_subordinate_claim_line_is_swapped_ahead():
    reply = T._reply(LINE_1051, LINE_1062, elementi=ELS)
    a = A.analyse(_inp(), call=T._Model(reply, reply))["analysis"]
    assert a["linea_principale"]["articolo"] == "1062 c.c." and a["linea_principale"]["stato"] == A.VERIFIED
    assert a["linea_subordinata"]["articolo"] == "1051 c.c."
    assert a["institution_claim"]["outcome"] == "swapped"
    assert [e["esito"] for e in a["elementi"]["1062 c.c."]] == ["provato", "provato", "provato"]


def test_a_claim_line_already_leading_is_left_as_it_is():
    model = T._Model(T._reply(LINE_1062, LINE_1051, elementi=ELS))
    res = A.analyse(_inp(), call=model)
    assert len(model.seen) == 1
    assert res["analysis"]["linea_principale"]["articolo"] == "1062 c.c."
    assert res["analysis"]["institution_claim"]["outcome"] == "already_leading"
    assert res["counters"]["analysis_institution_claim"] == 0


def test_the_frame_s_own_named_article_governs():
    named = {**FRAME, "addebito_o_domanda": {"articolo": "1051 c.c.", "descrizione": "passaggio coattivo",
                                             "frase": "«passaggio»"}}
    model = T._Model(T._reply(LINE_1051, elementi=ELS))
    a = A.analyse(_inp(frame=named), call=model)["analysis"]
    assert len(model.seen) == 1 and a["linea_principale"]["articolo"] == "1051 c.c."
    assert a["institution_claim"]["outcome"] == "charge_named"


def test_the_recall_keeps_the_claim_s_log():
    from scripts import retrieval_recall as RR
    from src.rag import opinion_writer as O
    log = {"article": "1062 c.c.", "outcome": "led", "quote": QUOTE}
    w = RR.writer_view({"verified": {"analysis": {"institution_claim": log}}}, True, O)
    assert w["institution_claim"] == log
    assert RR.at_writer(w, {})["institution_claim"] == log
