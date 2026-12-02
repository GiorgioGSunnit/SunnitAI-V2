"""v79.19.35 (row 127, as briefed) -- the articles on several parties: data/rito_procedure.json's «pluralita_parti»
procedimento (rito civile). A civil case naming several owners (comproprietari, «gli altri / tutti i / più
proprietari»), several defendants («più convenuti», condebitori, «citare in giudizio entrambi») or «coinvolgere gli
altri» brings 102, 103, 105, 106, 107 c.p.c. to round 1 like any procedimento (rito_procedure.articles ->
interactive_flow.rito_procedure_rows: graded first, kept «procedura del rito: …»); one counterparty none; a penal rito
none; the entries already there untouched. Synthetic fixtures only (invented names and facts); no model, no graph, no
database.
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

from src.rag import interactive_flow as flow, issue_records, rito_procedure as RP  # noqa: E402

NOME = "pluralità di parti (litisconsorzio, intervento, chiamata in causa)"
PARTIES = ["102 c.p.c.", "103 c.p.c.", "105 c.p.c.", "106 c.p.c.", "107 c.p.c."]

# several owners: a right of way over a lane across plots of several owners (invented)
OWNERS = ("Tre appezzamenti un tempo di un unico proprietario sono oggi di Elsa Marchi, Guido Ferrante e Nadia Corsi; "
          "un vialetto sterrato li attraversa. Il nuovo acquirente di uno dei lotti, Ivo Sartori, ha messo una sbarra "
          "con lucchetto all'ingresso del vialetto. Quali azioni può proporre Elsa Marchi, e come può coinvolgere "
          "gli altri proprietari?")
# several defendants: one claim against two co-obligors (invented)
DEFENDANTS = ("Ornella Viti ha prestato 8.000 euro a Bruno e Livio Gatti, che si sono obbligati in solido a restituirli "
              "entro giugno; nessuno dei due ha pagato. Può citare in giudizio entrambi nello stesso processo?")
# one counterparty: the neighbour alone (invented)
ONE = ("Il vicino Saverio Lodi ha chiuso con un lucchetto il cancello sulla stradina che porta al fondo di Rita "
       "Benassi, gravato da servitù di passaggio da vent'anni. Quali azioni può proporre contro di lui?")


def _labels(rito, text):
    return [label for label, why in RP.articles(rito, text) if why == NOME]


def test_a_civil_case_with_several_owners_brings_the_articles_on_several_parties():
    assert RP.rito_of("civile", OWNERS) == ("civile", "quadro")
    assert _labels("civile", OWNERS) == PARTIES
    assert [why for label, why in RP.articles("civile", OWNERS) if label in PARTIES] == [NOME] * 5


@pytest.mark.parametrize("text", [
    "I comproprietari del fondo servente sono tre fratelli.",
    "Vanno convenuti tutti i proprietari dei terreni attraversati dalla strada?",
    "Il passaggio serve fondi di più proprietari.",
    "Il sentiero attraversa terreni di proprietari diversi.",
    "Devo coinvolgere anche gli altri nella causa?",
    "Posso agire contro più convenuti nello stesso giudizio?",
    "Le altre controparti non hanno risposto alla diffida.",
    "I condebitori sono due soci della ditta Ferri.",
    "È necessaria la chiamata in causa del venditore?",
    "Il cugino può fare intervento volontario nel giudizio?",
    "Il giudice ha ordinato l'integrazione del contraddittorio.",
    "Si tratta di litisconsorzio necessario?",
])
def test_each_kind_of_plurality_fires_the_entry(text):
    assert _labels("civile", text) == PARTIES


def test_several_defendants_bring_them_too():
    assert _labels("civile", DEFENDANTS) == PARTIES


@pytest.mark.parametrize("text", [
    ONE,
    "Il conduttore non paga il canone.",
    "Il muro di cinta è crollato in più parti e la controparte non risponde.",
    "L'intervento principale è il rifacimento del tetto; gli interventi di terzi sul lastrico sono vietati.",
    "Il fondo confinante è passato a un proprietario diverso.",
    "Devo coinvolgere l'altra parte in una mediazione?",
    "Vorrei citare in giudizio il costruttore.",
])
def test_one_counterparty_or_a_lookalike_word_brings_none(text):
    assert not set(PARTIES) & {label for label, _ in RP.articles("civile", text)}


def test_only_the_civil_rito_takes_them():
    for rito in ("penale", "lavoro", "amministrativo", "famiglia", "esecuzione", ""):
        assert not set(PARTIES) & {label for label, _ in RP.articles(rito, OWNERS, accused=True)}, rito


def test_the_entry_is_the_tables_last_and_every_entry_before_it_stands():
    data = json.loads((ROOT / "data" / "rito_procedure.json").read_text(encoding="utf-8"))
    ids = [p["id"] for p in data["procedimenti"]]
    assert ids[-1] == "pluralita_parti" and ids.count("pluralita_parti") == 1
    assert ids[:-1] == [
        "locatizio", "monitorio", "sfratto", "opposizione_sanzione_amministrativa", "locazione_abitativa",
        "locazione_commerciale", "comodato", "prescrizione_decadenza_civile", "condominio", "separazione_divorzio",
        "affidamento_mantenimento_figli", "interdizione_sostegno", "accettazione_rinuncia_beneficio",
        "divisione_ereditaria", "licenziamento_individuale", "termine_somministrazione", "mansioni_demansionamento",
        "retribuzione_differenze", "tfr_previdenza", "delitti_pa", "concorso_persone", "prescrizione_reato",
        "procedibilita_querela", "riti_alternativi", "misure_cautelari", "giudice_pace_penale",
        "permesso_costruire_abusi", "autotutela_annullamento", "appalti_pubblici", "sanzioni_amministrative",
        "accesso_atti", "procedimento_241", "riscossione", "decreto_ingiuntivo", "sommario_cautelare",
        "esecuzione_forzata", "competenza_termini"]
    entry = data["procedimenti"][-1]
    assert entry["riti"] == ["civile"] and entry["articles"] == PARTIES and entry["nome"] == NOME
    assert "row 127" in entry["_note"] and "families" not in entry and "unless" not in entry
    assert [p["id"] for p in RP.table()["procedimenti"]] == ids              # its words compile: not left out
    # the cases the other entries fire on bring the same articles as before
    assert RP.articles("civile", "Il conduttore non paga il canone.") == [("658 c.p.c.", "locazione abitativa"),
                                                                           ("447-bis c.p.c.", "locazione abitativa")]
    got = RP.articles("civile", "Ha ricevuto un decreto ingiuntivo per 12.000 euro.")
    assert [x for x, _ in got][:3] == ["633 c.p.c.", "641 c.p.c.", "645 c.p.c."] and not set(PARTIES) & set(dict(got))


def _row(n, code, text="t"):
    return {"_article": (n, code), "s": {"plain_text": text}, "d": {"name": code}}


def test_round_1_adds_them_graded_first_and_the_record_keeps_why(monkeypatch):
    events = []
    monkeypatch.setattr(flow, "_log", lambda event, data: events.append((event, data)))
    rows = [_row("1027", "c.c."), _row("1079", "c.c."), _row("102", "c.p.c.")]     # 102 found by a stage already
    asked = []

    def fetch(refs):
        asked.append(refs)
        return [_row(n, c) for n, c in refs]
    out = {}
    got, must = flow.rito_procedure_rows(None, [], None, rows, ["1079 c.c."], OWNERS, "civile", [], False, out,
                                         fetch=fetch)
    assert asked == [[("103", "c.p.c."), ("105", "c.p.c."), ("106", "c.p.c."), ("107", "c.p.c.")]]
    assert [f"{r['_article'][0]} {r['_article'][1]}" for r in got] == ["1027 c.c.", "1079 c.c."] + PARTIES
    assert must == ["1079 c.c."] + PARTIES
    assert all(r.get("_rito_procedure") == NOME for r in got[2:]) and not any(r.get("_rito_procedure") for r in got[:2])
    log = out["rito_procedure"]
    assert log["rito"] == "civile" and log["from"] == "quadro" and log["held"] == ["102 c.p.c."]
    assert [x for x in log["articles"] if x in PARTIES] == PARTIES and log["missing"] == []
    assert events == [("rito_procedure", log)]
    row = {**got[2], "_grade": 3}
    topics = [{"title": "Le parti del giudizio", "anchor": "102 c.p.c.", "articles": ["102 c.p.c.", "1079 c.c."],
               "grades": {"102 c.p.c.": 3, "1079 c.c.": 3}, "matched": []}]
    recs = issue_records.build(topics, [row, {**rows[1], "_grade": 3}], {})
    assert f"procedura del rito: {NOME}" in recs["102 c.p.c."]["kept"]
    # one counterparty: nothing on several parties asked of the graph
    asked.clear()
    flow.rito_procedure_rows(None, [], None, rows, ["1079 c.c."], ONE, "civile", [], False, {}, fetch=fetch)
    assert not any(set(PARTIES) & {f"{n} {c}" for n, c in refs} for refs in asked)
