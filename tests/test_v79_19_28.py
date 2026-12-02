"""v79.19.28: the writer's knowledge rails -- two lines of the system text (the contract type by its defining article;
the restitution in a resolution of a partly performed contract, danno emergente apart from lucro cessante), and the
defining article of the contract type the verified frame names handed to the writer as a record of its own road
(data/contract_types.json, the register's contract-type map). Synthetic frames, rows and phrases only; the writer's call
and the graph stubbed.
"""

import json
import os
import re
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from src.rag import case_frame  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import topic_groups  # noqa: E402

ART_1655 = ("L'appalto è il contratto col quale una parte assume, con organizzazione dei mezzi necessari e con gestione "
            "a proprio rischio, il compimento di un'opera o di un servizio verso un corrispettivo in danaro.")
ART_1662 = ("Il committente ha diritto di controllare lo svolgimento dei lavori e di verificarne a proprie spese lo stato. "
            "Quando, nel corso dell'opera, si accerta che la sua esecuzione non procede secondo le condizioni stabilite "
            "dal contratto e a regola d'arte, il committente può fissare un congruo termine entro il quale l'appaltatore "
            "si deve conformare a tali condizioni; trascorso inutilmente il termine stabilito, il contratto è risoluto, "
            "salvo il diritto del committente al risarcimento del danno.")


def _state(istituto="contratto di appalto", rito="civile", articolo="1662 c.c.", descrizione="", records=None):
    frame = {"rito": {"valore": rito}}
    if istituto:
        frame["istituto"] = {"testo": istituto, "frase": f"«{istituto}»"}
    if articolo or descrizione:
        frame["addebito_o_domanda"] = {"articolo": articolo, "descrizione": descrizione}
    return {"frame": {case_frame.SETTLED: True, "counters": {}, "frame": frame},
            "records": records if records is not None else {"1662 c.c.": {"grade": 3, "dropped": None},
                                                            "1453 c.c.": {"grade": 3, "dropped": None}}}


@pytest.fixture
def framed(monkeypatch):
    monkeypatch.setenv("CASE_FRAME", "true")
    return monkeypatch


def test_the_two_rails_close_the_system_text_word_for_word():
    assert O.CONTRACT_TYPE_RULE == ("Indica il tipo contrattuale con l'articolo che lo definisce (es. appalto: 1655 c.c.; "
                                    "vendita: 1470 c.c.), mai con l'articolo del rimedio")
    assert O.RESOLUTION_RULE == ("Nella risoluzione di un contratto parzialmente eseguito, la restituzione è al netto del "
                                 "valore delle prestazioni ricevute; distingui danno emergente e lucro cessante.")
    assert O.SYSTEM.endswith(O.QUALIFICATION_RULE + "\n" + O.CONTRACT_TYPE_RULE + "\n" + O.RESOLUTION_RULE
                             + "\n" + O.TIERS_RULE)               # v79.19.35.1: the tiers' rule after the two rails


def test_the_map_is_data_and_agrees_with_the_capo_table():
    data = json.loads((ROOT / "data" / "contract_types.json").read_text(encoding="utf-8"))
    types = data["types"]
    assert data["_about"] and len({t["id"] for t in types}) == len(types)
    for t in types:
        for p in t["patterns"] + t.get("not", []):
            re.compile(p)
        assert re.fullmatch(r"\d+ c\.c\.", t["article"])
    mapped = {int(t["article"].split()[0]) for t in types}
    for capo, name, first, last, _ in topic_groups.CONTRACT_CAPI:          # each Capo's first article is its definition
        if capo != "XXI":                                                  # giuoco e scommessa: 1933 defines nothing
            assert first in mapped, (capo, name)
    for n in mapped:                                                       # and no Titolo III article outside a Capo
        if 1470 <= n <= 1986:
            assert topic_groups.capo_of((str(n), "c.c.")), n


@pytest.mark.parametrize("words,article", [
    ("contratto di appalto", "1655 c.c."), ("subappalto dei lavori di ristrutturazione", "1655 c.c."),
    ("appalto pubblico di lavori", None), ("gara d'appalto per la mensa", None),
    ("compravendita di un immobile", "1470 c.c."), ("contratto in conto vendita", "1556 c.c."),
    ("agente plurimandatario", "1742 c.c."), ("contratto di fornitura di energia", "1559 c.c."),
    ("affitto dell'appartamento", "1571 c.c."), ("locazione finanziaria", None), ("deposito cauzionale", None),
    ("risoluzione per mutuo consenso", None), ("contratto di mutuo fondiario", "1813 c.c."),
    ("contratto d'opera", "2222 c.c."), ("incarico professionale all'architetto", "2230 c.c."),
    ("caparra confirmatoria", None), ("mandato di arresto europeo", None), ("fideiussione omnibus", "1936 c.c."),
])
def test_the_type_named_by_the_frame_s_words(words, article):
    got = O.type_named(words)
    assert (got or {}).get("article") == article


def test_contract_type_reads_the_frame_s_institution_then_its_claim(framed):
    got = O.contract_type(_state())
    assert got == {"type": "appalto", "name": "appalto", "article": "1655 c.c.", "read": "contratto di appalto",
                   "field": "istituto"}
    by_claim = O.contract_type(_state(istituto="", articolo="1453 c.c.",
                                      descrizione="risoluzione della compravendita per inadempimento"))
    assert by_claim["article"] == "1470 c.c." and by_claim["field"] == "addebito_o_domanda"     # a civil claim: kept
    assert O.contract_type(_state(istituto="caparra confirmatoria")) is None                  # no type named


def test_never_for_a_penal_frame_nor_without_a_frame(framed):
    assert O.contract_type(_state(rito="penale")) is None
    assert O.contract_type(_state(istituto="compravendita di un'auto", rito="sconosciuto", articolo="640 c.p.")) is None
    framed.delenv("CASE_FRAME")
    assert O.contract_type(_state()) is None


def test_the_defining_article_is_handed_over_after_the_lines(framed):
    state = _state(records={"1662 c.c.": {"grade": 3, "dropped": None}, "1453 c.c.": {"grade": 3, "dropped": None},
                            "1655 c.c.": {"grade": 1, "dropped": "prefiltro"}})
    verified = {"analysis": {"linea_principale": {"articolo": "1662 c.c."}}}
    m = O.material(state, verified)
    assert m["lines"] == ["1662 c.c."] and m["contract_type"] == ["1655 c.c."] and m["grade3"] == ["1453 c.c."]
    assert m["contract_type_of"]["road"] == "contract_type"
    assert O.article_labels(state, verified) == ["1662 c.c.", "1655 c.c.", "1453 c.c."]      # graded 1, dropped: given
    assert O.status_line("1655 c.c.", m, verified, state) == "tipo contrattuale (appalto): l'articolo che lo definisce"
    state["records"]["1655 c.c."] = {"grade": 2, "dropped": None}               # a live record, the step's line
    as_line = O.material(state, {"analysis": {"linea_principale": {"articolo": "1655 c.c."}}})
    assert as_line["lines"] == ["1655 c.c."] and "contract_type" not in as_line
    assert as_line["contract_type_of"]["road"] == "lines"                       # a line keeps its road
    framed.delenv("CASE_FRAME")
    assert "contract_type" not in O.material(state, verified) and "contract_type_of" not in O.material(state, verified)


def test_the_writer_s_message_carries_it_with_its_status_and_its_text_from_the_graph(framed):
    seen = {}

    def call(messages, max_tokens):
        seen["system"], seen["human"] = messages[0].content, messages[1].content
        return "L'appalto (art. 1655 c.c.) lega le parti; l'art. 1662 c.c. consente al committente di fissare un termine."

    asked = []

    def fetch(refs):
        asked.append(list(refs))
        return [{"_article": ("1655", "c.c."), "s": {"plain_text": ART_1655, "titolo_articolo": "Nozione"}}]
    state = _state()
    verified = {"analysis": {"linea_principale": {"articolo": "1662 c.c."}}}
    rows = [{"_article": ("1662", "c.c."), "s": {"plain_text": ART_1662}},
            {"_article": ("1453", "c.c."), "s": {"plain_text": "Nei contratti con prestazioni corrispettive, quando uno "
                                                               "dei contraenti non adempie le sue obbligazioni, l'altro "
                                                               "può a sua scelta chiedere l'adempimento o la risoluzione."}}]
    out = O.write(state, verified, rows, "Caso inventato: lavori di un tetto fermi.", "", call=call, fetch=fetch)
    assert asked == [[("1655", "c.c.")]]                                    # only the type's article read from the graph
    human = seen["human"]
    assert human.index("ARTICOLO: 1662 c.c.") < human.index("ARTICOLO: 1655 c.c. — Nozione") \
        < human.index("ARTICOLO: 1453 c.c.")
    assert "STATO: tipo contrattuale (appalto): l'articolo che lo definisce\n" + ART_1655 in human
    assert seen["system"] == O.SYSTEM and O.CONTRACT_TYPE_RULE in seen["system"]
    assert out["articles"] == ["1662 c.c.", "1655 c.c.", "1453 c.c."] and out["material"]["contract_type"] == ["1655 c.c."]
