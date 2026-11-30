"""v79.19.21, on v79.19.20: (1) the institution survives its check -- case_frame keeps an institution whose quote is
in the text, its legal name never read against the facts; a quote shortened with «…» is found when every part is;
logged frame_istituto; (2) the family gate stops admitting on a signal word -- a special law's rows pass only by the
frame's verified matter, a first-read institution the register maps to its family, or the rulings map; logged
family_gate «admitted_by» and «refused_signal_only»; (3) every \\d+ of nodes/retrieval.py is \\d+(?!\\d). Synthetic
fixtures only (invented names and facts); no model, no graph, no database.
"""

import os
import re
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

from src.rag import case_frame as cf, family_gate as F, interactive_flow as flow  # noqa: E402

# --- 1. the institution survives its check ----------------------------------------------------------------------------

SALE = ("Il signor Rocco Ferri ha venduto alla signora Ada Neri un'auto usata per 9.000 euro. La signora Neri paga con "
        "bonifico dal suo conto corrente il 3 marzo. Dopo una settimana il motore si rompe e il meccanico accerta che il "
        "difetto esisteva già al momento della consegna. Che tutela ha l'acquirente?")


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(cf, "_log", lambda event, data: got.append((event, data)))
    return got


def test_an_institution_whose_quote_is_in_the_text_is_kept_its_name_absent(events):
    """«garanzia per i vizi della cosa venduta» is no word of the buyer's text: the quoted sentence grounds it."""
    raw = {"istituto": {"testo": "garanzia per i vizi della cosa venduta",
                        "frase": "«il difetto esisteva già al momento della consegna»"}}
    res = cf.verify(raw, SALE)
    assert res["frame"]["istituto"]["testo"] == "garanzia per i vizi della cosa venduta"
    assert "istituto" not in res["unverified"]
    assert ("frame_istituto", {"istituto": "garanzia per i vizi della cosa venduta", "outcome": "kept",
                               "reason": "citazione nel testo"}) in events


def test_a_quote_shortened_with_an_ellipsis_passes_when_every_part_is_in_the_text(events):
    ok, quoted, why = cf.quote_check(SALE, "«Dopo una settimana … il difetto esisteva già»")
    assert ok and why == "" and quoted == ["Dopo una settimana … il difetto esisteva già"]
    assert cf.quote_check(SALE, "«la signora Neri paga [...] il 3 marzo»")[0]
    assert cf.shortened_parts("«il motore si rompe ... al momento della consegna»") == [
        "il motore si rompe", "al momento della consegna"]
    # a part that is not in the text fails the whole quote; no ellipsis: the quote as before
    assert not cf.quote_check(SALE, "«Dopo una settimana … il venditore ha rimborsato»")[0]
    assert not cf.quote_check(SALE, "«Dopo una settimana il difetto esisteva già»")[0]
    raw = {"istituto": {"testo": "garanzia per i vizi", "frase": "«il motore si rompe … momento della consegna»"}}
    res = cf.verify(raw, SALE)
    assert res["frame"]["istituto"]["testo"] == "garanzia per i vizi"
    assert ("frame_istituto", {"istituto": "garanzia per i vizi", "outcome": "kept",
                               "reason": "citazione abbreviata nel testo"}) in events


def test_an_institution_with_no_valid_quote_is_dropped_as_before(events):
    for frase in ("«il venditore conosceva il difetto e lo ha taciuto»", ""):
        res = cf.verify({"istituto": {"testo": "dolo del venditore", "frase": frase}}, SALE)
        assert res["frame"]["istituto"] is None and res["unverified"]["istituto"]
    reasons = [d["reason"] for e, d in events if e == "frame_istituto"]
    assert [d["outcome"] for e, d in events if e == "frame_istituto"] == ["dropped", "dropped"]
    assert reasons[0].startswith("citazione non nel testo") and reasons[1] == "senza citazione"
    res = cf.verify({"istituto": {"testo": "", "frase": "«il motore si rompe»"}}, SALE)
    assert res["frame"]["istituto"] is None


def test_the_name_is_no_longer_read_against_the_text():
    import inspect
    assert "ungrounded(testo" not in inspect.getsource(cf._verify_istituto)


# --- 2. the family gate stops admitting on a signal word ----------------------------------------------------------------

PAYMENTS = "Servizi di Pagamento 2026"          # d.lgs. 11/2010, family «bancario» (data/special_laws.json)
SANCTIONS = "Depenalizzazione e Sanzioni Amministrative 2026"    # L. 689/1981, family «penale»


def row(number, doc, **tags):
    return {"_article": (number, doc), "d": {"name": doc}, "s": {"name": f"{number}.0.0"}, **tags}


def run_gate(case, institutions=(), matter="", rows=()):
    mapped = F.mapped_laws(rows)
    ctx = F.context(case, case, list(institutions), frame_matter=matter,
                    case_families=flow.case_families(None, matter), mapped=mapped)
    kept, dropped, admitted = F.gate(list(rows), ctx, set(), "retrieval")
    return kept, dropped, admitted, ctx


def test_the_payment_decree_never_passes_a_sale_on_its_signal_word():
    """The PM-type case: a sale whose buyer «paga con bonifico dal suo conto corrente» -- the decree's signal is in the
    words, but the matter is civile, no institution maps to «bancario», the rulings map points elsewhere."""
    rows = [row("12", PAYMENTS), row("1490", "c.c.")]
    kept, dropped, admitted, ctx = run_gate(SALE, [{"name": "vendita", "rubricated": "Della vendita",
                                                    "claim": "paga con bonifico"}], "civile", rows)
    assert ctx["signals"]["dlgs_11_2010"]            # the signal is there, advisory
    assert [r["_article"] for r in kept] == [("1490", "c.c.")]
    assert dropped == [{"article": f"12 {PAYMENTS}", "doc": PAYMENTS, "family": "bancario", "source": "retrieval",
                        "why": F.SIGNAL_ONLY_WHY, "signal_only": dropped[0]["signal_only"]}]
    assert dropped[0]["signal_only"]
    assert not F.admissions(admitted)


def test_a_special_law_outside_the_matter_is_refused_with_its_signal_and_admitted_with_the_matter():
    case = ("La società Tasso S.r.l. ha ricevuto un verbale di accertamento con una sanzione amministrativa per la "
            "pubblicità sul furgone. Assisto la società. Come si contesta?")
    rows = [row("22", SANCTIONS)]
    kept, dropped, _, _ = run_gate(case, matter="civile", rows=rows)
    assert not kept and dropped[0]["why"] == F.SIGNAL_ONLY_WHY and "verbale di accertamento" in dropped[0]["signal_only"]
    kept, dropped, admitted, _ = run_gate(case, matter="penale", rows=rows)
    assert kept == rows and not dropped
    assert F.admissions(admitted) == [{"law": "depenalizzazione_689_1981", "doc": SANCTIONS, "family": "penale",
                                       "admitted_by": "matter", "by": "materia del quadro: penale"}]


def test_a_registered_institution_or_the_rulings_map_admits_the_law():
    inst = [{"name": "servizi di pagamento", "rubricated": "", "claim": "un bonifico non autorizzato"}]
    kept, dropped, admitted, ctx = run_gate(SALE, inst, "civile", [row("12", PAYMENTS)])
    assert ctx["institution_laws"] == {"dlgs_11_2010": "servizi di pagamento"}     # v79.19.22 (item 0): by law
    assert len(kept) == 1 and not dropped
    assert F.admissions(admitted)[0]["admitted_by"] == "institution"
    kept, dropped, admitted, ctx = run_gate(SALE, (), "civile", [row("12", PAYMENTS), row("10", PAYMENTS, _map=True)])
    assert ctx["mapped_laws"] == ["dlgs_11_2010"] and len(kept) == 2 and not dropped
    assert F.admissions(admitted)[0]["admitted_by"] == "rulings"
    # the special-law gate's door takes the same admissions; a signal alone opens nothing there
    assert F.registered_by(row("12", PAYMENTS), ctx) == F.RULINGS_RULE
    assert F.registered_by(row("12", PAYMENTS), run_gate(SALE, (), "civile")[3]) == ""


def test_the_case_families_of_the_signals_admit_nothing_and_the_answer_carries_the_admissions():
    ctx = F.context(SALE, SALE, [], frame_matter="civile", case_families=["procedura civile", "bancario"])
    assert ctx["frame_families"] == ["procedura civile"] and ctx["case_families"] == ["bancario"]
    assert not F.decide(PAYMENTS, PAYMENTS, ctx, number="12")["ok"]
    carried = {**ctx, "admitted_by": [{"law": "dlgs_11_2010", "doc": PAYMENTS, "family": "bancario",
                                       "admitted_by": "rulings", "by": F.RULINGS_RULE}]}
    assert F.label_admitted(f"12 {PAYMENTS}", carried) == (True, "bancario", F.RULINGS_RULE)
    assert not F.label_admitted(f"12 {PAYMENTS}", ctx)[0]


def test_round_one_logs_the_admissions_and_the_rows_refused_by_signal_only():
    src = Path(flow.__file__).read_text(encoding="utf-8")
    assert 'fam["admitted_by"] = family_gate.admissions(fam["admitted"])' in src
    assert 'fam["refused_signal_only"]' in src and "mapped=mapped" in src
    from src.rag import lawyer_method
    assert '"family_admitted"' in Path(lawyer_method.__file__).read_text(encoding="utf-8")


# --- 3. every \d+ of nodes/retrieval.py is \d+(?!\d) ------------------------------------------------------------------

def test_every_number_in_retrieval_is_taken_whole():
    from src.rag.nodes import retrieval as RT
    code = [line for line in Path(RT.__file__).read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")]
    bare = [line for line in code if re.search(r"\\d[+*](?!\(\?!\\d\))", line)]
    assert bare == []
    assert RT._CROSS_REF_NUM.findall("articoli 581, 582-bis e 59sono") == [("581", ""), ("582", "bis")]
    assert RT._NAMES_AN_ARTICLE.search("si veda l'art. 2043") and not RT._NAMES_AN_ARTICLE.search("nessun articolo")
