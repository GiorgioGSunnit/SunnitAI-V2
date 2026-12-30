"""79.19.40.8 (Flav, 9 Dec) -- (B1) the year a document was loaded never reaches a citation («d.lgs. 2026 L. 241/1990»),
the new laws' names and entries, law_label's kinds; (B2) a citation's code when two codes are cited close together, and
the linker's two read-only counts; (B4) the first request after a restart waits for the IDF counts, logged.
Synthetic fixtures only; no model, no graph.
"""

import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from src.rag import article_codes  # noqa: E402
from src.rag import corpus_laws as C  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import issue_spotting  # noqa: E402
from src.rag import vote_pool as V  # noqa: E402

_spec = importlib.util.spec_from_file_location("link_ruling_citations", ROOT / "scripts" / "link_ruling_citations.py")
lrc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lrc)

from exp_ruling_links import cited_articles  # noqa: E402  (scripts/ is on sys.path once lrc is loaded)

NEW_LAWS = {
    "d.P.R. 131/1986": "D.P.R. 131/1986 - Testo unico dell'imposta di registro",
    "d.lgs. 152/2006": "D.Lgs. 152/2006 - Norme in materia ambientale",
    "L. 184/1983": "L. 184/1983 - Diritto del minore ad una famiglia",
    "d.P.R. 327/2001": "D.P.R. 327/2001 - Testo unico sulle espropriazioni per pubblica utilità",
    "d.lgs. 33/2013": "D.Lgs. 33/2013 - Accesso civico, pubblicità e trasparenza",
    "d.P.R. 335/1982": "D.P.R. 335/1982 - Ordinamento del personale della Polizia di Stato",
    "d.lgs. 346/1990": "D.Lgs. 346/1990 - Testo unico dell'imposta sulle successioni e donazioni",
    "d.P.R. 445/2000": "D.P.R. 445/2000 - Testo unico sulla documentazione amministrativa",
    "L. 47/1948": "L. 47/1948 - Disposizioni sulla stampa",
    "d.P.R. 487/1994": "D.P.R. 487/1994 - Accesso agli impieghi nelle pubbliche amministrazioni",
    "d.lgs. 95/2017": "D.Lgs. 95/2017 - Revisione dei ruoli delle Forze di polizia",
    "d.m. 198/2003": "D.M. 198/2003 - Requisiti di idoneità per la Polizia di Stato",
    "d.m. 129/2005": "D.M. 129/2005 - Concorsi per l'accesso ai ruoli della Polizia di Stato",
}


@pytest.fixture
def names():
    """The names cache as the app warms it: mapped names plus two unmapped ones ending with their loading year."""
    before = dict(C._NAMES)
    C.set_names(["Legge sul Procedimento Amministrativo 2026", "Codice della Privacy 2026", "Codice degli Appalti 2026",
                 "Circolare n. 285 del 17 dicembre 2013", "Legge fallimentare EDIZIONE 2023"] + list(NEW_LAWS.values()))
    yield
    C._NAMES.clear()
    C._NAMES.update(before)


# --- B1: the year of loading never reaches a citation --------------------------------------------------------------------

def test_the_defect_seen_an_act_with_the_loading_year_before_the_bracketed_title(names):
    log = []
    out = C.cite_titles("Ai sensi dell'art. 3 d.lgs. 2026 (Legge sul Procedimento Amministrativo) il provvedimento ...",
                        log)
    assert out == "Ai sensi dell'art. 3 L. 241/1990 il provvedimento ..."
    assert "2026" not in out and any(x.get("kind") == "act_year" for x in log)


@pytest.mark.parametrize("text, want", [
    ("art. 3 della legge 2026 (L. 241/1990)", "art. 3 della L. 241/1990"),
    ("art. 21-nonies L. 241/1990 2026, comma 1", "art. 21-nonies L. 241/1990, comma 1"),
    ("art. 3 d.lgs. 2026 (Codice della Privacy)", "art. 3 (Codice della Privacy)"),
    ("l'art. 2 Codice della Privacy 2026", "l'art. 2 Codice della Privacy"),
    ("art. 80 Codice degli Appalti 2026", "art. 80 d.lgs. 36/2023"),      # 79.19.40.83 (2b): the law is in the table
    ("la Circolare n. 285 del 17 dicembre 2013", "la Circolare n. 285 del 17 dicembre 2013"),
    ("il d.lgs. 241/1990, nel 2026 (cfr.)", "il d.lgs. 241/1990, nel 2026 (cfr.)"),
    ("nel 2026 (anno corrente)", "nel 2026 (anno corrente)"),
    ("art. 6 L. 47/1948 - Disposizioni sulla stampa", "art. 6 L. 47/1948"),
    ("art. 6 D.P.R. 445/2000 - Testo unico sulla documentazione amministrativa", "art. 6 d.P.R. 445/2000"),
])
def test_no_loading_year_in_a_citation_and_a_date_s_year_kept(names, text, want):
    assert C.cite_titles(text) == want


@pytest.mark.parametrize("name, bare", [
    ("Codice degli Appalti 2026", "Codice degli Appalti"), ("Legge fallimentare EDIZIONE 2023", "Legge fallimentare"),
    ("Circolare n. 285 del 17 dicembre 2013", "Circolare n. 285 del 17 dicembre 2013"),
    ("Disposizioni di vigilanza – luglio 2016", "Disposizioni di vigilanza – luglio 2016"),
    ("2026", "2026"), ("Regolamento (UE) 2016/679", "Regolamento (UE) 2016/679"),
])
def test_without_edition(name, bare):
    assert C.without_edition(name) == bare


@pytest.mark.parametrize("name, label", [
    ("Legge cambiaria (R.D. 1669/1933) 2026", "r.d. 1669/1933"),
    ("Legge sull'assegno R.D. 1736/1933 2026", "r.d. 1736/1933"),
    ("CPI (D.Lgs. 30/2005) 2026", "d.lgs. 30/2005"),
    ("Legge sull'usura L. 108/1996 2026", "l. 108/1996"),
    ("D.M. 198/2003 - Requisiti di idoneità per la Polizia di Stato", "d.m. 198/2003"),
    ("Codice del Turismo 2026", "(Codice del Turismo)"),
    ("Circolare n. 285 del 17 dicembre 2013", "(Circolare n. 285 del 17 dicembre 2013)"),
])
def test_law_label_kind_next_to_the_number_and_never_the_loading_year(name, label):
    assert article_codes.law_label(name) == label


def test_the_new_laws_names_map_to_their_citation_and_resolve(names):
    docs = [{"name": n, "id": k} for k, n in NEW_LAWS.items()]
    for key, name in NEW_LAWS.items():
        assert C.law_of_name(name) == key, name
        assert C.citation_of(name), name
        number = key.split()[-1]
        found = issue_spotting.resolve_code(key, docs)
        assert found and found["name"] == name, (key, number)
        assert "20" + "26" not in name                      # no loading year in the names
    assert issue_spotting.resolve_code("codice dell'ambiente", docs)["name"] == NEW_LAWS["d.lgs. 152/2006"]
    assert issue_spotting.resolve_code("legge sulla stampa", docs)["name"] == NEW_LAWS["L. 47/1948"]
    assert C.aliases_of(NEW_LAWS["d.lgs. 33/2013"]) and C.aliases_of("Nessuna legge") == []


def test_the_new_laws_entries_are_complete():
    laws = json.loads((ROOT / "data" / "corpus_expected.json").read_text(encoding="utf-8"))["laws"]
    for key, name in NEW_LAWS.items():
        entry = laws[key]
        assert entry["archive_names"] == [name]
        assert str(entry["number"]) == key.split()[-1].split("/")[0] and str(entry["year"]) == key.split("/")[-1]


def test_a_follow_up_turn_cites_titles_as_the_opinion_does(names, monkeypatch):
    from src.rag import followup
    monkeypatch.setattr(followup, "turn", lambda message, state, **k: {
        "answer": "L'art. 3 d.lgs. 2026 (Legge sul Procedimento Amministrativo) impone la motivazione."})
    monkeypatch.setattr(flow, "touch", lambda state, what: None)
    monkeypatch.setattr(flow, "interaction", lambda state, n, kinds: {"state": flow.ANSWERED})
    monkeypatch.setattr(flow, "article_citations", lambda st, text: [])
    logged = []
    monkeypatch.setattr(flow, "_log", lambda kind, data: logged.append((kind, data)))
    got = flow.followup_turn("e la motivazione?", {}, 0.0)
    assert got["answer"].startswith("L'art. 3 L. 241/1990 impone la motivazione.")
    assert any(k == "titles_cited" and d["where"] == "followup" for k, d in logged)


# --- B2: the code of a citation when two codes are cited close together -------------------------------------------------

@pytest.mark.parametrize("text, cited", [
    ("ai sensi dell'art. 131-bis, comma 1, e 129 cod. proc. pen.", ["129 c.p.p."]),
    ("l'art. 2697, comma 1, e 115 c.p.c.", ["115 c.p.c."]),
    ("gli artt. 2697, comma 1, e 2729 c.c.", ["2697 c.c.", "2729 c.c."]),
    ("l'art. 125, commi 1, e 3, c.p.p.", ["125 c.p.p."]),
    ("l'art. 416-bis c.p. e l'art. 51, comma 3-bis, c.p.p.", ["416-bis c.p.", "51 c.p.p."]),
])
def test_an_article_never_takes_the_next_article_s_code(text, cited):
    assert cited_articles(text) == cited


class _Codes(lrc.Codes):
    """Codes without a graph: c.p. holds 131-bis, 416-bis, 322-ter; c.p.p. holds 599-bis, 545-bis, 415-bis, 129;
    c.c. holds 2697; c.p.c. 115."""

    def __init__(self):
        def doc(numbers, tag):
            return [(tag, tag, {f"{n}.0.0": f"{tag}{n}" for n in numbers})]
        self.docs = {"c.p.": doc(("131-bis", "416-bis", "322-ter"), "cp"),
                     "c.p.p.": doc(("599-bis", "545-bis", "415-bis", "129"), "cpp"),
                     "c.c.": doc(("2697",), "cc"), "c.p.c.": doc(("115",), "cpc")}


def test_the_unresolved_citations_that_resolve_in_the_sibling_code():
    rows = [{"citation": "131-bis c.p.p.", "section": "s1", "reason": "article_not_in_code"},
            {"citation": "599-bis c.p.", "section": "s2", "reason": "article_not_in_code"},
            {"citation": "2697 c.p.c.", "section": "s3", "reason": "article_not_in_code"},
            {"citation": "9999 c.p.", "section": "s4", "reason": "article_not_in_code"},
            {"citation": "12 Cost.", "section": "s5", "reason": "code_not_on_be2"}]
    texts = {"s1": "ai sensi dell'art. 131-bis, comma 1, e 129 cod. proc. pen.",
             "s2": "l'art. 599-bis c.p.p.", "s3": "l'art. 2697 c.c. e l'art. 115 c.p.c."}
    got = lrc.sibling_counts(rows, _Codes(), texts)
    assert got["unresolved"] == 5 and got["in_sibling"] == 3
    assert got["pairs"] == {"c.p.p.->c.p.": 1, "c.p.->c.p.p.": 1, "c.p.c.->c.c.": 1}
    assert got["no_longer_given"] == 3 and got["now_sibling"] == 2        # 131-bis: now unlinked, not guessed
    assert lrc.sibling_counts(rows, _Codes())["no_longer_given"] == 0      # no texts: not checked


def test_the_links_to_the_same_number_in_the_wrong_code():
    text = "l'art. 2697 c.c. e l'art. 115 c.p.c."
    got = lrc.wrong_code_edges(text, [("2697", "c.p.c."), ("115", "c.p.c."), ("41", "c.p.")])
    assert got == {"wrong_code": [("2697", "c.p.c.", "c.c.")], "gone": [("41", "c.p.")]}
    assert lrc.sample_ids(["c", "a", "b", "d", "e"], 2) == ["a", "c", "e"]


def test_the_counts_are_read_only():
    for argv in (["--count-sibling", "x.jsonl", "--write"], ["--count-wrong-code", "--write"],
                 ["--count-wrong-code", "--undo"]):
        with pytest.raises(SystemExit) as exc:
            lrc.main(argv)
        assert "read-only" in str(exc.value)
    assert "--count-sibling" in lrc.__doc__ and "--count-wrong-code" in lrc.__doc__


# --- B4: the first request after a restart waits for the IDF counts -----------------------------------------------------

@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(V, "_file_cache", {"key": None, "table": None})
    monkeypatch.setattr(V, "_computed", {"table": None, "started": False})
    monkeypatch.setattr(V, "_counted", threading.Event())
    monkeypatch.delenv(V.IDF_FILE_ENV, raising=False)
    events = []
    monkeypatch.setattr(V, "vlog", lambda kind, data, **k: events.append((kind, data)))
    return monkeypatch, events


def test_the_first_request_waits_for_the_count_and_logs_it(fresh, caplog):
    monkeypatch, events = fresh

    def count(driver, database):
        time.sleep(0.2)
        V._computed["table"] = ({("2043", "c.c."): 1.5}, 2.0)
        V._counted.set()
    monkeypatch.setattr(V, "_count", count)
    with caplog.at_level("WARNING", logger=V.logger.name):
        table = V.idf_table("driver", "db")
    assert table == ({("2043", "c.c."): 1.5}, 2.0)
    assert [k for k, _ in events] == ["vote_pool_idf_wait"] and events[0][1]["ready"] is True
    assert "waited" in caplog.text
    events.clear()
    assert V.idf_table("driver", "db") == table and events == []          # ready: no wait, no log


def test_the_warm_up_s_count_in_progress_is_waited_for_not_started_again(fresh):
    monkeypatch, events = fresh
    V._computed["started"] = True                                         # the boot's warm-up is counting
    starts = []
    monkeypatch.setattr(V, "_count", lambda d, db: starts.append(1))

    def finish():
        time.sleep(0.1)
        V._computed["table"] = ({}, 1.0)
        V._counted.set()
    threading.Thread(target=finish).start()
    assert V.idf_table("driver", "db") == ({}, 1.0) and starts == []


def test_a_failed_count_or_a_wait_run_out_is_logged_never_silent(fresh, caplog):
    monkeypatch, events = fresh

    def failed(driver, database):
        V._counted.set()                                                  # _count's finally, the table still None
    monkeypatch.setattr(V, "_count", failed)
    with caplog.at_level("WARNING", logger=V.logger.name):
        assert V.idf_table("driver", "db") is None
    assert events[-1] == ("vote_pool_idf_missing", {"waited_s": events[-1][1]["waited_s"], "why": "count failed"})
    assert "not ready" in caplog.text
    monkeypatch.setattr(V, "_counted", threading.Event())
    monkeypatch.setenv(V.IDF_WAIT_ENV, "0.05")
    assert V.idf_table("driver", "db") is None and events[-1][1]["why"] == "wait ran out"


def test_the_count_sets_the_event_whatever_happens(fresh):
    class Broken:
        def session(self, **k):
            raise RuntimeError("no graph")
    V._count(Broken(), "db")
    assert V._counted.is_set() and V._computed["table"] is None


def test_vicies_semel_bis_ter_written_as_one_word():
    # 10 Dec 2026 (A3): D.Lgs. 152/2006 prints «29-viciessemel», «237-viciesbis"; the BE table has the same spellings
    from src.rag.article_suffix import normalize_number
    assert normalize_number("29-viciessemel") == "29-unvicies"
    assert normalize_number("237-viciesbis") == "237-duovicies"
    assert normalize_number("1-viciester") == "1-tervicies"
    assert normalize_number("29-vicies") == "29-vicies"
    assert normalize_number("29-duodevicies") == "29-octiesdecies" and normalize_number("98-undetricies") == "98-novenvicies"
    assert normalize_number("98-vicies quater") == "98-quattuorvicies" and normalize_number("98-sedecies") == "98-sexiesdecies"
