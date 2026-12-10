"""79.19.40.7 (Flav, 9 Dec) -- (1) an article with no section of its plain name: «N.0.0», else its «N_k» pieces joined
(article_lookup_fallback); (2) the similar rulings one slot per ruling before the cut, the article searches one row per
article before theirs; (3) the rulings under a line: those of the case's similarity map first, never one the article is
not linked to; (4) FIT_VETO_HYPOTHESES false: the other side's section, its own call beside the writer's; (5)
scripts/corpus_health.py, read-only. Synthetic fixtures only; no model, no graph.
"""

import importlib.util
import json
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

from src.rag import article_text as A  # noqa: E402
from src.rag import defensive_generation as dg  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag import rulings  # noqa: E402
from src.rag import verbose_logger  # noqa: E402
from src.rag import vote_pool as V  # noqa: E402
from src.rag.applicability import NO, STATE_VERIFIED  # noqa: E402

_spec = importlib.util.spec_from_file_location("corpus_health", ROOT / "scripts" / "corpus_health.py")
health = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(health)


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, duration_ms=None: got.append((event, data)))
    return got


def _row(name, text, doc="D1"):
    return {"d": {"id": doc, "name": "Legge di prova 2026"}, "s": {"name": name, "plain_text": text}}


# --- (1) the article lookup --------------------------------------------------------------------------------------------

def test_a_plain_section_is_read_as_before_and_nothing_is_logged(events):
    rows = A.article_rows("7", [_row("7", "Il testo intero dell'articolo sette di prova."),
                                _row("7_2", "Un pezzo dell'articolo sette.")])
    assert [r["s"]["name"] for r in rows] == ["7"] and "intero" in rows[0]["s"]["plain_text"]
    assert not [e for e in events if e[0] == "article_lookup_fallback"]


def test_no_plain_section_the_zero_section_is_used_and_logged(events):
    rows = A.article_rows("7", [_row("7.0.0", "L'articolo sette di prova, per intero."),
                                _row("7_2", "Un pezzo che non serve.")])
    assert rows and rows[0]["s"]["name"] == "7.0.0" and "per intero" in rows[0]["s"]["plain_text"]
    assert ("article_lookup_fallback", {"article": "7", "how": "zero", "sections": ["7.0.0"]}) in events


def test_only_pieces_they_are_joined_in_order_as_the_article_text(events):
    rows = A.article_rows("36", [_row("36_10", "Terzo pezzo di prova."), _row("36_2", "Primo pezzo di prova."),
                                 _row("36_3", "Secondo pezzo di prova."), _row("36_3_1", "Secondo pezzo"),
                                 _row("361", "Un altro articolo."), _row("36-bis_2", "Un articolo bis.")])
    assert len(rows) == 1 and rows[0]["s"]["name"] == "36_2"
    assert rows[0]["s"]["plain_text"] == "Primo pezzo di prova.\nSecondo pezzo di prova.\nTerzo pezzo di prova."
    fallback = [d for e, d in events if e == "article_lookup_fallback"]
    assert fallback == [{"article": "36", "how": "pieces", "sections": ["36_2", "36_3", "36_10"]}]


def test_no_section_of_the_article_still_nothing(events):
    assert A.article_rows("36", [_row("361", "Un altro articolo."), _row("36-bis_2", "Un articolo bis.")]) == []
    assert not events


def test_the_fetch_finds_an_article_made_only_of_pieces(events):
    class S:
        def run(self, query, **kw):
            rows = [{"doc": it["doc"], "num": it["num"], "d": {"id": it["doc"]}, "s": {"name": n, "plain_text": t}}
                    for it in kw["items"] if it["num"] == "97"
                    for n, t in (("97_3", "Il buon andamento."), ("97_2", "Gli uffici di prova assicurano."))]

            class R:
                def data(self_inner):
                    return rows
            return R()
    got = A.fetch_many(S(), [("D1", "97"), ("D1", "98")])
    assert [r["s"]["plain_text"] for r in got[("D1", "97")]] == ["Gli uffici di prova assicurano.\nIl buon andamento."]
    assert got[("D1", "98")] == []          # was: «97» not in the corpus
    assert [d["how"] for e, d in events if e == "article_lookup_fallback"] == ["pieces"]


# --- (2) one slot per ruling, one row per article ----------------------------------------------------------------------

def test_sections_collapse_to_their_ruling_before_the_cut():
    rows = [{"doc_id": "R1", "score": 0.9}, {"doc_id": "R1", "score": 0.8}, {"doc_id": "R1", "score": 0.7},
            {"doc_id": "R2", "score": 0.6}, {"doc_id": "R1", "score": 0.5}, {"doc_id": "R3", "score": 0.4},
            {"doc_id": "R4", "score": 0.3}]
    kept, counts = V.one_per_ruling(rows, 3)
    assert [r["doc_id"] for r in kept] == ["R1", "R2", "R3"] and kept[0]["score"] == 0.9
    assert counts == {"before": 1, "after": 3, "sections": 7}       # the old cut: 3 sections, all of R1


def test_similar_rulings_asks_for_sections_and_returns_k_rulings_with_counts(monkeypatch):
    from src.rag import ai_chat

    class Emb:
        def embed_query(self, text):
            return [0.0, 1.0]
    monkeypatch.setattr(ai_chat, "embedding_model", Emb())
    asked = []

    class S:
        def run(self, query, **kw):
            asked.append((query, kw))
            rows = [{"doc_id": f"R{i // 3}", "score": 1 - i / 100} for i in range(kw["fetch"])]

            class R:
                def data(self_inner):
                    return rows
            return R()
    vector, fulltext = V._similar_rulings(S(), "Un caso di prova con parole.", "idx", 4)
    assert [r["doc_id"] for r in vector] == ["R0", "R1", "R2", "R3"] and len(fulltext) == 4
    assert all("LIMIT" not in q for q, _ in asked) and asked[0][1]["fetch"] == 4 * V._OVERFETCH
    assert V.distinct_counts(vector, fulltext)["vector"] == {"before": 2, "after": 4, "sections": 20}


def test_the_article_searches_count_articles_not_their_duplicate_sections():
    rows = [{"name": "97", "doc_name": "Cost", "score": 0.9}, {"name": "97.0.0", "doc_name": "Cost", "score": 0.8},
            {"name": "97.1.0", "doc_name": "Cost", "score": 0.7}, {"name": "98", "doc_name": "Cost", "score": 0.6},
            {"name": "97", "doc_name": "Altra", "score": 0.5}, {"name": "99", "doc_name": "Cost", "score": 0.4}]
    kept, collapsed = dg.one_per_article(rows, 3)
    assert [(r["doc_name"], r["name"]) for r in kept] == [("Cost", "97"), ("Cost", "98"), ("Altra", "97")]
    assert collapsed == 2 and dg.one_per_article(rows)[0][-1]["name"] == "99"


# --- (3) the rulings under a line ---------------------------------------------------------------------------------------

def test_the_similarity_map_is_read_from_the_analysis():
    assert flow.similar_rulings({"analysis": {V.SIMILAR_KEY: ["R2", 7]}}) == ["R2", "7"]
    assert flow.similar_rulings({}) == [] and flow.similar_rulings(None) == []


def test_a_ruling_of_the_similarity_map_comes_first_and_only_linked_ones_are_shown():
    import test_v78 as T
    rows = [T._ruling(1, when="2025-06-01"), T._ruling(3, section="U0", when="2025-01-01"),
            T._ruling(4, when="2025-09-01"), T._ruling(5, when="2025-03-01")]
    session = T.Session({("CP", "584"): rows}, {f"S{i}": T.TEXT for i in range(1, 6)})
    base = rulings.build(T._ctx(), T.ROWS, session, call=T._call(T._all_for(5, pertinenza=1)))
    assert base["kept"][0]["id"] == "R3"                                  # Sezioni Unite first, as before
    ctx = dict(T._ctx(), similar_rulings=["R5", "R99"])                  # R99: in the map, not linked to 584
    record = rulings.build(ctx, T.ROWS, session, call=T._call(T._all_for(5, pertinenza=1)))
    order = [r["id"] for r in record["kept"]]
    assert order[0] == "R5" and record["kept"][0]["in_map"] and "R99" not in order
    art = record["log"]["articles"]["584 c.p."]
    assert art["in_map"] == 1 and art["kept_in_map"] == 1 and record["log"]["similar_rulings"] == 2


def test_the_writer_rulings_carry_the_similarity_map(monkeypatch):
    monkeypatch.setattr(rulings, "enabled", lambda: True)
    seen = {}

    def build(ctx, rows):
        seen.update(ctx)
        return {"kept": [], "orientations": [], "landmarks": {}, "log": {}}
    state = {"records": {"640 c.p.": {"grade": 3}}, "analysis": {V.SIMILAR_KEY: ["R1", "R2"]}}
    flow.writer_rulings(state, {}, [], "Caso.", labels=["640 c.p."], build=build, call=lambda m, t: "{}")
    assert seen["similar_rulings"] == ["R1", "R2"]


# --- (4) the other side's section ---------------------------------------------------------------------------------------

TEXTS = {"640 c.p.": "Chiunque, con artifizi o raggiri, inducendo taluno in errore, procura a sé o ad altri un ingiusto "
                     "profitto con altrui danno, è punito.",
         "646 c.p.": "Chiunque, per procurare a sé o ad altri un ingiusto profitto, si appropria il denaro o la cosa "
                     "mobile altrui di cui abbia, a qualsiasi titolo, il possesso, è punito."}
VERIFIED = {"analysis": {"linea_principale": {"articolo": "640 c.p."}}}


def _rows(*labels):
    return [{"_article": tuple(x.split(" ", 1)), "s": {"plain_text": TEXTS[x]}} for x in labels]


def _hyp_state():
    return {"records": {"640 c.p.": {"grade": 3, "rubrica": "Truffa"},
                        "646 c.p.": {"grade": 2, "rubrica": "Appropriazione indebita"}},
            "applicability": {"verdicts": {"646 c.p.": {"fit": NO, "state": STATE_VERIFIED}}},
            "read": {"hypotheses": [{"line": "controparte", "institutions": ["appropriazione indebita"]}]}}


def _two_calls():
    seen = []
    other_system = O.other_side_data()["system"]

    def call(messages, max_tokens):
        seen.append((messages[0].content, messages[-1].content, max_tokens))
        if messages[0].content == other_system:
            return ("Art. 646 c.p.: la controparte sosterrebbe un possesso del denaro; sui fatti non regge, perché "
                    "il denaro fu consegnato per l'inganno. Si veda anche l'art. 999 c.p.")
        return "Si applica l'art. 640 c.p. ai fatti."
    return seen, call


def test_on_by_default_one_call_and_no_section(monkeypatch):
    monkeypatch.delenv("FIT_VETO_HYPOTHESES", raising=False)
    seen, call = _two_calls()
    out = O.write(_hyp_state(), VERIFIED, _rows("640 c.p.", "646 c.p."), "Caso di prova.", "", call=call)
    assert len(seen) == 1 and "other_side" not in out
    assert O.other_side_data()["title"] not in out["text"]


def test_off_the_section_is_its_own_call_and_the_writer_input_is_unchanged(monkeypatch, events):
    monkeypatch.delenv("FIT_VETO_HYPOTHESES", raising=False)
    on_seen, on_call = _two_calls()
    O.write(_hyp_state(), VERIFIED, _rows("640 c.p.", "646 c.p."), "Caso di prova.", "", call=on_call)
    monkeypatch.setenv("FIT_VETO_HYPOTHESES", "false")
    seen, call = _two_calls()
    out = O.write(_hyp_state(), VERIFIED, _rows("640 c.p.", "646 c.p."), "Caso di prova.", "", call=call)
    d = O.other_side_data()
    writer = [x for x in seen if x[0] != d["system"]]
    other = [x for x in seen if x[0] == d["system"]]
    assert len(writer) == 1 and len(other) == 1
    assert writer[0][:2] == on_seen[0][:2]                       # the writer's message is the switch-on one
    assert TEXTS["646 c.p."] not in writer[0][1]
    assert TEXTS["646 c.p."] in other[0][1] and TEXTS["640 c.p."] not in other[0][1]   # only the «no» articles
    assert "Caso di prova." in other[0][1] and d["task"] in other[0][1] and other[0][2] == d["max_tokens"]
    assert d["why_controparte"] in other[0][1]
    # the section, after the opinion, under its title; the checks ran on it (an article not given is taken out)
    head, _, section = out["text"].partition(f"\n\n**{d['title']}**\n\n")
    assert head.startswith("Si applica l'art. 640 c.p.") and "646 c.p." in section and "999" not in section
    assert out["other_side"]["articles"] == ["646 c.p."] and out["other_side"]["checks"]
    logged = [x for e, x in events if e == "other_side_section"]
    assert logged and logged[0]["articles"] == ["646 c.p."] and "seconds" in logged[0]


def test_off_any_gate_a_hypothesis_article_with_a_fit_no_is_listed_but_never_a_line(monkeypatch):
    # the server rerun: 52 c.p. (the counterparty's) graded below the writer's gates and judged «no» was never listed
    monkeypatch.setenv("FIT_VETO_HYPOTHESES", "false")
    s = _hyp_state()
    s["records"]["52 c.p."] = {"grade": 1, "rubrica": "Difesa legittima"}
    s["records"]["581 c.p."] = {"grade": 3, "rubrica": "Percosse"}
    s["applicability"]["verdicts"].update({"52 c.p.": {"fit": NO, "state": "unverified"},
                                           "640 c.p.": {"fit": NO, "state": STATE_VERIFIED}})
    s["read"]["hypotheses"] = [{"line": "controparte", "institutions": ["difesa legittima", "appropriazione indebita"]},
                               {"line": "principale", "institutions": ["truffa"]}]
    m = O.material(s, VERIFIED)
    assert m["other_side"] == ["52 c.p.", "646 c.p."] or set(m["other_side"]) == {"52 c.p.", "646 c.p."}
    assert m["other_side_why"]["52 c.p."] == "controparte" and "640 c.p." not in m["other_side"]   # the line stays
    monkeypatch.setenv("FIT_VETO_HYPOTHESES", "true")
    on = O.material(s, VERIFIED)
    assert {k: v for k, v in m.items() if not k.startswith(("other_side", "fit_other_side"))} == on


def test_off_a_failed_other_side_call_leaves_the_opinion(monkeypatch):
    monkeypatch.setenv("FIT_VETO_HYPOTHESES", "false")
    d = O.other_side_data()

    def call(messages, max_tokens):
        if messages[0].content == d["system"]:
            raise RuntimeError("down")
        return "Si applica l'art. 640 c.p. ai fatti."
    out = O.write(_hyp_state(), VERIFIED, _rows("640 c.p.", "646 c.p."), "Caso di prova.", "", call=call)
    assert out["text"] == "Si applica l'art. 640 c.p. ai fatti." and "down" in out["other_side"]["error"]


def test_the_other_side_texts_are_drafts_in_data():
    d = json.loads((ROOT / "data" / "other_side.json").read_text(encoding="utf-8"))
    assert "bozza" in d["status"] and {"system", "task", "item", "title", "why_controparte",
                                       "why_alternativa", "max_tokens"} <= set(d)
    assert "TIER_RAISED" not in dir(O) and O.TIERS == (O.TIER_LINES, O.TIER_CONFIRMED, O.TIER_POSSIBLE)


# --- (5) corpus_health.py ----------------------------------------------------------------------------------------------

def test_article_stats_from_section_names():
    names = ["1", "1.1.0", "2.0.0", "2_3", "3_2", "3_3", "3_3_1", "4-bis", "4-bis_2", "Preambolo", "prel-8"]
    st = health.article_stats(names)
    assert st["plain"] == 3 and st["fragments"] == 5 and st["numbers"] == 5
    assert st["no_plain"] == 2 and st["no_plain_first"] == ["2", "3"]


def test_a_law_row_counts_unlabelled_unembedded_and_the_exit_code():
    good = health.law_row({"name": "Legge A", "id": "a"}, [{"name": "1", "labelled": True, "embedded": True,
                                                           "primary": True}])     # 79.19.40.9: PrimarySection too
    bad = health.law_row({"name": "Legge B", "id": "b"}, [{"name": "1", "labelled": True, "embedded": False},
                                                          {"name": "2", "labelled": False, "embedded": True}], orphans=1)
    assert (good["unlabelled"], good["unembedded"]) == (0, 0) and health.exit_code([good]) == 0
    assert (bad["sections"], bad["unlabelled"], bad["unembedded"]) == (3, 2, 2) and health.exit_code([good, bad]) == 1
    text = health.report_text([good, bad], {"total": 3, "no_link": 1, "before_fix": 2, "never": 0, "fixed_at": "T"},
                              [{"label": "9 Cost.", "document": "", "from": "matter_floor x", "why": "article"}], 5)
    assert "| Legge B | 3 | 1 | 1 |" in text and "Legge A" not in text and "9 Cost." in text
    assert "with no link to any article: 1" in text and "not found by the lookup: 1" in text


def test_the_matter_files_articles_once_per_label():
    matter_map = {"matters": [{"id": "m1", "entry_articles": [{"label": "1453 c.c."}],
                               "approved": {"entry_articles": [{"label": "1453 c.c.", "document": "Codice Civile 2026",
                                                                "number": "1453"}]},
                               "rite": {"articles": ["414 c.p.c."]}}]}
    matter_floor = {"matters": {"m2": {"articles": {"1453 c.c.": 3, "97 Cost.": 1}}}}
    got = health.matter_labels(matter_map, matter_floor)
    assert [x["label"] for x in got] == ["1453 c.c.", "414 c.p.c.", "97 Cost."]
    assert got[0]["document"] == "Codice Civile 2026" and got[2]["code"] == "Cost."


def test_missing_labels_by_the_lookup_s_marks():
    labels = [{"label": "1 c.c.", "number": "1", "code": "c.c.", "document": ""},
              {"label": "2 c.c.", "number": "2", "code": "c.c.", "document": ""},
              {"label": "97 Cost.", "number": "97", "code": "Cost.", "document": ""},
              {"label": "5 L. 1/2099", "number": "5", "code": "L. 1/2099", "document": ""}]
    resolve = {"c.c.": "c.c.", "Cost.": "Costituzione 2026"}.get
    got = health.missing_labels(labels, [("1", "c.c."), ("97", "Costituzione 2026")], lambda x: resolve(x["code"]))
    assert [(x["label"], x["why"]) for x in got] == [("2 c.c.", "article"), ("5 L. 1/2099", "code")]


def test_the_health_script_only_reads():
    src = (ROOT / "scripts" / "corpus_health.py").read_text(encoding="utf-8")
    queries = " ".join(v for k, v in vars(health).items() if k.endswith("_QUERY") and isinstance(v, str))
    assert queries and not re.search(r"\b(CREATE|MERGE|SET|DELETE|REMOVE|DETACH)\b", queries)
    assert "READ_ACCESS" in src and "write_transaction" not in src and "execute_write" not in src


@pytest.fixture(autouse=True)
def _fit_withholds(monkeypatch):
    """79.19.40.16 (item 1): the other side's section lists what the fit's «no» withheld -- FIT_WITHHOLD true."""
    monkeypatch.setenv("FIT_WITHHOLD", "true")
