"""v79.19.12 (branch v79.19) -- the writer gets the lines and the records graded 3; four filter rules; the grade-2/3
count. Synthetic fixtures only (invented names and facts, statutory article texts, archive names); no model, no
database.

2. opinion_writer.material: the step's verified lines first, the accused's general-part articles (79.19.10, unchanged),
   then the live records graded 3 -- a record graded 2 is withheld, never handed to the writer; logged «material» in
   the «opinion_writer» event (the opinion's, and the page's path when the writer gives no text).
3. rito civile admits the procedura civile family and the case's registered families (the frame's matter and the first
   read's), at the special-law gate and the family gate, each logged with where the family came from.
4. An accused in a penal frame: the general-part gate keeps the defence set (41, 52, 55, 56, 59-62-bis c.p.) for the
   records and the grading (kept_as_records); the analysis step never takes one as a line.
5. TOPICS_MAX is 8.
6. scripts/retrieval_recall.py: the saved rows' grades and the writer's material, with the graph stubbed.
"""

import json
import os
import sys
import types
from pathlib import Path

import pytest

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import _fixture_79_15_0 as H  # noqa: E402
import test_v79_15_0_analysis as T  # noqa: E402
import test_v79_19_9 as N  # noqa: E402
from src.rag import analysis_step as A  # noqa: E402
from src.rag import cenni, family_gate, special_laws, topic_groups, topic_step  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402

ART_52 = ("Non è punibile chi ha commesso il fatto, per esservi stato costretto dalla necessità di difendere un diritto "
          "proprio od altrui contro il pericolo attuale di un'offesa ingiusta, sempre che la difesa sia proporzionata "
          "all'offesa.")
E52 = ["la necessità di difendere un diritto proprio od altrui", "il pericolo attuale di un'offesa ingiusta",
       "la difesa sia proporzionata all'offesa"]
ART_582 = "Chiunque cagiona ad alcuno una lesione personale, dalla quale deriva una malattia nel corpo o nella mente, è punito."
ART_1218 = ("Il debitore che non esegue esattamente la prestazione dovuta è tenuto al risarcimento del danno, se non prova "
            "che l'inadempimento o il ritardo è stato determinato da impossibilità della prestazione derivante da causa "
            "a lui non imputabile.")


@pytest.fixture(autouse=True)
def _gates_legacy(monkeypatch):
    """v79.19.35: this module pins the writer's grade-2 «no road» and grade-1 withholding and the round-1 gates --
    GATES_LEGACY restores them (the default, without them: tests/test_v79_19_35.py)."""
    monkeypatch.setenv("GATES_LEGACY", "true")


# --- 2. the writer's material: the lines and the records graded 3 ------------------------------------------------------

def _records():
    return {"582 c.p.": {"grade": 2, "dropped": None, "rubrica": "Lesione personale"},
            "640 c.p.": {"grade": 3, "dropped": None, "rubrica": "Truffa"},
            "2043 c.c.": {"grade": 2, "dropped": None, "rubrica": "Risarcimento per fatto illecito"},
            "1218 c.c.": {"grade": 3, "dropped": "prefiltro"},
            "2051 c.c.": {"grade": 1, "dropped": None}, "641 c.p.": {"grade": None, "dropped": None}}


def _rows(*labels):
    texts = {"582 c.p.": ART_582, "640 c.p.": "Chiunque, con artifizi o raggiri, inducendo taluno in errore, procura a "
             "sé o ad altri un ingiusto profitto con altrui danno, è punito.", "2043 c.c.": "Qualunque fatto doloso o "
             "colposo, che cagiona ad altri un danno ingiusto, obbliga colui che ha commesso il fatto a risarcire il "
             "danno.", "1218 c.c.": ART_1218}
    return [{"_article": tuple(x.split(" ", 1)), "s": {"plain_text": texts[x]}} for x in labels]


def test_the_material_is_the_lines_then_the_records_graded_3_and_a_grade_2_is_withheld():
    state = {"records": _records()}
    verified = {"analysis": {"linea_principale": {"articolo": "582 c.p."}}}       # a line graded 2: handed over
    got = O.material(state, verified)
    assert got == {"lines": ["582 c.p."], "general_part": [], "grade3": ["640 c.p."], "grade2": [], "grade2_why": {},
                   "grade2_withheld": ["2043 c.c."]}            # v79.19.13: 2043 c.c. is by no line (grade2_road)
    assert O.article_labels(state, verified) == ["582 c.p.", "640 c.p."]
    assert O.material(state, None)["grade2_withheld"] == ["582 c.p.", "2043 c.c."]
    assert O.article_labels(state, None) == ["640 c.p."] and O.GRADES == (3,)
    # the accused's general-part articles (79.19.10 item 2): v79.19.15 (Part A) -- a grade-2 one of the section is
    # withheld (grade 3 only), a grade-3 one handed over
    gp = {"analysis": {"linea_principale": {"articolo": "640 c.p."}},
          "general_part": {"side": "difesa", "records": [{"article": "2043 c.c."}]}}
    assert O.material(state, gp) == {"lines": ["640 c.p."], "general_part": [], "grade3": [], "grade2": [],
                                     "grade2_why": {}, "grade2_withheld": ["582 c.p."],
                                     # 79.19.38.1 (row 154): handed over among the «Possibili», so not «withheld»
                                     "general_part_possible": ["2043 c.c."]}     # v79.19.35.1: among the «Possibili»
    gp["general_part"]["records"][0]["grade"] = 3
    assert O.material({"records": {k: v for k, v in _records().items() if k != "2043 c.c."}}, gp)["general_part"] \
        == ["2043 c.c."]


def test_the_writers_message_holds_no_grade_2_text_and_the_result_carries_the_material():
    state = {"records": _records()}
    seen = []

    def call(messages, max_tokens):
        seen.append(messages[-1].content)
        return "Si applica l'art. 640 c.p."
    out = O.write(state, None, _rows("582 c.p.", "640 c.p.", "2043 c.c.", "1218 c.c."), "Caso.", "", call=call)
    assert out["articles"] == ["640 c.p."] and out["material"]["grade2_withheld"] == ["582 c.p.", "2043 c.c."]
    assert "ARTICOLO: 640 c.p." in seen[0] and "ARTICOLO: 2043 c.c." not in seen[0] and "Qualunque fatto" not in seen[0]


def test_the_material_is_logged_in_the_opinion_writer_event(monkeypatch, tmp_path):
    monkeypatch.setattr(O, "_default_call", lambda messages, max_tokens: N.PROSE)
    real = O.write

    def write(state, verified, *a, **k):         # a grade-2 record beside the fixture's records, all graded 3
        state["records"]["2043 c.c."] = {"article": "2043 c.c.", "grade": 2, "dropped": None, "rubrica": ""}
        return real(state, verified, *a, **k)
    monkeypatch.setattr(O, "write", write)
    run = H.run(monkeypatch, tmp_path, N._case(CASE_ID="v791912_material", ENV={"OPINION_WRITER": "true"}))
    [logged] = [d for e, d, _ in run["events"] if e == "interactive_opinion_writer"]
    m = logged["material"]
    assert m["grade2_withheld"] == ["2043 c.c."] and m["lines"] and "2043 c.c." not in logged["articles"]
    assert set(logged["articles"]) == set(m["lines"] + m["general_part"] + m["grade3"] + m["grade2"]) - {
        t["label"] for t in logged["texts"] if t.get("omitted")}


def test_a_writer_with_no_text_logs_its_material_on_the_pages_path(monkeypatch, tmp_path):
    monkeypatch.setenv("OPINION_SCOPE", "false")        # 79.19.39.1: the opinion as 79.19.39 printed it
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")   # 79.19.39.1: the writer's one call
    monkeypatch.setattr(O, "_default_call", lambda messages, max_tokens: "Si applica l'art. 2043 c.c.")   # all removed
    run = H.run(monkeypatch, tmp_path, N._case(CASE_ID="v791912_empty", ENV={"OPINION_WRITER": "true"}))
    [logged] = [d for e, d, _ in run["events"] if e == "interactive_opinion_writer"]
    assert logged["opinion_text"] == "" and set(logged["material"]) == {"lines", "general_part", "grade3", "grade2",
                                                                         "grade2_why", "grade2_withheld",
                                                                         "fit_confirmed"}     # v79.19.15 (Part B)
    assert "method_s" in run["state"]["timings"]["answer_stages"]                    # the page as before


# --- 3. rito civile: procedura civile and the case's registered families ------------------------------------------------

RITI = "Riti Civili Semplificati 2026"
SPESE = "Testo Unico Spese di Giustizia 2026"
LOC = "Contratto di Locazione Abitativa (3+2)"      # a table law of the locazioni family (no module law)


def _row(n, doc):
    return {"_article": (n, doc), "d": {"name": doc}, "s": {"plain_text": "..."}}


def test_rito_civile_keeps_a_procedura_civile_row_at_both_gates_and_logs_why():
    case = "Mario Conti ha ricevuto un'ordinanza-ingiunzione e vuole proporre opposizione davanti al giudice."
    words = "opposizione all'ordinanza"
    assert special_laws.rito_families("civile") == ["procedura civile"] and special_laws.takes_case_families("civile")
    assert not special_laws.takes_case_families("penale") and not special_laws.takes_case_families("")
    framed = family_gate.context(case, words, [], frame_matter="civile", case_families=["locazioni"])
    assert framed["frame_families"] == ["procedura civile"]           # v79.19.21 (item 2): the rito's only
    assert framed["frame_sources"] == {"procedura civile": "rito", "locazioni": "caso"}
    assert framed["case_families"] == ["locazioni"]
    rows = [_row("6", RITI), _row("13", SPESE)]
    kept, dropped = special_laws.gate(rows, words, set())
    assert kept == [] and dropped                                   # the first read's words alone: dropped (79.19.11)
    kept, dropped = special_laws.gate(rows, words, set(), keep=lambda r: bool(family_gate.frame_family(r, framed)))
    assert kept == rows and dropped == []
    assert family_gate.frame_family(rows[0], framed) == "procedura civile"
    logged = []
    ok, gone, _ = family_gate.gate(rows, framed, set(), "retrieval", None, logged)
    assert ok == rows and not gone
    assert [(x["doc"], x["family"], x["from"], x["source"]) for x in logged] == [
        (RITI, "procedura civile", "rito", "retrieval"), (SPESE, "procedura civile", "rito", "retrieval")]
    assert all(x["article"] for x in logged)
    # v79.19.21 (item 2): a case family (the first read's signals) admits nothing -- a locazioni row needs an
    # institution the register maps to «locazioni» (or the rulings map)
    logged = []
    assert family_gate.gate([_row("5", LOC)], framed, set(), "retrieval", None, logged)[0] == [] and logged == []
    leased = family_gate.context(case, words, [{"name": "locazione ad uso abitativo", "rubricated": "Locazione"}],
                                 frame_matter="civile", case_families=["locazioni"])
    # v79.19.22 (item 0): the laws the register maps the institution to (L. 431/1998, L. 392/1978), never another of
    # the family -- the contratti tipo (LOC) stay out
    abit = "Locazioni Abitative 2026"
    kept, gone, admitted = family_gate.gate([_row("5", LOC), _row("2", abit)], leased, set(), "retrieval")
    assert [r["_article"][1] for r in kept] == [abit] and [x["doc"] for x in gone] == [LOC]
    assert admitted == [{"doc": abit, "family": "locazioni", "by": "modulo locazione"}]   # the institution's module
    # another rito takes no case families: a penal frame admits its own family only
    penal = family_gate.context(case, words, [], frame_matter="penale", case_families=["locazioni"])
    assert penal["frame_families"] == ["penale"] and family_gate.frame_family(_row("5", LOC), penal) == ""


def test_the_case_families_are_the_frames_matter_and_the_first_reads():
    read = {"facts": ["Il conduttore non paga i canoni di locazione dell'appartamento da sei mesi."],
            "goal": "sfratto per morosità", "hypotheses": []}
    got = flow.case_families(read, "civile")
    assert {"procedura civile", "locazioni"} <= set(got) and got == sorted(got)     # the rito's, the read's signal
    assert flow.case_families(None, "civile") == ["procedura civile"] and flow.case_families(None, "") == []


# --- 4. an accused's general-part set: records and grading, never a line -----------------------------------------------

def _cp(n):
    return {"_article": (n, "c.p."), "s": {"plain_text": "..."}, "d": {"name": "Codice Penale 2026"}}


def test_the_general_part_gate_keeps_the_defence_set_for_an_accused_as_records():
    rows = [_cp("52"), _cp("55"), _cp("62-bis"), _cp("133"), _cp("582")]
    kept, dropped = cenni.general_part_gate(rows, set())            # 79.19.11: every general-part row goes
    assert [r["_article"][0] for r in kept] == ["582"] and dropped == ["52 c.p.", "55 c.p.", "62-bis c.p.", "133 c.p."]
    as_records = []
    kept, dropped = cenni.general_part_gate(rows, set(), A.in_defence_set, as_records)
    # v79.19.14 (c): every general-part article for an accused -- 133 c.p. too (79.19.8's list left it out)
    assert [r["_article"][0] for r in kept] == ["52", "55", "62-bis", "133", "582"] and dropped == []
    assert as_records == ["52 c.p.", "55 c.p.", "62-bis c.p.", "133 c.p."]
    assert all(A.in_defence_set(f"{n} c.p.") for n in ("41", "52", "55", "56", "59", "60", "61", "62", "62-bis", "133"))
    assert not A.in_defence_set("582 c.p.") and not A.in_defence_set("52 c.c.")


def test_round_one_reads_an_accused_in_a_penal_frame_from_the_verified_frame(monkeypatch):
    framed = {"frame": json.loads(json.dumps(T.PENAL_FRAME))}
    assert flow.round_defence(framed)["accused"] is False                   # ANALYSIS_STEP off: nothing kept
    monkeypatch.setenv("ANALYSIS_STEP", "true")
    got = flow.round_defence(framed)
    assert got["accused"] is True and got["side"] == A.SIDE_DEFENCE and got["penal"] is True
    assert flow.round_defence({"frame": json.loads(json.dumps(T.CIVIL_FRAME))})["accused"] is False
    unverified = {k: v for k, v in T.PENAL_FRAME.items() if k not in ("ruolo", "parti")}
    assert flow.round_defence({"frame": unverified})["accused"] is False   # no verified side: as 79.19.11
    assert flow.round_defence(None) == {} and flow.round_defence({"frame": None}) == {}


def _penal_with_52():
    norms = list(T.PENAL_NORMS) + [T._norm("52 c.p.", ART_52, "Difesa legittima", E52, "D")]
    return A.make_input(T.PENAL_FRAME, norms, T._sents(T.PENAL_SENTENCES, sistema=(9,)), T.PENAL_FRAME["quesiti"],
                        client="Paolo Sarti", client_roles=["imputato", "indagato"])


def test_52_cp_is_never_a_line_for_an_accused():
    inp = _penal_with_52()
    n52 = next(n for n in inp["norms"] if n["article"] == "52 c.p.")
    assert n52.get(A.DEFENCE_GENERAL) is True and n52["remedy"] is False and A.never_line(n52)
    assert "A52cp" not in A.allowed_text(inp)                       # the re-ask's list leaves it out
    human = A.build_messages(inp)[-1].content
    assert "ARTICOLO: 52 c.p. (rimedio o parte generale: mai una linea)" in human       # marked in the prompt
    line = {"articolo": "52 c.p.", "elemento_in_gioco": A.element_id("52 c.p.", 1), "tesi": "Legittima difesa.",
            "cita_fatti": ["S5"], "cita_norma": ["A52cp.1"]}
    model = T._Model(T._reply(line), T._reply(line))
    res = A.analyse(inp, call=model)
    assert len(model.seen) == 2 and "art. 52 c.p.: rimedio o parte generale, mai una linea" in \
        model.seen[1]["messages"][3].content
    assert res["analysis"]["linea_principale"]["articolo"] != "52 c.p."
    assert "52 c.p." not in res["analysis"]["rimedi"]                   # no remedy either: §4's «Rimedi» unchanged
    # a claimant, or a civil frame: 52 c.p. is a norm as before
    civil = A.make_input(T.CIVIL_FRAME, [T._norm("52 c.p.", ART_52, "Difesa legittima", E52, "D")], [], [],
                         client="Lucia Ferri", client_roles=["attore"])
    assert A.DEFENCE_GENERAL not in civil["norms"][0] and not A.never_line(civil["norms"][0])


# --- 5. TOPICS_MAX ---------------------------------------------------------------------------------------------------

def test_topics_max_is_8():
    assert topic_step.TOPICS_MAX == 8 == topic_groups.TOPICS_MAX and topic_step.TOPICS_MIN == 3


# --- 6. the recall script: the saved rows' grades and the writer's material ---------------------------------------------

class _WriterBackend:
    """The graph stubbed: one case, round 1 saving 1490 (3), 1492 (2) and 1218 c.c. (2, no expected one), the writer
    handed 1490 and 1218."""
    documents = []

    def vector(self, text):
        return [("1490", "c.c."), ("1492", "c.c.")]

    def fulltext(self, text):
        return []

    def rulings_map(self, text):
        return []

    def by_name(self, text):
        return []

    def first_read(self, text, area):
        return []

    def round1(self, text, writer=False):
        out = {"saved": [("1490", "c.c."), ("1492", "c.c."), ("1218", "c.c.")], "pool": [],
               "grades": {"1490 c.c.": 3, "1492 c.c.": 2, "1218 c.c.": 3}, "events": [], "topics": 4,
               "spilled_topics": 1}
        if writer:
            out["writer"] = {"reached": True, "given": ["1490 c.c.", "1218 c.c."], "lines": ["1490 c.c."],
                             "records": {"1490 c.c.": 3, "1492 c.c.": 2, "1218 c.c.": 3}, "s": 12.0}
        return out

    def law_documents(self, label):
        return ["Codice Civile 2026"]

    def graph_forms(self, label):
        return [f"Codice Civile 2026 :: {label.split()[0]}.0.0"]

    def lookup(self, label):
        return {"citation": True}

    def registered(self, label):
        return True


def test_the_recall_counts_the_grades_and_the_writers_expected_and_noise(tmp_path):
    import retrieval_recall as R
    got = R.main(["--cases", "civ_vizi_barca", "--writer", "--out", str(tmp_path / "w.json"), "--md",
                  str(tmp_path / "w.md")], backend=_WriterBackend())
    [res] = got["results"]
    w = res["round1"]["writer"]
    assert w["expected"] == ["1490 c.c."] and w["noise"] == ["1218 c.c."]
    assert w["expected_withheld"] == {"1492 c.c.": 2} and w["records_grades"] == {"3": 2, "2": 1}
    s = got["summary"]
    assert s["saved_grades"] == {"expected": {"3": 1, "2": 1, "other": 0}, "noise": {"3": 1, "2": 0, "other": 0}}
    assert s["writer"] == {"reached": 1, "expected": 1, "noise": 1, "noise_max": 1, "expected_withheld": 1,
                           "records_grades": {"3": 2, "2": 1}}
    md = (tmp_path / "w.md").read_text(encoding="utf-8")
    assert "| civ_vizi_barca | 1/1 | 1/0 | 4/1 | 1 | 1 | 1492 c.c. (2) | 1490 c.c. | 12.0 |" in md
    again = R.main(["--from-json", str(tmp_path / "w.json"), "--md", str(tmp_path / "w2.md")])
    assert again["summary"] == s and (tmp_path / "w2.md").read_text(encoding="utf-8") == md


def test_the_writer_view_reads_the_messages_articles():
    import retrieval_recall as R
    human = "CASO:\nx\n\nTESTI DEGLI ARTICOLI:\n\nARTICOLO: 640 c.p. — Truffa\nChiunque ...\n\nARTICOLO: 62-bis c.p.\ny"
    state = {"records": {"640 c.p.": {"grade": 3}, "62-bis c.p.": {"grade": 3}, "2043 c.c.": {"grade": 2},
                         "1218 c.c.": {"grade": 3, "dropped": "x"}}}
    got = R.writer_view({"state": state, "verified": None, "human": human}, True, O)
    assert got["given"] == ["640 c.p.", "62-bis c.p."] and got["records"] == {"640 c.p.": 3, "62-bis c.p.": 3,
                                                                               "2043 c.c.": 2}
    assert got["material"]["grade2_withheld"] == ["2043 c.c."] and got["reached"] is True
    # a build without material() (79.19.11): the message alone
    old = types.SimpleNamespace(line_labels=O.line_labels)
    assert "material" not in R.writer_view({"state": state, "verified": None, "human": human}, True, old)
