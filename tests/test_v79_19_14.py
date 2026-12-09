"""v79.19.14 (branch v79.19) -- the primary index first, the grade cap at 80, an accused's whole general part, the rito's
procedure articles, the d.P.R. 600/1973 entry, promote.sh keeping the runtime state. Synthetic fixtures only (invented
names and facts, archive names); no model, no database.

a. defensive_generation: the article vector searches ask primary_section_embeddings_v2 first, the shared index after
   (adding only refs the first did not give), the hits per index logged.
b. GRADE_CAP 80, round 1's prefilter at least the cap, the grading's seconds beside the funnel.
c. an accused: every c.p. general-part article a stage found goes to the grading as a record, never a line.
d. data/rito_procedure.json: the rito's articles enter round 1 after the gates, graded first, kept «procedura del rito».
e. data/special_laws.json: «Accertamento delle Imposte sui Redditi 2026» is the d.P.R. 600/1973, never the TUIR.
promote.sh: state/system_templates/ and the cards file put back when a step loses them.
"""

import json
import os
import subprocess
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

from src.rag import analysis_step as A, cenni, defensive_generation as dg, interactive_flow as flow  # noqa: E402
from src.rag import issue_records, rito_procedure as RP, special_laws  # noqa: E402

GDP = "Competenza Penale del Giudice di Pace 2026"


# --- a. the primary Sections' own index first ------------------------------------------------------------------------

class _Result:
    def __init__(self, rows):
        self._rows = rows

    def data(self):
        return self._rows


class _Session:
    """Each vector index its own rows (a missing one raises), the fulltext query its own."""
    def __init__(self, by_index, fulltext=()):
        self.by_index, self.fulltext, self.asked = by_index, list(fulltext), []

    def run(self, query, **params):
        if "vector" not in query:
            return _Result(self.fulltext)
        self.asked.append((params["index"], params["fetch"], params.get("limit")))
        if params["index"] not in self.by_index:
            raise RuntimeError(f"no such index {params['index']}")
        return _Result(self.by_index[params["index"]])


def _sec(n, doc="Codice Civile"):
    return {"name": f"{n}.0.0", "doc_name": doc}


@pytest.fixture
def embed(monkeypatch):
    monkeypatch.setattr(dg, "embedding_model", type("E", (), {"embed_query": staticmethod(lambda text: [0.1])}))
    monkeypatch.setattr(dg, "_CASE_POOL_PRIMARY_INDEX", "primary_section_embeddings_v2")
    return monkeypatch


def test_the_primary_index_is_asked_first_and_the_shared_one_adds_only_new_refs(embed):
    session = _Session({"primary_section_embeddings_v2": [_sec(1490), _sec(1492)],
                        "section_embeddings_v2": [_sec(1492), _sec(1218), _sec(2043)]})
    info = {}
    vector, _ = dg._fusion_clean_searches(session, "vizi della barca", "section_embeddings_v2", 3, info)
    assert [a[0] for a in session.asked] == ["primary_section_embeddings_v2", "section_embeddings_v2"]
    # fetch as before, each index; 79.19.40.7 (item 2): the cut to 9 is the code's, after one row per article
    assert session.asked[0][1:] == (3 * 3 * dg._CLEAN_OVERFETCH, None)
    assert vector == [("1490", "c.c."), ("1492", "c.c."), ("1218", "c.c.")]     # k = 3: 2043 past it
    assert info["rows"] == {"primary_section_embeddings_v2": 2, "section_embeddings_v2": 3}
    assert info["refs"] == {"primary_section_embeddings_v2": 2, "section_embeddings_v2": 1}


def test_a_missing_primary_index_leaves_the_shared_one_as_before(embed):
    session = _Session({"section_embeddings_v2": [_sec(1453), _sec(1455)]})
    info = {}
    vector, _ = dg._fusion_clean_searches(session, "inadempimento", "section_embeddings_v2", 2, info)
    assert vector == [("1453", "c.c."), ("1455", "c.c.")]
    assert list(info["errors"]) == ["primary_section_embeddings_v2"] and info["rows"] == {"section_embeddings_v2": 2}
    # the plain search likewise, and the primary index unset: the shared one alone
    assert dg._fusion_vector_search(session, "inadempimento", "section_embeddings_v2", 2) == [("1453", "c.c."),
                                                                                              ("1455", "c.c.")]
    embed.setattr(dg, "_CASE_POOL_PRIMARY_INDEX", "")
    assert dg.vector_indexes("section_embeddings_v2") == ["section_embeddings_v2"]
    embed.setattr(dg, "_CASE_POOL_PRIMARY_INDEX", "section_embeddings_v2")
    assert dg.vector_indexes("section_embeddings_v2") == ["section_embeddings_v2"]


# --- b. the grade cap at 80 ------------------------------------------------------------------------------------------

def test_the_cap_is_80_and_round_1s_prefilter_never_below_it(monkeypatch):
    assert flow.GRADE_CAP == 80
    monkeypatch.delenv("GRADE_PREFILTER_N", raising=False)
    assert dg.grade_prefilter_n() == 50 and flow.round1_prefilter_n() == 80       # other gradings keep 50
    monkeypatch.setenv("GRADE_PREFILTER_N", "120")
    assert flow.round1_prefilter_n() == 120
    monkeypatch.setenv("GRADE_PREFILTER_N", "0")
    assert flow.round1_prefilter_n() == 0                                       # no prefilter stays none
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    assert '"prefilter": round1_prefilter_n(),' in src
    assert 'out["grade_funnel"].update(grading_s=out["grading"]["s"]' in src and '_log("grade_funnel_cost"' in src


# --- c. an accused: the whole general part -----------------------------------------------------------------------------

def test_every_general_part_article_is_an_accuseds_set_and_none_beyond_it():
    for label in ("41 c.p.", "52 c.p.", "62-bis c.p.", "131-bis c.p.", "162-bis c.p.", "168-bis c.p.", "240 c.p."):
        assert A.in_defence_set(label), label
    for label in ("241 c.p.", "575 c.p.", "52 c.p.p.", "168-bis c.c.", ""):
        assert not A.in_defence_set(label), label
    rows = [{"_article": (n, "c.p."), "s": {}} for n in ("168-bis", "131-bis", "133", "640")]
    as_records = []
    kept, dropped = cenni.general_part_gate(rows, set(), A.in_defence_set, as_records)
    assert [r["_article"][0] for r in kept] == ["168-bis", "131-bis", "133", "640"] and dropped == []
    assert as_records == ["168-bis c.p.", "131-bis c.p.", "133 c.p."]
    kept, dropped = cenni.general_part_gate(rows, set(), None, [])          # not an accused: dropped, as before
    assert dropped == ["168-bis c.p.", "131-bis c.p.", "133 c.p."]
    assert "graded_for_defence" not in A.general_part_cfg()


def test_the_defence_section_prints_a_general_part_record_beyond_the_old_list():
    v = {"analysis": {"side": A.SIDE_DEFENCE, "linea_principale": {"articolo": "640 c.p.", "stato": A.VERIFIED}}}
    inp = {"graded": [{"article": "168-bis c.p.", "grade": 3, "rubrica": "Sospensione del procedimento con messa "
                                                                          "alla prova dell'imputato", "elements": []},
                      {"article": "640 c.p.", "grade": 3, "rubrica": "Truffa", "elements": []}]}
    got = A.general_part_section(v, inp)
    assert [r["article"] for r in got["records"]] == ["168-bis c.p."]       # the line's 640 never


# --- d. the rito's procedure articles ----------------------------------------------------------------------------------

def test_the_rito_brings_its_articles_and_a_procedimento_its_own():
    assert RP.articles("lavoro", "") == [(x, "rito del lavoro") for x in
                                         ("409 c.p.c.", "413 c.p.c.", "414 c.p.c.", "416 c.p.c.")]
    # the locatizio procedimento needs the locazioni family; v79.19.30: the approved «locazione abitativa» of the
    # matter map (its words: conduttore, canone, morosità) brings its own approved rite
    assert RP.articles("civile", "Il conduttore non paga il canone.") == [("658 c.p.c.", "locazione abitativa"),
                                                                           ("447-bis c.p.c.", "locazione abitativa")]
    assert RP.articles("civile", "", families=["locazioni"]) == [("447-bis c.p.c.", "rito locatizio")]
    got = RP.articles("civile", "Ha ricevuto un decreto ingiuntivo per 12.000 euro.")
    assert [x for x, why in got if why == "procedimento d'ingiunzione"] == ["633 c.p.c.", "641 c.p.c.", "645 c.p.c."]
    # v79.19.30: the matter map's approved «decreto ingiuntivo» rite after them, each article once
    assert [x for x, _ in got][3:] == [f"{n} c.p.c." for n in (634, 640, 642, 643, 644, 647, 648, 649, 650, 652, 653, 654,
                                                               656)]
    assert RP.articles("penale", "") == []                                  # the riti alternativi: an accused's
    assert [x for x, _ in RP.articles("penale", "", accused=True)] == ["438 c.p.p.", "444 c.p.p.", "464-bis c.p.p."]
    assert RP.articles("penale_gdp", "")[0] == (f"4 {GDP}", "procedimento davanti al giudice di pace")
    assert RP.articles("", "decreto ingiuntivo") == [] and RP.articles("tributario", "") == []


def test_the_frames_rito_goes_first_and_the_text_reads_one_without_it():
    assert RP.rito_of("lavoro", "Il condominio chiede il pagamento delle spese.") == ("lavoro", "quadro")
    text = ("Assisto Mario Rossi, licenziato dal datore di lavoro; il rapporto di lavoro subordinato è durato dieci "
            "anni e il lavoratore chiede la reintegrazione.")
    assert RP.rito_of("", text) == ("lavoro", "testo") and RP.rito_of("sconosciuto", text) == ("lavoro", "testo")


def test_every_label_of_the_table_parses_and_its_document_is_a_code_or_a_mapped_archive_name():
    data = json.loads((ROOT / "data" / "rito_procedure.json").read_text(encoding="utf-8"))
    labels = [x for e in data["riti"].values() for x in e["articles"]]
    labels += [x for p in data["procedimenti"] for x in p["articles"]]
    names = set(special_laws.archive_names())
    from src.rag import corpus_laws
    for label in labels:
        number, code = flow._parse_label(label)
        assert number[:1].isdigit(), label
        assert code in ("c.c.", "c.p.", "c.p.c.", "c.p.p.", "c.p.a.") or corpus_laws.norm(code) in names, label
    riti = json.loads((ROOT / "data" / "case_frame.json").read_text(encoding="utf-8"))["riti"]
    assert set(data["riti"]) <= set(riti) and all(set(p["riti"]) <= set(riti) for p in data["procedimenti"])


def _row(n, code, text="t"):
    return {"_article": (n, code), "s": {"plain_text": text}, "d": {"name": code}}


def test_round_1_adds_the_rito_articles_after_the_gates_and_keeps_them_in_the_cap(monkeypatch):
    events = []
    monkeypatch.setattr(flow, "_log", lambda event, data: events.append((event, data)))
    rows = [_row("1571", "c.c."), _row("414", "c.p.c.")]
    asked = []

    def fetch(refs):
        asked.append(refs)
        return [_row(n, c) for n, c in refs if n != "416"]                  # 416 not in the graph
    out = {}
    got, must = flow.rito_procedure_rows(None, [], None, rows, ["1571 c.c."], "Fatti.", "lavoro", [], False, out,
                                         fetch=fetch)
    assert asked == [[("409", "c.p.c."), ("413", "c.p.c."), ("416", "c.p.c.")]]       # 414 already found
    assert [r["_article"][0] for r in got] == ["1571", "414", "409", "413"]
    assert must == ["1571 c.c.", "414 c.p.c.", "409 c.p.c.", "413 c.p.c."]
    assert all(r.get("_rito_procedure") == "rito del lavoro" for r in got[1:]) and "_rito_procedure" not in got[0]
    assert out["rito_procedure"] == {"rito": "lavoro", "from": "quadro", "articles": [
        "409 c.p.c.", "413 c.p.c.", "414 c.p.c.", "416 c.p.c."], "held": ["414 c.p.c."],
        "added": ["409 c.p.c.", "413 c.p.c."], "missing": ["416 c.p.c."]}
    assert events == [("rito_procedure", out["rito_procedure"])]
    capped, _ = flow.grade_cap([_row(str(2000 + i), "c.c.") for i in range(5)] + got, must, cap=4)
    assert {"409 c.p.c.", "413 c.p.c.", "414 c.p.c."} <= {f"{r['_article'][0]} {r['_article'][1]}" for r in capped}
    # no rito: rows and must untouched, nothing logged
    events.clear()
    same, m = flow.rito_procedure_rows(None, [], None, rows, ["1571 c.c."], "", "", [], False, {}, fetch=fetch)
    assert same is rows and m == ["1571 c.c."] and events == []
    src = (ROOT / "src" / "rag" / "interactive_flow.py").read_text(encoding="utf-8")
    assert src.index("rito_procedure_rows(\n                session") < src.index("keep_now = grading_keep(")


def test_a_rito_article_carries_its_kept_reason_into_the_record():
    row = {**_row("414", "c.p.c."), "_grade": 3, "_rito_procedure": "rito del lavoro"}
    other = {**_row("1571", "c.c."), "_grade": 3}
    topics = [{"title": "Ricorso", "anchor": "414 c.p.c.", "articles": ["414 c.p.c.", "1571 c.c."],
               "grades": {"414 c.p.c.": 3, "1571 c.c.": 3}, "matched": []}]
    recs = issue_records.build(topics, [row, other], {})
    assert "procedura del rito: rito del lavoro" in recs["414 c.p.c."]["kept"]
    assert not any(k.startswith("procedura del rito") for k in recs["1571 c.c."]["kept"])


# --- e. the d.P.R. 600/1973 entry ------------------------------------------------------------------------------------

def test_the_accertamento_document_is_its_own_entry_never_the_tuirs():
    law = special_laws.law_of_row("43", "Accertamento delle Imposte sui Redditi 2026")
    assert law["id"] == "accertamento_imposte_redditi_600_1973" and law["family"] == "tributario"
    assert special_laws.law_of_row("1", "Testo unico delle imposte sui redditi 2026")["id"] == \
        "testo_unico_imposte_redditi"
    assert special_laws.law_named("l'avviso emesso ai sensi del d.P.R. 600/1973")["id"] == \
        "accertamento_imposte_redditi_600_1973"


# --- promote.sh keeps the runtime state --------------------------------------------------------------------------------

def _sandbox(tmp: Path, wipe: bool) -> dict:
    src, dst, bin_ = tmp / "v38", tmp / "opt", tmp / "bin"
    for d in ("src", "scripts", "docs", "tests", "data"):
        (src / d).mkdir(parents=True)
    (src / "scripts" / "deploy_exclude.txt").write_text((ROOT / "scripts" / "deploy_exclude.txt").read_text())
    (src / "VERSION").write_text("79.19.14+test\n")
    (dst / "venv" / "bin").mkdir(parents=True)
    (dst / "venv" / "bin" / "python").write_text("#!/bin/sh\nexit 0\n")
    (dst / "state" / "system_templates").mkdir(parents=True)
    (dst / "state" / "system_templates" / "catalog_enriched.json").write_text('[{"filename": "a.docx"}]')
    (dst / "state" / "system_templates" / "a.docx").write_text("modello")
    (dst / "state" / "article_cards.jsonl").write_text('{"card": 1}\n')
    (dst / "VERSION").write_text("79.19.13+old\n")
    bin_.mkdir()
    wipe_cmd = f'rm -rf "{dst}/state/system_templates" "{dst}/state/article_cards.jsonl"' if wipe else ":"
    (bin_ / "systemctl").write_text(f'#!/bin/sh\n[ "$1" = stop ] && {wipe_cmd}\n[ "$1" = is-active ] && echo active\n'
                                    "exit 0\n")
    (bin_ / "curl").write_text('#!/bin/sh\necho \'{"version": "79.19.14+test"}\'\n')
    for f in ((dst / "venv" / "bin" / "python"), bin_ / "systemctl", bin_ / "curl"):
        f.chmod(0o755)
    return {**os.environ, "SRC": str(src), "DST": str(dst), "SNAPSHOTS": str(tmp / "snap"),
            "PATH": f"{bin_}:{os.environ['PATH']}"}


@pytest.mark.parametrize("wipe", [False, True])
def test_promote_keeps_the_system_templates_and_the_cards_file(tmp_path, wipe):
    env = _sandbox(tmp_path, wipe)
    got = subprocess.run(["bash", str(ROOT / "scripts" / "promote.sh")], env=env, capture_output=True, text=True,
                         timeout=120)
    assert got.returncode == 0, got.stdout + got.stderr
    dst = Path(env["DST"])
    assert (dst / "state" / "system_templates" / "catalog_enriched.json").read_text() == '[{"filename": "a.docx"}]'
    assert (dst / "state" / "system_templates" / "a.docx").read_text() == "modello"
    assert (dst / "state" / "article_cards.jsonl").read_text() == '{"card": 1}\n'
    assert "== state/system_templates: dir 2 " in got.stdout and "== state/article_cards.jsonl: file 12" in got.stdout
    assert ("put back from" in got.stdout) == wipe
    if wipe:
        assert "warning: state/system_templates was dir 2" in got.stdout
        assert "warning: state/article_cards.jsonl was file 12, now absent" in got.stdout
