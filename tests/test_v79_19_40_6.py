"""79.19.40.6 (Flav, 9 Dec) -- (1) a case whose frame read no question: the writer is given neither the answers part
nor its standard question list; (2) the administrative rite's sides, «ricorrente» and «resistente», in the frame, the
note and the follow-ups; (3) the articles the case analysis names that the fetch does not find in the primary corpus,
one line under the opinion; (4) FIT_VETO_HYPOTHESES (default true): false lists a first-read hypothesis' article the
fit judged «no» (79.19.40.7: for a section of its own, not the writer's material). Synthetic fixtures only; no model, no graph.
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

from src.rag import claims_first as C  # noqa: E402
from src.rag import followup as F  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import opinion_note as N  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402
from src.rag.applicability import NO, STATE_VERIFIED  # noqa: E402

TEXTS = {"640 c.p.": "Chiunque, con artifizi o raggiri, inducendo taluno in errore, procura a sé o ad altri un ingiusto "
                     "profitto con altrui danno, è punito.",
         "646 c.p.": "Chiunque, per procurare a sé o ad altri un ingiusto profitto, si appropria il denaro o la cosa "
                     "mobile altrui di cui abbia, a qualsiasi titolo, il possesso, è punito."}


def _rows(*labels):
    return [{"_article": tuple(x.split(" ", 1)), "s": {"plain_text": TEXTS[x]}} for x in labels]


def _seen():
    seen = []

    def call(messages, max_tokens):
        seen.append((messages[0].content, messages[-1].content))
        return "Si applica l'art. 640 c.p."
    return seen, call


# --- (1) no question in the case ----------------------------------------------------------------------------------

def _unasked(**extra):
    return {"records": {"640 c.p.": {"grade": 3}}, "case_frame": {"frame": {"quesiti": []}, "fallback": ["quesiti"]},
            **extra}


def test_no_question_read_by_the_frame_means_no_answers_part():
    assert O.no_questions(_unasked())
    # a question by another road, a frame that read one, no frame at all: as before
    assert not O.no_questions(_unasked(intake={"questions": ["Posso chiedere i danni?"]}))
    assert not O.no_questions({"case_frame": {"frame": {"quesiti": ["Posso chiedere i danni?"]}, "fallback": []}})
    assert not O.no_questions({"records": {}})


def test_the_writer_gets_no_standard_question_list_when_the_case_asks_nothing():
    seen, call = _seen()
    out = O.write(_unasked(), None, _rows("640 c.p."), "Mario ha pagato un falso antiquario.", "", call=call)
    system = seen[0][0]
    assert "oneri di prova" not in system and "risposta a ciascuna domanda" not in system
    assert O.NO_QUESTIONS_PARTS in system and "(3) i rischi" in system and out["no_questions"] is True
    seen2, call2 = _seen()
    asked = _unasked(intake={"questions": ["Posso chiedere i danni?"]})
    assert O.write(asked, None, _rows("640 c.p."), "Caso.", "", call=call2)["no_questions"] is False
    # 79.19.40.14 (item 3): the request's own questions, in their order -- never the standard list
    assert O.ROW_112_PARTS in seen2[0][0] and "oneri di prova" not in seen2[0][0]
    assert "nell'ordine in cui la richiesta le pone" in seen2[0][0]


def test_the_texts_without_questions_keep_everything_else():
    assert O.writer_parts(True) == O.SYSTEM_ROW_112
    assert O.system_text(False) == O.SYSTEM                     # the default: as before
    bare = O.system_text(False, questions=False)
    assert bare == O.SYSTEM.replace(O.ROW_112_PARTS, O.NO_QUESTIONS_PARTS)
    assert "le risposte che la riguardano" in O.system_text(False, two_parts=True)
    assert "le risposte che la riguardano" not in O.system_text(False, two_parts=True, questions=False)


def test_the_claims_call_asks_no_answer_when_the_case_asks_nothing():
    msgs = C.claims_messages("Caso.", "", [], [], "", answers=False)
    assert msgs[0].content == C.CLAIMS_SYSTEM_NO_QUESTIONS
    assert "risposte (domanda per domanda)" not in msgs[0].content and "ciascuna domanda posta" not in msgs[0].content
    assert C.claims_messages("Caso.", "", [], [], "")[0].content == C.CLAIMS_SYSTEM


# --- (2) the administrative rite's sides --------------------------------------------------------------------------

def _admin(**extra):
    return {"frame_matters": [{"matter": "amministrativo"}], **extra}


def test_the_administrative_view_and_its_sides():
    assert F.views(_admin()) == ["amministrativo"]
    assert F.views({"posture": {"family": "amministrativo"}}) == ["amministrativo"]
    assert F.fits("ricorrente", ["amministrativo"]) and not F.fits("ricorrente", ["civile"])
    # one side, each view's words
    assert F.in_view("attore", ["amministrativo"]) == "ricorrente"
    assert F.in_view("convenuto", ["amministrativo"]) == "resistente"
    assert F.in_view("ricorrente", ["civile"]) == "attore"           # the labour rite's ricorrente
    assert F.in_view("attore", ["civile", "amministrativo"]) == "attore"
    assert F.in_view("imputato", ["amministrativo"]) == "imputato"


def test_the_frame_side_on_the_administrative_rite_is_the_ricorrente():
    s = _admin()
    cs = F.settle_side(s, lambda st: "attore")          # the pipeline's word for it
    assert cs["role"] == "ricorrente" and cs["unfit"] == "" and cs["views"] == ["amministrativo"]
    s2 = _admin()
    assert F.settle_side(s2, lambda st: "ricorrente")["role"] == "ricorrente"
    s3 = {"frame_matters": [{"matter": "civile"}]}
    assert F.settle_side(s3, lambda st: "ricorrente")["role"] == "attore"
    s4 = _admin()
    assert F.settle_side(s4, lambda st: "imputato")["role"] == "" and s4[F.SIDE_KEY]["unfit"] == "imputato"


def test_a_stated_side_in_administrative_words():
    assert F.side_stated("Assisto il ricorrente.") == "ricorrente"
    assert F.side_stated("Difendo l'amministrazione resistente.") == "resistente"
    assert F.side_stated("Assisto l'attore.") == "attore"
    s = _admin()
    F.settle_side(s, lambda st: "")
    assert F.restate(s, "resistente")["role"] == "resistente"


def test_the_administrative_burden_and_question():
    key, line = F.burden("ricorrente")
    assert key == "amministrativo" and line.startswith("Nel processo amministrativo")
    assert F.burden("", ["amministrativo"])[0] == "ignota"
    asked = F.ask_side(["amministrativo"], False)
    assert "(ricorrente)" in asked and "(resistente)" in asked and "attore" not in asked
    assert "ricorrente" not in F.ask_side([], False)                # no view known: the four sides of 79.19.40.5
    assert F.config()["side_names"]["ricorrente"] and F.config()["side_names"]["resistente"]


def test_the_note_names_the_administrative_party():
    s = _admin()
    F.settle_side(s, lambda st: "convenuto")
    side, named = N.party(s)
    assert side == "resistente" and named == N.data()["party"].format(party=N.data()["party_names"]["resistente"])


def test_followup_side_reads_the_frame_own_administrative_word(monkeypatch):
    from src.rag import case_frame
    held = {"frame": {"ruolo": {"valore": "ricorrente", "intake": "attore"}}}
    monkeypatch.setattr(case_frame, "held", lambda state: held)
    monkeypatch.setattr(case_frame, "bound", lambda state, field, posture=None: "attore")
    assert flow.followup_side({}) == "ricorrente"
    held["frame"]["ruolo"]["valore"] = "attore"
    assert flow.followup_side({}) == "attore"


def test_the_frame_prompt_names_the_administrative_sides():
    cfg = json.loads((ROOT / "data" / "case_frame.json").read_text(encoding="utf-8"))
    line = next(x for x in cfg["prompt_system"] if x.startswith("- ruolo:"))
    assert "Nel giudizio amministrativo chi impugna l'atto è ricorrente" in line
    assert cfg["ruoli"]["ricorrente"] == "attore" and cfg["ruoli"]["resistente"] == "convenuto"   # the pipeline's


# --- (3) missing sources ------------------------------------------------------------------------------------------

def test_the_analysis_articles_the_fetch_does_not_find_are_listed():
    analysis = {"questioni": [{"norme": ["art. 640 c.p.", "art. 999 c.p."]}, {"norme": ["art. 2043 c.c."]}]}
    asked = []

    def fetch(session, documents, refs, store):
        asked.append(list(refs))
        return [{"_article": ("2043", "c.c."), "s": {"plain_text": "Qualunque fatto doloso o colposo."}}]
    got = flow.sources_missing(None, [], analysis, _rows("640 c.p."), None, fetch=fetch)
    assert got == ["999 c.p."] and asked == [[("999", "c.p."), ("2043", "c.c.")]]
    assert flow.sources_missing(None, [], {"questioni": []}, [], None, fetch=fetch) == []


def test_the_note_prints_one_line_for_the_missing_sources():
    s = {"sources_missing": ["999 c.p.", "12 L. 1/2099"]}
    F.settle_side(s, lambda st: "")
    log = {}
    out = N.apply("Il parere.", s, log)
    line = N.data()["sources_missing"].format(items="art. 999 c.p., art. 12 L. 1/2099")
    assert out.split("\n\n")[2] == line and log["sources_missing"] == ["999 c.p.", "12 L. 1/2099"]
    s2 = {}
    F.settle_side(s2, lambda st: "")
    assert N.missing_line(s2) == ([], "") and len(N.apply("Il parere.", s2).split("\n\n")) == 2
    assert "bozza" in N.data()["status"]


# --- (4) FIT_VETO_HYPOTHESES --------------------------------------------------------------------------------------

def _hyp_state():
    return {"records": {"640 c.p.": {"grade": 3, "rubrica": "Truffa"},
                        "646 c.p.": {"grade": 2, "rubrica": "Appropriazione indebita"}},
            "applicability": {"verdicts": {"646 c.p.": {"fit": NO, "state": STATE_VERIFIED}}},
            "read": {"hypotheses": [{"line": "controparte", "institutions": ["appropriazione indebita"]}]}}


VERIFIED = {"analysis": {"linea_principale": {"articolo": "640 c.p."}}}


def test_the_switch_is_on_by_default_and_registered():
    import conftest
    assert "FIT_VETO_HYPOTHESES" in conftest.FLAGS and O.fit_veto()
    m = O.material(_hyp_state(), VERIFIED)
    assert "646 c.p." not in O.article_labels(_hyp_state(), VERIFIED) and "raised" not in m
    assert m["fit_rejected"] == ["646 c.p."]
    docs = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `FIT_VETO_HYPOTHESES` | **true** |" in docs


def test_off_a_hypothesis_article_judged_no_is_listed_for_the_other_side(monkeypatch):
    # 79.19.40.7 (item 4): no longer a group of the writer's material -- listed for its own section
    # (tests/test_v79_19_40_7.py: the call, its checks, the section)
    monkeypatch.setenv("FIT_VETO_HYPOTHESES", "false")
    m = O.material(_hyp_state(), VERIFIED)
    assert m["other_side"] == ["646 c.p."] and m["other_side_why"] == {"646 c.p.": "controparte"}
    assert m["fit_other_side"] == ["646 c.p."] and "646 c.p." not in m["grade2"]
    assert "646 c.p." not in O.article_labels(_hyp_state(), VERIFIED)


def test_off_the_client_own_reading_is_never_the_other_sides(monkeypatch):
    # 79.19.40.12 (J): the client's own subordinate line helps the client -- no mark of the other side's: left out
    # (it was «alternativa» by default until .40.12); an alternative qualification is the read's «alternatives»
    monkeypatch.setenv("FIT_VETO_HYPOTHESES", "false")
    s = _hyp_state()
    s["read"]["hypotheses"].append({"line": "subordinata", "institutions": ["appropriazione indebita"]})
    assert "other_side" not in O.material(s, VERIFIED)
    s["read"]["alternatives"] = [{"name": "appropriazione indebita", "why": "la cosa era stata prestata"}]
    s["read"]["hypotheses"] = []
    assert O.material(s, VERIFIED)["other_side_why"] == {"646 c.p.": "alternativa"}


def test_off_an_article_no_hypothesis_names_is_withheld_as_before(monkeypatch):
    monkeypatch.setenv("FIT_VETO_HYPOTHESES", "false")
    s = _hyp_state()
    s["read"]["hypotheses"] = [{"line": "controparte", "institutions": ["furto"]}]
    m = O.material(s, VERIFIED)
    assert "other_side" not in m and m["fit_rejected"] == ["646 c.p."]
    seen, call = _seen()
    out = O.write(s, VERIFIED, _rows("640 c.p.", "646 c.p."), "Caso.", "", call=call)
    assert len(seen) == 1 and "other_side" not in out


@__import__("pytest").fixture(autouse=True)
def _fit_withholds(monkeypatch):
    """79.19.40.16 (item 1): these tests pin the fit's «no» that withholds -- FIT_WITHHOLD true, the earlier default."""
    monkeypatch.setenv("FIT_WITHHOLD", "true")
