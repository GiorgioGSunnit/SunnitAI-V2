"""29 Nov review, rows 119-120 (79.19.13): the opinion writer's view of the procedural section, and its section list.

Row 119: a line of the code-rendered procedural section that opens on an offence (a c.p. article from 241 on) the
grader graded below 2 and the writer was not given is left out of what the writer reads and of what its checks let it
cite; every other line stays (prescription, complaint, probation, plea, civil terms). Row 120: the system text asks
for four parts, the procedural one being the code's appended section 5. Made-up lines, no model, no database."""
from src.rag import opinion_writer as ow

BLOCK = "\n".join([
    "- Rapina (art. 628 c.p.): procedibile d'ufficio; competenza: tribunale collegiale (art. 33-bis c.p.p.)",
    "- Furto con destrezza (art. 624-bis c.p.): procedibile d'ufficio; competenza: tribunale monocratico (art. 33-ter c.p.p.)",
    "- querela: termine di 3 mesi dalla notizia del fatto (art. 124 c.p.)",
    "- Da verificare: il caso non dice la data del fatto. Da essa decorre la prescrizione (art. 157 c.p.)",
    "- Applicazione della pena su richiesta (art. 444 c.p.p.): possibile",
    "- prescrizione ordinaria (diritti da contratto): termine di 10 anni (art. 2946 c.c.)",
    "Termini: nessun termine calcolato",
])
RECORDS = {"628 c.p.": {"grade": 3}, "624-bis c.p.": {"grade": 1}, "157 c.p.": {"grade": 0},
           "444 c.p.p.": {"grade": 1}, "2946 c.c.": {"grade": 1}}


def test_a_rejected_offence_line_is_left_out_of_the_writers_view():
    view = ow.writer_rendered(BLOCK, ["628 c.p."], RECORDS)
    assert "624-bis" not in view
    assert view.count("\n") == BLOCK.count("\n") - 1


def test_every_other_line_stays():
    view = ow.writer_rendered(BLOCK, ["628 c.p."], RECORDS)
    for kept in ("art. 628 c.p.", "art. 124 c.p.", "art. 157 c.p.", "art. 444 c.p.p.", "art. 2946 c.c.", "Termini:"):
        assert kept in view


def test_a_given_offence_stays_whatever_its_grade():
    assert "624-bis" in ow.writer_rendered(BLOCK, ["628 c.p.", "624-bis c.p."], RECORDS)


def test_an_offence_the_grader_never_saw_stays():
    assert "624-bis" in ow.writer_rendered(BLOCK, ["628 c.p."], {"628 c.p.": {"grade": 3}})


def test_an_offence_graded_2_stays():
    assert "624-bis" in ow.writer_rendered(BLOCK, ["628 c.p."], {**RECORDS, "624-bis c.p.": {"grade": 2}})


def test_the_check_no_longer_lets_the_rejected_offence_through():
    view = ow.writer_rendered(BLOCK, ["628 c.p."], RECORDS)
    text = "La linea è il furto con destrezza (art. 624-bis c.p.). La rapina (art. 628 c.p.) non regge."
    out, log = ow.checks(text, ["628 c.p."], view, None)
    assert "624-bis" not in out and "628" in out
    assert log["articles_removed"] and log["articles_removed"][0]["articles"] == ["624-bis c.p."]


def test_the_procedural_articles_of_the_view_are_no_longer_citable():
    # 79.19.38.1 (row 155): the material given only -- section 5 prints the view's articles itself
    view = ow.writer_rendered(BLOCK, ["628 c.p."], RECORDS)
    out, log = ow.checks("Si può chiedere il patteggiamento (art. 444 c.p.p.).", ["628 c.p."], view, None)
    assert "444" not in out and log["articles_removed"][0]["articles"] == ["444 c.p.p."]
    out, log = ow.checks("Si può chiedere il patteggiamento (art. 444 c.p.p.).", ["628 c.p.", "444 c.p.p."], view, None)
    assert "444" in out and not log["articles_removed"]


def test_the_writer_reads_the_view(monkeypatch):
    monkeypatch.setenv("GATES_LEGACY", "true")      # v79.19.35: the writer's withholding, restored (tests/test_v79_19_35)
    seen = {}

    def call(messages, max_tokens):
        seen["human"] = messages[1].content
        return "La rapina (art. 628 c.p.) non regge."
    state = {"records": {"628 c.p.": {"grade": 3}, "624-bis c.p.": {"grade": 1}}}
    monkeypatch.setattr(ow, "reserve_rows", lambda state: [])
    rows = [{"_article": ("628", "c.p."), "s": {"plain_text": "Chiunque, per procurare a sé o ad altri un ingiusto profitto"}}]
    out = ow.write(state, None, rows, "caso", BLOCK, call=call, fetch=lambda keys: [])
    assert "624-bis" not in seen["human"] and "art. 157 c.p." in seen["human"]
    assert out["text"] and not out["checks"]["articles_removed"]


def test_the_system_text_asks_for_four_parts_and_leaves_procedure_to_section_5():
    assert "(4) i rischi" in ow.SYSTEM and "(5)" not in ow.SYSTEM
    assert "profili processuali essenziali" not in ow.SYSTEM
    assert ow.final_text("1. ...", "blocco").count("**5. ") == 1
