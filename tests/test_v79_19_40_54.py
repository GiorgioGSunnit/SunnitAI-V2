"""79.19.40.54 (WRITER_LINE_HOLDS): the opinion's main-line section argues the client's main line -- checked by code
after the writer, one rewrite at most, shared with WRITER_MUST_USE's. Synthetic drafts and views, invented facts: no
real note, no test case."""
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import pytest

from src.rag import must_use as MU
from src.rag import opinion_writer as O
from src.rag import verbose_logger

ROOT = Path(__file__).resolve().parent.parent
REF_53 = "10a46f4"          # VERSION 79.19.40.53: the reference the switch-off tests compare with

CASE = ("Alfa ha consegnato a Beta un carico di merci perché le custodisse. Beta le ha vendute a Gamma senza dire "
        "nulla ad Alfa. Alfa chiede che cosa può ottenere.")                                       # invented
TEXTS = [{"label": "901 c.c.", "rubrica": "Rubrica inventata 901", "text": "Testo inventato del 901."},
         {"label": "902 c.c.", "text": "Testo inventato del 902."},
         {"label": "903 c.c.", "text": "Testo inventato del 903."},
         {"label": "646 c.p.", "text": "Testo inventato del 646."},
         {"label": "52 c.p.", "rubrica": "Difesa legittima", "text": "Testo inventato del 52."}]
GIVEN = [t["label"] for t in TEXTS]
CLAIMANT = {"status": "ok", "analysis": {"side": "attore",
                                         "linea_principale": {"articolo": "901 c.c.", "stato": "verificata"},
                                         "linea_subordinata": {"articolo": "902 c.c.", "stato": "verificata"}}}
PAD = " Alfa non aveva mai autorizzato la vendita delle merci a nessuno." * 8
HOLDS = ("## 1. Linea principale: restituzione (art. 901 c.c.)\n\nAlfa può chiedere la restituzione perché Beta "
         "custodiva le merci." + PAD + "\n\n## 2. Linea subordinata\n\nIn subordine l'art. 902 c.c.\n\n## 3. Rischi\n\n"
         "Gamma può opporre l'acquisto.")
OTHER = ("## 1. Linea principale: vendita a terzi (art. 902 c.c.)\n\nAlfa può agire perché Beta ha venduto le merci a "
         "Gamma." + PAD + " Si veda anche l'art. 901 c.c.\n\n## 2. Rischi\n\nGamma può opporre l'acquisto.")
LATE = ("## 1. Linea principale\n\nAlfa può agire perché Beta ha venduto le merci a Gamma." + PAD +
        " La regola è quella dell'art. 901 c.c.\n\n## 2. Rischi\n\nGamma può opporre l'acquisto.")
REWRITE = ("## 1. Linea principale: restituzione (art. 901 c.c.)\n\nLa linea dell'assistito è l'art. 901 c.c.: Alfa "
           "può chiedere la restituzione perché Beta custodiva le merci. In subordine, Alfa può agire perché Beta ha "
           "venduto le merci a Gamma (art. 902 c.c.)." + PAD)


@pytest.fixture
def vlogged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("WRITER_LINE_HOLDS", "true")


class Call:
    def __init__(self, reply="", fail=None, delay=0.0):
        self.asked, self.reply, self.fail, self.delay = [], reply, fail, delay

    def __call__(self, messages, max_tokens):
        self.asked.append(messages)
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise self.fail
        return self.reply


def _line_log(vlogged):
    return [d for e, d in vlogged if e == MU.LINE_EVENT]


def _apply(body, call, verified=CLAIMANT, state=None):
    return MU.apply(state if state is not None else {"lang": "it"}, verified, body, GIVEN, TEXTS, CASE, call=call,
                    limit=100)


# --- the switch, the client's line -------------------------------------------------------------------------------------

def test_the_switch_and_the_setting_default():
    assert not MU.line_holds_on() and MU.head_chars() == 400 and MU.LINE_FLAG == "WRITER_LINE_HOLDS"


def test_a_claimant_s_line_is_the_lead():
    assert MU.client_line(CLAIMANT) == ("901 c.c.", MU.LINE_HOW_LEAD)


def test_a_civil_defendant_s_line_is_the_lead():
    v = {"analysis": {**CLAIMANT["analysis"], "side": "difesa"}}
    assert MU.client_line(v) == ("901 c.c.", MU.LINE_HOW_DEFENDANT)


ACCUSED = {"status": "ok", "penal": True, "settled_charge": "646 c.p.",
           "analysis": {"side": "difesa", "linea_principale": {"articolo": "646 c.p.", "stato": "verificata"},
                        "linea_difensiva": {"articolo": "52 c.p.", "stato": "verificata"}},
           "relabel": {"applied": True, "accusa": {"articolo": "646 c.p."}, "difesa": {"articolo": "52 c.p."},
                       "accuse": ["646 c.p."]}}


def test_an_accused_s_line_is_the_defence_never_the_charge():
    assert MU.client_line(ACCUSED) == ("52 c.p.", MU.LINE_HOW_DEFENCE)
    no_relabel = {**ACCUSED, "relabel": {"applied": False}}
    assert MU.client_line(no_relabel) == ("52 c.p.", MU.LINE_HOW_DEFENCE)          # the step's «linea difensiva»
    bare = {"penal": True, "analysis": {"side": "difesa",
                                        "linea_principale": {"articolo": "646 c.p.", "stato": "verificata"}}}
    assert MU.client_line(bare) == ("", MU.LINE_NOT_ACCUSED)
    only_accusa = {**bare, "relabel": {"applied": True, "accusa": {"articolo": "646 c.p."}, "difesa": None}}
    assert MU.client_line(only_accusa) == ("", MU.LINE_NOT_ACCUSED)


def test_no_client_line_no_check():
    from src.rag.line_step import FALLBACK_STATO
    failed = {"analysis": {"side": "attore", "linea_principale": {"articolo": "901 c.c.", "stato": FALLBACK_STATO}}}
    assert MU.client_line(None) == ("", MU.LINE_NOT_VIEW)
    assert MU.client_line({"analysis": {"side": "attore"}}) == ("", MU.LINE_NOT_LEAD)
    assert MU.client_line(failed) == ("", MU.LINE_NOT_FAILED)
    assert MU.client_line(CLAIMANT, {"no_lead_exposure": True}) == ("", MU.LINE_NOT_EXPOSED)


# --- the check ------------------------------------------------------------------------------------------------------------

def test_a_section_headed_on_the_line_holds():
    assert MU.line_holds(HOLDS, "901 c.c.", GIVEN) == {"section_found": True, "held": True, "why": MU.LINE_WHY_HOLDS}


def test_the_line_in_the_first_characters_holds_and_a_citation_starting_there_is_read_whole(monkeypatch):
    body = "## 1. Linea principale\n\nAlfa agisce ai sensi dell'art. 901 c.c. contro Beta." + PAD
    assert MU.line_holds(body, "901 c.c.", GIVEN)["held"]
    start = body.index("art. 901")
    monkeypatch.setenv("LINE_HOLDS_HEAD_CHARS", str(start + 3))
    assert MU.line_holds(body, "901 c.c.", GIVEN)["held"]                  # starts inside the window
    monkeypatch.setenv("LINE_HOLDS_HEAD_CHARS", "10")
    assert MU.line_holds(body, "901 c.c.", GIVEN)["why"] == MU.LINE_WHY_LATE.format(n=10)


def test_another_article_named_in_the_heading_fails():
    got = MU.line_holds(OTHER, "901 c.c.", GIVEN)
    assert got == {"section_found": True, "held": False, "why": MU.LINE_WHY_OTHER.format(other="902 c.c.")}


def test_the_line_only_further_down_fails():
    assert MU.line_holds(LATE, "901 c.c.", GIVEN)["why"] == MU.LINE_WHY_LATE.format(n=400)


def test_no_main_line_section_fails():
    got = MU.line_holds("## 1. Analisi\n\nAlfa agisce (art. 901 c.c.).", "901 c.c.", GIVEN)
    assert got == {"section_found": False, "held": False, "why": MU.LINE_WHY_NO_SECTION}


# --- the rewrite ----------------------------------------------------------------------------------------------------------

def test_holds_no_rewrite(on, vlogged):
    call = Call()
    assert _apply(HOLDS, call) == HOLDS and call.asked == []
    log = _line_log(vlogged)
    assert len(log) == 1 and log[0]["held_before"] and log[0]["held_after"] and not log[0]["rewritten"]
    assert log[0]["kept"] == "original" and not [e for e, _ in vlogged if e == MU.EVENT]      # WRITER_MUST_USE off


@pytest.mark.parametrize("body", [OTHER, LATE])
def test_another_article_leads_one_rewrite_kept_when_it_holds(on, vlogged, body):
    call = Call(REWRITE)
    out = _apply(body, call)
    assert len(call.asked) == 1 and out.startswith(REWRITE) and out.endswith("## 2. Rischi\n\nGamma può opporre "
                                                                             "l'acquisto.")
    system, human = call.asked[0][0].content, call.asked[0][-1].content
    assert system == MU.LINE_SYSTEM["it"]
    assert "PARTE COME SCRITTA:\n## 1. Linea principale" in human and "## 2. Rischi" not in human
    assert "LINEA PRINCIPALE DELL'ASSISTITO:\n- art. 901 c.c. (Rubrica inventata 901): Testo inventato del 901." in human
    assert "ALTRE LINEE:\n- art. 902 c.c.: linea subordinata" in human and CASE in human
    log = _line_log(vlogged)[0]
    assert log["client_line"] == "901 c.c." and log["section_found"] and not log["held_before"]
    assert log["rewritten"] and log["held_after"] and log["kept"] == "rewrite" and not log["shared_with_must_use"]
    assert log["why"] == MU.LINE_WHY_DONE


@pytest.mark.parametrize("reply,why", [
    ("## 1. Linea principale: vendita (art. 902 c.c.)\n\nAlfa può agire perché Beta ha venduto le merci a Gamma." + PAD
     + " Si veda anche l'art. 901 c.c. e ancora altro testo.", MU.LINE_WHY_STILL),
    ("## 1. Linea principale (art. 901 c.c.)\n\nBreve.", MU.WHY_SHORTER),
    ("## 1. Linea principale: restituzione (art. 901 c.c.)\n\nAlfa può chiedere la restituzione." + PAD + PAD,
     MU.WHY_DROPPED),
])
def test_a_rewrite_still_failing_shorter_or_dropping_keeps_the_original(on, vlogged, reply, why):
    call = Call(reply)
    assert _apply(OTHER, call) == OTHER and len(call.asked) == 1
    log = _line_log(vlogged)[0]
    assert log["rewritten"] and log["kept"] == "original" and not log["held_after"] and log["why"] == why


def test_the_accused_s_rewrite_names_the_charge_as_the_accusation_s_thesis(on, vlogged):
    body = ("## 1. Linea principale: appropriazione indebita (art. 646 c.p.)\n\nL'accusa contesta l'art. 646 c.p." + PAD
            + " La difesa invoca l'art. 52 c.p.\n\n## 2. Rischi\n\nCondanna.")
    reply = ("## 1. Linea principale: difesa legittima (art. 52 c.p.)\n\nLa difesa invoca l'art. 52 c.p. L'accusa "
             "contesta l'art. 646 c.p." + PAD + " Fine: la difesa regge sui fatti del caso.")
    call = Call(reply)
    out = _apply(body, call, ACCUSED)
    human = call.asked[0][-1].content
    assert "LINEA PRINCIPALE DELL'ASSISTITO:\n- art. 52 c.p. (Difesa legittima)" in human
    assert "- art. 646 c.p.: tesi dell'accusa, da contrastare" in human
    assert out.startswith(reply) and _line_log(vlogged)[0]["client_line"] == "52 c.p."


@pytest.mark.parametrize("verified", [None, {"penal": True, "analysis": {
    "side": "difesa", "linea_principale": {"articolo": "646 c.p.", "stato": "verificata"}}}])
def test_no_client_line_the_check_does_not_run(on, vlogged, verified):
    call = Call(REWRITE)
    assert _apply(OTHER, call, verified) == OTHER and call.asked == []
    log = _line_log(vlogged)[0]
    assert not log["ran"] and log["client_line"] == "" and log["kept"] == "original"


def test_the_institutes_form_runs_no_check(on, monkeypatch, vlogged):
    import test_v79_19_40_37 as T37
    monkeypatch.setenv("REQUEST_TYPES", "true")
    state = {**T37.R33._state(), "request_form": "istituti", "intake": {"form": "istituti", "blueprint": {"also": []}}}
    out, _ = T37._istituti_write(monkeypatch, "## Istituti di diritto sostanziale\nLa servitù (art. 1062 c.c.).", state)
    assert "## Istituti di diritto sostanziale" in out["text"] and not _line_log(vlogged)


@pytest.mark.parametrize("fail,delay", [(RuntimeError("giù"), 0.0), (None, 0.5)])
def test_a_failure_or_a_timeout_keeps_the_original(on, monkeypatch, vlogged, fail, delay):
    monkeypatch.setenv("MUST_USE_TIMEOUT_S", "0.1")
    call = Call(REWRITE, fail=fail, delay=delay)
    assert _apply(OTHER, call) == OTHER
    log = _line_log(vlogged)[0]
    assert log["kept"] == "original" and not log["rewritten"]
    assert log["why"] == (MU.WHY_TIMEOUT if delay else f"{MU.WHY_FAILED}: RuntimeError: giù")


# --- shared with WRITER_MUST_USE ------------------------------------------------------------------------------------------

@pytest.fixture
def both(monkeypatch, on):
    monkeypatch.setenv("WRITER_MUST_USE", "true")
    from src.rag import distinction_notes as DN
    monkeypatch.setattr(MU, "required", lambda st, v, g: {"articles": ["901 c.c.", "902 c.c.", "903 c.c."],
                                                          "pairs": [], "not_given": []})
    return DN


def test_both_failing_one_call_both_instructions_both_logged(both, vlogged):
    reply = REWRITE + " Rileva anche l'art. 903 c.c., perché Beta custodiva le merci."
    call = Call(reply)
    out = _apply(OTHER, call)
    assert len(call.asked) == 1 and out.startswith(reply)
    system, human = call.asked[0][0].content, call.asked[0][-1].content
    assert system == MU.LINE_SYSTEM["it"] + " " + MU.LINE_ADD["it"]
    assert "ARTICOLI DA AGGIUNGERE:\n- art. 903 c.c.: Testo inventato del 903." in human
    line = _line_log(vlogged)[0]
    must = [d for e, d in vlogged if e == MU.EVENT][0]
    assert line["shared_with_must_use"] and line["kept"] == "rewrite" and line["held_after"]
    assert must["shared_with_line"] and must["kept"] == "rewrite" and must["missing_after"] == []


def test_both_failing_the_line_guard_drops_the_shared_rewrite(both, vlogged):
    reply = OTHER.split("\n\n## 2.")[0] + " Rileva anche l'art. 903 c.c. e altro testo ancora."
    call = Call(reply)
    assert _apply(OTHER, call) == OTHER and len(call.asked) == 1
    line = _line_log(vlogged)[0]
    must = [d for e, d in vlogged if e == MU.EVENT][0]
    assert line["kept"] == must["kept"] == "original" and line["why"] == must["why"] == MU.LINE_WHY_STILL


def test_both_failing_the_must_use_guard_drops_the_shared_rewrite(both, vlogged):
    reply = ("## 1. Linea principale: restituzione (art. 901 c.c.)\n\nAlfa può chiedere la restituzione e rileva "
             "l'art. 903 c.c." + PAD + PAD)                     # 902 c.c., cited in the section, gone
    call = Call(reply)
    assert _apply(OTHER, call) == OTHER and len(call.asked) == 1
    must = [d for e, d in vlogged if e == MU.EVENT][0]
    assert must["why"] == MU.WHY_DROPPED and _line_log(vlogged)[0]["why"] == MU.WHY_DROPPED


def test_must_use_alone_finding_nothing_the_line_rewrite_alone(both, monkeypatch, vlogged):
    monkeypatch.setattr(MU, "required", lambda st, v, g: {"articles": ["901 c.c."], "pairs": [], "not_given": []})
    call = Call(REWRITE)
    assert _apply(OTHER, call).startswith(REWRITE)
    assert call.asked[0][0].content == MU.LINE_SYSTEM["it"]
    must = [d for e, d in vlogged if e == MU.EVENT][0]
    assert must["why"] == MU.WHY_NOTHING and "shared_with_line" not in must


def test_line_holding_must_use_alone_rewrites_as_on_53(both, monkeypatch, vlogged):
    call = Call(HOLDS.split("\n\n## 2.")[0] + " Rileva anche l'art. 903 c.c. con un fatto del caso.")
    _apply(HOLDS, call)
    assert call.asked[0][0].content == MU.REWRITE_SYSTEM["it"]
    assert _line_log(vlogged)[0]["held_before"] and not _line_log(vlogged)[0]["rewritten"]


# --- switch off: .53's module, from git --------------------------------------------------------------------------------------

def _module_53(tmp_path):
    src = subprocess.run(["git", "show", f"{REF_53}:src/rag/must_use.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    path = tmp_path / "must_use_53.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("src.rag._must_use53_ref", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "src.rag"
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("reply", [REWRITE + " Rileva anche l'art. 903 c.c. con un fatto.", "Breve.", None])
@pytest.mark.parametrize("body", [OTHER, HOLDS])
def test_switch_off_must_use_is_53_s(tmp_path, monkeypatch, body, reply):
    old = _module_53(tmp_path)
    monkeypatch.setenv("WRITER_MUST_USE", "true")
    req = lambda st, v, g: {"articles": ["901 c.c.", "902 c.c.", "903 c.c."], "pairs": [], "not_given": []}  # noqa
    results = []
    for mod in (old, MU):
        seen = []
        monkeypatch.setattr(verbose_logger, "vlog", lambda e, d=None, *a, seen=seen, **k: seen.append((e, d)))
        monkeypatch.setattr(mod, "required", req)
        call = Call(reply or "", fail=RuntimeError("giù") if reply is None else None)
        state = {"lang": "it"}
        out = mod.apply(state, CLAIMANT, body, GIVEN, TEXTS, CASE, call=call, limit=100)
        for x in seen:
            x[1].pop("seconds", None)
        state[MU.EVENT].pop("seconds", None)
        results.append((out, [[m.content for m in a] for a in call.asked], seen, state))
    assert results[0] == results[1]


def test_switch_off_the_writer_skips_the_check(monkeypatch, vlogged):
    import test_v79_19_40_37 as T37
    state = {**T37.R33._state()}
    T37._istituti_write(monkeypatch, OTHER, state)
    assert not _line_log(vlogged) and MU.LINE_EVENT not in state


# --- a full answer: the 79.15.0 civil fixture ---------------------------------------------------------------------------------

def _fixture_case(env):
    import test_v79_15_0_fixture_civil as CIVIL

    class C:
        pass
    c = C()
    for k in dir(CIVIL):
        if not k.startswith("__"):
            setattr(c, k, getattr(CIVIL, k))
    c.ENV = {**dict(getattr(CIVIL, "ENV", None) or {}), **env}
    return c


DRAFT = ("## 1. Linea principale: risoluzione (art. 1453 c.c.)\n\nAnna Corsi può chiedere la risoluzione del "
         "contratto." + PAD + " Può anche recedere ai sensi dell'art. 1385 c.c.\n\n## 2. Rischi\n\nLa controparte "
         "può contestare l'inadempimento.")
FIXED = ("## 1. Linea principale: recesso (art. 1385 c.c.)\n\nAnna Corsi può recedere ai sensi dell'art. 1385 c.c. "
         "ed esigere il doppio della caparra. In subordine può chiedere la risoluzione del contratto (art. 1453 c.c.)."
         + PAD)


def _full(monkeypatch, tmp_path, env):
    import _fixture_79_15_0 as H
    asked = []

    def call(messages, max_tokens):
        asked.append(messages)
        return FIXED if "PARTE COME SCRITTA" in messages[-1].content else DRAFT
    monkeypatch.setattr(O, "_default_call", call)
    monkeypatch.setenv("ARTICLE_PAIRS_DIR", str(tmp_path / "schede"))
    run = H.run(monkeypatch, tmp_path, _fixture_case({"OPINION_WRITER": "true", **env}))
    assert run["answer"].strip() and not [f for f in run["failed"] if not f.startswith(("decompose_fetch:",
                                                                                         "general_fetch:"))]
    return run, asked


def test_a_full_answer_rewrites_the_section_onto_the_client_s_line_logged_once(monkeypatch, tmp_path):
    run, asked = _full(monkeypatch, tmp_path, {"WRITER_LINE_HOLDS": "true"})
    line = [d for d, _ in run["by"].get(MU.LINE_EVENT) or []]
    assert len(line) == 1 and line[0]["client_line"] == "1385 c.c." and line[0]["kept"] == "rewrite"
    assert len([a for a in asked if "PARTE COME SCRITTA" in a[-1].content]) == 1
    assert "Linea principale: recesso (art. 1385 c.c.)" in run["state"]["opinion_writer"]["text"]
    print("WRITER_LINE_HOLDS_LINE", json.dumps(line[0], ensure_ascii=False))


def test_a_full_answer_switch_off_no_check_no_second_call(monkeypatch, tmp_path):
    run, asked = _full(monkeypatch, tmp_path, {})
    assert not run["by"].get(MU.LINE_EVENT) and not [a for a in asked if "PARTE COME SCRITTA" in a[-1].content]
    assert "Linea principale: risoluzione (art. 1453 c.c.)" in run["state"]["opinion_writer"]["text"]


# --- docs ---------------------------------------------------------------------------------------------------------------------

def test_the_flag_row_the_setting_and_the_copy():
    flags = (ROOT / "docs" / "FLAGS.md").read_text(encoding="utf-8")
    assert "| `WRITER_LINE_HOLDS` | false |" in flags and "| `LINE_HOLDS_HEAD_CHARS` |" in flags
    copy = (ROOT / "docs" / "copy_review.md").read_text(encoding="utf-8")
    for name in ("LINE_SYSTEM", "LINE_ADD", "LINE_HEAD", "LINE_WHY_HOLDS", "LINE_NOT_ACCUSED"):
        assert f"must_use.{name}" in copy
    assert "WRITER_LINE_HOLDS" in (ROOT / "docs" / "LIMITS.md").read_text(encoding="utf-8")
