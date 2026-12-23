"""79.19.40.61: part A -- the side reading repaired, under CLIENT_POSITION_ALWAYS (default off) -- and part B, the notes'
self-test (scripts/notes_selftest.py). Invented parties, cases and notes only: no real note, no test case."""
import json

import pytest

from src.rag import act_choice as AC
from src.rag import analysis_step as AS
from src.rag import client_position as CP
from src.rag import verbose_logger
from src.rag import writer_plan as WP


@pytest.fixture
def vlogged(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, *a, **k: seen.append((event, data)))
    return seen


@pytest.fixture
def side_on(monkeypatch):
    monkeypatch.setenv("CLIENT_POSITION", "true")
    monkeypatch.setenv(CP.ALWAYS_FLAG, "true")


def _one(vlogged, event):
    got = [d for e, d in vlogged if e == event]
    assert len(got) == 1, (event, [e for e, _ in vlogged])
    return got[0]


def _dicts(case, request=()):
    out = [{"id": f"S{i}", "text": t, "source": "caso"} for i, t in enumerate(case, 1)]
    out += [{"id": f"R{i}", "text": t, "source": "richiesta"} for i, t in enumerate(request, 1)]
    return out


def _run(monkeypatch, replies, case, request=(), state=None, parties=()):
    """run_always on invented sentences; the model answers by the call's system text (A, B, C, N for the name)."""
    dicts = _dicts(case, request)
    monkeypatch.setattr(CP, "sentence_dicts", lambda st: dicts)
    monkeypatch.setattr(CP, "frame_parties", lambda st: list(parties))
    asked = []

    def call(m, t):
        system = m[0].content
        which = "A" if system == CP.SYSTEM_A else "B" if system.startswith(CP.SYSTEM_B_HEAD) else \
            "C" if system == CP.SYSTEM_C else "N"
        asked.append((which, system))
        got = replies.get(which, {})
        return got if isinstance(got, str) else json.dumps(got)
    st = state if state is not None else {}
    rec = CP.run_always(st, call)
    return st, rec, asked


# --- A1: the id is the leading token --------------------------------------------------------------------------------

@pytest.mark.parametrize("raw,want", [
    ("S1", ("S1", "", "ok")), ("S3 Tizio, che già impugnava", ("S3", "Tizio, che già impugnava", "ok")),
    ("s12: «Ugo Neri paga»", ("S12", "«Ugo Neri paga»", "ok")), ("R2.", ("R2", "", "ok")),
    ("(S4) testo", ("S4", "testo", "ok")), ("la prima frase", ("", "", CP.ID_UNREADABLE)),
    ("Sempronio", ("", "", CP.ID_UNREADABLE)), ("", ("", "", "empty")), (None, ("", "", "empty"))])
def test_parse_id(raw, want):
    assert CP.parse_id(raw) == want


CASE1 = ["La Procura ha iscritto Ugo Neri nel registro degli indagati per lesioni ai danni di Pia Sarti.",
         "Pia Sarti dice di essere stata spinta da Ugo Neri durante una lite in cortile."]


def test_text_after_the_id_keeps_reading_b(side_on, monkeypatch, vlogged):
    a = {"procedimenti": [{"id": "P1", "tipo": "procedimento_penale", "promosso_da": "lo Stato", "contro": "Ugo Neri",
                           "stato": "pendente", "frase": "S1 La Procura ha iscritto Ugo Neri"}]}
    b = {"posizione": "accusato", "frase": "S1 Ugo Neri, indagato per lesioni, …"}
    st, rec, _ = _run(monkeypatch, {"A": a, "B": b}, CASE1, ["Sei il difensore di Ugo Neri."])
    got = _one(vlogged, CP.EVENT)
    assert got["reading_b"]["position"] == "accusato" and got["reading_b"]["sentence"] == "S1"
    assert got["reading_b"]["id_parse"] == "ok" and got["reading_b"]["quote"].startswith("Ugo Neri")
    assert got["reading_a"]["position"] == "accusato" and rec["decided_by"] == "agree"


def test_unreadable_id_is_logged_never_silent(side_on, monkeypatch, vlogged):
    a = {"procedimenti": [{"id": "P1", "tipo": "procedimento_penale", "promosso_da": "lo Stato", "contro": "Ugo Neri",
                           "stato": "pendente", "frase": "S1"}],
         "condotte": [{"autore": "Ugo Neri", "offeso": "Pia Sarti", "frase": "nella seconda frase"}]}
    b = {"posizione": "accusato", "frase": "la frase dove si parla dell'indagine"}
    st, rec, _ = _run(monkeypatch, {"A": a, "B": b}, CASE1, ["Sei il difensore di Ugo Neri."])
    got = _one(vlogged, CP.EVENT)
    assert got["reading_b"]["id_parse"] == CP.ID_UNREADABLE
    assert got["reading_b"]["id_raw"] == "la frase dove si parla dell'indagine"
    assert got["reading_b"]["position"] == "" and got["reading_b"]["why_empty"] == CP.B_EMPTY["id"]
    assert got["reading_a"]["id_parse"] == CP.ID_UNREADABLE and got["reading_a"]["id_raw"] == ["nella seconda frase"]
    assert any(d["why"] == CP.DROP_ID for d in got["dropped"])
    assert rec["decided_by"] == "a_only" and rec["position"] == "accusato"


# --- A2: the order of evidence ----------------------------------------------------------------------------------------

def test_contradictory_criminal_answer_reads_accusato(side_on, monkeypatch, vlogged):
    a = {"procedimenti": [{"id": "P1", "tipo": "procedimento_penale", "promosso_da": "lo Stato", "contro": "Ugo Neri",
                           "stato": "pendente", "frase": "S1"}],
         "assistito": [{"procedimento": "P1", "posizione": "lo_ha_promosso", "frase": "S1"}],
         "condotte": [{"autore": "Ugo Neri", "offeso": "Pia Sarti", "frase": "S2"}]}
    st, rec, _ = _run(monkeypatch, {"A": a, "B": {"posizione": "accusato", "frase": "S1"}}, CASE1,
                      ["Assunte le vesti del difensore di Ugo Neri, scrivi il parere."])
    got = _one(vlogged, CP.EVENT)
    assert got["reading_a"]["position"] == "accusato" and got["evidence_rule"] == "1"
    assert got["self_contradiction"] == [{"proceeding": "P1", "posizione": "lo_ha_promosso",
                                          "promosso_da": "lo Stato", "contro": "Ugo Neri"}]
    assert rec["position"] == "accusato"


MUTUAL = ["Durante una lite in cortile Ugo Neri ha colpito Pia Sarti con un bastone.",
          "Pia Sarti ha a sua volta graffiato Ugo Neri al volto."]
A_MUTUAL = {"condotte": [{"autore": "Ugo Neri", "offeso": "Pia Sarti", "frase": "S1"},
                         {"autore": "Pia Sarti", "offeso": "Ugo Neri", "frase": "S2"}]}


def test_mutual_conduct_with_defence_wording_is_accusato():
    got = CP.reading_a(A_MUTUAL, "Ugo Neri", list(zip(["S1", "S2"], MUTUAL)), {}, [], CP.AREA_PENAL, "",
                       CP.defence_wording(["Elabora la strategia difensiva per Ugo Neri."]))
    assert got["position"] == "accusato" and got["evidence_rule"] == "2"


def test_mutual_conduct_without_defence_wording_lets_b_decide(side_on, monkeypatch, vlogged):
    got = CP.reading_a(A_MUTUAL, "Ugo Neri", list(zip(["S1", "S2"], MUTUAL)), {}, [], CP.AREA_PENAL, "", False)
    assert got["position"] == "" and got["evidence_rule"] == "2_open"
    assert {e["client_is"] for e in got["entries"]} == {"accusato", "offeso"}
    st, rec, _ = _run(monkeypatch, {"A": A_MUTUAL, "B": {"posizione": "offeso", "frase": "S2"}}, MUTUAL,
                      ["Parere per Ugo Neri."])
    assert rec["position"] == "offeso" and rec["decided_by"] == "b_only"
    assert rec["primary"]["sentence"] == "S2"


def test_mutual_conduct_in_a_civil_area_goes_on_to_the_claim():
    reply = dict(A_MUTUAL, pretese=[{"chi_pretende": "Ugo Neri", "verso_chi": "Pia Sarti", "frase": "S1"}])
    got = CP.reading_a(reply, "Ugo Neri", list(zip(["S1", "S2"], MUTUAL)), {}, [], CP.AREA_CIVIL, "", False)
    assert got["position"] == "promotore" and got["evidence_rule"] == "5"
    assert {x["position"] for x in got["outside_area"]} == {"accusato"}


@pytest.mark.parametrize("reply,want,rule", [
    ({"procedimenti": [{"id": "P1", "tipo": "causa_civile", "promosso_da": "Pia Sarti", "contro": "Ugo Neri",
                        "stato": "pendente", "frase": "S1"}]}, "resistente", "4"),
    ({"pretese": [{"chi_pretende": "Ugo Neri", "verso_chi": "Pia Sarti", "frase": "S1"}]}, "promotore", "5"),
    ({"interessati": [{"chi": "Ugo Neri", "riguarda": "Q1", "con_chi": "proprio", "frase": "S1"}]}, "terzo", "6")])
def test_the_later_rules(reply, want, rule):
    sents = [("S1", "Pia Sarti ha citato in giudizio Ugo Neri per il canone non pagato.")]
    got = CP.reading_a(reply, "Ugo Neri", sents, {}, [], CP.AREA_CIVIL)
    assert got["position"] == want and got["evidence_rule"] == rule


# --- A3: the area's positions -----------------------------------------------------------------------------------------

TENDER = ["Il Comune di Valtorre ha aggiudicato l'appalto della mensa scolastica a Ristoro Verde S.r.l.",
          "La seconda classificata, Cucine Alte S.p.A., ha impugnato l'aggiudicazione davanti al TAR contro il Comune.",
          "Durante la gara un dipendente di Ristoro Verde S.r.l. avrebbe falsificato un certificato."]


def test_non_criminal_case_never_accusato_or_offeso(side_on, monkeypatch, vlogged):
    a = {"condotte": [{"autore": "Ristoro Verde S.r.l.", "offeso": "Comune di Valtorre", "frase": "S3"}],
         "procedimenti": [{"id": "P1", "tipo": "ricorso_amministrativo", "promosso_da": "Cucine Alte S.p.A.",
                           "contro": "Comune di Valtorre", "stato": "pendente", "frase": "S2"}],
         "interessati": [{"chi": "Ristoro Verde S.r.l.", "riguarda": "P1", "con_chi": "con_chi_resiste",
                          "frase": "S1"}]}
    st, rec, asked = _run(monkeypatch, {"A": a, "B": {"posizione": "accusato", "frase": "S3"}}, TENDER,
                          ["Sei il legale di Ristoro Verde S.r.l."], state={"intake": {"rito": "amministrativo"}})
    got = _one(vlogged, CP.EVENT)
    assert got["area"] == CP.AREA_CIVIL and got["positions_offered"] == ["promotore", "resistente", "terzo",
                                                                          "nessun_assistito"]
    b_system = next(s for w, s in asked if w == "B")
    assert "accusato" not in b_system and "offeso" not in b_system
    assert got["reading_a"]["outside_area"][0]["position"] == "accusato"
    assert got["reading_b"]["position"] == "" and got["reading_b"]["why_empty"] == CP.B_EMPTY["area"]
    assert rec["position"] not in ("accusato", "offeso")


@pytest.mark.parametrize("state,want", [
    ({"intake": {"rito": "penale_gdp"}}, CP.AREA_PENAL), ({"intake": {"rito": "lavoro"}}, CP.AREA_CIVIL),
    ({"intake": {"rito": "sconosciuto"}}, CP.AREA_UNKNOWN), ({}, CP.AREA_UNKNOWN)])
def test_area_of(state, want):
    assert CP.area_of(state)[0] == want


def test_area_mixed_when_frame_and_request_differ(monkeypatch):
    from src.rag import case_frame
    monkeypatch.setattr(case_frame, "held", lambda st: {"frame": {}})
    monkeypatch.setattr(case_frame, "bound", lambda st, field, *a: "penale" if field == "rito" else None)
    assert CP.area_of({"intake": {"rito": "civile"}}) == (CP.AREA_MIXED, "quadro+richiesta")


# --- A4: the third party ----------------------------------------------------------------------------------------------

A_TENDER = {"procedimenti": [{"id": "P1", "tipo": "procedura_autorita", "promosso_da": "Comune di Valtorre",
                              "contro": "Ristoro Verde S.r.l.", "stato": "deciso", "frase": "S1"}],
            "pretese": [{"id": "Q1", "chi_pretende": "Cucine Alte S.p.A.", "verso_chi": "Comune di Valtorre",
                         "frase": "S2"}],
            "interessati": [{"chi": "Ristoro Verde S.r.l.", "riguarda": "Q1", "con_chi": "con_chi_resiste",
                             "frase": "S1 Il Comune di Valtorre ha aggiudicato …"}]}


def test_tender_winner_is_a_third_party_with_who_resists(side_on, monkeypatch, vlogged):
    st = {"intake": {"rito": "amministrativo"}, "frame": {"frame": {}}, "posture": {}}
    st, rec, _ = _run(monkeypatch, {"A": A_TENDER, "B": {"posizione": "terzo", "frase": "S1"}}, TENDER[:2],
                      ["Sei il legale di Ristoro Verde S.r.l."], state=st)
    got = _one(vlogged, CP.EVENT)
    assert rec["position"] == "terzo" and rec["stands_with"] == "resistente" and got["stands_with"] == "resistente"
    assert got["evidence_rule"] == "6" and got["interessati"][0]["stands_with"] == "resistente"
    assert CP.side_line(st) == ("Il parere è scritto per Ristoro Verde S.r.l., terzo interessato, dalla parte di chi "
                                "resiste.")
    assert CP.of_record(rec) == ("terzo", "difesa")
    # the line step's side (analysis_step.client_side on the stamped frame) reads him as resisting
    assert AS.client_side(st["frame"]["frame"])[0] == AS.SIDE_DEFENCE
    # the act table too
    CP.settle(st)
    assert AC.side_reading(st, st["posture"])["side"] == "difesa"


def test_third_party_with_the_accused_orders_by_pena(side_on, monkeypatch):
    case = ["La Procura procede contro Ugo Neri per lesioni stradali.",
            "La Viaria Assicurazioni S.p.A. è citata come responsabile civile accanto a Ugo Neri."]
    a = {"procedimenti": [{"id": "P1", "tipo": "procedimento_penale", "promosso_da": "lo Stato",
                           "contro": "Ugo Neri", "stato": "pendente", "frase": "S1"}],
         "interessati": [{"chi": "Viaria Assicurazioni S.p.A.", "riguarda": "P1", "con_chi": "con_chi_resiste",
                          "frase": "S2"}]}
    st, rec, _ = _run(monkeypatch, {"A": a, "B": {"posizione": "terzo", "frase": "S2"}}, case,
                      ["Sei il legale di Viaria Assicurazioni S.p.A."], state={"intake": {"rito": "penale"}})
    assert rec["position"] == "terzo" and WP.accused(st)
    assert CP.side_line(st).endswith("terzo interessato nel procedimento penale, dalla parte della difesa.")


# --- A5: the client's name --------------------------------------------------------------------------------------------

def test_role_noun_with_a_proper_name(monkeypatch):
    monkeypatch.setattr(CP, "frame_parties", lambda st: [{"nome": "Comando dei carabinieri"}, {"nome": "Sempronio"}])
    dicts = _dicts(["Il carabiniere Sempronio ha fermato un'auto; il Comando dei carabinieri lo ha poi sospeso."],
                   ["Assunte le vesti del difensore del carabiniere Sempronio, redigi il parere."])
    assert CP.client_from_request({}, dicts) == {"client": "Sempronio", "kind": "vesti", "role": "carabiniere"}


def test_role_noun_without_a_name(monkeypatch):
    monkeypatch.setattr(CP, "frame_parties", lambda st: [])
    dicts = _dicts(["Il committente ha contestato all'appaltatore i ritardi nella consegna dei lavori."],
                   ["Assunte le vesti del legale dell'appaltatore, scrivi il parere."])
    assert CP.client_from_request({}, dicts) == {"client": "appaltatore", "kind": "vesti", "role": "appaltatore"}
    # a frame party described with the noun (plural too) is the client
    monkeypatch.setattr(CP, "frame_parties", lambda st: [{"nome": "Ugo Neri", "ruolo_nel_fatto": "appaltatori"},
                                                         {"nome": "Pia Sarti", "ruolo_nel_fatto": "committente"}])
    assert CP.client_from_request({}, dicts) == {"client": "Ugo Neri", "kind": "vesti:appaltatore",
                                                 "role": "appaltatore"}


def test_role_noun_client_is_checked_on_the_noun(side_on, monkeypatch, vlogged):
    case = ["Il committente ha citato in giudizio gli appaltatori per i ritardi nella consegna."]
    a = {"procedimenti": [{"id": "P1", "tipo": "causa_civile", "promosso_da": "il committente",
                           "contro": "gli appaltatori", "stato": "pendente", "frase": "S1"}]}
    st, rec, _ = _run(monkeypatch, {"A": a, "B": {"posizione": "resistente", "frase": "S1"}},
                      case, ["Assunte le vesti del legale dell'appaltatore, scrivi il parere."],
                      state={"intake": {"rito": "civile"}})
    got = _one(vlogged, CP.EVENT)
    assert got["client"] == "appaltatore" and got["client_role"] == "appaltatore"
    assert rec["position"] == "resistente" and rec["decided_by"] == "agree" and got["reading_b"]["names_client"]
    assert CP.side_line(st) == ("Il parere è scritto per la parte indicata come appaltatore, contro cui la pretesa è "
                                "rivolta.")


def test_blueprint_name_absent_from_the_text_is_discarded(side_on, monkeypatch, vlogged):
    case = ["Ugo Neri ha comprato un'auto usata da Pia Sarti, che ha nascosto un difetto del motore."]
    st = {"intake": {"blueprint": {"client": "Tizio"}, "rito": "civile"}}
    st, rec, asked = _run(monkeypatch, {"N": {"assistito": "Ugo Neri", "frase": "S1"},
                                        "A": {"pretese": [{"chi_pretende": "Ugo Neri", "verso_chi": "Pia Sarti",
                                                           "frase": "S1"}]},
                                        "B": {"posizione": "promotore", "frase": "S1"}}, case, state=st)
    got = _one(vlogged, CP.EVENT)
    assert got["client_discarded"] == [{"from": "blueprint", "name": "Tizio", "why": CP.DROP_ABSENT}]
    assert got["client"] == "Ugo Neri" and got["client_from"] == "modello" and rec["position"] == "promotore"


def test_request_pattern_beats_the_blueprint(side_on, monkeypatch, vlogged):
    case = ["Ugo Neri ha comprato un'auto usata da Pia Sarti."]
    st = {"intake": {"blueprint": {"client": "Pia Sarti"}, "rito": "civile"}}
    _run(monkeypatch, {"A": {}, "B": {}}, case, ["Sei il legale di Ugo Neri."], state=st)
    assert _one(vlogged, CP.EVENT)["client"] == "Ugo Neri"


@pytest.mark.parametrize("text,kind", [
    ("Assisto Ugo Neri nella vertenza.", "assisto"),
    ("Il mio assistito Ugo Neri chiede un parere.", "mio_assistito"),
    ("Il mio cliente, Ugo Neri, chiede un parere.", "mio_assistito"),
    ("La mia assistita Ugo Neri chiede un parere.", "mio_assistito"),
    ("La mia cliente Ugo Neri chiede un parere.", "mio_assistito"),
    ("Difendo Ugo Neri in questo processo.", "difendo"),
    ("Scrivo per conto di Ugo Neri.", "per_conto")])
def test_each_new_request_pattern(text, kind, monkeypatch):
    monkeypatch.setattr(CP, "frame_parties", lambda st: [])
    dicts = _dicts(["Ugo Neri ha comprato un'auto da Pia Sarti."], [text])
    assert CP.client_from_request({}, dicts) == {"client": "Ugo Neri", "kind": kind, "role": ""}


def test_names_client_accepts_the_role_noun():
    assert CP.names_client("Il carabiniere ha fermato l'auto.", "Sempronio", "carabiniere")
    assert not CP.is_client("i carabinieri", "Sempronio", "carabiniere")      # a named client: never by the noun


# --- A6: every branch of the decision ---------------------------------------------------------------------------------

A_ACC = {"procedimenti": [{"id": "P1", "tipo": "procedimento_penale", "promosso_da": "lo Stato", "contro": "Ugo Neri",
                           "stato": "pendente", "frase": "S1"}]}


@pytest.mark.parametrize("replies,want,by", [
    ({"A": A_ACC, "B": {"posizione": "accusato", "frase": "S1"}}, "accusato", "agree"),
    ({"A": A_ACC, "B": {}}, "accusato", "a_only"),
    ({"A": {}, "B": {"posizione": "offeso", "frase": "S2"}}, "offeso", "b_only"),
    ({"A": A_ACC, "B": {"posizione": "offeso", "frase": "S2"}, "C": {"posizione": "offeso", "frase": "S2"}},
     "offeso", "majority"),
    ({"A": A_ACC, "B": {"posizione": "offeso", "frase": "S2"}, "C": {"posizione": "terzo", "frase": "S2"}},
     "offeso", "low_confidence"),
    # undetermined, how it can still happen: A's only entry dropped (its sentence does not name the client) and B's
    # position rests on a sentence that does not name him either
    ({"A": {"condotte": [{"autore": "Ugo Neri", "offeso": "Pia Sarti", "frase": "S3"}]},
      "B": {"posizione": "accusato", "frase": "S3"}}, CP.UNDETERMINED, "undetermined")])
def test_every_branch_of_the_decision(side_on, monkeypatch, vlogged, replies, want, by):
    case = CASE1 + ["Il cortile è di proprietà comune."]
    st, rec, asked = _run(monkeypatch, replies, case, ["Sei il legale di Ugo Neri."], state={"intake": {"rito": "penale"}})
    got = _one(vlogged, CP.EVENT)
    assert rec["position"] == want and rec["decided_by"] == by
    assert ("C" in [w for w, _ in asked]) == (by in ("majority", "low_confidence"))
    if by == "a_only":
        assert got["reading_b"]["why_empty"] == CP.B_EMPTY["error"]
    for key in ("area", "positions_offered", "client_role", "self_contradiction", "interessati", "stands_with",
                "evidence_rule"):
        assert key in got


def test_no_client(side_on, monkeypatch, vlogged):
    st, rec, asked = _run(monkeypatch, {"N": {"assistito": "", "frase": ""}}, ["Ugo Neri e Pia Sarti litigano."])
    assert rec["decided_by"] == "no_client" and CP.side_line(st) == CP.SIDE_LINE_NO_CLIENT
    assert [w for w, _ in asked] == ["N"]


# --- the exact side lines, per area -----------------------------------------------------------------------------------

def side_lines():
    """{area: {position (stands_with): line}} for «Ugo Neri» -- what the report prints."""
    out = {}
    for area, positions in CP.POSITIONS_BY_AREA.items():
        lines = {}
        for p in positions:
            if p == CP.NO_CLIENT:
                continue
            for sw in ((None,) if p != "terzo" else (None, "promotore", "resistente", "proprio")):
                rec = {"client": "Ugo Neri", "position": p, "decided_by": "agree", "area": area,
                       **({"stands_with": sw} if sw else {})}
                lines[p + (f" ({sw})" if sw else "")] = rec
        out[area] = lines
    return out


def test_side_lines_follow_the_area(side_on):
    for area, recs in side_lines().items():
        for key, rec in recs.items():
            line = CP.side_line({CP.KEY: rec})
            assert line.startswith("Il parere è scritto per Ugo Neri, ") and line.endswith(".")
            if area == CP.AREA_CIVIL:
                assert "addebita" not in line and "offesa" not in line
            if area == CP.AREA_PENAL:
                assert "pretesa" not in line


# --- off: .60 -----------------------------------------------------------------------------------------------------------

def test_always_off_runs_the_59_reading(monkeypatch):
    monkeypatch.setenv("CLIENT_POSITION", "true")
    monkeypatch.delenv(CP.ALWAYS_FLAG, raising=False)
    dicts = _dicts(CASE1)
    monkeypatch.setattr(CP, "sentence_dicts", lambda st: dicts)
    monkeypatch.setattr(CP, "frame_parties", lambda st: [])
    monkeypatch.setattr(CP, "client_name", lambda st: "Ugo Neri")
    seen = []
    rec = CP.run({}, lambda m, t: seen.append(m[0].content) or "{}")
    assert seen == [CP.SYSTEM] and "area" not in rec and CP.side_line({CP.KEY: rec}) == ""
    assert CP.of_record({"verified": True, "primary": {"client_is": "terzo", "kind": "altro"}}) == ("terzo", "neutro")
    assert CP.terzo_side({CP.KEY: {"position": "terzo", "stands_with": "resistente"}}) == ""


# === part B: scripts/notes_selftest.py ===================================================================================

import importlib.util
import os
import re

from src.rag import defensive_generation as DG
from src.rag import distinction_notes as DN
from src.rag import reading_store as RS

_SPEC = importlib.util.spec_from_file_location("notes_selftest", os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "scripts", "notes_selftest.py"))
NS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(NS)


def _note(nid, facts, groups=(("1385 c.c.",),), not_facts=(), branches=None, lead=None, title=""):
    n = {"id": nid, "title": title or f"Nota inventata {nid}", "rito": ["civile"], "groups": [list(g) for g in groups],
         "facts": list(facts), "text": f"Testo inventato della nota {nid}.", "status": "approved"}
    if not_facts:
        n["not_facts"] = list(not_facts)
    if branches:
        n["branches"] = branches
    if lead:
        n["lead"] = lead
    return n


NOTES_B = [
    _note("n_ok", ["Il caso parla di caparra."]),
    _note("n_miss", ["Il caso parla di recesso.", "Il caso parla di termine."], groups=(("1373 c.c.",),)),
    _note("n_wide", ["Il caso parla di contratto."], groups=(("1321 c.c.",),), lead=["1321 c.c."]),
    _note("n_branch", ["Il caso parla di appalto."], groups=(("1655 c.c.", "1667 c.c.", "1662 c.c."),),
          branches=[{"id": "difetti", "label": "Difformità e vizi", "when": ["Il caso parla di difetti."],
                     "lead": "1667 c.c."},
                    {"id": "ritardo", "label": "Ritardo nell'esecuzione", "when": ["Il caso parla di ritardo."],
                     "lead": "1662 c.c."}]),
    _note("n_free", ["Il caso parla di donazione."], groups=(("769 c.c.",),)),
]
CASES_B = [
    {"id": "c1", "traccia": "Ugo Neri ha versato una caparra per un contratto di vendita.", "fonte": "inventata"},
    {"id": "c2", "traccia": "Pia Sarti ha esercitato il recesso dal contratto.", "valutazione": 7},
    {"id": "c3", "traccia": "Il contratto di locazione tra Ugo Neri e Pia Sarti è scaduto."},
    {"id": "c4", "traccia": "L'appalto affidato a Edil Sud presenta difetti nelle opere."},
    {"id": "c5", "traccia": "L'appalto affidato a Edil Sud è in ritardo."},
    {"id": "c6", "traccia": "L'appalto affidato a Edil Sud presenta difetti. Le opere sono anche in ritardo."},
]
MAP_B = {
    "n_ok": {"own": [{"case": "c1", "branch": None}], "other": [{"case": "c5"}]},
    "n_miss": {"own": [{"case": "c2", "branch": None}], "other": [{"case": "c4"}]},
    "n_wide": {"own": [{"case": "c1"}], "other": [{"case": "c3"}, {"case": "c2"}]},
    "n_branch": {"own": [{"case": "c4", "branch": "difetti"}, {"case": "c5", "branch": "difetti"},
                         {"case": "c6", "branch": "difetti"}, {"case": "c3", "branch": "difetti"}],
                 "other": [{"case": "c9"}]},
}


class FakeModel:
    """Answers NOTE_FACTS_EACH's call: a fact («Il caso parla di X.») is on the first sentence holding X."""

    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail or {}          # {(note id, case word): times to fail}

    def __call__(self, messages, max_tokens):
        human = messages[1].content
        self.calls.append({"system": messages[0].content, "human": human, "max_tokens": max_tokens})
        sents = re.findall(r"^(S\d+) (.*)$", human, re.M)
        for (nid, word), n in list(self.fail.items()):
            if n and word in human and f"nota {nid}".lower() in human.lower():
                self.fail[(nid, word)] = n - 1
                raise TimeoutError("invented timeout")
        out = []
        for label, block in re.findall(r"\[Nota ([A-Z])\]\n(.*?)(?=\n\n\[Nota |\Z)", human, re.S):
            obj = {"nota": label}
            for key, word in re.findall(r"^((?:[FN]\d+)|(?:B\d+\.W\d+)) Il caso parla di (\w+)\.", block, re.M):
                hit = next((sid for sid, text in sents if word.lower() in text.lower()), "no")
                obj[key] = hit
            out.append(obj)
        return json.dumps(out)


@pytest.fixture
def selftest(tmp_path, monkeypatch):
    """The tool's world: invented notes in a folder, cases and map files; every process-wide change it makes undone."""
    folder = tmp_path / "note"
    folder.mkdir()
    (folder / "inventate.json").write_text(json.dumps(NOTES_B, ensure_ascii=False), encoding="utf-8")
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps(CASES_B, ensure_ascii=False), encoding="utf-8")
    mp = tmp_path / "map.json"
    mp.write_text(json.dumps(MAP_B), encoding="utf-8")
    monkeypatch.setattr(DN, "data_notes", lambda: [])
    monkeypatch.setattr(DN, "notes", DN.notes)
    monkeypatch.setattr(DN, "EACH_BATCH", DN.EACH_BATCH)
    monkeypatch.setattr(RS, "folder", RS.folder)
    for k in ("READING_STORE", "NOTE_FACTS_EACH", DN.JUDGE_MAX_SETTING):
        monkeypatch.setenv(k, os.environ.get(k, ""))
    monkeypatch.setenv("NOTE_BRANCHES", "true")
    monkeypatch.setenv("NOTE_LEAD", "true")
    monkeypatch.setenv("NOTE_FACTS_EACH", "true")
    monkeypatch.delenv("JUDGING_FIXED", raising=False)
    monkeypatch.setattr(NS, "repeat_runs", lambda: [])
    NS.STORE_TOUCHED.clear()
    touched = []
    monkeypatch.setattr(RS, "open", lambda *a, **k: touched.append("open"))
    monkeypatch.setattr(RS, "through", lambda *a, **k: touched.append("through"))
    out = tmp_path / "out"
    base = ["--notes", str(folder), "--cases", str(cases), "--map", str(mp), "--out", str(out), "--workers", "2"]
    slept = []
    return {"base": base, "out": out, "touched": touched, "slept": slept, "tmp": tmp_path}


def _go(world, extra=(), model=None, **kw):
    model = model or FakeModel()
    code = NS.main(world["base"] + list(extra), call=model, sleep=world["slept"].append, **kw)
    out = world["out"]
    results = [json.loads(x) for x in (out / NS.RESULTS).read_text(encoding="utf-8").splitlines()]
    summary = json.loads((out / NS.SUMMARY).read_text(encoding="utf-8"))
    report = (out / NS.REPORT).read_text(encoding="utf-8")
    return code, results, summary, report, model


def _r(results, note, case, kind=None):
    got = [r for r in results if r["note"] == note and r["case"] == case and (kind is None or r["kind"] == kind)]
    assert len(got) == 1, (note, case)
    return got[0]


def test_selftest_verdicts(selftest):
    code, results, summary, report, model = _go(selftest)
    assert code == 0
    assert _r(results, "n_ok", "c1")["applies"] is True and _r(results, "n_ok", "c1")["why"] == ""
    miss = _r(results, "n_miss", "c2")
    assert miss["applies"] is False and miss["why"] == DN.FACTS_WHY + DN.EACH_WHY_FACT.format(ids="F2")
    assert [f["met"] for f in miss["facts"]] == [True, False] and miss["facts"][0]["piece"] == "S1"
    assert _r(results, "n_wide", "c3", "other")["applies"] is True                  # applies where it must not
    assert _r(results, "n_wide", "c1")["lead"] == ["1321 c.c."]
    # branches: right, wrong, two met, none (the note not applied)
    assert _r(results, "n_branch", "c4")["chosen"] == "difetti"
    wrong = _r(results, "n_branch", "c5")
    assert wrong["chosen"] == "ritardo" and wrong["expected"] == "difetti" and wrong["lead"] == ["1662 c.c."]
    both = _r(results, "n_branch", "c6")
    assert both["chosen"] is None and [b["met"] for b in both["branches"]] == [True, True]
    none = _r(results, "n_branch", "c3")
    assert none["applies"] is False and none["chosen"] is None
    br = summary["per_note"]["n_branch"]["branch"]
    assert br == {"right": 1, "wrong": 1, "none_chosen": 1, "several_met": 1}
    # every call one note: the production prompt for that note alone
    assert all(len(re.findall(r"\[Nota [A-Z]\]", c["human"])) == 1 for c in model.calls)


def test_selftest_calls_the_production_check(selftest, monkeypatch):
    """No call handed in: the tool's call is the answer's -- distinction_notes._facts_call -> defensive_generation._chat
    -> _call_chat with temperature 0, the prompt each_messages builds, the budget facts_each sets."""
    seen = []
    fake = FakeModel()

    def call_chat(messages, **kw):
        seen.append((messages, kw))
        return fake(messages, kw.get("max_tokens"))
    monkeypatch.setattr(DG, "_call_chat", call_chat)
    code = NS.main(selftest["base"] + ["--only", "n_ok"], sleep=selftest["slept"].append)
    assert code == 0 and len(seen) == 2
    messages, kw = next((m, k) for m, k in seen if "versato una caparra" in m[1].content)
    note = next(n for n in NOTES_B if n["id"] == "n_ok")
    st = NS.case_state(CASES_B[0]["traccia"])
    want = DN.each_messages([("A", note)], DN._case_sentences(st))
    assert [m.content for m in messages] == [m.content for m in want]
    assert kw["temperature"] == 0 and kw["max_tokens"] == DN.EACH_TOKENS[0] + DN.EACH_TOKENS[1]


def test_selftest_error_retried_then_excluded(selftest):
    model = FakeModel(fail={("A", "difetti"): 99, ("A", "recesso"): 1})
    code, results, summary, report, _ = _go(selftest, ["--only", "n_branch,n_miss"], model=model)
    assert code == 0
    err = _r(results, "n_branch", "c4")
    assert err["status"] == NS.ERROR and err["tries"] == NS.RETRIES + 1 and "invented timeout" in err["error"]
    assert "applies" not in err
    recovered = _r(results, "n_miss", "c2")
    assert recovered["status"] == NS.OK                      # failed once, asked again
    assert selftest["slept"][:1] == [NS.BACKOFF_S[0]]
    assert summary["totals"]["errors"] >= 1 and summary["per_note"]["n_branch"]["errors"] >= 1
    own_ok = [r for r in results if r["status"] == NS.OK and r["kind"] == "own"]
    assert summary["rates"]["applies_on_own"] == round(sum(r["applies"] for r in own_ok) / len(own_ok), 4)


def test_selftest_resume_skips_done_pairs(selftest):
    _go(selftest, ["--limit", "3"])
    model = FakeModel()
    code, results, summary, _, _ = _go(selftest, ["--resume"], model=model)
    assert code == 0 and len(results) == summary["totals"]["pairs"] == 11
    assert len(model.calls) == 11 - 3


def test_selftest_only_and_limit(selftest):
    _, results, _, _, _ = _go(selftest, ["--only", "n_wide"])
    assert {r["note"] for r in results} == {"n_wide"} and len(results) == 3
    _, results, _, _, _ = _go(selftest, ["--limit", "2"])
    assert [(r["note"], r["case"]) for r in results] == [("n_ok", "c1"), ("n_ok", "c5")]


def test_selftest_unmapped_note_and_missing_case(selftest):
    _, results, summary, report, _ = _go(selftest)
    assert summary["notes"]["not_mapped"] == ["n_free"] and "n_free" not in {r["note"] for r in results}
    assert summary["cases_missing"] == [{"note": "n_branch", "case": "c9", "kind": "other"}]
    assert "Notes not mapped: n_free" in report and "c9 (n_branch, other)" in report


def test_selftest_no_case_text_without_quotes(selftest):
    _go(selftest)
    every = "".join((selftest["out"] / f).read_text(encoding="utf-8") for f in (NS.RESULTS, NS.SUMMARY, NS.REPORT))
    for case in CASES_B:
        for piece in re.split(r"(?<=\.)\s", case["traccia"]):
            assert piece.strip(". ") not in every
    assert "inventata" not in every and "valutazione" not in every        # other keys never read
    _, results, _, _, _ = _go(selftest, ["--quotes", "--only", "n_ok"])
    assert _r(results, "n_ok", "c1")["facts"][0]["quote"] == CASES_B[0]["traccia"][:NS.QUOTE_CHARS]


def test_selftest_reading_store_untouched(selftest):
    code, *_ = _go(selftest)
    assert code == 0 and selftest["touched"] == [] and NS.STORE_TOUCHED == []
    assert os.environ["READING_STORE"] == "false"
    with pytest.raises(RuntimeError):
        RS.folder()


def test_selftest_files_agree(selftest):
    _, results, summary, report, _ = _go(selftest)
    assert summary["totals"]["pairs"] == len(results)
    assert summary["totals"]["ok"] == sum(r["status"] == NS.OK for r in results)
    for nid, n in summary["per_note"].items():
        mine = [r for r in results if r["note"] == nid and r["status"] == NS.OK]
        assert n["applied"] == sum(r["applies"] for r in mine if r["kind"] == "own")
        assert n["wrongly_applied"] == sum(r["applies"] for r in mine if r["kind"] == "other")
        failing = n["own"] and n["applied"] < n["own"]
        assert (f"| {nid} |" in report.split("## Notes that apply where")[0]) == bool(failing)
    assert "| n_wide | 2 | 2 | c3, c2 |" in report


def test_selftest_batch_as_production(selftest):
    model = FakeModel()
    _, results, _, _, _ = _go(selftest, ["--batch-as-production", "4"], model=model)
    per_call = [len(re.findall(r"\[Nota [A-Z]\]", c["human"])) for c in model.calls]
    assert max(per_call) >= 2 and len(results) == 11


def test_selftest_with_meaning_and_retrieval(selftest, monkeypatch):
    words = ["caparra", "recesso", "contratto", "appalto", "donazione", "difetti", "ritardo", "termine"]

    def vec(text):
        low = str(text).lower()
        return [1.0 if w in low else 0.0 for w in words] + [0.01]
    monkeypatch.setattr(DN, "_embed_profiles", lambda texts: [vec(t) for t in texts])
    monkeypatch.setattr(DN, "_embed_case", vec)
    monkeypatch.setattr(DN, "case_rito", lambda st: "civile")
    monkeypatch.setenv(DN.MEANING_TOP_SETTING, "2")
    pools = {"c1": ["1385 c.c."], "c4": ["1655 c.c.", "1667 c.c."]}
    _, results, summary, report, _ = _go(selftest, ["--with-meaning", "--with-retrieval"],
                                         retrieve=lambda text: next((v for k, v in pools.items()
                                                                     if CASES_B[int(k[1]) - 1]["traccia"] == text), []))
    ok = _r(results, "n_ok", "c1")["candidate"]
    assert ok["by_meaning"]["rank"] == 1 and ok["by_meaning"]["passes"] is True
    assert ok["by_groups"] == {"groups_met": 1, "min_groups": 1, "passes": True, "pool": 1}
    assert _r(results, "n_miss", "c2")["candidate"]["by_groups"]["passes"] is False
    assert summary["rates"]["candidate_by_meaning_on_own"] is not None and "candidate by meaning" in report


def test_selftest_refuses_out_in_data_and_a_running_repeat(selftest, monkeypatch):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = [x for x in selftest["base"]]
    base[base.index("--out") + 1] = os.path.join(root, "data", "selftest_out")
    assert NS.main(base) == 2 and not os.path.exists(os.path.join(root, "data", "selftest_out"))
    monkeypatch.setattr(NS, "repeat_runs", lambda: ["123 python scripts/repeat_run.py"])
    assert NS.main(selftest["base"]) == 2
