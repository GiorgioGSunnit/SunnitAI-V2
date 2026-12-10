"""79.19.40.12 (10 Dec brief):

  A  A charge stated by a bare number in a criminal case («condannato al 624», «imputato per il 624», «contestato il
     624», «ex 624») is the user naming that c.p. article when the number is an offence there.
  B  The stated charge is never dropped from the first hypotheses (issue_records.build: writable at any grade; a frame
     charge the text states stops the method as the user's does).
  C  A supposed charge must be an offence: a c.p. article with no penalty is never put in the charge's slot.
  D  A frame role that does not fit the rite is the rite's role of its side; the defence asked for names the client.
  E  The tax rite's sides: ricorrente (the taxpayer), resistente (the tax office).
  F  No time limit where the matter's procedural tables are empty.
  G  No loading year as an act («D.Lgs. 2026») and no footnote marker in the closing line.
  H  The points to verify are questions: no section answering them.
  J  The other side's section: only an article marked the other party's rule or an alternative qualification.
  K  Five tax laws in data/special_laws.json.
  L  Loading days in data/corpus_expected.json «currency».

Synthetic messages and invented parties; the graph and the model stubbed. The data assertions read the stored data
files only.
"""
import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from src.rag import case_frame as cf  # noqa: E402
from src.rag import corpus_laws  # noqa: E402
from src.rag import cp_offences as P  # noqa: E402
from src.rag import fact_signals  # noqa: E402
from src.rag import followup as F  # noqa: E402
from src.rag import intake  # noqa: E402
from src.rag import interactive_flow as flow  # noqa: E402
from src.rag import issue_records as I  # noqa: E402
from src.rag import opinion_note as N  # noqa: E402
from src.rag import opinion_writer as W  # noqa: E402
from src.rag import out_of_corpus as O  # noqa: E402
from src.rag import posture  # noqa: E402
from src.rag import special_laws  # noqa: E402
from src.rag import verbose_logger  # noqa: E402


def _data(name):
    with open(ROOT / "data" / name, encoding="utf-8") as fh:
        return json.load(fh)


def _events(monkeypatch):
    seen = []
    monkeypatch.setattr(verbose_logger, "vlog", lambda event, data=None, **kw: seen.append((event, data)))
    return seen


# --- A: a charge stated by number -------------------------------------------------------------------------------------

def test_the_list_holds_offences_and_leaves_out_the_rules_with_no_penalty():
    d = _data("cp_offences.json")
    assert d["counts"]["offences"] == len(d["offences"]) and d["counts"]["no_penalty"] == len(d["no_penalty"])
    for n in ("624", "640", "612-bis", "609-octies", "615-quater", "650", "322", "482"):
        assert P.is_offence(n), n
    for n in ("56", "81", "320", "649", "627"):           # Libro I, an extension, a non-punibility rule, repealed
        assert not P.is_offence(n), n
    assert P.norm("624 bis") == P.norm("624-Bis") == "624-bis"


@pytest.mark.parametrize("text", ["Tizio è stato condannato al 624 in primo grado.",
                                  "Caio è imputato per il 624 davanti al Tribunale.",
                                  "Al mio cliente è stato contestato il 624.",
                                  "Sempronio è a processo ex 624 per un furto."])
def test_the_four_forms_name_the_article(text):
    got = P.with_code(text)
    assert "art. 624 c.p." in got and posture.charge_labels(got) == ["624 c.p."]
    assert intake._articles_text(text, "penale") == got


@pytest.mark.parametrize("text", ["Gli è stato contestato il 56.", "Il danno è risarcibile ex 2043.",
                                  "È stato condannato a 3 anni.", "Ha pagato 624 euro.",
                                  "È imputato per il 624 c.p.p. come richiamato.", "Ex 624 d.lgs. 231."])
def test_a_number_that_is_no_offence_or_carries_its_code_is_left_alone(text):
    assert P.with_code(text) == text


def test_the_rite_decides_how_far_the_bare_number_is_read():
    conviction, charge = "Tizio è stato condannato al 624.", "Al cliente è stato contestato il 624."
    assert intake._articles_text(conviction, "civile") == conviction           # a civil rite: never
    assert "art. 624 c.p." in intake._articles_text(conviction, intake.UNKNOWN)   # a criminal lead: the rite unknown
    assert intake._articles_text(charge, intake.UNKNOWN) == charge              # «contestato» needs the penal rite
    assert "art. 624 c.p." in intake._articles_text(charge, "penale_gdp")


def test_the_intake_and_the_flow_take_the_bare_number_as_the_users_article():
    got = intake.request_intake("Caio è imputato per il 624 davanti al Tribunale. Quali difese?", "", [])
    assert got["rito"] == "penale" and [a["article"] for a in got["named_articles"]] == ["624 c.p."]
    state = {"text": "Al mio cliente è stato contestato il 624.", "intake": {"rito": "penale"}, "analysis": {}}
    assert ("624", "c.p.") in flow.user_named(state) and "624 c.p." in flow.stated_charges(state)


def test_the_new_charge_wordings_read_a_conviction_and_an_ex():
    rows = [w for w in _data("charge_wordings.json")["wordings"] if w.get("since") == "79.19.40.12"]
    assert len(rows) == 2
    assert posture.charge_labels("Tizio è stato condannato in primo grado all'art. 624 c.p.") == ["624 c.p."]
    assert posture.charge_labels("Sempronio è a processo ex art. 640 c.p.") == ["640 c.p."]


# --- B: the stated charge is never dropped ---------------------------------------------------------------------------

def test_a_stated_charge_is_writable_at_any_grade():
    topic = {"title": "Furto", "articles": ["640 c.p.", "624 c.p.", "625 c.p."], "planned": 1,  # 624, 625: listed
             "grades": {"624 c.p.": 1, "625 c.p.": 1}}                                    # only, graded 1
    rows = [{"_article": ("624", "c.p."), "s": {"titolo_articolo": "Furto", "plain_text": "Chiunque si impossessa..."}},
            {"_article": ("625", "c.p."), "s": {"titolo_articolo": "Circostanze aggravanti", "plain_text": "La pena..."}}]
    recs = I.build([topic], rows, {}, stated=["624 c.p."])
    assert I.STATED_KEPT in recs["624 c.p."]["kept"] and recs["624 c.p."]["dropped"] is None
    assert I.STATED_KEPT not in recs["625 c.p."]["kept"] and recs["625 c.p."]["dropped"] == I.UNWRITABLE
    assert I.build([topic], rows, {})["624 c.p."]["dropped"] == I.UNWRITABLE         # before: dropped at grade 1


def test_a_frame_charge_the_text_states_stops_the_method_one_it_does_not_is_dropped(monkeypatch):
    events = _events(monkeypatch)
    monkeypatch.setattr(cf, "bound", lambda state, field, posture=None: "640 c.p.")
    said = {"text": "Il PM contesta a Tizio l'art. 640 c.p.", "intake": {"rito": "penale"}, "analysis": {}}
    flow.decisive_failed(said, "undecomposed", "640 c.p.", {"rule": "case_frame"})
    assert said["method_refused_reason"] == "undecomposed" and "method_dropped" not in said
    facts = {"text": "Il PM contesta a Tizio una truffa.", "intake": {"rito": "penale"}, "analysis": {}}
    flow.decisive_failed(facts, "undecomposed", "640 c.p.", {"rule": "case_frame"})
    assert "method_refused" not in facts and facts["method_dropped"][0]["article"] == "640 c.p."
    assert flow.CHARGE_STOPS_METHOD == ("user_article", "rubrica_match")
    assert [d["rule"] for e, d in events if e == "frame_hypothesis_dropped"] == ["case_frame"]


# --- C: a supposed charge is an offence ------------------------------------------------------------------------------

def test_a_rule_with_no_penalty_never_takes_the_slot(monkeypatch):
    assert posture.not_offence("320 c.p.") and posture.not_offence("56 c.p.")
    assert not posture.not_offence("624 c.p.") and not posture.not_offence("2043 c.c.")
    records = {"320 c.p.": {"rubrica": "Corruzione di persona incaricata di un pubblico servizio", "requisites": []},
               "624 c.p.": {"rubrica": "Furto", "requisites": []}}
    monkeypatch.setattr(posture, "rubricated_match", lambda state, recs, hyps=None: ["320 c.p.", "624 c.p."])
    state = {"records": records, "text": "Il fatto.", "analysis": {}}
    got = posture.choose_charge(state, {"family": "penale", "role": "imputato"}, records, "Il fatto.")
    assert got["article"] == "624 c.p." and got["rule"] == "rubrica_match" and "320 c.p." not in got["order"]
    assert state["charge"].get("no_offence") == ["320 c.p."] or got.get("no_offence") == ["320 c.p."]


def test_the_users_own_article_is_never_judged(monkeypatch):
    records = {"320 c.p.": {"rubrica": "Corruzione di persona incaricata di un pubblico servizio", "requisites": []}}
    state = {"records": records, "text": "Imputato ex art. 320 c.p.", "analysis": {}}
    got = posture.choose_charge(state, {"family": "penale", "role": "imputato"}, records, "x", user=["320 c.p."])
    assert got["article"] == "320 c.p." and got["rule"] == "user_article"


# --- D: the role from the side; the client named by the defence asked for -------------------------------------------

def test_a_role_that_does_not_fit_the_rite_is_the_rites_role_of_its_side():
    assert cf.role_for_rito("convenuto", "penale") == ("imputato/indagato", "accused")
    assert cf.role_for_rito("attore", "penale_gdp") == ("persona_offesa", "victim")
    assert cf.role_for_rito("imputato/indagato", "civile") == ("convenuto", "accused")
    assert cf.role_for_rito("convenuto", "amministrativo") == ("ricorrente", "accused")
    assert cf.role_for_rito("resistente", "civile") == ("resistente", "")          # a civil ricorso: fits
    assert cf.role_for_rito("convenuto", "") == ("convenuto", "")                  # no rite: unchanged


TEXT_D = ("Il mio cliente Bruno Neri è imputato per furto davanti al Tribunale penale di Alfa. Quali difese ha Bruno "
          "Neri?")


def test_the_frames_convenuto_in_a_penal_case_is_the_accused():
    reply = {"parti": [{"nome": "Bruno Neri", "lato": "cliente"}],
             "cliente": {"nome": "Bruno Neri", "perche": "«Il mio cliente Bruno Neri»"},
             "ruolo": {"valore": "convenuto", "perche": "«è imputato per furto»"},
             "rito": {"valore": "penale", "perche": "«davanti al Tribunale penale di Alfa»"},
             "quesiti": ["Quali difese ha Bruno Neri?"]}
    res = cf.verify(reply, TEXT_D)
    assert res["frame"]["ruolo"]["valore"] == "imputato/indagato" and res["frame"]["ruolo"]["dal_ruolo"] == "convenuto"
    assert cf.intake_view(res)["role"] == "imputato" and res["counters"]["frame_role_from_side"] == 1


def test_the_intakes_civil_side_on_a_penal_case_is_the_penal_role():
    out = {"rito": "penale", "role": "convenuto", "confidence": {"role": intake.RULE}, "client": {}}
    intake._penal_side(out)
    assert out["role"] == "imputato" and out["role_from_side"] == "convenuto" and out["client"]["side"] == "accused"
    framed = {"rito": "penale", "role": "convenuto", "confidence": {"role": intake.FRAME}, "client": {}}
    intake._penal_side(framed)
    assert framed["role"] == "convenuto"                # the frame's own role is fitted at its read
    civil = {"rito": "civile", "role": "convenuto", "confidence": {}, "client": {}}
    intake._penal_side(civil)
    assert civil["role"] == "convenuto"


@pytest.mark.parametrize("text,name", [
    ("Redigi la difesa della società Alfa S.r.l. contro l'ordinanza del Comune di Beta.", "Alfa S.r.l."),
    ("Come difendere la società Gamma S.p.A. dal provvedimento della Regione?", "Gamma S.p.A."),
    ("Prepara la difesa di Delta Srl nel ricorso al TAR.", "Delta Srl")])
def test_the_defence_asked_for_names_the_client(text, name):
    assert flow.stated(text)["client"] == name
    assert fact_signals.client_from(text).rstrip(".") == name.rstrip(".")


def test_a_narrated_defence_names_no_client():
    assert flow.stated("La difesa di Tizio ha eccepito la prescrizione.")["client"] == ""
    assert flow.stated("Assisto Mario Spada nel giudizio.")["client"] == "Mario Spada"      # «Spa…» is a name


# --- E: the tax rite's sides -----------------------------------------------------------------------------------------

def test_the_tax_view_holds_the_ricorrente_and_the_resistente():
    assert F.views_of("ricorrente") == ("amministrativo", "tributario")
    assert F.fits("ricorrente", ["tributario"]) and not F.fits("attore", ["tributario"])
    assert F.in_view("attore", ["tributario"]) == "ricorrente" and F.in_view("convenuto", ["tributario"]) == "resistente"
    assert F._view_of("tributario") == "tributario" and F._view_of("fallimentare") == "civile"
    assert O.own_sides("tributario") == ["ricorrente", "resistente"] and O.own_sides("fallimentare") == []
    key, line = F.burden("ricorrente", ["tributario"])
    assert key == "tributario" and line.startswith("Nel processo tributario")
    assert F.burden("ricorrente", ["amministrativo"])[0] == "amministrativo"
    asked = F.ask_side(["tributario"], False)
    assert "contribuente" in asked and "ufficio" in asked and "imputato" not in asked


def test_the_note_names_the_taxpayer(monkeypatch):
    monkeypatch.setattr(F, "settle_side", lambda state: {"role": "ricorrente", "views": ["tributario"]})
    role, said = N.party({})
    assert role == "ricorrente" and "contribuente" in said
    monkeypatch.setattr(F, "settle_side", lambda state: {"role": "ricorrente", "views": ["amministrativo"]})
    assert "contribuente" not in N.party({})[1]


def test_the_frame_prompt_names_the_tax_sides():
    assert "Nel giudizio tributario il contribuente che impugna l'atto è ricorrente" in cf.prompt_system()


# --- F: no time limits where the tables are empty --------------------------------------------------------------------

def test_a_matter_with_no_procedural_table_gets_no_term():
    tax = {"intake": {"rito": "tributario"}}
    assert W.procedure_unavailable(tax) == "tributario"
    assert W.procedure_unavailable({"intake": {"rito": "civile"}}) == ""
    line = W.procedure_unavailable_line("tributario")
    assert "non sono disponibili nel corpus" in line and "tributaria" in line
    text = "Il ricorso va proposto entro sessanta giorni dalla notifica. L'avviso è motivato."
    out, log = W.checks(text, [], "", None, no_terms=True)
    assert "sessanta giorni" not in out and "L'avviso è motivato." in out
    assert log["terms_removed"][0]["terms"] == ["entro sessanta giorni"] and log["terms_flagged"] == []
    marked, log2 = W.checks(text, [], "", None)
    assert "sessanta giorni" in marked and log2["terms_flagged"]
    printed = W.final_text("Il parere.", "", line)
    assert printed.endswith(line) and "**Profili processuali e termini**" in printed   # .16 (5b): no number to follow
    assert W.final_text("Il parere.", "", "") == "Il parere."


# --- G: no loading year as an act; the closing line clean ------------------------------------------------------------

def test_the_writer_sees_the_laws_citation_and_a_clean_rubrica():
    block = W.article_block({"label": "69 Locazioni di Immobili Urbani 2026", "rubrica": "Disposizioni [153]",
                             "text": "Testo."})
    assert block.startswith("ARTICOLO: 69 L. 392/1978 — Disposizioni") and "2026" not in block and "[153]" not in block


def test_a_bare_act_of_the_loading_year_takes_the_given_laws_citation_or_goes():
    given = ["69 Locazioni di Immobili Urbani 2026", "60 Locazioni di Immobili Urbani 2026"]
    log = []
    out = corpus_laws.cite_titles("Si applica l'art. 69 del D.Lgs. 2026 e l'art. 60 D.Lgs. 2026.", log, given)
    assert out == "Si applica l'art. 69 L. 392/1978 e l'art. 60 L. 392/1978."
    assert [x["kind"] for x in log] == ["bare_act", "bare_act"]
    assert corpus_laws.cite_titles("L'art. 99 del D.Lgs. 2026 dispone.", None, given) == "L'art. 99 dispone."
    assert corpus_laws.cite_titles("Il d.lgs. 231/2001 si applica.", None, given) == "Il d.lgs. 231/2001 si applica."


def test_the_closing_line_cites_the_law_and_drops_the_markers():
    state = {"records": {"3 Legge sul Procedimento Amministrativo 2026": {"rubrica": "Motivazione del provvedimento [153]"}}}
    names = N.names(state, ["3 Legge sul Procedimento Amministrativo 2026"])
    assert names == {"3 Legge sul Procedimento Amministrativo 2026": "Motivazione del provvedimento"}
    end = N.closing([("linea_principale", "3 Legge sul Procedimento Amministrativo 2026")], [], names)
    assert "L. 241/1990" in end and "2026" not in end and "[153]" not in end


# --- H: the points to verify are questions ---------------------------------------------------------------------------

ANSWERED = ("**1. Qualificazione**\n\nIl fatto è un furto.\n\n**3. Risposte ai punti da verificare**\n\n"
            "a) Sì, la cosa era esposta.\n\nb) No.\n\n**4. Rischi**\n\nIl rischio è contenuto.")


def test_a_section_answering_the_points_goes():
    out, removed = W.points_answers_out(ANSWERED)
    assert removed == ["**3. Risposte ai punti da verificare**"]
    assert "a) Sì" not in out and "**4. Rischi**" in out and "Il fatto è un furto." in out
    asked = "Testo.\n\n3. Risposte ai quesiti\n\nRisposta.\n\n4. Rischi\n\nAlto."
    assert W.points_answers_out(asked, asked=True)[1] == []
    assert W.points_answers_out(asked, asked=False)[0] == "Testo.\n\n4. Rischi\n\nAlto."


def test_the_writer_is_told_to_list_the_points_without_answering():
    assert "senza rispondere" in W.OPEN_POINTS_LEAD and "non scrivere una sezione di risposte" in W.OPEN_POINTS_LEAD
    assert "non rispondere a essi" in W.ROW_112_PARTS
    assert W.no_questions({"intake": {"questions": []}}) is True            # no frame, no question: none
    assert W.no_questions({"intake": {"questions": ["Quali difese?"]}}) is False


# --- J: the other side's section, narrower ---------------------------------------------------------------------------

def test_only_the_other_partys_rule_and_an_alternative_qualification(monkeypatch):
    records = {"1453 c.c.": {"rubrica": "Risolubilità del contratto"}, "1460 c.c.": {"rubrica": "Eccezione"},
               "1218 c.c.": {"rubrica": "Responsabilità del debitore"},
               "2041 c.c.": {"rubrica": "Arricchimento", "alternative": True},
               "1176 c.c.": {"rubrica": "Diligenza"}}
    named = {"theirs": ["1453 c.c."], "mine": ["1460 c.c."], "own_other": ["1218 c.c."], "nomark": ["1176 c.c."]}
    monkeypatch.setattr(posture, "named_articles", lambda h, recs, labels=(): named.get(h.get("tag"), []))
    state = {"records": records, "client": {"name": "Alfa S.r.l."},
             "read": {"hypotheses": [
                 {"tag": "theirs", "party": "Beta S.p.A.", "line": "principale"},
                 {"tag": "mine", "party": "Alfa S.r.l.", "line": "principale"},
                 {"tag": "own_other", "party": "Alfa S.r.l.", "line": "controparte"},
                 {"tag": "nomark", "party": "Beta S.p.A.", "line": "altro"}]}}
    got = W.hypothesis_articles(state)
    assert got == {"1453 c.c.": "controparte", "1218 c.c.": "controparte", "2041 c.c.": "alternativa"}
    message = W.other_side_message("Il caso.", [{"label": "1453 c.c.", "text": "Testo A."},
                                                {"label": "1176 c.c.", "text": "Testo B."}], {"1453 c.c.": "controparte"})
    assert "1453 c.c." in message and "1176 c.c." not in message


# --- K, L: the data ---------------------------------------------------------------------------------------------------

def test_the_five_tax_laws_are_filed_under_their_matter():
    ids = ("riscossione_imposte_602_1973", "sanzioni_tributarie_471_1997", "sanzioni_tributarie_472_1997",
           "imposta_registro_131_1986", "imposta_successioni_346_1990")
    laws = {x["id"]: x for x in _data("special_laws.json")["laws"]}
    for i in ids:
        assert laws[i]["family"] == "tributario" and laws[i]["archive_names"], i
    for n, y in (("602", "1973"), ("471", "1997"), ("472", "1997"), ("131", "1986"), ("346", "1990")):
        assert any(laws[i].get("number") == n and laws[i].get("year") == y for i in ids), n


def test_the_loading_days_are_read_into_the_currency():
    cur = _data("corpus_expected.json")["currency"]
    entries = {k: v for k, v in cur.items() if isinstance(v, dict) and not k.startswith("_")}
    loaded = [k for k, v in entries.items() if v.get("loaded_on")]
    assert len(loaded) >= 70
    assert all(len(str(entries[k]["loaded_on"])) == 10 for k in loaded)


def test_h_the_requests_points_are_questions_not_points_to_verify():
    """The 10 Dec server run: «Risposte ai punti della richiesta» answers the request's questions -- kept when the case
    poses them, removed when it poses none; the points to verify by their words only."""
    text = "Testo.\n\n**3. Risposte ai punti della richiesta**\n\nRisposta.\n\n**4. Rischi**\n\nAlto."
    assert W.points_answers_out(text, asked=True) == (text, [])
    assert W.points_answers_out(text, asked=False)[0] == "Testo.\n\n**4. Rischi**\n\nAlto."
    for heading in ("**3. Risposte ai punti da chiarire**", "**3. Risposte ai punti aperti**",
                    "### Risposte ai singoli punti da verificare"):
        got = W.points_answers_out("Testo.\n\n" + heading + "\n\na) sì.\n\n**4. Rischi**\n\nAlto.", asked=True)
        assert got[1] and "a) sì." not in got[0], heading
    plain = "Testo.\n\n**3. Risposte ai punti**\n\nRisposta.\n\n**4. Rischi**\n\nAlto."
    assert W.points_answers_out(plain, asked=True) == (plain, [])


def test_readiness_sides_are_the_codes():
    """The stored readiness record's sides (data/out_of_corpus_matters.json) are out_of_corpus.own_sides' -- the tax
    rite's ricorrente / resistente since E; the limits block reads the stored record."""
    from src.rag import out_of_corpus as O
    for matter, rec in (O.data().get("readiness") or {}).items():
        assert rec.get("sides") == O.own_sides(matter), matter
        assert ("sides" in rec.get("missing", [])) == (not rec.get("sides")), matter
    assert O.data()["readiness"]["tributario"]["sides"] == ["ricorrente", "resistente"]
