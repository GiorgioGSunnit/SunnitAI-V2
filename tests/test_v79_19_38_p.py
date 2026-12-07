"""7 Dec 2026, live patch on 79.19.38: five general rules (invented texts and article labels only).
A the pena readers take «ad» («reclusione da sei mesi ad otto anni» was read as a fine only); B the area gate keeps the
criminal area when the case speaks of a denuncia or a querela; C the frame's civil side held to the intake's own rules
(resisting -> convenuto, nobody acting against the client -> attore); D art. 131-bis c.p. for 341-bis c.p. only «da
verificare» (co. 3: excluded against an officer on duty; Corte cost. 186/2026); E a hearing set for later is no fact of
the case (the querela term was counted to it)."""
from src.rag import fact_signals as fs
from src.rag import intake
from src.rag import interactive_flow as iflow
from src.rag import lawyer_method as lm
from src.rag import procedural_facts as pf

PENA_AD = "Chiunque commette il fatto è punito con la reclusione da sei mesi ad otto anni e con la multa da euro 300 a euro 3.000."


# --- A ------------------------------------------------------------------------------------------------------------------
def test_a_procedural_pena_reads_ad():
    text, high, ergastolo = pf.pena(PENA_AD)
    assert text.startswith("reclusione da sei mesi ad otto anni") and high == 8 and not ergastolo


def test_a_pena_of_reads_ad():
    p = lm.pena_of(PENA_AD)
    assert p["known"] and p["low"] == 0.5 and p["high"] == 8 and not p["pecuniary"]


def test_a_fino_ad():
    assert pf.pena("è punito con la reclusione fino ad otto anni")[1] == 8
    assert lm.pena_of("è punito con la reclusione fino ad undici anni")["high"] == 11


def test_a_the_rites_no_longer_read_a_fine_only():
    rows = {r["id"]: r for r in lm.rite_statuses(PENA_AD, "999")}
    assert all("sola pena pecuniaria" not in r["line"] for r in rows.values())
    assert rows["particolare_tenuita"]["status"] == lm.POSSIBLE and rows["particolare_tenuita"]["why"] == "pena"


def test_a_plain_a_unchanged():
    assert pf.pena("è punito con la reclusione da sei mesi a cinque anni")[1] == 5
    assert lm.pena_of("è punito con la reclusione da sei mesi a cinque anni")["low"] == 0.5


# --- B ------------------------------------------------------------------------------------------------------------------
def test_b_complaint_named():
    assert iflow.complaint_named("Sempronio ha già presentato querela contro Mevio")
    assert iflow.complaint_named("chiede se convenga sporgere denuncia")
    for civil in ("ha fatto la denuncia dei vizi entro otto giorni", "propone querela di falso sul documento",
                  "la denuncia di sinistro alla compagnia", "la denuncia di successione", "la denuncia dei redditi",
                  "nessuna parola sul punto"):
        assert not iflow.complaint_named(civil), civil


def test_b_area_gate_keeps_penal_rows_when_a_complaint_is_named():
    rows = [{"_article": iflow._parse_label("999 c.p.")}, {"_article": iflow._parse_label("9999 c.c.")}]
    log = {}
    kept, outside = iflow.area_gate(rows, {"area": "civile"}, "Sempronio ha già presentato querela", {}, log)
    assert len(kept) == 2 and not outside and log["penale_added"] == iflow.COMPLAINT_WHY
    log = {}
    kept, outside = iflow.area_gate(rows, {"area": "civile"}, "Sempronio chiede il risarcimento", {}, log)
    assert len(kept) == 1 and len(outside) == 1 and "penale_added" not in log


# --- C ------------------------------------------------------------------------------------------------------------------
SENT_DEMAND = ("Sempronio è proprietario di un capannone. Il 3 marzo Mevio spedisce a Sempronio una diffida in cui "
               "pretende 7.000 euro per i danni al proprio furgone. Si rediga un parere nell'interesse di Sempronio.")
LENDER = ("Sempronio ha prestato 3.000 euro a Mevio, che a scadenza non li restituisce. Sempronio gli scrive, senza "
          "risposta. Si rediga un parere nell'interesse di Sempronio.")
SUED = "Mevio ha citato in giudizio Sempronio per il pagamento di 7.000 euro. Si rediga un parere per Sempronio."


def _frame(role):
    return {"frame": {"ruolo": {"intake": role, "valore": role}}}


def _check(role, text, rito="civile", evidence="quadro del caso: «Si rediga un parere nell'interesse di Sempronio.»"):
    frame = _frame(role)
    values, why, confidence = {"role": role, "rito": rito}, {"role": evidence}, {"role": intake.FRAME, "rito": intake.FRAME}
    intake._check_frame_side(frame, values, why, confidence, {"name": "Sempronio"}, text)
    return values["role"], frame["frame"]["ruolo"], why["role"]


def test_c_the_new_demand_wording_is_resisting():
    assert intake.resisting(SENT_DEMAND, "Sempronio")
    assert not intake.resisting("Sempronio spedisce a Mevio una diffida in cui pretende 7.000 euro.", "Sempronio")


def test_c_frame_attore_sent_a_demand_is_convenuto():
    role, ruolo, why = _check("attore", SENT_DEMAND)
    assert role == "convenuto" and ruolo["intake"] == "convenuto" and ruolo["refined_from"] == "attore"
    assert why.startswith("il quadro: «attore»")


def test_c_frame_convenuto_nobody_acts_against_is_attore():
    role, ruolo, _ = _check("convenuto", LENDER)
    assert role == "attore" and ruolo["intake"] == "attore"


def test_c_frame_kept_when_the_text_agrees():
    assert _check("convenuto", SUED)[0] == "convenuto"
    assert _check("attore", LENDER)[0] == "attore"
    assert _check("convenuto", SENT_DEMAND)[0] == "convenuto"


def test_c_a_claiming_client_resisting_too_stays_attore():
    both = ("Sempronio contesta i lavori del capannone e chiede il risarcimento per il ritardo. Mevio spedisce a Sempronio "
            "una diffida in cui pretende 7.000 euro di saldo.")
    assert intake.resisting(both, "Sempronio")
    assert _check("attore", both, evidence="quadro del caso: «Sempronio contesta i lavori e chiede il risarcimento»")[0] \
        == "attore"


def test_c_penal_and_rule_roles_untouched():
    assert _check("attore", SENT_DEMAND, rito="penale")[0] == "attore"
    values, why, confidence = {"role": "attore", "rito": "civile"}, {}, {"role": intake.RULE}
    intake._check_frame_side(_frame("attore"), values, why, confidence, {"name": "Sempronio"}, SENT_DEMAND)
    assert values["role"] == "attore"


# --- D ------------------------------------------------------------------------------------------------------------------
def test_d_131bis_for_341bis_is_to_verify():
    rows = {r["id"]: r for r in lm.rite_statuses("è punito con la reclusione fino a tre anni", "341-bis")}
    t = rows["particolare_tenuita"]
    assert t["status"] == lm.TO_VERIFY_RITE and t["why"] == "excluded_if"
    assert "ufficiale o agente di pubblica sicurezza" in t["line"] and "possibile" not in t["line"]


def test_d_an_offence_not_listed_stays_possible():
    rows = {r["id"]: r for r in lm.rite_statuses("è punito con la reclusione fino a tre anni", "999")}
    assert rows["particolare_tenuita"]["status"] == lm.POSSIBLE


# --- E ------------------------------------------------------------------------------------------------------------------
def test_e_a_hearing_set_for_later_is_no_fact():
    facts = {"events": [{"what": "Mevio danneggia l'auto di Caio", "date": "10 maggio 2026"}],
             "proceedings": [{"stage": "Udienza preliminare fissata", "date": "15 marzo 2027"}]}
    assert fs.latest_fact(facts)[0].startswith("Mevio danneggia")


def test_e_a_held_hearing_still_counts():
    facts = {"events": [{"what": "Mevio danneggia l'auto di Caio", "date": "10 maggio 2026"}],
             "proceedings": [{"stage": "Udienza preliminare", "decision": "rinviata al 3 luglio",
                              "date": "12 maggio 2026"}]}
    assert fs.latest_fact(facts)[0].startswith("Udienza preliminare")
