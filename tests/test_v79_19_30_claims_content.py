"""v79.19.30 (1 Dec review of the claims-first A/B): the claims checked by content, not by quote -- a paraphrase passes,
a wrong term or a wrong number fails --; at most 30 claims in kind order, call 1's tokens sized to them; no holes (what
no kept claim covers is named to call 2, which says it in one «Sulle fonti disponibili non è possibile affermare …»
sentence, counted); the loop guard (a retry without thinking, then the single call); a «[da verificare]» stays with its
sentence; the case's reference date to the writer, a date neither the case nor the block has removed (v79.19.31:
date_removed). v79.19.31 (two judges): (a) the source and its kind, (b) its legal terms and numbers, (c) a batched judge.
Synthetic case, articles and replies only; the model stubbed.
"""

import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag import claims_first as CF  # noqa: E402
from src.rag import fact_signals  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402

ART_641 = ("Se esistono le condizioni previste nell'articolo 633, il giudice, con decreto motivato da emettere entro "
           "trenta giorni dal deposito del ricorso, ingiunge all'altra parte di pagare la somma o di consegnare la cosa "
           "entro il termine di quaranta giorni, con l'espresso avvertimento che nello stesso termine può essere fatta "
           "opposizione.")
ART_1137 = ("Contro le deliberazioni contrarie alla legge o al regolamento di condominio ogni condomino assente, "
            "dissenziente o astenuto può adire l'autorità giudiziaria chiedendone l'annullamento nel termine perentorio "
            "di trenta giorni, che decorre dalla data della deliberazione per i dissenzienti o astenuti e dalla data di "
            "comunicazione della deliberazione per gli assenti.")
CASE = ("Caso inventato: l'assemblea del condominio ha approvato il 3 marzo lavori straordinari senza fondo speciale. "
        "Posso impugnare la delibera? Entro quando?")


def _src(label, text, rubrica=""):
    return {"id": "A1", "kind": "A", "label": label, "rubrica": rubrica, "text": text}


# --- the check by content -----------------------------------------------------------------------------------------------

def test_a_paraphrase_passes_a_wrong_number_or_term_fails():
    src = CF.source_text(_src("641 c.p.c.", ART_641))
    ok, reason, d = CF.supports("Il termine per l'opposizione al decreto ingiuntivo è di quaranta giorni.", src)
    assert ok and reason == "" and d["share"] >= CF.CONTENT_SHARE
    ok, reason, d = CF.supports("L'opposizione al decreto va proposta entro 40 giorni.", src)       # digits, words
    assert ok
    ok, reason, d = CF.supports("L'opposizione al decreto va proposta entro sessanta giorni.", src)   # wrong number
    assert not ok and reason == "number_not_found" and d["missing_numbers"] == ["60"]
    ok, reason, d = CF.supports("Il decreto si impugna con appello alla Corte di cassazione per revocazione.", src)
    assert not ok and reason == "term_not_found" and {"appell", "cassazion"} <= set(d["missing_terms"])
    ok, reason, d = CF.supports("Il decreto si consegna al debitore con la firma del notaio.", src)
    assert not ok and reason == "content_not_found" and d["share"] < CF.CONTENT_SHARE
    ok, reason, d = CF.supports("L'opposizione al decreto va proposta con reclamo entro quaranta giorni.", src)
    assert not ok and reason == "term_not_found" and d["missing_terms"] == ["reclam"]     # 641 has no «reclamo»
    # the article's own number is in its label: «art. 1137» stated by the claim is found
    ok, _, _ = CF.supports("Ai sensi dell'art. 1137 c.c. il condomino assente impugna la deliberazione entro trenta "
                           "giorni dalla comunicazione.", CF.source_text(_src(
                               "1137 c.c.", ART_1137, "Impugnazione delle deliberazioni dell'assemblea")))
    assert ok                                       # «impugna»: the rubrica's word (the text says «annullamento»)


def test_numbers_and_stems_as_the_check_reads_them():
    assert CF.numbers("art. 168-bis c.p., 85.000 euro, quaranta giorni, comma 3, L. 604/1966, 1.500,00 euro") == {
        "168-bis", "85000", "40", "3", "604", "1966", "1500"}
    assert CF.stem("licenziamento") == CF.stem("licenziare")
    assert CF.stem("querela") == CF.stem("querele")
    assert CF._in(CF.stem("delibera"), {CF.stem("deliberazione")})       # one family, cut two ways by Snowball
    assert not CF._in(CF.stem("contratto"), {CF.stem("contrario")})
    assert "art" not in CF.content_words("ai sensi dell'art. 2043 del codice civile")


def test_the_claims_are_capped_at_30_in_kind_order():
    claims = ([{"id": f"R{n}", "kind": "rischio", "text": "r"} for n in range(10)]
              + [{"id": f"A{n}", "kind": "risposta", "text": "a"} for n in range(15)]
              + [{"id": f"L{n}", "kind": "linea", "text": "l"} for n in range(10)]
              + [{"id": "Q1", "kind": "Qualificazione", "text": "q"}])
    got = CF.cap(claims)
    assert len(got) == CF.CLAIMS_CAP == 30
    assert got[0]["id"] == "Q1" and [c["id"] for c in got[1:11]] == [f"L{n}" for n in range(10)]
    assert [c["kind"] for c in got[-1:]] == ["rischio"] and sum(c["kind"] == "rischio" for c in got) == 4
    assert CF.CLAIMS_TOKENS == CF.CLAIMS_CAP * CF.TOKENS_PER_CLAIM + 300


# --- no holes -----------------------------------------------------------------------------------------------------------

def test_what_no_kept_claim_covers_is_named_to_the_prose_call_and_its_sentences_counted():
    kept = [{"id": "C1", "kind": "qualificazione", "text": "q", "source": "A1", "source_kind": "A", "label": "1137 c.c."},
            {"id": "C2", "kind": "risposta", "domanda": 2, "text": "Trenta giorni.", "source": "A1", "source_kind": "A",
             "label": "1137 c.c."}]
    asked = ["Posso impugnare la delibera?", "Entro quando?"]
    missing = CF.uncovered(asked, kept)
    assert missing == ["la linea principale", "i rischi", "domanda 1) Posso impugnare la delibera?"]
    msgs = CF.prose_messages(CASE, "", kept, O.SYSTEM_ROW_112, asked, "1 dicembre 2026 (la data della richiesta)",
                             missing)
    system, human = msgs[0].content, msgs[1].content
    assert CF.UNSUPPORTED_LEAD in system and CF.DATES_RULE in system
    assert f"{CF.UNCOVERED_HEADING}:\n- la linea principale\n- i rischi\n- domanda 1) Posso impugnare" in human
    assert "(risposta alla domanda 2; art. 1137 c.c.) Trenta giorni." in human
    assert f"{CF.REFERENCE_LEAD}: 1 dicembre 2026" in human and "1) Posso impugnare la delibera?" in human
    prose = ("La delibera è annullabile. Sulle fonti disponibili non è possibile affermare quale sia la linea "
             "principale.\nSulle fonti disponibili non è possibile affermare quali siano i rischi.")
    assert len(CF.unsupported(prose)) == 2
    text, flagged = CF.unmatched(prose, [])          # those sentences are never marked
    assert all("Sulle fonti" not in x for x in flagged)


def test_a_mark_stays_with_its_sentence_and_goes_with_it():
    assert O._sentences("Il furto è a querela (art. 624 c.p.). [da verificare] La querela si presenta in tre mesi.") \
        == ["Il furto è a querela (art. 624 c.p.). [da verificare]", "La querela si presenta in tre mesi."]
    raw = ("Il fatto rientra nell'art. 999 c.p. [da verificare] Il titolare è persona offesa.\n"
           "[da verificare]\nLa querela va presentata. [da verificare] [da verificare]")
    text, log = O.checks(raw, ["624 c.p."], "", None)
    assert "art. 999" not in text and text.count(O.VERIFY_MARK) == 1 and log["bare_marks"]
    assert "\n[da verificare]\n" not in text and "Il titolare è persona offesa." in text


# --- the loop guard -----------------------------------------------------------------------------------------------------

def test_the_loop_reads_a_local_run_or_the_length():
    assert CF.loop("ostativa " * 30).startswith("«ostativa ostativa ostativa ostativa»")
    filler = ("Il datore ha rinnovato il contratto senza indicare la causale richiesta e il lavoratore ha prestato "
              "servizio senza interruzioni nella stessa sede, con le stesse mansioni e lo stesso orario, per tutto il "
              "periodo considerato dalle parti nella corrispondenza che il caso riporta.")
    spread = " ".join(f"Ai sensi dell'art 19 comma 2, punto {n}. {filler}" for n in range(9))
    assert CF.loop(spread) == ""                     # a citation once a paragraph, across the opinion: no loop
    assert CF.loop("x" * (CF.LOOP_CHARS + 1)).startswith("length")


CLAIMS = [{"id": "C1", "kind": "risposta", "domanda": 2,
           "text": "L'impugnazione va proposta entro trenta giorni dalla comunicazione della deliberazione.",
           "source": "A1"}]
ROWS = [{"_article": ("1137", "c.c."), "s": {"plain_text": ART_1137, "titolo_articolo": "Impugnazione delle deliberazioni"}}]


def _state():
    return {"records": {"1137 c.c.": {"grade": 3, "dropped": None}}, "sentences": [],
            "intake": {"questions": ["Posso impugnare la delibera?", "Entro quando?"]}}


def test_a_loop_is_asked_again_without_thinking_then_the_single_call_writes(monkeypatch):
    monkeypatch.setenv("OPINION_SCOPE", "false")        # 79.19.39.1: the opinion as 79.19.39 printed it
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")   # 79.19.39.1: the writer's one call
    monkeypatch.setenv(CF.FLAG, "true")
    for second in ("Parere senza ripetizioni.", "ostativa " * 30, ""):
        seen = []

        def call(messages, max_tokens, second=second):
            seen.append(O.writer_thinking())
            n = len(seen)
            if n == 1:
                return json.dumps(CLAIMS)
            if n == 2:
                return json.dumps({"C1": "sì"})             # (c): the judge
            if n == 3:
                return "ostativa " * 30
            return second if n == 4 else "Parere della chiamata unica."
        out = O.write(_state(), {}, ROWS, CASE, "", call=call)
        assert seen[2] is True and seen[3] is False          # the retry without thinking
        if second.startswith("Parere"):
            assert len(seen) == 4 and out["text"] == "Parere senza ripetizioni."
            assert out["claims"]["loop_guard"]["outcome"] == "retry without thinking kept"
        else:                                                # a loop again, or an empty reply: the single call
            assert len(seen) == 5 and out["text"] == "Parere della chiamata unica." and "claims" not in out
            assert out["claims_fallback"]["fallback"] == "loop"
            assert out["claims_fallback"]["loop_guard"]["outcome"] == "single call"
        assert O.writer_thinking() is True
    assert CF.loop("") == "empty" and CF.loop("  \n ") == "empty"


# --- the dates ----------------------------------------------------------------------------------------------------------

def test_the_reference_date_is_the_case_s_present_else_the_request_day(monkeypatch):
    monkeypatch.setenv(fact_signals.TODAY_ENV, "2026-12-01")
    assert O.reference_date({}) == "1 dicembre 2026 (la data della richiesta)"
    from src.rag import interactive_flow
    monkeypatch.setattr(interactive_flow, "_restored_analysis", lambda a: a)
    monkeypatch.setattr(interactive_flow, "_facts", lambda a: {"present_date": "15 novembre 2026"})
    assert O.reference_date({"analysis": {"x": 1}}) == "15 novembre 2026 (la data attuale del caso)"
    human = O.human_message(CASE, [], "", "", "1 dicembre 2026 (la data della richiesta)")
    assert f"{O.REFERENCE_LEAD}: 1 dicembre 2026" in human and O.DATES_RULE in O.SYSTEM


def test_a_date_neither_the_case_nor_the_block_has_is_removed_and_counted():
    case = "Messo davanti ai documenti, il 4 novembre ha ammesso tutto. L'ho scoperto a fine ottobre."
    block = "Querela: entro tre mesi dalla notizia del fatto (art. 124 c.p.)."
    dated = f"{case}\n{block}\n1 dicembre 2026 (la data della richiesta)"
    prose = ("Il termine decorre dal 4 novembre 2023 e scade il 4 febbraio 2024.\n"
             "La querela, se presentata, dovrà essere depositata entro il 4 febbraio 2027.\n"
             "Il 4 novembre 2026 Luca ha ammesso i fatti.\nIl 4 novembre ha ammesso i fatti.\n"
             "I fatti risalgono a ottobre 2023, come risulta dall'inventario.\nI fatti risalgono a ottobre 2026.")
    text, log = O.checks(prose, [], block, None, known=case, dated=dated)
    removed = [d for x in log["date_removed"] for d in x["dates"]]
    assert removed == ["4 novembre 2023", "4 febbraio 2024", "4 febbraio 2027", "ottobre 2023"]
    assert "2023" not in text and "2024" not in text and "2027" not in text and O.VERIFY_MARK not in text
    assert "La querela, se presentata, dovrà essere depositata." in text           # rewritten without it
    assert "Il termine decorre" not in text                                         # nothing left to say: dropped
    assert "I fatti risalgono, come risulta dall'inventario." in text
    assert "Il 4 novembre 2026 Luca ha ammesso i fatti." in text and "a ottobre 2026." in text


def test_without_dates_keeps_a_sentence_or_drops_it():
    assert O.without_dates("L'assistito deve procedere con la querela entro il 4 febbraio 2027 e valutare il resto.",
                           ["4 febbraio 2027"]) == "L'assistito deve procedere con la querela e valutare il resto."
    assert O.without_dates("Il ricorso va notificato entro il 24 dicembre 2026, a pena di decadenza.",
                           ["24 dicembre 2026"]) == "Il ricorso va notificato, a pena di decadenza."
    assert O.without_dates("Pertanto, il termine scade il ottobre 2029.", ["ottobre 2029"]) == ""
    assert O.without_dates("Scade il **4 febbraio 2024**.", ["4 febbraio 2024"]) == ""


# --- the 1 Dec smoke (pen_dipendente_vendita, claims on) ---------------------------------------------------------------

ART_624 = ("Chiunque s'impossessa della cosa mobile altrui, sottraendola a chi la detiene, al fine di trarne profitto per "
           "sé o per altri, è punito con la reclusione da sei mesi a tre anni e con la multa da euro 154 a euro 516.")
FACTS = [{"id": "S1", "text": "Il responsabile del punto vendita, Luca Neri, negli ultimi otto mesi ha preso dal magazzino "
                              "merce per circa 85.000 euro e l'ha rivenduta su un sito di annunci con un nome falso.",
          "source": "messaggio"}]


def test_a_and_b_on_the_smoke_s_claims():
    srcs = CF.sources([{"label": "624 c.p.", "rubrica": "Furto", "text": ART_624}], "", FACTS)
    claims = [{"id": "C1", "kind": "qualificazione", "natura": "diritto", "source": "A1",
               "text": "L'atto di sottrarre merce dal magazzino e rivenderla con un nome falso rientra nel reato di furto "
                       "ai sensi dell'art. 624 c.p."},
              {"id": "C2", "kind": "risposta", "natura": "diritto", "source": "A1",
               "text": "Il furto di merce per 85.000 euro si prescrive in sei anni."},       # prescription: not 624's
              {"id": "C3", "kind": "risposta", "natura": "fatto", "source": "A1",
               "text": "Luca Neri ha rivenduto la merce."},                                  # a fact cited to an article
              {"id": "C4", "kind": "risposta", "natura": "diritto", "source": "S1",
               "text": "Il furto è punibile a querela della persona offesa."},               # law cited to a fact
              {"id": "C5", "kind": "qualificazione", "natura": "fatto", "source": "S1",
               "text": "Luca Neri ha rivenduto la merce su un sito con un nome falso."},
              {"id": "C6", "kind": "risposta", "natura": "diritto", "source": "A1",
               "text": "Il furto è punito con la reclusione da sei mesi a cinque anni."}]   # a number 624 lacks
    got = CF.check(claims, srcs)
    assert [c["id"] for c in got["kept"]] == ["C1", "C5"]
    why = {c["id"]: c for c in got["struck"]}
    assert why["C2"]["reason"] == "term_not_found" and why["C2"]["missing_terms"] == ["prescriv"]
    assert why["C3"]["reason"] == "wrong_source_kind" and why["C4"]["reason"] == "wrong_source_kind"
    assert why["C6"]["reason"] == "number_not_found" and why["C6"]["missing_numbers"] == ["5"]
    assert why["C3"]["verdicts"] == {"a": False, "b": None, "c": None}


def test_the_source_as_the_model_wrote_it_is_read_as_the_material_holds_it():
    srcs = CF.sources([{"label": "1453 c.c.", "text": "a"}, {"label": "1455 c.c.", "text": "b"},
                       {"label": "6-bis Statuto dei Diritti del Contribuente 2025", "text": "c"}], "riga\naltra", FACTS)
    assert [CF.normalise_source(x, srcs) for x in ("A1455", "[A2]", "a1453", "A6-bis", "A6BIS", "P3", "S1", "A9")] == [
        "A2", "A2", "A1", "A3", "A3", "P1", "S1", "A9"]
    twice = [{"text": "Il contratto è risolto.", "source": "A1"}, {"text": "il contratto e' risolto", "source": "[a1]"},
             {"text": "Il contratto è risolto.", "source": "A2"}]
    assert len(CF.dedupe(twice)) == 2


def test_the_judge_s_verdicts_by_id_and_what_it_does_not_answer():
    assert CF.read_judgement('{"C1": "sì", "C2": "No", "C3": "si"}') == {"C1": True, "C2": False, "C3": True}
    assert CF.read_judgement("```json\n{\"C1\": \"no\"}\n```") == {"C1": False}
    assert CF.read_judgement("C1: sì, C2: no") == {"C1": True, "C2": False}
    assert CF.read_judgement("non saprei") == {}
    checked = {"total": 3, "struck": [], "kept": [{"id": i, "text": i, "verdicts": {"a": True, "b": True, "c": None}}
                                                  for i in ("C1", "C2", "C3")]}
    got = CF.apply_judgement(checked, {"C1": True, "C2": False})
    assert [c["id"] for c in got["kept"]] == ["C1"]
    assert {c["id"]: c["reason"] for c in got["struck"]} == {"C2": "judge_no", "C3": "judge_missing"}


def test_a_judge_that_gives_no_verdict_hands_the_answer_to_the_single_call(monkeypatch):
    monkeypatch.setenv("OPINION_SCOPE", "false")        # 79.19.39.1: the opinion as 79.19.39 printed it
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")   # 79.19.39.1: the writer's one call
    monkeypatch.setenv(CF.FLAG, "true")
    for judge in ("nessun JSON", None):
        seen = []

        def call(messages, max_tokens, judge=judge):
            seen.append(messages)
            if len(seen) == 1:
                return json.dumps(CLAIMS)
            if len(seen) == 2:
                if judge is None:
                    raise RuntimeError("judge down")
                return judge
            return "Parere della chiamata unica."
        out = O.write(_state(), {}, ROWS, CASE, "", call=call)
        assert len(seen) == 3 and out["text"] == "Parere della chiamata unica." and "claims" not in out
        assert out["claims_fallback"]["fallback"] == "judge: no verdict"


def test_a_prose_sentence_pairs_with_a_claim_by_rule_b():
    claim = {"text": "L'opposizione al decreto ingiuntivo va proposta entro quaranta giorni.", "source": "A1"}
    source = "Il giudice ingiunge di pagare entro il termine di quaranta giorni, nel quale può essere fatta opposizione."
    assert CF.pairs("Contro il decreto si può fare opposizione nel termine di 40 giorni dalla notifica.", claim, source)
    assert not CF.pairs("Contro il decreto si può fare opposizione nel termine di 60 giorni.", claim, source)
    assert not CF.pairs("Contro il decreto si può proporre appello alla Corte.", claim, source)     # a term
    assert not CF.pairs("La responsabilità del vettore è contrattuale.", claim, source)           # another subject


def test_headings_questions_the_asked_sentence_act_dates_and_d_lgs_as_the_smoke_found_them():
    text, flagged = CF.unmatched("**1) Che reato ha commesso il responsabile?**\nChe reato ha commesso il "
                                 "responsabile del negozio?", [])
    assert flagged == [] and CF.VERIFY_MARK not in text
    prose = " ".join(f"Sulle fonti disponibili non è possibile affermare il punto {n}." for n in range(7))
    assert CF.loop(prose) == ""
    assert O._sentences("La giusta causa è disciplinata dal D.Lgs. 23/6/2015, n. 81. Il resto segue.") == [
        "La giusta causa è disciplinata dal D.Lgs. 23/6/2015, n. 81.", "Il resto segue."]
    ctx = O.date_context("Il 4 novembre ha ammesso.\n1 dicembre 2026 (la data della richiesta)")
    assert O.invented_dates("Si applica il D.Lgs. 15/6/2015, n. 81 e la legge 15 luglio 1966, n. 604.", ctx) == []
    assert O.invented_dates("La querela va depositata entro il 4 maggio 2027.", ctx) == ["4 maggio 2027"]


def test_the_case_s_numbers_are_its_own_a_legal_term_is_still_its_source_s():
    art_1223 = ("Il risarcimento del danno per l'inadempimento o per il ritardo deve comprendere così la perdita subita "
                "dal creditore come il mancato guadagno, in quanto ne siano conseguenza immediata e diretta.")
    srcs = CF.sources([{"label": "1223 c.c.", "rubrica": "Risarcimento del danno", "text": art_1223}], "",
                      [{"id": "S1", "text": "Ho versato acconti per 24.000 euro.", "source": "messaggio"}])
    asked = ["Quali danni posso chiedere, compresi gli affitti persi di 900 euro al mese?"]
    claims = [{"id": "C1", "kind": "risposta", "natura": "diritto", "source": "A1",
               "text": "Il committente può chiedere il risarcimento del danno, compresi gli affitti persi di 900 euro al "
                       "mese e gli acconti di 24.000 euro."},
              {"id": "C2", "kind": "risposta", "natura": "diritto", "source": "A1",
               "text": "Il risarcimento del danno si prescrive in dieci anni."}]
    got = CF.check(claims, srcs, asked)
    assert [c["id"] for c in got["kept"]] == ["C1"] and got["struck"][0]["reason"] == "term_not_found"
    assert CF.check(claims, srcs)["struck"][0]["reason"] == "number_not_found"     # 900: the question's
