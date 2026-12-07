"""v79.19.30: claims first (CLAIMS_FIRST, default off) -- the writer's material by source id, call 1's claims checked by
code (kept / struck: no_source, source_not_given, quote_not_found), call 2's prose from the kept claims and the case
only, a legal sentence no kept claim holds marked «[da verificare]» and counted, the counts in the summary line. Flag
off: the writer's single call as before. Synthetic case, articles and replies only; the model stubbed.
"""

import json
import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from src.rag import answer_log  # noqa: E402
from src.rag import claims_first as CF  # noqa: E402
from src.rag import opinion_writer as O  # noqa: E402

ART_1662 = ("Il committente ha diritto di controllare lo svolgimento dei lavori e di verificarne a proprie spese lo stato. "
            "Quando, nel corso dell'opera, si accerta che la sua esecuzione non procede secondo le condizioni stabilite "
            "dal contratto e a regola d'arte, il committente può fissare un congruo termine entro il quale l'appaltatore "
            "si deve conformare a tali condizioni; trascorso inutilmente il termine stabilito, il contratto è risoluto.")
ART_1453 = ("Nei contratti con prestazioni corrispettive, quando uno dei contraenti non adempie le sue obbligazioni, "
            "l'altro può a sua scelta chiedere l'adempimento o la risoluzione del contratto, salvo, in ogni caso, il "
            "risarcimento del danno.")
CASE = "Caso inventato: i lavori del tetto sono fermi da un mese e l'impresa non risponde alle lettere."
SENTENCES = [{"id": "S1", "text": "I lavori del tetto sono fermi da un mese.", "source": "messaggio"},
             {"id": "S2", "text": "L'impresa non risponde alle lettere del committente.", "source": "messaggio"},
             {"id": "S3", "text": "Parte assistita assunta: il committente", "source": "sistema"}]
RENDERED = "**Termini**\n\nPrescrizione dell'azione contrattuale: dieci anni dall'inadempimento (art. 2946 c.c.)."


def _state():
    return {"records": {"1662 c.c.": {"grade": 3, "dropped": None}, "1453 c.c.": {"grade": 3, "dropped": None}},
            "sentences": SENTENCES}


ROWS = [{"_article": ("1662", "c.c."), "s": {"plain_text": ART_1662, "titolo_articolo": "Verifica nel corso di esecuzione"}},
        {"_article": ("1453", "c.c."), "s": {"plain_text": ART_1453}}]
VERIFIED = {"analysis": {"linea_principale": {"articolo": "1662 c.c."}}}

CLAIMS = [
    {"id": "C1", "kind": "linea", "natura": "diritto", "source": "A1",
     "text": "Il committente può fissare un congruo termine all'appaltatore per conformarsi."},
    {"id": "C2", "kind": "risposta", "natura": "diritto", "source": "A2",
     "text": "Il committente può chiedere la risoluzione e il risarcimento del danno."},
    {"id": "C3", "kind": "qualificazione", "natura": "fatto", "text": "I lavori sono fermi da un mese.", "source": "S1"},
    {"id": "C4", "kind": "rischio", "natura": "diritto", "text": "La restituzione degli acconti è integrale.",
     "source": ""},
    {"id": "C5", "kind": "rischio", "natura": "diritto", "text": "Il termine di prescrizione è di cinque anni.",
     "source": "A9"},
    {"id": "C6", "kind": "risposta", "natura": "diritto", "text": "L'appaltatore risponde del lucro cessante.",
     "source": "A2"},
    {"id": "C7", "kind": "risposta", "natura": "diritto", "text": "Il contratto è risolto.", "source": "A1"},
]
PROSE = ("Il committente può fissare all'appaltatore un congruo termine per conformarsi alle condizioni pattuite.\n"
         "Scaduto il termine, il committente può chiedere la risoluzione e il risarcimento del danno.\n"
         "La restituzione degli acconti è sempre integrale, senza detrazioni per le opere eseguite.\n"
         "I lavori del tetto sono fermi da un mese.")


def test_the_flag_is_off_by_default_and_the_writer_makes_its_one_call(monkeypatch):
    monkeypatch.setenv("OPINION_SCOPE", "false")        # 79.19.39.1: the opinion as 79.19.39 printed it
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")   # 79.19.39.1: the writer's one call
    monkeypatch.delenv(CF.FLAG, raising=False)
    seen = []

    def call(messages, max_tokens):
        seen.append(messages)
        return "Parere inventato."
    out = O.write(_state(), VERIFIED, ROWS, CASE, RENDERED, call=call)
    assert len(seen) == 1 and seen[0][0].content == O.SYSTEM and "claims" not in out
    assert " | claims:" not in answer_log.summary_line(CASE, {"opinion_writer": out})


def test_the_sources_carry_ids_in_the_message_order():
    texts = [{"label": "1662 c.c.", "rubrica": "Verifica", "text": ART_1662, "status": "linea verificata (principale)",
              "passages": [{"text": "Il committente può verificare i lavori in corso.", "frase": "S1"}]},
             {"label": "1453 c.c.", "rubrica": "", "text": ART_1453, "status": "grado 3"},
             {"label": "9 c.c.", "text": "", "omitted": "total"}]
    got = CF.sources(texts, RENDERED, SENTENCES[:2])
    assert [s["id"] for s in got] == ["A1", "A2", "R1", "P1", "S1", "S2"]       # v79.19.30: the block one source
    assert got[2]["label"] == "1662 c.c." and got[3]["text"].startswith("**Termini**\nPrescrizione")


def test_checks_a_and_b_keep_what_the_judge_reads_next_and_strike_with_the_reason():
    texts = [{"label": "1662 c.c.", "rubrica": "", "text": ART_1662}, {"label": "1453 c.c.", "rubrica": "",
                                                                        "text": ART_1453}]
    got = CF.check(CLAIMS, CF.sources(texts, RENDERED, SENTENCES))
    # v79.19.31: (a) the source and its kind, (b) the legal terms and numbers -- the judge (c) reads the kept ones
    assert [c["id"] for c in got["kept"]] == ["C1", "C2", "C3", "C7"] and got["total"] == 7
    reasons = {c["id"]: c["reason"] for c in got["struck"]}
    assert reasons == {"C4": "no_source", "C5": "source_not_given", "C6": "term_not_found"}   # «lucro cessante»
    assert all(c["verdicts"]["a"] and c["verdicts"]["b"] and c["verdicts"]["c"] is None for c in got["kept"])


JUDGED = json.dumps({"C1": "sì", "C2": "sì", "C3": "sì", "C7": "no"})


def test_with_the_flag_three_calls_the_prose_from_the_claims_the_judge_kept(monkeypatch):
    monkeypatch.setenv("OPINION_SCOPE", "false")        # 79.19.39.1: the opinion as 79.19.39 printed it
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")   # 79.19.39.1: the writer's one call
    monkeypatch.setenv(CF.FLAG, "true")
    seen = []

    def call(messages, max_tokens):
        seen.append((messages, max_tokens))
        return {1: json.dumps(CLAIMS), 2: JUDGED}.get(len(seen), PROSE)
    out = O.write(_state(), VERIFIED, ROWS, CASE, RENDERED, call=call)
    assert len(seen) == 3
    first, judge, prose = (m[1].content for m, _ in seen)
    assert "[A1] ARTICOLO: 1662 c.c." in first and "[S1] I lavori del tetto" in first and "[S3]" not in first
    assert seen[1][0][0].content == CF.JUDGE_SYSTEM and "C7 (fonte A1): Il contratto è risolto." in judge
    assert "C6" not in judge and "C4" not in judge          # struck by (a) or (b): never judged
    assert seen[2][1] == CF.PROSE_TOKENS == 6000
    assert seen[2][0][0].content == (O.SYSTEM_ROW_112 + "\n" + CF.PROSE_RULE.format(heading=CF.UNCOVERED_HEADING)
                                     + "\n" + CF.DATES_RULE)
    assert "[C1]" in prose and "[C3]" in prose and "[C7]" not in prose and "lucro cessante" not in prose
    assert ART_1662[:60] not in prose                                    # the prose call sees claims, not texts
    claims = out["claims"]
    assert claims["total"] == 7 and claims["kept"] == 3 and len(claims["struck"]) == 4
    assert {x["reason"] for x in claims["struck"]} == {"no_source", "source_not_given", "term_not_found", "judge_no"}
    verdicts = {v["id"]: v["verdicts"] for v in claims["verdicts"]}
    assert verdicts["C7"] == {"a": True, "b": True, "c": "no"} and verdicts["C6"]["b"] is False
    assert claims["unmatched"] == ["La restituzione degli acconti è sempre integrale, senza detrazioni per le opere "
                                   "eseguite."]
    assert "eseguite. [da verificare]" in out["text"] and "pattuite. [da verificare]" not in out["text"]
    line = answer_log.summary_line(CASE, {"opinion_writer": out})
    assert " | claims: kept 3 of 7, struck 4, unmatched 1 | fit timeouts: - | seconds:" in line


def test_a_failed_or_empty_claims_call_falls_back_to_the_single_call(monkeypatch):
    monkeypatch.setenv("OPINION_SCOPE", "false")        # 79.19.39.1: the opinion as 79.19.39 printed it
    monkeypatch.setenv("WRITER_BEST_OF_TWO", "false")   # 79.19.39.1: the writer's one call
    monkeypatch.setenv(CF.FLAG, "true")
    for first in ("non è un JSON", None):
        seen = []

        def call(messages, max_tokens, first=first):
            seen.append(messages)
            if len(seen) == 1:
                if first is None:
                    raise RuntimeError("claims call down")
                return first
            return "Parere inventato."
        out = O.write(_state(), VERIFIED, ROWS, CASE, RENDERED, call=call)
        assert len(seen) == 2 and seen[1][0].content == O.SYSTEM and "claims" not in out
        assert out["text"] == "Parere inventato."
        fell = out["claims_fallback"]           # why, and the reply's length (0 when the call failed)
        assert fell["reply_chars"] == len(first or "") and fell["max_tokens"] == CF.CLAIMS_TOKENS
        assert fell["fallback"] == ("no claim in the reply" if first else "RuntimeError: claims call down")


def test_the_claims_call_asks_for_the_cap_s_tokens_and_the_reply_length_is_kept(monkeypatch):
    monkeypatch.setenv(CF.FLAG, "true")
    asked = []

    def call(messages, max_tokens):
        asked.append(max_tokens)
        return {1: json.dumps(CLAIMS), 2: JUDGED}.get(len(asked), PROSE)
    out = O.write(_state(), VERIFIED, ROWS, CASE, RENDERED, call=call)
    # v79.19.30: sized to the cap -- 30 claims of 140 tokens and the array's frame; v79.19.31: the judge's by its
    # claims, the prose 6000
    assert CF.CLAIMS_TOKENS == 4500 and asked == [4500, CF.judge_tokens(4), 6000]
    assert out["claims"]["reply_chars"] == len(json.dumps(CLAIMS)) and out["claims"]["max_tokens"] == 4500
    assert "claims_fallback" not in out
    cut = json.dumps(CLAIMS)[:30]               # a reply cut inside its first claim: none read, its length kept
    asked.clear()
    out = O.write(_state(), VERIFIED, ROWS, CASE, RENDERED,
                  call=lambda m, t: (asked.append(t), cut if len(asked) == 1 else "Parere inventato.")[1])
    assert out["claims_fallback"] == {"fallback": "no claim in the reply", "reply_chars": len(cut), "max_tokens": 4500}


def test_only_legal_sentences_with_no_kept_claim_are_marked():
    kept = [{"text": "Il committente può fissare un congruo termine all'appaltatore per conformarsi."}]
    text, flagged = CF.unmatched("Il committente può fissare un congruo termine all'appaltatore.\n"
                                 "La prescrizione dell'azione è di dieci anni.\n"
                                 "I lavori del tetto sono fermi da un mese e nessuno risponde.", kept)
    assert flagged == ["La prescrizione dell'azione è di dieci anni."]
    assert text.count(CF.VERIFY_MARK) == 1
