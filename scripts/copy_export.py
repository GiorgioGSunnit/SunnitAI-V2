#!/usr/bin/env python3
"""v60h (10): every user-facing Italian string Code has drafted since the interactive flow began, in one table for the
PO (key, text, where it appears) -- docs/copy_review.md. Re-runnable; reads the source only.

  1. src/rag/interaction_copy.py: each constant (and each entry of a dict of texts) whose comment says Code drafted
     it -- «my draft» / «my drafts», or a version tag after the PO's v54 texts (v55 … v60h) with no «PO» in it; the
     PO's own texts (v54, verbatim; «the PO's text», «the PO's words») are left out. Where: the functions that read it
     (C.KEY in src/rag), and the copy's own section (round 1, the questions, round 2, the answer, closing).
  2. The user-facing strings Code drafted outside the copy file (EXTRA: §4's procedural lines, the closed-list
     mediazione and negoziazione texts, the check's and the read-back's marks): every string literal of 12 characters or
     more, with a space, in the named constants and functions.
  3. v60i (9): the texts of the closed lists kept as data (DATA: the labour dispute's procedural facts; v62: the posture's
     acts and goals, the procedural section's blocks by stage; v63: the general-part concepts' articles), each with
     its reference.

  python scripts/copy_export.py                    # docs/copy_review.md
  python scripts/copy_export.py --out /tmp/copy.md
"""

import argparse
import ast
import io
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COPY = ROOT / "src" / "rag" / "interaction_copy.py"
SRC = ROOT / "src" / "rag"
_DRAFT_RE = re.compile(r"\bmy drafts?\b", re.IGNORECASE)
_PO_RE = re.compile(r"\bPO\b(?!\s+review)")
_VERSION_RE = re.compile(r"\bv(5[5-9]|6\d)[a-z]?\b")
# (module, name, where): constants or functions of other modules whose strings reach the user
EXTRA = (
    ("render_computed", "listed_mediation", "Risposta, «Profili processuali»: la mediazione obbligatoria (lista chiusa)"),
    ("render_computed", "negotiation_of", "Risposta, «Profili processuali»: la negoziazione assistita"),
    ("render_computed", "NEGOTIATION_TITLE", "Risposta, «Profili processuali»: titolo del paragrafo"),
    ("render_computed", "PROCEDURE_TITLE", "Risposta, «Profili processuali»: titolo del paragrafo dei reati"),
    ("render_computed", "HYPOTHESIS_TITLE", "Parere, «Profili processuali»: nessun addebito confermato, il blocco "
                                            "calcolato sull'ipotesi del parere -- titolo (79.19.40.15, voce 1)"),
    ("render_computed", "HYPOTHESIS_LINE", "Parere, «Profili processuali»: nessun addebito confermato, il blocco "
                                           "calcolato sull'ipotesi del parere (79.19.40.15, voce 1)"),
    ("render_computed", "HYPOTHESIS_LINE_USER", "Parere, «Profili processuali»: nessun addebito indicato, il blocco "
                                                "calcolato sull'articolo della richiesta (79.19.40.16, voce 3)"),
    ("render_computed", "HYPOTHESIS_LINE_CONFIRMED", "Parere, «Profili processuali»: nessun addebito indicato, il "
                                                     "blocco calcolato sull'ipotesi confermata (79.19.40.16, voce 3)"),
    # 79.19.40.28 (part 3, NO_LEAD_NO_EXPOSURE): no valid lead -- no pena, no riti, no tenuità; the line in their place
    ("render_computed", "NO_LEAD_TITLE", "Parere, «Profili processuali»: il passo della linea senza una linea valida -- "
                                         "titolo (NO_LEAD_NO_EXPOSURE, 79.19.40.28, parte 3)"),
    ("render_computed", "NO_LEAD_LINE", "Parere, «Profili processuali»: il passo della linea senza una linea valida, al "
                                        "posto di pena, riti e tenuità (NO_LEAD_NO_EXPOSURE, 79.19.40.28, parte 3)"),
    # 79.19.40.29 (part 3, ATTEMPT_EXPOSURE): the attempt's lines and the rules they apply
    ("lawyer_method", "ATTEMPT_OFFENCE_LINE", "Parere, «Profili processuali»: il reato della linea tentato -- la riga del "
                                      "reato (ATTEMPT_EXPOSURE, 79.19.40.29, parte 3)"),
    ("lawyer_method", "ATTEMPT_PENA", "Parere, «Profili processuali»: la pena del tentativo, con la forbice ridotta "
                                      "(ATTEMPT_EXPOSURE, 79.19.40.29, parte 3)"),
    ("lawyer_method", "ATTEMPT_PENA_ERGASTOLO", "Parere, «Profili processuali»: la pena del tentativo quando il reato "
                                                "consumato è punito con l'ergastolo (ATTEMPT_EXPOSURE, 79.19.40.29)"),
    ("lawyer_method", "ATTEMPT_PENA_UNREAD", "Parere, «Profili processuali»: la pena del tentativo quando la forbice "
                                             "non si legge (ATTEMPT_EXPOSURE, 79.19.40.29)"),
    ("lawyer_method", "ATTEMPT_RITE_NOTE", "Parere, «Profili processuali»: in fondo a ogni riga dei riti, della messa "
                                           "alla prova e della tenuità calcolate sul tentativo (ATTEMPT_EXPOSURE)"),
    ("lawyer_method", "ATTEMPT_THRESHOLDS", "Regole applicate al tentativo, non stampate: le soglie e il caso migliore "
                                       "(ATTEMPT_EXPOSURE, 79.19.40.29, parte 3c)"),
    ("article_answer", "NOT_FOUND", "Domanda su un articolo: l'articolo non è nella legge indicata (79.19.40.17, parte A)"),
    ("article_answer", "LAW_NOT_FOUND", "Domanda su un articolo: la legge trovata non è quella chiesta (79.19.40.18, "
                                        "parte 3)"),
    ("article_answer", "NO_LAW", "Domanda su un articolo: la richiesta non dice di quale legge (79.19.40.18, parte 3)"),
    # 79.19.40.26 (part 3a, BARE_ARTICLE_CONTEXT_LAW): the law chosen from the conversation's matter, said
    ("article_answer", "CONTEXT_LAW", "Domanda su un articolo senza la legge: la legge scelta dalla materia del caso "
                                      "(BARE_ARTICLE_CONTEXT_LAW, 79.19.40.26, parte 3a)"),
    # 79.19.40.26 (part 2): the line the lawyer reviewed («giurisprudenza assente»)
    ("rulings", "CHECKED_NONE_LINE", "Parere: nessuna pronuncia del corpus sulle norme applicate riguarda i fatti del "
                                     "caso"),
    # 79.19.40.26 (part 3b, PREJUDICE_TERMS): the writer's instruction on the terms that can prejudice the client
    ("opinion_writer", "PREJUDICE_RULE", "Parere: istruzione al redattore sui termini e gli adempimenti che possono "
                                         "pregiudicare l'assistito (PREJUDICE_TERMS, 79.19.40.26, parte 3b)"),
    # 79.19.40.30 (part 3c, RULINGS_ON_LINES): the closing block's heading for the rulings given on the rule
    ("rulings", "ON_RULE_TITLE", "Parere, pronunce in chiusura: titolo delle pronunce sulla norma date al redattore che "
                                 "il controllo sul caso non ha tenuto (RULINGS_ON_LINES, 79.19.40.30, parte 3c)"),
    ("opinion_writer", "RULE_SOURCES_LEAD", "Parere: intestazione, nel messaggio al redattore, delle pronunce sulla "
                                            "norma (RULINGS_ON_LINES, 79.19.40.30, parte 3b)"),
    ("opinion_writer", "RULINGS_ON_RULE_RULE", "Parere: istruzione al redattore sull'uso delle pronunce sulla norma "
                                               "(RULINGS_ON_LINES, 79.19.40.30, parte 3b)"),
    ("opinion_writer", "COVER_RULE", "Parere: istruzione al redattore di discutere ogni articolo delle «Linee» e dei "
                                     "«Confermati» (WRITER_COVER_GIVEN, 79.19.40.30, parte 2)"),
    ("opinion_writer", "COVER_LEAD", "Parere: intestazione, nel messaggio al redattore, degli articoli da discutere uno "
                                     "per uno (WRITER_COVER_GIVEN, 79.19.40.30, parte 2)"),
    # 79.19.40.31: the sections (part 1; the titles are printed), the block's figures (part 2), the claim check's
    # judge (part 3b), the rule on the rulings on the case (part 4)
    ("opinion_writer", "SECTION_NAMES", "Parere: titoli delle sezioni fisse (WRITER_SECTIONS, 79.19.40.31, parte 1)"),
    ("opinion_writer", "SECTION_WHAT", "Parere: istruzione al redattore sul contenuto di ciascuna sezione fissa "
                                       "(WRITER_SECTIONS, 79.19.40.31, parte 1)"),
    ("opinion_writer", "sections_parts", "Parere: istruzione al redattore sulle sezioni fisse (WRITER_SECTIONS, "
                                         "79.19.40.31, parte 1)"),
    ("opinion_writer", "SECTIONS_TAIL", "Parere: istruzione al redattore sui punti da chiarire (WRITER_SECTIONS, "
                                        "79.19.40.31, parte 1)"),
    ("opinion_writer", "SECTIONS_TWO_PARTS", "Parere in due parti: istruzione al redattore sulle sezioni di ciascuna "
                                             "parte (WRITER_SECTIONS, 79.19.40.31, parte 1)"),
    ("opinion_writer", "FIGURES_LEAD", "Parere: intestazione, nel messaggio al redattore, dei dati fissi del blocco "
                                       "processuale (BODY_FIGURES_FROM_BLOCK, 79.19.40.31, parte 2)"),
    ("opinion_writer", "FIGURES_RULE", "Parere: istruzione al redattore sulle cifre di pene, riduzioni, termini e "
                                       "prescrizioni (BODY_FIGURES_FROM_BLOCK, 79.19.40.31, parte 2)"),
    ("opinion_writer", "CLAIM_JUDGE_TEXT", "Parere: istruzione al modello che verifica le frasi sui testi degli "
                                           "articoli (CLAIM_CHECK, 79.19.40.31, parte 3b)"),
    # 79.19.40.32 (part 2b): the rulings check's instruction with the third answer «sulla norma»
    ("rulings", "CHECK_SYSTEM_ON_RULE", "Pronunce: istruzione al modello che verifica i passaggi sul caso, con la terza "
                                        "risposta «sulla norma» (RULINGS_ON_LINES, 79.19.40.32, parte 2b)"),
    # 79.19.40.32.1: the notes' facts check
    ("distinction_notes", "FACTS_SYSTEM", "Note di distinzione: istruzione al modello che verifica se il caso "
                                          "racconta la situazione di ciascuna nota (NOTE_FACTS_CHECK, "
                                          "79.19.40.32.1)"),
    ("opinion_writer", "MUST_CITE_RULE", "Parere: istruzione al redattore sull'uso delle pronunce sul caso "
                                         "(RULINGS_MUST_CITE, 79.19.40.31, parte 4)"),
    # 79.19.40.34 (part 1, RULINGS_LINE_FIXED): the line's rulings, one group per article, and the writer's instruction
    ("opinion_writer", "LINE_RULINGS_LEAD", "Parere: intestazione, nel messaggio al redattore, delle pronunce della "
                                            "Cassazione su un articolo della linea (RULINGS_LINE_FIXED, 79.19.40.34, "
                                            "parte 1)"),
    ("opinion_writer", "LINE_RULINGS_RULE", "Parere: istruzione al redattore sull'uso delle pronunce sugli articoli "
                                            "della linea (RULINGS_LINE_FIXED, 79.19.40.34, parte 1)"),
    # 79.19.40.35: the drafts of parts 2, 6, 7 and 8a (instructions and printed lines, «bozza»)
    ("read_procedural", "SYSTEM", "Lettura procedurale (READ_PROCEDURAL): istruzione al modello per gli eventi "
                                  "processuali e gli istituti che sollevano, con l'id della frase del caso — bozza (79.19.40.35, parte 2; 79.19.40.38, parte 2b)"),
    ("rulings", "SUCCESSION_LINE", "Parere, pronunce della linea (RULINGS_SUCCESSION): la riga che apre il passaggio "
                                   "di una pronuncia resa sull'articolo precedente — bozza (79.19.40.35, parte 6)"),
    ("applicability", "REASK_NOTE", "Giudizio di applicabilità (FIT_FORM_REASK): la nota della seconda chiamata dopo "
                                    "una risposta rifiutata per la forma — bozza (79.19.40.35, parte 7)"),
    ("opinion_writer", "VERDICTS_RULE", "Parere: istruzione al redattore sullo stato delle norme («applicabile», "
                                        "«ipotesi possibile», senza gradi) — bozza (79.19.40.35, parte 8a)"),
    ("opinion_writer", "GRADE_STATUS_WORDS", "Parere: le parole di stato date al redattore al posto del grado — bozza "
                                             "(79.19.40.35, parte 8a)"),
    # 79.19.40.35.1 (NOTE_REQUIRED_FACTS): the facts call's rule for a note's required facts
    ("distinction_notes", "REQUIRED_RULE", "Note di distinzione (NOTE_REQUIRED_FACTS): istruzione al modello sui fatti "
                                           "richiesti da una nota — bozza (79.19.40.35.1)"),
    ("distinction_notes", "REQUIRED_HEAD", "Note di distinzione (NOTE_REQUIRED_FACTS): la riga che apre i fatti "
                                           "richiesti di una nota nel messaggio al modello — bozza (79.19.40.35.1)"),
    # 79.19.40.36 (FIT_BY_NUMBERS, part 1): the fit's instruction when it answers by numbers
    ("applicability", "BY_NUMBERS_SYSTEM", "Giudizio di applicabilità (FIT_BY_NUMBERS): istruzione al modello che "
                                           "risponde con gli id delle frasi del caso e dei periodi dell'articolo — bozza "
                                           "(79.19.40.36, parte 1)"),
    # 79.19.40.37 (REQUEST_TYPES): the request's reading, the institutes form, the act -- drafts
    ("request_blueprint", "MODEL_SYSTEM", "Richiesta: istruzione al modello che legge che cosa chiede la richiesta quando le regole non bastano — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("opinion_writer", "ISTITUTI_SYSTEM", "Istituti: istruzione al redattore per la forma degli istituti (due sezioni, nessuna parte) — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("opinion_writer", "ISTITUTI_CLOSING", "Istituti: la sezione finale per il cliente quando la richiesta chiede anche un parere — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("opinion_writer", "ISTITUTI_SECTIONS", "Istituti: i titoli delle due sezioni — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("opinion_writer", "ISTITUTI_NONE", "Istituti: la riga di una sezione che il redattore ha lasciato vuota — bozza (79.19.40.37, REQUEST_TYPES)"),
    # 79.19.40.38 (REQUEST_TYPES, parts 4a and 6c): the parere's institutes opening, the institutes items' norm -- drafts
    ("opinion_writer", "PARERE_ISTITUTI_OPENING", "Parere con istituti: istruzione al redattore sulla sezione iniziale che nomina gli istituti sostanziali e processuali — bozza (79.19.40.38, REQUEST_TYPES, parte 4a)"),
    ("opinion_writer", "OPENING_TITLE", "Parere con istituti: il titolo della sezione iniziale — bozza (79.19.40.38, REQUEST_TYPES, parte 4a)"),
    ("opinion_writer", "OPENING_SUBSTANTIVE", "Parere con istituti: la riga degli istituti sostanziali — bozza (79.19.40.38, REQUEST_TYPES, parte 4a)"),
    ("opinion_writer", "OPENING_PROCEDURAL", "Parere con istituti: la riga degli istituti processuali — bozza (79.19.40.38, REQUEST_TYPES, parte 4a)"),
    ("opinion_writer", "OPENING_ITEM", "Parere con istituti: la voce di un istituto (rubrica e norma) — bozza (79.19.40.38, REQUEST_TYPES, parte 4a)"),
    ("opinion_writer", "ISTITUTI_ITEM_RULE", "Istituti: istruzione al redattore, ogni voce nomina la sua norma — bozza (79.19.40.38, REQUEST_TYPES, parte 6c)"),
    ("act_drafting", "ACT_SYSTEM", "Atto: istruzione al redattore per l'atto intero dalla scheda — bozza (79.19.40.37, REQUEST_TYPES; 79.19.40.39.1: i motivi in prosa)"),
    ("act_drafting", "SECTION_SYSTEM", "Atto: istruzione al redattore per una sezione dell'atto — bozza (79.19.40.37, REQUEST_TYPES; 79.19.40.39.1: i motivi in prosa)"),
    ("act_drafting", "PREMISE_HEAD", "Atto: titolo della premessa — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "PREMISE_LINE", "Atto, premessa: la linea scelta — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "PREMISE_LINE_BARE", "Atto, premessa: la linea scelta senza tesi — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "PREMISE_NO_LINE", "Atto, premessa: nessuna linea verificata — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "PREMISE_BASIS", "Atto, premessa: fatti e norme della linea — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "PREMISE_SUBORDINATE", "Atto, premessa: le linee subordinate — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "PREMISE_ISTITUTI", "Atto, premessa: gli istituti in breve (richiesta anche di istituti) — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "ACT_FROM_TABLE", "Atto: la riga in testa che dice quale atto e perché (dalla tabella) — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "ACT_FROM_REQUEST", "Atto: la riga in testa per l'atto nominato nella richiesta — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "ASK_SEVERAL", "Atto: la domanda quando il caso indica più atti — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "ASK_NONE", "Atto: la domanda quando il caso non indica un atto — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "CANDIDATE_LINE", "Atto: la riga di ciascun atto possibile — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "NO_TEMPLATE_LINE", "Atto: la riga dell'atto redatto senza un modello del catalogo — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "GROUNDS_HEADING", "Atto: il titolo dei motivi aggiunti a un modello che non ha un posto per essi — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "VARIANTS_HEAD", "Atto: la domanda sulle varianti del catalogo — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("chatbot/api", "_ACT_FAILED", "Atto: la risposta quando la redazione dell'atto fallisce — bozza (79.19.40.37, REQUEST_TYPES)"),
    ("act_drafting", "VARIANT_LINE", "Atto: la riga di ciascuna variante — bozza (79.19.40.37, REQUEST_TYPES)"),
    # 79.19.40.39: Part 1's instructions and lines (fit_feed), part 2's act lines, part 3c's kinds -- all drafts
    ("fit_feed", "SAME_UNIT_SYSTEM", "Giudizio di applicabilità (FIT_SAME_UNIT): istruzione al modello che sceglie, "
                                     "tra le rubriche della stessa partizione, quelle che possono escludere, ridurre "
                                     "o estinguere la responsabilità — bozza (79.19.40.39, parte 1c)"),
    ("fit_feed", "MUST_ADDRESS_LEAD", "Parere (WRITER_APPROVED): titolo dell'elenco degli articoli da trattare uno "
                                      "per uno, nel messaggio al redattore — bozza (79.19.40.39, parte 1e)"),
    ("fit_feed", "MUST_ADDRESS_RULE", "Parere (WRITER_APPROVED): regola al redattore, argomentare o accantonare con "
                                      "il motivo ciascun articolo dell'elenco — bozza (79.19.40.39, parte 1e)"),
    ("fit_feed", "REPAIR_SYSTEM", "Parere (WRITER_APPROVED): istruzione della chiamata di riparazione per gli "
                                  "articoli non trattati — bozza (79.19.40.39, parte 1e)"),
    ("fit_feed", "REPAIR_HEAD", "Parere (WRITER_APPROVED): titolo della sezione aggiunta dalla riparazione — bozza "
                                "(79.19.40.39, parte 1e)"),
    ("act_drafting", "FACTS_FIXED", "Atto su modello: la frase al generatore che i fatti della scheda sono fissi — "
                                    "bozza (79.19.40.39, parte 2d, REQUEST_TYPES)"),
    ("act_drafting", "REASK_LEAD", "Atto: la riga quando la risposta non sceglie l'atto — bozza (79.19.40.39, parte "
                                   "2c, REQUEST_TYPES)"),
    ("act_drafting", "OFFER_LINE", "Parere: la riga finale che offre l'atto (più atti o nessuno in tabella) — bozza "
                                   "(79.19.40.39, parte 2f, REQUEST_TYPES)"),
    ("act_drafting", "OFFER_LINE_NAMED", "Parere: la riga finale che offre l'atto, nominandolo — bozza (79.19.40.39, "
                                         "parte 2f, REQUEST_TYPES)"),
    ("request_blueprint", "ASK_CASE", "Richiesta di parere senza caso: la risposta che chiede i fatti — bozza "
                                      "(79.19.40.39, parte 2c, REQUEST_TYPES)"),
    ("read_procedural", "INVESTIGATION_KINDS", "Lettura procedurale (READ_PROCEDURAL): l'elenco chiuso dei tipi di "
                                               "atto d'indagine — bozza (79.19.40.39, parte 3c)"),
    # 79.19.40.39.1: the repairs' instructions, printed lines and patterns -- all drafts
    ("fit_feed", "MUST_ADDRESS_RULE_FORM", "Istituti (WRITER_APPROVED): regola al redattore, trattare come istituto o "
                                           "accantonare ciascun articolo dell'elenco — bozza (79.19.40.39.1, parte 5a)"),
    ("case_frame", "QUOTE_REASK_SYSTEM", "Quadro del caso (CASE_FRAME): istruzione della seconda domanda, per id di "
                                         "frase, dove il modello ha scritto una descrizione — bozza (79.19.40.39.1, "
                                         "parte 3)"),
    ("case_frame", "_SCAN_LOOKALIKE", "Quadro del caso (CASE_FRAME): le lettere che una scansione scambia, confronto "
                                      "delle citazioni — bozza (79.19.40.39.1, parte 3)"),
    ("act_drafting", "DEFENCE_REASK", "Atto: la seconda richiesta al redattore quando la bozza sostiene la "
                                      "qualificazione dell'accusa — bozza (79.19.40.39.1, parte 4c, REQUEST_TYPES)"),
    ("act_drafting", "CHARGE_LINE", "Atto, scheda: l'addebito da contrastare — bozza (79.19.40.39.1, parte 4c, "
                                    "REQUEST_TYPES)"),
    ("act_drafting", "DELIVERED_LINE", "Atto, scheda: le altre norme con giudizio «sì» o «dipende» — bozza "
                                       "(79.19.40.39.1, parte 4a, REQUEST_TYPES)"),
    ("act_drafting", "_FIELD_WORDS", "Atto: le etichette dei campi della scheda che non si stampano vuote — bozza "
                                     "(79.19.40.39.1, parte 4b)"),
    ("act_drafting", "_EMPTY_VALUE", "Atto: i segnaposto di un campo vuoto («[NESSUNO]», «nessuna», «-») — bozza "
                                     "(79.19.40.39.1, parte 4b)"),
    ("act_drafting", "_PLACEHOLDER_RE", "Atto: il segnaposto tolto dal testo — bozza (79.19.40.39.1, parte 4b)"),
    ("act_drafting", "_ALTERNATIVE_RE", "Atto: l'alternativa rimasta prima («Ovvero, …») — bozza (79.19.40.39.1, "
                                        "parte 4b)"),
    ("act_drafting", "_LINE_CHOSEN_RE", "Atto, controllo del lato: la «linea scelta» — bozza (79.19.40.39.1, parte "
                                        "4c)"),
    ("act_drafting", "_AFFIRM_RE", "Atto, controllo del lato: le parole che affermano l'addebito — bozza "
                                   "(79.19.40.39.1, parte 4c)"),
    ("act_drafting", "_NEGATE_RE", "Atto, controllo del lato: le parole che lo negano o lo contestano — bozza "
                                   "(79.19.40.39.1, parte 4c)"),
    ("request_blueprint", "CLIENT_WORDS", "Ruolo del cliente (REQUEST_TYPES): le parole che indicano il cliente senza "
                                          "nome — bozza (79.19.40.39.1, parte 2)"),
    ("request_blueprint", "PENAL_EVIDENCE_RE", "Ruolo del cliente (REQUEST_TYPES): le parole penali di ciò che è "
                                               "fatto al cliente — bozza (79.19.40.39.1, parte 2)"),
    ("request_blueprint", "CIVIL_EVIDENCE_RE", "Ruolo del cliente (REQUEST_TYPES): le parole civili di ciò che è "
                                               "fatto al cliente — bozza (79.19.40.39.1, parte 2)"),
    ("request_blueprint", "APPEAL_RE", "Ruolo del cliente (REQUEST_TYPES): la richiesta di impugnare — bozza "
                                       "(79.19.40.39.1, parte 2)"),
    ("request_blueprint", "CONVICTION_RE", "Ruolo del cliente (REQUEST_TYPES): la condanna — bozza (79.19.40.39.1, "
                                           "parte 2)"),
    ("opinion_writer", "ASSISTED_QUESTION_RE", "Parere: la domanda «Chi assisti …?» tolta dalle sezioni del parere — "
                                               "bozza (79.19.40.39.1, parte 2)"),
    # 79.19.40.40: the change of method and the repairs -- instructions, printed lines and patterns, all drafts
    ("case_frame", "NUMBERS_SYSTEM", "Quadro del caso (FRAME_BY_NUMBERS): istruzione al modello, ogni campo con gli id "
                                     "delle frasi; 79.19.40.43: l'addebito per primo, valori brevi, le forme del cliente, il ruolo mai "
                                     "nullo — bozza (79.19.40.40, parte 1; 79.19.40.43, parti 1-2)"),
    ("case_frame", "NUMBERS_REASK", "Quadro del caso (FRAME_BY_NUMBERS): seconda domanda per un id mancante o "
                                    "inesistente; 79.19.40.43: i campi mancanti, non validi o vuoti, per nome — bozza (79.19.40.40, "
                                    "parte 1; 79.19.40.43, parte 1)"),
    ("request_blueprint", "ROLE_SYSTEM", "Ruolo del cliente (ROLE_BY_NUMBERS): istruzione al modello, le frasi e i tipi "
                                         "dell'elenco chiuso; 79.19.40.41 (parte 2c): niente «none», al massimo "
                                         "{max_items} frasi; 79.19.40.44: ogni tipo definito in una riga — bozza "
                                         "(79.19.40.40, parte 2; 79.19.40.44, parte 3)"),
    ("request_blueprint", "ROLE_KINDS", "Ruolo del cliente (ROLE_BY_NUMBERS): l'elenco chiuso dei tipi — bozza "
                                        "(79.19.40.40, parte 2)"),
    ("act_drafting", "_BODY_SECTION_RE", "Atto: i titoli che aprono il corpo dell'atto (prima di essi l'intestazione, "
                                         "mai tolta) — bozza (79.19.40.40, parte 3a)"),
    ("act_drafting", "_KEEP_LINE_RE", "Atto: le parole di autorità, atto, parti e firma, righe mai tolte come titoli "
                                      "vuoti — bozza (79.19.40.40, parte 3a)"),
    ("act_drafting", "PREMISE_DEFENCE", "Atto, premessa per la difesa: la linea della difesa — bozza (79.19.40.40, "
                                        "parte 3d)"),
    ("act_drafting", "PREMISE_DEFENCE_BARE", "Atto, premessa per la difesa: la linea della difesa senza tesi — bozza "
                                             "(79.19.40.40, parte 3d)"),
    ("act_drafting", "PREMISE_NO_DEFENCE", "Atto, premessa per la difesa: nessun motivo della difesa, l'atto non è "
                                           "redatto — bozza (79.19.40.40, parte 3d)"),
    # 79.19.40.41: ACT_DRAFTING and the repairs -- printed lines, instructions and patterns, all drafts
    ("act_drafting", "NAMED_HEAD", "Parere con richiesta d'atto (ACT_DRAFTING spento): titolo della sezione sull'atto "
                                   "adatto — bozza (79.19.40.41, parte 1)"),
    ("act_drafting", "NAMED_FROM_REQUEST", "Atto adatto: l'atto indicato nella richiesta — bozza (79.19.40.41, parte 1)"),
    ("act_drafting", "NAMED_FROM_TABLE", "Atto adatto: l'unico atto della tabella, con articolo e ragione — bozza "
                                         "(79.19.40.41, parte 1)"),
    ("act_drafting", "NAMED_FROM_TABLE_BARE", "Atto adatto: l'unico atto della tabella, senza articolo — bozza "
                                              "(79.19.40.41, parte 1)"),
    ("act_drafting", "NAMED_SEVERAL", "Atto adatto: più atti possibili, i nomi — bozza (79.19.40.41, parte 1)"),
    ("act_drafting", "NOT_ACTIVE", "Atto adatto: la redazione dal caso non è ancora attiva — bozza (79.19.40.41, "
                                   "parte 1)"),
    ("case_frame", "_VALUE_LAW_RE", "Addebito: dove un valore nomina la sua legge (codice o tipo di atto) — bozza "
                                    "(79.19.40.41, parte 2a)"),
    ("case_frame", "_VALUE_PART_RE", "Addebito: un numero dopo «n.», «comma», «co», «c.», «lett.», «par.», «punto» "
                                     "è parte dell'articolo — bozza (79.19.40.41, parte 2a; 79.19.40.44, parte 2)"),
    ("opinion_writer", "CHARGED_LEAD", "Scrittore: titolo del blocco fisso degli articoli contestati — bozza "
                                       "(79.19.40.41, parte 2b)"),
    ("opinion_writer", "CHARGED_RULE", "Scrittore: solo gli articoli elencati sono contestati, gli altri difesa o "
                                       "rischio — bozza (79.19.40.41, parte 2b)"),
    ("act_drafting", "_AGGRAVATING_RUBRICA_RE", "Atto per la difesa: rubrica di una circostanza aggravante, mai un "
                                                "motivo — bozza (79.19.40.41, parte 2d)"),
    ("act_drafting", "REASK_DEFENCE", "Atto non redatto: domanda ripetuta sulla linea difensiva — bozza (79.19.40.41, "
                                      "parte 2e)"),
    ("act_drafting", "_NO_LINE_RE", "Atto non redatto: le risposte che non indicano una linea — bozza (79.19.40.41, "
                                    "parte 2e)"),
    ("act_drafting", "PREMISE_DEFENCE_THESIS", "Atto, premessa per la difesa: la linea indicata dall'utente senza "
                                               "articolo — bozza (79.19.40.41, parte 2e)"),
    # 79.19.40.42: the verified charge, the procedural first result, the special law's head -- all drafts
    ("interactive_flow", "CHARGE_FATE_WHY", "Addebito verificato: destino dell'articolo nel registro — bozza "
                                            "(79.19.40.42, parte 1)"),
    ("interactive_flow", "CHARGE_RECORD_KEPT", "Addebito verificato: perché la scheda è tenuta — bozza (79.19.40.42, "
                                               "parte 1)"),
    ("interactive_flow", "CHARGE_MISSING_WHY", "Addebito verificato: perché un articolo non è stato letto; 79.19.40.44: "
                                               "testo presente, articolo non letto — bozza (79.19.40.42, parte 1; "
                                               "79.19.40.44, parte 1)"),
    ("line_step", "CHARGE_FIXED_MANY", "Passo della linea: più articoli contestati, tutti fissi — bozza (79.19.40.42, "
                                       "parte 1)"),
    ("render_computed", "CHARGE_MISSING_TITLE", "Blocco calcolato: titolo per l'articolo contestato non letto — bozza "
                                                "(79.19.40.42, parte 1)"),
    ("render_computed", "CHARGE_MISSING_LINE", "Blocco calcolato: l'articolo contestato non letto — bozza "
                                               "(79.19.40.42, parte 1)"),
    ("interaction_copy", "PROCEDURE_HEAD_LAW", "Procedibilità: titolo di un articolo di legge speciale con la sua "
                                               "legge — bozza (79.19.40.42, parte 3b)"),
    ("act_drafting", "COLON_HEADING_WORDS", "Parere: parole al massimo di una riga «…:» letta come titolo vuoto — "
                                            "bozza (79.19.40.42, parte 3c)"),
    # 79.19.40.43: the frame call on long documents, the charge not read, the side -- all drafts
    ("case_frame", "REASK_WHY", "Quadro del caso: perché un campo è chiesto di nuovo (risposta interrotta, campo vuoto) "
                                "— bozza (79.19.40.43, parte 1)"),
    ("case_frame", "HELD_CLIENT_RE", "Quadro: il testo mostra il cliente («assisto X» …) — bozza (79.19.40.43, parte 1)"),
    ("case_frame", "HELD_ROLE_RE", "Quadro: il testo mostra il ruolo — bozza (79.19.40.43, parte 1)"),
    ("case_frame", "HELD_STAGE_RE", "Quadro: il testo mostra lo stadio — bozza (79.19.40.43, parte 1)"),
    ("case_frame", "HELD_CHARGE_RE", "Quadro: il testo mostra l'addebito o la domanda — bozza (79.19.40.43, parte 1)"),
    ("case_frame", "NUMBERS_SHORT", "Quadro: frasi fino alle quali tempo e lunghezza della risposta restano quelli di "
                                    "oggi — bozza (79.19.40.43, parte 1)"),
    ("case_frame", "NUMBERS_TOKENS_PER_SENTENCE", "Quadro: token in più per frase oltre la soglia — bozza (79.19.40.43, "
                                                  "parte 1)"),
    ("case_frame", "NUMBERS_TOKENS_CEILING", "Quadro: tetto della lunghezza della risposta — bozza (79.19.40.43, parte 1)"),
    ("case_frame", "NUMBERS_DEADLINE_CEILING_S", "Quadro: tetto del tempo della chiamata — bozza (79.19.40.43, parte 1)"),
    ("interactive_flow", "CHARGE_ACT_ARTICLES", "Imputazione non letta: gli atti (articoli del c.p.p.) che enunciano "
                                                "un'imputazione — bozza (79.19.40.43, parte 1)"),
    ("interactive_flow", "CHARGE_STAGES", "Imputazione non letta: gli stadi in cui un'imputazione c'è — bozza "
                                          "(79.19.40.43, parte 1)"),
    ("interactive_flow", "CHARGE_UNREAD_HEADER", "Intestazione: l'imputazione non è stata letta dal documento — bozza "
                                                 "(79.19.40.43, parte 1)"),
    ("render_computed", "CHARGE_UNREAD_LINE", "Blocco calcolato: l'ipotesi quando l'imputazione dell'atto non è stata "
                                              "letta — bozza (79.19.40.43, parte 1)"),
    ("opinion_writer", "CHARGE_UNREAD_WRITER", "Scrittore: l'imputazione non è stata letta, la linea non va presentata "
                                               "come tale — bozza (79.19.40.43, parte 1)"),
    ("interaction_copy", "CLIENT_SIDE_ONLY", "Intestazione: per quale parte è scritto il parere, senza il nome del "
                                             "cliente — bozza (79.19.40.43, parte 2)"),
    # 79.19.40.44: the charge fetch, the number check, the role, the writer's self-talk -- all drafts
    ("render_computed", "CHARGE_NOT_READ_LINE", "Blocco calcolato: articolo contestato di un testo presente nel corpus, "
                                                "non letto — bozza (79.19.40.44, parte 1)"),
    ("render_computed", "CHARGE_ABROGATED_LINE", "Blocco calcolato: articolo contestato abrogato nel testo del corpus — "
                                                 "bozza (79.19.40.44, parte 1)"),
    ("case_frame", "_DATED_LAW_RE", "Addebito: una legge scritta con data e numero in ogni forma (giorno, anno e numero "
                                    "dell'atto non sono articoli) — bozza (79.19.40.38, parte 3a; 79.19.40.44, parte 2)"),
    ("case_frame", "_VALUE_PARTS_RE", "Addebito: un elenco dopo «commi», «nn.», «lettere» è di parti dell'articolo — "
                                      "bozza (79.19.40.44, parte 2)"),
    ("case_frame", "_VALUE_PART_AFTER_RE", "Addebito: un numero ordinale («1° comma») è parte dell'articolo — bozza "
                                           "(79.19.40.44, parte 2)"),
    ("request_blueprint", "ROLE_REASK", "Ruolo del cliente (ROLE_BY_NUMBERS): seconda domanda quando la risposta non "
                                        "indica nessuna frase e il cliente è nominato — bozza (79.19.40.44, parte 3)"),
    ("opinion_writer", "SELF_TALK_RE", "Parere: frasi sulle istruzioni del redattore (fonti, norme escluse, data di "
                                       "riferimento), tolte — bozza (79.19.40.44, parte 5a)"),
    # 79.19.40.45: the line from what the fit approved, a guessed charge, the fallback -- all drafts
    ("fit_feed", "CHARGE_ALT_SYSTEM", "Ipotesi di reato (CHARGE_GUESS_OPEN): istruzione al modello per scegliere, "
                                      "nella stessa partizione, le altre qualificazioni possibili — bozza (79.19.40.45, "
                                      "parte 2b)"),
    ("fit_feed", "CHARGE_ALT_TITLE", "Ipotesi di reato (CHARGE_GUESS_OPEN): etichetta del reato ipotizzato nel "
                                     "messaggio — bozza (79.19.40.45, parte 2b)"),
    ("interactive_flow", "LINE_RECORD_WHY", "Scheda costruita per una linea: perché i suoi elementi non sono stati "
                                            "letti (riga di log line_record) — bozza (79.19.40.45, parte 1d)"),
    ("line_step", "GUESS_ROAD", "Passo della linea: strada dell'ipotesi della prima lettura, mai fissata — bozza "
                                "(79.19.40.45, parte 2a)"),
    ("line_step", "ALT_ROAD", "Passo della linea: strada di un'alternativa all'ipotesi approvata dal giudizio — bozza "
                              "(79.19.40.45, parte 2b)"),
    ("line_step", "APPROVED_ROAD", "Passo della linea: strada di un articolo approvato dal giudizio — bozza "
                                   "(79.19.40.45, parte 1b)"),
    ("line_step", "FED_ROAD", "Passo della linea: strada di un articolo senza scheda approvato dal giudizio — bozza "
                              "(79.19.40.45, parte 1b)"),
    ("line_step", "NO_CHARGE_NOTE", "Passo della linea, rito penale senza addebito: istruzione a scegliere la "
                                    "qualificazione — bozza (79.19.40.45, parte 2c)"),
    ("line_step", "ALLOWED_NOTE", "Passo della linea, seconda domanda: i candidati ancora ammessi come «linea» — bozza "
                                  "(79.19.40.45, parte 3)"),
    ("line_step", "REFUSED_NOTE", "Passo della linea, seconda domanda: il candidato rifiutato — bozza (79.19.40.45, "
                                  "parte 3)"),
    ("interactive_flow", "LINE_RECORD_TOPIC", "Scheda costruita per una linea senza scheda: titolo del tema — bozza "
                                              "(79.19.40.45, parte 1d)"),
    ("interactive_flow", "LINE_RECORD_KEPT", "Scheda costruita per una linea senza scheda: perché è tenuta — bozza "
                                             "(79.19.40.45, parte 1d)"),
    ("opinion_writer", "ELEMENTS_UNREAD_LINE", "Materiale del redattore: elementi di una linea non letti — bozza "
                                               "(79.19.40.45, parte 1d)"),
    # 79.19.40.45.1: three repairs -- all drafts
    ("line_step", "NOT_CHARGED", "Passo della linea, line_pool: perché un reato approvato non è candidato con un "
                                 "addebito definito — bozza (79.19.40.45.1, parte 1)"),
    ("line_step", "FALLBACK_NONE", "Passo della linea: nessun candidato può essere la «linea», passo non chiamato "
                                   "(fallback_by) — bozza (79.19.40.45.1, parte 2)"),
    ("line_step", "pool_refusals", "Passo della linea, line_pool_empty: perché un candidato non può essere la «linea» "
                                   "— bozza (79.19.40.45.1, parte 2)"),
    ("line_step", "ROLES_MISSING_NOTE", "Passo della linea, seconda domanda: i candidati lasciati senza ruolo — bozza "
                                        "(79.19.40.45.1, parte 3)"),
    ("../scripts/smoke_corpus", "no_lead_why", "smoke_corpus.py line: perché la prova non stampa una linea — bozza "
                                               "(79.19.40.45.1, parte 2)"),
    # 79.19.40.46: one rule for every kind of case -- all drafts
    ("established", "GUESS_SKIPPED", "heavier_than_charge: valore di «skipped» quando l'addebito è un'ipotesi "
                                     "(STATED_ONLY) — bozza (79.19.40.46, parte 1)"),
    ("established", "CONDOTTA_SYSTEM", "Condotta dell'amministrazione: istruzione al modello (atto, silenzio, diniego, "
                                       "altro) — bozza (79.19.40.46, parte 2)"),
    ("established", "CONDOTTA_FIT_LINE", "Verifica di applicabilità: la riga della condotta con i fatti — bozza "
                                         "(79.19.40.46, parte 2)"),
    ("established", "CONDOTTA_STEP_LINE", "Passo della linea: la riga della condotta — bozza (79.19.40.46, parte 2)"),
    ("established", "ELEMENTS_KEPT", "Scheda costruita per la prova degli elementi: perché è tenuta — bozza "
                                     "(79.19.40.46, parte 3a)"),
    ("established", "NOT_TESTED_WHY", "elements_test: perché un candidato resta «non provato» — bozza "
                                      "(79.19.40.46, parte 3a)"),
    ("established", "ELEMENTS_FIXED_NOTE", "Passo della linea: la «linea» fissata dagli elementi accertati — bozza "
                                           "(79.19.40.46, parte 3b)"),
    ("established", "OPEN_NOTE", "Passo della linea: qualificazione aperta, solo candidati «da provare» — bozza "
                                 "(79.19.40.46, parte 3b)"),
    ("established", "QUALIFICATION_LINE", "Risposta, parte calcolata: la qualificazione accertata — bozza "
                                          "(79.19.40.46, parte 3c)"),
    ("established", "QUALIFICATION_OPEN_TITLE", "Risposta, parte calcolata: titolo del blocco «Qualificazione da "
                                                "chiarire» — bozza (79.19.40.46, parte 3c)"),
    ("established", "QUALIFICATION_OPEN_ITEM", "Risposta, «Qualificazione da chiarire»: l'elemento non provato di un "
                                               "candidato — bozza (79.19.40.46, parte 3c)"),
    ("established", "QUALIFICATION_OPEN_QUESTION", "Risposta, «Qualificazione da chiarire»: la domanda della scheda — "
                                                   "bozza (79.19.40.46, parte 3c)"),
    # 79.19.40.46.1: three repairs and the passage by number -- all drafts
    ("established", "AMBITO_SYSTEM", "Funzione di un articolo di procedura (rimedio, fattispecie, procedura…): "
                                     "istruzione al modello, chiamata propria — bozza (79.19.40.46.1, parte 1)"),
    ("established", "BY_BOTH", "elements_test: «class_by» quando elementi e giudizio concordano — bozza "
                               "(79.19.40.46.1, parte 2)"),
    ("established", "FIT_NOT_CONFIRMED", "elements_test e qualificazione: elementi provati che il giudizio di "
                                         "applicabilità non conferma — bozza (79.19.40.46.1, parte 2)"),
    ("established", "QUALIFICATION_PENDING_LINE", "Risposta, parte calcolata: un solo candidato «da provare» — bozza "
                                                  "(79.19.40.46.1, parte 3)"),
    ("rulings", "PASSAGE_SYSTEM", "Pronunce, passaggio scelto per numero di frase: istruzione al modello — bozza "
                                  "(79.19.40.46.1, parte 4)"),
    ("rulings", "PASSAGE_ARTICLE_TEMPLATE", "Pronunce, passaggio per numero: l'articolo, gli elementi, le domande e "
                                            "i fatti nel messaggio — bozza (79.19.40.46.1, parte 4)"),
    ("rulings", "PASSAGE_RULING_TEMPLATE", "Pronunce, passaggio per numero: una pronuncia con le frasi numerate — "
                                           "bozza (79.19.40.46.1, parte 4)"),
    ("rulings", "PASSAGE_NONE", "Pronunce, passaggio per numero: una parte vuota del messaggio — bozza "
                                "(79.19.40.46.1, parte 4)"),
    # 79.19.40.48 (ARTICLE_PAIRS): the pairs at the line step and at the writer
    ("article_pairs", "LINE_TITLE", "Passo della linea e redattore: titolo del blocco delle distinzioni tra articoli "
                                    "— bozza (79.19.40.48)"),
    ("article_pairs", "ITEM_HEAD", "Distinzioni tra articoli: l'intestazione di una voce, i due articoli nell'ordine "
                                   "della scheda — bozza (79.19.40.48)"),
    ("article_pairs", "ONLY_WHEN", "Distinzioni tra articoli: la condizione della voce — bozza (79.19.40.48)"),
    ("article_pairs", "SOURCE_LINE", "Distinzioni tra articoli: la fonte della voce — bozza (79.19.40.48)"),
    ("article_pairs", "NOT_IN_ARCHIVE", "Redattore, distinzioni tra articoli: una pronuncia che il corpus non contiene, "
                                        "senza estremi — bozza (79.19.40.48, parte 3)"),
    ("article_pairs", "LINE_RULE", "Passo della linea: istruzione sulle distinzioni tra articoli — bozza "
                                   "(79.19.40.48, parte 2)"),
    ("article_pairs", "WRITER_RULE", "Redattore: istruzione sulle distinzioni tra articoli — bozza (79.19.40.48, "
                                     "parte 3)"),
    ("article_pairs", "PROMOTED_ROAD", "Passo della linea: la strada di un articolo promosso da una coppia — bozza "
                                       "(79.19.40.48, parte 2)"),
    ("article_pairs", "RECORD_KEPT", "Scheda portata da una coppia di articoli: perché è tenuta — bozza "
                                     "(79.19.40.48, parte 1)"),
    ("rulings", "PAIR_POINT_LABEL", "Risposta, «Giurisprudenza»: la pronuncia di una coppia, il criterio sul punto "
                                    "(non citato tra virgolette) — bozza (79.19.40.48, parte 3)"),
    # 79.19.40.49: the confirmation question (REQUEST_CONFIRM) and the request read (ANSWER_STATES_REQUEST)
    ("request_blueprint", "CONFIRM_QUESTION", "Domanda di conferma: parere o atto, e quale atto — bozza (79.19.40.49, "
                                              "parte 2)"),
    ("request_blueprint", "CONFIRM_CHOICES", "Domanda di conferma: le scelte — bozza (79.19.40.49, parte 2)"),
    ("request_blueprint", "CONFIRM_UNSETTLED", "Domanda di conferma: una risposta che non indica nulla (solo nel log) "
                                               "— bozza (79.19.40.49, parte 2)"),
    ("request_blueprint", "STATED_LEAD", "Risposta, prima riga: la richiesta letta — bozza (79.19.40.49, parte 3)"),
    ("request_blueprint", "STATED_CONFIRMED", "Risposta, prima riga: dopo la domanda di conferma — bozza "
                                              "(79.19.40.49, parte 3)"),
    ("request_blueprint", "STATED_LINE", "Risposta, prima riga: la forma — bozza (79.19.40.49, parte 3)"),
    ("request_blueprint", "STATED_ACT_DRAFTED", "Risposta, prima riga: un atto redatto — bozza (79.19.40.49, parte 3)"),
    ("request_blueprint", "STATED_ACT_OFF", "Risposta, prima riga: un atto chiesto, redazione non attiva — bozza "
                                            "(79.19.40.49, parte 3)"),
    ("request_blueprint", "STATED_ACT_UNNAMED", "Risposta, prima riga: l'atto non indicato — bozza (79.19.40.49, "
                                                "parte 3)"),
    ("request_blueprint", "STATED_ACT_NOT_ACTIVE", "Risposta, prima riga: la redazione degli atti non è attiva — bozza "
                                                   "(79.19.40.49, parte 3)"),
    ("request_blueprint", "STATED_KINDS", "Risposta, prima riga: i nomi delle richieste — bozza (79.19.40.49, "
                                          "parte 3)"),
    # 79.19.40.50: the cards' lines (CARD_RESCUE, CARD_AT_FIT) and the writer's required articles (WRITER_MUST_USE)
    ("card_checks", "CHECK_SYSTEM", "Controllo delle schede: istruzione della chiamata (riscontro, escluso, nessuno), "
                                    "italiano e inglese — bozza (79.19.40.50, parte 1)"),
    ("card_checks", "CHECK_HEAD", "Controllo delle schede: le intestazioni del messaggio — bozza (79.19.40.50, "
                                  "parte 1)"),
    ("card_checks", "RECORD_KEPT", "Scheda recuperata dalle righe della scheda: perché è tenuta — bozza "
                                   "(79.19.40.50, parte 1)"),
    ("card_checks", "RESCUED_ROAD", "Passo della linea: la strada di un articolo recuperato dalla scheda — bozza "
                                    "(79.19.40.50, parte 1)"),
    ("card_checks", "WHY_GRADE", "Log card_rescue: perché era fuori, un voto 0-1 — bozza (79.19.40.50, parte 1)"),
    ("card_checks", "WHY_CAP", "Log card_rescue: perché era fuori, il limite della graduazione — bozza "
                               "(79.19.40.50, parte 1)"),
    ("card_checks", "WHY_GATE", "Log card_rescue: perché era fuori, un filtro — bozza (79.19.40.50, parte 1)"),
    ("card_checks", "WHY_DEMOTED", "Log card_rescue: perché era fuori, retrocesso da un filtro — bozza "
                                   "(79.19.40.50, parte 1)"),
    ("card_checks", "WHY_GENERAL", "Log card_rescue: perché era fuori, la parte generale — bozza (79.19.40.50, "
                                   "parte 1)"),
    ("card_checks", "WHY_GRADE2", "Log card_rescue: perché era fuori, un grado 2 che lo scrittore può trattenere — "
                                  "bozza (79.19.40.50, parte 1)"),
    ("card_checks", "WHY_DROPPED", "Log card_rescue: perché era fuori, una scheda esclusa — bozza (79.19.40.50, "
                                   "parte 1)"),
    ("card_checks", "AT_FIT_TITLE", "Giudizio di applicabilità: titolo del blocco della scheda — bozza "
                                    "(79.19.40.50, parte 2)"),
    ("card_checks", "AT_FIT_APPLIES", "Giudizio di applicabilità, blocco della scheda: le righe «si applica» — bozza "
                                      "(79.19.40.50, parte 2)"),
    ("card_checks", "AT_FIT_NOT", "Giudizio di applicabilità, blocco della scheda: le righe «non si applica» — bozza "
                                  "(79.19.40.50, parte 2)"),
    ("card_checks", "AT_FIT_RULE", "Giudizio di applicabilità: l'istruzione sulla scheda (una riga, solo con una "
                                   "scheda nel lotto) — bozza (79.19.40.50, parte 2)"),
    ("must_use", "REWRITE_SYSTEM", "Redattore, articoli necessari: istruzione della riscrittura della sezione, "
                                   "italiano e inglese — bozza (79.19.40.50, parte 3)"),
    ("must_use", "REWRITE_HEAD", "Redattore, articoli necessari: le intestazioni del messaggio — bozza "
                                 "(79.19.40.50, parte 3)"),
    ("must_use", "WHY_SHORTER", "Log writer_must_use: riscrittura scartata perché più corta — bozza (79.19.40.50, "
                                "parte 3)"),
    ("must_use", "WHY_DROPPED", "Log writer_must_use: riscrittura scartata perché perde un articolo — bozza "
                                "(79.19.40.50, parte 3)"),
    ("must_use", "WHY_STILL", "Log writer_must_use: riscrittura tenuta, manca ancora qualcosa — bozza "
                              "(79.19.40.50, parte 3)"),
    ("distinction_notes", "EACH_SYSTEM", "Note di distinzione, un fatto alla volta: istruzione della chiamata sui "
                                         "fatti (F1-F3, N1-N2; una frase S o «no») — bozza (79.19.40.51, parte 2)"),
    ("distinction_notes", "EACH_HEAD", "Note di distinzione, un fatto alla volta: le intestazioni del messaggio — bozza "
                                       "(79.19.40.51, parte 2)"),
    ("distinction_notes", "EACH_WHY_FACT", "Log distinction_notes_facts: un fatto non enunciato — bozza (79.19.40.51, "
                                           "parte 2)"),
    ("distinction_notes", "EACH_WHY_NOT", "Log distinction_notes_facts: un fatto contrario enunciato — bozza "
                                          "(79.19.40.51, parte 2)"),
    ("distinction_notes", "EACH_WHY_NO_FACTS", "Log distinction_notes_facts: una nota senza fatti — bozza (79.19.40.51, "
                                               "parte 2)"),
    ("distinction_notes", "EACH_WHY_BEYOND", "Log distinction_notes_facts: una nota oltre il limite dei giudizi — "
                                             "bozza (79.19.40.51, parte 2)"),
    ("distinction_notes", "SKIP_FILE", "Log notes_loaded / smoke notes: un file della cartella non letto — bozza "
                                       "(79.19.40.51, parte 1)"),
    ("distinction_notes", "SKIP_NOT_LIST", "Log notes_loaded / smoke notes: un file che non è una lista — bozza "
                                           "(79.19.40.51, parte 1)"),
    ("distinction_notes", "SKIP_NOT_OBJECT", "Log notes_loaded / smoke notes: una voce che non è un oggetto — bozza "
                                             "(79.19.40.51, parte 1)"),
    ("distinction_notes", "SKIP_MISSING", "Log notes_loaded / smoke notes: un campo mancante — bozza (79.19.40.51, "
                                          "parte 1)"),
    ("distinction_notes", "SKIP_SHAPE", "Log notes_loaded / smoke notes: un campo senza la forma attesa — bozza "
                                        "(79.19.40.51, parte 1)"),
    ("distinction_notes", "SKIP_FACTS", "Log notes_loaded / smoke notes: «facts» fuori da 1-3 — bozza (79.19.40.51, "
                                        "parte 1)"),
    ("distinction_notes", "SKIP_NOT_FACTS", "Log notes_loaded / smoke notes: «not_facts» oltre 2 — bozza "
                                            "(79.19.40.51, parte 1)"),
    ("distinction_notes", "SKIP_STATUS", "Log notes_loaded / smoke notes: uno stato diverso da draft / approved — "
                                         "bozza (79.19.40.51, parte 1)"),
    ("distinction_notes", "SKIP_LEAD", "Log notes_loaded / smoke notes: un «lead» fuori da «groups» e «fetch» — bozza "
                                       "(79.19.40.51, parte 1)"),
    ("distinction_notes", "SKIP_YIELDS", "Log notes_loaded / smoke notes: «yields_to» con un id sconosciuto — bozza "
                                         "(79.19.40.51, parte 1)"),
    ("distinction_notes", "SKIP_DUPLICATE", "Log notes_loaded / smoke notes: un id ripetuto nella cartella — bozza "
                                            "(79.19.40.51, parte 1)"),
    ("distinction_notes", "MAIN_LINE_RE", "Controllo del redattore (WRITER_MUST_USE): dove il testo della nota indica "
                                          "la linea principale — bozza (79.19.40.51, parte 3)"),
    ("distinction_notes", "_LINE_STOP_RE", "Controllo del redattore (WRITER_MUST_USE): dove finisce la linea "
                                           "principale nel testo della nota — bozza (79.19.40.51, parte 3)"),
    ("act_drafting", "NOTE_NORMS_LINE", "Atto (NOTES_TO_ACT): la riga della scheda con le norme delle note applicate — "
                                        "bozza (79.19.40.51, parte 3)"),
    ("distinction_notes", "BRANCH_RULE", "Note di distinzione, rami: la frase aggiunta all'istruzione della chiamata sui fatti quando una nota ha rami (B1.W1 …) — bozza (79.19.40.53)"),
    ("distinction_notes", "BRANCH_HEAD", "Note di distinzione, rami: l'intestazione dei fatti dei rami nel messaggio — bozza (79.19.40.53)"),
    ("distinction_notes", "BRANCH_LINE", "Note di distinzione, rami: la riga sopra il testo della nota per la linea, il redattore e l'atto — bozza (79.19.40.53)"),
    ("distinction_notes", "BRANCH_WHY_ONE", "Log note_branches: un solo ramo accertato — bozza (79.19.40.53)"),
    ("distinction_notes", "BRANCH_WHY_NONE", "Log note_branches: nessun ramo accertato — bozza (79.19.40.53)"),
    ("distinction_notes", "BRANCH_WHY_MANY", "Log note_branches: più rami accertati, nessuno scelto — bozza (79.19.40.53)"),
    ("distinction_notes", "BRANCH_WHY_NOT_APPLIED", "Log note_branches: la nota non si applica — bozza (79.19.40.53)"),
    ("distinction_notes", "BRANCH_WHY_NOT_JUDGED", "Log note_branches: rami non giudicati senza NOTE_FACTS_EACH — bozza (79.19.40.53)"),
    ("distinction_notes", "BRANCH_WHY_FAILED", "Log note_branches: la chiamata dei fatti è fallita — bozza (79.19.40.53)"),
    ("distinction_notes", "BRANCH_WHY_BAD", "Log note_branches: rami non validi di una nota del file dati — bozza (79.19.40.53)"),
    ("distinction_notes", "BRANCH_WHY_SECOND", "Log note_branches: ramo della seconda nota, subordinato — bozza (79.19.40.53)"),
    ("distinction_notes", "SKIP_BRANCHES_LEAD", "Log notes_loaded / smoke notes: «branches» con un «lead» della nota — bozza (79.19.40.53)"),
    ("distinction_notes", "SKIP_BRANCHES_COUNT", "Log notes_loaded / smoke notes: rami fuori da 2-4 — bozza (79.19.40.53)"),
    ("distinction_notes", "SKIP_BRANCH_SHAPE", "Log notes_loaded / smoke notes: un ramo senza la forma attesa — bozza (79.19.40.53)"),
    ("distinction_notes", "SKIP_BRANCH_WHEN", "Log notes_loaded / smoke notes: «when» di un ramo fuori da 1-2 — bozza (79.19.40.53)"),
    ("distinction_notes", "SKIP_BRANCH_LEAD", "Log notes_loaded / smoke notes: il «lead» di un ramo fuori da «groups» e «fetch» — bozza (79.19.40.53)"),
    ("distinction_notes", "SKIP_BRANCH_DUPLICATE", "Log notes_loaded / smoke notes: un id di ramo ripetuto — bozza (79.19.40.53)"),
    ("line_step", "BRANCH_SUB_ROAD", "Passo della linea (NOTE_BRANCHES): la strada di un ramo non accertato, al più «subordinata» — bozza (79.19.40.53)"),
    ("must_use", "LINE_SYSTEM", "Controllo della linea (WRITER_LINE_HOLDS): istruzione della riscrittura della sezione sulla linea principale — bozza (79.19.40.54)"),
    ("must_use", "LINE_ADD", "Controllo della linea (WRITER_LINE_HOLDS): la frase aggiunta quando la riscrittura è condivisa con WRITER_MUST_USE — bozza (79.19.40.54)"),
    ("must_use", "LINE_HEAD", "Controllo della linea (WRITER_LINE_HOLDS): le intestazioni del messaggio di riscrittura — bozza (79.19.40.54)"),
    ("must_use", "LINE_HOW_DEFENCE", "Log writer_line_holds: come è letta la linea dell'assistito — bozza (79.19.40.54)"),
    ("must_use", "LINE_HOW_LEAD", "Log writer_line_holds: come è letta la linea dell'assistito — bozza (79.19.40.54)"),
    ("must_use", "LINE_HOW_DEFENDANT", "Log writer_line_holds: come è letta la linea dell'assistito — bozza (79.19.40.54)"),
    ("must_use", "LINE_NOT_VIEW", "Log writer_line_holds: perché il controllo non è eseguito — bozza (79.19.40.54)"),
    ("must_use", "LINE_NOT_ACCUSED", "Log writer_line_holds: perché il controllo non è eseguito — bozza (79.19.40.54)"),
    ("must_use", "LINE_NOT_LEAD", "Log writer_line_holds: perché il controllo non è eseguito — bozza (79.19.40.54)"),
    ("must_use", "LINE_NOT_FAILED", "Log writer_line_holds: perché il controllo non è eseguito — bozza (79.19.40.54)"),
    ("must_use", "LINE_NOT_EXPOSED", "Log writer_line_holds: perché il controllo non è eseguito — bozza (79.19.40.54)"),
    ("must_use", "LINE_WHY_HOLDS", "Log writer_line_holds: l'esito del controllo — bozza (79.19.40.54)"),
    ("must_use", "LINE_WHY_NO_SECTION", "Log writer_line_holds: l'esito del controllo — bozza (79.19.40.54)"),
    ("must_use", "LINE_WHY_LATE", "Log writer_line_holds: l'esito del controllo — bozza (79.19.40.54)"),
    ("must_use", "LINE_WHY_OTHER", "Log writer_line_holds: l'esito del controllo — bozza (79.19.40.54)"),
    ("must_use", "LINE_WHY_STILL", "Log writer_line_holds: l'esito della riscrittura — bozza (79.19.40.54)"),
    ("must_use", "LINE_WHY_DONE", "Log writer_line_holds: l'esito della riscrittura — bozza (79.19.40.54)"),
    ("distinction_notes", "BOUND_LINE", "Note di distinzione, vincolo dei rami (NOTE_BRANCH_BOUND): la riga sopra il testo della nota per la linea, il redattore e l'atto — bozza (79.19.40.55)"),
    ("distinction_notes", "BOUND_SETTLED", "Log note_branch_bound: perché nessuna nota vincola la linea — bozza (79.19.40.55)"),
    ("distinction_notes", "BOUND_NOT_BRANCHES", "Log note_branch_bound: NOTE_BRANCHES spento — bozza (79.19.40.55)"),
    ("distinction_notes", "BOUND_NOT_LEAD", "Log note_branch_bound: NOTE_LEAD spento — bozza (79.19.40.55)"),
    ("distinction_notes", "BOUND_NOT_HELD", "Log note_branch_bound: nessun lead dei rami nel corpus — bozza (79.19.40.55)"),
    ("distinction_notes", "MEANING_WHY_EACH_OFF", "Log notes_by_meaning: NOTE_FACTS_EACH spento — bozza (79.19.40.55)"),
    ("distinction_notes", "MEANING_WHY_NO_CASE", "Log notes_by_meaning: nessun testo del caso — bozza (79.19.40.55)"),
    ("line_step", "BOUND_ROAD", "Passo della linea (NOTE_BRANCH_BOUND): la strada di un lead della nota che vincola la linea — bozza (79.19.40.55)"),
    ("distinction_notes", "LEAD_UNREAD", "Note di distinzione: perché un lead della nota non è offerto al passo della linea — il corpus non lo ha restituito (log) — bozza (79.19.40.55.1)"),
    ("distinction_notes", "LEAD_NOT_OFFERED", "Note di distinzione: perché un lead della nota non è tra i candidati della linea (log) — bozza (79.19.40.55.1)"),
    ("line_step", "BRANCH_SUB_KEPT", "Passo della linea (NOTE_BRANCHES): esito di un ramo non accertato nominato linea quando il ramo scelto non è offerto (log) — bozza (79.19.40.55.1)"),
    ("line_step", "LEAD_RULE_HEAVIER", "Passo della linea: regola di ruolo che tiene un lead della nota fuori dalla linea — più grave dell'addebito (log) — bozza (79.19.40.55.1)"),
    ("line_step", "LEAD_RULE_NON_OFFENCE", "Passo della linea: regola di ruolo — non è un reato nella vista penale (log) — bozza (79.19.40.55.1)"),
    ("line_step", "LEAD_RULE_CHARGE", "Passo della linea: regola di ruolo — addebito fissato (log) — bozza (79.19.40.55.1)"),
    ("line_step", "LEAD_RULE_ACT", "Passo della linea: regola di ruolo — atto impugnato fissato (log) — bozza (79.19.40.55.1)"),
    ("remedy_by_stage", "BLOCK", "Parere (REMEDY_BY_STAGE): il blocco del rimedio nel messaggio al redattore — bozza (79.19.40.56)"),
    ("remedy_by_stage", "BLOCK_NOTE", "Parere (REMEDY_BY_STAGE): il blocco del rimedio quando la nota indica un altro articolo dello stesso codice di procedura — bozza (79.19.40.56)"),
    ("remedy_by_stage", "BLOCK_ARTICLES", "Parere (REMEDY_BY_STAGE): gli articoli del rimedio tra parentesi nel blocco — bozza (79.19.40.56)"),
    ("remedy_by_stage", "BLOCK_ARTICLE", "Parere (REMEDY_BY_STAGE): un articolo nel blocco — bozza (79.19.40.56)"),
    ("remedy_by_stage", "BLOCK_STAGE", "Parere (REMEDY_BY_STAGE): la fase con la frase del caso letta dalla regola — bozza (79.19.40.56)"),
    ("remedy_by_stage", "REMEDY_STATUS", "Parere (REMEDY_BY_STAGE): lo stato dell'articolo del rimedio nel messaggio al redattore — bozza (79.19.40.56)"),
    ("remedy_by_stage", "HEADINGS", "Parere (REMEDY_BY_STAGE): i titoli che valgono come sezione sul rimedio (controllo) — bozza (79.19.40.56)"),
    ("remedy_by_stage", "LABEL_STOP", "Parere (REMEDY_BY_STAGE): le parole dell'etichetta che il controllo non cerca — bozza (79.19.40.56)"),
    ("remedy_by_stage", "REMEDY_SYSTEM", "Parere (REMEDY_BY_STAGE): l'istruzione della riscrittura quando manca solo il rimedio — bozza (79.19.40.56)"),
    ("remedy_by_stage", "REMEDY_ADD", "Parere (REMEDY_BY_STAGE): l'istruzione aggiunta alla riscrittura condivisa (WRITER_MUST_USE / WRITER_LINE_HOLDS) — bozza (79.19.40.56)"),
    ("remedy_by_stage", "REMEDY_HEAD", "Parere (REMEDY_BY_STAGE): i titoli del messaggio della riscrittura — bozza (79.19.40.56)"),
    ("remedy_by_stage", "WHY_FORM", "Log remedy_by_stage: perché non è dato un rimedio — modulo degli istituti — bozza (79.19.40.56)"),
    ("remedy_by_stage", "WHY_NO_REMEDY", "Log remedy_by_stage: la riga non ha un rimedio — bozza (79.19.40.56)"),
    ("remedy_by_stage", "WHY_NOTE_SAME", "Log remedy_by_stage: il rimedio è già la linea della nota — bozza (79.19.40.56)"),
    ("remedy_by_stage", "WHY_STILL", "Log remedy_by_stage: riscrittura scartata, manca la sezione sul rimedio — bozza (79.19.40.56)"),
    ("remedy_by_stage", "NOTE_AS_LINE", "Log remedy_by_stage: la nota indica lo stesso articolo — bozza (79.19.40.56)"),
    ("remedy_by_stage", "NOTE_AS_FIRST", "Log remedy_by_stage: la nota indica un altro articolo, prima della riga — bozza (79.19.40.56)"),
    ("remedy_by_stage", "NOT_IN_CORPUS", "Log del server: un articolo del rimedio che il corpus non ha — bozza (79.19.40.56)"),
    ("act_choice", "FINAL_JUDGMENT_RE", "Fase «ottemperanza» (REMEDY_BY_STAGE): una sentenza definitiva — schema — bozza (79.19.40.56)"),
    ("act_choice", "NOT_COMPLIED_RE", "Fase «ottemperanza» (REMEDY_BY_STAGE): l'amministrazione non ha eseguito — schema — bozza (79.19.40.56)"),
    ("act_choice", "PENAL_DECREE_RE", "Fase «decreto_penale» (REMEDY_BY_STAGE): il decreto penale di condanna — schema — bozza (79.19.40.56)"),
    ("act_choice", "SERVED_RE", "Fase «decreto_penale» (REMEDY_BY_STAGE): il decreto notificato o ricevuto — schema — bozza (79.19.40.56)"),
    ("act_choice", "ENFORCEABLE_NOW_RE", "Fase «decreto_penale» (REMEDY_BY_STAGE): il decreto già esecutivo, escluso — schema — bozza (79.19.40.56)"),
    ("act_choice", "TITLE_RE", "Fase «titolo_esecutivo» (REMEDY_BY_STAGE): il titolo esecutivo — schema — bozza (79.19.40.56)"),
    ("act_choice", "NOT_PAID_RE", "Fase «titolo_esecutivo» (REMEDY_BY_STAGE): il debitore non paga — schema — bozza (79.19.40.56)"),
    ("../scripts/smoke_corpus", "NOT_REACHED", "smoke_corpus.py act: la riga remedy_by_stage quando la scelta dell'atto non è raggiunta — bozza (79.19.40.56)"),
    ("writer_context", "REDUCED", "Parere, atto, riscrittura: il segno di un articolo ridotto ai commi indicati per stare nella finestra del modello — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "GAP", "Parere: il segno di una parte tolta dentro un articolo ridotto — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "HOW_MEASURED", "Log writer_context: come si conta il prompt — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "CUT_GRADE2", "Log writer_context: taglio (a), materiale di grado 2 — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "CUT_PASSAGES", "Log writer_context: taglio (b), passi oltre i primi due — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "CUT_FETCH", "Log writer_context: taglio (c), articolo di una nota ridotto — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "CUT_LINE", "Log writer_context: taglio (c), articolo della linea ridotto — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "CUT_NOTE", "Log writer_context: taglio (d), testo della nota ridotto — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "CUT_PAIRS", "Log writer_context: taglio (e), blocco delle coppie — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "CUT_OTHER", "Log writer_context: taglio (e), altro articolo — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "CUT_REWRITE_REDUCED", "Log writer_context (riscrittura): articolo ridotto — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "CUT_REWRITE_OUT", "Log writer_context (riscrittura): testo dell'articolo tolto — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "CUT_ACT_NOTE", "Log writer_context (atto): nota ridotta al primo paragrafo — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "CUT_ACT_NOTE_OUT", "Log writer_context (atto): nota tolta — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "WHY_FITS", "Log writer_context: nei limiti — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "WHY_TRIMMED", "Log writer_context: ridotto per priorità — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "WHY_STILL_OVER", "Log writer_context: oltre il budget dopo ogni taglio — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "WHY_RETRIED", "Log writer_context: rifiutato per lunghezza, riprovato — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "WHY_FELL_BACK", "Log writer_context: rifiutato due volte, pagina precedente — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "WHY_NOTHING_MORE", "Log writer_context: rifiutato e nulla più da tagliare — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "WHY_OTHER_ERROR", "Log writer_context: chiamata fallita per altro motivo — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "WHY_CLAIMS", "Log writer_context: percorso a tesi non misurato — bozza (79.19.40.57, Repair 1)"),
    ("writer_context", "LENGTH_RE", "Lettura del rifiuto per lunghezza del server — schema — bozza (79.19.40.57, Repair 1)"),
    ("secondary_argued", "HEAD_SUB", "Parere (SECONDARY_ARGUED): il titolo della sezione sulle linee subordinate — bozza (79.19.40.58)"),
    ("secondary_argued", "HEAD_MORE", "Parere (SECONDARY_ARGUED): il titolo della sezione sugli articoli delle note — bozza (79.19.40.58)"),
    ("secondary_argued", "TO_VERIFY", "Parere (SECONDARY_ARGUED): le parole che segnano un fatto che il caso non dice — bozza (79.19.40.58)"),
    ("secondary_argued", "BLOCK_HEAD", "Parere (SECONDARY_ARGUED): il blocco per il redattore, intestazione — bozza (79.19.40.58)"),
    ("secondary_argued", "BLOCK_SUB", "Parere (SECONDARY_ARGUED): il blocco per il redattore, le linee subordinate — bozza (79.19.40.58)"),
    ("secondary_argued", "BLOCK_MORE", "Parere (SECONDARY_ARGUED): il blocco per il redattore, gli articoli delle note — bozza (79.19.40.58)"),
    ("secondary_argued", "BLOCK_ITEM", "Parere (SECONDARY_ARGUED): il blocco per il redattore, una riga per articolo — bozza (79.19.40.58)"),
    ("secondary_argued", "BLOCK_RULE", "Parere (SECONDARY_ARGUED): il blocco per il redattore, che cosa contiene ogni paragrafo — bozza (79.19.40.58)"),
    ("secondary_argued", "ADD_SYSTEM", "Parere (SECONDARY_ARGUED): l'istruzione della chiamata aggiuntiva — bozza (79.19.40.58)"),
    ("secondary_argued", "ADD_HEAD", "Parere (SECONDARY_ARGUED): le intestazioni del messaggio della chiamata aggiuntiva — bozza (79.19.40.58)"),
    ("secondary_argued", "MARK_RE", "Parere (SECONDARY_ARGUED): il segno [[art. …]] che apre un paragrafo restituito — schema — bozza (79.19.40.58)"),
    ("secondary_argued", "SUB_HEAD_RE", "Parere (SECONDARY_ARGUED): i titoli letti come sezione subordinata già scritta — schema — bozza (79.19.40.58)"),
    ("secondary_argued", "MORE_HEAD_RE", "Parere (SECONDARY_ARGUED): i titoli letti come sezione degli argomenti ulteriori già scritta — schema — bozza (79.19.40.58)"),
    ("secondary_argued", "WHY_FORM", "Log secondary_argued: non eseguito, modulo degli istituti — bozza (79.19.40.58)"),
    ("secondary_argued", "WHY_ACT", "Log secondary_argued: non eseguito, richiesta di un atto — bozza (79.19.40.58)"),
    ("secondary_argued", "WHY_NOTHING", "Log secondary_argued: nessuna linea subordinata e nessuna nota — bozza (79.19.40.58)"),
    ("secondary_argued", "WHY_NO_TEXT", "Log secondary_argued: nessun parere scritto — bozza (79.19.40.58)"),
    ("secondary_argued", "DROP_SHORT", "Log secondary_argued: paragrafo scartato, troppo corto — bozza (79.19.40.58)"),
    ("secondary_argued", "DROP_OTHER", "Log secondary_argued: paragrafo scartato, nomina un altro articolo — bozza (79.19.40.58)"),
    ("secondary_argued", "DROP_UNNAMED", "Log secondary_argued: paragrafo scartato, non nomina l'articolo — bozza (79.19.40.58)"),
    ("secondary_argued", "DROP_NO_FACT", "Log secondary_argued: paragrafo scartato, né fatto del caso né «da verificare» — bozza (79.19.40.58)"),
    ("secondary_argued", "DROP_TWICE", "Log secondary_argued: paragrafo scartato, secondo per lo stesso articolo — bozza (79.19.40.58)"),
    ("secondary_argued", "DROP_NOT_ASKED", "Log secondary_argued: paragrafo scartato, articolo non richiesto — bozza (79.19.40.58)"),
    ("secondary_argued", "DROP_MISSING", "Log secondary_argued: nessun paragrafo restituito per l'articolo — bozza (79.19.40.58)"),
    ("secondary_argued", "DROP_TIMEOUT", "Log secondary_argued: chiamata aggiuntiva, tempo scaduto — bozza (79.19.40.58)"),
    ("secondary_argued", "DROP_FAILED", "Log secondary_argued: chiamata aggiuntiva fallita — bozza (79.19.40.58)"),
    ("client_position", "SYSTEM", "Posizione dell'assistito (CLIENT_POSITION): l'istruzione della chiamata sulla posizione dell'assistito — bozza (79.19.40.59, parte 1)"),
    ("client_position", "HUMAN", "Posizione dell'assistito (CLIENT_POSITION): il messaggio della chiamata: assistito e frasi — bozza (79.19.40.59, parte 1)"),
    ("client_position", "NOT_ESTABLISHED", "Posizione dell'assistito (CLIENT_POSITION): la riga nel parere quando la posizione non è accertata — bozza (79.19.40.59, parte 1)"),
    ("client_position", "OPPONENT_STATUS", "Posizione dell'assistito (CLIENT_POSITION): lo stato dato al redattore per l'azione della controparte — bozza (79.19.40.59, parte 1)"),
    ("client_position", "DROP_KIND", "Posizione dell'assistito (CLIENT_POSITION): Log client_position: procedimento scartato, tipo fuori schema — bozza (79.19.40.59, parte 1)"),
    ("client_position", "DROP_STATE", "Posizione dell'assistito (CLIENT_POSITION): Log client_position: procedimento scartato, stato fuori schema — bozza (79.19.40.59, parte 1)"),
    ("client_position", "DROP_SENTENCE", "Posizione dell'assistito (CLIENT_POSITION): Log client_position: risposta scartata, frase inesistente — bozza (79.19.40.59, parte 1)"),
    ("client_position", "DROP_STARTER", "Posizione dell'assistito (CLIENT_POSITION): Log client_position: la frase citata non nomina chi lo ha promosso — bozza (79.19.40.59, parte 1)"),
    ("client_position", "DROP_SAME", "Posizione dell'assistito (CLIENT_POSITION): Log client_position: chi promuove e chi subisce coincidono — bozza (79.19.40.59, parte 1)"),
    ("client_position", "DROP_NO_CLIENT", "Posizione dell'assistito (CLIENT_POSITION): Log client_position: nessun assistito noto — bozza (79.19.40.59, parte 1)"),
    ("client_position", "DROP_CLIENT_STARTER", "Posizione dell'assistito (CLIENT_POSITION): Log client_position: l'assistito non è chi lo ha promosso — bozza (79.19.40.59, parte 1)"),
    ("client_position", "DROP_CLIENT_TARGET", "Posizione dell'assistito (CLIENT_POSITION): Log client_position: l'assistito non è chi lo subisce — bozza (79.19.40.59, parte 1)"),
    ("client_position", "DROP_ROLE", "Posizione dell'assistito (CLIENT_POSITION): Log client_position: posizione fuori schema — bozza (79.19.40.59, parte 1)"),
    ("client_position", "DROP_UNKNOWN", "Posizione dell'assistito (CLIENT_POSITION): Log client_position: procedimento non indicato — bozza (79.19.40.59, parte 1)"),
    ("client_position", "DROP_WANTS", "Posizione dell'assistito (CLIENT_POSITION): Log client_position: richiesta senza frase o fuori schema — bozza (79.19.40.59, parte 1)"),
    ("client_position", "DROP_CALL", "Posizione dell'assistito (CLIENT_POSITION): Log client_position: chiamata fallita — bozza (79.19.40.59, parte 1)"),
    ("client_position", "DROP_JSON", "Posizione dell'assistito (CLIENT_POSITION): Log client_position: risposta non leggibile — bozza (79.19.40.59, parte 1)"),
    ("facts_established", "FACTS_HEAD", "Parere (FACTS_ESTABLISHED): il titolo dei fatti accertati per il redattore — bozza (79.19.40.59, parte 3)"),
    ("facts_established", "COMPUTED_HEAD", "Parere (FACTS_ESTABLISHED): il titolo dei risultati calcolati per il redattore — bozza (79.19.40.59, parte 3)"),
    ("facts_established", "COMPUTED_ITEM", "Parere (FACTS_ESTABLISHED): una riga di risultato con la sua fonte — bozza (79.19.40.59, parte 3)"),
    ("facts_established", "SOURCE_BLOCK", "Parere (FACTS_ESTABLISHED): la fonte quando la riga non nomina articoli — bozza (79.19.40.59, parte 3)"),
    ("facts_established", "RULE", "Parere (FACTS_ESTABLISHED): l'istruzione al redattore su «da verificare» — bozza (79.19.40.59, parte 3)"),
    ("article_groups", "REASON_NOTE", "Parere (ARTICLES_IN_GROUPS): il motivo «nota» di un articolo collegato — bozza (79.19.40.59, parte 4)"),
    ("article_groups", "REASON_CO_CITED", "Parere (ARTICLES_IN_GROUPS): il motivo «citato insieme in N pronunce su M» — bozza (79.19.40.59, parte 4)"),
    ("article_groups", "REASON_REMEDY", "Parere (ARTICLES_IN_GROUPS): il motivo «rimedio» — bozza (79.19.40.59, parte 4)"),
    ("article_groups", "COMPANION_STATUS", "Parere (ARTICLES_IN_GROUPS): lo stato di un articolo collegato per il redattore — bozza (79.19.40.59, parte 4)"),
    ("article_groups", "RULE", "Parere (ARTICLES_IN_GROUPS): l'istruzione al redattore sugli articoli collegati — bozza (79.19.40.59, parte 4)"),
    ("article_groups", "WHY_NO_MAIN", "Parere (ARTICLES_IN_GROUPS): Log articles_in_groups: nessun articolo principale — bozza (79.19.40.59, parte 4)"),
    ("writer_context", "CUT_COMPANION", "Parere (ARTICLES_IN_GROUPS): Log writer_context: articolo collegato ridotto — bozza (79.19.40.59, parte 4)"),
    ("writer_plan", "LINE_LABEL", "Parere (WRITER_PLAN): le etichette degli esiti dalle linee — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "OUTCOME_STATUS", "Parere (WRITER_PLAN): lo stato di un articolo che guida un esito — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "BLOCK_HEAD", "Parere (WRITER_PLAN): il piano per il redattore, intestazione — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "BLOCK_OUTCOME", "Parere (WRITER_PLAN): il piano, la riga di un esito — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "BLOCK_FACTS", "Parere (WRITER_PLAN): il piano, i fatti di un esito — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "BLOCK_FACT_MET", "Parere (WRITER_PLAN): il piano, un fatto accertato — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "BLOCK_FACT_NOT", "Parere (WRITER_PLAN): il piano, un fatto non indicato — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "BLOCK_COMPANIONS", "Parere (WRITER_PLAN): il piano, gli articoli collegati — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "BLOCK_RISK", "Parere (WRITER_PLAN): il piano, il rischio — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "RISK_PENA", "Parere (WRITER_PLAN): il piano, la pena — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "RISK_PROC", "Parere (WRITER_PLAN): il piano, la procedibilità — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "BLOCK_MOVE", "Parere (WRITER_PLAN): il piano, la mossa dalla posizione — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "MOVE_TEXT", "Parere (WRITER_PLAN): il piano, il testo della mossa — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "WANTS_WORDS", "Parere (WRITER_PLAN): il piano, che cosa chiede l'assistito — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "KIND_WORDS", "Parere (WRITER_PLAN): il piano, il tipo di procedimento — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "STATE_WORDS", "Parere (WRITER_PLAN): il piano, lo stato del procedimento — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "RULE", "Parere (WRITER_PLAN): l'istruzione al redattore sul piano — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "REASK", "Parere (WRITER_PLAN): la seconda richiesta quando manca un esito — bozza (79.19.40.59, parte 5)"),
    ("writer_plan", "REASK_ITEM", "Parere (WRITER_PLAN): la seconda richiesta, un esito mancante — bozza (79.19.40.59, parte 5)"),
    ("found_listed", "NORMS_HEAD", "Parere (FOUND_LISTED): il titolo del blocco «Norme esaminate» — bozza (79.19.40.59, parte 6)"),
    ("found_listed", "GROUP_HEAD", "Parere (FOUND_LISTED): il titolo di un gruppo di norme — bozza (79.19.40.59, parte 6)"),
    ("found_listed", "GROUP_OTHER", "Parere (FOUND_LISTED): il gruppo delle altre norme consegnate — bozza (79.19.40.59, parte 6)"),
    ("found_listed", "GROUP_ALL", "Parere (FOUND_LISTED): il gruppo unico delle norme consegnate — bozza (79.19.40.59, parte 6)"),
    ("found_listed", "NORM_ITEM", "Parere (FOUND_LISTED): la riga di una norma esaminata — bozza (79.19.40.59, parte 6)"),
    ("found_listed", "ARGUED", "Parere (FOUND_LISTED): norma argomentata nel parere — bozza (79.19.40.59, parte 6)"),
    ("found_listed", "NOT_ARGUED", "Parere (FOUND_LISTED): norma non argomentata nel parere — bozza (79.19.40.59, parte 6)"),
    ("found_listed", "RULINGS_HEAD", "Parere (FOUND_LISTED): il titolo del blocco delle pronunce del corpus — bozza (79.19.40.59, parte 6)"),
    ("found_listed", "OPENING", "Parere (FOUND_LISTED): la riga fissa in apertura delle pronunce — bozza (79.19.40.59, parte 6)"),
    ("found_listed", "ARTICLE_HEAD", "Parere (FOUND_LISTED): il titolo di un articolo tra le pronunce — bozza (79.19.40.59, parte 6)"),
    ("found_listed", "RULING_ITEM", "Parere (FOUND_LISTED): una pronuncia con il suo passo — bozza (79.19.40.59, parte 6)"),
    ("found_listed", "RULING_ITEM_BARE", "Parere (FOUND_LISTED): una pronuncia senza passo — bozza (79.19.40.59, parte 6)"),
    ("client_position", "CLIENT_PATTERNS", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): le forme della richiesta che dicono chi è l'assistito (pattern) — bozza (79.19.40.60, parte 3)"),
    ("client_position", "NAME_SYSTEM", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): l'istruzione della domanda sul nome dell'assistito — bozza (79.19.40.60, parte 3)"),
    ("client_position", "SYSTEM_A", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): l'istruzione della lettura A (procedimenti, pretese, condotte, interessati; la frase solo come id) — bozza (79.19.40.60, parte 3; 79.19.40.61, parte A)"),
    ("client_position", "SYSTEM_C", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): l'istruzione della lettura C (scelta tra due posizioni) — bozza (79.19.40.60, parte 3)"),
    ("client_position", "HUMAN_A", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): il messaggio delle letture A e B: assistito e frasi — bozza (79.19.40.60, parte 3)"),
    ("client_position", "HUMAN_C", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): il messaggio della lettura C: le due posizioni e le frasi — bozza (79.19.40.60, parte 3)"),
    ("client_position", "SIDE_LINE", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): la riga nel parere con l'assistito e la sua posizione — bozza (79.19.40.60, parte 3)"),
    ("client_position", "SIDE_LINE_UNSURE", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): la riga nel parere quando le letture non concordano — bozza (79.19.40.60, parte 3)"),
    ("client_position", "SIDE_LINE_UNDETERMINED", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): la riga nel parere quando la posizione non è accertata — bozza (79.19.40.60, parte 3)"),
    ("client_position", "SIDE_LINE_NO_CLIENT", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): la riga nel parere quando il caso non indica l'assistito — bozza (79.19.40.60, parte 3)"),
    ("client_position", "NO_CLIENT_RULE", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): la regola al redattore quando il caso non indica l'assistito — bozza (79.19.40.60, parte 3)"),
    ("client_position", "DROP_TARGET", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): Log client_position: procedimento penale scartato, la frase non nomina chi lo subisce — bozza (79.19.40.60, parte 3)"),
    ("client_position", "DROP_AUTHORITY", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): Log client_position: procedura di un'autorità, un fatto e non un procedimento — bozza (79.19.40.60, parte 3)"),
    ("client_position", "DROP_ABOUT", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): Log client_position: pretesa o condotta scartata, la frase non nomina l'assistito — bozza (79.19.40.60, parte 3)"),
    ("client_position", "DROP_POSITION", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): Log client_position: posizione fuori schema o senza frase — bozza (79.19.40.60, parte 3)"),
    ("client_position", "DROP_NOT_CLIENT", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): Log client_position: la frase citata non nomina l'assistito — bozza (79.19.40.60, parte 3)"),
    ("client_position", "CLIENT_PATTERNS_61", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): le forme della richiesta aggiunte: «assisto X», «il mio assistito / cliente X», «la mia assistita / cliente X», «difendo X», «per conto di X» (pattern) — bozza (79.19.40.61, parte A)"),
    ("client_position", "DEFENCE_WORDS", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): le parole della difesa nella richiesta che, nelle condotte reciproche, fanno leggere l'assistito come accusato (pattern) — bozza (79.19.40.61, parte A)"),
    ("client_position", "SYSTEM_B_HEAD", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): l'istruzione della lettura B, inizio (le posizioni offerte seguono l'area del caso) — bozza (79.19.40.61, parte A)"),
    ("client_position", "SYSTEM_B_MID", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): l'istruzione della lettura B, la forma della risposta — bozza (79.19.40.61, parte A)"),
    ("client_position", "SYSTEM_B_TAIL", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): l'istruzione della lettura B: la frase solo come id — bozza (79.19.40.61, parte A)"),
    ("client_position", "POSITION_DEFS", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): la definizione di ciascuna posizione offerta alle letture B e C — bozza (79.19.40.61, parte A)"),
    ("client_position", "POSITION_WORDS_BY_AREA", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): le parole di ciascuna posizione nella riga del parere, per area (penale, civile, mista, sconosciuta) — bozza (79.19.40.61, parte A)"),
    ("client_position", "STANDS_WORDS", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): le parole della riga del parere per il terzo interessato: con chi agisce, con chi resiste, interesse proprio — bozza (79.19.40.61, parte A)"),
    ("client_position", "ROLE_NOUN_SHOWN", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): la riga del parere quando l'assistito è indicato solo con il suo ruolo — bozza (79.19.40.61, parte A)"),
    ("client_position", "DROP_SELF", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): Log client_position: la posizione dell'assistito contraddice il procedimento a cui si riferisce — bozza (79.19.40.61, parte A)"),
    ("client_position", "DROP_OUT_OF_AREA", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): Log client_position: posizione fuori dall'area del caso — bozza (79.19.40.61, parte A)"),
    ("client_position", "DROP_STANDS", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): Log client_position: interessato con «con_chi» fuori schema — bozza (79.19.40.61, parte A)"),
    ("client_position", "DROP_ID", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): Log client_position: id della frase illeggibile — bozza (79.19.40.61, parte A)"),
    ("client_position", "DROP_ABSENT", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): Log client_position: nome dell'assistito assente dal caso e dalla richiesta, scartato — bozza (79.19.40.61, parte A)"),
    ("client_position", "B_EMPTY", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): Log client_position: perché la lettura B non dà una posizione — bozza (79.19.40.61, parte A)"),
    ("client_position", "EVIDENCE_RULES", "Posizione dell'assistito sempre scelta (CLIENT_POSITION_ALWAYS): Log client_position: la regola che ha deciso la lettura A — bozza (79.19.40.61, parte A)"),
    ("../scripts/notes_selftest", "report_md", "notes_selftest.py: il file report.md (titoli e righe, per chi scrive le note) — bozza (79.19.40.61, parte B)"),
    ("writer_plan", "DROP_NO_FACT", "Log writer_plan (OUTCOMES_NEED_FACT): esito tolto, nessun fatto del ramo accertato — bozza (79.19.40.60, parte 5)"),
    ("writer_plan", "DROP_NO_FIT", "Log writer_plan (OUTCOMES_NEED_FACT): esito tolto, linea subordinata senza fit «sì» con frase — bozza (79.19.40.60, parte 5)"),
    ("writer_plan", "DROP_OVER_MAX", "Log writer_plan (OUTCOMES_NEED_FACT): esito tolto, oltre OUTCOMES_MAX — bozza (79.19.40.60, parte 5)"),
    ("writer_plan", "RULE_HEADINGS", "Parere (OUTCOMES_NEED_FACT): la regola al redattore sui titoli «ESITO n» — bozza (79.19.40.60, parte 5)"),
    ("writer_plan", "REASK_LAYOUT", "Parere (OUTCOMES_NEED_FACT): la nuova richiesta quando mancano i titoli «ESITO» — bozza (79.19.40.60, parte 5)"),
    ("writer_plan", "RULE_MIN_WORDS", "Parere (WRITER_LENGTH): la regola al redattore sulle parole minime di ogni esito — bozza (79.19.40.60, parte 7)"),
    ("distinction_notes", "SKIP_CORE_SHAPE", "Log notes_loaded / smoke notes: «core» senza la forma attesa — bozza (79.19.40.62, parte 1)"),
    ("distinction_notes", "SKIP_SOFT_SHAPE", "Log notes_loaded / smoke notes: «soft_not» senza la forma attesa — bozza (79.19.40.62, parte 1)"),
    ("distinction_notes", "SKIP_INDEX_RANGE", "Log notes_loaded / smoke notes: un numero di «core» / «soft_not» fuori dai fatti — bozza (79.19.40.62, parte 1)"),
    ("distinction_notes", "SKIP_INDEX_REPEAT", "Log notes_loaded / smoke notes: un numero di «core» / «soft_not» ripetuto — bozza (79.19.40.62, parte 1)"),
    ("distinction_notes", "SKIP_SOFT_NO_NOT", "Log notes_loaded / smoke notes: «soft_not» in una nota senza «not_facts» — bozza (79.19.40.62, parte 1)"),
    ("distinction_notes", "BRANCH_WHY_CONTRADICTED", "Log note_branches (NOTE_FACT_STATES): ramo con tutti i fatti ma fatti contrari, nessuno scelto — bozza (79.19.40.62, parte 1)"),
    ("distinction_notes", "BOUND_WHY_CONTRADICTED", "Log note_bound (NOTE_FACT_STATES): nota vincolata perché il ramo ha fatti contrari — bozza (79.19.40.62, parte 1)"),
    ("distinction_notes", "AUTH_WHY", "Log distinction_notes, authority (NOTE_AUTHORITY): il perché del livello della nota (79.19.40.63: senza lo stato della nota) — bozza (79.19.40.62, parte 2; 79.19.40.63, parte 2)", r"\s"),
    ("distinction_notes", "RECOMMEND_BRANCH_LINE", "Note di distinzione (NOTE_AUTHORITY): la riga sopra il testo della nota per un ramo raccomandato — bozza (79.19.40.62, parte 2)"),
    ("distinction_notes", "RECOMMEND_LINE", "Note di distinzione (NOTE_AUTHORITY): la riga sopra il testo della nota per una linea raccomandata tra più rami — bozza (79.19.40.62, parte 2)"),
    ("distinction_notes", "GUIDE_LINE", "Note di distinzione (NOTE_FACT_STATES / NOTE_AUTHORITY): la riga sopra il testo di una nota solo orientativa — bozza (79.19.40.62, parte 1-2)"),
    ("distinction_notes", "GUIDE_NO_FACTS", "Note di distinzione: GUIDE_LINE quando non c'è un fatto da elencare — bozza (79.19.40.62, parte 1-2)"),
    ("line_step", "RECOMMENDED_ROAD", "Passo della linea (NOTE_AUTHORITY): strada di un articolo raccomandato da una nota, mai fissato — bozza (79.19.40.62, parte 2)"),
    ("writer_plan", "BLOCK_STANDING_MET", "Piano del parere (NOTE_FACT_STATES + WRITER_PLAN): lo stato di un esito accertato — bozza (79.19.40.62, parte 1)"),
    ("writer_plan", "BLOCK_STANDING_COND", "Piano del parere (NOTE_FACT_STATES + WRITER_PLAN): lo stato di un esito condizionato e i fatti da accertare — bozza (79.19.40.62, parte 1)"),
    ("writer_plan", "BLOCK_STANDING_COND_BARE", "Piano del parere (NOTE_FACT_STATES + WRITER_PLAN): lo stato di un esito condizionato senza fatti da elencare — bozza (79.19.40.62, parte 1)"),
    ("writer_plan", "BLOCK_CONTRARY", "Piano del parere (NOTE_FACT_STATES + WRITER_PLAN): i fatti contrari enunciati di un esito — bozza (79.19.40.62, parte 1)"),
    ("writer_plan", "BLOCK_CONTRARY_ITEM", "Piano del parere (NOTE_FACT_STATES + WRITER_PLAN): un fatto contrario e la sua frase — bozza (79.19.40.62, parte 1)"),
    ("writer_plan", "RULE_CONDITIONAL", "Parere (NOTE_FACT_STATES + WRITER_PLAN): la frase aggiunta alla regola del piano con un esito condizionato — bozza (79.19.40.62, parte 1)"),
    ("writer_plan", "LINE_LABEL_ACCUSED", "Piano del parere (PLAN_ASSESSED): l'etichetta del primo esito per l'assistito imputato senza linea difensiva — bozza (79.19.40.63, parte 1a)"),
    ("writer_plan", "BLOCK_BASIS", "Piano del parere (PLAN_ASSESSED): la base di fatto di un esito — bozza (79.19.40.63, parte 1b)"),
    ("writer_plan", "BLOCK_BASIS_ITEM", "Piano del parere (PLAN_ASSESSED): un fatto della base e la sua frase — bozza (79.19.40.63, parte 1b)"),
    ("writer_plan", "BLOCK_BASIS_NONE", "Piano del parere (PLAN_ASSESSED): il primo esito senza base di fatto — bozza (79.19.40.63, parte 1b)"),
    ("writer_plan", "BLOCK_UNSUPPORTED", "Piano del parere (PLAN_ASSESSED): la riga di chiusura con gli esiti non sostenuti — bozza (79.19.40.63, parte 1b)"),
    ("writer_plan", "BLOCK_UNSUPPORTED_ITEM", "Piano del parere (PLAN_ASSESSED): un esito non sostenuto e ciò che gli manca — bozza (79.19.40.63, parte 1b)"),
    ("writer_plan", "NEED_ANY_FACT", "Piano del parere (PLAN_ASSESSED): ciò che manca a un esito senza alcun fatto indicato — bozza (79.19.40.63, parte 1b)"),
    ("writer_plan", "RULE_ASSESSMENT", "Parere (PLAN_ASSESSED): il paragrafo aggiunto alla regola del piano sulla sezione VALUTAZIONE — bozza (79.19.40.63, parte 1c)"),
    ("writer_plan", "REASK_ASSESSMENT", "Parere (PLAN_ASSESSED): la nuova richiesta quando manca la sezione VALUTAZIONE — bozza (79.19.40.63, parte 1c)"),
    ("writer_plan", "REASK_ASSESSMENT_ALSO", "Parere (PLAN_ASSESSED): la frase aggiunta alla nuova richiesta quando manca anche la VALUTAZIONE — bozza (79.19.40.63, parte 1c)"),
    ("writer_plan", "LINE_LABEL_DEFENCE", "Piano del parere (PLAN_ASSESSED, NOTE_DEFENCE_GENERAL): l'etichetta del primo esito, la linea difensiva dell'assistito imputato — bozza (79.19.40.64, parte 2)"),
    ("line_step", "NOTE_DEFENCE_ROAD", "Log line_step (NOTE_DEFENCE_GENERAL): la strada della linea difensiva presa dalla nota — bozza (79.19.40.64, parte 2)"),
    ("distinction_notes", "CONFIRM_SYSTEM", "Note di distinzione (NOTE_FACTS_CONFIRM): il messaggio di sistema della chiamata che conferma un fatto — bozza (79.19.40.65)"),
    ("distinction_notes", "CONFIRM_HEAD", "Note di distinzione (NOTE_FACTS_CONFIRM): le intestazioni del messaggio della chiamata che conferma un fatto (frasi, fatto, frase indicata) — bozza (79.19.40.65)"),
    ("distinction_notes", "CONFIRM_WHY", "Log distinction_notes (NOTE_FACTS_CONFIRM): perché una nota non si applica dopo la conferma dei fatti — bozza (79.19.40.65)"),
    ("distinction_notes", "CONFIRM_LATE", "Record e log (NOTE_FACTS_CONFIRM): una chiamata di conferma oltre il tempo — bozza (79.19.40.65)"),
    ("distinction_notes", "CONFIRM_UNREAD", "Record e log (NOTE_FACTS_CONFIRM): una risposta di conferma senza un oggetto JSON — bozza (79.19.40.65)"),
    ("fit_passage", "BLOCK_LEAD", "Parere (WRITER_FIT_PASSAGE): la riga sotto lo stato di un articolo che introduce il passaggio indicato dal controllo di applicabilità — bozza (79.19.40.66, A)"),
    ("fit_passage", "BLOCK_SENTENCES", "Parere (WRITER_FIT_PASSAGE): le frasi del caso dopo l'articolo, nella riga del passaggio — bozza (79.19.40.66, A)"),
    ("fit_passage", "BLOCK_SENTENCE", "Parere (WRITER_FIT_PASSAGE): una frase del caso con il suo identificativo — bozza (79.19.40.66, A)"),
    ("fit_passage", "BLOCK_PASSAGE", "Parere (WRITER_FIT_PASSAGE): il passaggio tra virgolette, sotto la riga che lo introduce — bozza (79.19.40.66, A)"),
    ("fit_passage", "PLAN_LINE", "Piano del parere (WRITER_FIT_PASSAGE, PLAN_ASSESSED): la riga del passaggio dopo la base di fatto — bozza (79.19.40.66, B)"),
    ("fit_passage", "RULE", "Parere (WRITER_FIT_PASSAGE): l'istruzione al redattore quando il messaggio contiene almeno un passaggio — bozza (79.19.40.66, C)"),
    ("fit_passage", "PLAN_LINE_SIDS", "Piano del parere (WRITER_FIT_PASSAGE_SCOPE plan): la riga del passaggio dopo la base di fatto, con gli identificativi delle frasi del caso — bozza (79.19.40.67)"),
    ("fit_passage", "RULE_PLAN", "Parere (WRITER_FIT_PASSAGE_SCOPE plan): l'istruzione al redattore quando il piano contiene almeno un passaggio — bozza (79.19.40.67)"),
    ("fit_not_veto", "ROAD", "Passo della linea (FIT_NOT_VETO): la via di un candidato ammesso nonostante il giudizio di applicabilità — bozza (79.19.40.68, A)"),
    ("fit_not_veto", "BEYOND_WHY", "Traccia degli articoli (FIT_NOT_VETO): un ammesso rimasto fuori dai posti dei candidati — bozza (79.19.40.68, A)"),
    ("fit_not_veto", "WHY_GRADE3", "Traccia degli articoli (FIT_NOT_VETO): il perché dell'ammissione, grado 3 — bozza (79.19.40.68, A)"),
    ("fit_not_veto", "WHY_GRADE2", "Traccia degli articoli (FIT_NOT_VETO): il perché dell'ammissione, grado 2 entro il rango — bozza (79.19.40.68, A)"),
    ("fit_not_veto", "FIT_LINE", "Parere (FIT_NOT_VETO, WRITER_SHELVES): nella riga di stato di un articolo, il giudizio di applicabilità — bozza (79.19.40.68, A/E)"),
    ("fit_not_veto", "FIT_SI", "Parere: la parola del giudizio nella riga di stato — bozza (79.19.40.68, A/E)"),
    ("fit_not_veto", "FIT_NO", "Parere: la parola del giudizio nella riga di stato — bozza (79.19.40.68, A/E)"),
    ("fit_not_veto", "FIT_DIPENDE", "Parere: la parola del giudizio nella riga di stato — bozza (79.19.40.68, A/E)"),
    ("fit_not_veto", "FIT_NONE", "Parere: la riga di stato di un articolo che il controllo non ha giudicato — bozza (79.19.40.68, A/E)"),
    ("fit_not_veto", "FIT_UNVERIFIED", "Parere: dopo un giudizio non verificato, nella riga di stato — bozza (79.19.40.68, A/E)"),
    ("writer_shelves", "HEADINGS", "Parere (WRITER_SHELVES): i titoli dei due gruppi di articoli nel messaggio al redattore — bozza (79.19.40.68, E)"),
    ("writer_shelves", "REDUCED", "Parere (WRITER_SHELVES, WRITER_REFERENCE_CHARS): in fondo a un testo di consultazione ridotto — bozza (79.19.40.68, E)"),
    ("writer_shelves", "REF_PASSAGE", "Parere (WRITER_SHELVES): il passaggio indicato, prima del testo ridotto di un articolo di consultazione — bozza (79.19.40.68, E)"),
    ("writer_shelves", "APPLY_RULE", "Parere (WRITER_SHELVES): l'istruzione al redattore sugli articoli da applicare (testo del brief) — bozza (79.19.40.68, E)"),
    ("writer_shelves", "REFERENCE_RULE", "Parere (WRITER_SHELVES): l'istruzione al redattore sugli articoli di consultazione (testo del brief) — bozza (79.19.40.68, E)"),
    ("writer_shelves", "WHY_NO_PLAN", "Log writer_shelves: perché i gruppi restano tre — bozza (79.19.40.68, E)"),
    ("writer_shelves", "WHY_NO_LEAD", "Log writer_shelves: perché i gruppi restano tre — bozza (79.19.40.68, E)"),
    ("legal_check", "SYSTEM", "Controllo giuridico (LEGAL_CHECK, solo registro): il messaggio di sistema (testo del brief) — bozza (79.19.40.68, F)"),
    ("legal_check", "OPINION_LEAD", "Controllo giuridico (LEGAL_CHECK): la riga che introduce il testo del parere — bozza (79.19.40.68, F)"),
    ("legal_check", "ARTICLES_LEAD", "Controllo giuridico (LEGAL_CHECK): la riga che introduce gli articoli — bozza (79.19.40.68, F)"),
    ("line_choice", "ROAD", "Passo della linea (LINE_CHOICE): la via del candidato scelto dall'avvocato — bozza (79.19.40.69, 1)"),
    ("line_choice", "OFFER_HEAD", "Proposta delle linee (LINE_CHOICE): la prima frase, con il numero delle linee — bozza (79.19.40.69, 1)"),
    ("line_choice", "OFFER_ONLY", "Proposta delle linee (LINE_CHOICE): una sola linea — bozza (79.19.40.69, 1)"),
    ("line_choice", "OFFER_FIRST", "Proposta delle linee (LINE_CHOICE): la prima linea — bozza (79.19.40.69, 1)"),
    ("line_choice", "OFFER_SECOND", "Proposta delle linee (LINE_CHOICE): la seconda linea — bozza (79.19.40.69, 1)"),
    ("line_choice", "OFFER_NEXT", "Proposta delle linee (LINE_CHOICE): la terza linea — bozza (79.19.40.69, 1)"),
    ("line_choice", "OFFER_WHY", "Proposta delle linee (LINE_CHOICE): la frase del caso citata alla lettera dopo una linea — bozza (79.19.40.69, 1)"),
    ("line_choice", "OFFER_ASK", "Proposta delle linee (LINE_CHOICE): la domanda all'avvocato in chiusura — bozza (79.19.40.69, 1)"),
    ("line_choice", "REASK", "Proposta delle linee (LINE_CHOICE): la risposta non letta, domanda ripetuta una volta — bozza (79.19.40.69, 1)"),
    ("line_choice", "UNKNOWN_ARTICLE", "Proposta delle linee (LINE_CHOICE): un articolo scritto dall'avvocato che non si trova — bozza (79.19.40.69, 1)"),
    ("line_choice", "UNKNOWN_WHY_CORPUS", "Proposta delle linee (LINE_CHOICE): perché l'articolo non si trova, fuori dal corpus — bozza (79.19.40.69, 1)"),
    ("line_choice", "UNKNOWN_WHY_READ", "Proposta delle linee (LINE_CHOICE): perché l'articolo non si trova, riferimento non letto — bozza (79.19.40.69, 1)"),
    ("line_choice", "DEFAULT_SAID", "Parere (LINE_CHOICE): in apertura, quando la linea è la prima per mancanza di indicazione — bozza (79.19.40.69, 1)"),
    ("line_choice", "CHOICE_LABEL", "Proposta delle linee (LINE_CHOICE): l'etichetta di una scelta in interaction.questions — bozza (79.19.40.69, 1)"),
    ("line_choice", "WRITER_HEAD", "Parere (LINE_CHOICE): il titolo del blocco della linea scelta nel messaggio al redattore (testo del brief) — bozza (79.19.40.69, 1)"),
    ("line_choice", "WRITER_CONCLUSION", "Parere (LINE_CHOICE): la conclusione indicata dall'avvocato nel messaggio al redattore (testo del brief) — bozza (79.19.40.69, 1)"),
    ("line_choice", "WRITER_RULE", "Parere (LINE_CHOICE): l'istruzione al redattore sulla linea scelta — bozza (79.19.40.69, 1)"),
    ("client_line", "HEAD", "Parere (CLIENT_LINE): l'etichetta della riga dell'assistito dopo CASO — bozza (79.19.40.69, 3)"),
    ("client_line", "SHOWN", "Parere (CLIENT_LINE): la riga dell'assistito con la frase del caso citata alla lettera — bozza (79.19.40.69, 3)"),
    ("client_line", "BY_LAWYER", "Parere (CLIENT_LINE): la riga dell'assistito indicato dall'avvocato in risposta — bozza (79.19.40.69, 3)"),
    ("client_line", "UNKNOWN", "Parere (CLIENT_LINE): la riga dell'assistito quando il controllo non passa — bozza (79.19.40.69, 3)"),
    ("client_line", "REASK", "Domanda sull'assistito (CLIENT_LINE): la risposta non letta, prima della domanda ripetuta — bozza (79.19.40.69, 3)"),
    ("client_line", "WHY_NO_FRAME", "Log client_line: perché il controllo non passa — bozza (79.19.40.69, 3)"),
    ("client_line", "WHY_NO_CLIENT", "Log client_line: perché il controllo non passa — bozza (79.19.40.69, 3)"),
    ("client_line", "WHY_NO_QUOTE", "Log client_line: perché il controllo non passa — bozza (79.19.40.69, 3)"),
    ("client_line", "WHY_NOT_VERBATIM", "Log client_line: perché il controllo non passa — bozza (79.19.40.69, 3)"),
    ("client_line", "WHY_NAME_OUTSIDE", "Log client_line: perché il controllo non passa — bozza (79.19.40.69, 3)"),
    ("line_wide", "COMMON", "Chiamata della linea (LINE_WIDE): il messaggio di sistema, parte comune (da SYS_P di g_build.py) — bozza (79.19.40.69, 2)"),
    ("line_wide", "SYSTEM", "Chiamata della linea (LINE_WIDE): il messaggio di sistema, piano e campo «frase» — bozza (79.19.40.69, 2)"),
    ("line_wide", "RETRY_NOTE", "Chiamata della linea (LINE_WIDE): la nota del secondo tentativo dopo una risposta non utilizzabile — bozza (79.19.40.69, 2)"),
    ("line_wide", "ARTICLES_HEAD", "Chiamata della linea (LINE_WIDE): il titolo degli articoli nel messaggio — bozza (79.19.40.69, 2)"),
    ("line_wide", "NOT_JUDGED", "Chiamata della linea (LINE_WIDE): il giudizio di un articolo non giudicato — bozza (79.19.40.69, 2)"),
    ("line_wide", "parse", "Chiamata della linea (LINE_WIDE): perché la risposta non è utilizzabile, nella nota del secondo tentativo — bozza (79.19.40.69, 2)"),
    ("intervals", "HEAD", "Parere (INTERVALS_COMPUTED): il titolo del blocco degli intervalli nel messaggio al redattore — bozza (79.19.40.69, 5)"),
    ("intervals", "LINE", "Parere (INTERVALS_COMPUTED): un intervallo tra due date del caso — bozza (79.19.40.69, 5)"),
    ("intervals", "LINE_REF", "Parere (INTERVALS_COMPUTED): un intervallo tra una data del caso e la data di riferimento — bozza (79.19.40.69, 5)"),
    ("intervals", "SPAN", "Parere (INTERVALS_COMPUTED): la durata in anni, mesi e giorni, i giorni tra parentesi, e il confronto — bozza (79.19.40.69, 5; 79.19.40.71, 3)"),
    ("intervals", "SPAN_RANGE", "Parere (INTERVALS_COMPUTED): la durata quando una data è nota solo al mese o all'anno, i due estremi — bozza (79.19.40.69, 5; 79.19.40.71, 3)"),
    ("opinion_writer", "PROCEDURAL_NOTE_TEXT", "Parere (PROCEDURAL_NOTE): la frase in testa alla sezione procedurale — bozza (79.19.40.69, 6)"),
    ("client_line", "WHY_NOT_SHOWN", "Log client_line: perché il controllo non passa (nessuna frase mostra il cliente) — bozza (79.19.40.70, 1)"),
    ("client_line", "RULE_NAME", "Log client_line: la regola con cui il controllo è passato — bozza (79.19.40.70, 1)"),
    ("client_line", "RULE_SIGNAL", "Log client_line: la regola con cui il controllo è passato — bozza (79.19.40.70, 1)"),
    ("client_line", "NOT_SET_SAID", "Parere (CLIENT_LINE): in apertura, quando l'avvocato non ha indicato l'assistito dopo due domande — bozza (79.19.40.70, 1)"),
    ("client_line", "HOW_ASKED_UNSET", "Stato e log client_line: l'assistito non accertato dopo la domanda — bozza (79.19.40.70, 1)"),
    ("client_line", "writer_line", "Log client_line: la riga dell'assistito lasciata fuori (cliente del quadro, domanda non posta) — bozza (79.19.40.70, 1)"),
    ("line_choice", "OFFER_WHY_FACT", "Proposta delle linee (LINE_CHOICE, LINE_WIDE): il fatto del piano, senza virgolette, quando la linea non ha una frase propria — bozza (79.19.40.70, 2)"),
    ("line_choice", "typed_fit", "Log line_choice: perché l'articolo scritto dall'avvocato non riceve il giudizio di applicabilità — bozza (79.19.40.70, 3)"),
    ("line_wide", "NO_TEXT", "Chiamata della linea (LINE_WIDE): un articolo senza testo nel messaggio — bozza (79.19.40.70, 2)"),
    ("line_wide", "NOT_LINE_PROCEDURAL", "Log line_wide: perché una voce del piano non è proposta come linea — bozza (79.19.40.70, 2)"),
    ("line_wide", "NOT_LINE_RITO", "Log line_wide: perché una voce del piano non è proposta come linea — bozza (79.19.40.70, 2)"),
    ("line_wide", "NOT_LINE_REMEDY", "Log line_wide: perché una voce del piano non è proposta come linea — bozza (79.19.40.70, 2)"),
    ("line_wide", "NOT_LINE_NON_OFFENCE", "Log line_wide: perché una voce del piano non è proposta come linea — bozza (79.19.40.70, 2)"),
    ("opinion_writer", "PROCEDURAL_RULE", "Parere (PROCEDURAL_NOTE): l'istruzione al redattore sulle voci calcolate dei profili processuali — bozza (79.19.40.70, 4)"),
    ("opinion_writer", "TERM_UNVERIFIED", "Parere (PROCEDURAL_NOTE): dopo DECORSO / NON DECORSO nella copia del blocco data al redattore — bozza (79.19.40.70, 4)"),
    ("line_choice", "COUNT_WORDS", "Proposta delle linee (LINE_CHOICE): il numero delle linee in parole, fino a quattro con LINE_RANKED — bozza (79.19.40.69, 1; 79.19.40.71, 1)"),
    ("line_choice", "NOT_OFFERED_NON_OFFENCE", "Log line_choice (LINE_RANKED): perché un articolo non è proposto come linea in un quadro penale — bozza (79.19.40.71, 1)"),
    ("intervals", "SPAN_RANGE_CMP", "Parere (INTERVALS_COMPUTED): il confronto dopo una durata con data nota solo al mese o all'anno — bozza (79.19.40.71, 3)"),
    ("intervals", "UNIT_WORDS", "Parere (INTERVALS_COMPUTED): anni, mesi e giorni di una durata — bozza (79.19.40.71, 3)"),
    ("intervals", "ONE_WORDS", "Parere (INTERVALS_COMPUTED): «un anno», «un mese», «un giorno» nel confronto — bozza (79.19.40.71, 3)"),
    ("intervals", "CMP_MORE", "Parere (INTERVALS_COMPUTED): il confronto «più di …» dopo la durata — bozza (79.19.40.71, 3)"),
    ("intervals", "CMP_EXACT", "Parere (INTERVALS_COMPUTED): il confronto «esattamente …» dopo la durata — bozza (79.19.40.71, 3)"),
    ("intervals", "CMP_UNDER_MONTH", "Parere (INTERVALS_COMPUTED): il confronto per meno di un mese — bozza (79.19.40.71, 3)"),
    ("intervals", "TERM_NOTE", "Parere (INTERVALS_COMPUTED): la nota visibile in fondo al paragrafo che dà un termine contrario all'intervallo calcolato — bozza (79.19.40.71, 3)"),
    ("intervals", "TERM_NOTE_DAYS", "Parere (INTERVALS_COMPUTED): i giorni nella nota di verifica — bozza (79.19.40.71, 3)"),
    ("intervals", "TERM_NOTE_RANGE_DAYS", "Parere (INTERVALS_COMPUTED): i giorni nella nota di verifica, data nota solo al mese o all'anno — bozza (79.19.40.71, 3)"),
    ("intervals", "TERM_MORE", "Parere (INTERVALS_COMPUTED): nella nota di verifica, l'intervallo supera il termine — bozza (79.19.40.71, 3)"),
    ("intervals", "TERM_NOT_MORE", "Parere (INTERVALS_COMPUTED): nella nota di verifica, l'intervallo non supera il termine — bozza (79.19.40.71, 3)"),
    ("writer_plan", "RULE_LAYOUT_CHOSEN", "Parere (LINE_CHOICE): la regola al redattore sulla forma degli esiti della linea scelta — bozza (79.19.40.72, 6)"),
    ("writer_plan", "REASK_LAYOUT_CHOSEN", "Parere (LINE_CHOICE): la nuova richiesta quando la forma degli esiti non regge — bozza (79.19.40.72, 6)"),
    ("writer_plan", "REASK_LAYOUT_CHOSEN_ALSO", "Parere (LINE_CHOICE): la stessa, aggiunta a un'altra nuova richiesta — bozza (79.19.40.72, 6)"),
    ("writer_plan", "RULE_ASSESSMENT_CHOSEN", "Parere (LINE_CHOICE + PLAN_ASSESSED): la regola sulla VALUTAZIONE con la linea scelta prima — bozza (79.19.40.72, 6)"),
    ("writer_plan", "REASK_ASSESSMENT_FIRST", "Parere (LINE_CHOICE + PLAN_ASSESSED): la nuova richiesta quando la VALUTAZIONE non mette prima la linea scelta — bozza (79.19.40.72, 6)"),
    ("writer_plan", "REASK_ASSESSMENT_FIRST_ALSO", "Parere (LINE_CHOICE + PLAN_ASSESSED): la stessa, aggiunta a un'altra nuova richiesta — bozza (79.19.40.72, 6)"),
    ("writer_plan", "SHELVED_STATUS", "Parere (LINE_CHOICE): lo stato di un articolo non scelto dall'avvocato, nel materiale di consultazione — bozza (79.19.40.72, 1)"),
    ("plan_questions", "BLOCK_HEAD", "Parere (PLAN_QUESTIONS): il titolo delle domande nel piano — bozza (79.19.40.72, 2)"),
    ("plan_questions", "BLOCK_ITEM", "Parere (PLAN_QUESTIONS): una domanda nel piano — bozza (79.19.40.72, 2)"),
    ("plan_questions", "BLOCK_ARTICLES", "Parere (PLAN_QUESTIONS): gli articoli di una domanda nel piano — bozza (79.19.40.72, 2)"),
    ("plan_questions", "BLOCK_ARTICLE_ISSUE", "Parere (PLAN_QUESTIONS): un articolo con la sua questione — bozza (79.19.40.72, 2)"),
    ("plan_questions", "BLOCK_ARTICLE", "Parere (PLAN_QUESTIONS): un articolo senza questione — bozza (79.19.40.72, 2)"),
    ("plan_questions", "BLOCK_SHELF", "Parere (PLAN_QUESTIONS): una domanda senza articoli collegati — bozza (79.19.40.72, 2)"),
    ("plan_questions", "RULE", "Parere (PLAN_QUESTIONS): la regola al redattore sulle sezioni DOMANDA — bozza (79.19.40.72, 2)"),
    ("plan_questions", "REASK", "Parere (PLAN_QUESTIONS): la nuova richiesta quando una domanda resta senza risposta — bozza (79.19.40.72, 2)"),
    ("plan_questions", "REASK_ALSO", "Parere (PLAN_QUESTIONS): la stessa, aggiunta a un'altra nuova richiesta — bozza (79.19.40.72, 2)"),
    ("plan_questions", "REASK_ITEM", "Parere (PLAN_QUESTIONS): una domanda nella nuova richiesta — bozza (79.19.40.72, 2)"),
    ("plan_questions", "QUESTION_STATUS", "Parere (PLAN_QUESTIONS): lo stato di un articolo collegato a una domanda — bozza (79.19.40.72, 2)"),
    ("plan_questions", "ANSWERED_OUTCOMES", "Log (PLAN_QUESTIONS): una domanda a cui rispondono gli esiti — bozza (79.19.40.72, 2)"),
    ("plan_questions", "ANSWERED_TIED", "Log (PLAN_QUESTIONS): una domanda collegata all'articolo di un esito — bozza (79.19.40.72, 2)"),
    ("plan_questions", "HOW_ISSUE", "Log (PLAN_QUESTIONS): il collegamento per la questione del grado — bozza (79.19.40.72, 2)"),
    ("plan_questions", "HOW_FIT", "Log (PLAN_QUESTIONS): il collegamento per la frase citata dal giudizio — bozza (79.19.40.72, 2)"),
    ("chosen_support", "RULE", "Parere (CHOSEN_SUPPORT): la regola al redattore sui requisiti della linea scelta — bozza (79.19.40.72, 3)"),
    ("chosen_support", "DEPENDS_STATUS", "Parere (CHOSEN_SUPPORT): lo stato di una disposizione citata con la linea scelta — bozza (79.19.40.72, 3)"),
    ("chosen_support", "DEPENDS_STATUS_BARE", "Parere (CHOSEN_SUPPORT): lo stesso, senza il numero di sentenze — bozza (79.19.40.72, 3)"),
    ("chosen_support", "TOPIC", "Log (CHOSEN_SUPPORT): il tema della chiamata di collegamento — bozza (79.19.40.72, 3)"),
    ("chosen_support", "KEPT", "Log (CHOSEN_SUPPORT): la nota sul fascicolo ricostruito — bozza (79.19.40.72, 3)"),
    ("procedure_out", "RULE", "Parere (PROCEDURAL_NOTE): la regola al redattore sulle voci processuali tratte dal testo — bozza (79.19.40.72, 4)"),
    ("procedure_out", "WHAT_MEDIATION", "Log (PROCEDURAL_NOTE): una frase marcata per la mediazione — bozza (79.19.40.72, 4)"),
    ("procedure_out", "WHAT_COURT", "Log (PROCEDURAL_NOTE): una frase marcata per il giudice — bozza (79.19.40.72, 4)"),
    ("procedure_out", "WHAT_RITE", "Log (PROCEDURAL_NOTE): una frase marcata per il rito — bozza (79.19.40.72, 4)"),
    ("procedure_out", "WHAT_CIVIL", "Log (PROCEDURAL_NOTE): una frase marcata per l'azione civile nel processo penale — bozza (79.19.40.72, 4)"),
    ("procedural_print", "INTERVALS_TITLE", "Parere (PROCEDURAL_TEXT_ONLY): il titolo degli intervalli calcolati nella sezione processuale stampata — bozza (79.19.40.73, A)"),
    ("line_step", "GUARD_HINT", "Passo della linea (CHARGE_GUARD): l'addebito del caso dato come indicazione, non fissato come «linea» — bozza (79.19.40.74, 4)"),
    ("line_choice", "NAMED_FACT", "Scelta della linea (LINE_CHOICE): la riga della linea con gli articoli indicati nella richiesta — bozza (79.19.40.74, 6)"),
    ("interactive_flow", "SESSION_GONE_TEXT", "Risposta (SESSION_RESUME): una conversazione che il server non ha più — bozza (79.19.40.74, 6)"),
    ("interactive_flow", "SESSION_EXPIRED_TEXT", "Risposta (SESSION_RESUME): una conversazione scaduta — bozza (79.19.40.74, 6)"),
    ("client_stance", "PROMPT_NUMBERS", "Prompt del quadro (CLIENT_STANCE, per numeri): la chiave «posizione_cliente» — bozza (79.19.40.74, 5)"),
    ("client_stance", "PROMPT_QUOTE", "Prompt del quadro (CLIENT_STANCE, per citazione): la chiave «posizione_cliente» — bozza (79.19.40.74, 5)"),
    ("client_stance", "ADVANCES_LINE", "Piano del parere (CLIENT_STANCE): la riga di un esito quando l'assistito invoca la norma — bozza (79.19.40.74, 5)"),
    ("client_stance", "RESISTS_LINE", "Piano del parere (CLIENT_STANCE): la riga di un esito quando la norma è invocata contro l'assistito — bozza (79.19.40.74, 5)"),
    ("client_stance", "COUNTERPARTY_DEFAULT", "Piano del parere (CLIENT_STANCE): la controparte quando il quadro non la nomina — bozza (79.19.40.74, 5)"),
    ("client_stance", "PLAN_PREFIX", "Piano del parere (CLIENT_STANCE): l'etichetta della riga sotto l'esito — bozza (79.19.40.74, 5)"),
    ("client_stance", "HEADER_ADVANCES", "Parere (CLIENT_STANCE): la nota in apertura, l'assistito che fa valere la pretesa — bozza (79.19.40.74, 5)"),
    ("client_stance", "HEADER_RESISTS", "Parere (CLIENT_STANCE): la nota in apertura, l'assistito che resiste — bozza (79.19.40.74, 5)"),
    ("client_stance", "HEADER_NONE", "Parere (CLIENT_STANCE): la nota in apertura senza posizione verificata — bozza (79.19.40.74, 5)"),
    ("client_stance", "HEADER_ADVANCES_PLURAL", "Parere (HEADER_CLEAN): la nota in apertura, assistiti al plurale che fanno valere la pretesa — bozza (79.19.40.82, voce 3)"),
    ("client_stance", "HEADER_RESISTS_PLURAL", "Parere (HEADER_CLEAN): la nota in apertura, assistiti al plurale che resistono — bozza (79.19.40.82, voce 3)"),
    ("client_stance", "RULE", "Parere (CLIENT_STANCE con CHOSEN_SUPPORT): la regola al redattore sui requisiti, con la posizione — bozza (79.19.40.74, 5)"),
    ("client_stance", "RULE_NO_STANCE", "Parere (CLIENT_STANCE con CHOSEN_SUPPORT): la stessa regola senza posizione verificata — bozza (79.19.40.74, 5)"),
    ("fit_not_veto", "WHY_SI", "Traccia (FIT_SI_ADMITS): perché un articolo di grado 2 è ammesso — bozza (79.19.40.74, 2)"),
    ("client_stance", "RULE_NOTE", "Parere (CLIENT_STANCE con PLAN_NOTES_HIDDEN): la regola sui requisiti che rinvia alla nota — bozza (79.19.40.75, 3)"),
    ("client_line", "ASK_FOR_RE", "Cliente (CLIENT_LINE): le parole della richiesta che chiedono la difesa di una parte — bozza (79.19.40.75, 2)"),
    ("client_line", "COURT_RE", "Cliente (CLIENT_LINE): le parti mai proposte come assistito (giudici, uffici) — bozza (79.19.40.75, 2)"),
    ("client_line", "RULE_REQUEST", "Log client_line: il cliente mostrato dalla richiesta — bozza (79.19.40.75, 2)"),
    ("client_line", "WHY_LEFT_OUT", "Log client_line: nessuna riga ASSISTITO senza la domanda — bozza (79.19.40.75, 2)"),
    ("plan_notes", "STANCE_NOTE", "Piano del parere (PLAN_NOTES_HIDDEN): chi invoca la norma, come nota al redattore — bozza (79.19.40.75, 3)"),
    ("plan_notes", "FACTS_NOTE", "Piano del parere (PLAN_NOTES_HIDDEN): i requisiti e i fatti, come nota al redattore — bozza (79.19.40.75, 3)"),
    ("plan_notes", "FACT_MET", "Piano del parere (PLAN_NOTES_HIDDEN): un requisito accertato nella nota — bozza (79.19.40.75, 3)"),
    ("plan_notes", "FACT_NOT", "Piano del parere (PLAN_NOTES_HIDDEN): un requisito non indicato nella nota — bozza (79.19.40.75, 3)"),
    ("plan_notes", "RULE", "Parere (PLAN_NOTES_HIDDEN): le note del piano sono istruzioni, non testo — bozza (79.19.40.75, 3)"),
    ("plan_questions", "PROCEDURAL_RE", "Piano del parere (PLAN_QUESTIONS): le parole che fanno di una domanda una domanda processuale — bozza (79.19.40.75, 4)"),
    ("plan_questions", "TYPED_TITLE", "Parere (PLAN_QUESTIONS con LINE_CHOICE): la sezione degli articoli processuali indicati dall'avvocato — bozza (79.19.40.75, 4)"),
    ("plan_questions", "TYPED_STATUS", "Materiale del redattore (PLAN_QUESTIONS): lo stato di un articolo processuale indicato dall'avvocato — bozza (79.19.40.75, 4)"),
    ("plan_questions", "BLOCK_PROCEDURAL", "Piano del parere (PLAN_QUESTIONS): la domanda processuale con i suoi articoli — bozza (79.19.40.75, 4)"),
    ("plan_questions", "BLOCK_PROCEDURAL_NONE", "Piano del parere (PLAN_QUESTIONS): la domanda processuale senza articoli collegati — bozza (79.19.40.75, 4)"),
    ("plan_questions", "RULE_PROCEDURAL", "Parere (PLAN_QUESTIONS): la regola per la domanda processuale — bozza (79.19.40.75, 4)"),
    ("plan_questions", "RULE_TYPED", "Parere (PLAN_QUESTIONS con LINE_CHOICE): gli articoli processuali indicati dall'avvocato non sono esiti — bozza (79.19.40.75, 4)"),
    ("plan_questions", "HOW_PROC_GRADE3", "Log plan_questions: perché un articolo processuale è collegato — bozza (79.19.40.75, 4)"),
    ("plan_questions", "HOW_PROC_SI", "Log plan_questions: perché un articolo processuale è collegato — bozza (79.19.40.75, 4)"),
    ("writer_plan", "RULE_TOGETHER", "Parere (LINE_CHOICE): più articoli scelti, gli altri subordinati alla linea — bozza (79.19.40.75, 5)"),
    ("writer_plan", "TYPED_ALL_WHY", "Log writer_plan_chosen: ogni articolo scelto è processuale — bozza (79.19.40.75, 4)"),
    ("line_options", "OTHER_LABEL", "Scheda delle opzioni (LINE_OPTIONS): il campo libero di ogni gruppo — bozza (79.19.40.76, B)"),
    ("line_options", "LINE_GROUP", "Scheda delle opzioni (LINE_OPTIONS): il titolo del gruppo delle linee — bozza (79.19.40.76, B)"),
    ("line_options", "PROC_GROUP", "Scheda delle opzioni (LINE_OPTIONS): il titolo del gruppo dei profili processuali — bozza (79.19.40.76, B)"),
    ("line_options", "STANCE_ASK", "Scheda delle opzioni (LINE_OPTIONS): la domanda sulla posizione dell'assistito, quando contrasta con il suo ruolo — bozza (79.19.40.76, B)"),
    ("line_options", "STANCE_ADVANCES", "Scheda delle opzioni (LINE_OPTIONS): l'opzione «fa valere la pretesa» — bozza (79.19.40.76, B)"),
    ("line_options", "STANCE_RESISTS", "Scheda delle opzioni (LINE_OPTIONS): l'opzione «resiste alla pretesa» — bozza (79.19.40.76, B)"),
    ("line_options", "COLLEAGUE_ASK", "Scheda delle opzioni (LINE_OPTIONS): la domanda sull'assistito scritta dal codice, come la farebbe un collega — bozza (79.19.40.76, B)"),
    ("line_options", "COLLEAGUE_OR", "Scheda delle opzioni (LINE_OPTIONS): il legame tra le parti nella domanda sull'assistito — bozza (79.19.40.76, B)"),
    ("line_options", "PARTY_ROLE", "Scheda delle opzioni (LINE_OPTIONS): una parte con il suo ruolo — bozza (79.19.40.76, B)"),
    ("line_options", "TOPIC_LABEL", "Scheda delle opzioni (LINE_OPTIONS): un profilo processuale con i suoi articoli — bozza (79.19.40.76, B)"),
    ("line_options", "TOPICS", "Scheda delle opzioni (LINE_OPTIONS): i profili processuali e le parole che li riconoscono — bozza (79.19.40.76, B)"),
    ("line_options", "CHOSEN_SAID", "Scheda delle opzioni (LINE_OPTIONS): il messaggio leggibile della scelta — bozza (79.19.40.76, B)"),
    ("line_options", "GONE_TEXT", "Scheda delle opzioni (LINE_OPTIONS): risposta a una scheda il cui caso sospeso non è più conservato — bozza (79.19.40.76, B)"),
    ("line_options", "RESTART_LABEL", "Scheda delle opzioni (LINE_OPTIONS): il pulsante per ripartire dal primo messaggio — bozza (79.19.40.76, B)"),
    ("line_options", "PROMPT", "Chiamata di formulazione (LINE_OPTIONS): istruzioni al modello — bozza (79.19.40.76, B)"),
    ("line_options", "PROMPT_CLIENT", "Chiamata di formulazione (LINE_OPTIONS): istruzioni per la domanda sull'assistito — bozza (79.19.40.76, B)"),
    ("line_options", "PROMPT_FORMAT", "Chiamata di formulazione (LINE_OPTIONS): il formato della risposta — bozza (79.19.40.76, B)"),
    ("line_options", "WHY_CALL", "Log line_options: perché un testo formulato non è usato — bozza (79.19.40.76, B)"),
    ("line_options", "WHY_PARSE", "Log line_options: perché un testo formulato non è usato — bozza (79.19.40.76, B)"),
    ("line_options", "WHY_MISSING", "Log line_options: perché un testo formulato non è usato — bozza (79.19.40.76, B)"),
    ("line_options", "WHY_ARTICLE", "Log line_options: perché un testo formulato non è usato — bozza (79.19.40.76, B)"),
    ("line_options", "WHY_OTHER_ARTICLE", "Log line_options: perché un testo formulato non è usato — bozza (79.19.40.76, B)"),
    ("line_options", "WHY_BARRED", "Log line_options: perché un testo formulato non è usato — bozza (79.19.40.76, B)"),
    ("line_options", "WHY_LONG", "Log line_options: perché un testo formulato non è usato — bozza (79.19.40.76, B)"),
    ("line_options", "WHY_FIGURE", "Log line_options: perché un testo formulato non è usato — bozza (79.19.40.76, B)"),
    ("line_options", "WHY_NAME", "Log line_options: perché un testo formulato non è usato — bozza (79.19.40.76, B)"),
    ("line_options", "WHY_PARTY", "Log line_options: perché un testo formulato non è usato — bozza (79.19.40.76, B)"),
    ("line_options", "WHY_NOT_QUESTION", "Log line_options: perché un testo formulato non è usato — bozza (79.19.40.76, B)"),
    ("line_options", "BARRED_RE", "Chiamata di formulazione (LINE_OPTIONS): le parole di giudizio vietate nelle opzioni — bozza (79.19.40.76, B)"),
    ("rulings_by_issue", "SYSTEM", "Chiamata delle pronunce sulla questione (RULINGS_BY_ISSUE): il testo di sistema — bozza (79.19.40.77, parte 1)"),
    ("rulings_by_issue", "OUTCOME_TEMPLATE", "Chiamata delle pronunce sulla questione (RULINGS_BY_ISSUE): l'esito e la questione — bozza (79.19.40.77, parte 1)"),
    ("rulings_by_issue", "RULING_TEMPLATE", "Chiamata delle pronunce sulla questione (RULINGS_BY_ISSUE): una pronuncia con le sue frasi numerate — bozza (79.19.40.77, parte 1)"),
    ("rulings_by_issue", "NO_SENTENCE", "Chiamata delle pronunce sulla questione (RULINGS_BY_ISSUE): una pronuncia senza frasi — bozza (79.19.40.77, parte 1)"),
    ("opinion_writer", "ISSUE_LEAD", "Messaggio allo scrittore (RULINGS_BY_ISSUE): il titolo del gruppo «sulla questione», con la questione — bozza (79.19.40.77, parte 1)"),
    ("opinion_writer", "ISSUE_LEAD_BARE", "Messaggio allo scrittore (RULINGS_BY_ISSUE): il titolo del gruppo «sulla questione», senza questione — bozza (79.19.40.77, parte 1)"),
    ("opinion_writer", "ISSUE_RULE", "Messaggio allo scrittore (RULINGS_BY_ISSUE): la regola sull'uso delle pronunce «sulla questione» — bozza (79.19.40.77, parte 1)"),
    ("writer_plan", "REASK_ISSUE_ITEM", "Ri-richiesta allo scrittore (RULINGS_BY_ISSUE): una pronuncia sulla questione non citata, con il suo esito e il principio — bozza (79.19.40.78, parte 4)"),
    ("writer_plan", "REASK_ISSUE", "Ri-richiesta allo scrittore (RULINGS_BY_ISSUE): le pronunce sulla questione non citate, sole — bozza (79.19.40.78, parte 4)"),
    ("writer_plan", "REASK_ISSUE_ALSO", "Ri-richiesta allo scrittore (RULINGS_BY_ISSUE): le pronunce sulla questione non citate, dopo un'altra richiesta — bozza (79.19.40.78, parte 4)"),
    ("writer_model", "WHY_MISSING", "Log del server (WRITER_MODEL_SEPARATE): il secondo modello non configurato, una volta — bozza (79.19.40.79, parte 1)"),
    ("writer_model", "WHY_NOT_ALLOWED", "Log del server e registro della risposta (WRITER_MODEL_SEPARATE): host del secondo modello non ammesso — bozza (79.19.40.79, parte 3)"),
    ("writer_model", "WHY_EXTRA_BODY", "Log del server (WRITER_MODEL_SEPARATE): WRITER_LLM_EXTRA_BODY non è un oggetto JSON — bozza (79.19.40.79, parte 2)"),
    ("writer_model", "WHY_FALLBACK", "Log del server (WRITER_MODEL_SEPARATE): il secondo modello fallito due volte, il modello di base scrive il resto — bozza (79.19.40.79, parte 4)"),
    ("client_stance", "NEUTRAL_LINE", "Piano per il redattore (PLAN_NOTE_NEUTRAL): la nota su chi invoca la norma, per un articolo scelto dal difensore — bozza (79.19.40.80, voce 1)"),
    ("writer_tidy", "NO_LETTER_RULE", "Regole del redattore (WRITER_NO_LETTER): il parere non è una lettera — bozza (79.19.40.80, voce 2a)"),
    ("writer_tidy", "NO_CLIENT_LIST_RULE", "Regole del redattore (WRITER_NO_CLIENT_LIST): i punti da chiarire della nota solo nei fatti mancanti — bozza (79.19.40.80, voce 3)"),
    ("note_reask", "REASK_LINE", "Ri-richiesta allo scrittore (NOTE_REASK): un articolo della nota non citato nel parere — bozza (79.19.40.80, voce 9)"),
    ("note_reask", "REASK_ALONE", "Ri-richiesta allo scrittore (NOTE_REASK): la richiesta quando è la sola — bozza (79.19.40.80, voce 9)"),
    ("writer_short", "POINTS_LEAD", "Messaggio allo scrittore (WRITER_PROMPT_SHORT): il titolo dei punti da chiarire con il cliente — bozza (79.19.40.81, voce 1a)"),
    ("writer_short", "REASK_UNTREATED", "Ri-richiesta allo scrittore (WRITER_PROMPT_SHORT): gli articoli del piano non trattati, soli — bozza (79.19.40.81, voce 2)"),
    ("writer_short", "REASK_UNTREATED_ALSO", "Ri-richiesta allo scrittore (WRITER_PROMPT_SHORT): gli articoli del piano non trattati, dopo un'altra richiesta — bozza (79.19.40.81, voce 2)"),
    ("writer_short", "REASK_QUESTIONS", "Ri-richiesta allo scrittore (WRITER_PROMPT_SHORT): le domande senza risposta, sole — bozza (79.19.40.81, voce 2)"),
    ("writer_short", "REASK_QUESTIONS_ALSO", "Ri-richiesta allo scrittore (WRITER_PROMPT_SHORT): le domande senza risposta, dopo un'altra richiesta — bozza (79.19.40.81, voce 2)"),
    ("writer_short", "REASK_ISSUE", "Ri-richiesta allo scrittore (WRITER_PROMPT_SHORT): le pronunce sulla questione non usate, sole, senza «ESITO» — bozza (79.19.40.81, voce 2)"),
    ("writer_short", "REASK_ISSUE_ALSO", "Ri-richiesta allo scrittore (WRITER_PROMPT_SHORT): le pronunce sulla questione non usate, dopo un'altra richiesta — bozza (79.19.40.81, voce 2)"),
    ("writer_short", "REASK_ISSUE_ITEM", "Ri-richiesta allo scrittore (WRITER_PROMPT_SHORT): una pronuncia non usata, con il suo articolo e il principio — bozza (79.19.40.81, voce 2)"),
    ("writer_short", "WHY_FORM", "Log del server (WRITER_PROMPT_SHORT): perché il modulo degli istituti non usa l'istruzione breve — bozza (79.19.40.81, voce 1)"),
    ("writer_short", "WHY_CLAIMS", "Log del server (WRITER_PROMPT_SHORT): perché il percorso CLAIMS_FIRST non usa l'istruzione breve — bozza (79.19.40.81, voce 1)"),
    ("writer_short", "WHY_LINE_MATCH", "Log del server (WRITER_PROMPT_SHORT): perché il controllo della linea è saltato — bozza (79.19.40.81, voce 2)"),
    ("writer_short", "WHY_MUST_USE", "Log del server (WRITER_PROMPT_SHORT): perché la riscrittura degli articoli richiesti è saltata — bozza (79.19.40.81, voce 2)"),
    ("writer_short", "WHY_SECONDARY", "Log del server (WRITER_PROMPT_SHORT): perché i paragrafi secondari sono saltati — bozza (79.19.40.81, voce 2)"),
    ("writer_short", "WHY_LAYOUT", "Log del server (WRITER_PROMPT_SHORT): perché i controlli dei titoli ESITO sono saltati — bozza (79.19.40.81, voce 2)"),
    ("writer_short", "WHY_ASSESSMENT", "Log del server (WRITER_PROMPT_SHORT): la valutazione solo registrata — bozza (79.19.40.81, voce 2)"),
    ("writer_short", "WHY_FALLBACK", "Log del server (WRITER_PROMPT_SHORT): lo scrittore separato è ricaduto sul modello di base, istruzione e controlli di prima — bozza (79.19.40.82, voce 6)"),
    ("writer_brief", "LEAD", "Messaggio allo scrittore (WRITER_BRIEF): il paragrafo prima della scheda del caso — bozza (79.19.40.82, voce 5)"),
    ("writer_brief", "WHY_FILE", "Log del server (WRITER_BRIEF): il file della scheda manca o è vuoto — bozza (79.19.40.82, voce 5)"),
    ("writer_brief", "WHY_FAILED", "Log del server (WRITER_BRIEF): la chiamata della scheda è fallita — bozza (79.19.40.82, voce 5)"),
    ("writer_brief", "WHY_EMPTY", "Log del server (WRITER_BRIEF): la scheda è tornata vuota — bozza (79.19.40.82, voce 5)"),
    ("writer_brief", "WHY_CUT", "Log del server (WRITER_BRIEF): la scheda è tornata tagliata — bozza (79.19.40.82, voce 5)"),
    ("line_typed_special", "NOT_FOUND", "Risposta all'avvocato (LINE_TYPED_SPECIAL): l'articolo di legge speciale indicato non è nel corpus — bozza (79.19.40.82, voce 2)"),
    ("repeal_read", "STATUS", "Messaggio allo scrittore (REPEAL_READ): la riga di stato di un articolo abrogato che è l'addebito, la domanda o la linea scelta, con la nota di abrogazione com'è memorizzata — bozza (79.19.40.83, voce 1d)"),
    ("repeal_read", "NOTE_NONE", "Messaggio allo scrittore (REPEAL_READ): la riga di stato quando nessuna nota è memorizzata — bozza (79.19.40.83, voce 1d)"),
    ("opinion_writer", "OPENING_ITEM_BARE", "Parere, «Istituti in gioco» scritto dal codice (RUBRICA_CLEAN): una voce la cui rubrica era di soli numeri di nota — bozza (79.19.40.83, voce 6)"),
    ("line_options", "OPTION_LABEL", "Scheda delle opzioni (CARD_WORDING): l'etichetta di un'opzione, rubrica e articolo — bozza (79.19.40.83, voce 5a)"),
    ("line_options", "OPTION_JOIN", "Scheda delle opzioni (CARD_WORDING): il legame tra gli articoli di una stessa opzione — bozza (79.19.40.83, voce 5a)"),
    ("line_options", "CHARGE_LABEL", "Scheda delle opzioni (CARD_WORDING): l'etichetta dell'addebito che l'assistito contrasta, in materia penale — bozza (79.19.40.83, voce 5b)"),
    ("line_options", "CLAIM_LABEL", "Scheda delle opzioni (CARD_WORDING): l'etichetta della pretesa che l'assistito contrasta, fuori dalla materia penale — bozza (79.19.40.83, voce 5b)"),
    ("line_options", "DEFENCE_GROUP", "Scheda delle opzioni (CARD_WORDING): il titolo del gruppo quando l'assistito resiste all'addebito o alla pretesa — bozza (79.19.40.83, voce 5b)"),
    ("line_options", "LINE_GROUP_83", "Scheda delle opzioni (CARD_WORDING): il titolo del gruppo delle linee — bozza (79.19.40.83, voce 5d)"),
    ("line_options", "LINE_GROUP_MANY", "Scheda delle opzioni (CARD_WORDING): l'aggiunta al titolo con due o più opzioni — bozza (79.19.40.83, voce 5d)"),
    ("line_options", "LINE_GROUP_ONE", "Scheda delle opzioni (CARD_WORDING): il titolo con una sola opzione — bozza (79.19.40.83, voce 5e)"),
    ("line_options", "FALLBACK_LINE", "Scheda delle opzioni (CARD_WORDING): il testo dell'opzione scritto dal codice, una linea — bozza (79.19.40.83, voce 5c)"),
    ("line_options", "FALLBACK_CHARGE", "Scheda delle opzioni (CARD_WORDING): il testo dell'opzione scritto dal codice, l'addebito da contrastare — bozza (79.19.40.83, voce 5c)"),
    ("line_options", "FALLBACK_CLAIM", "Scheda delle opzioni (CARD_WORDING): il testo dell'opzione scritto dal codice, la pretesa da contrastare — bozza (79.19.40.83, voce 5c)"),
    ("line_options", "FALLBACK_ONE_ART", "Scheda delle opzioni (CARD_WORDING): un articolo nel testo scritto dal codice — bozza (79.19.40.83, voce 5c)"),
    ("line_options", "FALLBACK_MANY_ART", "Scheda delle opzioni (CARD_WORDING): più articoli nel testo scritto dal codice — bozza (79.19.40.83, voce 5c)"),
    ("line_options", "FACT_AGAINST", "Chiamata di formulazione (CARD_WORDING): il dato che dice al modello che l'opzione è l'addebito o la pretesa da contrastare — bozza (79.19.40.83, voce 5b)"),
    ("line_options", "PROMPT_83", "Chiamata di formulazione (CARD_WORDING): istruzioni al modello, una frase su che cosa esamina il parere — bozza (79.19.40.83, voce 5c)"),
    ("line_options", "BARRED_83_RE", "Chiamata di formulazione (CARD_WORDING): le espressioni vietate aggiunte («Significa che», «Il caso si costruirebbe», «Linea» e un numero) — bozza (79.19.40.83, voce 5c)"),
    ("line_options", "WHY_SENTENCES", "Log del server (CARD_WORDING): perché un testo formulato non è usato, più di una frase — bozza (79.19.40.83, voce 5c)"),
    ("line_options", "RISK_RE", "Scheda delle opzioni (CARD_WORDING): le parole della richiesta su che cosa rischia l'assistito o che cosa si può fare nei suoi confronti — bozza (79.19.40.83, voce 5f)"),
    ("line_options", "MEASURES_TOPIC", "Scheda delle opzioni (CARD_WORDING): il profilo processuale su arresto, fermo e misure cautelari, e le parole che lo riconoscono — bozza (79.19.40.83, voce 5f)"),
    ("../scripts/notes_replay", "WHY_NO_RECORD", "notes_replay.py: un caso senza stages.json — bozza (79.19.40.62, parte 4)"),
    ("../scripts/notes_replay", "WHY_NO_REPLIES", "notes_replay.py: un caso il cui record non ha le risposte sui fatti — bozza (79.19.40.62, parte 4)"),
    ("../scripts/notes_replay", "WHY_NOTE_MISSING", "notes_replay.py: una nota del record assente dalla cartella — bozza (79.19.40.62, parte 4)"),
    ("act_choice", "PICK_LINE", "Atto (ACT_PICK_TEMPLATE): la riga in apertura con il modello usato e gli altri — bozza (79.19.40.52, parte 1)"),
    ("act_choice", "PICK_LINE_ALONE", "Atto (ACT_PICK_TEMPLATE): la riga con il modello usato, senza altri — bozza (79.19.40.52, parte 1)"),
    ("act_choice", "CHOSEN_LINE", "Atto (ACT_CHOOSE_BY_STAGE): la riga in apertura con l'atto scelto e il perché — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "WHY_ONE", "Log act_choice: il perché del modello usato o della domanda — bozza (79.19.40.52, parte 1)"),
    ("act_choice", "WHY_PICKED", "Log act_choice: il perché del modello usato o della domanda — bozza (79.19.40.52, parte 1)"),
    ("act_choice", "WHY_BELOW", "Log act_choice: il perché del modello usato o della domanda — bozza (79.19.40.52, parte 1)"),
    ("act_choice", "WHY_VARIANTS", "Log act_choice: il perché del modello usato o della domanda — bozza (79.19.40.52, parte 1)"),
    ("act_choice", "WHY_NONE", "Log act_choice: il perché del modello usato o della domanda — bozza (79.19.40.52, parte 1)"),
    ("act_choice", "WHY_QUESTION", "Log act_choice: il perché del modello usato o della domanda — bozza (79.19.40.52, parte 1)"),
    ("act_choice", "WHY_NOT_DRAFTED", "Log act_choice: il perché del modello usato o della domanda — bozza (79.19.40.52, parte 1)"),
    ("act_choice", "NO_AREA", "Log act_by_stage: perché la tabella non dà un atto — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "NO_SIDE", "Log act_by_stage: perché la tabella non dà un atto — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "NO_STAGE", "Log act_by_stage: perché la tabella non dà un atto — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "NO_ROW", "Log act_by_stage: perché la tabella non dà un atto — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "NAMED", "Log act_by_stage: perché la tabella non dà un atto — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "IRREVOCABLE_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano sentenza irrevocabile — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "ENFORCEMENT_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano una questione sull'esecuzione o sulla confisca — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "APPEAL_COURT_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano una sentenza d'appello (la corte) — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "APPEAL_OUTCOME_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano una sentenza d'appello (l'esito) — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "CONVICTED_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano una condanna data — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "MEASURE_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano una misura cautelare personale applicata — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "ARCHIVE_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano la richiesta di archiviazione — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "NOTICE_415_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano l'avviso ex art. 415-bis c.p.p. — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "EXECUTION_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano un'esecuzione forzata iniziata — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "INJUNCTION_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano un decreto ingiuntivo — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "OPPOSED_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano un'opposizione già proposta — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "INTERIM_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano un procedimento cautelare civile — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "TAR_JUDGMENT_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano una sentenza del TAR — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "TAR_PENDING_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano un ricorso al TAR pendente — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "ADMIN_ACT_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano un provvedimento, un diniego o un'aggiudicazione — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "SILENCE_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano il silenzio dell'amministrazione — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "NEGATED_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano una negazione prima delle parole del provvedimento — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "AGAINST_DEFENCE_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano una decisione contro la parte che si difende — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "AGAINST_CLAIM_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano una decisione contro la parte che agisce — bozza (79.19.40.52, parte 2)"),
    ("act_choice", "_PIECE_RE", "Fase per la tabella degli atti (ACT_CHOOSE_BY_STAGE): le parole che indicano dove si taglia una frase di richiesta unita al fatto precedente — bozza (79.19.40.52, parte 2)"),
    ("request_blueprint", "IN_PARERE", "Log request_parts: che cosa serve ciascuna parte della richiesta — bozza (79.19.40.52, parte 3)"),
    ("request_blueprint", "IN_ISTITUTI_FIRST", "Log request_parts: che cosa serve ciascuna parte della richiesta — bozza (79.19.40.52, parte 3)"),
    ("request_blueprint", "IN_ISTITUTI_AFTER", "Log request_parts: che cosa serve ciascuna parte della richiesta — bozza (79.19.40.52, parte 3)"),
    ("request_blueprint", "IN_ISTITUTI_FORM", "Log request_parts: che cosa serve ciascuna parte della richiesta — bozza (79.19.40.52, parte 3)"),
    ("request_blueprint", "IN_ISTITUTI_CLOSING", "Log request_parts: che cosa serve ciascuna parte della richiesta — bozza (79.19.40.52, parte 3)"),
    ("request_blueprint", "IN_ATTO", "Log request_parts: che cosa serve ciascuna parte della richiesta — bozza (79.19.40.52, parte 3)"),
    ("request_blueprint", "IN_ATTO_ISTITUTI", "Log request_parts: che cosa serve ciascuna parte della richiesta — bozza (79.19.40.52, parte 3)"),
    ("request_blueprint", "IN_ATTO_NOT", "Log request_parts: che cosa serve ciascuna parte della richiesta — bozza (79.19.40.52, parte 3)"),
    ("request_blueprint", "IN_TODAY", "Log request_parts: che cosa serve ciascuna parte della richiesta — bozza (79.19.40.52, parte 3)"),
    ("article_answer", "EXPLAIN_SYSTEM", "Domanda su un articolo: istruzione al modello per la breve spiegazione del "
                                         "testo (79.19.40.17, parte A)"),
    ("render_computed", "_fact_lines", "Risposta, «Profili processuali»: «Procedibilità e competenza»"),
    ("procedural_facts", "QUERELA_DEFAULT", "Risposta, «Procedibilità e competenza»: termine di querela"),
    ("procedural_facts", "REMISSIONE_DEFAULT", "Risposta, «Procedibilità e competenza»: remissione"),
    ("procedural_facts", "UFFICIO_DEFAULT", "Risposta, «Procedibilità e competenza»: procedibilità"),
    ("procedural_facts", "competenza", "Risposta, «Procedibilità e competenza»: competenza"),
    ("procedural_facts", "extract", "Risposta, «Procedibilità e competenza»: procedibilità e remissione"),
    ("record_check", "check", "Risposta, ogni sezione: segno su una frase da verificare", r"^\s*\(da verificare.*\)$"),
    ("readback", "UNVERIFIED", "Risposta: segno su un fatto della parte non trovato nel caso"),
    # v70: the lawyer's method's own texts (LAWYER_METHOD)
    ("lawyer_method", "facts_section", "Metodo, «Fatti»: certi, ipotizzabili, mancanti"),
    ("lawyer_method", "changes", "Metodo, «Fatti»: che cosa cambierebbe un fatto mancante"),
    ("lawyer_method", "subsumption_rows", "Metodo, «Sussunzione»: il fatto di un elemento"),
    ("lawyer_method", "subsumption_section", "Metodo, «Sussunzione»: le tabelle e le circostanze"),
    ("lawyer_method", "NO_AGGRAVANTE", "Metodo, «Sussunzione»: nessuna aggravante integrata"),
    ("lawyer_method", "AGGRAVANTI_CHECKED", "Metodo, «Sussunzione»: le aggravanti verificate"),
    ("lawyer_method", "_assessment", "Metodo, «Conclusioni»: il perché dell'esito probabile"),     # v79: the body
    ("lawyer_method", "HYPOTHESIS_LABEL", "Metodo, «Sintesi» e «Conclusioni»: l'addebito ricavato dalla prima lettura"),
    ("lawyer_method", "NO_CHARGE_WHY", "Metodo, «Conclusioni»: nessun addebito né domanda nel quesito"),
    ("lawyer_method", "TRANSAZIONE_ARGUMENT", "Metodo, «Soluzioni a confronto»: l'argomento della transazione del "
                                              "convenuto (v79.8)"),
    ("lawyer_method", "PENAL_ROUTE_LINE", "Metodo, «Sintesi»: la via penale di un caso civile (v79.8)"),
    ("lawyer_method", "PENAL_ROUTE_CONCLUSION", "Metodo, «Conclusioni»: la via penale di un caso civile (v79.8)"),
    ("lawyer_method", "PENAL_ROUTE_UNKNOWN", "Metodo, la via penale: procedibilità non letta (v79.8)"),
    ("lawyer_method", "NO_ACTION_LINE", "Risposta, la nota del metodo non applicato: nessuna norma d'azione (le parole "
                                        "del PO, v79.8.6; v79.10.1: mai linea principale; v79.12.5, voce 2: in "
                                        "«Soluzioni a confronto» quando le dieci sezioni restano)"),
    ("lawyer_method", "NO_ACTION_EXPIRED_LINE", "Metodo, «Sintesi»: ogni domanda preclusa da un termine decorso "
                                                "(v79.12.4, voce 7; v79.12.5, voce 2: le dieci sezioni restano)"),
    # v79.12.5 (item 2): no admitted claim -- the ten sections kept
    ("lawyer_method", "CORPUS_LINE", "Metodo, «Sintesi»: nessuna domanda ammessa, o un istituto senza modulo né norme "
                                     "lette della sua famiglia (le parole del PO, v79.12.5, voce 2); v79.14.1 (voce 2): "
                                     "solo quando la legge che regola l'istituto è fuori dai codici e manca "
                                     "dall'archivio (data/institution_laws.json), mai per un istituto del codice"),
    ("lawyer_method", "NO_CLAIM_SUMMARY", "Metodo, «Sintesi»: nessuna domanda ammessa su un istituto del codice o la cui "
                                          "legge è nell'archivio -- le norme lette non offrono una linea (v79.14.1, "
                                          "voce 2)"),
    ("lawyer_method", "NO_CLAIM_HEAD", "Metodo, «Soluzioni a confronto»: nessuna linea e nessuna previsione, senza "
                                       "domanda ammessa (v79.12.5, voce 2)"),
    ("lawyer_method", "NO_CLAIM_EXPIRED_WHY", "Metodo, «Soluzioni a confronto»: il perché, ogni domanda preclusa da un "
                                              "termine (v79.12.5, voce 2)"),
    ("lawyer_method", "NO_CLAIM_READ", "Metodo, «Soluzioni a confronto»: titolo dell'elenco delle norme lette "
                                       "(v79.12.5, voce 2)"),
    ("lawyer_method", "NO_CLAIM_NONE_READ", "Metodo, «Soluzioni a confronto»: nessuna norma letta (v79.12.5, voce 2)"),
    ("lawyer_method", "NO_CLAIM_ARTICLE_WHY", "Metodo, «Soluzioni a confronto»: perché una norma letta non dà una "
                                              "linea al cliente (v79.12.5, voce 2)"),
    ("lawyer_method", "NO_CLAIM_QUESTION", "Metodo, «Questione giuridica»: senza domanda ammessa (v79.12.5, voce 2)"),
    ("lawyer_method", "NO_CLAIM_OBJECTIONS", "Metodo, «Obiezioni e risposte»: senza linea proposta (v79.12.5, voce 2)"),
    # v79.14.1 (item 6): every element of the main record «da provare» -- one objection on the strongest, or none
    ("lawyer_method", "ALL_OPEN_ONE", "Metodo, «Obiezioni e risposte»: tutti gli elementi da provare, l'unica obiezione "
                                      "sull'elemento più forte (v79.14.1, voce 6)"),
    ("lawyer_method", "ALL_OPEN_NONE", "Metodo, «Obiezioni e risposte»: tutti gli elementi da provare, nessuna obiezione "
                                       "fondata (v79.14.1, voce 6)"),
    ("lawyer_method", "ALL_OPEN_WHO", "Metodo, «Obiezioni e risposte»: chi obietta, tutti gli elementi da provare "
                                      "(v79.14.1, voce 6: per il ruolo del cliente; «ignoto» il ruolo «sconosciuto» "
                                      "del quadro del caso)"),
    ("lawyer_method", "OBJECTOR", "Metodo, la chiamata delle obiezioni: chi obietta alla linea principale, per il ruolo "
                                  "del cliente (v79.14.1, voce 6)"),
    ("lawyer_method", "NO_CLAIM_CONCLUSION", "Metodo, «Conclusioni»: senza linea né previsione (v79.12.5, voce 2)"),
    ("lawyer_method", "MISSING_LAWS_LINE", "Metodo, «Sintesi» e «Conclusioni»: la disciplina speciale assente "
     "dall'archivio (le parole del PO, v79.9)"),
    ("lawyer_method", "NO_ACTION_SUBJECT", "Risposta, la nota senza norma d'azione: nessun istituto nominato (v79.8.5)"),
    ("lawyer_method", "CONTAINMENT_LINE", "Metodo, «Soluzioni a confronto»: la linea di contenimento dell'imputato "
                                          "(v79.7: sempre offerta, ultima)"),
    ("lawyer_method", "ASSESSMENT_LINES", "Metodo, «Conclusioni»: esito probabile, grado di certezza, obiettivo"),
    ("lawyer_method", "RITE_PRECLUDED", "Metodo, «Profili processuali»: un rito alternativo precluso dalla pena del "
                                        "reato contestato (v79.10.3: mai sotto la strategia)"),
    ("lawyer_method", "RITE_TO_VERIFY_LINE", "Metodo, «Soluzioni a confronto» e «Profili processuali»: un rito con la "
                                             "pena edittale non letta (v79.10.3)"),
    ("lawyer_method", "RITI_PRECLUDED_HEAD", "Metodo, «Profili processuali»: i riti preclusi dalla pena (v79.10.3)"),
    ("lawyer_method", "RITI_PRECLUDED_TITLE", "Metodo, materiale dello scrittore: i riti da non proporre (v79.10.3)"),
    ("lawyer_method", "RITE_POINT", "Metodo, «Punti da verificare»: la pena edittale che decide un rito (v79.10.3)"),
    ("lawyer_method", "BEST_CASE", "Metodo, il patteggiamento: il caso più favorevole della pena in concreto (v79.10.7)"),
    ("lawyer_method", "BEST_CASE_ATTENUANTI", "Metodo, il patteggiamento: le attenuanti contate nel caso più "
                                              "favorevole (v79.10.7)"),
    ("lawyer_method", "BEST_CASE_NONE", "Metodo, il patteggiamento: nessuna attenuante integrata o da provare "
                                        "(v79.10.7)"),
    ("lawyer_method", "TEMPORAL_LINE", "Metodo, «Profili processuali»: la disciplina applicabile"),
    ("lawyer_method", "TEMPORAL_UNKNOWN", "Metodo, «Profili processuali»: la data dei fatti non indicata"),
    ("lawyer_method", "TEMPORAL_ABROGATED", "Metodo, «Profili processuali»: norme abrogate"),
    ("lawyer_method", "TEMPORAL_POINTS", "Metodo, «Punti da verificare»: la disciplina applicabile"),
    ("lawyer_method", "temporal", "Metodo, «Profili processuali»: le riforme successive ai fatti"),
    ("lawyer_method", "fallback_thesis", "Metodo, «Soluzioni a confronto»: la tesi di ripiego"),
    ("lawyer_method", "solutions_section", "Metodo, «Soluzioni a confronto»: la tabella e la strategia"),
    ("lawyer_method", "OBJ_PROVEN", "Metodo, «Obiezioni e risposte»: un elemento provato dell'addebito"),
    ("lawyer_method", "OBJ_OPEN", "Metodo, «Obiezioni e risposte»: un elemento da provare dell'addebito"),
    ("lawyer_method", "OBJ_DENIED", "Metodo, «Obiezioni e risposte»: un elemento del cliente da provare"),
    ("lawyer_method", "NO_ANSWER", "Metodo, «Obiezioni e risposte»: risposta da costruire"),
    ("lawyer_method", "objections_section", "Metodo, «Obiezioni e risposte»: nessuna obiezione"),
    ("lawyer_method", "orientations_section", "Metodo, «Orientamenti giurisprudenziali»"),
    ("lawyer_method", "question_section", "Metodo, «Questione giuridica»: dal registro"),
    ("lawyer_method", "points_section", "Metodo, «Punti da verificare»: nessun punto"),
    ("lawyer_method", "compose", "Metodo: sezioni vuote"),
    ("lawyer_method", "ANALYSIS_TITLE", "Metodo, «Norme e analisi per elementi»: titolo delle tabelle"),
    ("lawyer_method", "RISK_LINE", "Metodo, «Conclusioni e valutazione del rischio»: rischio residuo"),
    ("lawyer_method", "STEPS_TITLE", "Metodo, «Conclusioni e valutazione del rischio»: passi successivi"),
    ("lawyer_method", "steps_text", "Metodo, «Conclusioni e valutazione del rischio»: lo scopo di un passo"),
    ("lawyer_method", "summary_section", "Metodo, «Sintesi della soluzione»: senza sintesi del modello"),
    ("lawyer_method", "CLAIM_MARK", "Metodo: una circostanza invocata senza i suoi requisiti"),
    ("lawyer_method", "BARRED_LABEL", "Metodo, «Soluzioni a confronto»: una tesi che nega un elemento integrato"),
    ("lawyer_method", "CANDIDATE_TEXTS", "Metodo, «Soluzioni a confronto»: le tesi candidate del codice"),
    ("lawyer_method", "conclusions_from_selection", "Metodo, «Conclusioni»: dalla tesi scelta"),
    ("lawyer_method", "steps_from_selection", "Metodo, «Conclusioni»: i passi successivi dalla tesi scelta"),
    ("lawyer_method", "STEP_TEXTS", "Metodo, «Conclusioni»: i passi dagli elementi della tesi scelta (v73)"),
    ("lawyer_method", "CODE_ARGUMENTS", "Metodo, «Soluzioni a confronto»: l'argomento delle tesi che non contestano "
                                        "elementi (v74)"),
    ("lawyer_method", "CHARGED_PROSE", "Metodo, «Norme e analisi per elementi»: il paragrafo della norma contestata "
                                       "dalle righe di sussunzione (v75b)"),
    ("lawyer_method", "NOT_APPLIED", "Risposta: il metodo dell'avvocato non applicato (v76)"),
    ("lawyer_method", "NOT_APPLIED_CLIENT", "Risposta, più clienti: il metodo non applicato alla posizione di uno di "
                                            "loro, gli altri con le sezioni del metodo (v79.10.1)"),
    ("lawyer_method", "NOT_APPLIED_WHY", "Risposta: perché il metodo non è stato applicato (v76)"),
    ("lawyer_method", "REDUCTION_WHY", "Metodo, «Conclusioni»: l'esito probabile della linea di riduzione, sul suo "
                                       "articolo (v79.10.2)"),
    ("issue_records", "NOT_FATTISPECIE", "Registro: una norma di parte generale o processuale (v74, nel log)"),
    ("interactive_flow", "DECOMPOSE_WHY", "Registro: perché una norma ha un registro scomposto (v74, nel log)"),
    ("lawyer_method", "thesis_objections", "Metodo, «Obiezioni e risposte»: dalla tesi scelta"),
    ("lawyer_method", "MAIN_LINE", "Metodo, «Conclusioni»: la linea principale"),
    ("lawyer_method", "SUB_LINE", "Metodo, «Conclusioni»: la linea subordinata"),
    ("lawyer_method", "BARRED_LINE", "Metodo, «Conclusioni»: le tesi non sostenibili"),
    ("lawyer_method", "UNVERIFIABLE_LABEL", "Metodo, «Soluzioni a confronto»: una tesi che non dichiara gli elementi"),
    ("lawyer_method", "INTEGRATED_NOTE", "Metodo, «Soluzioni a confronto»: una tesi minoritaria che contesta un "
                                         "elemento integrato"),
    ("lawyer_method", "orientations_section", "Metodo, «Orientamenti rilevanti»: righe del codice"),
    ("lawyer_method", "settle_objective", "Metodo, «Conclusioni»: una tesi sostenibile alternativa"),
    # v79.12.7 (items 1, 3, 4, 5): the penal lines (src/rag/penal_lines.py; the tables in data/penal_lines.json)
    ("lawyer_method", "JURISPRUDENTIAL_ROW", "Metodo, «Analisi per elementi»: un elemento di fonte giurisprudenziale "
                                             "(v79.12.7, voce 1)"),
    ("penal_lines", "SOURCE_NOTE", "Metodo: la nota dell'avvocato come fonte di un elemento (v79.12.7, voce 1)"),
    ("penal_lines", "SOURCE_SCHEMA", "Metodo: la scheda rivista come fonte di un elemento (v79.12.7, voce 1)"),
    ("penal_lines", "INFERRED_WHY", "Registro: perché un elemento di fonte giurisprudenziale è da provare "
                                    "(v79.12.7, voce 1)"),
    ("penal_lines", "SOURCE_LINE", "Metodo, «Soluzioni a confronto»: la fonte dell'elemento contestato dalla linea "
                                   "principale (v79.12.7, voce 1)"),
    ("penal_lines", "SOURCE_PASSAGE_LINE", "Metodo, «Soluzioni a confronto»: la pronuncia e il suo passaggio sotto la "
                                           "linea principale (v79.12.7, voce 1)"),
    ("penal_lines", "POST_FACT_LINE", "Metodo, «Soluzioni a confronto»: il soccorso narrato come elemento favorevole "
                                      "successivo al fatto (v79.12.7, voce 3)"),
    ("penal_lines", "REQUALIFY_TEXT", "Metodo, «Soluzioni a confronto»: la riqualificazione con l'elemento che "
                                      "differisce e i fatti (v79.12.7, voce 4)"),
    ("penal_lines", "CAUSATION_CONTRO", "Metodo, «Soluzioni a confronto»: il contro della difesa sull'art. 41 su una "
                                        "conseguenza ordinaria (v79.12.7, voce 5)"),
    ("penal_lines", "CAUSATION_REPLY", "Metodo, «Obiezioni e risposte»: la risposta sull'elemento soggettivo, mai "
                                       "sulla negazione del nesso (v79.12.7, voce 5)"),
    # v79.12.7 (items 2, 6): the attenuanti from the facts, the riti computed
    ("penal_lines", "CIRC_FACT_LINE", "Metodo, «Soluzioni a confronto»: un'attenuante dai fatti narrati (v79.12.7, "
                                      "voce 2)"),
    ("penal_lines", "CIRC_STEP_LINE", "Metodo, «Soluzioni a confronto»: l'attenuante del 62 n. 6 legata al passo "
                                      "concreto (v79.12.7, voce 2)"),
    ("penal_lines", "CIRC_POINT", "Metodo, «Soluzioni a confronto» e «Punti da verificare»: il punto legato "
                                  "all'attenuante (v79.12.7, voce 2)"),
    ("penal_lines", "CIRC_TO_VERIFY_LINE", "Metodo, «Soluzioni a confronto»: un'attenuante senza fatti, da verificare "
                                           "(v79.12.7, voce 2)"),
    ("penal_lines", "CIRC_EXCLUDED_LINE", "Metodo, «Soluzioni a confronto»: un'attenuante esclusa da una frase del caso "
                                          "(v79.12.7, voce 2)"),
    ("penal_lines", "POST_FACT_SUPPORT", "Metodo, «Soluzioni a confronto»: il soccorso a sostegno delle generiche "
                                         "(v79.12.7, voce 2)"),
    ("penal_lines", "BILANCIAMENTO_LINE", "Metodo, «Soluzioni a confronto»: il bilanciamento dell'art. 69 c.p. con "
                                          "un'aggravante nel registro (v79.12.7, voce 2)"),
    ("penal_lines", "CIRC_UNEXCLUDED", "Risposta: una circostanza detta esclusa che i fatti non escludono, riscritta "
                                       "(v79.12.7, voce 2)"),
    ("penal_lines", "CIRC_UNEXCLUDED_OPEN", "Risposta: i requisiti aperti della circostanza riscritta (v79.12.7, voce "
                                            "2)"),
    ("penal_lines", "CIRC_NAMES", "Risposta: il tipo di una circostanza riscritta (v79.12.7, voce 2)"),
    ("lawyer_method", "COMP_BASE", "Metodo, i riti: il calcolo, la base (v79.12.7, voce 6)"),
    ("lawyer_method", "COMP_NONE", "Metodo, i riti: il calcolo senza attenuanti (v79.12.7, voce 6)"),
    ("lawyer_method", "COMP_ATTENUANTE", "Metodo, i riti: il calcolo, la diminuzione per un'attenuante (v79.12.7, "
                                         "voce 6)"),
    ("lawyer_method", "COMP_FLOOR", "Metodo, i riti: il calcolo, il limite dell'art. 67 c.p. (v79.12.7, voce 6)"),
    ("lawyer_method", "COMP_RITE", "Metodo, i riti: il calcolo, la diminuzione per il rito (v79.12.7, voce 6)"),
    ("lawyer_method", "COMP_FURTHER", "Metodo, i riti: il calcolo, l'ulteriore sesto dell'abbreviato (v79.12.7, voce "
                                      "6)"),
    ("lawyer_method", "COMP_LIMIT", "Metodo, i riti: il calcolo, la prova dei cinque anni (v79.12.7, voce 6)"),
    ("lawyer_method", "CONSENT_LINE", "Metodo, i riti: il consenso del pubblico ministero (v79.12.7, voce 6)"),
    ("lawyer_method", "CONSENT_UNLIKELY_LINE", "Metodo, i riti: il consenso del pubblico ministero improbabile "
                                              "(v79.12.7, voce 6)"),
    ("lawyer_method", "FRACTION_WORDS", "Metodo, i riti: le frazioni in parole (v79.12.7, voce 6)"),
    # v79.12.7 (item 7): the main line once per section
    ("lawyer_method", "STRATEGY_MAIN_IN_TABLE", "Metodo, «Soluzioni a confronto»: la strategia rinvia alla tesi "
                                                "principale della tabella (v79.12.7, voce 7)"),
    ("lawyer_method", "MAIN_LINE_SEE_ANSWER", "Metodo, «Risposte ai quesiti»: una risposta successiva rinvia alla prima "
                                              "che indica la linea principale (v79.12.7, voce 7)"),
    # v79.13.0 (APPLICABILITY_FIT): the applicability judgment's effects as the reader reads them
    ("applicability", "FIT_CONTEST_TESI", "Metodo, «Soluzioni a confronto»: la norma nominata o contestata che il "
                                          "giudizio di applicabilità dice non governare i fatti (v79.13.0)"),
    ("applicability", "FIT_CONTEST_ARGUMENT", "Metodo, «Soluzioni a confronto»: pro, contro e argomento di quella "
                                              "linea (v79.13.0)"),
    ("applicability", "FIT_OBJECTION", "Metodo, «Obiezioni e risposte»: la norma del cliente che il giudizio dice non "
                                       "governare i fatti, come obiezione dell'altra parte (v79.13.0)"),
    ("applicability", "FIT_QUESTION", "Metodo, «Punti da verificare»: la condizione di un «dipende», come domanda "
                                      "all'utente (v79.13.0)"),
    ("applicability", "FIT_OPEN_ROW", "Metodo, «Analisi per elementi»: l'elemento che la condizione decide (v79.13.0)"),
    ("applicability", "FIT_OPEN_WHY", "Registro: perché l'elemento resta da provare (v79.13.0)"),
    ("applicability", "printable", "Metodo: un fatto nominato per id nel giudizio, come il lettore lo legge "
                                   "(v79.13.0)"),
    ("applicability", "FIT_PROSE_TITLE", "Risposta in prosa (senza il metodo): il blocco con la norma nominata o "
                                         "contestata che il giudizio dice non governare i fatti (v79.13.0, revisione)"),
    # v79.14.2 (A): a «no» resting on the facts it quotes, with no passage of the article quoted
    ("applicability", "FIT_CONTEST_PRO_FACTS", "Metodo, «Soluzioni a confronto»: il pro della linea quando il «no» "
                                               "cita solo i fatti (v79.14.2, voce A)"),
    ("applicability", "FIT_OBJECTION_ANSWER_FACTS", "Metodo, «Obiezioni e risposte»: la risposta quando il «no» cita "
                                                    "solo i fatti (v79.14.2, voce A)"),
    # v79.14.2 (B): the charge set the verified frame's binding emptied -- CORPUS_LINE's subject when the frame names none
    ("lawyer_method", "BINDING_MATERIA", "Metodo, «Sintesi» ed «Esito probabile»: l'oggetto della riga sul corpus "
                                         "quando il quadro del caso esclude ogni addebito o domanda candidato e non ne "
                                         "descrive uno (v79.14.2, voce B)"),
    # v79.14.3 (item 1): an element only another party's allegation supports -- «contestato», never «integrato»
    ("lawyer_method", "CONTESTED_ESITO", "Metodo, «Analisi per elementi»: l'esito di un elemento che solo "
                                         "un'allegazione di un'altra parte sostiene (v79.14.3, voce 1)"),
    ("lawyer_method", "CONTESTED_FACT", "Metodo, «Analisi per elementi»: il fatto di un elemento contestato (v79.14.3, "
                                        "voce 1)"),
    ("lawyer_method", "CONTESTED_WHO", "Metodo, «Soluzioni a confronto»: chi deve provare l'elemento contestato, nella "
                                       "tesi «… deve provare «…»» (v79.14.3, voce 1)"),
    ("issue_records", "CONTESTED_WHY", "Registro: perché l'elemento è contestato (v79.14.3, voce 1)"),
    # v79.15.0 (item 1, ANALYSIS_STEP): the leading line the verified analysis could not verify -- labels only
    ("analysis_step", "LINE_UNDETERMINED", "Metodo, «Sintesi» e «Soluzioni a confronto»: la linea principale che "
                                           "l'analisi verificata non ha potuto determinare (v79.15.0, voce 1)"),
    ("analysis_step", "LINE_UNVERIFIED_LABEL", "Metodo, «Sintesi»: l'etichetta della linea non verificata (v79.15.0, "
                                               "voce 1)"),
    # v79.15.0 (build B, item 2): the rendering from the verified analysis -- labels only
    ("analysis_step", "LABEL_MAIN", "Metodo, «Sintesi», «Soluzioni a confronto», «Conclusioni»: la linea principale "
                                    "(v79.15.0, voce 2)"),
    ("analysis_step", "LABEL_SUB", "Metodo, «Sintesi», «Soluzioni a confronto», «Conclusioni»: la linea subordinata "
                                   "(v79.15.0, voce 2)"),
    ("analysis_step", "LABEL_ELEMENT", "Metodo, «Sintesi» e «Conclusioni»: l'elemento su cui la linea si gioca "
                                       "(v79.15.0, voce 2)"),
    ("analysis_step", "LABEL_FRAME_LINE", "Metodo: la linea sull'addebito o la domanda del quadro, non verificata "
                                          "(v79.15.0, voce 2)"),
    ("analysis_step", "LABEL_REMEDIES", "Metodo, «Norme e analisi per elementi»: i rimedi e la parte generale "
                                        "collegati alla linea, senza tabella (v79.15.0, voce 2)"),
    ("analysis_step", "LABEL_ESITI", "Metodo, «Norme» e «Conclusioni»: il conteggio degli esiti dell'articolo della "
                                     "linea (v79.15.0, voce 2)"),
    ("analysis_step", "LABEL_TO_PROVE", "Metodo, «Conclusioni»: gli elementi da provare (v79.15.0, voce 2)"),
    ("analysis_step", "LABEL_CONTESTED", "Metodo, «Conclusioni»: gli elementi contestati (v79.15.0, voce 2)"),
    ("analysis_step", "LABEL_NO_TABLE", "Metodo, «Norme e analisi per elementi»: nessuna linea verificata "
                                        "(v79.15.0, voce 2)"),
    ("analysis_step", "LABEL_NO_FACT", "Metodo, tabella degli elementi: l'elemento senza fatto citato (v79.15.0, "
                                       "voce 2)"),
    ("analysis_step", "LABEL_QA_MAIN", "«Risposte ai quesiti»: la linea principale verificata (v79.15.0, voce 2)"),
    ("analysis_step", "LAW_STATEMENTS_TITLE", "«Risposte ai quesiti»: le affermazioni di diritto verificate "
                                              "(v79.15.0, voce 2)"),
    ("analysis_step", "ESITO_LABELS", "Metodo, tabella degli elementi: la colonna «Esito» (v79.15.0, voce 2)"),
    ("analysis_step", "CONTESTED_BY", "Metodo, tabella degli elementi: l'elemento contestato con la parte che "
                                      "l'afferma (v79.15.0, voce 2)"),
    ("analysis_step", "TABLE_HEAD", "Metodo, tabella degli elementi: le intestazioni (v79.15.0, voce 2)"),
    ("analysis_step", "SOLUTIONS_HEAD", "Metodo, «Soluzioni a confronto»: le intestazioni (v79.15.0, voce 2)"),
    # v79.15.1 (items 2-3, ANALYSIS_STEP): the rubrica fallback's line, §7 from the verified analysis -- labels only
    ("analysis_step", "FALLBACK_TESI", "Metodo, «Sintesi», «Soluzioni a confronto», «Conclusioni»: la linea trovata "
                                       "dalla rubrica dell'addebito o della domanda nominati dal quadro, penale / "
                                       "civile (v79.15.1, voce 2)"),
    # v79.15.3 (items 1, 3): the tesi and §7's entries are data -- data/analysis_step.json «rendering» (DATA below)
    # 79.19.38 (C2, C3): §5's open points in one line; the exports' title line (a module outside src/rag: its path)
    ("interactive_flow", "UNKNOWN_ONCE", "Risposta, «Profili processuali e termini»: i fatti che il caso non dice, "
                                         "in una riga con le voci che lasciano aperte (79.19.38, C2)"),
    ("chatbot/opinion_export", "TITLE_LINE", "Esportazione .docx / .md: la riga del titolo, quando il parere non la "
                                             "porta (79.19.38, C3)"),
    ("chatbot/opinion_export", "TITLE_LINE_BARE", "Esportazione .docx / .md: la riga del titolo senza cliente noto "
                                                  "(79.19.38, C3)"),
)

# (data file, where): the closed lists' texts kept as data -- the title and each fact's text with its reference
DATA = (
    ("labour_procedure.json", "Risposta, «Profili processuali»: controversia di lavoro (lista chiusa)"),
    # v62: the posture's act and goal (the plan's main line), the procedural section's blocks by stage
    ("posture_acts.json", "Piano, linea principale: l'atto e l'obiettivo per la posizione del cliente"),
    ("stage_procedure.json", "Risposta, «Profili processuali»: i blocchi per fase (lista chiusa)"),
    # v63: the general-part concepts a «cenni» subject rests on, with their articles (doctrine, for the lawyer)
    ("general_concepts.json", "Risposta, «Cenni» e «Norme applicate ai fatti»: le norme di parte generale di un concetto"),
    # v70: the lawyer's method's tables Code drafted -- the reforms, the litisconsorzio, the stragiudiziale options, the
    # circumstances' elements, the riti alternativi (his own texts in the same file -- sections, fasi, rules, modules --
    # are his, verbatim from docs/lawyer/metodo.md: not listed)
    ("lawyer_method.json", "Metodo dell'avvocato (LAWYER_METHOD): le tabelle di Code"),
    # v74: the fact nouns the answer takes from the case; v75: the remedies and eccezioni by matter
    ("fact_terms.json", "Risposta: i nomi dei fatti presi dal caso (classi di atti e oggetti)"),
    ("remedies.json", "Metodo, «Soluzioni a confronto»: rimedi dell'attore ed eccezioni del convenuto per materia"),
    # v79.12.7: the penal lines' printed texts -- the jurisprudential elements, the riqualificazione's elements
    ("penal_lines.json", "Metodo, «Analisi per elementi» e «Soluzioni a confronto»: elementi di fonte "
                         "giurisprudenziale, riqualificazioni e attenuanti dai fatti (v79.12.7)"),
    # v79.15.3 (items 1, 3, ANALYSIS_STEP): the printed tesi of a verified line and §7's entries from the verified analysis
    ("analysis_step.json", "Metodo, «Sintesi», «Soluzioni a confronto», «Conclusioni» (tesi) e «Obiezioni e risposte» "
                           "(obiezioni): i testi scritti dal codice dall'analisi verificata (v79.15.3, voci 1 e 3)"),
    # 79.19.40.1: the opinion's note and closing line, and every text a follow-up turn prints (drafts for the lawyer)
    ("opinion_note.json", "Parere (OPINION_NOTE): la nota in testa e la riga di chiusura scritte dal codice — bozza da "
                          "approvare dall'avvocato"),
    ("followup.json", "Approfondimento sul materiale del parere (FOLLOWUP_NARROW): i testi scritti dal codice — bozza "
                      "da approvare dall'avvocato"),
    # 79.19.40.7 (item 4): the other side's section's title (FIT_VETO_HYPOTHESES false; its prompts are not printed)
    ("other_side.json", "Parere, dopo il testo (FIT_VETO_HYPOTHESES false): il titolo della sezione sulle norme della "
                        "controparte e le qualificazioni alternative — bozza da approvare dall'avvocato"),
    # 79.19.40.11 (item 1): the matters' names (the copy OUT_OF_CORPUS_MATTER's {materia}) and the limits block under
    # the opinion of a case on one of them (a draft for the lawyer)
    ("out_of_corpus_matters.json", "Intake, richiesta fuori corpus: il nome della materia; parere su una materia "
                                   "elencata: il blocco «Limiti delle fonti» — bozza da approvare dall'avvocato"),
    # 79.19.40.11 (item 3, SOURCES_CURRENCY): the sources block under an opinion and a follow-up -- each cited law's
    # date line and the warning on a law the corpus marks as replaced, repealed or not yet in force
    ("sources_block.json", "Parere e approfondimento (SOURCES_CURRENCY): il blocco «Fonti normative e aggiornamento dei "
                           "testi» — bozza da approvare dall'avvocato"),
    # 79.19.40.33 (part 2, WRITER_LINE_MATCH): the closing line of the writer's second call (an instruction, a draft)
    ("writer_instructions.json", "Redattore (WRITER_LINE_MATCH): la riga in coda alla seconda chiamata quando la "
                                 "sezione sulla linea principale non argomenta la linea del piano — bozza"),
    # 79.19.40.35: the stage by the title's article (part 5), the article successions (part 6, no rows), the roles that
    # take no lawyer of their own (part 8f) -- drafts for the lawyer
    ("stage_by_unit.json", "Fase del procedimento (STAGE_FROM_TITLE): la fase per libro e titolo del codice di "
                           "procedura e le frasi generali che non fissano la fase — bozza (79.19.40.35, parte 5)"),
    ("article_succession.json", "Pronunce della linea (RULINGS_SUCCESSION): le successioni di articoli (nessuna riga "
                                "in questa versione) — bozza (79.19.40.35, parte 6)"),
    ("assisted_party_roles.json", "Domanda «Chi assisti»: i ruoli che non hanno un difensore proprio nel "
                                  "procedimento, mai tra le opzioni — bozza (79.19.40.35, parte 8f)"),
    # 79.19.40.35.1 (NOTE_REQUIRED_FACTS): the facts each distinction note requires, as supplied
    ("distinction_note_facts.json", "Note di distinzione (NOTE_REQUIRED_FACTS): i fatti che il caso deve enunciare "
                                    "perché una nota si applichi — bozza da approvare dall'avvocato (79.19.40.35.1)"),
    # 79.19.40.37 (REQUEST_TYPES): the request kinds' rules, the recipes, the act's skeleton -- drafts by Code; the act
    # table as supplied (its rows drafts)
    ("request_kinds.json", "Richiesta (REQUEST_TYPES): le regole che leggono che cosa chiede la richiesta, l'ordine "
                           "di precedenza e la lettura dell'atto nominato — bozza (79.19.40.37)"),
    ("request_recipes.json", "Richiesta (REQUEST_TYPES): che cosa esegue ogni tipo di richiesta — bozza (79.19.40.37)"),
    ("act_skeleton.json", "Atto (REQUEST_TYPES): lo scheletro generico dell'atto redatto come testo e i titoli che "
                          "valgono come posto per i motivi in un modello — bozza (79.19.40.37)"),
    ("act_by_stage.json", "Atto (REQUEST_TYPES): quale atto per rito, ruolo e fase, come fornito — righe in bozza "
                          "(79.19.40.37)"),
    # 79.19.40.56 (REMEDY_BY_STAGE): the act table's printed words -- the act, the remedy, the client and stage labels
    ("act_choice.json", "Atto (ACT_CHOOSE_BY_STAGE) e parere (REMEDY_BY_STAGE): per area, parte e fase l'atto, il "
                        "rimedio con i suoi articoli, le parole della parte e della fase — bozza (79.19.40.52, "
                        "79.19.40.56)"),
)
# 79.19.40.1: the keys of a data file that are printed to the user (the rest: prompts, patterns, settings)
PRINTED_KEYS = {"opinion_note": ("note", "closing", "line_names", "line_item", "article_item", "rubrica", "party",
                                 "party_unknown", "party_names", "sources_missing", "sources_missing_item",
                                 "party_names_by_view", "procedure_unavailable"),        # 79.19.40.12 (E, F)
                "followup": ("answers", "ask_side_names", "ask_side_names_by_view"),     # 79.19.40.12 (E)
                "other_side": ("title",),
                "out_of_corpus_matters": ("matters", "limits"),
                "writer_instructions": ("line_match_retry",),                          # 79.19.40.33 (part 2)
                "sources_block": ("title", "as_of", "loaded_on", "no_date", "warning", "warning_from", "warning_by",
                                  "warning_loaded", "end",
                                  "warning_future", "warning_not_yet", "facts_before")}     # 79.19.40.13 (item 1)


def _comments(source: str):
    """({line: full-line comment}, {line: inline comment}) of the source."""
    full, inline = {}, {}
    lines = source.splitlines()
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            n = tok.start[0]
            (full if lines[n - 1].lstrip().startswith("#") else inline)[n] = tok.string.lstrip("#").strip()
    return full, inline


def _above(comments, line):
    """The contiguous block of full-line comments right above a line, top first."""
    block, n = [], line - 1
    while n in comments:
        block.insert(0, comments[n])
        n -= 1
    return " ".join(block)


def _group(comments, starts, line, key):
    """The full-line comment block that heads the run of assignments a line is in (code lines between, no blank line):
    it holds for this key when the run's first key shares this key's first word (ANGLE_STATED_CHOSEN, ANGLE_STATED)."""
    n = line - 1
    first = key
    while n >= 1 and n not in comments and n in starts:
        if starts[n]:
            first = starts[n]
        n -= 1
    if n not in comments:
        return ""
    return _above(comments, n + 1) if first.split("_")[0] == key.split("_")[0] else ""


def _section(comments, line):
    """The copy's section a line falls in («--- round 1 ---» and the like)."""
    best = ""
    for n in sorted(comments):
        if n > line:
            break
        m = re.match(r"-{3}\s*(.+?)\s*-{3,}", comments[n])
        if m:
            best = m.group(1)
    return best


def _strings(node):
    """The string texts a value holds (a string, a tuple / dict of them), each once."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [s for e in node.elts for s in _strings(e)]
    if isinstance(node, ast.JoinedStr):
        return ["".join(v.value if isinstance(v, ast.Constant) else "{…}" for v in node.values)]
    return []


def _drafted(note: str) -> bool:
    if _DRAFT_RE.search(note):
        return True
    return bool(_VERSION_RE.search(note)) and not _PO_RE.search(note)


_USES = {}


def _uses():
    """{key: [module.function, …]} of every C.<KEY> in src/rag, each file read and parsed once."""
    if _USES:
        return _USES
    for path in sorted(SRC.glob("*.py")):
        if path.name == "interaction_copy.py":
            continue
        text = path.read_text(encoding="utf-8")
        if "C." not in text:
            continue
        spans = sorted(((fn.lineno, fn.end_lineno, fn.name) for fn in ast.parse(text).body
                        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))), key=lambda x: x[0])
        for n, line in enumerate(text.splitlines(), 1):
            for key in re.findall(r"\bC\.([A-Z][A-Z0-9_]+)\b", line):
                fn = next((name for a, b, name in spans if a <= n <= b), "<module>")
                where = f"{path.stem}.{fn}"
                if where not in _USES.setdefault(key, []):
                    _USES[key].append(where)
    return _USES


def _users(key: str):
    """module.function of every use of C.<key> in src/rag."""
    return list(_uses().get(key, []))


_PLACES = {"round 1": "Primo turno", "the questions: one template per family (a family with no template is not asked)":
           "Primo turno, «Da chiarire»", "round 2": "Secondo turno / dopo una risposta", "the answer": "Risposta (parere)",
           "closing and follow-ups": "Chiusura e seguiti"}


def copy_rows():
    source = COPY.read_text(encoding="utf-8")
    comments, inline = _comments(source)
    tree = ast.parse(source)
    starts = {}                 # {line: the key assigned there, "" on a continuation line} of the module's code lines
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            for n in range(node.lineno, node.end_lineno + 1):
                starts[n] = node.targets[0].id if n == node.lineno else ""
    rows = []
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            continue
        key = node.targets[0].id
        if not key.isupper():
            continue
        note = " ".join(x for x in [_above(comments, node.lineno) or _group(comments, starts, node.lineno, key)]
                        + [inline.get(n, "") for n in range(node.lineno, node.end_lineno + 1)] if x)
        place = _PLACES.get(_section(comments, node.lineno), _section(comments, node.lineno))
        where = "; ".join([place] + _users(key))
        if isinstance(node.value, ast.Dict):
            for k, v in zip(node.value.keys, node.value.values):
                label = ast.literal_eval(k) if k is not None else "?"
                own = " ".join(x for x in (_above(comments, k.lineno), inline.get(v.end_lineno, "")) if x)
                if _PO_RE.search(own) or not (_drafted(own) or _drafted(note)):
                    continue
                texts = _strings(v)
                for i, text in enumerate(texts):
                    rows.append((f"{key}[{label!s}]" + (f"#{i + 1}" if len(texts) > 1 else ""), text, where))
            continue
        if _drafted(note):
            texts = _strings(node.value)
            for i, text in enumerate(texts):
                rows.append((key + (f"#{i + 1}" if len(texts) > 1 else ""), text, where))
    return rows


def extra_rows():
    rows = []
    for module, name, where, *keep in EXTRA:
        path = (ROOT / "src" / f"{module}.py") if "/" in module else SRC / f"{module}.py"     # 79.19.38: src/chatbot
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        for node in tree.body:
            target = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                target = node.targets[0].id
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                target = node.name
            if target != name:
                continue
            found = []
            root = node.value if isinstance(node, ast.Assign) else node
            inner = {id(v) for sub in ast.walk(root) if isinstance(sub, ast.JoinedStr) for v in sub.values}
            body = getattr(root, "body", None) or []
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
                inner.add(id(body[0].value))            # the docstring
            for sub in ast.walk(root):
                if not isinstance(sub, (ast.Constant, ast.JoinedStr)) or id(sub) in inner:
                    continue
                for text in _strings(sub):
                    if text in found:
                        continue
                    if keep and not re.search(keep[0], text):
                        continue
                    if isinstance(node, ast.Assign) or (len(text) >= 12 and " " in text
                                                        and re.search(r"[a-zà-ù]{2,}[ :,.']+[a-zà-ù]", text)):
                        found.append(text)
            for i, s in enumerate(found):
                rows.append((f"{module}.{name}" + (f"#{i + 1}" if len(found) > 1 else ""), s, where))
    return rows


def data_rows():
    import json
    rows = []
    for name, where in DATA:
        try:
            data = json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        stem = name.rsplit(".", 1)[0]
        if stem in PRINTED_KEYS:                        # 79.19.40.1: the printed texts, keyed by their path
            for key in PRINTED_KEYS[stem]:
                rows += rendering_rows(data.get(key), f"data/{stem}.{key}", where)
            continue
        if "rendering" in data:                         # v79.15.3: analysis_step -- only its «rendering» texts
            rows += rendering_rows(data["rendering"], f"data/{stem}.rendering", where)
            continue
        if data.get("title"):
            rows.append((f"data/{stem}.title", data["title"], where))
        for fact in data.get("facts") or []:
            text = " ".join(str(fact.get("text") or "").split())
            if text:
                rows.append((f"data/{stem}[{fact.get('id')}]", text + (f" ({fact['ref']})" if fact.get("ref") else ""),
                             where))
        for entry in data.get("entries") or []:          # v62: posture_acts -- per cell its act and its goal
            cell = f"{'|'.join(entry.get('rito') or [])}/{'|'.join(entry.get('role') or [])}/" \
                   f"{'|'.join(entry.get('stage') or [])}"
            for key in ("act", "goal"):
                if entry.get(key):
                    rows.append((f"data/{stem}[{cell}].{key}", entry[key], where))
            for i, line in enumerate(entry.get("subordinate") or [], 1):     # v70: the imputato's subordinate line
                rows.append((f"data/{stem}[{cell}].subordinate.{i}", line, where))
        for concept in data.get("concepts") or []:       # v63: general_concepts -- per concept its articles
            articles = ", ".join(str(a) for a in concept.get("articles") or [])
            if concept.get("name") and articles:
                rows.append((f"data/{stem}[{concept['name']}]", f"artt. {articles} {concept.get('code') or ''}".strip(),
                             where))
        for matter in data.get("matters") or []:         # v75: remedies -- per matter its remedies and eccezioni
            if not isinstance(matter, dict):
                continue
            for kind in ("remedies", "eccezioni"):
                for r in matter.get(kind) or []:
                    rows.append((f"data/{stem}[{matter['id']}].{kind}", f"{r['label']} ({r['articles']})"
                                 + (f" -- richiede: {r['requires']}" if r.get("requires") else ""), where))
        for cls in data.get("classes") or []:             # v74: fact_terms -- per class its acts, each with its forms
            if not isinstance(cls, dict):
                continue
            for i, member in enumerate(cls.get("members") or [], 1):
                rows.append((f"data/{stem}[{cls['id']}].{i}", ", ".join(f["form"] for f in member), where))
        for el in data.get("jurisprudential_elements") or []:     # v79.12.7: penal_lines -- the printed texts
            if isinstance(el, dict) and el.get("element"):
                rows.append((f"data/{stem}.jurisprudential_elements[{el.get('id')}]",
                             f"{el['element']} ({', '.join(el.get('articles') or [])})", where))
        for r in data.get("requalify_elements") or []:
            if isinstance(r, dict):
                for key in ("charge_element", "alternative_element"):
                    if r.get(key):
                        rows.append((f"data/{stem}.requalify_elements[{r.get('id')}].{key}", r[key], where))
        for t in data.get("circumstance_triggers") or []:     # v79.12.7 (item 2): the attenuanti from the facts
            if not isinstance(t, dict):
                continue
            base = f"data/{stem}.circumstance_triggers[{t.get('id')}]"
            rows.append((base, f"{t.get('name')} ({t.get('article')})", where))
            for key in ("point", "condition", "to_verify"):
                if t.get(key):
                    rows.append((f"{base}.{key}", t[key], where))
            for st in t.get("steps") or []:
                if isinstance(st, dict) and st.get("name"):
                    rows.append((f"{base}.steps", st["name"], where))
        if "jurisprudential_elements" in data:
            continue
        if data.get("accusatory"):
            rows.append((f"data/{stem}.accusatory", ", ".join(data["accusatory"]), where))
        if "matters" in data or "classes" in data:
            continue
        if isinstance(data.get("codes"), dict):          # 79.19.40.35 (part 5): stage_by_unit -- a unit's stage
            for code, units in data["codes"].items():
                for u in units if isinstance(units, list) else []:
                    rows.append((f"data/{stem}[{code}/{u.get('unit')}]",
                                 f"artt. {u.get('from')}-{u.get('to')} {code}: {u.get('stage')}", where))
            for i, pattern in enumerate(data.get("general_passage") or [], 1):
                rows.append((f"data/{stem}.general_passage.{i}", str(pattern), where))
            if data.get("title_start"):
                rows.append((f"data/{stem}.title_start", str(data["title_start"]), where))
            continue
        if stem == "act_choice":                         # 79.19.40.56: each row's act and remedy, the labels
            for r in data.get("rows") or []:
                rem = r.get("remedy") or {}
                rows.append((f"data/{stem}[{r.get('id')}].act", str(r.get("act") or ""), where))
                rows.append((f"data/{stem}[{r.get('id')}].remedy",
                             f"{rem.get('label')} ({', '.join(rem.get('articles') or [])})", where))
            for key in ("clients", "stages"):
                rows += [(f"data/{stem}.{key}[{k}]", str(v), where) for k, v in (data.get(key) or {}).items()]
            continue
        if stem == "distinction_note_facts":             # 79.19.40.35.1: each note's required facts
            for nid, entry in (data.get("notes") or {}).items():
                for i, fact in enumerate((entry or {}).get("facts") or [], 1):
                    rows.append((f"data/{stem}[{nid}].F{i}", str(fact), where))
            continue
        if "no_counsel_roles" in data:                    # 79.19.40.35 (part 8f): the roles with no lawyer of their own
            for key in ("no_counsel_roles", "lawyer_roles", "lawyer_names"):     # 79.19.40.36 (3d): the lawyers too
                rows += [(f"data/{stem}.{key}.{i}", str(p), where) for i, p in enumerate(data.get(key) or [], 1)]
            continue
        if "schema" in data and "rows" in data:            # 79.19.40.35 (part 6): article_succession -- its rows
            for r in data.get("rows") or []:
                rows.append((f"data/{stem}[{(r.get('old') or {}).get('article')} -> "
                             f"{(r.get('new') or {}).get('article')}]", json.dumps(r, ensure_ascii=False), where))
            if not data.get("rows"):
                rows.append((f"data/{stem}.rows", "(nessuna riga: lo schema soltanto)", where))
            continue
        if stem == "request_kinds":                      # 79.19.40.37: the request's rules, each pattern a row
            for key, value in data.items():
                if key.startswith("_") or key == "status":
                    continue
                if isinstance(value, dict):
                    for kind, pats in value.items():
                        if kind.startswith("_"):         # 79.19.40.39: a block's own note is no pattern
                            continue
                        rows += [(f"data/{stem}.{key}.{kind}.{i}", str(p), where)
                                 for i, p in enumerate(pats if isinstance(pats, list) else [pats], 1)]
                elif isinstance(value, list):
                    rows += [(f"data/{stem}.{key}.{i}", str(p), where) for i, p in enumerate(value, 1)]
                else:
                    rows.append((f"data/{stem}.{key}", str(value), where))
            continue
        if stem == "request_recipes":                    # 79.19.40.37: a row per kind of request
            for r in data.get("rows") or []:
                given = f"/{','.join(r['given'])}" if r.get("given") else ""
                given += f"+{','.join(r['also'])}" if r.get("also") else ""     # 79.19.40.38 (4a): a row with also
                rows.append((f"data/{stem}[{r.get('asked')}{given}]",
                             f"via {r.get('route')}, forma {r.get('form')}"
                             + (f", deliverable {r['deliverable']}" if r.get("deliverable") else "")
                             + (f" -- {r['out']}" if r.get("out") else ""), where))
            continue
        if stem == "act_skeleton":                       # 79.19.40.37: the act's sections and the grounds' headings
            for sec in data.get("sections") or []:
                rows.append((f"data/{stem}[{sec.get('id')}]", f"## {sec.get('title')}: {sec.get('holds')}", where))
            for key in ("grounds_headings", "conclusions_headings", "closing_lines"):     # 79.19.40.39 (part 2e)
                rows += [(f"data/{stem}.{key}.{i}", str(p), where) for i, p in enumerate(data.get(key) or [], 1)]
            continue
        if stem == "act_by_stage":                       # 79.19.40.37: the supplied table, a row per act
            for i, r in enumerate(data.get("rows") or []):
                stage = ",".join(r["stage"]) if isinstance(r.get("stage"), list) else str(r.get("stage"))
                when = f" se: {', '.join(r['when_any'])}" if r.get("when_any") else ""
                for a in r.get("acts") or []:
                    rows.append((f"data/{stem}[{i}:{r.get('rito')}/{r.get('role')}/{stage}]",
                                 f"{a.get('name')} ({a.get('article')}): {a.get('why')}{when}", where))
            continue
        if "sections" in data:                           # v70: lawyer_method -- his method's texts, all of them
            rows += method_rows(data, stem, where)
            continue
        for family, stages in data.items():              # v62: stage_procedure -- per family and stage its blocks
            if family.startswith("_") or not isinstance(stages, dict):
                continue
            for stage, blocks in stages.items():
                for block in blocks if isinstance(blocks, list) else []:
                    roles = f" ({', '.join(block['roles'])})" if block.get("roles") else ""
                    base = f"data/{stem}[{family}/{stage}/{block.get('title')}{roles}]"
                    rows.append((f"{base}.title", block.get("title") or "", where))
                    for i, line in enumerate(block.get("lines") or [], 1):
                        rows.append((f"{base}.{i}", line, where))
                    for key in ("date_flag", "date_line"):
                        if block.get(key):
                            rows.append((f"{base}.{key}", block[key], where))
                    when = block.get("when") if isinstance(block.get("when"), dict) else {}
                    if when.get("_about"):                  # 79.19.40.36 (3a): the condition a block is printed on
                        rows.append((f"{base}.when", when["_about"], where))
                    for i, pattern in enumerate(when.get("stated") or [], 1):
                        rows.append((f"{base}.when.stated.{i}", pattern, where))
    return rows


def rendering_rows(node, key, where):
    """v79.15.3: data/analysis_step.json «rendering» -- every text, keyed by its path («….tesi.difesa.da_provare»); a
    «_doc» left out."""
    if isinstance(node, dict):
        return [row for k, v in node.items() if not str(k).startswith("_")
                for row in rendering_rows(v, f"{key}.{k}", where)]
    return [(key, str(node), where)] if isinstance(node, str) else []


def method_rows(data, stem, where):
    """v70: data/lawyer_method.json -- Code's drafted tables only: the reforms, the litisconsorzio lines, the
    stragiudiziale options, the circumstances and their elements, the riti alternativi (the lawyer's own texts in the
    file are his, not drafts)."""
    rows = [(f"data/{stem}.reforms[{r['id']}]", f"{r['name']}, dal {r['from']}: {r['note']}", where)
             for r in data.get("reforms") or []]
    rows += [(f"data/{stem}.litisconsorzio[{m['matter']}]", m["line"], where) for m in data.get("litisconsorzio") or []]
    rows += [(f"data/{stem}.stragiudiziale[{k}]", v, where) for k, v in (data.get("stragiudiziale") or {}).items()]
    for c in data.get("circumstances") or []:
        rows.append((f"data/{stem}.circumstances[{c['label']}]", f"{c['kind']}: {c['name']}", where))
        rows += [(f"data/{stem}.circumstances[{c['label']}].{i}", e, where) for i, e in enumerate(c.get("elements") or [], 1)]
    rows += [(f"data/{stem}.riti_alternativi[{r['id']}]", r["line"], where) for r in data.get("riti_alternativi") or []]
    for r in data.get("riti_alternativi") or []:           # v79.10.3 (C1): a listed offence's line, the pena unknown
        rows += [(f"data/{stem}.riti_alternativi[{r['id']}].{k}", r[k], where)       # v79.10.7: the possible lines
                 for k in ("listed_line", "to_verify", "possible_line", "possible_pecuniary_line", "provisional",
                           "computed_line")                                  # v79.12.7 (item 6)
                 if r.get(k)]
        ev = r.get("excluded_by_event") or {}               # 79.19.40.35 (part 8g): the exclusion by the event
        if ev:
            rows.append((f"data/{stem}.riti_alternativi[{r['id']}].excluded_by_event",
                         f"artt. {', '.join(ev.get('offences') or [])} c.p.: {ev.get('event')} ({ev.get('source')}) "
                         f"-- {ev.get('note') or ''}".strip(" -"), where))
    return rows


# 79.19.40.26 (part 2): the texts the lawyer approved -- data/copy_approved.json {key: text as approved}; a row is
# «approvato» while its text is the approved one, «approvato, poi cambiato» when it differs, else «bozza»
APPROVED_FILE = ROOT / "data" / "copy_approved.json"


def approved() -> dict:
    import json
    try:
        data = json.loads(APPROVED_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(e["key"]): e for e in data.get("approved") or [] if isinstance(e, dict) and e.get("key")}


def status_of(key: str, text: str, table: dict) -> str:
    entry = table.get(key)
    if not entry:
        return "bozza"
    when = str(entry.get("date") or "")
    by = str(entry.get("by") or "avvocato")
    return f"approvato ({by}, {when})" if entry.get("text") == text else f"approvato ({by}, {when}), poi cambiato: da rivedere"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", "↵ ")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=str(ROOT / "docs" / "copy_review.md"))
    args = parser.parse_args(argv)
    rows = copy_rows() + extra_rows() + data_rows()
    table = approved()
    lines = ["# Copy review: the strings Code drafted for the interactive flow", "",
             "Generated by `scripts/copy_export.py` (re-run after any copy change). One row per user-facing Italian "
             "string Code drafted since the interactive flow began (v55 on): the copy file's own entries "
             "(`src/rag/interaction_copy.py`, edit there), the few written elsewhere (key `module.function`) and the "
             "closed lists kept as data (key `data/<file>`, edit the file). "
             "`{…}` marks a slot the code fills. Which strings are Code's is read from the copy file's comments: an "
             "entry tagged «my draft», or with a version after the PO's v54 texts (v55 on) and no «PO», is listed; an "
             "untagged entry is taken as the PO's v54 text and left out.", "",
             "79.19.40.26: «stato» -- «approvato» for a text the lawyer approved as it stands (data/copy_approved.json), "
             "else «bozza».", "",
             f"{len(rows)} strings; {sum(1 for k, t, _ in rows if (table.get(k) or {}).get('text') == t)} "
             "approved.", "",
             "| key | text | where it appears | stato |", "|---|---|---|---|"]
    lines += [f"| `{k}` | {_cell(t)} | {_cell(w)} | {status_of(k, t, table)} |" for k, t, w in rows]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} strings; {out}")


if __name__ == "__main__":
    sys.exit(main())
