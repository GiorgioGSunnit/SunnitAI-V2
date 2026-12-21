"""INTERACTIVE_FLOW: every text the interactive rounds show, in one place, for the PO to edit without touching the logic.

Rules for editing:
  - each value is a Python string; {slot} marks are filled from the computed facts (the slots each template takes are
    listed beside it) -- keep them;
  - a sentence of a template whose slot cannot be filled is left out (fill_parts), the rest is shown as written; a
    single-line template whose slot cannot be filled is not shown at all (fill);
  - nothing here is rephrased by a model: what is written here is what the user reads;
  - a question family (QUESTIONS) with no template is never asked; an objection (OBJECTIONS, OBJECTIONS_BY_QUESTION)
    or a condition (CONDITIONS) with no template is never written. Deleting an entry switches it off.
v54: the PO's texts (8 Nov), verbatim; the slot names are the code's.
"""

import re
import string
from typing import Any, Optional

# --- round 1 ----------------------------------------------------------------------------------------------------------
ROUND1_OPENING = ("Ho letto il caso di {client}. Prima di scrivere il parere, vorrei concordare con te su cosa concentrarlo "
                  "e chiarire alcuni punti che il testo non dice.")            # client
TOPICS_TITLE = "**Argomenti individuati**"
# v60: the question the user's message asks (interactive_flow.apply_stated), with a topic matching it (listed first) or none
ANGLE_STATED_CHOSEN = ("Mi chiedi: «{angle}». L'argomento che vi risponde è il primo della lista: se mi chiedi il parere, "
                       "parto da lì.")                                         # angle
ANGLE_STATED = "Mi chiedi: «{angle}». Ne terrò conto nel parere."                                             # angle
TOPIC_LINE = "{n}. **{title}** (artt. {articles}) — {decides}."              # n, title, articles, decides
TOPIC_LINE_SHORT = "{n}. **{title}** (artt. {articles})."                    # the same, when nothing says what it decides
TOPIC_POINT = " Da chiarire: {point}."                                       # point: added when there is one
# v60 (A, B, my draft): the first read's hypotheses under the topic that anchors them; those no topic anchors
HYPOTHESIS_LINE = "   - linea {line}: {claim}"                               # line (principale, subordinata, controparte), claim
HYPOTHESIS_LINE_PARTY = "   - linea {line} per {party}: {claim}"             # v60e (my draft): the client still open
UNANCHORED_TITLE = "**Ipotesi da verificare** (nessuna norma trovata le sostiene ancora)"   # v60 (B, my draft)
UNANCHORED_LINE = "- {claim}"                                                # v60 (B, my draft): claim
# v55 (my draft, pending PO review): what a topic of a rule to verify decides -- never written as a fixed conclusion
DECIDES_TO_VERIFY = "da verificare: {decides}"                               # decides
NO_TOPICS = "Nessun argomento individuato con sicurezza: descrivi l'angolo che ti interessa."
OTHER_PROFILES_TITLE = "**Altri profili** (non trattati, salvo che tu lo chieda)"
OTHER_PROFILE_LINE = "- {capo} (artt. {articles})"                          # capo (the anchors' Capo), articles
OTHER_PROFILE_LINE_TITLE = "- {title} (artt. {articles})"                   # title, articles: no Capo read
FACTS_INTRO = "Ecco i fatti e i termini che ho ricavato dal caso:"
# the events, as sentences in chronological order, joined by "; " and closed by "."
EVENT_IN = "nel {date} {what}"                                               # date (a year, a month), what
EVENT_ON = "il {date} {what}"                                                # date (a day), what
EVENT_START = "all'inizio del {year} {what}"                                 # year, what: an event dated «inizio del»
# the computed terms, one sentence each: by term (usucapione: every usucapione term) and status; a term with no entry
# keeps its computed line (TERM_LINE)
TERM_TEXTS = {
    ("possessoria", "DECORSO"): "L'azione possessoria è ormai preclusa (termine annuale dal {year}).",          # year
    ("non_uso_servitu", "NON DECORSO"): "L'estinzione per non uso non è maturata (scadrebbe nel {year}).",      # year
    ("usucapione", "DA VERIFICARE"): "L'usucapione va verificata: il caso non dice da quando dura il possesso.",
    ("usucapione", "INCERTO"): "L'usucapione va verificata: il caso non dice da quando dura il possesso.",
    ("usucapione", "NON VERIFICABILE"): "L'usucapione va verificata: il caso non dice da quando dura il possesso.",
}
TERM_LINE = "{text}"                                                         # text: a term with no TERM_TEXTS entry
PARTIES_LINE = "Parti: {parties}."                                           # parties
PARTY = "{name} ({role})"                                                    # name, role
PARTY_NO_ROLE = "{name}"                                                     # name
PARTY_CLIENT = "{party} — cliente"                                           # party
FORMER_OWNER = {"o": "ex proprietario", "a": "ex proprietaria"}             # v56 (my draft): a party who sold
NO_FACTS = "Nessun fatto estratto."
QUESTIONS_TITLE = "**Da chiarire**"
QUESTION_LINE = "{n}. {text}"                                                # n, text
QUESTION_FROM_READ = "Il caso non dice {point}: puoi precisarlo?"            # v60c (my draft): point, the first read's
QUESTION_REF = "{short} (domanda {n})"                                       # short, n: a question named in a topic line
# v60 (H): what the user can do, in plain words -- never a string to type
INSTRUCTION = ("Puoi dirmi su quale argomento concentrarmi, anche descrivendolo con parole tue, rispondere alle domande che "
               "puoi, aggiungere o correggere un fatto, oppure chiedermi subito il parere: in quel caso parto dal primo "
               "argomento.")

# --- the questions: one template per family (a family with no template is not asked) -------------------------------
QUESTIONS = {
    # possession.since of the client's side; who (the client), what (the way, with its article), land (with its article)
    "possesso_inizio": ("Per valutare l'usucapione: da quando {who} o i suoi danti causa usano {what} per raggiungere "
                        "{land}? Il caso non indica l'anno in cui è iniziato."),
    # works_or_signs.visible / before_separation; work (the works, as the facts name them)
    "opera_separazione": ("Per la destinazione del padre di famiglia: quando i fondi furono separati, esistevano già opere "
                          "visibili e permanenti ({work}) destinate al passaggio?"),
    # property_history.ended_by and its year; owner (the original owner)
    "atto_separazione": ("Con quale atto e in quale anno {owner} ha separato i fondi? Da questo dipende anche se il passaggio "
                         "coattivo sarebbe dovuto senza indennità (art. 1054 c.c.)."),
    # access.landlocked of the client's land (a «sì» is an access: not landlocked); client
    "accesso_alternativo": "Il fondo di {client} ha un altro accesso alla via pubblica, anche se scomodo o insufficiente?",
    # the date of the notice a contract term runs from or is interrupted by; counterparty
    "data_messa_in_mora": "In quale data {counterparty} è stata messa in mora o ha ricevuto la contestazione?",
    # the date of the fact a prescription or querela term runs from
    "data_fatto": "Quando è avvenuto il fatto? Serve per i termini di prescrizione e di querela.",
    # v59 (my draft): the same question where no topic is criminal -- no querela
    "data_fatto_civile": "Quando è avvenuto il fatto? Serve per il termine di prescrizione.",
    # v55, the PO's text: the act's notification, while a TAR term is open
    "atto_notifica": ("In quale data è stato notificato (o pubblicato) il provvedimento che intendi impugnare? Da questa "
                      "data decorre il termine per il ricorso al TAR."),
    # v57 (my draft): the judgment's date, for the ottemperanza's ten years (art. 114, co. 1, c.p.a.)
    "data_giudicato": ("In quale data la sentenza è passata in giudicato? Da questa data decorrono i dieci anni per "
                       "l'azione di ottemperanza (art. 114, co. 1, c.p.a.)."),
    # v57 (my draft): two parties could be the client and the case does not say which (fact_signals.one_client)
    "parte_assistita": "Chi assisti in questo caso: {names}?",
    # v56 (my drafts, pending PO review): art. 52 co. 2 c.p.'s requisites, for a legittima difesa topic (topic_tables)
    "arma_detenuta": "L'arma (o il mezzo) usata per difendersi era legittimamente detenuta da {client}?",
    "desistenza": "Al momento della reazione l'aggressore aveva desistito (si era fermato o stava fuggendo)?",
    "pericolo_aggressione": "Al momento della reazione c'era ancora un pericolo concreto di aggressione per {client} o per altri?",
    # v56 (my draft): the act eluding a judgment, for an ottemperanza topic -- art. 31 co. 4 c.p.a.'s 180 days
    "data_atto_elusivo": ("In quale data è stato adottato o comunicato il provvedimento che ritieni in contrasto con la "
                          "sentenza? Da questa data decorrono i 180 giorni per farne valere la nullità (art. 31, co. 4, "
                          "c.p.a.)."),
    # v55 (my draft, pending PO review): the cautionary order's execution, for a misure cautelari topic (topic_tables)
    "data_misura": ("In quale data è stata eseguita o notificata l'ordinanza cautelare? Da questa data decorrono i dieci "
                    "giorni per la richiesta di riesame (art. 309 c.p.p.)."),
}
CLIENT_JOIN = " o "                                                          # v57: the possible clients
LIST_COMMA = ", "
DEFENDER = "chi si è difeso"                                                 # the client slot when no name is known
# how a topic's «da chiarire» point names an open question
QUESTION_SHORT = {
    "possesso_inizio": "inizio del possesso",
    "opera_separazione": "opere visibili alla separazione dei fondi",
    "atto_separazione": "atto e anno della separazione dei fondi",
    "accesso_alternativo": "altro accesso alla via pubblica",
    "data_messa_in_mora": "data della messa in mora",
    "data_fatto": "data del fatto",
    "atto_notifica": "data di notifica del provvedimento",
    "parte_assistita": "parte assistita",
    "data_giudicato": "data del giudicato",
    "data_misura": "data dell'ordinanza cautelare",
    "arma_detenuta": "arma legittimamente detenuta",
    "desistenza": "desistenza dell'aggressore",
    "pericolo_aggressione": "pericolo di aggressione",
    "data_atto_elusivo": "data del provvedimento elusivo",
}

# --- round 2 ----------------------------------------------------------------------------------------------------------
ROUND2 = ("Riassumo come imposterò il parere. Tratterò: {topics}. Fatti su cui mi baso: {facts}. Resta da chiarire: "
          "{points}; dove non abbiamo la risposta, lo segnalerò come punto da provare. Parti da convenire: {parties}. "
          "Va bene così, o vuoi correggere qualcosa?")                       # topics, facts, points, parties
CONFIRM_LINE = "Va bene così, o vuoi correggere qualcosa?"
LIST_JOIN = "; "

# the changes a reply makes, as the round-2 facts list them
CHANGE_LINE = "{text}"                                                       # text
CHANGE_RULE_ON = "{rule}: ora applicabile"                                   # rule (its institution)
CHANGE_RULE_OFF = "{rule}: non più applicabile"                              # rule
CHANGE_RULE_TEXT = "{rule}: conclusione aggiornata"                          # rule
CHANGE_TERM = "{term}: ora {after} (prima {before})"                          # v60e: no arrows; term, before, after
CHANGE_PROCEDURAL = "profili processuali ricalcolati"
CHANGE_PARTY_ADDED = "parte aggiunta: {name}"                                # name
CHANGE_PARTY_ROLE = "{name}: ora {after} (prima {before})"                       # name, before, after
CHANGE_DATE = "data di «{what}»: ora {after} (prima {before})"                         # what, before, after
CHANGE_EVENT_ADDED = "evento aggiunto: {date} — {what}"                      # date, what
CHANGE_CLIENT = "parte assistita: {name}"                                    # v60d (my draft): name
ADDITION_ANSWER = "{question} {answer}"                                      # question, answer: a precisazione
# v60e (my draft): after a reply that answers questions, the restatement -- two sentences (the client; what was answered,
# in the answers' words), then what comes next; never the questions' text, arrows or repeats
RESTATE_CLIENT = "Imposto il parere per {client}."                             # client
RESTATE_NO_CLIENT = "Il parere esaminerà la posizione delle parti, senza assumerne una."
RESTATE_ANSWERS = "Tengo conto di quanto mi hai precisato: {items}."            # items
RESTATE_ITEM = "{point}: {answer}"                                             # point (the question's short label), answer
# v60h (8, my draft): a yes/no answer restated as the fact it settles -- (sì, no) -- by question family; a first read's
# question restates its own point as a statement (interactive_flow.stated_fact)
RESTATE_YES_NO = {
    "opera_separazione": ("alla separazione dei fondi esistevano già opere visibili e permanenti destinate al passaggio",
                          "alla separazione dei fondi non esistevano opere visibili e permanenti destinate al passaggio"),
    "accesso_alternativo": ("il fondo ha un altro accesso alla via pubblica",
                            "il fondo non ha altro accesso alla via pubblica"),
    "arma_detenuta": ("l'arma era legittimamente detenuta", "l'arma non era legittimamente detenuta"),
    "desistenza": ("al momento della reazione l'aggressore aveva desistito",
                   "al momento della reazione l'aggressore non aveva desistito"),
    "pericolo_aggressione": ("al momento della reazione c'era ancora un pericolo concreto di aggressione",
                             "al momento della reazione non c'era più un pericolo concreto di aggressione"),
}
RESTATE_NEXT_TOPICS = "Tratterò: {topics}. Va bene così, o vuoi correggere qualcosa?"     # topics
RESTATE_NEXT_ANSWERED = "Vuoi che riscriva la risposta su «{titles}» tenendone conto?"     # titles

# --- the answer -------------------------------------------------------------------------------------------------------
# the requisites' statuses, from the fact fields (never the writer's)
STATUS_PROVATO = "provato"
STATUS_DA_PROVARE = "da provare"
STATUS_NON_RISULTA = "non risulta"
# §2 «Norme applicate ai fatti»: one heading per article, its commi's status lines, then the writer's application
NORM_HEADING_RUBRICA = "**Art. {number} {code} — {rubrica}**"                # number, code, rubrica
NORM_HEADING = "**Art. {number} {code}**"                                    # number, code
COMMA_LABEL = "co. {k}"                                                      # k
COMMA_LABEL_ONLY = "testo"
REQUISITE_LINE = "- {comma}, requisito «{requisite}»: {status}."             # comma, requisite, status
COMMA_LINE = "- {comma}: {status}."                                          # comma, status: a comma with no requisite
# the procedural section's mediation paragraph
# v58 (the PO's words): the planned articles §2 does not treat -- no text read, or nothing to say on the facts
OTHER_NORMS_LINE = "Altre norme del tema non trattate: {articles}."              # articles
OTHER_NORMS_ITEM = "art. {number} {code}"                                      # number, code
OTHER_NORMS_JOIN = ", "
# v60d (my draft): a §2 block whose gloss says the article does not apply, one item in one line
NOT_APPLICABLE_LINE = "Norme considerate e non applicabili: {articles}."         # articles
NOT_APPLICABLE_ITEM = "art. {number} {code}"                                     # number, code
# v60i (1, my draft): with the record, each article of the two closing lines with its reason
NORM_ITEM_REASON = "art. {number} {code} ({reason})"                             # v60i (1, my draft): number, code, reason
LINE_REASON_NOT_RESULTING = "non risulta «{element}»"                           # v60i (1, my draft): element
LINE_REASON_NOT_RESULTING_ANY = "un suo requisito non risulta"                  # v60i (1, my draft)
# v60r (1, my draft, single shot): §2's one status sentence per article -- the requisites' rows go to the response's
# article citations, never into the body
ARTICLE_STATUS = "Esito sui fatti del caso: {verdict} (requisiti provati: {proved} su {total})."   # verdict, proved, total
# v79.14.1 (item 8, my draft): under the lawyer's method (LAWYER_METHOD) every prose path -- the step-aside too --
# prints the verdict alone, never the «requisiti provati N su M» count
ARTICLE_STATUS_VERDICT = "Esito sui fatti del caso: {verdict}."                    # verdict
# v62 (my draft): a threat article's status sentence, from the defence -- the charge or the claim against the client
THREAT_STATUS = "Per la difesa: {items}."                                          # items, THREAT_ITEMS_JOIN
THREAT_ITEMS_JOIN = "; "
THREAT_CONTEST = "elemento da contestare: «{element}»"                             # element: its own text
THREAT_UNPROVEN = {"penale": "elemento non provato dall'accusa: «{element}»",      # v62 (my draft)
                   "civile": "elemento non provato dalla controparte: «{element}»"}
THREAT_EXCLUDED = "elemento escluso dai fatti del caso: «{element}»"               # v62 (my draft)
LINE_REASON_NO_SUPPORT = "nessun fatto del caso a sostegno"                     # v60i (1, my draft)
LINE_REASON_NO_TEXT = "testo non letto"                                         # v60i (1, my draft)
LINE_REASON_SANCTION = "sanzione di una norma non trattata"                     # v60i (1, my draft)
LINE_REASON_NOT_WRITTEN = "nessuna applicazione scritta"                        # v60i (1, my draft)
# v60h (6, my draft): a sanction article, one line under the obligation article it sanctions (never a block of its own)
SANCTION_LINE_RUBRICA = "- Sanzione: art. {number} {code} — {rubrica}."           # number, code, rubrica
SANCTION_LINE = "- Sanzione: art. {number} {code}."                              # v60h (6, my draft): number, code
MEDIATION = ("Mediazione obbligatoria (art. 5 d.lgs. 28/2010): il suo mancato esperimento comporta l'improcedibilità "
             "della domanda.")
# v60 (C): §4 «Procedibilità e competenza», one line per offence from the article's own text (procedural_facts) -- the
# generic «procedibile d'ufficio; competenza: tribunale» is never written; a part with no fact is left out
PROCEDURE_HEAD = "{name} (art. {number} c.p.)"                               # name (the rubrica), number
PROCEDURE_HEAD_LAW = "{name} (art. {number})"     # 79.19.40.42 (3b): an article of a law, with its law («bozza»)
PROCEDURE_PROCEDIBILITA = "procedibile {text}"                               # text
PROCEDURE_QUERELA = "querela entro {term}, {remissione}"                     # term, remissione
PROCEDURE_COMPETENZA = "competenza: {text}"                                  # text
PROCEDURE_PENA = "pena: {text}"                                              # text
PROCEDURE_JOIN = "; "
# v60h (1, my draft): a querela offence's d'ufficio conditions, each with its record status, and the line's verdict
PROCEDURE_CONDITIONAL = "procedibile a querela della persona offesa ({comma}); d'ufficio {conditions}"   # comma, conditions
PROCEDURE_CONDITION = "{condition} ({where})"                    # v60h (1, my draft): condition, where (comma: status)
PROCEDURE_CONDITION_JOIN = "; oppure "                                      # v60h (1, my draft)
PROCEDURE_VERDICT = " — esito: {verdict}"                                    # v60h (1, my draft): verdict
PROCEDURE_VERDICTS = {"provato": "procedibile d'ufficio (condizione provata)",           # v60h (1, my draft)
                      "non risulta": "procedibile a querela (nessuna condizione d'ufficio risulta)",
                      "da provare": "a querela, d'ufficio se una condizione è provata"}
PROCEDURE_UNKNOWN = "procedibilità e competenza da verificare (non lette dal testo dell'articolo)"
PROCEDURE_FIXED = "Quanto ai profili processuali: {text}."                   # text: a writer sentence contradicting them
# v79.19.37 (A, lever 2): no d'ufficio condition proved by a named circumstance -- what the block says (my draft, the
# brief's words); the prescription by code (procedural_facts.prescription)
PROCEDURE_TO_VERIFY = "procedibile a querela della persona offesa ({comma}); d'ufficio solo se {conditions}: da verificare"
PROCEDURE_PRESCRIZIONE = "prescrizione: {text}"
SECTION_TITLES = ("Risposta e strategia", "Norme applicate ai fatti", "Obiezioni e repliche", "Profili processuali",
                  "Conclusioni")
OTHER_PROFILES_SECTION = "Altri profili"
OTHER_PROFILES_BODY = ("Per le norme seguenti i fatti accertati non provano ancora alcun requisito ({articles}): restano "
                       "profili da sviluppare se le prove li confermeranno.")   # articles
OTHER_PROFILES_ITEM = "- {sentence}"                                         # sentence
TERM_FIXED = "Quanto al termine: {text}."                                    # text: a computed term's own line

# the objections' titles (each paragraph of «Obiezioni e repliche» opens with one, in bold)
OBJECTIONS = {
    "tolleranza": "La controparte potrà obiettare che il passaggio avveniva per mera tolleranza.",
    "ritardo": "La controparte potrà obiettare che il ritardo nell'agire dimostra l'abbandono del diritto.",
    "cortili_giardini": ("La controparte potrà obiettare che il passaggio inciderebbe su cortili o giardini esenti "
                         "(art. 1051 c.c.)."),
}
# the objection an open question raises, by its family
OBJECTIONS_BY_QUESTION = {
    "possesso_inizio": "La controparte potrà obiettare che non è provato quando è iniziato il possesso.",
    "opera_separazione": "La controparte potrà obiettare che le opere non erano visibili al momento della separazione.",
}
OBJECTION_TITLE = "**{n}) {text}**"                                          # n, text

# a requisite «da provare»: the words that open every sentence relying on it, by family
CONDITIONS = {
    "atto_separazione": "Se l'interclusione deriva dall'atto di separazione, ",
    "opera_separazione": "Se le opere risultano esistenti alla separazione, ",
    "possesso_inizio": "Se il possesso ventennale risulta compiuto, ",
}
CONDITIONS_JOIN = " e "
# v56 (my draft, pending PO review): a round-1 question left unanswered, for the writer and in the answer
UNKNOWN_TITLE = "FATTI NON NOTI (domande del primo turno senza risposta)"
UNKNOWN_LINE = "- {point}: non noto ({question})"                            # point, question
UNKNOWN_RULE = "Non affermarli e non dedurli: dove servono, scrivi che vanno verificati."
UNKNOWN_MARK = " (da verificare: {point})"                                  # point: the questions' short labels

# v60 (D, my draft): the client neither stated nor answered when the answer is asked for
CLIENT_ASSUMED = ("Non mi hai indicato chi assisti: imposto il parere per {name} ({role}), la parte che il caso indica "
                  "come destinataria dell'azione. Se assisti un'altra parte, dimmelo e lo riscrivo.")   # name, role
ROLE_READING = "Il quesito non indica la posizione del cliente: il parere la legge come {role}, perché {why}."   # v79.6
CLIENT_DERIVED = "Il quesito non indica chi assisti: il parere è impostato per la parte {role}, come si ricava dal caso."   # v79
# v79.19.0 (item 4, the brief's line): the frame deduced the client's side from the facts -- said, no stop, no question
# 79.19.40.43 (part 2): the frame read no client, the posture settled a role -- the side the opinion is written for
CLIENT_SIDE_ONLY = "Il parere è scritto per la parte {parte}: dimmi il nome di chi assisti, se vuoi che compaia."   # «bozza»
CLIENT_DEDUCED = "Il parere è impostato per {parte}, dedotto dai fatti: dimmi se assisti un'altra parte."   # parte
CLIENT_UNKNOWN = ("Non mi hai indicato chi assisti e il caso non lo fa capire: il parere esamina la posizione delle parti "
                  "senza assumerne una. Dimmi chi assisti e lo riscrivo dal suo punto di vista.")
# v79.14.0 (my draft): the case frame reads the client but no role (a verified «sconosciuto»): the honesty line, neither
# side's wording
ROLE_UNKNOWN_CLIENT = ("Il quesito non indica la posizione di {client} nella vicenda: il parere esamina la posizione "
                       "delle parti senza assumerne una. Dimmi in quale veste assisti {client} e lo riscrivo dal suo "
                       "punto di vista.")                                     # client

# --- closing and follow-ups -------------------------------------------------------------------------------------------
CLOSING = ("Se vuoi, posso approfondire anche: {topics}. Puoi anche darmi un fatto nuovo, e aggiorno il parere, o "
           "chiedermi il documento.")                                        # topics
CLOSING_TOPIC = "{n}. {title}"                                               # n, title
NEW_FACT = "Ho aggiornato i fatti:\n{changes}\n\nVuoi che riscriva la risposta su «{titles}» tenendone conto?"  # changes, titles
NEW_FACT_NONE = "precisazione acquisita"
UNCLEAR = "Non sono sicuro di aver capito. {next}"                         # next: the CLARIFY_* question
# --- v60k: single shot (CASE_FIRST_SINGLE_SHOT): one message in, one parere out ------------------------------------------
# the client assumed from the case: the parere's first line (v60k, the PO's words)
SINGLE_SHOT_CLIENT = "Il parere è reso nell'interesse di {client}; se assisti un'altra parte, dimmelo."      # client
# v60r (5, my draft): the same with the party's label from the frame (penale: indagato / querelato; civile: convenuto)
SINGLE_SHOT_CLIENT_ROLE = ("Il parere è reso nell'interesse di {client} ({role}); se assisti un'altra parte, "
                           "dimmelo.")                                                                  # client, role
# v60s (7, my drafts): the single-shot first line when the client is known (stated, answered or named by the facts) --
# with its label when it is the party the action is directed at, else with the counterparty's
SINGLE_SHOT_CLIENT_KNOWN = "Il parere è reso nell'interesse di {client}."                                   # client
SINGLE_SHOT_CLIENT_KNOWN_ROLE = "Il parere è reso nell'interesse di {client} ({role})."                     # client, role
SINGLE_SHOT_CLIENT_COUNTERPARTY = "Il parere è reso nell'interesse di {client}; controparte: {party} ({role})."
# v60s (4, my draft): an article §1 or §4 names that is neither «applicabile» nor «da provare» with a proven element
TO_EVALUATE_MARK = " (da valutare: {articles})"                                                              # articles
TO_EVALUATE_ITEM = "art. {number} {code}"                                                                    # number, code
# v60r (5): the label of the party the action is directed at, by the frame's area -- penale (querelato when the case
# speaks of a querela), civile
FRAME_PARTY_LABELS = {"penale": "indagato", "penale_querela": "querelato", "civile": "convenuto"}
# a fact the case does not state, where it counts -- §2 status lines, the writer's sections (v60k, the PO's words)
OPEN_POINT = "da verificare: il caso non dice {fact}"                                                       # fact
OPEN_POINTS_TITLE = "Punti da precisare"                                     # v60k, the PO's words
# a legal characterisation the case leaves open: never a point, the parere's own job -- §2's status line (v60l, the PO's
# words)
QUALIFIED_STATUS = "da verificare"
# v60p (my draft): §4's trascrizione line when only the parere's own analysis names its domanda -- the fact that settles
# it, after «da verificare: il caso non dice» (OPEN_POINT)
TRASCRIZIONE_FACT = "quale domanda dell'art. 2653 c.c. si propone sull'immobile (rivendicazione o accertamento di un diritto reale)"
# v60l (my drafts): the writer's block of the legal characterisations the parere itself has to settle, single shot
QUALIFICATIONS_WRITER_TITLE = "QUALIFICAZIONI CHE SPETTANO AL PARERE (non sono fatti da chiedere al cliente)"
QUALIFICATIONS_WRITER_RULE = ("Valutale tu, nelle norme applicate ai fatti, argomentando dai fatti del caso; dove non "
                              "bastano a concludere, dillo con parole tue e indica quale fatto deciderebbe, senza domande "
                              "e senza «il caso non dice».")       # v60q (my draft): the status is the code's
# v60q (my drafts): the writer's block of the parties' states of mind the first read left as missing, single shot -- argued
# from the facts, never a missing fact nor a question
STATES_OF_MIND_WRITER_TITLE = "STATI SOGGETTIVI DA ARGOMENTARE (non sono fatti mancanti né domande)"
STATES_OF_MIND_WRITER_RULE = ("Argomentali tu dai fatti del caso (condotte, tempi, comunicazioni), nelle sezioni dove "
                              "contano: mai «il caso non dice», mai una domanda.")
UPDATED_MARK = " (aggiornato)"                                               # v60k, the PO's words
OPEN_POINT_ITEM = "{n}. {question}"                                          # v60k (my draft): n, question
# v60k (my drafts): each question's fact as «il caso non dice …» reads it, by its template
OPEN_POINT_FACTS = {
    "possesso_inizio": "da quando è iniziato il possesso",
    "opera_separazione": "se alla separazione dei fondi esistevano opere visibili e permanenti",
    "atto_separazione": "con quale atto e in quale anno i fondi furono separati",
    "accesso_alternativo": "se il fondo ha un altro accesso alla via pubblica",
    "data_messa_in_mora": "la data della messa in mora o della contestazione",
    "data_fatto": "la data del fatto",
    "data_fatto_civile": "la data del fatto",
    "atto_notifica": "la data di notifica o di pubblicazione del provvedimento",
    "data_giudicato": "la data del passaggio in giudicato della sentenza",
    "data_misura": "la data di esecuzione o di notifica dell'ordinanza cautelare",
    "arma_detenuta": "se l'arma era legittimamente detenuta",
    "desistenza": "se l'aggressore aveva desistito",
    "pericolo_aggressione": "se il pericolo di aggressione era ancora attuale",
    "data_atto_elusivo": "la data del provvedimento elusivo",
}
# v60k (my draft): the writer's block of the facts the case does not state, single shot
OPEN_POINTS_WRITER_TITLE = "FATTI CHE IL CASO NON DICE"
OPEN_POINTS_WRITER_RULE = ("Non affermarli e non dedurli. Dove uno di questi fatti conta, scrivi nella frase che ne dipende "
                           "«da verificare: il caso non dice …»; non fare mai domande nel testo.")
# v60k (my draft): an article beyond the single-shot cap, in «Altre norme del tema non trattate», with its topic
LINE_REASON_CAP = "tema «{topic}», oltre il limite di {cap} articoli"                                # topic, cap
# v60k (my draft): how the single-shot flow works, when asked after a parere -- v60q (my draft): no points to answer
SINGLE_SHOT_HELP = ("Mi scrivi il caso e ti restituisco il parere completo. Poi puoi aggiungere o correggere un fatto, "
                    "chiedermi di approfondire un punto o un'ipotesi («e se…»): aggiorno il parere e segno le parti "
                    "cambiate. Puoi anche chiedermi il documento.")
# v60k (my draft): the single-shot answer's closing -- v60q (my draft): one sentence, add facts or deepen a point
SINGLE_SHOT_CLOSING = "Puoi aggiungere fatti o chiedermi di approfondire un punto, e aggiorno il parere."
NO_TOPIC_TO_ANSWER = "Non trovo l'argomento da trattare: dimmi quale degli argomenti ti interessa."
# v60 (H, my draft): the one clarifying question, by round; the answer to a question on how the exchange works
CLARIFY_TOPICS = "Vuoi che mi concentri su uno degli argomenti elencati, o che scriva subito il parere partendo dal primo?"
CLARIFY_CONFIRM = "Vuoi che scriva il parere così impostato, o c'è qualcosa da correggere?"
CLARIFY_ANSWERED = "Vuoi approfondire un altro argomento, aggiungere un fatto o avere il documento?"
FLOW_HELP = (                                                                # v60 (H, my draft)
    "Funziona così: ti propongo gli argomenti del caso e le domande sui fatti che mancano. Puoi scegliere uno o "
    "più argomenti, anche descrivendoli, rispondere alle domande, aggiungere o correggere fatti, chiedermi un "
    "profilo che non ho elencato, oppure chiedermi il parere; dopo il parere puoi approfondire un altro "
    "argomento o avere il documento.")
ANSWER_FAILED = "Non sono riuscito a scrivere la risposta su questo argomento. Riprova, oppure scegli un altro argomento."


# --- v61: intake, the requests no route answers ---------------------------------------------------------------------
# v61 (my draft): a request for case law (ricerca_giurisprudenza) -- out of scope
CASE_LAW_OUT_OF_SCOPE = ("La ricerca di giurisprudenza (sentenze, massime, orientamenti) non rientra tra le richieste che "
                         "gestisco. Posso invece spiegarti le norme che regolano la questione o, se mi descrivi il caso, "
                         "preparare un parere.")
# v61 (my draft): a tax or insolvency matter -- out of the corpus; {materia} from OUT_OF_CORPUS_MATTERS
OUT_OF_CORPUS_MATTER = ("La materia {materia} non rientra nelle fonti che consulto, quindi non posso darti una risposta "
                        "affidabile. Se il caso ha anche profili civili, penali o amministrativi, indicameli e li "
                        "esamino.")
# v61 (my draft): the matter's name in OUT_OF_CORPUS_MATTER, by intake rito -- 79.19.40.10: read from
# data/out_of_corpus_matters.json «matters» (out_of_corpus.matters), contents unchanged
from .out_of_corpus import matters as _out_of_corpus_matters  # noqa: E402
OUT_OF_CORPUS_MATTERS = _out_of_corpus_matters()

# --- v62: the requested blocks, sections in the asked order ----------------------------------------------------------
# v62 (my draft): a «cenni» block's section title; subject as the user wrote it
CENNI_SECTION = "Cenni: {subject}"
# v62 (my draft): the «alternative» block's section title, and its line when the first read found none
ALTERNATIVES_SECTION = "Qualificazioni alternative"
ALTERNATIVES_NONE = "La lettura del caso non indica qualificazioni alternative dei fatti."
# v69 (my draft): the citations' reason of an article past the body's cap of norms (interactive_flow.BODY_BLOCKS_MAX)
LINE_REASON_CAPPED = "non trattata nel testo: il parere svolge le norme più rilevanti, fino a sette"  # v69 (my draft)
# v68 (my drafts): with five or more requested blocks the body after them is short -- its lead and its norms renamed
SUMMARY_SECTION = "Sintesi e strategia"  # v68 (my draft)
NORMS_SHORT_SECTION = "Norme"  # v68 (my draft)
# v64 (my drafts): why an article with no record of its own is in the norms section (rec["applicazione"], logged and
# in the state), and the citations' reason when its paragraph touches neither the client nor a fact of the case
APPLICATION_VIA_CENNI = "cenni: {subject}"                                           # subject
APPLICATION_VIA_ELEMENT = "elemento dell'addebito, art. {article}"                   # article
APPLICATION_VIA_SANCTION = "trattamento sanzionatorio dell'imputato"
APPLICATION_VIA_NAMED = "articolo nominato dall'utente"                              # v65 (my draft)
LINE_REASON_NO_FACT = "applicazione che non tocca il cliente né i fatti del caso"   # v64 (my draft)
# v66 (my drafts): a stored term the law states ambiguously (two numbers for one act in one comma) -- its sentence quoted,
# never a number; where its terms run from, the law's words; an article whose text was not read
AMBIGUOUS_TERM = ("«{sentence}» ({where}) — il comma dà più termini per lo stesso atto: il termine va letto nel testo e "
                  "la decorrenza è da verificare")                     # v66 (my draft): sentence, where
DECORRENZA_LINE = "Decorrenza ({where}): «{text}»"                    # v66 (my draft): where, text
STORE_TERM_UNREAD = "Art. {article}: testo non letto, termini da verificare"         # v66 (my draft): article
STORE_TERM_LINE = "{label}: {terms} — decorrenza da verificare"      # v66 (my draft): label, terms
# v65 (my draft): the alternatives job's note on one the first read finds no fact for -- its answer is NO
ALTERNATIVE_NO_FACTS = "nessun fatto del caso la sostiene: esito NO"
# v63 (my draft): each alternative, its article («art. N — rubrica», the code's) and the writer's one sentence
ALTERNATIVE_ITEM = "**Art. {number} {code} — {rubrica}**\n{sentence}"                 # number, code, rubrica, sentence


def _slots(template: str) -> list:
    return [f for _, f, _, _ in string.Formatter().parse(template) if f]


def _given(value: Any) -> bool:
    return value is not None and bool(str(value).strip())


def fill(template: Optional[str], **slots: Any) -> Optional[str]:
    """The template with its slots filled, or None: no template, or a slot it names left empty or not given."""
    if not template:
        return None
    try:
        names = _slots(template)
        if not all(_given(slots.get(n)) for n in names):
            return None
        ending = [n for n in names if isinstance(slots[n], str) and slots[n].endswith(".")]
        if ending:              # 79.19.40.49 (part 4, CLIENT_INITIALS): «di M.R.» ends its sentence -- one stop, not two
            from .request_blueprint import initials_on
            if initials_on():
                for n in ending:
                    template = template.replace("{" + n + "}.", "{" + n + "}")
        return template.format(**{n: slots[n] for n in names})
    except (KeyError, IndexError, ValueError):
        return None


def fill_parts(template: Optional[str], **slots: Any) -> Optional[str]:
    """The template sentence by sentence: a sentence whose slot cannot be filled is left out, the others as written; None
    when nothing is left."""
    if not template:
        return None
    sentences = re.split(r"(?<=[.?!])\s+(?=[A-ZÀ-Ü\"«])", template)
    kept = [k for k in (fill(s, **slots) for s in sentences) if k]
    return " ".join(kept) or None


def capital(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text
