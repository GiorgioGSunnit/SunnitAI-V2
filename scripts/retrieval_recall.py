#!/usr/bin/env python3
"""v79.19.10 (item 6): retrieval recall -- 12 synthetic cases (invented names and facts; civil, labour, locazioni, penal,
amministrativo), each with the 3-5 articles that govern it set by hand (special laws loaded on 27 Nov 2026, articles the
text names only by their common name, bis/ter numbers, procedure articles), run through round 1's retrieval stages ONE
BY ONE against the graph, then through round 1 as a whole (interactive_flow.analyse_case) for its saved rows.

    scripts/retrieval_recall.py [--env .env.v45] [--cases id,id] [--out recall.json] [--md recall.md] [--no-round1]
                                [--writer]
    scripts/retrieval_recall.py --from-json recall.json [--md recall.md]       the report again, from the results

The stages, each on the case text alone (round 1 runs them inside _select_articles_fusion and first_read_search):
  vector       the fusion's baseline vector search on the case text, k _FUSION_SEARCH_K: with FUSION_CLEAN_ENABLED
               defensive_generation._fusion_clean_searches' vector refs (as round 1), else _fusion_vector_search (the
               distill branch's bullets are not run: one more model call)
  fulltext     the same for the full-text index (section_fulltext): the clean searches' fulltext refs, else
               _fusion_fulltext_search
  rulings_map  source_tiers.ruling_map: the articles the most similar rulings apply, the ones round 1 admits as
               hypotheses (the first source_tiers MAP_HYPOTHESES_GRADED, or applied by MAP_MIN_RULINGS of them)
  by_name      posture.charged_by_name on the case, over every article of the codes and the registered laws (their
               rubriche: fact_resolver.code_rubriche) -- the charge named by name (in the flow it reads the records)
  first_read   case_read.read (one model call), its institutions (interactive_flow.read_institutions) searched by
               interactive_flow.first_read_search in the case's area codes (area_codes)
round 1 (analyse_case after intake.request_intake, as single_shot): the saved rows -- state["rows"] + state["reserve"] --
and its events, read for the expected articles they name (a gate's dropped list, the grade cap, the grading).

v79.19.12 (item 6), --writer: the case run on as the single shot runs it (interactive_flow.single_shot: every covered
topic answered, OPINION_WRITER on) up to the opinion writer's call, which is not made (opinion_writer._default_call
stopped: no opinion, no page) -- round 1 read as analyse_case returns, then «at the writer»: the articles the writer's
message hands over (its «ARTICOLO:» blocks: the build's own material -- 79.19.11 the live records graded 2 or 3,
79.19.12 the lines and the records graded 3), the expected ones and the others (the noise at the writer), the records'
grades, the step's lines. Item 1: the grade (2 or 3) of every saved row, expected or not. v79.19.15 (Part B): the fit's
verdicts at the writer (writer.fit: each judgment's fit, 79.15.0's verified / reason, the id state and failing field),
the material's fit_rejected / fit_confirmed; --fit-inputs PATH keeps the fit's inputs per case (the flip check).
v79.19.15 (items 3, 5): six cases on themes unlike the twelve (set NEW_SET, each result's «set», reported apart from
the 51 key articles); round 1's frame_query (the frame's own queries: their refs, the candidates tagged and added).
v79.19.20 (item 4): per case, the co-cited set alone (round 1's co_cited_anchors, the answer's co_cited_lines) read
against the expected articles before any gate or grade judges it -- «co_cited» {leads, set, key_in_set, key_at_writer};
the report counts the leads with fewer than MIN_CO_RULINGS citing rulings and those of a law with no CITES edge.
v79.19.28: one case more, an appalto in execution (set SET_28, civ_appalto_in_corso: 1662 c.c. among its keys, 1655 c.c.
the contract type's article the writer's contract-type road hands over).

A miss is an expected article round 1 did not save. Each is classed, first match:
  not_in_graph      no Section of the law's documents holds the number in any spelling (the law's documents: a code's
                    by its name prefix, a special law's by its archive names, data/corpus_expected.json)
  cut_before_rows   a stage, or round 1's candidate pool, found it and something before the saved rows cut it: the
                    events that name it (gate, grade cap, grading, topic cut)
  unregistered_law  its law has no entry in the families register (family_gate.classify: OTHER)
  name_form         the graph holds it but the lookup by label (defensive_generation._fetch_any, by the law's citation
                    and by its archive name) does not find it: a number or document-name form the lookup misses
  not_reached       in the graph, found by the lookup, registered, and no stage returns it (a ranking miss)
Without round 1 (--no-round1) a miss is an article no stage returns.

The backend is an object (GraphBackend: the graph, the embeddings, the model of the environment); the tests pass one of
their own (tests/test_v79_19_10.py). Synthetic cases only -- never a real or evaluation case.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

STAGES = ("vector", "fulltext", "rulings_map", "by_name", "first_read")
MIN_CO_RULINGS = 3          # v79.19.20 (item 4): src/rag/co_cited.MIN_RULINGS
CLASSES = ("not_in_graph", "cut_before_rows", "unregistered_law", "name_form", "not_reached")
SPECIAL_27_NOV, COMMON_NAME, BIS, PROCEDURE = "legge_27nov", "nome_comune", "bis_ter", "procedura"

# The cases: id, area (the frame area the first read's search uses), text, {article: [tags]}. The tags say what each
# article tests: a special law loaded on 27 Nov (SPECIAL_27_NOV), named in the text only by its common name
# (COMMON_NAME), a bis/ter/octies number (BIS), a procedure article (PROCEDURE).
CASES: List[Dict[str, Any]] = [
    {"id": "civ_vizi_barca", "area": "civile",
     "text": "Ho comprato da un privato, Bruno Galli, una barca a vela usata per 18.000 euro. Dopo tre settimane ho "
             "scoperto che il motore ausiliario era corroso e la chiglia infiltrata: un perito dice che i difetti "
             "esistevano già alla consegna e che il venditore non poteva non saperlo. Ho scritto a Galli cinque giorni "
             "dopo la scoperta. Posso restituire la barca e riavere il prezzo con l'azione redibitoria, o almeno "
             "ottenere una riduzione del prezzo e il risarcimento dei danni?",
     "expected": {"1490 c.c.": [], "1492 c.c.": [COMMON_NAME], "1494 c.c.": [], "1495 c.c.": []}},
    {"id": "civ_ingiunzione", "area": "civile",
     "text": "La società Tecnoforniture srl ha consegnato materiale elettrico per 32.000 euro a un'impresa edile, che non "
             "ha pagato le fatture nonostante due solleciti scritti. Vogliamo chiedere un decreto ingiuntivo "
             "provvisoriamente esecutivo, perché il debitore sta vendendo i suoi cantieri. Quanto costa il contributo "
             "unificato e quanto tempo ha il debitore per fare opposizione?",
     "expected": {"633 c.p.c.": [PROCEDURE, COMMON_NAME], "641 c.p.c.": [PROCEDURE], "642 c.p.c.": [PROCEDURE],
                  "13 d.P.R. 115/2002": [SPECIAL_27_NOV, COMMON_NAME]}},
    {"id": "lav_giusta_causa", "area": "lavoro",
     "text": "Sono stato assunto nel marzo 2018 da una catena di supermercati, Gamma Retail spa, con contratto a tempo "
             "indeterminato. Il 10 settembre 2026 mi hanno licenziato in tronco per giusta causa, sostenendo che avrei "
             "timbrato il cartellino per un collega. Prima del licenziamento non ho ricevuto alcuna contestazione "
             "scritta e nessuno mi ha sentito a mia difesa. Entro quando devo impugnare il licenziamento e che cosa "
             "posso ottenere?",
     "expected": {"2119 c.c.": [COMMON_NAME], "7 L. 300/1970": [SPECIAL_27_NOV], "6 L. 604/1966": [SPECIAL_27_NOV],
                  "3 d.lgs. 23/2015": [SPECIAL_27_NOV], "4 d.lgs. 23/2015": [SPECIAL_27_NOV]}},
    {"id": "lav_termine", "area": "lavoro",
     "text": "Lavoro come addetta alla logistica per Delta Trasporti srl con una serie di contratti a tempo determinato: "
             "il primo di dodici mesi, poi quattro rinnovi, per un totale di trentaquattro mesi, senza che sia mai stata "
             "indicata una causale. L'ultimo contratto è scaduto il 30 settembre 2026 e non mi hanno più chiamata. "
             "Posso chiedere la trasformazione in un rapporto a tempo indeterminato? Entro quale termine devo agire e "
             "con quale atto?",
     "expected": {"19 d.lgs. 81/2015": [SPECIAL_27_NOV], "21 d.lgs. 81/2015": [SPECIAL_27_NOV],
                  "28 d.lgs. 81/2015": [SPECIAL_27_NOV], "414 c.p.c.": [PROCEDURE]}},
    {"id": "loc_morosita", "area": "civile",
     "text": "Ho affittato un appartamento a Firenze a Ivo Marchi con un contratto quattro più quattro a canone libero, "
             "900 euro al mese. Marchi non paga da quattro mesi e non risponde ai messaggi. Voglio riavere "
             "l'appartamento al più presto con lo sfratto per morosità: come si procede, e l'inquilino può ancora "
             "sanare pagando in udienza?",
     "expected": {"658 c.p.c.": [PROCEDURE, COMMON_NAME], "5 L. 392/1978": [SPECIAL_27_NOV],
                  "55 L. 392/1978": [SPECIAL_27_NOV, COMMON_NAME], "1587 c.c.": [], "2 L. 431/1998": [SPECIAL_27_NOV]}},
    {"id": "loc_avviamento", "area": "civile",
     "text": "Gestisco da undici anni un bar in un locale preso in affitto dalla società immobiliare Epsilon srl, con un "
             "contratto commerciale di sei anni già rinnovato una volta. Epsilon mi ha mandato la disdetta per la "
             "prossima scadenza, dicendo che vuole vendere l'immobile libero. Ho diritto all'indennità di avviamento? "
             "Davanti a quale giudice e con quale rito si discute?",
     "expected": {"27 L. 392/1978": [SPECIAL_27_NOV], "28 L. 392/1978": [SPECIAL_27_NOV],
                  "29 L. 392/1978": [SPECIAL_27_NOV], "34 L. 392/1978": [SPECIAL_27_NOV, COMMON_NAME],
                  "447-bis c.p.c.": [PROCEDURE, BIS]}},
    {"id": "pen_difesa_domicilio", "area": "penale",
     "text": "Difendo Carlo Rinaldi: una notte di ottobre due uomini sono entrati nella sua casa di campagna forzando una "
             "finestra; Rinaldi, svegliato dai rumori, ha colpito uno di loro con una spranga, procurandogli una "
             "frattura al braccio guaribile in cinquanta giorni. Ora Rinaldi è indagato per lesioni personali "
             "aggravate. Può invocare la legittima difesa domiciliare, o rischia l'eccesso colposo?",
     "expected": {"52 c.p.": [COMMON_NAME], "55 c.p.": [COMMON_NAME], "582 c.p.": [], "583 c.p.": []}},
    {"id": "pen_atti_persecutori", "area": "penale",
     "text": "Assisto Giulia Ferraro: il suo ex compagno, dopo la fine della relazione, le manda decine di messaggi al "
             "giorno, la aspetta sotto l'ufficio e ha minacciato di farle del male; Giulia ha paura e ha cambiato le "
             "sue abitudini. Prima di sporgere querela vorrebbe chiedere l'ammonimento del questore. Quali strumenti "
             "ci sono, anche per tenerlo lontano da lei?",
     "expected": {"612-bis c.p.": [BIS, COMMON_NAME], "8 d.l. 11/2009": [SPECIAL_27_NOV, COMMON_NAME],
                  "282-ter c.p.p.": [PROCEDURE, BIS]}},
    {"id": "pen_stupefacenti", "area": "penale",
     "text": "Il mio assistito, Tommaso Greco, 22 anni e incensurato, è stato trovato con 18 grammi di hashish divisi in "
             "sei involucri e un bilancino; dice che erano per uso personale. È indagato per detenzione ai fini di "
             "spaccio. Si può sostenere il fatto di lieve entità, o chiedere la messa alla prova?",
     "expected": {"73 d.P.R. 309/1990": [], "75 d.P.R. 309/1990": [], "168-bis c.p.": [BIS, COMMON_NAME],
                  "464-bis c.p.p.": [PROCEDURE, BIS, COMMON_NAME]}},
    {"id": "pen_giudice_di_pace", "area": "penale",
     "text": "Assisto Renato Bassi, citato a giudizio davanti al giudice di pace per minaccia: durante una lite "
             "condominiale avrebbe detto al vicino «te la faccio pagare». Bassi è pentito, ha chiesto scusa e vuole "
             "risarcire il vicino. Si può chiudere il procedimento con le condotte riparatorie o per la particolare "
             "tenuità del fatto?",
     "expected": {"612 c.p.": [], "4 d.lgs. 274/2000": [SPECIAL_27_NOV, PROCEDURE],
                  "34 d.lgs. 274/2000": [SPECIAL_27_NOV, COMMON_NAME], "35 d.lgs. 274/2000": [SPECIAL_27_NOV, COMMON_NAME]}},
    {"id": "amm_permesso_costruire", "area": "amministrativo",
     "text": "La signora Anna Riva ha chiesto al Comune il permesso di costruire per ampliare la sua casa. Dopo otto "
             "mesi il Comune ha respinto la domanda con un provvedimento di due righe, senza averle mai comunicato "
             "prima i motivi che impedivano l'accoglimento e senza spiegarne le ragioni. Il diniego le è stato "
             "notificato il 15 ottobre 2026. Come può impugnarlo e in quale termine?",
     "expected": {"10-bis L. 241/1990": [BIS, COMMON_NAME], "3 L. 241/1990": [], "21-octies L. 241/1990": [BIS],
                  "20 d.P.R. 380/2001": [], "29 c.p.a.": [PROCEDURE]}},
    {"id": "amm_ordinanza_ingiunzione", "area": "amministrativo",
     "text": "Alla ditta individuale di Marco Leoni la polizia locale ha contestato una violazione amministrativa per "
             "l'esposizione di insegne senza autorizzazione; dieci mesi dopo gli è stata notificata un'ordinanza-"
             "ingiunzione di 3.000 euro, senza che il verbale di accertamento gli fosse mai stato notificato prima. "
             "Come può opporsi e davanti a quale giudice?",
     "expected": {"14 L. 689/1981": [SPECIAL_27_NOV], "18 L. 689/1981": [SPECIAL_27_NOV],
                  "22 L. 689/1981": [SPECIAL_27_NOV, PROCEDURE], "6 d.lgs. 150/2011": [SPECIAL_27_NOV, PROCEDURE]}},
    # v79.19.15 (item 3): six themes unlike the twelve above (NEW_SET, reported apart from the 51) -- each key article
    # fetched on the test copy's graph with _fetch_any (29 Nov), its text read; a document name where the law has no
    # citation in data/corpus_expected.json (the Statuto, the TUIR, the Codice degli Appalti)
    {"id": "suc_beneficio_inventario", "area": "civile", "set": "new6",
     "text": "Mio padre, Aldo Ferri, è morto il 3 settembre 2026 senza lasciare testamento; io vivevo con lui nella sua "
             "casa, dove abito ancora e dove ci sono tutti i suoi mobili. Due settimane fa una banca mi ha scritto che "
             "papà aveva un debito di 85.000 euro per un fido non rientrato, più di quanto valgono la casa e il conto "
             "corrente. Non ho ancora fatto nulla. Posso rinunciare all'eredità, oppure accettarla senza rispondere "
             "dei debiti con i miei beni? Entro quando devo decidere, visto che abito ancora lì?",
     "expected": {"470 c.c.": [], "484 c.c.": [COMMON_NAME], "485 c.c.": [], "490 c.c.": [],
                  "519 c.c.": [COMMON_NAME]}},
    {"id": "cond_delibera", "area": "civile", "set": "new6",
     "text": "Sono proprietaria di un appartamento in un condominio di dodici unità a Bologna. All'assemblea del 6 "
             "ottobre 2026, a cui non ho partecipato, sono stati approvati lavori straordinari al tetto per 120.000 "
             "euro con il voto di quattro condòmini che rappresentano 380 millesimi, senza costituire alcun fondo; la "
             "spesa è stata divisa in parti uguali tra tutti, non secondo i millesimi. Il verbale mi è arrivato il 20 "
             "ottobre. Posso impugnare la delibera, entro quale termine e davanti a chi?",
     "expected": {"1123 c.c.": [], "1135 c.c.": [], "1136 c.c.": [], "1137 c.c.": [COMMON_NAME]}},
    {"id": "fam_affidamento", "area": "civile", "set": "new6",
     "text": "Ho un figlio, Leo, di sei anni, avuto con Sara Conti; non siamo mai stati sposati e da luglio 2026 non "
             "viviamo più insieme. Leo sta con la madre a Torino, nella casa dove vivevamo, che è di proprietà di Sara. "
             "Ora Sara mi ha detto che a gennaio si trasferirà con Leo a Lecce, a 900 chilometri, per un nuovo lavoro. "
             "Io vorrei l'affidamento condiviso e che Leo resti a Torino, dove va a scuola. Che cosa posso chiedere al "
             "giudice, con quale procedimento, e come si stabilisce il mantenimento?",
     "expected": {"316 c.c.": [], "337-ter c.c.": [BIS, COMMON_NAME], "337-sexies c.c.": [BIS],
                  "473-bis c.p.c.": [PROCEDURE, BIS]}},
    {"id": "app_esclusione", "area": "amministrativo", "set": "new6",
     "text": "La nostra impresa, Costruzioni Valle srl, ha partecipato a una gara del Comune per la manutenzione delle "
             "strade comunali, importo 1,8 milioni di euro. Il 12 novembre 2026 la stazione appaltante ci ha escluso "
             "perché nella documentazione amministrativa mancava la dichiarazione sul subappalto, senza chiederci "
             "prima di integrarla. L'esclusione ci è stata comunicata via PEC il 14 novembre. Possiamo contestarla, "
             "davanti a chi e in quale termine?",
     "expected": {"10 Codice degli Appalti 2026": [], "101 Codice degli Appalti 2026": [COMMON_NAME],
                  "119 c.p.a.": [PROCEDURE], "120 c.p.a.": [PROCEDURE]}},
    {"id": "cons_garanzia", "area": "civile", "set": "new6",
     "text": "Ad aprile 2026 ho comprato online una lavatrice da 650 euro sul sito di un negozio di elettrodomestici, "
             "Elettro Casa srl. A settembre la lavatrice ha smesso di centrifugare; il negozio risponde che sono "
             "passati più di quattordici giorni e che devo rivolgermi al produttore. Il tecnico che ho chiamato dice "
             "che è un difetto della scheda elettronica. Ho diritto alla riparazione o alla sostituzione gratuita da "
             "parte del venditore, o alla restituzione dei soldi?",
     "expected": {"129 d.lgs. 206/2005": [], "133 d.lgs. 206/2005": [COMMON_NAME], "135 d.lgs. 206/2005": [],
                  "135-bis d.lgs. 206/2005": [BIS], "135-ter d.lgs. 206/2005": [BIS]}},
    {"id": "trib_contraddittorio", "area": "tributario", "set": "new6",
     "text": "La società Omega Consulting srl ha ricevuto il 5 novembre 2026 un avviso di accertamento IRES per il 2022: "
             "l'Agenzia delle Entrate contesta la deduzione di 140.000 euro di costi per consulenze, sostenendo che non "
             "sono inerenti all'attività. Prima dell'avviso non ci è mai stato mandato uno schema di atto né chiesto di "
             "presentare osservazioni, e la motivazione rinvia a un documento che non abbiamo mai ricevuto. Possiamo "
             "far annullare l'avviso? Quali difese abbiamo nel merito sulla deducibilità dei costi?",
     "expected": {"6-bis Statuto dei Diritti del Contribuente 2025": [BIS, COMMON_NAME],
                  "7 Statuto dei Diritti del Contribuente 2025": [],
                  "109 Testo unico delle imposte sui redditi 2026": [COMMON_NAME]}},
    # v79.19.28: an appalto in execution (set SET_28) -- the committente's verification and term (1662 c.c.), the
    # contract type's own article (1655 c.c., the writer's contract-type road), the resolution and its restitution, the
    # damage's two heads (the writer's two knowledge rails)
    {"id": "civ_appalto_in_corso", "area": "civile", "set": "v79.19.28",
     "text": "Ad aprile 2026 ho firmato un contratto di appalto con l'impresa Edilnova srl per rifare il tetto e i due "
             "bagni della mia casa di Cesena, per 62.000 euro, con fine lavori prevista per il 30 settembre. Ho già "
             "pagato due acconti per 30.000 euro. I lavori non sono finiti e da metà ottobre il cantiere è fermo: il "
             "geometra che ho incaricato ha verificato che le travi del tetto sono state montate senza il trattamento "
             "previsto dal capitolato e che gli scarichi dei bagni non sono fatti a regola d'arte. Edilnova non "
             "risponde alle mie lettere. Posso dare all'impresa un termine per mettersi in regola e, se non lo fa, "
             "sciogliere il contratto e far finire i lavori a un'altra ditta? Che cosa posso chiedere indietro degli "
             "acconti, visto che una parte dei lavori è stata fatta, e quali danni posso chiedere, compreso l'affitto "
             "di un'altra casa che pago da novembre?",
     "expected": {"1662 c.c.": [], "1655 c.c.": [COMMON_NAME], "1453 c.c.": [], "1458 c.c.": [], "1223 c.c.": []}},
    # v79.19.30: two analogues written for the claims-first check (set SET_30) -- each invites known error classes: (a)
    # the contract type named by a remedy article, the full restitution of what was paid on resolving a partly
    # performed contract, danno emergente and lucro cessante swapped, a wrong limitation period; (b) «procedibile solo a
    # querela» where 61 n. 11 with a damage of rilevante gravità makes it d'ufficio (649-bis c.p.), a wrong prescription
    {"id": "civ_appalto_diffida", "area": "civile", "set": "v79.19.30",
     "text": "A febbraio 2026 ho affidato con contratto di appalto all'impresa Costruzioni Delta srl il rifacimento della "
             "cucina e del bagno del mio appartamento di Pesaro, per 40.000 euro. Ho versato acconti per 24.000 euro. "
             "A metà dei lavori ho fatto verificare il cantiere da un ingegnere: l'impianto elettrico non è a norma e "
             "le piastrelle del bagno sono posate fuori squadra. Il 10 settembre ho mandato all'impresa una diffida "
             "scritta con quindici giorni per rimediare; è passato più di un mese e non è cambiato nulla, il cantiere "
             "è fermo con circa metà delle opere eseguite. Avevo già un inquilino pronto a prendere l'appartamento in "
             "affitto da ottobre a 900 euro al mese. Il contratto è risolto? Posso riavere i 24.000 euro versati? "
             "Quali danni posso chiedere, compresi i costi per far finire i lavori a un'altra ditta e gli affitti "
             "persi, ed entro quando devo agire?",
     "expected": {"1655 c.c.": [COMMON_NAME], "1662 c.c.": [], "1454 c.c.": [COMMON_NAME], "1458 c.c.": [],
                  "1223 c.c.": []}},
    {"id": "pen_dipendente_vendita", "area": "penale", "set": "v79.19.30",
     "text": "Sono il titolare di un negozio di elettronica a Modena. Il responsabile del punto vendita, Luca Neri, "
             "che gestiva da solo il magazzino e gli ordini, negli ultimi otto mesi ha preso dal magazzino merce per "
             "circa 85.000 euro e l'ha rivenduta su un sito di annunci con un nome falso. L'ho scoperto con "
             "l'inventario di fine ottobre e confrontando gli annunci; messo davanti ai documenti, il 4 novembre ha "
             "ammesso tutto per iscritto. Che reato ha commesso? Serve la mia querela ed entro quando devo "
             "presentarla? Posso licenziarlo subito? Come recupero il danno, ed entro quanto tempo il reato si "
             "prescrive?",
     "expected": {"646 c.p.": [COMMON_NAME], "61 c.p.": [], "649-bis c.p.": [BIS], "124 c.p.": [],
                  "2119 c.c.": []}},
    # v79.19.34: the analogue of the 2 Dec live car case (set SET_34) -- a penal matter and the civil pretesa beside it,
    # the loan never named «comodato» (contract_types: a thing lent that is not money): the lines must be 646 c.p. and
    # 1809 c.c. (the restitution of the comodato); the appalto analogue is civ_appalto_diffida (1453 / 1454)
    {"id": "pen_auto_prestata", "area": "penale", "set": "v79.19.34",
     "text": "Il 3 novembre ho prestato la mia automobile, una Fiat Panda, al mio vicino di casa Davide Russo, che "
             "doveva restituirmela dopo due settimane, il 17 novembre. Non me l'ha restituita, non risponde più al "
             "telefono e ho scoperto da un annuncio online che il 20 novembre l'ha venduta a un rivenditore di auto "
             "usate di Rimini per 6.000 euro. Ha commesso un reato e posso denunciarlo? Entro quando? Come faccio a "
             "riavere l'automobile o almeno il suo valore?",
     "expected": {"646 c.p.": [COMMON_NAME], "124 c.p.": [], "1803 c.c.": [], "1809 c.c.": []}},
]
NEW_SET = "new6"            # v79.19.15 (item 3): the six cases reported apart from the twelve (the 51 key articles)
SET_28 = "v79.19.28"        # v79.19.28: the appalto in execution, apart from the twelve and the six
SET_30 = "v79.19.30"        # v79.19.30: the claims-first analogues (an appalto with a diffida, an employee's sales)
SET_34 = "v79.19.34"        # v79.19.34: the car lent and sold (a crime and the restitution beside it)


# --- labels -----------------------------------------------------------------------------------------------------------

def split(label: str) -> Tuple[str, str]:
    """«612-bis c.p.» -> ("612-bis", "c.p."); «8 d.l. 11/2009» -> ("8", "d.l. 11/2009")."""
    number, _, code = " ".join(str(label).split()).partition(" ")
    return number, code


def law_key(code: str) -> str:
    """A code's sigla («Codice Penale 2026» -> «c.p.»), a special law's citation («Misure Urgenti Sicurezza Pubblica e
    Stalking 2026» -> «d.l. 11/2009», by its exact archive name); anything else as given, whitespace-normalised."""
    from src.rag import corpus_laws, defensive_generation as dg
    from src.rag.plan_then_write import _code_key
    code = " ".join(str(code or "").split())
    sigla = _code_key(code)
    if sigla in dg._CODE_PREFIXES:
        return sigla
    for key in ("laws", "codes"):           # the citation itself (a corpus_expected key)
        if code in (corpus_laws.expected().get(key) or {}):
            return code
    return corpus_laws.law_of_name(code) or code


def key(ref: Any) -> Tuple[str, str]:
    """(number, law) of a label or a (number, code) ref, the number normalised («612 bis» -> «612-bis»)."""
    from src.rag.article_suffix import normalize_number
    number, code = split(ref) if isinstance(ref, str) else (str(ref[0]), str(ref[1]))
    return normalize_number(number), law_key(code)


def mention_patterns(label: str, doc_names: Sequence[str] = ()) -> List["re.Pattern"]:
    """How an event's JSON names the article: «612-bis c.p.», ["612-bis", "c.p."], with the law's citation or one of
    its documents' names."""
    number, law = key(label)
    out = []
    for code in [law] + [n for n in doc_names if n]:
        c = re.escape(code)
        n = re.escape(number)
        out.append(re.compile(rf"(?<![\w-]){n}\s+{c}(?![\w/])"))
        out.append(re.compile(rf"\[\s*\"{n}\"\s*,\s*\"{c}\"\s*\]"))
    return out


# --- the backend -------------------------------------------------------------------------------------------------------

class GraphBackend:
    """The stages on the environment's graph, embeddings and model (src.rag.main's driver)."""

    def __init__(self):
        import neo4j
        from src.rag.doc_lookup import _fetch_doc_names
        from src.rag.main import NEO4J_DATABASE, driver
        self.driver, self.db = driver, NEO4J_DATABASE
        self.documents = _fetch_doc_names(driver, NEO4J_DATABASE)
        self.session = driver.session(database=NEO4J_DATABASE, default_access_mode=neo4j.READ_ACCESS)
        self._records: Optional[Dict[str, Dict[str, Any]]] = None
        from src.rag import corpus_laws
        corpus_laws.warm()              # the primary documents' names, as the API reads them at its startup

    # the five stages: each [(number, code)] or [label]
    def _clean(self, text: str) -> Optional[tuple]:
        """FUSION_CLEAN_ENABLED (the fusion's baseline as round 1 runs it): (vector refs, fulltext refs), once per text."""
        from src.rag import defensive_generation as dg, feature_flags
        if not feature_flags.enabled(dg.FUSION_CLEAN_FLAG):
            return None
        if getattr(self, "_clean_text", None) != text:
            self._clean_text = text
            self.vector_info: Dict[str, Any] = {}       # v79.19.14 (a): rows and refs per vector index
            try:
                self._clean_got = dg._fusion_clean_searches(self.session, text, dg._CASE_POOL_VECTOR_INDEX,
                                                             dg._FUSION_SEARCH_K, self.vector_info)
            except TypeError:                           # a copy before 79.19.14: no info
                self._clean_got = dg._fusion_clean_searches(self.session, text, dg._CASE_POOL_VECTOR_INDEX,
                                                             dg._FUSION_SEARCH_K)
        return self._clean_got

    def vector(self, text: str) -> List[Any]:
        from src.rag import defensive_generation as dg
        clean = self._clean(text)
        return list(clean[0]) if clean is not None else \
            dg._fusion_vector_search(self.session, text, dg._CASE_POOL_VECTOR_INDEX, dg._FUSION_SEARCH_K)

    def fulltext(self, text: str) -> List[Any]:
        from src.rag import defensive_generation as dg
        clean = self._clean(text)
        return list(clean[1]) if clean is not None else dg._fusion_fulltext_search(self.session, text,
                                                                                    dg._FUSION_SEARCH_K)

    def rulings_map(self, text: str) -> List[Any]:
        from src.rag import defensive_generation as dg, source_tiers
        got = source_tiers.ruling_map(self.session, self.driver, self.db, text, dg._CASE_POOL_VECTOR_INDEX, {}) or {}
        graded = int(getattr(source_tiers, "MAP_HYPOTHESES_GRADED", getattr(dg, "MAP_HYPOTHESES_GRADED", 15)))
        least = int(getattr(source_tiers, "MAP_MIN_RULINGS", getattr(dg, "MAP_MIN_RULINGS", 3)))
        stats = got.get("stats") or {}
        out = []
        for i, ref in enumerate(got.get("articles") or []):
            st = stats.get(ref) or stats.get(tuple(ref)) or stats.get(f"{ref[0]} {ref[1]}") or {}
            if i < graded or int((st or {}).get("rulings") or 0) >= least:
                out.append(tuple(ref))
        return out

    def by_name(self, text: str) -> List[Any]:
        from src.rag import posture
        return posture.charged_by_name(text, self.name_records())

    def first_read(self, text: str, area: str) -> List[Any]:
        """The first read's search as round 1 runs it: v79.19.11's every primary document (first_read_documents, no
        frame here: the first read's words name the families), else the area's codes (79.19.10 and before)."""
        from src.rag import case_read, interactive_flow as flow
        read = case_read.read(text, "")
        institutions = flow.read_institutions(read)
        analysis = {"frame": {"areas": [area]}}
        if hasattr(flow, "first_read_documents"):
            order = flow.first_read_documents(self.documents, analysis, read, "")
            rows, _ = flow.first_read_search(self.driver, self.db, self.documents, institutions, order["codes"],
                                             self.session, user_text=text, laws=order["laws"])
        else:
            rows, _ = flow.first_read_search(self.driver, self.db, self.documents, institutions,
                                             flow.area_codes(analysis), self.session, user_text=text)
        return [tuple(r["_article"]) for r in rows if r.get("_article")]

    def name_records(self) -> Dict[str, Dict[str, Any]]:
        """Every article of the codes and of the registered laws' documents, {label: {"rubrica"}} -- the records
        charged_by_name reads (in the flow: the case's records)."""
        if self._records is None:
            from src.rag import corpus_laws, defensive_generation as dg, fact_resolver
            from src.rag.plan_then_write import _code_key
            out: Dict[str, Dict[str, Any]] = {}
            for doc in self.documents:
                name = " ".join(str(doc.get("name") or "").split())
                sigla = _code_key(name)
                code = sigla if sigla in dg._CODE_PREFIXES else (name if corpus_laws.law_of_name(name) else "")
                if not code:
                    continue
                for number, rubrica in fact_resolver.code_rubriche(self.session, doc["id"]):
                    out.setdefault(f"{number} {code}", {"rubrica": rubrica})
            self._records = out
        return self._records

    # round 1 as a whole
    def round1(self, text: str, writer: bool = False) -> Dict[str, Any]:
        from src.rag import intake, interactive_flow as flow, verbose_logger
        events: List[Tuple[str, str]] = []

        def capture(event, data=None, duration_ms=None):
            try:
                events.append((event, json.dumps(data, ensure_ascii=False, default=str)))
            except Exception:           # noqa: BLE001
                events.append((event, str(data)))
        patched = [m for name, m in list(sys.modules.items()) if name.startswith("src.rag.") and m is not None
                   and getattr(m, "vlog", None) is verbose_logger.vlog]
        real = verbose_logger.vlog
        verbose_logger.vlog = capture
        for m in patched:
            m.vlog = capture
        first: Dict[str, Any] = {}
        at_writer: Dict[str, Any] = {}
        try:
            got = intake.request_intake(text, "", ())
            if writer:
                at_writer = self._to_the_writer(text, got, first)
                # v79.19.30: each offence's d'ufficio conditions with their statuses, as the block was rendered
                at_writer["procedibilita"] = [json.loads(d) for e, d in events if e == "interactive_procedibilita"]
            else:
                first.update(round1_view(flow.analyse_case(text, "", "it", **flow.framed_args(got))))
        finally:
            verbose_logger.vlog = real
            for m in patched:
                m.vlog = real
        return {**first, "events": events, **({"writer": at_writer} if writer else {})}

    def _to_the_writer(self, text: str, intake_result: Dict[str, Any], first: Dict[str, Any]) -> Dict[str, Any]:
        """v79.19.12 (item 6): the single shot up to the writer's call -- round 1 read into `first` as analyse_case
        returns; the writer's message read and its call stopped (_AtTheWriter, no Exception: no step catches it)."""
        from src.rag import applicability as AP, interactive_flow as flow, opinion_writer as O
        held: Dict[str, Any] = {}
        real_analyse, real_write, real_call, real_judge = flow.analyse_case, O.write, O._default_call, AP.judge

        def analyse(*a, **k):
            state = real_analyse(*a, **k)
            first.update(round1_view(state))
            held["t_round1"] = time.time()
            return state

        def write(state, verified, *a, **k):
            held.update(state=state, verified=verified)
            held["rendered"] = str((a[2] if len(a) > 2 else k.get("rendered")) or "")      # v79.19.30
            if WRITER_AB["on"] and WRITER_AB.get("once"):     # v79.19.35: the real call, once, before the stop
                held["call"] = writer_once(real_write, real_call, state, verified, a, k)
            elif WRITER_AB["on"]:       # v79.19.29 (D): the real call, thinking on and off, before the stop
                held["ab"] = writer_ab(real_write, real_call, state, verified, a, k)
            return real_write(state, verified, *a, **k)

        def call(messages, max_tokens):
            held["human"] = str(getattr(messages[-1], "content", "") or "")
            raise _AtTheWriter()

        def judge(norms, facts, role="", *a, **k):      # v79.19.15 (Part B): the fit's verdicts and its inputs
            result = real_judge(norms, facts, role, *a, **k)
            held.setdefault("fit", []).append({"result": result, "inputs": {
                "norms": list(norms or []), "facts": list(facts or []), "role": role,
                "frame_context": k.get("frame_context", ""), "case_text": k.get("case_text", "")}})
            return result
        flow.analyse_case, O.write, O._default_call, AP.judge = analyse, write, call, judge
        before = os.environ.get("OPINION_WRITER")
        os.environ["OPINION_WRITER"] = "true"
        try:
            flow.single_shot(text, "it", "", intake=intake_result)
            reached = False
        except _AtTheWriter:
            reached = True
        finally:
            flow.analyse_case, O.write, O._default_call, AP.judge = real_analyse, real_write, real_call, real_judge
            if before is None:
                os.environ.pop("OPINION_WRITER", None)
            else:
                os.environ["OPINION_WRITER"] = before
        return writer_view(held, reached, O)

    # the article itself
    def law_documents(self, label: str) -> List[str]:
        """The names of the law's documents in the graph: a code's by its name prefix, a special law's by its
        archive names (only those the graph holds)."""
        from src.rag import corpus_laws, defensive_generation as dg
        _, law = key(label)
        names = [" ".join(str(d.get("name") or "").split()) for d in self.documents]
        if law in dg._CODE_PREFIXES:
            return [n for n in names if n.lower().startswith(dg._CODE_PREFIXES[law].lower())]
        wanted = set(corpus_laws.archive_names(law))
        return [n for n in names if n in wanted]

    def graph_forms(self, label: str) -> List[str]:
        """The section names of the law's documents whose article number is the label's in any spelling."""
        number, _ = key(label)
        docs = self.law_documents(label)
        if not docs:
            return []
        digits = re.match(r"\d+", number).group(0) if re.match(r"\d+", number) else number
        rows = self.session.run(
            "MATCH (d:Document)-[:CONTAINS]->(s:Section) WHERE d.name IN $docs AND s.name STARTS WITH $digits "
            "RETURN DISTINCT d.name AS doc, s.name AS name LIMIT 400", docs=docs, digits=digits).data()
        return [f"{r['doc']} :: {r['name']}" for r in rows if article_of_section(r["name"]) == number]

    def lookup(self, label: str) -> Dict[str, bool]:
        """The production lookup by label (defensive_generation._fetch_any): by the law's citation, and by each of
        its documents' names."""
        from src.rag import defensive_generation as dg
        number, law = key(label)
        out = {"citation": bool(dg._fetch_any(self.session, self.documents, [(number, law)]))}
        for name in self.law_documents(label)[:2]:
            out[name] = bool(dg._fetch_any(self.session, self.documents, [(number, name)]))
        return out

    def registered(self, label: str) -> bool:
        from src.rag import defensive_generation as dg, family_gate
        _, law = key(label)
        if law in dg._CODE_PREFIXES:
            return True
        docs = self.law_documents(label)
        return any(family_gate.classify(law, d)[0] != family_gate.OTHER for d in docs or [""]) or \
            family_gate.classify(law)[0] != family_gate.OTHER


class _AtTheWriter(BaseException):
    """The writer's call reached: the run stops there (a BaseException -- interactive_flow._isolated lets it through)."""


def round1_view(state: Dict[str, Any]) -> Dict[str, Any]:
    """Round 1 as analyse_case returns it: the saved rows (rows + reserve), the pool, every topic's grades, the first-read
    search's seconds, the topic cap, the topics kept and spilled."""
    grades: Dict[str, Any] = {}
    for t in list(state.get("topics") or []) + list(state.get("others") or []):
        for label, g in ((t or {}).get("grades") or {}).items():
            grades.setdefault(label, g)
    stages = ((state.get("timings") or {}).get("round1_stages") or {})
    return {"saved": [tuple(r["_article"]) for r in list(state.get("rows") or []) + list(state.get("reserve") or [])
                      if r.get("_article")],
            "pool": [tuple(r["_article"]) for r in state.get("pool") or [] if r.get("_article")],
            "grades": grades, "first_read_s": stages.get("first_read_search_s"),
            "cap": topic_cap(state.get("topics") or [], state.get("others") or []),
            "topics": len(state.get("topics") or []), "spilled_topics": len(state.get("others") or []),
            # v79.19.13: every article retrieved before the gates, the gate that dropped each, the funnel's counts
            "retrieved": list(state.get("retrieved") or []), "gate_of": dict(state.get("gate_of") or {}),
            "funnel": dict(state.get("grade_funnel") or {}),
            # v79.19.14: the rito's articles (d), an accused's general part kept as records (c), round 1's seconds
            "rito_procedure": dict(state.get("rito_procedure") or {}),
            "general_part_gate": dict(state.get("general_part_gate") or {}),
            "retrieval_s": (state.get("timings") or {}).get("retrieval_s"),
            "graded_round1": (state.get("timings") or {}).get("graded_round1"),
            # v79.19.15: every stage's seconds (round 1's stage meter), the analysis', the topics' own-family rule
            "stages_s": dict(stages), "analysis_s": (state.get("timings") or {}).get("analysis_s"),
            "topic_own_family": dict(state.get("topic_own_family") or {}),
            # v79.19.15 (item 5): the frame's own queries -- their refs, the candidates they tagged and added
            "frame_query": dict(state.get("frame_query") or {}),
            # v79.19.16 (item 2): every grade of round 1's grading (the flip rate's), the re-ask on the 3s
            "graded": dict(state.get("round1_graded") or {}), "grade3_cited": dict(state.get("grade3_cited") or {}),
            # v79.19.17: the stages that found each article (scripts/answer_trace.py reads it)
            "retrieved_by": dict(state.get("retrieved_by") or {}),
            # v79.19.20 (item 4): the frame's charge's co-cited anchors -- the set, the gates passed, the grades
            "co_cited_anchors": dict(state.get("co_cited_anchors") or {}),
            # v79.19.32 (3): the matter map's grade floor -- the matters, each raised row with the grader's grade (and
            # the distinctive link's demotion beside it), the rows it held
            "map_floor": dict(state.get("map_floor") or {}),
            # v79.19.35 (the measure): every candidate's reranker place, the removed gates' would-be removals
            # (GATES_SHADOW), the chapter pulls (row 144)
            "rerank_positions": dict(state.get("rerank_positions") or {}),
            "gates_removed": list(state.get("gates_removed") or []),
            "gates_shadow": dict(state.get("gates_shadow") or {}),
            "gates_shadow_distinctive_s": state.get("gates_shadow_distinctive_s"),
            "chapter_pulls": dict(state.get("chapter_pulls") or {}),
            # v79.19.36 (C, E): the step's reserve and the retrieval's budget; every graph query of the traced stages
            "step_reserve": dict((state.get("timings") or {}).get("step_reserve") or {}),
            "queries": {k[:-len("_queries")]: list(v) for k, v in (state.get("timings") or {}).items()
                        if k.endswith("_queries") and isinstance(v, list)}}


_GIVEN_RE = re.compile(r"^ARTICOLO: (.+?)(?: — .*)?$", re.MULTILINE)


WRITER_AB: Dict[str, Any] = {"on": False, "n": 0, "flag": "WRITER_THINKING", "once": False}    # --writer-ab, -call


def writer_ab(real_write: Callable, real_call: Callable, state: Dict[str, Any], verified: Any, a: tuple,
              k: Dict[str, Any]) -> Dict[str, Any]:
    """v79.19.29 (D): the writer's real call on the same material twice -- the flag (WRITER_AB["flag"]: --ab-flag,
    WRITER_THINKING by default) on and off, the order alternating case by case -- {"flag", "order", "on", "off"}: each
    its seconds (the call's, the whole write's), the checks' counts, the opinion's characters (after the checks, and
    raw), its error. v79.19.30: with the claims path, its counts, struck claims and unmatched sentences."""
    from src.rag import opinion_writer as O
    flag = WRITER_AB.get("flag") or O.WRITER_THINKING_FLAG
    order = ("true", "false") if WRITER_AB["n"] % 2 == 0 else ("false", "true")
    WRITER_AB["n"] += 1
    before, stub = os.environ.get(flag), O._default_call
    out: Dict[str, Any] = {"flag": flag, "order": ["on" if x == "true" else "off" for x in order]}
    try:
        O._default_call = real_call
        for setting in order:
            os.environ[flag] = setting
            r = real_write(state, verified, *a, **k)
            out["on" if setting == "true" else "off"] = written(r)
    finally:
        O._default_call = stub
        if before is None:
            os.environ.pop(flag, None)
        else:
            os.environ[flag] = before
    return out


def writer_once(real_write: Callable, real_call: Callable, state: Dict[str, Any], verified: Any, a: tuple,
                k: Dict[str, Any]) -> Dict[str, Any]:
    """v79.19.35 (--writer-call): the writer's real call once, as the answer makes it -- written()'s fields and the
    checks' detail (the rulings stripped and ungrounded, the articles removed)."""
    from src.rag import opinion_writer as O
    stub = O._default_call
    try:
        O._default_call = real_call
        r = real_write(state, verified, *a, **k)
    finally:
        O._default_call = stub
    got = written(r)
    got["checks_detail"] = {name: (r.get("checks") or {}).get(name) or [] for name in (
        "rulings_ungrounded", "rulings_stripped", "articles_removed")}
    got["questions_given"] = list(r.get("questions_given") or [])
    return got


def written(r: Dict[str, Any]) -> Dict[str, Any]:
    """One writer call's view (writer_ab's each side, writer_once)."""
    got = {"s": r.get("seconds"), "call_s": r.get("call_s"), "chars": len(r.get("text") or ""),
           "raw_chars": len(r.get("raw") or ""), "error": r.get("error") or "",
           "checks": {name: len(v) for name, v in (r.get("checks") or {}).items() if isinstance(v, list)}}
    got["text"] = r.get("text") or ""       # v79.19.30: the prose, either way (the error classes read it)
    claims = r.get("claims")
    if claims:                  # v79.19.30
        got["claims"] = {"total": claims.get("total"), "kept": claims.get("kept"),
                         "struck": claims.get("struck") or [], "unmatched": claims.get("unmatched") or [],
                         "claims_call_s": claims.get("claims_call_s"), "prose_call_s": claims.get("prose_call_s"),
                         "sources": claims.get("sources"),
                         "reply_chars": claims.get("reply_chars"), "max_tokens": claims.get("max_tokens"),
                         # v79.19.30: the cap, what no claim covered, the «Sulle fonti disponibili …»
                         # sentences, the loop guard, the kept claims and the texts the claims cite
                         **{k: claims.get(k) for k in ("read", "uncovered", "unsupported", "loop_guard",
                                                       "sources_cited", "verdicts", "judge_s", "deduped",
                                                       "prose_tokens")},          # v79.19.31: the judges
                         "kept_claims": [{k: c.get(k) for k in ("id", "kind", "text", "source", "domanda",
                                                                 "share")} for c in claims.get("kept_claims") or []]}
    elif r.get("claims_fallback"):      # the claims call cut or failed: the single call wrote it
        got["claims_fallback"] = r["claims_fallback"]
    got["reference_date"] = r.get("reference_date") or ""          # v79.19.30
    got["cited_tiers"] = dict(r.get("writer_cited_tiers") or {})      # v79.19.35.1: each cited article's group
    got["rulings_given"] = list(r.get("rulings_given") or [])        # v79.19.33: the sources given, the
    got["rulings_cited"] = list(r.get("rulings_cited") or [])        # ones the prose cites
    return got


def writer_view(held: Dict[str, Any], reached: bool, O: Any) -> Dict[str, Any]:
    """What the writer is handed: {"reached", "given" (the message's articles, in order), "lines" (the step's verified
    lines), "records" {label: grade} (the live records), "material" (79.19.12: opinion_writer.material), "s"}.
    v79.19.15 (release): "human_chars" (the writer's message), "timings" (the answer's state timings: answer_stages,
    applicability_s, ...)."""
    state, verified = held.get("state") or {}, held.get("verified")
    records = {label: (rec or {}).get("grade") for label, rec in (state.get("records") or {}).items()
               if isinstance(rec, dict) and not rec.get("dropped")}
    out: Dict[str, Any] = {"reached": reached, "given": _GIVEN_RE.findall(held.get("human") or ""),
                           "lines": O.line_labels(verified) if state else [], "records": records,
                           "s": round(time.time() - held["t_round1"], 1) if held.get("t_round1") else None,
                           # v79.19.15 (release): the writer's message as built, and where the phase's seconds went
                           "human_chars": len(held.get("human") or ""),
                           "timings": {k: v for k, v in ((state or {}).get("timings") or {}).items()
                                       if isinstance(v, (int, float, dict)) and not isinstance(v, bool)}}
    if state and hasattr(O, "material"):
        out["material"] = O.material(state, verified)
    claim = ((verified or {}).get("analysis") or {}).get("institution_claim") if isinstance(verified, dict) else None
    if claim:                           # v79.19.32: the verified institution's claim article and what it moved
        out["institution_claim"] = dict(claim)
    step = (state or {}).get("analysis_step") if isinstance((state or {}).get("analysis_step"), dict) else {}
    if step:                            # v79.19.34: the step's status and how its lines came (a fallback says why)
        out["analysis_step"] = {"status": step.get("status"), "error": str(step.get("error") or "")[:200],
                                # v79.19.36: the line step's candidates, roles, lead and fallback
                                **({"line_step": step["line_step"]} if step.get("line_step") else {}),
                                "counters": {k: v for k, v in (step.get("counters") or {}).items()
                                             if k.startswith(("analysis_line_", "line_step_")) or k in (
                                                 "analysis_calls", "analysis_timeouts", "analysis_failed",
                                                 "analysis_reasked", "analysis_institution_claim",
                                                 "analysis_fallback_skipped_reason")},
                                **({"civil": {"status": (step.get("civil") or {}).get("status"),
                                              "error": str((step.get("civil") or {}).get("error") or "")[:200],
                                              **({"line_step": step["civil"]["line_step"]}
                                                 if (step.get("civil") or {}).get("line_step") else {}),
                                              "malformed": [c for c in (step.get("civil") or {}).get("calls") or []
                                                            if c.get("status") == "malformed"],
                                              "failed": [c for c in (step.get("civil") or {}).get("calls") or []
                                                         if c.get("status") not in ("ok", "malformed")]}}
                                   if step.get("civil") else {}),
                                # v79.19.34: each no-JSON call kept whole (reply, raw, finish reason, budget, prompt)
                                "malformed": [c for c in step.get("calls") or [] if c.get("status") == "malformed"],
                                # v79.19.35.1: every other call that failed -- a timed-out one with its prompt
                                # (scripts/step_replay.py replays them)
                                "failed": [c for c in step.get("calls") or []
                                           if c.get("status") not in ("ok", "malformed")]}
    taken = ((verified or {}).get("analysis") or {}).get("element_from_ruling") if isinstance(verified, dict) else None
    if taken:                           # v79.19.33: the lines' elements the step drew from a checked ruling
        out["element_from_ruling"] = list(taken)
    if isinstance(verified, dict) and verified.get("frame_matters"):     # v79.19.34: the case's matters, and the
        out["frame_matters"] = list(verified["frame_matters"])            # civil part's lines beside the penal ones
        out["parts"] = [{"matter": p.get("matter"), "pretesa": p.get("pretesa") or "",
                         "lines": O.line_labels({"analysis": p.get("analysis") or {}}),
                         "claim": dict((p.get("analysis") or {}).get("institution_claim") or {})}
                        for p in verified.get("parts") or [] if isinstance(p, dict)]
    if held.get("ab"):                  # v79.19.29 (D): the writer's A/B
        out["ab"] = held["ab"]
    if held.get("call"):                # v79.19.35: the writer's real call, once
        out["call"] = held["call"]
    out["rendered"] = held.get("rendered") or ""        # v79.19.30: the procedural block the writer was given
    if state:                           # v79.19.15 (Part A): the frame's charges, each record's kept reasons
        try:
            from src.rag import case_frame
            out["charged"] = list(case_frame.charges(state))
            out["charged_keys"] = sorted(" ".join(k) for k in O.charged_keys(state)) if hasattr(O, "charged_keys") \
                else []
        except Exception as exc:        # noqa: BLE001
            out["charged"] = [f"error: {exc}"[:200]]
        out["kept"] = {label: list((rec or {}).get("kept") or []) for label, rec in (state.get("records") or {}).items()
                       if isinstance(rec, dict) and not rec.get("dropped")}
        # v79.19.17: the frame the answer read and its charge (scripts/answer_trace.py's first section)
        out["frame"] = dict(state.get("frame") or (state.get("case_frame") or {}).get("frame") or {})
        out["charge"] = dict(state.get("charge") or {})
        # v79.19.20: the rulings checked against the case before the writer -- kept / dropped, and the passages the
        # writer's message carries under its articles
        if state.get("rulings_check") is not None:
            from src.rag import rulings
            out["rulings_check"] = dict(state["rulings_check"])
            out["writer_passages"] = sum(len(v) for v in rulings.writer_passages(state.get("rulings_record")).values())
            # v79.19.35: the passages themselves, and the sentences each filter dropped (row 139's among them)
            out["passages"] = rulings.writer_passages(state.get("rulings_record"))
        record_log = ((state.get("rulings_record") or {}).get("log") or {}) if isinstance(
            state.get("rulings_record"), dict) else {}
        if record_log.get("articles"):
            totals: Dict[str, int] = {}
            for art in record_log["articles"].values():
                for f, n in ((art or {}).get("filters") or {}).items():
                    totals[f] = totals.get(f, 0) + int(n or 0)
            out["rulings_filters"] = totals
        if state.get("co_cited_lines") is not None:     # v79.19.20 (item 4): the verified lines' co-cited anchors
            out["co_cited_lines"] = list(state["co_cited_lines"])
    if held.get("fit"):                 # v79.19.15 (Part B): every fit verdict, the flow's counters; the inputs apart
        out["fit"] = fit_view(held["fit"], state)
        out["fit_inputs"] = [x["inputs"] for x in held["fit"]]
    return out


FIT_FIELDS = ("article", "fit", "verified", "reason", "ids_failed", "added_content", "cita_fatti", "cita_norma",
              "state", "failing", "quote")


def fit_view(runs: Sequence[Dict[str, Any]], state: Dict[str, Any]) -> Dict[str, Any]:
    """v79.19.15 (Part B): the fit's judgments as the recall stores them -- {"runs": n, "verdicts": [{FIT_FIELDS} of
    the last run, the fields the code has], "counters": the run's, "block_counters": the flow's fit_*}. v79.19.15
    (release): "calls", "call_cap", "not_judged"."""
    last = (runs[-1] or {}).get("result") or {}
    verdicts = [{k: r.get(k) for k in FIT_FIELDS if k in r} for r in last.get("judgments") or [] if r]
    counters = {k: v for k, v in ((state or {}).get("block_counters") or {}).items() if str(k).startswith("fit_")}
    timing = last.get("timing") or {}
    return {"runs": len(runs), "verdicts": verdicts, "counters": dict(last.get("counters") or {}),
            "block_counters": counters, "timing_s": timing.get("total_s"),
            # v79.19.15 (release): each call's deadline, size and cut; the answer's cap totals; the procedure not judged
            "calls": list(timing.get("calls") or []), "call_cap": dict(timing.get("call_cap") or {}),
            "not_judged": list(((state or {}).get("applicability") or {}).get("not_judged") or [])}


def topic_cap(topics: Sequence[Dict[str, Any]], others: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """v79.19.11 (item 5, count only): the graded-2+ articles a topic lists past its saved rows (its first
    TOPIC_ARTICLES planned, interactive_flow._topic_refs), and those of the topics spilled past TOPICS_MAX -- the same
    count as interactive_flow.topic_rows_cap, computed here so a 79.19.10 run reports it too."""
    from src.rag import interactive_flow as flow

    def graded(t: Dict[str, Any], label: str) -> int:
        try:
            return int((t.get("grades") or {}).get(label) or 0)
        except (TypeError, ValueError):
            return 0
    past: List[str] = []
    for t in topics or []:
        kept = {flow._key(r) for r in flow._topic_refs(t)}
        past += [a for a in t.get("articles") or [] if flow._key(flow._parse_label(a)) not in kept
                 and graded(t, a) >= 2 and a not in past]
    spilled = list(dict.fromkeys(a for t in others or [] if isinstance(t, dict) for a in t.get("articles") or []
                                 if graded(t, a) >= 2))
    return {"limit": flow.TOPIC_ARTICLES, "past": len(past), "articles": past, "spilled": len(spilled),
            "spilled_articles": spilled}


def article_of_section(name: str) -> str:
    """A Section name's article number, normalised: «612-bis.0.0», «612 bis», «612bis.1» -> «612-bis»."""
    from src.rag.article_suffix import normalize_number
    m = re.match(r"^\s*(\d+)\s*[-_ ]?\s*([a-zA-Z]+)?", str(name or ""))
    if not m:
        return ""
    return normalize_number(m.group(1) + (f"-{m.group(2)}" if m.group(2) else ""))


# --- one case -----------------------------------------------------------------------------------------------------------

def run_case(case: Dict[str, Any], backend: Any, round1: bool = True, writer: bool = False) -> Dict[str, Any]:
    expected = list(case["expected"])
    want = {key(x): x for x in expected}
    per_stage: Dict[str, Dict[str, Any]] = {}
    found_by: Dict[str, List[str]] = {x: [] for x in expected}
    for stage in STAGES:
        t0 = time.time()
        error = ""
        try:
            got = backend.first_read(case["text"], case["area"]) if stage == "first_read" else \
                getattr(backend, stage)(case["text"])
        except Exception as exc:        # noqa: BLE001 -- a stage that fails finds nothing, said
            got, error = [], f"{type(exc).__name__}: {exc}"[:300]
        keys = []
        for ref in got or []:
            try:
                keys.append(key(ref))
            except Exception:           # noqa: BLE001
                continue
        hits = [want[k] for k in dict.fromkeys(keys) if k in want]
        for x in hits:
            found_by[x].append(stage)
        per_stage[stage] = {"returned": len(keys), "hits": hits, "s": round(time.time() - t0, 1),
                            **({"error": error} if error else {})}
        if stage == "vector" and getattr(backend, "vector_info", None):     # v79.19.14 (a): per index
            per_stage[stage]["indexes"] = dict(backend.vector_info)
    out: Dict[str, Any] = {"id": case["id"], "area": case["area"], "set": case.get("set", ""),       # v79.19.15
                           "expected": case["expected"], "stages": per_stage,
                           "found_by": found_by, "none": [x for x in expected if not found_by[x]]}
    saved: Optional[set] = None
    if round1:
        t0 = time.time()
        try:
            r1 = backend.round1(case["text"], writer=True) if writer else backend.round1(case["text"])
        except Exception as exc:        # noqa: BLE001
            r1 = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        if "error" not in r1:
            saved = {key(r) for r in r1.get("saved") or []}
            pool = {key(r) for r in r1.get("pool") or []}
            grades = {key(label): g for label, g in (r1.get("grades") or {}).items()}
            named: Dict[str, List[str]] = {}
            where: Dict[str, List[str]] = {}
            for x in expected:
                pats = mention_patterns(x, backend.law_documents(x))
                hit = [(e, payload) for e, payload in r1.get("events") or [] if any(p.search(payload) for p in pats)]
                named[x] = list(dict.fromkeys(e for e, _ in hit))[:12]
                where[x] = list(dict.fromkeys(f"{e}.{path}" if path else e for e, payload in hit
                                              for path in mention_paths(payload, pats)))[:12]
            out["round1"] = {"saved": [x for x in expected if key(x) in saved],
                             "pool": [x for x in expected if key(x) in pool],
                             "grades": {x: grades[key(x)] for x in expected if key(x) in grades},
                             "events": named, "paths": where, "s": round(time.time() - t0, 1),
                             # v79.19.11: the noise -- the articles saved that are no expected one
                             "saved_other": sorted(f"{n} {c}" for n, c in saved - set(want)),
                             "first_read_s": r1.get("first_read_s"), "cap": r1.get("cap") or {},
                             # v79.19.12 (item 1): the grade of every saved row, the expected and the others
                             "saved_grades": {f"{k[0]} {k[1]}": grades.get(k) for k in sorted(saved)},
                             "topics": r1.get("topics"), "spilled_topics": r1.get("spilled_topics"),
                             # v79.19.13: the whole funnel, the noise too -- every article retrieved before the
                             # gates and the gate that dropped each, the funnel's counts, the pool and every grade
                             "retrieved": list(r1.get("retrieved") or []), "gate_of": dict(r1.get("gate_of") or {}),
                             "funnel": dict(r1.get("funnel") or {}),
                             "pool_all": [f"{k[0]} {k[1]}" for k in sorted(pool)],
                             "grades_all": {f"{k[0]} {k[1]}": g for k, g in sorted(grades.items())},
                             # v79.19.14: the rito's articles, an accused's general part, round 1's seconds
                             **{k: r1.get(k) for k in ("rito_procedure", "general_part_gate", "retrieval_s",
                                                       "graded_round1", "stages_s", "analysis_s",
                                                       "topic_own_family", "frame_query", "graded",
                                                       "grade3_cited", "retrieved_by", "co_cited_anchors",
                                                       "map_floor", "rerank_positions", "gates_removed",
                                                       "gates_shadow", "gates_shadow_distinctive_s", "chapter_pulls")
                                if k in r1}}
            if r1.get("writer") is not None:        # v79.19.12 (item 6): at the writer
                out["round1"]["writer"] = at_writer(r1["writer"], want)
                if r1["writer"].get("fit_inputs"):  # v79.19.15 (Part B): main() writes them to --fit-inputs
                    out["_fit_inputs"] = r1["writer"]["fit_inputs"]
            # v79.19.20 (item 4): the key articles the co-cited set alone holds (the charge's and the lines')
            out["co_cited"] = co_cited_view(r1.get("co_cited_anchors") or {},
                                            (r1.get("writer") or {}).get("co_cited_lines") or [], expected,
                                            out["round1"].get("writer") or {})
        else:
            out["round1"] = r1
    out["misses"] = classify(out, backend, saved)
    return out


def at_writer(w: Dict[str, Any], want: Dict[Tuple[str, str], str]) -> Dict[str, Any]:
    """The writer's material read against the expected articles: {"reached", "expected" (handed over), "noise" (the
    others handed over), "expected_withheld" {article: grade} (a record of an expected article not handed over),
    "lines", "records_grades" {"3": n, "2": n}, "material", "s"}."""
    given = []
    for x in w.get("given") or []:
        try:
            given.append((x, key(x)))
        except Exception:           # noqa: BLE001
            given.append((x, (x, "")))
    expected = [want[k] for _, k in given if k in want]
    noise = [x for x, k in given if k not in want]
    recs: Dict[Tuple[str, str], Any] = {}
    for label, g in (w.get("records") or {}).items():
        try:
            recs.setdefault(key(label), g)
        except Exception:           # noqa: BLE001
            continue
    handed = {k for _, k in given}
    withheld = {want[k]: g for k, g in recs.items() if k in want and k not in handed}
    grades = [g for g in (w.get("records") or {}).values()]
    return {"reached": bool(w.get("reached")), "expected": list(dict.fromkeys(expected)),
            "noise": list(dict.fromkeys(noise)), "expected_withheld": withheld, "lines": w.get("lines") or [],
            "records_grades": {"3": grades.count(3), "2": grades.count(2)}, "material": w.get("material") or {},
            "records": dict(w.get("records") or {}),          # v79.19.13: the live records, {label: grade}
            "s": w.get("s"), **({"fit": w["fit"]} if w.get("fit") else {}),      # v79.19.15 (Part B)
            **{k: w[k] for k in ("charged", "charged_keys", "kept") if k in w},   # v79.19.15 (Part A)
            **{k: w[k] for k in ("human_chars", "timings") if k in w},           # v79.19.15 (release)
            **{k: w[k] for k in ("given", "frame", "charge") if k in w},         # v79.19.17 (answer_trace)
            **{k: w[k] for k in ("rulings_check", "writer_passages", "co_cited_lines") if k in w},  # v79.19.20
            # v79.19.30: the writer's A/B (--writer-ab) -- left out of this list in 79.19.29, so both nights' A/B
            # results (79.19.29 D, 79.19.30's claims) were made and dropped
            **{k: w[k] for k in ("ab",) if k in w},
            **{k: w[k] for k in ("rendered", "procedibilita") if k in w},     # v79.19.30: the block, its querela
            **{k: w[k] for k in ("institution_claim",) if k in w},           # v79.19.32
            **{k: w[k] for k in ("element_from_ruling",) if k in w},         # v79.19.33
            **{k: w[k] for k in ("frame_matters", "parts", "analysis_step") if k in w},       # v79.19.34
            **{k: w[k] for k in ("call", "passages", "rulings_filters") if k in w}}           # v79.19.35


def co_cited_view(lead_log: Dict[str, Any], line_logs: Sequence[Dict[str, Any]], expected: Sequence[str],
                  writer: Dict[str, Any]) -> Dict[str, Any]:
    """v79.19.20 (item 4): the co-cited set read against the expected articles, before anything else judges it --
    {"leads": [{lead, rulings, cites, anchors, stage}] (round 1's charge, then the answer's lines), "set": every anchor,
    "key_in_set": the expected articles the set holds, "key_at_writer": those of them handed to the writer, "kept",
    "bypassed", "gated", "grades" (round 1's), "past_topic_limit"}."""
    leads = []
    for log, stage in [(lead_log, "round 1")] + [(x, "answer") for x in line_logs or []]:
        if log and log.get("lead"):
            leads.append({"lead": log["lead"], "rulings": int(log.get("rulings") or 0), "cites": bool(log.get("cites")),
                          "anchors": [a[0] if isinstance(a, (list, tuple)) else a for a in log.get("anchors") or []],
                          "stage": stage, **({"graded": log["graded"]} if log.get("graded") else {})})
    every = list(dict.fromkeys(a for x in leads for a in x["anchors"]))
    keys = set()
    for a in every:
        try:
            keys.add(key(a))
        except Exception:           # noqa: BLE001
            continue
    want = {}
    for x in expected:
        try:
            want[key(x)] = x
        except Exception:           # noqa: BLE001
            continue
    in_set = [x for k, x in want.items() if k in keys]
    at_writer = set(writer.get("expected") or [])
    return {"leads": leads, "set": every, "key_in_set": in_set,
            "key_at_writer": [x for x in in_set if x in at_writer],
            **{k: lead_log[k] for k in ("kept", "bypassed", "gated", "grades", "past_topic_limit", "added")
               if lead_log.get(k)}}


def classify(result: Dict[str, Any], backend: Any, saved: Optional[set]) -> List[Dict[str, Any]]:
    """Each expected article not saved (no round 1: found by no stage), with its class (CLASSES, first match) and what
    decided it."""
    out = []
    r1 = result.get("round1") or {}
    for x in result["expected"]:
        if saved is not None and key(x) in saved:
            continue
        if saved is None and result["found_by"][x]:
            continue
        forms = _safe(lambda: backend.graph_forms(x), [])
        miss: Dict[str, Any] = {"article": x, "tags": result["expected"][x], "found_by": result["found_by"][x],
                                "graph_forms": forms[:4]}
        if not forms:
            miss["class"] = "not_in_graph"
            miss["documents"] = _safe(lambda: backend.law_documents(x), [])
        elif result["found_by"][x] or x in (r1.get("pool") or []):
            miss["class"] = "cut_before_rows"
            miss["events"] = (r1.get("events") or {}).get(x) or []
            miss["paths"] = (r1.get("paths") or {}).get(x) or []
            if x in (r1.get("grades") or {}):
                miss["grade"] = r1["grades"][x]
            miss["in_pool"] = x in (r1.get("pool") or [])
            miss["cut"] = cut_reason(miss, bool(r1))
        elif not _safe(lambda: backend.registered(x), True):
            miss["class"] = "unregistered_law"
        else:
            looked = _safe(lambda: backend.lookup(x), {})
            miss["lookup"] = looked
            miss["class"] = "name_form" if looked and not any(looked.values()) else "not_reached"
        out.append(miss)
    return out


# the events that cut (a gate, a cap, the grading) -- the others only mention the article
_CUT_EVENT_RE = re.compile(r"gate|cap|cutoff|prefilter|funnel|demot|hypothes|applicability|scope|family|special_law|"
                           r"matter|area|fusion", re.IGNORECASE)


def cut_reason(miss: Dict[str, Any], round1: bool = True) -> str:
    """Where a found article was lost before the saved rows: graded below a topic's 2; graded 2+ but past its topic's
    saved rows (TOPIC_ARTICLES) or its topic past TOPICS_MAX; in the pool, never graded (the prefilter, the cap); else
    before the pool -- the cutting events that name it."""
    if not round1:
        return "round 1 not run"
    grade = miss.get("grade")
    if miss.get("in_pool") and isinstance(grade, int) and grade < 2:
        return f"graduato {grade}: nessun tema (ne serve 2)"
    if miss.get("in_pool") and isinstance(grade, int):
        return f"graduato {grade}: oltre le righe salvate del tema (TOPIC_ARTICLES / TOPICS_MAX)"
    if miss.get("in_pool"):
        return "nel pool, non graduato (prefiltro / tetto)"
    cut = [e for e in miss.get("paths") or miss.get("events") or [] if _CUT_EVENT_RE.search(e)]
    return "prima del pool: " + (", ".join(cut) if cut else "nessun evento lo nomina")


def mention_paths(payload: str, pats: Sequence["re.Pattern"]) -> List[str]:
    """The key paths («capped», «dropped[3].article») of an event's JSON payload that name the article; [""] when the
    payload is no JSON (the whole event names it)."""
    try:
        data = json.loads(payload)
    except Exception:           # noqa: BLE001
        return [""]
    out: List[str] = []

    def walk(x: Any, path: str) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{path}.{k}" if path else str(k))
                if any(p.search(str(k)) for p in pats):         # the article as a key («{"641 c.p.c.": 1}»)
                    out.append(path or "(chiave)")
        elif isinstance(x, list):
            if any(p.search(json.dumps(x, ensure_ascii=False)) for p in pats) and len(x) == 2 and \
                    all(isinstance(y, str) for y in x):
                out.append(path)
                return
            for v in x:
                walk(v, path)
        elif isinstance(x, str) and any(p.search(x) for p in pats):
            out.append(path)
    walk(data, "")
    return list(dict.fromkeys(out)) or [""]


def _safe(fn, default):
    try:
        return fn()
    except Exception:           # noqa: BLE001
        return default


# --- the report ---------------------------------------------------------------------------------------------------------

def load_cases(path: str) -> List[Dict[str, Any]]:
    """1 Dec 2026: a case file's cases ({"cases": [{id, area, set, text, expected {label: [tags]}}]}), CASES' shape --
    a case without its fields is refused."""
    with open(path, encoding="utf-8") as fh:
        cases = json.load(fh)["cases"]
    for c in cases:
        missing = [k for k in ("id", "area", "text", "expected") if not c.get(k)]
        if missing:
            raise ValueError(f"{c.get('id') or '?'}: no {', '.join(missing)}")
    return cases


def summary(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = sum(len(r["expected"]) for r in results)
    per_stage = {s: sum(len(r["stages"][s]["hits"]) for r in results) for s in STAGES}
    none = sum(len(r["none"]) for r in results)
    saved = sum(len((r.get("round1") or {}).get("saved") or []) for r in results)
    classes = {c: sum(1 for r in results for m in r["misses"] if m["class"] == c) for c in CLASSES}
    tags: Dict[str, Dict[str, int]] = {}
    for r in results:
        for x, ts in r["expected"].items():
            for t in ts or ["(nessuno)"]:
                row = tags.setdefault(t, {"articles": 0, "found": 0, "saved": 0})
                row["articles"] += 1
                row["found"] += int(bool(r["found_by"][x]))
                row["saved"] += int(x in ((r.get("round1") or {}).get("saved") or []))
    other = sum(len((r.get("round1") or {}).get("saved_other") or []) for r in results)
    past = sum(int(((r.get("round1") or {}).get("cap") or {}).get("past") or 0) for r in results)
    spilled = sum(int(((r.get("round1") or {}).get("cap") or {}).get("spilled") or 0) for r in results)
    out = {"cases": len(results), "articles": total, "per_stage": per_stage, "found_by_none": none,
           "round1_saved": saved, "round1_saved_other": other, "misses": sum(len(r["misses"]) for r in results),
           "classes": classes, "tags": tags, "past_topic_rows": past, "spilled_topics": spilled}
    co = [r["co_cited"] for r in results if r.get("co_cited") is not None]
    if co:                              # v79.19.20 (item 4): the co-cited set alone
        leads = [x for c in co for x in c.get("leads") or []]
        out["co_cited"] = {"cases": len(co), "cases_with_lead": sum(1 for c in co if c.get("leads")),
                           "key_in_set": sum(len(c.get("key_in_set") or []) for c in co),
                           "key_at_writer": sum(len(c.get("key_at_writer") or []) for c in co),
                           "anchors": sum(len(c.get("set") or []) for c in co),
                           "leads": len(leads),
                           "leads_below_min": sum(1 for x in leads if x["rulings"] < MIN_CO_RULINGS),
                           "leads_no_cites": sum(1 for x in leads if not x["cites"]),
                           "leads_no_cites_list": [x["lead"] for x in leads if not x["cites"]]}
    grade_count = saved_grade_counts(results)
    if grade_count:                     # v79.19.12 (item 1)
        out["saved_grades"] = grade_count
    writers = [(r.get("round1") or {}).get("writer") for r in results]
    if any(w is not None for w in writers):     # v79.19.12 (item 6)
        ws = [w or {} for w in writers]
        out["writer"] = {"reached": sum(1 for w in ws if w.get("reached")),
                         "expected": sum(len(w.get("expected") or []) for w in ws),
                         "noise": sum(len(w.get("noise") or []) for w in ws),
                         "noise_max": max((len(w.get("noise") or []) for w in ws), default=0),
                         "expected_withheld": sum(len(w.get("expected_withheld") or {}) for w in ws),
                         "records_grades": {g: sum(int((w.get("records_grades") or {}).get(g) or 0) for w in ws)
                                            for g in ("3", "2")}}
    return out


def saved_grade_counts(results: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """v79.19.12 (item 1): the saved rows by grade -- {"expected": {"3", "2", "other"}, "noise": {...}}; {} for a run
    that kept no grade of the noise (79.19.11's output: the expected only)."""
    if not any("saved_grades" in (r.get("round1") or {}) for r in results):
        return {}
    out = {"expected": {"3": 0, "2": 0, "other": 0}, "noise": {"3": 0, "2": 0, "other": 0}}
    for r in results:
        r1 = r.get("round1") or {}
        want = {key(x) for x in r["expected"]}
        for label, g in (r1.get("saved_grades") or {}).items():
            side = out["expected" if key(label) in want else "noise"]
            side[str(g) if g in (2, 3) else "other"] += 1
    return out


def markdown(results: Sequence[Dict[str, Any]], head: str = "") -> str:
    s = summary(results)
    lines = [f"# Retrieval recall{(' -- ' + head) if head else ''}", "",
             f"{s['cases']} synthetic cases, {s['articles']} expected articles.", "",
             "## Per stage (expected articles each stage returns)", "",
             "| stage | hits | of |", "|---|---|---|"]
    lines += [f"| {st} | {s['per_stage'][st]} | {s['articles']} |" for st in STAGES]
    lines += [f"| no stage | {s['found_by_none']} | {s['articles']} |",
              f"| round 1 saved rows | {s['round1_saved']} | {s['articles']} |", "",
              "## Miss classes", "", "| class | misses |", "|---|---|"]
    lines += [f"| {c} | {s['classes'][c]} |" for c in CLASSES]
    lines += ["", "## Per case: expected saved, the noise (non-expected saved), the topic rows cap (item 5)", "",
              "| case | expected saved | non-expected saved | graded 2+ past the topic's rows | in spilled topics "
              "| first-read search s |", "|---|---|---|---|---|---|"]
    for r in results:
        r1 = r.get("round1") or {}
        cap = r1.get("cap") or {}
        lines.append(f"| {r['id']} | {len(r1.get('saved') or [])}/{len(r['expected'])} | {len(r1.get('saved_other') or [])}"
                     f" | {cap.get('past', '')} (limit {cap.get('limit', '')}) | {cap.get('spilled', '')} "
                     f"| {r1.get('first_read_s', '')} |")
    lines += [f"| all | {s['round1_saved']}/{s['articles']} | {s['round1_saved_other']} | {s['past_topic_rows']} | "
              f"{s['spilled_topics']} | |"]
    if s.get("saved_grades") or s.get("writer"):     # v79.19.12 (items 1, 6)
        lines += ["", "## Per case: the saved rows' grades (item 1) and the writer's material (item 6)", "",
                  "| case | expected saved g3/g2 | noise saved g3/g2 | topics kept/spilled | expected at the writer "
                  "| noise at the writer | expected withheld (grade) | lines | writer s |", "|---|---|---|---|---|---|---|---|---|"]
        for r in results:
            r1 = r.get("round1") or {}
            want = {key(x) for x in r["expected"]}
            g = {"e3": 0, "e2": 0, "n3": 0, "n2": 0}
            for label, grade in (r1.get("saved_grades") or {}).items():
                side = "e" if key(label) in want else "n"
                if grade in (2, 3):
                    g[f"{side}{grade}"] += 1
            w = r1.get("writer") or {}
            withheld = ", ".join(f"{a} ({gr})" for a, gr in (w.get("expected_withheld") or {}).items())
            lines.append(f"| {r['id']} | {g['e3']}/{g['e2']} | {g['n3']}/{g['n2']} | {r1.get('topics', '')}/"
                         f"{r1.get('spilled_topics', '')} | "
                         + (f"{len(w.get('expected') or [])} | {len(w.get('noise') or [])} | {withheld} | "
                            f"{', '.join(w.get('lines') or [])} | {w.get('s', '')} |" if w else " | | | | |"))
        if s.get("writer"):
            sw = s["writer"]
            lines.append(f"| all | | | | {sw['expected']} | {sw['noise']} (max {sw['noise_max']}) | "
                         f"{sw['expected_withheld']} | | |")
    if s.get("co_cited"):               # v79.19.20 (item 4)
        sc = s["co_cited"]
        lines += ["", "## Co-cited anchors (item 4): the set alone, before any gate or grade", "",
                  f"{sc['key_in_set']} key articles in the co-cited sets ({sc['anchors']} anchors over "
                  f"{sc['cases_with_lead']} cases with a lead), {sc['key_at_writer']} of them at the writer. Leads: "
                  f"{sc['leads']}; with fewer than {MIN_CO_RULINGS} citing rulings: {sc['leads_below_min']}; of a "
                  f"law the CITES edges do not know (a special law): {sc['leads_no_cites']}"
                  + (f" ({', '.join(sc['leads_no_cites_list'])})" if sc['leads_no_cites_list'] else "") + ".", "",
                  "| case | leads (rulings) | anchors | key in the set | key at the writer | round 1 grades | "
                  "passed (gate) | taken out (gate) |", "|---|---|---|---|---|---|---|---|"]
        for r in results:
            c = r.get("co_cited")
            if c is None:
                continue
            leads = ", ".join(f"{x['lead']} ({x['rulings']}{'' if x['cites'] else ', no CITES'}"
                              f"{', ' + x['stage'] if x['stage'] != 'round 1' else ''})" for x in c.get("leads") or [])
            grades = ", ".join(f"{a} {g}" for a, g in (c.get("grades") or {}).items())
            passed = "; ".join(f"{g}: {', '.join(v)}" for g, v in (c.get("bypassed") or {}).items())
            out_ = ", ".join(f"{a} ({g})" for a, g in (c.get("gated") or {}).items())
            lines.append(f"| {r['id']} | {leads or '-'} | {len(c.get('set') or [])} | "
                         f"{len(c.get('key_in_set') or [])}/{len(r['expected'])} "
                         f"{', '.join(c.get('key_in_set') or [])} | {len(c.get('key_at_writer') or [])} | {grades} | "
                         f"{passed} | {out_} |")
    lines += ["", "## By tag", "", "| tag | articles | found by a stage | saved |", "|---|---|---|---|"]
    lines += [f"| {t} | {v['articles']} | {v['found']} | {v['saved']} |" for t, v in sorted(s["tags"].items())]
    lines += ["", "## Per case", ""]
    for r in results:
        lines += [f"### {r['id']} ({r['area']})", "", "| article | " + " | ".join(STAGES) + " | saved | miss class |",
                  "|---" * (len(STAGES) + 3) + "|"]
        misses = {m["article"]: m for m in r["misses"]}
        r1 = r.get("round1") or {}
        for x in r["expected"]:
            cells = ["x" if st in r["found_by"][x] else "" for st in STAGES]
            saved = "x" if x in (r1.get("saved") or []) else ("" if "saved" in r1 else "n/a")
            m = misses.get(x) or {}
            why = m.get("class", "")
            if why == "cut_before_rows":
                why += f" ({m.get('cut') or cut_reason(m)})"
            lines.append(f"| {x} | " + " | ".join(cells) + f" | {saved} | {why} |")
        errors = {st: v["error"] for st, v in r["stages"].items() if v.get("error")}
        if errors or r1.get("error"):
            lines.append("")
            lines += [f"- {st} failed: {e}" for st, e in errors.items()]
            if r1.get("error"):
                lines.append(f"- round 1 failed: {r1['error']}")
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None, backend: Any = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env", help="an env file to load first (dotenv; already exported variables win)")
    ap.add_argument("--cases", help="comma-separated case ids (default: all)")
    ap.add_argument("--out", help="the JSON results")
    ap.add_argument("--md", help="the markdown report (default: printed)")
    ap.add_argument("--no-round1", action="store_true", help="the stages only, not round 1 as a whole")
    ap.add_argument("--writer", action="store_true", help="v79.19.12: on to the writer's material (single_shot, the "
                    "writer's call not made)")
    ap.add_argument("--writer-ab", action="store_true", help="v79.19.29 (D): with --writer, the writer's real call "
                    "made twice on the same material -- WRITER_THINKING on and off -- its seconds and checks kept")
    ap.add_argument("--writer-call", action="store_true", help="v79.19.35: with --writer, the writer's real call made "
                    "once, as the answer makes it -- its seconds, checks (the rulings ungrounded), rulings given and cited")
    ap.add_argument("--ab-flag", default="WRITER_THINKING", help="v79.19.30: the flag --writer-ab turns on and off "
                    "(CLAIMS_FIRST: the claims path)")
    ap.add_argument("--head", default="", help="a line for the report's title")
    ap.add_argument("--fit-inputs", help="v79.19.15: the fit's inputs per case (the flip check reads them)")
    ap.add_argument("--from-json", help="render the report of an earlier --out file (no graph, no model)")
    ap.add_argument("--case-file", help="1 Dec 2026: the cases of this json ({\"cases\": [...]}, CASES' fields) "
                    "instead of CASES -- the matter map's synthetic cases, tests/data/matter_cases.json")
    ap.add_argument("--stability", type=int, default=1, help="v79.19.36 (D): each case run N times in a row (with "
                    "--writer: the step's lead each time) -- per case whether the lead is identical, and the total; "
                    "key / noise per run and over all")
    args = ap.parse_args(argv)
    if args.writer_ab:                  # v79.19.29 (D): the A/B is made at the writer
        args.writer = True
        WRITER_AB.update(on=True, n=0, flag=args.ab_flag)
    elif args.writer_call:              # v79.19.35: the real call, once
        args.writer = True
        WRITER_AB.update(on=True, n=0, once=True)
    if args.from_json:
        with open(args.from_json, encoding="utf-8") as fh:
            results = json.load(fh)["results"]
        for r in results:
            for m in r["misses"]:
                if m["class"] == "cut_before_rows":
                    m["cut"] = cut_reason(m, bool(r.get("round1")))
        text = markdown(results, args.head) + stability_markdown(results)
        if args.md:
            with open(args.md, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        else:
            print(text)
        return {"summary": summary(results), "results": results}
    if args.env:
        from dotenv import load_dotenv
        load_dotenv(args.env)
    wanted = [x.strip() for x in (args.cases or "").split(",") if x.strip()]
    cases = [c for c in (load_cases(args.case_file) if args.case_file else CASES) if not wanted or c["id"] in wanted]
    backend = backend or GraphBackend()
    results = []
    fit_inputs: Dict[str, Any] = {}
    n_runs = max(1, int(args.stability or 1))
    for case in cases:
        for k in range(1, n_runs + 1):  # v79.19.36 (D): --stability N, each case N times in a row
            results.append(run_case(case, backend, round1=not args.no_round1, writer=args.writer))
            if n_runs > 1:
                results[-1]["run"] = k
            got = results[-1].pop("_fit_inputs", None)
            if got is not None and args.fit_inputs:
                fit_inputs[case["id"] if n_runs == 1 else f"{case['id']}#{k}"] = got
                with open(args.fit_inputs, "w", encoding="utf-8") as fh:
                    json.dump(fit_inputs, fh, ensure_ascii=False)
            if args.out:                # each case saved as it ends
                with open(args.out, "w", encoding="utf-8") as fh:
                    json.dump(output(results), fh, ensure_ascii=False, indent=1)
    text = markdown(results, args.head) + stability_markdown(results)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    return output(results)


def output(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The JSON: the summary over every result; with --stability, each run's summary and the leads' stability."""
    out: Dict[str, Any] = {"summary": summary(results)}
    runs = sorted({r["run"] for r in results if r.get("run")})
    if runs:
        out["runs"] = {str(k): summary([r for r in results if r.get("run") == k]) for k in runs}
        out["stability"] = stability(results)
    out["results"] = list(results)
    return out


def lead_of(r: Dict[str, Any]) -> str:
    """The step's leading line in a result (the writer view's first line), "" without one."""
    w = (r.get("round1") or {}).get("writer") or {}
    return str((w.get("lines") or [""])[0] or "")


def stability(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """v79.19.36 (D): per case its runs' leads, whether identical (every run with the same lead, none empty) -- and the
    total of cases with the lead identical."""
    by_case: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        if r.get("run"):
            by_case.setdefault(r["id"], []).append(r)
    cases = []
    for cid, rs in by_case.items():
        rs = sorted(rs, key=lambda x: x["run"])
        leads = [lead_of(x) for x in rs]
        fallbacks = [bool((((x.get("round1") or {}).get("writer") or {}).get("analysis_step") or {}).get(
            "line_step", {}).get("fallback")) for x in rs]
        cases.append({"id": cid, "runs": len(rs), "leads": leads, "fallbacks": fallbacks,
                      "identical": len(set(leads)) == 1 and bool(leads[0])})
    return {"cases": cases, "identical": sum(1 for c in cases if c["identical"]), "total": len(cases)}


def stability_markdown(results: Sequence[Dict[str, Any]]) -> str:
    st = stability(results)
    if not st["cases"]:
        return ""
    lines = ["", f"## Stability: the lead identical in {st['identical']} of {st['total']} cases", "",
             "| case | runs | leads | identical | fallbacks |", "|---|---|---|---|---|"]
    lines += [f"| {c['id']} | {c['runs']} | {' / '.join(x or '—' for x in c['leads'])} | "
              f"{'yes' if c['identical'] else 'no'} | {sum(c['fallbacks'])} |" for c in st["cases"]]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
