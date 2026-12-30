# SunnitAI-V2: what it does not do, or does only partly

This page is for the product owner, the lawyer who scores the answers, and the engineers. It lists what the system
does not do, or does only in part, so its answers are read correctly. Every limit below comes from the code or its
comments. The reference `path:NAME` points to the constant, function or copy text that sets it. If a number is
given, it is the constant's value in this checkout.

Some behaviour depends on feature flags read from the server's `.env` (`src/rag/feature_flags.py`). This page
describes the case-first single shot (`CASE_FIRST_SINGLE_SHOT`). Where the lawyer's method (`LAWYER_METHOD`) matters,
the page says so. Its default in the code is false, and the nightly needs it on (`scripts/nightly_sim.py` docstring).

---

## 1. What the system answers and what it refuses

The intake reads every request once and picks one route (`src/rag/intake.py:ROUTES`, `route_of`):

| deliverable | route | what the user gets |
|---|---|---|
| `parere` | `case_first` | the single-shot parere (`src/rag/interactive_flow.py:single_shot`) |
| `atto` | `generation` (or `document` when an upload is to be filled) | a drafted act |
| `revisione_documento` | `document`, or `rag` without an upload | an analysis of the upload, or the plain answer |
| `cenni`, `quesito`, `calcolo`, `altro` | `rag` | the plain RAG answer, not a parere |
| `ricerca_giurisprudenza` | `out_of_scope` | a fixed refusal |

- **Case-law research is refused.** A request for sentenze, massime or orientamenti goes to
  `out_of_scope` (`src/rag/intake.py:ROUTES`). The user gets `src/rag/interaction_copy.py:CASE_LAW_OUT_OF_SCOPE`:
  «La ricerca di giurisprudenza (sentenze, massime, orientamenti) non rientra tra le richieste che gestisco…». The
  rule does not fire when the same message also asks for a parere or a defence
  (`src/rag/intake.py:deliverable_rule`).
- **A matter is refused only when no law of it is loaded.** `data/out_of_corpus_matters.json` «matters» lists the
  matters the intake checks: `tributario`, `fallimentare` (read by `src/rag/out_of_corpus.py`). A parere on one of
  them is refused only when no primary statute loaded in the graph belongs to it (`out_of_corpus.laws_of`: a document
  whose `data/special_laws.json` entry's family is one of the matter's rito families; circulars, forms and contract
  templates do not count), or when «force_refused» names it (empty by default). With the laws loaded on 10 Dec 2026
  both matters are answered. A refused parere gets `src/rag/interaction_copy.py:OUT_OF_CORPUS_MATTER`: «La materia
  {materia} non rientra nelle fonti che consulto…», built in `src/chatbot/api.py:_out_of_scope_reply`.
  - The refusal fires only when the *rules* or the verified case frame found the rito (confidence `rule` or `frame`).
    If the model found it, the request is not refused (`src/rag/intake.py:route_of`). When the graph's names could
    not be read, only a forced matter is refused.
  - Since 79.19.40.12 the tax laws D.P.R. 602/1973, d.lgs. 471/1997 and 472/1997, D.P.R. 131/1986 and d.lgs.
    346/1990 have their `data/special_laws.json` entries and count for the tax matter. The reati tributari law is in
    the penal family.
  - Each matter has a readiness record (data «readiness», filled by `scripts/corpus_health.py --readiness`): the
    laws loaded, their completeness, the frame's own sides, the rite's articles, the time-limit blocks, the map rows,
    the rulings linked to its statutes. It never refuses. On 10 Dec 2026, tributario lacks its rite articles, time
    limits and linked rulings (its sides are the ricorrente, the taxpayer, and the resistente, the tax office, since
    79.19.40.12); fallimentare lacks its own sides, time limits, map rows and linked rulings. An opinion on either
    carries the «Limiti delle fonti» block, printed by code (data «limits», a draft for the lawyer), listing these
    gaps and, for the case, no map row its words name or no ruling linked to its lines.
  - A matter with neither rite articles nor time-limit blocks (tributario today) gets no term and no procedural step
    from the writer: the writer is told to state none, the procedural section prints «Termini e adempimenti
    processuali della materia … non sono disponibili nel corpus» (data/opinion_note.json «procedure_unavailable», a
    draft), and the term check removes a sentence that states a term anyway (`opinion_writer.checks`, «terms_removed»).
    A procedural step written with no term in it is left to the instruction (79.19.40.12).
  - A request to draft an act (`atto`) on either matter is never refused: it takes the generation route.
  - A *question* or a *calculation* on a tax matter is not refused. It gets the plain answer, whose calculation gate
    reaches the tax calculators (`src/rag/intake.py:route_of` docstring).
- **How current a law's text is, is read from the corpus.** `data/corpus_expected.json` «currency» holds, per loaded
  statute, the date its text is current to (a Normattiva print's «Vigente al», an edition's own date, the file
  name's date), its status (only `vigente` from a print's «Vigente al»; `sostituita`, `abrogata`, `non ancora in
  vigore` from a note or a later law that speaks of the law as a whole) and the passage each value was read from
  (`scripts/law_currency.py`, offline; rerun after any load). A law with no supporting passage has the field empty:
  on 10 Dec 2026, 25 statutes have no date and 81 no status. The graph stores no load day; it comes from the BE
  ingest log (`scripts/ingest_load_days.py`, run on be2) and is printed as the loading day, never as the date the
  text is current to. Since 79.19.40.12, 70 of the 102 laws have a load day; 11 have neither a date nor a load day
  (the log starts on 21 Jul 2026; among them the Codice Civile, c.p.c., c.p.p., the Costituzione). With `SOURCES_CURRENCY` on, an opinion and a follow-up end with the «Fonti normative e
  aggiornamento dei testi» block (data/sources_block.json, a draft for the lawyer).
- **A law not yet in force is never a line or a source (79.19.40.13).** A law is not yet in force when its own record
  says «non ancora in vigore» (from its date; with no date, never), or when the record of the law it replaces names it
  with a date still to come (the replacing law found by its citation among the loaded names). Its rows leave the
  retrieval and the follow-up's search (`law_currency.gate_rows`, logged «not_in_force»; a named article is answered
  «non ancora in vigore per questo caso»), and the sources block leaves it out. From its date it is used. The law it
  replaces warns before the date that it is in force and will be replaced, naming the new law; from the date it gets
  the «sostituita» warning. The day is the request's (`FACT_SIGNALS_TODAY` in tests).
  - **Facts before the change.** For a case whose facts predate the date, the law in force at the time of the facts
    is used and the sources block says so. The facts' date is the earliest date the case states, or a tax year
    («anno d'imposta 2022»: its 1 Jan), as `lawyer_method.fact_date` reads it. A case that states no date is taken as
    current. Limit: a procedural law follows the date of the act (tempus regit actum), not of the facts; the rule
    does not tell them apart, and the lawyer must check it.
  - Only the rows the retrieval, the follow-up's search and the sources block see are filtered. An article fetched
    by another path (the code's rite and calculation rows) is a code's: no tax testo unico comes that way.
  - The eight tax testi unici (D.Lgs. 10/2026, 117/2026, 123/2025, 141/2026, 173/2024, 174/2024, 175/2024,
    33/2025) have citation entries under the exact names Flav wrote. Seven of them (no PDF for 174/2024) are stored
    «non ancora in vigore» from 1 Jan 2027, read by code from each PDF's own clause («Le disposizioni del presente
    testo unico si applicano (a decorrere) dal 1° gennaio 2027»: `scripts/law_currency.py --own-application`), so
    they are no line from the moment they are loaded. They are not loaded yet on 10 Dec 2026.
- **The EU treaties (79.19.40.13).** The loaded «UNIONE EUROPEA TRATTATI CARTA DEI DIRITTI FONDAMENTALI» is one
  document for three acts whose article numbers overlap (TUE 1-55, TFUE 1-358, Charter 1-54): «art. 47» cannot say
  which. `scripts/eu_treaties_split.py` cuts the EUR-Lex consolidated print into the TUE, the TFUE and the Charter
  (protocols, annexes, declarations and tables in a fourth file, not loaded); the three are cited «TUE», «TFUE»,
  «CDFUE». Until Flav replaces the combined Document (the script's dry run prints the commands), it stays mapped.
- **A law's title becomes its citation, an institute's name does not (79.19.40.14).** The printed text turns a loaded
  law's archive name into its citation (`corpus_laws.cite_titles`: «Testo Unico sugli Stupefacenti» -> «d.P.R.
  309/1990»). A name that does not itself name an act («Negoziazione Assistita», «Mediazione Civile e Commerciale»,
  «Contratto a Tutele Crescenti») is also an institute's name: it becomes the citation only as the archive writes it,
  capitals included, or with its loading year, or in brackets as the archive writes it; «la negoziazione assistita
  obbligatoria» stays words. A name opening with a kind of act («Legge …», «Codice …», «Testo unico …», «Statuto …»)
  is replaced in any case, as before.
- **Article numbers to 31 (79.19.40.14).** The shared suffix table (V2 `src/rag/article_suffix.py`, BE
  `parsing_utils/article_suffix.py`, identical) reads «triciessemel» («tricies semel», «untricies»): 69-tricies and
  69-triciessemel are two articles; the same prints' one-word 28, 29, 32 and 33 («viciesocties», «viciesnovies»,
  «triciesbis», «triciester») are read too. Numbers past 33 are not in the table.
- **Short questions get a plain answer, not a parere.** A single question of at most
  `src/rag/intake.py:QUESTION_MAX_WORDS` = 35 words with no facts is a `quesito`. A message naming an article in at
  most `ARTICLE_ONLY_MAX_WORDS` = 15 words is read as a request to explain it. Both get the RAG answer, which does
  not have the parere's sections or checks.
- **When the intake is unsure.** Rules run first, then one model call fills only the fields the rules left empty.
  Anything still empty takes a default: parere for a narrated case, `pre_filing` for the stage, and `sconosciuto`
  for role and rito (`src/rag/intake.py` docstring). A wrong default changes the route or the posture of the answer.
- **The document after an answer** reuses the last answer's text as the draft. It is never a fresh draft
  (`src/chatbot/api.py:_interactive_document`). It is headed «BOZZA DOCUMENTO (richiede revisione da parte
  dell'avvocato)».

## 2. Corpus limits

- **The answer cites only what the graph holds.** Articles come from retrieval over the Neo4j graph. A follow-up
  message reads no corpus: the parere is updated from the analysis cached in the session
  (`src/rag/interactive_flow.py` docstring, item 1). That session state expires after
  `src/rag/interactive_flow.py:TTL_HOURS` = 24.
- **Special laws need a domain signal.** The special-law codes are listed in `data/special_laws.json`: codice della
  strada, codice del consumo, the testi unici (TUB, TUF, edilizia, immigrazione, stupefacenti, sicurezza sul
  lavoro, enti locali, TUIR), d.lgs. 231/2001, d.lgs. 11/2010, and the regulations listed in the next bullet. An
  article from one of these laws becomes a candidate only when the case shows its domain signal or the user names
  the article (`src/rag/special_laws.py:gate`). If the case is relevant but the facts do not trigger the signal, the
  law is left out. The file itself says its list and expressions are a draft and that the corpus's document names
  must be checked on the server (`data/special_laws.json:_about`).
- **Regulations are excluded unless listed or named.** The EU and Banca d'Italia regulations in
  `data/special_laws.json` are DORA, GDPR, Reg. 692/2014, Direttiva 94/25/CE, the Regolamento generale and Provv.
  2022/1917 of the Banca d'Italia. Each needs its own entry and signal. A regulation with no entry never reaches
  grading unless the user names it (`data/special_laws.json:_about`, v75).
- **The labour rito's articles need the labour rito.** The c.p.c. articles of the labour rito (409-447) are used only
  when the case's rito is «lavoro», or when the user names them (`src/rag/special_laws.py:labour_gate`).
- **Some laws are known to be missing.** `data/ingestion_tier1.json` lists governing laws the answers need that the
  corpus lacks:
  - D.Lgs. 11/2010 on payment services (phishing, card and transfer fraud), status «da ingerire»
  - D.L. 11/2009 (ammonimento del questore, atti persecutori), status «da verificare nel corpus: se assente, da
    ingerire»

  For labour, d.lgs. 66/2003 and l. 300/1970 had no primary document on 28 Oct. Their standard articles (Statuto
  artt. 7, 18; d.lgs. 66/2003 artt. 3, 5, 10; d.lgs. 23/2015 art. 3; d.lgs. 81/2015 artt. 19, 21, 42) are cited by
  reference and rubrica, never with their text (`src/rag/ccnl_path.py:FRAMEWORK_REFERENCES`).
- **What happens with a law or article not in the graph:**
  - A hypothesis that no retrieved article supports is listed as «Ipotesi da verificare (nessuna norma trovata le
    sostiene ancora)» and never asserted (`src/rag/interaction_copy.py:UNANCHORED_TITLE`).
  - An article whose text was not read gets no commi in `article_citations`, and it is not listed at all if it has no
    rows either (`src/rag/interactive_flow.py:article_citations`). Its terms read «testo non letto, termini da
    verificare» (`src/rag/interaction_copy.py:STORE_TERM_UNREAD`). Procedibilità and competenza read «da verificare
    (non lette dal testo dell'articolo)» (`PROCEDURE_UNKNOWN`).
  - Under the lawyer's method, if the main article's text was not retrieved, the method is not applied and the
    answer says so: «il testo dell'art. … non è stato recuperato»
    (`src/rag/lawyer_method.py:NOT_APPLIED`, `NOT_APPLIED_WHY["unread"]`).

## 3. Answer limits

### Caps

| what | constant | value |
|---|---|---|
| topics fully covered by a single-shot parere | `src/rag/interactive_flow.py:SINGLE_SHOT_TOPICS` | 5 (at least `SINGLE_SHOT_TOPICS_MIN` = 3 where as many exist) |
| articles in the single-shot answer | `src/rag/interactive_flow.py:SINGLE_SHOT_ARTICLES` | 15 |
| norm blocks written in the body | `src/rag/interactive_flow.py:BODY_BLOCKS_MAX` | 7 |
| «Altri profili» lines | `src/rag/interactive_flow.py:OTHER_PROFILES_MAX` | 5 |
| «Punti da precisare» block | `src/rag/interactive_flow.py:OPEN_POINTS_MAX` | 0 (no block) |
| alternative qualifications searched | `src/rag/interactive_flow.py:ALTERNATIVES_MAX` | 3 |
| requisites linked to the facts per topic | `src/rag/issue_records.py:LINK_REQUISITES_MAX` | 36 |
| method facts: certi / ipotizzabili / mancanti | `src/rag/lawyer_method.py:FACTS_MAX` | 12 / 8 / 8 |
| objections (method) | `src/rag/lawyer_method.py:OBJECTIONS` | 3 |
| «Sintesi della soluzione» (method) | `src/rag/lawyer_method.py:SUMMARY_LINES` | 5 sentences |

What the caps mean for the reader:

- **Topics past the cap.** They appear only as one line each under «Altri profili (non trattati, salvo che tu lo
  chieda)» (`src/rag/interactive_flow.py:covered_topics`, `src/rag/interaction_copy.py:OTHER_PROFILES_TITLE`). They
  are not analysed.
- **Norms past the seven blocks.** They are not discussed in the text. They appear in the article citations with the
  reason «non trattata nel testo: il parere svolge le norme più rilevanti, fino a sette»
  (`src/rag/interaction_copy.py:LINE_REASON_CAPPED`).
- **Articles past the single-shot cap.** They appear as «tema «…», oltre il limite di {cap} articoli»
  (`LINE_REASON_CAP`).
- **Which norms win a block.** The ranking is fixed (`src/rag/interactive_flow.py:block_rank`): the main anchor first,
  then «applicabile», then «da provare» with an element proven, then articles the user named, then the rest. A
  relevant norm can be pushed out by the cap.

### «da verificare»

- **Missing facts.** The parere never asks the user a question in its text. A fact the case does not state, where
  it matters, is written as «da verificare: il caso non dice …» (`src/rag/interaction_copy.py:OPEN_POINT`,
  `OPEN_POINTS_WRITER_RULE`).
- **Open legal characterisations** carry the status «da verificare» (`QUALIFIED_STATUS`). The parere argues them
  rather than asking for them.
- **Ambiguous terms.** When a comma gives two numbers for the same act, the comma is quoted, no number is chosen,
  and the decorrenza is «da verificare» (`src/rag/interaction_copy.py:AMBIGUOUS_TERM`, `STORE_TERM_LINE`).
- **Under the lawyer's method,** every «da verificare» marker is moved out of the body into the last section, «Punti
  da verificare» (`src/rag/lawyer_method.py:collect_points`). An unproven circumstance is marked «da verificare: i
  requisiti dell'art. …» (`CLAIM_MARK`).

A «da verificare» point is an admitted gap. It is not an error to be corrected later by the system.

### Orientamenti giurisprudenziali

These rules apply under the lawyer's method (`src/rag/lawyer_method.py:orientations_section`).

- The «orientamenti» section is written by the code, not the model. For each controverted point it gives either a
  *retrieved* ruling (label, document id, massima quoted) or the single line «orientamento da verificare»
  (`ORIENTATION_TO_VERIFY`). In the second case the point also goes to «Punti da verificare».
- A ruling cited in the text that is not among the retrieved ones is replaced by «orientamento da verificare»
  (`unretrieved_rulings_out`, `ruling_ok`).
- A writer sentence attributing a view to the case law («giurisprudenza prevalente / minoritaria / consolidata», «la
  Cassazione ritiene», «Sezioni Unite») is removed (`_ORIENTATION_CLAIM_RE`, `orientation_claims_out`).
- As a result, the parere never says what the prevailing case law is unless a retrieved document shows it. The
  rulings available are those in the graph, so coverage depends on the ingested batches.

**With `RULINGS_RECORD` (v78, `src/rag/rulings.py`)** §5 is the registry's instead:

- **Corpus:** Cassazione 2025–2026 only, and only the rulings the linker stamped (`cites_linked_at`). Older landmark rulings appear only when the lawyer writes them in `docs/lawyer/pronunce_di_riferimento.md`. §5 always ends with «Corpus giurisprudenziale disponibile: Cassazione 2025–2026.»
- **Caps:** `GRADED_PER_ARTICLE` = 6 rulings per article are graded, of which at most `PER_ARTICLE` = 3 are printed, and `PER_ANSWER` = 8 per answer. The linking call grades at most `SHORTLIST_MAX` = 18 rulings per answer. `FETCH_PER_ARTICLE` = 1000 citing sections are read per article, Sezioni Unite first, then the newest.
- **Estremi:** from the file name only. The chamber comes from `data/ruling_sections.json`, which is provisional until Antonelo confirms it, and an unmapped code prints no chamber. The date comes from `date_enacted`, else «data n.d.».
- **Passages:** a quote is a sentence of the ruling's own text, chosen by one model call, and it must pass a word test: a rule verb, the element's nouns, no procedural marker (v78b). A principle phrased without one of the listed verbs is not quoted. When none states the principle on the element, the ruling shows its estremi only.
- **Orientamento:** computed on the graded rulings of a controverted element, up to 6 per article, printed or not, when there are ≥ 3 with a majority. Otherwise it is «orientamento da verificare», listing every graded ruling on the point; those it lists without printing them are citable too.

### Theses (lawyer's method)

- A thesis that contests an element the record marks «integrato» is allowed only if it is declared «minoritaria»,
  with realismo «basso». Otherwise it is barred.
- A thesis declaring no element cannot be verified and never leads.
- A minority thesis leads only when no sustainable non-minority line exists.

(`src/rag/lawyer_method.py` docstring, `soluzioni`; `coherent_solutions`.)

### No quoted article text in the body

- In the single shot an article is a *reference*, never its quoted text
  (`src/rag/interactive_flow.py`, `references = single_mode(state)` and `quoted`).
- The commi go to `article_citations`, which the frontend shows on demand
  (`src/rag/interactive_flow.py:article_citations`).
- A reader who wants the text of the norm must open the citations. The body paraphrases the norm.

### Assumptions about the client

- If the user does not say whom they assist, the parere is written for the party the case puts the action against
  (the convenuto or the one a carico), never simply the first name in the text (`src/rag/interactive_flow.py:settle_client`).
- The first line says so: «Il parere è reso nell'interesse di {client}; se assisti un'altra parte, dimmelo»
  (`src/rag/interaction_copy.py:SINGLE_SHOT_CLIENT`, `SINGLE_SHOT_CLIENT_ROLE`).
- If no party can be picked, the parere examines the parties' positions without taking one
  (`CLIENT_UNKNOWN`).
- Always check that first line. A wrong client turns the whole strategy around.
- The client's role must fit the rite (79.19.40.12, data/case_frame.json «ruoli_per_rito»): a «convenuto» in a penal
  case is read as the accused, an «imputato» in a civil case as the convenuto, and in the administrative and tax
  rites a private client is the ricorrente. A role with no side to read leaves the party «non indicata».
- «Redigi la difesa della società X», «difendere la società X» name X as the client (79.19.40.12).

### The charge

- In a criminal case a charge or a conviction stated by a bare number («condannato al 624», «imputato per il 624»,
  «contestato il 624», «ex 624») is the user naming that c.p. article when the number is an offence there
  (data/cp_offences.json, built read-only by `scripts/cp_offences.py`: a penalty in the procedural store or a comma
  that punishes, Libro II onwards). «contestato» and «ex» are read so only once the rite is penal.
- The charge the user states, or the frame reads from the text, is never dropped for its grade
  (`issue_records.build`, «addebito indicato»). A repealed article is still excluded, and a verified fit «no» still
  keeps it at the subordinate line at most.
- A supposed charge (a reading's hypothesis, a rubrica match, the frame's own) must be an offence: a c.p. article
  with no penalty (competence, procedure, circumstances, an extension, a repealed article) never takes the charge's
  slot. Articles of other codes and laws are not judged by this list (the procedural store holds c.p. penalties only).
- A supposed charge needs a positive fit (79.19.40.14). An offence that neither the case nor the user names (a reading's
  hypothesis, a rubrica match) is charged, and sets the exposure, the riti and the 131-bis table, only on a verified
  «sì» of the applicability judgment. A «no» (verified, weak or discarded), a «dipende», a «sì» with no fact cited
  or no judgment leaves it out; an unjudged one is judged after the sides are marked and the sides are marked again.
  The user's article, one the case names by its rubrica, and the frame's charge are charged as before. With
  APPLICABILITY_FIT off, the judgment never runs and supposed charges are charged as before. «nominata
  nell'addebito o nella domanda del caso» is printed only for an article the case or the user names; the frame's charge
  reads «addebito come ricostruito dalla lettura verificata del caso», a confirmed hypothesis «ipotesi d'accusa che i
  fatti confermano».

- No charge confirmed (79.19.40.15): when no offence is charged after the positive-fit rule (no record charged, no
  intake charge) and the line step leads with a c.p. offence, the procedural block computes the pena, the riti and
  art. 131-bis on that lead and lists it first under procedibilità, under a first line «Ipotesi del parere» saying it
  is the opinion's hypothesis, not a charge. A charge (fixed, named, confirmed) still sets them; a lead that is no
  c.p. offence (another code, a special law: the store holds c.p. penalties only) leaves the block as before. Logged
  «procedure_exposure» {source: charge | lead | threat_record | none, article, lead, why}. The block is computed a
  second time after the step in that case; the page path (opinion writer off or failed) keeps its plan's earlier riti.
- The block follows the lead unless the charge is stated (79.19.40.16): the exposure is, in order, a charge the case
  states (a record named in the addebito, the intake's contestazione, a charge sentence: the block as before), an
  offence the user names, the line step's lead when it is a c.p. offence, a confirmed hypothesis (the frame's charge,
  one the fit confirms). «Ipotesi del parere» prints whenever the exposure is not a stated charge, its sentence
  naming the source (`render_computed.HYPOTHESIS_LINES`). Under procedibilità only the lead and the other confirmed
  offences (charged, or a verified «sì»); a circumstance -- an article whose rubrica names circumstances, one of the
  method's circumstance table, an article `cp_offences` marks as no offence -- is never listed nor a lead
  (`posture.circumstance`). An aggravating circumstance whose rubrica is not «circostanze …» and which the table does
  not hold would still count as an offence. Logged «procedure_exposure» source stated | user | lead | hypothesis |
  threat_record | none.

### The client

- The client is the party whose defence or whose lawyer the case says the opinion is for, in any rito (79.19.40.15):
  «per la difesa di X», «in favore della difesa di X», «assunta la difesa di X», «parere nell'interesse di X», «l'avvocato
  di X, rediga …» (the drafting verbs only: «il legale di Tizio chiede …» is the other side). The note at the top names
  the recorded role (the posture's, else the intake's) when the case frame holds none, and says the assisted party is
  not indicated only when no role is recorded or the frame keeps no client.

### The stage

- A first-instance judgment the case states as given (a conviction, an acquittal, a ruling on the claim: «è stato
  condannato», «con sentenza … il Tribunale ha assolto», «il Tribunale ha rigettato la domanda») makes the stage the
  appeal's, over the model's, the rules' or the frame's earlier stage (`intake.stage_after_judgment`, 79.19.40.14):
  the appeal blocks and their time limits, no first-instance rite. Not a decree (decreto penale di condanna,
  decreto ingiuntivo), a judgment asked for or feared, a hypothetical, nor a sentence that speaks of precedents,
  recidiva, «in passato», or a judgment already final (esecuzione's own markers). A final judgment in another
  matter written without those words would still move the stage.

### Administrative cases: the challenged act

- When an administrative case states the act the administration adopted (revoca, annullamento d'ufficio, diniego,
  decadenza, esclusione, aggiudicazione, silenzio: data/administrative_acts.json, a draft for the lawyer), the intake
  records it; the line step puts the graded rules that govern that kind of act first («atto impugnato») and fixes the
  first as the «linea» (79.19.40.14): the reply's «linea» on another candidate becomes a subordinate. Not when the fit
  said «no» to it, nor when the user names another article among the candidates (the user's wins), nor when none of
  the act's rules is graded 2 or more. Logged «act_fixed» {kind, words, article, fixed, why, lead, fixed_lead}. The act
  is read by the intake's model call (79.19.40.15): the call that returns the rito, the role and the stage also returns
  the act's kind (one of the table's, or «nessuno») and the sentence it relies on, whenever the case may be
  administrative (the rito read so, or not yet read) -- a case whose rules settle every field now makes that call for
  the act alone. The sentence must be the case's own (whitespace and case aside); an act the client asks for (the
  table's «request» words before the act's) or a hypothetical mention never counts. «act_fixed» is logged in every
  answer the line step runs, with «why» when no act is recorded (not_asked, none_adopted, not_listed,
  sentence_not_in_text, requested, hypothetical, not_administrative, charge_fixed). The call can still name the wrong
  kind; the table's articles per act are a first list, to be confirmed.

### Points to verify

- The engine's open points are questions for the client. The writer lists them and never answers them in a section
  of its own; a section headed «Risposte ai punti da verificare / da chiarire» is removed by code, and one headed
  «Risposte ai quesiti» or «… ai punti della richiesta» too when the case poses no question
  (`opinion_writer.points_answers_out`, 79.19.40.12). The points to verify are matched by their own words only: a
  heading on the request's points answers the user's questions and stays when the case poses them.
- The answers follow the request's own questions, in their order (79.19.40.14). The writer's instruction no longer
  lists the standard questions (rimedi, contro chi, termini, oneri di prova, che cosa conviene, che cosa si può
  ottenere); the single-call writer gets the questions numbered under the case. The instruction is the lawyer's text
  of 28 Nov with that parenthesis replaced (docs/writer_prompt_lawyer.md shows it as of 4 Dec).

### What the writer's checks remove

- Every removal is one log line «writer_removal» {where, n, of, check, reason, text} under the session id
  (`opinion_writer.removal_entries`, 79.19.40.14): an article outside the texts given, a precluded rito, a ruling not
  given or not grounded, an invented date, a term with no table, a bare mark, the points-answers section, a repeated
  ruling, the step-aside rule check's sentences, the follow-up's subset check. What the checks remove is unchanged.
- A removal is clean: a stripped citation takes its clause with it («, come confermato dalla pronuncia …»); a
  sentence that still leans on that one ruling («La Suprema Corte ha affermato che …», «tale sentenza …») goes whole;
  a sentence on case law in general («La giurisprudenza esclude …») stays without the estremi. A list point left
  empty goes, a removed first sentence's list marker passes to the next one, numbered lists are renumbered.
- In a heading or inside a bracket a stripped citation takes the connective that joined it (79.19.40.15): «(art. 2043
  c.c. e Cass. …)» is «(art. 2043 c.c.)», «, nonché» and a comma likewise; the bracket the citation's match took is
  given back when its other half stays. In running prose outside a bracket only the citation goes, as before.
- No letterhead from the writer (79.19.40.15): a line that is a label and a short value -- «Richiedente:», «Data:»,
  «Data di riferimento:», «Avvocato: [Nome e Cognome]», «Firma», a bracketed placeholder alone -- is removed
  (`opinion_writer.letterhead`, logged «letterhead_removed»); a label followed by prose («Data: il caso non dice …»)
  stays. Numbered section headings («## 2.», «**3. …**») are renumbered in order per level from the first one's own
  number («sections_renumbered»); numbered list points are not headings. 79.19.40.16: a label then a placeholder with
  no colon («Avvocato [Nome]», «Data [gg/mm/aaaa]») is a letterhead line too; the code-printed procedural section takes
  the number after the opinion's highest top-level section (none numbered: printed with no number); a list point left
  with only a bracket after its citation went («-(buona fede e correttezza).») goes whole, as an empty one.
- The line step never takes a ruling as an element of a line (its elements come from the records), so «decide the
  rulings before the writer sees them» would withhold every ruling: the writer still gets the checked rulings under
  their articles, and a citation the checks strip goes with its clause (79.19.40.14 flag).

## 4. Time and model limits

- **Target time.** The single-shot target is `src/rag/interactive_flow.py:SINGLE_SHOT_TARGET_S` = 240 s. It is only
  logged against (`single_shot_timings`, `over_target`). Nothing stops or shortens an answer that runs over.
- **Where the seconds go (79.19.40.48.1).** The `interactive_single_shot_timings` line writes `round1`,
  `round1_stages`, `answer`, `answer_stages` and `counters` whole (`verbose_logger.FULL_EVENT_KEYS`). Right after it,
  one `stage_calls` line per answer, uncut (`interactive_flow.stage_calls_log`, `stage_meter.summary`): `stages`, for
  each stage of each meter (`round1`, `first_read`, `answer`, `side`) in the order they ran -- `s`, `calls`, `calls_s`
  (summed), `longest_s`, `tokens_in`, `tokens_out` (`tokens_unknown` when the server gave none), `side_by_side`
  (calls overlapping another call of the answer), `other_s` (seconds with no model call of that meter in flight),
  `graph` / `embed` counts, `open` for a meter never closed; `unattributed`, the calls no stage holds, by their
  `llm_call` name and where they fell; `totals`. Only an answer run by `single_shot` has the line. What it cannot
  attribute: see «Where the seconds go, and a case the frame read» in section 5.
- **Front-end cut-off.** Production goes through a Vercel rewrite, which cancels a request after 120 s of silence.
  With `CHAT_KEEPALIVE_ENABLED`, the API sends a space after `_KEEPALIVE_GRACE_SECONDS` = 10 and then every
  `_KEEPALIVE_INTERVAL_SECONDS` = 20 (`src/chatbot/api.py`). Without the flag, an answer longer than 120 s shows the
  user an error, even though the server finishes it. A failure after streaming has started returns the generic
  `_LATE_ERROR_ANSWER`.
- **Per-step time limits.** When a limit expires, that step's output is dropped or kept partial, and the answer
  still goes out:

  | step | limit | what happens on timeout |
  |---|---|---|
  | each model call | `src/rag/ai_chat.py:_chat_kwargs["request_timeout"]` = 240 s (default `max_tokens` 1500) | — |
  | first read of the case | `src/rag/case_read.py:READ_SECONDS` = 30 s (20 s before 79.19.38) | the first call's read stands; the parties' top-up is skipped |
  | linking requisites to facts | `src/rag/issue_records.py:LINK_SECONDS` = 30 s | the record stays as it was |
  | distinctive elements | `DISTINCTIVE_SECONDS` = 45 s | — |
  | circumstances (method) | `src/rag/lawyer_method.py:CIRCUMSTANCES_SECONDS` = 30 s | — |

- **When the case-first flow fails.** If `interactive_flow.single_shot` raises, `_interactive_start` returns `None`.
  The API then runs the older defensive pipeline (`src/chatbot/api.py`, case_first branch:
  `run_defensive_pipeline`), headed «BOZZA STRATEGIA DIFENSIVA». That answer:
  - has none of the case-first structure, caps or checks above
  - carries no version footer
  - is not saved to the held-out set, because the footer and the save happen only in
    `src/chatbot/api.py:_interactive_reply`

  If that pipeline fails too, the user gets «Si è verificato un errore nella generazione della strategia. Riprova.»
- **Method set aside.** Under the lawyer's method, when the record offers no grounded line or the main article cannot
  be broken into elements or was not read, the parere falls back to the ordinary structure. It says so in a note
  (`src/rag/lawyer_method.py:NOT_APPLIED`).
- **Model dependency.** Every model call goes to one OpenAI-compatible endpoint (`ChatOpenAI`), set by
  `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` in `.env` (`src/rag/ai_chat.py:_chat_kwargs`,
  `env.production.template`). Temperature is 0. Answers change with the model behind that endpoint: a model change
  is a new baseline. Thinking is on only for the thesis selection and the writer under `LLM_THINKING=per_call`
  (`src/rag/ai_chat.py:per_call`). The thesis call takes the best of `src/rag/lawyer_method.py:SAMPLES` = 3 replies.

## 5. Measurement limits (v77)

- **The nightly measures structure, not legal substance.** `scripts/nightly_sim.py` runs five cells
  (`tests/data/nightly_cells.json`): civile/attore/pre_filing, civile/convenuto/primo_grado,
  penale/imputato/primo_grado, penale/persona_offesa/pre_filing, lavoro/attore/pre_filing. For each it checks:
  - the intake's reading of the cell
  - the ten sections present and non-empty
  - the tables, the stragiudiziale option, three objections and the assessment lines
  - no «da verificare» outside §10
  - the version footer

  (`src/rag/lawyer_method.py:structure_checks`, `scripts/nightly_sim.py:footer_check`.) A green nightly means the
  parere has the right *shape*. It says nothing about whether the law is applied correctly.
- **The stage-list diff against v59** (`scripts/stage_diff.py`) compares the procedural section's blocks and articles
  only, without a model or database. On the server's copy, which is not a git checkout, it is *skipped*, not failed
  (`scripts/nightly_sim.py:stage_check`).
- **Substance is measured only by the lawyer's scores on the held-out set.**
  - Every case-first answer served (live or test copy) is saved to `/opt/chatbot/heldout/<date>_<id>.json`
    (`src/chatbot/heldout.py`).
  - `scripts/heldout_export.py` hands N unscored answers to the lawyer (default `-n 10`).
  - `scripts/heldout_score.py` reads back his seven section scores, 0-5 each (`src/chatbot/heldout.py:SECTIONS`,
    `SCALE`).

  The limits of this measure:
  - few cases, scored by one lawyer
  - a mean per version (`src/chatbot/heldout.py:version_means`)
  - a case scored again replaces its earlier score (`latest_scores`)
  - a block with no voto is not recorded
  - no rule may be tuned on these cases (module docstring)
- **A version's mean is comparable only with enough scored cases.** The table shows the case count beside each mean
  (`src/chatbot/heldout.py:means_table`). The code sets no minimum, so read the count before comparing two versions.
- **The 31-case sim is retired as a measure.** `scripts/diagnose_long.py:TUNING_IDS` and `HELDOUT_IDS` are fixtures
  for unit tests: no batch, no recall, no acceptance. `--interactive-sim` without `--only` or `--file` refuses to run
  (`scripts/diagnose_long.py` docstring and argument check).
- **The replay tools cannot show method changes.** `scripts/render_replay.py` re-renders a stored transcript through
  today's code with no model call, keeping the writer's paragraphs as written. It covers round 1, round 2, §2 and §4
  of the older layout. `scripts/interactive_review.py` checks an `--interactive-sim` report against the interactive
  rules, with no model and no database. Neither uses `lawyer_method` or `issue_records`. So a change to the method,
  the thesis selection, the writer or the record checks does not show in a replay.
- **The fit judges, it does not withhold (79.19.40.16, FIT_WITHHOLD default false).** On the opinion path a «no» of the
  fit no longer keeps an article from the writer: it is handed over after the «sì» and the unjudged of its grade, and
  the writer may cite it. The page path (`applicability.effects`) still removes on a «no», and `followup_expand` still
  refuses an article the fit says «no» to. With the switch false `FIT_VETO_HYPOTHESES` has nothing to veto.
- **The chapter gates let strong candidates through (79.19.40.16, CAPO_GATE_STRONG_PASS; default false from 79.19.40.17: on real runs about 60 articles passed instead of a few).** Two channels
  or a fused rank within `CAPO_GATE_TOP_N` (10) pass the contract-type and the Capo-scope gate; N is set from the
  ranked top the traces already read, not from a measured run: up to 10 more rows per gate reach the grade cap.
- **The act's sentence tolerates the case's spelling (79.19.40.16).** The intake call's quote is matched after folding
  case, accents, punctuation and whitespace (`intake.sentence_match`): inside a case sentence, or within `ACT_MATCH_RATIO`
  (0.85, difflib) of one of its parts of the quote's length. A quote rewritten in other words is still no sentence of
  the case. The matched sentence, the quote and the ratio are logged with the act («intake_challenged_act», act_fixed).
- **A bare article request is answered from the article as loaded (79.19.40.17, part A).** «articolo N <law>» on the
  direct route, with the router resolving the article and the law (`article_answer`): the article's citation, rubrica
  and full text printed by code, then one short model explanation from that text and the articles it refers to, then
  the sources block (`SOURCES_CURRENCY`). Not covered: a request whose law the router did not resolve (no
  `law_hint_doc_id`: the general synthesis as before), a request with facts (the case path), an article the router
  found only through the keyword model. No nota dottrinale, no rulings and no «Fonti:» line in this answer; the side
  panel's citations are the article's rows as before. An article whose stored copies hold only an abstract is said not
  to be in the loaded text. The explanation's citations are checked against the article and its referred articles
  only.
- **Two runs of one case (79.19.40.17, part B).** Every model call before the writer goes at temperature 0 with the
  fixed seed (`DETERMINISTIC_CALLS`), and the channel merges break ties by the article id. At temperature 0 vLLM
  decodes greedily: the seed changes nothing unless a call samples. What could still differ between runs (79.19.40.17):
  the server's batching (the same request decoded differently), the case frame's two calls (the first reply back
  won), the first read joined within `READ_SECONDS` (a late read dropped), each call's own deadline, and the Cypher
  searches' `ORDER BY score` with no second key -- all but the batching addressed in 79.19.40.18 (part 1, below). A row with no fused rank keeps its
  place in the grade cap's order (no score to tie on). `scripts/repeat_check.py SID1 SID2` measures it from two article
  traces (ARTICLE_TRACE on).
- **No races before retrieval (79.19.40.18, part 1).** Every step that feeds retrieval is waited for and asked once
  more when it fails or misses its deadline (`channel_guard`): the case frame (`case_frame.read`, 15 s, 30 s in all:
  the first call's reply when it is back by 30 s, else the second's -- a fixed rule, never the first to arrive), the
  first read (`READ_SECONDS` 30 s: not back, asked once more and waited for up to 60 s from its start -- the first's
  read, else the second's), and the calls made in the step's own thread (the intake, the analysis' frame, the fact
  signals, the fact issues and their renaming, the case analysis, the structured analysis, the distill bullets, the
  reranker). A step that fails twice: the answer goes on without it and one `channel_missing` {step, reason} line says
  so (the article trace and `repeat_check` print it). The searches that order by score break ties by the article id
  (document, then section name) or by the node id. What can still differ between runs: the server's batching (the same
  request decoded differently), a reply that comes back in one run and not in the other (now logged), the calls after
  retrieval (grading, fit, writer). Added waiting per answer, expected: none when every step comes back in time (the
  common case: the first read lands before retrieval ends; the frame's first reply is read as soon as it lands); a
  step that fails or times out costs one more call (about 10-25 s for the reading calls, up to 5 s for the reranker),
  where before the step was dropped; at worst the frame waits 15 s more (its first call hanging, the second back
  sooner) and the first read 30 s more (both readings late). The extra key in the Cypher sorts costs nothing
  measurable. Not measured on the server.
- **The same case gets the same reading (79.19.40.18, part 2, READING_STORE, default on).** A first turn's reading
  calls are stored per build and per normalised case text; a later first turn of the same case for the same build
  reuses them (no calls) -- each step matched on its input normalised the same way (79.19.40.19).
  `scripts/repeat_run.py CASE_FILE [--n 2]` sends one case N times to the test server (serve_test.sh's port only) and
  compares the runs (repeat_check, the Query lines, the seconds). What it does not cover: a case written differently beyond white space and quote forms (a
  word changed: a new key), a call whose input differs (its step made again: logged), every call after retrieval
  (grading, fit, writer: made each time), follow-up turns (never stored). The store keeps the first reading made: a
  wrong reading is reused until the build changes or the entry is cleared (`scripts/reading_store.py clear`). Entries
  are never pruned by age. `READ_MERGE_N` above 1 builds the entry from N readings merged (union of lists, majority of
  single values): it widens what is searched, it does not make a reading right; not measured.
- **A bare article request answers only that article of that law (79.19.40.18, part 3).** The numbers are read from
  the user's own message with every Latin suffix (`article_suffix`: «21-nonies», «452-quaterdecies»); the law the
  router resolved must match the law the request names -- its number and year when given, else its citation, title
  (without the edition year) or a corpus alias written in the request. 79.19.40.19: the law the request names is
  resolved first among the loaded documents (`article_answer.named_document`: number and year through the name or the
  corpus table's entry, whatever the archive name; a short name through the corpus or the document's aliases; an
  abbreviation through the citation) and taken over the classifier's pick; a law named by number and year that neither
  its archive name nor the corpus table carries is not found. Otherwise one line says which article of which
  law was not found and nothing else is printed (no model call); a request naming no law at all is not guessed (it asks
  for the law: `NO_LAW`) -- before, the router's law was used. A law whose name carries neither the number and year
  nor a corpus entry is matched by its words only. In the explanation, a citation of an article not in the material is
  removed with its clause (and the rubrica in brackets after it); a citation in a sentence's only clause removes the
  sentence.
- **The article trace is a record, not a judgment (79.19.40.15, ARTICLE_TRACE, default off).** It writes what the
  state holds when the opinion writer has run (or the step, on the page path): the grader's sentence is kept for the
  first grading only (round 1's `_filter_applicable_articles`; a later re-grade shows the record's grade beside it),
  the ranked trace exists only on the page path's method, and a session's file grows with each answer
  (`<STATE_DIR>/logs/article_trace/<sid>.json`, never pruned). On the server STATE_DIR is /opt/chatbot/state when
  /opt/chatbot exists, so the test copy writes there too.
  79.19.40.20: each article the grade cap cut carries its fused rank and the last article the free slots took; each
  answer carries the line step's given list (C candidates, D, R records, in the message's order: rubrica, grade, road,
  fit note, the text as sent; an R record its rubrica and grade only) and every attempt's raw reply
  (`scripts/article_trace.py SID --line`). The grader's reason is not in the line step's message, so it is not in the
  list either; the order's key (reranker place, fused rank) is recorded beside each entry but was not sent.
- **The grade cap goes by fused rank (79.19.40.20, GRADE_CAP_BY_RANK, default on).** The free slots follow the fused
  ranking only: a T1/T2 article ranked past the cap is no longer graded ahead of a better-ranked T3 one, the reranker
  no longer brings a low-ranked article in (a chapter's other articles, `_chapter_candidate`, carry no fused rank:
  they now come after every ranked row), and a row a gate demoted competes by its rank. The reserved slots are not
  bounded: when they fill the cap, nothing enters by rank (`last_in` none). The frame's charge article itself and the
  general part are reserved only through those roads (the first read, the rulings map, the co-cited anchors, the claim
  articles), as before; no slot was added. With GATES_DEMOTE on, the rows past the cap are no longer graded through
  the embedding prefilter: an article ranked past the cap but close to the case's words is now ungraded. Not measured
  on a run.
  79.19.40.21: the fused ranking's top GRADE_TOP_RANK_N (15) that passed the gates are graded beside the cap whatever
  the reserved slots hold -- up to 15 more articles graded a case (one grading batch or two more); a top article a gate
  demoted is not among them, nor one no search ranked.
- **The line step's list (79.19.40.21, LINE_LIST_ORDER, default on).** The candidates are still chosen by the roads (at
  most six) and only then ordered by grade, fit and reranker place: a road no longer puts its article first, but a
  grade-3 record past the six is still not a candidate. «dipende» is placed between «sì» and not verified (the brief
  names three classes). A «no» is left out only when three others are listed; a settled charge or a user-named article
  with a «no» not verified is not one (row 200's exemption). An R record can no longer lead: when the retry names one
  again, the first C candidate leads with the fallback's thesis and no subordinate. The removing act is read from the
  sentence the intake quotes: an annulment the court pronounced («il TAR ha annullato l'aggiudicazione») reads as an
  «annullamento d'ufficio» too; only revoca, annullamento d'ufficio and decadenza remove. The rito's procedure articles
  leave the line candidates only; the grader, the records and the procedural block see them as before. Not measured
  on a run.
  79.19.40.22: a grade-3 record with the fit's verified «sì» is now a candidate whatever road brought it, up to the
  six -- a road's grade-2 article (the claim's, the matter map's, the contract type's) that held a slot on .21 is now
  a listed R record when such records fill the six. Only the fit's verified «sì» counts: an unverified «sì» or a
  «dipende» graded 3 still competes by its place. Another typed contract excludes a grade-2 record and a grade-3 one
  without a verified «sì», as before; the remedy / general-part set, the civil step beside a penal view and the rito's
  procedure still exclude a grade-3 «sì» record (each by design: never a line, another step's, the procedural block).
  The grade the step reads is the record's (its «grade»), which a later round may have changed from the grader's
  first grade the article trace shows. Two articles of one Capo count as one slot only when the graph named their Capo
  in state «units» (read with the topics; an article no topic read has none) and the Capo's name has a content word;
  so the list may hold more than six articles. A settled charge or challenged act left past the six joins as a
  seventh. The trace's «left_out» reasons are the first rule in a fixed order, not every rule that applied. Not
  measured on a run.

- **Readings across builds (79.19.40.22, READING_STORE_ACROSS_BUILDS, default off; test copy only).** The prompt
  hash covers each reading step's system prompt only: a change in how a step builds its user message (the case's
  view, the frame block) or reads its reply is not seen, and the stored reply is reused. A refusal comes at the first
  step whose prompt changed, so the steps before it are the stored ones and the rest are made: such a run is no
  longer a same-reading comparison, and its status says so («refused», step, why). Both builds must run with the
  setting on (an entry keyed with its build is not found). Nothing stops the setting on live but the docs; it is not
  in `.env.v45`.

- **Distinction notes (79.19.40.23, DISTINCTION_NOTES, default off).** The notes are the lawyer's: the code only
  matches them. Every note in the file is a draft, so `approved` applies none until one is approved. The match reads
  article numbers only: a note applies whenever one of its groups' articles is a candidate or graded 2 or more, whatever
  the facts. The «fetch» articles are read before the fit only for the notes that the live records and the
  decomposition's own articles match (without the two-note limit) -- a note that applies only through a road's
  low-grade candidate the decomposition did not hold has its articles handed to the writer (read from the graph there),
  never offered as candidates; with the lawyer method's decomposition off (method mode) no article is read before the
  fit. A «fetch» article the decomposition's gate refuses (c.p. Libro I, a procedural code's article) gets no record:
  it reaches the writer only, never the line step. Records made for a note that finally does not apply stay ungraded
  records (no road hands them over; their decomposition cost calls). The writer's and the line step's prompts hold the
  note's text: nothing but the instruction keeps the model from repeating its reasoning; the checks remove an article
  only the note names, not a sentence that paraphrases it. Not measured on a run.

- **Distinction notes: the law's identity (79.19.40.25).** A note's article and a candidate are one article when the
  number and the law match through the corpus table (`data/corpus_expected.json`): the citation, the archive name, the
  archive name without its year, an alias -- the last two compared exactly, case aside (no partial name, no other
  word order). A special law the table does not list compares by its spelling alone: `L. 212/2000` (the note
  `schema_di_atto_tributario`, both its groups and its `fetch`) is not in the table, so that note applies only when a
  candidate is written «6-bis L. 212/2000» (a candidate from the graph carries its document's name, which the table
  cannot tie to that citation); logged at startup and in its `why`. The rito match is exact (`penale_gdp` reads `penale`, nothing else): a note for `civile` never applies to a
  `lavoro`, `famiglia`, `esecuzione` or `fallimentare` case. The third tie rule (the best-graded candidate) reads the
  line step's candidates' grades only: a note naming a grade-2 record that is not a candidate does not win it.

- **The lawyer's notes and tables (79.19.40.26).** The 17 notes are shown whole (paragraphs and bullet lines as
  written) to the line step, the writer and the claims call; no limit cuts them (the source and article caps,
  `JUDGE_SOURCE_CHARS`, `PER_ARTICLE_CHARS`, `TOTAL_CHARS`, read sources and articles only). The laws their articles
  name that the corpus table cannot resolve, so the note applies only on that exact spelling: d.lgs. 36/2023
  (`annullamento_autotutela`), R.D. 327/1942 -- cod. nav., not loaded (`titolo_edilizio_e_concessione`), L. 212/2000
  and d.P.R. 600/1973 (`schema_di_atto_tributario`), d.lgs. 297/1994 and L. 312/1980 (`infortunio_alunno_scuola`),
  d.lgs. 14/2019 -- CCII and R.D. 267/1942 -- l. fall. (`revocatoria_ordinaria_o_concorsuale`). Rulings a note names
  are guidance: the writer's check removes any not given as a source (Cassazione, Sezioni Unite, Corte cost., Consiglio
  di Stato, Adunanza plenaria, with a party's name after the number) with the preposition before it («da», «secondo»,
  «cfr.») and its connective inside a bracket; a ruling worded otherwise («la sentenza del 2021 della Consulta»)
  is not recognised. The administrative acts' table is the lawyer's (section 5); its `47 cod. nav.` is kept and never
  graded (the code is not loaded); the kinds' patterns stay a draft. The c.p. table of five articles replaces the
  procedural store's pena, procedibilità and rito for those articles only; 639-ter gets no facts and no riti.
- **The short notes (79.19.40.27).** `data/distinction_notes.json` now holds the 17 short notes, all «draft»: with
  `DISTINCTION_NOTES=approved` none applies; they apply only with `all`. The lawyer's approved full texts are kept in
  `docs/lawyer/distinction_notes_approved_2026-12-14.json` and never loaded. A note's law the corpus table does not list
  resolves to the loaded document whose name or heading states the act (the corpus table's `currency` records: the
  name, else the act after the publisher's line or opening the text), else `data/loaded_law_acts.json` (three
  documents whose name and heading state none); an act a heading only mentions («in attuazione della legge …») is never
  the document's. L. 312/1980 is not loaded (`infortunio_alunno_scuola`'s `fetch`). A law loaded in two documents
  resolves to neither (asked by spelling). Every `fetch` article the corpus holds reaches the writer
  (NOTE_FETCH_TO_WRITER), up to 9 per note; its text adds about 1-8k characters per note on the codes measured from
  the 2026 PDFs (none past 6000, the claims judge's per-source cut); the material may then exceed `TOTAL_CHARS`.
- **The ruling check (79.19.40.27).** A bare «SU n/yyyy» (the sigla in capitals, a number with its year) is a ruling;
  «su 12/2091» in lower case is not. A ruling given as a source and cited by its number and year is rewritten with
  the source's label, whatever the writer wrote around the number (another section, another court). A bracket left
  with only words that introduced the citation (`_FILLER_WORDS`) goes; a bracket left alone opening a paragraph after a
  removal goes; a heading or a «…:» line whose every list point was removed goes, and the section numbers are counted
  again. A sentence left without its subject («Lo afferma: …» after «la Cassazione (SU …)») stays.
- **An attempt's exposure (79.19.40.27, report).** The procedural block computes the pena, the riti and art. 131-bis
  on the leading offence's edittale pena as the store gives it: art. 56 c.p.'s reduction (one third to two thirds;
  for the ergastolo, the reclusione not below twelve years -- corrected in 79.19.40.29, this entry said 24-30) is never
  applied, so for an attempt the range, the patteggiamento's best case, the
  messa alla prova and art. 131-bis are read on the consummated offence. Not built.
  79.19.40.29 builds it behind `ATTEMPT_EXPOSURE` (off by default); see below.
- **A note's lead (79.19.40.28, NOTE_LEAD).** Only an applied note's `lead` articles that are norms of the step's
  input are offered: one not read or held back by the decomposition's gate is not (logged `lead_not_held`). The notes
  are drafts, so this works only with `DISTINCTION_NOTES=all`. The candidate is subject to the line step's other gates.
  A penal rito still takes only an offence as a C candidate. A penal frame with a civil matter beside it leaves a c.c.
  lead to the civil step. Another contract's article stays out. The model may still exclude it, and the failed call's
  fallback still never takes a verified «no». With `LINE_STEP` off, the old step still refuses a verified «no»
  (`_verify_line`). `yields_to`: a note yields as soon as the note it names fits, even if that note is then cut by
  `MAX_APPLIED`. Not measured on a run.
- **The labour block (79.19.40.29, LABOUR_BLOCK_BY_FRAME).** «The case is a labour dispute» means the intake rito
  is «lavoro» or the frame's areas list «lavoro» (any of them, not only the first). A labour case whose intake read
  another rito and whose frame named no labour area gets no block.
- **A note's lead only (79.19.40.29, NOTE_LEAD_ONLY).** After one refusal, the code sets the «linea» on a lead
  candidate when the retry names another again, so the model's second choice is overridden (logged «lead_set»). A
  failed step leads with the first lead candidate. A charge or act fixed as the «linea» still wins over the note. A
  remedy-set article made the «linea» this way is still listed among the remedies (§4) where the old rendering prints
  them.
- **Attempts (79.19.40.29, ATTEMPT_EXPOSURE, off).** The step says «tentato» for the «linea» only; a subordinate
  attempted offence is computed as consummated. Nothing checks the reply against the facts. Amounts of a pena
  pecuniaria are not reduced (the line states the rule, no figures). A contravvenzione is not stopped, though art. 56
  applies to delitti alone. The prescription stays on the consummated offence's pena. The abbreviato is not excluded
  for the attempt of an offence punished with the ergastolo. The thresholds' bounds (the maximum for the messa alla
  prova, the minimum for art. 131-bis) are my reading, a draft for the lawyer (`ATTEMPT_THRESHOLDS`).
- **Clean-up (79.19.40.29, part 4).** A lone «Avvocato» / «Avv.» line is removed wherever it stands. A date line is
  removed only right under a removed letterhead line (blank lines between allowed). A line of marks and one bracket
  goes; two brackets, or a word outside them, stay.
- **The writer's cap and a cut reply (79.19.40.30, WRITER_MAX_TOKENS; part 1b with no switch).** A cut is read from the
  server's `finish_reason` «length» on the writer's last call (the claims path's prose call, when that path runs); a
  stand-in or a server that reports none is never closed. The closing works on the last line only, then drops a
  heading or a lead-in left with no body: a reply with no complete sentence becomes empty, and the page stands as for
  a failed call. A list cut after a complete point is closed there, with «.»; whether more points were coming is not
  known. The reasoning, when thinking is asked, counts against the same cap: a cut inside the reasoning leaves no
  answer, as before. The other side's section and the claims call are not closed. Part 1b is on at the defaults: it is
  the one change a .29 run would see (only on a cut reply).
- **Coverage (79.19.40.30, WRITER_COVER_GIVEN, off).** The rule asks; nothing enforces it. «Cited» means the prose
  names the article (by key); a sentence that discusses an article without naming it counts as not cited, and a
  citation a check removed is not counted. A longer opinion may need `WRITER_MAX_TOKENS` raised with it.
- **Rulings on the rule (79.19.40.30, RULINGS_ON_LINES, off).** The pool is the rulings the linking call graded and
  gave a passage: at most `rulings.GRADED_PER_ARTICLE` (6) per article and `rulings.SHORTLIST_MAX` (18) per answer
  reach that call, so «the first N» are drawn from those. The Sezioni Unite are told apart by the file name's section
  code (`data/ruling_sections.json`, «U»; still `confirmed: false`) and come first after the similarity map. Only the
  lead and the subordinate articles get them, not the «linea difensiva» nor the «Confermati». With
  `RULINGS_REASONING` off nothing is given on the rule (the passages would go without estremi). The docx export reads
  the new heading as it reads «Altre pronunce»: its rulings are list items, not quotes.
- **Word limit (79.19.40.32, WRITER_MAX_WORDS).** The number is an instruction to the model; nothing counts the
  words of the reply. The tokens cap (`WRITER_MAX_TOKENS`, 3000) still bounds the reply (my estimate, not measured:
  roughly 2,000 Italian words without thinking, fewer when the reasoning counts against it).
- **Rulings «sulla norma» (79.19.40.32, inside RULINGS_ON_LINES, off).** The third answer is the model's reading of
  «the respect the case raises»; nothing checks it. The pool's rulings build did not keep are judged in the same call,
  so the call grows by up to 18 passages (45 tokens of reply each). A pool ruling the check says bears on the facts
  («sì») is not given «sul caso» (build did not keep it) nor «sulla norma» (it did not get the third answer); it is
  only logged. With the call failed, nothing is given «sulla norma». The new instruction changes the call for the
  rulings «sul caso» too, so their «sì» / «no» may differ from a run with the switch off.
- **The line's rulings fixed (79.19.40.33, RULINGS_LINE_FIXED, off; repaired 79.19.40.34).** The set is the rule's:
  whatever passed the filters and has a rule-chosen sentence; a ruling a lawyer would call off-point is handed over all
  the same, and the writer is only asked to leave it out. The rule-chosen sentence may be a weaker passage than the
  model's quote. «Cited» (what is printed first) is read by number and year in the answer (`cites_ruling`); a ruling the
  prose names otherwise counts as not cited. An uncited ruling past `RULINGS_LINE_PRINT` reached the writer and is not
  shown to the reader. The heading says «della Cassazione»: the corpus's rulings are the Cassazione's; another court's
  would be headed so too. The context fit uses the token estimate (`_estimate_tokens`), not the model's tokenizer; the
  budget leaves the reply cap, the thinking allowance and 300 tokens. `set_sig` covers ids and sentences of the handed
  list after the cap and before the context cut. The record's `line_pool` grows the state by the pool of every record
  article (the line is chosen after the rulings are computed: the least invasive place to keep them). The
  `rulings_line_fixed` line is written at the print; an answer that reaches no print (the page's path after a failed
  writer) logs it at the writer with nothing printed. With `RULINGS_REASONING` off the switch does nothing.
- **Line match (79.19.40.33, WRITER_LINE_MATCH, off; repaired 79.19.40.34).** The check reads the draft's forms: a
  heading's level is read from its marks («#», a number, bold); a draft mixing styles may be bounded wider or narrower
  than a reader would. Any other article named in the section is accepted, so a section arguing the wrong article that
  also names the line passes; only a heading or sentence announcing the line with another article fails. A second call
  costs one more writer call (same tokens). The second draft is kept even when it still differs (`line_mismatch`
  true). The claims path is not checked.
- **Punctuation after a removal (79.19.40.34, no switch).** Only «;.», «,.», a space before a full stop and a doubled
  space, and only in the sentence a removal inside `checks()` (a citation, a clause, a date, a figure) or the
  distinction note's references touched. A removal leaving a sentence that ends on «;» or «,» with no stop, or «,,»,
  is not repaired (as before).
- **Notes judged on the facts first (79.19.40.35, NOTES_FACTS_FIRST, off).** Every note of the case's rito is sent
  to the one facts call, so the call grows with the notes of that rito (45 tokens of reply a note). A note judged
  «sì» whose articles are not in the store is applied with what the prefetch found. Not measured on a run.
- **Required facts of a note (79.19.40.35.1, NOTE_REQUIRED_FACTS, off).** The facts are those of
  `data/distinction_note_facts.json` as supplied, a draft not yet approved by the lawyer; the code never edits them. A
  fact counts as stated when the model names a sentence of the case for it: the sentence is not checked against the
  fact's words, so a wrong sentence the case holds passes. The reply grows by 12 tokens a listed fact. A note the file
  does not list is judged on its title and text alone, as before. Not measured on a run.
- **The fit by numbers (79.19.40.36, FIT_BY_NUMBERS, off).** The reply names ids only: a sentence or a period cited
  that does not support the verdict passes (the ids exist); the free reason is never read. A «sì» must cite a sentence
  of the case, which the old form did not ask: on the suite's fixtures, written for the old form, 33 of 460 «sì»
  items cite none and are refused. The JSON-object mode constrains the reply to JSON, not to the schema (a schema
  constraint was not used: the server's support for it cannot be checked offline). The figures in the report are on
  fixtures (cl100k tokens), not on the served model. Not measured on a run.
- **The procedural search (79.19.40.36, PROCEDURAL_SEARCH, off).** One embedding and one rerank call per event
  searched (at most 6), so the first turn grows by those calls. An event whose sentence is worded far from the code's
  text finds a wrong article or none; the article still has to pass the grade and the fit. Only the rito's procedural
  code is searched (c.p.p., c.p.c., c.p.a.): an institute of a special law is not found. Not measured on a run.
- **Repairs (79.19.40.36, part 3, no switch).** 3a: the notice block reads «notificato / ricevuto … avviso di
  conclusione delle indagini» (or «415 bis») in a stated sentence; another wording («gli è giunto l'avviso») does not
  print it. 3b: a title is looked for in the first 30 lines only; a reference line longer than 60 characters is not
  read; the general-sentence pattern «avvisa che» (79.19.40.35, «bozza») still removes a notice's own stated
  sentence. 3c: any rito the rules read on the text settles a verified role of that rito, even when another rule
  reads another rito. 3d: whose lawyer the reader is is read from the request's words (a lead word before the
  lawyer's noun in the same sentence); a form with no lead («L'avvocato di Alfa, cioè tu, …») is not read; the older
  pattern still reads «Come il difensore di X ha sostenuto» as the client (as before). 3e: a subject is judged gone
  by the opening word only (a finite verb of the listed ones); another verb opening what is left stays. 3f: the way
  question is asked only for a possession that is the use of a way (`fact_signals._WAY`); a usucapione of a house or
  a field gets no question about when its possession began. Not measured on a run.
- **The procedural reading (79.19.40.35, READ_PROCEDURAL, off).** One more model call a first turn (1200 tokens of
  reply). It adds candidates only: an institute the reading names in words no rubric of the rito's procedural code
  resolves is logged `unresolved` and lost; a rito with no procedural code listed (`CODES`) adds nothing. The wait is
  at most 60 s from its start. Not measured on a run.
- **Request types (79.19.40.37, REQUEST_TYPES, off).** The rules are a closed list (`data/request_kinds.json`,
  «bozza»): a request worded outside them goes to one model call, and a reply that names no request sentence falls back
  to the intake's deliverable. The request is looked for in the message's last three sentences only. The sentence ids
  number the whole message (the facts check's splitter before its case-only filter), so they match the facts check's
  ids only up to the request. Since 79.19.40.38 «nell'interesse di / in favore di / per conto di / a tutela di X» and
  «essendo il legale di X» name the client only when X is named in the story outside that phrase; a client named
  otherwise (a surname the story spells differently) is not taken. The act's name is the words after the act noun up to a stop word, at most eight. The institutes
  form needs the case-first flow on.
- **The act (79.19.40.37, REQUEST_TYPES, off).** `act_by_stage.json`'s ten rows are drafts as supplied; a stage or
  role the intake leaves unknown matches no row and the user is asked. The brief holds only what the analysis kept:
  a ground's facts are the line's cited sentence ids, its rulings the rulings check's kept ones (no rulings check: none);
  the parties come from the first read. The text act's checks are the opinion's; on the variants turn the grounds were
  written on the first turn (with the analysis' material), the template's text has no checks beyond today's
  generation's. The catalogue template's selection reads the act's name; the generator reads the brief, and its own
  prompt and field extraction are unchanged. The variants list was lost in two places, both fixed only under the
  switch: the stored assistant message held the bare question (now the numbered list), and the frontend's pick posts
  the narrated request to `/api/generate/download`, which refused it as «Not a generation request» (now the kept
  brief, when the picked key is one of the kept candidates). Token counts measured only on synthetic briefs.
- **Repairs (79.19.40.38, each under its own switch, off).** Part 1: the line step's «malformed» was found by
  reading the code (the fit's JSON-object format reached the line and analysis calls); that the retry then runs is not
  verifiable offline (it runs only if the 25 s reserve has time left). Part 2: the procedural search's own places
  hold at most `PROCEDURAL_SEARCH_K` × `PROCEDURAL_SEARCH_EVENTS` articles; on the writer's path (`OPINION_WRITER`)
  the fit does not judge procedural articles, so their `fit` reads «non giudicato: procedura». An old reading-store
  reply that copied a quote is still read by the quote. 3a: a law written in a form `canon_law` does not know (a law
  named by its title alone) is matched as before. 3c: the stage is the title's only where a title is read
  (`STAGE_FROM_TITLE`'s reader, in the upload, else the message); with no title, the intake's stage as before. 4b: the
  cause of the three calcolo results was found by reading the patterns (the old `\bcalcol\w*\b` matched any word of
  the family, «calcolato», «il calcolo del termine»), not on the 2,329 requests, which I do not see; the new patterns
  need a compute verb on an object or a request verb. 4e: the cause of the 37 «niente» readings (the imperfect tense,
  letter parties «X», «Y» and initials «sig. R.» not counted as narration) was found with synthetic messages only;
  the 37 were not seen. 4a: the «Istituti in gioco» opening is built only on the writer's path (`OPINION_WRITER`), from
  the articles the writer was given; an institute with no given article is not named. 6a: the header «Il parere è
  scritto per …» names the posture's role for the request's client; a client the story names in no role keeps the
  posture's side. 6b: the penalty is read from the first sanction formula on; an article whose sanction formula is
  worded otherwise is read from its start, as before; stored entries are re-read at run time until
  `scripts/fill_procedural_store.py` is run again (Flav's command). 6c: an institutes-form item is kept only when it
  cites an article the writer was given; a correct item citing a norm not given is removed.
- **The fit's feed (79.19.40.39, Part 1, each switch off but `GENERAL_PART_GATE`, on).** The feed and the writer's
  approved list run on the writer's path only (`OPINION_WRITER`). The same-unit step (`FIT_SAME_UNIT`) reads the
  graph's Sezione and Capo units: a text loaded without units (or an article outside any) gives nothing, logged. The
  name step by meaning (`NAME_STEP_BY_MEANING`) searches only the codes and documents the first reading searched; an
  institute the first reading did not name is not searched. Everything past `FIT_MAX_VERDICTS` is not judged and not
  delivered, with one `article_fate` line each. Measured only with a stub of fixed latency: 60 candidates are 8 calls
  in two waves of 4 (about twice one call's time); if every call reaches its 20 s deadline, 8 calls and 16 half
  retries, about 120 s. The real model's latency per call was not measured (offline). `WRITER_APPROVED`: the cap
  (15) counts beyond the lines; the «argued or set aside» count reads citations sentence by sentence, so an article
  discussed without its number counts as ignored and gets a repair sentence; the repair is one call, its sentences
  checked like the opinion and placed before the last section. 1g: an article that entered the pool by a path this
  build does not track lands in `pool_fates_unrecorded` (the counter is the check, it is not 0 by construction).
  79.19.40.39.1: procedural articles go to the writer as their own group again (Part 1).
- **Repairs (79.19.40.39, under `REQUEST_TYPES` / `CASE_FRAME` / `READ_PROCEDURAL`, off).** 2b: the client's role is
  read from closed patterns about the named party (`role_reading`, «bozza»); a party referred to only by a pronoun
  or a description («la società», «il mio assistito») is not read, and the role falls back to the posture's side,
  the task, then the claiming reading (79.19.40.39.1: the words for the reader's client are read). The heavier-qualification bar compares the maximum pena of the procedural
  store; an article whose pena the store does not state is not barred. 2c: a reply naming no act and bringing no
  case is asked again once; a second such reply goes on as a new request (otherwise a user who changes subject
  would be held on the question). The reply to an opinion's offer is read only for «sì» or an act's name; any
  other reply goes on as a follow-up. A summary confirmation added after the answer hides the pending question (the
  last assistant message is read). 2d: a template's own articles are read from its catalogue fields only. 2e: the
  conclusions and the signature are found by closed heading lists (`act_skeleton.json`, «bozza»); none found, the
  grounds go at the end, logged. 3a: a scanned quote passes at 0.9 similarity with every number matched; a reworded
  quote of different meaning but the same letters and numbers would pass. 3c: the investigation kinds are a closed
  list of nine; anything else is «altro».
- **Repairs (79.19.40.39.1, under the switches they belong to).** Part 1: the procedural group is the search's
  places only (placed, then in the cap's set) graded 2 or 3; a procedural article reaching the pool another way is
  still not delivered under `WRITER_APPROVED`. Part 2: the role words and the defence forms are closed lists
  («bozza»); a pronoun alone («lui», «la stessa») is not read. The family moves to «penale» only on penal evidence
  with nothing civil against the client. A «condanna» fixes the accused only with a request to challenge it or a
  sentence naming the client; a conviction of another party with an appeal asked by the victim's lawyer would read as
  the accused (no such case in the synthetic set). «Difensore di X» is read alone as a sentence or a heading only.
  Part 3: the tolerance is per word (look-alike swaps, one dropped or added character from five letters); a scan that
  drops a whole word, adds a page number or a header inside the quote still fails, and the log says where
  (`stopped`). The re-ask by sentence id is one call; a description the model cannot place stays unverified. Part 4:
  the side check reads closed word lists (`_AFFIRM_RE`, `_NEGATE_RE`): a sentence that affirms the charge with a
  negation elsewhere in it is not caught. Where the wrong article number of the 4a run came from was not found in the
  code: every removal drops the whole sentence and no step replaces a number; the writer itself attributed the
  justification to an article it was given, because the brief lacked the justification's own article. Part 5d: the
  seconds are logged by phase from this build on; the cause given is from the code (three deadlines a batch), not
  from a measured run.
- **The case frame by sentence numbers (79.19.40.40, FRAME_BY_NUMBERS, off).** What still reads a quote with the switch
  on: nothing in the frame's own reading (no quote is asked for, `quote_check`, `scan_found` and `frame_quote_match` are
  not reached). Outside it: a frame call not back in time, or a reply with no quesito verified, takes the rules' quesiti,
  verified word for word against the text as before (`rules_quesiti`: the rules' own words, not a model's quote);
  READ_PROCEDURAL still reads an event given as a copied sentence (`read_procedural._sentence_of`). The steps after the
  frame read its «perche» / «frase» / «citazione» as words (the consumer check, the charge's query, the procedural
  facts), now the cited sentences' text. Limits: the ids say where, not that the value is right -- a role, a rito or an
  istituto the cited sentences do not support is verified all the same (only the charge's article numbers are checked
  against them); a party's name is no longer checked in the text; a quesito is its whole sentence, a lead-in included;
  the charge's number check reads digits (a number scanned as letters, «64O», is not found; a stray digit of a date
  in the same sentence can match a one- or two-digit article); a sentence the splitter cuts across lines must be cited
  by all its ids (a short piece the splitter drops is read with the sentence before it, 200 characters at most). The
  ids equal the fit's for the case's first 80 sentences when the frame reads the case as the fit does (`case_text`);
  the request's own sentences are numbered after them. Not measured on a run.
- **The role by sentence numbers (79.19.40.40, ROLE_BY_NUMBERS, off).** The closed list cannot express: the client as
  the victim of a crime it has not reported (no kind for a harm the client suffered: «none», the intake's role); the
  other party appealing a decision in the client's favour (the client appellato: neither a claim nor a decision against
  it); a third party called into the case or intervening (terzo chiamato, interveniente); a counterclaim (the client
  sued who claims back is read as the defendant, its own claim lost as a side); a client on both sides of two separate
  matters (one role per case, defence first); a decision outside a penal matter (an injunction, an administrative act,
  an assessment) decides nothing by itself (the intake's role, or the client's challenge: the claimant). A charge with
  no claim against the client makes the matter penal (as the patterns' rule did). One call per case; a failed call or
  an invalid reply leaves the intake's role. Not measured on a run.
- **Repairs (79.19.40.40, no switch of their own; 3c WRITER_MUST_ADDRESS_FORM 0).** 3a: a heading inside the act's head
  (before its first body section) or naming an authority, the act, a party or the signature (`_KEEP_LINE_RE`, a closed
  word list, «bozza») is never removed, even when nothing follows it -- an empty body heading with one of those words
  («Sulla data del fatto») stays. 3b: the case's own rito is read from the frame, the posture or the intake
  (`followup.own_rito_view`); the tax rito has no procedural law in `OWN_PROCEDURE` (d.lgs. 546/1992 is not a procedure
  law of `procedure_article`), so a tax remedy outside the search's places is still not delivered. 3d: the defence's
  ground is the «Linea difensiva» (or the relabel's «difesa») only; a lesser qualification the analysis gives as a
  subordinate line is no defence ground for the premise, and with no «Linea difensiva» the act is not drafted.
- **Drafting from a case (79.19.40.41, ACT_DRAFTING, off).** Off, an «atto» request with a case gets the opinion and
  the act's name only; the named act is the request's or the act table's (`choose`), not checked against the opinion's
  line. The interactive rounds (not single-shot) do not print the named act. Where `REQUEST_TYPES` alone started
  drafting (all now behind `ACT_DRAFTING`): `request_blueprint.applied` (the act route), `interactive_flow.request_form`
  (the act form, then `act_drafting.prepared`), `offers_act` / `act_offer` (the opinion's offer and its pending),
  the chat's `_act_variant_turn` (a kept question read as its answer), the chat's three act-route branches
  (`_act_case`), `/api/generate/download`'s kept brief. Not measured on a run.
- **Repairs (79.19.40.41, no switch of their own).** 2a: only the forms «kind [date] n. N[/YYYY]» and «kind N/YYYY» are
  read as one act; a law named by its title alone («codice della crisi d'impresa») is read as before (`code_or_law`).
  A penal law's pena is read from its row's text when the rows hold it; the procedural store still reads the c.p. only,
  so with no row its pena is unknown and the riti are computed on the pena's absence (as for an unknown c.p. pena); a
  rite gate or limit that lists c.p. numbers never applies to it. 2b: the charged articles come from the verified frame,
  the intake and the records named in the case -- a charge only the writer reads in the documents is not in the block.
  2c: twelve items at most -- a document with more sentences about the client keeps the twelve the model gives first.
  2d: the aggravating test reads the method's circumstance table and the rubrica only; a special law's aggravating
  article with another rubrica is taken as a ground. 2e: the defence line is read by rule -- an article cited (the
  first), else a reply of 2 words to 400 characters; a longer reply is not read as a line.
- **Where the seconds go, and a case the frame read (79.19.40.48.1).**
  - **`stage_calls` attributes by the meters' marks, one answer at a time.** A call belongs to the stage its meter
    was in when the call started (the stage the meter's own `<stage>_llm` count uses); a call that ran into the next
    stage stays with the first. Calls the meter cannot place are listed by the name of their `llm_call` line under
    `unattributed`, with where they fell: before a meter's first stage (the procedural reading started before round
    1's meter), after its last (round 1's meter stops at the end of retrieval: the side, the intake's client and the
    topics' order before the answer meter starts fall here), or on no meter of the session. A worker thread has no
    context of its own and records on the session last opened, as a meter's calls fall back to the meter last made
    active: exact for one answer at a time, approximate under concurrent answers.
  - **`other_s` is time with no model call of the stage's own meter in flight.** It holds the graph, the reranker,
    the embeddings and the code alike: the meter counts graph queries and embedding calls (shown as counts) but times
    none of them, and does not count the reranker at all. A stage that waits on another thread's model call (round 1
    waiting for the first read) shows that wait under `other_s`; the first read's own meter shows the call.
  - **The intake is outside the session.** The case frame's call, the blueprint's model call and the intake's model
    call run before `single_shot` (and before `total_s` starts): they are in no `stage_calls` line.
  - **Tokens are the server's.** A call whose reply carries no usage (a streamed reply without it, `call_chat_n`)
    counts in `tokens_unknown`; its tokens are not in the sums.
  - **GIVEN_BY_FRAME reads names, not narration.** A verified party is in a sentence when its name is there as
    written (`case_frame.name_found`), or when the frame cited that sentence for it (`FRAME_BY_NUMBERS`); a party
    named only in the request sentences makes no case. Only the message is read (with an upload «given» is never
    «niente»). Nothing changes in the narrative rules themselves: a present-tense story of parties written as
    initials or in capitals is still no case to them, and the blueprint's client is still cut at the first full stop
    of initials («difensore di M.R.» names «M»).
- **An opinion or an act (79.19.40.49; REQUEST_OBJECT_DECIDES, REQUEST_CONFIRM, ANSWER_STATES_REQUEST,
  CLIENT_INITIALS, off).**
  - **Part 1 reads the object right after the verb.** The object is the first noun past the verb's articles and
    adjectives («un breve parere», «la bozza di ricorso»), and those joined to it by «e», «o», a comma in the same
    clause. An object further away («redigi, se ritieni opportuno, il ricorso») or a verb after its object («il
    ricorso, redigilo») is not read: the verb then governs nothing nameable and the model decides. An act's name runs
    to the file's `act_stop` (eight words at most).
  - **U2 is dead with part 1 on.** Part 1 aligns the intake's deliverable to the blueprint before the reasons are
    read, so the two never differ: U2 fires only with `REQUEST_CONFIRM` on and `REQUEST_OBJECT_DECIDES` off.
  - **U1 on «fammi sapere come muovermi» needs part 1.** Without it the sentence is no request (`request_marker`
    reads none), the narrated case reads «parere» by rule and nothing is uncertain. With part 1, «fammi» makes it a
    request governing nothing nameable: the model decides, and only its failure is U1.
  - **The card has no buttons today.** The front end does not read `interaction`; the question reaches the user as
    the answer's text (the choices spelled out in it) and the reply comes back as the next typed message. The card's
    `choices` and `free_text` are there for a front end that renders them.
  - **The reply's turn replays the first message.** The first message (and its documents' ids) is kept on the
    question's assistant message and run again as a first turn: the intake gets no history, but later steps that read
    the session's messages see the first message and the question before it. The turn's user message is written with
    the reply's text after the answer (`_confirm_turn_restored`); a failure in between leaves the first message's text
    there. A reply that brings a new case is still read as the answer to the question.
  - **The question is asked once per session**, by the assistant messages' type: a session summarised past that
    message can be asked again.
  - **The stated line is single-shot and the drafted act only.** The rounds flow (`follow_up`), the ask-case reply,
    the generation route and the out-of-scope copy print no line; an act drafted after a pending question has no
    blueprint kept and states «atto — <name>» alone.
  - **Initials are read where a reader cut them.** `whole_name` extends a name the readers gave («M», «M.R», «T»); a
    name no reader found stays unfound (`interactive_flow.stated` still gives none for «difensore di M.R.»: the
    blueprint's own forms and the intake's rule do). A surname after an initial that is also a usual sentence opener
    is not taken.
- **Build 83 (79.19.40.83; REPEAL_READ, LAW_TABLE_FETCH, CARD_WORDING, RUBRICA_CLEAN and CITATIONS_FROM_BODY off by
  default; item 4 under WRITER_PROMPT_SHORT; items 2, 3 and 8 data).**
  - **A repealed article is read from what is stored.** A whole-article note in another Section counts only when it
    names its act, closes its text, is not in a cut chunk and follows the text read's first words with no heading
    between. An article whose only note sits in a Section that also opens another article, or whose text read has
    its first words nowhere before the note, stays live. On the 8 Oct export, 111 of the 128 listed articles it holds
    read repealed; 17 stay live (733-bis c.p. and 527 c.p.c. store nothing; 149, 293, 398, 602-bis, 702 c.p., 209,
    2440-bis, 2766 c.c., 55, 314, 412-bis, 681, 711, 797, 803 c.p.c. carry their note in a Section the ownership
    rules refuse). The December data may differ: `scripts/repeal_read_check.py` runs on any export.
  - **Ten articles outside the list read repealed with the switch on** (2090, 2623 c.c.; 268-ter, 493-bis, 625-ter
    c.p.p.; 461, 563, 575 c.p.c.; 536, 732 c.p.), each with a whole-article note naming its act.
  - **A part repeal is told by its words only**: «Comma …», «Il … comma», «Le parole …», or «limitatamente»,
    «nella parte in cui», «ad eccezione», «tranne», «salvo il comma» within 40 characters of the verb. A whole
    repeal worded otherwise (a list of commi all repealed) is read as a part.
  - **Only the charge, the claim and the chosen line reach the writer repealed.** A repealed article named
    elsewhere (a candidate, a topic, a note's article) is still dropped as before.
  - **The law table maps by number; the long forms by the store's own reader.** «decreto legislativo 81/2008»
    resolves through the table's alias; «R.D. 773/1931», «regio decreto 773/1931» and «legge 157/1992» resolve only
    once the document is loaded (by number and year in its name); «TULPS» and «TU sicurezza» never.
  - **d.lgs. 28/2010 keeps both editions, the 2026 first.** A label or a fetch by the law reads the 2026 document;
    a row retrieved from the 2025 edition by search still enters as before (the family gate knows it as mediation),
    and a label carrying the 2025 edition's own name is that document.
  - **The five laws about to be loaded carry «not_loaded»** (the notes' check counts them unresolved, as before):
    remove it from each entry once its document is in the graph.
  - **The short instruction's marks**: a date, interval, figure, term, pena, rito or procedural claim the checks
    question is left unmarked in the opinion (recorded in `marks_withheld`); a check that removes a sentence still
    removes it -- only the mark is withheld.
  - **The card's charge label needs the stated charge** (`stated_articles`: the frame's verified charge or its bound
    «addebito_o_domanda»); a line the client resists that is not that article is labelled as a line. «Penal» is the
    article's code (c.p., c.p.p.) or the settled role's family.
  - **The risk request is read by words** (`RISK_RE`): «che cosa rischia», «iniziative … prese nei suoi
    confronti», arrest, custody and measures. The measures topic takes any graded live procedural record whose issue
    or rubrica names arrest, custody or measures; an article on them the material does not hold is not offered.
  - **A rubrica is cleaned where the code prints it**; a rubrica the writer copies into the body (outside «Istituti
    in gioco») keeps its note numbers.
  - **The brief may be cut**: 400 words in Italian are close to its 900-token cap; a cut brief is not used (`WHY_CUT`).
- **Fixes after n8, n9 and the replay tests (79.19.40.82; LINE_TYPED_SPECIAL and WRITER_BRIEF off by default; items
  1, 4 and 6 under WRITER_PROMPT_SHORT; item 3 under HEADER_CLEAN).**
  - **The questions are never re-asked under the short instruction**: a question with no section after the outcomes
    is recorded (`questions_unanswered`) and nothing else. `reask_reason` also names «note» when NOTE_REASK's check
    is what asks (the brief listed untreated, passage and none only; the note's re-ask was kept, not removed).
  - **A typed special article is read only where a law follows its number**: «art. 49 d.lgs. 36/2023», «artt. 19 e
    21 l. 241/1990», a dated law, a code other than the four, a law the tables name. «art. 49 del codice appalti»
    with no number and no table entry is read as before (not read). A reply mixing one special article with a
    reference neither reader reads is answered as today («non riesco a leggere il riferimento»). The chosen label is
    the store's («49 Codice degli Appalti 2026»), not the lawyer's spelling. Only the first article not found is named
    in the sentence.
  - **The plural header reads the name's first words only**: a number, or a lower-case «i», «gli», «le» opening it,
    or joint clients. «Tizia e Caia» without CLIENT_JOINT is singular («che fa valere»); a company name with a capital
    «Le» stays singular.
  - **The brief's call costs up to 60 s before the writer** and its reply up to 900 tokens more in the writer's
    message; the window trim runs before the brief is added (the prompt is measured without it). On the second model
    «thinking off» is sent only as `enable_thinking: false` inside a `chat_template_kwargs` that WRITER_LLM_EXTRA_BODY
    already carries; with none, no thinking budget is added and nothing else is sent. On the default model the
    no-reasoning body is sent when LLM_THINKING is set to anything; unset, nothing (as ai_chat). Its text is kept only
    with the answer's saved messages, so with RUN_RECORD off the text is logged nowhere (the record keeps its size and
    hash).
  - **The fallback switch covers the main call only**: the main call, or its retry for length, falling back to the
    default model sends the old instruction and message (the duty list given back, no brief) and runs the old checks.
    A re-ask that falls back after a main call answered on the second model keeps the short messages. The brief's
    call was already made when the fallback happens: it is asked and not used.
- **The short writer instruction (79.19.40.81; WRITER_PROMPT_SHORT and CLIENT_JOINT, each off by default).**
  - **The short text replaces the whole system text**: every per-switch rule line (plan sections, chosen line,
    requirements, no-letter, client list, passage paragraph, shelves, must-address) is gone with it; the blocks in the
    user message stay (the plan, the chosen line's block, the cover list «ARTICOLI DA DISCUTERE UNO PER UNO» when its
    switch is on). The prompt's trimming to the window measures the short text.
  - **Not for the institutes form or CLAIMS_FIRST**: both keep their own instruction (logged
    `writer_short_step_skipped`).
  - **«Treated» is «cited»**: an outcome whose lead appears once anywhere in the body counts as treated, argued or
    not. **«Answered» is a section after the outcomes**: any section after the last one citing an outcome's lead,
    other than «VALUTAZIONE» and «Ulteriore profilo da considerare», answers every question of the plan.
  - **The closing assessment is recorded, never re-asked** under the short instruction (`assessment_found`,
    `valuation_first` in the plan record); the «ESITO» layout checks do not run.
  - **Skipped, not adapted**: the line-match re-ask, the required-articles / line-holds rewrite, the secondary
    paragraphs (the last two run only without a plan). With the short instruction they never run.
  - **A missing or empty file turns the switch off for that answer** (logged `writer_prompt_short_missing`): old
    instruction, old checks.
  - **Joint clients need each name whole and adjacent** (CLIENT_JOINT): «Tizio e Caio», «Tizio, Caio e Sempronio».
    «Tizio e anche Caio», or a name the reply gives only in part, is asked again as before. The label is the reply's
    words; later steps that look the client up by one party's name may not find «Tizio e Caio».
- **Small fixes for the separate writer (79.19.40.80; nine items, each off by default).**
  - **The neutral note covers the lawyer's chosen articles only** (PLAN_NOTE_NEUTRAL); an article the step chose is
    still told «invocata contro l'assistito» when the client resists, and an advancing client keeps its line.
  - **The letter strip is by patterns** (WRITER_NO_LETTER): a salutation sharing its line with other text («Caro
    Collega, la clausola …»), an opening sentence with no salutation before it, a signature under the closing formula,
    a closing formula that is not the last line: all left.
  - **The client-list line is an instruction only** (WRITER_NO_CLIENT_LIST): a list the writer copies stays.
  - **Gentle checks need the separate writer's calls with no fallback** (POST_CHECKS_GENTLE). A sentence kept with
    «[da verificare]» still names an article outside the input; the reader decides.
  - **The header's name is cleaned, never given a role** (HEADER_CLEAN; the role after the name was removed in
    79.19.40.81); a name the cleaner does not know («procuratrice speciale di …») stays as given.
  - **Same-code lists read citations as written** (LISTS_SAME_CODE): an article the body names without its code
    («l'art. 572») counts for no code and leaves the list.
  - **«Mentions the article» is a shared content stem** between a frame issue and the article's rubrica
    (RULINGS_QUERY_PER_ARTICLE); an issue worded with no word of the rubrica is not in that article's query. An
    article with no rubrica and no such issue keeps the case-level query.
  - **The passage cap cuts at a «.», «!», «?» or «…» followed by a capital** (RULINGS_PASSAGE_CHARS); an
    abbreviation followed by a capitalised name («Cass. Sez.») can be read as a sentence end.
  - **The note's articles are every article the note names** (NOTE_REASK), including one the note says yields to
    another; the writer may answer it in one sentence.
- **A separate model for the writer call (79.19.40.79; WRITER_MODEL_SEPARATE, default off).**
  - **Only the writer's own calls move**: the main call (and its retry for length), the plan's single re-ask and the
    line-match re-ask, while `write()` routes `opinion_writer._default_call`. The other side's section, the claims
    path's prose, the WRITER_MUST_USE / WRITER_LINE_HOLDS / REMEDY_BY_STAGE rewrite and the SECONDARY_ARGUED addendum
    write opinion text and stay on the default model; so do the act writer, the follow-ups and the article answer.
  - **The prompt is trimmed for the default model's context** (`writer_context`, unchanged): a second model with a
    smaller context can refuse the prompt; that is an HTTP error, retried once, then the default model writes.
  - **One retry, then the default model for the rest of the answer**: a slow endpoint costs up to two timeouts
    (`WRITER_LLM_TIMEOUT_S`, default 240 s each) before the fallback. The retry is the same request.
  - **The allowed-host guard compares host names only**: the same host on another port or scheme passes; a name and
    its IP address are different hosts.
  - **The reply's reasoning is dropped as today** (a `<think>` block in the text; a `reasoning` / `reasoning_content`
    field is never read). A model that writes its reasoning as plain prose without a block keeps it in the text.
  - **Nothing on the second model is deterministic but temperature 0**: no seed is sent unless WRITER_LLM_EXTRA_BODY
    gives one, so two runs of the same prompt can differ.
- **The issue channel, as it should work (79.19.40.78; under RULINGS_BY_ISSUE, no new switch).**
  - **The ruling's structure is read from its words.** The graph keeps no field that says which part of a ruling is
    the facts and which the reasoning in law: a ruling's sections are cut by the generic parser (headings, chunks of
    MAX_SECTION_CHARS), and only `name`, `titolo_articolo` and the text are there. A section counts as «in diritto» when
    its name or heading, or its text, holds «CONSIDERATO IN DIRITTO», «MOTIVI DELLA DECISIONE», «RAGIONI DELLA
    DECISIONE» or «IN DIRITTO» (capitals, or the capitalised form); then only what follows the heading is read. A
    section whose heading words were lost in the parse, or a ruling with no such heading (most ordinanze), is unmarked:
    its sections are then ranked by the issue's words alone. Not checked on the corpus: no server was run.
  - **«States a principle in law» is told by words, not by structure.** A section states one when a sentence passes the
    rulings' rule patterns with no procedural marker and no word of inadmissibility, or names a «principio di diritto».
    An order that explains in law why the appeal is inadmissible can pass the patterns and is then not ranked last; an
    order whose reasoning uses no pattern word is ranked last though it decides.
  - **The map's channel is the case's, not the outcome's.** The map's own similar rulings (by meaning, on the whole case)
    join every outcome's candidates with their similarity; each channel is scaled to its own best, so each channel's
    top ruling scores 1.0 and ties are broken by id. Only the 10 best merged rulings are read.
  - **Parallel calls need a parallel model server.** The outcomes' jobs run up to 4 at once (the fit check's
    `concurrency`; one under SEQUENTIAL_JUDGES). If the model server serves one request at a time, only the searches
    gain.
  - **An unused passage costs a whole re-ask.** It joins writer_plan's single re-ask, so with WRITER_PLAN off nothing is
    re-asked (the passages are still given). When it is the only gap, the re-ask is one more full writer call. «Cited»
    means the outcome's section cites the ruling's number and year; a section that uses the principle without the
    number counts as not cited.
- **Rulings by issue, the passage by the model, every outcome article searched (79.19.40.77; RULINGS_BY_ISSUE,
  RULINGS_PASSAGE_BY_MODEL, RULINGS_ALL_OUTCOMES, RULINGS_LOG_WHOLE new, off).**
  - **The issue is only as good as its words.** The query is the content words of the central issue, the grading
    issue, the map's issue keywords and, on the chosen path, the chosen titles and the lawyer's words (40 words at most,
    OR-ed by the index). A case whose frame names no issue, whose record has no grading issue and whose map found no
    carded ruling has no query, and the channel finds nothing («nessuna questione»). The words are matched by the
    full-text index, not by meaning: a ruling on the same issue in other words is missed; a ruling that shares many
    common words is found.
  - **One section per ruling.** The ruling is read on its best-scoring section alone (16 numbered sentences, the window
    around the article's name when it names it, else the first ones). A principle stated in another section of the same
    ruling is not seen.
  - **Inadmissibility by its words.** An order «only declaring inadmissibility» is a Sez. 7 ruling or an ordinanza whose
    section says «inammissibil…»; it is ranked last, not removed. An ordinanza that decides and also mentions
    inadmissibility is ranked last too.
  - **The calls run one after another.** One search and one call per outcome article, then one check for all: with
    three outcomes, three calls in sequence. Estimated (no server run): about 4.5k tokens in per call (4 rulings × 16
    sentences), at most 300 out; 3-8 s each on Qwen3 at port 8000, plus the check, 2-4 s.
  - **The writer may still leave them out.** The rule asks the writer to use a passage «sulla questione» where it
    decides or qualifies the outcome; whether it does is logged (cited) but not enforced. A passage «sulla questione»
    is never put through the rubrica or institution filters, so one on a neighbouring institution can reach the writer
    if the call and the check both pass it.
  - **The passage by the model is longer material.** With RULINGS_PASSAGE_BY_MODEL each rescued ruling adds up to 8
    sentences to the linking call. Estimated from .76's Part A (309 shortlisted rulings with no candidate in 16 cases):
    about 19 rescued rulings per case, about 155 sentences at most, about 32k characters (194 per sentence), about
    10.6k tokens in per case over its linking calls (no new call; output unchanged); each call at most the context,
    trimmed from the ruling that holds the most. A rescued passage is not re-checked by the patterns: only the call, the off-institution filter and
    the check against the case stand between it and the writer.
  - **An outcome with no record is read on its text alone.** RULINGS_ALL_OUTCOMES builds a record from the article's
    text (no call): its requisites have no status from the facts, so its rulings are ranked by the abstract's overlap
    with that text only; its row read from the graph when the answer lacks it. The record is never stored in the
    state's records.
  - **The whole logs are large.** With RULINGS_LOG_WHOLE every rulings event is printed whole; the build's log alone can
    run to tens of kilobytes per answer.
- **The pause's question as one card of selectable options (79.19.40.76; LINE_OPTIONS new, off, needs LINE_CHOICE).**
  - **The wording is checked by rules, not read.** An option must name its article, use none of the barred words, stay
    under 35 words, name no other article and hold no figure or capitalised word absent from the facts supplied. A
    sentence that passes can still say something the facts do not: a common noun («il risarcimento integrale»), a
    consequence stated as certain, a word of judgment not on the list. A capitalised word the facts do not hold sends
    the option back to the code's label, even when harmless. The procedural topics are labelled by code, never worded.
  - **The call's cost is estimated, not measured.** One call per card (the client card, then the lines card), thinking
    off, at most 700 tokens out; on Qwen3 at port 8000 about 3-6 s, logged as «seconds» in the `line_options` event. No
    server was run for this build.
  - **The client group alone first uses the client check.** With CLIENT_LINE off, LINE_OPTIONS turns its question on;
    the check's record then exists, but the writer's ASSISTITO line still needs CLIENT_LINE. The stance group appears
    only with CLIENT_STANCE on and a conflict the frame recorded; a reply by text does not set the stance.
  - **Procedural topics by words.** An article joins the first topic whose words its grading issue or rubrica holds
    (appeal and time limits, jurisdiction and competence, interim measures, opposition); an article of none is not
    offered. The group is offered only when no request part reads as procedural, and its articles are those
    `plan_questions.procedural_articles` takes (five at most). A chosen topic reaches the writer only with WRITER_PLAN on.
  - **Several lines are cut at three articles.** The articles of the chosen lines join in the order chosen; past three
    they are logged as dropped.
  - **Thirty days, where the state lives.** A logged-in conversation keeps its state in Postgres; an anonymous one needs
    SESSION_RESUME to be found on another worker. A document's conversation (24 h otherwise) is extended to 30 days while
    its card is open. A reply to a card whose state is gone gets the restart offer with the case's first message; when the
    whole conversation is gone, the offer carries no message (the frontend's own copy is used).
  - **The frontend card is needed.** With the switch on, the answer's text is the card's intro: an older frontend shows
    the intro without the options. A reply by text («la seconda») is read as before.

- **Three defects of .74, procedural questions, several typed articles (79.19.40.75; PLAN_NOTES_HIDDEN new, all off;
  the rest under CLIENT_STANCE, CLIENT_LINE, PLAN_QUESTIONS and LINE_CHOICE).**
  - **The stance is one per conversation.** The frame now answers about the dispute as a whole (who brought the claim,
    appeal or application). An answer that contradicts the frame's verified role gives no stance; with no verified role
    the answer stands unchecked. A counterclaim, or an exception the client raises as a line, still gets the «resiste»
    line; the client's own defence rule still gets none. A client established only by the request (not the frame's)
    has no stance.
  - **The request rule reads a few words.** A request sentence showing the client needs «linea difensiva», «difesa»,
    «difese», «tutela», «posizione» or «interessi», then «di / del / della …», then a party's name or the first word of
    one, and one party only. «Difendere il Comune», «per conto del Comune» or a role («del ricorrente») are not read. The
    question over the parties is put only in the single-shot flow with LINE_CHOICE on; elsewhere the writer gets no
    ASSISTITO line.
  - **The removal reads exact labels.** Only the two stance sentences verbatim and the four labels at the start of a line
    are taken out. A paraphrased stance, another label («Fatti accertati», «Chi fa valere la norma»), a label inside a
    sentence or a table, and the requirement list's own wording («accertato (S1)») stay.
  - **A procedural question is found by words.** The pattern names appeals, remedies, time limits, jurisdiction and
    competence, oppositions, interim measures, procedural initiatives and strategy. A question asking the same in other
    words gets no procedural entry. The articles listed are those graded in the material; a procedural rule never
    retrieved is still missing, and the writer is told to say so.
  - **A typed procedural article leaves the outcomes only with PLAN_QUESTIONS on.** When every typed article is
    procedural, they stay outcomes.
  - **Several chosen articles: the rule asks, the code does not check.** The writer is told the others are subordinate
    to the line and must not conclude both ways; nothing after the writer checks that the conclusions agree.

- **Grading, gate, the client's stance, skip rule, marker (79.19.40.74; GRADE_TEXT_WIDE, FIT_SI_ADMITS, CHARGE_GUARD,
  CLIENT_STANCE, SESSION_RESUME; all off; the skip rule's removal and the digits-and-words match under LINE_CHOICE and
  PROCEDURAL_NOTE).**
  - **Wider grading texts cost prompt time.** Each grading call sends about 7,700 prompt tokens instead of about 3,100
    (12 articles of up to 1,200 characters, the case up to 6,000). The calls and their number are unchanged; the
    estimate is 1.5–3 s more per call. It was not measured on a run. With `GRADED_BATCH=window`, the batches shrink on
    the longer texts and the calls increase.
  - **A verified «sì» is the fit's, not the lawyer's.** A grade-2 article the fit judged «sì» with verified sentences
    reaches the material and the lines whatever its rank. The fit can be wrong; its weak «sì» (no case sentence cited)
    admits nothing.
  - **The charge guard reads the charge's own sentences.** «Brought against another» means the frame's charge
    sentences name another frame party and not the client. A charge sentence that names nobody, or names the client
    with others, is the client's. Guarded, the step chooses only among its candidates: in a penal view, the charge
    alone with no other offence on a road is still the lead. A failed step's fallback still leads with the frame
    charge.
  - **The stance is the frame's reading of the case.** It decides one stance per conversation. A counterclaim (the
    client resists the claim and advances one of its own) is not detected: its outcome gets the «resists» line. A
    civil exception the client raises (prescription, an exception of non-performance) chosen as a line is not detected
    either: it gets the «resists» line, which says the client opposes the exceptions. The client's own defence rule
    (an outcome labelled «linea difensiva», or an accused's general-part article) gets no line. A client the lawyer
    names who is not the frame's client: no stance.
  - **The request's articles are offered, not chosen.** They are one line, after the line holding the charge or claim
    the case states, else first. Within the four lines the last other line gives way.
  - **Sessions are read from one file.** The test copy keeps anonymous conversations in `sessions.json`. Two workers
    each write their whole cache, so a conversation written by one can be overwritten by the other before it is read
    back. Conversations of a signed-in user are read from Postgres, as before.
  - **Digits and words.** A term counts as known when its number and unit («60 giorni») are in the material, written
    either way. Number words beyond the duration words the issue records read (one to one hundred and ninety-nine)
    are not converted.
- **Remaining system defects (79.19.40.73; PROCEDURAL_TEXT_ONLY, CLIENT_LOCK, POST_CHECKS_RECORD,
  RULINGS_BY_OUTCOME, SESSION_METADATA_KEPT; all off).**
  - **The printed procedural section reads the block's own marks.** An item is printed only when its line is headed by
    an article of the writer's material and its clause carries «(testo)», «(co. N)» or «(comma N)». A table item that
    quotes an article without the mark, or an article outside the material, is not printed; a clause the renderer marks
    wrongly is printed. «Reviewed» items are matched by their section title and opening words: a table entry reworded
    after its review loses the mark. The intervals are calendar counts from the case's dates, not legal terms.
  - **The client lock trusts what established the client.** A wrong frame client that passed CLIENT_LINE is locked
    too. Descriptions are told from names by the capital letter («l'istituto di credito» merges; «la Banca» counts as a
    name and only loses its «cliente» tag). The side is enforced on the posture and the blueprint's settled role; the
    intake's role, the frame's own «ruolo» and the plan's «posizione» are not rewritten (the frame's is the source of
    the lock). The lock acts from the answer on (`_answer_prepare`); the intake rounds before it are not changed.
  - **Record-only keeps what the check judged wrong.** A claim the claim check judged «no», a citation of a graded
    article outside the material, a lettered point's body and an institutes paragraph stay in the opinion, listed in
    `post_checks`, not marked. Marked sentences keep their words with the invented citation taken out: a sentence whose
    subject was the citation can read incomplete, with «[da verificare]». Counting the material's article texts as
    known lets a date or figure from any given article through, also one the sentence uses for another article.
  - **A passage is «the same» when its printed text is.** Two passages that differ by a word are printed twice; the
    first outcome is the plan's order, else the line step's lines; with neither, every ruling of «Altre pronunce» is
    dropped and only the rulings the prose cites are printed.
  - **Session metadata.** Messages saved before the switch carry no `interaction`; a client older than the switch sees
    the field as before. The resume reads `anchors["interactive"]` only: a state past its TTL (TTL_HOURS) is not
    resumed.
- **Six defects from the third run (79.19.40.72; LINE_CHOICE, PLAN_QUESTIONS, CHOSEN_SUPPORT, PROCEDURAL_NOTE,
  LINE_RANKED; all off).**
  - **What the procedure check (PROCEDURAL_NOTE, after the writer) will miss.** It reads sentence by sentence, one
    line at a time, and acts only on the words it knows: «mediazione» with a duty word in the same sentence; a court by
    its name (giudice di pace, tribunale and its sections, corte d'appello / d'assise, TAR, giudice del lavoro, giudice
    tutelare) with a forum word («competente», «davanti al», «adire», «ricorso al»), an article cited, or the sentence
    opening on it; a rite by its name (abbreviato, direttissimo, immediato, patteggiamento, messa alla prova, decreto
    ingiuntivo, procedimento per decreto, costituzione di parte civile, azione civile nel processo penale); a civil
    claim («risarcimento», «liquidazione del danno», «restituzioni») in a sentence naming the criminal trial or
    «parte civile». It misses: a court or rite named otherwise («g.d.p.», «il magistrato onorario», «il giudice
    monocratico», «il rito di cui all'art. 438», an article number alone); a duty stated across two sentences («La
    mediazione è prevista. Va attivata prima della causa.») or with no duty word («si passa prima dalla mediazione»);
    advice to choose a court without naming it; a statement in a heading line (headings are never marked) or in the
    printed procedural section (code's own text). It exempts a sentence when every word of the matched phrase (each
    word of four letters or more, cut to seven) appears in a given article text (the cited ones when the sentence cites
    any, else all) or in the case: a word present there for another purpose exempts it all the same, and a rite the
    case narrates (a decreto ingiuntivo already served) is not marked even when the advice on it is wrong. It never
    judges whether the statement is correct: a statement the text does support but in other words is marked, and the
    mark is «[da verificare]», never a deletion.
  - **The writer still sees what the material says.** PROCEDURAL_NOTE removes the table-sourced items from the
    writer's copy of the block only. A mediation, court or rite stated in an article text the writer is given, in a
    ruling's passage or in the case still reaches it, and is allowed.
  - **The chosen outcomes are the chosen articles, no more.** With a line chosen, the plan holds exactly the chosen
    articles (at most OUTCOMES_MAX, the rest logged `over_max`); an applied note's branches and the old line become
    consultation material. A note that would have given the right frame for the chosen article is no longer a section
    of its own; its text still reaches the writer when NOTE_FETCH_TO_WRITER brings it.
  - **The request questions are matched by words.** A question is cut at «;» and at a second object («e dell'…», «e
    della …») only when each part keeps two content words; a question asking two things without that form stays one.
    A part with «qualif…» is answered by the outcomes. Articles are tied by the grading issue's words (two shared and
    half of the part's) or, for a one-part question, by a fit citing the question's sentence; an article whose issue
    is worded otherwise is not tied, and the entry then points to the consultation shelf. «Answered» means a section
    takes up the question's words (or its heading «DOMANDA n») and cites one of its articles; whether the answer is
    right is not checked.
  - **The rebuilt record is the splitter's.** CHOSEN_SUPPORT splits every comma by the civil splitter: a comma's
    conditions become requirements, a comma with no condition one requirement; consequences («ne paga il valore») are
    not requirements. A comma longer than the splitter reads, or a requirement written in a later comma by reference
    («nei casi del primo comma»), is not resolved. An offence keeps its existing decomposition. The link call can tie
    a requirement to a sentence wrongly, as the existing link call can.
  - **Anchors come from the co-citation counts as stored.** The first three anchors by co-citation, procedure codes
    (c.p.c., c.p.p., c.p.a.) skipped because they lead most lists; an article that matters but is cited with the chosen
    one in few rulings does not reach the writer by this road.
  - **The layout check reads headings.** `layout_held` asks an «ESITO n» heading naming each outcome's lead with no
    qualification or line section above it; a body that keeps the ESITO sections but argues each one outside
    its section is not caught. `valuation_first` reads the first article the VALUTAZIONE cites: a valuation that cites
    the chosen line first and then calls another outcome the most solid is not caught. Both join the single re-ask; a
    second draft that still fails goes out as written (logged).
  - **The civil line in a penal frame needs the injured party.** LINE_RANKED offers a civil-code article in a penal
    frame only with the posture's role the injured party (persona offesa, parte civile); a wrong frame with the client
    on another side still hides it, and a civil article in a special law is still a non-offence there.
- **Suggestions from retrieval's ranking, client rule, term check (79.19.40.71; LINE_RANKED, CLIENT_LINE, INTERVALS_COMPUTED; all off).**
  - **The ranked offer is only as good as the ranking.** LINE_RANKED offers what retrieval ranked and graded 3, and the
    line step's lead and subordinates; an article ranked low or graded 2 is not offered unless the step chose it. The
    «charged» group of L1 is read from the subordinates' road («addebito definito»); a charge the step holds otherwise
    is not grouped. The only filter is the penal one (not an offence in a penal frame): in a civil case a procedural or
    remedy article can be a line, as asked.
  - **The client rule reads names, not reference.** A sentence with the marker passes when it names no other known
    party by a capitalised name. A party the frame and the facts both miss, named in the sentence, is not seen; a
    party the facts list only by a description («la banca mutuante») is no name; with no party known at all the rule
    does not pass.
  - **What the term check will not catch.** It reads only: one term written as «entro / nel termine di / termine di»
    with a number (digits, or the words it knows: uno to dodici, quindici, diciotto, venti, ventiquattro, trenta,
    trentasei, quaranta, quarantacinque, sessanta, novanta, centoventi, centottanta) and giorni / mesi / anni; exactly
    two dates in the same paragraph (a list item is its own paragraph), both events of the INTERVALLI block (the
    reference date is not an event); one claim word (rispettato, osservato, tempestivo, decorso, scaduto, spirato,
    tardivo, «oltre il termine», with «non» read). It does not catch: a term without a number («termine annuale»,
    «termine breve»), a term in one paragraph and the dates in another, dates the writer moved or rewrote to a day the
    case does not give, a term counted from an event the paragraph does not date, terms in «giorni liberi» or with a
    suspension, a paragraph with two terms or three dates, a claim with no claim word («la richiesta è valida»), a
    conclusion drawn elsewhere in the opinion, and the procedural section itself (code's text, not checked). It counts
    calendar days and months from the earlier date and never decides which event starts the term.
- **Fixes to the line-choice slice (79.19.40.70; CLIENT_LINE, LINE_WIDE, LINE_CHOICE, PROCEDURAL_NOTE; all off).**
  - **The assistance marker reads words, not reference.** «Refers to the client» is decided by the frame: the client
    alone on the client's side among the frame's parties, and no other party (the frame's or the facts' extraction's)
    named in the sentence. A sentence that names the client by a description the frame does not hold («l'istituto di
    credito») passes on the marker; one naming nobody and the frame listing two parties on the client's side does
    not. A frame with no parties never passes on the marker.
  - **No line when the client could not be asked.** A frame client the check cannot show, with no question asked (not
    single-shot, a later answer, LINE_CHOICE off, or no party to offer), sends the writer no «ASSISTITO» line: the
    writer then has the frame's client wherever it had it before the switch.
  - **The wide plan's filter is the line step's predicates.** A protective or precautionary measure is caught only as
    a procedural article (c.p.p., c.p.c., c.p.a., a procedure law) or, in a penal frame, as no offence; a measure in
    the c.c. in a civil frame (an order of protection, say) is not caught, since no table lists measures.
  - **The top-up stops at two lines.** Fewer than two lines from the plan take today's step's lead and subordinates,
    distinct articles, until there are two; a plan giving two lines takes none.
  - **A typed article's fit is one more call.** With no verdict, the fit runs on it alone (the co-cited path's call),
    after its record (no call) and its link to the case sentences (one call, bounded by LINK_SECONDS, 30 s). Not
    measured on a run: in k1 the co-cited fit on six articles took 4.2 s; the article's own seconds are logged in
    `line_choice` «applied» «added».
  - **Dependencies come only from switches already built.** The provisions an article depends on (2042 c.c. for 2041
    c.c.) are gathered by ARTICLES_IN_GROUPS with COMPANION_BY_LIFT for every outcome lead, the chosen line included;
    the co-cited anchors run on the lead in any case but keep an anchor only through the fit (2042 c.c. in k1: grade 2,
    fit «no», not given to the writer).
  - **PROCEDURAL_NOTE binds by instruction only.** No check removes a sentence of the body that rests on a computed
    item; the rule and the «(da verificare)» marks are in the writer's message only.
- **The line chosen by the lawyer, first slice (79.19.40.69; LINE_CHOICE, LINE_WIDE, CLIENT_LINE, LINE_FIXED_AS_HINT,
  INTERVALS_COMPUTED, PROCEDURAL_NOTE; all off).**
  - **The offer is single-shot and first answer only.** `line_choice.after_step` pauses only in `single_shot` with no
    answer given yet; the rounds flow, an act route and a second answer in the same session are not paused. A reply
    while the phase is LINE_OFFERED that the intake reads as a new case is a new request (the offer is dropped).
  - **The resume keeps the prepared answer in the process.** `_answer_prepare`'s values are held in memory for 24 h
    (64 at most) under a token in the state, with a JSON copy in the state as the fallback (tuples and sets restored by
    name). A restart between the offer and the reply resumes from the copy; a value the copy does not restore
    faithfully (an object that is not plain data) is rebuilt as plain data. Not measured on a run.
  - **Free text is kept, not parsed.** A reply with no pick, no number, no «procedi» and no article reference is kept
    verbatim as «indicazione dell'avvocato» when it has three words or more and is not a question; the step's line
    stays the lead and the words bind the writer. A shorter unclear reply asks once more; a second unclear one takes
    L1 and the answer says so. A conclusion is read only after «conclusione:» (or «conclusione è / sia») or
    «conclusione che / di / a cui»; other wordings stay inside the kept words.
  - **Typed articles go through `citations.article_refs`.** A special-law reference the parser does not read, or an
    article not in the corpus, is shown as not found and asked again; the special-law parser is out of scope.
  - **Several articles: one main, up to two outcomes.** The first is the line, the next two the outcomes (OUTCOMES_MAX
    3); a fourth article is not used. The multi-article outcome shape is out of scope.
  - **The protection covers `opinion_writer.checks` only.** A sentence, paragraph or section citing a chosen article is
    kept (recorded `chosen_kept`) against the sentence drops, the rito removal, the letterhead and the letter-body
    removal. The other post-writer rewrites (the claim check, the date and figure removals, the repair call's own
    output, the other side's section) are unchanged and may still cut such a sentence.
  - **LINE_WIDE is an extra call, under LINE_CHOICE only.** Today's step still runs first (its records, its fit, its
    candidates); the wide call adds one call of up to 1,500 tokens with thinking on. Its articles are the writer's
    shelves as `opinion_writer.material` computes them: grade 3, and grade 2 within NO_ROAD_TOP_N. The brief's «top 30»
    holds only where the env sets NO_ROAD_TOP_N=30; the code default is 2. A plan whose first label is unknown or that does
    not parse is retried once, then the offer falls back to today's lead and up to two subordinates.
  - **CLIENT_LINE asking needs LINE_CHOICE.** The check, the writer line and the log-only defaults run alone; asking
    who the client is uses the pause and so needs LINE_CHOICE. With the defaults log-only, a case whose client the frame
    does not name reaches the writer with «non accertato» and no assumed side: the side-based parts (other-side
    section, exposure by side) get no side. Two clients, or a client named only by role, are not modelled: the name
    must be inside the quoted sentence.
  - **Intervals read dates sentence by sentence.** Each pattern's dates, non-overlapping, at most 12 events; a bare
    year after a number or a slash («n. 241», «241/1990») or past the reference year is not a date. A date the case gives in
    words («il giorno dopo», «tre mesi più tardi») is not read; a month or a year alone gives a range. Several periods
    or several parties' timelines are one list in the text's order.
  - **The procedural note is one sentence of code.** It is put before the procedural section's body whatever the
    section holds; it does not say which part came from tables.
- **The fit check stops vetoing, two shelves, a record-only legal check (79.19.40.68; FIT_NOT_VETO, FIT_FORM_DEPENDS,
  KEEP_RETRIEVED_CITATIONS, FIT_REASONING, WRITER_SHELVES, LEGAL_CHECK; all off).**
  - **A: the cap is not raised, and it is usually full.** The admitted articles left out today come after today's
    candidates; with LINE_LIST_ORDER the six slots are often taken, and then the admitted «no» is logged in `left_out`
    («ammesso (FIT_NOT_VETO), oltre i posti dei candidati») and is not listed as an R record either. The line part runs
    in `line_step.analyse`: `distinction_notes` and the `established` probes, which call `line_candidates` directly,
    are unchanged.
  - **A: «admitted» reads the article trace's rank** (the place in `retrieved`, else `retrieval_top`), not the records'
    `rerank` / `fused_rank`; a grade-2 record with neither is not admitted.
  - **A: a no-road grade-2 admitted article is handed over whatever its verdict.** `grade2_withheld` is a road rule
    (no road, past NO_ROAD_TOP_N by the reranker's place); the fit only orders it (a «no» last) or gives a road (a
    verified «sì»). With the switch every admitted one past the cut is handed over (`fit_not_veto_given`), a «dipende»
    or unjudged one too. Under WRITER_APPROVED the admitted articles not approved go as «admitted» (Possibili), past the
    approved cap: the material grows.
  - **B: a verified state stands.** A «no» whose state is «verified» (it cites its facts) is not turned, even when
    verify objected to its wording; a weak «sì» or «dipende» has a route and is not turned. The turn is made once,
    after any re-ask.
  - **C: all or nothing per sentence, main checks only.** A sentence citing a kept article beside one never graded is
    removed as today; the repair's checks and the other writers' checks do not keep.
  - **D: the fit's own bind, not `_call_chat`.** The body is the one `_call_chat(reasoning=True)` sends; the reasoning
    text is dropped from the reply, not recorded. `judging_fixed` keeps the first call of a type: fit_feed's same-unit
    call and role_fit are typed «fit» too and stay without reasoning, so when one of them runs first the line shows
    their `thinking: false` and the reasoning call under «also». The record's `fit_calls` is process-wide, cleared at
    each request's start: two requests at once in one process mix their entries.
  - **E: needs a plan.** No plan, or no outcome lead among the texts: the three tiers. COVER_RULE (WRITER_COVER_GIVEN)
    and the WRITER_SECTIONS rule still say «Linee» e «Confermati»; under the shelves their list is the Apply shelf.
    The must-address list exists only with WRITER_APPROVED: the shelves do not make one. A reference text with no
    sentence end or comma within the cap is cut after its last whole word. The context trimming still runs after the
    shelves and may shorten an Apply text.
  - **F: the request waits for it.** It runs in `api._interactive_reply` before the run record, up to
    LEGAL_CHECK_TIMEOUT_S. It checks `opinion_writer.text` (the writer stage's prose after its own checks and repair),
    not what `interactive_flow.opinion_answer` does to the prose afterwards. Only the writer's main path keeps the
    material: follow-up turns, the other side's section and the acts are not checked.
- **The fit check's passage in the plan only (79.19.40.67; WRITER_FIT_PASSAGE_SCOPE, all).**
  - **«plan» needs PLAN_ASSESSED.** Without the assessed plan there is no outcome to carry the passage: with the scope
    «plan» the prompt is then exactly the switch-off prompt, with no rule, and the record lists no passage.
  - **Only an outcome's lead carries one.** A passage on an outcome's other articles, or on a «sì» article no outcome
    leads, is not shown anywhere; the fit's judgments are unchanged.
  - **The plan line names the sentence ids only**, the ones the fit's judgment cited that are case sentences; their text
    is in «base di fatto» only when the plan's basis cites the same sentences.
  - **A value other than «all» or «plan» is read as «all»**, logged once per value in the process's log, not in the
    run record (which lists the scope in force).
- **The fit check's passage reaches the writer (79.19.40.66; WRITER_FIT_PASSAGE, off).**
  - **Only a «sì» with verified ids has a passage.** The fit fills `passage` after the cited ids pass its checks; a «sì»
    whose ids failed keeps it empty and gets no line. A «sì» judgment whose verdict is not «sì» (judged again) gets none.
  - **The late judgments are kept apart, not in `judgments`.** Their passages reach the writer and the plan, but not
    `writer_plan._fit_cites`: the plan's basis and standing stay as they were (a late «sì» still finds its sentences only
    through its verdict's «why»).
  - **The passage goes where the writer's main message goes.** A follow-up turn, the other side's section, the
    claims-first path and the rewrites build their own prompts and do not carry it.
  - **The diagnostic reads durations, ranges and fractions only** (`figures_of`): amounts in euro, percentages and dates
    in a passage are not counted. A figure counts as present when its value is in the text anywhere, not next to the
    article.
  - **`writer_context.pointers` still looks for the passage on the verdicts**, where it never is: the context cut is
    unchanged. The added lines count in the prompt's measure like any other text.
- **A second check on the facts of a note that passed (79.19.40.65; NOTE_FACTS_CONFIRM, off; NOTE_CONFIRM_TIMEOUT_S,
  45).**
  - **Only a sentence id is checked again, never a «no».** A fact the first check missed stays missed; contrary facts
    are never asked again, so a contrary fact wrongly found still rejects the note.
  - **«Applies» is the rule in force.** With NOTE_FACT_STATES on an open note's supported facts are confirmed too, and
    a refused fact gives the state a first-check «no» gives (the record's `confirm` keeps the sentence first named).
  - **A failed, late or unreadable call keeps the first answer.** The note is then not kept for a later answer of the
    same case, so the next answer asks the fact check again. A late call is not waited for and not asked again
    (JUDGING_FIXED's retry is the fact check's only).
  - **One call per fact, all in parallel.** An answer with many judged notes sends that many calls at once (up to
    NOTES_JUDGE_MAX notes × their facts and branch facts); the server's queue decides how long they take. Seconds per
    answer are not measured on the live model.
  - **The reasoning body is sent whatever LLM_THINKING says** (`thinking_body()`, as the vLLM template reads it); an
    endpoint that rejects `chat_template_kwargs` fails every confirm call, and the first answers stand.
  - **The call is in Italian whatever the answer's language**: the brief gives the message only in Italian.
- **Assessment check repair, a note's general-part article as the defence line, notes per call (79.19.40.64;
  NOTE_DEFENCE_GENERAL, off; NOTES_PER_CALL, 4).**
  - **The VALUTAZIONE section's end is read from the headings' form.** A «#» or numbered VALUTAZIONE heading ends at the
    next heading of its level or above; a bold or plain one ends at a «#» heading, «ESITO n», «MOSSA», «Mossa
    consigliata», «Altri articoli considerati», a numbered bold heading or a plain numbered line in capitals. A plain
    numbered heading in lower case («6. Conclusioni») inside a bold-headed body does not end it. Of several VALUTAZIONE
    headings the last at the highest level is read. The check still reads only the citation of the first outcome's
    article.
  - **The defence line comes only from a listed general-part lead of a note that settles.** A note's «fetch» articles,
    a recommend or guide note (NOTE_AUTHORITY on), a general-part record the grading found and no note leads: none of
    these becomes the «linea difensiva». One article at most (the first settled).
  - **A reply with no valid «linea» passes only when it names none.** Two «linea» items, a «linea» refused on the retry
    (a non-offence, a listed record) still make the step malformed and fall back (then the defence line is added to the
    fallback's analysis). With the charge's fit a verified «no», the charge is still the «linea» in that path (the
    accusation's thesis), against row 125.
  - **The defence line's text reaches the writer as a line when it is a record, else as a note's «fetch» article** (its
    row read by the writer's fetch). Its thesis («tesi») is empty: the model is not asked about it.
  - **The plan's accused is the plan's reading or the step's.** `writer_plan.accused` reads the settled role (CLIENT_POSITION, the request blueprint); when that is empty the line step's side «difesa» puts the defence line first. The order of the rest (by pena for an accused) still follows `writer_plan.accused` alone.
  - **NOTES_PER_CALL** changes how many notes share one call; the counts of r63 (15 of 260 pairs apply only in a group,
    7 only alone) are not re-measured here.
- **The plan assesses, and a note's authority follows its facts (79.19.40.63; PLAN_ASSESSED, off; NOTE_AUTHORITY's
  table changed).**
  - **The plan's line is the step's article, not only the client's line.** When `must_use.client_line` gives none
    because the step fell back to its first candidate, the lead is not exposed or the client is accused with no defence
    line, the plan takes the step's `linea_principale`; with no view or no article it has no line (`no_line`). The
    writer's other uses of `client_line` (the line checks, the main-line section) are unchanged.
  - **A line's basis is the fit's citations only.** Its elements met are printed in the facts line but are not its
    basis; a fit with no cited sentence leaves a line with no basis (the first outcome then reads condizionato with
    «un fatto del caso che fondi l'art. …»). A note's branch with no `when` fact met has a basis only when
    NOTE_FACT_STATES records the note's supported facts.
  - **An unsupported outcome is not handed as material by the plan.** Its article reaches the writer only by another road;
    the closing line names it. Over OUTCOMES_MAX, a supported outcome is dropped as before (logged `over_max`).
  - **The VALUTAZIONE check reads a heading** («VALUTAZIONE», or «Valutazione» as a «#» or bold heading) and the
    section to the next heading; a bold line inside the section ends it. The section must cite the first outcome's
    article; nothing checks what it says of the others.
  - **A draft note settles the line as an approved one.** `RECOMMEND_BRANCH_LINE` (a recommended single branch) can no
    longer be printed: one met branch is fix or bound. The act's `notes_for_act` still hands every applied note's
    «fetch» articles and block (not leads). Not measured on a run.
- **Note fact states, note authority, run record, replay (79.19.40.62; NOTE_FACT_STATES, NOTE_AUTHORITY, RUN_RECORD,
  off; scripts/notes_replay.py).**
  - **«core» and «soft_not» are read only as the lawyer writes them.** A note without `core` takes every fact as
    core (as .61); a note whose `core` or `soft_not` is malformed is skipped by the loader whatever the switch, with
    the reason logged. The states come from the same reply the fit of the facts already gives: no new call.
  - **A soft contrary fact never excludes.** It is listed with its sentence; a branch with one is never chosen, and a
    note whose only met branch has one is bound to every branch (also with `NOTE_AUTHORITY` off). The bound level
    hands nothing unless `NOTE_BRANCH_BOUND` is on, as on .61.
  - **The escape reads the fit only.** A verified «sì» to an article none of the note's, citing a sentence none of the
    note's facts or branch facts cites; a «sì» with no cited sentence is no escape.
  - **A recommended lead is offered only when the corpus holds it** (resolved by the norm's record); one with no record
    is logged `recommended_not_held` and not offered. The recommend and guide lines above the note's text exist only
    with `NOTE_BRANCHES` on.
  - **Outside the line step, applied notes' leads are still read as on .61** by the remedy by stage
    (`remedy_by_stage.note_leads`), the secondary set (`secondary_argued`) and the act's drafting: a recommend or
    guide note's lead can reach them. Not changed in this build (no refactoring outside the named functions).
  - **The run record lists the switches a request read, not every switch.** A switch the request never asked about is
    not in it; the process-wide list is reset at each request, so two requests served at once would mix their lists.
    `stages.json` is read back from `serve_test.log`, which `serve_test.sh` truncates at each start: a case run after
    a restart of the test copy keeps only its own lines.
  - **notes_replay.py replays only a baseline with `stages.json`.** Runs before 79.19.40.62 have none: the facts'
    replies are in the server log's `distinction_notes_facts` line, but the replay does not rebuild a case from logs
    and says so per case. The main article is «determined» when the replay hands a lead or a branch's lead (the first
    one); «same as baseline» when the baseline's line is still allowed (among the bound leads, or neither made
    subordinate nor pinned before and dropped now); else «needs the model». Not measured on a run.
- **The side reading repaired, and the notes' self-test (79.19.40.61; part A under CLIENT_POSITION_ALWAYS, off; part B a
  script).**
  - **The area is read from the frame's rito, else the intake's.** The request blueprint holds no area of its own; the
    intake's rito (what the blueprint is built with) is the fallback. «Misto» only when the two name different areas
    (criminal and not); a civil claim from an offence that the frame and the intake both read as civil is «civile», and
    «accusato» / «offeso» are then not offered.
  - **A role noun is the client only when the case uses it.** «Legale dell'appaltatore» with no one named as
    appaltatore: the client is «appaltatore» when a case sentence holds the noun (singular or plural), and every name
    check compares on it; a noun the case never uses («legale di fiducia») gives no client from the request. A client
    with a proper name is never matched by his role noun in Reading A («Sempronio, carabiniere» is not «i carabinieri»);
    Readings B and C accept the noun as naming him.
  - **A name from the blueprint, the frame or the model is kept if one content word of it (three letters or more) is
    in the case or the request.** «Mario Bianchi» stands when the case says «Bianchi»; a name sharing no word is
    discarded and logged.
  - **The order of evidence adds one case the brief does not list:** a criminal proceeding the client started (his
    complaint), with none against him and no conduct of his, reads «offeso» (rule 3).
  - **«Undetermined» still happens** when no entry of Reading A survives its checks (the cited sentence names no one
    it is about, a self-contradiction, every derived position outside the area) and Reading B is empty, unreadable,
    outside the area, «nessun_assistito», or rests on a sentence that does not name the client.
  - **A third party's side is two-way only for the line step, the act table and the plan's order.** Standing with who
    resists: «difesa»; with who acts: «attore»; an interest of his own: neutral. In a criminal case a third party with
    the accused is ordered by penalty as the accused is.
  - **The notes' self-test runs the note steps alone.** Its sentences come from the case text with the asks read by
    rule (intake.requested_blocks); the answer also adds the system's assumed sentences from the analysis, which the
    tool does not run. One note a call unless `--batch-as-production N`; the answer batches 4 notes a call
    (EACH_BATCH) in its ranking's order, so a verdict can differ with the notes beside it. `--with-meaning` ranks
    among the loaded notes of the rito read from the case text alone (no frame). `--with-retrieval` runs round 1's
    selection up to the pool (the analysis call, the selection, the method and regime candidates), not the first read's
    search, the frame's queries or any gate. NOTE_FACTS_EACH is switched on for the tool when the env has it off (said
    in the settings).
  - **No limit on a note's text length.** The loader checks fields, 1-3 facts, at most 2 contrary facts, the status,
    the leads, «yields_to», duplicate ids and (NOTE_BRANCHES) 2-4 branches of 1-2 «when»; it never measures «text».
    Only the writer's budget step shortens a note, to its first paragraph, when the material is over its target; the
    meaning profile reads the title and the facts only. No NOTE_TEXT_MAX setting was added.
- **Whole sentences, fixed judging, the side always, companions by lift, outcomes need a fact, narrow lists, the writer's
  length (79.19.40.60; seven switches, off).**
  - **SENTENCES_WHOLE splits by marks, not by grammar.** A piece ends at the last «;», «:», dash or comma before 260
    characters (a comma before a connective first), never before a quarter of the cap; a long run with none of them is
    cut at a space. Display cuts stay: the plan issues (120), the writer's issue block (160), the method's short text
    (220), the logs (200). Why the cap is 260 is written nowhere (commit 1a43cb1 added it); prompt size is a guess.
    A fact split across two pieces is found by a reader that reads the whole sentence (the grounding, the frame's
    citations, the client's position); a reader that matches a piece alone (a note's fact judged against S-ids) sees
    the piece the model cites.
  - **JUDGING_FIXED cannot make the server deterministic.** vLLM at temperature 0 decodes greedily and reads the seed
    only when it samples; batching on the server can still change a token. Left as they are: READING_STORE (a hit
    repeats the first run), the deadlines that fall back without a retry (the frame's 30 s, the first read, the line
    step's reserve, read_procedural, card checks), the transport's silent retries, the grader's batch composition.
    Thinking is observed, not forced off: `LLM_THINKING` decides it as before.
  - **CLIENT_POSITION_ALWAYS reads a name by pattern.** The request patterns take a capitalised name or a role noun; a
    role noun maps to a frame party only when the frame names one with that noun (in its name, or alone or nearest
    within 40 characters in a case sentence). A client named only in a way no pattern covers falls to the blueprint's,
    the frame's or the model's name. A position from B alone gets an entry with B's sentence; its kind is a guess
    (penal for accusato / offeso, «altro» otherwise).
  - **COMPANION_BY_LIFT's base share is the main article's area.** Areas: the penal codes, the civil codes, c.p.a.;
    any other law alone. The counts are cached for the process and change only with a restart (an ingest does not
    clear them). Offline the cost of a count could not be measured.
  - **OUTCOMES_NEED_FACT exempts the first outcome and the client's line.** A branch counts a `when` fact met when its
    record says so (`NOTE_BRANCHES`); a subordinate needs a fit judgment or verdict citing an S or R id.
  - **FOUND_LISTED_NARROW lists only the groups.** A handed article outside every outcome or main group is not listed
    at all.
  - **WRITER_LENGTH cannot make the writer write longer.** «Massimo N parole» is a ceiling; the floor
    (`WRITER_OUTCOME_MIN_WORDS`) is asked, never checked. The reasoning's tokens are estimated (tokens out less the
    reply's estimate).
  - **Repairs (no switch).** A pena or prescription figure the handed article's own text gives (by value, in days) is
    not tagged -- only with `FACTS_ESTABLISHED` on. The JSON log lines are printed whole: a very large record is one
    long line.
- **Client position, opinion for a case, established facts, groups, plan, found listed (79.19.40.59; six switches, off).**
  - **CLIENT_POSITION: plain words decide a name.** A starter is accepted when the cited sentence shares a name word
    with the starter or with a frame party sharing a name word with it: a starter named only by role («la società»)
    with no name in the sentence is dropped. Two parties with a shared surname count as the same party. The side
    comes from one entry (pending first): a client in two pending proceedings is read from the first the reply lists.
    The opponent-action rule reads the code of procedure from the lead's law (c.p.c. for civil suits and enforcement,
    c.p.a., c.p.p.); a special law's procedure is not recognised.
  - **CLIENT_POSITION without a blueprint client** uses the frame's «cliente»; with neither, every «started it» and
    «started against» answer is dropped and the position is «non accertata».
  - **CASE_GETS_OPINION needs `REQUEST_TYPES`** (it acts in `request_blueprint.applied`). An act asked with a case is
    answered with the opinion too.
  - **FACTS_ESTABLISHED compares values, not meaning.** A figure counts as known when the same number appears anywhere
    in the case, the block or a handed text: a figure of the case reused for another fact is not tagged.
  - **ARTICLES_IN_GROUPS: co-cited companions exist only for main articles with a `co_cited_lines` log** (the verified
    lines). A companion another road already hands keeps its road, status and place (not moved beside its main
    article). The steps listed as `exempted_from` are read from their traces (record `dropped`, the grade funnel, the
    fit's «no», the general-part gate's list); a step that leaves no trace is not listed.
  - **WRITER_PLAN's section check** looks for a section of the body citing each outcome's lead (`must_use.sections`):
    one section citing two leads counts for both. With a plan the claims path (`CLAIMS_FIRST`) is not checked.
  - **FOUND_LISTED prints no ruling date** while `rulings.PRINT_DATES` is off (row 141). A companion that is not a
    record gets no rulings (rulings_for_record builds on records only).
- **The secondary set argued (79.19.40.58; SECONDARY_ARGUED, off).**
  - **An act request is read three ways.** The recipe's form «atto», the intake's form «atto» (answered with the
    opinion when `ACT_DRAFTING` is off) or the blueprint's «asked» «atto»: the switch does nothing. A parere with also
    [atto] is an opinion: it runs.
  - **Content words are the fit's plain words less `claims_first.STOP_WORDS`.** That list also holds «caso»,
    «cliente», «assistito», «parte»: a run of four is counted without them. A paraphrase of the case shares no run and
    passes only with «da verificare».
  - **A paragraph is a run of lines between blank lines**, heading lines out (a bold lead's text stays in). A
    paragraph anywhere outside the main-line section counts (the remedy's, the risks', the conclusions'). The
    main-line section is `must_use.line_span`'s, cut at the first heading inside it that names a subordinate line or
    further arguments; with no main-line section, every paragraph counts.
  - **A subordinate line is required even when the corpus gave no text for it.** The addendum then has the label
    only. A note article not handed with its text is never required.
  - **The addendum's paragraphs are matched by their mark** («[[art. …]]», taken out); one with no mark goes to the
    first asked article it names. One that names none, or an article not asked, is dropped and logged with the
    article it names (empty when none). An unmarked block right after a marked one is joined to it.
  - **Where the paragraphs go.** A heading the draft already has («In via subordinata», «linea subordinata»,
    «circostanze», «argomenti ulteriori») takes them at its section's end; else a new heading in the form of the
    draft's main-line heading, without a number (the draft's numbers are not changed), after the main-line section and
    the remedy's section (`REMEDY_BY_STAGE`) and after any secondary section the draft has; with none of these, at the
    body's end. The computed block and the other side's section follow the body as before.
  - **The reply's cap is the writer's** (`WRITER_MAX_TOKENS`), as for the rewrite.
  - **Run after `WRITER_MUST_USE` / `WRITER_LINE_HOLDS` / `REMEDY_BY_STAGE`'s rewrite**, so those checks do not see
    the addendum; the claims, the claim check, the checks and `WRITER_APPROVED`'s repair do.
- **The writer's prompt fits the model (79.19.40.57, Repair 1; no switch).**
  - **Counted by estimate, not by the model's tokenizer.** No tokenizer is reachable offline (the model is served over
    HTTP; a /tokenize call per answer would be one more network call). The prompt is counted at
    `WRITER_CHARS_PER_TOKEN` (2.5) characters per token plus 8 per message: Italian legal text runs about 3, so the
    count errs high. At the defaults, with the writer's thinking on, the budget is 32,768 − 5,000 − 600 = 27,168
    tokens, about 67,900 characters: a prompt of about 68k to 85k characters that the server accepted before is now
    trimmed. Measure on the server and raise `WRITER_CHARS_PER_TOKEN` if the count proves too high.
  - **The trim's order is the brief's, then two more steps.** (a) grade-2 material beyond the lines (the material's
    «grade2», the general part's «possibili», procedural articles not graded 3), whole, longest first; (b) each
    article's rulings' passages beyond the first two; (c) the applied notes' «fetch» articles, then the lines', down
    to their pointed commi (the opening; the commi the case or the notes name, the fit's verdict names, the record's
    requisites hold; the parts sharing two word stems with the fit's passage or the line's elements), marked «[testo
    ridotto]»; (d) the notes' block down to each note's branch line and first paragraph. Not in the brief, used only
    when still over: (e) the pairs' block, then the other articles beyond the lines, the notes' «fetch» and the
    remedy, whole, longest first. Still over after all of it: the call is made as it stands.
  - **A comma is found only when the text splits.** An article whose text has no numbered commi and one sentence is
    not reduced; an article with no pointer keeps its opening only. A comma named as «primo», «secondo» … is read;
    «comma 2-bis» is read from the record's requisites and the fit, not from the case's words.
  - **One retry, from the untrimmed prompt, at three quarters of the budget.** When that cuts nothing more (the
    prompt was already under it), no second call is made: the legacy page runs and the log says so
    («nulla più da tagliare»). Another error is not retried.
  - **Not covered.** The claims-first path (`CLAIMS_FIRST`), the other side's section, the line-match rewrite
    (`WRITER_LINE_MATCH`), the repair call of `WRITER_APPROVED` and the claim check keep their own calls, unmeasured.
  - **The act's step cuts only the note.** Its brief holds no article text: over its budget the note goes down to its
    first paragraph, then out; logged `writer_context` with «step»: «act» (an act written in sections logs the
    largest call's figures, the cuts of all).
- **A lighter note lead is the accused's «linea difensiva» (79.19.40.57, Repair 2; NOTE_LEAD_AS_DEFENCE, off).**
  - **Set by code after the reply.** The model is not told; its reason for that candidate, when it gave one, is the
    line's thesis, else none. A general-part «linea difensiva» the reply named gives way (logged «displaced»).
  - **Only with a fixed charge.** A charge only supposed, a guess, a charge the fit said «no» to: as today.
- **A settling lead wins only when held (79.19.40.57, Repair 3; NOTE_BOUND_NEEDS_HELD, off).**
  - **Held is tested before the step, as `held_check` tests it after.** The line step's candidates are read with that
    lead alone as the note's lead; a lead the step then still refuses for another reason is counted as held.
- **The remedy by stage (79.19.40.56; REMEDY_BY_STAGE, off).**
  - **Only what the table holds.** 22 rows (`data/act_choice.json`, bozza): a case outside them (a tax matter, an
    appeal in a labour case, a civil defendant after judgment for the client, a stage no rule reads) gets no remedy
    and the log says why. The first matching row wins; a case at two stages at once gets the first rule's.
  - **The stage is read by words, never by the model.** The three new readings: «ottemperanza» -- a sentence naming a
    judgment («sentenza», «pronuncia», «decisione») with «passata in giudicato», «definitiva», «irrevocabile»,
    «inoppugnabile», «non impugnata», or the word «giudicato», and a sentence saying it was not complied with («non ha
    dato esecuzione», «non ha ottemperato», «inottemperanza», «rimasta inerte» …); the private party only.
    «decreto_penale» -- «decreto penale (di condanna)» in a sentence saying it was served or received («notificato»,
    «ricevuto», «consegnato»), no opposition stated, the decree not stated enforceable; the defence only.
    «titolo_esecutivo» -- an enforceable title («titolo esecutivo», «formula esecutiva», «dichiarato esecutivo»,
    «provvisoriamente esecutivo», a judgment «passata in giudicato» / «definitiva») and a sentence saying the debtor
    did not pay; the claimant only. A judgment the case states as final in other words is not read.
  - **The three stages need this switch** -- also for `ACT_CHOOSE_BY_STAGE`, so that this switch off leaves the act
    path as on .55.1.
  - **A note's lead of the same procedure code wins whatever its article.** The code cannot tell a remedy article
    from another of c.p.a., c.p.c. or c.p.p.: a note leading on any of them names the remedy first. A note lead of
    another code (c.p., c.c.) is not a remedy: the row's stands.
  - **The heading list is fixed.** «rimedio», «rimedi», «azione», «azioni esperibili», «cosa fare», «iniziative»,
    «strategia processuale», and the writer's own «iniziativa», «impugnazione», «impugnazioni», «mezzi di tutela»,
    «strumenti di tutela», «prossimi passi». A remedy argued under any other heading (the main line's included) and
    no such heading: the rewrite runs. With `WRITER_SECTIONS` on the fixed sections hold none of them: the remedy
    section comes by the rewrite.
  - **Label words only when the corpus holds no article.** The check then looks for every word of the label (four
    letters or more, a stem: its last letter off) in one such section.
  - **Not in the claims-first message.** With `CLAIMS_FIRST` on the block does not reach the claims call (as the
    other blocks); the check and the rewrite still run on its text.
  - **One rewrite at most.** A rewrite that fails any guard keeps the original for every check that shared it.
- **A note's lead the corpus holds is offered (79.19.40.55.1; under NOTE_LEAD / NOTE_BRANCHES / NOTE_BRANCH_BOUND).**
  - **The cause found.** A chosen, bound or note-level lead the decomposition read but made no record of (a civil
    article whose text gives no requisite: «undecomposed»; a penal general-part article: «gated»; removed by the
    fit's «no») was never a norm of the line step's input, so it was never offered. It is now a norm with no record
    (`no_record`, `fed_source` «nota di distinzione»), offered whatever retrieval returned and whatever the fit said.
  - **No record is built for it.** The line names it, but its elements are not read: the analysis lists none for it
    (as a fed article's, `LINE_FROM_APPROVED` off). The computed part and the decomposition's counts do not hold it.
  - **Only the role rules keep it out.** A fixed charge or act (it stays a candidate, never the line), a non-offence
    on a penal view (an accused's general part, a c.c. article beside a civil view of its own, a non-offence with
    `LINE_LIST_ORDER` on), heavier than the charge. The view rules that kept a lead out on .55 (another typed
    contract's record, a rito procedure article) no longer do. Logged in `note_branches` «held» «why_not_held».
  - **A lead the corpus does not hold** (no row read) is not offered (`LEAD_UNREAD`); nothing else changes.
  - **A lead kept out still reaches the writer** through its note's `fetch` and `WRITER_MUST_USE`'s set. A
    note-level `lead` outside the note's `groups` and `fetch` reaches `WRITER_MUST_USE` only.
  - **The rows kept are the decomposition's.** A lead's record dropped by a later step (after the decomposition) is
    offered only if the answer's own rows hold its text.
- **A branch not settled stands when the chosen lead is not offered (79.19.40.55.1; NOTE_BRANCHES).** The model's
  «linea» is then kept and logged («tenuta: ramo scelto non offerto»); on .55 it was demoted and the step failed.
- **One shared suffix list (79.19.40.55.1; ARTICLE_SUFFIXES_FULL, off).** On, every reader listed under .55's entry
  below reads bis to octiesdecies and «nonies» / «novies» (as «nonies») from `src/rag/suffixes_full.py`. The
  scripts keep their own lists (they read no `src.rag` module): `article_links._SUFFIX` and `refers_estimate` still
  stop at «decies»; `build_situation_index` reads more than the shared list.
- **Notes by meaning (79.19.40.55; NOTES_BY_MEANING, off).**
  - **Only with `NOTE_FACTS_EACH`.** Without it nothing is embedded and no note joins by meaning (logged).
  - **The profile is the title and the facts.** A note whose title and facts say little of the case's words is not
    found by meaning, whatever its text says; the branches' facts are not in the profile.
  - **The similarity is the retrieval's embedding.** The case is embedded as a query (with the retrieval's
    instruction), the profiles as documents. The floor (`NOTES_MEANING_MIN`) is 0: only a negative similarity is
    left out by default.
  - **Profiles are kept in the process only.** A restarted worker embeds them again on its first answer; nothing is
    written to `state/`.
  - **A failed or late embedding gives today's notes** for the whole answer; it is not asked again in the answer.
  - **A note found by meaning only has its articles read by the prefetch.** An article the corpus does not hold, or
    the decomposition's gate drops, is not offered; its groups' articles are judged by the fit like any other.
- **A note bounds the line when no branch is chosen (79.19.40.55; NOTE_BRANCH_BOUND, off).**
  - **Only when the facts were judged.** A note applied with `NOTE_FACTS_EACH` off (branches not judged), or one
    whose branches are malformed, does not bound.
  - **A settled lead wins.** A chosen branch or a note-level `lead` of any applied note: no note bounds, the unbound
    notes' leads are subordinate.
  - **No retry.** The model's other line is made «subordinata» and a bound lead takes its place in the same reply.
  - **Every earlier role rule wins.** A fixed charge, act or element lead; the charge forced for an accused; a penal
    view's non-offence is never taken; a bound lead heavier than the charge is never a candidate.
  - **A lead the corpus does not hold is not offered.** With none held the note does not bound (logged).
  - **The first step fills the log.** A matter's own step after it (the civil part beside a penal one) does not.
- **A failed line step takes the note's line (79.19.40.55; LINE_FALLBACK_NOTE, off).**
  - **Only a candidate.** The note's lead must be among the step's candidates; never over a fixed charge, act or
    element lead, never a penal view's non-offence, never a branch not settled.
  - **The step's stato stays the fallback's** («candidato_1»): `WRITER_LINE_HOLDS` still reads it as a failed step.
- **Every suffix in a charge's «articolo» (79.19.40.55; ARTICLE_SUFFIXES_FULL, off).**
  - **Only `case_frame.value_articles` (79.19.40.55.1: every reader below, see its entry).** The other lists were
    checked and left as they are. They stop at «decies»
    and spell «novies» (a longer suffix read as the bare number, «21-nonies» as 21 where «nonies» is missing):
    `case_frame._SUFFIXES` (`_NUMBER_RUN_RE`, `CHARGE_NUMBERS_CHECK`; `_NUMBER_IN_TEXT_RE`, `FRAME_BY_NUMBERS`) and
    `_FRASE_SUF` / `_FRASE_ART_RE`; `ccnl_path` (a contract's article labels); `interactive_flow` (a label at a
    line's end); `opinion_writer._ARTICLE_REF`; `comma_material.SUFFIXES`; `followup`; `act_drafting` (a section
    name); `stage_title.SUFFIX_ORDER`; `edge_expand` (its order and its label pattern); the scripts
    `article_links._SUFFIX`, `refers_estimate`; `unlinked_citations` and `fetch_audit` (to «decies», both
    spellings). To «terdecies»: `limiting.SUFFIXES` («novies» only), `claims_first._LATIN`. To «septiesdecies»:
    `scripts/decompose_report`. No «nonies»: `scripts/build_situation_index` (to «vicies»). Complete:
    `article_suffix` (the table), `doc_lookup` (through it), `cp_offences`, `rulings`, `distinction_notes`,
    `scripts/link_reach`, `scripts/article_links.SUFFIXES`, `scripts/exp_relations`. `procedural_facts`' 452 list
    is the code's own range (to «terdecies»), not a reader.
- **The main-line section argues the client's line (79.19.40.54; WRITER_LINE_HOLDS, off).**
  - **An accused without a «linea difensiva» is not checked.** The step's lead is then the accusation's thesis or the
    charge to contest; nothing in the view names the client's own line, so the check does not run (logged).
  - **A civil defendant's line is the step's lead.** The code has no «linea della difesa» for a civil defendant: the
    step chooses the lead for the client's side, so the lead is read as the client's line.
  - **Only the step's own lead.** A matter part's line (the civil part beside a penal one) is never checked.
  - **The section is found by its words.** A draft with no heading or sentence naming the «linea principale» (or
    «in via principale», «tesi principale», «difesa principale») fails and the whole body is rewritten.
  - **The heading's first article decides.** A heading naming the client's line after another article fails; one
    naming it first and others after holds. The opening is read by position for a code's article; a special law's
    article by its citation within the window and the rest of that line.
  - **One rewrite, then the original.** A rewrite that still does not hold is thrown away whole, with whatever
    `WRITER_MUST_USE` added in the same call; never a second call.
  - **The writer's text for the line is the material's,** cut at 1,500 characters as `WRITER_MUST_USE`'s; a line
    the writer was not handed goes with its label only.
- **A note's branch picked from facts (79.19.40.53; NOTE_BRANCHES, off).**
  - **Branches are judged only in `NOTE_FACTS_EACH`'s call.** With it off no branch fact is asked and none is chosen
    (logged «fatti dei rami non giudicati»); `NOTE_FACTS_CHECK`'s batched call does not show them.
  - **Exactly one branch, every fact.** Two branches met is no choice, as none met; a branch with one fact found and
    one not is not met. A sentence id the call did not show is «no».
  - **The branches are read only for a note that applies.** A note refused by its own facts or not-facts has no
    chosen branch, whatever its branch facts got (logged «nota non applicata»).
  - **A lead the corpus does not hold is not offered**, chosen or subordinate (logged `lead_not_held`, as a note
    `lead` today); the line step then has no lead from that note.
  - **«Not the line» is enforced by code** when a subordinate branch is named «linea»: read as «subordinata», the
    chosen branch's lead set as the line if no other line remains. A fixed charge still leads when it is one of them.
  - **Two notes with chosen branches.** The first in the notes' order (match's: more groups, then the note naming the
    best-graded candidate, then the file; with `NOTE_FACTS_EACH` more facts first, then the judging order) gives the
    line. A note-level `lead` of another applied note stays a lead as today, so with `NOTE_LEAD_ONLY` the line may
    be that note's lead.
  - **`WRITER_MUST_USE` requires each chosen branch's lead**, the second note's (subordinate) one too; the other
    branches' leads are not required.
  - **Data-file notes are not checked by the loader.** A data note with bad branches loads; its branches are ignored
    and the reason logged.
  - **The line quotes the case's sentences as the call saw them** (the request's pieces left out), each once, in the
    case's order, without the closing full stop.
- **Acts in one go, every part of a request (79.19.40.52; ACT_PICK_TEMPLATE, ACT_CHOOSE_BY_STAGE, REQUEST_ALL_PARTS,
  off).**
  - **The stages are read by words, in Italian.** Each table stage is established by code: the blueprint's stage box
    where it is enough (`causa_pendente` = primo_grado; `nessuna_causa`, `lavoro_nessuna_causa` and
    `nessun_procedimento` = pre_filing), and only when the box is established (an act's title, or the intake's stage
    read by a rule, the model or the frame: its default `pre_filing` is no stage); every other stage by its words in a
    sentence the case states as a fact (no conditional, future or general sentence: `stage_title.stated` and
    `intake.hypothetical`; the request's own pieces left out): a conviction given (intake's judgment rule) for
    `condanna_primo_grado`; an appeal court with a decision for `sentenza_appello`; a personal measure
    (custodia cautelare, arresti domiciliari, obbligo/divieto di dimora …) for `misura_cautelare_personale`; «415-bis» /
    «avviso di conclusione delle indagini» for `avviso_415bis`; «richiesta di archiviazione» / «ha chiesto
    l'archiviazione» for `richiesta_archiviazione`; «irrevocabile» / «passata in giudicato» with a word of enforcement or
    confiscation anywhere in the text for `irrevocabile_esecuzione`; pignoramento / precetto / esecuzione forzata for
    `esecuzione_iniziata`; a decreto ingiuntivo (not yet opposed) for `decreto_ingiuntivo`; a ricorso ex art. 700 / a
    procedimento cautelare / a sequestro conservativo for `cautelare_pendente`; a judgment given for
    `sentenza_primo_grado` and a TAR judgment for `sentenza_tar` (each with whether it went against the client:
    a conviction, an upheld claim or an annulment against the defending side; a dismissal, inadmissibility or acquittal
    against the claiming side); a ricorso al TAR for `ricorso_tar_pendente`; an act, a refusal, an award (not negated)
    for `atto_lesivo`; «silenzio», «non ha risposto» for `silenzio`. A case that says the same in other words is not
    read: today's choice follows.
  - **One stage per case.** The readings run most specific first (penale: irrevocable, appeal judgment, conviction,
    measure, archiviazione, 415-bis, no proceeding; civile: enforcement, judgment, decreto ingiuntivo, interim,
    pending suit, no suit; amministrativo: TAR judgment, TAR pending, act, silence); the first stage read decides,
    then the table's first row on area, client and stage. A case with two stages (a measure and a 415-bis notice) is
    read by the first.
  - **The client's words are the roles'.** The table's clients map onto the posture's roles: imputato and indagato the
    accused (the stage tells them apart), debitore and convenuto the defending side, privato and attore the claiming
    side, amministrazione o controinteressato the defending side in an administrative case; «parte soccombente» needs
    the judgment against the client; «lavoratore o datore» any side in a labour case. A debtor who already opposed the
    decreto ingiuntivo is in no row (`opposizione_pendente`): today's choice.
  - **Before today's table.** With the switch on the new table is read first; when it gives no act, today's
    `data/act_by_stage.json` decides as before (one act: drafted; none or several: the question). The new rows carry
    no governing article: the brief's `atto_articolo` is empty for an act they choose.
  - **The template picked is the catalogue search's best.** Its score is the similarity of the act's name to the
    template (the keyword fallback's 1.0, 0.9 … included); the line names the others; nothing checks that the best
    template is the right variant for the stage.
  - **.49's confirmation question is not changed.** With `REQUEST_CONFIRM` on, an act not named whose stage the
    intake did not read (U3: its default `pre_filing`) is still asked «parere o atto?» before the act path runs, even
    when the case's words would establish a table stage; the stage words are read on the act path, after that question.
  - **The parts are read by forms.** «azioni esperibili», «rimedi», «tutela» and «individui le fattispecie» are added
    only beside a kind the rules already read; a request the model reads keeps the model's parts, in precedence order.
    An act with an opinion part writes the act only (the act's path writes no opinion today), logged
    `request_parts` «in_answer».
- **Notes from a folder, one fact at a time, the notes in the act (79.19.40.51; NOTES_DIR_LOAD, NOTE_FACTS_EACH,
  NOTES_TO_ACT, off).**
  - **NOTE_FACTS_EACH stands alone and replaces the facts call.** The brief puts the sentence-id check «with
    NOTE_FACTS_CHECK on, as today». That check is facts_check's own: an S-id counts only when it is one of the case's
    sentences the call showed (never a «sistema» one). With NOTE_FACTS_EACH the same rule holds whatever
    NOTE_FACTS_CHECK says (an id the call did not show is «no»), so NOTE_FACTS_CHECK adds nothing more; with both on
    there is one call, the per-fact one (NOTE_FACTS_CHECK's whole-note call, NOTE_REQUIRED_FACTS and NOTES_FACTS_FIRST
    do not run). The notes judged are the ones that pass rito and groups: NOTES_FACTS_FIRST's notes without groups are
    not judged with NOTE_FACTS_EACH on.
  - **The call sees the facts, not the note.** Each note is shown by its facts and not-facts only (no title, no text),
    so the model judges the facts as written. A fact the note's author wrote loosely is judged as written.
  - **The cap and the timeout are an answer's.** The prefetch (before the fit) judges first, with the records and the
    decomposition's articles; the choice before the line step reuses those answers and judges only a note it newly
    matches, within what is left of NOTES_JUDGE_MAX and of NOTE_FACTS_TIMEOUT_S. A note past the cap at the prefetch
    stays past it.
  - **A failure ends the notes for the answer.** One failed or late call and no note applies for that answer, the
    notes answered by an earlier call of the same answer included (as the brief asks). The answers of a successful call
    are kept per case and per note's facts and are not asked again on the next answer of the same case.
  - **NOTES_MAX is read with NOTE_FACTS_EACH on only.** With it off the limit is 79.19.40.23's two (MAX_APPLIED),
    ordered as before, so the off path is byte for byte 79.19.40.50's.
  - **The main line in a note's text is read by words.** «linea principale», «in via principale», «tesi principale»
    (MAIN_LINE_RE, «bozza») to the end of that line or the next subordinate-line marker; the articles named there that
    are the note's own (groups, fetch, lead) by number. A text that states its main line in other words gives only the
    note's «lead» to the writer check.
  - **WRITER_MUST_USE's set grows when a note applies.** The brief asks for it with WRITER_MUST_USE on and no switch of
    its own, so with the notes on and a note applied, .50's writer check requires more articles than in 79.19.40.50.
    With no note applied (or the notes off) the set is .50's.
  - **The act gets names, not texts.** The act's writer never received an article's text (the brief names its norms),
    so NOTES_TO_ACT gives the fetch articles the same way: named in the brief and allowed to be cited. Their texts are
    not handed to the act as they are to the opinion's writer.
  - **NOTES_DIR's default is the state folder's «note».** The brief names `state/note`: it is resolved as the other
    state paths are (STATE_DIR, the server's `/opt/chatbot/state` on the copies). No file is added to `state/`.
  - **A folder note is checked for its shape too.** Besides the brief's reasons, a note whose `rito` is not a list of
    strings, whose `groups` are not lists of strings, or whose `id`/`text` is not text is skipped (««…» non ha la forma
    attesa»): the matcher would read such a note wrongly rather than fail.
- **The cards' lines and the required articles (79.19.40.50; CARD_RESCUE, CARD_AT_FIT, WRITER_MUST_USE, off).**
  - **«grade2_withheld» is the writer's, after the line.** `opinion_writer.material` decides which grade-2 records it
    withholds only at the writer (no road, past `NO_ROAD_TOP_N`), after the fit and the line step. Before the fit it
    cannot be known: every live grade-2 record with a card counts as left out («grado 2: può essere trattenuto») and is
    checked -- a verified one becomes grade 3 and a C candidate, more than a record the writer would have kept.
  - **The quote check is the fit's, not NOTE_FACTS_CHECK's.** NOTE_FACTS_CHECK checks the S-id a reply names, not a
    copied sentence, so it has no quote matching to reuse. The check uses the fit's plain words
    (`applicability._plain_words`: accents folded, punctuation out, lowercased): every word of the quote, in order and
    contiguous, in one sentence of the case (the system's assumed sentences left out), at least 6 words
    (`QUOTE_MIN_WORDS`) or the whole sentence. A quote spanning two sentences, or joining parts of one, is «nessuno».
  - **«Left out» before the fit, from what the steps left.** Graded 0-1 (the record's grade, else round 1's), past
    the grade cap (`grade_funnel` «capped»), cut by a gate (`gate_of`, `gate_demoted_by`), a c.p. Libro I article the
    user does not name, a live grade-2 record, a dropped record. An article no step recorded is not checked. The fit's
    own bound (`FIT_MAX_VERDICTS`) and the line step's six slots come later and are not «left out» here.
  - **A rescued article is a C candidate whatever the candidate filters.** The penal view's offence-only rule, the
    remedy / general-part set, another contract type, a c.c. article beside a civil step keep other records out of C;
    a rescued one is placed as a C candidate all the same (only the fit's verified «no» makes it R). Every rule of the
    roles still runs on it: a stated charge leads, a non-offence cannot be the penal «linea», `heavier_than_charge`
    runs on the exposure. A full cap moves out the last candidate no rule pins; with all pinned the rescued is added
    past the cap.
  - **«Inside FIT_MAX_VERDICTS».** A rescued article right after the last record graded 3 could fall past the bound;
    it moves up ahead of records not graded 3 (they follow it), never ahead of a record graded 3: with the bound full
    of grade-3 records it is still left out by the bound.
  - **The page path's «perché».** With `CARD_AT_FIT` on and `OPINION_WRITER` off, the fit's verify grounds the
    «perché»'s words in the article's and the case's text: a «perché» quoting a card's line may count as added content.
    The writer's path reads verdicts by id and is not affected.
  - **The required lines include the «linea difensiva».** `line_labels` (lead, subordinates, each matter part's,
    the defence line); for an accused the defence line is required with the charge's.
  - **The section that argues the line.** The main-line heading (or the sentence announcing it) to the next heading,
    as `WRITER_LINE_MATCH` reads it; a draft with neither has the whole body rewritten. A required pair counts as
    present only with both articles in one of the body's top sections. The rewrite is given the case's text for «the
    fact it rests on», and each missing article's text as the writer had it, cut at 1500 characters.
  - **Not with the institutes form** (`REQUEST_TYPES` «istituti»): it has no line section; the check does not run.
  - **Seconds per call not measured.** The card check and the rewrite were not timed on the test copy's model (no
    server run in this build).
- **The article pairs at three points (79.19.40.48; ARTICLE_PAIRS, off).**
  - **The hypothesis before the fit is the read's.** The charge is chosen after the fit (`posture.mark_sides`), so
    part 1 takes the first reading's hypothesis from the read itself: the articles each hypothesis names
    (`posture.named_articles`), and the charge only when an earlier answer chose it. A charge named only by its rubrica
    counts as stated only once `mark_sides` marked it, i.e. not in a first answer: until then it calls its pairs as a
    hypothesis or a record graded 3.
  - **A pair's record is graded 2.** It is never graded: it is a listed record (R) unless the fit approves it or the
    pair promotes it next to a candidate: no road makes a record graded 2 a candidate by its grade.
  - **The cap is kept by moving a candidate out.** A promotion into a full cap moves the last candidate no rule pins to
    the R list; with every candidate pinned the partner stays an R record (logged `not_promoted` «limite dei candidati»).
  - **Only the main view.** The block and the promotion run in each call of the line step, the civil view's too; the
    log's `promoted` and `shown_line` read the main view's trace only.
  - **A ruling source's forms.** `parse_ruling` reads «Cass. pen.|civ., Sez. <Roman or number>[-<n>] | Sez. Un.,
    sent.|ord. n. N/YYYY»; a «Sez. lav.», «Sez. trib.» or another court is not read and goes to the writer without
    estremi (`source_not_found` «estremi non letti»). The lookup matches the Italgiure file name by regex over the
    rulings' documents: one scan per answer that shows a ruling source to the writer.
  - **§5 prints the criterion.** A pair's ruling the corpus holds is printed in §5 under its article with the card's
    deciding_fact as «criterio sul punto», not as a quoted passage of the ruling: the card's words, not the ruling's.
  - **The writer's material is the articles handed with their text**: the lines, the approved articles and the rest
    of `material()` (grade 3, the contract type, the general part …), not the lines and the approved only.
  - **`--compare` approximates «every switch off».** The records part 1 added are taken out of the copy; the fit's
    verdicts on the other records stay as they were judged beside them.
- **The heavier-offence rule only against a stated charge (79.19.40.47; HEAVIER_ONLY_STATED, off).**
  - **The frame's charge counts only when verified.** «Stated» is `exposure_stated`: the frame's charge enters it only
    through `frame_charged` (CASE_FRAME and FRAME_BY_NUMBERS on, `charge_fetch` run). With FRAME_BY_NUMBERS off, a
    charge only the frame reads -- not in the intake's contestazione, not in a charge sentence, not named by its
    rubrica -- is treated as a guess and removes nothing.
  - **A charge named in words counts only through its record.** A charge the case names with no number is stated when
    the posture charged a record as named (`posture.NAMED_WHY`, by its rubrica); a name the rubrica match misses is
    not a stated charge.
  - **The charge, not any stated one.** The rule skips when the charge it compares against is not stated, even when the
    case states another charge: it never switches to the stated one.
  - **A guess's heavier offence may lead.** With the rule skipped, a heavier offence is a candidate like any other; the
    line step decides.
- **Three items on 79.19.40.46.1 (79.19.40.46.2; no new switch).**
  - **The passage reused only within one answer.** The key is the ruling's article, its section(s) and the case's
    sentences and questions: a build with another article set, or after a follow-up that changed a sentence, asks
    again. On the opinion path the check after the step builds only the articles the check before it did not see, so
    the reuse there comes from builds that overlap (the method's record and the writer's, or a build repeated).
  - **A guess under STATED_ONLY.** «Stated» in the computed part is exposure_sources' list (the frame's charge, a
    charge named in the case, the intake's contestazione, the case's charge sentences) -- wider than the line step's
    (the frame's verified charge only, with FRAME_BY_NUMBERS on).
  - **A special-law offence lead** keeps the block it had: worked out on the lead, with the riti whose status needs no
    pena even when the store has none for that law.
  - **The guess can still enter `procedure_offences`'s list** with LINE_LIST_ORDER off only until block_offences runs,
    which now removes it under STATED_ONLY.
- **Three repairs to 79.19.40.46 and the passage by number (79.19.40.46.1; PASSAGE_BY_NUMBERS, off).**
  - **One call more for the ambito** (REMEDY_BY_FUNCTION, FIT_BY_NUMBERS on): the approved procedure articles whose
    judgment has no ambito, together. Its reply is not checked against the article's text: an ambito in the fit's set
    is taken as given.
  - **Accertato is rarer.** It needs the fit's «sì» as well: an article the fit did not judge (no verdict) or judged
    «dipende» is «da provare» however proven its requisites; a weak «no» does not exclude it.
  - **The step's reserve is given back.** The line step no longer pays for the conduct call, the remedies' judging and
    the element links: the answer takes that much longer (the passes' seconds, logged `line_step_reserve_restored`).
  - **A fixed lead the fit said «no» to** (not verified, or on .46's element test) still fails the step on its first
    attempt (`check_roles` refuses a «linea» over any «no»): with part 2 an element-fixed lead always has a «sì».
  - **The passage by number.**
    - Every ruling's numbered sentences reach the model, so a call is far larger than the linking call's five sentences
      per ruling: up to `PASSAGE_SENTENCES_MAX` sentences of up to 500 characters each.
    - The size is estimated at 3 characters a token, not counted. A single ruling larger than the budget still goes
      alone.
    - (79.19.40.46.2) «pertinenza» and «verso» are asked and used as the linking call's.
    - The window centres on the first sentence naming the article. A principle stated far from that citation, in a
      long section, is not shown.
    - A party's argument and a ground of appeal are numbered and shown: only the instruction keeps them out.
    - `off_institution` and `penal_on_civil` still run after the call and may drop a passage chosen by number.
- **One rule for every kind of case (79.19.40.46; STATED_ONLY, REMEDY_BY_FUNCTION, LINE_BY_ELEMENTS, all off).**
  - **Stated needs the frame's verification.** `frame_charged` is empty unless CASE_FRAME and FRAME_BY_NUMBERS are on:
    with STATED_ONLY on and FRAME_BY_NUMBERS off, every charge is a guess -- nothing is removed as heavier, nothing is
    fixed, nothing is called «addebito definito».
  - **Not every place that reads a guess is gated.** The posture's sides and exposure, the procedure's offences, the
    fit's protected and charged sets, the charge's rites, the follow-up anchors and the method still read the guess:
    gating them changes the procedural section, the frame family or the method path, which the build does not describe.
  - **Two «remedies».** `data/remedy_articles.json`'s remedies are never a line; a procedure article classed by its
    function (`by_function` «rimedio») may be. An article in both, judged «rimedio» or «fattispecie» by the fit, loses
    the never-a-line mark (`_put_norm` drops «remedy»): the function decides, as part 2 asks.
  - **The judging pass is its own.** The notes' articles are known only after the fit feed, so the procedure articles
    are judged in one more pass after the distinction notes, inside what FIT_MAX_VERDICTS leaves: with the budget
    spent, none is judged and all stay «procedura».
  - **One call more on an administrative frame** (the conduct). A reply whose ids are not the case's sentences gives
    no conduct.
  - **The element test spends the line step's reserve.** Up to ELEMENTS_TEST_MAX link calls (one per candidate not
    already linked, in parallel) run before the step; what they take, the step does not have. The records of the
    chosen topics and the decomposed extras (charge, alternatives, named articles) are linked before and cost nothing;
    the notes' articles, the remedies built by part 2, grade-2 and fit-approved candidates usually need a link.
  - **Accertato is the records' verdict.** «applicabile» needs every requisite proven by a sentence of the case: a
    requisite the facts state in other words than the record's is «da provare» and the candidate cannot be fixed.
  - **A claim leads by road order.** Only a fixed charge or act «leads as on 79.19.40.44»; a stated claim leads among
    the accertato candidates by the road order (claim first), not regardless of its class.
  - **Unknown maxima.** The penal lead goes by statutory maximum only when every accertato candidate's is known; else
    by the candidates' order.
  - **No sentence ids in the qualification line.** The computed part prints no sentence ids elsewhere, so the line
    leaves them out.
- **Three repairs to 79.19.40.45 (79.19.40.45.1; no new switch).**
  - **One call more when a reply leaves a candidate without a role** (LINE_FROM_APPROVED). The re-ask is one more
    line-step call inside the same reserve; when the reserve is spent the first reply stands (`roles_missing` why
    «nessun tempo residuo»). The re-ask's messages are the first's with one line: the model does not see its own reply,
    only the «linea» it gave and the ids it left out, so its second reply may change the roles it had given.
  - **A graded-3 offence that is not charged stays a candidate** with a stated charge, as on 79.19.40.44 (its
    grade-3 road): part 1 closes only the road of the fit's approval. The step still cannot name it the «linea» (the
    charge is fixed).
  - **An empty pool calls nothing** (any of the three .45 switches on): a run whose every candidate is refused as the
    «linea» has no line -- «da determinare» or the method steps aside -- where 79.19.40.45 called the step twice and
    led with a candidate it refused.
  - **The alternatives' anchor with no guess** is the first offence graded 3 in the records' order, whatever the fit
    said of it: a «no» anchor still opens its unit; the anchor itself never leads unless approved.
  - **Repeated, not changed (question):** `analysis_step.ruling_elements` runs once per norm of each input built
    (`inputs` evaluates it inside the norms' loop), and each run redacts every kept passage again -- a
    «redaction» line and a `redactions.jsonl` line per passage with a party's name, and an
    `analysis_step_ruling_elements` line when a passage does not name its article. No model call, no graph read;
    about 6 ms per run on thirteen synthetic passages (some 0.2 s for 30 runs).
- **The line from what the fit approved, a guessed charge, the fallback (79.19.40.45; LINE_FROM_APPROVED,
  CHARGE_GUESS_OPEN, LINE_FALLBACK_APPROVED, all off).**
  - **More calls before the line step.** With LINE_FROM_APPROVED the fit calls on grade 3, grade 2, the name step and
    the general part run before the line step instead of after it: the line step starts later by that time. Nothing
    ran beside the line step before, so nothing that ran side by side now runs in sequence; the seconds move, the
    bound (FIT_MAX_VERDICTS) is the same.
  - **A record built late.** A lead or subordinate with no record gets one after the line step's reply: one link call
    (issue_records.link), inside what is left of the step's reserve. When the reserve is spent, or the text splits
    into no element, the line keeps its role and the writer reads «elementi non letti»: no element of it is argued
    from the facts.
  - **The same unit after the line.** The same unit's articles are judged after the line step, as before: they are
    never candidates for the line.
  - **«Sì» means the fit's verified or weak-verified «sì».** A «sì» the verification did not confirm counts as not
    judged; a «no» never enters the pool.
  - **The guess.** A guess is any charge the frame did not verify, including one the user wrote and the frame did
    not confirm. It is never fixed. When the line step itself produces no analysis (every candidate a verified «no»),
    the old fallback (analysis_step.settled_line) can still lead with it.
  - **The alternatives.** They come from the guess's smallest unit (Sezione, else Capo) only. A guess in a text with
    no unit gets none; an offence in another Capo is never proposed.
  - **The fallback.** A fixed charge or act still leads after two invalid replies (fallback_by «addebito_fissato»).
  - **Diagnostics.** The uncut lines (line_pool, line_candidates, line_candidate_order, the line step's roles,
    writer_coverage, the fit feed's verdicts, rulings_filters) make the log longer on cases with many articles.
  - **smoke_corpus.py line.** It runs the pipeline up to the line step: the model and the graph are called as in an
    answer (intake, frame, first reading, retrieval, grading, the fit, the line step), so it takes most of an
    answer's time. The reading store is read and not written.
- **Charge fetch, number check, role and smoke check (79.19.40.44).**
  - **The charge's law.** It is resolved only through data/special_laws.json and data/corpus_expected.json (their archive
    names), else through a document's name. A special law neither table names, and whose citation no document's name
    carries, is still fetched as written, and its article is read as not read (never «not in the corpus», since the
    documents are known). With the documents not read, no article is said to be outside the corpus.
  - **The line on an unread article.** A charge whose articles were none of them read leads by its label: no element,
    no rubrica, the tesi on «art. N». The block computes nothing on it.
  - **The reading of parts.** A part after a plural marker («commi 1 e 2, 3») is read as a part only while it is smaller
    than the article before it. An ordinal written out («primo comma») is left to the code reader as before.
  - **The role's rules.** They follow the frame's rito, else the posture's. A rito neither gives (unknown) reads as
    civil, with a charge giving the accused. A claim against the client in an administrative case, and a charge or a
    decision in a civil case, give no role (the intake's stays). The re-ask is one call more on every empty reply with a
    named client.
  - **The self-talk patterns.** They are word patterns: a sentence about the instructions in other words stays, and a
    sentence about the case that opens with «La data di riferimento» goes.
  - **«Nel caso:».** It is compared with the frame's quesiti only (their own words, or 70% of the quote's words). With
    no frame, nothing is filtered.
  - **The smoke script's name step.** It searches the rito's codes only (the pipeline adds the laws the first read
    orders), and the meaning query is the name, plus the claim when given.
  - **Not measured on a run.**
- **Frame call on long documents (79.19.40.43, FRAME_BY_NUMBERS, off).** The growth (10 tokens a sentence past 80, at
  50 tokens a second) is an estimate from one logged run (a 1500-token reply in about 20 s), not a measurement; past
  320 sentences the allowance stops at 4000 tokens and a reply that needs more is cut -- its complete fields kept, the
  rest asked once. The re-ask carries the whole numbered text again. «Plainly held» is read by word patterns: a text
  that shows the client or the charge in other words gets no re-ask for an empty field, and one that uses the words
  for another purpose gets one extra call. At most three ids a field (six a charge or a question): a charge spread over
  more sentences is verified on the six cited. The «charge not read» line needs the act's title among the listed
  c.p.p. articles or a stage where a charge stands; a notice whose title is not read (STAGE_FROM_TITLE's reader) at an
  early stage gets the hypothesis line as before. The client-side header line needs the posture's role; with no role
  settled the header says nothing, as before. Not measured on a run.
- **Verified charge (79.19.40.42, FRAME_BY_NUMBERS, off).** A verified article can still miss the pool when: the switch
  or `CASE_FRAME` is off; the charge is not held or not penal (`case_frame.is_penal`; the posture's settling drops a
  non-penal article); the graph read fails or the corpus lacks the article (logged missing, named in the block); its
  row is repealed; a later step removes it (`fit_removed`, `analysis_step.inputs`' heavier-than-charge filter); the line
  step's `usable` filters (never a line, another contract, a civil article beside a penal view, a procedural article)
  exclude it; the guarded call (`_isolated`) swallows an exception. With the client not on the defence side, only the
  settled charge's road as before (no all-charged fix). The step's reply that cannot be parsed is still «malformed»,
  but no longer drives the block. Part 2: the first result is delivered whatever its grade -- a wrong first result of
  the search reaches the writer. 3b: «a querela» is read in the article's own text only; a complaint provided by
  another article is not seen. 3c: a «…:» line of more than 12 words, or a list item, is never taken as a heading.
  Not measured on a run.
- **Charge numbers (79.19.40.35, CHARGE_NUMBERS_CHECK, off).** Only numbers after an «art.» mark are read; a charge
  the document gives as «il reato previsto dal codice penale al numero …» is not found. The law must be in the same
  passage. The wording stays unverified (`wording_unverified`). Not measured on a run.
- **Stage from the title (79.19.40.35, STAGE_FROM_TITLE, off).** Only c.p.p. and c.p.c. units are listed; an act
  governed by another procedural law (c.p.a., a special law) gives no title stage. A title in lower case not opening
  with a listed act name is not read as a title. The general-sentence patterns are a closed list (`general_passage`).
- **Rulings on a replaced article (79.19.40.35, RULINGS_SUCCESSION, off).** The table ships with no rows: nothing
  changes until rows are supplied and approved. The old article's rulings count against `RULINGS_LINE_MAX` after the
  line's own.
- **Fit asked again for its form (79.19.40.35, FIT_FORM_REASK, off).** One more call a batch with a form refusal. In
  the synthetic suite 78 of 80 refusals (97.5%) were for form; that share is of test material, not of runs.
- **Grade words (79.19.40.35, no switch).** The writer's message has no «grado N»; after the draft only a bracket
  opening on «grado N» and «grado N» right after an article reference are removed. A grade written otherwise
  («di terzo grado», «grado elevato») stays.
- **A removal that damages a sentence (79.19.40.35, no switch).** The boundary test is on citations only: a run of
  words removed with a word on both sides and no punctuation at its edges drops the whole sentence, and a word joined
  from two drops it too. A date or a figure removed inside a sentence is not tested this way.
- **Half citations (79.19.40.35, no switch).** Only brackets with items separated by «;» are repaired; a bare number
  alone in a bracket is never touched (it may be a law's).
- **The assisted party (79.19.40.35, no switch).** The roles that take no lawyer are a closed list of words
  (`data/assisted_party_roles.json`, «bozza»); a party whose role is written otherwise stays an option.
- **Tenuità and a death (79.19.40.35, no switch).** The exclusion is by article: an offence whose death or very
  serious injuries are in a comma or an aggravating circumstance (572 co. 3, 583 co. 2, 588 co. 2, 590, 590-bis,
  593 co. 3) is not excluded; the row is a draft for the lawyer.
- **Unsourced case law (79.19.40.33, UNSOURCED_CASELAW, off).** The markers are a closed list (`data/caselaw_markers.json`):
  a report of case law worded otherwise stays, and a sentence that uses a marker for something else («secondo la
  sentenza di primo grado», a court of the case named with «ha affermato») goes unless it names a given ruling. The
  removal is of the whole sentence, so a sentence that also states the rule loses it.
- **Fixed sections (79.19.40.31, WRITER_SECTIONS, off).** The sections are asked, not enforced. No check
  verifies the titles, their order, or that each «Linee» and «Confermati» article got its paragraph:
  `writer_coverage` counts citations only. `SYSTEM_ROW_112` still says «Massimo 1.200 parole» (79.19.40.32: the number
  is `WRITER_MAX_WORDS`); a paragraph per article pushes against it (the .30 runs already ran 800 to 1,800 words). The procedural section the code appends is
  numbered after «Punti da chiarire». A heading a check empties goes as before.
- **Figures from the block (79.19.40.31, BODY_FIGURES_FROM_BLOCK, off).**
  - The check reads words. A figure counts as such only in a sentence that names a penalty, reduction, time limit or
    limitation period (`_FIG_CONTEXT_RE`); a figure written another way («un biennio», «trimestre», a percentage) is
    not read. Values are compared in days by thirty-day months, so «un anno» and «12 mesi» are the same figure.
  - A figure of the case text stays (it is a fact), even in a sentence that uses it as a legal figure.
  - A figure the article texts give but the block does not compute is removed: the writer is told so.
  - With no block rendered nothing is given or checked (`terms_removed` covers that case).
  - Whether what is left of a sentence reads well is judged by rules (four words, a dangling end, a predicate left
    bare, a term's start left alone), not by reading it.
- **Claim check (79.19.40.31, CLAIM_CHECK, off).**
  - The judge reads at most 4,000 characters of each text, so a long article's later paragraphs are not seen.
  - A sentence citing no article is judged only when it holds a legal word (`claims_first._LEGAL_RE`) and six words
    or more. «Nessuna regola» is the model's call, and a factual sentence it judges «no» is removed.
  - No verdict keeps the sentence, so a failed call removes nothing.
  - The sentences are judged on the writer's reply, before the other checks: a sentence another check removes was
    judged anyway.
  - Calls and seconds are counted per answer; offline they are stand-ins, so the seconds are not measured.
- **Rulings must be cited (79.19.40.31, RULINGS_MUST_CITE, off).** The rule asks; the grounding check still removes a
  citation whose sentence does not share the passage. «Cited» in `rulings_use` means grounded and kept.
- **Grade cap (79.19.40.31, GRADE_CAP).** A higher cap grades more articles: more batches of `GRADED_BATCH` and more
  seconds. Round 1's prefilter follows the cap (`round1_prefilter_n`).
- **Repairs (79.19.40.31, part 6, no switch).**
  - A special law's article counts as cited when «art.» and its id stand within 80 characters before a reference to
    its law, and that reference starts within 120 characters. A citation by the law's name works only for names the
    corpus entry lists.
  - A colon lead-in («Giurisprudenza:») whose every point was removed now goes even when prose follows; a heading line
    still stays when prose follows.
  - A lettered point («A)» to «H)») whose heading was removed takes the paragraphs after it up to the next heading or
    lettered point.
- **No valid lead (79.19.40.28, NO_LEAD_NO_EXPOSURE).** No pena, riti or tenuità is printed even when the case states
  a charge: the brief's rule is absolute. The procedibilità lines of the charged or confirmed offences still print.
  The writer's rito check (`rito_removed`) then has no table, so it removes no sentence proposing a rito. The method
  path's §8 (opinion off) is not checked against the rule. A step that raised leaves no status and keeps 79.19.40.27's
  behaviour (its lead is «da determinare»). Only a penal matter is affected, and the line prints only before the
  appeal.
- **The article chosen by the conversation's matter (79.19.40.26, BARE_ARTICLE_CONTEXT_LAW).** The matter is the
  open case's rito only: a request after the case is closed, or in a session with no case, is asked as before. The
  laws of each rito are a draft list (`data/bare_article_laws.json`); `tributario` and `fallimentare` list none (their
  laws are not in the corpus table), so a bare request there is always asked. A follow-up the session answers on the
  case's own articles (FOLLOWUP_NARROW) never reaches this road. Several documents of one law (two editions) count as
  several: asked.
- **Terms that can prejudice the client (79.19.40.26, PREJUDICE_TERMS).** The rule is an instruction to the writer:
  a term the procedural block and the given articles do not hold is not stated (the checks remove an unsupported
  date or term as before), and nothing checks that every applicable term was stated. Not measured on a run.
- **Which law applies in tax matters (79.19.40.26).** The rules of `data/tax_time_rules.json` (the lawyer's section
  4) are matched on the law's archive name exactly and, for the testo unico on sanctions, on the rito the case text
  reads (`rito_procedure.rito_of`): a tax crime described without penal words reads as `tributario` and gets the
  administrative sanctions' line. A law by the procedural act's date or by art. 2 c.p. is never set aside for the
  facts' date; art. 2 c.p.'s comparison of the two laws is left to the writer. The sanctions' open question is printed
  as the lawyer wrote it, once per block.

- **A penal rito's lead is an offence (79.19.40.24, LINE_LIST_ORDER).** «Offence» is cp_offences' list for the c.p.
  (an article with a penalty of its own, Libro II onwards: a circumstance with its own penalty, 625 c.p. for one,
  counts) and the penal-provision table for other laws; a penal law the table does not hold is no offence. With no
  offence among the candidates the step has no C candidate and leads with nothing («da determinare»): a non-offence is
  never promoted. The Titolo test reads the c.p.'s and the c.c.'s structure table (topic_groups.CODE_UNITS); a
  special law counts as one unit, so a map's article of the same law always stays; with no graded offence the map's
  candidates are not tested. The block's list drops an offence neither led nor confirmed, but the block's exposure
  (pena, riti) is still computed as before on the charge it reads: when no charge is stated and the step's lead is no
  offence, it may rest on an offence the list no longer shows. Not measured on a run.
- **The note's references (79.19.40.24).** The check reads words: a reference worded otherwise («come anticipato»,
  «la distinzione proposta») stays; a sentence that names «l'orientamento indicato» as its subject is removed whole,
  with whatever else it said. It runs only on the writer's prose when a note was shown (not on the other side's
  section, which is never shown one). Not measured on a run.

## 6. Operational limits

- **Two copies on the server.**
  - `/opt/chatbot` is live.
  - `/root/v38` is the test copy, run by `scripts/serve_test.sh` on a spare port 8030-8049. It refuses to run from
    `/opt/chatbot` and refuses port 8010.

  The test copy reads the live sessions, logos and templates (`src/state_paths.py` docstring). Its answers also go
  into the held-out set, marked `source: test` (`src/chatbot/heldout.py:source`). Filter with
  `heldout_export.py --source live` when only live answers should be scored.
- **Promote never deletes in `data/`.** `scripts/deploy.sh` and `scripts/promote.sh` sync one directory at a time:
  `src/ scripts/ docs/ tests/` mirrored with `--delete`, `data/` added to and updated only. So a data file removed
  from the repository stays on the server until someone deletes it by hand. `scripts/deploy_exclude.txt` (env
  files, `state/`, `heldout/`, logs, `diagnose_reports/`, the server-built `data/institutions_*.json`, the article
  cards, the uploads, the runtime files `data/` used to hold) is never copied and never deleted.
  `data/private_documents/` (uploads) stays in `data/` and is copied into every promote snapshot.
- **Version footer.** Each case-first answer ends with «SunnitAI <version>», read from the `VERSION` file written by
  `scripts/release.sh` (`src/version.py`). A copy without that file reports `unknown`, and its answers cannot be told
  apart in the held-out table.
- **Held-out answers contain client case text.** Each record holds:
  - the prompt
  - the uploaded case text when the case was a file
  - the intake and the answer

  (`src/chatbot/heldout.py:record`.) The export pack quotes the case text, cut at
  `scripts/heldout_export.py:CASE_TEXT_CHARS` = 20000 characters. These files are sensitive and stay on the server.
  Send the pack to the lawyer only by the agreed channel, and do not commit packs or `scores.jsonl` to the
  repository. Off the server, nothing is saved unless `HELDOUT_DIR` is set (`src/chatbot/heldout.py:folder`).
