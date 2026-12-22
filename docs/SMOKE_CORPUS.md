# scripts/smoke_corpus.py: one pipeline step on the real corpus, in seconds (79.19.40.44, part 4)

`same_unit`, the search by meaning and the charge fetch each passed their synthetic tests and failed, or were first exercised, on the real corpus during a long run. This script runs one such step alone, on the real graph, before a long run does.

- **Read-only.** Every graph read is a READ session. Nothing is written to the graph, the reading store, `data/` or any file. `line` reads the reading store and never writes it (`reading_store.no_write`).
- **Settings.** They are read as the app reads them: the environment, then `--env FILE` loaded with dotenv (variables already exported win). They are never printed.
- **Same code as the pipeline.** Each subcommand calls the functions the pipeline calls, not a copy:
  - `interactive_flow._charge_fetch` and `charge_store_label`;
  - `fit_feed.same_unit_read`;
  - `interactive_flow.first_read_search` and `fit_feed.meaning_nearest`;
  - `case_frame.read`;
  - `request_blueprint.role_by_numbers` and `role_from_kinds`;
  - `line` (79.19.40.45): `interactive_flow.request_case_first`, stopped when `analysis_step_run` returns;
  - `cards` (79.19.40.50): the same run as `line`, with the card switches read on in the process.
  - `act` (79.19.40.52): `intake.request_intake`, `interactive_flow.single_shot` (the act's analysis and choice) and the catalogue search (`document_generation.classify_system_template`); the act is never drafted.
- **Model calls.** `frame` and `role` make the same model call the pipeline makes, and its one re-ask when the pipeline would make one. `line` and `cards` make every call the pipeline makes up to the line step (`cards --compare`: twice). `act` makes the intake's and the act analysis' calls and the catalogue search's (its embedding, and the model's naming of the act when the search finds nothing), never the drafting's.
- **Output.** JSON lines: one per article, institute or field, then a summary.
- **Exit codes:**
  - 0: done;
  - 1: the step found nothing (an article not read, no unit, nothing by either road, a frame not «ok», no id);
  - 2: the step could not run.

Run it from the test copy (`/root/v38`), with its env file. The examples below use synthetic labels and an invented case. The output lines show the shape only; they are not results.

## fetch: what the charge fetch resolves

```
venv/bin/python scripts/smoke_corpus.py --env .env.v45 fetch --articles "322 d.lgs. 14/2019" "640 c.p."
```

Each label is read as the frame reads a charge's «articolo». The output line for it gives:

- the law's alias in the tables;
- the corpus text it resolves to, and whether that text is in the corpus;
- whether the article was read;
- the article's heading and the length of its text.

```
{"label": "322 d.lgs. 14/2019", "alias": "<law id>", "store": "322 <document name>", "corpus_text": "<document name>", "text_in_corpus": true, "found": true, "missing_why": "", "heading": "<rubrica>", "text_chars": 1234}
```

## same-unit: what FIT_SAME_UNIT reads

```
venv/bin/python scripts/smoke_corpus.py --env .env.v45 same-unit --article "640 c.p."
```

The output gives the smallest unit of the article (Sezione, else Capo), its number of headings and the first ten. When nothing can be read, `why` says why.

```
{"article": "640 c.p.", "document": "<document name>", "unit": "CAPO <name>", "headings_n": 12, "first_ten": ["641 <rubrica>", "…"], "why": "", "k": 4}
```

## name-step: the word match and the search by meaning

```
venv/bin/python scripts/smoke_corpus.py --env .env.v45 name-step --name "legittima difesa" --rito penale
```

The output gives what the first read's word match keeps (its hits, and each query it tried) and what the search by meaning returns for the same name, in the rito's codes. `--claim "<a case sentence>"` adds the case sentence to the meaning query, as the pipeline does.

```
{"name": "legittima difesa", "rito": "penale", "codes": ["c.p.", "c.p.p."], "word_match": ["52 c.p."], "tried": [["legittima difesa", "istituto", "c.p.", 1]], "by_meaning": ["52 c.p.", "…"], "query": "legittima difesa."}
```

## frame: the frame call alone

```
printf 'Assisto Alfa S.r.l. Beta ha notificato ad Alfa un atto. Quali difese ha Alfa?\n' > /tmp/caso_prova.txt
venv/bin/python scripts/smoke_corpus.py --env .env.v45 frame --file /tmp/caso_prova.txt --rito civile
```

The first output line is the `frame_call` line (sentences, deadline, allowance, seconds, cut, kept, reasked) and the read's status. Then comes one line per field: its ids, whether it verified, why not, and its value.

```
{"frame_call": {"sentences": 3, "deadline": 15.0, "…": "…"}, "numbers": true, "status": "ok", "error": ""}
{"field": "cliente", "ids": ["S1"], "verified": true, "why": "", "value": {"nome": "Alfa S.r.l.", "…": "…"}}
```

## role: the role call alone

```
venv/bin/python scripts/smoke_corpus.py --env .env.v45 role --file /tmp/caso_prova.txt --client "Alfa S.r.l." --rito civile
```

The output gives the client, the ids and their kinds, and the side and role they give under the rito's rules (`request_blueprint.role_from_kinds`). It also says whether the reading was mixed and whether the empty reply was asked again.

```
{"client": "Alfa S.r.l.", "rito": "civile", "ids": ["S2"], "kinds": {"S2": "claim_against_client"}, "side": "difesa", "role": "convenuto", "mixed": false, "reasked": false, "dropped": []}
```

## line: the pipeline up to the line step (79.19.40.45, part 5)

```
venv/bin/python scripts/smoke_corpus.py line --case /tmp/caso_prova.txt --env .env.v45 --compare
```

`--env` may also stand before the subcommand, as for the others (`smoke_corpus.py --env .env.v45 line --case …`).

The case file holds the case as a user would send it. `line` runs the pipeline's own functions on it, as the API serves one request: intake, frame, first reading, retrieval, grading, the fit, the «before_line» feed, the line step. It stops when the line step returns, so the writer, the rulings check and the article trace never run, and no answer is written. It takes most of an answer's time.

It prints six JSON lines:

1. the frame's rito, the stated charge (the frame's verified charge) or the guess, and the three switches as the app reads them;
2. the «before_line» feed: whether it ran, how many articles it judged, by source, its seconds and its verdicts;
3. `charge_alternatives`, only when it ran (CHARGE_GUESS_OPEN, a penal frame, a guess);
4. `line_pool` in full: each member, its source, grade, verdict, and whether it took a slot (only with LINE_FROM_APPROVED);
5. the roles the line step gave, and whether it fell back (and by what);
6. the lead. With `--compare`, also the lead with the three switches off: the line step run once more, in this process only, on the state as it was before the «before_line» feed.

79.19.40.45.1: exit code 0 whenever the run ended without an exception -- with no lead the last line says why: `{"lead": "", "reached": true, "why": "line_pool_empty: C1 640 c.p. (no)"}` (no candidate may be the «linea»), `"reached": false` with `"why": "passo della linea non raggiunto"` (the intake routed the request elsewhere), else the step's status and error. Non-zero (2) only on an exception.

79.19.40.46 (part 4): the first line's switches add STATED_ONLY, REMEDY_BY_FUNCTION and LINE_BY_ELEMENTS. Before the lead, up to three lines more, each only when its part ran: `{"remedy_by_function": {judged, remedies, procedura, condotta}}`, `{"elements_test": {tested, bound, links, seconds, candidates}}`, and `{"lead_fixed": {by, article, …}, "qualification": {status, …}}` (the lead fixed, or the qualification open). With `--compare`, `lead_all_off` is the lead with the six switches (this build's and 79.19.40.45's) off. Nothing is written.

79.19.40.47: the first line's switches add HEAVIER_ONLY_STATED. Before those lines, one line `{"heavier_than_charge": …}` each time the rule ran or was skipped: `{charge, charge_max, removed}` when it removed offences, `{skipped: "ipotesi", charge, would_remove}` when it removed nothing because the charge is not stated (this switch, or STATED_ONLY). No line when the rule did not apply (the client not on the defence side, the matter not penal, no charge, or the charge's pena not known) or removed nothing. With `--compare`, `lead_all_off` is the lead with all seven switches off.

An invented case (`/tmp/caso_prova.txt`): «Alfa ha venduto a Beta un'auto dicendo che non aveva difetti. Dopo un mese il motore si è rotto. Beta chiede cosa può fare.» The lines below show the shape only; they are not results.

```
{"frame": {"rito": "civile", "stated_charge": [], "guess": "", "readings": []}, "switches": {"LINE_FROM_APPROVED": true, "CHARGE_GUESS_OPEN": false, "LINE_FALLBACK_APPROVED": false}}
{"before_line": {"ran": true, "judged": 5, "by_source": {"grado_3": 2, "alternativa_all_ipotesi": 0, "grado_2": 2, "nome_per_significato": 1, "parte_generale": 0}, "seconds": 6.4, "verdicts": {"1490 c.c.": "si", "1492 c.c.": "dipende", "2043 c.c.": "no", "1495 c.c.": "si", "1494 c.c.": "si"}}}
{"line_pool": [{"article": "1490 c.c.", "source": "grado 3", "road": "grado 3", "grade": 3, "verdict": "si", "slot": true}, {"article": "1495 c.c.", "source": "giudizio di applicabilità «si»", "road": "giudizio di applicabilità «si»", "grade": 2, "verdict": "si", "slot": true}, {"article": "1494 c.c.", "source": "nome_per_significato", "road": "giudizio di applicabilità «si»: nome_per_significato", "grade": null, "verdict": "si", "slot": true}, {"article": "1492 c.c.", "source": "pretesa o istituto del caso", "road": "pretesa o istituto del caso", "grade": 3, "verdict": "dipende", "slot": true}], "slots": 8}
{"roles": [{"id": "C1", "article": "1490 c.c.", "ruolo": "linea", "perche": "…"}, {"id": "C4", "article": "1492 c.c.", "ruolo": "subordinata", "perche": "…"}], "fallback": false, "fallback_by": ""}
{"lead": "1490 c.c.", "reached": true, "lead_all_off": "1490 c.c."}
```

79.19.40.48: the first line's switches add ARTICLE_PAIRS. With it on, one line `{"article_pairs": {loaded, fetched, promoted, shown_line, shown_writer, registry_added, source_not_found, skipped}}` before the lead: the answer's `article_pairs` record as far as the line step (the writer's part is not reached, so `shown_writer`, `registry_added` and `source_not_found` are empty). With `--compare`, `lead_all_off` is the lead with all eight switches off, on the state without the records the pairs brought in before the fit.

```
venv/bin/python scripts/smoke_corpus.py line --case /tmp/caso_prova.txt --env .env.v45 --compare
```

## pairs: the article pairs' folder (79.19.40.48)

```
venv/bin/python scripts/smoke_corpus.py pairs --env .env.v45
```

Read-only. It loads the folder `ARTICLE_PAIRS_DIR` reads (unset: the state folder's `schede`) and prints: one line with the folder, the files, the cards, the pairs (distinct, either order) and the entries kept, whether the switch is on, and (79.19.40.50) `cards_with_applies_when` -- the articles whose cards, merged, have at least one `applies_when` line (the cards `CARD_RESCUE` and `CARD_AT_FIT` read); one line per entry skipped, with why (a file not read, not a list, a card with no «article», an entry with no «article» or no «deciding_fact», the folder missing); one line per source -- a ruling's estremi read to the registry's form and whether the corpus holds it (the graph read, nothing written; its document id and its estremi as the registry prints them), an article's text marked «testo», a ruling whose estremi are not read «pronuncia non letta»; a summary. Exit code 0 when it ran.

An invented folder (one file, one card, the numbers invented); the lines show the shape only, they are not results:

```
{"folder": "/opt/chatbot/state/schede", "files": 1, "cards": 1, "pairs": 2, "entries": 2, "switch": false, "cards_with_applies_when": 1}
{"skipped": {"file": "prova.json", "card": 0, "article": "628 c.p.", "entry": 2, "why": "voce senza «deciding_fact»"}}
{"source": "Cass. pen., Sez. II, sent. n. 91001/2024", "kind": "pronuncia", "estremi": "Cass. pen., Sez. 2, n. 91001/2024", "in_corpus": false}
{"source": "art. 483 c.p., primo comma", "kind": "testo", "in_corpus": null}
{"summary": "pairs", "sources": 2, "rulings": 1, "in_corpus": 0}
```

## cards: the card checks on one case (79.19.40.50)

```
venv/bin/python scripts/smoke_corpus.py cards --env .env.v45 --case /tmp/caso_prova.txt --compare
```

Read-only, as `line`: the pipeline on the case up to the line step, stopped there (no answer written, the reading store read but not written). `CARD_RESCUE`, `CARD_AT_FIT` and `WRITER_MUST_USE` are read on in this process alone (the environment and the env file untouched). It prints: the switches as read and `cards_with_applies_when`; the `card_rescue` line (who was checked and why it was left out, with its fused rank; those past `CARD_CHECK_MAX`; the verified matches with their line number and the case's sentence; the quotes not found; «escluso»; «nessuno»; seconds); the `card_at_fit` line (the judged articles with a card and their verdicts); then the lead and the line step's candidates. With `--compare` the run is made once more with the three read off, and both are printed as `compare` {on, off} -- the model is called again: two runs' worth of calls. Exit code 0 when it ran.

An invented case and cards (the articles, lines and sentences invented); the lines show the shape only, they are not results:

```
{"switches": {"CARD_RESCUE": true, "CARD_AT_FIT": true}, "cards_with_applies_when": 2}
{"card_rescue": {"checked": [{"article": "646 c.p.", "why_out": "voto 1", "rank": 7}, {"article": "610 c.p.", "why_out": "oltre il limite della graduazione", "rank": 41}], "beyond_cap": [], "verified": [{"article": "646 c.p.", "line_no": 1, "sentence": "Beta ha venduto le merci del magazzino a un terzo senza dirlo ad Alfa."}], "quote_not_found": [], "escluso": [], "nessuno": ["610 c.p."], "seconds": 3.1, "rescued": ["646 c.p."]}}
{"card_at_fit": {"articles_with_card": ["646 c.p."], "verdicts": {"646 c.p.": "si"}}}
{"compare": {"on": {"lead": "640 c.p.", "candidates": ["640 c.p.", "646 c.p."], "reached": true}, "off": {"lead": "640 c.p.", "candidates": ["640 c.p."], "reached": true}}}
```

## notes: the distinction notes, data file and folder (79.19.40.51)

```
venv/bin/python scripts/smoke_corpus.py notes --env .env.v45
```

Read-only. It reads the data file's notes and the folder's (`NOTES_DIR`, unset: the state folder's `note`) whatever `NOTES_DIR_LOAD` says, and checks every article of every note's groups, `fetch` and `lead` against the corpus with the charge fetch's graph read (a READ session, nothing written). 79.19.40.55: each article is read as the live path reads a note's article -- its `distinction_notes.fetch_form` label handed as it is to the charge fetch -- so «not_in_corpus» is what the pipeline cannot fetch (before, a law whose name does not start like «Codice», «Legge» or a citation was cut to a bare number and reported missing). It prints: the folder, the switches as read, the counts (data, folder, replaced, skipped); one line per rito with its notes; each skipped note with its file and reason; one line per note that has an article the corpus does not hold or a number its text names outside its groups and `fetch`; 79.19.40.53 (`NOTE_BRANCHES`): one line per note with `branches`, whatever the switch, with their count and every branch `lead` the corpus does not hold; a summary. Exit code 0 when it ran, 2 when it could not (settings, graph).

An invented folder (the ids and articles invented); the lines show the shape only, they are not results:

```
{"folder": "/opt/chatbot/state/note", "folder_absent": false, "switches": {"NOTES_DIR_LOAD": false, "DISTINCTION_NOTES": "approved", "NOTE_FACTS_EACH": false, "NOTE_BRANCHES": false}, "data": 17, "folder_notes": 2, "replaced": [], "skipped": 1}
{"rito": "penale", "notes": 9, "ids": ["furto_esercizio_commerciale", "…", "nota_prova"]}
{"skipped": {"id": "nota_rotta", "file": "penale_01.json", "index": 3, "why": "«facts» ha 4 voci (da 1 a 3)"}}
{"note": "nota_prova", "source": "folder", "not_in_corpus": ["12 d.lgs. 99/2099"], "text_numbers_not_in_note": ["61"]}
{"note": "nota_rami", "branches": 3, "branch_lead_not_in_corpus": ["13 d.lgs. 99/2099"]}
{"summary": "notes", "loaded": 19, "skipped": 1, "articles": 140, "not_in_corpus": 1, "text_numbers_not_in_note": 1}
```

## act: the act's choice on one case (79.19.40.52)

```
venv/bin/python scripts/smoke_corpus.py act --env .env.v45 --case /tmp/caso_atto.txt
```

Read-only. The request as the API serves it, stopped at the choice of the act and of its template: the intake (`intake.request_intake`: the blueprint and its parts), the act's analysis (`interactive_flow.single_shot`, the «atto» form: no opinion written; `act_drafting.prepared` chooses the act), then the catalogue search on the act's name and the template pick -- the act is never drafted, nothing is written (the reading store read, not written). `ACT_PICK_TEMPLATE`, `ACT_CHOOSE_BY_STAGE` and `REQUEST_ALL_PARTS` are read on in this process alone (the environment and the env file untouched). It prints: the switches and the score a template must reach; the `act_choice`, `act_by_stage` and `request_parts` lines (null when not written: a request not routed to the act has no act lines); then the route, the act, its source, the template and whether a question would be asked. 79.19.40.56: `REMEDY_BY_STAGE` is read on too (its three stages for the act's choice as well), and after the three lines the `remedy_by_stage` line up to `handed` -- the remedy the same case's opinion would be handed, on what the act's choice read (area, side, stage; an applied note's lead), each article read from the corpus as a note's `fetch` (`articles_not_in_corpus`); a request that never reached the act's choice: `why_not` says so. Exit code 0 when the request reached the act's route, 1 when it did not, 2 when it could not run (settings, graph, model).

An invented case (the names, templates and scores invented); the lines show the shape only, they are not results:

```
{"switches": {"ACT_PICK_TEMPLATE": true, "ACT_CHOOSE_BY_STAGE": true, "REQUEST_ALL_PARTS": true, "REMEDY_BY_STAGE": true}, "min_score": 0.62}
{"act_choice": {"named_act": "Opposizione alla richiesta di archiviazione", "candidates": [{"label": "Opposizione alla richiesta di archiviazione", "sublabel": "art. 410 c.p.p.", "score": 0.74}, {"label": "Opposizione all'archiviazione", "sublabel": "udienza camerale", "score": 0.7}], "picked": {"key": "opp_arch", "label": "Opposizione alla richiesta di archiviazione"}, "why": "il punteggio più alto (0.74, soglia 0.62)", "asked": false, "source": "stage_table", "rows_matched": [], "acts": ["Opposizione alla richiesta di archiviazione"]}}
{"act_by_stage": {"area": "penale", "client": "persona_offesa", "stage": "richiesta_archiviazione", "how_stage_found": "parole del caso: «chiesto l'archiviazione»", "row_id": "P5", "act": "Opposizione alla richiesta di archiviazione", "fallback_question": false, "sentence": "Il pubblico ministero ha chiesto l'archiviazione del procedimento.", "role": "persona_offesa", "side_how": "testo"}}
{"request_parts": {"parts": ["atto"], "recipe_per_part": [{"part": "atto", "recipe": "act_case/atto", "in_answer": "l'atto"}], "composed": "act_case/atto"}}
{"remedy_by_stage": {"ran": true, "why_not": "", "area": "penale", "client": "persona_offesa", "stage": "richiesta_archiviazione", "how_stage_found": "parole del caso: «chiesto l'archiviazione»", "sentence": "Il pubblico ministero ha chiesto l'archiviazione del procedimento.", "row_id": "P5", "label": "Opposizione alla richiesta di archiviazione", "articles": ["410 c.p.p."], "articles_not_in_corpus": [], "note_remedy": null, "handed": true}}
{"route": "act_case", "act": "Opposizione alla richiesta di archiviazione", "source": "stage_table", "template": "opp_arch", "question": false, "drafted": false}
```

## remedies: every row's remedy in the corpus (79.19.40.56)

```
venv/bin/python scripts/smoke_corpus.py remedies --env .env.v45
```

Read-only, no case. For every row of `data/act_choice.json`: its id, area, client and stage, its remedy's label and each remedy article with whether the corpus holds it (read as a note's `fetch`: `distinction_notes.fetch_form`, the charge fetch's graph read); then a summary with the number of rows, of distinct articles and the articles the corpus does not hold. Whatever `REMEDY_BY_STAGE` says. Exit code 0.

An invented corpus (which article is missing is invented); the lines show the shape only:

```
{"row": "P8", "area": "penale", "client": "imputato", "stage": "decreto_penale", "label": "Opposizione", "articles": {"461 c.p.p.": true}}
{"row": "A5", "area": "amministrativo", "client": "privato", "stage": "ottemperanza", "label": "Giudizio di ottemperanza", "articles": {"112 c.p.a.": true, "114 c.p.a.": false}}
{"summary": "remedies", "rows": 22, "articles": 26, "not_in_corpus": ["114 c.p.a."]}
```
