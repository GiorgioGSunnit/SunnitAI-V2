# scripts/smoke_corpus.py: one pipeline step on the real corpus, in seconds (79.19.40.44, part 4)

`same_unit`, the search by meaning and the charge fetch each passed their synthetic tests and failed, or were first exercised, on the real corpus during a long run. This script runs one such step alone, on the real graph, before a long run does.

- **Read-only.** Every graph read is a READ session. Nothing is written to the graph, the reading store, `data/` or any file.
- **Settings.** They are read as the app reads them: the environment, then `--env FILE` loaded with dotenv (variables already exported win). They are never printed.
- **Same code as the pipeline.** Each subcommand calls the functions the pipeline calls, not a copy:
  - `interactive_flow._charge_fetch` and `charge_store_label`;
  - `fit_feed.same_unit_read`;
  - `interactive_flow.first_read_search` and `fit_feed.meaning_nearest`;
  - `case_frame.read`;
  - `request_blueprint.role_by_numbers` and `role_from_kinds`.
- **Model calls.** `frame` and `role` make the same model call the pipeline makes, and its one re-ask when the pipeline would make one.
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
