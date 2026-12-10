# After loading a law

Run these steps after any primary law is loaded into the graph, or re-loaded to replace an older copy. Run them in order.

All commands are Flav's to run. The V2 commands run on the chatbot server, from `/opt/chatbot`, with its venv and `.env`. The BE commands run on be2, from `/opt/sunnitai-be`, with its venv and `.env`. For how a law is loaded or re-loaded, see SunnitAI-BE `docs/loading_a_law.md`.

## 0. Before a re-load: keep an undo

A re-load deletes the old Document with all its sections, so their CITES edges and their stored procedural facts go with it. Before deleting anything, export the store for the code you are re-loading. The export is the undo.

```bash
cd /opt/chatbot
venv/bin/python scripts/fill_procedural_store.py --codes c.p. --export /root/store_cp_before.json
```

Use `c.p.`, `c.p.p.`, `c.p.c.` or `c.p.a.`, whichever is being re-loaded. Skip this step for any other law: the store holds only those four codes.

## 1. Labelling

There are three labels to get right.

**a. The name and its citation (V2 data).** Every primary law needs an entry in `data/corpus_expected.json` under «laws»: its number, year, aliases, and `archive_names` holding the Document's name exactly. That entry is how the name is printed as a citation («L. 241/1990»), and how a citation or an alias finds the law. Load the law under exactly that name, through the `.name` sidecar. The name never ends with the loading year. A new entry reaches the app only with a V2 deploy.

Check that the name maps (run it locally or on the server, read-only):

```bash
venv/bin/python -c "from src.rag import corpus_laws as C; n='D.Lgs. 152/2006 - Norme in materia ambientale'; print(C.law_of_name(n), '|', C.citation_of(n))"
```

**b. The section labels (BE).** The ingest's post-process relabels each new `DOCUMENT_SECTION` as `Section`, writes the titles, and embeds the sections. It runs on its own after every load, and nothing needs running by hand. Step 4 checks it.

- **Never re-run the post-process by hand** on a loaded law. Its first step deletes the document's Sections, and their CITES edges with them.
- If step 4 reports a law with unlabelled sections, re-load that law.
- If it reports only unembedded sections, fill them in on be2:

```bash
cd /opt/sunnitai-be
venv/bin/python scripts/backfill_embeddings_v2.py --dry-run --doc "D.Lgs. 152/2006 - Norme in materia ambientale"
venv/bin/python scripts/backfill_embeddings_v2.py --doc "D.Lgs. 152/2006 - Norme in materia ambientale"
```

**c. The primary index's label `PrimarySection` (V2 script, graph write).** The primary vector index
(`primary_section_embeddings_v2`, on `PrimarySection.embedding_v2`) holds only the sections labelled `PrimarySection`.
The ingest never sets that label: it was put on by hand before 79.19.14, so every law loaded since has it on no
section (51 primary laws on 9 Dec). Such a law is invisible to:

- the frame's own queries and the follow-up's question search, which ask the primary index alone;
- the fusion's article searches, which ask it first; the shared index then rarely brings the law's articles back,
  because the rulings crowd them out.

Label every Section of every primary law that lacks it, after step b (the post-process must have made them `Section`
and embedded them). Dry run first, then write with an undo file. Neo4j indexes each node as soon as it has the label;
nothing else to run, no restart needed for this.

```bash
cd /opt/chatbot
venv/bin/python scripts/label_primary_sections.py --env .env                                   # dry run: per law, sections without the label
venv/bin/python scripts/label_primary_sections.py --env .env --write --undo-file /root/primary_label_$(date +%Y%m%d_%H%M).jsonl
venv/bin/python scripts/label_primary_sections.py --env .env                                   # must now list nothing to label
```

`--law "<exact Document name>"` limits it to one law. To take the labels back off: `--undo <that file>` (dry run),
then `--undo <that file> --write`. Step 4 counts the label per law and fails while any primary law's section lacks it.

**Restart the chatbot after a load.** The app reads the names of the primary documents once, at boot (`corpus_laws.warm`), so it does not know a new name until it restarts. The boot's warm-up also counts the rulings' citations again; since 79.19.40.8 the first request waits for that count.

```bash
systemctl restart chatbot && sleep 5 && systemctl is-active chatbot
```

## 2. Full linker pass

A re-load drops every ruling's CITES edge into the old sections. A new law gets none until a pass reads the rulings again. Run a full pass, never `--new-only`: `--new-only` skips every ruling already stamped, which is nearly all of them.

```bash
cd /opt/chatbot
venv/bin/python scripts/link_ruling_citations.py --out /root/cites_unresolved_dry.jsonl          # dry run: counts only
venv/bin/python scripts/link_ruling_citations.py --write --out /root/cites_unresolved.jsonl      # about 17 min per 45k rulings
```

The pass is idempotent: it MERGEs the edges and re-stamps every ruling. Afterwards, two read-only counts on the codes:

```bash
venv/bin/python scripts/link_ruling_citations.py --count-sibling /root/cites_unresolved.jsonl
venv/bin/python scripts/link_ruling_citations.py --count-wrong-code --sample 200
```

The linker links only the main codes (c.p., c.p.p., c.c., c.p.c., c.p.a., Cost.). For a special law, the pass only restores the edges of the codes; the law's own citations are counted as bare numbers.

## 3. Penalties refresh

This step applies to the four codes only. The procedural facts store (each c.p. offence's pena, procedibilità, querela term and competenza; the stated terms of c.p.p., c.p.c. and c.p.a. articles) lives on the Section nodes. A re-loaded code has new nodes with no facts on them. Run a dry run, compare it with step 0's export, then write:

```bash
cd /opt/chatbot
venv/bin/python scripts/fill_procedural_store.py --codes c.p.                                     # coverage, nothing written
venv/bin/python scripts/fill_procedural_store.py --codes c.p. --diff /root/store_cp_before.json --report /root/store_cp_diff.json
venv/bin/python scripts/fill_procedural_store.py --codes c.p. --write
```

The diff lists as «new» every entry the re-load emptied: that is expected. Look at what changed in the entries that were already there.

The lawyer's notes and reference rulings sit on the same nodes, so import them again too:

```bash
venv/bin/python scripts/fill_procedural_store.py --notes docs/lawyer/note_inquadramento.md --write
venv/bin/python scripts/fill_procedural_store.py --pronunce docs/lawyer/pronunce_di_riferimento.md --write
```

## 4. Corpus health check

Read-only. The command exits 1 when a law has an unlabelled, an unembedded or a non-`PrimarySection` section.
It also says whether the two primary indexes (`primary_section_embeddings_v2`, `primary_section_embeddings`) exist and
are ONLINE.

```bash
cd /opt/chatbot
venv/bin/python scripts/corpus_health.py --env .env --json /root/corpus_health_after.json --laws all; echo "exit $?"
```

Per law, check four things:

- its sections are all labelled `Section` and `PrimarySection`, and embedded (the PrimarySection column equals the
  sections column; the summary line counts the laws with it on no section);
- its articles have a section of their own (`no_plain` 0, few `N_k` fragments);
- the rulings with no CITES did not grow;
- every article named in `data/matter_map.json` and `data/matter_floor.json` is found.

To check the PDF before loading it, use SunnitAI-BE `scripts/check_article_completeness.py`. It reports every heading in the text that would have no section of its own.

## 5. A law whose text applies from a later date (79.19.40.13)

A law that is in force but applies only from a date (the tax testi unici: «si applicano a decorrere dal 1° gennaio
2027») must never be a line before that date. Read its own clause from the PDF before loading it, by code, offline,
and add the record to `data/corpus_expected.json` (a V2 commit and deploy):

```bash
venv/bin/python scripts/law_currency.py --own-application ~/check/10_2026.pdf --out /tmp/own.json    # the .name beside it
venv/bin/python scripts/law_currency.py --add /tmp/own.json
```

A later full derivation (`--apply`) keeps such a status when it finds none of its own.
