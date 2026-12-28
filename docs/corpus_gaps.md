# Corpus gaps found in the k1–k3 and e4 runs (79.19.40.73, G)

For the ingestion owner. These are the laws and articles that a case named, that a note needed to fetch, or that the
case needed, and that the corpus did not hold.

Sources: the verbose logs `log_k1`, `log_k2`, `log_k3` and `log_e4` in `~/Desktop/sunnit_runs` (there is no k4 log).
Each session was tied to its case through the `session_id` of that case's `run1*.json`. Line numbers are lines of the
unpacked logs. Nothing was ingested in this build.

## Not found (a not-found event in the log)

| Law | Articles | Cases that needed it | How it was needed | Evidence |
|---|---|---|---|---|
| l. 312/1980 | art. 61 | r0081 (k1, k2, k3): an injury to a pupil at school | needed by a fetch: the only group of the distinction note `infortunio_alunno_scuola` reads it, so the note can never apply | `distinction_notes` unresolved `61 L. 312/1980`, «leggi non risolte dalla tabella del corpus»: log_k1:3311, log_k2:3709, log_k3:3779. The same line is logged on every civil case, because the note table is read every time |
| r.d. 773/1931 (T.U.L.P.S.) | none retrieved; the case turns on artt. 10, 11, 43 | r0591 (k1, k2, k3): a gun licence suspended by the questura | named by the case | `case_analysis_institution` «Sospensione del porto d'armi», resolved None, «not found»: log_k1:3736, log_k2:4113, log_k3:4206. No T.U.L.P.S. document in any log. The frame fell back to the Codice della Strada |
| l. 157/1992 (hunting) | none retrieved; art. 22 (the first-year rule) | r0591 (k1, k2, k3) | named by the case | `case_analysis_institution` «Obblighi per i cacciatori neofiti», «not found»: log_k1:3726, log_k2:4101, log_k3:4180 |

## Missing with no event (the law appears nowhere in the logs)

| Law | Articles | Cases that needed it | How it was needed | Evidence |
|---|---|---|---|---|
| d.P.R. 448/1988 (juvenile criminal trial) | art. 10 (no civil action in the trial against a minor) | r0681 (k3, e4): the offender is a minor | needed by the case: the opinion advised a civil claim inside the criminal trial against the minor (e4 `r0681_civ/run1.md`) | no «448/1988» in any of the four logs or the case outputs |

## To check in the graph (not established)

| Law | Articles | Case | Why it is doubtful |
|---|---|---|---|
| Codice Penale | art. 391-bis | r1144 (e4) | listed as `not_in_primary_corpus` (log_e4:9658), never fetched; art. 391-ter resolved in the same run |
| Codice del Consumo | artt. 3, 33, 34, 36 | r0923, r0206, r2423, r0586, r1461 (e4) | `case_analysis_method_candidates` not_found (log_e4:1551 and others): the checklist's labels lack the «2026» edition suffix the corpus uses, so this is a label mismatch, not a gap |
| d.lgs. 28/2010 | art. 14, «Edizione 2025» | r0206 (e4) | the 2025 edition label has no text (log_e4:3872); the 2026 edition was read in the same run, so this is a duplicate edition |

Not gaps: «N Cost.» labels listed as `not_in_primary_corpus` (they resolve elsewhere under the Constitution's
document name). Art. 660-bis c.p. and artt. 541 and 544 c.p. were invented hypotheses; no such articles exist.

Not in the corpus of rulings (the articles exist, no ruling cites them): 21-octies and 3 l. 241/1990 (r0591), 42 cod.
nav. (r1461), 146 Codice dei beni culturali (r0587).
