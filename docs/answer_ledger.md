# Answer ledger: the degraded paths of the opinion path

What `scripts/answer_ledger.py` looks for, and where each path is taken in the code. Read from the working tree
(79.19.38 / 79.19.40.x) and from 4747491 (79.19.39.3: rows marked **.39**). Line numbers are the working tree's at
79.19.40.2 unless marked.

Run it:

    python scripts/answer_ledger.py RUN [RUN ...] --out ledger.csv --summary ledger.md

`RUN` is a run folder (`cases/*.json`, else `*.json`, plus `*.log` / `*.txt` journals), a `diagnose_long` case record, a
saved state or session, an events file, or a journal file. No model, no graph, nothing of `src/` imported.

## Three limits of the saved runs

1. **A `diagnose_long` case record keeps only some events** (`scripts/diagnose_long.py` `SIM_EVENT_PREFIXES`): `intake`,
   `interactive_…`, `pipeline_exception` and the page's. The events marked † below are not in it; they exist only in the
   journal. The record does not keep `state["analysis_step"]` either: the line step's candidates, roads, calls and
   elements are then empty, and its degraded paths come from `block_counters` alone.
2. **A journal line cuts every value at 100 characters** (`verbose_logger._emit`), except `facts`, `rules`, `issues`,
   `traceback`, `prompt`, `partial_reply`, `late_reply`, `opinion_text`, `opinion_checks`. A cut value is not read.
3. **A saved state is the fullest source**: it holds the line step's trace, the fit's calls and the writer's record.

## Every place that takes a fallback, a timeout, a retry, a malformed reply or a cut reply

| # | step | kind | where | event and signal | in the state |
|---|---|---|---|---|---|
| 1 | intake | fallback | `intake.safe_detect` | `intake`: key `error` | `intake.error` |
| 2 | frame | timeout | `case_frame.read` | `frame_timeout`†; `case_frame_read`† `status == "timeout"`; `interactive_case_frame_held.status` | `case_frame.status`, `.counters.frame_timeout` |
| 3 | frame | retry | `case_frame.read` (second call raced) | `case_frame_read`† `attempts == 2` | `case_frame.attempts`, `.counters.frame_retried` |
| 4 | frame | malformed | `case_frame.read` | `case_frame_read`† `status == "malformed"` | `case_frame.status` |
| 5 | frame | fallback | `case_frame.read` (call raised) | `case_frame_read`† `status == "failed"` | `case_frame.status` |
| 6 | frame | fallback, per field | `case_frame._finish`, `rules_quesiti`, `audit` | `fallback` (fields left to the rules) | `case_frame.fallback` |
| 7 | first read | timeout | `case_read.Pending.result` | `interactive_hypotheses.timed_out` | not kept (`read` is empty) |
| 8 | first read | fallback / timeout | `case_read.topup_read` | `interactive_first_read_parties.topped_up.skipped` | `read.topped_up.skipped` |
| 9 | first read | cut (+ retry) | `defensive_generation._cut_json` | `llm_reply_cut`† `call == "read"` (`retried`) | not kept |
| 10 | first read (READ_TWICE) | fallback | `case_read.pair` | `interactive_first_read_pair.single`, `.missing` | `read.pair` |
| 11 | any isolated step | fallback | `interactive_flow._isolated` | `interactive_step_failed.step` | not kept |
| 12 | reranker | timeout / fallback | `interactive_flow.rerank_candidates`, `reranker.score` | `interactive_rerank_candidates.fallback.error` | not kept |
| 13 | retrieval | timeout (reported only) | `interactive_flow` round 1 | `interactive_retrieval_budget.over_budget` | `timings.step_reserve.over_budget` |
| 14 | frame query | fallback | `interactive_flow.frame_query_rows` | `interactive_frame_query.errors` | `frame_query.errors` |
| 15 | grading | fallback | round 1 grading, `grading_invariant` | `interactive_grading_invariant.ok == False` | `grading.invariant` |
| 16 | grading | retry / malformed / cut / fallback | `defensive_generation._graded_verdicts`, `_graded_batch` | `case_analysis_applicability`† (with `batches`): `failed_batches`, `incomplete_batches`, `cut_replies`, `retry_batches`; `pipeline_exception.stage` | not kept |
| 17 | grading | fallback (left ungraded, kept) | `defensive_generation._filter_applicable_articles` | `case_analysis_applicability`† `verdicts[label]` «ungraded (kept)» / «missing» | not kept |
| 18 | grade-3 re-ask | fallback / cut | `defensive_generation._cited_threes` | `grade3_cited`†, `interactive_grade3_cited_round1`: `errors`; `unanswered` with no error | `grade3_cited` |
| 19 | fit | timeout | `applicability.calls_each_timed`, `judge` | `applicability_fit`† `calls[i].status == "timeout"` | `applicability.timing.calls`, `block_counters.fit_timeouts` |
| 20 | fit | retry | `applicability.judge`, `half_jobs` | `calls[i].retry` | same, `block_counters.fit_retried_calls` |
| 21 | fit | malformed | `applicability.call_batch` | `calls[i].status == "malformed"` | `applicability.timing.calls` |
| 22 | fit | fallback | `applicability.call_batch` (raised) | `calls[i].status == "failed"` | same, `block_counters.fit_failed_calls` |
| 23 | fit | malformed (judgment missing) | `applicability.judge` | verdict `why` «giudizio mancante nella risposta» | `applicability.verdicts` |
| 24 | fit | prompt cut | `applicability.call_caps` | `call_cap.calls_capped` | `applicability.timing.call_cap` |
| 25 | fit | fallback (unverified verdict) | `applicability.judge` | `applicability_fit_states`† | `applicability.verdicts` (not counted by the ledger: a verdict, not a path) |
| 26 | fit top-up, co-cited fit | separate runs of 19-24 | `interactive_flow.fit_charged_topup`, `_co_cited_judge` | their own `applicability_fit`† | merged into `applicability`; their timeouts not in `block_counters` |
| 27 | records link | timeout | `issue_records.link` | `interactive_records_link.topics[i].error` «timeout …» | not kept |
| 28 | records link | fallback | `issue_records.link` (raised) | `topics[i].error` | not kept |
| 29 | records link | cut | `_cut_json` via `issue_records._link_call` | `llm_reply_cut`† `call == "_link_call"` | not kept |
| 30 | records (**.39**) | fallback | `issue_records.fixed_requisites` | `interactive_article_requisites_stale` | not kept |
| 31 | rulings link | fallback | `rulings.link` | `rulings_for_record`† `link_call.ok == False` | `rulings_record.log.link_call` |
| 32 | rulings link (**.39**) | retry | `rulings.link` second look | `link_call.second_look.asked` | same |
| 33 | rulings link | cut | `_cut_json` via `rulings.default_call` | `llm_reply_cut`† `call == "default_call"` | not kept |
| 34 | rulings check | fallback | `rulings.check_against_case` | `interactive_rulings_check.error` | `rulings_check.error` |
| 35 | rulings check | malformed | `rulings.check_reply` | `dropped[].why` «non risposto» / «frase non valida» | `rulings_check.dropped` |
| 36 | rulings | fallback (row unread) | `rulings` record build | `rulings_for_record`† `articles[label].unread` | `rulings_record.log.articles` |
| 37 | co-cited | fallback | `interactive_flow.line_anchors` | `interactive_step_failed.step` `co_cited_*` | `co_cited_lines` |
| 38 | line step | timeout | `line_step.analyse`, `analysis_step.call_once` | `line_step`† `calls[i].status == "timeout"` | `analysis_step.calls`, `block_counters.analysis_timeouts` |
| 39 | line step | retry | `line_step.analyse`, `retry_messages` | `calls[i].attempt == 2` | `analysis_step.calls`, `block_counters.line_step_retried` |
| 40 | line step | malformed | `line_step.parse_reply`, `check_roles` | `calls[i].status == "malformed"` | `analysis_step.calls` (with `finish_reason`, `max_tokens`) |
| 41 | line step | malformed by rule | `line_step.check_roles` (`FitNoLine`) | `line_over_fit_no`† `outcome == "refused"` | `analysis_step.line_step.over_fit_no` |
| 42 | line step | fallback | `line_step.fallback_candidate`, `fallback_analysis` | `line_step`† `fallback == True` | `analysis_step.line_step.fallback`, `block_counters.line_step_fallback` |
| 43 | line step | cut | `line_step.parse_reply` (array read to its last item) | `line_step`† `truncated`; a call's `finish_reason == "length"` | `analysis_step.line_step.truncated`, `block_counters.line_step_truncated` |
| 44 | line step | fallback by rule (charge forced) | `line_step.check_roles` | `line_step`† `charge_forced` | `analysis_step.line_step.charge_forced` |
| 45 | line step | malformed items tolerated | `line_step.check_roles` | `bad_ids` | `analysis_step.line_step.bad_ids` |
| 46 | analysis step | fallback (no analysis) | `analysis_step.view` | `analysis_step_fallback`† | not kept |
| 47 | analysis step | fallback (input unreadable) | `analysis_step.run` | `analysis_step`† `status == "failed"`, `error` «input: …» | `analysis_step.status`, `.error` |
| 48 | analysis step (LINE_STEP off) | malformed / timeout / retry | `analysis_step.analyse` | `analysis_step_malformed`†, `_timeout`†, `_retry`† | `analysis_step.calls` |
| 49 | line step, civil part | fallback | `interactive_flow.analysis_step_run` | `interactive_analysis_step_civil.status != "ok"` | `analysis_step.civil` |
| 50 | line elements (**.39**) | timeout / malformed / fallback | `line_elements._read_one`, `run` | `line_elements`† `calls[i].status` | `analysis_step.line_step.elements.calls` |
| 51 | line elements (**.39**) | retry | `line_elements._read_one` | `calls[i].attempt == 2` | same |
| 52 | line elements (**.39**) | fallback (candidate not read) | `line_elements.run` | `missing` | `…elements.missing` |
| 53 | line elements (**.39**) | cut | `line_elements.parse_reply` | `calls[i].cut` | same |
| 54 | writer | fallback (the page is written) | `opinion_writer.write`, `_write_answer` | `interactive_opinion_writer.opinion_text == ""` | `opinion_writer.text == ""`, `.error` |
| 55 | writer | fallback (`write` raised) | `_write_answer` | `interactive_step_failed.step == "opinion_writer"` | `opinion_writer` is None |
| 56 | writer | fallback (`opinion_only` raised) | `_write_answer` | `interactive_step_failed.step == "opinion_only"` | `page_text` |
| 57 | writer (**.39**) | cut | `opinion_writer.writer_draft`, `pick_draft` | `writer_pick`† `drafts[i].cut` | `opinion_writer.cut`, `.writer_pick` |
| 58 | writer (**.39**) | second draft | `opinion_writer.pick_draft` | `drafts[i].error` | `opinion_writer.writer_pick` |
| 59 | opinion scope (**.39**) | fallback (limited / none) | `opinion_scope.apply` | `opinion_scope`† `scope` | `opinion_writer.opinion_scope` |
| 60 | writer | prompt cut | `opinion_writer.article_texts` | `texts[i].cut`, `texts[i].omitted == "total"` | `opinion_writer.texts` |
| 61 | writer | fallback (limiting articles) | `opinion_writer.limiting_material` | `limiting_added`† `error` | not kept |
| 62 | claims (CLAIMS_FIRST) | fallback | `opinion_writer.claims_path` | `opinion_claims_fallback`† | `opinion_writer.claims_fallback` |
| 63 | claims | retry | `opinion_writer.claims_path` (loop guard) | `opinion_loop_guard`† | `opinion_writer.claims.loop_guard` |
| 64 | follow-up mapping | fallback | `followup.select` | `followup`† `how == "fallback"` | not kept |
| 65 | follow-up mapping | cap by rule | `followup.select` | `followup`† `capped` (not counted: a rule, not a failure) | not kept |
| 66 | follow-up writer | fallback | `followup.write_subset` | `followup`† `writer_error` | not kept |
| 67 | follow-up re-read | timeout / fallback | `interactive_flow.followup_reread` | `interactive_followup_reread.link.topics[i].error` | not kept |
| 68 | follow-up turn | fallback (old path answers) | `interactive_flow.follow_up` | `interactive_step_failed.step == "followup_turn"` | not kept |
| 69 | any model call | cut | `ai_chat._reply_text` | `llm_call`† `finish_reason == "length"`; the step by `max_tokens` (200 mapping, 450 line step, 600 line elements, 1500 frame or follow-up writer, 1800 fit, 3000+ writer) | not kept |
| 70 | any `_chat_json` call | cut + retry | `defensive_generation._cut_json` | `llm_reply_cut`† | not kept |
| 71 | fact extraction | cut / fallback | `fact_signals` extraction | `llm_reply_cut`† `call == "extract_facts"`; `pipeline_exception.stage` | not kept |

## Paths that leave no event (the ledger cannot see them)

- The intake's model call failed or returned no JSON: a warning only (indirect: every `intake.confidence` is «default»).
- `read_frame` raised: an error line only (the intake then has no `case_frame`).
- The first read failed outright: a warning only (indirect: `interactive_hypotheses.n == 0` with `timed_out` false).
- `_chat_json`'s retry after a reply with no JSON (first read, records link, rulings link): logger lines only.
- The context-overflow retry with a smaller reply budget (`ai_chat`): a warning; visible only as a smaller
  `llm_call.max_tokens`.
- A reply empty after its reasoning is stripped: a warning only.
- A first-read search channel that failed: an info line, one of them silent.
- A cut fit reply is not told apart from a malformed or incomplete one (rows 21, 23).
- The line step's retry skipped for lack of time: no field (one call, `fallback` true, no retry counted).
- **.39**: `line_elements.run` raised: no event; only `analysis_step.line_step.elements.status == "failed"`.
- **The writer's reply cut at its token limit on 79.19.38 / .40**: no flag but `llm_call.finish_reason`.
- The writer's grade-2 row fetch failed: an info line.
- A rulings prefetch unit that failed: silently left out.
- Follow-up: the mapping call raising and its reply being unreadable are one value (`how == "fallback"`); the reply's
  unknown ids are not logged; a re-read or a retrieval that raised shows only as nothing re-read / nothing added; a
  procedural recomputation that failed reads as «unchanged»; an empty writer reply prints the «no answer» text with no
  error logged.

## The other columns

- **How the lead was settled**: the lead's road when the step names it so («ipotesi di una lettura del caso»,
  «qualificazione alternativa della lettura»: first read; «grado 3»: grade 3); when the lead is the charge, the charge's
  rule (`charge.rule`: `user_article`, `read_hypothesis`, `rubrica_match`, `readings_disagree`, `none`; a `user_article`
  found by its rubrica in the user's words -- `interactive_charge_rule.by_name` -- is a rubrica match); no lead: none. A
  lead that came by the claim, the matter map or the contract type is none of the five: left empty.
- **Charge fixed**: `line_step.charge_fixed.fixed` and `.why` («fit_no», «hypothesis»).
- **The elements table's lead** (79.19.39 builds): the one candidate whose elements are all «provato», over any with a
  «manca»; several such, none, or the step's own among them: the step's. The code derives no lead from the table: the
  step's model reads it and chooses.
- **Amendment rubriche**: a rubrica opening with «Modifica», «Modifiche» or «Modificazioni».
- **Texts cited** is the build's own `writer_cited_tiers`; a run that does not keep it has the column empty.
- **Writer checks**: 79.19.38 / .40 log articles_removed, rulings_stripped, terms_flagged, terms_unmarked_by_known,
  facts_contested, date_removed, bare_marks, rulings_ungrounded, rito_removed, pena_flagged, procedibilita_fixed,
  repetition_removed; 79.19.39 adds references_removed, terms_unknown, internal_removed, questions_restated,
  article_misstated, procedibilita_removed.
