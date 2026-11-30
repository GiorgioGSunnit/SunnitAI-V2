# Environment flags and settings

Every environment variable the server code (`src/`) reads, plus those read by the operator scripts
`scripts/nightly_sim.py`, `scripts/diagnose_long.py` and `scripts/serve_test.sh`.

## How flags are read

- Settings come from the process environment. The `.env` file is loaded by python-dotenv when the modules are first
  imported (`src/rag/ai_chat.py`, `src/rag/embedding_config.py`, `src/utils/db_client.py`; `src/main.py` loads
  `<project root>/.env`). python-dotenv does not override a variable that is already in the environment, so a value
  exported before start (for example by `scripts/serve_test.sh`) takes precedence over `.env`.
- **A change to `.env` needs a restart.** `feature_flags.enabled()` calls `os.getenv` on every call, but `.env` is
  read only at startup. Several non-boolean settings (marked "import" below) are read once, when their module is
  imported.
- **Boolean flags** go through `src/rag/feature_flags.py:enabled(name, default=False)`:
  - the value is stripped and lower-cased;
  - `1`, `true`, `yes`, `on` mean on, and `0`, `false`, `no`, `off` mean off;
  - an unset or empty variable gives the default;
  - any other value (a typo, for example) logs a warning (`NAME='...' is not true/false: using <default>`) and falls
    back to the default, so a typo never switches a feature on.
  - Every boolean flag defaults to `false` except `LEGACY_LAW_HINT_FALLBACK`, `FOOTER_IN_BODY` (v79.12.7),
    `GRADE3_CITED` (v79.19.16) and `DETERMINISTIC_CALLS` (v79.19.24), which default to `true`.
- Three switches do **not** use `feature_flags.enabled()` and accept fewer values:
  - `RERANKER_ENABLED` and `VERBOSE_LOGGING` are on only for `true` (any case), and are read at import.
  - `STRIPE_AUTOMATIC_TAX_ENABLED` is on for `1`/`true`/`yes`/`on`; any other non-empty value means off.
- `ROLE_FIT` also accepts `shadow` (see below).
- The test suite starts every test with every boolean flag unset. `tests/conftest.py:_flags()` builds its `FLAGS` set
  by scanning `src/rag/**/*.py` for `enabled("NAME"` / `_enabled("NAME"` and for module constants matching
  `^[A-Z_]*FLAG[A-Z_]* = "NAME"`. That finds 95 flags, and all of them are listed below. Four boolean flags are
  outside that scan, and the suite does not unset them: `CHAT_KEEPALIVE_ENABLED` (it lives in `src/chatbot/`),
  `FACT_ISSUES_RESOLVER_V2_ENABLED` (its constant `RESOLVER_V2_FLAG` contains a digit),
  `RULING_CARDS_CIVIL_STRONG_ONLY` (its constant is `CIVIL_STRONG_ENV`) and `STRIPE_AUTOMATIC_TAX_ENABLED` (it does
  not use `feature_flags`).

"Default" below always means the default in the code, never the value on any server. Paths are relative to the
repository root. `dg` means `src/rag/defensive_generation.py`, and `ptw` means `src/rag/plan_then_write.py`.

---

## 1. Case-first flow (the parere)

These are the narrative-case path served by `src/rag/interactive_flow.py` and its single-shot parere.

| Name | Default | Read in | What it does |
|---|---|---|---|
| `INTERACTIVE_FLOW` | false | `src/rag/interactive_flow.py:enabled` (constant `FLAG`) | Answers a narrative case without a document in rounds (topics and questions, then the frame, then the answer on the chosen topic). |
| `INTERACTIVE_CASE_FIRST` | false | `src/rag/interactive_flow.py:case_first_enabled` (`CASE_FIRST_FLAG`) | Round 1 reads the case before anchoring (`case_read`) and grades the pool in two rounds. Topics are graded rows grouped by Sezione/Capo. Implied by `CASE_FIRST_SINGLE_SHOT`. |
| `CASE_FIRST_SINGLE_SHOT` | false | `src/rag/interactive_flow.py:single_shot_enabled` (`SINGLE_SHOT_FLAG`) | One message in, one complete parere out. Round 1 runs inside it and is never shown. When on, this is the narrative path whatever `INTERACTIVE_FLOW` says (`turns_on`). |
| `TOPIC_STEP` | false | `src/rag/topic_step.py:enabled` | After retrieval, builds 3-6 topics (lawyer's title, at most 8 anchor articles, the computed facts each one touches) from the questioni, the fired regimes and the central issues. |
| `TOPIC_TABLES` | false | `src/rag/topic_tables.py:enabled` | `topic_step` reads the draft criminal and administrative institution tables (`topic_tables.TABLES`). They supply anchors and question families only. |
| `LAWYER_METHOD` | false | `src/rag/lawyer_method.py:enabled` | Writes the single-shot parere by the lawyer's method (`data/lawyer_method.json`) in his ten-section layout. |
| `LLM_THINKING` | unset | `src/rag/ai_chat.py` (import: `_thinking_kwargs`, `_announce_thinking`), `ai_chat.py:per_call`, `src/rag/lawyer_method.py:thesis_log` | Unset or any other value: nothing is sent (the model's default). `false`/`0`/`no`/`off`: reasoning is disabled on every call. `per_call`/`per-call`/`call`: reasoning is off except on the thesis-selection and writer calls. |
| `LLM_REASONING_EFFORT` | unset | `src/rag/ai_chat.py:reasoning_effort`, `thinking_body` (via `thinking_bind`); `lawyer_method.py:thesis_log` | v78.1.1: when set, a call with thinking on (`LLM_THINKING=per_call` and a call that asks) sends it as `chat_template_kwargs["reasoning_effort"]` beside `enable_thinking`. A model whose template ignores the key behaves as before. `--reasoning-effort` on `scripts/thesis_replay.py` and `scripts/nightly_sim.py` overrides it for that run; the thesis log records it. |
| `THESIS_DETERMINISTIC` | unset | `src/rag/lawyer_method.py:sampling`, `deterministic` | v79: when `1`/`true`, the thesis call sends one sample at temperature 0 instead of best-of-3. Use it for version-to-version comparison. `--deterministic` on `scripts/nightly_sim.py` sets it for that run. `scripts/thesis_replay.py --deterministic` does the same for a replay. The thesis log records `deterministic`, `n` and `temperature`. |
| `RULINGS_PARTY_NAMES` | `redact` | `src/rag/rulings.py:redact_names` | v79 (F2): `redact` replaces the parties' names in a quoted passage with «[omissis]»; `keep` leaves them. The default follows the spec («unless told otherwise»), pending the PO's decision. |
| `LLM_THINKING_EXTRA_TOKENS` | 2000 | `src/rag/ai_chat.py` (import, `THINKING_EXTRA_TOKENS`) | Extra `max_tokens` added to a call that reasons under `LLM_THINKING=per_call`. |
| `OPEN_POINTS_MAX` | 0 | `src/rag/interactive_flow.py:open_points_max` (`OPEN_POINTS_ENV`) | Number of «Punti da precisare» the single-shot answer asks for. 0 means no block (every missing fact is marked «da verificare» in place). |
| `GRADE_PREFILTER_N` | 50 | `dg:grade_prefilter_n` (`GRADE_PREFILTER_ENV`) | Number of candidates, by embedding similarity, that the case-first round-1 grading keeps. |
| `HYPOTHESIS_ANCHOR_MIN` | 0.75 | `src/rag/topic_groups.py:anchor_min` (`ANCHOR_MIN_ENV`) | Minimum embedding similarity for a case-read hypothesis to anchor on a topic's Sezione/Capo title. |
| `THESIS_LOG_DIR` | unset, which means `<state dir>/logs` | `src/rag/lawyer_method.py:thesis_log` (`THESIS_LOG_ENV`) | Folder for `thesis_<case>.json` (the exact input and output of the thesis call, for replay). |
| `HELDOUT_DIR` | see section 5 | `src/chatbot/heldout.py:folder` | Folder where every case-first answer is saved for the held-out set. |
| `FOOTER_IN_BODY` | **true** | `src/rag/interactive_flow.py:footer_in_body` (read by `with_version`, in `single_shot`, `_single_update` and `src/chatbot/api.py:_interactive_reply`; `scripts/nightly_sim.py:footer_check`) | v79.12.7 (item 8): the case-first answer's body ends with the footer `SunnitAI <version>`. The version is also the response's metadata in every case: `version` in the reply payload (`ChatResponse.version`, `null` on any other reply), in the single-shot and regenerate results, and in the session message's metadata. **Turn it off (`FOOTER_IN_BODY=false`) once Antonelo's frontend renders the `version` field outside the text**: the body then carries no footer (one already there is stripped). The nightly's `version_footer` check reads the metadata, and with the flag off it wants no footer in the body. |

The following are **code constants, not environment variables**: no `.env` line changes them, and changing them
needs a code edit. All are in `src/rag/interactive_flow.py`:

| Constant | Value | Meaning |
|---|---|---|
| `SINGLE_SHOT_ARTICLES` | 15 | Article cap of the single-shot answer |
| `SINGLE_SHOT_TOPICS` | 5 | Topics the single-shot answer covers in full; the rest get one line each |
| `SINGLE_SHOT_TOPICS_MIN` | 3 | Topics covered at minimum, where that many exist |
| `SINGLE_SHOT_TARGET_S` | 240 | Time target in seconds; logged against, flags `over_target` |
| `TOPIC_ARTICLES` | 8 | Article cap of a round-based topic answer |
| `MAX_QUESTIONS` | 5 | Questions asked in round 1 |
| `OPEN_POINTS_MAX` | 0 | Fallback for the `OPEN_POINTS_MAX` env var |
| `ROUND1_GRADE_ROUNDS`, `RESERVE_MAX` | 2, 12 | Round-1 grading rounds, ungraded rows kept for the answer step |

---

## 2. Boolean flags by area

All default to `false` unless stated otherwise.

### 2.1 Routing, chat and retrieval graph

| Name | Default | Read in | What it does |
|---|---|---|---|
| `ROUTER_ENABLED` | false | `src/rag/query_router.py:enabled` (`ROUTER_FLAG`), `src/chatbot/api.py:_chat_impl` | Classifies each chat request as narrative, direct, ccnl or document, and routes it. |
| `CHAT_KEEPALIVE_ENABLED` | false | `src/chatbot/api.py:chat` (`_KEEPALIVE_FLAG`) | Streams `/api/chat` replies that are not ready after 10 s (a space every 20 s, then the JSON) so a proxy's 120 s silence limit does not cut them. |
| `PRIMARY_FIRST_ENABLED` | false | `src/rag/source_tiers.py:primary_first_enabled` | On a direct question, the graph's article nodes keep only primary and special documents. Rulings join at synthesis only if they cite an answer article. |
| `CCNL_PATH_ENABLED` | false | `src/rag/ccnl_path.py:enabled` | Answers a ccnl-routed turn from the collective agreement in force at the case's date (sector index, version, sections). |
| `LEGACY_LAW_HINT_FALLBACK` | **true** | `src/rag/nodes/retrieval.py:_law_hint_fallback` | Keeps the legacy guessed document when the intent classifier named none. Off: a query that names no article searches every document. |
| `SCOPED_DOTTRINA_ENABLED` | false | `src/rag/nodes/retrieval.py:context_retrieval`, `:dottrina_search` | With a resolved law hint, searches that law's own commentary only, when it has one. |
| `ISSUE_SPOTTING_ENABLED` | false | `src/rag/issue_spotting.py:issue_spotting` (`ISSUE_SPOTTING_FLAG`), `dg:_select_articles` | One call names the institutions at stake in a narrative question. Their articles are fetched by rubrica or number, then checked. |

### 2.2 Case analysis and facts

| Name | Default | Read in | What it does |
|---|---|---|---|
| `CASE_ANALYSIS_ENABLED` | false | `dg:_analyse_case_for_pipeline`, `dg:_case_analysis_pipeline` (`CASE_ANALYSIS_FLAG`) | Structured fact model plus a per-issue exact fetch/search over any document (`_analyse_case_v2`/`_select_articles_v2`). |
| `STRUCTURED_ANALYSIS_ENABLED` | false | `dg:_analyse_case_for_pipeline` | Case analysis in two calls (neutral facts, then a fixed per-area grid). Needs `CASE_ANALYSIS_ENABLED`. |
| `CASE_FRAME_ENABLED` | false | `dg:_analyse_case_for_pipeline`, `dg:_frame_and_fact_signals` | One call before the analysis reads the case frame (facts, posture, areas, questions, central issues). |
| `FRAME_SANITY_ENABLED` | false | `dg:_case_frame`, `src/rag/pool_gates.py:gate_areas`, `src/rag/vote_pool.py:filter_areas` | A criminal proceeding or offence in the text forces "penale" into the frame's areas and posture. Uncertain areas filter no code. |
| `ISSUE_CHECKLISTS_ENABLED` | false | `dg:_analyse_case_v2` | Appends general per-area issue checklists (methods, never article numbers) to the analysis prompt. |
| `FACT_SIGNALS_ENABLED` | false | `src/rag/fact_signals.py:enabled` | One call extracts typed facts; code computes the legal terms from dates and fires `fact_signal_rules.yaml`. |
| `FACT_REGIMES_ENABLED` | false | `src/rag/fact_signals.py:regimes_enabled` | Typed facts qualify the parties (consumer, public body, public official), and their special regimes join the central issues. |
| `REGIME_CANDIDATES` | false | `src/rag/fact_signals.py:regime_candidates_enabled` | Adds regime and procedural-tool candidate articles, filtered by `client_role` conditions. Draft pending the lawyer. |
| `ROLE_BLOCKS_ENABLED` | false | `src/rag/fact_signals.py:fit_to_role` | The criminal profile and posture checks follow the client's side (accused or offended party). |
| `PARTIES_ENFORCED` | false | `src/rag/fact_signals.py:parties_line` | With more than one party to sue, the conclusions name them all with art. 102 c.p.c. |
| `TERM_EXPIRY_TEXT` | false | `src/rag/fact_signals.py:_term_trace` | Writes a servitude's non-use term with its end ("scade nel 2036"), not a bare year. |
| `FACT_ISSUES_ENABLED` | false | `src/rag/fact_issues.py:enabled` | One call names, per decisive fact, the institutions it raises (at most 8). They are added to the central issues. |
| `FACT_ISSUES_EVERY_FACT_ENABLED` | false | `src/rag/fact_issues.py:every_fact` | With `FACT_ISSUES_ENABLED`: at least one institution per decisive fact, with the cap scaled to the case (8-16). |
| `FACT_ISSUES_RESOLVER_V2_ENABLED` | false | `src/rag/fact_issues.py:resolver_v2` (`RESOLVER_V2_FLAG`) | With `FACT_ISSUES_ENABLED`: institutions named as precisely as a code heading. A generic name is refused. Not in `conftest.FLAGS`. |
| `HEADING_INDEX_ENABLED` | false | `dg:_resolve_institution` | Resolves an institution against a vector index of article headings when the word match fails. Needs `scripts/build_heading_index.py`. |
| `RESOLUTION_STRICT_ENABLED` | false | `dg:_resolve_institution` | No resolution through a generic rubrica alone. A full-text resolution needs a shared word with the institution. |
| `STRICT_ARTICLES_ENABLED` | false | `dg:_resolve_institution`, `dg:_check_qualifications`, `src/rag/fact_signals.py:qualifications_block` | An article found only by keyword or full text counts only if its rubrica shares a non-generic word with the institution. |

### 2.3 Candidate pool (retrieval for the strategy)

| Name | Default | Read in | What it does |
|---|---|---|---|
| `CASE_POOL_FUSION_ENABLED` | false | `dg:_case_analysis_pipeline` (`_CASE_POOL_FUSION_FLAG`) | Adds a fused, ranked pool (current selection, raw-text search and distilled-bullet search) on top of `_select_articles_v2`. Needs `CASE_ANALYSIS_ENABLED`. |
| `FUSION_CLEAN_ENABLED` | false | `dg:_fusion_search_fn`, `dg:_select_articles_fusion`, `dg:prefetch_case_branches` | Fusion searches on primary documents only, minus books, templates and contract models. |
| `VOTE_POOL_ENABLED` | false | `src/rag/vote_pool.py:enabled` | Joins to the pool the articles cited by the rulings most similar to the facts, IDF-weighted. |
| `HYBRID_NARRATIVE_ENABLED` | false | `src/rag/source_tiers.py:hybrid_enabled` (`HYBRID_FLAG`) | Similar rulings are read as a map of issues and hypotheses, searched in primary documents in place of the vote. |
| `ARTICLE_RELATIONS_ENABLED` | false | `src/rag/article_relations.py:enabled` | Adds up to 6 related c.c. articles from `ARTICLE_RELATIONS_FILE` after the cap. |
| `EDGE_EXPAND` | false | `src/rag/edge_expand.py:enabled` | Adds one-hop neighbours (same Sezione, cites, cited by) of the prompt's and grade-3 articles. Needs the `REFERS_TO` graph. |
| `POOL_GATE_AREA` | false | `src/rag/pool_gates.py:area_enabled` (`AREA_FLAG`) | Drops a main-code candidate that the case's areas do not allow, unless it was named or found by two channels. |
| `POOL_GATE_LINK` | false | `src/rag/pool_gates.py:link_enabled` (`LINK_FLAG`) | Drops a single-channel row that is not in the Capo of, or `REFERS_TO`-linked to, a stronger row. |
| `METHOD_CANDIDATES_ENABLED` | false | `dg:_add_method_candidates` | Adds the method and procedural articles of the case's areas and posture as candidates. Acts only with `APPLICABILITY_CHECK_ENABLED`. |
| `CHECKLIST_GATED_ENABLED` | false | `src/rag/method_candidates.py:case_lists` | Method lists and the practical checklist only for the verified area × posture. Their candidates must pass the check. |
| `RULING_CARDS_ENABLED` | false | `src/rag/ruling_cards.py:enabled` | Chooses the strategy's rulings from the precomputed ruling cards (`RULING_CARDS_FILES`). |
| `RULING_CARDS_CIVIL_STRONG_ONLY` | false | `src/rag/ruling_cards.py:civil_settings` (`CIVIL_STRONG_ENV`) | Civil cases: ruling cards only from strong pool anchors (no keyword-hit anchors). Not in `conftest.FLAGS`. |
| `RULING_FIT_ENABLED` | false | `dg:_ruling_fit` | Before the plan, one call per ruling asks what it can serve for (fatti / regola / passo / nessuno). "nessuno" drops it. |

### 2.4 Applicability check and grading

| Name | Default | Read in | What it does |
|---|---|---|---|
| `APPLICABILITY_CHECK_ENABLED` | false | `dg:_case_analysis_pipeline`, `dg:_add_method_candidates`, `dg:_edge_expand` | Per-article applicability check against the facts, before citations and the draft prompt. |
| `CHECK_PRIORITY_ENABLED` | false | `dg:_filter_applicable_articles` | Check slots go to voted, then multi-signal, then other articles. An unchecked article is removed. |
| `CHECK_GRADED_ENABLED` | false | `dg:_filter_applicable_articles` | The check grades each article 0-3 with the issue it serves. Grade 0 leaves the pool. |
| `GRADER_EVIDENCE_ENABLED` | false | `dg:_filter_applicable_articles.grade_these` | The grader sees what found each article and grades per numbered issue. |
| `GRADER_EXAMPLES_ENABLED` | false | `dg:_filter_applicable_articles.grade_these` | Adds worked examples to the evidence grader's prompt. |
| `GRADER_VOTE` | false | `dg:_graded_verdicts` | Each article is graded alone by three calls; it is applicable when two or more votes give at least 2. |
| `GRADER_FIXED_ORDER` | false | `dg:_graded_verdicts` | Graded-check batches ordered by article id, whatever the retrieval order. |
| `GRADE_ALL_PROMPT` | false | `dg:_filter_applicable_articles` | Grades the articles that will reach the draft prompt (at most 120 per case), not only the first slots. |
| `RERANK_CANDIDATES` | false | `src/rag/interactive_flow.py:rerank_candidates_enabled` (round 1, before `grade_cap`) | v79.19.25: the reranker orders the candidate pool before the grade cap -- every candidate article (its rubrica and first 1,500 characters, `rerank_document`) scored against the case's text (first 4,000 characters) by the reranker service (`reranker.score`: `RERANKER_URL`, `RERANKER_MODEL`, the legacy chat path's request), at most 2 requests a case, 5 s; `grade_cap` orders by the score within each evidence tier. The kept labels and the anchors pass as before; the cap (80), the grader and the fit unchanged. Late or failing: today's order, logged `rerank_candidates.fallback`. Logged `rerank_candidates` {n, seconds, moved_into_cap, moved_out_of_cap}. Measured on the saved round-1 pools of the 18 synthetic cases (rule: no key leaves the cap, the keys' mean rank improves, at most +2 s): with the request 79.19.25-26 send (the legacy «Instruct: … Query:» string, the documents bare -- scores near flat) 4 keys leave the cap and the keys' mean rank goes 13.3 -> 41.4; with 79.19.27's (Qwen3-Reranker's own format) no key leaves, 1 enters (65 -> 66 of 66), the mean rank 13.3 -> 5.3 (median 7 -> 3), the noise inside the cap 1297 -> 1296, 1.67 s a case (3 of 18 over 2 s, at most 2.67). Off by default. How to turn it on: section 6. |
| `DETERMINISTIC_CALLS` | **true** | `src/rag/deterministic_calls.py:sampling` (`dg:_graded_batch`, `dg:_cited_threes`, `applicability.request_kwargs`, `analysis_step.request_kwargs`, `opinion_writer._default_call`) | v79.19.24: the five decision calls (the grader, the grade-3 re-ask, the fit, the analysis step, the opinion writer) at temperature 0 with a fixed seed (`deterministic_calls.SEED`, 7919); thinking as each call has it. `false`: the bodies of 79.19.23 (temperature as each call passes it, no seed). |
| `SEQUENTIAL_JUDGES` | false | `src/rag/deterministic_calls.py:sequential`, `workers` (`dg.graded_workers`, `applicability.judge`) | v79.19.26: the judges one call at a time -- the grader's calls and the grade-3 re-ask's (`dg.graded_workers()`: 1, in place of `GRADED_WORKERS`' 6) and the fit's (1, in place of `data/applicability.json` «concurrency», 4). Off by default: on three synthetic cases the grader's identical requests flipped no less one at a time (section 5, 79.19.26), for about +65 s a case. The yes/no check (`_APPLICABILITY_WORKERS`) and `GRADER_VOTE`'s votes (`GRADER_VOTE_WORKERS`) keep their pools. Each fit call's own deadline (`applicability.calls_each_timed`) holds on or off. |

### 2.5 Plan and writing

| Name | Default | Read in | What it does |
|---|---|---|---|
| `PLAN_THEN_WRITE_ENABLED` | false | `dg:_case_analysis_pipeline`, `dg:_ruling_label` | Builds the parere as a checked plan, then writes six sections in parallel. Falls back to the one-call parere. |
| `PLAN_KEEP_APPLICABLE_ENABLED` | false | `ptw:make_plan`, `ptw:_keep_all` | The plan keeps every article the applicability check let through (up to 7 issues). |
| `PLAN_KEEP_CHECKED_ENABLED` | false | `ptw:make_plan`, `ptw:_keep_all`, `ptw:_discipline` | Every article judged applicable or alternative is in the plan. Takes precedence over `PLAN_KEEP_APPLICABLE_ENABLED`. |
| `PLAN_RULE_INCLUDE` | false | `ptw:rule_include` | Adds to the plan, by rule and without a call, prompt articles that no issue holds (grade 3, and grade 2 with a signal). |
| `PLAN_PATCH_REDO` | false | `ptw:make_plan` | When the plan review only finds unanswered questions, asks for those answers alone instead of redoing the plan. |
| `PLAN_CAP` | false | `ptw:make_plan` | The writer's plan holds at most `PLAN_CAP_MAX` substantive articles. |
| `ROLE_FIT` | false | `src/rag/role_fit.py:mode` | `true`: one call per plan article asks whom it works for, and counterparty norms are tagged. `shadow`: asked and logged only. |
| `NORME_SCOPE` | false | `ptw:norme_scope_enabled` | "Norme e giurisprudenza" writes only the primary norms (at most 8). |
| `NORME_SPLIT` | false | `ptw:norme_split` | With more than 8 plan articles, "Norme e giurisprudenza" is written in two concurrent halves. |
| `RULE_QUOTE` | false | `src/rag/rule_quote.py:enabled` | Per plan article, the commi that work for the client and their requisites, matched to the parties' roles. |
| `RENDER_COMPUTED` | false | `src/rag/render_computed.py:enabled` | "Profili processuali e termini" is rendered from the computed block by template, never written by the model. |
| `STRATEGY_DRAFT_RULES_ENABLED` | false | `dg:_case_analysis_pipeline`, `dg:_parere_system` | Adds the lawyer's draft rules to the parere prompt (defend, do not restate the charge; full procedural section). |
| `WRITER_RULES_ENABLED` | false | `ptw:_writer_rules` | Writer rules (cite only in support, no invented facts, word budget per section) plus a review. |
| `FACT_MARK_INLINE_ENABLED` | false | `ptw:review_section` (`FACT_MARK_FLAG`) | Writes the "fact not in the case" marker into the answer. Off: flagged sentences are only logged. Acts with `WRITER_RULES_ENABLED`. |
| `REVIEW_FIXES_ENABLED` | false | `ptw:_review_fixes`; `src/rag/fact_signals.py:all_central`, `:procedural_tools`, `:qualify_parties`, `:terms_block` | Fixes from the lawyer's 26 Oct review (decisive facts, every procedural item, no unstated certainties). |
| `COMMA_MATERIAL_ENABLED` | false | `src/rag/comma_material.py:enabled` | The writer receives an article as its best-matching commi "(co. K)", not as its first N characters. |
| `ARTICLE_CARDS_ENABLED` | false | `src/rag/article_cards.py:enabled` | The writer reads an article's card (`ARTICLE_CARDS_FILE`) in place of an over-budget text. |
| `ANCHORED_WRITING_ENABLED` | false | `src/rag/anchored_writing.py:enabled` | The plan names numbered passages [A1]…, and each rule sentence must end with its anchor. Failing sentences are rewritten. |
| `ANCHOR_REWRITE_CAP` | false | `src/rag/anchored_writing.py:_anchor_rewrite` | Anchored rewrites in calls of at most 2,500 max_tokens (9 sentences), 4 at a time. |
| `WRITER_LOOP_GUARD` | false | `ptw:_loop_guard` | Cuts a section reply that repeats one block, and never rewrites a looped section at 1.5× tokens. |

### 2.6 Review guards (after writing)

| Name | Default | Read in | What it does |
|---|---|---|---|
| `CLIENT_STANCE_CHECK_ENABLED` | false | `dg:_case_analysis_pipeline` | One call checks section 3 for arguments that favour the other side, and rewrites it once if it finds any. |
| `QUALIFICATION_CHECK_ENABLED` | false | `dg:_case_analysis_pipeline` | Checks each cited article outside the case's lists against its real heading. A mismatch is stamped `[DA VERIFICARE …]`. |
| `RUBRICA_TEXT_CHECK` | false | `dg:_check_qualifications` | No `[DA VERIFICARE]` stamp when the citing clause's key terms occur in the article's text. |
| `FLAGGED_REMOVE_ENABLED` | false | `dg:_case_analysis_pipeline`, `dg:_check_qualifications`, `ptw:_after_checks` | Removes a citation that the qualification check finds incompatible, unless the pipeline has its own evidence for it. |
| `CITATION_CLOSURE_ENABLED` | false | `src/rag/citation_closure.py:enabled` | Reads and checks every article cited outside the material. A compatible one becomes a source; otherwise the citation is removed. |
| `CLOSURE_MATERIAL_ONLY` | false | `src/rag/citation_closure.py:material_only` | Closure material is the pool, tools, terms and case articles only. Any other citation is removed without a read. |
| `PLAN_ARTICLES_COVER_ENABLED` | false | `ptw:covering` (`COVER_FLAG`) | A plan article graded 2 or higher that no section cites gets one or two sentences in its issue's section. |
| `GROUNDED_EXCLUSION` | false | `ptw:grounded_exclusion` | Accepts a grounded "article A does not apply" sentence in plan cover and in the writer review. |
| `GROUNDED_REVIEW_ENABLED` | false | `src/rag/grounded_review.py:enabled` | Judges each section's rule/holding sentences against that section's own material and rewrites the unsupported ones. |
| `GROUNDED_REVIEW_STRICT_ENABLED` | false | `src/rag/grounded_review.py:strict` (`STRICT_FLAG`) | With grounded review: never fetches an article outside the checked material; the sentence is rewritten or dropped. |
| `ANSWER_INVARIANTS_ENABLED` | false | `src/rag/answer_invariants.py:enabled` | General invariant checks (I1…) on every strategy answer after writing, each logged as found, fixed or remaining. |
| `TOOL_CITES_PROTECTED` | false | `ptw:protected_tool_refs` | Sentences citing a procedural tool's or a computed term's article are trimmed, never dropped, by the later checks. |
| `USUCAPIONE_CONDITIONAL` | false | `ptw:usucapione_asserted`, `ptw:usucapione_conditional`, `ptw:write_sections` | With the possession's start unknown, an asserted usucapione is rewritten in the conditional. |
| `DRAFT_CITATIONS_ONLY_ENABLED` | false | `dg:_case_analysis_pipeline` | The sources returned with a parere are only the articles and rulings its text cites. |

### 2.7 Protected sources

| Name | Default | Read in | What it does |
|---|---|---|---|
| `PROTECTED_PARAPHRASE_ENABLED` | false | `src/rag/protected_sources.py:enabled`; used in `src/chatbot/api.py` | Protected sources are never reproduced on any answer path (special and ccnl documents, configured names, documents with a reproduction notice). |
| `PROTECTED_DOCUMENT_NAMES` | unset | `src/rag/protected_sources.py:protected_names` (`NAMES_ENV`) | Exact document names to protect, separated by `;` or newlines. |
| `PROTECTED_DOCUMENTS_FILE` | unset | `src/rag/protected_sources.py:protected_names` (`NAMES_FILE_ENV`) | File of document names to protect, one per line, `#` for comments. Re-read when it changes. |

---

## 3. Non-boolean settings

### 3.1 Chat model (LLM)

`LLM_THINKING` and `LLM_THINKING_EXTRA_TOKENS` are in section 1. Temperature (0), `max_tokens` (1500) and the request
timeout (240 s) are hard-coded in `src/rag/ai_chat.py:_chat_kwargs`. No call sends `top_p`; only the five decision calls
send a seed, under `DETERMINISTIC_CALLS` (section 2.4).

| Name | Default | Read in | What it does |
|---|---|---|---|
| `LLM_BASE_URL` | unset (the OpenAI API) | `src/rag/ai_chat.py` (import), `src/rag/doc_lookup.py:_classify_query_intent`, `src/preprocessing/parallel_llm_extractor.py:_build_chains`, `src/chatbot/api.py:_debug_check_sync` | Base URL of the OpenAI-compatible chat server. |
| `LLM_MODEL` | `OPENAI_MODEL`, else `nemotron-2-30B-A3B` | `src/rag/ai_chat.py` (import), `src/rag/doc_lookup.py:_classify_query_intent` (default `""`), `src/chatbot/api.py:_debug_check_sync` | Chat model name. |
| `LLM_API_KEY` | `OPENAI_API_KEY` | `src/rag/ai_chat.py` (import), `src/rag/doc_lookup.py`, `src/rag/reranker.py:rerank_results`, `src/rag/template_selection.py:_embed`, `src/preprocessing/*`, `src/chatbot/api.py:_debug_check_sync` | API key for the chat server. It is also the reranker's key and the embedding key's fallback. |
| `OPENAI_MODEL` | `nemotron-2-30B-A3B` | `src/rag/ai_chat.py` (import) | Legacy fallback for `LLM_MODEL`. |
| `OPENAI_API_KEY` | unset | `src/rag/ai_chat.py`, `src/rag/template_selection.py:_embed`, `src/preprocessing/generate_embeddings.py`, `src/preprocessing/parallel_llm_extractor.py` | Legacy fallback for `LLM_API_KEY` and `EMBEDDING_API_KEY`. When set, it also makes `EMBEDDING_PROVIDER=auto` pick OpenAI. |

### 3.2 Embeddings and vector indexes

| Name | Default | Read in | What it does |
|---|---|---|---|
| `EMBEDDING_PROVIDER` | `auto` (`local` in `generate_embeddings._add_doc_prefix`) | `src/rag/ai_chat.py` (import), `src/preprocessing/generate_embeddings.py` | `local` (HuggingFace), `openai`, or `auto`: OpenAI client if `EMBEDDING_BASE_URL` or `OPENAI_API_KEY` is set, else local. |
| `EMBEDDING_BASE_URL` | unset | `src/rag/ai_chat.py` (import), `src/rag/template_selection.py:_embed`, `src/preprocessing/generate_embeddings.py` | Base URL of the embedding server. |
| `EMBEDDING_API_KEY` | `LLM_API_KEY`, else `OPENAI_API_KEY` | same as above | API key for the embedding server. |
| `EMBEDDING_MODEL` | OpenAI: `OPENAI_EMBEDDING_MODEL`, else `text-embedding-3-small`; local: `BAAI/bge-large-en-v1.5`; template selection: none | `src/rag/ai_chat.py:_init_openai_embeddings`, `:_init_local_embeddings`, `src/rag/template_selection.py:_embed`, `src/preprocessing/generate_embeddings.py` | Embedding model name. |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | `src/rag/ai_chat.py:_init_openai_embeddings`, `src/preprocessing/generate_embeddings.py` | Legacy fallback for `EMBEDDING_MODEL`. |
| `EMBEDDING_DIMENSIONS` | 4096 | `src/preprocessing/schema/schema.py`, `src/preprocessing/generate_embeddings.py` (import) | Vector size of the indexes (ingestion). |
| `EMBEDDING_QUERY_MODE` | `token_ids` | `src/rag/embedding_config.py` (import, `_choice`) | `token_ids` (legacy) or `text` (plain text with the Qwen query instruction). An invalid value falls back to the default. |
| `EMBEDDING_INDEX_SUFFIX` | `""` | `src/rag/embedding_config.py` (import, `_identifier`) | Suffix added to the migrated vector indexes' names (for example `_v2`). |
| `EMBEDDING_PROPERTY` | `embedding` | `src/rag/embedding_config.py` (import, `_identifier`) | Node property holding the vector for the document-scoped search. |
| `EMBEDDING_MIN_SCORE_SECTION` | 0.55 | `src/rag/embedding_config.py` (import, `_score`) | Text-mode minimum score for `section_embeddings`. |
| `EMBEDDING_MIN_SCORE_COMMENTATO` | 0.55 | `src/rag/embedding_config.py` (import) | Text-mode minimum score for `commentato_section_embeddings`. |
| `EMBEDDING_MIN_SCORE_FISCALITA` | 0.55 | `src/rag/embedding_config.py` (import) | Text-mode minimum score for `fiscalita_section_embeddings`. |
| `CASE_POOL_VECTOR_INDEX` | `section_embeddings_v2` | `dg` (import) | Vector index the fusion pool searches. |
| `GRADED_WORKERS` | `6` | `dg.graded_workers()` (call) | v79.19.15 (item 4): the graded check's model calls at once (round 1's grading, the shadow's, the answer's); the yes/no check keeps `_APPLICABILITY_WORKERS` (3). Read only with `SEQUENTIAL_JUDGES=false` (v79.19.26: on, 1). |
| `FRAME_QUERY_K` | `10` | `interactive_flow.frame_query_k()` (call) | v79.19.15 (item 5): the article refs kept per frame query (each quesito, the addebito's sentence) on the primary index; `0`: no frame query. |
| `CASE_POOL_PRIMARY_INDEX` | `primary_section_embeddings_v2` | `dg` (import) | v79.19.14 (a): the primary Sections' own vector index (label `PrimarySection`), asked before `CASE_POOL_VECTOR_INDEX` by the fusion's article searches. Empty: the shared index alone. |
| `HEADING_VECTOR_INDEX` | `section_heading_embeddings` | `dg` (import) | Vector index used by `HEADING_INDEX_ENABLED`. |

### 3.3 Reranker

| Name | Default | Read in | What it does |
|---|---|---|---|
| `RERANKER_ENABLED` | `false` (only `true` turns it on) | `src/rag/reranker.py` (import) | Reranks retrieval results through the reranker service. v79.19.27: the request in Qwen3-Reranker's format (`INSTRUCTION_CHAT`, the old instruction's words); its 0.3 floor for injecting a protected row (`BM25_INJECTION_MIN_RERANKER_SCORE`) now reads the model's sharp scores (a «yes» near 1, a «no» near 0) where 79.19.26 and before read near-flat ones. |
| `RERANKER_URL` | `http://217.160.8.129:8002/v1/rerank` | `src/rag/reranker.py` (import) | Reranker endpoint. |
| `RERANKER_MODEL` | `reranker` | `src/rag/reranker.py:rerank_results` | Model name sent to the reranker. |

### 3.4 Neo4j

| Name | Default | Read in | What it does |
|---|---|---|---|
| `NEO4J_URI` | none (`bolt://localhost:7687` in `src/cypher_cli.py` and `generate_embeddings`) | `src/rag/main.py` (import), `src/utils/db_client.py:DBClient.__init__`, `src/chatbot/api.py:_debug_check_sync`, `src/cypher_cli.py`, `src/preprocessing/*` | Neo4j connection URI. |
| `NEO4J_USER` | none (`neo4j` in the CLI and `generate_embeddings`) | same as above | Neo4j user. |
| `NEO4J_PASSWORD` | none | same as above | Neo4j password. |
| `NEO4J_DATABASE` | `neo4j` | `src/rag/main.py` (import), `src/cypher_cli.py`, `src/preprocessing/main.py`, `src/preprocessing/generate_embeddings.py` | Neo4j database name. |

### 3.5 PostgreSQL, auth and sessions

| Name | Default | Read in | What it does |
|---|---|---|---|
| `DATABASE_URL` | a local PostgreSQL URL hard-coded in `src/db/base.py` (it contains credentials, so it is not reproduced here) | `src/db/base.py` (import), `src/db/migrations/env.py` | SQLAlchemy database URL. |
| `MIGRATION_DATABASE_URL` | unset, which means `DATABASE_URL` | `src/db/migrations/env.py` | Database URL for Alembic migrations. |
| `PG_HOST` | `127.0.0.1` | `src/chatbot/user_store.py:_get_pool` | User store host. |
| `PG_PORT` | 5432 | `src/chatbot/user_store.py:_get_pool` | User store port. |
| `PG_DATABASE` | `astrea` | `src/chatbot/user_store.py:_get_pool` | User store database. |
| `PG_USER` | `astrea_admin` | `src/chatbot/user_store.py:_get_pool` | User store user. |
| `PG_PASSWORD` | `""` | `src/chatbot/user_store.py:_get_pool` | User store password. |
| `JWT_SECRET_KEY` | `change-me-in-production` | `src/chatbot/auth.py` (import) | JWT signing key. **Must be set in any deployment.** |
| `JWT_EXPIRE_MINUTES` | 10080 (7 days) | `src/chatbot/auth.py` (import) | Access-token lifetime. |
| `FALLBACK_USER_EMAIL` | `admin@studiorossi.it` | `src/chatbot/session.py` (import) | User email assumed when the frontend sends none (temporary). |
| `SESSIONS_FILE` | `<state dir>/sessions.json` | `src/chatbot/session.py` (import) | Sessions store file. |

### 3.6 Billing (Stripe)

| Name | Default | Read in | What it does |
|---|---|---|---|
| `STRIPE_SECRET_KEY` | none (required) | `src/chatbot/billing.py:get_stripe_client` (`require_stripe_env`) | Stripe API key. Missing or placeholder raises `BillingConfigError`. |
| `STRIPE_WEBHOOK_SECRET` | none (required) | `src/chatbot/billing.py:get_webhook_secret` | Stripe webhook signing secret. |
| `STRIPE_PRICE_PLUS_SINGLE_MONTHLY` | none (required for that plan) | `src/chatbot/billing.py` (`PLAN_PRICE_ENV`, `require_stripe_env`) | Price id of the plan `plus-single-monthly`. |
| `STRIPE_PRICE_PLUS_SINGLE_ANNUAL` | none (required for that plan) | `src/chatbot/billing.py` (`PLAN_PRICE_ENV`) | Price id of the plan `plus-single-annual`. |
| `STRIPE_PRICE_PLUS_MULTIUSER` | none (required for that plan) | `src/chatbot/billing.py` (`PLAN_PRICE_ENV`) | Price id of the plan `plus-multiuser`. |
| `STRIPE_TRIAL_DAYS` | 7 (minimum 0) | `src/chatbot/billing.py:get_trial_days` | Trial length. A non-integer raises `BillingConfigError`. |
| `STRIPE_MULTIUSER_MIN_SEATS` | 3 (minimum 3) | `src/chatbot/billing.py:get_multiuser_min_seats` | Minimum seats of the multi-user plan. |
| `STRIPE_AUTOMATIC_TAX_ENABLED` | false | `src/chatbot/billing.py:get_automatic_tax_enabled` (`stripe_bool_env`) | Stripe automatic tax. On for `1`/`true`/`yes`/`on`. |

### 3.7 External services, files and paths

| Name | Default | Read in | What it does |
|---|---|---|---|
| `CALC_PLATFORM_URL` | `http://localhost:8802` | `src/rag/calculation.py:PlatformClient.__init__` | Base URL of the separate calculation service. |
| `SYSTEM_TEMPLATES_CATALOG_PATH` | `<state dir>/system_templates/catalog_enriched.json` | `src/rag/document_generation.py` (import), `src/rag/template_selection.py` (import) | System templates catalog. Its folder is also the default folder of the template vectors. |
| `TEMPLATE_VECTORS_PATH` | `<catalog folder>/template_vectors.npy` | `src/rag/template_selection.py` (import) | Template embedding matrix. |
| `TEMPLATE_VECTORS_INDEX` | `<catalog folder>/template_index.json` | `src/rag/template_selection.py` (import) | Template vector index (row → template). |
| `ARTICLE_CARDS_FILE` | `<state dir>/article_cards.jsonl` | `src/rag/article_cards.py:_store` (`FILE_ENV`) | Article cards file for `ARTICLE_CARDS_ENABLED`. Re-read when it changes. |
| `ARTICLE_RELATIONS_FILE` | `""` (none: the feature does nothing) | `src/rag/article_relations.py:store` (`FILE_ENV`) | Relations file built by `scripts/maint_relations.py`. |
| `RULING_CARDS_FILES` | `""` | `src/rag/ruling_cards.py:_paths` (`FILES_ENV`) | Comma-separated JSONL ruling-card files. |
| `VOTE_POOL_IDF_FILE` | `""` (counts are computed in-process, and the vote is skipped until they are ready) | `src/rag/vote_pool.py:idf_table` (`IDF_FILE_ENV`); `scripts/diagnose_long.py:_vote_idf_file` (reads and sets it) | Precomputed IDF counts for the ruling vote. |
| `FACT_SIGNALS_TODAY` | unset | `src/rag/fact_signals.py:reply_today`, `:present` (`TODAY_ENV`) | `YYYY-MM-DD` used as the case's present when the case states none (tests, benches). Never the real today in `present`. |

### 3.8 Logging

| Name | Default | Read in | What it does |
|---|---|---|---|
| `VERBOSE_LOGGING` | `false` (only `true` turns it on) | `src/rag/verbose_logger.py` (import) | Prints the `[VERBOSE:…]` pipeline records (`vlog`). |
| `CYPHER_LOG_PATH` | `<state dir>/logs/cypher_queries.log` | `src/rag/cypher_logger.py:_log_path` | Cypher query log file. |
| `CYPHER_LOG_MAX_BYTES` | 5242880 (5 MiB) | `src/rag/cypher_logger.py:_max_bytes` | Rotation size of the Cypher log. |
| `CHATBOT_PROJECT_ROOT` | unset, which means the nearest folder holding `pyproject.toml` | `src/rag/cypher_logger.py:_project_root` | Deploy directory used by the Cypher logger. |
| `LOGLEVEL` | `INFO` | `src/preprocessing/main.py` (import) | Log level of the ingestion pipeline. |
| `THESIS_LOG_DIR` | `<state dir>/logs` | `src/rag/lawyer_method.py:thesis_log` | See section 1. |

### 3.9 Numeric caps, targets and modes

| Name | Default | Read in | What it does |
|---|---|---|---|
| `CONTEXT_BUDGET` | 32768 | `src/rag/context_budget.py:window` (read at import by `dg`, `fact_signals`, `ptw`, `src/chatbot/session.py`; per call by `document_char_limit`) | v79.19.24: the model's context in tokens. The budgets sized for the 20k-token context grow with it, 2,000 tokens of headroom kept (`context_budget.scaled`): `dg._DRAFT_INPUT_BUDGET` 25,768 (13,000 at 20k), `dg._FACTS_CHARS` and `fact_signals._CASE_CHARS` 20,512 (12,000), `dg._APPLICABILITY_MAX_CHECKED` 71 (36), `ptw.SECTION_TEXT_CHARS` 13,674 / 25,640 / 15,384 (8,000 / 15,000 / 9,000), `HISTORY_CHAR_BUDGET` 53,184 (24,000), `DOCUMENT_TEXT_CHARS` 72,949 (40,000). `20000` gives every one back as it was; a value that is no number of tokens above the headroom means the default. |
| `DOCUMENT_TEXT_CHARS` | from `CONTEXT_BUDGET` (72,949; 40,000 at 20,000) | `src/utils/document.py:document_char_limit` | Characters of an uploaded document sent to the model in one call. Set, it wins over `CONTEXT_BUDGET`. |
| `SYNTHESIS_DATA_CHARS` | 9000 | `src/rag/nodes/synthesis.py:_synthesis_data_chars` | Characters of retrieved law that the chat answer is written from. |
| `HISTORY_CHAR_BUDGET` | from `CONTEXT_BUDGET` (53,184; 24,000 at 20,000) | `src/chatbot/session.py` (import) | Characters of conversation history one answer may carry. Set, it wins over `CONTEXT_BUDGET`. |
| `MODEL_CONTEXT_TOKENS` | 32768 | `src/rag/section_fit.py:context_tokens` (`CONTEXT_ENV`) | Model context that section prompts are fitted into. Independent of `CONTEXT_BUDGET` (v79.19.24 left it alone: it was already 32,768). |
| `PLAN_CAP_MAX` | 12 | `ptw:plan_cap_max` | Substantive articles in the writer's plan under `PLAN_CAP` (minimum 1). |
| `GRADED_MAX_CHECKED` | 0 (no limit) | `dg:_graded_max_checked` | Article slots of the graded check, for an A/B. 0 or invalid means every article. |
| `GRADER_VOTE_WORKERS` | 8 | `dg:_grader_vote_workers` | Concurrent calls under `GRADER_VOTE` (minimum 1). |
| `GRADER_VOTE_TEMPERATURE` | 0 | `dg:_grader_vote_temperature` | Temperature of the `GRADER_VOTE` calls. Not read under `DETERMINISTIC_CALLS` (v79.19.24): the votes go at 0 with the seed. |
| `VOTE_POOL_MODE` | `append:6` | `src/rag/vote_pool.py:mode` (`MODE_ENV`) | How voted articles join the pool: `append:N` or `rrf:W_POOL:W_VOTE`. An invalid value falls back to the default. |
| `VOTE_POOL_K` | 60 | `src/rag/vote_pool.py:ruling_vote` (`K_ENV`) | Rulings' sections per channel in the vote. |
| `RULING_CARDS_CIVIL_SLOTS` | 3 (clamped 0-5) | `src/rag/ruling_cards.py:civil_settings` (`CIVIL_SLOTS_ENV`) | Ruling-card slots for a civil case. |
| `GROUNDED_REVIEW_POLICY` | `rewrite` | `src/rag/grounded_review.py:policy` (`POLICY_VAR`) | `rewrite` or `abstain` (an unsupported sentence is replaced by a "Non ho trovato…" line). Any other value means `rewrite`. |
| `CCNL_SECTION_ORDER` | unset (auto) | `src/rag/ccnl_path.py:group_ordered` (`ORDER_ENV`) | Forces the key used to order a CCNL's Sections (one of `ORDER_CANDIDATES`). |
| `TEMPLATE_SELECT_FLOOR` | 0.62 | `src/rag/template_selection.py` (import) | Minimum similarity for a template match. |
| `TEMPLATE_SELECT_MARGIN` | 0.10 | `src/rag/template_selection.py` (import) | Margin the best template needs over the next one. |
| `TEMPLATE_SELECT_WINDOW` | 0.05 | `src/rag/template_selection.py` (import) | Similarity window of the templates offered together. |

### 3.10 Operator-script variables

| Name | Default | Read in | What it does |
|---|---|---|---|
| `ENV_FILE` | `.env.v45` | `scripts/serve_test.sh` | Env file whose `KEY=VALUE` lines the test server exports. |
| `PY` | `venv/bin/python`, else `/opt/chatbot/venv/bin/python` | `scripts/serve_test.sh` | Python interpreter for uvicorn. |
| `HOST` | `127.0.0.1` | `scripts/serve_test.sh` | Bind address of the test server. |

`scripts/nightly_sim.py` takes `--env` (default `.env`, loaded with python-dotenv) and `--heldout-dir`, which falls back
to `HELDOUT_DIR` through `heldout.folder()`. `scripts/diagnose_long.py` takes `--env` (default `./.env`) and
`--set NAME=VALUE` (repeatable; it overrides the environment). Its module-level `FLAGS` list is only recorded in each
run's output.

---

## 4. Process notes

- `ROLE_FIT=shadow` asks the role-fit question and logs the answer, but tags nothing and adds no writer rule.
- `LLM_THINKING` is not boolean. `true` sends nothing (the model's default), the same as leaving it unset.
- `CASE_FIRST_SINGLE_SHOT=true` implies `INTERACTIVE_CASE_FIRST` (`case_first_enabled`) and opens the narrative path
  even with `INTERACTIVE_FLOW=false` (`turns_on`).

---

## 5. v77 additions

| Name | Default | Read in | What it does |
|---|---|---|---|
| `HELDOUT_DIR` | unset: `/opt/chatbot/heldout` when `/opt/chatbot` exists, else none (nothing is saved) | `src/chatbot/heldout.py:folder` (`ENV`); used by `src/chatbot/api.py` (`heldout.save`), `scripts/nightly_sim.py`, `scripts/heldout_export.py`, `scripts/heldout_score.py` | Folder of the held-out set. Every case-first answer is saved as `<date>_<id>.json`, and the lawyer's scores go in `scores.jsonl`. A failed save is logged and never touches the answer. |
| `STATE_DIR` | unset: `/opt/chatbot/state` when `/opt/chatbot` exists, else `<checkout>/state` | `src/state_paths.py:state_dir` | Runtime state folder: sessions, tenant logos, system templates, article cards and logs. Each of these keeps its own override (`SESSIONS_FILE`, `SYSTEM_TEMPLATES_CATALOG_PATH`, `ARTICLE_CARDS_FILE`, `CYPHER_LOG_PATH`, `THESIS_LOG_DIR`). |

**`VERSION` is a file, not a flag.** `src/version.py:current()` reads the first line of `<repository root>/VERSION`
(`<semver>+<git short sha>`, written by `scripts/release.sh`) once per process. Without the file it returns `unknown`.
`/api/version` returns it, every case-first answer ends with the footer `SunnitAI <version>` (since v79.12.7 while
`FOOTER_IN_BODY` is on; the reply's `version` field carries it either way), and the held-out records and the nightly
report carry it. No environment variable changes it.

---

## 5b. v78 addition

| Name | Default | Read in | What it does |
|---|---|---|---|
| `RULINGS_RECORD` | false | `src/rag/rulings.py:enabled` (`FLAG`) | The Cassazione rulings into the record (`src/rag/rulings.py`): the rulings citing each record article, with estremi parsed from the file name, ranked, a quoted «passaggio della motivazione» picked by one linking call, computed orientations, §5 rendered by the code with the fixed corpus line, the lawyer's pronunce di riferimento (`src/rag/landmark_rulings.py`). The writer cites only the registry. The thesis and objections calls receive it, and a prevailing line against a contest lowers its realismo to basso. With it on, `select:v1_case_law` (`defensive_generation._select_articles`), the REFERS_TO neighbours in a topic's articles (`topic_step.articles_split`) and `EDGE_EXPAND` stop feeding the pool. Keep it off until `scripts/rulings_parse_rate.py` has been reported and `data/ruling_sections.json` is confirmed. |

## 5c. v79.11 addition

| Name | Default | Read in | What it does |
|---|---|---|---|
| `ELEMENT_SCHEMAS` | false | `src/rag/element_schemas.py:enabled` (`FLAG`) | Element schemas (`docs/RULES.md` 11.5). An article with a usable schema (`element_schemas.for_row`: the generated line of the same raw-text hash with no blocking check, or the lawyer's reviewed one) is decomposed into the schema's elements (`issue_records._requisites`); every other article runs the text path unchanged. The record keeps its path (`rec["element_path"]`, `state["element_paths"]`, log `interactive_element_path`) and its schema (`rec["schema"]`). The schema's tipo joins the general-part gate (`issue_records.decomposed_by_gate(..., schema=)`): it never overrides the hard invariants, and only a reviewed schema gates an article out. The schema's kinds select the grading rule (`issue_records.element_rule`: the mental check, a condition's parts, a termine's date), and only ever lower a status. The admission runs in shadow only (`lawyer_method.schema_shadow`, log `lawyer_method_schema_admission`). A schema's rapporto names the institution module only when the patterns find none. The counters are neutral with it off. |
| `ARTICLE_SCHEMAS_FILE` | `data/article_schemas.jsonl` | `src/rag/element_schemas.py:schema_file` (`FILE_ENV`) | The generated schemas (`scripts/article_cards_bulk.py --schemas`), one line per article keyed (document, article), the last line of a key winning. A relative path is read from the repository root. Read at call time and re-read when it changes. Never deployed over the server's own (`scripts/deploy_exclude.txt`). |
| `ARTICLE_SCHEMAS_REVIEWED_FILE` | `data/article_schemas_reviewed.jsonl` | `src/rag/element_schemas.py:reviewed_file` (`REVIEWED_ENV`) | The lawyer's overlay (`scripts/schema_show.py --edit`, `--import-notes`), keyed by label. A reviewed schema wins over the generated one while its source hash is the article's. Tracked in git and never written by the generator. |

## 5c.1 v79.12.3 additions (no new environment variable)

No new flag either. With `ELEMENT_SCHEMAS` on, an offence's procedibilità also reads the element schema's
«procedibilita» block (`src/rag/procedural_facts.py:with_schema`). The store's own value wins a conflict unless the
schema is reviewed, or the store's d'ufficio is only the general rule and the schema reads the querela in the text's
own words. With the flag off, the procedural facts are exactly the store's.

The element schemas' checker maps the vocabulary's synonyms from `data/schema_vocabulary.json`
(`src/rag/element_schemas.py:VOCABULARY_FILE`, re-read when it changes; a missing file maps nothing). That path is fixed,
not an environment variable. The new options belong to the operator scripts:

| Option | Default | Read in | What it does |
|---|---|---|---|
| `--regen-list FILE` | none | `scripts/schema_show.py --recheck` | Writes the (doc, article) keys that still need regenerating as JSONL (`{"doc", "article", "label", "reason", "detail"}`). These are an unusable line (by its first blocking check) and a line with no blocking check read with no element, every one dropped by the repair or none written (`no_elements`, not counted as usable after). A label the lawyer reviewed is never listed. The file is written with `--dry-run` too. |
| `--only-keys FILE` | none | `scripts/article_cards_bulk.py --schemas` | Only these keys (the `--regen-list` JSONL, or `doc<TAB>article` lines), each made again (`asked`). A reviewed label is never made. |
| `--regen-prompt` | off | `scripts/article_cards_bulk.py --schemas` | Also makes again the lines whose prompt alone changed (`prompt`). Without it they are kept and counted (`prompt_kept`), so a new `SCHEMA_SYSTEM` never remakes the whole file unasked. |

v79.12.5 (79.12.3 item 7: standalone surnames after an article, rule «article») adds no flag either: it reads the role list from
`data/redaction_stoplist.json` «role_nouns» (`src/rag/rulings.py:REDACTION_STOPLIST_FILE`, a fixed path), and
`RULINGS_PARTY_NAMES=keep` still leaves every name, this one too.

v79.12.5 item 0 (the element schemas' logic pruner and vocabulary) adds no flag or option: the new synonyms and the
«ops» map are in `data/schema_vocabulary.json` (`src/rag/element_schemas.py:VOCABULARY_FILE`, a fixed path), and a
`--regen-list` key now also carries `"unknown"` (the line's values no vocabulary maps) when it has any.

v79.12.5 items 2, 6, 10 and 11 add no flag: the no-claim sections, the role rules, the counterparty's qualification
and the consumer code's scope, the scope defaults (`src/rag/topic_groups.py:GENERAL_CLAUSES` and the stage table,
`data/stage_procedure.json`), the closed list kept in §8 and the main-outside rule are unconditional (the method's parts
under `LAWYER_METHOD`, as before); the nightly's two-turn cell is a «followup» key in `tests/data/nightly_cells.json`,
and `--answers DIR` reads its second answer from `DIR/<cell id>.followup.md`.

v79.12.5 items 8 and 9 add no flag: the citation table is `data/corpus_expected.json`'s archive names
(`src/rag/corpus_laws.py:EXPECTED_FILE`, a fixed path), the 168-bis draft status stays in `data/lawyer_method.json`
«status», and the ledger and the rulings' date fixes are unconditional (`RULINGS_RECORD` still decides whether §5
prints rulings at all).

v79.12.7 items 1, 3, 4 and 5 add no flag: the jurisprudential elements, the absorbed titles, the riqualificazione's
facts and the art. 41 cap are unconditional under `LAWYER_METHOD` (penal postures only), their tables in
`data/penal_lines.json` (`src/rag/penal_lines.py:DATA_FILE`, a fixed path). With `ELEMENT_SCHEMAS` on, a reviewed
schema's element carrying a jurisprudential element is used as is (tagged, never copied); off, the note
(`article_notes`) and the kept ruling passages (`RULINGS_RECORD`) feed it.

v79.12.7 items 2 and 6 add no flag: the attenuanti from the facts (`data/penal_lines.json`
«circumstance_triggers», «bilanciamento», «exclusion_patterns») and the riti's printed computation
(`data/lawyer_method.json` «riti_alternativi»: «computation», «computed_line», «possible_line») are unconditional under
`LAWYER_METHOD` (the imputato before the sentence, penal postures only, where the riti were already printed).

v79.12.7 item 7 adds no flag: the text residue's tables are `data/text_hygiene.json` (`src/rag/text_hygiene.py:
DATA_FILE`, a fixed path) -- the stance marks, the draft-status wording, the procedural acts, the cenni's rule verbs
and thresholds, the date forms --, and its checks are unconditional: the answers block's and the cenni's under
`LAWYER_METHOD` (compose), the procedural acts' certainty in every record (`issue_records.certainty`), the last pass
over every case-first answer (`interactive_flow.text_residue`). Item 8 adds `FOOTER_IN_BODY` (section 1).

v79.12.7's review fixes add no flag: the new tables (`data/penal_lines.json` «denial_patterns», «not_by_offender_patterns»,
the riqualificazione's and the art. 41 triggers' negation patterns, «step_exclude_patterns», «rite_prose»;
`data/text_hygiene.json` «procedural_act_modals», «code_context_patterns», «cenni_absolutes») are read by the same
unconditional checks as above.

## 5d. v79.10 addition (addendum A5)

| Name | Default | Read in | What it does |
|---|---|---|---|
| `FAMILY_GATE_SHADOW_GRADE` | false | `src/rag/interactive_flow.py:family_shadow_grade` (`FAMILY_SHADOW_GRADE_FLAG`) | The family gate's alarm (`docs/RULES.md` 11.6). After round 1's grading, the retrieval rows the family gate dropped (distinct articles, at most 40, by retrieval order) are graded by the same grader in their own isolated call, and the result is only recorded: `state["family_gate"]["dropped_graded"]` {doc: {graded_relevant, articles}}; nothing else reads it. Off: a proxy count, never graded ({doc: {dropped_articles, articles, proxy: true}}, «stima (non graduati)»). `scripts/nightly_sim.py` sets it to true for its run (`--no-family-shadow-grade` skips it). It costs one more grading call per case when a document was dropped, so leave it off on the live copy. |

## 5e. v79.13.0 addition

| Name | Default | Read in | What it does |
|---|---|---|---|
| `APPLICABILITY_FIT` | false | `src/rag/applicability.py:enabled` (`FLAG`) | The applicability judgment (`docs/RULES.md` 11.12). For every admitted candidate norm the model judges whether the provision governs the case's facts (fit si / no / dipende, a perché quoting the article and naming fact ids, a condizione for dipende, an ambito), in batches of at most 8 per call (`data/applicability.json` «batch_size»), up to 4 at once («concurrency»), thinking off, temperature 0, within a 20 s budget («deadline_s»); the code verifies every word of each judgment against the article's text, the facts and the reviewed note before it has any effect -- an unverified judgment leaves the norm on its current path. Runs once per answer in `src/rag/interactive_flow.py:_write_answer` (`applicability_fit`, through `decompose_records`' `fit` hook: after the family gate and the cap, before the decomposition; the multi-client and follow-up answers too). Effects: «no» removes the norm from the records, the topics, the candidates and §4 (`state["fit_removed"]`, read as dead by every later step and answer; a last pass drops any sentence still citing it; put back and judged again when the user later names it or the facts change), unless the user names it or the text charges it (its special-law alias too) -- then kept and printed as the defence's contest (the prose answer too); «dipende» keeps it, its touched elements «da provare» whatever any later grading says, the condizione in §10 as the user's question. Off: nothing runs, the output is 79.12.7's; turned off after an answer that ran it, its effects are undone (`interactive_flow.fit_clear`) and never read. One more model call per 8 candidates, the step capped at 20 s from its start. `scripts/nightly_sim.py` sets it to true for its cells (`--no-applicability-fit` skips it). v79.15.0 (item 3, not behind a new flag): the judgment is verified by ids, the string matcher removed -- the article goes as its numbered periods (A<art>.<n>), a «si» cites them («cita_norma»), a «no» and a «dipende» cite the facts («cita_fatti», S-ids; a system assumption is no fact); a missing or unknown id leaves the norm on its path (`fit_unverified_ids`); a «no» never removes the verified frame's addebito/domanda article nor a user-named one (`fit_protected_kept`). |

## 5f. v79.14.0 addition

| Name | Default | Read in | What it does |
|---|---|---|---|
| `CASE_FRAME` | false | `src/rag/case_frame.py:enabled` (`FLAG`) | The case frame (`docs/RULES.md` 11.13). One model call at the top of the pipeline reads the case frame from the request's full text -- parti (nome, ruolo_nel_fatto, lato cliente / controparte / terzo / autorità), cliente, ruolo, rito, stadio (each with a quoted perché), addebito_o_domanda (articolo or null, descrizione, frase), istituto, quesiti --, thinking off, temperature 0, a JSON reply, within 15 s (`data/case_frame.json` «deadline_s»); the code verifies every field against the text with the 79.13 fit checker's quote match (`applicability.passage_at`) before it counts: a field that fails is dropped (`frame_unverified.<field>`) and intake's and posture's rules fill it (`frame_fallback.<field>`); a cliente or a ruolo with no quote is never accepted, a party listed as controparte is never the client, a penal rito's charge article is a penal provision or is dropped (`charge_rito_dropped`). The verified frame is bound across the pipeline -- intake's rito, role, stage, client and questions (confidence `frame`), intake.resolve, posture.of, posture.choose_charge, the stated / settled / multiple clients, the first read's client and institution, the method's header and thesis call --: a later step that disagrees is logged `frame_conflict` with its name and loses; a verified «sconosciuto» role prints the honesty line. Counters on the delivered answer: `frame_conflict`, `role_flip`, `charge_rito_mismatch` (each must be 0), `frame_conflict_attempts`. A failed call, a reply that is no JSON object or a call over 15 s leaves every field to the rules (`frame_failed`), never a crash. With `APPLICABILITY_FIT` also on, the verified frame (`state["case_frame"]`) goes to the fit judgment as context (`case_frame.fit_context`, `interactive_flow.applicability_fit`). No call for a request no case pipeline reads (a plain question with no facts: `intake._frame_wanted`). Off: nothing runs, the output is 79.13.0's. Not `CASE_FRAME_ENABLED` (the older frame of `dg._case_frame`, another path). `scripts/nightly_sim.py` sets it to true for its cells (`--no-case-frame` skips it) and prints the frame per cell; `scripts/frame_timing.py` times the call. |

## 5g. v79.15.0 addition

| Name | Default | Read in | What it does |
|---|---|---|---|
| `ANALYSIS_STEP` | false | `src/rag/analysis_step.py:enabled` (`FLAG`) | The verified analysis step (`docs/RULES.md` 11.17). One model call between the case frame and rendering (thinking off, temperature 0, a JSON reply, within 40 s for the whole step, `data/analysis_step.json` «deadline_s») decides the leading and the subordinate line and every schema element's esito (provato / contestato / da_provare / escluso), each claim citing ids the code verifies: the case's sentences S1..Sn (the system's assumptions never sent) and the fitted norms' numbered periods A<art>.<n> (`applicability.article_ids`, the fit's own numbering). An unknown id voids its claim; an element not verbatim is dropped; «provato» resting only on a non-client party's or an authority's assertion becomes «contestato» with the party; «escluso» needs an S-id; a line on a remedy / general-part article (`data/remedy_articles.json`; 2043 c.c. only on a contractual frame) or missing the frame's verified addebito/domanda article is re-asked once (at most two calls), then «da determinare» or the frame's article with every element «da_provare»; a law statement with no verifying A-id of the article it names, or not grounded in the periods it cites, is dropped; «provato» downgraded whenever any asserting phrase of a cited sentence is another party's or an authority's, even beside the client's own words. A failed, late or non-JSON call: nothing from the step. `analysis_step.run(state)` computes, returns and logs («analysis_step»: prompt_hash, status, seconds, calls, counters, the verified lines); the flow runs it once per answer after `applicability_fit` (`interactive_flow.analysis_step_run`) and, under `LAWYER_METHOD`, §1, §4's element tables (the Esito column), §6, §9, every «x su y» count and the answers' line come from the verified analysis only (remedy / general-part articles named in §4 under the line, no table, no count; an undetermined line printed «da determinare (linea non verificata)»; a Q&A or §4 sentence stating what a norm provides with no verified affermazione_di_diritto removed: `qa_sentences_dropped`, `norms_sentences_dropped`); the old engine still runs, logged «legacy_plan» and compared (`legacy_disagrees_line`, `legacy_disagrees_esito`), never rendered -- its no-claim verdict writes no section either. Off: `run` returns status «off», nothing is read or called, the output is 79.14.3's (with the fit by ids, 79.15.0 item 3, which is not behind this flag). We set it true in `.env.v45`. |

## 5h. v79.19.0 additions (a branch from v79.15.3; no new environment variable)

Frame correctness only -- what fixes reading errors; nothing that removes content. Behind the flags above (`CASE_FRAME`, `APPLICABILITY_FIT`, `ANALYSIS_STEP`, `LAWYER_METHOD`); nothing of 79.16-79.18 (no gate, no filter, no sentence-removal rule).

| Item | Where | What it does |
|---|---|---|
| 1. no copyable example in any prompt | `data/case_frame.json`, `data/analysis_step.json`, `data/applicability.json` prompts; the prompt constants of `src/rag/plan_then_write.py`, `defensive_generation.py`, `prompts.py`, `fact_signals.py`, `fact_issues.py`, `case_read.py`, `role_fit.py`, `ccnl_path.py`, `anchored_writing.py`, `grounded_review.py`, `element_schemas.py`, `nodes/retrieval.py`, `nodes/synthesis.py`, `document_generation.py`, `src/chatbot/api.py` | Every literal article, code, party name, date, amount or JSON sample value a prompt used as an example is a placeholder («art. <numero> <codice>», «<parte>», «<data>», «<id elemento>») or gone; the writer rules of the servitù case say each rule by its institution, never by an article number. `tests/test_v79_19_0_prompts.py` scans every prompt string (data keys that say prompt; source constants that say prompt and every `SystemMessage` / `HumanMessage` content) and fails on `\d{1,4}(-\w+)? c.(c|p|p.c|p.p|p.a).`, `art. <n>` or an `A<n><code>:E<n>` sample outside a placeholder. Two deliberate exceptions, listed in the test: `data/lawyer_method.json`'s own sections (the lawyer's method text, verbatim from `docs/lawyer/metodo.md`, kept in sync by `tests/test_v70`) and the document templates' drafting specs (`document_generation._*_system`: the governing norm of the act to draft is its content). |
| 2. one source of truth for the frame | `case_frame.settle` / `settle_posture` / `apply_fit` / `held`, `interactive_flow.hold_frame` (settle), the posture (settle_posture), `applicability_fit` (apply_fit), `lawyer_method.charge_view`, `intake._refine_frame_role` | After the read and its correction passes the corrected frame is written once to `state["frame"]` (`SETTLED`); `held` returns it first, so every consumer (the binding, the line choice, the decomposition, the charge rule, the rites, the procedibilità, §8, the writer) reads the same values. Corrections: at reading, the reply's article number against the article the charge sentence itself cites (the text's stands: «corretto_da»); the rules' finer role word; a penal posture refusing a non-penal article (once, `charge_rito_dropped`); the judgment settling a disputed article (item 5). Each `{field, old, new, why, step}`, logged `frame_correction`, counted `frame_corrections_applied` (audit, with the list in `frame_audit.corrections`). |
| 3. several charges / claims | `case_frame._verify_addebito` (a list of 1..`MAX_PRETESE` = 3), `charges`, `alternative_charges`; `posture.choose_charge` (the others charged, in `order`), `interactive_flow.decompose_records` (`DECOMPOSE_WHY["frame_alternative"]`: their own records, so their own §4 schede), `lawyer_method.charge_view` («alternatives») | The frame returns a list; each quoted and verified on its own; the first is `addebito_o_domanda` (the principale line), all are `addebiti`; counter `frame_pretese_count`. |
| 4. a deduced side | `data/case_frame.json` prompt («fonte»: testo / dedotto, `deduced_words`), `case_frame.role_deduced`, `interactive_flow.settle_framed` / `deduced_client_line`, `interaction_copy.CLIENT_DEDUCED` | When the text does not state the client's side but the facts allow it, the frame marks the role «dedotto» (`frame_role_deduced`) and the banner prints «Il parere è impostato per <parte>, dedotto dai fatti: dimmi se assisti un'altra parte» -- no stop, no question; the rules' derived role (no frame) says the same sentence. |
| 5. the user's article against the facts | `data/case_frame.json` prompt («articolo_dai_fatti»), `case_frame._verify_one_addebito` («articolo_fatti», «disputed»), `disputed`, `apply_fit`; `interactive_flow.fit_protected` (a disputed charge unprotected), `decompose_records` (the facts' article decomposed too) | When the text names an article and the frame's reading of the facts points to another, both go to the fit; the judgment decides (the text's «no» and the facts' «si» / «dipende»: the facts' article is the charge, a correction; else the text's stands and the facts' one is an alternative line); never picked by its number alone. Counter `frame_article_disputed`. |
| 6. «da determinare» only with no fitted article | `analysis_step.fitted_fallback` / `fit_verdicts` (the norms' «fit» tier from the judgment: si, dipende, unjudged), `finish` (after the rubrica fallback), `view` (the step not run or failed), `FIT_LINE` («norma_applicabile», printed «art. X — <rubrica>: elementi da provare (norma applicabile ai fatti, linea non verificata)»); `lawyer_method.corpus_line` | The best-tier fitted article leads with its elements da provare (`analysis_line_fallback_fit`); «da determinare» only when no fitted norm exists. The honesty line («Il corpus non contiene ancora informazioni sufficienti su …») prints only when the retrieval returned nothing for the pretesa (no printed record: `ctx["corpus_line_skipped"]` otherwise). |

## 5i. v79.19.1 additions (branch v79.19; one new environment variable, `GATES_DEMOTE`)

Antonelo's review of 26 Nov. Items 0-5 change no flag; item 6 adds `GATES_DEMOTE`.

| Name | Default | Read in | What it does |
|---|---|---|---|
| `GATES_DEMOTE` | false | `src/rag/interactive_flow.py:gates_demote` (`GATES_DEMOTE_FLAG`) | Item 6a: the retrieval gates demote, never drop. An article the matter gate (`topic_groups.matter_gate`), the Capo-scope gate (`code_scope_gate`), the general-part gate (`cenni.general_part_gate`), the grade cap (`grade_cap`, the grade funnel) or the posture (a first-read hypothesis the certain event refuses, in `decompose_records`) would drop is kept with a demotion mark (`_demoted`: the gates' names) and ranked after every undemoted row (`_rank_of`); it still goes to grading and to the applicability fit, whose verified «no» is the only removal. The family alarm's articles (the family gate's dropped documents the shadow grading found relevant) come back as demoted candidates with their shadow grade (`readmit_alarm_rows`; a proxy alarm, with no grade, re-admits nothing). Counters `gate_demoted_by[name]` (and their sum `gate_demoted`) in `case_counters`; each demotion logged `interactive_gate_demoted`. Off: 79.19.0's gates, every drop as before. We set it true in `.env.v45`. |

| Item | Where | What it does |
|---|---|---|
| 0. the deploy hazard | `scripts/deploy.sh`, `scripts/promote.sh`, `scripts/deploy_exclude.txt` | A target whose `data/` is a symlink is refused (exit 1, nothing synced, nothing snapshotted): `deploy.sh` checks `/root/v38/data` over ssh before the first rsync, `promote.sh` checks both `/root/v38/data` and `/opt/chatbot/data` before the snapshot. The server's own `scripts/replay_cases.py` (never in this repository) is on the exclude list: `scripts/` is mirrored with `--delete`, and the 79.19.0 deploy removed it (restored from the 79.18.5 snapshot). |
| 1. the frame's article from memory | `case_frame._verify_one_addebito` («ipotesi», «da_fatti»), `settle` («label_ipotesi»), `alternative_charges`, `apply_fit`, `settle_posture`, `hypotheses`; `analysis_step.make_input` («charge» the text's article only; «charge_hypothesis»), `finish`, `fitted_fallback(skip)`, `line_text` (`LABEL_FRAME_SUB`) | An article the frame reads from the facts alone (`articolo_dai_fatti` with no article in the text) is a hypothesis, never the verified charge: it goes to the fit as a candidate (an alternative charge) and becomes the charge only on a verified «si» / «dipende» (a correction "" -> the article, `frame_hypothesis_confirmed`); anything else drops it (`frame_hypothesis_dropped`). In the analysis step the frame-charge rule (`SKIP_FRAME_CHARGE`: the frame's article leads unverified when the model leaves it out) applies to a charge the text names, with no verified line at all; a charge the step rejected as a line never leads (`SKIP_FRAME_CHARGE_REJECTED`; the fitted fallback skips it while another fitted norm exists), and when a verified line exists it leads, the text's charge becoming the subordinate «art. X (addebito del quadro, elementi da provare)» -- so «linea non verificata» prints only when no verified line exists. Counter `analysis_frame_charge_overridden`. |
| 2. the analysis step's timeout | `analysis_step.call_once` / `_default_call` / `_invoke` (`_PARTIAL`), `deadline_for`, `block_sizes`, `_norm_block(elements_only)`; `data/analysis_step.json` («deadline_per_article_s» 1, «deadline_max_s» 60, «max_block_chars» 24000, labels «periods_omitted»); `verbose_logger.FULL_KEYS` | A timed-out call's entry in the calls log (`state["analysis_step"]["calls"]`, the `analysis_step` event) carries «prompt» (the messages) and «partial_reply» (the call streams; what had come back), the event `analysis_step_timeout` prints both in full and a reply landing late is logged `analysis_step_late_reply`. The deadline is 40 s + 1 s per fitted norm, at most 60 s. The article block over «max_block_chars» (the 79.15.3 bound: four articles at the 6 000-character per-article cap -- this branch adds the alternative lines' schede) is sent with every norm's elements only, its periods omitted (`analysis_block_reduced`; both sizes logged «block»). |
| 3. empty objections | `lawyer_method.compose` (`objections_fallback_legacy`) | With the verified analysis carrying no objection and the model writing none, §7 takes 79.15.3's objections path (the code's: the record's `objections_fallback` and `thesis_objections`), never the «Il materiale non indica obiezioni» line. Counter `objections_fallback_legacy` (`analysis_step.RENDER_COUNTERS`). |
| 4. the correction label | `case_frame.parse_article` / `code_or_law` (`_LAW_RE`) | «rest» ends at the code (`_LEAD_CODE_RE`) or the law's kind, number and year (`_LAW_RE`): «1218 c.c. inadempimento del contratto» -> «1218 c.c.», «73 d.P.R. 309/1990 detenzione» -> «73 d.P.R. 309/1990»; the correction event logs the clean label. |
| 5. the grading prompt | `defensive_generation._GRADED_SYSTEM` / `_graded_system` / `_graded_reply` (`_GRADED_VOTO_SENTENCE`, `_first_key`) | The graded format names its keys in full («voto», «questione», «perche»; «a» the id echoed back) and says «"voto" è un numero intero da 0 a 3.»; the parser reads the new keys first and the old («g», «q», «r») still. No other prompt change. |
| 6b. every fitted record printed | `lawyer_method.fit_accepted` / `unprinted_records` / `_names_article` (`UNPRINTED_HEAD`), `compose` | Every article the fit accepted («si» / «dipende») that is a record at the end is printed: in §4 with its scheda, or at least in «Norme» under «Altre norme applicabili ai fatti» with one line; `records_unprinted` counts what is still absent (must be 0; logged `records_unprinted`). |
| 6c. the rulings printed | `lawyer_method.rulings_printed`, `compose` | No filter of 79.16-79.18 on this branch; §5 prints every printed article's rulings as 79.15.3 did. Counter `rulings_printed` per answer (`RENDER_COUNTERS`), for the harness row. |

## 5j. v79.19.2 additions (branch v79.19; no new environment variable)

Antonelo's review of 79.19.1, rows 67-74. `GATES_DEMOTE` unchanged (off by default); no gate changes.

| Item | Where | What it does |
|---|---|---|
| 1. row 74 | `defensive_generation._graded_reply` | The graded reply's reason is read from «perce» too (after «perche» / «perché», before «r» / «reason»). |
| 2. row 67 | `case_frame._verify_one_addebito`, `cited_anywhere` | When the charge sentence cites no article, the case text is searched for «art. N» (the `_cited_code` pattern, with the same code or with none); the reply's article not found there is read from memory and goes the hypothesis path (`ipotesi`, `da_fatti`; counter `frame_article_uncited`): a fit candidate, the charge only on a verified «si» / «dipende». A text-named article is unchanged. |
| 3. rows 68, 72 | `posture.choose_charge`, `procedural_article` | The frame's bound charge replaces a `read_hypothesis` or `rubrica_match` result as before, but never a `user_article` result unless the frame's article is itself among the user's or the named ones (logged `interactive_charge_frame_not_over_user`). `by_name` never yields a procedure article (c.p.p., c.p.c., c.p.a.) as the charge or the exposure. |
| 4. row 71 | `interactive_flow.STEP_ASIDE_REASONS` / `method_aside_record` / `step_aside_answer`, `write_answer` | `interactive_step_aside_answer` logs `reason=` from a closed vocabulary (`no_action`, `placeholder`; `lawyer_method_refused` carries the same word); what the method computed before stepping aside -- per client its records' status counts, its charge, its candidate lines, the plan's main line, the no-action sentence -- is saved in `state["method_aside"]` and logged `lawyer_method_aside`. No rule change. |
| 5. row 70 | (no code change) | The fit's candidates are the records not dropped plus the decomposition's wanted set (the charge, the frame's alternatives, intake's and the text's charges, the first read's claim or hypotheses, the alternatives, the user's articles, the defence routes, the ranked top), minus the dead keys (abrogated or misaligned rows, an earlier answer's `fit_removed`); `applicability.judge` then skips a norm whose row has no `plain_text` («testo dell'articolo mancante», `fit_skipped`) and leaves unjudged a batch not back by `deadline_s` (`fit_timeouts`). A graded, decomposable row that is in no topic and in none of those sets is not a record and never reaches the fit. |

## 5k. v79.19.3, Part A additions (branch v79.19; no new environment variable)

Antonelo's strategy review of 79.19.2 (26 Nov), rows 76 and 77. `GATES_DEMOTE` unchanged (off); `choose_charge`, the fit, the grading prompt, the analysis step's line order and 79.19.2's hypothesis path untouched.

| Item | Where | What it does |
|---|---|---|
| 1. row 76 | `interactive_flow.STEP_ASIDE_REASONS`, `step_aside_reason`, `step_aside_at`, `read_source`, `decompose_records`, `step_aside_answer`, `_write_answer` | Logging only. The vocabulary gains `unread` and `undecomposed` (the decomposition's own step-aside paths, `lawyer_method.NOT_APPLIED_WHY`); at both sites `decompose_records` now sets `method_refused_reason`, `method_refused_article` and `method_refused_why` -- the rule the candidate came by: `case_frame` (the frame's bound charge), `user_article` (intake's or the text's charge sentences), `read_hypothesis` with the hypothesis's line and element scores `{label: [provato, non risulta, elements]}` (`posture.element_score`, the numbers `choose_charge` ranks by; `choose_charge` has not run yet at that point). `lawyer_method_aside` fires there too (no client computed yet: `clients` empty) and, on the refusal branch, carries the article and rule of `state["charge"]`. `interactive_step_aside_answer` logs `reason`, `article`, `why`; a missing or unknown reason is `unknown`, never the placeholder. The four keys and `method_aside` are reset at each answer. |
| 2. row 77, fix 1 | `interactive_flow.code_scope` (`held`), the retrieval chain before the gate (`held_scope`), `topic_groups.code_scope_gate` (`held`) | The labels `cap_anchors` computes (a row the similar rulings voted, `_vote`; a map hypothesis, `_map`; `MIN_RULINGS` or more similar rulings applying it, `_vote_stats`; the live rule anchors' own sections) pass the Capo-scope gate like a rule's anchor: kept, never widening the scope (`kept_by` «indicata dalle sentenze simili», the gate's log `anchors_held`). The three tags are attached in `defensive_generation._select_articles_fusion` on the fetched candidate rows, which the flow receives as `picked["article_rows"]` before any gate runs, so the labels are computed at the gate, not moved. |
| 3. row 77, fix 2 | `source_tiers.confirmed_hypotheses` (`graded`, `MAP_HYPOTHESES_GRADED` = 15), `defensive_generation._select_articles_fusion` | A third way in for the map's hypotheses (`HYBRID_NARRATIVE_ENABLED`): the first `MAP_HYPOTHESES_GRADED` of them -- the ones `hybrid_map` logs, best first -- are candidates whether or not a query channel found them (`why["map"]`). They join `map_rulings`: appended after the cap, fetched, tagged `_map` (so `cap_anchors` holds them inside the grade cap and, with fix 1, the scope gate keeps them). Grading only: the grade and the fit decide whether they are printed. Logged per case `map_hypotheses_added` {count, articles}. |
| 4. row 77, fix 3 | `topic_groups.code_scope_gate` | Count only. When the case's units are empty after `units.discard(None)`, the gate's log carries `units_empty`: the number of rows with a unit it drops for it (none in scope, in `pass_only`, in `held` or in the defaults). What it does is unchanged. |

## 5l. v79.19.4, Part B additions (branch v79.19; no new environment variable)

Antonelo's civil_six_lines (26 Nov): three record rules after grading, general for every matter type. `choose_charge`, the fit, the grading prompt, the grade cap, the scope gate, `GATES_DEMOTE` (off) and 79.19.3's logging untouched.

| Rule | Where | What it does |
|---|---|---|
| 1. a contradicted alternative does not demote | `issue_records.demote_contradicted`, `alternative_commi` / `alternative_open` / `alternative_satisfied` / `sibling_hit`, `_requisites` (`alt_commi`, `alternatives`), `distinctive`, `seed`, `unmet_in_anchor`, `element_status` | The alternatives of an element are its own branches (`rule_quote.branches`: «o», «od», «ovvero», «oppure», «in alternativa») or the requisites of the paragraph's alternative comma (a selected comma opening on «In alternativa», «Ovvero», «Oppure», «O,» and the one selected before it: `alternative_commi`). The article is demoted (grade 1, `DEMOTED_CONTRADICTED`) only when every alternative is contradicted by a sure sentence; one contradicted while another holds: the grade kept, the alternative marked on the row (`_alternative_contradicted`) and on the record's requisite (`contraddetta`, by `seed`), logged in `interactive_distinctive_link.alternative_contradicted` {article, alternative, contradicted, open, kept}. A contradiction attributable to no branch is of the whole element and demotes as before (v60m); a conjunctive element as before. On the record: an excluded requisite whose alternative comma has a requisite not excluded is never unmet (`unmet_in_anchor`: the verdict stays «da provare»); a «da provare» requisite whose alternative comma holds a «provato» one is «non pertinente» (`element_status`), so it is never listed as a missing fact of a line built on the other alternative (row 80). What the splitter cannot tell: in `rule_quote.requisites` a condition that ends on «, o» / «, e» before the next connector («quando X, o quando Y», «quando X e quando Y») is dropped as dangling (`_DANGLING_RE`), so both come out as Y alone -- no alternative and no conjunct is left to pair; an option inside the main clause («a sua scelta la risoluzione ovvero la riduzione del prezzo») is no condition and yields no requisite at all. |
| 2. a live record graded 2+ is a line or is rejected with a reason | `analysis_step.account_records`, `inputs` (`graded`, `aliases`), `analyse`, `RECORD_REJECT_REASONS`, counter `analysis_silent_records` | After the step, every live record (not dropped) graded 2 or more that is not a line (same_article) and not already rejected by the verifier is appended to «rejected» as {kind: record, articolo, why, grade, rank} with a reason from the closed list: `not_in_block` (no norm was built for it), `block_full` (reserved: the block never drops a norm, `block_sizes` trims text only), `below_cut` (in the block, not among the step's two lines), `duplicate_of:<label>` (an alias of a line's article, `charge_aliases`), `step_silent` (the catch-all: the step gave no lines -- failed, timed out, no input). `analysis_silent_records` counts the last; the `analysis_step` event carries `silent_records` and `records_accounted`. Bookkeeping only: the step's line selection and order unchanged. On the five synthetic fixtures every entry is `below_cut` (the block holds every live record; the step's two lines are the cut). |
| 3. only the settled charge may stop the method | `interactive_flow.CHARGE_STOPS_METHOD`, `decisive_failed`, `step_aside_if_no_line`, `decompose_records`, `_write_answer`; `case_frame.drop_hypothesis` | A decisive candidate unread or undecomposed makes the method step aside (79.19.3's `step_aside_at`) only when it came by `choose_charge`'s own rules (`user_article`, `rubrica_match`). A `read_hypothesis` or `case_frame` candidate is dropped instead: the frame's matching hypothesis «scartata», counter `frame_hypothesis_dropped`, event `frame_hypothesis_dropped` {ipotesi, reason: unread / undecomposed, rule} (row 83's missing outcome event), `interactive_decisive_candidate_dropped`; the method runs on the remaining verified lines. After the analysis step, with a dropped candidate and no verified line (`analysis_step.has_verified_line`), the method steps aside as before with that candidate's reason (`interactive_step_aside_no_line`). `state["method_dropped"]` reset per answer. |

## 5m. v79.19.5 additions (branch v79.19; no new environment variable)

Antonelo's four_complaints (rows 90-94) and v79193 (rows 85, 87) of 27 Nov: the page argues one thesis, knows its side, answers the questions; two labelling rules for an accused. The step's line selection and order, `choose_charge` beyond item 7, the fit, the grade cap, the scope gate, the general-part gate, `GATES_DEMOTE` (off) and the 79.19.3 / 79.19.4 rules untouched.

| Item | Where | What it does |
|---|---|---|
| 1. row 91, the side from the posture | `analysis_step.client_side` (`client_roles`), `make_input`, `code_tesi`, `counterparty_name`; data `rendering.tesi.difesa_civile`, `controparte_default` | When the frame verifies no `ruolo` and no side word on the client party, the same two lists (`claimant.roles`, `claimant.defendant_roles`) read the posture's role words (`interactive_flow.client_roles`: intake, posture, the parties' words for the client); `side_why` «client_roles: <word>». `neutro` only when the frame and the role words are both empty (or hold both sides). The difesa «da provare» / «contestato» template «L'accusa deve provare …» prints only when the rito is penal (`penal_frame`); a civil or labour defence prints «Spetta a {controparte} provare …», the counterparty the first verified party with lato «controparte», else «la controparte». |
| 2. row 92, §7 for the line §1 prints | `lawyer_method.step_selection`, `objections_plan`, `objections_material` / `records_block` (`verdicts`), `thesis_objections` (`known`), `step_sols_with_excluded`, `compose` (the 79.19.1 fallback) | With the verified step ok and a verified line, the objections call's LINEA PRINCIPALE and SUBORDINATA are the step's lines as §1 prints them (`analysis_step.objection_lines`: for an accused with the first line's element proven, item 4's «Linea difensiva», else the qualification / pena line), each a thesis with «contesta» (the line article's elements the step holds contestato / da provare / escluso) and «poggia_su» (provato); the SCHEDE print the step's verdicts for the lines' articles in place of the record's esiti, and the reply binding (`bind_replies`) reads the same statuses, so «non negare un elemento integrato» works on the step's esiti. The old selection keeps only the TESI ESCLUSE, a barred thesis naming a step line's article left out. The 79.19.1 fallback (`thesis_objections`) argues the step's line too. `lawyer_method_objections.thesis_source`: `step` / `legacy` (the step not run, not ok or with no verified line: unchanged). |
| 3. row 93, the request read as questions | `intake.questions`, `_ASK_PHRASE_RE`, `_TASK_HEAD_RE` (`_TASK_PREMISE`, `_TASK_IMPERSONAL`), `task_question` (`_asks`, `_DRAFT_RE`, `_TASK_GERUND_RE`), `split_points`; `case_frame.question_units` reads the same | The forms added: the first person's other verbs («vorrei / desidero / intendo capire, comprendere, conoscere, verificare»); the third person («Tizio chiede quali …», «intende sapere …», «desidera sapere …», «si rivolge al legale per sapere …»); the impersonal task («si illustrino», «si espongano», «si delinei», «si indichino», «si valuti»: «si» and the subjunctive, never the indicative «si indica» of a narrative); a task verb after a premise or an inserted clause («Il candidato, letta …, illustri …»; «Letta …, il candidato illustri …»: an absolute or participle opener up to its comma); a gerund («soffermandosi su», «indicando», «precisando») only when the sentence itself asks (a «?», «parere», «il candidato», a drafting verb, an asking phrase or a task head), never on a narrative sentence. A request listing its points («a chi rivolgermi, in che tempi e con quali costi»), every point opening on an interrogative, is one question per point; the whole sentence stays a question unit of the frame too. Antonelo's eleven probes read «yes», the gerund of a narrative «no» (tests/test_v79_19_5.py). |
| 4. row 90, the labels of an accused | `analysis_step.defence_relabel`, `objection_lines`, `_lines`, `line_text` / `solutions_text` (`FIXED_LINE`), `view`; data `rendering.difesa` | Labelling only. With side «difesa» and the first line verified with its element in play «provato», that line is printed under «Tesi dell'accusa» («l'elemento «X» risulta provato da …», `tesi_fatti` kept by `code_tesi`); «Linea difensiva» heads the first verified line whose element in play is contestato / da_provare / escluso (the subordinate); none: the one fixed sentence «Nessun elemento della contestazione è contestabile sui fatti dati; la difesa si gioca sulla qualificazione e sulla pena», then the subordinate line under «Linea subordinata». §1, §6 and §9 use the same labels; §7 (item 2) argues the «Linea difensiva», else the qualification / pena line. Which lines exist and their order unchanged; a claimant's or an open-element rendering unchanged. Logged once per answer: `analysis_defence_relabel` {line, element, esito, difesa, nessun_elemento}. |
| 5. row 94(a), the general-part defences the facts raise | `analysis_step.general_part_section`, `general_part_text`, `inputs` (`graded`: rubrica, live elements), `view`, `solutions_text`; data `rendering.parte_generale` | Print only: no gate, no retrieval, no grading touched. After the lines (§6), «Difese di parte generale che i fatti sollevano»: for a defence side every live record graded 2 or more, no line, whose article is a c.p. article of the remedy / general-part set (`remedy_articles.json`) or one of 41 (co. 2), 52, 55, 56, 62, 62-bis c.p., rendered as records print elsewhere («art. X — rubrica: «elemento» (esito); …», the record's live elements with their esito), never as a line. For a claimant in contract (the frame contractual) with no claim article as a verified line, the same section «Rimedi applicabili» for 1218, 1223, 1453, 1455, 1458 c.c. records graded 2 or more. An empty section is not printed. Logged once: `analysis_general_part_section` {count, articles, title}. On the synthetic penal fixture with no article number, 62-bis c.p. (grade 3) now prints there. |
| 6. row 85, the matter gate honours the held labels | `topic_groups.matter_gate` (`held`), `interactive_flow` (the call at the matter gate) | `held_scope` (the labels `cap_anchors` holds, 79.19.3) reaches the matter gate as a separate argument with the scope gate's meaning: a held label is never dropped and does not add its matter to the case's matters (through `keep` the whole matter would come in). `interactive_matter_gate.held` lists the held labels the gate would otherwise have dropped. |
| 7. row 87, an offence named in words | `posture.charged_by_name` (`charge_phrase`, `phrase_stems`, `stem_found`, `stem_match`), `italian_stem.stem_word` (the template picker's stemmer, moved to a module with no model import; `document_generation._stem_word` is an alias) | When no rubrica's stems are all in the charge sentence (the 63 rule), the phrase after the charge wording (up to punctuation or a citation, at most 8 words, «il reato di» dropped) is matched by stems: two content stems at least (a one-stem phrase is a generic word alone and never fires), every one found in ONE record's rubrica -- the head by an equal stem, the others by an equal stem or a derivative of the same root (both six letters or more sharing their first four: «famigli» / «familiar», since the stemmer alone cannot pair «famiglia» and «familiari»); two records matching: none. No hand table. Logged `interactive_charge_by_name` {stem_match: [{phrase, article}]}. «maltrattamenti in famiglia» → «Maltrattamenti contro familiari e conviventi»; «lesioni» alone → nothing. |

## 5n. v79.19.6 additions (branch v79.19; data only, no new environment variable)

The 21 special-law documents ingested in the be2 graph on 27 Nov 2026 registered in the families. Nothing in the code changed.

| File | What changed |
|---|---|
| `data/corpus_expected.json` | Every one of the 21 documents mapped to its law by its exact archive name (`archive_names`), with number, year and aliases by common name and by number: L. 604/1966, L. 300/1970, d.lgs. 23/2015, d.lgs. 81/2015, L. 108/1990, L. 223/1991, d.lgs. 165/2001 (lavoro; the T.U. pubblico impiego also amministrativo); L. 392/1978, L. 431/1998 (locazioni); L. 24/2017 (sanitario); d.lgs. 28/2010, d.l. 132/2014, d.lgs. 150/2011, d.P.R. 115/2002 (procedura civile); d.lgs. 274/2000, L. 689/1981, L. 69/2019, d.l. 11/2009, L. 110/1975 (penale); L. 76/2016 (famiglia); d.lgs. 11/2010 (bancario). The licenziamento module gains L. 108/1990, L. 223/1991 and d.lgs. 165/2001, amministrativo the last, famiglia L. 76/2016 (`data/institution_modules.json` the same). |
| `data/special_laws.json` | A table entry per document: family (`lavoro`, `locazioni`, `sanitario`, `mediazione`, `procedura civile`, `penale`, `famiglia`; the PSD entry `dlgs_11_2010` under `bancario` gains its archive name), code expression (number / year, common name), domain signal (Code's draft, for the lawyer's review), `expected` (its corpus_expected law) and `archive_names`. The family gate admits them by their signal, by the module for the module laws, or when the user names them; the mediation act is a default family. |
| `data/institution_laws.json` | The institutions these documents rule (licenziamento individuale, statuto dei lavoratori, tutele crescenti, contratti di lavoro, licenziamento collettivo, pubblico impiego, locazione di immobili urbani, locazione abitativa, negoziazione assistita, riti civili semplificati, spese di giustizia, competenza penale del giudice di pace, depenalizzazione, codice rosso, atti persecutori, disciplina delle armi, unioni civili, servizi di pagamento) with their governing law; `penal` on the Codice rosso, the stalking decree, the arms law and the giudice di pace's penal competence. |
| `data/mediation_matters.json` | `archive_names` on the mediazione and negoziazione blocks (the acts the lists come from); the labour acts' store names in the «rito del lavoro» never-list, the penal acts' in the «reati» never-list, «servizi di pagamento» among the contratti bancari (the locazioni and the Gelli-Bianco already matched by «locazion» and «gelli»). |

Not carried: no data file on this branch holds `rito_families`. Assumptions to confirm on the server by the documents' first articles: «Riti Civili Semplificati 2026» is d.lgs. 150/2011, «Depenalizzazione e Sanzioni Amministrative 2026» is L. 689/1981, «Misure Urgenti Sicurezza Pubblica e Stalking 2026» is d.l. 11/2009 (conv. L. 38/2009). The bare alias «statuto» is left out (statuto sociale); «statuto dei lavoratori» and «statuto lavoratori» are in. The cards and schemas job for the 21 documents (`scripts/article_cards_bulk.py`) is printed in the 79.19.6 report, not run.

## 5o. v79.19.7 addition (branch v79.19; a script option, no new environment variable)

`scripts/article_cards_bulk.py --docs-only` (with one or more `--doc`): the order groups (a) the top articles of the runs and (b) the four codes are skipped -- the `--doc` documents alone are read and ordered, in the cards pass and in the `--schemas` pass (`card_items`, `schema_items`, `order_refs` take `docs_only`); no code document is read and no run is counted; the dry run reports those documents only («N articles: only the K --doc documents (--docs-only); …»). Without the flag nothing changes. `--docs-only` without `--doc` is a usage error.

## 5p. v79.19.8 additions (branch v79.19; no new environment variable)

The page argues one line and answers the questions; nothing new to set. Source: the 27 Nov strategy review, rows 95-101.

| Item | What changed |
|---|---|
| 1 (row 95) | The verified analysis step reaches the objections call: `interactive_flow.method_inputs` and `method_inputs_clients` take `verified` (the step's view) and set `ctx["verified_analysis"]` before the plan and the objections (`method_objections` inside them); 79.15.0 set it after both had returned, so `lawyer_method.step_selection` never saw it and §7 argued the old engine's line. `lawyer_method_objections` logs `thesis_source: step` whenever a verified line exists. |
| 2 (row 96) | `analysis_step.defence_relabel` fires only with side «difesa», a penal frame (`penal_frame`) and the step's first line on the settled charge's article (`charge_line`: `state["charge"]` from `posture.choose_charge`, carried as the input's `settled_charge`; a hand-made input: the frame's named article). 79.19.5's fixed sentence («Nessun elemento della contestazione …», `rendering.difesa.nessun_elemento`) is removed from the data and the code: with no open element the accusa line is printed and the next line / section follows. `answer_strategy` gives the relabelled line («Tesi dell'accusa: art. X — …») for the Q&A, never «La linea principale è: … risulta provato» for an accused. The relabel log carries `charge` and `penal`. |
| 3 (row 98) | `intake.split_points`: a listed request splits when its FIRST point opens on an interrogative or «se» (the asking phrase's own «se» / «quali» counts); a later point stands when it opens on an interrogative or is a listed noun phrase (a determiner first), else it is joined back to the point before it (an inserted clause, a one-word remainder). `lawyer_method.answers_block`: an item that repeats §1's main line (normalised: the strategy sentence, each §1 line, each line's text) is not printed -- with nothing else to say the item reads «v. §1» (`SEE_SUMMARY_ANSWER`), logged `lawyer_method_answers_repeat_of_summary`; a procedure item is a whole sentence of §8 (`_whole_sentence`: a capital first, a stop last, balanced parentheses, no abbreviation at its end) or nothing -- never padded with §1's line, never cut inside a citation: `_ABBREV` (Sez., Cass., n., art., artt., co., …, d.lgs., d.P.R., d.l., L.) drives `_citation_rejoin` and `_SENT_SPLIT`. |
| 4 (row 100) | `case_frame.apply_fit`: a hypothesis (an article read from the facts, none in the text) the fit confirms («si» / «dipende») stays a CANDIDATE line -- `ipotesi_resolved: confermata`, the frame's `articolo` stays null, no correction, it stays among `alternative_charges`; `choose_charge` reads the other sources (rule `none` or whatever they give). Logged `frame_hypothesis_confirmed {article, as: candidate, fit}`. A hypothesis confirmed by the text (user_article / rubrica_match) is unchanged. 79.19.1 made such a hypothesis the settled charge (`frame_correction {step: fit}`, rule `case_frame`). |
| 5 (row 101) | `analysis_step.analyse`: a malformed first reply (no JSON object) is asked again once with the same messages inside the remaining budget (none left: no retry), then the usual verification and re-ask (the re-ask numbered after it); logged `analysis_step_retry {attempt, status, first_status, budget_s, error}`, counter `analysis_retried`. Malformed twice: `fallback_skipped_reason: step_failed` as before. The deadline is unchanged. |
| 6 (row 97) | `interactive_flow.general_part_grading` (after `decompose_records`, before the fit and the step): for an accused in a penal frame (`analysis_step.client_side` «difesa», `penal_frame`) the records whose article is in data `parte_generale.graded_for_defence` (41, 52, 55, 56, 59, 60, 61, 62, 62-bis c.p.) and hold no grade -- any source, a dropped record too -- are graded on their rows (`defensive_generation._filter_applicable_articles`, as `grade_chosen` grades), the grade written on the record (`graded_for_defence: true`). Grading only: the general-part gate still keeps them out of the line candidates (a dropped record is listed in the step input's `graded` with `dropped: true` for the section alone; `account_records` skips it; `remedy_articles.json` unchanged). Logged `interactive_general_part_gate {graded_for_defence: {articles, grades, no_row, side_why, charge}}`, counter `general_part_graded_for_defence`. `general_part_section` then prints them at grade 2 or more (79.19.5 item 5); for a claimant in contract the set is `parte_generale.rimedi` plus the c.c. remedy set (1224 c.c. was out); a side's section printing nothing says why (`why`, logged `analysis_general_part_skipped {side, why, contractual, candidates, lines}`). |

Not changed: 79.19.5 items 1, 6 and 7; 79.19.4's three rules; 79.19.3's fixes; the step's line selection and order; GATES_DEMOTE (off); `data/remedy_articles.json`. 52 and 55 c.p. are not in the remedy set, so the step may still take one of them as a line when its record is live (as in 79.19.5); only a dropped record stays out of the candidates.

## 5q. v79.19.9 additions (branch v79.19; one new flag, `OPINION_WRITER`)

Source: the 28 Nov ceiling review, rows 111-113 -- 24% of the key articles are found and then removed by a rule before the writer; on the right articles the same model writes a 5, on ours a 3.

**Part 1, the rails (always on).**

| Item | What changed |
|---|---|
| A. Writable by grade (row 107) | `issue_records.build`: a listed article graded 2 or more is writable whatever its place in its topic's list (`writable = ref in _topic_refs(t) or grade >= 2`); 79.8's «elencato, non scrivibile» kept 21 key article-runs out. Logged `interactive_writable_by_grade {articles}`. The `_topic_refs` audit (24 call sites): the writer's refs already rank every graded article of a topic (`capped_refs` with records), so such a record is written by its topic; the three sites that read the planned list only and feed the writer -- the link's labels (`link_records`), the plan issues (`plan_inputs`) and the fallback plan -- now read every listed article filtered by the writer's refs / the writable records; the other sites (topic texts fetch, the API's topic listing, the profiles, the offence survival, the cap's «non trattate» line) list or count and are unchanged. |
| B. Grade 3 not demoted by one contradicted element (row 108) | `issue_records.demote_contradicted`: after the `keep` test, a `DEMOTED_CONTRADICTED` against a grade of 3 is kept and logged `kept_grade3`; the facts' exclusion (`DEMOTED_EXCLUDED`) demotes as before; grade 2 unchanged. |
| C. Grade cap 30 -> 50 (row 109) | `interactive_flow.GRADE_CAP = 50`, below `defensive_generation.GRADE_PREFILTER_N` (50): nothing else moves. The cost is visible per case: `interactive_grading_calls {calls, wall_s, longest_s, grading_s, cap, hits}` and `interactive_grade_funnel.cap`. |

**Part 2, the opinion writer.**

| Name | Default | Read in | What it does |
|---|---|---|---|
| `OPINION_WRITER` | false | `src/rag/opinion_writer.py:enabled` (`FLAG`) | After the analysis step and `render_computed.render`, one chat call (`max_tokens` 3000, thinking asked -- `LLM_THINKING` decides) with system = Antonelo's row-112 text verbatim plus three rail lines (cite only the given articles; no rulings; terms and rites only from the «Profili processuali (calcolati)» block), human = the case text, the article texts of the live records graded 2 or 3 (the step's lines first; each article's whole text from the graph, at most 9,000 characters per article, 45,000 in all), then the rendered procedural section under that heading. Four code checks on the prose, logged under `interactive_opinion_writer` (`opinion_checks`): `articles_removed` (a sentence citing an article not among the given texts, by key: removed), `rulings_stripped` («Cass.» / «sent.» / «ord.» followed by a number: stripped; the rulings section stays the code's), `terms_flagged` (a date or term -- «entro N giorni/mesi/anni», «dal <date>», «prescrizione …», «decadenza …» -- not present in the rendered section: the sentence suffixed «[da verificare]»), `facts_contested` (the step's verified «provato» elements whose cited fact the prose marks «da provare» / «non risulta» / «allegazione»: counted). The checked prose, with the rendered procedural section as its own «**5. Profili processuali e termini**» section, goes through `step_aside_answer` (the grounded-rule check, the code-made rulings section) and is the answer returned; the page is still built and kept beside it: `state["page_text"]` / `state["opinion_text"]`, the single-shot result's `page_text` / `opinion_text`, the event's `opinion_text`. A failed call: the page as today, the error logged. Retrieval, grading, records, the analysis step and the fit are untouched. Off: nothing is called, the output is 79.19.8's. |

Not changed: everything of 79.19.3-79.19.8; GATES_DEMOTE (off); `data/remedy_articles.json`; the step's line selection.

## 5r. v79.19.10 additions (branch v79.19; no new environment variable)

Source: the 28 Nov review of 79.19.9, rows 114-115 (the patch, applied as sent) and five items; row 104 for item 5.

| Item | What changed |
|---|---|
| Patch, row 114 | `topic_groups.capped`: a special code's group holding a row graded 3 counts as primary, as the topic order does (kept whatever `TOPICS_MAX`; `TOPICS_MAX` unchanged). |
| Patch, row 115 | `opinion_writer.checks`: the bare «prescrizione» / «decadenza» are no term; the articles the rendered procedural section names are citable; a term the case text or a given article states word for word (`known`) is not marked «[da verificare]». |
| 1. Terms let through | `checks` logs `terms_unmarked_by_known {terms, sentence}` (in `opinion_checks`) for each term absent from the rendered section that the known text let through. |
| 2. General-part texts | An accused's general-part articles the page's section holds (the step's view `general_part`, side «difesa») are given to the writer after the lines -- a dropped record too, the row read from the reserve or from `general_part_grading`'s fetch -- so the uncited-article check keeps a sentence citing one (52 c.p.). A claimant's remedies section is not given. |
| 3. Archive titles | `interactive_flow.opinion_answer`: `corpus_laws.cite_titles` on the opinion after `step_aside_answer` («Testo Unico sugli Stupefacenti 2026» -> «d.P.R. 309/1990»); the replacements in the event (`titles_cited`). |
| 4. No page beside the opinion | With `OPINION_WRITER` on and an opinion with text, `_write_answer` returns through `opinion_only`: the lawyer's method (`method_s`), the jobs and the page's sections and their review stages (`write_s` …) are not run; records, the analysis step, `render_computed` and the rulings section (`step_aside_answer`) are. `page_text` is "". Logged `interactive_opinion_page_skipped {stages, answer_s, opinion_s}`. A failed call, or checks leaving no text: the page as before. |
| 5. General-part grading logged (row 104) | `general_part_grading` logs its decision on every call -- `interactive_general_part_gate {graded_for_defence: {ran, why, side, side_why, charge, penal, held, articles, grades, graded_0, ungraded, fetched, no_row}}`, `why` from `GENERAL_PART_WHY`. The causes traced: an article the grader judges 0 is removed from what it returns, so 79.19.8 wrote and logged nothing for it (`graded_0`); a listed record the build left unwritable has no row (`no_row`: now read from the graph first, `fetched`); a page with every set article already graded, or none in the records, returned before the log; with no verified rito the penal test read the charge before `mark_sides` settles it (`penal`: «rito», «accusa» -- the frame's article --, «postura»). No grade 0 is written on a record. |
| 6. Retrieval recall | `scripts/retrieval_recall.py`: 12 synthetic cases, each stage run alone (vector, fulltext, the similar-rulings map, by-name charge, first-read search) and round 1 as a whole; every miss classed `not_in_graph` / `cut_before_rows` / `unregistered_law` / `name_form` / `not_reached`. |

Not changed: everything of 79.19.3-79.19.9 beyond the above; GATES_DEMOTE (off); `TOPICS_MAX`. Flag off: the three end-to-end fixtures' answers are byte-identical to 79.19.9's.

## 5s. v79.19.11 additions (branch v79.19; no new environment variable)

Primary = the codes and every legge speciale / testo unico stored as `document_type = 'primary'` (108 documents on 28 Nov 2026). Dottrina (`document_type = 'special'`) is not touched.

| Item | What changed |
|---|---|
| 1. Every primary document registered | `data/special_laws.json`: an entry matches a document by its archive names or by its expression, never one instead of the other (`special_laws._matches`): the five entries of the expressions given their archive names now (`testo_unico_enti_locali`, `codice_privacy`, `appalti_pubblici`, `gdpr`, `bdi_circolari`: `"match": "name_or_expression"`) keep their expression as before; the exact entries (79.10) match a primary document's name and a label's words by their expression too -- never a dottrina book (`corpus_laws.non_primary_name`, read by `warm()` beside the primary names) and never by a number on a name (`named_by_expression`: a number is read as a citation only, 79.10 A4); an entry's own archive name wins over another's expression (`law_of`). the five hold 11 of the 56 primary documents the register did not see; 40 new entries (family, exact archive names, `aliases` by number and common name compiled into the expression, a domain signal) hold the other 45; `scripts/corpus_gaps.py` prints «primary documents invisible: N» (0 on the graph; `EXPECTED_NAMES` 108). |
| 2. The first read's search over every primary document | `interactive_flow.first_read_documents`: the codes first (the area's, then the others), then the leggi speciali of the families the frame's verified matter (`rito_families`) and the first read's words name, then the rest; `first_read_search(laws=…)`: each leggi speciali document by its rubriche (`fact_resolver.resolve` with `solo_rubrica` and the document itself), then one text channel over those no rubrica found (`fact_resolver.text_channel_docs`). Logged `interactive_first_read_search {documents, hits, seconds}`. The primary names not read: the area's codes, as before. The cenni's search (`cenni_rows`) still searches the area's codes. |
| 3. The gates read the frame | `data/special_laws.json` `rito_families` (penale, penale_gdp -> penale; lavoro -> lavoro, sicurezza sul lavoro; famiglia; amministrativo -> amministrativo, enti locali, edilizia, appalti pubblici; tributario; fallimentare -> crisi d'impresa). The special-law gate keeps a table law's row of a family the frame's verified rito admits (`family_gate.frame_family`), logged `interactive_special_law_gate_frame {matter, families, kept}`; the family gate admits it «materia del quadro: <rito>» (`_family_rule`). |
| 5. The topic rows cap, counted | `interactive_flow.topic_rows_cap`, logged `interactive_topic_rows_cap {limit, past, articles, spilled}`: the graded-2+ articles past a topic's saved rows (`TOPIC_ARTICLES`) and those of the topics spilled past `TOPICS_MAX`. Count only: nothing is cut differently. |
| Recall | `scripts/retrieval_recall.py` reports per case the expected and the non-expected articles saved (the noise), the topic rows cap and the first-read search's seconds; its first-read stage runs `first_read_documents` where the build has it. |

Not changed: 79.19.3-79.19.10; GATES_DEMOTE (off); `TOPICS_MAX`; the grade cap; dottrina; the opinion writer.

## 5t. v79.19.12 additions (branch v79.19; no new environment variable)

| Item | What changed |
|---|---|
| 2. The writer's material | `opinion_writer.material`: the step's verified lines' records first (whatever their grade), an accused's general-part articles (79.19.10 item 2, unchanged), then the live records graded 3 only (`GRADES` = (3,)). A record graded 2 stays in the records, the page, the rulings search and the counts and is never handed to the writer. Logged `material {lines, general_part, grade3, grade2_withheld}` in `interactive_opinion_writer` -- the opinion's event, and one of its own on the page's path when the writer gives no text. |
| 3. Rito civile | `data/special_laws.json` `rito_families`: civile -> procedura civile; `_with_case_families` (civile): the rito admits the case's registered families too -- `interactive_flow.case_families` (the frame's matter's and those whose law's signal the first read carries, as `first_read_documents` orders the leggi speciali), passed to `family_gate.context(case_families=…)`; `frame_sources` says which («rito» / «caso»). Logged: the special-law gate `interactive_special_law_gate_frame {matter, families, kept, by, case_families}`; the family gate `interactive_family_gate_frame {matter, families, kept: [{article, doc, family, from, source}]}`. Other riti: as 79.19.11. |
| 4. An accused's general-part set | With `ANALYSIS_STEP` on and the request's frame verifying a defence side (`analysis_step.client_side` on its ruolo or the client's party) in a penal frame (`interactive_flow.round_defence`), round 1's general-part gate keeps 41, 52, 55, 56, 59-62-bis c.p. (`analysis_step.in_defence_set`, data `parte_generale.graded_for_defence`): they go to the grading and the records (`general_part_grading` then applies); logged `interactive_general_part_gate {dropped, kept_as_records: {articles}}`. Never a line: `analysis_step.make_input` marks them `difesa_generale` for an accused, and `never_line` (the remedy set's checks: the line refused, the re-ask's allowed list, the fallbacks, the prompt's mark) reads it; they are no remedy (§4's «Rimedi» unchanged). |
| 5. `TOPICS_MAX` | `topic_step.TOPICS_MAX` 6 -> 8 (`topic_groups.TOPICS_MAX` follows). |
| Recall | `scripts/retrieval_recall.py --writer`: on to the writer's material (`single_shot`, the writer's call not made) -- the expected and the other articles at the writer, the expected records withheld with their grade; every saved row's grade (item 1). |

Not changed: the grade cap (50), the fit, the grading prompt, dottrina, 79.19.3-79.19.11 otherwise.

## 5u. v79.19.13 additions (branch v79.19; no new environment variable)

| Item | What changed |
|---|---|
| Grade cap by tier | `interactive_flow.grade_cap`: past the kept labels and the anchors, the rows in the evidence tiers' order (`evidence_tiers`, Rule 1: T1, T2, then the rest, each by rank) -- the rank alone dropped T2 articles (found by two channels or applied by the similar rulings). `interactive_grade_funnel` logs `evidenced_kept` (the T1/T2 the rank alone would have dropped) and `evidenced_dropped` (T1/T2 still past the cap) when the rows carry tiers; without tiers, by rank as before. |
| First read: the area's codes | `interactive_flow.first_read_documents`: the case's area codes only (79.19.11 searched the other codes after them -- an institution's words matched rubriche of every code, and a first-read hit passes the area gate); the leggi speciali as 79.19.11. |
| Rule 2: grade-2 roads | `opinion_writer.material`: a live record graded 2 goes to the writer when its special law holds a verified line («legge di una linea»), in a code within `GRADE2_NEAR` (5) articles of a line or of an accused's general-part article («vicino a una linea»), or it is the identified offence («reato identificato»); else withheld. `material` logs `grade2` and `grade2_why {label: road}` beside `grade2_withheld`; `article_labels` = lines, general part, grade 3, then those grade 2. |

Not changed: the grade cap's size (50), the fit, the grading prompt, dottrina, `GRADES` (3,), the vector and full-text searches (their crowding by rulings needs a primary-law index: not a code change).

## 5v. v79.19.14 additions (branch v79.19; one new environment variable, `CASE_POOL_PRIMARY_INDEX`)

| Item | What changed |
|---|---|
| (a) Primary index first | `defensive_generation._fusion_clean_searches` / `_fusion_vector_search`: the vector rows from `primary_section_embeddings_v2` (`CASE_POOL_PRIMARY_INDEX`; label `PrimarySection`, every primary Section) first, then the shared `section_embeddings_v2`, which adds only refs the first did not give (k as before); a failed index leaves the other. `case_pool_vector_indexes` logs `{rows, refs, errors}` per index; `scripts/retrieval_recall.py` stores it on the vector stage (`indexes`). |
| (b) Grade cap 80 | `interactive_flow.GRADE_CAP` 50 -> 80; round 1's prefilter `round1_prefilter_n()` = max(`GRADE_PREFILTER_N`, the cap) (the other gradings keep 50; 0 stays no prefilter). `grade_funnel` gains `grading_s`, `graded_n`, `calls`; `interactive_grade_funnel_cost` logs them. |
| (c) An accused's general part | `analysis_step.in_defence_set`: every c.p. general-part article (Libro I, below `cenni.OFFENCES_FROM`) -- for an accused in a penal frame each one a stage found goes to the grading as a record (`general_part_gate.kept_as_records`), never a line (`difesa_generale`), graded later by `general_part_grading` when it holds no grade, printed in the defence section when graded 2+. Replaces 79.19.8's list (`parte_generale.graded_for_defence`, removed from data/analysis_step.json). |
| (d) The rito's procedure | data/rito_procedure.json, `src/rag/rito_procedure.py`: per rito (the frame's verified one, else `intake.rito_rule`) its articles, and the procedimenti a case's family or words admit (locatizio by the «locazioni» family; monitorio, sfratto by words). `interactive_flow.rito_procedure_rows`, after the gates and before the cap: an article no stage found read from the graph, each tagged `_rito_procedure`, its label graded first and inside the cap; the record kept «procedura del rito: …». Logged `interactive_rito_procedure {rito, from, articles, held, added, missing}`. |
| (e) d.P.R. 600/1973 | data/special_laws.json: `accertamento_imposte_redditi_600_1973` (family tributario, archive name «Accertamento delle Imposte sui Redditi 2026») -- without it the TUIR's expression («imposte sui redditi») claimed the document by its name. |
| promote.sh | `PRESERVED` (state/article_cards.jsonl, state/system_templates/): fingerprinted after the snapshot (`<snapshot>/preserved.txt`), checked with the service stopped after step 5's moves; a lost one put back from the snapshot before the start (a warning line); each printed in step 6. |

Not changed: `GRADES` (3,), the grade-2 roads, the fit, the grading prompt, dottrina, the full-text search, the rulings' searches (they keep the shared index).

## 5w. v79.19.15 additions (branch v79.19, on 79.19.14; two new environment variables, `GRADED_WORKERS`, `FRAME_QUERY_K`)

| Item | What changed |
|---|---|
| 1. Topic limit by family | `topic_groups.capped(topics, own_families)`: a special code's topic whose register family (`special_laws.law_of_row`) is one of the case's own families (`interactive_flow.own_families`: `special_laws.rito_families` of the rito `rito_procedure.rito_of` reads -- the frame's verified one, else the text's -- and, for civile, the case's registered families) counts as primary and is never spilled, marked `own_family`; the other grade-2 special topics spill as before. Logged `interactive_topic_own_family {families, kept}`; state `topic_own_family`. |
| 2. The rito's grade-2 road | `opinion_writer.GRADE2_ROADS["rito"]` «procedura del rito»: a record graded 2 kept «procedura del rito: …» (79.19.14 (d)) goes to the writer. |
| GdP rito | `rito_procedure.rito_of`: a penal rito whose case text carries the d.lgs. 274/2000's signal (`special_laws.signals`, `giudice_pace_penale_274_2000`) is `penale_gdp` (from «… + d.lgs. 274/2000»): its articles, never the riti alternativi; a civil rito never moves. |
| 3. An accused's general part | `interactive_flow.general_part_evidenced`: kept as records only the general-part rows the rulings map (`_map`, `_vote`) or the first read (`_first_read`) brought, never the vector search alone; `general_part_gate.kept_as_records.by {label: why}`. |
| 4. Time | `dg.graded_workers()` (6; `GRADED_WORKERS`) bounds `_graded_verdicts`' pool (3 before); `first_read_search`: the leggi speciali's rubrica pass per institution in `LAW_CHUNKS` (8) jobs of consecutive documents beside the codes' jobs, then the text channel per institution over the documents no chunk found -- the same queries and the same rows in the same order. `scripts/retrieval_recall.py` stores round 1's stage seconds (`stages_s`), `analysis_s`, `topic_own_family`. |
| Part A: the first read | item 4's chunked pass undone (measured slower: first-read search 21.0 -> 26.2 s a case): one job per institution for the leggi speciali, as 79.19.11; the six-at-once grading stays. |
| Part A: the general part | `opinion_writer.material`: an accused's general-part article goes to the writer at grade 3 only, by no other road (`general_part_withheld`, the key only when it holds one); the records unchanged. |
| Part A: «reato identificato» | `opinion_writer.grade2_road(..., charged)`: the road only for an offence the frame charges (`charged_keys`: `case_frame.charges` with the store's aliases; no frame, no offence charged). |
| Part A: the opposition's rito | `data/rito_procedure.json` «riti_da_procedimento»: an ordinanza-ingiunzione opposition (L. 689/1981, art. 6 d.lgs. 150/2011) read «amministrativo» (or with no rito) is `civile` -- `rito_procedure.rito_of` from «… + opposizione a sanzione amministrativa (art. 6 d.lgs. 150/2011)»; «unless» a building-law one (art. 133 c.p.a.); the procedimento adds `6 Riti Civili Semplificati 2026`. |
| Part B: the fit's state by id | `applicability.verdict_state`: verified (the «articolo» a candidate by id -- `article_id`, or the token of the cited period ids -- and an S-id in `cita_fatti` or `QUOTE_MIN_WORDS` (6) consecutive words of the article's or the case's text in the perché, `quote_found`), `verified_weak` (the id only), `unverified` (no id; ignored); every judgment carries `state`, `failing`, `why`; counters `fit_state_verified` / `fit_state_weak` / `fit_state_unverified`, `by_failing`; logged `applicability_fit_states`. 79.15.0's string checks stay for the page's path. |
| Part B: the writer's second judge | With `OPINION_WRITER` on, `interactive_flow.fit_second_judge`: the verdicts in `state["applicability"]["verdicts"]`, no record removed, no topic stripped, no frame article settled, no element forced (logged `interactive_applicability_second_judge`); `opinion_writer.SecondJudge` in `material`: a «no» that counts (`applicability.counts_for_no`: verified, or weak on grade 2) takes a general-part, grade-3 or grade-2 article out (a line never, a protected one never: `fit_protected_kept`), a verified «sì» hands a grade-2 record over («confermato dal giudizio di applicabilità»); material `fit_rejected` / `fit_confirmed`. The writer off: 79.15.0's verification and removal. `scripts/retrieval_recall.py` stores every verdict (`writer.fit`) and, with `--fit-inputs`, the fit's inputs for the flip check. |
| Item 1: the fit's guards (superseded) | d091ce4's inferred set (grade 3 never; a weak «no» never on the rito / charge roads; a contradicting «no» never), replaced at the release by the brief's three (below). |
| Item 2: rows 119-120 (Antonelo's patch) | `opinion_writer.writer_rendered`: the procedural section as the writer reads it and its checks cite from -- a line opening on a c.p. special-part offence graded below 2 and not given left out; the system text asks for four parts (the procedural one is the code's section 5). `tests/test_v79_19_13_rows119_120.py` (9). |
| Item 4: «non scrivibile» | `issue_records.graded_later`: a record the build left `UNWRITABLE` (no grade then) and graded 2+ by a later step (`general_part_grading`) is writable -- the drop cleared, «grado N» kept; `general_part_gate.graded_for_defence.writable`. |
| Item 5: the frame's own queries | `interactive_flow.frame_queries(frame)`: each verified quesito (at most `FRAME_QUERIES_MAX`, 6) and the principal addebito's sentence (its frase, else its descrizione); `frame_query_rows`: each embedded (one `embed_documents` call), the primary index (`CASE_POOL_PRIMARY_INDEX`) asked, `FRAME_QUERY_K` (10; env `FRAME_QUERY_K`, 0 none) article refs per query (`dg._clean_refs`); merged after the first read's hits, before the gates: a candidate tagged `_frame_query`, a new one read from the graph and ranked at its place in its query (`_fused_rank`); records kept «ricerca dal quadro: …»; logged `interactive_frame_query {index, k, queries, tagged, added, missing, errors, embed_s, search_s, s}`, state `frame_query`, round 1's stage `frame_query_s`. |
| Item 3: six recall cases | `scripts/retrieval_recall.py`: successioni, condominio, famiglia/affidamento, appalti pubblici, consumo, tributario (`"set": "new6"`, `NEW_SET`; every key article fetched on the test copy's graph), reported apart from the twelve's 51; round 1's `frame_query` stored. |
| Release: the fit guards | `applicability.counts_for_no(verdict, grade, procedure)`: a verified «no» only (a `verified_weak` verdict never removes anything, at any grade); never a grade-3 record; never a procedure article (`opinion_writer.procedure_article`: c.p.c., c.p.p., c.p.a., `PROCEDURE_LAWS` -- d.lgs. 150/2011, d.lgs. 274/2000 by `special_laws.law_of` --, a record kept «procedura del rito: …»). With `OPINION_WRITER` on, `interactive_flow.applicability_fit` leaves them out of the judgment (`state["applicability"]["not_judged"]`, `fit_procedure_not_judged`) and `SecondJudge.confirms` never hands one over; the page's path judges as before. A verified «no» still removes a grade-2 substantive record. |
| Release: the frame read | `case_frame.read(..., fallback)`: a call not back by `deadline_s` (15) asked once more (`retries` 1; the first still running), within `deadline_total_s` (30) in all, the first reply back read (`frame_retried`); none: `frame_timeout`, logged `frame_timeout`, the fallback field by field -- the quesiti from `intake.questions` (`intake.read_frame`'s `fallback`), verified as a reply's (`from_rules`), every other field to the rules as before. |
| Release: the writer's size | `opinion_writer.write`: `material_chars` (the article texts given, at most `TOTAL_CHARS` 45,000 -- unchanged), `omitted` (left out by the total), `call_s` (the call alone), logged in both `opinion_writer` events (`interactive_flow.WRITER_SIZE_KEYS`); `scripts/retrieval_recall.py` stores the message's `human_chars` and the answer's `timings`. |
| Release: the fit per call | `data/applicability.json` `max_call_chars` (24,000): `applicability.call_caps` -- over it, a call's longest article blocks cut first to an even share of what the shorter ones leave (never below `CALL_FLOOR_CHARS`, 800); the case never skipped; each call logs `deadline_s` (the budget it was sent with), `chars`, `chars_cut`, `norms_cut`; `timing.call_cap` the totals; the recall stores them (`fit.calls`, `fit.call_cap`). |
| 79.19.16 (1): compound quesiti | `case_frame._verify_quesiti`: a model quesito that is a piece of one compound question of the text (`question_parts`: its parts at a comma, a semicolon, or «e» / «o» before a part that asks; a part or a run of parts, word for word -- never a question cut short) is verified as that whole question (`compound_of`); the pieces its sub-questions (frame `sottoquesiti`, `intake_view` / intake `sub_questions`, `ctx["sub_questions"]`; `frame_quesiti_from_pieces`). `lawyer_method.answers_block`: a question with sub-questions and no section of the writer's answered piece by piece (`piece_answers`: a procedural piece from §8, any other from the selection; «sotto-quesiti»). `case_frame.read`: a reply with no quesito verified takes the rules' quesiti (`rules_quesiti`, `from_rules`, `frame_quesiti_from_rules`), never mixed with a verified model quesito. `opinion_writer.questions_line`: with a quesito in pieces, one line under the case text of the writer's message -- «Domande poste: <quesito> (a) <piece> (b) <piece> …», every question of the request with its pieces (intake `questions` / `sub_questions`); no pieces, no line (the message as 79.19.15's). |
| 79.19.16 (2): the grader's scale and the 3s cited | `defensive_generation._GRADED_SYSTEM`: 3 «decide una questione posta dal caso o è l'addebito/la pretesa stessa», 2 «serve ad argomentare una linea», 1 «contesto» (0 as before; the evidence variant takes the same scale). `GRADE3_CITED` (default **on**; `false` turns it off): after each graded call set (`_filter_applicable_articles`' `grade_these`), the grade-3 set asked once more (`_cited_threes`, `_GRADE3_SYSTEM`; the case's sentences numbered S1… by `case_sentences`, `_APPLICABILITY_BATCH` per call, `graded_workers()` at once): a 3 citing a case sentence keeps it (verdict `frase`), one citing none -- or an S-id the case does not hold -- becomes 2 (`grade3_uncited`); a failed call, or an article a cut reply never reached, keeps its 3. Logged `grade3_cited` (and `grade3_cited_round1`); the grading limits keep `grade3_cited` and `grades_all`; round 1's state `round1_graded` / `grade3_cited`, stored by `scripts/retrieval_recall.py` (`graded`, `grade3_cited`). |
| 79.19.17: the answer's trace (no flag) | `scripts/answer_trace.py`: one markdown report per answer -- the frame, every article with the stages that found it and where it stopped (gate, grade cap, topic limit, grade, the fit's verdict) or its road to the writer, the writer's material in order, its checks, the seconds by stage; from a saved state, a session (`--session`, a sessions.json export), a held-out answer (`--answer` + `--sessions`), a diagnose_long case or run folder, or a recall result (`--case`); `--sort stage|rank|stop|grade|article`. No model call, no graph. What it reads: each fusion row's `_found_by` (`defensive_generation.fusion_stages`: vector·primary / vector·shared / fulltext from `baseline_stages` -- the clean searches' merge unchanged, a `FoundRefs` list --, code_search / institution, distill, frame_search, issues, rulings_map, vote, named), `state["retrieved_by"]` (`interactive_flow.found_by` / `note_found`: the source tags, first_read and its channel, frame_query, rule_anchor, rito), the first read's, frame query's, rule anchors' and rito's own rows added to round 1's `retrieved` so `gate_of` tracks them too; `diagnose_long.TRACE_KEYS` kept in each case record; the recall's `retrieved_by`, the writer's `given`, `frame`, `charge`. Nothing ranks, gates or writes differently. |
| 79.19.18: the answer's log line (no flag) | `src/rag/answer_log.py`: `api._chat_answer` binds the session as soon as it is known (`answer_log.bind`); every pipeline log line of that answer starts `[sid=<session>]` -- verbose_logger's lines (`prefix`), every logging record (`install`: the record factory) and every thread-pool task (`install`: `ThreadPoolExecutor.submit` hands over the submitter's session, and only it). `api._chat_impl` logs one summary line at the end of every answer (`log_summary`, printed and logged at INFO): «Query: <first 100 chars> \| retrieved: N \| graded 2+: N \| at the writer: art. … (grade/road) \| withheld: art. … (reason) \| writer checks: removed N, flagged N \| seconds: round1 N, writer N.» -- a case-first answer's from its state (`note_state` in `_interactive_reply`; without the opinion writer the live records and the dropped ones), any other answer's fields «-». Logging only. |
| 79.19.20: the writer argues verdicts (OPINION_WRITER) | `opinion_writer`: each article text in the writer's message carries `STATO:` (`status_line`: linea verificata (principale / subordinata) -- the leading line's fit «debole» / «contestato» after it (`fit_signal`: verified_weak or unverified; a «no», a «dipende» or a perché against its own fact) --, parte generale, grado 3, rito, grado 2, confermato dal giudizio, grado 2 + its road), a line its `ELEMENTI:` (provato / contestato / da provare / escluso, by S-id) and the checked rulings' passages; the system text gains `VERDICTS_RULE` and `QUALIFICATION_RULE`. `interactive_flow.writer_rulings` (RULINGS_RECORD on): before the writer's call, the rulings record of the writer's material articles, then `rulings.check_against_case` -- one batched call, each passage (a kept ruling's, a pronuncia di riferimento's principio) «riguarda i fatti del caso?» by R-id with the S-id it bears on (the state's sentences, never the system's assumptions); a «sì» with a valid S-id kept (`frase`), everything else dropped -- «no», an unknown S-id, no answer, no passage, the call failed -- and the orientations with it; logged `rulings_check` {kept, dropped}. `step_aside_answer` prints the checked record's part the prose cites (`rulings.cited_part`), never builds another; none kept: `CHECKED_NONE_LINE`. Item 4 (OPINION_WRITER, case-first; no flag of its own): `co_cited` -- the co-cited anchors of a lead (the rulings citing it, every other article they CITE counted by ruling; top 8, 3 rulings at least, `vote_pool.BOILERPLATE` out; a law with no CITES edge -- a special law -- none). Round 1 (`_retrieve`, lead: the frame's charge / claim, `co_cited_lead_of`): `co_cited_rows` before the gates, `keep_co_cited` past the area, Capo, code-scope and matter gates (`CO_CITED_GATES`; the Capo gate on topics too, `gate_topics` keep), `co_cited_keep` into `must` (graded first, inside the cap), `co_cited_past_topics` (rows kept past a topic's 8); the general-part, special-law, family and labour gates as before. The answer (`line_anchors`, before `writer_rulings`): each verified line other than round 1's lead -- an anchor with no graded record graded now, a 2 or 3 a record, judged by the fit alone (verdicts merged). Logged `co_cited_anchors`; `retrieval_recall.py` reports the key articles the set alone holds. The grader, the fit, the four checks, the sid logger: unchanged. |
| 79.19.21: the institution survives its check; the family gate stops admitting on a signal word (no flag) | `case_frame._verify_istituto`: an institution the model proposes is kept when its frase's quote is in the text (`quote_check`); its name is no longer read against the text (the quoted sentence is the grounding). `quote_check` finds a quote shortened with «…» («...», «[…]») when every part is (`shortened_parts`). Logged `frame_istituto` {istituto, outcome: kept / dropped, reason}. `family_gate`: a special law's rows pass only by the frame's verified matter (the rito's families; the «caso» families read from the signals admit nothing), a first-read institution the register maps to the law (79.19.22 item 0: `institution_laws` -- the law itself; 79.19.21 read its family), or the rulings map (`mapped_laws`: a confirmed map row of the law) -- never on a domain signal alone (data/special_laws.json signals advisory: they order the first read's documents). The special-law gate's door takes the same admissions (`registered_by`); the answer stage's candidates carry them (`carried_admission`, state family_gate «admitted_by»). Logged in `family_gate`: «admitted_by» [{law, doc, family, admitted_by: matter / institution / rulings, by}], «refused_signal_only» [{article, doc, family, signal_only, source}], «institution_laws», «mapped_laws»; `special_law_gate_registered`. `nodes/retrieval.py`: every `\d+` is `\d+(?!\d)` (same matches, spans and groups on random strings). | code default |
| 79.19.22 (0): the institution admits its own law (no flag) | `family_gate.institution_laws`: {law id: institution} -- every data/institution_laws.json entry naming a first-read institution (its «law») and the «laws» of every institution module it names (data/institution_modules.json), read on its name and rubricated name; the institution path (`_family_rule`, `registered_by`) admits those laws only, never another law of their family («permesso di costruire»: the amministrativo module's L. 241/1990, d.P.R. 380/2001, d.lgs. 165/2001 -- the TU edilizia in, the Codice dei beni culturali out). The matter and the rulings-map paths unchanged. Logged in `family_gate` «institution_laws» (was «institution_families»). | code default |
| 79.19.22: the answer's progress and the opinion's export (no flag; built on branch v79.21, released in 79.19.23 with item 0) | `src/rag/progress.py`: one event per stage boundary of an answer -- frame «Leggo il caso» (`intake.request_intake`; round 1's first read), search «Cerco gli articoli» («N trovati»), grading «Valuto quali si applicano» («N valutati»), analysis «Costruisco la linea», rulings «Verifico le pronunce», writing «Scrivo il parere», done -- from the stage meter's marks (`stage_meter.add_listener`, `progress.MARKS`) and round 1's two counts; the stages only move forward; kept in memory per session for the answer's lifetime (`KEEP_S` after it), never in Postgres; each event logged with the answer's `[sid=…]`. `api._chat_answer` opens the answer (`progress.start`), `_chat_impl` closes it with «done» on every way out. `GET /api/chat/progress/{session_id}`: server-sent events («event: progress», data {type, stage, label_it, detail, seq}) for the session's own user (404 otherwise) -- the answer in progress replayed, else the next one to start (`PROGRESS_WAIT_S`). `/api/chat` is not streamed (one JSON; the keep-alive wrapper only pads it). Export: a case-first answer's reply carries `answer_id` and `answer_kind` («opinion» | «follow_up»), kept in the message metadata (`Message.to_dict` / reload) and so in `GET /api/sessions/{id}`; `GET /api/opinion/{session_id}/{answer_id}.docx` and `.md` (`src/chatbot/opinion_export.py`): the tenant's letterhead as `_persist_generated_docx` draws it, «Parere», the sections as headings and paragraphs, §5 «Profili processuali e termini» as a bulleted list, «Pronunce sulle norme applicate» as quotes with their estremi; 404 unless the answer is in the requesting user's session. | code default |
| 79.19.24: deterministic calls (`DETERMINISTIC_CALLS`, default **on**) | `src/rag/deterministic_calls.py`: `sampling(temperature)` gives the five decision calls `temperature` 0 and `seed` `SEED` (7919) -- the grader (`dg._graded_batch`, its `GRADER_VOTE` votes included), the grade-3 re-ask (`dg._cited_threes`), the fit (`applicability.request_kwargs`), the analysis step (`analysis_step.request_kwargs`, the fit's body), the opinion writer (`opinion_writer._default_call`); `ai_chat._call_chat` takes `seed=`. Thinking unchanged (the writer's on under `LLM_THINKING=per_call`, the others off). Before: all five already at temperature 0 (the writer through `chat_model`'s own 0), none sending `top_p` or a seed. vLLM decodes a temperature-0 request greedily and reads the seed only when it samples: the seed pins the five should one run above 0; two runs at 0 that differ differ on the server (its batching). `false`: the 79.19.23 bodies. |
| 79.19.24: the context budget (`CONTEXT_BUDGET`, default 32768) | `src/rag/context_budget.py`: `window()` (the setting), `budget()` (less `HEADROOM_TOKENS`, 2,000: 30,768), `scaled(value, fixed)` -- a budget sized for the 20k-token context given its share of the room beyond its fixed tokens, `value x (budget - fixed) / (18,000 - fixed)`, so `CONTEXT_BUDGET=20000` returns every old value. Scaled: the draft's prompt (`dg._DRAFT_INPUT_BUDGET`, fixed `_PARERE_TOKENS`: 25,768; its retry 18,037; the plan prompt with it), the case's characters (`dg._FACTS_CHARS` 20,512, its twins `fact_signals._CASE_CHARS` and `ptw._review_call`'s cut), the yes/no check's cap (`dg._APPLICABILITY_MAX_CHECKED`, with the draft's budget: 71), §2-§4's article texts (`ptw.SECTION_TEXT_CHARS`), the chat history (`HISTORY_CHAR_BUDGET`, fixed 7,500: 53,184) and an uploaded document (`document_char_limit`, fixed the 2,500-token answer: 72,949); the two env settings still win. Not scaled (sized for a reply, a call's latency or a batch's quality): the grading batch (`dg._APPLICABILITY_BATCH`), the fit's call cap (`data/applicability.json` `max_call_chars`), the writer's material (`opinion_writer.TOTAL_CHARS`), section_fit's own window, the multi-document compare's 10k-era cuts (`src/chatbot/api.py`). |
| 79.19.25: the reranker before the grade cap (`RERANK_CANDIDATES`, default off; released with 79.19.26, off, unmeasured) | `interactive_flow.rerank_candidates` (round 1, after the gates and the cap's kept sets, before `grade_cap`): {label key: position} by `reranker.score` (new: the legacy `rerank_results`' request factored into `_request`; the documents split into at most `RERANK_REQUESTS` (2) requests sent at once, all back within `RERANK_TIMEOUT_S` (5 s), else `TimeoutError`; a missing score raises). `grade_cap(..., reranked=)`: within each tier (evidence_tiers Rule 1 kept: capacity cuts reach T3 first) a demoted row still last, then the reranker's position, the retrieval rank breaking ties; `keep` and `anchors` first as before. Logs `rerank_candidates` (n, seconds, moved_into_cap, moved_out_of_cap -- grade_cap with and without the order) and `rerank_candidates.fallback` (n, seconds, error). The legacy chat path's `rerank_results` unchanged in behaviour. |
| 79.19.26: sequential judging (`SEQUENTIAL_JUDGES`, default off) and each fit call's own deadline (no flag) | `deterministic_calls.sequential()`, `workers(n)` (1 on, n off): `dg.graded_workers()` -- the pool of `_graded_verdicts` (round 1's grading, the shadow's, the answer's, each batch's retry) and of `_cited_threes` (the grade-3 re-ask) -- 1 in place of 6 (`GRADED_WORKERS` read only off); `applicability.judge`'s calls 1 in place of «concurrency» (4). Measured on three synthetic cases (lav_giusta_causa, pen_giudice_di_pace, cond_delibera): the same requests sent twice at once and twice one at a time, alternating -- the grader's grades flipped 24 of 240 (10.0%) at once, 30 of 238 (12.6%) one at a time; the fit's verdicts 14 of 53 (26.4%) and 8 of 53 (15.1%); end to end (each case run twice per setting) 25 of 105 grades (23.8%) and 27 of 98 (27.6%); one at a time cost +41 s of grading and +14 s of fit a case, +65 s to the writer. The flips are the server's: off by default. No flag, from 79.19.26: `applicability.calls_each_timed` -- each fit call has «deadline_s» (20 s) of its own from its own start, at most «concurrency» in flight; a call not back by then is abandoned (status timeout, its late reply never read) and its place goes to the next batch, which is sent (79.13-79.19.25: one 20 s limit the calls shared from the step's start, the inputs' reading included, a batch still queued at it never sent; in one end-to-end run of the measure a call cut at 20 s left 8 of the case's 23 norms unjudged). `started` now times the step only. |
| 79.19.27: the reranker's request format (no flag) | `reranker._request` sends the query as `qwen3_query(query, instruction)` -- Qwen3-Reranker's system line (answer «yes» or «no»), `<Instruct>`, `<Query>` -- and each document as `qwen3_document(d)` -- `<Document>` and the assistant turn's empty think block -- the model card's template for vLLM's `/v1/rerank`; `INSTRUCTION_CHAT` for the legacy chat path (`rerank_results`), `INSTRUCTION_CASE` («Given a legal case in Italian, judge whether the article of law governs the facts of the case») for the candidate pool (`score`, `RERANK_CANDIDATES`). Why: sent as before the scores came back near flat -- on an invented theft case the theft article 0.40, two unrelated ones 0.11 and 0.10; in the format 0.99, 0.0002, 0.0001 -- and the candidate pool's measure failed (4 keys out of the cap, mean rank 13.3 -> 41.4). The measure on this code: no key out, 1 in, mean rank 13.3 -> 5.3, 1.67 s a case. `RERANK_CANDIDATES` stays off by default; the legacy path (`RERANKER_ENABLED`) reorders differently once this code runs. |

## 6. Which copy sets what

This section covers which file sets the flags in each copy. Only the code defaults are documented here; check the
files on the server for the values actually set.

| Copy | Environment source |
|---|---|
| Live, `/opt/chatbot` | `/opt/chatbot/.env`, loaded at import (see "How flags are read"). |
| Test copy, `/root/v38`, through `scripts/serve_test.sh` | Exports every `KEY=VALUE` line of `.env.v45` (or `ENV_FILE`), then also exports `INTERACTIVE_FLOW=true`, `TOPIC_STEP=true`, `TOPIC_TABLES=true`, `INTERACTIVE_CASE_FIRST=true`. Because these are exported before Python starts, they win over any `.env` that python-dotenv also finds. No LLM setting is overridden: the model is the one in `.env.v45`. The script refuses to run from `/opt/chatbot*` and refuses port 8010. |
| `scripts/promote.sh` (live ← test) | Copies the boolean flags of `/root/v38/.env.v45` into `/opt/chatbot/.env`. That means lines `KEY=true\|false\|yes\|no\|on\|off` whose key does not start with `LLM_`, `EMBEDDING_`, `NEO4J_` or `STRIPE_`. It never copies LLM settings. Each change is printed (`scripts/promote.sh` step 3). |
| `scripts/nightly_sim.py` | Loads `--env` (default `.env`). The docstring requires the server's environment with `LAWYER_METHOD=true`, `CASE_FIRST_SINGLE_SHOT=true` and `LLM_THINKING=per_call` (except in `--answers` mode, which needs no model and no database). |
| `scripts/diagnose_long.py` | Loads `--env`, then applies `--set NAME=VALUE`. `--interactive-sim` defaults `INTERACTIVE_FLOW=true` and `INTERACTIVE_CASE_FIRST=true`. `--interactive-sim --single-shot` defaults `CASE_FIRST_SINGLE_SHOT=true` and `INTERACTIVE_CASE_FIRST=true`. A `--set` of the same name wins. With `VOTE_POOL_ENABLED` and no readable `VOTE_POOL_IDF_FILE`, it computes the counts once and sets `VOTE_POOL_IDF_FILE` for its child processes. |
| Tests (`tests/conftest.py`) | Every name in `FLAGS` (the 95 from `_flags()`) is unset before each test. A test that needs a flag sets it with `monkeypatch.setenv`. |

### Turning on `RERANK_CANDIDATES` (v79.19.25, off by default)

Only on code 79.19.27 or later (79.19.25-26 send the request the model scores near flat) and after its measure
passes (`/root/r791910/rerank_measure.py` on the saved pools, the reranker service up). Deploy, the `.env.v45` line
and promote are Flav's commands.
- **Test copy:** add `RERANK_CANDIDATES=true` to `/root/v38/.env.v45` and restart `scripts/serve_test.sh`. A line in
  `.env.v45` is a boolean flag `scripts/promote.sh` copies to live at the next promote: take it out first if live
  should stay off.
- **Live:** add `RERANK_CANDIDATES=true` to `/opt/chatbot/.env` (or let `promote.sh` copy it from `.env.v45`), with
  `RERANKER_URL` and `RERANKER_MODEL` naming the service as `.env.v45` does (`http://185.199.24.32:8002/v1/rerank`,
  `qwen3-reranker-8b`; `RERANKER_URL` is read at import and its code default is an old host), then restart the
  service (`systemctl restart`, as `promote.sh` step 5 does). `RERANKER_ENABLED` is the legacy chat path's reranker, a
  separate switch: leave it as it is.
- **Check:** each case-first answer logs `rerank_candidates` {n, seconds, moved_into_cap, moved_out_of_cap}; a
  `rerank_candidates.fallback` line means the service did not answer in 5 s and the answer used today's order.
