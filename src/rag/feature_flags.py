"""On/off switches for retrieval and answer behaviour, read from the environment.

Read on every call (.env is loaded at startup, so a change needs a restart).
Only true/false values count (1/0, yes/no, on/off also accepted); anything
else falls back to the default, so a typo never switches a feature on.

  LEGACY_LAW_HINT_FALLBACK     true:  today's document lock (round 3, item 1)
  ISSUE_SPOTTING_ENABLED       false (item 2)
  APPLICABILITY_CHECK_ENABLED  false (item 3)
  STRATEGY_DRAFT_RULES_ENABLED false (item 4)
  SCOPED_DOTTRINA_ENABLED      false (item 5)
  CASE_ANALYSIS_ENABLED        false: structured fact model + per-issue exact
                                fetch/search in run_case_analysis_pipeline,
                                any document (not just the six codes) —
                                replaces _analyse_case/_select_articles with
                                _analyse_case_v2/_select_articles_v2 there.
                                Not yet wired into the rag route's graph.
  CASE_POOL_FUSION_ENABLED     false (requires CASE_ANALYSIS_ENABLED): adds
                                a ranked pool on top of _select_articles_v2's
                                own selection — that selection (CURRENT)
                                union raw-text search (BASELINE) union
                                distilled-bullet search (DISTILL), ranked by
                                fusion and capped — see
                                _select_articles_fusion.
  HEADING_INDEX_ENABLED        false: resolves an institution against a
                                dedicated vector index over every primary
                                Section's titolo_articolo, by meaning
                                rather than shared words, when the word/
                                stem title-match fails — see
                                _heading_index_match and scripts/
                                build_heading_index.py (not built here;
                                that script has the exact CREATE VECTOR
                                INDEX statement and a size/time estimate).
  STRUCTURED_ANALYSIS_ENABLED  false (requires CASE_ANALYSIS_ENABLED): the case
                                analysis in two short calls instead of one --
                                the facts sentence by sentence, in neutral
                                form, then a fixed grid for the case's area
                                (penale / civile / amministrativo), each slot
                                pertinent or not, with the institution in
                                words for the pertinent ones. Same output
                                shape as _analyse_case_v2; falls back to it on
                                any failure. See _analyse_case_structured.
  ISSUE_CHECKLISTS_ENABLED     false: appends general issue checklists, by
                                area (penale, obbligazioni e contratti,
                                diritti reali e possesso, successioni,
                                diritto amministrativo), to _analyse_case_v2's
                                own prompt — methods to check for, never
                                article numbers, and only ones the facts
                                actually raise. Targets the generalisation
                                gap the held-out set found: the model's own
                                "questioni" never raising an issue at all,
                                so there was nothing for retrieval to search
                                on. See _ISSUE_CHECKLISTS_BLOCK.
  FUSION_CLEAN_ENABLED         false (acts only with CASE_POOL_FUSION_ENABLED):
                                the fusion pool's raw-text and bullet
                                searches on primary documents only, minus
                                books, templates and contract models by name
                                -- scripts/exp_distill.py's FUSION_CLEAN.
  CASE_FRAME_ENABLED           false: one call before the case analysis
                                reads the case's frame (facts, procedural
                                posture, areas, explicit questions, central
                                issues); fed to the analysis, searched as
                                its own queries by the fusion pool, the
                                questions given to the draft. See _case_frame.
  METHOD_CANDIDATES_ENABLED    false (acts only with APPLICABILITY_CHECK_
                                ENABLED): the method articles of the case's
                                areas and the procedural articles of its
                                posture (src/rag/method_candidates.py) added
                                as candidates, then filtered by the check.
  DRAFT_CITATIONS_ONLY_ENABLED false: the sources returned with a parere are
                                only the articles and rulings its text cites
                                (with their code / by name or number), not
                                every retrieved candidate. See _draft_sources.
  CLIENT_STANCE_CHECK_ENABLED  false: one call (temperature 0) checks section
                                3 for arguments that favour the other side;
                                if any, section 3 is rewritten once with that
                                list. See _check_client_stance.
  CHAT_KEEPALIVE_ENABLED       false: /api/chat replies not ready after 10 s
                                are streamed (a space every 20 s, then the
                                JSON) so Vercel's 120-second limit on a
                                silent server never cancels a long strategy.
                                See src/chatbot/api.py, chat().
  PLAN_THEN_WRITE_ENABLED      false: the parere as a plan (client, central
                                question, per issue articles, rulings by full
                                reference, argument, objection, rebuttal),
                                checked for the client's side, then six
                                sections written in parallel from it, with the
                                practical checks of the case's posture and
                                area; rulings named by their full reference
                                ("Cass. pen., sez. V, sent. n. 190/2026").
                                Falls back to the one-call parere on any
                                failure. See src/rag/plan_then_write.py.
  RULING_CARDS_ENABLED         false: the strategy's rulings chosen first from
                                the precomputed ruling cards in the files of
                                RULING_CARDS_FILES (comma-separated JSONL,
                                scripts/exp_ruling_cards.py), by the case's
                                central articles, keywords and the client's
                                side; each passage led by the card's outcome,
                                side and verified quote. See ruling_cards.py.
  PLAN_KEEP_APPLICABLE_ENABLED false (acts with PLAN_THEN_WRITE_ENABLED): the plan
                                keeps every article the applicability check let
                                through (in the case's areas): placed under an
                                issue or in a last "Altre norme rilevanti" one,
                                never removed by the plan check, up to 7 issues,
                                each discussed by name in sections 3 and 4.
                                See plan_then_write.py.
  VOTE_POOL_ENABLED            false (acts in the fusion pool, CASE_POOL_FUSION_
                                ENABLED): the articles cited by the rulings most
                                similar to the case's facts, IDF-weighted (the
                                cards' applied ones where a ruling has a card),
                                joined to the pool as VOTE_POOL_MODE says
                                (append:N or rrf:W_POOL:W_VOTE); VOTE_POOL_K
                                rulings' sections per channel, VOTE_POOL_IDF_
                                FILE for the counts. Tagged _vote: checked for
                                applicability, never removed by the plan check.
                                See vote_pool.py.
  QUALIFICATION_CHECK_ENABLED  false: every cited article outside the case's
                                area/posture lists is checked, by its real
                                heading, against the use the draft makes of
                                it; a mismatch is flagged [DA VERIFICARE: l'art.
                                N riguarda «...»]. See _check_qualifications.

The five below came from scripts/diagnose_long.py's run of 25 Oct (33 long cases):
  CHECKLIST_GATED_ENABLED      false: the method lists and the practical checklist
                                only for the case's verified area x posture (a
                                posture of another family than the areas' is
                                dropped); the lists' candidates pass the
                                applicability check or go; a checklist item only
                                if every article it names went through the check;
                                mediation steps only before a civil suit. See
                                method_candidates.case_lists, practical_checklist.
                                gated_checks.
  FRAME_SANITY_ENABLED         false: a criminal proceeding, conviction or an offence
                                the text asks about puts "penale" among the frame's
                                areas and turns a civil or "altro" posture into a
                                criminal one; the areas are then uncertain and the
                                vote's area filter drops no code. See _sane_frame.
  RESOLUTION_STRICT_ENABLED    false: an institution is not resolved through a
                                generic rubrica alone ("Risarcimento dei danni",
                                "Prescrizione") unless the model's own number names
                                that article; a full-text resolution counts only
                                when the rubrica shares a word with the institution.
                                See _resolve_institution.
  CHECK_PRIORITY_ENABLED       false: the applicability check's 36 slots go to the
                                voted articles, then multi-signal ones, then the
                                rest, the method lists last; an article left
                                unchecked is removed. See _filter_applicable_articles.
  PLAN_KEEP_CHECKED_ENABLED    false (acts with PLAN_THEN_WRITE_ENABLED): every
                                article the check judged applicabile or
                                alternativa is in the plan, grouped by issue, up
                                to 7 issues; never removed by the plan check. Over
                                PLAN_KEEP_APPLICABLE_ENABLED when both are on. With
                                CHECK_GRADED_ENABLED: only grades 2-3 and the
                                articles resolved for a central issue, each followed
                                by the cross-references its text cites, at most 14,
                                none forced into a catch-all issue (_forced); the
                                sections get each forced article with its issue, to
                                cite it only there, and lose any citation their own
                                material lacks and the case does not name (the
                                sentence rewritten without it, or dropped:
                                _cite_only_material). See plan_then_write.
  CITATION_CLOSURE_ENABLED     false: after writing, every article cited outside the
                                case's material is read by number and checked
                                against its sentence: compatible, it becomes
                                material and a source; not found, incompatible,
                                outside the case's areas or unresolved, the
                                citation goes. See citation_closure.py.
  PLAN_ARTICLES_COVER_ENABLED  false: after writing, a plan article graded 2 or more
                                that no section cites gets one or two sentences
                                from its text in its issue's section, through the
                                same checks. See plan_then_write.cover_plan_articles.
  CHECK_GRADED_ENABLED         false (acts with APPLICABILITY_CHECK_ENABLED): the
                                check grades each article 0-3 (0 unrelated or
                                another area, 1 tangential, 2 an issue of the case,
                                3 its central question) with the issue it serves,
                                from its rubrica and first 400 characters, for
                                every article (GRADED_MAX_CHECKED sets a limit,
                                for an A/B) (one found by the vote or by two or
                                more channels: a doubt between 1 and 2 goes to 2);
                                grade 0 leaves the pool before the prompt. Articles without a grade (skipped, a cut
                                reply, a failed call) go once more in smaller
                                batches; still none, they stay as "non valutato":
                                not removed, not counted as passing, not kept by
                                the plan. See _GRADED_SYSTEM, _graded_verdicts.
  FLAGGED_REMOVE_ENABLED       false: after the draft, a citation QUALIFICATION_CHECK_
                                ENABLED finds incompatible with the article's rubrica
                                is removed (the sentence rewritten without it, or
                                dropped; a heading "**Art. N ...**" with its paragraph),
                                unless the pipeline has its own evidence for the
                                article (named in the case, forced into the plan,
                                graded 2-3, voted, two or more channels, central):
                                then it stays, its mark dropped when the check calls
                                the mismatch only the rubrica's wording. And an
                                article of a document that is not a law (maxims,
                                books, contract models; a CCNL unless the case is
                                about one) is not cited. See _check_qualifications,
                                _citation_hygiene. A removed citation takes its whole
                                sentence (never a rewriting, which left fragments: the
                                live answer of 26 Oct), here and in the sections' own
                                citation check; then a "Questa disposizione ..." with
                                no norm before it under the same heading, an "Inoltre,
                                conferma che ..." with no subject and an empty tail
                                ("..., in conformità.") go too (drop_dangling, also on
                                every section with WRITER_RULES_ENABLED or the graded
                                discipline; logged as case_analysis_dangling).
  GRADER_EVIDENCE_ENABLED      false (acts with CHECK_GRADED_ENABLED): the grader sees
                                per article what found it (the searches, how many
                                similar rulings apply it, a central issue, the area),
                                with the rule "applied by 3+ similar rulings and of
                                the case's area: at least 2", grades it per numbered
                                issue of the case by how directly it governs it (the
                                worked examples only with GRADER_EXAMPLES_ENABLED, off);
                                PLAN_KEEP_CHECKED forces up to 18,
                                offered to the plan by issue. scripts/grader_bench.py
                                compares the prompt versions on a run's saved pools.
  FACT_SIGNALS_ENABLED         false: one call reads the case's facts in a fixed
                                schema (parties and roles, property history,
                                possession, visible works, dated events, injuries,
                                money, contracts, proceedings, questions); the code
                                computes the legal terms from the dates (possessory
                                year, usucapione, prescrizione, querela, appeals,
                                TAR, guarantees) and fires the general rules of
                                src/rag/fact_signal_rules.yaml within the frame's
                                areas, whose institutions join the frame's central
                                issues and resolve only within each rule's article
                                ranges (mandatory for every rule), to an article whose rubrica shares a word
                                with them; the terms go to the plan and the
                                procedural section as facts, run to the case's own
                                present date (never the real today). See
                                src/rag/fact_signals.py, scripts/export_fact_rules.py,
                                scripts/fact_signals_bench.py.
  WRITER_RULES_ENABLED         false (acts with PLAN_THEN_WRITE_ENABLED; the review also
                                on a one-call parere): the sections cite an article only
                                where it supports an argument (never "every plan
                                article", never "non pertinente/non applicabile"); the
                                burden of proof only where the norm allocates it, in
                                its words; no conduct, knowledge or intent the case does
                                not state; facts favourable when they ground the client's
                                claim; a word budget per section, a cut section written
                                again or trimmed; no deep-dive links. After writing: a
                                sentence citing an article only to say it does not
                                apply, or a burden template whose norm allocates
                                nothing, is dropped; a sentence asserting a party's
                                conduct, knowledge or intent the case does not hold is
                                logged (arguments, quotes of the case, of a norm or a
                                ruling, citations and evidence lists never count), and
                                marked "[fatto non indicato nel caso: da verificare]"
                                only with FACT_MARK_INLINE_ENABLED (default off); one
                                proposing an
                                action against the client or a co-client is dropped
                                (their negligence is only the opponent's defence). A
                                party with several roles is examined for each. The plan
                                check and the qualification check (which reads the
                                article's opening text) reject an article about the
                                inverse situation; the qualification check removes it
                                even when protected, unless the case names it. Logged
                                as case_analysis_writer_rules. See plan_then_write.
  FACT_REGIMES_ENABLED         false: the typed facts (FACT_SIGNALS' extraction, run
                                also with that flag off) qualify the parties (a natural
                                person contracting for private use with a business is a
                                consumer; a public body; a public official), whose
                                special regimes (consumer guarantee, consumer's forum,
                                unfair terms; the notion of public official) join the
                                central issues; every applicable term of the term table
                                is stated with its article, DA VERIFICARE when the case
                                gives no dates; the accertamento tecnico preventivo
                                (696/696-bis c.p.c.) for defects or evidence that may be
                                lost and the art. 700 c.p.c. for safety or urgency are
                                offered to the plan and the procedural section, with
                                their texts. A person's death or injury by negligence
                                brings the criminal route (589/590 c.p., querela, parte
                                civile, 2947 co. 3 c.c.) also in a civil case; a death,
                                the heads of damage (iure proprio, iure hereditatis,
                                the insurers); a party with several activities, each
                                role. The procedural section treats each block it gets
                                (terms, tools, criminal route, heads of damage; the measures of art. 614-bis
                                c.p.c. when the client asks for a sanction or a penalty
                                against who does not comply) in its
                                own paragraph, is written once more if it leaves one
                                out; offered vs written logged as
                                case_analysis_material_use. A claimant client (seeks damages or an action)
                                with no claim received gets a claimant frame and no
                                "respond to a claim" checklist item. See
                                fact_signals.qualify_parties, procedural_tools,
                                claim_posture. v48: art. 696-bis c.p.c. only with a damages or credit claim among the
                                facts (696 alone for the state of places); a possession's start for usucapione never a
                                sale's, a contact's or a closure's date, and none left: "inizio del possesso da
                                accertare", the writer told the ventennio is not matured and a sentence saying "oltre
                                vent'anni" flagged (plan_then_write._case_statement).
  STRICT_ARTICLES_ENABLED      false (the lawyer's review, 26 Oct): an institution's
                                article found by one of the issue's keywords, not by its
                                own name or number, or by full text, counts only if its
                                rubrica shares a word with the institution beyond the
                                generic ones (garanzia -> 492 c.c., responsabilità
                                civile -> 1917 c.c., risarcimento -> 2767 c.c.
                                refused); an institution a code table names the article
                                of is that article, also when the analysis names it
                                itself (foro del consumatore -> art. 33 Cod. cons., with
                                its note to the writer). Round 3: "prestazione" is a
                                generic word too (2116 c.c.); with FLAGGED_REMOVE_ENABLED,
                                a citation the qualification check flags but the pipeline's
                                evidence keeps (graded, forced, voted, channels, central --
                                not named in the case, not a procedural tool) gets one call
                                on the case and the article's full text: governing no
                                question of the case, it is removed (_second_opinion).
                                With this flag or FACT_SIGNALS_ENABLED, an institution
                                matching an article only on a generic rubrica word
                                ("usucapione", "prescrizione", "accessioni") resolves
                                only inside that word's chapter of the code: never art.
                                2689 c.c. for usucapione (fact_signals.
                                GENERIC_RUBRICA_RANGES).
  RULING_FIT_ENABLED           false (the lawyer's review, 26 Oct): before the plan, one
                                call asks what each ruling can serve for: a fact the
                                case describes meets its conditions ("fatti", which
                                fact), a general rule on a question the case raises
                                ("regola"), a step the client can take now ("passo"),
                                or nothing ("nessuno": another question, or facts the
                                case does not describe). Nothing, or a "fact" not in the
                                case's words, and the ruling goes; each kept one
                                reaches the plan and the writer led by its use. Logged
                                as case_analysis_ruling_fit. See _ruling_fit. A kept
                                ruling whose outcome or principle goes against the
                                client's position (its card's role when carded, else
                                "verso" in the same call) is adverse: out of the plan's
                                supporting rulings into the issue's "pronunce della
                                controparte", cited only in the objection with the
                                reply; a written sentence citing it with no objection
                                or reply word is dropped (case_analysis_adverse_rulings).
  REVIEW_FIXES_ENABLED         false (the lawyer's review, 26 Oct; acts with
                                PLAN_THEN_WRITE_ENABLED and FACT_REGIMES_ENABLED): the
                                inquadramento names the facts that decide the case
                                instead of labelling each one; the procedural section
                                writes every item of each block (iure hereditatis);
                                after the review, a sentence stating as certain what the
                                case does not say about a deadline, a report, a party's
                                proof, knowledge or concealment, or how soon a death
                                came, is rewritten as a condition
                                (case_analysis_unsupported_claims); a sale whose seller
                                stepped in to repair gets the recognition of the defect
                                (1495 co. 2, 2944 c.c.) as a central issue with art.
                                1495 c.c. and as a note on the terms; no art. 700 c.p.c.
                                after a death. Round 3: the consumer read from wider
                                private-use words (diporto, svago, vacanze, ospiti ...),
                                and with no purpose extracted from those words in the
                                events or contracts of a natural person whose occupation
                                has nothing to do with the purchase; the rewrite never
                                touches a sentence stating a condition or restating a
                                cited article's text; a criminal route still missing after
                                the rewrite gets its standard paragraph. See plan_then_write.
                                rewrite_unsupported, standard_blocks, fact_signals.
                                _recognition_note, _private_cues. Round 4 (the live
                                answer of 26 Oct): a right the facts show already
                                acquired (a fact rule marked acquired_right, or the
                                analysis) is argued first, its recognition and
                                protection; a constitutive remedy (passaggio coattivo)
                                last, "In via subordinata"; each explicit question of
                                the request has its own answer and treatment (the plan
                                made once more when one lacks it, the answers section
                                once more when it leaves one out); issues on the same
                                governing article or with near-identical titles merged;
                                an evidence list identical to an earlier one replaced by
                                a reference. See order_for_acquired, explicit_questions,
                                merge_duplicate_issues, dedupe_evidence.
                                v48: the plan's main remedy article (its first outside the subordinate issues and the
                                rule rows whose text lists 3+ remedies, split on "può" / "oltre": 1079 c.c.) has every
                                remedy in the plan's answers and in the writer's material, to address each; logged as
                                case_analysis_plan_remedies.

  ANSWER_INVARIANTS_ENABLED    false (27 Oct): one general layer of checks on every strategy
                                answer after its sections are written, each logged found /
                                fixed / remaining (case_analysis_invariants): I1 every cited
                                article is checked material (graded 2-3, user-named, an
                                offered procedural tool, a computed term's article), else its
                                sentence goes; I2 every citation compared with its article's
                                rubrica and text, a mismatch removes the sentence (graded 3 or
                                user-named: the clause, else a "(da verificare: ...)" mark);
                                I3 an institution of the chapter table (usucapione 1158-1167
                                and 1061, servitù 1027-1099, possesso 1140-1172, passaggio
                                coattivo 1051-1055, ...) resolves only inside its chapter, the
                                model's number too, else the best rubrica inside it (fact
                                rules too); I4 a cited ruling shares a substantive article
                                with the answer by CITES, has a substantive holding, and if
                                adverse sits only in an objection or reply; I5 no internal
                                tokens (status labels, ids, placeholders, "1158.0.0"), the
                                terms given to the writer in plain Italian; I6 one call per
                                section rewrites ungrammatical sentences, refused if a
                                citation number changes; I7 a duration stated must be in the
                                term table, the case or the cited article's text. See
                                src/rag/answer_invariants.py.

Evidence tiers (27 Oct, src/rag/evidence_tiers.py; no flag of their own): computed in the fusion pool
(CASE_POOL_FUSION_ENABLED) and carried on each row -- T1 named in the case, resolved from a fired fact rule (or a
procedural tool the facts call for), exact rubrica match of an analysis institution; T2 applied by 3+ similar rulings
or found by 2+ channels; T3 one channel. Inside each step's own flag: every capacity limit (the fusion cap, the
checked slots, the plan's forced list -- now 18 --, the prompt's trimming and refill) orders by tier, grade, fusion
rank and never drops a T1/T2 candidate (past a limit it stays, ungraded or unforced); a T1/T2 article is removed
(grade 0, incompatibile, qualification mismatch, second opinion) only by two agreeing judgements or a contradicting
fact found in the case, else demoted (never forced into the plan, still the writer's); the forced list orders by
grade, tier, fusion rank, article id. Logged as evidence_tiers, evidence_cutoff, evidence_removal.

The three below are the source-tiered retrieval (26 Oct): the AUTHORITY tier is the primary
documents (codes, laws), the INTERPRETATION tier the rulings, filtered by what the authority found.
  ROUTER_ENABLED               false: each chat request is classified narrative (a fact pattern:
                                several sentences, two or more parties, a sequence of events,
                                and a request for action, an opinion or a parere), direct (a
                                question about a norm, an institution, a term or a procedure),
                                ccnl (a collective agreement, or an employment question that
                                needs one: its own path with CCNL_PATH_ENABLED, else tagged,
                                today's path) or document (an upload: its
                                own path) -- by signals first, one short LLM call only for a
                                tie; logged with its reasons (route_chosen, chat_route). The
                                intents that decided before keep precedence (defensive draft,
                                generation, a calculation pending or asked for); a "rag"
                                request routed narrative goes to the strategy pipeline. In the
                                pipeline the case frame must confirm a narrative (two or more
                                parties and events), else it is treated as direct. See
                                src/rag/query_router.py.
  PRIMARY_FIRST_ENABLED        false: on a direct question (all graph turns without the
                                router), every article-finding node of the chat's graph keeps
                                only primary and special documents' rows, each node's hits
                                logged by type (source_tier_hits, nothing else may be left);
                                the rulings join only at the synthesis, those whose Sections
                                CITE an article the answer is built on (Cassation boilerplate
                                excluded), by similarity to the question, no vote. Scored by
                                tests/eval_narrative.py --direct. See src/rag/source_tiers.py.
  HYBRID_NARRATIVE_ENABLED     false (acts in the fusion pool, CASE_POOL_FUSION_ENABLED; on a
                                request routed narrative, every strategy run without the
                                router): the rulings similar to the facts are read first as a
                                map -- the issues their cards decide and the analysis' issues
                                searched in the primary documents as one more signal, the
                                articles they apply only hypotheses, in place of the vote: a
                                hypothesis is a candidate when it exists in the primary corpus
                                and a primary channel finds it (it then passes the cap) or 3+
                                of the top similar rulings of the case's area apply it; graded
                                like any article. Every article row is from a primary document
                                (source_tier_hits "authority"). The writer's rulings are those
                                citing at least one article kept by the check, by similarity
                                to the facts x articles shared, then RULING_FIT. See
                                source_tiers.ruling_map, _support_rulings.

  ARTICLE_RELATIONS_ENABLED    false (relations agent v0, 28 Oct; acts in the fusion pool): reads
                                ARTICLE_RELATIONS_FILE, which scripts/maint_relations.py builds
                                from the civil ruling cards, the CITES edges and the Codice
                                Civile's texts (it never writes the graph): after the cap, up to
                                6 c.c. articles related to the named, resolved and first 5 fused
                                candidates (applied together by the same rulings, cited
                                together, named by the article's text), and in a civil case up
                                to 4 whose rulings' profile matches the case. Never a signal,
                                never exempt: graded like any candidate; tagged _related with
                                why; logged as article_relations_added. Measured with
                                scripts/relations_compare.py. See src/rag/article_relations.py.
  CCNL_PATH_ENABLED            false (28 Oct, after scripts/audit_ccnl.py): a turn the router routes
                                ccnl (decided by its signals, with or without ROUTER_ENABLED; a
                                pending turn or a calculation asked keeps the graph) is answered from
                                the agreement: the contract from the sector index (517 sectors, common
                                names, a variant the text does not settle used as an assumption to
                                confirm), the version in force at the case's date (the Testo
                                Consolidato covering it, else the latest CCNL; the later accordi /
                                verbali / rinnovi, a signed one over an ipotesi), the clauses inside
                                those documents only (v2 cosine + lexical, grown to their neighbouring
                                Sections, cited by "Art. N - Title"; pay rows read, never inferred;
                                the provider's watermark stripped), the primary labour law of the
                                topic and the rulings citing it. Paraphrase only: a passage copied
                                from a clause is rewritten once, then dropped; an amount not in the
                                material goes with its sentence. Falls back to the graph when no
                                contract is found or on any failure. Logged as ccnl_route,
                                ccnl_contract, ccnl_version, ccnl_clauses, ccnl_framework, ccnl_path.
                                Scored by tests/eval_narrative.py --ccnl. See src/rag/ccnl_path.py.
  PROTECTED_PARAPHRASE_ENABLED false (29 Oct): protected sources are never reproduced, on every answer path (the
                                chat's synthesis, the strategy writer, the CCNL path, document generation and
                                analysis). Protected: document_type special and ccnl, the documents named in
                                PROTECTED_DOCUMENT_NAMES / PROTECTED_DOCUMENTS_FILE (exact names; candidates
                                from scripts/protected_candidates.py), and any non-primary document whose text
                                carries a reproduction notice -- each row marked at retrieval. The writer gets
                                them tagged with a rule (paraphrase, cite by reference, never quote; short
                                figures as data); every answer is post-checked against the protected texts used
                                (10+ consecutive words or 3-shingle Jaccard >= 0.5: rewritten once keeping its
                                numbers, else dropped); notices stripped everywhere; the sources shown (chat
                                response, saved session, section endpoint) give a protected document's reference
                                only, primary law keeps its text. Counted with the flag off too (logged
                                protected_paraphrase / protected_sources_shown), reported by tests/
                                eval_narrative.py --direct / --ccnl, scripts/diagnose_long.py and scripts/
                                dryrun_strategy.py. See src/rag/protected_sources.py.
  COMMA_MATERIAL_ENABLED       false (29 Oct, after scripts/fetch_audit.py on run 0812: granularity the largest
                                measurable defect): an article reaches the writer as its commi ("N.k.0" Sections,
                                else its text split), labelled "(co. K)", not as its first N characters: within
                                the same per-article budget the commi whose words best match the issue it serves
                                (the analysis question before the plan, the plan issue after), the left-out ones
                                listed, a comma the case or the plan names always given -- read before the
                                sections when the row lacks it (one read, no model call). Logged per writer call
                                as comma_material (which commi of each article were given), comma_material_plan,
                                comma_material_fetched. Measured by scripts/fetch_audit.py ("comma not given /
                                beyond the truncation", target near 0). See src/rag/comma_material.py.
  ARTICLE_CARDS_ENABLED        false: the writer reads an article's card (ARTICLE_CARDS_FILE, default data/
                                article_cards.jsonl, from scripts/article_cards_bulk.py): instead of the text for an
                                article over its budget, beside a short text for the others. Only cards with no check
                                raised and made from this very text; the reviews still read the official text. See
                                src/rag/article_cards.py.
  GROUNDED_REVIEW_ENABLED      false (30 Oct, after scripts/fetch_audit.py on run 0812, judged: 28% of the
                                rule-sentences not in the writer's material, 27% of the cited claims on an
                                article never given): after the sections, each section's rule / institution /
                                procedure / holding sentences judged against that section's own material
                                (temperature 0, batches, fetch_audit's own judge). Not supported: an article it
                                cites that the material lacks is read (one read) and the sentence judged again
                                with it; otherwise rewritten from the material when it supports a version, else
                                as a pointer ("va verificata la disciplina dell'art. ...") keeping every
                                citation; dropped only as filler citing nothing. Supported sentences are never
                                touched. Logged as grounded_review. See src/rag/grounded_review.py.
  GROUNDED_REVIEW_STRICT_ENABLED false (30 Oct, gr-off vs gr-on: memory 31% -> 25% only, rubrica-incompatible
                                45 -> 68, extra citations 9.2 -> 11.0): with GROUNDED_REVIEW_ENABLED, an article
                                outside the section's checked material (its material's articles graded >= 2, named
                                in the case, or offered as a tool or term) is never fetched nor pointed to; the
                                sentence is rewritten from the material without that citation, or dropped.
  GROUNDED_REVIEW_POLICY       "rewrite" (31 Oct; not a boolean): with GROUNDED_REVIEW_ENABLED, "abstain" replaces
                                every not-supported law / case-law / procedure sentence with "Non ho trovato nei
                                testi disponibili la disciplina di <topic> (<article>): da verificare." -- no fetch,
                                no rewrite; the article kept only inside the checked material; consecutive ones one
                                line per topic. Supported sentences and applications untouched.
  FACT_ISSUES_ENABLED          false (30 Oct, fetch_audit "captured but lost": 88% of 298 lost at "article
                                resolved", 258 captured only as a fact): one call after the frame and the typed
                                facts names, per decisive fact, the institutions it raises (heading words, code,
                                area, the client's role; never a number), at most 8, added to the frame's central
                                issues with their fact; the existing resolver takes them. Logged as
                                case_analysis_fact_issues and case_analysis_fact_institution. See
                                src/rag/fact_issues.py.
  FACT_ISSUES_EVERY_FACT_ENABLED false (31 Oct, live run aw-20261030-1821: 119 lost expected articles had their
                                trigger captured only as a fact): with FACT_ISSUES_ENABLED, at least one institution
                                per decisive fact (two at most), the cap scaled with the case (the frame's facts, or
                                one more per 4000 characters; 8 to 16), each fact's first institution kept before
                                any fact's second. See src/rag/fact_issues.py.
  FACT_ISSUES_RESOLVER_V2_ENABLED false (31 Oct, fact_loss_report on the live run: of 119 articles lost at "article
                                resolved", 106 had an institution named from their fact, 46% resolved to other
                                articles, 43% to nothing): with FACT_ISSUES_ENABLED, each institution named as
                                precisely as a code heading, a liability with its relationship (contractual /
                                extra-contractual / criminal / administrative, who to whom); a generic, Latin or
                                relationship-less name renamed once, else dropped. Resolved by fact_resolver.py
                                within its code -- heading index, heading and text full text, top 5 each; the core
                                article(s) by heading (half the specific words, two at least), related ones beside
                                them by text, at most 3; refused outside its chapter; never through a generic word.
                                Only a core article is T1, takes no forced slot and gets its institution's plan
                                issue (merged with one already holding it); a related or text match is an ordinary
                                T2 candidate. Logged per institution: candidates, kept, core, refused with reason.
  ANCHORED_WRITING_ENABLED     false (30 Oct, fetch_audit's provenance by section): the plan names each issue's
                                passages (an article's comma, a ruling), numbered [A1]... once the plan is final
                                (a norm without one gets its best-matching comma); every section -- Risposte ai
                                quesiti and Conclusioni too, which had only the plan -- gets those passages, the
                                procedural section its own and its stage's procedure vocabulary; each rule-sentence
                                ends with its anchor. After the sections, code checks each: the anchor exists, the
                                article or ruling cited is the anchor's, content-word overlap >= 0.15 or half the
                                anchored article's rubrica words. Only statements of the law or of case law are
                                checked; a failing one citing a checked article (graded >= 2, named, a tool's or
                                a term's) is rewritten from that article's passage, else kept -- never removed;
                                case law without a ruling anchor of its section is restated as its article's rule,
                                else removed; one whose every citation is outside the checked material loses the
                                citations (removed only if no sentence is left); the rest rewritten, else kept.
                                An application of a rule to the case's facts is never removed, an article it cites
                                outside its section's and the checked material loses only the citation. Anchors
                                stripped. Logged as anchored_writing. See src/rag/anchored_writing.py.
  ROLE_BLOCKS_ENABLED          false (30 Oct, fetch_audit's role mechanism on run 0812): the criminal profile of a
                                personal harm and the criminal postures' checks follow the client's side -- for
                                the accused, defences, procedibility, the offended party as parte civile against
                                the client, the civil exposure and art. 2044 c.c.; for the offended party, the
                                querela, the parte civile (art. 76 c.p.p.) and the offended party's rights in the
                                proceedings. Unknown side: unchanged. See fact_signals.fit_to_role and
                                practical_checklist.VICTIM_POSTURE_CHECKS.
  PLAN_RULE_INCLUDE            false (v45, diagnose_long's NOT_IN_PLAN stage; acts with PLAN_THEN_WRITE_ENABLED): after
                                the plan's own steps, an article of the draft prompt's material that no plan issue
                                holds, no fired rule excludes and check_plan did not remove is added by rule, no call:
                                grade 3 always, grade 2 only when one of frame/distill/institution found it (v46; an
                                ungraded row exempt by heading or as a cross-reference counts as grade 2; grade 1 when two
                                distinct signals of frame/distill/institution/ruling_applied found it; grade 0 never). Under the
                                issue sharing most words with the grader's issue for it (else its rubrica), else under
                                a last "Ulteriori norme applicabili" issue; tagged plan_source "rule", never forced into
                                a paragraph by PLAN_ARTICLES_COVER. Logged as case_analysis_plan_rule_include (inserted
                                and skipped, with grade and signals). See plan_then_write.include_by_rule. v48: grade 1
                                at most 4 per case, most signals first, within 4,000 added tokens (the rest skipped,
                                "grade-1 cap").
  PLAN_PATCH_REDO              false (v46; acts with REVIEW_FIXES_ENABLED): when the plan review's only problems are
                                explicit questions without their answer, those answers are asked for alone (one call, 600
                                max_tokens) and added to the plan, no full plan redo; any other problem, or an answer not
                                given, the full redo as before. Logged as case_analysis_plan_patch. v48: the stance
                                check's opposing arguments go into the plan as made as objections with the client's
                                reply (one call, 800 max_tokens), no full _plan_json redo; a failed call or an argument
                                left without its issue, the redo as before. Full redo only for structural problems.
  EDGE_EXPAND                  false (v48; needs scripts/article_links.py --write's Unit and REFERS_TO graph): once the
                                prompt is fitted, a few one-hop neighbours of its articles and of the grade-3 rows,
                                anchors in order of grade then signal count; per anchor the 2 same-Sezione articles
                                nearest by number, the 2 articles it cites and the 2 citing it with the fewest inbound
                                REFERS_TO in the corpus; until 60 rows per case are sent to the check (new ones, and
                                rows it never graded), graded like any row, then the prompt fitted again. Channels
                                edge:sezione / edge:refers_to / edge:cited_by, signal "edge" plus "edge:2+ anchors" when
                                two anchors reach it (PLAN_RULE_INCLUDE counts them). Logged as case_analysis_edge_expand
                                (with ranks, where the cap stopped and the grading calls) and case_analysis_edge_reach
                                (prompt, plan, answer). Policy measured by scripts/edge_policy.py.
  PLAN_CAP                     false (v49; acts with PLAN_THEN_WRITE_ENABLED): the plan the writer reads holds at most
                                12 substantive articles (PLAN_CAP_MAX overrides; a procedural code's articles stay,
                                uncounted): those the user named always, then grade 3, grade 2 with two or more
                                retrieval signals, the rule insertions, the plan's others, each tier by signal count.
                                The rest leave the issues and stay in the material tagged available, for the citation
                                closure only: no writer's prompt names them (v50; v49 listed them in sections 3 and 4).
                                Logged as case_analysis_plan_cap (kept / available with tier, grade, signals). See
                                plan_then_write.cap_plan.
  POOL_GATE_AREA               false (v50): before the applicability check, a main code's candidate (c.c., c.p.c., c.p.,
                                c.p.p., c.p.a.) the case's areas do not allow goes unless the user names the article or
                                two channels found it. Areas: the frame's (else the analysis' own), each by
                                pool_gates.AREA_CODES -- penale c.p./c.p.p., amministrativo c.p.a., lavoro, tributario
                                and the civil areas c.c./c.p.c., "altro" nothing of its own; unknown or uncertain
                                (FRAME_SANITY): no gate. Laws outside the five codes (l. 300/1970, d.lgs. 81/2015, CCNL)
                                always pass. With either POOL_GATE flag, dedup first: one document's rows per (code,
                                article), a Section repeating a kept one's text merged. Logged as
                                case_analysis_pool_gates. Measured by scripts/pool_gates_sim.py. See pool_gates.py.
  POOL_GATE_LINK               false (v50; needs scripts/article_links.py --write's graph): before the check, a
                                single-channel row goes when no row found by two channels (or named) is in its Capo (a
                                Titolo without Capi: the Titolo) or linked to it by REFERS_TO, links through a hub (100+
                                citing articles) not counted. Never removed: the user's articles, heading matches,
                                cross-references, regime candidates, procedural tools, rows the frame or distill channel
                                found. Gated rows are not brought back by EDGE_EXPAND. Logged with the area gate.
  NORME_SCOPE                  false (v51; acts with PLAN_THEN_WRITE_ENABLED): "Norme e giurisprudenza" writes only the
                                questioni's primary norms -- graded 3, named by the user, a regime candidate's -- at most
                                8 (the user's first, then grade 3, then the regime's); the plan's other articles stay
                                for "Applicazione al caso" and the procedural section, never listed in section 3. No
                                primary norm: every plan article, as before. NORME_SPLIT halves the scoped set. Logged
                                as case_analysis_norme_scope. See plan_then_write.norme_scope.
  TOOL_CITES_PROTECTED         false (v51): a sentence citing a procedural tool's article (the criminal profile's
                                included) or a computed term's (2653, 696, 21 c.p.c., 102 c.p.c., 1158...) gets the plan
                                articles' protection: trimmed or kept, never dropped, by answer_tidy, final_checks and
                                anchored_writing. See plan_then_write.protected_tool_refs.
  USUCAPIONE_CONDITIONAL       false (v51): with a computed term leaving the possession's start unknown, a writer
                                sentence asserting the acquisition by usucapione or a matured possession ("acquisita",
                                "maturata", "oltre / superiore a venti anni", "ventennale compiuto", next to usucapione,
                                continuous use or possession) is rewritten to the conditional form after writing and in
                                final_checks ("acquisibile ... (se il possesso ventennale risulta compiuto: l'inizio del
                                possesso è da accertare)"). Logged as case_analysis_usucapione_conditional.
  CLOSURE_MATERIAL_ONLY        false (v50; acts with CITATION_CLOSURE_ENABLED): the closure's material is the pool's
                                rows, the procedural tools (the criminal profile's included), the computed terms, the
                                posture's procedural list and the case's own articles; any other citation -- a head of
                                damage's article with no other source, an article read in a ruling -- is removed with no
                                read and no check call, logged "not in material" (closure and ledger), never verified.
  NORME_SPLIT                  false (v48; acts with PLAN_THEN_WRITE_ENABLED): with more than 8 plan articles, "Norme e
                                giurisprudenza" written in two concurrent calls over disjoint halves of them (the
                                rulings with the first), each within 0.6 of the tokens and words; a half cut at its
                                length trimmed to its last sentence, never rewritten. Logged as case_analysis_norme_split.
  ROLE_FIT                     false (v48; acts with PLAN_THEN_WRITE_ENABLED): after the plan, one concurrent call per
                                substantive plan article graded >= 2 asking whom it works for (cliente / controparte /
                                entrambi), from client_side, the parties' roles and the client's positions; one answered
                                "controparte" stays in the material tagged "norma della controparte", presented only as
                                the counterparty's argument with the client's reply. Logged as case_analysis_role_fit.
                                An article without its text is not asked. ROLE_FIT=shadow: the same calls and log,
                                nothing tagged, no writer rule; each answer with its agreement with the role conditions
                                (diagnose_long: also with the eval's forbidden_cited). See role_fit.py.
  WRITER_LOOP_GUARD            false (v46): a section reply, or a rewrite of one, that says one block again and again (an
                                8-word run 3+ times, two successive equal gaps holding the same words) is cut where the
                                block first comes back, trimmed to its last sentence, repeated sentences kept once; a looped
                                section is never rewritten at 1.5x tokens. Logged as case_analysis_writer_loops.
  ANCHOR_REWRITE_CAP           false (v46; acts with ANCHORED_WRITING_ENABLED): a section's failing sentences rewritten in
                                calls of at most 2,500 max_tokens (9 sentences), 4 at once, each with its own passages.
  GRADER_VOTE                  false (v46; acts with CHECK_GRADED_ENABLED): each article graded alone, three calls (at
                                most 8 at once), in a fixed order; applicable when two or more votes give >= 2 (the grade
                                kept is the second highest vote; a lone vote counts at most 1). GRADER_VOTE_TEMPERATURE
                                (default 0) for the votes, GRADER_VOTE_WORKERS (default 8) the calls at once. Every vote logged. Three calls per article. See
                                defensive_generation._voted_verdicts; scripts/grader_bench.py's v_vote replays it.
  GROUNDED_EXCLUSION           false (v46): a sentence saying article A does not apply is accepted by plan cover and by the
                                writer review when A is in the plan with grade >= 2, the ground is another plan article B
                                it cites (then allowed in a cover sentence) or a fired fact rule excluding A, and it
                                cites nothing else; every other such sentence refused or dropped as before. Logged as
                                grounded_exclusion_accepted. See plan_then_write.grounded_exclusion.
  RUBRICA_TEXT_CHECK           false (v45): the qualification check's [DA VERIFICARE: l'art. N riguarda «rubrica»]
                                stamp is not added when the key terms of the clause citing the article (or their
                                negation, same stem) occur in the article's text (defensive_generation._text_covers);
                                logged as not_stamped in case_analysis_qualification. v48: the clause is only the part
                                of it after another article's citation (and before the next), and the article's words
                                include its rubrica (Leonardo v46: art. 1054 c.c. judged on art. 1051's clause). v51:
                                a sentence opening with the citation is judged on the clause after it
                                (_opening_clause; Leonardo v50: 1073 and 1054 c.c., under 120 characters, were judged
                                on the norms paragraph's first 400 characters); "seguito" ("in seguito a") is no key term.
  TERM_EXPIRY_TEXT             false (v45): the non-use term of a servitude written with its end, "estinzione per non
                                uso: non decorso, scade nel 2036 (...)" ("già decorso, scaduto nel ..." when run), not
                                the bare year the writer read as its start ("decorre nel 2036").
  GRADE_ALL_PROMPT             false (v45; acts with CHECK_GRADED_ENABLED): the graded check grades the articles that
                                will reach the draft prompt instead of its first slots, in rounds (the prompt
                                estimated without rulings and principles, its ungraded articles graded), at most 120
                                per case. Logged as case_analysis_grade_prompt.
  GRADER_FIXED_ORDER           false (v45): the graded check's batches by article id (code, number, suffix), whatever
                                the retrieval order; the prompt's text unchanged.
  REGIME_CANDIDATES            false (v45, a draft pending the lawyer's validation; v48: every entry and every
                                procedural tool with a client_role condition -- 949 c.c. only for the owner resisting a
                                claimed servitude, 948 c.c. only for who claims ownership; usucapione's 1146 and 1167
                                c.c., passaggio coattivo's 1053 c.c. and art. 1051's last comma; a failing one not added,
                                logged as role_excluded; an action's institution -- negatoria, rivendicazione,
                                confessoria, possessoria -- resolved to the action's own article is the client's only
                                when the client's role is the action's, else that article is tagged "norma della
                                controparte" deterministically, no call: case_analysis_action_gate): the articles of
                                fact_signals.REGIME_CANDIDATES whose triggers are in the case's issues or institutions,
                                within its areas' families, added to the pool over its cap and graded like any row;
                                no conclusion text comes with them. Logged as case_analysis_regime_candidates. With
                                FACT_REGIMES_ENABLED, a civil case's regime also brings its procedural tools
                                (PROCEDURAL_TOOLS keyed "regime": 2653 c.c., 21 c.p.c., and 102 c.p.c. when the
                                PARTIES_ENFORCED line names two or more), their text the articles' own rubrica.
  PARTIES_ENFORCED             false (v45): with more than one party to sue (fact_signals.parties_to_sue), the
                                conclusions block names them all with art. 102 c.p.c. and what was found for each --
                                on a real action on land (regime azione_reale_immobiliare), the author of the act and,
                                to be weighed, every other current owner (real_action_defendants; v51: never a
                                previous owner in the chain of title, no filter by where the facts place the land);
                                with PLAN_ARTICLES_COVER_ENABLED, an article a conclusions line cites that no section
                                cites is covered like an omitted plan article.
  RULE_QUOTE                   false (v53; acts with PLAN_THEN_WRITE_ENABLED): per plan article, the commi that work for
                                the client by keyword rules over their text (fondo servente/dominante, chi chiede/chi
                                concede, proprietario/possessore/titolare, debitore/creditore, imputato/persona offesa)
                                matched to the client's roles and the other side's -- none naming a role: every comma --
                                and their requisites (split on quando/se/purché/salvo che/qualora and enumerations, a
                                numbered list only with 2-8, else the comma whole), given to sections 3 and 4 as REGOLE
                                DELLE NORME DEL PIANO with the rule (quote the comma with "co. N" or stay within it; each
                                requisite "provato" / "da provare"; none added). After writing, a rule sentence (a plan
                                article cited, prevede/stabilisce/dispone/esclude/vieta/richiede/precisa/sancisce/
                                consente/riconosce/impone, no party named; not "ai sensi") that neither quotes its
                                comma nor shares 50% of its content words with it is
                                replaced by the comma's quotation, the next sentence kept; a quotation cited with
                                another comma's number gets its own. Logged as case_analysis_rule_quote (each article
                                and rejected sentence) and case_analysis_rule_quote_material. See rule_quote.py.
  RENDER_COMPUTED              false (v53; acts with PLAN_THEN_WRITE_ENABLED): "Profili processuali e termini" is
                                rendered from the computed block by template (mediazione first, termini, strumenti with
                                their articles and "Nel caso", parti da convenire, competenza, trascrizione, then the
                                criminal profile and the heads of damage), never written by the model; sections 1, 4 and
                                6 get it as read-only context; restored after the answer's last edits. The articles the
                                action gate tags adverse leave the plan's remedies (issue norms, rimedi) for the
                                objections block (OBIEZIONI DELLA CONTROPARTE, sections 3 and 4); a sentence citing one
                                outside an objection or a reply is dropped. Nothing computed: the model writes the
                                section as before. Logged as case_analysis_render_computed, case_analysis_gated_objections,
                                case_analysis_gated_as_support. See render_computed.py.
  TOPIC_STEP                   false (v53): after retrieval, 3-6 topics from the analysis' questioni, the fired regimes
                                and the frame's central issues, each with a lawyer's title, at most 8 anchor articles
                                (multi-signal or regime-candidate rows whose rubrica shares its words; a regime's own)
                                and the computed facts it touches; topics sharing more than half their anchors merged.
                                Logged only (case_analysis_topics, analysis["topics"]). scripts/diagnose_long.py
                                --topics-only scores their recall with no plan or writing. See topic_step.py.
  INTERACTIVE_FLOW             false (v54, phase 2): a narrative case with no document (route "narrative") answered in
                                rounds: round 1 the topics (topic_step), the facts as computed and at most 5 questions
                                on the unknown fact fields that change a term or a requisite; the reply read (numbers,
                                "procedi", "tutti"; else one bounded JSON call), the facts recomputed; round 2 the frame
                                to confirm; then the answer on the chosen topic (its articles and the rendered computed
                                block only). The analysis is kept in the session's anchors (24 h, versioned); follow-ups
                                read no corpus. Off, or a "direct" route, or any failure: the single-shot pipeline,
                                unchanged. The API reply carries `interaction`. See interactive_flow.py;
                                scripts/diagnose_long.py --interactive-sim benchmarks it.
  INTERACTIVE_CASE_FIRST       false (v60, with INTERACTIVE_FLOW): round 1 reads the case before anchoring -- one bounded
                                call (case_read: client, goal, facts, what the case does not say, hypotheses on legal
                                institutions) beside retrieval; the pool graded in two rounds on the top
                                GRADE_PREFILTER_N (default 50) candidates by embedding similarity; the topics are the
                                rows graded 2+ grouped by Sezione / Capo (topic_groups), the rules and tables attaching
                                questions and anchors to them, the hypotheses to the topic their institutions anchor
                                (the others shown «da verificare»), the rows graded 1 the "altri profili"; the chosen
                                topics' ungraded rows graded in the answer step. Off: topic_step's topics, as before.
  CASE_FIRST_SINGLE_SHOT       false (v60k): the case-first pipeline in one message -- a narrative case gets the complete
                                parere (the five sections), round 1 run inside it and never shown (implies
                                INTERACTIVE_CASE_FIRST; on, it is the path whatever INTERACTIVE_FLOW says). The client
                                from the message, else assumed and said in the first line; every topic with graded rows
                                covered, at most 15 articles; what the case does not state «da verificare: il caso non
                                dice …» where it counts (v60q: no «Punti da precisare» -- OPEN_POINTS_MAX, default 0; a
                                party's state of mind is argued, never missing); a later message updates the parere, the
                                changed parts marked «(aggiornato)». v60q: articles are references -- §2 cites «art. N
                                codice — rubrica» with the status lines, never the commi's text; the text goes to the
                                response's article_citations; the topics ordered by the criteria (a named article, the
                                main line, a row graded 3, then the rest), the first five covered (at least three where
                                as many exist). With INTERACTIVE_CASE_FIRST, v60q: an article of a code outside the
                                frame's area (c.c. in penale, c.p./c.p.p. in civile, c.p.a. outside amministrativo) is a
                                candidate only when a first-read institution, a fired rule or the user names it, else
                                one of the «altri profili»; Titolo III c.c. only for the extraction's contract type (no
                                contract type: no gate). v60r: §2 keeps per article its heading, one status sentence
                                and the writer's text -- the record's rows (status lines, sanction and closing lines)
                                go to article_citations only; every article «non applicabile» only from its anchor
                                comma (v60s: co. 1 unless its topic names another), any other unmet comma «non
                                pertinente». See interactive_flow.single_shot;
                                scripts/diagnose_long.py --interactive-sim --single-shot.
  TOPIC_TABLES                 false (v55, drafts pending the lawyer): topic_step reads topic_tables.TABLES -- criminal
                                (rapina, furto, truffa, corruzione, concorso, tentativo, lesioni, 416-bis, misure
                                cautelari, prescrizione del reato) and administrative (l. 241/1990, ricorso al TAR,
                                ottemperanza, appalti, TUEL 252) institutions, triggered by the case's issue names within
                                its family: anchors and question families only, never a conclusion. Off: topic_step as
                                before. See topic_tables.py.
"""

import logging
import os

logger = logging.getLogger(__name__)

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


# 79.19.40.62 (part 3, RUN_RECORD, default false): every switch read through enabled() and the value it returned,
# process-wide, cleared at each request's start (reset_read; src/rag/run_record.py writes it with the answer). Off:
# nothing kept.
RECORD_FLAG = "RUN_RECORD"
_READ: dict = {}


def recording() -> bool:
    """RUN_RECORD on (read quietly: no warning, not itself recorded)."""
    return str(os.getenv(RECORD_FLAG) or "").strip().lower() in _TRUE


def enabled(name: str, default: bool = False) -> bool:
    out = _value(name, default)
    if recording():
        _READ[name] = out
    return out


def _value(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    word = value.strip().lower()
    if word in _TRUE:
        return True
    if word in _FALSE:
        return False
    logger.warning("%s=%r is not true/false: using %s", name, value, default)
    return default


def read_flags() -> dict:
    """The switches read since the last reset_read, with the value each returned (the last read)."""
    return dict(_READ)


def reset_read() -> None:
    _READ.clear()


# v79.19.35 (Flav, 2 Dec): the gates the .34 full run showed redundant (the noise they removed mostly below the grade
# cap: the matter gate) or harmful (a required lead removed: the family gate, the distinctive-link demotion, the
# writer's grade-2 «no road») -- removed; GATES_LEGACY=true restores them, default off. v79.19.35.1: the general-part
# gate and the writer's grade-1 / ungraded withholding back on, outside this switch. Deleted after the measure.
GATES_LEGACY_FLAG = "GATES_LEGACY"


def gates_legacy() -> bool:
    return enabled(GATES_LEGACY_FLAG)


# v79.19.35 (the measure): with the gates removed, what each removed round-1 gate would have withheld -- computed on
# copies, never applied (interactive_flow «gates_shadow»); the distinctive link's shadow makes its calls. Default off;
# deleted with GATES_LEGACY after the measure.
GATES_SHADOW_FLAG = "GATES_SHADOW"


def gates_shadow() -> bool:
    return enabled(GATES_SHADOW_FLAG)
