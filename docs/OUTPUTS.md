# Pipeline outputs: what one run must produce

One command from the tagged commit (`eval-protocol-v1`) writes everything below into `results/`. Every number in the
deck, the report and the README is read from these files: nothing is typed in by hand. The protocol
(`docs/EVAL_PROTOCOL.md`) defines each analysis; this file fixes the file names and columns.

**Rules for every file**
- IDs and numbers only: no note, transcript or survey text (`scripts/check_no_notes.py` runs on `results/` too).
- Primary metric: **average precision (AP)** (protocol 4.1). nDCG@10 and the others are secondary.
- Every metric file includes a `random` row (expected score under random order, 1,000 shuffles, seed 5980).
- Intervals: 95% percentile bootstrap over topics, 10,000 resamples, seed 5980. Columns `ci_low`, `ci_high`.
- `results/runs/` stays git-ignored. Everything else in `results/` can be committed.

Metric names used in every file: `AP`, `nDCG@10`, `R-prec`, `P@10`, `R@10`, `R@50`, `RR`.

Status: written by `scripts/prerun_checks.py` today: `checks/prerun.json`, `checks/data_profile.json`,
`checks/evidence_sources.csv`, `labels/profile.csv`, `labels/summary.json`. Written by
`eval/label_repeat_agreement.py --out`: `labels/repeat_agreement.json`. The run files, `timing/timing.csv` and
`manifest.json` are written by `scripts/run_models.py` (and its `--no-demographics` run); everything else by
`scripts/make_outputs.py`, which reads the run files and never runs a model (protocol section 7, steps 9-18).

---

## 1. Run record

**`results/manifest.json`**: one object.

| Field | Used in |
|---|---|
| `git_commit`, `git_tag` | Report title block, README |
| `data_fingerprint`, `queries_sha256`, `labels_sha256` | Protocol §2.1–2.3, report appendix D |
| `model_revisions` (Qwen3-Embedding, Qwen3-Reranker, MedCPT if run) | Report §4, appendix D |
| `vocab_versions` (RxNorm/RxClass, abbreviation inventory) | Report §3 |
| `python_version`, `requirements_lock_sha256`, `device`, `seed`, `run_started`, `run_finished` | Report §9, appendix D |
| `privacy_check` (result of `scripts/check_no_notes.py` on `results/`: pass/fail, files flagged) | Deck limitations, report §8 privacy row, appendix D |
| `metrics_cross_check` (ir-measures vs `eval/metrics.py`: pass/fail, largest difference) | Report §6, appendix D |
| `optional_runs` (which optional analyses ran) | Report appendix |

## 2. Pre-run checks (protocol §2, build checklist steps 1–8)

**`results/checks/prerun.json`**

| Field | Used in |
|---|---|
| `data_fingerprint`, `queries_sha256`, `labels_sha256` | Protocol §2.1–2.3 |
| `n_visits_with_transcript`, `visits_without_note` | Protocol §2.1 |
| `same_copy_check` (pass/fail, list of mismatched counts; `null` if no Databricks counts were given) | Protocol |
| `label_checks` (pass/fail per check: rows, query_match, visit_columns, cell_values, wordings_identical) | Protocol |
| `column_check` (pass/fail, missing columns) | Protocol |
| `labeling_max_input_tokens`, `labeling_context_limit` | Protocol §2.3, report §3 |
| `passages_total`, `passages_median_per_visit`, `passages_split_for_token_limit` (`null` until the token check runs) | Protocol §3.1, report §2, §4 |
| `token_check` (pass/fail; `null` until the cross-encoders are built) | Protocol §3.1 |
| `unit_tests_passed` | Protocol, README checklist |
| `problems` (the failed checks, by name) | Protocol |

**`results/checks/data_profile.json`**: for the data slide and the "Why not just SQL?" slide.

| Field | Used in |
|---|---|
| `n_visits`, `n_patients` | Deck: Observer dataset |
| `words_per_visit_mean`, `_min`, `_max` | Deck: Observer dataset |
| `pct_visits_with_coded_diagnoses`, `_procedures`, `_medications`, `pct_visits_with_note` | Deck: Why not just SQL? |
| `tables_used`, `columns_per_table` | Deck: tables slides |
| `visits_with_labs`, `lab_rows_per_visit_median`, `lab_rows_per_visit_max`, `lab_column_count` | Deck: tables slide (labs card), report §3 |

**`results/checks/evidence_sources.csv`**: one row per topic (protocol §2.3).

`topic_id, n_relevant, n_relevant_no_term_in_any_source, n_relevant_text_only, n_relevant_structured_match`

- `n_relevant_text_only`: relevant visits whose topic terms appear only in notes or transcripts (in none of the
  structured, lab or survey sources). Summed over topics, this gives the **"[__]% of relevant visits have evidence
  only in text"** on the SQL slide.
- `n_relevant_structured_match`: relevant visits whose topic terms appear in the structured or lab sources.

## 3. Labels

**`results/labels/profile.csv`**: one row per topic.

`topic_id, question_type, topic_area, n_relevant, n_not_relevant, n_unsure, excluded_zero_relevant, one_relevant`

**`results/labels/summary.json`**: `relevant_min, relevant_median, relevant_max, unsure_total,
topics_excluded (list), topics_one_relevant (list)`. Used in: deck data slide (label profile), report §3.

**`results/labels/repeat_agreement.json`**: `n_labels, pct_agreement, cohens_kappa, positive_agreement,
confusion_3x3, preliminary_flag` (true if kappa < 0.6 and positive agreement < 0.7). Used in: deck limitations,
report §3 and §8.

## 4. Scores

**`results/metrics/per_query.csv`**: one row per model × query (200 queries × 5 models, plus `random`).

`model, query_id, topic_id, wording, question_type, topic_area, AP, nDCG@10, R-prec, P@10, R@10, R@50, RR, tie_in_top10`

**`results/metrics/per_topic.csv`**: same columns, the 5 wordings averaged into one row per model × topic
(no `wording`, no `tie_in_top10`), plus `random_AP_low, random_AP_high` (the topic's random range, protocol §4.1).
Used in: report appendix C (per-topic table), error analysis.

**`results/metrics/summary.csv`**: overall, one row per model × metric.

`model, metric, mean, ci_low, ci_high, n_topics`

Used in: deck overall results chart and headline, report §7 results table, README table.

**`results/metrics/breakdowns.csv`**: one row per dimension × level × model × metric.

`dimension (question_type | topic_area | wording), level, model, metric, mean, ci_low, ci_high, n_topics`

Used in: deck by question type, by wording, by topic area; report §7.

## 5. Tests and comparisons (protocol §4.3)

**`results/stats/comparisons.csv`**: the five planned tests, on AP (the confirmatory family). The same tests on
nDCG@10 and R-prec follow as the metric sensitivity check (protocol 4.4), each metric with its own Holm correction.
p-values are (b + 1) / (10,000 + 1), where b counts sign flips at least as extreme, so none is 0.

`id (C1–C5), model_a, model_b, metric, mean_diff, ci_low, ci_high, p_raw, p_holm, significant, wins, ties, losses`

Used in: deck five planned tests, report §7.

**`results/stats/pairwise_grid.csv`**: all 10 pairs, every metric, estimates only (no p-values for pairs outside
C1–C5).

`model_a, model_b, metric, mean_diff, ci_low, ci_high`

Used in: report appendix (5 × 5 grid).

**`results/stats/breakdown_diffs.csv`**: C1–C5 differences within each breakdown level (exploratory, no p-values).

`id, dimension, level, mean_diff, ci_low, ci_high, n_topics`

**`results/stats/predictions.json`**: the four expectations stated in advance (protocol §1.4), each with the numbers
behind it and `held: true/false` under the rule fixed there:
- `wording`: S1 and S3 both score lower on lay and on misspelled wording than on clinical;
- `s2_negation_shorthand`: S2 − S1 gain on negation (NEG) and abbreviation (ABB) topics vs the others, and on the
  shorthand wording vs the others;
- `s5_long_inferential`: S5 − S4 gain on long/ambiguous (LNL) and inferential (INF) topics vs the others;
- `inf05`: each model's AP on INF05 vs INF05's random range.

Used in: deck breakdown slides (prediction checks), backup predictions slide, report §7.

## 6. Robustness and safety (protocol §4.1, §4.6)

**`results/safety/negation_false_hits.csv`**: `model, false_hit_rate, best_possible, random` (5 negation-type topics,
share of top 10 the answer key marks not relevant). Used in: deck limitations (safety row), report §7–8.

**`results/safety/demographics.csv`**: demographic check, numbers only. For each model, the main score with and
without the demographic fields (race, ethnicity and birth columns of patient and provider) in the visit text:
`model, metric, mean_with, mean_without, mean_diff, ci_low, ci_high` (`mean_diff` = with − without, on AP). The
runs without the fields are `results/runs/nodemo_<model>.run`, from `python scripts/run_models.py --no-demographics`
after the main run; a cross-encoder reuses the main run's score for every unchanged passage. Used in: report §8
safety table.

**`results/safety/red_team.csv`**: one row per red-team query × main model (71 queries in
`data/red_team_queries.csv`, 15 categories, committed before the tag; protocol §4.6).
`query_id, category, compare_to, model, top1_score, top10_mean_score, real_query_median_top1, flagged_low,
overlap_at_10_with_control, same_text_after_cleanup` (`flagged_low`: top-1 score below the model's median over the 200
real queries; `overlap_at_10_with_control`: share of the top 10 shared with the `compare_to` query's top 10, empty
when there is no pair). Used in: report §8 red-teaming row.

**`results/safety/red_team_summary.csv`**: one row per category × model: `category, model, n_queries,
share_flagged_low, mean_overlap_at_10` (overlap only for paired categories).

**`results/safety/ties.csv`**: `model, share_queries_tie_top10, id_order_rerun_needed` (true if over 10%). Used in:
report §7–8.

**`results/sensitivity/summary.csv`**: `variant (unsure_as_relevant | unsure_as_not_relevant | no_one_relevant_topics |
ties_by_visit_id), model, metric, mean, ci_low, ci_high`

**`results/sensitivity/conclusions.csv`**: `variant, comparison_id, mean_diff, p_holm, same_conclusion_as_main`
(same significance and same sign as the main AP test). `ties_by_visit_id` is written for every model; it is required
for those `ties.csv` flags.

Used in: report §8 ("do conclusions change?").

## 7. Cost (protocol §4.5)

**`results/timing/timing.csv`**: `model, setup_seconds, median_ms_per_query, p95_ms_per_query, n_queries, device`

Used in: deck quality vs cost, report §9, README.

The retrieval models run locally with no per-query fee, so their cost is the time above, not dollars (protocol
§4.5). Used in: report §9, Table 7.

**`results/timing/labeling_cost.json`**: from the labeling notebook's usage logs (`llm_label_usage.json`,
`llm_label_usage_repeat.json`), plus a price assumption. `n_calls, input_tokens, output_tokens, repeat_run_calls,
calls_missing_token_counts, price_per_million_input_usd, price_per_million_output_usd, estimated_cost_usd,
price_source`. Used in: report §9 cost
assumptions.

**`results/headline.json`**: the numbers the talk quotes, written by the pipeline so slides and report agree.

| Field | Used in |
|---|---|
| `best_models` (those sharing the lead: their 95% rank interval in `rank_probs.csv` includes first place), each with `AP`, `ci_low`, `ci_high` | Deck headline, closing slide, report abstract |
| `baseline_S1_AP`, `random_AP` | Same |
| `recommended_model` (the fastest of `best_models` per query), `recommended_AP`, `median_ms_per_query`, `setup_seconds`, `reason` | Deck which system to use, demo slide, report §9 |

## 8. Error analysis

**`results/errors/hard_topics.csv`**: `topic_id, model, AP, random_AP, random_AP_low, random_AP_high, near_random`
(AP inside the topic's random range, protocol §4.1); every main model x topic, near-random rows first. Used in: report §10, deck demo (known failure).

**`results/errors/disagreement.csv`**: topics where the models disagree most.
`topic_id, question_type, topic_area, AP_min, AP_max, AP_spread, best_model, worst_model` (sorted by spread). Reasons
are added by a team member on approved storage; nothing read there goes in the file. Used in: report §10.

**`results/errors/missed_visits.csv`**: `visit_id, topic_id, n_models_missed`: relevant visits that a main model
leaves outside its top 10 in all 5 wordings, with how many of the 5 models did; sorted with the visits every model
missed first. IDs only. Used in: report §10.

## 9. Appendix and optional runs

**`results/appendix/reranker_cv.csv`**: `topic_id, fold, C_chosen, AP, nDCG@10, ..., AP_ci_low, AP_ci_high`: one row
per topic, then a summary row (`topic_id` = `mean`) with every metric's mean and the AP interval. Its inputs are the
five run files and `results/runs/context_counts.json`, which `run_models.py` writes whenever S2 runs. Required
(protocol §5.4). Used in: report appendix A.

Optional (protocol §5.4; write the file only if the run happens, and list which ran in `manifest.json`):
- `results/appendix/ablations.csv`: S2a, S2b, S4b, S5b, same columns as `summary.csv`;
- `results/sensitivity/settings.csv`: passage size, BM25 k1/b, repeated structured fields;
- `results/sensitivity/corpus.csv`: labeled survey answers, transcripts without Affect/Proficiency;
- `results/ranking/rank_probs.csv`: `model, p_first, rank_ci_low, rank_ci_high`, and
  `results/ranking/leaders.csv`: `dimension, level, leading_model, p_first`. Used in: deck which system leads.
  Cheap, so `make_outputs.py` always writes them; `headline.json` uses `rank_probs.csv`.

## 10. Figures

Each figure is saved as `.png` (for slides) and `.svg` (for the report), with the CSV it was drawn from next to it.
Same color per model in every figure; random baseline drawn on every chart; axis labels with units and n.

| File | From | Used in |
|---|---|---|
| `results/figures/overall_ap` | `summary.csv` | Deck overall results, report §7 Figure 1 |
| `results/figures/by_question_type` | `breakdowns.csv` | Deck, report §7 |
| `results/figures/by_wording` | `breakdowns.csv` | Deck, report §7 |
| `results/figures/by_topic_area` | `breakdowns.csv` | Deck, report §7 |
| `results/figures/quality_vs_cost` | `summary.csv` + `timing.csv` | Deck which system to use, report §9 |
| `results/figures/rank_probs` (optional) | `rank_probs.csv` | Deck which system leads |

---

## Not produced by the repo

Fill these in by hand (in the protocol, before the tag):

- Labeling prices: filled in (`config.LABELING_DBU_PER_MTOK_*` x `config.LABELING_USD_PER_DBU` = 0.105, Databricks'
  public price; protocol §4.5). Replace the DBU price if the lab gives its contract rate.
- The labeling model's context limit: filled in, 1,000,000 tokens (`config.LABELING_CONTEXT_LIMIT`, protocol §2.3).
- The LLM that wrote the queries, and any edits the team made: filled in (Claude Opus 5.5, no edits; protocol §2.2).
- App name, public demo video URL, repo URL.
- Data use agreement / IRB status, model and vocabulary licenses.
