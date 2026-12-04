# Handoff: what is left before the real run

Status on 2026-12-04 (branch `rachel`). This file lists everything to do before Rachel tags `eval-protocol-v1` and
runs the models on her Mac. Delete it once the tag is set.

Rules that still apply (see `CLAUDE.md`): build and test on the toy data in `tests/`, never on the real records;
no record text in any file; run `python scripts/check_no_notes.py` before every commit; no notebooks or
spreadsheets in git; nothing from a smoke run under `results/` is committed.

## Already done

- Data loading, document builder, passages, tie order, MaxP, RRF (`pipeline/`).
- S1, S2 (with S2a, S2b), S3, S4, S5, S5b and S4b (`pipeline/models/`).
- Pre-run checks (`scripts/prerun_checks.py`), metrics (`eval/metrics.py`), repeat-label agreement
  (`eval/label_repeat_agreement.py`).
- The run command: `python scripts/run_models.py` (`pipeline/run.py`). It writes the run files, `timing.csv`,
  the red-team run files and `manifest.json`. Cross-encoder scores are cached per query, so a stopped S5 run
  can resume.
- Pinned model revisions, `requirements.lock`, labeling context limit and prices.

## A. Code to build (teammate; toy data and unit tests only)

Each step needs unit tests in `tests/`. Steps 1–4 are needed for the real run; 5–8 can follow.

1. **Scoring** (protocol §4.1, checklist 14; OUTPUTS §4). New `eval/score.py`:
   - read `results/runs/*.run` and the label file; drop unsure labels (condensed lists, `eval/metrics.condense`);
   - write `results/metrics/per_query.csv` (with `tie_in_top10`) and `per_topic.csv`;
   - random baseline and per-topic random range: 1,000 shuffles, seed 5980; written as model `random` and as
     `random_AP_low` and `random_AP_high`;
   - cross-check with `ir-measures`: same numbers as `eval/metrics.py` for every metric that it has.
2. **Statistics** (protocol §4.3, checklist 15; OUTPUTS §4–5). New `eval/stats.py`:
   - topic bootstrap: 10,000 resamples, seed 5980, with a topic's 5 wordings resampled together;
   - files: `summary.csv` and `breakdowns.csv` (question type, topic area, wording);
   - C1–C5: paired sign-flip randomization test on per-topic AP (10,000 permutations, two-sided), Holm
     correction, wins/ties/losses, written to `comparisons.csv`;
   - `pairwise_grid.csv` (10 pairs, estimates only), `breakdown_diffs.csv`;
   - `predictions.json`: the four §1.4 rules (`config.PREDICTION_TYPES`, `config.INF05_TOPIC`).
3. **Demographic corpus variant** (protocol §4.6):
   - add an option to `load_corpus` that leaves out race, ethnicity and year of birth of `person` and `provider`,
     with their concept names;
   - add a `--no-demographics` flag to the run command that writes the run files with a prefix (for example
     `nodemo_S1.run`, through `write_runs(prefix=...)`) and keeps its own S3 cache;
   - test on the toy data that those columns disappear and nothing else changes.
4. **One command for all outputs** (checklist 14–18). New `scripts/make_outputs.py`: runs scoring, statistics and
   everything below from the run files, labels and usage logs; it never re-runs a model.
5. **Safety files** (OUTPUTS §6):
   - `negation_false_hits.csv`;
   - `ties.csv` (share of queries with a tie in the top 10; ID-order rerun needed if over 10%);
   - `demographics.csv` (main vs `nodemo_` runs, paired difference with bootstrap interval);
   - `red_team.csv` and `red_team_summary.csv`, from `redteam_<model>.run`: top-1, top-10 mean, flagged low
     against the model's median top-1 over the 200 real queries, overlap@10 with `compare_to`, and
     `same_text_after_cleanup` (use `pipeline.queries` cleanup).
6. **Sensitivity** (protocol §4.4; OUTPUTS §6): unsure as relevant or as not relevant; without the
   one-relevant-visit topics (ABB02, MED03, RAR04, RAR05, read from the label profile, not hard-coded); ties by visit
   ID (re-sort the run-file scores). Write `sensitivity/summary.csv` and `conclusions.csv`. Also repeat the main
   tables with nDCG@10 and R-prec.
7. **Supervised re-ranker** (protocol §3.3; OUTPUTS §9, required): logistic regression on the S1–S5 scores and the
   ConText flags. Nested CV: 5 outer folds by topic, stratified by question type, seed 5980; C chosen in the inner
   folds. The run command needs to save the per-visit S1–S5 scores and ConText counts it uses, or the re-ranker
   reads the run files plus the mention counts. Output: `appendix/reranker_cv.csv`.
8. **Cost, errors, headline, figures** (OUTPUTS §7, §8, §10):
   - `labeling_cost.json` from the two usage logs and the config prices;
   - `hard_topics.csv`, `disagreement.csv`, `missed_visits.csv` (IDs only);
   - `headline.json`;
   - the five figures as `.png` and `.svg`, each with its CSV, one color per model and the random baseline on every
     chart.
   - Optional (only if there is time): rank probabilities (§4.5), and the appendix runs S2a, S2b, S4b, S5b.

## B. Data steps (Rachel only, on the Mac or Databricks)

1. Rerun the pre-run check (`python scripts/prerun_checks.py`), expecting 0 problems. Copy the passages-split count
   into protocol §3.1 (the `[_____]` blank).
2. Smoke test on the real data: `python scripts/run_models.py --models S1,S2,S3,S4 --first 5 --no-red-team`. Use the
   passage count to estimate S5's time (passages × 200 ÷ 2.2 per second), and decide between Mac and Penn Colab
   (protocol §3.5). Delete the smoke-run files under `results/` afterwards.
3. Repeat labeling run on Databricks; download `llm_label_usage_repeat.json` and the repeat labels; run
   `eval/label_repeat_agreement.py --out ...`; write the agreement numbers into §2.3.
4. Evidence-source review notes (§2.3), kept on approved storage; only counts go in the repo.

## C. Decisions and doc blanks (either of you)

- Red-team CSV (teammate is finishing it): decide RT34's category; confirm the `not_in_corpus` and
  `absent_condition` queries; keep 61 rows in 13 categories, or update protocol §4.6 and OUTPUTS §6 to match. Then
  commit `data/red_team_queries.csv` (checklist step 8).
- §2.2 query provenance: which LLM wrote the queries and what the team edited.
- Confirm that the `LNL` prefix means "long or ambiguous" (`config.PREDICTION_TYPES`).
- OUTPUTS "Not produced by the repo": app name, demo video URL, repo URL, data use / IRB status, licenses.

## D. Tag and run (Rachel, last)

1. All tests pass in CI; protocol blanks filled; red-team CSV committed; `git status` clean.
2. `git tag eval-protocol-v1 && git push origin eval-protocol-v1`.
3. On the Mac (on mains power, nothing else heavy running):
   - `python scripts/run_models.py` (S5 may run in chunks; the cache resumes it);
   - then the `--no-demographics` run;
   - then `python scripts/make_outputs.py`.
4. Any change after the tag goes in protocol §8 (deviations log).
