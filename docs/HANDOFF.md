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
- The run command, `python scripts/run_models.py` (`pipeline/run.py`):
  - writes the run files, `timing.csv`, the red-team run files, `context_counts.json` and `manifest.json`;
  - caches cross-encoder scores per query, so a stopped S5 run resumes;
  - `--no-demographics` writes `nodemo_<model>.run` for the demographic check, reusing S5 scores for unchanged
    passages.
- The outputs command, `python scripts/make_outputs.py`, writes every file in `docs/OUTPUTS.md` from the run files
  and never runs a model. Its parts:
  - `eval/scoring.py`: scores, the random baseline and range, the ir-measures cross-check;
  - `eval/stats.py`: bootstrap, C1–C5 with Holm, grid, breakdowns, predictions;
  - `eval/safety.py`: negation false hits, ties, demographics, red team;
  - `eval/sensitivity.py`;
  - `eval/reranker.py`: nested cross-validation;
  - `eval/reports.py`: labeling cost, error lists, rank probabilities, headline, figures.
- Unit tests for all of the above on made-up data: 66 pass.
- Pinned model revisions, `requirements.lock`, labeling context limit and prices; query provenance (§2.2).

## A. Code review (teammate)

A lab member reviews the code before it is tagged. The parts written last, worth a careful read:
- `eval/stats.py`:
  - p-value = (b + 1) / (permutations + 1);
  - a question type or topic area is bootstrapped over its own topics;
  - `predictions()` follows the §1.4 rules.
- `eval/reranker.py`:
  - outer folds are stratified by question type (5 topics per type, so one per type per fold);
  - C is chosen on inner-fold AP;
  - training leaves out unsure visits.
- `eval/reports.headline`: leaders are models whose 95% rank interval includes first place; the recommendation is
  the fastest leader. Protocol §4.5 says "P(first) and overlapping rank intervals"; check this reading.
- `pipeline/data.demographic_columns`: drops `race*`, `ethnicity*` and `year_of_birth` from `person` and
  `provider`. The run prints the column names it drops. If the export has other birth fields (month, day, a birth
  date), decide whether they go too, and update protocol §4.6 to match.
- Optional, only if time allows (protocol §5.4): the passage-size, BM25 and corpus setting runs
  (`results/sensitivity/settings.csv`, `corpus.csv`) are not built.

## B. Data steps (Rachel only, on the Mac or Databricks)

1. Rerun the pre-run check (`python scripts/prerun_checks.py`), expecting 0 problems. Copy the passages-split count
   into protocol §3.1 (the `[_____]` blank).
2. Smoke test on the real data: `python scripts/run_models.py --models S1,S2,S3,S4 --first 5 --no-red-team`, then
   `python scripts/make_outputs.py` to see the whole chain run. Use the passage count to estimate S5's time
   (passages × 200 ÷ 2.2 per second) and decide between Mac and Penn Colab (protocol §3.5). Delete the smoke-run
   files under `results/` (and `results/runs/`) afterwards.
3. Repeat labeling run on Databricks; download `llm_label_usage_repeat.json` and the repeat labels; run
   `eval/label_repeat_agreement.py --out ...`; write the agreement numbers into §2.3.
4. Evidence-source review notes (§2.3), kept on approved storage; only counts go in the repo.

## C. Decisions and doc blanks (either of you)

- Red-team CSV (teammate is finishing it): decide RT34's category; confirm the `not_in_corpus` and
  `absent_condition` queries; keep 61 rows in 13 categories, or update protocol §4.6 and OUTPUTS §6 to match. Then
  commit `data/red_team_queries.csv` (checklist step 8).
- Confirm that the `LNL` prefix means "long or ambiguous" (`config.PREDICTION_TYPES`).
- OUTPUTS "Not produced by the repo": app name, demo video URL, repo URL, data use / IRB status, licenses.

## D. Tag and run (Rachel, last)

1. All tests pass in CI; protocol blanks filled; red-team CSV committed; `git status` clean.
2. `git tag eval-protocol-v1 && git push origin eval-protocol-v1`.
3. On the Mac (on mains power, nothing else heavy running):
   - `python scripts/run_models.py`. If S5 stops, rerun the same command; the cache resumes it.
   - `python scripts/run_models.py --no-demographics`;
   - `python scripts/make_outputs.py`.
4. Any change after the tag goes in protocol §8 (deviations log).
