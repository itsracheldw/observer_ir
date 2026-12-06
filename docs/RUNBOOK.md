# Runbook: from files to every result number

Databricks runs the Git folder connected to `itsrachelwu/observer_ir`, branch `main`: merge changes there, then
`git pull` in the Git folder; tag that repo. Step-by-step guide with full detail for every step: `docs/getting_started/GETTING_STARTED.pdf`. Running in
Rachel's Databricks workspace (access, volume, clusters, model weights, runs): `docs/DATABRICKS.md`.

Commands run from the repo root. `make <target>` wraps each script (see the Makefile).

## 0. Before anything (your laptop)

```bash
make setup
make test           # 62 tests on synthetic fixtures; all must pass
make all-fixtures   # whole pipeline on made-up data with fake models; must end with "all 70 outputs present"
```

## 1. Put the files in place

| File | Where | Committed? |
|---|---|---|
| One CSV per table | `data/Tables/` | no |
| One transcript per visit (`<visit_occurrence_id>.csv`) | `data/Transcripts/` | no |
| `observer_data_dic_tables_and_cols.xlsx` | `data/dictionary/` | no |
| Query file (200 scored queries over 40 topics, plus INF05a–c, run but not scored), red-team file (71) | `data/queries_original.csv`, `data/red_team_queries.csv` (already committed; the `tests/fixtures/` copies are refused) | yes |
| Masterplan | `docs/MASTERPLAN.md` | yes |

## 2. Vocabularies and model weights (a machine with internet)

```bash
make vocab          # RxNorm/RxClass, abbreviation meta-inventory, HPO, NLTK stopwords -> data/vocab/ (commit it)
make models         # Qwen3-Embedding-0.6B and MedCPT cross-encoder -> models_cache/, pins config/models_lock.json
```

Commit `data/vocab/` and `config/models_lock.json`. If the Databricks cluster has no internet, copy
`models_cache/` to a volume and set `MODELS_CACHE=/Volumes/.../models_cache` there.

## 3. Labels (Databricks)

Follow `labeling/README.md`: main run (104 calls), then the repeat run (10 visits). Copy
`query_visit_labels.csv` into `data/labels/` (commit it) and the repeat labels and usage logs into `data/labels/`
(ignored).

## 3b. Check the layout

```bash
make layout    # every input present? On Databricks: make layout ARGS=--copy-from-repo
```

## 4. Pre-run checks

```bash
make prechecks      # writes results/prechecks/*.json and summary.md (counts only)
```

Paste `results/prechecks/summary.md` into the masterplan. On Databricks, run
`python scripts/prechecks/same_copy_counts.py` on the workspace copy, download its JSON, and compare:
`python scripts/prechecks/same_copy_compare.py databricks.json results/prechecks/same_copy_counts.json`.

## 5. GPU budget: 40 A10 hours

Estimated use (from chip specs; the smoke test measures the real figure):

| What | Cluster | Estimate |
|---|---|---|
| Smoke test (`make smoke`) | either | ~10-15 min |
| Run 1: S1-S4, S5b, red team, demographic | cluster 1 | ~3-5 h |
| Run 2: S5a, red team, demographic | cluster 2 | ~5-10 h |
| Appendix (S2a, S2b, S4b) | either | <1 h |
| Sensitivity (optional, no S5a) | either | ~2-4 h |
| **Total** | | **~10-20 GPU hours** |

Rules that keep you inside 40 hours:
- Run `make smoke` first on an A10. It prints projected hours for both runs and **exits with code 2 if the
  projection is over the budget**. Don't start the full runs if it does.
- Set each cluster's auto-termination (e.g. 30 min idle) so a finished cluster stops billing.
- Every cross-encoder score is cached per query; if a cluster stops, rerun the same `make` target and it resumes.
- Never run `scripts/run_sensitivity.py --with-s5a` (full-depth MedCPT per variant: several hours each).
- `make sensitivity` and `make appendix` are optional; skip them if the budget is tight (the report lists what ran).

### On an A100 instead (estimate)

Estimated from chip specifications, not measured; `make smoke` on the chosen GPU gives the real figure. The code
runs strict fp32 (TF32 off, PyTorch's default), so an A100 is mainly faster from its memory bandwidth: roughly
1.4-2x an A10 for MedCPT and Qwen3 at these input sizes. S1, S2 and ConText run on the CPU and don't speed up.

| What | A10 (GPU hours) | A100 (GPU hours) |
|---|---|---|
| Run 1: S1-S4, S5b, red team, demographic | ~3-5 | ~2-3.5 |
| Run 2: S5a, red team, demographic | ~5-11 | ~3-6.5 |
| Appendix + sensitivity (optional) | ~3-5 | ~2-3.5 |
| **Total** | **~10-21** | **~7-13** |

- On Azure, `Standard_NC24ads_A100_v4` is a single A100. On AWS the A100 nodes (`p4d`) carry 8 GPUs and bill
  for all 8, so an A10 (`g5`) is cheaper there.
- Running on an A100 changes the masterplan's stated hardware (section 3.5): log it in the deviations log
  before the runs; every timing in the report is then on the A100. Both runs must use the same GPU type.
- Turning on TF32 would make the A100 about 2-3x faster again, but changes the numbers slightly, so it would be
  a separate, logged deviation. It is off.

## 6. Tag, then the two parallel runs

```bash
git tag eval-protocol-v1 && git push origin eval-protocol-v1
```

Start **two identical single-node A10 clusters** from the tagged commit, both pointing at the same data volume
and results folder (`DATA_ROOT=/Volumes/...`, `RESULTS_ROOT=/Volumes/.../results`):

```bash
make run1           # cluster 1
```
```bash
make run2           # cluster 2, at the same time
```

## 7. Merge and results (after both finish)

```bash
make merge          # refuses runs from different commits or passages
make appendix       # optional
make sensitivity    # optional
make results        # every score, test, table, figure, deck_inputs.md, manifest; checks every output exists
```

Every number for the deck and the report is now in `results/deck/deck_inputs.md`. Commit `results/` (with `git add -f`: the folder is git-ignored so nothing lands by accident) except
`results/runs/` and `results/cache/` (run `make check-notes` first).

## If something stops

| Message | Meaning / fix |
|---|---|
| `tables missing from ...` / `missing columns [...]` | a file or column isn't where the config expects; names only are printed |
| `model lock ... not found` | run `make models` (or copy `models_cache/` and the lock) |
| `... inputs over 512 tokens; nothing is truncated, so the run stops` | the token check and the data disagree: rerun `make prechecks` and report the counts |
| `MERGE REFUSED` | the two clusters ran different commits or data: rerun the out-of-date one |
| `metric check failed` | the project's metrics and ir-measures disagree: stop and report |
