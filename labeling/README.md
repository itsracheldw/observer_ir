# Labeling: how the answer key is made (protocol section 2.3)

`llm_labeler.py` is the labeling notebook in Databricks source format. Its code is the same as the notebook the
protocol names (`llm_labels_notebook (5).ipynb`, SHA-256 `63879e006a583530...`), with four changes: the three paths
are set in widgets, so no personal workspace path is ever in the repo; the intro text says so; each call's token
counts are saved for the input-size check; and the main run's output names drop the `_f` suffix
(`query_visit_labels.csv`, `llm_label_cache`, `llm_label_usage.json`). The fixed instructions (the prompt), the model, the tables sent and the
lab window are unchanged. Run the labeling from this file.

Records go only to the lab-approved Databricks endpoint (`system.ai.claude-opus-5-5`). Nothing this notebook writes
is committed: the label files go in `data/labels/` on your machine, and git ignores the cache folders.

## Main run

1. In Databricks: **Workspace > Import > File**, choose `labeling/llm_labeler.py`. It opens as a notebook.
2. Upload to approved workspace storage (not a Git folder):
   - `data/queries_original.csv` (from this repo);
   - the tables folder (every export CSV; `audit_logs.csv` and `observation.csv` may be there, they are skipped);
   - the transcripts folder (104 CSVs, one per visit).
3. Fill in the three widgets at the top: queries CSV, tables folder, transcripts folder.
4. Check cell 3: `REPEAT_RUN = False`, `PILOT_N = None`, `TOPICS_CSV = None`. The cache folder
   `llm_label_cache` next to the queries CSV must not exist yet, so every label comes from this run.
5. **Run all.** About 104 calls, 4 at a time. If cell 6 reports failures, rerun cell 6 (finished visits are cached),
   then cell 7. Cell 7 refuses to write the file while any visit is missing.
6. Download `query_visit_labels.csv` and `llm_label_usage.json` (both written next to the queries CSV) to
   `data/labels/` in your local clone. The usage log holds token counts only; the pre-run check and the labeling
   cost (protocol 4.5) read it.

## Repeat run (after the main run)

1. In cell 3 set `REPEAT_RUN = True`; leave `REPEAT_N = 10`, `REPEAT_SEED = 5980`. It writes to its own empty cache
   (`llm_label_cache_repeat`) and file (`query_visit_labels_repeat.csv`).
2. Run all, download `query_visit_labels_repeat.csv` and `llm_label_usage_repeat.json` to `data/labels/`, then set
   `REPEAT_RUN` back to `False`.
3. Locally (counts only):

   ```bash
   python eval/label_repeat_agreement.py data/labels/query_visit_labels.csv data/labels/query_visit_labels_repeat.csv --out results/labels/repeat_agreement.json
   ```

## Same-copy check (protocol 2.1)

The labeler reads the Databricks copy of the data and the models read your local copy; `scripts/count_rows.py` counts
both (visit IDs, rows per table per visit, lab rows after the window, transcript rows: numbers only).

1. Upload `scripts/count_rows.py` next to the queries CSV. In a new cell at the end of the labeling notebook (the
   widgets are still set):

   ```python
   import os, subprocess, sys
   folder = os.path.dirname(QUERIES_CSV)
   subprocess.run([sys.executable, f"{folder}/count_rows.py", "--tables", TABLES_DIR, "--transcripts", TRANS_DIR,
                   "--out", f"{folder}/counts_databricks.csv"], check=True)
   ```

2. Download `counts_databricks.csv` to `results/runs/` (git-ignored), then locally:

   ```bash
   python scripts/count_rows.py --tables data/Tables --transcripts data/Transcripts --out results/runs/counts_local.csv
   python scripts/count_rows.py --compare results/runs/counts_databricks.csv results/runs/counts_local.csv
   ```

   Any count that differs is fixed or logged in the protocol before a model runs.

## Record in the protocol before any model runs

- SHA-256 of `query_visit_labels.csv` (`shasum -a 256 data/labels/query_visit_labels.csv`; on Windows
  `Get-FileHash data\labels\query_visit_labels.csv`).
- The largest call's input tokens, printed by cell 7 (and saved in `llm_label_usage.json` next to the label file),
  and the model's context limit from the Databricks model page (input-size check); also set the limit as
  `LABELING_CONTEXT_LIMIT` in `pipeline/config.py`, so the pre-run check records it. A call over the limit fails at
  the endpoint, so cell 7 would refuse to write the label file.
- Cohen's kappa and positive agreement from the repeat run.
