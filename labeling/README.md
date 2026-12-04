# Labeling: how the answer key is made (protocol section 2.3)

`llm_labeler.py` is the labeling notebook in Databricks source format. Its code is the same as the notebook the
protocol names (`llm_labels_notebook (5).ipynb`, SHA-256 `63879e006a583530...`), with two changes: the three paths
are set in widgets, so no personal workspace path is ever in the repo, and the intro text says so. The fixed
instructions (the prompt), the model, the tables sent and the lab window are all in the file.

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
   `llm_label_cache_f` next to the queries CSV must not exist yet, so every label comes from this run.
5. **Run all.** About 104 calls, 4 at a time. If cell 6 reports failures, rerun cell 6 (finished visits are cached),
   then cell 7. Cell 7 refuses to write the file while any visit is missing.
6. Download `query_visit_labels_f.csv` (written next to the queries CSV) to `data/labels/` in your local clone.

## Repeat run (after the main run)

1. In cell 3 set `REPEAT_RUN = True`; leave `REPEAT_N = 10`, `REPEAT_SEED = 5980`. It writes to its own empty cache
   (`llm_label_cache_repeat`) and file (`query_visit_labels_repeat.csv`).
2. Run all, download the file to `data/labels/`, then set `REPEAT_RUN` back to `False`.
3. Locally (counts only):

   ```bash
   python eval/label_repeat_agreement.py data/labels/query_visit_labels_f.csv data/labels/query_visit_labels_repeat.csv
   ```

## Record in the protocol before any model runs

- SHA-256 of `query_visit_labels_f.csv` (`shasum -a 256 data/labels/query_visit_labels_f.csv`; on Windows
  `Get-FileHash data\labels\query_visit_labels_f.csv`).
- The largest call's input tokens and the model's context limit (input-size check).
- Cohen's kappa and positive agreement from the repeat run.
