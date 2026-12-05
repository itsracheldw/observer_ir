# Labeling: how the answer key is made (masterplan section 2.3)

`llm_labeler.py` is the labeling notebook in Databricks source format. It is Rachel's labeling notebook
(`labeling/llm_labeler.py` on the `rachel` branch, itself the protocol's `llm_labels_notebook.ipynb` with the paths in
widgets and token counts saved) with these changes only:

1. **Data-dictionary step** (masterplan 2.1 and 2.3): every coded value is sent with its answer label
   (`visit_source_id: 1 (clinic)`), every survey column header carries its question text
   (`visit_related_2 (During your most recent visit, did your provider listen carefully to you?)`), and checkbox
   columns read `1 (selected)` / `0 (not selected)`. The notebook imports `observer_eval.io.dictionary.apply_labels`
   from the repo, the same function the retrieval models' document builder uses, so both see identical labels.
   This adds widget 4 (the dictionary file) and widget 5 (the repo folder, only if it is not found automatically).
2. **Token counts** are saved under both the endpoint's names (`prompt_tokens`, `completion_tokens`) and the
   pipeline's (`input_tokens`, `output_tokens`).
3. `pyyaml` is added to the `%pip install` line (the repo's config loader needs it), and the run prints how many
   coded values the dictionary could not label.

The fixed instructions (the prompt), the model, the output limit (16,000 tokens), 4 calls at a time, the tables sent,
the lab window, labeling by topic and the "no file unless every visit succeeds" rule are Rachel's, unchanged.
`tests/test_checks_and_tools.py` runs this notebook end to end on the synthetic fixtures with a stand-in endpoint.

Records go only to the lab-approved Databricks endpoint (`system.ai.claude-opus-5-5`). Nothing this notebook writes
is committed except the final label file: the cache folders and the repeat file are git-ignored.

## Main run

1. In Databricks, clone the repo as a **Git folder** (Workspace > Create > Git folder, `itsrachelwu/observer_ir`, branch `main`)
   and open `labeling/llm_labeler.py` from it. It opens as a notebook.
2. Upload to approved workspace storage, e.g. a Unity Catalog volume (not the Git folder):
   - `data/queries_original.csv` (from this repo);
   - the tables folder (every export CSV; `audit_logs.csv` and `observation.csv` may be there, they are skipped);
   - the transcripts folder (104 CSVs, one per visit, named `<visit_occurrence_id>.csv`);
   - the data dictionary `observer_data_dic_tables_and_cols.xlsx`.
3. Fill in the widgets at the top: 1 queries CSV, 2 tables folder, 3 transcripts folder, 4 data dictionary.
   Leave 5 empty unless the notebook says the repo was not found.
4. Check the settings cell: `REPEAT_RUN = False`, `PILOT_N = None`, `TOPICS_CSV = None`. The cache folder
   `llm_label_cache` next to the queries CSV must not exist yet, so every label comes from this run.
   (Optional: set `PILOT_N = 3` first to try three visits, then delete `llm_label_cache` before the real run.)
5. **Run all.** About 104 calls, 4 at a time. If the run cell reports failures, rerun that cell (finished visits are
   cached), then the write cell. The write cell refuses to write the file while any visit is missing.
6. Download `query_visit_labels.csv` and `llm_label_usage.json` (both written next to the queries CSV) to
   `data/labels/` in your local clone. The usage log holds token counts only; the input-size check and the labeling
   cost (masterplan 4.5) read it.

## Repeat run (after the main run)

1. In the settings cell set `REPEAT_RUN = True`; leave `REPEAT_N = 10`, `REPEAT_SEED = 5980`. It writes to its own
   empty cache (`llm_label_cache_repeat`) and file (`query_visit_labels_repeat.csv`).
2. Run all, download `query_visit_labels_repeat.csv` and `llm_label_usage_repeat.json` to `data/labels/`, then set
   `REPEAT_RUN` back to `False`.
3. Locally (counts only): `python scripts/prechecks/label_repeat_agreement.py` (writes
   `results/prechecks/label_repeat_agreement.json`; `make prechecks` runs it with the other checks).

## Same-copy check (masterplan 2.1)

The labeler read the Databricks copy; the scored model runs read the same copy. One script counts both copies
(visit IDs, rows per table per visit, lab rows after the window, transcript rows: numbers only).

1. On Databricks, in a notebook cell of the Git folder (paths are your volume's):

   ```python
   import os, subprocess, sys
   os.environ["DATA_ROOT"] = "/Volumes/<catalog>/<schema>/<volume>/data"   # holds Tables/, Transcripts/, dictionary/
   os.environ["RESULTS_ROOT"] = "/Volumes/<catalog>/<schema>/<volume>/results"
   subprocess.run([sys.executable, "scripts/prechecks/same_copy_counts.py"], check=True)
   ```

2. Download `results/prechecks/same_copy_counts.json` from the volume as `same_copy_databricks.json`, then locally:

   ```bash
   python scripts/prechecks/same_copy_counts.py
   python scripts/prechecks/same_copy_compare.py same_copy_databricks.json results/prechecks/same_copy_counts.json
   ```

   Any count that differs is fixed or logged in the masterplan before a model runs.

## Record in the masterplan before any model runs

- SHA-256 of `query_visit_labels.csv` (`shasum -a 256 data/labels/query_visit_labels.csv`); the run manifest also
  records it.
- The largest call's input tokens and the median (printed by the write cell; `make prechecks` writes them to
  `results/prechecks/input_size_check.json`) next to the context limit (`labeling.context_limit` in
  `config/config.yaml`, 1,000,000).
- Cohen's kappa, positive specific agreement and whether the results are called preliminary, from the repeat run.
