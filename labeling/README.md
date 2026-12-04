# Labeling run on Databricks

1. Import this repo into the Databricks workspace (Repos, or workspace files). Copy the data to a Unity Catalog
   volume (e.g. `/Volumes/<catalog>/<schema>/observer/Tables`, `.../Transcripts`, `.../dictionary`).
2. Open `labeling/llm_labeler.py`. Set the widgets:
   - `TABLES_DIR`, `TRANSCRIPTS_DIR`, `DICTIONARY_PATH`: the volume paths;
   - `QUERIES_CSV`: `data/queries_original.csv` (in the repo);
   - `OUT_DIR`: a volume folder for the outputs; `CACHE_DIR`: an **empty** folder for a real run;
   - `ENDPOINT`: `system.ai.claude-opus-5-5`; `TOPICS_CSV`: `None`; `DRY_RUN`: `False`.
3. Run all cells (main run: 104 calls). The label file is written only if every visit succeeds; rerun to resume.
4. Repeat run: set `REPEAT_RUN = True` (10 visits, seed 5980) and run again; it uses `<CACHE_DIR>_repeat`.
5. Copy `query_visit_labels.csv` into `data/labels/` (committed), and `query_visit_labels_repeat.csv`,
   `llm_label_usage.json`, `llm_label_usage_repeat.json` into `data/labels/` (git-ignored).

A local dry run on the fixtures (nothing is sent anywhere):

```bash
OBSERVER_CONFIG_OVERRIDE=tests/fixtures/config_fixture.yaml DRY_RUN=True OUT_DIR=results_fixtures/labeling CACHE_DIR=results_fixtures/labeling_cache QUERIES_CSV=tests/fixtures/data/queries_original.csv python labeling/llm_labeler.py
```
