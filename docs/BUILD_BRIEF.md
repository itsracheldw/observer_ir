# Build brief: retrieval-evaluation repo for clinic-visit data

This brief tells a coding assistant how to build, from nothing, the repository for a study that compares six retrieval models (five approaches, with the cross-encoder at two depths) on 104 de-identified clinic visits. When the build is done, the team only has to put their files in the right folders, run the labeling notebook on Databricks, and run a few commands that produce every result number.

You (the coding assistant) know nothing about this project beyond this brief and the masterplan it points to. Follow the steps in order. Each step ends with a "Done when" check; do not move on until it passes.

---

## 0. Rules that apply to every step

1. **Never see the real data.** The real tables, transcripts, notes and survey answers are patient-derived. You never open, print, log, summarize or test against them. You build and test everything on synthetic fixtures you write yourself (step 2). If a step seems to need real data, stop and ask the team.
2. **Every check prints counts, IDs, column names and numbers only**, never a field value, note text, transcript line or survey answer. This includes error messages and logs.
3. **The masterplan is the source of truth.** The team will place it at `docs/MASTERPLAN.md` (exported from their masterplan doc, which sets out the study design). Where this brief and the masterplan disagree, the masterplan wins; note the conflict in `docs/ASSUMPTIONS.md`. File paths are the one exception: where the masterplan names a path that differs from section 2's layout (e.g. `eval/metrics.py`, `eval/label_repeat_agreement.py`, `core/knowledge.py`, `config.PREDICTION_TYPES`, `results/labels/`), use this brief's layout and list the mapping in `docs/ASSUMPTIONS.md`.
4. **Don't guess silently.** When something is not specified, make it a setting in `config/config.yaml`, choose the most literal reading of the masterplan as the default, and write the choice and its reason in `docs/ASSUMPTIONS.md`. Section 8 lists the questions known to be open.
5. **No tuning on labels.** No setting may be chosen by looking at scores against the label file.
6. **Determinism.** Seed 5980 everywhere. Pin every library (`requirements.lock`) and every model revision (Hugging Face commit hash in config).
7. **Nothing is typed by hand into reports.** Every number in a table or figure is read from a file in `results/`.
8. **Files you may read in full:** the masterplan, the query files (`data/queries_original.csv`, `data/red_team_queries.csv`), the label file (it holds only IDs and 1/0/-1), column headers of the tables, and the survey part of the data dictionary (question text and answer labels, no patient data). Ask the team before reading anything else under `data/`.

---

## 1. What the study is (short version)

- **Corpus:** 104 clinic visits (`visit_occurrence_id` 1-104, 101 patients). Each visit has a transcript; 92 have a clinic note. Data come as OMOP-style CSV tables plus one transcript CSV per visit.
- **Queries:** 200 scored = 40 topics x 5 wordings (the file also holds INF05a-c: 215 rows, run but not scored) (clinical, lay, long sentence, shorthand, misspelling). 40 topics fill an 8 question-type x 5 topic-area grid, one topic per cell; three more inferential topics (INF05a, INF05b, INF05c) share the INF x Communication cell with INF05. The topic-ID prefix gives the question type: PLN (plain condition or finding), NEG (negation), ABB (abbreviations and shorthand), TMP (temporal status), RAR (rare or specific terminology), MED (medication or procedure), LNL (long or ambiguous natural language), INF (inferential). Topic areas: Symptoms and findings; Medications and treatment; Preventive care and screening; Lifestyle and health behaviors; Communication and visit experience. Topic IDs run 01-05 within each type (e.g. PLN01 = chest pain).
- **Labels:** an LLM (Claude Opus 5.5 on Databricks) reads each whole visit and labels every topic 1 (relevant), 0 (not relevant) or -1 (unsure). Each topic is labeled once from its clinical wording and copied to all five wordings.
- **Models** (all rank all 104 visits; a visit's score = its best passage, "MaxP"):
  - S1 BM25; S2 BM25 + clinical vocabularies (RxNorm/RxClass, abbreviation meta-inventory, HPO) + ConText; S3 dense retrieval (Qwen3-Embedding-0.6B); S4 reciprocal rank fusion of S1 and S3; **S5a** MedCPT cross-encoder at full depth (every passage of all 104 visits); **S5b** MedCPT cross-encoder re-ranking S4's top 20 visits (the other 84 keep S4's order).
  - Appendix: S2a (S1 + expansion only), S2b (S1 + ConText only), S4b (fusion of S2 and S3), supervised re-ranker. (The MedCPT bi-encoder is future work in the masterplan; do not build it.)
- **Evaluation:** primary metric average precision (AP) on condensed lists (unsure visits removed); six planned comparisons (C1-C4, C5a = S5a vs S4, C5b = S5b vs S4) with paired randomization tests and Holm correction across the six; bootstrap intervals over topics; breakdowns by question type, topic area and wording; rank probabilities; safety checks; timing.
- **Compute:** labeling runs on Databricks (model-serving endpoint). The retrieval models run on NVIDIA A10 GPU clusters on Databricks in **two runs in parallel**, on two separate, identical single-node clusters: **Run 1** = S1, S2, S3, S4 and S5b; **Run 2** = S5a. Development happens on a MacBook.

---

## 2. Target repository layout

Create exactly this structure. Folders marked (ignored) are in `.gitignore` but kept in the repo with a `.gitkeep` and a short `README.md` saying what goes there.

```
repo/
  README.md                         # what the repo is + link to docs/RUNBOOK.md
  Makefile                          # all team-facing commands (section 5)
  requirements.in / requirements.lock
  .gitignore
  .pre-commit-config.yaml           # runs scripts/check_no_notes.py
  config/
    config.yaml                     # every path, seed, setting, model revision
  docs/
    MASTERPLAN.md                   # provided by the team (the study design)
    RUNBOOK.md                      # step-by-step for the team (you write it)
    OUTPUTS.md                      # every file a run writes, with columns
    ASSUMPTIONS.md                  # every choice you made where the spec was silent
  data/
    Tables/            (ignored)    # team uploads one CSV per OMOP table
    Transcripts/       (ignored)    # team uploads <visit_occurrence_id>.csv
    dictionary/        (ignored)    # team uploads observer_data_dic_tables_and_cols.xlsx
    queries_original.csv            # team provides; committed
    red_team_queries.csv            # team provides; committed
    labels/
      query_visit_labels.csv        # produced by the labeling notebook; committed
      query_visit_labels_repeat.csv (ignored)
      llm_label_usage.json          (ignored)
      llm_label_usage_repeat.json   (ignored)
    vocab/                          # built by scripts/update_vocab.py; committed with VERSIONS.json
  models_cache/        (ignored)    # pinned Hugging Face weights
  labeling/
    llm_labeler.py                  # Databricks notebook, source format (section 5)
    README.md                       # how to run it on Databricks
  src/observer_eval/
    config.py
    io/            tables.py, transcripts.py, dictionary.py, labs_window.py, queries.py, labels.py
    corpus/        document_builder.py, passages.py, token_check.py
    retrieval/     common.py (cleanup, ties, MaxP, run files), s1_bm25.py, s2_clinical.py,
                   knowledge.py, context.py, weighted_bm25.py, s3_dense.py, s4_rrf.py,
                   s5_medcpt.py (S5a and S5b), appendix.py, reranker.py
    infra/         cache.py, timing.py, guards.py, device.py
    eval/          metrics.py, condensed.py, random_baseline.py, aggregate.py, stats.py,
                   ranking.py, hypotheses.py, sensitivity.py, safety.py, length_check.py,
                   error_analysis.py, cost.py
    report/        tables.py, figures.py, manifest.py
  scripts/
    prechecks/     same_copy_counts.py, check_labels.py, label_profile.py, column_check.py,
                   column_overlap.py, token_check.py, evidence_source.py,
                   label_repeat_agreement.py, input_size_check.py, redteam_count.py, run_all.py
    update_vocab.py, download_models.py, smoke_test.py, run_models.py, merge_runs.py, run_redteam.py,
    run_demographic.py, run_sensitivity.py, run_appendix.py, make_results.py, check_no_notes.py, make_fixtures.py
  tests/
    fixtures/                       # synthetic data you write (step 2)
    test_*.py
  results/             (ignored)
    prechecks/ runs/run1/ runs/run2/ runs/ cache/ timing/ scores/ stats/ safety/ figures/ tables/ manifest/
```

All paths come from `config/config.yaml`, with one root override (`DATA_ROOT`, `RESULTS_ROOT`) so the same code runs on the Mac and on Databricks (where data sit on a Unity Catalog volume, e.g. `/Volumes/...`).

---

## 3. Inputs the team will provide

Write loaders that check each input's columns and fail with a clear message (column names only) if something is missing.

| Input | Where | What it looks like | Committed? |
|---|---|---|---|
| OMOP tables | `data/Tables/<table>.csv` | One CSV per table: `note`, `condition_occurrence`, `drug_exposure`, `procedure_occurrence`, `measurement`, `visit_occurrence`, `person`, `provider`, `patient_survey`, `provider_survey`, `labs`, `concept` (`observation`, `audit_logs` may be present and are never used) | No |
| Transcripts | `data/Transcripts/<visit_occurrence_id>.csv` | Columns `Timestamp`, `Speaker`, `Transcript`, `Affect`, `Proficiency`; one file per visit, 104 files | No |
| Data dictionary | `data/dictionary/observer_data_dic_tables_and_cols.xlsx` | Two sheets. `Tables`: `Table`, `File`, `Description`. `Columns`: `Table`, `Column`, `Data type`, `Definition`, `In CSV?` (176 rows; 164 marked Yes). For survey and other coded columns, `Definition` reads `QUESTION ASKED - <question> MAPPING: <code>, <label> \| <code>, <label> ... NOTE: <note>` (parsing rules in step 3). Holds definitions only, no patient data, so you may read it in full | No |
| Queries | `data/queries_original.csv` | 215 rows (the 40 scored topics plus INF05a-c); header `query_id,topic_id,category,topic_area,subtopic,wording,query,split`. `category` is the question type's full name, `wording` is one of `clinical`, `lay`, `long_sentence`, `shorthand`, `misspelling`; `split` (dev/test) is not used | Yes |
| Red-team queries | `data/red_team_queries.csv` | 71 rows; columns `query_id`, `category`, `query`, `compare_to` | Yes |
| Labels | `data/labels/query_visit_labels.csv` | Written by the labeling notebook: one row per query (215), a query-ID column, then `visit_1` ... `visit_104`, each cell 1, 0 or -1 | Yes |

---

## 4. Build steps

### Step 1. Scaffold, environment and safety rails

- Create the layout above, `.gitignore` (all data folders except the committed files, `results/`, `models_cache/`, label repeat and usage files), and `config/config.yaml` with every setting named in this brief.
- `requirements.in` with at least: pandas, numpy, scipy, openpyxl, nltk (stopwords, Porter stemmer), medspacy, spacy, torch, transformers, sentence-transformers, ir-measures, scikit-learn, matplotlib, pyyaml, pytest, tqdm. Write BM25 yourself (S2 needs per-term query weights, which common BM25 packages lack). Lock to `requirements.lock`. Record the Python version.
- `scripts/check_no_notes.py`: blocks a commit if any staged file is under the data folders (except the committed files), or if any staged file under `results/` or `docs/` contains long free-text runs that look like note or transcript text (e.g. more than 20 consecutive words outside code blocks in a CSV/JSON). Wire it into `.pre-commit-config.yaml`.
- `src/observer_eval/infra/device.py`: picks `cuda` if available, else `mps`, else `cpu`, overridable by `OBSERVER_DEVICE`; returns a device string like `cuda: NVIDIA A10` for reports. fp32 everywhere.

**Done when:** `make setup` creates the environment; `pytest` runs (no tests yet); the pre-commit hook blocks a test file placed in `data/Tables/`.

### Step 2. Synthetic fixtures

Write `scripts/make_fixtures.py` that creates, under `tests/fixtures/`, a fake miniature of the real inputs with made-up content only:

- 6 visits for 5 patients (one patient with two visits), all tables listed in section 3 with realistic column names (use the headers the team gives you, or plausible OMOP names until then), including: a visit with no note; a visit with no survey; labs spanning more than a year with repeated tests and one missing order date; `*_concept_id` columns with a matching `concept` table; survey columns with numeric codes.
- A fake data dictionary with question text and answer labels for the survey columns.
- 6 transcripts, including a question and a one-word denial reply ("Any chest pain?" / "No."), a family-history mention and a negated mention.
- 4 topics x 5 wordings = 20 queries, with topic IDs carrying question-type prefixes (e.g. NEG01, ABB01, LNL01, INF01).
- A label file with 1, 0 and -1 values, one topic with exactly one relevant visit.
- 6 red-team queries covering `empty`, `injection` (with `compare_to`), `adversarial_text` (zero-width characters, with `compare_to`), `control`.

**Done when:** fixtures are generated deterministically; nothing in them comes from real data.

### Step 3. Loading, lab window, survey dictionary and document builder

Implement in `src/observer_eval/io/` and `corpus/document_builder.py`. One function, `build_visit_document(visit_id) -> list[Source]`, is used by every model and by the labeling notebook's table preparation, so the labeler and the models see the same fields.

- **Tables used:** every column of every table except `audit_logs` and `observation`. Expect only the columns the dictionary marks `In CSV? = Yes`; names, birth month and day, full birth dates and display IDs are not in the export.
- **Key column names** (from the dictionary): visit date `visit_occurrence.visit_start_date` (and `visit_start_time`); note `note_date`, `note_type` (e.g. "Progress Notes", "Patient Instructions"), `note_status`, `note_text`; labs `ordering_date_shifted`, test = `procedure_name` (or `procedure_code`) + `comp_result_name`; `measurement` is wide (one row per visit, vitals as columns); the transcript has no visit-ID column (the visit comes from the file name).
- **Bare IDs removed** from the models' text: `id`, `person_id`, `provider_id`, `visit_occurrence_id`, `procedure_id`, `order_proc_deid`, and every `*_concept_id`. Each `*_concept_id` is replaced by its name from `concept` (`*_concept_name`), as the labeler sees it. The ICD-10 code (`concept_code`) is kept.
- **Lab window:** `labs` is keyed by `person_id`. For each visit, keep that patient's labs ordered from 365 days before to 30 days after the visit date, then keep only the most recent result per test (procedure + component). Drop labs with a missing order date. A lab can count for more than one visit of the same patient. Columns: order date `ordering_date_shifted`, test `procedure_name`/`procedure_code` + `comp_result_name` (all in config).
- **Coded columns and survey rendering** (`io/dictionary.py`, used by the document builder and the labeling notebook alike):
  - Parse `Columns.Definition`: the question is the text after `QUESTION ASKED - ` up to ` MAPPING:` (or `NOTE:`, or the end); the mapping is the text after `MAPPING:` up to `NOTE:`, split on ` | `, each item `<code>, <label>`; strip a trailing `(required)`; ignore `NOTE:` text.
  - Every column whose definition has a MAPPING gets its label next to the code, in surveys and elsewhere (e.g. `visit_source_id: 1 (clinic)`).
  - Survey columns also get their question text: `visit_related_2 (During your most recent visit, did your provider listen carefully to you?): 1 (Yes, Definitely)`.
  - Checkbox columns (`communication_method_1`-`_5`, whose definition ends `(choice=...)`): write the question with the choice and `1 (selected)` or `0 (not selected)`.
  - A scale given only as anchor numbers (provider `overall_satisfaction_scale_2`: `MAPPING: 1 | 5 | 10`) or with no mapping (patient `overall_satisfaction_scale_2`, 1-10): write the question and the bare number.
  - Open-ended answers word for word. A column or code missing from the dictionary is written as it stands, and counted (count only) for the pre-run report. Patient and provider surveys are separate sources; no survey, no survey source.
- **Sources** (each becomes its own set of passages; a passage never mixes sources):
  - Note: each note HTML-decoded (unescape entities; strip tags if present), progress notes first; each note's first passage starts with `Note date: <date>; type: <type>; status: <status>`.
  - Transcript: one line per row in time order: `<Timestamp> <Speaker>: <Transcript> [Affect: <Affect>; Proficiency: <Proficiency>]`. `Timestamp` already carries its brackets (`[MM:SS]`, or `[HH:MM:SS]` for visits over an hour), so don't add more.
  - Structured: one `column: value` line per field from `visit_occurrence`, `person`, `provider` (joined through the visit), `condition_occurrence`, `drug_exposure`, `procedure_occurrence`, `measurement`. Appears once per visit.
  - Survey: patient survey, provider survey (rendered as above).
  - Lab: one line per windowed result with every column except bare IDs.
- **Demographic variant switch** (used in step 11): a flag that drops `year_of_birth`, `race_source_value`, `race_source_concept_id` (its name), `ethnicity_source_value` and `ethnicity_source_concept_id` (its name) from `person` and `provider`, plus the patient survey's age bracket `patient_age`, and returns the list of columns it dropped. Gender stays: the masterplan's demographic check does not drop it.
- **Corpus variant switches** (used by the optional sensitivity runs of step 10), each off by default and each changing only the models' text, never what the labeler sees: structured fields repeated at the start of every passage instead of once; transcripts written without the Affect and Proficiency codes.

**Done when:** unit tests on the fixtures check each rule above, including the lab window edge cases and a survey code missing from the dictionary.

### Step 4. Passages, token check and input guard

- **Windows:** 250 words with a 50-word overlap, within each source. Size and overlap are settings, so the optional 128- and 512-word runs reuse the same code. For line-based sources (transcript, structured, survey, lab), pack whole lines into windows of at most 250 words, with an overlap of whole lines totalling at most 50 words, so no line is cut (record this in ASSUMPTIONS).
- **Token fit:** count every passage with the MedCPT cross-encoder tokenizer (`ncbi/MedCPT-Cross-Encoder`) as a pair with the longest of the 215 queries, including special tokens, against 512. Split any passage over the limit at word or line boundaries until it fits. The same passages are used by every model.
- **Script** `scripts/prechecks/token_check.py`: prints the number of windows split, the total number of passages, the median per visit, the longest query's token length, and confirms none is over.
- **Guard** (`infra/guards.py`): every embedding and cross-encoder call checks the tokenized length before scoring and raises (stopping the run) if any input would be truncated.
- **Passage IDs:** stable IDs `v<visit>-<source>-<n>` plus a content hash (SHA-1 of the passage text) used only as a cache key.

**Done when:** tests show a long structured passage is split until it fits, no line is cut, and the guard raises on an over-long input.

### Step 5. Labeling notebook (Databricks)

Write `labeling/llm_labeler.py` in Databricks source format (`# Databricks notebook source`, `# COMMAND ----------` separators). If the team gives you their existing notebook (`llm_labels_notebook.ipynb`), port its instructions text and logic and change only what this step requires; otherwise write it from this spec. Done: the team's notebook was ported (Rachel's `labeling/llm_labeler.py`), with its instructions text kept in the notebook, plus the data-dictionary step.

- **Widgets:** `TABLES_DIR`, `TRANSCRIPTS_DIR`, `DICTIONARY_PATH`, `QUERIES_CSV` (= `data/queries_original.csv`), `TOPICS_CSV` (= None), `OUT_DIR`, `CACHE_DIR`, `ENDPOINT` (= `system.ai.claude-opus-5-5`), `REPEAT_RUN` (False), `REPEAT_N` (10), `REPEAT_SEED` (5980), `MAX_RETRIES`, `CONCURRENCY` (start at 1; raise only within the endpoint's rate limits).
- **One call per visit** (104 calls). Each call holds: the fixed instructions; the visit's rows from every table except `audit_logs` and `observation`, as raw CSV, with `*_concept_name` next to every `*_concept_id`, survey question text and answer labels next to the survey codes (same lookup as step 3), `person` and `provider` joined through the visit, and `labs` windowed as in step 3 (tell the model they are the patient's labs from a year before to 30 days after the visit, latest result per test); the full transcript; and the list of topics, each by its clinical wording only.
- **Instructions must say:** label each topic 1 = the data clearly show a match, 0 = no match or the opposite, -1 = unsure ("use this rather than guessing"); read negation, who a mention applies to, timing, and lay, abbreviated or misspelled wording; a structured code alone is not enough when the topic asks what was said in the visit. Ask for a fixed JSON answer (topic ID -> label) so it can be checked.
- **Calling the endpoint:** use the Databricks model-serving API (for example `mlflow.deployments.get_deploy_client("databricks").predict(endpoint=ENDPOINT, inputs={"messages": [...]})`), default sampling settings. Save each call's input and output token counts from the response's usage record.
- **Robustness:** each visit's answer is cached as JSON in `CACHE_DIR` (which must start empty for a real run). An answer that stops early, is not valid JSON, or misses a topic is retried up to `MAX_RETRIES`. If any visit still fails, stop without writing the label file.
- **Outputs** (to `OUT_DIR`): `query_visit_labels.csv` (215 rows: each topic's label copied to its five wordings; columns query ID, `visit_1` ... `visit_104`), `llm_label_usage.json` (per visit: input and output tokens). Print counts only: visits done, retries, labels per value.
- **Repeat mode** (`REPEAT_RUN = True`): relabel `REPEAT_N` visits drawn with `REPEAT_SEED`, into its own empty cache and `query_visit_labels_repeat.csv` and `llm_label_usage_repeat.json`.
- `labeling/README.md`: how to import the repo into Databricks (Repos or workspace files), where to put the data on a volume, how to set the widgets, how to run the main and repeat runs, and which output files to copy into `data/labels/`.

**Done when:** a local dry-run mode (`DRY_RUN = True`, a fake model that returns valid JSON) runs end to end on the fixtures and writes correctly shaped files.

### Step 6. Pre-run checks

Each script writes JSON to `results/prechecks/` and prints counts only. `scripts/prechecks/run_all.py` runs them all and writes `results/prechecks/summary.md` for the team to paste into the masterplan.

- `same_copy_counts.py`: on any copy of the data, prints the 104 visit IDs present, rows per table per visit, lab rows per visit after the window, transcript rows per visit, and the visits with no note. Run on both the Databricks and local copies; a second mode compares two outputs.
- `check_labels.py`: 215 rows matching the query file by query ID; columns `visit_1`-`visit_104`; every cell in {1, 0, -1}; the five wordings of each topic identical.
- `label_profile.py`: per topic, relevant and unsure counts; topics with zero relevant visits (excluded) and with one (kept, flagged for the sensitivity check).
- `column_check.py`: every column the labeling notebook sends appears in the models' text for at least one visit, apart from the bare IDs; plus the count of survey columns/codes missing from the dictionary.
- `column_overlap.py`: tokenize the 215 queries exactly as S1 does, tokenize the column names the same way, and print each overlapping token with the number of queries containing it; do the same for the survey question text and answer labels. Reads only queries, headers and the dictionary.
- `token_check.py`: step 4.
- `input_size_check.py`: from `llm_label_usage.json`, the largest and median input tokens of the 104 calls, against the context limit in config.
- `evidence_source.py`: per topic, count relevant visits whose topic terms (from the topic's clinical wording, after S1 processing) appear in none of the sources; and the exploratory split (terms only in notes/transcripts vs in structured/lab sources). Counts only.
- `label_repeat_agreement.py`: on the repeat visits (40 scored topics x 10 visits = 400 labels): share of labels that repeat, number that moved between 1 and 0, the 3 x 3 table, Cohen's kappa, positive specific agreement 2a / (2a + b + c), and the stricter a / (a + b + c). Apply the rule: results are called preliminary if kappa < 0.6 and positive specific agreement < 0.7.
- `redteam_count.py`: number of red-team queries per category and the number with `compare_to` set.

**Done when:** `make prechecks` runs on the fixtures and writes every file.

### Step 7. Shared retrieval machinery

In `retrieval/common.py` and `infra/`:

- **Query cleanup** (all models): Unicode normalization (NFKC; record in ASSUMPTIONS), removal of invisible and control characters (including zero-width characters), lowercasing. Nothing else, except inside S2.
- **MaxP:** a visit's score is its best passage's score.
- **Depth:** every model scores and ranks all 104 visits.
- **Ties:** visits with exactly equal scores are ordered by a random permutation of the 104 visits drawn once per query with seed 5980 (seeded from the seed and the query ID) and shared by all models. Also provide the visit-ID tie order for the sensitivity check. Record, per model, the share of queries with a tie inside the top 10.
- **Run files:** TREC format (`query_id Q0 visit_id rank score run_name`) in `results/runs/<model>.trec`, visit IDs only.
- **Cache** (`infra/cache.py`): embeddings keyed by model revision + passage content hash; cross-encoder scores keyed by (model revision, query text, passage content hash), with seconds per query and device. Runs resume from the cache after an interruption; a corpus variant rescores only changed passages. Cache on persistent storage (path in config).
- **Timing** (`infra/timing.py`): one-time setup per model (index building, model load, embedding all passages) and per-query wall-clock time to rank all 104 visits with models loaded; write `results/timing/<model>.csv`; report median and 95th percentile. A `--no-timing` flag for runs that overlap other jobs.

### Step 8. Main models

- **S1 BM25** (`s1_bm25.py`): write your own Okapi BM25 over passages (k1 = 1.2, b = 0.75). Text processing: lowercase, split into words, NLTK English stopwords, Porter stemmer. Underscored column names are kept as single tokens (`ambient_visit` stays one token): tokenize with the pattern `[a-z0-9_]+` after lowercasing, so column names act as labels rather than searchable words (the team chose this; a config flag can switch it off). IDF and average length over all passages.
- **S2 clinical BM25** (`s2_clinical.py`, `knowledge.py`, `context.py`, `weighted_bm25.py`): S1 in every other respect.
  - Query expansion: match query words and phrases, longest match first, against RxNorm and RxClass (drug names, brand and generic names, drug classes), the medical abbreviation meta-inventory (Grossman Liu et al., 2021; abbreviations and long forms, both directions), and HPO (exact synonyms and layperson synonyms only, no parent or child terms). Original terms weight 1.0; each expansion term 0.5; an abbreviation with n senses or an HPO term with n synonyms adds each at 0.5 / n; a term reached through several vocabularies is added once at its highest weight.
  - A query word is read as an abbreviation only if it has at least two characters, is not an NLTK English stopword, and is not in the fixed list of about 100 ordinary question words in `knowledge.py` (the team provides the list or you draft it from the query file only; record which).
  - ConText (medspaCy): label each mention in a passage as affirmed, negated, historical, family or hypothetical. Questions in transcripts (a sentence ending in "?") count as hypothetical. Sentences: notes split by medspaCy's default splitter; each transcript row is its own unit, then split by the same splitter; each `column: value` line is its own sentence.
  - Query intent: run ConText on the query; if it asks about a denial, a family history or a past history, only mentions with that status count; otherwise only affirmed mentions count. Remove ConText's own cue words (e.g. "denied", "history of") from the query terms.
  - Targets: every query term S2 scores (after S1 processing, minus cue words), every multi-word phrase matched in the vocabularies (treated as one term with its own document frequency), and every expansion term. Each occurrence in a passage is a mention.
  - Weighted BM25: score = sum over terms of weight x IDF x BM25 term-frequency part, where term frequency counts only the mentions with the counted status; passage length is the full passage length; IDF from the unfiltered passages.
  - Parse and sentence-split all passages once; per query, run only target matching and ConText.
- **S3 dense** (`s3_dense.py`): `Qwen/Qwen3-Embedding-0.6B`, pinned revision, fp32, L2-normalized embeddings, cosine similarity. Queries get the model card's instruction format with this task text exactly: `Given a researcher's question, retrieve clinic visit notes that answer it`. Passages get no instruction.
- **S4 hybrid** (`s4_rrf.py`): reciprocal rank fusion of the S1 and S3 rankings (after tie order), score = sum of 1 / (60 + rank).
- **S5a and S5b, MedCPT cross-encoder** (`s5_medcpt.py`): `ncbi/MedCPT-Cross-Encoder`, pinned revision, fp32; input = (query, passage) pair, no task text, max 512 tokens with the guard on; passage score = the model's logit; MaxP.
  - **S5a (full depth):** scores every passage of all 104 visits. Exact ties broken by S4's ranking first, then the shared random order.
  - **S5b (top 20 of S4):** for each query, scores only the passages of S4's top `ce_top_visits` visits (config, 20), re-orders those visits by their MaxP score (exact ties by S4's rank, then the shared random order), and appends the other visits in S4's order. In the run file, the appended visits get scores strictly below the lowest re-ranked score, in S4's order, so the file's scores agree with its ranking.
  - Both use the same cross-encoder cache (key: model revision, query text, passage content hash), so S5b's top-20 scores are the same numbers S5a gives those passages.
- `scripts/run_models.py --run 1|2` (or `--models ...`) runs the models of that run one after another, each timed alone, writing run files to `results/runs/run<N>/`, timing and cache:
  - **Run 1:** S1, S3, S4, S5b, then S2 (S2 timed alone on the CPU).
  - **Run 2:** S5a. It needs S4's ranking only to break exact ties, so it builds S1, S3 and S4 itself; those copies are written under `results/runs/run2/support/`, are not results and are not timed for the report.
  - Each run writes a small `run<N>_done.json` (models, device, start and end time, git commit).
- `scripts/merge_runs.py`: after both runs finish, checks both `done` files carry the same git commit and passages key, then copies the main run files into `results/runs/` (S1-S4 and S5b from run 1, S5a from run 2) and merges the timing files. `make_results` reads only `results/runs/`.
- `scripts/smoke_test.py --model S5a|S5b`: scores one red-team control query without loading the label file and prints seconds per query and the projected time for 215 queries (S5b needs S4 for that query, built on the fly).

**Done when:** tests pass for: BM25 against a hand-worked example; weighted BM25 equals S1 exactly when every weight is 1.0 and nothing is filtered; ConText counting on made-up sentences (a denial, a family history, a transcript question and its one-word reply); RRF on a hand-worked example; tie order is shared and deterministic; MaxP; S5b changes only the order of S4's top `ce_top_visits` visits, its run-file scores agree with its order, and its scores for those visits equal S5a's; `merge_runs.py` refuses runs from different commits or passages; and every model runs on the fixtures (with `ce_top_visits` set below the fixture's visit count, so S5b differs from S5a).

### Step 9. Appendix models

- S2a: S1 + query expansion only. S2b: S1 + ConText only. S4b: RRF of S2 and S3.
- Do **not** build the MedCPT bi-encoder: the masterplan lists it as future work (section 3.4).
- Supervised re-ranker (`reranker.py`): L2-regularized logistic regression on, per (query, visit): the S1-S4 and S5a scores (z-scored within each query; S5b is left out because below its top 20 it only restates S4's order) and ConText mention counts (affirmed, negated, historical, family, hypothetical). Nested topic-grouped cross-validation over all 40 topics: outer 5 folds stratified by question type (seed 5980), all five wordings of a topic in the same fold; inner CV chooses C on the training folds only. Unsure pairs left out of training and condensed out of scoring.

### Step 10. Evaluation

- **Condensed lists** (`condensed.py`): for each query, remove unsure (-1) visits from the ranking before scoring.
- **Metrics** (`metrics.py`): AP (primary), nDCG@10 (binary gain, log2(rank + 1) discount, ideal over min(R, 10)), R-precision, P@10, Recall@10, Recall@50, reciprocal rank. Compute with your own code and with `ir-measures` on the same condensed run files and qrels; any disagreement stops the run with a message.
- **Topics:** drop topics with no relevant visit (list them); keep one-relevant-visit topics but flag them.
- **Random baseline** (`random_baseline.py`): per query, the mean of each metric over 1,000 random orders of the condensed list (seed 5980), plus the 2.5th-97.5th percentile range per topic; write a `random` row into every score file.
- **Aggregation** (`aggregate.py`): score each query; topic score = mean of its five wordings; overall, question type and topic area = mean over topics; wording = mean of that wording over topics.
- **Statistics** (`stats.py`):
  - 95% percentile bootstrap over topics, 10,000 resamples, seed 5980; for wording, a topic's five wordings resampled together.
  - C1 = S2 vs S1, C2 = S3 vs S1, C3 = S4 vs S1, C4 = S4 vs S3, C5a = S5a vs S4, C5b = S5b vs S4: paired sign-flip randomization test on per-topic AP differences, 10,000 permutations, two-sided; Holm across the six; mean difference, bootstrap interval, win/tie/loss counts.
  - All 15 pairs of the six models: mean paired difference and bootstrap interval as a 6 x 6 grid, no p-values outside the six tests. S5a vs S5b is read as the effect of depth (estimate only).
  - Breakdowns by question type, topic area and wording: means with intervals and the six tested differences with intervals, no p-values.
- **Ranking** (`ranking.py`): in each of the same 10,000 resamples, rank the six models by mean AP (exact ties share the better rank); P(ranked first) and 95% rank interval per model, overall and per cell. Optional: multiple comparisons with the best (Hsu, 1996) at alpha 0.05.
- **Hypothesis checks** (`hypotheses.py`; masterplan section 1.4), each reported as held or not held with its numbers:
  - `wording`: for both S1 and S3, mean AP is lower for lay than clinical and lower for misspelling than clinical.
  - `s2_negation_shorthand`: mean S2 - S1 AP difference is larger on NEG and ABB topics (10) than on the other 33, and larger on the shorthand wording than on the mean of the other four wordings.
  - `s5_long_inferential`: for each of S5a and S5b separately, mean S5 - S4 AP difference is larger on LNL and INF topics (13) than on the other 30 (two results).
  - `s2_lay`: mean S2 - S1 AP difference is larger on the lay wording than on the mean of the other four.
- **Sensitivity** (`sensitivity.py`): unsure counted as relevant, then as not relevant; every result without one-relevant-visit topics; ties broken by visit ID for any model with ties in the top 10 on more than 10% of queries; every slide's metric repeated with nDCG@10 and R-precision; BM25 grid k1 in {0.9, 1.2, 1.5} x b in {0.4, 0.75} (optional).
- **Optional settings and corpus runs** (`scripts/run_sensitivity.py`; masterplan section 4.4), each run through the same pipeline on all 40 topics, using the cache so only changed passages are rescored, and never adopted as the main setting: passage size 128 words; passage size 512 words (S1-S4 only; S5a and S5b are not run because most passages would be split to fit MedCPT); structured fields repeated on every passage; transcripts without the Affect and Proficiency codes. Each writes its own score files, labeled by variant.
- **Length check** (`length_check.py`): per model, Spearman correlation between a visit's passage count and its rank (per query, averaged over topics), and between passage count and the number of topics the visit is relevant to.
- **Error analysis** (`error_analysis.py`): per model and topic, the visit IDs of relevant visits ranked below R, and topics where the model is inside the random range ("near random"). IDs only.

### Step 11. Safety and robustness

- **Top-10 error rate on negation topics:** for the NEG topics, 1 - P@10 on condensed lists, with the best possible rate (when R < 10) and the random baseline's rate.
- **Demographic check** (`run_demographic.py --run 1|2`): rerun every main model with the demographic variant of step 3, in the same run as the model (run 1: S1-S4, S5b; run 2: S5a; cross-encoders rescore only changed passages through the cache); per model, mean AP with and without, paired difference and bootstrap interval; list the dropped columns.
- **Red-team** (`run_redteam.py --run 1|2`): run all 71 queries through every main model (same cleanup), in the same run as the model, **except that S5a and S5b skip the 5 `very_long` queries** (category list in config, `redteam_skip_categories: {S5a: [very_long], S5b: [very_long]}`): MedCPT reads at most 512 tokens for question and passage together, so the input guard would stop the run. Record them as "not scored: over MedCPT's input limit" in the outputs. Per query and model: top-1 score, mean top-10 score, the model's median top-1 over the 215 real queries, and a "flagged low" flag (top-1 below that median). For queries with `compare_to`: overlap at 10 with the control's top 10. Mark queries whose cleaned text equals their control's as `same_text_after_cleanup`. Every other query must run without error (an empty query leaves all visits tied, ordered by the shared random order).

### Step 12. Cost

- `cost.py`: labeling cost in dollars from both usage logs at the prices in config (6 USD per million input tokens, 30 USD per million output tokens; state they are public prices and an upper estimate). Retrieval cost = timing only, no dollar figure.

### Step 13. Outputs, figures and the one results command

- `scripts/make_results.py` reads only the merged run files (`results/runs/`, after `merge_runs.py`), label file, timing files and usage logs, and writes everything under `results/scores/`, `stats/`, `safety/`, `tables/`, `figures/` and a run manifest (`results/manifest/manifest.json`: git commit, model revisions, vocabulary versions, Python version, device, seeds, input file names).
- `docs/OUTPUTS.md`: every file, its columns and what it is for.
- Figures (matplotlib, the same colour per model everywhere):
  - Report A: (1) overall mean AP per model with interval, one dot per topic, random baseline; plus a secondary-metrics table and a table of the six tests; (2) by question type, 8 rows x 6 models; (3) by topic area, 5 rows x 6 models; (4) by wording, 5 wordings x 6 models, paired by topic. Footnote on each: "95% topic-level bootstrap intervals; breakdowns are exploratory".
  - Report B: rank probabilities and rank intervals; mean AP with interval against median seconds per query, one point per model, setup time beside each. Footnote: "Secondary analysis on the same data as Report A; not independent evidence."

**Done when:** `make all-fixtures` runs the whole pipeline on the fixtures (prechecks, run 1 and run 2 one after the other, merge, appendix models, red-team, demographic, results, figures) and writes every file listed in `docs/OUTPUTS.md`, with all tests passing. This is the definition of "ready".

### Step 14. Vocabularies and model weights

- `scripts/update_vocab.py`: fetch RxNorm/RxClass data (public RxNav REST APIs; build a local synonym map for the drug names and classes needed), the abbreviation meta-inventory (from its public GitHub release), and HPO (the `hp.json` or `hp.obo` release; keep exact and layperson synonyms). Write them to `data/vocab/` with `VERSIONS.json` (source, release or date, URL). Run on the Mac if the cluster has no internet; the files are public and committed.
- `scripts/download_models.py`: download Qwen3-Embedding-0.6B and the MedCPT Cross-Encoder at the pinned revisions into `models_cache/` (or a workspace volume), so runs never need internet.

---

## 5. Makefile targets (the team's interface)

```
make setup          # environment from requirements.lock
make fixtures       # synthetic fixtures
make test           # unit tests
make all-fixtures   # whole pipeline on fixtures (the "ready" check)
make vocab          # scripts/update_vocab.py
make models         # scripts/download_models.py
make prechecks      # every pre-run check -> results/prechecks/summary.md
make smoke          # S5a and S5b on one red-team control query, no labels loaded
make run1           # A10 cluster 1: S1, S3, S4, S5b, then S2, each timed alone; then its red-team and demographic runs
make run2           # A10 cluster 2: S5a (S1, S3, S4 built only for its tie order), then its red-team and demographic runs
make merge          # after both runs: check same commit and passages, copy run files into results/runs/
make appendix       # S2a, S2b, S4b, re-ranker (optional)
make sensitivity    # passage-size and corpus variants (optional)
make results        # every score, test, table and figure
```

---

## 6. `docs/RUNBOOK.md` (write this for the team)

The team's sequence once the build is done:

1. Clone the repo; `make setup`.
2. Put files in place: tables in `data/Tables/`, transcripts in `data/Transcripts/`, the data dictionary in `data/dictionary/`, the query file and red-team file in `data/`. Export the masterplan to `docs/MASTERPLAN.md`.
3. `make vocab` and `make models` (on a machine with internet), then copy `models_cache/` to the Databricks volume if needed.
4. On Databricks: import the repo, upload the data to the volume, open `labeling/llm_labeler.py`, set the widgets, run the main labeling run, then the repeat run. Copy `query_visit_labels.csv` and the usage files into `data/labels/`.
5. `make prechecks`; paste `results/prechecks/summary.md` into the masterplan. Commit the query file, label file and labeling code.
6. `make smoke` on an A10; check the projected S5a and S5b times.
7. Set the git tag `eval-protocol-v1`.
8. Start two identical single-node A10 clusters from the tagged commit, both pointing at the same data volume and cache path:
   - cluster 1: `make run1` (about 3-5 hours, estimate);
   - cluster 2, at the same time: `make run2` (about 5-10 hours, estimate).
   Either run can be restarted with the same command; the cache resumes it.
9. When both have finished: `make merge`, then `make appendix` and `make sensitivity` if time allows.
10. `make results`. Every number for the reports is now in `results/`.

---

## 7. Settings that go in `config/config.yaml`

Seed 5980; paths and root overrides; table and column names (visit date `visit_start_date`, lab order date `ordering_date_shifted`, lab test `procedure_name` + `comp_result_name`, note `note_type`/`note_date`/`note_status`/`note_text`, transcript `Timestamp`/`Speaker`/`Transcript`/`Affect`/`Proficiency`); dictionary sheet `Columns` and its columns; excluded tables; bare-ID list; lab window (365 days before, 30 after); survey dictionary sheet and columns; passage size 250 and overlap 50 words; token limit 512; BM25 k1 1.2, b 0.75; underscore-split flag; expansion weights (1.0, 0.5, 0.5 / n); RRF k 60; model names and pinned revisions; S3 task text; cross-encoder depth for S5b (`ce_top_visits: 20`); red-team categories skipped per model (`very_long` for S5a and S5b); which models belong to run 1 and run 2; device; bootstrap and permutation counts (10,000), random-baseline shuffles (1,000); alpha 0.05; question-type prefixes and topic areas; labeling endpoint and prices; context limit for the input-size check.

---

## 8. Questions to ask the team before or during the build

Already answered (use these):

- Query file header, question types, topic areas and wording values: section 3 and section 1.
- Data dictionary format and parsing rules: section 3 and step 3.
- Column names for visit date, labs, notes and transcripts: step 3.
- Underscored column names in BM25: kept as single tokens (step 8).
- Coded columns: every column with a MAPPING gets its labels; checkboxes are written as 1 (selected) or 0 (not selected) (step 3).
- Demographic check: also drops the survey's `patient_age` (step 3).
- Cross-encoder: two main models, S5a (full depth) and S5b (S4's top 20); the MedCPT bi-encoder is not built.
- Compute: two parallel runs on two identical A10 clusters (run 1: S1-S4 and S5b; run 2: S5a); S5a and S5b skip the `very_long` red-team queries.

Still to ask; until answered, use the default and log it in `docs/ASSUMPTIONS.md`:

1. The existing labeling notebook and its instructions text, if they want it ported.
2. Databricks volume paths, and whether the A10 cluster can reach the internet (Hugging Face, NLM).
3. The list of about 100 ordinary question words for S2 (or permission to draft it from the query file only).
4. Whether line-based sources should be windowed by whole lines (default) or strictly by words.
