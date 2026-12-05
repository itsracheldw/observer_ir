# Assumptions and choices where the masterplan or the brief were silent

Each choice is the most literal reading of docs/MASTERPLAN.md, set in `config/config.yaml` where it is a setting.

## Layout (brief section 2) and path mapping

| Brief / masterplan name | Here |
|---|---|
| `eval/metrics.py`, `eval/label_repeat_agreement.py` | `src/observer_eval/eval/metrics.py`; `src/observer_eval/prechecks.py` (`label_repeat_agreement`), script `scripts/prechecks/label_repeat_agreement.py` |
| `core/knowledge.py` | `src/observer_eval/retrieval/knowledge.py` |
| `config.PREDICTION_TYPES` | `queries.question_types` in `config/config.yaml` |
| `results/labels/` | `results/prechecks/` |
| `retrieval/s3_dense.py`, `s5_medcpt.py` | `retrieval/neural.py` (both models) + `runner.py` (S5a/S5b ranking) |
| `retrieval/s4_rrf.py`, `appendix.py` | inside `runner.py` (RRF and S2a/S2b/S4b need no separate module) |
| `eval/length_check.py`, `error_analysis.py`, `cost.py` | `eval/misc.py` |
| `io/labs_window.py` etc. | as named |
| `report/tables.py` | tables are written into `results/deck/deck_inputs.md` by `report/deck_inputs.py` |

## Data and text

- **Note header** is rendered `note_date: ...; note_type: ...; note_status: ...` plus any other non-ID note column, not
  `Note date: ...` as the brief wrote: the parity rule (masterplan 2.1) renders every column as "column: value", and
  the column check needs the column names to find them.
- **Empty values are left out** of the models' text (`tables.skip_empty_values`); the column check reports columns
  that are never filled.
- **Structured passage** lines are grouped under a `[table]` label line (e.g. `[condition_occurrence]`).
- **Transcript tags** `[Affect: ...; Proficiency: ...]` are written only for non-empty values.
- **Transcript order:** rows are sorted by their Timestamp when every row's timestamp parses; otherwise file order is
  kept and the count of unreadable timestamps is reported.
- **Lab dates** are parsed with mixed formats (a timestamp with a time zone next to plain dates) and compared as dates.
- **Survey columns the dictionary doesn't describe** are written as they stand and counted.
- **quickumls:** medspaCy imports it at load time for a UMLS component this study never uses. Where it can't be built
  (Python 3.13 here), an empty stand-in module is registered so ConText loads (`retrieval/context.py`).

## Passages

- **Line-based sources** (transcript, structured, survey, lab) pack whole lines into windows of at most 250 words with a
  whole-line overlap of at most 50 words (brief open question 4: whole lines). A single line longer than 250 words
  is split by words; the count is reported (`long_lines_split`).
- **Token fit:** each passage is counted with the MedCPT tokenizer as a pair with the longest of the 215 queries
  (`tokenizer(query, passage)` with special tokens); over-limit passages are halved at line or word boundaries until
  each piece fits, for every model.

## Retrieval

- **Query cleanup:** Unicode NFKC, removal of format (Cf) and control (Cc) characters, lowercasing, collapsed spaces.
- **BM25 IDF:** Robertson-Sparck Jones with +1 inside the log, `log(1 + (N - df + 0.5) / (df + 0.5))`, never negative.
- **S2 targets:** phrases are matched on consecutive non-stopword stemmed tokens.
- **S2 query intent:** ConText on the query, with every content word as a target; intent = the negated / historical /
  family flags it assigns; every ConText cue span in the query is removed from S2's terms.
- **Ordinary words list** (`retrieval/knowledge.py`, about 140 words): drafted from the query file only, no labels or
  model output (brief open question 3).
- **Vocabularies are reduced to what the queries can reach:** S2 looks up only the query's own words, so
  `update_vocab.py` keeps entries matching a 1-6-word phrase of the query or red-team files. RxNorm: a phrase that
  is an exact RxNorm name gets its related ingredient and brand names; RxClass: a phrase that is an exact class name
  gets its member ingredients (a word like "statin" that is not itself a class name gets no class expansion). Only query phrases that are exact RxNorm **ingredient** names (term types IN, PIN, MIN) seed a name group; brand names are reached through their ingredient's group, so brand names that are everyday words ("today", "dragon") never expand a query. The names and class lists are downloaded once and matched locally; the matched phrases are listed in `data/vocab/VERSIONS.json`.
- **Cross-encoder cache shards:** each run writes its own shard, so two clusters never write the same file and each
  run's timing is its own compute. S5b's scores for the top 20 come from the same model and inputs as S5a's; across
  the two clusters they agree up to floating-point batch effects (exactly, within one process, as the tests check).
- **Timing composition:** S4's per-query time includes S1's and S3's; S5b's includes S4's; S5a's is its own scoring
  plus MaxP (S4 only breaks its exact ties). Setup: S1/S2 index building; S3 model load + embedding every passage
  (the recorded embedding time if the embeddings came from the cache); S5a/S5b model load.
- **Red-team overflow:** besides the configured `very_long` skip for S5a/S5b, any other red-team query that would be
  over a model's input limit is recorded as "not scored" instead of stopping the run; for the 215 real queries the
  guard stops the run (masterplan 3.5).
- **Embedding model inputs** are checked against 8192 tokens (`models.dense.max_tokens`).

## Evaluation

- **Tie in the top 10:** two adjacent visits among the first 11 with equal scores.
- **ir-measures cross-check** is fed scores = -rank, so the two tools can't break ties differently.
- **Repeat-run agreement** is computed on the clinical-wording rows (one per topic; the five wordings share labels)
  for the visits in the repeat file (or in the repeat usage log, if present).
- **Evidence-source check:** a topic term "appears" in a source if the stemmed, stopword-free token appears there.
- **Recommendation:** models whose 95% rank interval includes first place share the lead; the fastest of them by
  median time per query is named; if one model leads alone and a faster one doesn't share the lead, both are named.
- **Best-model test (Hsu, 1996)** is optional in the masterplan and not built.
- **Sensitivity passage sizes:** 128 words with a 25-word overlap; 512 words with a 100-word overlap (the overlap is
  scaled from 50 at 250). The settings and corpus runs use S1-S4 and S5b by default; S5a only with `--with-s5a`.
- **Bootstrap/permutation draws** are seeded from 5980 and a tag (the comparison or breakdown cell), so each analysis
  is reproducible on its own.

## Labeling notebook

- `labeling/llm_labeler.py` is Rachel's notebook (the protocol's `llm_labels_notebook.ipynb` with widgets and token
  counts) plus the data-dictionary step, which imports `observer_eval.io.dictionary.apply_labels` from the repo so
  the labeler and the models render surveys and coded values with the same code. Its prompt, model, output limit
  (16,000), 4 workers and retries are unchanged. See `labeling/README.md`.
- The usage log carries both `prompt_tokens`/`completion_tokens` and `input_tokens`/`output_tokens`; the pipeline reads
  either (`io/labels.usage_tokens`). The input-size check fails if any call has no token count or the number of calls
  is not 104.
- **Lab test key** follows the notebook: `procedure_name` + `comp_result_name` (no fallback to `procedure_code`).
  `person_display_id`, which the notebook drops from labs, is dropped from the models' text too
  (`tables.drop_columns`).

## Search app

- `src/observer_eval/app/`: FastAPI service + one HTML page, on top of `runner.Pipeline` (run tag `app`; it reuses
  run 1's passage embeddings through `app.embedding_cache_tag`). Each visit shows the passage MaxP took its score
  from; for S4 that is the passage of whichever fused model ranks the visit higher, and for S5b's visits below the
  top 20, S4's.
- A query's ID in the app is `app-` + SHA-256 of the cleaned query, so the shared random tie order is fixed per
  query. Phone numbers and e-mail addresses are masked before display (the data are already de-identified).
- Default model: config `app.default_model` (S4) until `results/deck/deck_inputs.json` from a real run names a
  recommendation that the app offers; fixture results never change it.

## Environment

- `requirements.lock` was resolved for Python 3.13 on linux x86_64; GPU-only wheels carry a linux marker so it also
  installs on the Mac. If the run machine's Python differs and an install fails, `make lock` there and commit.
- Model revisions are pinned at first download (`make models` writes `config/models_lock.json`); later downloads use
  the pinned revision.
