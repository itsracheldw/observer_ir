# Observer IR: comparing retrieval models on clinic-visit data

CIS 5980 AI Capstone (AI Engineering track), Rachel Wu and Trisha Raju.

How well do five retrieval approaches find the clinic visits that answer a researcher's question, and how does that
change with the question type, the topic area and the wording? The full plan (data, models, metrics, statistics,
reports) is the evaluation protocol: **[docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md)**.

| Model | What it is |
|---|---|
| S1 | BM25 (keyword baseline) |
| S2 | BM25 + clinical knowledge (RxNorm / RxClass, abbreviation meta-inventory, ConText) |
| S3 | Qwen3-Embedding-0.6B (dense) |
| S4 | Fusion of S1 and S3 (RRF) |
| S5 | Qwen3-Reranker-0.6B cross-encoder |

## Layout

Folders that hold only `.gitkeep` are placeholders: the file goes there when it exists.

| Path | Holds | Status |
|---|---|---|
| `docs/EVAL_PROTOCOL.md` | The protocol | Done |
| `docs/OUTPUTS.md` | Every file one run writes into `results/`, with its columns | Done |
| `data/queries_original.csv` | The 200 queries (40 topics x 5 wordings) | Done |
| `data/labels/` | `query_visit_labels.csv`, the answer key, and the labeling usage logs | Main run done; repeat run to do |
| `data/Tables/` | The Observer export tables (CSV) | Copy in from approved storage; never committed |
| `data/Transcripts/` | One transcript CSV per visit (`<visit_occurrence_id>.csv`) | Copy in from approved storage; never committed |
| `data/vocab/` | RxNorm / RxClass / abbreviation files | Fetched by `scripts/update_vocab.py`; not committed |
| `labeling/` | `llm_labeler.py`, the labeling notebook (Databricks source format, no workspace paths), and its run steps | Done |
| `pipeline/` | Document builder, passages, S1-S5, appendix models, the run command (`pipeline/run.py`) | Done |
| `core/knowledge.py` | Reads the vocabulary files for S2 | Done |
| `eval/metrics.py` | Metric cross-check for `ir-measures` | Done |
| `eval/scoring.py`, `stats.py`, `safety.py`, `sensitivity.py`, `reranker.py`, `reports.py` | Scores, tests, safety, sensitivity, supervised re-ranker, cost, errors, headline, figures | Done |
| `eval/label_repeat_agreement.py` | Repeat-run agreement of the labels (counts only) | Done |
| `results/` | The files listed in `docs/OUTPUTS.md` (IDs and numbers only); `results/runs/` holds run files, not committed | Pre-run checks written; the rest after the tagged run |
| `scripts/check_no_notes.py` | Privacy check before every commit | Done |
| `scripts/run_models.py`, `scripts/make_outputs.py` | Run every model; write every output from the run files | Done |
| `tests/` | Unit tests on made-up data (document builder, passages, models, MaxP, RRF, metrics, outputs) | Done |

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate              # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/update_vocab.py         # vocabularies for S2
```

## Running the study

From the tagged commit (`eval-protocol-v1`), on the Mac:

```bash
python scripts/prerun_checks.py                  # expect 0 problems
python scripts/run_models.py                     # S1-S5 on the 200 queries and the red-team queries
python scripts/run_models.py --no-demographics   # the demographic check (after the main run)
python scripts/make_outputs.py                   # every file in docs/OUTPUTS.md
```

S5 is cached per query, so a stopped run resumes where it left off: run the same command again (S1-S4 take minutes
and S3's embeddings are cached; `timing.csv` holds only the models of the last run, so always rerun all five). Smoke test first
with `--first 5`, and delete its files from `results/` before the real run.

**S5 on a Databricks GPU (protocol 3.5).** On a single-node GPU cluster (A10 or T4), from a clone of this repo:

```bash
pip install -r requirements.lock
export OBSERVER_TABLES_DIR=<the workspace copy of data/Tables> OBSERVER_TRANSCRIPTS_DIR=<... data/Transcripts>
export OBSERVER_LABELS_CSV=<path to query_visit_labels.csv>   # only hashed into the manifest; S5 reads no labels
export OBSERVER_DEVICE=cuda OBSERVER_RERANK_BATCH=32        # 16 on a T4 if memory runs short
python scripts/run_models.py --models S5                      # S1, S3, S4 come along; red-team queries included
```

Then copy the folder `results/runs/cache/S5_<revision>_<passages>/` (scores and times only, no text) into the same
place on the Mac and run `python scripts/run_models.py` there: S5 is read from the cache without loading the model,
and `timing.csv` lists S5's device as the GPU. Use the same Python version and `requirements.lock` on both machines.

## Privacy

The data are de-identified and stay on approved storage (local disk, or the Penn-managed Google Drive and Colab).
Nothing under `data/Tables/`, `data/Transcripts/` or `results/runs/` is committed. Reports hold visit IDs and numbers
only. Run `python scripts/check_no_notes.py` before every commit.
