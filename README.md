# Observer IR: finding the clinic visits that answer a researcher's question

CIS 5980 AI Capstone (AI Engineering track) · Rachel Wu and Trisha Raju · Advisor: Dr. Chris Callison-Burch ·
Data: Observer project, Dr. Kevin Johnson's lab

**Demo video:** https://upenn.box.com/s/uybw1igagrdud42ibn2zc30ghev55qm2 · **Final report:** submitted to the course as a PDF

A researcher building a cohort types a question in plain words ("patients whose last tetanus shot was more than 10
years ago", "c/o CP", "my chest has been hurting") and gets every clinic visit ranked by how well it answers it,
searching notes, conversation transcripts, coded tables and surveys at once. Behind the search app is a controlled
comparison of six retrieval models on 104 de-identified Observer visits, scored on 200 queries (40 topics) against an answer key
in which an LLM judged every visit for every topic.

## What it does, end to end

1. **Builds one text per visit** from 13 tables plus the transcript, with every code replaced by its official name
   and every survey answer shown with its question (`src/observer_eval/corpus/`).
2. **Splits it into passages** (250-word windows, fit to 512 tokens: 12,285 passages).
3. **Ranks every visit** with one of six models; a visit scores as its best passage:

   | Model | What it is |
   |---|---|
   | S1 | BM25 keyword search |
   | S2 | S1 + RxNorm/RxClass, an abbreviation inventory, HPO lay terms, and ConText negation handling |
   | S3 | Qwen3-Embedding-0.6B meaning-based (dense) search |
   | S4 | S1 and S3 fused by reciprocal rank fusion |
   | S5a | MedCPT cross-encoder reading every passage |
   | S5b | MedCPT re-ranking S4's top 20 visits |

4. **Evaluates** them: average precision (primary) and five more metrics, 95% topic-level bootstrap intervals, six
   planned paired tests with Holm correction, breakdowns by question type, topic area and wording, red-team,
   negation, demographic and latency checks (`src/observer_eval/eval/`).
5. **Serves a search app** (FastAPI + one web page): plain-language search, follow-up questions that narrow or
   combine results, an Insights dashboard (diagnoses, medications, vitals, labs, provider survey), and saved
   cohorts exportable as CSV (`src/observer_eval/app/`).

## Main results (104 labeled visits, 40 topics, 200 queries)

| Model | Average precision | nDCG@10 | Recall@50 | Median time per query (A10) |
|---|---|---|---|---|
| S1 BM25 | 0.36 [0.32, 0.41] | 0.39 | 0.66 | 0.006 s |
| S2 BM25 + clinical | 0.35 [0.31, 0.40] | 0.39 | 0.65 | 20.1 s |
| **S3 Dense (Qwen3)** | **0.47 [0.41, 0.52]** | **0.53** | **0.76** | 0.035 s |
| S4 Hybrid | 0.46 [0.41, 0.50] | 0.52 | 0.76 | 0.044 s |
| S5a MedCPT, full depth | 0.39 [0.34, 0.44] | 0.42 | 0.70 | 88.9 s |
| S5b MedCPT, top 20 | 0.43 [0.37, 0.47] | 0.47 | 0.76 | 18.5 s |
| Random order | 0.24 | 0.21 | 0.51 | |

Meaning-based search is the design choice that helps (+0.11 AP over BM25, p = 0.001 after Holm); clinical
vocabularies, adding keywords back to dense search, and MedCPT re-ranking did not. S3 ranks first in 83% of
bootstrap resamples and is the recommendation. Re-rankers trained on the labels (Milestone 5) matched S4 within
about 0.03 and lost most of their gain on unseen topics, so the final system stays zero-shot
(`results/appendix/tuning_comparison.csv`, `scripts/tuning_check.py`). Source: `results/scores/summary.csv`, `results/stats/comparisons.csv`.
The labels come from one LLM run, so every result is agreement with those labels, not with clinicians.

## Quick start (no data needed, about 5 minutes)

The repo ships made-up fixture data and stand-in models, so the whole pipeline and the app run anywhere:

```bash
python3.13 -m venv .venv && source .venv/bin/activate
make setup          # pinned dependencies (requirements.lock)
make test           # 66 unit tests
make all-fixtures   # every step end to end on the fixtures: prechecks, both runs, merge, results, output check
make app-fixtures   # the search app on the fixtures: http://127.0.0.1:8000
```

`make all-fixtures` writes a full results set to `results_fixtures/`; `results_fixtures/deck/deck_inputs.md` is the
representative output (the same file the real study produced in `results/deck/`).

## Reproducing the evaluation

**The main results table, on a laptop (minutes, CPU only).** Needs the two withheld files (below) from the lab's
approved storage: the answer key at `data/labels/query_visit_labels.csv` and the run files at `results/runs/main/`.
Then:

```bash
make results-labeled   # rescores the six models' rankings on the 104 labeled visits; rewrites results/
```

This regenerates `results/scores/summary.csv` and `results/stats/comparisons.csv` exactly (checked: identical files).

**The whole study, from the data (about 8 GPU hours on an NVIDIA A10).** On the lab's Databricks workspace, with the
Observer export in a Unity Catalog volume: the step-by-step guide is [docs/DATABRICKS.md](docs/DATABRICKS.md) (no
terminal needed: `databricks/run_step.py`), and the command-line version is [docs/RUNBOOK.md](docs/RUNBOOK.md):

```bash
make layout prechecks smoke     # inputs in place, checks before scoring, timing projection
make run1                       # S1-S4, S5b + red team + demographic check   (~2.3 h on an A10)
make run2                       # S5a + red team + demographic check          (~5.5 h; in parallel)
make merge results-labeled      # combine the runs, score on the labeled visits
```

**The search app on real data** (approved machines only; it shows record text): `make demo-check`, then `make demo`.
A Mac guide is [docs/DEMO_ON_MAC.md](docs/DEMO_ON_MAC.md).

## Configuration

Every setting lives in [`config/config.yaml`](config/config.yaml): paths, passage size, model names and pinned
revisions ([`config/models_lock.json`](config/models_lock.json)), metrics, bootstrap and test settings, seeds
(5980), red-team categories and app options. Paths can be overridden with `DATA_ROOT`, `RESULTS_ROOT`,
`MODELS_CACHE`. Choices the design left open are recorded in [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md).

## Repository map

| Path | What it holds |
|---|---|
| `src/observer_eval/io/` | Loaders: tables, transcripts, data dictionary, queries, labels |
| `src/observer_eval/corpus/` | Visit document builder, passages, token fit |
| `src/observer_eval/retrieval/` | S1-S5b, appendix models, query cleanup, ties, MaxP |
| `src/observer_eval/eval/` | Metrics, bootstrap, tests, breakdowns, safety, cost |
| `src/observer_eval/app/` | Search engine, FastAPI service, web page |
| `src/observer_eval/runner.py`, `results.py` | Runs (timing, caches, run files) and the results step |
| `scripts/` | One script per step (`make` targets call them) |
| `databricks/` | Notebooks to run steps and the app on Databricks |
| `labeling/llm_labeler.py` | The labeling notebook that made the answer key (Claude Opus 5.5 on Databricks) |
| `data/` | Queries (200 scored over 40 topics; the file also holds INF05a–c, run but not scored), red-team queries (71), vocabularies; the Observer data itself is never committed |
| `results/` | Final results: scores, tests, figures, timing, safety, cost, prechecks ([results/README.md](results/README.md)) |
| `tests/` | Unit tests and fixtures (made-up data) |
| `docs/` | Design, runbooks, cards, development history |

## Documentation

- [Model card](docs/MODEL_CARD.md) and [system card](docs/SYSTEM_CARD.md)
- [Development history, Milestones 1-4 to final](docs/MILESTONES.md)
- [Study design (masterplan)](docs/MASTERPLAN.md), [assumptions](docs/ASSUMPTIONS.md), [every output file](docs/OUTPUTS.md)
- [Runbook](docs/RUNBOOK.md), [Databricks guide](docs/DATABRICKS.md), [getting started (PDF)](docs/getting_started/GETTING_STARTED.pdf)
- [App demo on made-up data](docs/demo/README.md)

## What is withheld, and why

| Withheld | Why | What runs without it |
|---|---|---|
| Observer tables, transcripts, data dictionary | De-identified clinical data under the lab's data use agreement | Everything, on the committed fixtures |
| Answer key (`data/labels/query_visit_labels.csv`), run files (`results/runs/`), `results/errors/missed_visits.csv` | They link visit IDs to clinical topics | All committed results; reproduction needs them from the lab |
| Model weights | Downloaded from Hugging Face at pinned revisions (`make models`) | |

Outputs hold visit IDs and numbers only; `scripts/check_no_notes.py` runs as a pre-commit hook and in CI.

## Licenses

Code: [MIT](LICENSE). Components:

| Component | License / terms |
|---|---|
| Observer data | Lab data use agreement; de-identified; not distributed |
| Qwen3-Embedding-0.6B | Apache-2.0 |
| MedCPT cross-encoder (NCBI) | Public domain (US government work), per its model card |
| RxNorm / RxClass (NLM RxNav) | Free; UMLS-derived content under the NLM terms of use |
| Medical abbreviation meta-inventory | CC BY 4.0 |
| HPO | HPO license (free with attribution) |
| medspaCy / spaCy, NLTK, ir-measures, scikit-learn, FastAPI | MIT / Apache-2.0 / BSD |

Not for clinical decisions about individual patients.
