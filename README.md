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
| `data/labels/` | `query_visit_labels.csv`, the answer key | Waiting for the labeling run |
| `data/Tables/` | The Observer export tables (CSV) | Copy in from approved storage; never committed |
| `data/Transcripts/` | One transcript CSV per visit (`<visit_occurrence_id>.csv`) | Copy in from approved storage; never committed |
| `data/vocab/` | RxNorm / RxClass / abbreviation files | Fetched by `scripts/update_vocab.py`; not committed |
| `labeling/` | `llm_labeler.py`, the labeling notebook (Databricks source format, no workspace paths), and its run steps | Done |
| `pipeline/` | Document builder, passages, S1-S5, appendix models | To build |
| `core/knowledge.py` | Reads the vocabulary files for S2 | Done |
| `eval/metrics.py` | Metric cross-check for `ir-measures` | Done |
| `eval/label_repeat_agreement.py` | Repeat-run agreement of the labels (counts only) | Done |
| `results/` | The files listed in `docs/OUTPUTS.md` (IDs and numbers only); `results/runs/` holds run files, not committed | Pre-run checks written; the rest to fill |
| `scripts/check_no_notes.py` | Privacy check before every commit | Done |
| `tests/` | Unit tests (document builder, passages, MaxP, RRF, metrics) | To write |

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate              # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/update_vocab.py         # vocabularies for S2
```

## Privacy

The data are de-identified and stay on approved storage (local disk, or the Penn-managed Google Drive and Colab).
Nothing under `data/Tables/`, `data/Transcripts/` or `results/runs/` is committed. Reports hold visit IDs and numbers
only. Run `python scripts/check_no_notes.py` before every commit.
