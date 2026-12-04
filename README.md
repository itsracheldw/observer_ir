# Observer IR evaluation: comparing retrieval models on clinic-visit data

Compares six retrieval models (S1 BM25; S2 BM25 + clinical vocabularies and ConText; S3 Qwen3 dense retrieval;
S4 S1+S3 fusion; S5a MedCPT cross-encoder over every passage; S5b MedCPT re-ranking S4's top 20) on 104
de-identified clinic visits, against an LLM-made answer key. The study design is
**[docs/MASTERPLAN.md](docs/MASTERPLAN.md)**; how to run it is **[docs/RUNBOOK.md](docs/RUNBOOK.md)**; every
output file is listed in **[docs/OUTPUTS.md](docs/OUTPUTS.md)**; choices the spec left open are in
**[docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md)**.

Every number for the deck and the technical report ends up in `results/deck/deck_inputs.md` (and `.json`),
keyed by slide and report section.

```bash
make setup          # install pinned dependencies
make test           # unit tests (synthetic fixtures, fake models)
make all-fixtures   # the whole pipeline on made-up data: the "ready" check
```

Privacy: the data never enter git (`data/Tables/`, `data/Transcripts/`, `data/dictionary/` are ignored);
outputs hold IDs and numbers only; `scripts/check_no_notes.py` runs before every commit (pre-commit hook).
