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

## Licenses (for report §3)

| Component | License / terms |
|---|---|
| Observer data | Lab data use agreement; de-identified; never committed |
| Qwen3-Embedding-0.6B | Apache-2.0 |
| MedCPT cross-encoder (NCBI) | Public domain (US government work), per its model card |
| RxNorm / RxClass (NLM RxNav APIs) | Free; UMLS-derived content under the NLM terms of use |
| Medical abbreviation meta-inventory | CC BY 4.0 (check the release) |
| HPO | HPO license (free for use with attribution) |
| medspaCy / spaCy, NLTK, ir-measures, scikit-learn | MIT / Apache-2.0 / BSD |

Check each against the model card or release page before submitting; versions are in `results/deck/deck_inputs.md`
(section "Versions").

## Search app

A researcher-facing search page built on the study's own models: type a query in plain words, get every visit
ranked likeliest first (with the passage that matched), open a visit, and save cohorts (visit IDs) to revisit or
export as CSV.

```bash
make app              # real data and models, http://127.0.0.1:8000 (approved storage only: it shows record text)
make app-fixtures     # made-up data and fake models, to try the page
```

It uses the same visit text, passages, query cleanup, tie order and scoring code as the evaluation, so a ranking in
the app is the ranking the study measured. The default model is S4 until `make results` names a recommended model
from a real run; then that one (config `app`). S5a (full-depth MedCPT, minutes per query) is not offered. Cohorts
are kept in `results/app/cohorts.json` (visit IDs, query, model; git-ignored). The service answers only
`127.0.0.1` and `localhost`.
