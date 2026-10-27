# Model Card (draft): Observer IR retrieval and answer models

**Version:** Milestone 3 alpha · **Owners:** Rachel Wu, Trisha Raju (CIS 5980)

## What the "model" is

No model is trained. The system combines off-the-shelf components:

| Component | What it does | Source |
|---|---|---|
| BM25 (rank_bm25) and TF-IDF (scikit-learn) | keyword ranking of visit text | open source, no training |
| all-MiniLM-L6-v2 (sentence-transformers) | meaning-based ranking (full `observer` system) | open-source pretrained model |
| Clinical rules (`core/clinical.py`) | synonym/abbreviation expansion; marks mentions affirmed, negated, family, historical | written by the team |
| Claude Haiku 4.5 (`claude-haiku-4-5-20251001`) | writes a short answer that cites retrieved visits | Anthropic API (paid) |

## Intended use

- Help clinical researchers find candidate visits for a cohort or question in de-identified Observer data.
- A starting point for chart review: every result links to the visit and the passage that matched.

## Not intended for

- Clinical decisions about an individual patient, or anything shown to patients.
- Counting or statistics across visits ("what fraction of…"); the system retrieves visits, it doesn't aggregate.
- Use on identified data, or sending real Observer records to an external API without lab approval.

## Evaluation summary

Measured with our harness (nDCG@10, Recall@10, MRR, P@10, binary relevance 0/1) on 94 live Observer visits from 93 patients. All 31
labeled queries take their labels from structured live fields (diagnosis codes, medication orders, blood pressure
readings), not from the note text being searched. No synthetic data is used.

| System | Dev (25 queries) | Test (6 queries) |
|---|---|---|
| BM25 baseline | 0.510 | 0.437 |
| TF-IDF baseline | 0.513 | 0.358 |
| observer_sparse | 0.645 | 0.426 |

Dev gains come mainly from abbreviation (0.49 → 0.90) and medication (0.45 → 0.57) queries. On held-out test queries
the system does not beat BM25 (0.426 vs 0.437), because most test concepts are not in the synonym list. Full results, ablations and
targeted tests are in the README and `results/`.

## Known limitations

- Real-data labels are proxies: visits that mention a condition without coding it count as wrong.
- Small query set (31 labeled, 6 test); differences under about 0.05 nDCG are not reliable.
- No gain yet on held-out test queries; the synonym list misses drug classes and lay terms (blood thinners, heart attack).
- Negation queries have no labels yet: structured fields can't show a documented denial, so they need hand labels.
- Rule-based context detection misses negation written after the term and unusual phrasing.
- Sensitive to typos (about −0.24 nDCG when the key word is misspelled).
- Expansion can blur specific terms (NIDDM vs IDDM; prediabetes vs diabetes).
- Recall varied by sex (F 0.41, M 0.50) and age (0.39–0.59); groups are small and confounded with query breadth.
- Numeric questions ("BP elevated at the visit") need the measurement table; text search scores 0.27.
- Claude answers have not yet been evaluated on real outputs; only guardrails were tested with a mocked client.

## Mitigations

- Every answer cites visit IDs; citations outside the retrieved set are flagged.
- The system prompt forbids presenting denied, family or resolved findings as active and requires abstention when
  nothing matches; abstention was 3/3 on absent conditions in extractive mode.
- Each result shows how the condition is mentioned, so a reviewer can spot errors quickly.
- Real records stay local unless `OBSERVER_ALLOW_REAL_API=1` is set after approval.
