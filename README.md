# Observer IR

Retrieval-augmented answers over real clinical visits.

Observer IR is a retrieval-augmented generation (RAG) system built on a clinical-visit
database — transcripts, EHR entries, and metadata keyed by visit ID. It surfaces the
right passages for a query and turns them into a direct, cited answer instead of a pile
of raw search results.

CIS 5980 AI Capstone (AI Engineering track) — Penn Engineering Online Education.

## Problem

Clinical language breaks standard retrieval. Physicians, researchers, and clinical staff
need to find the right facts inside patient records, but tools built for web search
weren't built for this text:

- **Negation** — "no chest pain" and "chest pain" mean opposite things; keyword and even
  naive embedding search can miss this.
- **Time** — "resolved 2019" is not "ongoing." Relevance depends on when a finding was
  true, not just what was said.
- **Format** — one visit spans free-text transcripts, structured EHR fields, and
  diagnosis codes: three different shapes of evidence.

## Users

- **Primary — physicians.** Relevant history surfaced in the few minutes before seeing a
  patient. Favors fast, direct-retrieval queries.
- **Secondary — clinical researchers.** Assembling patient cohorts, later extending to
  aggregation queries across many visits.

## Approach

1. **Sparse** — BM25 / TF-IDF baseline.
2. **Dense** — general-purpose and MedCPT clinical embeddings, indexed in Weaviate.
3. **Hybrid** — rank fusion / reranking across sparse and dense retrieval.
4. **Generate** — a cited answer over the retrieved passages via Claude Haiku 4.5.

Stretch goal: an agentic layer that queries structured EHR tables directly via SQL
alongside vector search.

## Evaluation

A hand-labeled gold set (~50 queries) validates an LLM judge, which then labels the full
query set (~300 curated queries) so precision, recall, and MRR can be reported across
every retrieval method without hand-checking everything. Metrics: nDCG, MRR, Recall@k.
Generated answers are additionally scored for **faithfulness** — whether every claim is
actually supported by a cited passage.

## Tech stack

- Retrieval: BM25/TF-IDF, dense embeddings (general-purpose + MedCPT), Weaviate
- Generation: Claude Haiku 4.5
- Language: Python

## Data and privacy

The underlying clinic-visit records (transcripts, EHR entries, diagnosis codes) come
from Kevin Johnson's lab and contain sensitive clinical information. That data is
**not** included in this repository and is not covered by this repository's license —
see [CONTRIBUTING.md](CONTRIBUTING.md) for handling rules. Only code, synthetic
examples, and de-identified artifacts belong in version control.

## Timeline

| Date | Milestone |
| --- | --- |
| Sept 28 | Data access & index stood up |
| Oct 12 | Query set + retrieval methods built |
| Oct 19 | Evaluation harness run |
| Nov 2 | RAG layer + demo interface |
| Nov 16 | Final report & live presentation |

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# load -> run -> score -> report: BM25, TF-IDF and MiniLM on the dev set
python eval/harness.py

# failing queries (nDCG@10 < 0.8) into a sheet to tag by failure pattern
python eval/error_analysis.py

# held-out test set, milestones only
python eval/harness.py --split test

#All outputs will be stored within the results folder
```

## Team

- **Rachel Wu** — lab coordination, evaluation & query curation
- **Trisha Raju** — retrieval & data pipeline

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow, and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community expectations.

## License

Code is licensed under the [MIT License](LICENSE). This license covers the code only —
it does not extend to any clinical data used by or referenced in this project.
