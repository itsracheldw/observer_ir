# Development history: Milestones 1-4 to the final study

Each milestone fixed a weakness of the one before. The code of earlier milestones is replaced by this repository;
their reports are part of the course submissions.

| Stage | What we built | What we learned |
|---|---|---|
| **M1: Proposal** | Planned a retrieval-augmented generation system: sparse, dense and hybrid retrieval in Weaviate, Claude Haiku writing cited answers, a hand-labeled gold set to validate an LLM judge | The hard cases (negation, shorthand, time) define the evaluation |
| **M2: Baselines** | BM25, TF-IDF and MiniLM on 30 synthetic visits and 24 queries; graded 0/1/2 labels; the 8 question types; clinical researchers as primary users | Synthetic visits were too clean to rank methods; MiniLM failed on negation (nDCG@10 0.41 vs 0.96 for BM25) |
| **M3: Live data** | 94 real visits; 33 queries labeled from diagnosis codes, medication orders and blood-pressure readings; hand-written synonyms, context re-ranking, rank fusion; an extractive cited answer | Dev nDCG@10 rose 0.51 to 0.65, but test stayed at BM25's 0.43: the gains came from synonyms written while looking at dev queries |
| **M4: Agent** | Transcripts added (104 visits); a LangChain agent on a local Qwen 2.5 7B; a learned re-ranker (test nDCG@10 0.63 vs 0.37); Qwen3-Embedding replaced MiniLM (dev 0.69 vs 0.46) | Labels came from the fields the search reads (possible imitation); 8 test questions made gaps under 0.05 noise; 8 of 55 agent answers lacked citations |
| **M5: Tuning** | Re-rankers trained on the labels: a train/test split (32 topics train, 8 held out) and nested 5-fold cross-validation | Both matched S4 within about 0.03 on every metric; the gain over S4 fell from +0.026 AP on training topics to +0.005 on unseen ones: too little data to tune (`results/appendix/tuning_comparison.csv`) |
| **Final study** | Six models fixed in advance; an LLM answer key for every visit and topic; 200 queries over 40 topics; average precision with paired, Holm-corrected tests; search app on the study's models | Meaning-based search (S3) leads at 0.47 AP; the trained re-ranker (appendix) only ties it |

## Why the final framework
- **Independent labels:** an LLM reading the whole visit judged every visit for every topic, instead of labels
  derived from the structured fields the search also reads.
- **Published resources instead of hand-written rules:** S2 uses RxNorm, an abbreviation inventory, HPO and
  ConText, so nothing is tuned on the test queries.
- **Enough topics for real tests:** 40 topics and 200 queries, six planned comparisons, Holm correction.
- **No tuning on 104 visits:** trained re-rankers gained at most about 0.03 and lost most of it on unseen topics, so every final model is zero-shot.
- **Rules before results:** data, models, metrics and tests fixed and tagged before scoring; later changes are
  logged as deviations.
- **Kept from earlier milestones:** the 8 question types (M2), BM25 and rank fusion (M3), Qwen3 embeddings (M4),
  MedCPT (planned since M1).
- **Dropped:** generated answers and the agent (records cannot go to a remote LLM without approval; local answers
  needed their own evaluation), synthetic data, hand-written synonyms.
