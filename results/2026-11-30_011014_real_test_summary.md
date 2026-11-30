# Results: real visits, test queries, 2026-11-30_011014

24 queries, 104 real visits (101 patients). Top 20 visits per query. Dense model: `sentence-transformers/all-MiniLM-L6-v2`.

## Overall

| system | P@10 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| bm25 | 0.392 | 0.366 | 0.663 | 0.506 |
| observer_sparse | 0.438 | 0.397 | 0.767 | 0.577 |
| observer_mean | 0.375 | 0.295 | 0.647 | 0.473 |
| observer_ltr | 0.500 | 0.451 | 0.785 | 0.625 |

## nDCG@10 by category

| category | bm25 | observer_sparse | observer_mean | observer_ltr |
|---|---|---|---|---|
| abbreviations_and_overlapping_terms | 0.592 | 0.729 | 0.501 | 0.585 |
| chunking_and_dilution_in_long_visits | 0.000 | 0.462 | 0.506 | 0.510 |
| clinical_vs_lay_register_pairs | 0.367 | 0.369 | 0.400 | 0.480 |
| conversational_transcript_phenomena | 0.555 | 0.565 | 0.421 | 0.591 |
| drug_class_brand_generic_and_synonyms | 0.503 | 0.610 | 0.546 | 0.751 |
| exact_tokens | 0.978 | 0.898 | 0.630 | 0.802 |
| hybrid_probes | 0.357 | 0.509 | 0.650 | 0.747 |
| inferential | 0.290 | 0.278 | 0.064 | 0.365 |
| long_or_ambiguous_natural_language | 0.218 | 0.247 | 0.218 | 0.697 |
| medication_or_procedure | 0.387 | 0.631 | 0.000 | 0.500 |
| negation | 0.367 | 0.490 | 0.762 | 0.335 |
| plain_condition_or_finding | 0.617 | 0.596 | 0.609 | 0.662 |
| query_form | 0.330 | 0.681 | 0.609 | 0.667 |
| rare_or_specific_terminology | 0.798 | 0.798 | 0.613 | 0.850 |
| temporal_status | 0.653 | 0.426 | 0.215 | 0.543 |

## Configurations

- `bm25`: {'methods': ['bm25'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max', 'depth': None, 'intent_guard': False}
- `observer_sparse`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': True, 'rerank': True, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max', 'depth': None, 'intent_guard': False}
- `observer_mean`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 128, 'dense_chunk_words': 512, 'expand': True, 'rerank': True, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'mean', 'depth': None, 'intent_guard': False}
- `observer_ltr`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': True, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': 'models/ltr.json', 'agg': 'max', 'depth': None, 'intent_guard': True}
