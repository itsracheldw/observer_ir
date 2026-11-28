# Results: real visits, test queries, 2026-11-28_002004

10 queries, 104 real visits (101 patients). Top 20 visits per query. Dense model: `sentence-transformers/all-MiniLM-L6-v2`.

## Overall

| system | P@10 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| bm25 | 0.140 | 0.427 | 0.318 | 0.326 |
| observer_sparse | 0.140 | 0.422 | 0.491 | 0.355 |
| observer_mean | 0.180 | 0.609 | 0.490 | 0.486 |
| observer_ltr | 0.180 | 0.569 | 0.629 | 0.540 |

## nDCG@10 by category

| category | bm25 | observer_sparse | observer_mean | observer_ltr |
|---|---|---|---|---|
| abbreviation | 0.585 | 0.585 | 0.913 | 0.765 |
| inferential | 0.106 | 0.000 | 0.000 | 0.000 |
| long_nl | 0.164 | 0.369 | 0.095 | 0.469 |
| medication | 0.102 | 0.339 | 1.000 | 1.000 |
| plain | 0.484 | 0.500 | 0.500 | 0.500 |
| preventive | 0.832 | 0.754 | 1.000 | 0.776 |
| social | 0.500 | 0.500 | 0.000 | 0.387 |
| symptom | 0.000 | 0.000 | 0.500 | 1.000 |
| temporal | 0.000 | 0.000 | 0.356 | 0.000 |

## Configurations

- `bm25`: {'methods': ['bm25'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max', 'depth': None, 'intent_guard': False}
- `observer_sparse`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': True, 'rerank': True, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max', 'depth': None, 'intent_guard': False}
- `observer_mean`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 128, 'dense_chunk_words': 512, 'expand': True, 'rerank': True, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'mean', 'depth': None, 'intent_guard': False}
- `observer_ltr`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': True, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': 'models/ltr.json', 'agg': 'max', 'depth': None, 'intent_guard': True}
