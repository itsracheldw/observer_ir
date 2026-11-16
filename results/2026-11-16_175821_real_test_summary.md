# Results: real visits, test queries, 2026-11-16_175821

8 queries, 94 real visits (93 patients). Top 20 visits per query. Dense model: `sentence-transformers/all-MiniLM-L6-v2`.

## Overall

| system | P@10 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| bm25 | 0.175 | 0.435 | 0.416 | 0.373 |
| tfidf | 0.113 | 0.310 | 0.456 | 0.317 |
| observer_sparse | 0.138 | 0.368 | 0.548 | 0.368 |
| observer_mean | 0.188 | 0.574 | 0.588 | 0.500 |
| agent_sparse | 0.125 | 0.343 | 0.439 | 0.326 |
| observer_ltr | 0.212 | 0.596 | 0.692 | 0.591 |

## nDCG@10 by category

| category | bm25 | tfidf | observer_sparse | observer_mean | agent_sparse | observer_ltr |
|---|---|---|---|---|---|---|
| abbreviation | 0.913 | 0.913 | 0.913 | 0.907 | 0.913 | 0.907 |
| inferential | 0.166 | 0.137 | 0.000 | 0.000 | 0.000 | 0.347 |
| long_nl | 0.085 | 0.095 | 0.095 | 0.095 | 0.095 | 0.085 |
| medication | 0.491 | 0.000 | 0.577 | 0.976 | 0.238 | 1.000 |
| plain | 0.967 | 1.000 | 0.967 | 1.000 | 0.967 | 1.000 |
| preventive | 0.359 | 0.390 | 0.390 | 0.521 | 0.390 | 0.390 |
| symptom | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 | 1.000 |
| temporal | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Configurations

- `bm25`: {'methods': ['bm25'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max'}
- `tfidf`: {'methods': ['tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max'}
- `observer_sparse`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': True, 'rerank': True, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max'}
- `observer_mean`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 128, 'dense_chunk_words': 512, 'expand': True, 'rerank': True, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'mean'}
- `agent_sparse`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': True, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max'}
- `observer_ltr`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': True, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': 'models/ltr.json', 'agg': 'max'}
