# Results: real visits, test queries, 2026-11-15_172110

6 queries, 94 real visits (93 patients). Top 20 visits per query. Dense model: `sentence-transformers/all-MiniLM-L6-v2`.

## Overall

| system | P@10 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| bm25 | 0.200 | 0.496 | 0.471 | 0.437 |
| tfidf | 0.133 | 0.372 | 0.442 | 0.358 |
| observer_sparse | 0.167 | 0.448 | 0.556 | 0.426 |
| agent_sparse | 0.150 | 0.415 | 0.419 | 0.369 |
| observer_ltr | 0.267 | 0.602 | 0.607 | 0.574 |

## nDCG@10 by category

| category | bm25 | tfidf | observer_sparse | agent_sparse | observer_ltr |
|---|---|---|---|---|---|
| abbreviation | 0.913 | 0.913 | 0.913 | 0.913 | 0.907 |
| inferential | 0.166 | 0.137 | 0.000 | 0.000 | 0.402 |
| long_nl | 0.085 | 0.095 | 0.095 | 0.095 | 0.137 |
| medication | 0.491 | 0.000 | 0.577 | 0.238 | 1.000 |
| plain | 0.967 | 1.000 | 0.967 | 0.967 | 1.000 |
| temporal | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Configurations

- `bm25`: {'methods': ['bm25'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max'}
- `tfidf`: {'methods': ['tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max'}
- `observer_sparse`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': True, 'rerank': True, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max'}
- `agent_sparse`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': True, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max'}
- `observer_ltr`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': True, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': 'models/ltr.json', 'agg': 'max'}
