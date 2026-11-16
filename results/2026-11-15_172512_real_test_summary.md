# Results: real visits, test queries, 2026-11-15_172512

6 queries, 94 real visits (93 patients). Top 20 visits per query. Dense model: `sentence-transformers/all-MiniLM-L6-v2`.

## Overall

| system | P@10 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| observer_mean | 0.200 | 0.515 | 0.561 | 0.496 |

## nDCG@10 by category

| category | observer_mean |
|---|---|
| abbreviation | 0.907 |
| inferential | 0.000 |
| long_nl | 0.095 |
| medication | 0.976 |
| plain | 1.000 |
| temporal | 0.000 |

## Configurations

- `observer_mean`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 128, 'dense_chunk_words': 512, 'expand': True, 'rerank': True, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'mean'}
