# Results: real visits, test queries, 2026-10-26_214139

6 queries, 94 real visits (93 patients). Top 20 visits per query. Dense model: `sentence-transformers/all-MiniLM-L6-v2`.

## Overall

| system | P@10 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| bm25 | 0.200 | 0.496 | 0.471 | 0.437 |
| tfidf | 0.133 | 0.372 | 0.442 | 0.358 |
| minilm | 0.183 | 0.484 | 0.377 | 0.305 |
| hybrid | 0.183 | 0.454 | 0.750 | 0.476 |
| observer | 0.183 | 0.454 | 0.690 | 0.470 |
| observer_sparse | 0.167 | 0.448 | 0.556 | 0.426 |

## nDCG@10 by category

| category | bm25 | tfidf | minilm | hybrid | observer | observer_sparse |
|---|---|---|---|---|---|---|
| abbreviation | 0.913 | 0.913 | 0.498 | 0.922 | 0.922 | 0.913 |
| inferential | 0.166 | 0.137 | 0.275 | 0.173 | 0.092 | 0.000 |
| long_nl | 0.085 | 0.095 | 0.306 | 0.284 | 0.284 | 0.095 |
| medication | 0.491 | 0.000 | 0.253 | 0.509 | 0.553 | 0.577 |
| plain | 0.967 | 1.000 | 0.167 | 0.967 | 0.967 | 0.967 |
| temporal | 0.000 | 0.000 | 0.333 | 0.000 | 0.000 | 0.000 |

## Configurations

- `bm25`: {'methods': ['bm25'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': False, 'pool': 50}
- `tfidf`: {'methods': ['tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': False, 'pool': 50}
- `minilm`: {'methods': ['minilm'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': False, 'pool': 50}
- `hybrid`: {'methods': ['bm25', 'minilm'], 'chunk_words': 512, 'dense_chunk_words': 180, 'expand': False, 'rerank': False, 'pool': 50}
- `observer`: {'methods': ['bm25', 'minilm'], 'chunk_words': 512, 'dense_chunk_words': 180, 'expand': True, 'rerank': True, 'pool': 50}
- `observer_sparse`: {'methods': ['bm25', 'tfidf'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': True, 'rerank': True, 'pool': 50}
