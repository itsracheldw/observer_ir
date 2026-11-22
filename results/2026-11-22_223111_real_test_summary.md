# Results: real visits, test queries, 2026-11-22_223111

8 queries, 104 real visits (101 patients). Top 20 visits per query. Dense model: `sentence-transformers/all-MiniLM-L6-v2`.

## Overall

| system | P@10 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| minilm | 0.200 | 0.509 | 0.483 | 0.410 |
| qwen3 | 0.212 | 0.501 | 0.411 | 0.359 |
| hybrid | 0.188 | 0.432 | 0.643 | 0.417 |
| hybrid_qwen3 | 0.188 | 0.431 | 0.397 | 0.354 |
| observer | 0.175 | 0.421 | 0.580 | 0.399 |
| observer_qwen3 | 0.225 | 0.614 | 0.443 | 0.433 |

## nDCG@10 by category

| category | minilm | qwen3 | hybrid | hybrid_qwen3 | observer | observer_qwen3 |
|---|---|---|---|---|---|---|
| abbreviation | 0.704 | 0.323 | 0.839 | 0.593 | 0.839 | 0.593 |
| inferential | 0.394 | 0.402 | 0.536 | 0.308 | 0.174 | 0.162 |
| long_nl | 0.304 | 0.727 | 0.359 | 0.432 | 0.359 | 0.432 |
| medication | 0.102 | 0.102 | 0.113 | 0.000 | 0.327 | 0.491 |
| plain | 0.605 | 0.402 | 0.933 | 0.712 | 0.933 | 0.712 |
| preventive | 0.545 | 0.586 | 0.559 | 0.788 | 0.559 | 0.788 |
| symptom | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.289 |
| temporal | 0.631 | 0.333 | 0.000 | 0.000 | 0.000 | 0.000 |

## Configurations

- `minilm`: {'methods': ['minilm'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max', 'depth': None, 'intent_guard': False}
- `qwen3`: {'methods': ['qwen3'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max', 'depth': None, 'intent_guard': False}
- `hybrid`: {'methods': ['bm25', 'minilm'], 'chunk_words': 512, 'dense_chunk_words': 180, 'expand': False, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max', 'depth': None, 'intent_guard': False}
- `hybrid_qwen3`: {'methods': ['bm25', 'qwen3'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': False, 'rerank': False, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max', 'depth': None, 'intent_guard': False}
- `observer`: {'methods': ['bm25', 'minilm'], 'chunk_words': 512, 'dense_chunk_words': 180, 'expand': True, 'rerank': True, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max', 'depth': None, 'intent_guard': False}
- `observer_qwen3`: {'methods': ['bm25', 'qwen3'], 'chunk_words': 512, 'dense_chunk_words': 512, 'expand': True, 'rerank': True, 'pool': 50, 'cross_encoder': None, 'min_rel': None, 'ltr': None, 'agg': 'max', 'depth': None, 'intent_guard': False}
