# Silver standard (Rachel's reviewed labels), 2026-11-28

95 questions with status confirmed; 104 visits; data fingerprint `dfcb6abf7fd1`. 0 labeled visit IDs not in the export were dropped. Left out because they now label golden train / dev questions: A-CNV-01, A-CON-06, A-HYB-08, A-MED-03, A-NAT-01, A-NEG-01, A-REG-08, A-REG-11, A-REG-13. Only the visits Rachel confirmed count as relevant, so precision is a lower bound. Not used to fit or tune anything.

## Overall

| system | P@10 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| bm25 | 0.146 | 0.476 | 0.462 | 0.410 |
| observer_sparse | 0.176 | 0.493 | 0.472 | 0.434 |
| observer_mean | 0.173 | 0.453 | 0.453 | 0.428 |
| observer_ltr | 0.212 | 0.538 | 0.581 | 0.540 |

## nDCG@10 by category

| category (questions) | bm25 | observer_sparse | observer_mean | observer_ltr |
|---|---|---|---|---|
| abr (6) | 0.349 | 0.445 | 0.506 | 0.705 |
| cls (14) | 0.285 | 0.361 | 0.349 | 0.475 |
| cnv (7) | 0.151 | 0.055 | 0.000 | 0.323 |
| con (5) | 0.371 | 0.660 | 0.717 | 0.808 |
| dil (6) | 0.289 | 0.314 | 0.259 | 0.364 |
| fmt (10) | 0.353 | 0.487 | 0.581 | 0.760 |
| hyb (4) | 0.075 | 0.000 | 0.297 | 0.235 |
| inf (5) | 0.247 | 0.000 | 0.000 | 0.200 |
| med (4) | 0.461 | 0.429 | 0.386 | 0.670 |
| nat (2) | 0.000 | 0.000 | 0.000 | 0.000 |
| neg (2) | 0.092 | 0.307 | 0.409 | 0.307 |
| rar (6) | 1.000 | 1.000 | 1.000 | 1.000 |
| reg (8) | 0.770 | 0.754 | 0.772 | 0.873 |
| tmp (5) | 0.461 | 0.528 | 0.294 | 0.258 |
| tok (11) | 0.605 | 0.549 | 0.422 | 0.441 |

## Label agreement with the structured-field labels

Same concept in both sets: visits both call relevant, only Rachel, only the rules.

| silver / golden | both | silver only | rules only | Jaccard |
|---|---|---|---|---|
| A-CON-01 / L01 | 28 | 0 | 2 | 0.93 |
| A-TOK-01 / L01 | 28 | 0 | 2 | 0.93 |
| A-CON-02 / L02 | 19 | 0 | 0 | 1.00 |
| A-FMT-09 / L02 | 19 | 0 | 0 | 1.00 |
| A-TMP-01 / L03 | 2 | 1 | 5 | 0.25 |
| A-CLS-13 / L29 | 5 | 1 | 0 | 0.83 |
| A-REG-05 / L10 | 4 | 0 | 1 | 0.80 |
| A-CLS-11 / L11 | 4 | 1 | 1 | 0.67 |
| A-FMT-07 / L15 | 6 | 1 | 1 | 0.75 |
| A-CLS-01 / L17 | 4 | 1 | 1 | 0.67 |
| A-CLS-03 / L19 | 8 | 0 | 1 | 0.89 |
| A-CLS-04 / L20 | 3 | 0 | 0 | 1.00 |
| A-CNV-02 / L22 | 1 | 0 | 2 | 0.33 |
| A-ABR-03 / L23 | 1 | 0 | 0 | 1.00 |
| A-INF-01 / L27 | 2 | 0 | 5 | 0.29 |
| A-INF-02 / L28 | 1 | 0 | 2 | 0.33 |
| A-REG-01 / N12 | 2 | 0 | 1 | 0.67 |
| A-REG-06 / N09 | 1 | 0 | 0 | 1.00 |
