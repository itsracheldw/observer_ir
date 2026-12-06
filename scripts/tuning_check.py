"""Milestone 5 tuning check: do re-rankers trained on the labels beat the zero-shot hybrid (S4)? Counts only.

    python scripts/tuning_check.py      # needs results/runs/main/ and the answer key (both withheld from the public repo)

Trains the appendix re-ranker (logistic regression on the zero-shot models' scores plus ConText counts) two ways and
compares it with S4 on the same topics: a train/test split (one of the five topic folds held out, stratified by
question type, seed from config) and nested 5-fold cross-validation (every topic held out once). Also reports the
train/test model's gain over S4 on its training topics vs its held-out topics (the overfitting check). Writes
results/appendix/tuning_comparison.csv and tuning_overfit.json. Topics in config evaluation.exclude_topics are left out.
"""
import json
import sys
from pathlib import Path

import numpy as np

import _boot  # noqa: F401

from observer_eval.config import load_config
from observer_eval.eval.aggregate import per_topic, score_runs
from observer_eval.io.labels import load_labels
from observer_eval.io.queries import load_queries
from observer_eval.results import _read_runs
from observer_eval.retrieval import reranker as R

METRICS = ["AP", "nDCG@10", "R-prec", "P@10", "R@50"]


def main() -> int:
    cfg = load_config()
    root = Path(cfg.paths.results_root)
    queries = load_queries(cfg)
    labels = load_labels(cfg, queries)
    drop = set(cfg.evaluation.get("exclude_topics") or [])
    queries = [q for q in queries if q.topic_id not in drop]
    judged = set().union(*(set(v) for v in labels.values()))
    runs = {m: {q: [(v, s) for v, s in r if v in judged] for q, r in rr.items()}
            for m, rr in _read_runs(root / "runs" / "main", ["S1", "S2", "S3", "S4", "S5a", "S5b"]).items()}
    cc = json.loads((root / "runs" / "main" / "context_counts.json").read_text())
    visits = sorted(judged)
    seed = int(cfg.seed)
    kfold, chosen = R.nested_cv(runs, queries, labels, cc, visits, cfg, ())
    by_type = {}
    for q in queries:
        by_type.setdefault(q.qtype, set()).add(q.topic_id)
    folds = R.assign_folds(by_type, int(cfg.reranker.folds), seed)
    topic_of = {q.query_id: q.topic_id for q in queries}
    test_topics = sorted(t for t, f in folds.items() if f == 0)
    traintest = {q: r for q, r in kfold.items() if folds[topic_of[q]] == 0}
    pq, _, _ = score_runs({"kfold": kfold, "traintest": traintest, "S4": runs["S4"]}, queries, labels, ())
    pt = per_topic(pq)
    all_topics = sorted(set(pt.topic_id))
    rng = np.random.default_rng(seed)
    rows = []
    for name, a, topics in (("train/test", "traintest", test_topics), ("5-fold", "kfold", all_topics)):
        for m in METRICS:
            da = pt[(pt.model == a) & pt.topic_id.isin(topics)].set_index("topic_id")[m]
            db = pt[(pt.model == "S4") & pt.topic_id.isin(topics)].set_index("topic_id")[m].reindex(da.index)
            x = (da - db).values
            bs = [rng.choice(x, len(x)).mean() for _ in range(int(cfg.evaluation.bootstrap))]
            rows.append({"reranker": name, "n_topics": len(topics), "metric": m, "reranker_mean": da.mean(),
                         "S4_mean": db.mean(), "diff": x.mean(), "ci_low": np.percentile(bs, 2.5),
                         "ci_high": np.percentile(bs, 97.5)})
    # overfitting check: the fold-0 model scored on its own training topics vs the held-out ones
    feats = R.build_features(runs, queries, cc, visits)
    trainq = [q.query_id for q in queries if folds[q.topic_id] != 0]
    testq = [q.query_id for q in queries if folds[q.topic_id] == 0]
    C = chosen[test_topics[0]]["C"]
    X, y = R._pairs(feats, labels, trainq)
    model = R._fit(X, y, C, seed)

    def rank_all(qids):
        out = {}
        for qid in qids:
            vs, F = feats[qid]
            sc = dict(zip(vs, model.predict_proba(F)[:, 1]))
            out[qid] = [(v, float(sc[v])) for v in R.rank(sc, R.tie_order(qid, vs, seed))]
        return out
    p2, _, _ = score_runs({"in": rank_all(trainq), "out": rank_all(testq), "S4": runs["S4"]}, queries, labels, ())
    t2 = per_topic(p2)
    train_topics = sorted({topic_of[q] for q in trainq})
    over = {"C": C, "n_train_topics": len(train_topics), "n_test_topics": len(test_topics),
            "gain_over_S4_train_topics": t2[t2.model == "in"].AP.mean() - t2[(t2.model == "S4") & t2.topic_id.isin(train_topics)].AP.mean(),
            "gain_over_S4_test_topics": t2[t2.model == "out"].AP.mean() - t2[(t2.model == "S4") & t2.topic_id.isin(test_topics)].AP.mean()}
    out = root / "appendix"; out.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "tuning_comparison.csv", index=False)
    (out / "tuning_overfit.json").write_text(json.dumps(over, indent=1))
    print(pd.DataFrame(rows).round(3).to_string(index=False)); print(json.dumps(over, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
