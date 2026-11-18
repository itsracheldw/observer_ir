"""Train the learned ranker and measure it honestly.

    python eval/train_ranker.py                 # train on dev queries, cross-validate, save models/ltr.json
    python eval/train_ranker.py --test          # also score the 6 held-out test queries (once, at milestones)

Steps
  1. Candidates and features for every labeled dev query (core/ltr.py).
  2. Leave-one-query-out cross-validation: for each dev query, train on the other 24 and rank this one. Every dev
     score below comes from a model that never saw that query, so it is comparable to the hand-built pipeline.
     The regularization strength C is picked by this cross-validation.
  3. Train on all dev queries with that C and save models/ltr.json (weights only: no record text).
  4. With --test: rank the held-out test queries with the saved model.

Labels: whatever data/golden_set.jsonl holds. Today that is mostly code-based labels, so the model learns to imitate
them; after eval/import_labels.py brings in hand labels, rerun this script to learn from people's judgements.
Writes results/<timestamp>_ranker.md.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from core import ltr  # noqa: E402
from core.data import content_fingerprint, fingerprint, load_jsonl, load_visits  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402
from metrics import aggregate, score_example  # noqa: E402

C_GRID = [0.03, 0.1, 0.3, 1.0, 3.0]
PLAIN = {"bm25_rel": "BM25 score", "tfidf_rel": "TF-IDF score", "bm25_rr": "BM25 rank (1/rank)",
         "tfidf_rr": "TF-IDF rank (1/rank)", "bm25_plain_rel": "BM25 without synonyms", "rrf": "fused score (current pipeline)",
         "bm25_mean_rel": "BM25 averaged over chunks",
         "affirmed": "affirmed mentions", "negated": "negated mentions", "family": "family-history mentions",
         "historical": "past mentions", "no_mention": "never mentions the concept", "intent_match": "has the context the question asks for",
         "in_diagnosis": "concept in diagnosis list", "in_medications": "concept in medication orders", "log_words": "note length"}


def ranked_ids(model_spec, rows):
    return [r["doc_id"] for r in ltr.Ranker(model_spec).rank(rows)]


def loqo(rows, labels, qids, C):
    scores = {}
    for q in qids:
        train = {o: rows[o] for o in qids if o != q}
        spec = ltr.fit(train, {o: labels[o] for o in train}, C=C)
        scores[q] = score_example(ranked_ids(spec, rows[q]), labels[q])
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true", help="also score the held-out test queries with the final model")
    a = p.parse_args()
    visits = load_visits()
    golden = [e for e in load_jsonl() if e["expected_output"]]
    dev = [e for e in golden if e["split"] == "dev"]
    test = [e for e in golden if e["split"] == "test"]
    base = Searcher(visits, SYSTEMS["observer_sparse"])
    t0 = time.time()
    rows = {e["id"]: ltr.candidates(base, e["input"]) for e in golden}
    print(f"features for {len(golden)} queries in {time.time() - t0:.0f} s")
    labels = {e["id"]: e["expected_output"] for e in golden}
    hand = sum("hand" in e.get("label_source", "") for e in dev)
    print(f"{len(dev)} dev queries ({hand} hand-labeled), {sum(len(rows[e['id']]) for e in dev)} candidate pairs, "
          f"{sum(sum(1 for r in rows[e['id']] if labels[e['id']].get(r['doc_id'])) for e in dev)} relevant")

    qids = [e["id"] for e in dev]
    sweep = {}
    for C in C_GRID:
        sweep[C] = loqo(rows, labels, qids, C)
        print(f"  C={C:<5} leave-one-query-out nDCG@10 {aggregate(list(sweep[C].values()))['nDCG@10']:.3f}")
    best_C = max(C_GRID, key=lambda C: aggregate(list(sweep[C].values()))["nDCG@10"])
    cv = sweep[best_C]
    pipe = {e["id"]: score_example([r["doc_id"] for r in base.search(e["input"], k=20)], labels[e["id"]]) for e in dev}

    spec = ltr.fit({q: rows[q] for q in qids}, {q: labels[q] for q in qids}, C=best_C)
    spec.update({"data": fingerprint(), "content": content_fingerprint(visits), "label_sources": {"hand": hand, "structured": len(dev) - hand},
                 "cv_ndcg10": round(aggregate(list(cv.values()))["nDCG@10"], 4)})
    ltr.MODEL_PATH.parent.mkdir(exist_ok=True)
    ltr.MODEL_PATH.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(f"saved {ltr.MODEL_PATH.relative_to(ROOT)} (C={best_C})")

    A, B = aggregate(list(pipe.values())), aggregate(list(cv.values()))
    by_cat = {}
    for e in dev:
        by_cat.setdefault(e["category"], []).append(e["id"])
    lines = [f"# Learned ranker, {datetime.now():%Y-%m-%d %H:%M}\n",
             f"Logistic regression on {len(ltr.FEATURES)} features, {spec['n_pairs']} (question, visit) pairs from "
             f"{len(dev)} dev queries ({spec['n_positive']} relevant); labels: {hand} hand-labeled, {len(dev) - hand} code-based. "
             f"Data {fingerprint()}. C = {best_C}, chosen by leave-one-query-out cross-validation.\n",
             "## Dev queries, leave-one-query-out (each query ranked by a model that never saw it)\n",
             "| System | nDCG@10 | Recall@10 | MRR | P@10 |", "|---|---|---|---|---|",
             f"| observer_sparse (hand-set fusion + context weights) | {A['nDCG@10']:.3f} | {A['Recall@10']:.3f} | {A['MRR']:.3f} | {A['P@10']:.3f} |",
             f"| observer_ltr (learned) | {B['nDCG@10']:.3f} | {B['Recall@10']:.3f} | {B['MRR']:.3f} | {B['P@10']:.3f} |",
             "\n| Category | observer_sparse | observer_ltr |", "|---|---|---|"]
    for cat, ids in sorted(by_cat.items()):
        lines.append(f"| {cat} | {aggregate([pipe[i] for i in ids])['nDCG@10']:.2f} | {aggregate([cv[i] for i in ids])['nDCG@10']:.2f} |")
    lines += ["\n| C | LOQO nDCG@10 |", "|---|---|"] + \
             [f"| {C} | {aggregate(list(sweep[C].values()))['nDCG@10']:.3f} |" for C in C_GRID]
    order = sorted(range(len(ltr.FEATURES)), key=lambda i: -abs(spec["coef"][i]))
    lines += ["\n## What the model learned (weights on standardized features; positive = more likely relevant)\n",
              "| Feature | Weight |", "|---|---|"] + [f"| {PLAIN[ltr.FEATURES[i]]} | {spec['coef'][i]:+.2f} |" for i in order]
    if a.test:
        model = ltr.Ranker(spec)
        t_pipe = aggregate([score_example([r["doc_id"] for r in base.search(e["input"], k=20)], labels[e["id"]]) for e in test])
        t_ltr = aggregate([score_example([r["doc_id"] for r in model.rank(rows[e["id"]])], labels[e["id"]]) for e in test])
        lines += [f"\n## Held-out test queries ({len(test)})\n", "| System | nDCG@10 | MRR |", "|---|---|---|",
                  f"| observer_sparse | {t_pipe['nDCG@10']:.3f} | {t_pipe['MRR']:.3f} |",
                  f"| observer_ltr | {t_ltr['nDCG@10']:.3f} | {t_ltr['MRR']:.3f} |"]
    if hand < len(dev):
        lines.append(f"\nNote: {len(dev) - hand} of {len(dev)} dev queries still use code-based labels, so the model partly "
                     "learns to imitate diagnosis codes and medication orders. Retrain after importing hand labels.")
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_ranker.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[3:]))
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
