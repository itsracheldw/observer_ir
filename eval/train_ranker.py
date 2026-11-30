"""Train the learned re-ranker on train, choose its settings on dev, score test once.

    python eval/train_ranker.py                    # train on train, choose C on dev, save models/ltr.json
    python eval/train_ranker.py --dense qwen3      # also try Qwen3-Embedding features; keep them only if dev improves
    python eval/train_ranker.py --test             # also score the held-out test questions (once, at milestones)

Splits (data/golden_set.jsonl, eval/make_split.py):
  train  the (question, visit) pairs the weights are fitted on
  dev    picks C (regularization) and whether to use the embedding features; also where every other pipeline setting is
         chosen (chunk size, aggregation, candidates, cutoff), so no setting is tuned on questions the weights saw
  test   only with --test
Also reports a 5-fold cross-validated nDCG@10 over train + dev with the chosen settings, to show the choice is stable
on more than 10 dev questions. Writes results/<timestamp>_ranker.md and models/ltr.json (weights only, no record text).
"""
import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from core import ltr  # noqa: E402
from core.data import GOLDEN, content_fingerprint, fingerprint, load_jsonl, load_visits  # noqa: E402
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


PLAIN.update({"dense_rel": "Qwen3-Embedding similarity", "dense_rr": "Qwen3-Embedding rank (1/rank)"})


def score_on(spec, rows, labels, qids):
    """nDCG and friends of a fitted model on the given questions."""
    return aggregate([score_example(ranked_ids(spec, rows[q]), labels[q]) for q in qids])


def kfold(rows, labels, qids, C, dense, k=5):
    """k-fold cross-validated scores over the given questions (each question ranked by a model that never saw it)."""
    ids = sorted(qids)
    random.Random(5980).shuffle(ids)
    folds, scores = [ids[i::k] for i in range(k)], []
    for fold in folds:
        train = [q for q in ids if q not in fold]
        spec = ltr.fit({q: rows[q] for q in train}, {q: labels[q] for q in train}, C=C, dense=dense)
        scores += [score_example(ranked_ids(spec, rows[q]), labels[q]) for q in fold]
    return aggregate(scores)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true", help="also score the held-out test questions with the final model")
    p.add_argument("--dense", choices=["qwen3", "minilm", "bge", "e5"], help="also try embedding features; kept only if dev improves")
    a = p.parse_args()
    visits = load_visits()
    golden = [e for e in load_jsonl() if e["expected_output"]]
    split = {s: [e for e in golden if e["split"] == s] for s in ("train", "dev", "test")}
    if not split["train"]:
        sys.exit("no train questions: run python eval/make_split.py --write")
    cfg = {**SYSTEMS["observer_sparse"]}
    if a.dense:
        cfg = {**cfg, "methods": cfg["methods"] + [a.dense], "dense_chunk_words": 180}
    base = Searcher(visits, cfg)
    t0 = time.time()
    rows = {e["id"]: ltr.candidates(base, e["input"], dense=a.dense) for e in golden}
    print(f"features for {len(golden)} questions in {time.time() - t0:.0f} s")
    labels = {e["id"]: e["expected_output"] for e in golden}
    tr, dv, te = ([e["id"] for e in split[s]] for s in ("train", "dev", "test"))
    # code-based = labels from diagnosis codes / orders (data/golden_set.jsonl); hand / LLM-assisted labels are not
    hand = sum(e.get("bucket") == "llm_labels" or "hand" in e.get("label_source", "") for e in split["train"])
    print(f"answer key {GOLDEN.name}: train {len(tr)} questions ({len(tr) - hand} code-based), dev {len(dv)}, test {len(te)}")

    options = [None] + ([a.dense] if a.dense else [])
    sweep = {}
    for dense in options:
        for C in C_GRID:
            spec = ltr.fit({q: rows[q] for q in tr}, {q: labels[q] for q in tr}, C=C, dense=dense)
            sweep[(dense, C)] = (spec, score_on(spec, rows, labels, dv))
            print(f"  {'with ' + dense if dense else 'keyword only':<16} C={C:<5} dev nDCG@10 {sweep[(dense, C)][1]['nDCG@10']:.3f}")
    best = max(sweep, key=lambda key: (sweep[key][1]["nDCG@10"], key[0] is None))  # ties: the simpler model
    spec, dev_scores = sweep[best]
    dense, best_C = best
    cv = kfold(rows, labels, tr + dv, best_C, dense)
    keyword = max((v for k_, v in sweep.items() if k_[0] is None), key=lambda v: v[1]["nDCG@10"])[1]
    pipe_dev = aggregate([score_example([r["doc_id"] for r in base.search(e["input"], k=20)], labels[e["id"]])
                          for e in split["dev"]])

    spec.update({"data": fingerprint(), "content": content_fingerprint(visits), "trained_on": "train", "C": best_C,
                 "answer_key": GOLDEN.name, "label_sources": {"hand_or_llm": hand, "structured": len(tr) - hand},
                 "dev_ndcg10": round(dev_scores["nDCG@10"], 4), "cv5_ndcg10": round(cv["nDCG@10"], 4)})
    ltr.MODEL_PATH.parent.mkdir(exist_ok=True)
    ltr.MODEL_PATH.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(f"saved {ltr.MODEL_PATH.relative_to(ROOT)} (C={best_C}, {'with ' + dense if dense else 'keyword only'})")

    by_cat = {}
    for e in split["dev"]:
        by_cat.setdefault(e["category"], []).append(e["id"])
    model = ltr.Ranker(spec)
    lines = [f"# Learned re-ranker, {datetime.now():%Y-%m-%d %H:%M}\n",
             f"Logistic regression on {len(spec['features'])} features, fitted on {spec['n_pairs']} (question, visit) pairs "
             f"from {len(tr)} **train** questions ({spec['n_positive']} relevant). C and the embedding features were chosen on "
             f"{len(dv)} **dev** questions; test questions were not used. Data {fingerprint()}.\n",
             "## Dev questions (never used to fit the weights)\n",
             "| System | nDCG@10 | Recall@10 | MRR | P@10 |", "|---|---|---|---|---|",
             f"| {'observer_sparse + ' + a.dense if a.dense else 'observer_sparse'} (hand-set weights) | {pipe_dev['nDCG@10']:.3f} | {pipe_dev['Recall@10']:.3f} | {pipe_dev['MRR']:.3f} | {pipe_dev['P@10']:.3f} |",
             f"| learned re-ranker, keyword only | {keyword['nDCG@10']:.3f} | {keyword['Recall@10']:.3f} | {keyword['MRR']:.3f} | {keyword['P@10']:.3f} |"]
    if a.dense:
        wd = max((v for k_, v in sweep.items() if k_[0] == a.dense), key=lambda v: v[1]["nDCG@10"])[1]
        lines.append(f"| learned re-ranker + {a.dense} features | {wd['nDCG@10']:.3f} | {wd['Recall@10']:.3f} | {wd['MRR']:.3f} | {wd['P@10']:.3f} |")
    lines += [f"\nChosen: **{'with ' + dense if dense else 'keyword only'}, C = {best_C}** (dev nDCG@10 {dev_scores['nDCG@10']:.3f}). "
              f"5-fold cross-validated nDCG@10 over train + dev ({len(tr) + len(dv)} questions) with these settings: "
              f"{cv['nDCG@10']:.3f}.\n",
              "| Option | C | dev nDCG@10 |", "|---|---|---|"] + \
             [f"| {'with ' + d if d else 'keyword only'} | {C} | {v[1]['nDCG@10']:.3f} |" for (d, C), v in sweep.items()]
    lines += ["\n| Dev category | observer_sparse | chosen re-ranker |", "|---|---|---|"]
    for cat, ids in sorted(by_cat.items()):
        sp = aggregate([score_example([r["doc_id"] for r in base.search(e["input"], k=20)], labels[e["id"]])
                        for e in split["dev"] if e["id"] in ids])
        lines.append(f"| {cat} | {sp['nDCG@10']:.2f} | {score_on(spec, rows, labels, ids)['nDCG@10']:.2f} |")
    order = sorted(range(len(spec["features"])), key=lambda i: -abs(spec["coef"][i]))
    lines += ["\n## What the model learned (weights on standardized features; positive = more likely relevant)\n",
              "| Feature | Weight |", "|---|---|"] + \
             [f"| {PLAIN[spec['features'][i]]} | {spec['coef'][i]:+.2f} |" for i in order]
    if a.test:
        t_pipe = aggregate([score_example([r["doc_id"] for r in base.search(e["input"], k=20)], labels[e["id"]]) for e in split["test"]])
        t_ltr = aggregate([score_example([r["doc_id"] for r in model.rank(rows[q])], labels[q]) for q in te])
        lines += [f"\n## Held-out test questions ({len(te)})\n", "| System | nDCG@10 | MRR |", "|---|---|---|",
                  f"| {'observer_sparse + ' + a.dense if a.dense else 'observer_sparse'} | {t_pipe['nDCG@10']:.3f} | {t_pipe['MRR']:.3f} |",
                  f"| chosen re-ranker | {t_ltr['nDCG@10']:.3f} | {t_ltr['MRR']:.3f} |"]
    if hand < len(tr):
        lines.append(f"\nNote: {len(tr) - hand} of {len(tr)} train questions use code-based labels, so the model partly "
                     "learns to imitate diagnosis codes and medication orders.")
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_ranker.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[3:]))
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
