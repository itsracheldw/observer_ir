"""Split the questions into train, dev and test (TA feedback: tune the whole pipeline on data the re-ranker never saw).

    python eval/make_split.py           # show the split it would write
    python eval/make_split.py --write   # write it into data/golden_set.jsonl

  train  trains the learned re-ranker's weights (eval/train_ranker.py)
  dev    chooses every setting: chunk size, aggregation, candidates per retriever, the result cutoff, transcripts,
         embeddings, the re-ranker's strength C (harness, chunk_sweep, dynamic_k, train_ranker's C choice)
  test   unchanged (the same 8 labeled questions as before), scored once at the end

How: the labeled questions that were "dev" are split per category, about a third to dev and the rest to train (a
category with one question stays in train), shuffled with seed 5980 so the split is the same every time. Unlabeled
questions keep their split, except the denial / family-history questions waiting for hand labels (L32, L33, N11):
they go to train, so the re-ranker learns from them once labeled. Test is never touched.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.data import STRUCTURED as GOLDEN, load_jsonl  # noqa: E402

SEED = 5980
TO_TRAIN = {"L32", "L33", "N11"}  # waiting for hand labels; the re-ranker must see denials and family history


def split(questions):
    """Return {id: new split}. Deterministic."""
    out = {q["id"]: q["split"] for q in questions}
    by_cat = defaultdict(list)
    for q in questions:
        if q.get("label_source", "").startswith("hand"):
            continue  # hand-labeled later (e.g. from Rachel's silver standard): keeps its split, nothing reshuffles
        if q["split"] in ("dev", "train") and q["expected_output"]:
            by_cat[q["category"]].append(q["id"])
        elif q["id"] in TO_TRAIN and q["split"] != "test":
            out[q["id"]] = "train"
    rng = random.Random(SEED)
    for cat in sorted(by_cat):
        ids = sorted(by_cat[cat])
        rng.shuffle(ids)
        n_dev = round(len(ids) / 3) if len(ids) >= 2 else 0
        for i, qid in enumerate(ids):
            out[qid] = "dev" if i < n_dev else "train"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    questions = load_jsonl(GOLDEN)
    new = split(questions)
    labeled = {q["id"] for q in questions if q["expected_output"]}
    for s in ("train", "dev", "test"):
        ids = sorted(i for i, v in new.items() if v == s and i in labeled)
        cats = Counter(q["category"] for q in questions if q["id"] in ids)
        print(f"{s:<5} {len(ids):>2} labeled: {', '.join(ids)}\n      by category: {dict(sorted(cats.items()))}")
    if a.write:
        with open(GOLDEN, "w", encoding="utf-8") as f:
            for q in questions:
                f.write(json.dumps({**q, "split": new[q["id"]]}, ensure_ascii=False) + "\n")
        print(f"wrote {GOLDEN.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
