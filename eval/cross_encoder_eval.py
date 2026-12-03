"""Does a cross-encoder on top of the learned re-ranker help? Choose the model and its weight on dev, score test once.

    python eval/cross_encoder_eval.py                          # medcpt and qwen3rr, weights 0-1, main answer key
    python eval/cross_encoder_eval.py --models medcpt msmarco qwen3rr4b

For each cross-encoder (core.retrieval.CROSS_ENCODERS) and weight w, the system is observer_ltr with its top 20 visits
re-scored as (1 - w) * learned probability + w * cross-encoder score (core.retrieval.blend_cross_encoder). w = 0 is the
learned re-ranker alone. The best (model, w) on dev nDCG@10 is chosen (ties go to the smaller w, i.e. the simpler
system); only then is test scored, once, for the chosen setting and for w = 0. Cross-encoder scores are computed once
per (question, visit) and reused across weights. Models download once from Hugging Face; a GPU makes this minutes.
The report holds numbers only.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from core import retrieval  # noqa: E402
from core.data import GOLDEN, fingerprint, load_jsonl, load_visits  # noqa: E402
from metrics import aggregate, score_example  # noqa: E402

WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]


def memoize_cross_encoder():
    """Cache cross-encoder scores per (model, question, visit), so sweeping weights doesn't re-run the model."""
    original, cache = retrieval.cross_encode, {}

    def cached(query, results, key, words=256):
        todo = [r for r in results if (key, query, r["doc_id"]) not in cache]
        if todo:
            for r, s in zip(todo, original(query, todo, key, words)):
                cache[(key, query, r["doc_id"])] = float(s)
        return [cache[(key, query, r["doc_id"])] for r in results]
    retrieval.cross_encode = cached


def score(visits, examples, model, weight):
    cfg = {**retrieval.SYSTEMS["observer_ltr"], "cross_encoder": model if weight else None, "ce_weight": weight}
    s = retrieval.Searcher(visits, cfg)
    return aggregate([score_example([r["doc_id"] for r in s.search(e["input"], k=20)], e["expected_output"])
                      for e in examples])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["medcpt", "qwen3rr"], choices=list(retrieval.CROSS_ENCODERS))
    ap.add_argument("--split-limit", type=int, help="first N dev and test questions only (a quick check)")
    a = ap.parse_args()
    memoize_cross_encoder()
    visits = load_visits()
    golden = [e for e in load_jsonl() if e["expected_output"]]
    dev = [e for e in golden if e["split"] == "dev"]
    test = [e for e in golden if e["split"] == "test"]
    if a.split_limit:
        dev, test = dev[:a.split_limit], test[:a.split_limit]
    base = score(visits, dev, None, 0.0)
    print(f"answer key {GOLDEN.name}: dev {len(dev)}, test {len(test)}; learned re-ranker alone dev nDCG@10 {base['nDCG@10']:.3f}")
    rows, best = [], (base["nDCG@10"], 0.0, None)
    for model in a.models:
        try:
            for w in WEIGHTS[1:]:
                m = score(visits, dev, model, w)
                rows.append((model, w, m))
                print(f"  {model:<10} w={w:<5} dev nDCG@10 {m['nDCG@10']:.3f}  MRR {m['MRR']:.3f}")
                if m["nDCG@10"] > best[0] + 1e-9 or (abs(m["nDCG@10"] - best[0]) < 1e-9 and w < best[1]):
                    best = (m["nDCG@10"], w, model)
        except Exception as e:  # one model failing (download, memory, tokenizer) must not lose the others' results
            print(f"  {model}: skipped ({type(e).__name__}: {str(e)[:200]})")
            rows = [r for r in rows if r[0] != model]
            if best[2] == model:
                best = max([(m["nDCG@10"], w, mo) for mo, w, m in rows] + [(base["nDCG@10"], 0.0, None)],
                           key=lambda b: (b[0], -b[1]))
    _, w_best, m_best = best
    t_base = score(visits, test, None, 0.0)
    t_best = score(visits, test, m_best, w_best) if m_best else t_base
    lines = [f"# Cross-encoder on top of the learned re-ranker, {datetime.now():%Y-%m-%d %H:%M}\n",
             f"Answer key `{GOLDEN.name}`; {len(dev)} dev, {len(test)} test questions; data {fingerprint()}. "
             "Top 20 visits re-scored as (1 - w) * learned probability + w * cross-encoder score. Chosen on dev; "
             "test scored once.\n", "## Dev\n", "| Cross-encoder | w | nDCG@10 | Recall@10 | MRR |", "|---|---|---|---|---|",
             f"| none (learned re-ranker) | 0 | {base['nDCG@10']:.3f} | {base['Recall@10']:.3f} | {base['MRR']:.3f} |"]
    lines += [f"| {m} | {w} | {s['nDCG@10']:.3f} | {s['Recall@10']:.3f} | {s['MRR']:.3f} |" for m, w, s in rows]
    chosen = f"{m_best}, w = {w_best}" if m_best else "none (the cross-encoder did not beat the learned re-ranker on dev)"
    lines += [f"\nChosen on dev: **{chosen}**.\n", "## Test (scored once)\n", "| System | nDCG@10 | MRR |", "|---|---|---|",
              f"| learned re-ranker | {t_base['nDCG@10']:.3f} | {t_base['MRR']:.3f} |"]
    if m_best:
        lines.append(f"| + {m_best} (w = {w_best}) | {t_best['nDCG@10']:.3f} | {t_best['MRR']:.3f} |")
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_cross_encoder.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-6:]))
    print(f"wrote {out.relative_to(ROOT)}")
    if m_best:
        print(f"to use it in the service: OBSERVER_SYSTEM=observer_ltr_ce with ce model {m_best}, weight {w_best} "
              "(set in core/retrieval.py SYSTEMS)")


if __name__ == "__main__":
    main()
