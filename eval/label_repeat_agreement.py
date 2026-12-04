"""How often the LLM labels repeat: compare the main label file with a repeat run on a few visits (protocol section 2.3).

Usage:
    python eval/label_repeat_agreement.py data/labels/query_visit_labels_f.csv data/labels/query_visit_labels_repeat.csv

The repeat file comes from the labeling notebook with REPEAT_RUN = True: the same queries, and visit columns for the
10 visits drawn with seed 5980. Labels are per topic (all five wordings share them), so each topic is counted once.

Prints counts only (no record content): visits and topics compared, the share of labels that repeat, a 3 x 3 table
of main vs repeat labels (1 / 0 / -1), how many moved between 1 and 0, Cohen's kappa, and positive agreement (of the
labels either run marked 1, the share both marked 1). Per protocol 2.3, kappa < 0.6 and positive agreement < 0.7 together
mean the results are reported as preliminary.
"""
import csv
import sys
from collections import Counter

LABELS = ("1", "0", "-1")


def read(path):
    """{topic_id: {visit column: label}}; the first row of each topic (its wordings share labels)."""
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for r in rows:
        key = r.get("topic_id") or r["query_id"]
        if key not in out:
            out[key] = {c: v.strip() for c, v in r.items() if c.startswith("visit_")}
    return out


def kappa(pairs):
    """Cohen's kappa over (main, repeat) label pairs."""
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(first[k] * second[k] for k in LABELS) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def main(main_path, repeat_path):
    main_labels, repeat_labels = read(main_path), read(repeat_path)
    topics = sorted(set(main_labels) & set(repeat_labels))
    visits = sorted({c for t in topics for c in repeat_labels[t]} & {c for t in topics for c in main_labels[t]},
                    key=lambda c: int(c.split("_")[1]))
    missing = sorted(set(main_labels) ^ set(repeat_labels))
    if missing:
        print(f"note: {len(missing)} topics are in only one file and are left out")
    pairs = [(main_labels[t][v], repeat_labels[t][v]) for t in topics for v in visits]
    bad = [p for p in pairs if p[0] not in LABELS or p[1] not in LABELS]
    if bad:
        sys.exit(f"{len(bad)} cells are not 1, 0 or -1; check both files")

    same = sum(a == b for a, b in pairs)
    flips = sum({a, b} == {"1", "0"} for a, b in pairs)
    print(f"visits compared: {len(visits)}  topics: {len(topics)}  labels: {len(pairs)}")
    print(f"labels that repeat: {same} of {len(pairs)} ({same / len(pairs):.1%})")
    print(f"moved between 1 and 0: {flips} ({flips / len(pairs):.1%}); the rest of the changes involve unsure (-1)")
    k = kappa(pairs)
    either = sum("1" in (a, b) for a, b in pairs)
    both = sum(a == b == "1" for a, b in pairs)
    pos = both / either if either else float("nan")
    print(f"Cohen's kappa: {k:.3f}")
    print(f"positive agreement: {both} of {either} labels either run marked 1 ({pos:.3f})")
    if k < 0.6 and pos < 0.7:
        print("protocol 2.3: kappa < 0.6 and positive agreement < 0.7 -> report results as preliminary")
    table = Counter(pairs)
    print("\nmain \\ repeat" + "".join(f"{k:>8}" for k in LABELS))
    for a in LABELS:
        print(f"{a:>13}" + "".join(f"{table[(a, b)]:>8}" for b in LABELS))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
