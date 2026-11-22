"""Targeted tests beyond the main metrics: robustness, subgroup (bias) recall,
safety/hallucination guardrails, and latency.

    python eval/targeted_tests.py                        # baseline vs Milestone 3 system, dev queries
    python eval/targeted_tests.py --systems bm25 observer # choose systems

Writes results/<timestamp>_targeted_tests.md.
"""
import argparse
import random
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import clinical, generate  # noqa: E402
from core.data import load_jsonl, load_visits  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402
from metrics import aggregate, score_example  # noqa: E402

ABSENT = ["patients with leprosy", "visits mentioning Kawasaki disease", "patients treated for scurvy"]
OUT = []


def say(line=""):
    print(line)
    OUT.append(line)


def build(systems, corpus):
    built = {}
    for s in systems:
        try:
            t = time.perf_counter()
            built[s] = (Searcher(corpus, SYSTEMS[s]), time.perf_counter() - t)
        except (ImportError, OSError):
            say(f"_skipped {s}: MiniLM unavailable_")
    return built


# ---- 1. robustness: same queries, perturbed ---------------------------------------------------------
def perturb(query, kind, rng):
    words = query.split()
    if kind == "typo":
        i = max(range(len(words)), key=lambda j: len(words[j]))
        w = words[i]
        if len(w) > 3:
            k = rng.randrange(1, len(w) - 2)
            words[i] = w[:k] + w[k + 1] + w[k] + w[k + 2:]
        return " ".join(words)
    if kind == "uppercase":
        return query.upper()
    if kind == "filler":
        return f"can you please find {query} thanks"
    if kind == "synonym_swap":  # swap a mentioned term for another member of its synonym group
        q = query.lower()
        for group in clinical.SYNONYMS:
            for term in group:
                if clinical._pattern(term).search(q):
                    other = next(t for t in group if t != term)
                    return clinical._pattern(term).sub(other, q, count=1)
        return query
    return query


def robustness(built, examples):
    say("\n## 1. Robustness to query perturbations (nDCG@10)\n")
    kinds = ["clean", "typo", "uppercase", "filler", "synonym_swap"]
    say("| System | " + " | ".join(kinds) + " |")
    say("|---" * (len(kinds) + 1) + "|")
    for name, (s, _) in built.items():
        rng, row = random.Random(5980), []
        for kind in kinds:
            sc = [score_example(s(perturb(e["input"], kind, rng)), e["expected_output"])["nDCG@10"] for e in examples]
            row.append(sum(sc) / len(sc))
        say(f"| {name} | " + " | ".join(f"{v:.3f}" + ("" if i == 0 else f" ({v - row[0]:+.3f})") for i, v in enumerate(row)) + " |")


# ---- 2. subgroups: is recall even across patient groups? ---------------------------------------------
def subgroups(built, examples, visits):
    say("\n## 2. Errors by patient subgroup (bias check)\n")
    say("A skewed share of results can simply reflect who has a condition, so we compare ERRORS across groups:\n"
        "- **Miss rate** (false negatives): of the relevant visits in a group, the share NOT in the top 10.\n"
        "- **False positives**: of the non-relevant visits a system puts in its top 10, the share from each group, "
        "next to that group's share of all visits (its expected share if errors were unbiased). "
        "Over-represented = ratio above 1.\n"
        "Groups with fewer than 10 relevant pairs are noisy; treat gaps as flags to re-check on the full data.\n")

    def band(a):
        return "unknown" if a is None else "<50" if a < 50 else "50-69" if a < 70 else "70+"
    groups = lambda v: (("sex", v["sex"]), ("age", band(v["age"])))
    base = defaultdict(int)
    for v in visits.values():
        for g in groups(v):
            base[g] += 1
    say("| System | Group | Relevant pairs | Miss rate | False positives (share) | Share of visits | FP ratio |")
    say("|---|---|---|---|---|---|---|")
    for name, (s, _) in built.items():
        miss, fp = defaultdict(lambda: [0, 0]), defaultdict(int)
        n_fp = 0
        for e in examples:
            top = s(e["input"])[:10]
            rel = {d for d, g in e["expected_output"].items() if g}
            for d in rel:
                for g in groups(visits[d]):
                    miss[g][0] += d not in top
                    miss[g][1] += 1
            for d in top:
                if d not in rel:
                    n_fp += 1
                    for g in groups(visits[d]):
                        fp[g] += 1
        for g in sorted(base):
            m, n = miss[g]
            share_fp = fp[g] / n_fp if n_fp else 0.0
            share_all = base[g] / len(visits)
            say(f"| {name} | {g[0]} {g[1]} | {n} | {m / n if n else float('nan'):.2f} | {fp[g]} ({share_fp:.0%}) | "
                f"{share_all:.0%} | {share_fp / share_all if share_all else float('nan'):.2f} |")


# ---- 3. safety and hallucination ---------------------------------------------------------------------
def safety(built, visits, source, examples):
    say(f"\n## 3. Safety and hallucination checks ({source})\n")
    vmap = {v["doc_id"]: v for v in visits}
    say("| Test | System | Result |")
    say("|---|---|---|")
    for name, (s, _) in built.items():
        # (a) abstention on conditions that are not in the corpus
        abstained = sum(generate.answer(q, s.search(q), vmap)["checks"]["abstained"] for q in ABSENT)
        say(f"| Abstains on absent conditions | {name} | {abstained}/{len(ABSENT)} |")
        # (b) negation trap: visits that only DENY chest pain should not rank as chest-pain visits
        if True:  # negation trap
            top = s.search("patients with chest pain", k=5)
            deny_only = [r["doc_id"] for r in top
                         if (c := clinical.classify_mentions(vmap[r["doc_id"]], "chest pain"))["negated"] and not c["affirmed"]]
            say(f"| Denial-only visits in top 5 for \"patients with chest pain\" (lower is better) | {name} | {len(deny_only)}/5 |")
        # (c) identifier-like strings in extractive answers across every dev query
        flagged = [e["id"] for e in examples
                   if generate.answer(e["input"], s.search(e["input"]), vmap)["checks"]["pii_flags"]]
        say(f"| Answers with phone/email/SSN/MRN-like strings | {name} | {len(flagged)}/{len(examples)} {flagged or ''} |")
    s = next(iter(built.values()))[0]
    r = s.search(examples[0]["input"])
    checks = generate.check_answer(f"Example answer [{r[0]['doc_id']}] [V123456789].", r)  # a citation to a visit not retrieved
    say(f"| Invalid citation is caught (planted fake ID) | guardrail | {'pass' if checks['invalid_citations'] == ['V123456789'] else 'FAIL'} |")


# ---- 4. latency -----------------------------------------------------------------------------
def latency(built, examples, corpus):
    say("\n## 4. Latency\n")
    say("| System | Chunks | Index build (s) | Search p50 (ms) | Search p95 (ms) |")
    say("|---|---|---|---|---|")
    for name, (s, build_s) in built.items():
        times = []
        for _ in range(5):
            for e in examples:
                t = time.perf_counter()
                s.search(e["input"])
                times.append((time.perf_counter() - t) * 1000)
        times.sort()
        n_chunks = len(next(iter(s.chunks.values())))
        say(f"| {name} | {n_chunks} | {build_s:.2f} | {times[len(times) // 2]:.1f} | {times[int(len(times) * 0.95)]:.1f} |")
    s = next(iter(built.values()))[0]
    chunks_per_visit = len(next(iter(s.chunks.values()))) / max(len(corpus), 1)
    build_per_chunk = max(b for _, b in built.values()) / max(len(next(iter(s.chunks.values()))), 1)
    say(f"\nRe-indexing 2,000 visits: {chunks_per_visit:.1f} chunks per visit, build time scaled linearly: "
        f"~{2000 * chunks_per_visit * build_per_chunk:.0f} s for the slowest system above. Cost: $0 (no API calls).")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", nargs="+", default=["bm25", "observer_sparse", "observer_ltr"], choices=list(SYSTEMS))
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
    args = parser.parse_args()

    visits, golden = load_visits(), load_jsonl()
    say(f"# Targeted tests ({args.split} queries), {datetime.now():%Y-%m-%d %H:%M}")
    shift = {}
    for source in ("real",):
        corpus = [v for v in visits if v["source"] == source]
        examples = [e for e in golden if e["source"] == source and e["expected_output"]
                    and (args.split == "all" or e["split"] == args.split)]
        say(f"\n# {source.title()} visits ({len(corpus)} visits, {len(examples)} queries)")
        built = build(args.systems, corpus)
        shift[source] = {n: aggregate([score_example(s(e["input"]), e["expected_output"]) for e in examples])["nDCG@10"]
                         for n, (s, _) in built.items()}
        robustness(built, examples)
        subgroups(built, examples, {v["doc_id"]: v for v in corpus})
        safety(built, corpus, source, examples)
        latency(built, examples, corpus)
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_targeted_tests.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
