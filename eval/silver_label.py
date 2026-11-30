"""Silver labels: LLM judges decide whether each candidate visit answers each question; several judges and passes
measure how consistent those decisions are; a small human sample measures how correct they are.

    # 1. judge (resumable; judgments cached in results/silver/judgments.jsonl)
    OBSERVER_ALLOW_REMOTE_LLM=1 python eval/silver_label.py judge --judges databricks:<endpoint> claude:haiku --passes 2
    python eval/silver_label.py judge --judges ollama:qwen2.5:7b                       # local judge, free
    python eval/silver_label.py judge --judges claude:haiku --all                      # judge every visit, not a pool
    # 2. agreement between judges and passes; disagreements sheet for people; human-check sample
    python eval/silver_label.py report --human-sample 60
    # 3. after people label the sample: silver vs human agreement
    python eval/silver_label.py report --human results/silver/human_sample_A.csv
    # 4. write majority-vote silver labels into data/golden_set.jsonl (human labels, where present, win)
    python eval/silver_label.py write

Candidates per question (default): the union of the top 30 visits from BM25, TF-IDF and observer_sparse, the visits the
structured labels mark relevant, and 10 random other visits (so misses can be estimated, not only precision).
`--all` judges every visit instead: with ~100 visits this is affordable and gives complete recall labels.

Judge prompt: the question, the labeling guideline, and the visit (date, sex, age, diagnoses, medications, note text up
to 2,500 words). The judge answers JSON {"relevant": 0 or 1, "evidence": "<short quote>", "confidence": ...}.
Pass 1 runs at temperature 0; extra passes at temperature 0.7 to test consistency.

Agreement: Krippendorff's alpha (nominal) across all judge-passes, Cohen's kappa for each pair. Silver label = majority
vote over all judge-passes (ties count as not relevant and are listed for people to settle).

Privacy: judges see whole visit notes. Remote judges (Claude, Databricks, OpenAI) require OBSERVER_ALLOW_REMOTE_LLM=1;
the lab has approved its Databricks workspace for labeling. Judgments quote notes, so results/silver/ is not committed.
"""
import argparse
import csv
import itertools
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.data import STRUCTURED as GOLDEN, fingerprint, load_jsonl, load_visits  # noqa: E402
from core.llm import extract_json  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402

SILVER = ROOT / "results" / "silver"
CACHE = SILVER / "judgments.jsonl"
POOL_DEPTH, RANDOM_EXTRA, NOTE_WORDS = 30, 10, 2500
GUIDELINE = """Label 1 if this visit shows that THIS patient matches the question at or around this visit; otherwise 0.
- A condition, symptom or medication must be the patient's own and current unless the question asks otherwise.
- "Denied", "no", "negative for" mean the patient does NOT have it: label 0, unless the question asks who denied it.
- Family history counts only if the question asks about family history. Past/resolved counts only if the question asks
  about history.
- Template text (checklists, unfilled forms, standard instructions) is not evidence.
- If the visit does not say, label 0."""
JUDGE_PROMPT = """You label clinic visits for a research search engine evaluation.

Question: {question}

Guideline:
{guideline}

Visit {doc_id} (date {date}, sex {sex}, age {age})
Diagnoses: {diagnosis}
Medications: {medications}
Note:
{note}

Reply with JSON only: {{"relevant": 0 or 1, "evidence": "<quote of at most 25 words, or empty>", "confidence": "high" | "medium" | "low"}}"""


# ---- agreement statistics ------------------------------------------------------------------------------
def cohen_kappa(a, b):
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def krippendorff_alpha(units):
    """Nominal Krippendorff's alpha. units: list of lists of labels (one list per item, any number of raters)."""
    units = [u for u in units if len(u) >= 2]
    n = sum(len(u) for u in units)
    if not n:
        return float("nan")
    cats = sorted({x for u in units for x in u})
    coinc = defaultdict(float)
    for u in units:
        m = len(u)
        for i, j in itertools.permutations(range(m), 2):
            coinc[(u[i], u[j])] += 1 / (m - 1)
    totals = {c: sum(coinc[(c, k)] for k in cats) for c in cats}
    d_obs = sum(coinc[(c, k)] for c in cats for k in cats if c != k) / n
    d_exp = sum(totals[c] * totals[k] for c in cats for k in cats if c != k) / (n * (n - 1))
    return 1.0 if d_exp == 0 else 1 - d_obs / d_exp


# ---- judging --------------------------------------------------------------------------------------------
def candidates(examples, visits, all_visits=False, seed=5980):
    if all_visits:
        return {e["id"]: [v["doc_id"] for v in visits] for e in examples}
    searchers = [Searcher(visits, SYSTEMS[s]) for s in ("bm25", "tfidf", "observer_sparse")]
    rng = random.Random(seed)
    ids = [v["doc_id"] for v in visits]
    pools = {}
    for e in examples:
        pool = dict.fromkeys(d for s in searchers for d in s(e["input"])[:POOL_DEPTH])
        pool.update(dict.fromkeys(e.get("structured_expected_output") or e["expected_output"]))
        rest = [d for d in ids if d not in pool]
        pool.update(dict.fromkeys(rng.sample(rest, min(RANDOM_EXTRA, len(rest)))))
        pools[e["id"]] = list(pool)
    return pools


def load_cache():
    out = {}
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[(r["judge"], r["pass"], r["query_id"], r["doc_id"])] = r
    return out


def make_judge(spec, temperature):
    from core.lc_agent import make_chat_model
    model, name, local, price = make_chat_model(spec)
    if not local and os.getenv("OBSERVER_ALLOW_REMOTE_LLM") != "1":
        sys.exit(f"{name} is a remote model: set OBSERVER_ALLOW_REMOTE_LLM=1 (approved use only).")
    try:
        model = model.bind(temperature=temperature) if temperature else model
    except Exception:  # noqa: BLE001
        pass
    return model, name, price


def judge_one(model, e, v):
    note = " ".join(v["text"].split()[:NOTE_WORDS]) or "(no note text)"
    prompt = JUDGE_PROMPT.format(question=e["input"], guideline=GUIDELINE, doc_id=v["doc_id"], date=v["visit_date"],
                                 sex=v["sex"], age=v["age"], diagnosis=v["diagnosis"][:600],
                                 medications=v["medications"][:600], note=note)
    msg = model.invoke([{"role": "user", "content": prompt}])
    text = msg.content if isinstance(msg.content, str) else "".join(b.get("text", "") for b in msg.content if isinstance(b, dict))
    usage = getattr(msg, "usage_metadata", None) or {}
    try:
        out = extract_json(text)
        label = int(out.get("relevant")) if str(out.get("relevant")) in ("0", "1") else None
    except (ValueError, TypeError):
        out, label = {}, None
    return {"label": label, "evidence": str(out.get("evidence", ""))[:300], "confidence": out.get("confidence", ""),
            "input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0)}


def cmd_judge(a, examples, visits):
    vmap = {v["doc_id"]: v for v in visits}
    pools = candidates(examples, visits, a.all)
    total = sum(len(p) for p in pools.values())
    cache = load_cache()
    SILVER.mkdir(parents=True, exist_ok=True)
    budget = float(os.getenv("OBSERVER_MAX_COST_USD", "5"))
    print(f"{len(examples)} questions, {total} (question, visit) pairs per judge-pass; data {fingerprint()}")
    for spec in a.judges:
        for p in range(1, a.passes + 1):
            model, name, price = make_judge(spec, 0.0 if p == 1 else 0.7)
            todo = [(e, d) for e in examples for d in pools[e["id"]] if (name, p, e["id"], d) not in cache]
            est = len(todo) * (2100 * price[0] + 60 * price[1]) / 1e6
            print(f"  {name} pass {p}: {len(todo)} to judge (~${est:.2f} at ${price[0]}/${price[1]} per M tokens)")
            if est > budget and not a.yes:
                sys.exit(f"Estimated ${est:.2f} is over OBSERVER_MAX_COST_USD=${budget:.2f}; raise it or pass --yes.")
            spent, t0 = 0.0, time.time()
            with open(CACHE, "a", encoding="utf-8") as f:
                for i, (e, d) in enumerate(todo, 1):
                    try:
                        r = judge_one(model, e, vmap[d])
                    except Exception as err:  # noqa: BLE001 - keep going; failures are retried on the next run
                        print(f"    {e['id']} {d}: {type(err).__name__}: {str(err)[:100]}")
                        continue
                    spent += (r["input_tokens"] * price[0] + r["output_tokens"] * price[1]) / 1e6
                    rec = {"judge": name, "pass": p, "query_id": e["id"], "doc_id": d, **r, "ts": datetime.now().isoformat()}
                    f.write(json.dumps(rec) + "\n")
                    cache[(name, p, e["id"], d)] = rec
                    if i % 100 == 0:
                        print(f"    {i}/{len(todo)} judged, ${spent:.2f}, {time.time() - t0:.0f} s")
                    if spent > budget:
                        sys.exit(f"Spending cap ${budget:.2f} reached; rerun to continue (cached judgments are kept).")
            print(f"    done: ${spent:.2f}, {time.time() - t0:.0f} s")


# ---- reporting ------------------------------------------------------------------------------------------
def votes(cache):
    by_item = defaultdict(dict)
    for (judge, p, q, d), r in cache.items():
        if r["label"] is not None:
            by_item[(q, d)][f"{judge}#p{p}"] = r["label"]
    return by_item


def majority(labels):
    ones = sum(labels.values())
    return 1 if ones * 2 > len(labels) else 0, ones * 2 == len(labels)


def read_human(paths):
    human = {}
    for p in paths:
        with open(p, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("label", "").strip() in ("0", "1"):
                    human[(r["query_id"], r["doc_id"])] = int(r["label"])
    return human


def cmd_report(a, examples, visits):
    cache = load_cache()
    if not cache:
        sys.exit("No judgments yet: run the judge step first.")
    by_item = votes(cache)
    raters = sorted({k for v in by_item.values() for k in v})
    alpha = krippendorff_alpha([list(v.values()) for v in by_item.values()])
    lines = [f"# Silver labels, {datetime.now():%Y-%m-%d %H:%M}\n",
             f"{len(by_item)} (question, visit) pairs judged by {len(raters)} judge-passes: {', '.join(raters)}. Data {fingerprint()}.\n",
             f"**Krippendorff's alpha (nominal, all judge-passes): {alpha:.3f}** (above 0.8 reliable; 0.667-0.8 tentative).\n",
             "| Judge-pass A | Judge-pass B | Pairs | Agreement | Cohen's kappa |", "|---|---|---|---|---|"]
    for x, y in itertools.combinations(raters, 2):
        both = [(v[x], v[y]) for v in by_item.values() if x in v and y in v]
        if both:
            agree = sum(i == j for i, j in both) / len(both)
            lines.append(f"| {x} | {y} | {len(both)} | {agree:.1%} | {cohen_kappa(*zip(*both)):.3f} |")
    silver = {k: majority(v) for k, v in by_item.items()}
    ties = [k for k, (lab, tie) in silver.items() if tie]
    split = defaultdict(lambda: [0, 0])
    for (q, d), (lab, _) in silver.items():
        split[q][lab] += 1
    lines += ["\n| Question | Judged | Silver relevant |", "|---|---|---|"]
    lines += [f"| {e['id']} {e['input'][:60]} | {sum(split[e['id']])} | {split[e['id']][1]} |" for e in examples if e["id"] in split]
    disagree = sorted((k for k, v in by_item.items() if len(set(v.values())) > 1), key=lambda k: (k[0], k[1]))
    lines.append(f"\n{len(disagree)} pairs where judge-passes disagree ({len(ties)} exact ties, counted as 0).")
    SILVER.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    q_text = {e["id"]: e["input"] for e in load_jsonl(GOLDEN)}
    vmap = {v["doc_id"]: v for v in visits}
    cols = ["query_id", "query", "doc_id", "silver", "votes", "evidence", "diagnosis", "label", "labeler", "notes"]

    def sheet(path, keys):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for q, d in keys:
                ev = next((r["evidence"] for (j, p, qq, dd), r in cache.items() if qq == q and dd == d and r["evidence"]), "")
                w.writerow({"query_id": q, "query": q_text.get(q, ""), "doc_id": d, "silver": silver[(q, d)][0],
                            "votes": json.dumps(by_item[(q, d)]), "evidence": ev, "diagnosis": vmap[d]["diagnosis"][:200],
                            "label": "", "labeler": "", "notes": ""})
    if disagree:
        sheet(SILVER / f"disagreements_{stamp}.csv", disagree)
        lines.append(f"Disagreements sheet for people to settle: results/silver/disagreements_{stamp}.csv")
    if a.human_sample:
        rng = random.Random(5980)
        pos = [k for k, (lab, _) in silver.items() if lab == 1]
        neg = [k for k, (lab, _) in silver.items() if lab == 0]
        n_pos = min(len(pos), a.human_sample // 2)
        sample = rng.sample(pos, n_pos) + rng.sample(neg, min(len(neg), a.human_sample - n_pos))
        rng.shuffle(sample)
        sheet(SILVER / f"human_sample_{stamp}.csv", sample)
        lines.append(f"Human-check sample ({len(sample)} pairs, half silver-positive): results/silver/human_sample_{stamp}.csv. "
                     "Label it without looking at the `silver`/`votes` columns (hide them), then pass it with --human.")
    if a.human:
        human = read_human(a.human)
        common = [k for k in human if k in silver]
        if common:
            h, s = [human[k] for k in common], [silver[k][0] for k in common]
            tp = sum(1 for x, y in zip(h, s) if x and y)
            prec = tp / max(sum(s), 1)
            rec = tp / max(sum(h), 1)
            lines += [f"\n## Silver vs human ({len(common)} pairs labeled by people)\n",
                      f"Agreement {sum(x == y for x, y in zip(h, s)) / len(common):.1%}, Cohen's kappa {cohen_kappa(h, s):.3f}; "
                      f"silver precision {prec:.2f} (silver positives people agree with), recall {rec:.2f} (human positives silver found)."]
            for r in raters:
                pairs = [(human[k], by_item[k][r]) for k in common if r in by_item[k]]
                if pairs:
                    lines.append(f"- {r}: kappa vs human {cohen_kappa(*zip(*pairs)):.3f} on {len(pairs)} pairs")
    out = ROOT / "results" / f"{stamp}_silver_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out.relative_to(ROOT)}")


def cmd_write(a, examples, visits):
    cache = load_cache()
    by_item = votes(cache)
    human = read_human(a.human) if a.human else {}
    judges = sorted({k.split("#")[0] for v in by_item.values() for k in v})
    alpha = krippendorff_alpha([list(v.values()) for v in by_item.values()])
    golden = load_jsonl(GOLDEN)
    updated = []
    for e in golden:
        items = {d: v for (q, d), v in by_item.items() if q == e["id"]}
        if not items:
            continue
        labels = {d: majority(v)[0] for d, v in items.items()}
        labels.update({d: lab for (q, d), lab in human.items() if q == e["id"]})
        if e["expected_output"] and "structured_expected_output" not in e:
            e["structured_expected_output"] = e["expected_output"]
        e["expected_output"] = {d: 1 for d, lab in sorted(labels.items()) if lab == 1}
        n_h = sum(1 for (q, _) in human if q == e["id"])
        e["label_source"] = (f"silver: majority of {', '.join(judges)} over {len(items)} judged visits "
                             f"(alpha {alpha:.2f})" + (f" + {n_h} human labels" if n_h else "") + f", {datetime.now():%Y-%m-%d}")
        updated.append(e["id"])
    if not a.dry_run:
        with open(GOLDEN, "w", encoding="utf-8") as f:
            for e in golden:
                f.write(json.dumps(e) + "\n")
    print(f"{'would update' if a.dry_run else 'updated'} {len(updated)} questions: {', '.join(updated)}")
    print("Rerun eval/harness.py, eval/train_ranker.py and the rest (scripts/reproduce.*) on the silver labels.")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--judges", nargs="+", required=True, help="e.g. databricks:<endpoint> claude:haiku ollama:qwen2.5:7b")
    j.add_argument("--passes", type=int, default=1)
    j.add_argument("--all", action="store_true", help="judge every visit for every question")
    j.add_argument("--queries", nargs="*", help="only these question IDs")
    j.add_argument("--yes", action="store_true", help="run even if the cost estimate is over the cap")
    r = sub.add_parser("report")
    r.add_argument("--human-sample", type=int, default=0, help="write a stratified sample sheet for people to label")
    r.add_argument("--human", nargs="*", help="human-labeled sheets to compare against")
    w = sub.add_parser("write")
    w.add_argument("--human", nargs="*", help="human labels that override silver ones")
    w.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    visits = load_visits()
    examples = [e for e in load_jsonl(GOLDEN) if not getattr(a, "queries", None) or e["id"] in a.queries]
    {"judge": cmd_judge, "report": cmd_report, "write": cmd_write}[a.cmd](a, examples, visits)


if __name__ == "__main__":
    main()
