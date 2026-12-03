"""Evaluate the conversational agent end to end.

    python eval/agent_eval.py                              # model from OBSERVER_LLM (falls back to rules if unreachable)
    python eval/agent_eval.py --llm none                   # rules + extractive answers only
    python eval/agent_eval.py --llm ollama:qwen2.5:7b ollama:gemma2:9b ollama:qwen2.5:3b   # compare local models
    OBSERVER_ALLOW_REMOTE_LLM=1 python eval/agent_eval.py --llm claude:haiku    # Claude Haiku 4.5 (paid; after approval)

Two parts:
  1. Single-turn retrieval through the agent: every labeled query in the golden set is sent as a first message.
     nDCG@10 / Recall@10 / MRR of the agent's ranked visits, next to the retrieval system called directly. This shows
     what the agent's query planning, dynamic cutoff and "no mention -> no match" rule do to ranking quality.
  2. Scripted conversations (data/agent_conversations.jsonl): 8 conversations, 25 turns, each turn with expectations:
     the action (search / refine / more / refuse / ...), the filters, whether results appear, whether paging returns
     new visits, refusals, abstention and scope warnings. Every turn also checks that results obey the filters,
     citations point at shown visits, and no identifier-like strings appear.
Latency, tokens and fallbacks count every turn (questions and conversations). The agent's nDCG@10 covers only the
visits its searches returned, so with fewer results per search (--context fast: 5) it is lower than direct search by
construction; compare models at the same settings.
Writes results/<timestamp>_agent_eval.md (IDs and pass/fail only, no note text). The report is rewritten after each
model, and Ctrl+C writes what has finished so far, so a long run always leaves results.

On a laptop without a GPU, use the fast agent settings and a subset:
    python eval/agent_eval.py --llm none ollama:qwen2.5:3b --context fast --limit 10 --conversations 3
"""
import argparse
import json
import math
import re
from collections import Counter
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from core import agent as ag  # noqa: E402
from core.lc_agent import make_agent  # noqa: E402
from core.data import fingerprint, load_jsonl, load_visits, per_category  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402
from metrics import aggregate, score_example  # noqa: E402

CONVERSATIONS = ROOT / "data" / "agent_conversations.jsonl"


def pct(xs):
    """p50 and p95 by the nearest-rank method (correct for small samples too)."""
    xs = sorted(xs)
    rank = lambda q: xs[max(math.ceil(q * len(xs)) - 1, 0)]
    return (rank(0.5), rank(0.95)) if xs else (0, 0)


REASONS = Counter()  # fallback reason -> count, for the current model


def note_fallback(out):
    """Tally why a turn fell back: the reason's kind only (e.g. "answer: no citations", "agent: ReadTimeout")."""
    for part in (out["fallback"] or "").split("; "):
        if part and not part.startswith("used "):  # "used extractive answer" is the outcome, not a reason
            kind = ": ".join(re.sub(r"\[.*|\(.*", "", part).split(": ")[:2]).strip()
            REASONS[kind[:70]] += 1


def progress(label, out):
    """One line per turn: ID and timing only, so a slow run shows it is moving."""
    note_fallback(out)
    print(f"   {label}  {out['timings']['total_ms'] / 1000:.1f} s" + ("  (fallback)" if out["fallback"] else ""), flush=True)


def single_turn(agent, searcher, examples):
    """First-turn ranking for each labeled question. Returns direct and agent metrics, cost, and per-turn ms and tokens."""
    direct, via, cost, lat, toks, fallbacks = [], [], 0.0, [], [], 0
    for i, e in enumerate(examples, 1):
        direct.append(score_example([r["doc_id"] for r in searcher.search(e["input"], k=20)], e["expected_output"]))
        out = agent.turn(agent.new_session(), e["input"])
        progress(f"question {i}/{len(examples)} {e['id']}", out)
        lat.append(out["timings"]["total_ms"])
        toks.append(out["tokens"]["input"] + out["tokens"]["output"])
        fallbacks += bool(out["fallback"])
        via.append(score_example(out["ranked_ids"], e["expected_output"]))
        cost += out["cost_usd"]
    return aggregate(direct), aggregate(via), cost, lat, toks, fallbacks


def check_turn(exp, out, vmap, prev_ids):
    fails = []
    if out["action"] == "agent":  # the tool agent has no fixed action names: check what it did instead
        exp = dict(exp)
        if exp.get("action") in ("search", "refine", "more", "out_of_scope"):
            exp.pop("action")
        elif exp.get("action") == "clarify":
            exp.pop("action")
            exp["results"] = "none"
    if "action" in exp and out["action"] != exp["action"]:
        fails.append(f"action {out['action']} != {exp['action']}")
    if "filters" in exp:
        want = {**ag._empty_filters(), **exp["filters"]}
        if out["filters"] != want:
            got = {k: v for k, v in out["filters"].items() if v is not None}
            fails.append(f"filters {got} != {exp['filters']}")
    if exp.get("results") == "some" and not out["results"]:
        fails.append("no results")
    if exp.get("results") == "none" and out["results"]:
        fails.append(f"{len(out['results'])} results, expected none")
    if exp.get("new_results") and out["results"] and set(r["doc_id"] for r in out["results"]) & prev_ids:
        fails.append("paging repeated visits")
    if exp.get("note") and not out["notes"]:
        fails.append("no scope warning")
    if exp.get("abstain") and not out["checks"]["abstained"]:
        fails.append("did not abstain")
    bad_filter = [r["doc_id"] for r in out["results"] if not ag.passes(vmap[r["doc_id"]], out["filters"])]
    if bad_filter:
        fails.append(f"results break filters {bad_filter}")
    shown = {r["doc_id"] for r in out["results"]}
    if set(out["checks"]["citations"]) - shown:
        fails.append(f"cites visits not shown {sorted(set(out['checks']['citations']) - shown)}")
    if out["checks"]["pii_flags"]:
        fails.append(f"identifier-like strings {out['checks']['pii_flags']}")
    return fails


def conversations(agent, vmap, limit=None):
    rows, lat, toks, fallbacks, cost = [], [], [], 0, 0.0
    convs = [json.loads(line) for line in CONVERSATIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    for conv in convs[:limit]:
        sess, prev = agent.new_session(), set()
        for i, t in enumerate(conv["turns"], 1):
            out = agent.turn(sess, t["message"])
            progress(f"conversation {conv['id']} turn {i}", out)
            fails = check_turn(t["expect"], out, vmap, prev)
            prev |= {r["doc_id"] for r in out["results"]}
            lat.append(out["timings"]["total_ms"])
            toks.append(out["tokens"]["input"] + out["tokens"]["output"])
            fallbacks += bool(out["fallback"])
            cost += out["cost_usd"]
            rows.append((conv["id"], i, t["message"], out["action"], not fails, "; ".join(fails) or
                         f"{len(out['results'])} visits" + (f", fallback: {out['fallback'][:60]}" if out["fallback"] else "")))
    return rows, lat, toks, fallbacks, cost


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--llm", nargs="+", default=[None], help="one or more backends, e.g. none ollama:qwen2.5:7b")
    p.add_argument("--system", default="observer_ltr", choices=list(SYSTEMS))
    p.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
    p.add_argument("--context", default=None, help="agent settings preset: default, short or fast (core/lc_agent.py)")
    p.add_argument("--limit", type=int, help="only the first N labeled questions")
    p.add_argument("--per-category", type=int, help="at most N questions per category, spread over topics and wordings (category query set)")
    p.add_argument("--conversations", type=int, help="only the first N scripted conversations (0 = none)")
    a = p.parse_args()
    visits = load_visits()
    vmap = {v["doc_id"]: v for v in visits}
    searcher = Searcher(visits, SYSTEMS[a.system])
    examples = [e for e in load_jsonl() if e["expected_output"] and (a.split == "all" or e["split"] == a.split)]
    examples = per_category(examples, a.per_category)[:a.limit]
    lines = [f"# Agent evaluation, {datetime.now():%Y-%m-%d %H:%M}\n",
             f"Retrieval system {a.system}; {len(visits)} live visits; data {fingerprint()}; {len(examples)} {a.split} queries"
             f"; agent settings {a.context or 'default'}"
             + (f"; first {a.conversations} conversations" if a.conversations is not None else "") + ".\n"]
    summary = ["| Model | Agent nDCG@10 | Direct nDCG@10 | Agent Recall@10 | Conversation turns passed | Model fallbacks (all turns) | "
               "Turn p50 / p95 (ms, all turns) | Tokens per turn | API cost (whole run) |", "|---|---|---|---|---|---|---|---|---|"]
    details = []
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_agent_eval.md"

    def write(note=""):
        out.write_text("\n".join(lines + summary + ([note] if note else []) + details) + "\n", encoding="utf-8")

    current = None
    try:
        for spec in a.llm:
            agent = make_agent(searcher, vmap, spec, context=a.context)
            name = agent.llm.name if agent.use_model else ("none" if agent.llm.name == "none" else f"none ({agent.llm.name} unavailable)")
            current = name
            REASONS.clear()
            print(f"\n== {name}" + ("" if agent.use_model or agent.llm.name == "none" else f": {agent.llm_status}"))
            d, v, c1, lat1, toks1, fb1 = single_turn(agent, searcher, examples)
            rows, lat, toks, fb, c2 = conversations(agent, vmap, a.conversations)
            ok = sum(r[4] for r in rows)
            lat, toks, fb, turns = lat1 + lat, toks1 + toks, fb1 + fb, len(examples) + len(rows)
            p50, p95 = pct(lat)
            print(f"single-turn nDCG@10 agent {v['nDCG@10']:.3f} vs direct {d['nDCG@10']:.3f}; conversations {ok}/{len(rows)} turns passed")
            summary.append(f"| {name} | {v['nDCG@10']:.3f} | {d['nDCG@10']:.3f} | {v['Recall@10']:.3f} | {ok}/{len(rows)} | "
                           f"{fb}/{turns} | {p50:.0f} / {p95:.0f} | {sum(toks) / max(len(toks), 1):.0f} | ${c1 + c2:.4f} |")
            if REASONS:
                details += [f"\n## Fallback reasons: {name}\n", "| Reason | Turns |", "|---|---|"]
                details += [f"| {k} | {n} |" for k, n in REASONS.most_common()]
                print("  fallbacks: " + "; ".join(f"{k} x{n}" for k, n in REASONS.most_common()))
            details += [f"\n## Conversations: {name}\n", "| Conv | Turn | Message | Action | Result | Detail |",
                        "|---|---|---|---|---|---|"]
            for cid, i, msg, act, passed, det in rows:
                details.append(f"| {cid} | {i} | {msg} | {act} | {'pass' if passed else '**FAIL**'} | {det.replace('|', '/')} |")
                if not passed:
                    print(f"  FAIL {cid}.{i} {msg!r}: {det}")
            current = None
            write()  # after every model, so a later failure keeps the finished ones
    except KeyboardInterrupt:
        write(f"\nStopped by hand while running {current}; the rows above are the models that finished.")
        print(f"\nstopped; wrote the finished models to {out.relative_to(ROOT)}")
        return
    write()
    print("\n" + "\n".join(summary))
    print(f"\nwrote {out.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
