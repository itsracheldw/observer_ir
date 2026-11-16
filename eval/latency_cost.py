"""Latency and cost for three representative workloads.

    python eval/latency_cost.py                          # agent model from OBSERVER_LLM (rules if unreachable)
    python eval/latency_cost.py --llm ollama:qwen2.5:7b
    OBSERVER_ALLOW_REMOTE_LLM=1 python eval/latency_cost.py --llm claude:haiku     # measured API latency and cost

Workloads
  W1  one search request         /search through the service, every labeled query x 3 (no language model)
  W2  one chat turn              the 25 scripted conversation turns through /chat (plan + retrieve + answer)
  W3  full evaluation pass       harness (dev + test), red team and agent evaluation, wall-clock time

Latency is measured on this machine (CPU, RAM and OS are printed in the report). Cost: everything runs locally, so the
API cost is $0; the only cost is the computer's time. For planning, the report also projects what W2 and W3 would cost
on a paid API model, using the prompt sizes our agent actually builds (counted in tokens at ~4 characters per token)
and list prices given below as assumptions. Writes results/<timestamp>_latency_cost.md.
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import agent as ag  # noqa: E402
from core.data import fingerprint, load_jsonl, load_visits  # noqa: E402
from core.llm import ScriptedLLM  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402

# Planning assumptions only (USD per million tokens, input / output), from the Anthropic pricing page, Oct 2026.
API_PRICES = {"Claude Haiku 4.5": (1.0, 5.0), "Claude Sonnet 5": (2.0, 10.0)}
CONVERSATIONS = ROOT / "data" / "agent_conversations.jsonl"
OUTPUT_TOKENS_ASSUMED = 250  # per chat turn: plan JSON (~50) + a 5-line cited answer (~200)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(int(round(q * (len(xs) - 1))), len(xs) - 1)]


def machine():
    cpu = platform.processor() or platform.machine()
    try:
        if Path("/proc/cpuinfo").exists():
            cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
        elif platform.system() == "Darwin":
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except (StopIteration, OSError):
        pass
    ram = ""
    try:
        if Path("/proc/meminfo").exists():
            kb = int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal")))
            ram = f", {kb / 1048576:.0f} GB RAM"
    except (StopIteration, OSError, ValueError):
        pass
    return f"{cpu}, {os.cpu_count()} cores{ram}, {platform.system()} {platform.release()}, Python {platform.python_version()}"


def prompt_tokens(searcher, vmap):
    """Token counts of the prompts the agent would send for the scripted conversations (no model needed)."""
    def planner(msgs):
        m = msgs[-1]["content"]
        cur, msg = m.split("\nMessage: ", 1)
        cur = json.loads(cur[len("Current search: "):]) if "none" not in cur.split("\n")[0] else {"query": "", "filters": ag._empty_filters()}
        return json.dumps(ag.rule_plan(msg, cur))

    def answerer(msgs):
        import re
        ids = re.findall(r"^\[(V\d+)\]", msgs[-1]["content"], re.M)
        return "\n".join(f"- [{d}] (affirmed) one line describing the mention in this visit." for d in ids)

    def dispatch(msgs):
        return planner(msgs) if msgs[-1]["content"].startswith("Current search:") else answerer(msgs)

    turns = []
    for line in CONVERSATIONS.read_text(encoding="utf-8").splitlines():
        llm = ScriptedLLM([dispatch] * 100)
        a = ag.Agent(searcher, vmap, llm=llm)
        sess = a.new_session()
        for t in json.loads(line)["turns"]:
            out = a.turn(sess, t["message"])
            turns.append((out["tokens"]["input"], out["tokens"]["output"]))
    return turns


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--llm", default=None, help="agent backend for W2 (default: OBSERVER_LLM)")
    p.add_argument("--system", default="observer_sparse", choices=list(SYSTEMS))
    p.add_argument("--skip-w3", action="store_true", help="skip the full evaluation pass timing")
    a = p.parse_args()
    from fastapi.testclient import TestClient
    os.environ["OBSERVER_SYSTEM"] = a.system
    if a.llm:
        os.environ["OBSERVER_LLM"] = a.llm
    from app import service
    c = TestClient(service.app, base_url="http://127.0.0.1")
    t0 = time.perf_counter()
    health = c.get("/health").json()
    startup = time.perf_counter() - t0
    golden = [e for e in load_jsonl() if e["expected_output"]]

    w1 = []
    for _ in range(3):
        for e in golden:
            t = time.perf_counter()
            c.post("/search", json={"query": e["input"], "k": 10})
            w1.append((time.perf_counter() - t) * 1000)

    w2, stages = [], {"plan_ms": [], "retrieval_ms": [], "answer_ms": []}
    toks_in, toks_out, spent = [], [], 0.0
    for line in CONVERSATIONS.read_text(encoding="utf-8").splitlines():
        sid = None
        for turn in json.loads(line)["turns"]:
            t = time.perf_counter()
            out = c.post("/chat", json={"message": turn["message"], **({"session_id": sid} if sid else {})}).json()
            w2.append((time.perf_counter() - t) * 1000)
            sid = out["session_id"]
            for k in stages:
                stages[k].append(out["timings"].get(k, 0))
            toks_in.append(out["tokens"]["input"])
            toks_out.append(out["tokens"]["output"])
            spent += out.get("cost_usd", 0.0)
    model = health["llm"] if health["llm_status"] == "ok" else f"none ({health['llm']} not reachable; rules + extractive)"

    vis = load_visits()
    vmap = {v["doc_id"]: v for v in vis}
    est = prompt_tokens(Searcher(vis, SYSTEMS[a.system]), vmap)
    est_in = statistics.mean(i for i, _ in est)
    est_out = OUTPUT_TOKENS_ASSUMED

    w3 = None
    if not a.skip_w3:
        t = time.perf_counter()
        for cmd in (["eval/harness.py"], ["eval/harness.py", "--split", "test"], ["eval/redteam.py"],
                    ["eval/agent_eval.py", "--llm", os.getenv("OBSERVER_LLM", "none")]):
            subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True)
        w3 = time.perf_counter() - t

    n_turns, n_eval_turns = len(w2), len(golden) * 2 + len(w2)  # agent eval: single-turn (dev+test) + conversations
    lines = [f"# Latency and cost report, {datetime.now():%Y-%m-%d %H:%M}\n",
             f"**Test environment:** {machine()}. Retrieval system {health['system']}, agent model {model}, "
             f"{health['visits']['real']} live visits, data {health['data']}. Service called in-process "
             f"(FastAPI TestClient), so network time is excluded. Service start-up (load tables, build index): {startup:.1f} s.\n",
             "| Workload | What it is | Runs | p50 | p95 | Cost |", "|---|---|---|---|---|---|",
             f"| W1 search | one /search request, top 10 | {len(w1)} | {pct(w1, .5):.0f} ms | {pct(w1, .95):.0f} ms | $0 (local CPU) |",
             f"| W2 chat turn | one /chat turn: plan + retrieve + answer | {n_turns} | {pct(w2, .5):.0f} ms | {pct(w2, .95):.0f} ms | "
             + (f"${spent / n_turns:.4f} per turn, measured (${spent:.4f} for {n_turns} turns) |" if spent else "$0 (runs locally) |")]
    if w3 is not None:
        lines.append(f"| W3 full evaluation | harness dev + test, red team, agent evaluation | 1 | {w3:.0f} s | - | $0 |")
    lines += ["", "**W2 by stage (median ms):** " + ", ".join(f"{k[:-3]} {statistics.median(v):.0f}" for k, v in stages.items())
              + (f". Tokens per turn: {statistics.mean(toks_in):.0f} in, {statistics.mean(toks_out):.0f} out." if any(toks_in) else
                 ". No model ran, so no tokens were used."),
              "", "## If a paid API model were used instead (planning only)\n",
              f"Input: about {est_in:.0f} tokens per chat turn, measured from the prompts the agent builds for the scripted "
              f"conversations (planning + answering calls; refusals and clarifications use fewer). Output: {est_out} tokens per "
              "turn assumed (plan JSON + a five-line cited answer). "
              "Real records would only go to an API after IRB and lab approval.\n",
              "| Model (assumed list price per M tokens in / out) | W2 per chat turn | W3 agent part (" + str(n_eval_turns) +
              " turns) | 1,000 researcher questions |", "|---|---|---|---|"]
    for name, (pin, pout) in API_PRICES.items():
        per = est_in / 1e6 * pin + est_out / 1e6 * pout
        lines.append(f"| {name} (${pin:g} / ${pout:g}) | ${per:.4f} | ${per * n_eval_turns:.2f} | ${per * 1000:.2f} |")
    lines += ["", "Local models (Ollama) cost nothing per call; their latency depends on the laptop. Run "
              "`python eval/latency_cost.py --llm ollama:qwen2.5:7b` to measure W2 with the model."]
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_latency_cost.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
