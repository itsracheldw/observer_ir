"""Answer faithfulness, judged by a local language model: is each cited claim supported by the visit it cites?

    python eval/faithfulness_eval.py --llm ollama:qwen2.5:7b                 # agent and judge: Qwen 7B, dev questions
    python eval/faithfulness_eval.py --llm ollama:qwen2.5:7b --judge ollama:qwen2.5:3b --split all

How it works
  1. The agent answers each question in the split (first turn, default settings).
  2. Each answer line that cites a visit ("- [V123] ...") is one claim.
  3. The judge reads the question, the claim and that visit (diagnoses, medications and the note and transcript text,
     redacted, up to 900 words) and answers JSON {"verdict": "supported" | "partly" | "unsupported"}.
  4. The report gives the share of supported / partly / unsupported claims, split into model-written answers and
     quoted fallback answers (quotes copy the visit's own words, so they are a check on the judge), plus how many
     answers abstained.

Why: labels say whether the right visits were found; this says whether what the answer claims about them is true.
Both models run locally (Ollama); a remote judge is refused unless OBSERVER_ALLOW_REMOTE_LLM=1 after approval.
The report lists question IDs, visit IDs and counts only, never claim text (claims quote clinic notes).
Writes results/<timestamp>_faithfulness.md.
"""
import argparse
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import generate  # noqa: E402
from core.data import fingerprint, load_jsonl, load_visits, per_category  # noqa: E402
from core.llm import extract_json  # noqa: E402
from core.retrieval import SYSTEMS, Searcher  # noqa: E402

EVIDENCE_WORDS = 900
VERDICTS = ("supported", "partly", "unsupported")
JUDGE_PROMPT = """You check one sentence from an answer about a clinic visit against the visit record.

Question the researcher asked: {question}
Claim about visit {vid}: {claim}

Visit {vid} record:
{evidence}

Is the claim supported by this record? Count it as supported only if the record states it (a denial, family history or
past history must be reported as such). Reply with JSON only: {{"verdict": "supported" | "partly" | "unsupported"}}"""


def claims(answer):
    """[(visit id, claim text)] for every answer line that cites exactly the visits it talks about."""
    out = []
    for line in answer.splitlines():
        ids = re.findall(r"\[(V\d+)\]", line)
        text = re.sub(r"\[(V\d+)\]", "", line).strip(" -*•:")
        for vid in dict.fromkeys(ids):
            if text:
                out.append((vid, text))
    return out


def evidence(visit):
    """What the judge reads: the visit's structured fields and its text, redacted and capped."""
    words = " ".join(visit["text"].split()[:EVIDENCE_WORDS])
    return generate.redact(f"Diagnoses: {visit['diagnosis']}\nMedications: {visit['medications']}\nText: {words}")


def judge(model, question, vid, claim, visit):
    """One verdict from the judge model; anything unreadable counts as "unsupported" (and is tallied as unreadable)."""
    msg = model.invoke([{"role": "user", "content": JUDGE_PROMPT.format(question=question, vid=vid, claim=claim,
                                                                         evidence=evidence(visit))}])
    text = msg.content if isinstance(msg.content, str) else "".join(b.get("text", "") for b in msg.content if isinstance(b, dict))
    try:
        v = str(extract_json(text).get("verdict", "")).lower().strip()
    except (ValueError, TypeError, AttributeError):
        return "unreadable"
    return v if v in VERDICTS else "unreadable"


def summarize(rows):
    """rows: [{"kind": "model" | "quoted", "verdict": ...}] -> {kind: Counter}."""
    out = {}
    for r in rows:
        out.setdefault(r["kind"], Counter())[r["verdict"]] += 1
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--llm", default=os.getenv("OBSERVER_LLM", "ollama:qwen2.5:7b"), help="the agent's model")
    p.add_argument("--judge", help="the judge model (default: the same as --llm)")
    p.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
    p.add_argument("--system", default="observer_ltr", choices=list(SYSTEMS))
    p.add_argument("--limit", type=int)
    p.add_argument("--per-category", type=int, help="at most N questions per category, spread over topics and wordings (category query set)")
    a = p.parse_args()
    from core.lc_agent import ToolAgent, make_agent, make_chat_model
    judge_spec = a.judge or a.llm
    judge_model, judge_name, local, _ = make_chat_model(judge_spec, max_output=60, timeout=180)
    if not local and os.getenv("OBSERVER_ALLOW_REMOTE_LLM") != "1":
        sys.exit(f"{judge_name} is remote: set OBSERVER_ALLOW_REMOTE_LLM=1 only after lab / IRB approval")
    visits = load_visits()
    vmap = {v["doc_id"]: v for v in visits}
    agent = make_agent(Searcher(visits, SYSTEMS[a.system]), vmap, a.llm)
    if not isinstance(agent, ToolAgent) or not agent.use_model:
        sys.exit(f"{a.llm} can't drive the tool agent here ({getattr(agent, 'llm_status', 'no tool calling')}); start Ollama")
    questions = [e for e in load_jsonl() if a.split == "all" or e["split"] == a.split]
    questions = per_category(questions, a.per_category)[:a.limit]
    rows, per_q, abstained = [], [], 0
    for i, e in enumerate(questions, 1):
        out = agent.turn(agent.new_session(), e["input"])
        kind = "quoted" if out["fallback"] else "model"
        abstained += bool(out["checks"]["abstained"])
        verdicts = []
        for vid, claim in claims(out["reply"]):
            if vid not in vmap:
                verdicts.append("unsupported")
                continue
            verdicts.append(judge(judge_model, e["input"], vid, claim, vmap[vid]))
        rows += [{"kind": kind, "verdict": v} for v in verdicts]
        per_q.append((e["id"], kind, Counter(verdicts)))
        c = Counter(verdicts)
        print(f"   {i}/{len(questions)} {e['id']} {kind:<6} supported {c['supported']}/{len(verdicts)}", flush=True)
    summary = summarize(rows)
    lines = [f"# Answer faithfulness ({a.split}, {len(questions)} questions), {datetime.now():%Y-%m-%d %H:%M}\n",
             f"Agent {a.llm}; judge {judge_name}; retrieval {a.system}; {len(visits)} visits; data {fingerprint()}.\n",
             "| Answers | Claims | Supported | Partly | Unsupported | Judge unreadable |", "|---|---|---|---|---|---|"]
    for kind in ("model", "quoted"):
        c = summary.get(kind, Counter())
        n = sum(c.values()) or 1
        label = "Model-written" if kind == "model" else "Quoted fallback (judge check)"
        lines.append(f"| {label} | {sum(c.values())} | {c['supported'] / n:.0%} | {c['partly'] / n:.0%} | "
                     f"{c['unsupported'] / n:.0%} | {c['unreadable'] / n:.0%} |")
    lines += [f"\n{abstained} of {len(questions)} answers abstained (no matching visits). Quoted answers copy the visit's "
              "own words, so their supported share shows how strict the judge is.",
              "\n## Per question (counts only)\n", "| Question | Answer | Supported | Partly | Unsupported | Unreadable |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {q} | {k} | {c['supported']} | {c['partly']} | {c['unsupported']} | {c['unreadable']} |" for q, k, c in per_q]
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_faithfulness.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[2:6]))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
