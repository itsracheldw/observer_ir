"""Answer generation: cited answers from Claude (RAG), or an extractive answer with no API call.

Guardrails:
  - Real Observer records are never sent to the API unless OBSERVER_ALLOW_REAL_API=1 (lab approval required).
    Without it, real-data requests fall back to the extractive answer.
  - The prompt restricts Claude to the retrieved passages, requires [V123] citations, asks it to separate
    denied / family / past mentions from active ones, and to say so when nothing answers the question.
  - Every answer is checked afterwards: citations must point to retrieved visits, and identifier-like
    strings (phone, email, SSN, MRN patterns) are flagged.
"""
import os
import re
import time

from core import clinical

MODEL = os.getenv("OBSERVER_LLM_MODEL", "claude-haiku-4-5-20251001")
PRICE_IN = float(os.getenv("OBSERVER_PRICE_IN", "1.0"))    # USD per million input tokens (assumption from the M1 budget)
PRICE_OUT = float(os.getenv("OBSERVER_PRICE_OUT", "5.0"))  # USD per million output tokens
MAX_PASSAGE_WORDS = 350
TOP_PASSAGES = 5

SYSTEM_PROMPT = """You answer questions from clinical researchers about de-identified primary-care visit records.
Rules:
1. Use ONLY the visit passages provided. Do not use outside knowledge about these patients.
2. Cite every claim with the visit ID in square brackets, e.g. [V123]. Only cite IDs that appear in the passages.
3. Separate what applies to the patient now from what is denied ("denies chest pain"), family history
   ("mother with HTN"), or past/resolved ("HTN, resolved"). Never report a denied, family, or resolved finding as active.
4. If none of the passages answer the question, reply exactly: "No matching visits found in the retrieved records."
5. Do not reproduce names, dates, IDs or other identifiers; de-identified placeholders like **NAME** stay as they are.
6. Be brief: a one-sentence answer, then one bullet per relevant visit."""

PII_PATTERNS = {
    "phone": r"\b\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b",
    "email": r"\b[\w.+-]+@[\w-]+\.[\w.]+\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "mrn": r"\bMRN[:# ]*\d{5,}\b",
}


def build_prompt(query, results):
    blocks = []
    for r in results[:TOP_PASSAGES]:
        words = r["chunk"].split()
        blocks.append(f"<visit id=\"{r['doc_id']}\">\n{' '.join(words[:MAX_PASSAGE_WORDS])}\n</visit>")
    return f"Question: {query}\n\nRetrieved visit passages:\n\n" + "\n\n".join(blocks)


def check_answer(answer, results):
    """Post-hoc checks: invalid citations, missing citations, identifier-like strings, abstention."""
    allowed = {r["doc_id"] for r in results[:TOP_PASSAGES]}
    cited = re.findall(r"\[(V\d+)\]", answer)
    return {
        "citations": sorted(set(cited)),
        "invalid_citations": sorted(set(cited) - allowed),
        "abstained": "no matching visits found" in answer.lower(),
        "uncited": not cited and "no matching visits found" not in answer.lower(),
        "pii_flags": [k for k, p in PII_PATTERNS.items() if re.search(p, answer)],
    }


def extractive_answer(query, results, visits):
    """No-LLM answer: for each top visit, the clause that mentions the concept and how it is mentioned."""
    groups, words = clinical.query_concepts(query)
    lines = []
    for r in results[:TOP_PASSAGES]:
        visit = visits[r["doc_id"]]
        ctx = r["context"] or clinical.classify_mentions(visit, query)
        label = max(ctx, key=ctx.get) if any(ctx.values()) else "no direct mention"
        clause = next((seg.strip() for seg in clinical._segments(visit["text"]) if clinical.find_mention(seg, groups, words)), "")
        lines.append(f"- [{r['doc_id']}] ({label}) {clause[:160] or visit['diagnosis'][:160]}")
    mentioned = [l for l in lines if "(no direct mention)" not in l]
    if not mentioned:
        return "No matching visits found in the retrieved records."
    lines = mentioned
    return f"Top visits for \"{query}\" (how the concept is mentioned in each):\n" + "\n".join(lines)


def answer(query, results, visits, mode="llm", client=None):
    """Return {answer, mode, model, latency_s, input_tokens, output_tokens, cost_usd, checks, note}."""
    start = time.perf_counter()
    note = ""
    real = any(visits[r["doc_id"]]["source"] == "real" for r in results[:TOP_PASSAGES])
    if mode == "llm" and real and os.getenv("OBSERVER_ALLOW_REAL_API") != "1":
        mode, note = "extractive", "Real records are not sent to the API without OBSERVER_ALLOW_REAL_API=1; used extractive mode."
    if mode == "llm" and client is None and not os.getenv("ANTHROPIC_API_KEY"):
        mode, note = "extractive", "ANTHROPIC_API_KEY is not set; used extractive mode."

    usage_in = usage_out = 0
    if mode == "llm":
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        msg = client.messages.create(model=MODEL, max_tokens=400, temperature=0, system=SYSTEM_PROMPT,
                                     messages=[{"role": "user", "content": build_prompt(query, results)}])
        text = "".join(getattr(b, "text", "") for b in msg.content)
        usage_in, usage_out = msg.usage.input_tokens, msg.usage.output_tokens
    else:
        text = extractive_answer(query, results, visits)
    return {
        "answer": text, "mode": mode, "model": MODEL if mode == "llm" else None,
        "latency_s": round(time.perf_counter() - start, 3),
        "input_tokens": usage_in, "output_tokens": usage_out,
        "cost_usd": round(usage_in / 1e6 * PRICE_IN + usage_out / 1e6 * PRICE_OUT, 6),
        "checks": check_answer(text, results), "note": note,
    }


def estimate_tokens(text):
    """Rough token count (about 1.3 tokens per word) for cost estimates without calling the API."""
    return int(len(text.split()) * 1.3)
