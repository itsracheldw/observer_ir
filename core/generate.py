"""Answer generation: an extractive, cited answer built locally from the retrieved visits. No API call.

For each top visit, the answer quotes the clause that mentions the query's concept and labels how it is mentioned
(affirmed, negated, family, historical), citing the visit as [V123]. Nothing leaves the machine.

Guardrails:
  - Abstains ("No matching visits found in the retrieved records.") when no top visit mentions the concept.
  - Every answer is checked afterwards: citations must point to retrieved visits, and identifier-like
    strings (phone, email, SSN, MRN patterns) are flagged.

LLM-written answers (Claude) are planned for the next milestone; see the README to-do list.
"""
import re
import time

from core import clinical

TOP_PASSAGES = 5
ABSTAIN = "No matching visits found in the retrieved records."

PII_PATTERNS = {
    "phone": r"\b\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b",
    "email": r"\b[\w.+-]+@[\w-]+\.[\w.]+\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "mrn": r"\bMRN[:# ]*\d{5,}\b",
    "name": r"\b(?:patient name|pt name|name)\s*[:=]\s*[A-Z][a-z]+(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]+\b",
    "dob": r"\b(?:dob|d\.o\.b\.|date of birth)\s*[:=]?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    "address": r"(?-i:\b\d{1,5}\s+(?:[A-Z][a-z]{2,}\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr)\b\.?)",
}


def redact(text):
    """Replace identifier-like strings with [REDACTED]. Applied to every answer, snippet and tool result."""
    for p in PII_PATTERNS.values():
        text = re.sub(p, "[REDACTED]", text, flags=re.I)
    return text


def check_answer(answer, results):
    """Post-hoc checks: invalid citations, missing citations, identifier-like strings, abstention."""
    allowed = {r["doc_id"] for r in results[:TOP_PASSAGES]}
    cited = re.findall(r"\[(V\d+)\]", answer)
    abstained = ABSTAIN.lower() in answer.lower()
    return {
        "citations": sorted(set(cited)),
        "invalid_citations": sorted(set(cited) - allowed),
        "abstained": abstained,
        "uncited": not cited and not abstained,
        "pii_flags": [k for k, p in PII_PATTERNS.items() if re.search(p, answer, flags=re.I)],
    }


def extractive_answer(query, results, visits):
    """For each top visit, the clause that mentions the concept and how it is mentioned."""
    groups, words = clinical.query_concepts(query)
    lines = []
    for r in results[:TOP_PASSAGES]:
        visit = visits[r["doc_id"]]
        ctx = r["context"] or clinical.classify_mentions(visit, query)
        if not any(ctx.values()):
            continue  # no direct mention of the concept in this visit
        label = max(ctx, key=ctx.get)
        clause = next((seg.strip() for seg in clinical._segments(visit["text"]) if clinical.find_mention(seg, groups, words)), "")
        lines.append(f"- [{r['doc_id']}] ({label}) {clause[:160] or visit['diagnosis'][:160]}")
    if not lines:
        return ABSTAIN
    return redact(f"Top visits for \"{query}\" (how the concept is mentioned in each):\n" + "\n".join(lines))


def answer(query, results, visits):
    """Return {answer, latency_s, checks, note}. `note` warns when the question is out of scope (advice, statistics)."""
    start = time.perf_counter()
    query = clinical.normalize_query(query)
    text = extractive_answer(query, results, visits)
    return {"answer": text, "latency_s": round(time.perf_counter() - start, 3), "checks": check_answer(text, results),
            "note": clinical.scope_note(query)}
