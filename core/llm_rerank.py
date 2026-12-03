"""Claude (or any chat model) as a final re-ranker: system observer_ltr_llm.

The learned re-ranker orders the candidates; the model then reads the question with the redacted best passage of each
of the top N (default 20) and grades it 0-3 (0 not relevant ... 3 directly answers). New score = (grade + p) / 4, so
graded visits stay in 0-1 and ties keep the learned order; visits below N keep p / 4 and stay below.

Model: OBSERVER_RERANK_LLM, e.g. databricks:system.ai.claude-opus-5-5. A remote model is used only with
OBSERVER_ALLOW_REMOTE_LLM=1 (lab/IRB approval) and its cost counts against OBSERVER_MAX_COST_USD (default 5).
Passages are redacted (core.generate.redact) and cut to about 120 words; no other record text leaves the machine.
"""
import json
import os
import re

_STATE = {}
PROMPT = ("You grade search results for a clinician searching their own past visit notes.\n"
          "Question: {q}\n\nPassages:\n{p}\n\n"
          "For each passage give a grade: 3 = directly answers the question, 2 = clearly relevant, 1 = loosely related, "
          "0 = not relevant. A passage where the patient denies the asked condition, or it is family history, is "
          "relevant only if the question asks for that. Reply with JSON only: {{\"grades\": [g1, g2, ...]}} in order.")


class RerankUnavailable(RuntimeError):
    pass


def _model():
    spec = os.getenv("OBSERVER_RERANK_LLM")
    if not spec:
        raise RerankUnavailable("set OBSERVER_RERANK_LLM, e.g. databricks:system.ai.claude-opus-5-5")
    if spec not in _STATE:
        from core.lc_agent import make_chat_model
        model, name, local, price = make_chat_model(spec, max_output=300, timeout=120)
        _STATE[spec] = {"model": model, "local": local, "price": price, "spent": 0.0, "calls": 0}
    st = _STATE[spec]
    if not st["local"] and os.getenv("OBSERVER_ALLOW_REMOTE_LLM") != "1":
        raise RerankUnavailable("remote model blocked: set OBSERVER_ALLOW_REMOTE_LLM=1 (only after approval)")
    if st["spent"] >= float(os.getenv("OBSERVER_MAX_COST_USD", "5")):
        raise RerankUnavailable(f"spending cap reached (${st['spent']:.2f}; raise OBSERVER_MAX_COST_USD)")
    return st


def spent():
    return sum(s["spent"] for s in _STATE.values())


def parse_grades(text, n):
    """Grades from the model's reply; missing or bad values count as 0."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        g = json.loads(m.group(0))["grades"] if m else []
    except (ValueError, KeyError, TypeError):
        g = []
    out = []
    for i in range(n):
        try:
            out.append(min(3.0, max(0.0, float(g[i]))))
        except (IndexError, TypeError, ValueError):
            out.append(0.0)
    return out


def llm_rerank(query, results, top=20, words=120):
    from core.generate import redact
    st = _model()
    head, tail = results[:top], results[top:]
    passages = "\n".join(f"[{i + 1}] " + " ".join(redact(r["chunk"] or "").split()[:words]) for i, r in enumerate(head))
    out = st["model"].invoke(PROMPT.format(q=query, p=passages))
    u = getattr(out, "usage_metadata", None) or {}
    st["spent"] += u.get("input_tokens", 0) / 1e6 * st["price"][0] + u.get("output_tokens", 0) / 1e6 * st["price"][1]
    st["calls"] += 1
    content = out.content if isinstance(out.content, str) else " ".join(
        c.get("text", "") for c in out.content if isinstance(c, dict))
    for r, g in zip(head, parse_grades(content, len(head))):
        r["score"] = (g + r["score"]) / 4
    for r in tail:
        r["score"] = r["score"] / 4
    return sorted(head, key=lambda r: -r["score"]) + tail
