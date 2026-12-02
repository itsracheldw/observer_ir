# Research mode (branch `advanced-agent`)

Questions that one search can't answer: comparisons, co-occurrence, "A but not B", patterns and reasons across visits.
The Qwen agent works with **groups of visits** (S1, S2, ...) and asks deterministic code for every number, so it never
does arithmetic itself. A cross-encoder can re-score the learned re-ranker's top results.

## How a question is answered: the model plans, code computes, the model writes

1. **Plan (LLM).** Every question first goes to Qwen with a planner prompt (`core/research.py`, `PLANNER`): the
   conversation so far, the dataset's own vocabulary (its most common coded diagnoses and medications) and a JSON schema
   with examples. Qwen chooses the intent and writes its own query expansion for each group: synonyms,
   abbreviations, generic and brand names, lay terms, ICD-10 prefixes. With Ollama the planner runs in JSON mode.
   - Intents: `search` (ordinary lookups and follow-ups like "only women" go to the search agent), `list`, `count`,
     `profile`, `compare`, `evidence`, `timeline` (patient histories) and `catalog` (what the dataset covers).
   - Groups can be combined with `and`, `or`, `minus`, limited by sex / age / year, or limited to the previous
     answer ("which of them").
   - The plan is checked: unknown intents and undefined groups are refused, one repair attempt is allowed, and sex /
     age / year limits the question doesn't state are dropped (small models invent them).
   - If the model's plan is still unusable, a rule parser is the fallback; "Details" says which one planned.
2. **Execute (code).** Each group is the visits that name the concept or one of the model's terms in coded diagnoses
   (or an ICD prefix), medication orders, or an affirmed mention in the text (NegEx-style; denials, relatives and
   questions don't count). A knowledge base of drug classes and synonym groups (`DRUG_CLASSES`, `clinical.SYNONYMS`) is
   added to the model's terms. Every number comes from `core/analysis.py` (coded fields only).
3. **Write (LLM).** Qwen writes 2-5 sentences from the computed results; kept only if every number and citation in it
   appears in the results, otherwise the computed results are shown and "Details" says why.

| Kind of question | Example |
|---|---|
| list / count | "Which diabetic patients are on insulin but not metformin?" |
| profile | "What other conditions are most common among patients with depression?" |
| compare | "Compare patients on a GLP-1 drug with diabetic patients who are not" |
| evidence | "Why were statins changed or stopped across visits?" |
| timeline | "How have patients with hypertension done over time?" "Show the history of the patient in V12" |
| catalog | "What conditions are in this dataset?" |

**Patient history is limited by the export:** 104 visits from 101 patients, so only a few patients have more than one
visit. The timeline says how many, and becomes richer as more visits of the same patients are exported.

## The page

- **Conditions** (top bar): every coded diagnosis in the data with its ICD code and how many visits and patients have
  it, filterable; clicking one asks which patients have it (`GET /catalog`, structured fields only).
- **Timeline** answers draw each patient's visits on a time axis (filled = in the group, hollow = their other visits),
  list the patients followed over time, and chart the group's visits by month.

A research answer adds an **Insights** panel above the visit cards: tiles (visits, patients, % women, median age,
transcripts), bar charts (sex, age bands, top diagnoses, top medications) and, for a comparison, both groups side by
side with the differences in percentage points. Follow-up buttons are generated from the result (e.g. "Which of them
have insulin?", "Compare women and men", "Why was insulin changed or stopped?"). The group the answer is about is
what Export visit IDs and Save to cohort use.

## Cross-encoder

`observer_ltr_ce` (NCBI MedCPT-Cross-Encoder) and `observer_ltr_qrr` (Qwen3-Reranker-0.6B) re-score the learned
re-ranker's top 20: score = (1 - w) x learned probability + w x cross-encoder score. `qwen3rr4b` (the 4B model) is
available for GPU runs. Whether it helps, and with what weight, is decided on dev, then test once:

```
python eval/cross_encoder_eval.py                 # or: python scripts/gpu_suite.py --only cross_encoder
```

If it wins on dev, run the service with `OBSERVER_SYSTEM=observer_ltr_ce` (set the chosen `ce_weight` in
`core/retrieval.py` SYSTEMS). Until measured, the default stays `observer_ltr`.

## Files

`core/analysis.py` (profiles, comparisons, set logic), `core/lc_agent.py` (`research_tools`, `RESEARCH_PROMPT`,
`RESEARCH_CUES`), `core/retrieval.py` (`blend_cross_encoder`, `CROSS_ENCODERS`), `eval/cross_encoder_eval.py`,
`app/index.html` (`insightsHtml`), `tests/test_research.py`.
