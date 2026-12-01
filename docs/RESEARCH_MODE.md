# Research mode (branch `advanced-agent`)

Questions that one search can't answer: comparisons, co-occurrence, "A but not B", patterns and reasons across visits.
The Qwen agent works with **groups of visits** (S1, S2, ...) and asks deterministic code for every number, so it never
does arithmetic itself. A cross-encoder can re-score the learned re-ranker's top results.

## What the agent can do now

| Tool | What it does | Example question it serves |
|---|---|---|
| `search_visits`, `get_visit` | As before: one page of visits; one visit in full | "Which patients are on blood thinners?" |
| `find_cohort(query, sex?, age_min?, age_max?)` | Every visit that mentions a concept (as a current or past fact, or in its coded diagnoses / medication orders) becomes group S1, S2, ... | "patients with type 2 diabetes" |
| `combine_cohorts(first, second, and/or/minus)` | Set logic on groups | "diabetic patients **not** on metformin" |
| `profile_cohort(group)` | Sex, age bands, years, transcripts, most common coded diagnoses and medications | "What do patients with heart failure have in common?" |
| `compare_cohorts(a, b)` | Both profiles plus the diagnoses / medications whose share differs most | "Compare women and men with hypertension" |
| `cohort_evidence(group, question)` | The passage from each visit (up to 8) that bears on a question | "Why was metformin stopped across visits?" |

Example research questions:
- "Compare patients on a GLP-1 drug with diabetic patients who are not: how do their diagnoses differ?"
- "What other conditions are most common among patients with depression?"
- "Among patients with hypertension, which are not on any blood-pressure medication?"
- "Why were statins changed or stopped across visits?"
- "Profile the patients who denied chest pain."

**Guardrails kept:** filters the model sets on a group are dropped unless the researcher's own message states them
(sex words, age numbers); groups hold visit IDs only; numbers come from `core/analysis.py` (coded fields only, no note
text) and are labeled "counts among the visits found in this export, not rates in a population"; answers must cite
groups `[S1]` or visits `[V12]` that exist, otherwise the tool's own numbers are shown; identifiers are redacted;
the agent has no web access. `OBSERVER_AGENT_CONTEXT=basic` (or `fast`) turns research mode off.

## The page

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
