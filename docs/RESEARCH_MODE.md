# Research mode (branch `advanced-agent`)

Questions that one search can't answer: comparisons, co-occurrence, "A but not B", patterns and reasons across visits.
The Qwen agent works with **groups of visits** (S1, S2, ...) and asks deterministic code for every number, so it never
does arithmetic itself. A cross-encoder can re-score the learned re-ranker's top results.

## How a research question is answered: plan -> execute -> write

The first version let Qwen 2.5 7B drive five extra tools. On the real data it didn't: it ran one plain search for
"Compare patients on a GLP-1 drug with diabetic patients who are not" and looped on "Why were statins changed or
stopped" until the step limit. So research questions now go through `core/research.py`:

1. **Plan.** Rules read the common question shapes; only if none matches is the model asked for the same plan as one
   JSON object, which is validated. No plan: the question is answered as an ordinary search.

   | Kind | Example | What runs |
   |---|---|---|
   | compare | "Compare patients with diabetes and patients with hypertension" | S1 = A, S2 = B, compare |
   | compare_rest | "Compare patients on a GLP-1 drug with diabetic patients who are not" | S1 = A, S3 = B minus A, compare S1 with S3 |
   | sexes | "Compare women and men with hypertension" | S1 = A women, S2 = A men, compare |
   | exclude | "Among patients with hypertension, which are not on any blood pressure medication?" | S3 = A minus B, profile |
   | both | "Among patients with diabetes, which are on a statin?" | S3 = A and B, profile |
   | profile | "What other conditions are most common among patients with depression?" | S1 = A, profile |
   | evidence | "Why were statins changed or stopped across visits?" | S1 = A, passages that state a change or reason, profile |

2. **Execute.** Code builds the groups and computes every number (`core/analysis.py`, coded fields only).
   - Drug classes (GLP-1 drug, blood pressure medication, statin, blood thinner, SSRI, beta blocker, PPI, insulin) match
     the drug names in medication orders and text.
   - Other concepts use the search plus the mention labels and coded diagnoses / medications.
   - "diabetic patients on metformin" becomes diabetes + metformin (visits in both).
3. **Write.** Qwen writes 2-5 sentences from the computed results (one model call). The summary is kept only if
   every number in it appears in the results and every [S#] / [V#] it cites exists; otherwise the computed results
   are shown as the answer, and the reason is in "Details".

The original agent tools still exist (`research_tools`, `OBSERVER_AGENT_CONTEXT` with `research_tools: true`) but are
off by default.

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
