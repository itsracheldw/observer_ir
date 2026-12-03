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
     `profile`, `compare`, `evidence` and `catalog` (what the dataset covers).
   - Groups can be combined with `and`, `or`, `minus`, limited by sex / age / year, or limited to the previous
     answer ("which of them").
   - **Follow-ups about the previous answer.** "What other drugs are these patients using?" or "why did they stop
     it?" are about the previous answer's group, called `P`: the model can set `"previous": true`, and a clear
     back-reference ("these", "those", "of them") keeps every new group inside `P` even when the model plans a fresh
     group. "What are they on?" after a research answer profiles the whole group, not only the cards shown.
   - **Filter follow-ups** ("only women", "over 60", "in 2024", "what about men?", "any sex") after a research answer
     filter that answer's group, merged like search refinements: a new sex or age limit replaces the earlier one, and
     "any sex" removes it.
   - A group the model writes as "not X" is turned into X, so the `minus` op isn't applied twice.
   - **Abbreviations:** the abbreviations in the question are looked up in a public inventory (below), and their
     possible senses go into the prompt; the model picks the one that fits ("DM" in a diabetes question).
   - The plan is checked: unknown intents and undefined groups are refused, one repair attempt is allowed, and sex /
     age / year limits the question doesn't state are dropped (small models invent them).
   - If the model's plan is still unusable, a rule parser is the fallback; "Details" says which one planned.
2. **Execute (code).** Each group is the visits that name the concept or one of the model's terms in coded diagnoses
   (or an ICD prefix), medication orders, or a mention in the text. When the model names a drug class (it is asked to
   include the FDA class name, e.g. "HMG-CoA Reductase Inhibitor"), the class's drugs and every drug's brand names are
   added from RxNorm. Every number comes from `core/analysis.py` (coded fields only).
   - **The model reads text-only mentions (structured output).** A visit that is in a group only because its text
     names the concept (no order, no coded diagnosis) is shown to the model as a short passage, and the model labels it
     with one fixed status: `current`, `past`, `negated`, `family`, `hypothetical` or `unrelated`, plus a reason of
     a few words (`TAG_PROMPT`, JSON). Labels outside the set are ignored. Visits whose label doesn't fit the question
     are removed (a question about denials keeps `negated` ones). The NegEx-style rule still runs first, and decides
     for any visit the model didn't label. Cards and evidence passages show the label as one chip ("Current · model")
     instead of rule counts; "Details" lists which visits the labels removed. Off in the `fast` preset.
3. **Write (LLM).** Qwen writes 2-5 sentences from the computed results; kept only if every number and citation in it
   appears in the results, otherwise the computed results are shown and "Details" says why.

| Kind of question | Example |
|---|---|
| list / count | "Which diabetic patients are on insulin but not metformin?" |
| profile | "What other conditions are most common among patients with depression?" |
| compare | "Compare patients on a GLP-1 drug with diabetic patients who are not" |
| evidence | "Why were statins changed or stopped across visits?" |
| catalog | "What conditions are in this dataset?" |

## Vocabularies from public sources (not hand-written)

`python scripts/update_vocab.py` downloads them into `data/vocab/` (git-ignored; `OBSERVER_VOCAB_DIR` to put them
elsewhere, e.g. on the Penn Drive in Colab). Rerun it to refresh, e.g. monthly.

| File | Source | Used for |
|---|---|---|
| `drug_classes.json` | NLM RxClass: FDA Established Pharmacologic Classes and their ingredients | the drugs of a class the model names |
| `brands.json` | NLM RxNorm: brand names of each ingredient | brand names in notes and transcripts ("Lipitor") |
| `abbreviations.json` | Medical Abbreviation and Acronym Meta-Inventory (Grossman Liu et al., 2021) | senses offered to the planner |

Only public class and concept IDs are sent to NLM, never anything from the visits. Without the files nothing is added
and the small built-in list in `core/research.py` (`DRUG_CLASSES`) is the fallback. `/health` and "Details" say
which is in use.

## Tracing

Optional Langfuse or LangSmith tracing of every model call, with inputs and outputs hidden by default: see
`docs/TRACING.md`.

## The page

- **Conditions** (top bar): every coded diagnosis in the data with its ICD code and how many visits and patients have
  it, filterable; clicking one asks which patients have it (`GET /catalog`, structured fields only).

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

`core/research.py` (planner, `validate_plan`, `run`, `Kit`, `tag_mentions`), `core/analysis.py` (profiles,
comparisons, set logic), `core/knowledge.py` and `scripts/update_vocab.py` (vocabularies), `core/tracing.py`,
`core/lc_agent.py` (`_research_turn`), `core/retrieval.py` (`blend_cross_encoder`, `CROSS_ENCODERS`),
`eval/cross_encoder_eval.py`, `app/index.html` (`insightsHtml`, `tagHtml`), `tests/test_research.py`.
