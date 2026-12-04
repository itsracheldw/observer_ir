"""Every fixed setting of the study, in one place (docs/EVAL_PROTOCOL.md, sections 2-4).

Nothing here is tuned on the labels. Changing a value after the `eval-protocol-v1` tag is a deviation and goes in the
protocol's deviations log (section 8).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = Path(os.getenv("OBSERVER_TABLES_DIR") or ROOT / "data" / "Tables")
TRANSCRIPTS_DIR = Path(os.getenv("OBSERVER_TRANSCRIPTS_DIR") or ROOT / "data" / "Transcripts")
QUERIES_CSV = ROOT / "data" / "queries_original.csv"
LABELS_CSV = Path(os.getenv("OBSERVER_LABELS_CSV") or ROOT / "data" / "labels" / "query_visit_labels.csv")
RUNS_DIR = Path(os.getenv("OBSERVER_RUNS_DIR") or ROOT / "results" / "runs")   # git-ignored: runs, caches, timings
CACHE_DIR = RUNS_DIR / "cache"
REPORTS_DIR = Path(os.getenv("OBSERVER_REPORTS_DIR") or ROOT / "results")      # IDs and numbers only
CHECKS_DIR = REPORTS_DIR / "checks"            # pre-run checks (docs/OUTPUTS.md section 2)
LABEL_REPORTS_DIR = REPORTS_DIR / "labels"     # label profile and repeat agreement (docs/OUTPUTS.md section 3)
# The labeling notebook's token logs (protocol 2.3, 4.5), downloaded next to the label file: token counts only
LABEL_USAGE_JSON = ROOT / "data" / "labels" / "llm_label_usage.json"
LABEL_USAGE_REPEAT_JSON = ROOT / "data" / "labels" / "llm_label_usage_repeat.json"
RED_TEAM_CSV = ROOT / "data" / "red_team_queries.csv"   # protocol 4.6: written and committed before the tag

SEED = 5980                                    # section 3.5: everywhere

# ---- corpus (section 2.1) ----
N_VISITS = 104
EXCLUDED_TABLES = {"audit_logs.csv", "observation.csv"}
LOOKUP_TABLES = {"concept.csv"}                # names only, never a passage
JOINED_TABLES = {"person.csv": "person_id", "provider.csv": "provider_id"}   # joined through visit_occurrence
LABS_TABLE = "labs.csv"
NOTE_TABLE = "note.csv"
SURVEY_TABLES = ("patient_survey.csv", "provider_survey.csv")
LAB_DAYS_BEFORE = 365
LAB_DAYS_AFTER = 30
LAB_TEST_KEY = ("procedure_name", "comp_result_name")   # "procedure + component", as the labeling notebook keys it
LAB_DROP_COLUMNS = ("person_display_id",)               # dropped by the labeling notebook (not part of the export)
# bare ID numbers: arbitrary keys with no meaning, the only columns left out of the text; *_concept_id too
BARE_ID_COLUMNS = {"id", "person_id", "provider_id", "visit_occurrence_id", "procedure_id", "order_proc_deid"}
TRANSCRIPT_COLUMNS = ("Timestamp", "Speaker", "Transcript", "Affect", "Proficiency")

# ---- passages (section 3.1) ----
PASSAGE_WORDS = 250
PASSAGE_OVERLAP = 50
# Token check: under each cross-encoder's tokenizer (S5's and S5b's), its prompt + task text + longest query + the
# passage must fit this many tokens; a passage over either is split for every model (pipeline/passages.py). 512 is the
# smallest cross-encoder input in the study (MedCPT, S5b), so every model, appendix included, reads whole passages.
PASSAGE_TOKEN_LIMIT = 512

# ---- models (section 3.2) ----
BM25_K1 = 1.2
BM25_B = 0.75
RRF_K = 60
EXPANSION_WEIGHT = 0.5                         # S2: each expansion term; an abbreviation's n senses get 0.5 / n each
TASK_TEXT = "Given a researcher's question, retrieve clinic visit notes that answer it"
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"
MEDCPT_MODEL = "ncbi/MedCPT-Cross-Encoder"
# Hugging Face commit hashes, pinned 2026-12-04 so every run uses the same weights (protocol 3.5).
MODEL_REVISIONS = {
    EMBED_MODEL: "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",    # last modified 2026-04-20
    RERANK_MODEL: "e61197ed45024b0ed8a2d74b80b4d909f1255473",   # last modified 2026-04-16
    MEDCPT_MODEL: "71caf65d4927987813984f54c284405a13fcca49",   # last modified 2023-12-03
}
EMBED_BATCH = 16
# Qwen3-Reranker's own input limit (its model card scores with max_length 8192): S5 never truncates below it, and
# the 512-word sensitivity run checks passages against it (protocol 4.4)
QWEN_RERANK_MAX_TOKENS = 8192
# Cross-encoder batch: 4 is fastest on the M4 (16 GB); 16 halves the speed there. A larger GPU (e.g. Colab) can use
# more: set OBSERVER_RERANK_BATCH. Batch size changes speed only, not scores.
RERANK_BATCH = int(os.getenv("OBSERVER_RERANK_BATCH") or 4)

MAIN_MODELS = ("S1", "S2", "S3", "S4", "S5")
APPENDIX_MODELS = ("S2a", "S2b", "S4b", "S5b")

# ---- labeling (section 2.3) ----
# Claude Opus 5.5's context window, from Anthropic's model page (the Databricks model page refers to it), accessed
# 2026-12-04.
LABELING_CONTEXT_LIMIT = 1_000_000              # tokens (protocol 2.3, input-size check)
# Labeling cost (protocol 4.5). Penn's endpoint is billed in DBUs: the Databricks model-serving page lists these per
# million tokens (accessed 2026-12-04). USD = DBUs x the USD price per DBU: Databricks' public pay-per-token LLM
# serving price (pricing page, accessed 2026-12-04), i.e. 6 USD input and 30 USD output per million tokens. Penn's
# contract may be discounted; replace the rate if the lab gives its own.
LABELING_DBU_PER_MTOK_INPUT = 57.14285714
LABELING_DBU_PER_MTOK_OUTPUT = 285.7142857
LABELING_USD_PER_DBU = 0.105                    # Databricks public pay-per-token price per DBU
LABELING_PRICE_INPUT_PER_MTOK = 4.0             # reference only: Anthropic list price, USD per million input tokens
LABELING_PRICE_OUTPUT_PER_MTOK = 20.0           # reference only: USD per million output tokens
LABELING_PRICE_SOURCE = ("Databricks model-serving page, DBUs per 1M tokens, x Databricks' public pay-per-token "
                         "price of 0.105 USD per DBU (pricing page); both accessed 2026-12-04")

# ---- evaluation (section 4) ----
METRICS = ("AP", "nDCG@10", "R-prec", "P@10", "R@10", "R@50", "RR")   # names used in every output file
PRIMARY_METRIC = "AP"                          # section 4.1
CUTOFF = 10
BOOTSTRAP_RESAMPLES = 10_000
PERMUTATIONS = 10_000
RANDOM_BASELINE_SHUFFLES = 1_000
ALPHA = 0.05
TIE_SHARE_TRIGGER = 0.10                       # section 3.1: ties in the top 10 on more than 10% of queries
COMPARISONS = {"C1": ("S2", "S1"), "C2": ("S3", "S1"), "C3": ("S4", "S1"), "C4": ("S4", "S3"), "C5": ("S5", "S4")}
NEGATION_CATEGORY = "Negation"
WORDINGS = ("clinical", "lay", "long_sentence", "shorthand", "misspelling")
# section 1.4: question types in the prediction rules, by topic-ID prefix. Checked against the query file's
# `category` column on 2026-12-04: NEG = Negation, ABB = Abbreviations and shorthand, LNL = Long or ambiguous
# natural language, INF = Inferential (reasoning within a record)
PREDICTION_TYPES = {"negation": "NEG", "abbreviation": "ABB", "long_ambiguous": "LNL", "inferential": "INF"}
INF05_TOPIC = "INF05"

# ---- supervised re-ranker (section 3.3) ----
RERANKER_FOLDS = 5
RERANKER_C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def show(path):
    """A path for printing: relative to the repo when inside it."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)
