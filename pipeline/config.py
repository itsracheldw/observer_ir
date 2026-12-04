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
LABELS_CSV = Path(os.getenv("OBSERVER_LABELS_CSV") or ROOT / "data" / "labels" / "query_visit_labels_f.csv")
RUNS_DIR = Path(os.getenv("OBSERVER_RUNS_DIR") or ROOT / "results" / "runs")   # git-ignored: runs, caches, timings
CACHE_DIR = RUNS_DIR / "cache"
REPORTS_DIR = Path(os.getenv("OBSERVER_REPORTS_DIR") or ROOT / "results")      # IDs and numbers only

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
# Hugging Face commit hashes. None = the latest commit, which is resolved and recorded with every run; fill these in
# before the tag so every later run uses the same weights.
MODEL_REVISIONS = {EMBED_MODEL: None, RERANK_MODEL: None, MEDCPT_MODEL: None}
EMBED_BATCH = 16
RERANK_BATCH = 16

MAIN_MODELS = ("S1", "S2", "S3", "S4", "S5")
APPENDIX_MODELS = ("S2a", "S2b", "S4b", "S5b")

# ---- evaluation (section 4) ----
CUTOFF = 10
BOOTSTRAP_RESAMPLES = 10_000
PERMUTATIONS = 10_000
RANDOM_BASELINE_SHUFFLES = 1_000
ALPHA = 0.05
TIE_SHARE_TRIGGER = 0.10                       # section 3.1: ties in the top 10 on more than 10% of queries
COMPARISONS = {"C1": ("S2", "S1"), "C2": ("S3", "S1"), "C3": ("S4", "S1"), "C4": ("S4", "S3"), "C5": ("S5", "S4")}
NEGATION_CATEGORY = "Negation"
WORDINGS = ("clinical", "lay", "long_sentence", "shorthand", "misspelling")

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
