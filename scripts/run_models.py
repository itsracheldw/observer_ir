"""Run the retrieval models (protocol section 7, steps 9, 10 and 12). See pipeline/run.py.

    python scripts/run_models.py                      # S1-S5 on the 200 queries and the red-team queries
    python scripts/run_models.py --models S1,S2       # only these (dependencies are added: S4 needs S1 and S3)
    python scripts/run_models.py --models S5          # S5 alone; resumes from cached query scores if stopped
    python scripts/run_models.py --first 5            # smoke test on the first 5 queries

Reads no labels. Writes results/runs/*.run (git-ignored), results/timing/timing.csv and results/manifest.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.run import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
