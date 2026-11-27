"""Build the search index once, in the foreground, and save its embeddings to the cache, so the service starts in
seconds. Prints where the embedding model runs (GPU or CPU), how many chunks it embeds, progress, time and memory.

    python scripts/warm_index.py                     # cache in data/Tables/.embeddings
    OBSERVER_EMBED_CACHE=/path python scripts/warm_index.py   # e.g. a folder on the Penn Drive in Colab

Why: on Colab the first start of the service embeds every visit chunk with Qwen3-Embedding. Run inside the service it
gives no progress, and a slow or crashed run looks the same as a hung one. Prints IDs and counts only.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OBSERVER_PROGRESS", "1")


def memory():
    """Used / total RAM in GB from /proc/meminfo (Linux; blank elsewhere)."""
    try:
        info = dict(line.split(":", 1) for line in open("/proc/meminfo", encoding="utf-8"))
        total, avail = (int(info[k].split()[0]) / 1e6 for k in ("MemTotal", "MemAvailable"))
        return f"RAM {total - avail:.1f} / {total:.1f} GB"
    except OSError:
        return ""


def main():
    from core.data import load_visits
    from core.retrieval import SYSTEMS, Searcher
    system = os.getenv("OBSERVER_SYSTEM", "observer_ltr")
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        print(f"torch {torch.__version__}; embedding device: {gpu or 'CPU (no CUDA: this will be slow)'}")
    except ImportError:
        print("torch is not installed: pip install -r requirements-dense.txt")
    print("cache folder:", os.getenv("OBSERVER_EMBED_CACHE") or "data/Tables/.embeddings", "|", memory())
    t = time.time()
    visits = load_visits()
    print(f"{len(visits)} visits loaded in {time.time() - t:.0f} s | {memory()}")
    t = time.time()
    s = Searcher(visits, SYSTEMS[system])
    chunks = {m: len(c) for m, c in s.chunks.items()}
    print(f"index for {system} built in {time.time() - t:.0f} s; chunks per method {chunks} | {memory()}")
    t = time.time()
    top = [r["doc_id"] for r in s.search("patients with hypertension", k=5)]
    print(f"test search in {time.time() - t:.1f} s: {top}")
    print("done: the service will now start from the cache")


if __name__ == "__main__":
    main()
