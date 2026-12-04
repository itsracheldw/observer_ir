"""The 200 queries and the cleanup every model shares (protocol 2.2, 3.1 step 4).

Cleanup is Unicode normalization (NFKC), removal of invisible and control characters, and lowercasing. Nothing else:
any other rewriting belongs to S2.
"""
import csv
import unicodedata
from dataclasses import dataclass

from pipeline import config


@dataclass(frozen=True)
class Query:
    query_id: str
    topic_id: str
    category: str        # question type
    topic_area: str
    wording: str
    text: str            # after cleanup


def clean(text):
    """NFKC, drop format (Cf) and control (Cc) characters except ordinary whitespace, collapse spaces, lowercase."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(" " if ch in "\t\n\r" else ch for ch in text
                   if ch in "\t\n\r" or unicodedata.category(ch) not in ("Cf", "Cc"))
    return " ".join(text.split()).lower()


def load_queries(path=None):
    with open(path or config.QUERIES_CSV, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return [Query(r["query_id"], r["topic_id"], r["category"], r["topic_area"], r["wording"], clean(r["query"]))
            for r in rows]
