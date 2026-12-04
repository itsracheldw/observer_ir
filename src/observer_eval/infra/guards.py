"""Input-length guard (masterplan 3.5): every embedding and cross-encoder call checks its tokenized length and
stops the run if any input would be truncated. Messages hold counts only, never text."""
from __future__ import annotations


class InputTooLong(RuntimeError):
    pass


class InputError(RuntimeError):
    """A missing file or column. Messages name files and columns only."""


def check_lengths(lengths, limit: int, what: str) -> None:
    lengths = list(lengths)
    over = [n for n in lengths if n > limit]
    if over:
        raise InputTooLong(f"{what}: {len(over)} of {len(lengths)} inputs over {limit} tokens "
                           f"(longest {max(over)}); nothing is truncated, so the run stops")
