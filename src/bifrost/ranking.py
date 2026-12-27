"""Pick the k best books, settling ties the same way everywhere."""

import numpy as np

# How many books to look at for a first cut-off. Any number gives the same answer.
HEAD = 4_096


def _cut_offs(scores: np.ndarray, k: int) -> np.ndarray:
    """Return a score for each row that none of its k best books can be below."""
    # The k-th best of the first books is one: k books already reach it. The first
    # books are the most read, so it's usually high and leaves few books to sort.
    head = scores[:, : max(HEAD, k)]
    kth = max(head.shape[1] - k, 0)
    return np.partition(head, kth, axis=1)[:, kth]


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Return each row's k best books, best first, with -1 where none are left.

    Equal scores go to the lower book number, which is the more-read book.
    """
    # The largest value of a row is NaN if any value in it is.
    if np.isnan(scores.max(axis=1)).any():
        raise ValueError("the model returned NaN scores")
    # All rows are handled at once: a Python loop would keep the threads waiting.
    enough = (scores >= _cut_offs(scores, k)[:, None]) & (scores > -np.inf)
    rows, books = np.nonzero(enough)
    # Sort by row, then best score first. nonzero lists the books in order and lexsort
    # keeps equal scores as they were, so ties stay sorted by book number.
    order = np.lexsort((-scores[rows, books], rows))
    rows, books = rows[order], books[order]
    # Count 0, 1, 2... within each row, and keep the first k.
    first = np.searchsorted(rows, np.arange(len(scores)))
    place = np.arange(len(rows)) - first[rows]
    keep = place < k
    best = np.full((len(scores), k), -1, dtype=np.int32)
    best[rows[keep], place[keep]] = books[keep]
    return best
