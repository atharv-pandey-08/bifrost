"""Pick the k best books, settling ties the same way everywhere."""

import numpy as np


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Return each row's k best books, best first, with -1 where none are left.

    Equal scores go to the lower book number, which is the more-read book.
    """
    kth = max(scores.shape[1] - k, 0)
    top = np.partition(scores, kth, axis=1)[:, kth:]
    # NaN sorts last, so any NaN in a row ends up in this top slice.
    if np.isnan(top).any():
        raise ValueError("the model returned NaN scores")
    best = np.full((len(scores), k), -1, dtype=np.int32)
    for row, lowest in enumerate(top[:, 0]):
        s = scores[row]
        # Take everything tied with the k-th score, then let a stable sort settle
        # ties by book number. partition alone would leave them in arbitrary order.
        books = np.flatnonzero((s >= lowest) & (s > -np.inf))
        books = books[np.argsort(-s[books], kind="stable")[:k]]
        best[row, : len(books)] = books
    return best
