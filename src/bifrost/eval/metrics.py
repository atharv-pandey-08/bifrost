"""Ranking metrics for a top-k list and one held-out book per reader.

Books are integers. A slot the model could not fill is -1. Per-reader values are
kept, not just averages, so results can be sliced and bootstrapped afterwards.
"""

from dataclasses import dataclass

import numpy as np

# The rank given to a reader whose held-out book is not in their list.
MISSED = 0


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float  # 2.5th percentile of the bootstrap means
    high: float  # 97.5th percentile


def find_ranks(recommended: np.ndarray, held_out: np.ndarray) -> np.ndarray:
    """Return where each held-out book sits in its reader's list (1 is first)."""
    hits = recommended == held_out[:, None]
    # argmax gives the first True, but also 0 when there is none, so check any() too.
    return np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, MISSED)


def recall(ranks: np.ndarray) -> np.ndarray:
    """1 for a reader whose held-out book is in the list, otherwise 0."""
    return (ranks != MISSED).astype(float)


def ndcg(ranks: np.ndarray) -> np.ndarray:
    """1 / log2(rank + 1), or 0 for a miss.

    With one right book, the best possible DCG is 1, so NDCG is just the DCG.
    """
    # Misses would divide by log2(1) = 0, so give them a safe rank and mask them out.
    safe = np.where(ranks == MISSED, 1, ranks)
    return np.where(ranks == MISSED, 0.0, 1.0 / np.log2(safe + 1))


def coverage(recommended: np.ndarray, n_books: int) -> float:
    """Share of the catalogue that was recommended to at least one reader."""
    books = np.unique(recommended)
    return float((books >= 0).sum() / n_books)


def mean_popularity(recommended: np.ndarray, readers: np.ndarray) -> float:
    """Average number of training readers over all recommended books."""
    return float(readers[recommended[recommended >= 0]].mean())


def bootstrap_mean(values: np.ndarray, n_boot: int = 1_000, seed: int = 0) -> Interval:
    """Mean of per-reader values with a 95% bootstrap interval over readers.

    To compare two models, pass the per-reader differences between them.
    """
    if values.size == 0:
        return Interval(np.nan, np.nan, np.nan)
    # One held-out book means few distinct values (rank 1-20 or a miss). Resampling
    # readers is then the same as redrawing how many readers have each value, which
    # is a multinomial draw. It is exact, and far faster than picking readers.
    distinct, counts = np.unique(values, return_counts=True)
    draws = np.random.default_rng(seed).multinomial(
        values.size, counts / values.size, size=n_boot
    )
    low, high = np.percentile(draws @ distinct / values.size, [2.5, 97.5])
    return Interval(float(values.mean()), float(low), float(high))
