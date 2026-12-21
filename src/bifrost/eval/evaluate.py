"""Score a model: rank the whole catalogue for each reader and find the held-out book.

The rules live here, not in the models, so every model is treated the same: books
already read are removed, and equal scores go to the book with more readers.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from bifrost.buckets import COLD_BELOW, LABELS, bucket_of
from bifrost.dataset import Dataset
from bifrost.eval.metrics import coverage, find_ranks, mean_popularity
from bifrost.models.base import Recommender

TOP_K = 20
# Readers scored at once. 256 x 118,717 scores take about 120 MB per thread.
BATCH = 256


@dataclass(frozen=True)
class Evaluation:
    model: str
    ranks: np.ndarray  # where each reader's held-out book landed; 0 means missed
    coverage: float
    mean_popularity: float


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


def recommend(model: Recommender, shelves: sparse.csr_array, k: int) -> np.ndarray:
    """Return the top k books for each shelf, leaving out the books already on it."""
    scores = model.score(shelves)
    scores[shelves.nonzero()] = -np.inf
    return top_k(scores, k)


def evaluate(
    model: Recommender,
    data: Dataset,
    k: int = TOP_K,
    batch: int = BATCH,
    workers: int | None = None,
) -> Evaluation:
    """Recommend k books to every evaluated reader and score the result."""
    parts = [data.users[i : i + batch] for i in range(0, len(data.users), batch)]
    # Threads help because numpy and scipy release Python's lock while they compute.
    with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
        lists = pool.map(lambda users: recommend(model, data.train[users], k), parts)
        recommended = np.concatenate(list(lists))
    return Evaluation(
        model=model.name,
        ranks=find_ranks(recommended, data.held_out),
        coverage=coverage(recommended, len(data.work_ids)),
        mean_popularity=mean_popularity(recommended, data.readers),
    )


def slices(data: Dataset) -> dict[str, np.ndarray]:
    """Name each slice of readers and mark who is in it."""
    readers = data.readers[data.held_out]
    group = bucket_of(readers)
    return {
        "All readers": np.ones(len(readers), dtype=bool),
        "Clean slice": data.clean,
        f"Cold (under {COLD_BELOW})": readers < COLD_BELOW,
        **{label: group == i for i, label in enumerate(LABELS)},
    }
