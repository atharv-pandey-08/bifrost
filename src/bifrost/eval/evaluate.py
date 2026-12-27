"""Score a model: rank the whole catalogue for each reader and find the held-out book.

The rules live here, not in the models, so every model is treated the same: books
already read are removed, series already started are removed in the discovery test, and
equal scores go to the book with more readers.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from bifrost.buckets import COLD_BELOW, LABELS, bucket_of
from bifrost.dataset import Dataset, continues_series, in_started_series
from bifrost.eval.metrics import coverage, find_ranks, mean_popularity
from bifrost.models.base import Recommender
from bifrost.ranking import top_k

TOP_K = 20
# Readers scored at once. 256 x 118,717 scores take about 120 MB per thread.
BATCH = 256


@dataclass(frozen=True)
class Evaluation:
    model: str
    ranks: np.ndarray  # where each reader's held-out book landed; 0 means missed
    coverage: float
    mean_popularity: float


def recommend(
    model: Recommender,
    shelves: sparse.csr_array,
    k: int,
    skip_series: sparse.csr_array | None = None,
) -> np.ndarray:
    """Return the top k books for each shelf, leaving out the books already on it.

    Given a book-by-series matrix, leave out every series the shelf has started too.
    """
    scores = model.score(shelves)
    scores[shelves.nonzero()] = -np.inf
    if skip_series is not None:
        scores[in_started_series(shelves, skip_series).nonzero()] = -np.inf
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
    skip = data.series if data.skip_started else None

    def lists(users: np.ndarray) -> np.ndarray:
        return recommend(model, data.train[users], k, skip)

    # Threads help because numpy and scipy release Python's lock while they compute.
    with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
        recommended = np.concatenate(list(pool.map(lists, parts)))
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
    masks = {"All readers": np.ones(len(readers), dtype=bool)}
    if not data.skip_started:  # the discovery test has no such books to compare
        started = continues_series(data)
        masks |= {"In a started series": started, "Outside them": ~started}
    masks |= {
        "Clean slice": data.clean,
        f"Cold (under {COLD_BELOW})": readers < COLD_BELOW,
    }
    return masks | {label: group == i for i, label in enumerate(LABELS)}
