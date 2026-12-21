"""The interface every recommender follows, so all are scored the same way."""

from typing import Protocol, Self

import numpy as np
from scipy import sparse


class Recommender(Protocol):
    """Learns from training shelves, then scores every book for a given shelf.

    A model is only ever given shelves (rows of books read). It never sees which
    books were held out, and the same code can serve a reader it has never met.
    """

    name: str

    def fit(self, train: sparse.csr_array) -> Self:
        """Learn from a user-by-book matrix with 1 where the user read the book."""
        ...

    def score(self, shelves: sparse.csr_array) -> np.ndarray:
        """Return a new array: one row per shelf, one score per book, higher is better.

        Use -inf for a book the model can say nothing about. Books already on the
        shelf may get any score, because the evaluator removes them.
        """
        ...
