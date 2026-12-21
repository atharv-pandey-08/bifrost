"""Baseline: recommend the most-read books to everyone."""

from typing import Self

import numpy as np
from scipy import sparse


class Popularity:
    name = "Popularity"

    def fit(self, train: sparse.csr_array) -> Self:
        counts = np.asarray(train.sum(axis=0), dtype=np.float32)
        # A book nobody has read has no popularity to go on.
        self.scores = np.where(counts > 0, counts, -np.inf).astype(np.float32)
        return self

    def score(self, shelves: sparse.csr_array) -> np.ndarray:
        return np.tile(self.scores, (shelves.shape[0], 1))
