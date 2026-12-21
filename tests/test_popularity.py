"""Tests for the popularity baseline."""

import numpy as np
from scipy import sparse

from bifrost.models.popularity import Popularity

# Three readers and four books, read by 3, 1, 2 and 0 people.
TRAIN = sparse.csr_array(
    np.array([[1, 1, 1, 0], [1, 0, 1, 0], [1, 0, 0, 0]], dtype=np.float32)
)


def test_scores_are_reader_counts_and_the_same_for_everyone() -> None:
    scores = Popularity().fit(TRAIN).score(TRAIN[[0, 2]])
    assert scores.tolist() == [[3, 1, 2, -np.inf], [3, 1, 2, -np.inf]]


def test_each_call_returns_its_own_scores() -> None:
    # The evaluator overwrites scores of books already read. That must not stick.
    model = Popularity().fit(TRAIN)
    model.score(TRAIN)[:] = 0
    assert model.score(TRAIN)[0].tolist() == [3, 1, 2, -np.inf]
