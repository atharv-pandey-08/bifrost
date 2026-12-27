"""Tests for bifrost.eval.evaluate: ranking, the no-repeats rule and the slices."""

import numpy as np
import pytest
from scipy import sparse

from bifrost.dataset import Dataset, discovery
from bifrost.eval.evaluate import evaluate, recommend, slices


class Fixed:
    """A model that gives every reader the same hand-written scores."""

    name = "Fixed"

    def __init__(self, scores: list[float]) -> None:
        self.scores = np.array(scores, dtype=np.float32)

    def fit(self, train: sparse.csr_array) -> "Fixed":
        return self

    def score(self, shelves: sparse.csr_array) -> np.ndarray:
        return np.tile(self.scores, (shelves.shape[0], 1))


def _matrix(rows: list[list[int]]) -> sparse.csr_array:
    return sparse.csr_array(np.array(rows, dtype=np.float32))


def _data(
    train: list[list[int]],
    held_out: list[int],
    readers: list[int],
    series: list[list[int]] | None = None,
) -> Dataset:
    n = len(held_out)
    return Dataset(
        work_ids=np.array([str(i) for i in range(len(readers))]),
        readers=np.array(readers),
        train=_matrix(train),
        series=_matrix(series or [[0]] * len(readers)),
        users=np.arange(n),
        held_out=np.array(held_out),
        clean=np.arange(n) % 2 == 0,
    )


def test_books_already_read_are_never_recommended() -> None:
    # Book 0 scores best, but reader 0 has read it, so their list starts at book 1.
    data = _data([[1, 0, 0], [0, 1, 0]], held_out=[1, 0], readers=[1, 1, 0])
    result = evaluate(Fixed([3, 2, 1]), data, k=2)
    assert result.ranks.tolist() == [1, 1]


def test_coverage_and_popularity_of_a_known_list() -> None:
    data = _data([[1, 0, 0, 0], [0, 1, 0, 0]], held_out=[1, 0], readers=[9, 5, 1, 0])
    result = evaluate(Fixed([4, 3, 2, 1]), data, k=1)
    # Reader 0 gets book 1 (5 readers) and reader 1 gets book 0 (9 readers).
    assert result.coverage == pytest.approx(2 / 4)
    assert result.mean_popularity == pytest.approx(7.0)


def test_batches_and_threads_do_not_change_the_result() -> None:
    rng = np.random.default_rng(1)
    train = (rng.random((50, 40)) < 0.2).astype(int)
    held_out = [int(np.flatnonzero(row == 0)[0]) for row in train]
    data = _data(train.tolist(), held_out, readers=train.sum(axis=0).tolist())
    model = Fixed(rng.integers(0, 5, 40).tolist())
    one = evaluate(model, data, k=5, batch=50, workers=1)
    many = evaluate(model, data, k=5, batch=7, workers=4)
    assert one.ranks.tolist() == many.ranks.tolist()
    assert (one.coverage, one.mean_popularity) == (many.coverage, many.mean_popularity)


def test_slices_follow_the_training_readers_of_the_held_out_book() -> None:
    readers = [20_000, 5_000, 500, 50, 10, 2]
    data = _data([[0] * 6] * 6, held_out=[0, 1, 2, 3, 4, 5], readers=readers)
    masks = slices(data)
    assert masks["All readers"].all()
    assert masks["Clean slice"].tolist() == data.clean.tolist()
    assert np.flatnonzero(masks["Cold (under 20)"]).tolist() == [4, 5]
    assert np.flatnonzero(masks["10,000+"]).tolist() == [0]
    assert np.flatnonzero(masks["0–4"]).tolist() == [5]
    groups = [m for name, m in masks.items() if name[0].isdigit()]
    assert np.sum(groups, axis=0).tolist() == [1] * 6  # each reader is in one group


# Books 0 and 1 are one series, books 1 and 2 another, and book 3 stands alone.
SERIES = [[1, 0], [1, 1], [0, 1], [0, 0]]


def test_books_from_started_series_can_be_left_out() -> None:
    # The shelf holds book 0. That starts the first series, so book 1 goes too, but
    # not book 2: sharing a series with book 1 isn't the same as having read it.
    shelf = _matrix([[1, 0, 0, 0]])
    model = Fixed([4, 3, 2, 1])
    assert recommend(model, shelf, 3).tolist() == [[1, 2, 3]]
    assert recommend(model, shelf, 3, _matrix(SERIES)).tolist() == [[2, 3, -1]]


def test_discovery_scores_only_new_books_and_skips_started_series() -> None:
    # Both readers have book 0. Reader 0's held-out book 1 continues its series.
    data = _data([[1, 0, 0, 0]] * 2, [1, 3], readers=[2, 9, 5, 1], series=SERIES)
    model = Fixed([4, 3, 2, 1])
    assert evaluate(model, data, k=3).ranks.tolist() == [1, 3]
    # Without book 1 in the way, book 3 moves up from third to second.
    assert evaluate(model, discovery(data), k=3).ranks.tolist() == [2]


def test_only_the_standard_test_splits_readers_by_started_series() -> None:
    data = _data([[1, 0, 0, 0]] * 2, [1, 3], readers=[2, 9, 5, 1], series=SERIES)
    masks = slices(data)
    assert masks["In a started series"].tolist() == [True, False]
    assert masks["Outside them"].tolist() == [False, True]
    assert "In a started series" not in slices(discovery(data))
