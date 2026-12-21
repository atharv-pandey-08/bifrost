"""Tests for bifrost.eval.evaluate: ranking, the no-repeats rule and the slices."""

import numpy as np
import pytest
from scipy import sparse

from bifrost.dataset import Dataset
from bifrost.eval.evaluate import evaluate, slices, top_k


class Fixed:
    """A model that gives every reader the same hand-written scores."""

    name = "Fixed"

    def __init__(self, scores: list[float]) -> None:
        self.scores = np.array(scores, dtype=np.float32)

    def fit(self, train: sparse.csr_array) -> "Fixed":
        return self

    def score(self, shelves: sparse.csr_array) -> np.ndarray:
        return np.tile(self.scores, (shelves.shape[0], 1))


def _data(train: list[list[int]], held_out: list[int], readers: list[int]) -> Dataset:
    n = len(held_out)
    return Dataset(
        work_ids=np.array([str(i) for i in range(len(readers))]),
        readers=np.array(readers),
        train=sparse.csr_array(np.array(train, dtype=np.float32)),
        users=np.arange(n),
        held_out=np.array(held_out),
        clean=np.arange(n) % 2 == 0,
    )


def test_top_k_puts_the_best_first_and_breaks_ties_by_book_number() -> None:
    scores = np.array([[1, 5, 3, 5, 3]], dtype=np.float32)
    assert top_k(scores, 4).tolist() == [[1, 3, 2, 4]]
    assert top_k(scores, 3).tolist() == [[1, 3, 2]]  # 2 and 4 tie for the last slot


def test_top_k_leaves_slots_empty_when_nothing_is_left() -> None:
    scores = np.array([[-np.inf, 2, -np.inf], [-np.inf] * 3], dtype=np.float32)
    assert top_k(scores, 2).tolist() == [[1, -1], [-1, -1]]
    assert top_k(scores, 5).tolist() == [[1, -1, -1, -1, -1], [-1] * 5]


def test_top_k_matches_a_full_sort_when_scores_are_full_of_ties() -> None:
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 6, size=(200, 80)).astype(np.float32)
    scores[scores == 0] = -np.inf
    for row, got in zip(scores, top_k(scores, 20), strict=True):
        ranked = sorted((-s, book) for book, s in enumerate(row) if s > -np.inf)
        assert got.tolist() == [book for _, book in ranked[:20]]


def test_top_k_rejects_scores_that_are_not_numbers() -> None:
    with pytest.raises(ValueError, match="NaN"):
        top_k(np.array([[1, np.nan, 3, 2]], dtype=np.float32), 2)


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
