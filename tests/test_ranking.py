"""Tests for bifrost.ranking: the best k books, with ties settled the same way."""

import numpy as np
import pytest

from bifrost import ranking
from bifrost.ranking import top_k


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


@pytest.mark.parametrize("head", [1, 7, 79, 80])
def test_the_first_cut_off_never_changes_the_answer(
    head: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(1)
    scores = rng.integers(0, 30, size=(100, 80)).astype(np.float32)
    scores[:, :40] -= 20  # the best books are often outside the first ones
    scores[scores <= 0] = -np.inf
    expected = top_k(scores, 5).tolist()
    monkeypatch.setattr(ranking, "HEAD", head)
    assert top_k(scores, 5).tolist() == expected


def test_top_k_rejects_scores_that_are_not_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores = np.array([[1, np.nan, 3, 2]], dtype=np.float32)
    with pytest.raises(ValueError, match="NaN"):
        top_k(scores, 2)
    monkeypatch.setattr(ranking, "HEAD", 1)  # also when it isn't in the first books
    with pytest.raises(ValueError, match="NaN"):
        top_k(scores[:, ::-1], 1)
