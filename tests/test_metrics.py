"""Tests for bifrost.eval.metrics. Expected values are worked out by hand."""

import math

import numpy as np
import pytest

from bifrost.eval.metrics import (
    bootstrap_mean,
    coverage,
    find_ranks,
    mean_popularity,
    ndcg,
    recall,
)


def test_ranks_start_at_one_and_a_miss_is_zero() -> None:
    recommended = np.array([[7, 8, 9], [7, 8, 9], [7, 8, 9], [7, 8, 9]])
    held_out = np.array([7, 9, 1, 8])
    assert find_ranks(recommended, held_out).tolist() == [1, 3, 0, 2]


def test_empty_slots_never_count_as_a_hit() -> None:
    # -1 marks a slot the model could not fill.
    recommended = np.array([[5, -1, -1], [-1, -1, -1]])
    assert find_ranks(recommended, np.array([5, 0])).tolist() == [1, 0]


def test_recall_and_ndcg_by_hand() -> None:
    ranks = np.array([1, 2, 3, 20, 0])
    assert recall(ranks).tolist() == [1, 1, 1, 1, 0]
    # 1/log2(rank + 1): 1/1, 1/1.585, 1/2, 1/4.392, and 0 for a miss.
    expected = [1.0, 0.63093, 0.5, 0.22767, 0.0]
    assert ndcg(ranks) == pytest.approx(expected, abs=1e-5)


def test_ndcg_matches_the_textbook_formula() -> None:
    # A slow version written from the definition: DCG divided by the best possible DCG.
    def textbook(books: list[int], target: int) -> float:
        gains = [1.0 if b == target else 0.0 for b in books]
        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
        best = 1.0 / math.log2(2)  # the one right book in first place
        return dcg / best

    rng = np.random.default_rng(0)
    lists = np.array([rng.permutation(60)[:20] for _ in range(300)])
    targets = rng.integers(0, 60, size=300)
    slow = [textbook(b.tolist(), t) for b, t in zip(lists, targets, strict=True)]
    assert ndcg(find_ranks(lists, targets)) == pytest.approx(slow)


def test_coverage_counts_distinct_books_once() -> None:
    # Books 0, 1 and 2 of 10 are recommended; the -1 slot is not a book.
    recommended = np.array([[0, 1], [1, 0], [2, -1]])
    assert coverage(recommended, n_books=10) == pytest.approx(0.3)


def test_mean_popularity_ignores_empty_slots() -> None:
    readers = np.array([100, 10, 1])
    recommended = np.array([[0, 1], [1, -1]])
    assert mean_popularity(recommended, readers) == pytest.approx(40.0)  # 120 / 3


def test_bootstrap_of_identical_values_has_no_width() -> None:
    result = bootstrap_mean(np.full(50, 0.25))
    assert (result.mean, result.low, result.high) == pytest.approx((0.25, 0.25, 0.25))


def test_bootstrap_width_matches_theory() -> None:
    # For a 20% hit rate and 10,000 readers, 1.96 * sqrt(0.2 * 0.8 / 10000) = 0.00784.
    hits = np.repeat([1.0, 0.0], [2_000, 8_000])
    result = bootstrap_mean(hits, n_boot=4_000)
    assert result.mean == pytest.approx(0.2)
    assert result.low < 0.2 < result.high
    assert (result.high - result.low) / 2 == pytest.approx(0.00784, rel=0.05)


def test_bootstrap_shortcut_matches_plain_resampling() -> None:
    # The module redraws how many readers land on each value. This redraws the readers.
    rng = np.random.default_rng(1)
    values = ndcg(rng.integers(0, 21, size=400))
    picks = rng.integers(0, 400, size=(20_000, 400))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    result = bootstrap_mean(values, n_boot=20_000)
    assert result.low == pytest.approx(low, abs=0.001)
    assert result.high == pytest.approx(high, abs=0.001)


def test_bootstrap_is_repeatable_and_ignores_reader_order() -> None:
    values = ndcg(np.random.default_rng(2).integers(0, 21, size=500))
    shuffled = np.random.default_rng(3).permutation(values)
    assert bootstrap_mean(values) == bootstrap_mean(values)
    assert bootstrap_mean(values).low == pytest.approx(bootstrap_mean(shuffled).low)


def test_bootstrap_of_per_reader_differences_compares_two_models() -> None:
    # Model A wins by a little for every tenth reader and never loses.
    difference = np.tile([0.1] + [0.0] * 9, 1_000)
    result = bootstrap_mean(difference)
    assert result.mean == pytest.approx(0.01)
    assert result.low > 0  # so A is better, beyond chance


def test_bootstrap_of_an_empty_slice_is_not_a_number() -> None:
    result = bootstrap_mean(np.array([]))
    assert all(math.isnan(x) for x in (result.mean, result.low, result.high))
