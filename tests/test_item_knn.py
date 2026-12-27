"""Tests for bifrost.models.item_knn. Similarities are worked out by hand."""

import re
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from bifrost.models.item_knn import ItemKNN, nearest_books

NONE = -np.inf
TUNING = Path(__file__).resolve().parents[1] / "results" / "item_knn_tuning.md"


def _shelves(shelves: list[list[int]], n_books: int) -> sparse.csr_array:
    dense = np.zeros((len(shelves), n_books), dtype=np.float32)
    for row, books in enumerate(shelves):
        dense[row, books] = 1
    return sparse.csr_array(dense)


# Two readers share books 0 and 1, one shares 0 and 2, and book 3 is read alone.
#   similarity(0, 1) = 2 / sqrt(3 * 2) = 0.8165
#   similarity(0, 2) = 1 / sqrt(3 * 1) = 0.5774
# These readers all have two books, so damping them changes nothing.
TRAIN = _shelves([[0, 1], [0, 1], [0, 2], [3]], 4)


def _score(shelf: list[int], **settings: float) -> np.ndarray:
    return ItemKNN(**settings).fit(TRAIN).score(_shelves([shelf], 4))[0]


def test_scores_by_hand() -> None:
    scores = _score([0], neighbours=2, power=1)
    assert scores == pytest.approx([NONE, 0.8165, 0.5774, NONE], abs=1e-4)


def test_only_the_nearest_books_count() -> None:
    scores = _score([0], neighbours=1, power=1)
    assert scores == pytest.approx([NONE, 0.8165, NONE, NONE], abs=1e-4)


def test_links_from_the_whole_shelf_add_up() -> None:
    # Books 1 and 2 both point to book 0, and nobody read both 1 and 2.
    scores = _score([1, 2], neighbours=2, power=1)
    assert scores == pytest.approx([0.8165 + 0.5774, NONE, NONE, NONE], abs=1e-4)


def test_a_higher_power_widens_the_gap() -> None:
    scores = _score([0], neighbours=2, power=2)
    assert scores == pytest.approx([NONE, 0.6667, 0.3333, NONE], abs=1e-4)


def test_a_reader_with_a_long_shelf_counts_for_less() -> None:
    # One reader links 0 and 1 on a two-book shelf, another 0 and 2 on a five-book one.
    train = _shelves([[0, 1], [0, 2, 3, 4, 5]], 6)
    shelf = _shelves([[0]], 6)
    damped = ItemKNN(neighbours=5, power=1, damp_heavy_readers=True).fit(train)
    # 0.5 / sqrt(0.7 * 0.5) and 0.2 / sqrt(0.7 * 0.2)
    assert damped.score(shelf)[0][1:3] == pytest.approx([0.8452, 0.5345], abs=1e-4)
    equal = ItemKNN(neighbours=5, power=1, damp_heavy_readers=False).fit(train)
    assert equal.score(shelf)[0][1:3] == pytest.approx([0.7071, 0.7071], abs=1e-4)


def _slow_scores(
    train: np.ndarray, shelf: np.ndarray, k: int, power: int, damped: bool
) -> np.ndarray:
    """The same model written the obvious way, one pair of books at a time."""
    weight = 1 / train.sum(axis=1) if damped else np.ones(len(train))

    def similarity(i: int, j: int) -> float:
        both = (weight * train[:, i] * train[:, j]).sum()
        lengths = (weight @ train[:, i]) * (weight @ train[:, j])
        return both / np.sqrt(lengths) if both else 0.0

    scores = np.zeros(train.shape[1])
    for i in np.flatnonzero(shelf):
        others = [(-similarity(i, j), j) for j in range(len(scores)) if j != i]
        for negative, j in sorted(others)[:k]:
            scores[j] += (-negative) ** power
    return np.where(scores > 0, scores, NONE)


@pytest.mark.parametrize("damped", [True, False])
def test_matches_a_slow_version_on_random_shelves(damped: bool) -> None:
    rng = np.random.default_rng(0)
    # Readers differ a lot in how much they read, so the weights matter.
    train = (rng.random((400, 30)) < rng.uniform(0.05, 0.6, (400, 1))).astype(float)
    train[train.sum(axis=1) == 0, 0] = 1
    shelves = (rng.random((20, 30)) < 0.2).astype(float)
    model = ItemKNN(neighbours=4, power=3, damp_heavy_readers=damped)
    fast = model.fit(sparse.csr_array(train)).score(sparse.csr_array(shelves))
    slow = np.array([_slow_scores(train, shelf, 4, 3, damped) for shelf in shelves])
    assert fast == pytest.approx(slow, rel=1e-4)


def test_neighbours_come_best_first_and_blocks_do_not_matter() -> None:
    rng = np.random.default_rng(1)
    train = sparse.csr_array((rng.random((200, 40)) < 0.15).astype(np.float32))
    near, similarity = nearest_books(train, k=6)
    assert (np.diff(similarity, axis=1) <= 0).all()
    assert not (near == np.arange(40)[:, None]).any()  # a book isn't its own neighbour
    in_blocks = nearest_books(train, k=6, block=7)
    assert np.array_equal(near, in_blocks[0])
    assert np.array_equal(similarity, in_blocks[1])


def test_books_and_shelves_with_nothing_to_go_on() -> None:
    # Nobody read book 2, and the second shelf is empty.
    train = _shelves([[0, 1], [0, 1], []], 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no quiet division by zero
        scores = ItemKNN().fit(train).score(_shelves([[2], []], 3))
    assert scores.tolist() == [[NONE] * 3] * 2


def test_each_call_returns_its_own_scores() -> None:
    model = ItemKNN(neighbours=2, power=1).fit(TRAIN)
    model.score(TRAIN)[:] = 0
    again = model.score(_shelves([[0]], 4))[0]
    assert again == pytest.approx([NONE, 0.8165, 0.5774, NONE], abs=1e-4)


def test_default_settings_are_the_best_in_the_tuning_report() -> None:
    best = re.search(
        r"Best: (\d+) neighbours, power (\d+), where heavy readers count (.+?) \(",
        TUNING.read_text(encoding="utf-8"),
    )
    assert best, "no best setting in results/item_knn_tuning.md"
    model = ItemKNN()
    assert (model.neighbours, model.power) == (int(best[1]), int(best[2]))
    assert model.damp_heavy_readers == (best[3] == "for less")
