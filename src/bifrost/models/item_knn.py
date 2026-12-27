"""Item-kNN: readers who read X also read Y.

Two books are similar when the same people read them. Each book on a reader's shelf
points to its nearest books, and a book's score adds up the links that reach it.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Self

import numpy as np
from scipy import sparse

from bifrost.ranking import top_k

# Books compared at once. 128 x 118,717 similarities take about 60 MB per thread.
BLOCK = 128


def _scaled(train: sparse.csr_array, damp_heavy_readers: bool) -> sparse.csr_array:
    """Scale the matrix so that multiplying two book columns gives their similarity."""
    # At least 1, because an empty shelf would divide by zero below.
    shelf_sizes = np.maximum(np.diff(train.indptr), 1)
    # Someone with 5,000 books says little about any two of them. Damped, each
    # reader's say is one over the size of their shelf.
    weight = 1 / shelf_sizes if damp_heavy_readers else np.ones(len(shelf_sizes))
    length = np.sqrt(train.T @ weight)
    length[length == 0] = 1  # nobody read this book, so its column is empty anyway
    rows, columns = sparse.diags_array(np.sqrt(weight)), sparse.diags_array(1 / length)
    return sparse.csr_array(rows @ train @ columns, dtype=np.float32)


def nearest_books(
    train: sparse.csr_array,
    k: int,
    damp_heavy_readers: bool = False,
    block: int = BLOCK,
) -> tuple[np.ndarray, np.ndarray]:
    """Return each book's k most similar books and their similarity, best first.

    A slot with no similar book left holds -1 and a similarity of 0.
    """
    scaled = _scaled(train, damp_heavy_readers)
    by_book = sparse.csr_array(scaled.T)
    n_books = by_book.shape[0]

    def search(start: int) -> tuple[np.ndarray, np.ndarray]:
        books = np.arange(start, min(start + block, n_books))
        similarity = (by_book[books] @ scaled).toarray()
        # A book isn't its own neighbour, and neither is one it shares no reader with.
        similarity[np.arange(len(books)), books] = 0
        similarity[similarity == 0] = -np.inf
        near = top_k(similarity, k)
        # -1 would look up the last book, so read slot 0 instead and blank it after.
        found = np.take_along_axis(similarity, np.maximum(near, 0), axis=1)
        return near, np.where(near >= 0, found, 0)

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        parts = list(pool.map(search, range(0, n_books, block)))
    near, similarity = zip(*parts, strict=True)
    return np.concatenate(near), np.concatenate(similarity)


def link_matrix(
    near: np.ndarray, similarity: np.ndarray, power: float
) -> sparse.csr_array:
    """Book-by-book matrix: row i holds similarity ** power for i's nearest books.

    A higher power makes one strong link count for more than many weak ones.
    """
    books, slots = np.nonzero(near >= 0)
    values = similarity[books, slots] ** power
    shape = (len(near), len(near))
    return sparse.csr_array((values, (books, near[books, slots])), shape=shape)


class ItemKNN:
    name = "Item-kNN"

    # The defaults come from results/item_knn_tuning.md, and a test checks that.
    def __init__(
        self, neighbours: int = 8, power: float = 1, damp_heavy_readers: bool = False
    ) -> None:
        self.neighbours = neighbours
        self.power = power
        self.damp_heavy_readers = damp_heavy_readers

    def fit(self, train: sparse.csr_array) -> Self:
        near, similarity = nearest_books(
            train, self.neighbours, self.damp_heavy_readers
        )
        self.links = link_matrix(near, similarity, self.power)
        return self

    def score(self, shelves: sparse.csr_array) -> np.ndarray:
        scores = (shelves @ self.links).toarray()
        # Zero means no book on the shelf points here, so there's nothing to go on.
        scores[scores == 0] = -np.inf
        return scores
