"""Tests for bifrost.dataset: loading the split as numbers the models can use."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bifrost.dataset import Dataset, load_dataset, sample_readers

# Work 10 has three training readers, 9 and 100 have two each, 7 has none.
TRAIN = [
    *(("u1", w) for w in ("10", "9", "100")),
    *(("u2", w) for w in ("10", "9")),
    *(("u3", w) for w in ("10", "100")),
]
VALIDATION = [("u1", "7", True), ("u3", "9", False)]
CATALOGUE = ["7", "9", "10", "100"]


def _write(folder: Path, train: list[tuple], catalogue: list[str]) -> Path:
    (folder / "split").mkdir(parents=True)
    (folder / "interim").mkdir()
    pairs = pd.DataFrame(train, columns=["user_id", "work_id"])
    pairs.to_parquet(folder / "split" / "train.parquet")
    held_out = pd.DataFrame(VALIDATION, columns=["user_id", "work_id", "clean"])
    held_out.to_parquet(folder / "split" / "validation.parquet")
    works = pd.DataFrame({"work_id": catalogue})
    works.to_parquet(folder / "interim" / "works_kcore.parquet")
    return folder


@pytest.fixture
def data(tmp_path: Path) -> Dataset:
    # No test.parquet is written, so every test here shows it is never opened.
    return load_dataset(_write(tmp_path / "data", TRAIN, CATALOGUE))


def test_books_are_numbered_from_most_to_least_read(data: Dataset) -> None:
    # 9 and 100 tie on two readers; compared as numbers, 9 comes first.
    assert data.work_ids.tolist() == ["10", "9", "100", "7"]
    assert data.readers.tolist() == [3, 2, 2, 0]


def test_matrix_holds_each_shelf(data: Dataset) -> None:
    # Rows are u1, u2, u3 and columns are works 10, 9, 100, 7.
    assert data.train.toarray().tolist() == [[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 1, 0]]


def test_held_out_books_line_up_with_their_users(data: Dataset) -> None:
    assert data.users.tolist() == [0, 2]  # u2 is not evaluated
    assert data.held_out.tolist() == [3, 1]  # work 7 and work 9
    assert data.clean.tolist() == [True, False]


def test_row_order_in_the_files_does_not_matter(data: Dataset, tmp_path: Path) -> None:
    other = load_dataset(_write(tmp_path / "other", TRAIN[::-1], CATALOGUE[::-1]))
    assert other.work_ids.tolist() == data.work_ids.tolist()
    assert np.array_equal(other.train.toarray(), data.train.toarray())
    assert other.held_out.tolist() == data.held_out.tolist()


def test_a_book_missing_from_the_catalogue_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="catalogue"):
        load_dataset(_write(tmp_path / "bad", TRAIN, ["7", "9", "10"]))


def test_a_sample_keeps_each_reader_with_their_own_book() -> None:
    n = 1_000
    data = Dataset(
        work_ids=np.array([]),
        readers=np.array([]),
        train=None,
        users=np.arange(n),
        held_out=np.arange(n) * 2,
        clean=np.arange(n) % 3 == 0,
    )
    sample = sample_readers(data, 100)
    assert len(set(sample.users.tolist())) == 100  # nobody is picked twice
    assert sample.held_out.tolist() == (sample.users * 2).tolist()
    assert sample.clean.tolist() == (sample.users % 3 == 0).tolist()
    assert sample.users.tolist() == sample_readers(data, 100).users.tolist()
    assert len(sample_readers(data, 5_000).users) == n  # asking for too many is fine
