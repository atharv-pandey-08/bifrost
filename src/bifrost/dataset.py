"""Load the split as numbers: a reader-by-book matrix and the held-out books.

There are two ways to test. The standard test uses every evaluated reader. Discovery
asks for something new: it leaves out the series a reader has already started.

Only the train and validation files are read. The test split belongs to
eval/final_run.py alone.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import duckdb
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class Dataset:
    """Users are matrix rows and books are columns. Book 0 is the most read."""

    work_ids: np.ndarray  # work_id of each book
    readers: np.ndarray  # how many training readers each book has
    train: sparse.csr_array  # 1 where a user read a book
    series: sparse.csr_array  # 1 where a book (row) is in a series (column)
    users: np.ndarray  # rows of the users who are evaluated
    held_out: np.ndarray  # the validation book of each of those users
    clean: np.ndarray  # was it added on a later day than everything before it?
    skip_started: bool = False  # never recommend a series the reader has started?


def _connect(data: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for name, path in {
        "catalogue": data / "interim" / "works_kcore.parquet",
        "work_series": data / "interim" / "work_series.parquet",
        "train": data / "split" / "train.parquet",
        "validation": data / "split" / "validation.parquet",
    }.items():
        con.read_parquet(str(path)).create_view(name)
    return con


def _number_rows_and_columns(con: duckdb.DuckDBPyConnection) -> None:
    # The most-read book is number 0, so "ties go to the lower number" means "ties go
    # to the book with more readers". work_id settles the rest, compared as a number.
    con.execute("""
        CREATE TEMP TABLE books AS
        SELECT work_id, coalesce(n, 0) AS readers,
               CAST(row_number() OVER (
                   ORDER BY coalesce(n, 0) DESC, CAST(work_id AS BIGINT)
               ) - 1 AS INTEGER) AS book
        FROM catalogue LEFT JOIN (
            SELECT work_id, count(*) AS n FROM train GROUP BY work_id
        ) USING (work_id)
    """)
    con.execute("""
        CREATE TEMP TABLE people AS
        SELECT user_id, CAST(row_number() OVER (ORDER BY user_id) - 1 AS INTEGER) AS row
        FROM (SELECT DISTINCT user_id FROM train)
    """)


def _numbered(con: duckdb.DuckDBPyConnection, part: str, extra: str = "") -> dict:
    found = con.execute(f"""
        SELECT row, book {extra}
        FROM {part} JOIN people USING (user_id) JOIN books USING (work_id)
        ORDER BY row, book
    """).fetchnumpy()
    (expected,) = con.execute(f"SELECT count(*) FROM {part}").fetchone()
    # The joins drop rows they can't match, so check that nothing went missing.
    if len(found["row"]) != expected:
        raise ValueError(f"{part} has rows with an unknown user or no catalogue book")
    return found


def _series_matrix(con: duckdb.DuckDBPyConnection, n_books: int) -> sparse.csr_array:
    found = con.execute("""
        SELECT book, series FROM work_series JOIN books USING (work_id) ORDER BY ALL
    """).fetchnumpy()
    # At least one column, so the matrix still works if no book is in a series.
    n_series = int(found["series"].max(initial=0)) + 1
    ones = np.ones(len(found["book"]), dtype=np.float32)
    return sparse.csr_array(
        (ones, (found["book"], found["series"])), shape=(n_books, n_series)
    )


def load_dataset(data: Path) -> Dataset:
    """Read data/split and data/interim into matrices."""
    con = _connect(data)
    _number_rows_and_columns(con)
    books = con.execute("SELECT work_id, readers FROM books ORDER BY book").fetchnumpy()
    train = _numbered(con, "train")
    held_out = _numbered(con, "validation", ", clean")
    (n_users,) = con.execute("SELECT count(*) FROM people").fetchone()
    # Rows are sorted by user, so each user's shelf is one slice of the book column.
    starts = np.concatenate(
        [[0], np.cumsum(np.bincount(train["row"], minlength=n_users))]
    )
    matrix = sparse.csr_array(
        (np.ones(len(train["book"]), dtype=np.float32), train["book"], starts),
        shape=(n_users, len(books["work_id"])),
    )
    return Dataset(
        work_ids=books["work_id"],
        readers=books["readers"],
        train=matrix,
        series=_series_matrix(con, len(books["work_id"])),
        users=held_out["row"],
        held_out=held_out["book"],
        clean=held_out["clean"],
    )


def in_started_series(
    shelves: sparse.csr_array, series: sparse.csr_array
) -> sparse.csr_array:
    """Mark every book in any series that each shelf has started."""
    # Shelves to series, then series back to all of their books.
    return sparse.csr_array((shelves @ series) @ series.T)


def continues_series(data: Dataset) -> np.ndarray:
    """Is each held-out book in a series its reader had already started?"""
    started = data.train[data.users] @ data.series
    # Multiplying cell by cell leaves only the series that both sides share.
    return (started * data.series[data.held_out]).sum(axis=1) > 0


def _keep(data: Dataset, picks: np.ndarray) -> Dataset:
    return replace(
        data,
        users=data.users[picks],
        held_out=data.held_out[picks],
        clean=data.clean[picks],
    )


def discovery(data: Dataset) -> Dataset:
    """Test only on held-out books outside every series the reader had started.

    Those series are left out of the recommendations too. The training data is the
    same, so a model is fitted once and tested both ways.
    """
    new = np.flatnonzero(~continues_series(data))
    return replace(_keep(data, new), skip_started=True)


def sample_readers(data: Dataset, n: int, seed: int = 0) -> Dataset:
    """Keep n random evaluated readers, so trying many settings stays quick.

    The training data is untouched, and the same seed always picks the same readers.
    """
    if n >= len(data.users):
        return data
    picks = np.random.default_rng(seed).choice(len(data.users), n, replace=False)
    picks.sort()
    return _keep(data, picks)
