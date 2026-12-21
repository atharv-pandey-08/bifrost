"""Load the split as numbers: a reader-by-book matrix and the held-out books.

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
    users: np.ndarray  # rows of the users who are evaluated
    held_out: np.ndarray  # the validation book of each of those users
    clean: np.ndarray  # was it added on a later day than everything before it?


def _connect(data: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for name, path in {
        "catalogue": data / "interim" / "works_kcore.parquet",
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
        users=held_out["row"],
        held_out=held_out["book"],
        clean=held_out["clean"],
    )


def sample_readers(data: Dataset, n: int, seed: int = 0) -> Dataset:
    """Keep n random evaluated readers, so trying many settings stays quick.

    The training data is untouched, and the same seed always picks the same readers.
    """
    if n >= len(data.users):
        return data
    picks = np.random.default_rng(seed).choice(len(data.users), n, replace=False)
    picks.sort()
    return replace(
        data,
        users=data.users[picks],
        held_out=data.held_out[picks],
        clean=data.clean[picks],
    )
