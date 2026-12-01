"""Split each reader's positives by time: the last to test, the one before to validation.

Readers with fewer than min_positives stay entirely in train. Held-out rows get a
`clean` flag: true when the book was added on a later UTC day than every earlier
positive. The tables are checked for leaks before anything is written, so the real
test file never has to be reopened. See DECISIONS.md and SPEC.md.
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import duckdb

log = logging.getLogger(__name__)

PARTS = ("train", "validation", "test")
HELD_OUT = ("validation", "test")
MIN_POSITIVES = 5

# Oldest first. work_id is the last tie-break, compared as a number so 9 precedes 10.
# It only makes the order repeatable; it does not say which book was read first.
ORDER_BY = "date_added, date_updated NULLS LAST, CAST(work_id AS BIGINT)"

COLUMNS = "user_id, work_id, rating, date_added, date_updated"


class LeakError(ValueError):
    """The split broke one of its own guarantees."""


@dataclass(frozen=True)
class SplitStats:
    rows_in: int
    users_in: int
    users_evaluated: int  # readers with a validation and a test book
    train_rows: int
    validation_rows: int
    test_rows: int
    clean_validation: int
    clean_test: int


def _q(path: Path) -> str:
    # Single-quote a path for DuckDB SQL (paths here are ours, not user input).
    return "'" + str(path).replace("'", "''") + "'"


def _scalar(con: duckdb.DuckDBPyConnection, sql: str) -> int:
    (value,) = con.execute(sql).fetchone()
    return int(value or 0)


def _connect(positives: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    # Without this, "same day" would depend on the computer's local time zone.
    con.execute("SET TimeZone = 'UTC'")
    con.execute(
        f"CREATE TEMP TABLE input AS SELECT {COLUMNS} FROM read_parquet({_q(positives)})"
    )
    return con


def _assign(con: duckdb.DuckDBPyConnection, min_positives: int) -> None:
    # pos counts 1..n along each reader's history; prev_added is the row just before,
    # which in time order is also the latest of all earlier rows.
    con.execute(f"""
        CREATE TEMP TABLE ranked AS
        SELECT *,
               row_number() OVER history AS pos,
               count(*) OVER (PARTITION BY user_id) AS n,
               lag(date_added) OVER history AS prev_added
        FROM input
        WINDOW history AS (PARTITION BY user_id ORDER BY {ORDER_BY})
    """)
    held = f"n >= {int(min_positives)} AND pos"
    con.execute(f"""
        CREATE TEMP TABLE train AS
        SELECT {COLUMNS} FROM ranked
        WHERE n < {int(min_positives)} OR pos <= n - 2
    """)
    for name, offset in (("validation", 1), ("test", 0)):
        con.execute(f"""
            CREATE TEMP TABLE {name} AS
            SELECT {COLUMNS},
                   coalesce(CAST(prev_added AS DATE) < CAST(date_added AS DATE), false)
                       AS clean
            FROM ranked WHERE {held} = n - {offset}
        """)


def _earlier(part: str) -> str:
    # Every row that must come before a held-out row of this part.
    train = "SELECT user_id, date_added FROM train"
    if part == "validation":
        return train
    return f"{train} UNION ALL SELECT user_id, date_added FROM validation"


def _check_part(con: duckdb.DuckDBPyConnection, part: str) -> None:
    # Recomputes the latest earlier date with max(), independently of _assign's lag().
    leaks, bad_flags = con.execute(f"""
        WITH latest AS (
            SELECT user_id, max(date_added) AS added
            FROM ({_earlier(part)}) GROUP BY user_id
        )
        SELECT count(*) FILTER (WHERE h.date_added < l.added),
               count(*) FILTER (WHERE h.clean IS DISTINCT FROM
                   coalesce(CAST(l.added AS DATE) < CAST(h.date_added AS DATE), false))
        FROM {part} h LEFT JOIN latest l USING (user_id)
    """).fetchone()
    if leaks or bad_flags:
        raise LeakError(f"{part}: {leaks} leaked rows, {bad_flags} wrong clean flags")


def check_split(con: duckdb.DuckDBPyConnection) -> None:
    """Raise LeakError unless order, clean flags and row accounting all hold."""
    for part in HELD_OUT:
        _check_part(con, part)
    union = " UNION ALL ".join(f"SELECT {COLUMNS} FROM {p}" for p in PARTS)
    lost = _scalar(con, f"SELECT count(*) FROM (FROM input EXCEPT ALL ({union}))")
    added = _scalar(con, f"SELECT count(*) FROM (({union}) EXCEPT ALL FROM input)")
    if lost or added:
        raise LeakError(f"rows changed: {lost} missing, {added} extra")
    uneven = _scalar(
        con,
        """SELECT count(*) FROM
           (SELECT user_id, count(*) AS n FROM validation GROUP BY user_id) v
           FULL JOIN (SELECT user_id, count(*) AS n FROM test GROUP BY user_id) t
           USING (user_id) WHERE v.n IS DISTINCT FROM 1 OR t.n IS DISTINCT FROM 1""",
    )
    if uneven:
        raise LeakError(f"{uneven} readers lack exactly one validation and test book")


def _stats(con: duckdb.DuckDBPyConnection) -> SplitStats:
    def count(sql: str) -> int:
        return _scalar(con, f"SELECT count(*) FROM {sql}")

    return SplitStats(
        rows_in=count("input"),
        users_in=_scalar(con, "SELECT count(DISTINCT user_id) FROM input"),
        users_evaluated=count("test"),
        train_rows=count("train"),
        validation_rows=count("validation"),
        test_rows=count("test"),
        clean_validation=count("validation WHERE clean"),
        clean_test=count("test WHERE clean"),
    )


def build_split(
    positives: Path, out_dir: Path, min_positives: int = MIN_POSITIVES
) -> SplitStats:
    """Split, check for leaks, then write train/validation/test Parquet files."""
    con = _connect(positives)
    _assign(con, min_positives)
    check_split(con)  # raises before any file is written
    out_dir.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        con.execute(
            f"COPY {part} TO {_q(out_dir / f'{part}.parquet')} (FORMAT parquet)"
        )
    stats = _stats(con)
    log.info("split: %s", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-user temporal split.")
    parser.add_argument(
        "--positives", type=Path, default=Path("data/interim/positives_kcore.parquet")
    )
    parser.add_argument("--out", type=Path, default=Path("data/split"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build_split(args.positives, args.out)


if __name__ == "__main__":
    main()
