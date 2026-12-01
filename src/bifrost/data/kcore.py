"""Drop rarely-read works (and optionally light users) until nothing else changes.

With min_user=1 (the default) only works are filtered, so users with few positives
stay in training. Positives hold one row per (reader, work), so a work's row count
is its reader count. The counts use all rows, before the train/test split. See
DECISIONS.md.
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import duckdb

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class KCoreStats:
    rows_in: int
    users_in: int
    works_in: int  # distinct works in the positives, not rows in the works file
    rows_out: int
    users_out: int
    works_out: int
    rounds: int  # passes that removed at least one row


def _q(path: Path) -> str:
    # Single-quote a path for DuckDB SQL (paths here are ours, not user input).
    return "'" + str(path).replace("'", "''") + "'"


def _counts(con: duckdb.DuckDBPyConnection) -> tuple[int, int, int]:
    return con.execute(
        "SELECT count(*), count(DISTINCT user_id), count(DISTINCT work_id) FROM k"
    ).fetchone()


def _drop_below(con: duckdb.DuckDBPyConnection, column: str, floor: int) -> None:
    # QUALIFY filters on the window count: keep rows whose group has >= floor rows.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE k AS
        SELECT * FROM k QUALIFY count(*) OVER (PARTITION BY {column}) >= {int(floor)}
    """)


def _filter_until_stable(
    con: duckdb.DuckDBPyConnection, min_user: int, min_work: int
) -> int:
    rounds = 0
    rows = _counts(con)[0]
    while True:
        _drop_below(con, "work_id", min_work)
        _drop_below(con, "user_id", min_user)
        left = _counts(con)[0]
        if left == rows:  # nothing removed, so every survivor meets both floors
            return rounds
        rows, rounds = left, rounds + 1


def _write(
    con: duckdb.DuckDBPyConnection, works: Path, out_positives: Path, out_works: Path
) -> None:
    out_positives.parent.mkdir(parents=True, exist_ok=True)
    out_works.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY k TO {_q(out_positives)} (FORMAT parquet)")
    con.execute(f"""
        COPY (
            SELECT * FROM read_parquet({_q(works)})
            WHERE work_id IN (SELECT work_id FROM k)
        ) TO {_q(out_works)} (FORMAT parquet)
    """)


def build_kcore(
    positives: Path,
    works: Path,
    out_positives: Path,
    out_works: Path,
    min_user: int = 1,
    min_work: int = 5,
) -> KCoreStats:
    """Filter positives to the floors, write matching works, return before/after counts."""
    con = duckdb.connect()
    con.execute(f"CREATE TEMP TABLE k AS SELECT * FROM read_parquet({_q(positives)})")
    before = _counts(con)
    rounds = _filter_until_stable(con, min_user, min_work)
    stats = KCoreStats(*before, *_counts(con), rounds)
    _write(con, works, out_positives, out_works)
    log.info("kcore: %s", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter rarely-read works.")
    parser.add_argument("--dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--min-user", type=int, default=1)
    parser.add_argument("--min-work", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    d = args.dir
    build_kcore(
        d / "positives.parquet",
        d / "works.parquet",
        d / "positives_kcore.parquet",
        d / "works_kcore.parquet",
        args.min_user,
        args.min_work,
    )


if __name__ == "__main__":
    main()
