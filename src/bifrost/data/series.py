"""Find which works are in the same series, so a test can leave started series out.

A series id in the books files stands for one work's place in one series, so every
book of a trilogy has a different id. The series file describes the series behind each
id, and ids whose whole record is the same belong to the same series. The name isn't
enough: at least eight series here are called "The Guardians". See DECISIONS.md.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import duckdb

from bifrost.sql import quoted, scalar

log = logging.getLogger(__name__)

# Everything the series file says about a series, apart from the id.
RECORD = "title, description, note, numbered, series_works_count, primary_work_count"


@dataclass(frozen=True)
class SeriesStats:
    works: int  # catalogue works in at least one series
    series: int  # different series among them
    unknown: int  # series ids with no record in the series file (dropped)


def _make_ids(
    con: duckdb.DuckDBPyConnection, books: Sequence[Path], works: Path
) -> None:
    # A few works have editions that list different series, so take them all.
    con.execute(f"""
        CREATE TEMP TABLE ids AS
        SELECT DISTINCT work_id, unnest(series) AS series_id
        FROM read_parquet([{", ".join(map(quoted, books))}])
        WHERE work_id IN (SELECT work_id FROM read_parquet({quoted(works)}))
    """)


def _make_members(con: duckdb.DuckDBPyConnection, series: Path) -> None:
    # dense_rank gives equal records the same number, counting up from 0.
    con.execute(f"""
        CREATE TEMP TABLE members AS
        SELECT DISTINCT work_id, title AS name,
               CAST(dense_rank() OVER (ORDER BY {RECORD}) - 1 AS INTEGER) AS series
        FROM ids JOIN read_parquet({quoted(series)}) USING (series_id)
    """)


def build_work_series(
    books: Sequence[Path], series: Path, works: Path, out: Path
) -> SeriesStats:
    """Write one row per catalogue work and series, and return the counts."""
    out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    _make_ids(con, books, works)
    _make_members(con, series)
    con.execute(f"COPY members TO {quoted(out)} (FORMAT parquet)")
    known = f"SELECT series_id FROM read_parquet({quoted(series)})"
    stats = SeriesStats(
        works=scalar(con, "SELECT count(DISTINCT work_id) FROM members"),
        series=scalar(con, "SELECT count(DISTINCT series) FROM members"),
        unknown=scalar(
            con, f"SELECT count(*) FROM ids WHERE series_id NOT IN ({known})"
        ),
    )
    log.info("series: %s", stats)
    return stats
