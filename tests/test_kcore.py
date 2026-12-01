"""Tests for bifrost.data.kcore, using tiny made-up Parquet files."""

from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd

from bifrost.data.kcore import KCoreStats, build_kcore

# An empty list would write a Parquet file with no columns, so name them explicitly.
POS_COLUMNS = ["user_id", "work_id", "rating", "date_added", "date_updated"]
WHEN = datetime(2017, 8, 1, tzinfo=UTC)

# A small group where everyone has 2 books and every book has 2 readers.
CORE = [("k1", "y"), ("k1", "z"), ("k2", "y"), ("k2", "z")]


def _run(
    tmp: Path,
    pairs: list[tuple[str, str]],
    min_user: int,
    min_work: int,
    works: list[str] | None = None,
) -> KCoreStats:
    rows = [(u, w, 4, WHEN, WHEN) for u, w in pairs]
    pd.DataFrame(rows, columns=POS_COLUMNS).to_parquet(tmp / "pos.parquet")
    ids = works if works is not None else sorted({w for _, w in pairs})
    frame = pd.DataFrame(
        {"work_id": ids, "title": [f"t{w}" for w in ids]}, columns=["work_id", "title"]
    )
    frame.to_parquet(tmp / "works.parquet")
    return build_kcore(
        tmp / "pos.parquet",
        tmp / "works.parquet",
        tmp / "out_pos.parquet",
        tmp / "out_works.parquet",
        min_user=min_user,
        min_work=min_work,
    )


def _pairs(tmp: Path) -> list[tuple]:
    path = tmp / "out_pos.parquet"
    return duckdb.sql(f"SELECT user_id, work_id FROM '{path}' ORDER BY 1, 2").fetchall()


def _work_ids(tmp: Path) -> list[str]:
    path = tmp / "out_works.parquet"
    rows = duckdb.sql(f"SELECT work_id FROM '{path}' ORDER BY 1").fetchall()
    return [w for (w,) in rows]


def _schema(path: Path) -> list[tuple]:
    rows = duckdb.sql(f"DESCRIBE SELECT * FROM '{path}'").fetchall()
    return [(r[0], r[1]) for r in rows]


def test_work_below_floor_is_removed_and_one_at_floor_stays(tmp_path: Path) -> None:
    pairs = [("a", "at"), ("b", "at"), ("c", "at"), ("a", "below"), ("b", "below")]
    _run(tmp_path, pairs, min_user=1, min_work=3)
    assert _pairs(tmp_path) == [("a", "at"), ("b", "at"), ("c", "at")]


def test_min_user_one_keeps_light_users(tmp_path: Path) -> None:
    pairs = CORE + [("light", "y")]
    _run(tmp_path, pairs, min_user=1, min_work=2)
    assert ("light", "y") in _pairs(tmp_path)


def test_removal_cascades_until_stable(tmp_path: Path) -> None:
    # x has one reader. Removing it drops u3, then c, then u2, then b, then u1, then a.
    chain = [("u1", "a"), ("u1", "b"), ("u2", "b"), ("u2", "c")]
    chain += [("u3", "c"), ("u3", "x")]
    stats = _run(tmp_path, CORE + chain, min_user=2, min_work=2)
    assert _pairs(tmp_path) == sorted(CORE)
    assert stats.rounds > 1


def test_stable_input_comes_back_unchanged(tmp_path: Path) -> None:
    stats = _run(tmp_path, CORE, min_user=2, min_work=2)
    assert _pairs(tmp_path) == sorted(CORE)
    assert stats.rounds == 0
    assert _schema(tmp_path / "out_pos.parquet") == _schema(tmp_path / "pos.parquet")
    # Compared inside DuckDB: fetching time-zone values into Python would need pytz.
    before = f"SELECT * FROM '{tmp_path / 'pos.parquet'}'"
    after = f"SELECT * FROM '{tmp_path / 'out_pos.parquet'}'"
    for left, right in [(before, after), (after, before)]:
        diff = f"SELECT count(*) FROM ({left} EXCEPT ALL {right})"
        assert duckdb.sql(diff).fetchall() == [(0,)]


def test_empty_input_keeps_columns(tmp_path: Path) -> None:
    stats = _run(tmp_path, [], min_user=1, min_work=5)
    assert stats.rows_out == 0
    assert [n for n, _ in _schema(tmp_path / "out_pos.parquet")] == POS_COLUMNS
    assert [n for n, _ in _schema(tmp_path / "out_works.parquet")] == [
        "work_id",
        "title",
    ]


def test_everything_filtered_out_keeps_columns(tmp_path: Path) -> None:
    _run(tmp_path, CORE, min_user=1, min_work=5)
    assert _pairs(tmp_path) == []
    assert _work_ids(tmp_path) == []
    assert _schema(tmp_path / "out_pos.parquet") == _schema(tmp_path / "pos.parquet")


def test_works_file_matches_works_in_positives(tmp_path: Path) -> None:
    pairs = CORE + [("k1", "rare")]
    works = ["rare", "y", "z", "never-read"]
    _run(tmp_path, pairs, min_user=1, min_work=2, works=works)
    assert _work_ids(tmp_path) == ["y", "z"]


def test_stats_count_rows_users_and_works(tmp_path: Path) -> None:
    pairs = CORE + [("solo", "rare")]
    stats = _run(tmp_path, pairs, min_user=1, min_work=2)
    assert stats == KCoreStats(
        rows_in=5,
        users_in=3,
        works_in=3,
        rows_out=4,
        users_out=2,
        works_out=2,
        rounds=1,
    )
