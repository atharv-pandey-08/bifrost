"""Tests for bifrost.data.series: which works belong to the same series."""

from pathlib import Path

import duckdb
import pandas as pd

from bifrost.data.series import SeriesStats, build_work_series

RECORD = {
    "title": "The Guardians",
    "description": "",
    "note": "",
    "numbered": "true",
    "series_works_count": "3",
    "primary_work_count": "3",
}


def _build(
    tmp_path: Path, books: list[tuple[str, list[str]]], series: list[dict]
) -> tuple[SeriesStats, dict[str, set[int]]]:
    """Run the step on (work_id, series ids) books and return each work's series."""
    pd.DataFrame(books, columns=["work_id", "series"]).to_parquet(
        tmp_path / "b.parquet"
    )
    pd.DataFrame(series).to_parquet(tmp_path / "s.parquet")
    catalogue = [work for work, _ in books if work != "gone"]
    pd.DataFrame({"work_id": catalogue}).to_parquet(tmp_path / "w.parquet")
    stats = build_work_series(
        [tmp_path / "b.parquet"],
        tmp_path / "s.parquet",
        tmp_path / "w.parquet",
        tmp_path / "out.parquet",
    )
    rows = duckdb.sql(
        f"SELECT work_id, series FROM '{tmp_path / 'out.parquet'}'"
    ).fetchall()
    assert len(rows) == len(set(rows))  # one row per work and series
    found: dict[str, set[int]] = {}
    for work, number in rows:
        found.setdefault(work, set()).add(number)
    return stats, found


def test_equal_records_are_one_series_even_with_different_ids(tmp_path: Path) -> None:
    series = [RECORD | {"series_id": "1"}, RECORD | {"series_id": "2"}]
    stats, found = _build(tmp_path, [("a", ["1"]), ("b", ["2"])], series)
    assert found == {"a": {0}, "b": {0}}
    assert stats == SeriesStats(works=2, series=1, unknown=0)


def test_the_same_name_can_be_two_series(tmp_path: Path) -> None:
    longer = RECORD | {"series_id": "2", "series_works_count": "7"}
    series = [RECORD | {"series_id": "1"}, longer]
    _, found = _build(tmp_path, [("a", ["1"]), ("b", ["2"])], series)
    assert found["a"] != found["b"]


def test_a_work_can_be_in_two_series(tmp_path: Path) -> None:
    series = [RECORD | {"series_id": "1"}, RECORD | {"series_id": "2", "title": "Z"}]
    stats, found = _build(tmp_path, [("a", ["1", "2"])], series)
    assert found == {"a": {0, 1}}
    assert (stats.works, stats.series) == (1, 2)


def test_editions_are_combined(tmp_path: Path) -> None:
    # Two editions of work "a": they share one series, and one lists another as well.
    series = [RECORD | {"series_id": "1"}, RECORD | {"series_id": "2", "title": "Z"}]
    _, found = _build(tmp_path, [("a", ["1"]), ("a", ["1", "2"])], series)
    assert found == {"a": {0, 1}}


def test_only_catalogue_works_are_written(tmp_path: Path) -> None:
    series = [RECORD | {"series_id": "1"}, RECORD | {"series_id": "2"}]
    stats, found = _build(tmp_path, [("a", ["1"]), ("gone", ["2"])], series)
    assert found == {"a": {0}}
    assert stats.works == 1


def test_ids_without_a_record_are_counted(tmp_path: Path) -> None:
    series = [RECORD | {"series_id": "1"}]
    stats, found = _build(tmp_path, [("a", ["1", "404"]), ("b", ["405"])], series)
    assert found == {"a": {0}}
    assert stats.unknown == 2
