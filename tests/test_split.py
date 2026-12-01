"""Tests for bifrost.split.temporal, using tiny made-up Parquet files.

These only read toy output in tmp_path, never the real test split.
"""

import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from bifrost.split import temporal
from bifrost.split.temporal import LeakError, SplitStats, build_split

# An empty list would write a Parquet file with no columns, so name them explicitly.
POS_COLUMNS = ["user_id", "work_id", "rating", "date_added", "date_updated"]
PARTS = ("train", "validation", "test")


def _t(day: int, hour: int = 12, minute: int = 0) -> datetime:
    return datetime(2017, 8, day, hour, minute, tzinfo=UTC)


def _pos(
    user: str, work: str, added: datetime, updated: datetime | None = None
) -> tuple:
    return (user, work, 4, added, updated or added)


def _history(user: str, n: int) -> list[tuple]:
    # n positives on n different days; work ids 1..n are in time order.
    return [_pos(user, str(i), _t(i)) for i in range(1, n + 1)]


def _write_input(tmp: Path, rows: list[tuple]) -> Path:
    path = tmp / "pos.parquet"
    pd.DataFrame(rows, columns=POS_COLUMNS).to_parquet(path)
    return path


def _run(tmp: Path, rows: list[tuple]) -> SplitStats:
    return build_split(_write_input(tmp, rows), tmp / "split")


def _file(tmp: Path, part: str) -> str:
    return f"'{tmp / 'split' / f'{part}.parquet'}'"


def _works(tmp: Path, part: str, user: str = "u") -> list[str]:
    sql = f"SELECT work_id FROM {_file(tmp, part)} WHERE user_id = '{user}'"
    rows = duckdb.sql(sql + " ORDER BY CAST(work_id AS BIGINT)").fetchall()
    return [w for (w,) in rows]


def _count(sql: str) -> int:
    return duckdb.sql(f"SELECT count(*) FROM ({sql})").fetchall()[0][0]


def _clean(tmp: Path, part: str) -> dict[str, bool]:
    sql = f"SELECT user_id, clean FROM {_file(tmp, part)}"
    return dict(duckdb.sql(sql).fetchall())


def test_last_is_test_second_to_last_is_validation(tmp_path: Path) -> None:
    _run(tmp_path, _history("u", 6))
    assert _works(tmp_path, "train") == ["1", "2", "3", "4"]
    assert _works(tmp_path, "validation") == ["5"]
    assert _works(tmp_path, "test") == ["6"]


def test_four_positives_stay_in_train_and_five_are_split(tmp_path: Path) -> None:
    _run(tmp_path, _history("light", 4) + _history("u", 5))
    assert _works(tmp_path, "train", "light") == ["1", "2", "3", "4"]
    assert _works(tmp_path, "validation", "light") == []
    assert _works(tmp_path, "test", "light") == []
    assert _works(tmp_path, "train") == ["1", "2", "3"]


def test_ties_use_date_updated_then_work_id_as_a_number(tmp_path: Path) -> None:
    early = [_pos("u", w, _t(1)) for w in ("1", "2", "3")]
    # Same date_added. Work 50 has an earlier date_updated than 9 and 10.
    tied = [
        _pos("u", "10", _t(2), _t(4)),
        _pos("u", "9", _t(2), _t(4)),
        _pos("u", "50", _t(2), _t(3)),
    ]
    _run(tmp_path, early + tied)
    assert _works(tmp_path, "validation") == ["9"]  # as text, "10" would come first
    assert _works(tmp_path, "test") == ["10"]


def test_shuffled_input_gives_the_same_split(tmp_path: Path) -> None:
    rows = [_pos("u", str(i), _t(1)) for i in range(1, 9)]  # everything tied
    results = []
    for seed in (0, 1, 2):
        shuffled = random.Random(seed).sample(rows, len(rows))
        folder = tmp_path / str(seed)
        folder.mkdir()
        _run(folder, shuffled)
        results.append([_works(folder, p) for p in PARTS])
    assert results[0] == results[1] == results[2]


def test_every_row_lands_in_exactly_one_file_unchanged(tmp_path: Path) -> None:
    _run(tmp_path, _history("light", 3) + _history("u", 7))
    cols = ", ".join(POS_COLUMNS)
    original = f"SELECT {cols} FROM '{tmp_path / 'pos.parquet'}'"
    combined = " UNION ALL ".join(
        f"SELECT {cols} FROM {_file(tmp_path, p)}" for p in PARTS
    )
    assert _count(f"({original}) EXCEPT ALL ({combined})") == 0
    assert _count(f"({combined}) EXCEPT ALL ({original})") == 0


@pytest.mark.parametrize("seed", range(20))
def test_no_leakage_on_random_histories(tmp_path: Path, seed: int) -> None:
    rng = random.Random(seed)
    rows = []
    for u in range(30):
        for work in rng.sample(range(1, 200), rng.randint(1, 12)):
            # Few distinct times, so exact ties and same-day ties are common.
            added = _t(1) + timedelta(hours=6 * rng.randint(0, 12))
            rows.append(_pos(f"u{u}", str(work), added))
    _run(tmp_path, rows)
    train, valid, test = (_file(tmp_path, p) for p in PARTS)
    earlier_than_test = (
        f"(SELECT user_id, date_added FROM {train} "
        f"UNION ALL SELECT user_id, date_added FROM {valid})"
    )
    for held, earlier in [(test, earlier_than_test), (valid, train)]:
        pairs = f"SELECT 1 FROM {held} h JOIN {earlier} e USING (user_id)"
        assert _count(f"{pairs} WHERE h.date_added < e.date_added") == 0
        # clean must be true exactly when the held-out day is later than all earlier days.
        wrong = (
            f"SELECT h.user_id FROM {held} h JOIN {earlier} e USING (user_id) "
            "GROUP BY h.user_id, h.clean, h.date_added "
            # floor: epoch() is a decimal, and // on decimals does not round down.
            "HAVING h.clean != (floor(epoch(h.date_added) / 86400) "
            "> max(floor(epoch(e.date_added) / 86400)))"
        )
        assert _count(wrong) == 0


def test_clean_flag_uses_utc_days(tmp_path: Path) -> None:
    base = [_pos("a", str(i), _t(i)) for i in range(1, 4)]
    base += [_pos("b", str(i), _t(i)) for i in range(1, 4)]
    # "a": 23:30 then 00:30 UTC is two UTC days (but one day in Toronto).
    over_midnight = [_pos("a", "4", _t(10, 23, 30)), _pos("a", "5", _t(11, 0, 30))]
    # "b": 00:30 then 23:30 UTC is one UTC day (but two days in Toronto).
    same_day = [_pos("b", "4", _t(10, 0, 30)), _pos("b", "5", _t(10, 23, 30))]
    _run(tmp_path, base + over_midnight + same_day)
    assert _clean(tmp_path, "test") == {"a": True, "b": False}
    assert _clean(tmp_path, "validation") == {"a": True, "b": True}


def test_broken_split_is_rejected_and_nothing_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Break the module on purpose: newest first puts the oldest book in test.
    monkeypatch.setattr(temporal, "ORDER_BY", "date_added DESC")
    with pytest.raises(LeakError):
        _run(tmp_path, _history("u", 6))
    assert list(tmp_path.glob("split/*")) == []


def test_nobody_evaluated_still_writes_all_columns(tmp_path: Path) -> None:
    stats = _run(tmp_path, _history("u", 2))
    assert stats.users_evaluated == 0
    for part, extra in [("train", []), ("validation", ["clean"]), ("test", ["clean"])]:
        described = duckdb.sql(f"DESCRIBE SELECT * FROM {_file(tmp_path, part)}")
        assert [r[0] for r in described.fetchall()] == POS_COLUMNS + extra


def test_stats_are_counted(tmp_path: Path) -> None:
    same_day = [_pos("s", str(i), _t(1, i)) for i in range(1, 6)]
    stats = _run(tmp_path, _history("light", 3) + _history("u", 6) + same_day)
    assert stats == SplitStats(
        rows_in=14,
        users_in=3,
        users_evaluated=2,
        train_rows=10,
        validation_rows=2,
        test_rows=2,
        clean_validation=1,
        clean_test=1,
    )
