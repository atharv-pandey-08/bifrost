"""Tests for bifrost.data.stats: the report of what each data step did."""

from pathlib import Path

import pandas as pd
import pytest

from bifrost.data import pipeline
from bifrost.data.pipeline import run_pipeline
from bifrost.data.stats import PipelineStats, group_works, render_report

RAW = Path(__file__).parent / "fixtures" / "raw"


def _write(path: Path, works: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"work_id": pd.Series(works, dtype="str")}).to_parquet(path)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, PipelineStats]:
    out = tmp_path_factory.mktemp("stats")
    return out, run_pipeline(RAW, out)


def test_works_are_grouped_by_training_readers_only(tmp_path: Path) -> None:
    # "a" has 4 training readers, "b" has 5, "c" has none but is in the catalogue.
    _write(tmp_path / "split/train.parquet", ["a"] * 4 + ["b"] * 5)
    _write(tmp_path / "split/validation.parquet", ["b", "b", "c"])
    _write(tmp_path / "interim/works_kcore.parquet", ["a", "b", "c"])
    # There is no test.parquet here, so this also shows the test split is never opened.
    works, validation = group_works(tmp_path)
    assert works == [2, 1, 0, 0, 0, 0]
    assert validation == [1, 2, 0, 0, 0, 0]


def test_group_totals_match_the_pipeline(run: tuple[Path, PipelineStats]) -> None:
    out, stats = run
    works, validation = group_works(out)
    assert sum(works) == stats.kcore.works_out
    assert sum(validation) == stats.split.validation_rows


def test_report_shows_the_counts_of_every_step(run: tuple[Path, PipelineStats]) -> None:
    out, stats = run
    report = render_report(stats, *group_works(out))
    ya = stats.genres["young_adult"]
    for row in (
        f"| Interactions | {ya.interactions.rows_read} |",
        f"| Repeat editions merged | {ya.positives.merged} |",
        f"| Each work and pair counted once | {stats.fiction.positives_union} |",
        f"| Works with at least 5 readers | {stats.kcore.rows_out} |",
        f"| Train | {stats.split.train_rows} |",
        f"| Test | {stats.split.test_rows} |",
    ):
        assert row in report


def test_large_numbers_get_thousands_separators(
    run: tuple[Path, PipelineStats],
) -> None:
    _, stats = run
    report = render_report(stats, [1_801, 0, 0, 0, 0, 0], [1_234_567, 0, 0, 0, 0, 0])
    assert "1,801" in report
    assert "1,234,567" in report


def test_command_writes_the_report_next_to_the_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = ["pipeline", "--raw", str(RAW), "--out", str(tmp_path / "out")]
    monkeypatch.setattr("sys.argv", args)
    pipeline.main()
    assert (tmp_path / "out" / "data_stats.md").is_file()


def test_report_path_can_be_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "reports" / "mine.md"
    args = ["pipeline", "--raw", str(RAW), "--out", str(tmp_path / "out")]
    monkeypatch.setattr("sys.argv", [*args, "--report", str(target)])
    pipeline.main()
    assert target.read_text(encoding="utf-8").startswith("# Data report")
    assert not (tmp_path / "out" / "data_stats.md").exists()
