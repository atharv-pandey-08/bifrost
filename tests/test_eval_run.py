"""End-to-end test of `make eval` on the made-up fixture data."""

from pathlib import Path

import pytest

from bifrost.data.pipeline import run_pipeline
from bifrost.eval import run

RAW = Path(__file__).parent / "fixtures" / "raw"


def test_eval_writes_a_report_without_the_test_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stats = run_pipeline(RAW, tmp_path / "data")
    (tmp_path / "data" / "split" / "test.parquet").unlink()  # eval must not need it
    results = tmp_path / "results"
    args = ["run", "--data", str(tmp_path / "data"), "--results", str(results)]
    monkeypatch.setattr("sys.argv", args)
    run.main()
    report = (results / "validation.md").read_text(encoding="utf-8")
    assert "| Popularity |" in report
    assert "| Item-kNN |" in report
    assert "compared with Popularity" in report
    assert f"all {stats.kcore.works_out} books" in report
    assert f"| All readers | {stats.split.validation_rows} |" in report
    assert "nan" not in report  # empty groups are shown as a dash
