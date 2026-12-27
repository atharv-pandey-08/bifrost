"""Tests for bifrost.eval.tune: every setting is tried and the best is reported."""

from pathlib import Path

import pytest

from bifrost.data.pipeline import run_pipeline
from bifrost.dataset import Dataset, discovery, load_dataset
from bifrost.eval import tune
from bifrost.eval.evaluate import evaluate
from bifrost.eval.metrics import ndcg
from bifrost.eval.tune import NEIGHBOURS, POWERS, render_tuning, try_settings
from bifrost.models.item_knn import ItemKNN

RAW = Path(__file__).parent / "fixtures" / "raw"


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Dataset:
    out = tmp_path_factory.mktemp("data")
    run_pipeline(RAW, out)
    (out / "split" / "test.parquet").unlink()  # tuning must not need it
    return load_dataset(out)


def test_every_setting_is_tried_once(data: Dataset) -> None:
    trials = try_settings(data, damped=True)
    settings = [(t.neighbours, t.power) for t in trials]
    assert settings == [(k, p) for k in NEIGHBOURS for p in POWERS]


def test_reusing_one_neighbour_search_changes_nothing(data: Dataset) -> None:
    # The tuner searches once for the largest k. A model fitted alone must agree.
    trials = {(t.neighbours, t.power): t for t in try_settings(data, damped=True)}
    model = ItemKNN(neighbours=5, power=2, damp_heavy_readers=True)
    alone = evaluate(model.fit(data.train), data)
    assert trials[5, 2].ndcg == pytest.approx(ndcg(alone.ranks).mean())


def test_report_names_the_setting_with_the_highest_ndcg(data: Dataset) -> None:
    trials = try_settings(data, damped=True) + try_settings(data, damped=False)
    best = max(trials, key=lambda t: t.ndcg)
    report = render_tuning(trials, data)
    assert f"Best: {best.neighbours} neighbours, power {best.power}" in report
    assert report.count(f"| {NEIGHBOURS[0]} |") == 4  # one row in each of four tables


def test_the_command_writes_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_pipeline(RAW, tmp_path / "data")
    results = tmp_path / "results"
    args = ["tune", "--data", str(tmp_path / "data"), "--results", str(results)]
    monkeypatch.setattr("sys.argv", args)
    tune.main()
    report = (results / "item_knn_tuning.md").read_text(encoding="utf-8")
    assert report.startswith("# Item-kNN tuning")
    # Tuning happens on the discovery test, not on everyone.
    new = len(discovery(load_dataset(tmp_path / "data")).users)
    assert f"on {new} readers picked at random from the discovery test" in report
