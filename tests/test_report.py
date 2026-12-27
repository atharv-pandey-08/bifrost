"""Tests for bifrost.eval.report: the numbers it works out itself."""

import numpy as np
from scipy import sparse

from bifrost.dataset import Dataset, discovery
from bifrost.eval.evaluate import Evaluation
from bifrost.eval.report import Results, render_report

# Four readers who all have book 0. Books 0 and 1 are a series, books 2 and 3 aren't.
DATA = Dataset(
    work_ids=np.array(["a", "b", "c", "d"]),
    readers=np.array([4, 3, 2, 1]),
    train=sparse.csr_array(np.array([[1, 0, 0, 0]] * 4, dtype=np.float32)),
    series=sparse.csr_array(np.array([[1], [1], [0], [0]], dtype=np.float32)),
    users=np.arange(4),
    held_out=np.array([1, 1, 2, 3]),
    clean=np.ones(4, dtype=bool),
)


def _evaluation(model: str, ranks: list[int]) -> Evaluation:
    return Evaluation(model, np.array(ranks), coverage=0.5, mean_popularity=3.0)


def _report(standard: list[Evaluation], new: list[Evaluation]) -> str:
    return render_report(Results(discovery(DATA), new), Results(DATA, standard))


def test_share_of_hits_from_started_series() -> None:
    # Readers 0 and 1 have a held-out book from the series. "A" finds both of those and
    # one other book, so two of its three hits are easy ones. "B" finds one of each.
    standard = [_evaluation("A", [1, 2, 0, 5]), _evaluation("B", [0, 1, 1, 0])]
    report = _report(standard, [_evaluation("A", [0, 5]), _evaluation("B", [1, 0])])
    assert "2 (50.0%) of the held-out books continue a series" in report
    assert "66.7% for A, 50.0% for B" in report
    assert "It uses the 2 (50.0%) readers" in report


def test_a_model_without_hits_does_not_break_the_report() -> None:
    nothing = [_evaluation("A", [0, 0, 0, 0])]
    report = _report(nothing, [_evaluation("A", [0, 0])])
    assert "come from those easy cases: no hits." in report
    assert "nan" not in report
