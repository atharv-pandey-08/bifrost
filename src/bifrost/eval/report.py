"""Turn evaluations into the Markdown results tables."""

from collections.abc import Callable, Sequence

import numpy as np

from bifrost.dataset import Dataset
from bifrost.eval.evaluate import TOP_K, Evaluation, slices
from bifrost.eval.metrics import Interval, bootstrap_mean, ndcg, recall
from bifrost.markdown import table

Metric = Callable[[np.ndarray], np.ndarray]


def _show(x: Interval, sign: str = "") -> str:
    if np.isnan(x.mean):
        return "–"
    return f"{x.mean:{sign}.4f} ({x.low:{sign}.4f} to {x.high:{sign}.4f})"


def _overall(evaluations: Sequence[Evaluation]) -> str:
    header = [
        "Model",
        f"NDCG@{TOP_K}",
        f"Recall@{TOP_K}",
        "Catalogue coverage",
        "Mean readers of a recommended book",
    ]
    rows = [
        [
            e.model,
            _show(bootstrap_mean(ndcg(e.ranks))),
            _show(bootstrap_mean(recall(e.ranks))),
            f"{e.coverage:.2%}",
            f"{e.mean_popularity:,.0f}",
        ]
        for e in evaluations
    ]
    return "## Overall\n\n" + table(header, rows)


def _by_slice(
    title: str, metric: Metric, evaluations: Sequence[Evaluation], data: Dataset
) -> str:
    rows = [
        [
            name,
            int(mask.sum()),
            *(_show(bootstrap_mean(metric(e.ranks[mask]))) for e in evaluations),
        ]
        for name, mask in slices(data).items()
    ]
    header = ["Held-out book", "Readers", *(e.model for e in evaluations)]
    return f"## {title} by slice\n\n" + table(header, rows)


def _differences(evaluations: Sequence[Evaluation], data: Dataset) -> str:
    base, *others = evaluations
    rows = [
        [
            name,
            int(mask.sum()),
            *(
                _show(bootstrap_mean((ndcg(e.ranks) - ndcg(base.ranks))[mask]), "+")
                for e in others
            ),
        ]
        for name, mask in slices(data).items()
    ]
    return (
        f"## NDCG@{TOP_K} compared with {base.model}\n\n"
        "The average difference per reader. An interval that stays above zero means "
        "the model is better, beyond chance.\n\n"
        + table(["Held-out book", "Readers", *(e.model for e in others)], rows)
    )


def _intro(data: Dataset) -> str:
    return (
        f"Each model ranks all {len(data.work_ids):,} books for {len(data.users):,} "
        "readers, leaving out the books they've already read. The score is where the "
        f"one held-out book lands in the top {TOP_K}. Brackets show 95% bootstrap "
        "intervals. Groups count the held-out book's training readers. These are "
        "validation results; the test split hasn't been used."
    )


def render_report(evaluations: Sequence[Evaluation], data: Dataset) -> str:
    """Return the validation results as Markdown."""
    sections = [
        "# Validation results",
        "`make eval` writes this file. Don't edit it by hand.",
        _intro(data),
        _overall(evaluations),
        _by_slice(f"NDCG@{TOP_K}", ndcg, evaluations, data),
        _by_slice(f"Recall@{TOP_K}", recall, evaluations, data),
    ]
    if len(evaluations) > 1:
        sections.append(_differences(evaluations, data))
    return "\n\n".join(sections) + "\n"
