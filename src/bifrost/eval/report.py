"""Turn evaluations into the Markdown results tables."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from bifrost.dataset import Dataset, continues_series
from bifrost.eval.evaluate import TOP_K, Evaluation, slices
from bifrost.eval.metrics import Interval, bootstrap_mean, ndcg, recall
from bifrost.markdown import share, table

Metric = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Results:
    """One way of testing: the readers it uses and how every model did on them."""

    data: Dataset
    evaluations: Sequence[Evaluation]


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
    return "### Overall\n\n" + table(header, rows)


def _by_slice(title: str, metric: Metric, results: Results) -> str:
    rows = [
        [
            name,
            int(mask.sum()),
            *(
                _show(bootstrap_mean(metric(e.ranks[mask])))
                for e in results.evaluations
            ),
        ]
        for name, mask in slices(results.data).items()
    ]
    header = ["Held-out book", "Readers", *(e.model for e in results.evaluations)]
    return f"### {title} by slice\n\n" + table(header, rows)


def _differences(results: Results) -> str:
    base, *others = results.evaluations
    rows = [
        [
            name,
            int(mask.sum()),
            *(
                _show(bootstrap_mean((ndcg(e.ranks) - ndcg(base.ranks))[mask]), "+")
                for e in others
            ),
        ]
        for name, mask in slices(results.data).items()
    ]
    return (
        f"### NDCG@{TOP_K} compared with {base.model}\n\n"
        "The average difference per reader. An interval that stays above zero means "
        "the model is better, beyond chance.\n\n"
        + table(["Held-out book", "Readers", *(e.model for e in others)], rows)
    )


def _tables(results: Results) -> list[str]:
    tables = [
        _overall(results.evaluations),
        _by_slice(f"NDCG@{TOP_K}", ndcg, results),
        _by_slice(f"Recall@{TOP_K}", recall, results),
    ]
    if len(results.evaluations) > 1:
        tables.append(_differences(results))
    return tables


def _intro(data: Dataset) -> str:
    return (
        f"For each reader, a model ranks all {len(data.work_ids):,} books except the "
        "ones they've already read. The score is where the one held-out book lands in "
        f"the top {TOP_K}. Brackets show 95% bootstrap intervals. Groups count the "
        "held-out book's training readers. These are validation results; the test "
        "split hasn't been used."
    )


def _about_discovery(new: Dataset, everyone: Dataset) -> str:
    return (
        "## Discovery: something new\n\n"
        f"The main test. It uses the {share(len(new.users), len(everyone.users))} "
        "readers whose held-out book is outside every series they had started. Books "
        "from started series are left out of the recommendations too."
    )


def _about_standard(results: Results) -> str:
    started = continues_series(results.data)
    parts = []
    for e in results.evaluations:
        hits = e.ranks > 0
        if hits.any():
            parts.append(f"{hits[started].sum() / hits.sum():.1%} for {e.model}")
    return (
        "## Standard test: any unread book\n\n"
        f"All {len(started):,} evaluated readers. "
        f"{share(int(started.sum()), len(started))} of the held-out books continue a "
        "series the reader had already started. Share of each model's hits that come "
        f"from those easy cases: {', '.join(parts) or 'no hits'}."
    )


def render_report(new: Results, everyone: Results) -> str:
    """Return the validation results as Markdown, with the discovery test first."""
    sections = [
        "# Validation results",
        "`make eval` writes this file. Don't edit it by hand.",
        _intro(everyone.data),
        _about_discovery(new.data, everyone.data),
        *_tables(new),
        _about_standard(everyone),
        *_tables(everyone),
    ]
    return "\n\n".join(sections) + "\n"
