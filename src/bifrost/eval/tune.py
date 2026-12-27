"""Try item-kNN settings on a sample of the discovery test. Run by `make tune`."""

import argparse
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from bifrost.buckets import COLD_BELOW
from bifrost.dataset import Dataset, discovery, load_dataset, sample_readers
from bifrost.eval.evaluate import TOP_K, evaluate
from bifrost.eval.metrics import ndcg
from bifrost.markdown import table
from bifrost.models.item_knn import ItemKNN, link_matrix, nearest_books

log = logging.getLogger(__name__)

NEIGHBOURS = (3, 5, 8, 10, 15, 20, 50)
# Powers under 1 were tried by hand and didn't measurably help. See DECISIONS.md.
POWERS = (1, 2, 4, 8)
# Enough readers to tell the settings apart, and few enough to try all 56 quickly.
SAMPLE = 20_000


@dataclass(frozen=True)
class Trial:
    damped: bool  # do heavy readers count for less?
    neighbours: int
    power: int
    ndcg: float
    cold_ndcg: float


def _is_cold(data: Dataset) -> np.ndarray:
    return data.readers[data.held_out] < COLD_BELOW


def try_settings(data: Dataset, damped: bool) -> list[Trial]:
    """Score every number of neighbours with every power."""
    near, similarity = nearest_books(data.train, max(NEIGHBOURS), damped)
    cold = _is_cold(data)
    trials = []
    for k, power in product(NEIGHBOURS, POWERS):
        model = ItemKNN(k, power, damped)
        # Neighbours are stored best first, so the first k columns are the k nearest.
        # That makes one search enough for every k.
        model.links = link_matrix(near[:, :k], similarity[:, :k], power)
        scores = ndcg(evaluate(model, data).ranks)
        cold_mean = float(scores[cold].mean()) if cold.any() else np.nan
        trials.append(Trial(damped, k, power, float(scores.mean()), cold_mean))
    return trials


def _grid(trials: Sequence[Trial], value: Callable[[Trial], float]) -> str:
    cells = {(t.neighbours, t.power): f"{value(t):.4f}" for t in trials}
    header = ["Neighbours", *(f"Power {p}" for p in POWERS)]
    return table(header, [[k, *(cells[k, p] for p in POWERS)] for k in NEIGHBOURS])


def _describe(trial: Trial, score: float) -> str:
    readers = "count for less" if trial.damped else "count the same as anyone"
    return (
        f"{trial.neighbours} neighbours, power {trial.power}, where heavy readers "
        f"{readers} ({score:.4f})"
    )


def _intro(trials: Sequence[Trial], data: Dataset) -> str:
    best = max(trials, key=lambda t: t.ndcg)
    # nan_to_num because a tiny sample may have no cold books, which leaves NaN.
    cold = max(trials, key=lambda t: np.nan_to_num(t.cold_ndcg))
    return (
        f"NDCG@{TOP_K} on {len(data.users):,} readers picked at random from the "
        "discovery test, where series the reader has started don't count. "
        f"{int(_is_cold(data).sum()):,} of them have a cold held-out book (under "
        f"{COLD_BELOW} training readers), so the cold table is much noisier.\n\n"
        f"Best: {_describe(best, best.ndcg)}. The model uses this one.\n\n"
        f"On the cold books alone: {_describe(cold, cold.cold_ndcg)}."
    )


def render_tuning(trials: Sequence[Trial], data: Dataset) -> str:
    """Return the tuning results as Markdown."""
    equal = [t for t in trials if not t.damped]
    damped = [t for t in trials if t.damped]
    sections = [
        "# Item-kNN tuning",
        "`make tune` writes this file. Don't edit it by hand.",
        _intro(trials, data),
        "## Every reader counts the same\n\n" + _grid(equal, lambda t: t.ndcg),
        "## Heavy readers count for less\n\n" + _grid(damped, lambda t: t.ndcg),
        "## Cold books only, every reader counts the same\n\n"
        + _grid(equal, lambda t: t.cold_ndcg),
        "## Cold books only, heavy readers count for less\n\n"
        + _grid(damped, lambda t: t.cold_ndcg),
    ]
    return "\n\n".join(sections) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Try item-kNN settings.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data = sample_readers(discovery(load_dataset(args.data)), SAMPLE)
    trials = [t for damped in (True, False) for t in try_settings(data, damped)]
    args.results.mkdir(parents=True, exist_ok=True)
    path = args.results / "item_knn_tuning.md"
    path.write_text(render_tuning(trials, data), encoding="utf-8")
    log.info("tuning results: %s", path)


if __name__ == "__main__":
    main()
