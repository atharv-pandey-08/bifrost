"""Fit every model on the training data and score it on validation. `make eval`."""

import argparse
import logging
import time
from collections.abc import Sequence
from pathlib import Path

from bifrost.dataset import Dataset, discovery, load_dataset
from bifrost.eval.chart import render_chart
from bifrost.eval.evaluate import Evaluation, evaluate
from bifrost.eval.report import Results, render_report
from bifrost.models.item_knn import ItemKNN
from bifrost.models.popularity import Popularity

log = logging.getLogger(__name__)

# The first model is the baseline the others are compared with.
MODELS = (Popularity, ItemKNN)


def score_models(tests: Sequence[Dataset]) -> list[list[Evaluation]]:
    """Fit each model once, then score it on every test. One inner list per test."""
    found: list[list[Evaluation]] = [[] for _ in tests]
    for make in MODELS:
        start = time.perf_counter()
        model = make().fit(tests[0].train)  # the tests share their training data
        fitted = time.perf_counter()
        for test, evaluations in zip(tests, found, strict=True):
            evaluations.append(evaluate(model, test))
        done = time.perf_counter()
        log.info(
            "%s: fit %.0f s, score %.0f s", model.name, fitted - start, done - fitted
        )
    return found


def run(data: Path, results: Path) -> None:
    """Score every model, then write results/validation.md and the chart."""
    everyone = load_dataset(data)
    new = discovery(everyone)
    on_new, on_everyone = score_models([new, everyone])
    results.mkdir(parents=True, exist_ok=True)
    discovered = Results(new, on_new)
    files = {
        "validation.md": render_report(discovered, Results(everyone, on_everyone)),
        "recall_by_readers.svg": render_chart(discovered),
    }
    for name, text in files.items():
        (results / name).write_text(text, encoding="utf-8")
        log.info("results: %s", results / name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score every model on validation.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(args.data, args.results)


if __name__ == "__main__":
    main()
