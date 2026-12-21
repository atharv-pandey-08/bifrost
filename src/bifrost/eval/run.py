"""Fit every model on the training data and score it on validation. `make eval`."""

import argparse
import logging
import time
from pathlib import Path

from bifrost.dataset import load_dataset
from bifrost.eval.evaluate import evaluate
from bifrost.eval.report import render_report
from bifrost.models.item_knn import ItemKNN
from bifrost.models.popularity import Popularity

log = logging.getLogger(__name__)

# The first model is the baseline the others are compared with.
MODELS = (Popularity, ItemKNN)


def run(data: Path, results: Path) -> None:
    """Score every model and write results/validation.md."""
    dataset = load_dataset(data)
    evaluations = []
    for make in MODELS:
        start = time.perf_counter()
        model = make().fit(dataset.train)
        fitted = time.perf_counter()
        evaluations.append(evaluate(model, dataset))
        done = time.perf_counter()
        log.info(
            "%s: fit %.0f s, score %.0f s", model.name, fitted - start, done - fitted
        )
    results.mkdir(parents=True, exist_ok=True)
    path = results / "validation.md"
    path.write_text(render_report(evaluations, dataset), encoding="utf-8")
    log.info("results: %s", path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score every model on validation.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(args.data, args.results)


if __name__ == "__main__":
    main()
