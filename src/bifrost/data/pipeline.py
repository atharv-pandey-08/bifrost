"""Run the whole data pipeline: ingest, positives, fiction merge, k-core, split.

`make data` calls this. It only connects the steps; each step's rules live in its
own module. The raw files are downloaded by hand and are not in git.
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

from bifrost.data.fiction import FictionStats, build_fiction_set
from bifrost.data.ingest import ingest_books, ingest_interactions
from bifrost.data.kcore import KCoreStats, build_kcore
from bifrost.data.positives import build_positives
from bifrost.split.temporal import SplitStats, build_split

log = logging.getLogger(__name__)

GENRES = ("young_adult", "fantasy_paranormal")
KINDS = ("books", "interactions")
DOWNLOAD_PAGE = "https://mengtingwan.github.io/data/goodreads.html"


class MissingRawFiles(FileNotFoundError):
    """One or more raw Goodreads files are not where they were expected."""


@dataclass(frozen=True)
class PipelineStats:
    fiction: FictionStats
    kcore: KCoreStats
    split: SplitStats


def _raw_file(raw: Path, kind: str, genre: str) -> Path:
    return raw / f"goodreads_{kind}_{genre}.json.gz"


def check_raw_files(raw: Path) -> None:
    """Fail before any work, naming every missing file at once."""
    expected = [_raw_file(raw, kind, genre) for genre in GENRES for kind in KINDS]
    missing = [p.name for p in expected if not p.is_file()]
    if missing:
        listed = "\n".join(f"  {name}" for name in missing)
        raise MissingRawFiles(
            f"Missing raw files in {raw}:\n{listed}\n"
            f"Download them from {DOWNLOAD_PAGE} or set RAW_DIR."
        )


def _prepare_genre(raw: Path, interim: Path, genre: str) -> None:
    books = interim / f"books_{genre}.parquet"
    interactions = interim / f"interactions_{genre}.parquet"
    ingest_books(_raw_file(raw, "books", genre), books)
    ingest_interactions(_raw_file(raw, "interactions", genre), interactions)
    build_positives(
        interactions,
        books,
        interim / f"positives_{genre}.parquet",
        interim / f"works_{genre}.parquet",
    )


def run_pipeline(raw: Path, out: Path) -> PipelineStats:
    """Rebuild everything under out/interim and out/split. Stops at the first error."""
    check_raw_files(raw)
    interim = out / "interim"
    for genre in GENRES:
        log.info("--- %s", genre)
        _prepare_genre(raw, interim, genre)
    fiction = build_fiction_set(
        [interim / f"works_{g}.parquet" for g in GENRES],
        [interim / f"positives_{g}.parquet" for g in GENRES],
        interim / "works.parquet",
        interim / "positives.parquet",
    )
    kcore = build_kcore(
        interim / "positives.parquet",
        interim / "works.parquet",
        interim / "positives_kcore.parquet",
        interim / "works_kcore.parquet",
    )
    split = build_split(interim / "positives_kcore.parquet", out / "split")
    return PipelineStats(fiction, kcore, split)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the whole data pipeline.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        run_pipeline(args.raw, args.out)
    except MissingRawFiles as error:
        raise SystemExit(str(error)) from None  # a short message, not a traceback


if __name__ == "__main__":
    main()
