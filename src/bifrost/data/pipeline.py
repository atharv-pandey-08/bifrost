"""Run the whole data pipeline: ingest, positives, fiction merge, k-core, series, split.

`make data` calls this. It only connects the steps; each step's rules live in its
own module. The raw files are downloaded by hand and are not in git.
"""

import argparse
import logging
from pathlib import Path

from bifrost.data.fiction import build_fiction_set
from bifrost.data.ingest import ingest_books, ingest_interactions, ingest_series
from bifrost.data.kcore import build_kcore
from bifrost.data.positives import build_positives
from bifrost.data.series import SeriesStats, build_work_series
from bifrost.data.stats import GenreStats, PipelineStats, write_report
from bifrost.split.temporal import build_split

log = logging.getLogger(__name__)

GENRES = ("young_adult", "fantasy_paranormal")
KINDS = ("books", "interactions")
SERIES_FILE = "goodreads_book_series.json.gz"  # one file for every genre
DOWNLOAD_PAGE = "https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html"


class MissingRawFiles(FileNotFoundError):
    """One or more raw Goodreads files are not where they were expected."""


def _raw_file(raw: Path, kind: str, genre: str) -> Path:
    return raw / f"goodreads_{kind}_{genre}.json.gz"


def check_raw_files(raw: Path) -> None:
    """Fail before any work, naming every missing file at once."""
    expected = [_raw_file(raw, kind, genre) for genre in GENRES for kind in KINDS]
    expected.append(raw / SERIES_FILE)
    missing = [p.name for p in expected if not p.is_file()]
    if missing:
        listed = "\n".join(f"  {name}" for name in missing)
        raise MissingRawFiles(
            f"Missing raw files in {raw}:\n{listed}\n"
            f"Download them from {DOWNLOAD_PAGE} or set RAW_DIR."
        )


def _prepare_genre(raw: Path, interim: Path, genre: str) -> GenreStats:
    books = interim / f"books_{genre}.parquet"
    interactions = interim / f"interactions_{genre}.parquet"
    n_books = ingest_books(_raw_file(raw, "books", genre), books)
    ingested = ingest_interactions(_raw_file(raw, "interactions", genre), interactions)
    positives = build_positives(
        interactions,
        books,
        interim / f"positives_{genre}.parquet",
        interim / f"works_{genre}.parquet",
    )
    return GenreStats(n_books, ingested, positives)


def _prepare_series(raw: Path, interim: Path) -> SeriesStats:
    records = interim / "series.parquet"
    ingest_series(raw / SERIES_FILE, records)
    return build_work_series(
        [interim / f"books_{g}.parquet" for g in GENRES],
        records,
        interim / "works_kcore.parquet",
        interim / "work_series.parquet",
    )


def run_pipeline(raw: Path, out: Path) -> PipelineStats:
    """Rebuild everything under out/interim and out/split. Stops at the first error."""
    check_raw_files(raw)
    interim = out / "interim"
    genres = {}
    for genre in GENRES:
        log.info("--- %s", genre)
        genres[genre] = _prepare_genre(raw, interim, genre)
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
    series = _prepare_series(raw, interim)
    split = build_split(interim / "positives_kcore.parquet", out / "split")
    return PipelineStats(genres, fiction, kcore, series, split)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the whole data pipeline.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path, help="default: data_stats.md in --out")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        stats = run_pipeline(args.raw, args.out)
    except MissingRawFiles as error:
        raise SystemExit(str(error)) from None  # a short message, not a traceback
    write_report(stats, args.out, args.report or args.out / "data_stats.md")


if __name__ == "__main__":
    main()
