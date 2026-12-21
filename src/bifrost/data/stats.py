"""The counts of one pipeline run, and the Markdown report made from them.

The test split is never opened here: its sizes are the ones the split step counted
before writing the file. Reader groups use the training data only.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from bifrost.buckets import COLD_BELOW, EDGES, LABELS, bucket_of
from bifrost.data.fiction import FictionStats
from bifrost.data.ingest import IngestStats
from bifrost.data.kcore import KCoreStats
from bifrost.data.positives import PositivesStats
from bifrost.split.temporal import SplitStats

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenreStats:
    books: int
    interactions: IngestStats
    positives: PositivesStats


@dataclass(frozen=True)
class PipelineStats:
    genres: dict[str, GenreStats]
    fiction: FictionStats
    kcore: KCoreStats
    split: SplitStats


def group_works(out: Path) -> tuple[list[int], list[int]]:
    """Count catalogue works, then validation books, in each training-reader group."""
    con = duckdb.connect()
    con.read_parquet(str(out / "split" / "train.parquet")).create_view("train")
    con.execute(
        "CREATE TEMP TABLE readers AS "
        "SELECT work_id, count(*) AS n FROM train GROUP BY work_id"
    )
    catalogue = _group(con, out / "interim" / "works_kcore.parquet")
    return catalogue, _group(con, out / "split" / "validation.parquet")


def _group(con: duckdb.DuckDBPyConnection, path: Path) -> list[int]:
    con.read_parquet(str(path)).create_view("books", replace=True)
    # LEFT JOIN keeps books that no training reader has, as a count of 0.
    counts = con.execute(
        "SELECT coalesce(n, 0) AS n FROM books LEFT JOIN readers USING (work_id)"
    ).fetchnumpy()["n"]
    return np.bincount(bucket_of(counts), minlength=len(LABELS)).tolist()


def _cell(value: object) -> str:
    return f"{value:,}" if isinstance(value, int) else str(value)


def _share(part: int, whole: int) -> str:
    return f"{part:,} ({part / whole:.1%})" if whole else f"{part:,}"


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    # The first column is text; the others are numbers, so align them right.
    align = ["---"] + ["---:"] * (len(header) - 1)
    lines = [header, align, *rows]
    return "\n".join("| " + " | ".join(map(_cell, line)) + " |" for line in lines)


def _raw_section(genres: dict[str, GenreStats]) -> str:
    g = list(genres.values())
    rows = [
        ["Books (editions)", *(x.books for x in g)],
        ["Interactions", *(x.interactions.rows_read for x in g)],
        ["Dropped: no usable date", *(x.interactions.rows_dropped for x in g)],
        ["Marked as read", *(x.positives.reads_in for x in g)],
        ["Repeat editions merged", *(x.positives.merged for x in g)],
        ["Positives (one per reader and work)", *(x.positives.rows_out for x in g)],
    ]
    names = [name.replace("_", " ").title() for name in genres]
    return "## Raw files\n\n" + _table(["", *names], rows)


def _steps_section(fiction: FictionStats, kcore: KCoreStats) -> str:
    rows = [
        ["Both genres added together", fiction.positives_in, "", fiction.works_in],
        [
            "Each work and pair counted once",
            fiction.positives_union,
            "",
            fiction.works_union,
        ],
        ["Fiction only", kcore.rows_in, kcore.users_in, fiction.works_kept],
        [
            "Works with at least 5 readers",
            kcore.rows_out,
            kcore.users_out,
            kcore.works_out,
        ],
    ]
    unread = fiction.works_kept - kcore.works_in
    return (
        "## From positives to the final data\n\n"
        + _table(["After this step", "Positives", "Readers", "Works"], rows)
        + f"\n\n{unread:,} of the fiction works were never marked as read by anyone, "
        "so the last step drops them too."
    )


def _fiction_section(fiction: FictionStats) -> str:
    rows = [
        ["Only non-fiction tags", fiction.nonfiction],
        ["Both fiction and non-fiction tags", fiction.mixed],
        ["Neither kind of tag", fiction.neither],
    ]
    return "## Works removed by the fiction rule\n\n" + _table(["Why", "Works"], rows)


def _split_section(split: SplitStats) -> str:
    evaluated = split.users_evaluated
    rows = [
        ["Train", split.train_rows, ""],
        [
            "Validation",
            split.validation_rows,
            _share(split.clean_validation, evaluated),
        ],
        ["Test", split.test_rows, _share(split.clean_test, evaluated)],
    ]
    return (
        "## Split\n\n"
        + _table(["Part", "Rows", "Clean slice"], rows)
        + f"\n\n{_share(evaluated, split.users_in)} of the {split.users_in:,} readers "
        "have enough history to be evaluated. The rest stay in training. The clean "
        "slice is the readers whose held-out book was added on a later UTC day than "
        "every earlier book."
    )


def _groups_section(works: Sequence[int], validation: Sequence[int]) -> str:
    all_works, all_books = sum(works), sum(validation)
    rows = [
        [label, _share(w, all_works), _share(v, all_books)]
        for label, w, v in zip(LABELS, works, validation, strict=True)
    ]
    cold = EDGES.index(COLD_BELOW)  # how many of the groups are cold
    rows.append(
        [
            f"**Cold (under {COLD_BELOW})**",
            _share(sum(works[:cold]), all_works),
            _share(sum(validation[:cold]), all_books),
        ]
    )
    return (
        "## How well-read the books are\n\n"
        "Only training readers are counted.\n\n"
        + _table(["Training readers", "Works", "Validation books"], rows)
    )


def render_report(
    stats: PipelineStats, works: Sequence[int], validation: Sequence[int]
) -> str:
    """Return the whole report as Markdown."""
    sections = [
        "# Data report",
        "`make data` writes this file. Don't edit it by hand.",
        _raw_section(stats.genres),
        _steps_section(stats.fiction, stats.kcore),
        _fiction_section(stats.fiction),
        _split_section(stats.split),
        _groups_section(works, validation),
    ]
    return "\n\n".join(sections) + "\n"


def write_report(stats: PipelineStats, out: Path, path: Path) -> None:
    """Write the report for the data under out to path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(stats, *group_works(out)), encoding="utf-8")
    log.info("report: %s", path)
