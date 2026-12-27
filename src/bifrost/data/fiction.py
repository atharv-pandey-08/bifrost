"""Combine genre subsets into one fiction-only set, counting each work once.

Works from every subset are merged on work_id, classified from their top shelves,
and kept only if they carry a fiction tag and no non-fiction tag. Positives from
every subset are merged on (reader, work). See DECISIONS.md and SPEC.md.
"""

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import duckdb

from bifrost.sql import quoted, scalar

log = logging.getLogger(__name__)

# How many of a work's most-voted shelves are looked at when deciding its kind.
# Shelves tied with the last one are looked at too (see _classify).
TOP_SHELVES = 10

# The tag lists decide what counts as fiction. They are the author's to edit.
# Ambiguous words (history, science) can mislabel a novel; see DECISIONS.md.
FICTION_TAGS = (
    "fiction",
    "ya-fiction",
    "young-adult-fiction",
    "novels",
    "novel",
    "fantasy",
    "romance",
    "dystopian",
    "dystopia",
    "science-fiction",
    "sci-fi",
    "mystery",
    "thriller",
    "paranormal",
    "contemporary",
    "historical-fiction",
    "horror",
    "urban-fantasy",
    "paranormal-romance",
    "realistic-fiction",
    "adventure",
    "supernatural",
    "magic",
    "vampires",
    "retellings",
    "fairy-tales",
)
NONFICTION_TAGS = (
    "non-fiction",
    "nonfiction",
    "non-fic",
    "memoir",
    "biography",
    "autobiography",
    "self-help",
    "history",
    "science",
    "textbook",
    "textbooks",
    "psychology",
    "philosophy",
    "education",
    "reference",
)


@dataclass(frozen=True)
class FictionStats:
    works_in: int  # works across all subsets, shared ones counted once per subset
    works_union: int  # distinct works
    works_shared: int  # works that appear in more than one subset
    fiction: int  # fiction tag, no non-fiction tag (kept)
    nonfiction: int  # non-fiction tag, no fiction tag
    mixed: int  # both kinds of tag
    neither: int  # no fiction tag and no non-fiction tag
    works_kept: int
    positives_in: int  # positives across subsets, a shared pair counted once per subset
    positives_union: int  # distinct (reader, work) pairs
    positives_kept: int  # pairs whose work is kept


def _tags(tags: Sequence[str]) -> str:
    return ", ".join("'" + t.replace("'", "''") + "'" for t in tags)


def _union(paths: Sequence[Path], select: str) -> str:
    # One SELECT per file, tagged with its position so ties go to the earlier file.
    parts = [
        f"SELECT {i} AS src, {select} FROM read_parquet({quoted(p)})"
        for i, p in enumerate(paths)
    ]
    return " UNION ALL BY NAME ".join(parts)


def _make_works(con: duckdb.DuckDBPyConnection, works: Sequence[Path]) -> None:
    # One row per work. A shared work keeps the more-rated row, then the earlier file's.
    cols = (
        "work_id, book_id, title, title_without_series, description, language_code, "
        "publication_year, ratings_count, popular_shelves"
    )
    con.execute(f"""
        CREATE TEMP TABLE w AS
        SELECT * EXCLUDE (src) FROM ({_union(works, cols)})
        QUALIFY row_number() OVER (
            PARTITION BY work_id ORDER BY coalesce(ratings_count, -1) DESC, src
        ) = 1
    """)


def _classify(con: duckdb.DuckDBPyConnection) -> None:
    # A work's "window" is its TOP_SHELVES most-voted shelves plus every shelf tied
    # with the last of them, so the result never depends on row order or on how
    # tied shelf names sort. Works with no shelves are "neither".
    con.execute(f"""
        CREATE TEMP TABLE cls AS
        WITH s AS (
            SELECT work_id, x.name AS name, try_cast(x.count AS BIGINT) AS votes
            FROM (SELECT work_id, unnest(popular_shelves) AS x FROM w)
        ), cutoff AS (
            -- The fewest votes among the top shelves, so ties with the last one count.
            SELECT work_id, min(votes) AS votes FROM (
                SELECT work_id, votes, row_number() OVER (
                    PARTITION BY work_id ORDER BY votes DESC NULLS LAST
                ) AS rk
                FROM s
            ) WHERE rk <= {TOP_SHELVES} GROUP BY work_id
        ), top AS (
            SELECT work_id, s.name FROM s JOIN cutoff c USING (work_id)
            WHERE s.votes >= c.votes
        )
        SELECT w.work_id,
               coalesce(bool_or(top.name IN ({_tags(FICTION_TAGS)})), false) AS fic,
               coalesce(bool_or(top.name IN ({_tags(NONFICTION_TAGS)})), false) AS nf
        FROM w LEFT JOIN top USING (work_id)
        GROUP BY w.work_id
    """)


def _make_positives(con: duckdb.DuckDBPyConnection, positives: Sequence[Path]) -> None:
    # A pair in several subsets keeps its earliest shelving, like the per-genre step.
    # Ties fall back to date_updated, then the earlier file.
    cols = "user_id, work_id, rating, date_added, date_updated"
    con.execute(f"""
        CREATE TEMP TABLE u AS
        SELECT * EXCLUDE (src) FROM ({_union(positives, cols)})
        QUALIFY row_number() OVER (
            PARTITION BY user_id, work_id
            ORDER BY date_added, date_updated NULLS LAST, src
        ) = 1
    """)


def _stats(
    con: duckdb.DuckDBPyConnection, works: Sequence[Path], positives: Sequence[Path]
) -> FictionStats:
    def count(sql: str) -> int:
        return scalar(con, f"SELECT count(*) FROM {sql}")

    def rows(paths: Sequence[Path]) -> int:
        return sum(count(f"read_parquet({quoted(p)})") for p in paths)

    works_in, works_union = rows(works), count("w")
    fiction = count("cls WHERE fic AND NOT nf")
    return FictionStats(
        works_in=works_in,
        works_union=works_union,
        works_shared=works_in - works_union,
        fiction=fiction,
        nonfiction=count("cls WHERE nf AND NOT fic"),
        mixed=count("cls WHERE fic AND nf"),
        neither=count("cls WHERE NOT fic AND NOT nf"),
        works_kept=fiction,
        positives_in=rows(positives),
        positives_union=count("u"),
        positives_kept=count("u JOIN cls USING (work_id) WHERE fic AND NOT nf"),
    )


def build_fiction_set(
    works: Sequence[Path],
    positives: Sequence[Path],
    out_works: Path,
    out_positives: Path,
) -> FictionStats:
    """Merge subsets, keep fiction, write both Parquet files and return the counts."""
    out_works.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    _make_works(con, works)
    _classify(con)
    _make_positives(con, positives)
    for source, path in (("w", out_works), ("u", out_positives)):
        con.execute(f"""
            COPY (
                SELECT * FROM {source}
                WHERE work_id IN (SELECT work_id FROM cls WHERE fic AND NOT nf)
            ) TO {quoted(path)} (FORMAT parquet)
        """)
    stats = _stats(con, works, positives)
    log.info("fiction: %s", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine genres into one fiction-only set."
    )
    parser.add_argument(
        "--genres", nargs="+", default=["young_adult", "fantasy_paranormal"]
    )
    parser.add_argument("--dir", type=Path, default=Path("data/interim"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    d = args.dir
    build_fiction_set(
        [d / f"works_{g}.parquet" for g in args.genres],
        [d / f"positives_{g}.parquet" for g in args.genres],
        d / "works.parquet",
        d / "positives.parquet",
    )


if __name__ == "__main__":
    main()
