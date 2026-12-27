"""Whole-chain tests for bifrost.data.pipeline on the made-up fixture files."""

import gzip
import importlib.util
import shutil
from pathlib import Path

import duckdb
import pytest

from bifrost.data.pipeline import MissingRawFiles, PipelineStats, run_pipeline

FIXTURES = Path(__file__).parent / "fixtures"
RAW = FIXTURES / "raw"
RAW_NAMES = sorted(
    [
        "goodreads_book_series.json.gz",
        "goodreads_books_fantasy_paranormal.json.gz",
        "goodreads_books_young_adult.json.gz",
        "goodreads_interactions_fantasy_paranormal.json.gz",
        "goodreads_interactions_young_adult.json.gz",
    ]
)
SPLIT = ("split/train.parquet", "split/validation.parquet", "split/test.parquet")
MERGED = (
    "interim/works.parquet",
    "interim/positives.parquet",
    "interim/works_kcore.parquet",
    "interim/positives_kcore.parquet",
    "interim/work_series.parquet",
)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, PipelineStats]:
    out = tmp_path_factory.mktemp("pipeline")
    return out, run_pipeline(RAW, out)


def _rows(sql: str) -> list[tuple]:
    return duckdb.sql(sql).fetchall()


def _all_splits(out: Path) -> str:
    # Toy output only; the real test split is never read by tests.
    return " UNION ALL BY NAME ".join(f"SELECT * FROM '{out / f}'" for f in SPLIT)


def test_pipeline_creates_every_expected_file(run: tuple[Path, PipelineStats]) -> None:
    out, _ = run
    for name in MERGED + SPLIT:
        assert (out / name).is_file(), name


def test_both_genres_are_in_and_shared_pairs_count_once(
    run: tuple[Path, PipelineStats],
) -> None:
    out, stats = run
    ya_only, shared, fantasy_only = _rows(
        "SELECT count(*) FILTER (w <= 90), count(*) FILTER (w BETWEEN 91 AND 110), "
        "count(*) FILTER (w >= 111) FROM (SELECT CAST(work_id AS BIGINT) AS w "
        f"FROM ({_all_splits(out)}))"
    )[0]
    assert ya_only and shared and fantasy_only
    dupes = (
        f"SELECT 1 FROM ({_all_splits(out)}) GROUP BY user_id, work_id "
        "HAVING count(*) > 1"
    )
    assert _rows(dupes) == []
    assert stats.fiction.works_shared == 20
    assert stats.fiction.positives_in > stats.fiction.positives_union


def test_filters_and_split_have_real_work_to_do(
    run: tuple[Path, PipelineStats],
) -> None:
    _, stats = run
    assert stats.fiction.nonfiction > 0
    assert 0 < stats.kcore.works_out < stats.kcore.works_in
    assert 0 < stats.split.users_evaluated < stats.split.users_in


def test_series_are_found_for_the_works_that_are_left(
    run: tuple[Path, PipelineStats],
) -> None:
    out, stats = run
    assert stats.series.series == 2
    assert stats.series.unknown == 0
    assert 0 < stats.series.works < stats.kcore.works_out
    found = _rows(
        "SELECT DISTINCT s.name FROM "
        f"'{out / 'interim/work_series.parquet'}' s "
        f"JOIN '{out / 'interim/works_kcore.parquet'}' USING (work_id) ORDER BY 1"
    )
    assert found == [("Made-up Quest",), ("Made-up Saga",)]


def test_two_editions_of_one_work_count_once_on_the_earliest_date(
    run: tuple[Path, PipelineStats],
) -> None:
    # user50 read works 1-5 in order, then shelved a second edition of work 1.
    out, stats = run
    assert stats.genres["young_adult"].positives.merged == 1
    held_out = _rows(
        f"SELECT work_id FROM '{out / 'split/test.parquet'}' WHERE user_id = 'user50'"
    )
    assert held_out == [("5",)]  # it would be work 1 if the later edition had counted


def test_same_day_books_are_not_clean(run: tuple[Path, PipelineStats]) -> None:
    # user51 added the last three books on one day, user52 only the last two.
    out, stats = run
    clean = {
        part: dict(
            _rows(
                f"SELECT user_id, clean FROM '{out / f'split/{part}.parquet'}' "
                "WHERE user_id IN ('user51', 'user52')"
            )
        )
        for part in ("validation", "test")
    }
    assert clean["validation"] == {"user51": False, "user52": True}
    assert clean["test"] == {"user51": False, "user52": False}
    assert 0 < stats.split.clean_test < stats.split.test_rows
    assert 0 < stats.split.clean_validation < stats.split.validation_rows


def test_row_counts_carry_through(run: tuple[Path, PipelineStats]) -> None:
    out, stats = run
    split = stats.split
    assert stats.fiction.positives_kept == stats.kcore.rows_in
    total = split.train_rows + split.validation_rows + split.test_rows
    assert stats.kcore.rows_out == split.rows_in == total
    assert _rows(f"SELECT count(*) FROM ({_all_splits(out)})") == [(total,)]


def test_missing_raw_files_are_all_listed_and_nothing_is_written(
    tmp_path: Path,
) -> None:
    (tmp_path / "raw").mkdir()
    shutil.copy(RAW / RAW_NAMES[0], tmp_path / "raw")
    with pytest.raises(MissingRawFiles) as error:
        run_pipeline(tmp_path / "raw", tmp_path / "out")
    message = str(error.value)
    assert all(name in message for name in RAW_NAMES[1:])
    assert RAW_NAMES[0] not in message
    assert "https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html" in message
    assert not (tmp_path / "out").exists()


def test_second_run_gives_the_same_results(
    run: tuple[Path, PipelineStats], tmp_path: Path
) -> None:
    first, stats = run
    assert run_pipeline(RAW, tmp_path) == stats
    for name in MERGED + SPLIT:
        a, b = f"SELECT * FROM '{first / name}'", f"SELECT * FROM '{tmp_path / name}'"
        for left, right in [(a, b), (b, a)]:
            assert _rows(f"SELECT count(*) FROM ({left} EXCEPT ALL {right})") == [(0,)]


def test_custom_input_folder_and_all_output_under_out(tmp_path: Path) -> None:
    shutil.copytree(RAW, tmp_path / "elsewhere")
    run_pipeline(tmp_path / "elsewhere", tmp_path / "out")
    assert sorted(p.name for p in (tmp_path / "elsewhere").iterdir()) == RAW_NAMES
    assert sorted(p.name for p in tmp_path.iterdir()) == ["elsewhere", "out"]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["interim", "split"]


def test_committed_fixture_matches_its_script(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("make_raw", FIXTURES / "make_raw.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.generate(tmp_path)
    assert sorted(p.name for p in RAW.iterdir()) == RAW_NAMES
    for name in RAW_NAMES:
        # Compare contents: compressed bytes can differ between zlib versions.
        new, committed = (tmp_path / name).read_bytes(), (RAW / name).read_bytes()
        assert gzip.decompress(new) == gzip.decompress(committed), name
