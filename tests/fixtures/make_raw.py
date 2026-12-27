"""Write a tiny, made-up copy of the raw Goodreads files. No real rows are used.

Run from the repo root: uv run python tests/fixtures/make_raw.py
"""

import gzip
import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

SEED = 7
RAW_DIR = Path(__file__).parent / "raw"
# Works 91-110 are in both genres, so the merge step has something to merge.
GENRE_WORKS = {"young_adult": range(1, 111), "fantasy_paranormal": range(91, 181)}
SECOND_EDITIONS = range(1, 6)  # Young Adult works with two editions
SHARED_POPULAR = range(91, 101)
POPULAR = [*range(1, 31), *SHARED_POPULAR, *range(121, 131)]
REGULAR_USERS, LIGHT_USERS = 40, 10
SERIES = {"Made-up Saga": range(1, 11), "Made-up Quest": range(121, 126)}


def _at(day: int, hour: int = 12) -> str:
    when = datetime(2015, 1, 1, tzinfo=UTC) + timedelta(days=day, hours=hour)
    return when.strftime("%a %b %d %H:%M:%S %z %Y")


def _date(rng: random.Random) -> str:
    return _at(rng.randrange(900), rng.randrange(24))


def _series_ids(work: int) -> list[str]:
    # As in the real files, every work has its own id, even within one series.
    return [f"9{work:03d}"] if any(work in works for works in SERIES.values()) else []


def _series() -> list[dict]:
    return [
        {
            "numbered": "true",
            "note": "",
            "description": f"Everything set in {name}.",
            "title": name,
            "series_works_count": str(len(works)),
            "series_id": series_id,
            "primary_work_count": str(len(works)),
        }
        for name, works in SERIES.items()
        for work in works
        for series_id in _series_ids(work)
    ]


def _book(work: int, edition: int = 0) -> dict:
    # Every 15th work is non-fiction, so the fiction filter has something to drop.
    shelf = "memoir" if work % 15 == 0 else "fantasy"
    return {
        "book_id": str(work * 10 + edition),
        "work_id": str(work),
        "title": f"Made-up Book {work}",
        "title_without_series": f"Made-up Book {work}",
        "description": f"A made-up description of book {work}.",
        "language_code": "eng",
        "publication_year": "2001",
        "ratings_count": str(1000 - work - edition),
        "average_rating": "4.0",
        "popular_shelves": [
            {"count": "50", "name": "to-read"},
            {"count": "9", "name": shelf},
        ],
        "series": _series_ids(work),
    }


def _books(genre: str) -> list[dict]:
    rows = [_book(w) for w in GENRE_WORKS[genre]]
    if genre == "young_adult":
        rows += [_book(w, edition=1) for w in SECOND_EDITIONS]
    return rows


def _interaction(user: str, work: int, added: str, is_read: bool = True) -> dict:
    return {
        "user_id": user,
        "book_id": str(work * 10),
        "is_read": is_read,
        "rating": 4 if is_read else 0,
        "date_added": added,
        "date_updated": added,
    }


def _history(rng: random.Random, user: str, regular: bool) -> list[dict]:
    works = rng.sample(POPULAR, 12 if regular else 3)
    if regular:  # two books that few others read, for the k-core step to remove
        works += rng.sample([w for w in range(31, 181) if w not in POPULAR], 2)
    return [_interaction(user, w, _date(rng)) for w in works]


def _fixed_histories() -> list[dict]:
    # Hand-written readers for rules the random ones never hit. All Young Adult.
    # user50 reads works 1-5 in order, then shelves a second edition of work 1.
    rows = [_interaction("user50", w, _at(w)) for w in range(1, 6)]
    rows.append(_interaction("user50", 1, _at(9)) | {"book_id": "11"})
    # user51 adds the last three books on one day, user52 the last two.
    rows += [_interaction("user51", w, _at(min(w, 5), hour=w)) for w in range(1, 8)]
    rows += [_interaction("user52", w, _at(min(w, 5), hour=w)) for w in range(1, 7)]
    return rows


def _interactions(rng: random.Random) -> dict[str, list[dict]]:
    files: dict[str, list[dict]] = {genre: [] for genre in GENRE_WORKS}
    for i in range(REGULAR_USERS + LIGHT_USERS):
        for row in _history(rng, f"user{i:02d}", i < REGULAR_USERS):
            work = int(row["book_id"]) // 10
            # A shared work is listed in both files, like a reader in both subsets.
            for genre, works in GENRE_WORKS.items():
                if work in works:
                    files[genre].append(row)
    files["young_adult"] += _fixed_histories()
    # A to-read row and an unusable date.
    files["young_adult"].append(_interaction("user00", 2, _date(rng), is_read=False))
    files["young_adult"].append(_interaction("user00", 3, ""))
    return files


def _write(path: Path, rows: list[dict]) -> None:
    text = "".join(json.dumps(r) + "\n" for r in rows)
    # mtime=0 and no stored name keep regenerated files from changing needlessly.
    with path.open("wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as f:
        f.write(text.encode())


def generate(out_dir: Path = RAW_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    interactions = _interactions(random.Random(SEED))
    for genre in GENRE_WORKS:
        _write(out_dir / f"goodreads_books_{genre}.json.gz", _books(genre))
        _write(out_dir / f"goodreads_interactions_{genre}.json.gz", interactions[genre])
    _write(out_dir / "goodreads_book_series.json.gz", _series())


if __name__ == "__main__":
    generate()
