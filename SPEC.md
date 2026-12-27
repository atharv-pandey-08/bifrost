# Bifrost: Spec

Last updated: 2026-12-26. This is a living document. Change it when a decision changes, and log why in DECISIONS.md.

## What it does

Bifrost recommends fiction books from a reader's reading history (their "shelf") and gives a reason for each recommendation. It compares five recommender models on the same held-out data, and shows them side by side in a demo page that runs in the browser.

## The question

When does a book's description help a recommender more than reader behaviour alone?

Hypothesis: text helps most for books with very few readers. This may turn out to be wrong, and I will report whichever result the data gives. Reviews are left out on purpose, because a new book doesn't have any. ([why](DECISIONS.md#2026-12-26-descriptions-only-no-reviews))

## Data (all public)

- UCSD Goodreads Book Graph: the Young Adult subset (34,919,254 interactions, 93,398 books) and the Fantasy & Paranormal subset (55,397,550 interactions, 258,585 books), combined into one data set. Each work is counted once, so the 9,514 works in both subsets are not double-counted. ([why](DECISIONS.md#2026-11-17-merging-data-sets-into-one-big-one), [why Young Adult](DECISIONS.md#2026-11-13-young-adult-as-the-main-genre))
- The Goodreads series file, which says which books belong together. 78,673 works (66.3%) are in at least one of 29,583 series. ([why](DECISIONS.md#2026-12-26-which-books-share-a-series))
- The data is for academic use and can't be redistributed, so the repo and the demo never include raw rows, descriptions or anyone's reading history.
- Open Library, to match titles from my own reading history.
- My own Book Tracker CSV, for a personal demo.
- Poetry is the development subset, used to build and debug the pipeline.
- Fiction only: a work is kept if its top 10 shelves, counting any shelves tied with the 10th, include a fiction tag and no non-fiction tag. Works with both kinds of tag, or with neither, are dropped. This leaves 138,782 works, and 35,617,583 positives from 700,596 readers (138,495 distinct works appear in those positives). The tag lists live in the code. ([why](DECISIONS.md#2026-11-17-what-counts-as-fiction))
- Work filter: works with fewer than 5 positives are dropped. There is no minimum per reader at this step, so light readers stay. It runs before the split, so validation and test rows count toward the 5 (a mild form of leakage). This leaves 35,566,028 positives, 700,354 readers and 118,717 works. ([why](DECISIONS.md#2026-11-30-drop-works-with-fewer-than-5-readers-keep-light-readers))

## Data pipeline

`make data` runs ingest, positives, the fiction merge, the work filter, the series step and the split, and writes to `data/interim/` and `data/split/`. The five raw Goodreads files are downloaded by hand into `data/raw/` (or `RAW_DIR`). A tiny made-up dataset in `tests/fixtures/raw/` runs the same chain without downloads.

## Models (five, behind one shared interface)

A model learns from training shelves, then gets a shelf and scores every book. The evaluator removes books already read, removes started series in the discovery test, and settles ties. ([why](DECISIONS.md#2026-12-21-one-interface-for-all-models)) Models 1 and 2 are built.

1. Popularity baseline: recommend the most-read books.
2. Item-kNN: "readers who read X also read Y". Settings come from `make tune`. ([why](DECISIONS.md#2026-12-21-how-item-knn-measures-similarity))
3. Matrix factorization, using the `implicit` package: learn a short list of numbers for every reader and book, then match them.
4. Text: score books by how close their descriptions are to the reader's shelf.
5. Hybrid: blend behaviour and text scores, leaning on text when a book has few readers.

## Evaluation

- Per-user temporal split: train on earlier books, test on later ones.
- **Discovery test (the main one):** only readers whose held-out book is outside every series they had started, and books from those series can't be recommended. All tuning uses this test. ([why](DECISIONS.md#2026-12-26-judge-the-models-on-discovery))
- **Standard test (next to it):** every evaluated reader, and any book they haven't read.
- **Date-based test (planned, after the five models):** train on everything before July 1, 2016 and test on each reader's next book. It measures books that were new at the time. ([why](DECISIONS.md#2026-12-26-a-second-test-by-date-for-books-that-are-really-new))
- Metrics: NDCG@20, Recall@20, catalog coverage, mean popularity of recommendations. Models rank the whole catalogue, minus the books already in the reader's training history. ([why](DECISIONS.md#2026-12-21-how-models-are-scored))
- Slice results by how many training readers each held-out book has. Cold means fewer than 20, which is rarely read but not always new. A work that passed the work filter can have fewer than 5 in training, or none. ([why](DECISIONS.md#2026-12-21-what-counts-as-a-cold-start-book))
- Bootstrap 95% confidence intervals over users. Two models are compared on the difference per user.
- Tune on the validation split. Run the test split once, at the end.
- `make eval` writes the current validation results to [`results/validation.md`](results/validation.md).

### Interaction rules

- Positive interaction: is_read = 1, any rating. A read book with rating = 0 counts; unread rows are not used. ([why](DECISIONS.md#2026-11-11-positive-interaction))
- Works, not editions: positives are counted per reader and work, so two editions of one book count once, on the earliest date_added. A reader who appears in both subsets gets one combined history. ([why](DECISIONS.md#2026-11-17-merge-editions-and-keep-the-earliest-row))
- Order: by date_added, with ties broken by date_updated, then work_id compared as a number (the split works on works, which have no single book_id). This makes the order repeatable but does not show which book was read first. Within one work, editions still tie-break on book_id. Rows with no date_added are dropped and counted. ([why dates](DECISIONS.md#2026-11-11-ordering-timestamp), [why work_id](DECISIONS.md#2026-11-30-work_id-as-the-last-tie-break-in-the-split))
- Split: per user, the last positive is test, the second-to-last is validation, and the rest is train. ([why](DECISIONS.md#2026-11-11-train-validation-and-test-split))
- Minimum history: 5 positives (after the work filter) to be evaluated. Users with fewer stay in train only. ([why](DECISIONS.md#2026-11-11-minimum-user-history))
- Same-day ties: report every metric on all evaluated users and on a clean slice where the held-out book was added on a later UTC day than every earlier positive. ([why](DECISIONS.md#2026-11-13-same-day-ties-in-the-split))
- Split output: separate train, validation and test files, with a `clean` column on validation and test. Order, clean flags and row counts are checked before any file is written. Rule: the test file may only be touched through `eval/final_run.py` (not built yet).
- Current split (2026-11-30): 34,471,088 train rows, 547,470 validation and 547,470 test (one each per evaluated reader). The clean slice is 376,939 readers (68.9%) for test and 333,312 (60.9%) for validation.

## Demo

- A page on my website: pick a few books, get recommendations with a reason for each, and switch between models to see how they differ. ([why](DECISIONS.md#2026-12-26-the-demo-runs-in-the-browser))
- It runs in the browser from small model files, so there's no server to wait for or pay for.
- Target: results in under 50 ms after picking a book, and a first load under 5 MB. These are first guesses, to be checked once it's built.

## Success criteria

- [ ] `make data`, `make tune` and `make eval` each work from a fresh clone, and GitHub checks that on every push
- [ ] A results table with confidence intervals for all five models, on the discovery and the standard test
- [ ] A date-based test for books that were new at the time
- [ ] At least one clear finding about when text helps, or an honest negative result
- [ ] A live demo, and a 2-minute video if there's time
- [ ] Every number on my resume can be reproduced with one command

## Non-goals

- No frontend beyond one demo page
- No server, user accounts or database
- No pirated or copyrighted full-text book files
- No claims the data does not support

## Dates

- Dec 1, 2026: checkpoint. The data pipeline must run end to end, otherwise I switch the project to spoiler detection. **Passed on Nov 30:** `make data` ran from a fresh clone on the same computer, using already downloaded raw files.
- Jan 8, 2027: finished and resume-ready, before co-op postings open on Jan 9. The first posting closes on Jan 19 at 9 a.m.
