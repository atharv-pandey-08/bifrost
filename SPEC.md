# Bifrost: Spec

Last updated: 2026-12-21. This is a living document. Change it when a decision changes, and log why in DECISIONS.md.

## What it does

Bifrost recommends fiction books from a reader's reading history (their "shelf") and gives a reason for each recommendation. It compares five recommender models on the same held-out data, then serves the results through a small API and a demo page.

## The question

When does book text (descriptions and reviews) help a recommender more than reader behaviour alone?

Hypothesis: text helps most for cold-start books, meaning books with very few reader interactions. This may turn out to be wrong, and I will report whichever result the data gives.

## Data (all public)

- UCSD Goodreads Book Graph: the Young Adult subset (34,919,254 interactions, 93,398 books) and the Fantasy & Paranormal subset (55,397,550 interactions, 258,585 books), combined into one data set. Each work is counted once, so the 9,514 works in both subsets are not double-counted. ([why](DECISIONS.md#2026-11-17-merging-data-sets-into-one-big-one), [why Young Adult](DECISIONS.md#2026-11-13-young-adult-as-the-main-genre))
- Open Library, to match titles from my own reading history.
- My own Book Tracker CSV, for a personal demo.
- Poetry is the development subset, used to build and debug the pipeline.
- Fiction only: a work is kept if its top 10 shelves, counting any shelves tied with the 10th, include a fiction tag and no non-fiction tag. Works with both kinds of tag, or with neither, are dropped. This leaves 138,782 works, and 35,617,583 positives from 700,596 readers (138,495 distinct works appear in those positives). The tag lists live in the code. ([why](DECISIONS.md#2026-11-17-what-counts-as-fiction))
- Work filter: works with fewer than 5 positives are dropped. There is no minimum per reader at this step, so light readers stay. It runs before the split, so validation and test rows count toward the 5 (a mild form of leakage). This leaves 35,566,028 positives, 700,354 readers and 118,717 works. ([why](DECISIONS.md#2026-11-30-drop-works-with-fewer-than-5-readers-keep-light-readers))

## Data pipeline

`make data` runs ingest, positives, the fiction merge, the work filter and the split, and writes to `data/interim/` and `data/split/`. The four raw Goodreads files are downloaded by hand into `data/raw/` (or `RAW_DIR`). A tiny made-up dataset in `tests/fixtures/raw/` runs the same chain without downloads.

## Models (five, behind one shared interface)

A model learns from training shelves, then gets a shelf and scores every book. The evaluator removes books already read and settles ties. ([why](DECISIONS.md#2026-12-21-one-interface-for-all-models)) Models 1 and 2 are built.

1. Popularity baseline: recommend the most-read books.
2. Item-kNN: "readers who read X also read Y". Settings come from `make tune`. ([why](DECISIONS.md#2026-12-21-how-item-knn-measures-similarity))
3. Matrix factorization (ALS or BPR).
4. Text-embedding model: score books by text similarity to the reader's shelf.
5. Hybrid: blend collaborative and text scores.

## Evaluation

- Per-user temporal split: train on earlier books, test on later ones.
- Metrics: NDCG@20, Recall@20, catalog coverage, mean popularity of recommendations. Models rank the whole catalogue, minus the books already in the reader's training history. ([why](DECISIONS.md#2026-12-21-how-models-are-scored))
- Slice results by how many training interactions each test book has (cold-start versus popular). Cold means fewer than 20 training readers. A work that passed the work filter can have fewer than 5 in training, or none. ([why](DECISIONS.md#2026-12-21-what-counts-as-a-cold-start-book))
- Bootstrap 95% confidence intervals over users. Two models are compared on the difference per user.
- Tune on the validation split. Run the test split once, at the end.
- Current validation results (2026-12-21): NDCG@20 is 0.0567 for popularity and 0.1781 for item-kNN. On cold books it's 0.0000 and 0.0580. `make eval` writes the full tables to `results/validation.md`.

### Interaction rules

- Positive interaction: is_read = 1, any rating. A read book with rating = 0 counts; unread rows are not used. ([why](DECISIONS.md#2026-11-11-positive-interaction))
- Works, not editions: positives are counted per reader and work, so two editions of one book count once, on the earliest date_added. A reader who appears in both subsets gets one combined history. ([why](DECISIONS.md#2026-11-17-merge-editions-and-keep-the-earliest-row))
- Order: by date_added, with ties broken by date_updated, then work_id compared as a number (the split works on works, which have no single book_id). This makes the order repeatable but does not show which book was read first. Within one work, editions still tie-break on book_id. Rows with no date_added are dropped and counted. ([why dates](DECISIONS.md#2026-11-11-ordering-timestamp), [why work_id](DECISIONS.md#2026-11-30-work_id-as-the-last-tie-break-in-the-split))
- Split: per user, the last positive is test, the second-to-last is validation, and the rest is train. ([why](DECISIONS.md#2026-11-11-train-validation-and-test-split))
- Minimum history: 5 positives (after the work filter) to be evaluated. Users with fewer stay in train only. ([why](DECISIONS.md#2026-11-11-minimum-user-history))
- Same-day ties: report every metric on all evaluated users and on a clean slice where the held-out book was added on a later UTC day than every earlier positive. ([why](DECISIONS.md#2026-11-13-same-day-ties-in-the-split))
- Split output: separate train, validation and test files, with a `clean` column on validation and test. Order, clean flags and row counts are checked before any file is written. Rule: the test file may only be touched through `eval/final_run.py` (not built yet).
- Current split (2026-11-30): 34,471,088 train rows, 547,470 validation and 547,470 test (one each per evaluated reader). The clean slice is 376,939 readers (68.9%) for test and 333,312 (60.9%) for validation.

## Serving

- FastAPI with /recommend and /explain endpoints.
- Approximate nearest-neighbour index (HNSW).
- Latency target: p95 under 50 ms. This is a first guess and will be revised once I measure the baseline.

## Success criteria

- [ ] make data, make eval and make serve each work from a fresh clone
- [ ] A results table with confidence intervals for all five models
- [ ] At least one clear finding about cold-start books, or an honest negative result
- [ ] Tests and CI passing
- [ ] A live demo and a 2-minute video
- [ ] Every number on my resume can be reproduced with one command

## Non-goals

- No frontend beyond a Gradio demo page
- No user accounts or database server
- No pirated or copyrighted full-text book files
- No claims the data does not support

## Dates

- Dec 1, 2026: checkpoint. The data pipeline must run end to end, otherwise I switch the project to spoiler detection. **Passed on Nov 30:** `make data` ran from a fresh clone on the same computer, using already downloaded raw files.
- Jan 18, 2027: resume-ready, before WaterlooWorks Cycle 1 Posting A closes (Jan 19, 9 a.m.).
