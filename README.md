<div align="center">

<img src="docs/assets/banner.svg" alt="Bifrost: a fiction recommender that measures when book text beats reader behaviour" width="100%">

![Python](https://img.shields.io/badge/Python-3.12-5c4033?style=flat-square&labelColor=1a1410&logo=python&logoColor=e9dcc0)
![DuckDB](https://img.shields.io/badge/DuckDB-Parquet-5c4033?style=flat-square&labelColor=1a1410&logo=duckdb&logoColor=e9dcc0)
![Status](https://img.shields.io/badge/Status-In%20development-6b2a33?style=flat-square&labelColor=1a1410)

**Give it a reader's shelf. Get ranked books back, with a reason for each.**
Then find out, with real numbers, whether the book's *text* actually helped.

</div>

<img src="docs/assets/divider.svg" alt="" width="100%">

## Prologue

I read a lot, and my favourites are character-driven: *Sword of Kaigen*, *The Goldfinch*, *Norwegian Wood*. Recommenders keep pushing me bestsellers. They learn from what readers *do*, so they lean on popular books and have nothing to say about a new book that nobody has read yet. That gap is called the **cold-start problem**.

Bifrost is my attempt to measure it properly, not just demo it. In Norse myth, Bifrost is the bridge between worlds. Here it joins two ways of knowing a book: what readers *did* with it, and what the book *says*.

## The question

> **When does book text (descriptions and reviews) help a recommender more than reader behaviour alone?**

My hypothesis is that text helps most for books with very few readers. It may be wrong, and I'll report whichever result the data gives. A negative result counts.

<img src="docs/assets/divider.svg" alt="" width="100%">

## Chapters

| | Chapter | Status |
|---|---|---|
| ● | **Setup and decisions:** spec, rules, genre, split design | Done |
| ● | **Ingest:** raw Goodreads files into typed Parquet with DuckDB | Done |
| ● | **Data pipeline:** positives, merging editions and genres, fiction filter, data report | Done |
| ● | **Split:** per-reader split by time, with leak checks | Done |
| ○ | **Five models:** popularity, item-kNN, matrix factorization, text, hybrid | Planned |
| ○ | **Evaluation:** NDCG@20 and Recall@20 with bootstrap confidence intervals | Planned |
| ○ | **Serving and demo:** FastAPI, HNSW index, Gradio page | Planned |

*● done, ◐ in progress, ○ not started.*

There are **no model results yet**, so there's no results table here. It will go in when the numbers exist and can be reproduced with one command.

<img src="docs/assets/divider.svg" alt="" width="100%">

## The data

Two Goodreads genres, **Young Adult** and **Fantasy & Paranormal**, combined into one fiction data set. The raw files hold about 90 million interactions. Roughly half are "want to read", which I don't count. What's left is *positives*: one reader who read one book.

| After this step | Positives | Books |
|---|---:|---:|
| Both genres added together | 43,342,131 | 156,939 |
| Each reader and book counted once | 36,259,947 | 147,425 |
| Fiction only | 35,617,583 | 138,782 |
| Books with at least 5 readers | **35,566,028** | **118,717** |

- **Counting once matters.** The genres share books and readers, so adding them together would count 7 million positives twice.
- **700,354 readers** remain, and 547,470 of them have read enough to be evaluated.
- **Rarely-read books are easy to miss.** 41.5% of the books are cold (under 20 training readers), but only 2.6% of the validation books are. One overall average would hide them, so I'll report results by how well-read a book is.

Every number comes from the [data report](results/data_stats.md) that `make data` writes, and a test fails if this section and the report disagree. The full run takes about a minute on my laptop (Apple M5 Pro).

<img src="docs/assets/divider.svg" alt="" width="100%">

## Marginalia

Every significant choice is logged in [`DECISIONS.md`](DECISIONS.md) with the alternatives I rejected and what would change my mind. Three that shape the project:

1. **Split by time, per reader.** Each reader's last book is the test, the one before is for tuning, and the rest is for training. A random split would let a model learn from a reader's future. [Why](DECISIONS.md#2026-11-11-train-validation-and-test-split).
2. **Check my own split for tricks.** On the small development set, 29.4% of readers added their last two books on the same day, so "last" is partly arbitrary for them. I kept the rule and report every metric twice, on everyone and on a clean slice. [Why](DECISIONS.md#2026-11-13-same-day-ties-in-the-split).
3. **Public data only.** The UCSD Goodreads Book Graph, Open Library and my own reading export. No pirated books. [Why](DECISIONS.md#2026-11-10-public-datasets-only).

The full design is in [`SPEC.md`](SPEC.md).

<img src="docs/assets/divider.svg" alt="" width="100%">

## The cast

1. **Popularity:** recommend the most-read books. The baseline everything must beat.
2. **Item-kNN:** "readers who read X also read Y".
3. **Matrix factorization:** readers and books as vectors, scored by a dot product.
4. **Text embeddings:** score books by how close their descriptions are to the reader's shelf.
5. **Hybrid:** blend the behaviour and text scores, leaning on text when a book has few readers.

All five sit behind one interface, so they're compared on the same split with the same metrics.

## The reading room

You need [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run pytest
```

`make data` runs the whole data pipeline, from ingest to the train, validation and test split. You also need `make`. To try it on a tiny made-up dataset, with no downloads:

```bash
make data RAW_DIR=tests/fixtures/raw OUT_DIR=data/sample
```

For the real run, first download the books and interactions files for **Young Adult** and **Fantasy & Paranormal** from the [UCSD Book Graph](https://mengtingwan.github.io/data/goodreads.html) (a manual step, several gigabytes) and put all four in `data/raw/`. Keep their original names. Then:

```bash
make data
```

If your files are somewhere else, use `make data RAW_DIR=/path/to/files`. `make eval` and `make serve` are placeholders for now.

<img src="docs/assets/divider.svg" alt="" width="100%">

## Side quests

Games and stories that shaped how I think: **God of War**, **Uncharted**, **Batman** and **Marvel**. Books I'd hand to anyone: *Sword of Kaigen*, *The Goldfinch*, *Norwegian Wood*.

*God of War and Uncharted belong to Sony Interactive Entertainment, Batman to DC, and Marvel to Marvel Entertainment. This project is a fan's homage and isn't affiliated with or endorsed by any of them. The artwork here is original and uses none of their characters, logos or art.*

## Find me

**Atharv Pandey**, first-year Software Engineering student at the University of Waterloo.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Atharv%20Pandey-5c4033?style=flat-square&labelColor=1a1410&logo=linkedin&logoColor=e9dcc0)](https://www.linkedin.com/in/atharv-pandey-946992349)
[![Email](https://img.shields.io/badge/Email-atharvpandey008%40gmail.com-5c4033?style=flat-square&labelColor=1a1410&logo=gmail&logoColor=e9dcc0)](mailto:atharvpandey008@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-atharv--pandey--08-5c4033?style=flat-square&labelColor=1a1410&logo=github&logoColor=e9dcc0)](https://github.com/atharv-pandey-08)
