<div align="center">

<img src="docs/assets/banner.svg" alt="Bifrost: a fiction recommender that measures when book text beats reader behaviour" width="100%">

![Python](https://img.shields.io/badge/Python-3.12-5c4033?style=flat-square&labelColor=1a1410&logo=python&logoColor=e9dcc0)
![DuckDB](https://img.shields.io/badge/DuckDB-Parquet-5c4033?style=flat-square&labelColor=1a1410&logo=duckdb&logoColor=e9dcc0)
![Status](https://img.shields.io/badge/Status-In%20development-6b2a33?style=flat-square&labelColor=1a1410)

**Give it a reader's shelf. Get ranked books back, with a reason for each.**
Then find out, with real numbers, whether the book's *description* actually helped.

</div>

<img src="docs/assets/divider.svg" alt="" width="100%">

## Prologue

I read a lot, and my favourites are character-driven: *Sword of Kaigen*, *The Goldfinch*, *Norwegian Wood*. Recommenders keep pushing me bestsellers. They learn from what readers *do*, so they lean on popular books and have nothing to say about a new book that nobody has read yet. That gap is called the **cold-start problem**.

Bifrost is my attempt to measure it properly, not just demo it. In Norse myth, Bifrost is the bridge between worlds. Here it joins two ways of knowing a book: what readers *did* with it, and what the book *says*.

## The question

> **When does a book's description help a recommender more than reader behaviour alone?**

My hypothesis is that it helps most for books with very few readers. It may be wrong, and I'll report whichever result the data gives. A negative result counts.

<img src="docs/assets/divider.svg" alt="" width="100%">

## Results so far

Two of the five models are built. For each reader, a model ranks all 118,717 books except the ones they've already read. The score is where one hidden book, one the reader really did read, lands in the top 20.

The main test is **discovery**. It leaves out every series the reader had already started, because nobody needs help finding book 4. That leaves 345,066 readers.

| Model | NDCG@20 | Recall@20 | Recall@20, cold books | Catalogue covered |
|---|---:|---:|---:|---:|
| Popularity | 0.0481 | 0.1066 | 0.0000 | 0.19% |
| Item-kNN | **0.0731** | **0.1638** | **0.0664** | 56.74% |

"Readers who read X also read Y" (item-kNN) finds the hidden book about one time in six. Recommending bestsellers manages one in nine.

<img src="results/recall_by_readers.svg" alt="Line chart of how often each model puts the hidden book in its top 20, by how many readers the book has. Both models do far better on the most-read books than on any other group, and popularity finds nothing outside that group." width="100%">

- **Series flatter a recommender.** On the standard test, where any unread book counts, item-kNN's Recall is 0.3043, nearly twice as high. But 37.0% of those hidden books continue a series the reader had started, and they give it 76.6% of its hits. [Why discovery comes first](DECISIONS.md#2026-12-26-judge-the-models-on-discovery).
- **Everything below the bestsellers is hard.** Item-kNN's Recall is 0.3190 for books with 10,000+ readers. In every other group it's between 0.0484 and 0.0813. That gap is wider than I expected, and it's what the text model has to close.
- **Some hidden books are easier to guess.** Many readers shelve several books on one day. On the clean slice, where the hidden book came on a later day than everything before it, item-kNN's NDCG is 0.0540, not 0.0731. I report both.
- **Cold doesn't mean new.** A cold book has under 20 training readers, but it may have been out for years. A test on books that were new at the time comes after the five models. [Why](DECISIONS.md#2026-12-26-a-second-test-by-date-for-books-that-are-really-new).

These are validation scores, the ones I tune on. The test split stays closed until the end. The [full tables](results/validation.md) have 95% confidence intervals and every group of books. `make eval` writes them and the chart, and a test fails if this section disagrees.

<img src="docs/assets/divider.svg" alt="" width="100%">

## Chapters

| | Chapter | Status |
|---|---|---|
| ● | **Setup and decisions:** spec, rules, genre, split design | Done |
| ● | **Ingest:** raw Goodreads files into typed Parquet with DuckDB | Done |
| ● | **Data pipeline:** positives, merging editions and genres, fiction filter, series, data report | Done |
| ● | **Split:** per-reader split by time, with leak checks | Done |
| ● | **Evaluation:** full-catalogue ranking, a discovery test, NDCG@20 and Recall@20 with bootstrap confidence intervals | Done |
| ◐ | **Five models:** popularity and item-kNN are built; matrix factorization, text and hybrid are next | In progress |
| ○ | **New-book test:** train on everything before July 2016, then test on what readers picked next | Planned |
| ○ | **Final test run:** once, on the untouched test split | Planned |
| ○ | **Demo:** a page that recommends books in your browser and shows how the models differ | Planned |

*● done, ◐ in progress, ○ not started.*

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
- **Rarely-read books are easy to miss.** 41.5% of the books are cold (under 20 training readers), but only 2.6% of the validation books are. One overall average would hide them, so I report results by how well-read a book is.
- **Series are everywhere.** 66.3% of the books belong to at least one.

Every number comes from the [data report](results/data_stats.md) that `make data` writes, and a test fails if this section and the report disagree. The full run takes about a minute on my laptop (Apple M5 Pro).

The data comes from the [UCSD Book Graph](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html), which is for academic use and can't be passed on. So this repo has only code, totals and scores: no raw rows, no descriptions and nobody's reading history.

<img src="docs/assets/divider.svg" alt="" width="100%">

## Marginalia

Every significant choice is logged in [`DECISIONS.md`](DECISIONS.md) with the alternatives I rejected and what would change my mind. Three that shape the project:

1. **Ask why a score is good.** Item-kNN looked great on the usual test. Then I checked where its hits came from, and most were the next book in a series. Now the main test leaves those out, and every model is tuned on it. [Why](DECISIONS.md#2026-12-26-judge-the-models-on-discovery).
2. **Split by time, per reader.** Each reader's last book is the test, the one before is for tuning, and the rest is for training. A random split would let a model learn from a reader's future. [Why](DECISIONS.md#2026-11-11-train-validation-and-test-split).
3. **Check my own split for tricks.** Only 68.9% of readers shelved their test book on a later day than everything before it. For the others, "last" is partly luck. I kept the rule and report every metric twice, on everyone and on a clean slice. [Why](DECISIONS.md#2026-11-13-same-day-ties-in-the-split).

The full design is in [`SPEC.md`](SPEC.md).

<img src="docs/assets/divider.svg" alt="" width="100%">

## The cast

1. **Popularity:** recommend the most-read books. The baseline everything must beat.
2. **Item-kNN:** "readers who read X also read Y".
3. **Matrix factorization:** learn a short list of numbers for every reader and every book, then match them.
4. **Text:** score books by how close their descriptions are to the reader's shelf.
5. **Hybrid:** blend the behaviour and text scores, leaning on text when a book has few readers.

All five sit behind one interface, so they're compared on the same split with the same metrics.

## The reading room

You need [uv](https://docs.astral.sh/uv/), Python 3.12 and `make`.

```bash
uv sync
uv run pytest
```

**Try it on made-up data.** This runs the whole project in a few seconds, with no downloads. GitHub runs the same commands on every push.

```bash
make data RAW_DIR=tests/fixtures/raw OUT_DIR=data/sample
make tune OUT_DIR=data/sample
make eval OUT_DIR=data/sample
```

**Run it on the real data.** Download five files from the [UCSD Book Graph](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html): the books and interactions files for Young Adult and for Fantasy & Paranormal, and the book series file. It's several gigabytes. Put them in `data/raw/` with their original names, or use `make data RAW_DIR=/path/to/files`.

```bash
make data
make eval
```

`make data` takes about a minute on my laptop, and `make eval` under two. `make tune` tries 56 item-kNN settings and writes [the comparison](results/item_knn_tuning.md).

<img src="docs/assets/divider.svg" alt="" width="100%">

## Side quests

Games and stories that shaped how I think: **God of War**, **Uncharted**, **Batman** and **Marvel**. Books I'd hand to anyone: *Sword of Kaigen*, *The Goldfinch*, *Norwegian Wood*.

*God of War and Uncharted belong to Sony Interactive Entertainment, Batman to DC, and Marvel to Marvel Entertainment. This project is a fan's homage and isn't affiliated with or endorsed by any of them. The artwork here is original and uses none of their characters, logos or art.*

## Find me

**Atharv Pandey**, first-year Software Engineering student at the University of Waterloo.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Atharv%20Pandey-5c4033?style=flat-square&labelColor=1a1410&logo=linkedin&logoColor=e9dcc0)](https://www.linkedin.com/in/atharvpandey08/)
[![Email](https://img.shields.io/badge/Email-atharvpandey008%40gmail.com-5c4033?style=flat-square&labelColor=1a1410&logo=gmail&logoColor=e9dcc0)](mailto:atharvpandey008@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-atharv--pandey--08-5c4033?style=flat-square&labelColor=1a1410&logo=github&logoColor=e9dcc0)](https://github.com/atharv-pandey-08)
