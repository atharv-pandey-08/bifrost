# Data notes

What I noticed while exploring the raw Goodreads files, mostly on Poetry, the small development set. The final numbers for the real data are in the [data report](results/data_stats.md).

- The books file has 29 fields and the interactions file has 10.
- `work_id` matters because it groups the editions of one book together.
- A rating of 0 means the reader hasn't rated the book. 55% of the rows are 0.
- `date_added` is useful. `review_id` is noise.
- There are no duplicate (reader, book) pairs in the poetry interactions (0 of 2,734,350 rows).
- The median user has 3 interactions (377,799 users), and the median reader has 2 reads (282,414 readers).
- 24.9% of books (9,074 of 36,514) have fewer than 5 interactions, so rarely-read books are a real group even before filtering.
- A `series` id in the books file stands for one book's place in one series, so two books of the same series never share an id. The series file says which series each id belongs to.
