# Data report

`make data` writes this file. Don't edit it by hand.

## Raw files

|  | Young Adult | Fantasy Paranormal |
| --- | ---: | ---: |
| Books (editions) | 93,398 | 258,585 |
| Interactions | 34,919,254 | 55,397,550 |
| Dropped: no usable date | 0 | 0 |
| Marked as read | 15,722,749 | 27,904,041 |
| Repeat editions merged | 101,683 | 182,976 |
| Positives (one per reader and work) | 15,621,066 | 27,721,065 |

## From positives to the final data

| After this step | Positives | Readers | Works |
| --- | ---: | ---: | ---: |
| Both genres added together | 43,342,131 |  | 156,939 |
| Each work and pair counted once | 36,259,947 |  | 147,425 |
| Fiction only | 35,617,583 | 700,596 | 138,782 |
| Works with at least 5 readers | 35,566,028 | 700,354 | 118,717 |

287 of the fiction works were never marked as read by anyone, so the last step drops them too.

## Works removed by the fiction rule

| Why | Works |
| --- | ---: |
| Only non-fiction tags | 736 |
| Both fiction and non-fiction tags | 4,540 |
| Neither kind of tag | 3,367 |

## Series

78,673 (66.3%) of the 118,717 works are in at least one of 29,583 series. Goodreads decides what a series is, so shared worlds like Discworld count too.

## Split

| Part | Rows | Clean slice |
| --- | ---: | ---: |
| Train | 34,471,088 |  |
| Validation | 547,470 | 333,312 (60.9%) |
| Test | 547,470 | 376,939 (68.9%) |

547,470 (78.2%) of the 700,354 readers have enough history to be evaluated. The rest stay in training. The clean slice is the readers whose held-out book was added on a later UTC day than every earlier book.

## How well-read the books are

Only training readers are counted.

| Training readers | Works | Validation books |
| --- | ---: | ---: |
| 0–4 | 1,801 (1.5%) | 1,477 (0.3%) |
| 5–19 | 47,439 (40.0%) | 12,910 (2.4%) |
| 20–99 | 41,843 (35.2%) | 33,943 (6.2%) |
| 100–999 | 22,867 (19.3%) | 96,578 (17.6%) |
| 1,000–9,999 | 4,326 (3.6%) | 167,505 (30.6%) |
| 10,000+ | 441 (0.4%) | 235,057 (42.9%) |
| **Cold (under 20)** | 49,240 (41.5%) | 14,387 (2.6%) |
