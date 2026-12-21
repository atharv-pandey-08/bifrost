# Validation results

`make eval` writes this file. Don't edit it by hand.

Each model ranks all 118,717 books for 547,470 readers, leaving out the books they've already read. The score is where the one held-out book lands in the top 20. Brackets show 95% bootstrap intervals. Groups count the held-out book's training readers. These are validation results; the test split hasn't been used.

## Overall

| Model | NDCG@20 | Recall@20 | Catalogue coverage | Mean readers of a recommended book |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 0.0567 (0.0563 to 0.0572) | 0.1288 (0.1279 to 0.1297) | 0.14% | 137,389 |

## NDCG@20 by slice

| Held-out book | Readers | Popularity |
| --- | ---: | ---: |
| All readers | 547,470 | 0.0567 (0.0563 to 0.0572) |
| Clean slice | 333,312 | 0.0371 (0.0366 to 0.0376) |
| Cold (under 20) | 14,387 | 0.0000 (0.0000 to 0.0000) |
| 0–4 | 1,477 | 0.0000 (0.0000 to 0.0000) |
| 5–19 | 12,910 | 0.0000 (0.0000 to 0.0000) |
| 20–99 | 33,943 | 0.0000 (0.0000 to 0.0000) |
| 100–999 | 96,578 | 0.0000 (0.0000 to 0.0000) |
| 1,000–9,999 | 167,505 | 0.0000 (0.0000 to 0.0000) |
| 10,000+ | 235,057 | 0.1321 (0.1312 to 0.1331) |

## Recall@20 by slice

| Held-out book | Readers | Popularity |
| --- | ---: | ---: |
| All readers | 547,470 | 0.1288 (0.1279 to 0.1297) |
| Clean slice | 333,312 | 0.0853 (0.0843 to 0.0862) |
| Cold (under 20) | 14,387 | 0.0000 (0.0000 to 0.0000) |
| 0–4 | 1,477 | 0.0000 (0.0000 to 0.0000) |
| 5–19 | 12,910 | 0.0000 (0.0000 to 0.0000) |
| 20–99 | 33,943 | 0.0000 (0.0000 to 0.0000) |
| 100–999 | 96,578 | 0.0000 (0.0000 to 0.0000) |
| 1,000–9,999 | 167,505 | 0.0000 (0.0000 to 0.0000) |
| 10,000+ | 235,057 | 0.3000 (0.2981 to 0.3019) |
