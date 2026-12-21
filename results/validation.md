# Validation results

`make eval` writes this file. Don't edit it by hand.

Each model ranks all 118,717 books for 547,470 readers, leaving out the books they've already read. The score is where the one held-out book lands in the top 20. Brackets show 95% bootstrap intervals. Groups count the held-out book's training readers. These are validation results; the test split hasn't been used.

## Overall

| Model | NDCG@20 | Recall@20 | Catalogue coverage | Mean readers of a recommended book |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 0.0567 (0.0563 to 0.0572) | 0.1288 (0.1279 to 0.1297) | 0.14% | 137,389 |
| Item-kNN | 0.1781 (0.1773 to 0.1789) | 0.3132 (0.3119 to 0.3144) | 77.11% | 41,175 |

## NDCG@20 by slice

| Held-out book | Readers | Popularity | Item-kNN |
| --- | ---: | ---: | ---: |
| All readers | 547,470 | 0.0567 (0.0563 to 0.0572) | 0.1781 (0.1773 to 0.1789) |
| Clean slice | 333,312 | 0.0371 (0.0366 to 0.0376) | 0.1098 (0.1089 to 0.1106) |
| Cold (under 20) | 14,387 | 0.0000 (0.0000 to 0.0000) | 0.0580 (0.0551 to 0.0612) |
| 0–4 | 1,477 | 0.0000 (0.0000 to 0.0000) | 0.0387 (0.0316 to 0.0465) |
| 5–19 | 12,910 | 0.0000 (0.0000 to 0.0000) | 0.0602 (0.0570 to 0.0635) |
| 20–99 | 33,943 | 0.0000 (0.0000 to 0.0000) | 0.0778 (0.0756 to 0.0801) |
| 100–999 | 96,578 | 0.0000 (0.0000 to 0.0000) | 0.0991 (0.0976 to 0.1006) |
| 1,000–9,999 | 167,505 | 0.0000 (0.0000 to 0.0000) | 0.1395 (0.1383 to 0.1408) |
| 10,000+ | 235,057 | 0.1321 (0.1312 to 0.1331) | 0.2598 (0.2584 to 0.2612) |

## Recall@20 by slice

| Held-out book | Readers | Popularity | Item-kNN |
| --- | ---: | ---: | ---: |
| All readers | 547,470 | 0.1288 (0.1279 to 0.1297) | 0.3132 (0.3119 to 0.3144) |
| Clean slice | 333,312 | 0.0853 (0.0843 to 0.0862) | 0.2156 (0.2141 to 0.2170) |
| Cold (under 20) | 14,387 | 0.0000 (0.0000 to 0.0000) | 0.1184 (0.1134 to 0.1240) |
| 0–4 | 1,477 | 0.0000 (0.0000 to 0.0000) | 0.0819 (0.0684 to 0.0961) |
| 5–19 | 12,910 | 0.0000 (0.0000 to 0.0000) | 0.1226 (0.1172 to 0.1284) |
| 20–99 | 33,943 | 0.0000 (0.0000 to 0.0000) | 0.1545 (0.1507 to 0.1584) |
| 100–999 | 96,578 | 0.0000 (0.0000 to 0.0000) | 0.1923 (0.1897 to 0.1948) |
| 1,000–9,999 | 167,505 | 0.0000 (0.0000 to 0.0000) | 0.2679 (0.2657 to 0.2701) |
| 10,000+ | 235,057 | 0.3000 (0.2981 to 0.3019) | 0.4300 (0.4279 to 0.4320) |

## NDCG@20 compared with Popularity

The average difference per reader. An interval that stays above zero means the model is better, beyond chance.

| Held-out book | Readers | Item-kNN |
| --- | ---: | ---: |
| All readers | 547,470 | +0.1213 (+0.1205 to +0.1221) |
| Clean slice | 333,312 | +0.0727 (+0.0718 to +0.0735) |
| Cold (under 20) | 14,387 | +0.0580 (+0.0551 to +0.0612) |
| 0–4 | 1,477 | +0.0387 (+0.0316 to +0.0465) |
| 5–19 | 12,910 | +0.0602 (+0.0570 to +0.0635) |
| 20–99 | 33,943 | +0.0778 (+0.0756 to +0.0801) |
| 100–999 | 96,578 | +0.0991 (+0.0976 to +0.1006) |
| 1,000–9,999 | 167,505 | +0.1395 (+0.1383 to +0.1408) |
| 10,000+ | 235,057 | +0.1277 (+0.1261 to +0.1292) |
