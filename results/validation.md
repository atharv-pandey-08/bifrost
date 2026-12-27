# Validation results

`make eval` writes this file. Don't edit it by hand.

For each reader, a model ranks all 118,717 books except the ones they've already read. The score is where the one held-out book lands in the top 20. Brackets show 95% bootstrap intervals. Groups count the held-out book's training readers. These are validation results; the test split hasn't been used.

## Discovery: something new

The main test. It uses the 345,066 (63.0%) readers whose held-out book is outside every series they had started. Books from started series are left out of the recommendations too.

### Overall

| Model | NDCG@20 | Recall@20 | Catalogue coverage | Mean readers of a recommended book |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 0.0481 (0.0476 to 0.0487) | 0.1066 (0.1055 to 0.1076) | 0.19% | 126,289 |
| Item-kNN | 0.0731 (0.0724 to 0.0737) | 0.1638 (0.1625 to 0.1651) | 56.74% | 62,498 |

### NDCG@20 by slice

| Held-out book | Readers | Popularity | Item-kNN |
| --- | ---: | ---: | ---: |
| All readers | 345,066 | 0.0481 (0.0476 to 0.0487) | 0.0731 (0.0724 to 0.0737) |
| Clean slice | 239,361 | 0.0357 (0.0352 to 0.0363) | 0.0540 (0.0534 to 0.0547) |
| Cold (under 20) | 11,266 | 0.0000 (0.0000 to 0.0000) | 0.0301 (0.0277 to 0.0326) |
| 0–4 | 1,181 | 0.0000 (0.0000 to 0.0000) | 0.0365 (0.0283 to 0.0451) |
| 5–19 | 10,085 | 0.0000 (0.0000 to 0.0000) | 0.0294 (0.0268 to 0.0321) |
| 20–99 | 24,561 | 0.0000 (0.0000 to 0.0000) | 0.0225 (0.0211 to 0.0238) |
| 100–999 | 65,714 | 0.0000 (0.0000 to 0.0000) | 0.0197 (0.0190 to 0.0205) |
| 1,000–9,999 | 106,394 | 0.0000 (0.0000 to 0.0000) | 0.0269 (0.0263 to 0.0276) |
| 10,000+ | 137,131 | 0.1211 (0.1198 to 0.1224) | 0.1471 (0.1457 to 0.1485) |

### Recall@20 by slice

| Held-out book | Readers | Popularity | Item-kNN |
| --- | ---: | ---: | ---: |
| All readers | 345,066 | 0.1066 (0.1055 to 0.1076) | 0.1638 (0.1625 to 0.1651) |
| Clean slice | 239,361 | 0.0822 (0.0811 to 0.0834) | 0.1285 (0.1271 to 0.1299) |
| Cold (under 20) | 11,266 | 0.0000 (0.0000 to 0.0000) | 0.0664 (0.0620 to 0.0711) |
| 0–4 | 1,181 | 0.0000 (0.0000 to 0.0000) | 0.0813 (0.0660 to 0.0974) |
| 5–19 | 10,085 | 0.0000 (0.0000 to 0.0000) | 0.0647 (0.0601 to 0.0696) |
| 20–99 | 24,561 | 0.0000 (0.0000 to 0.0000) | 0.0548 (0.0520 to 0.0577) |
| 100–999 | 65,714 | 0.0000 (0.0000 to 0.0000) | 0.0484 (0.0468 to 0.0501) |
| 1,000–9,999 | 106,394 | 0.0000 (0.0000 to 0.0000) | 0.0705 (0.0690 to 0.0721) |
| 10,000+ | 137,131 | 0.2682 (0.2658 to 0.2706) | 0.3190 (0.3165 to 0.3215) |

### NDCG@20 compared with Popularity

The average difference per reader. An interval that stays above zero means the model is better, beyond chance.

| Held-out book | Readers | Item-kNN |
| --- | ---: | ---: |
| All readers | 345,066 | +0.0250 (+0.0244 to +0.0255) |
| Clean slice | 239,361 | +0.0183 (+0.0177 to +0.0189) |
| Cold (under 20) | 11,266 | +0.0301 (+0.0277 to +0.0326) |
| 0–4 | 1,181 | +0.0365 (+0.0283 to +0.0451) |
| 5–19 | 10,085 | +0.0294 (+0.0268 to +0.0321) |
| 20–99 | 24,561 | +0.0225 (+0.0211 to +0.0238) |
| 100–999 | 65,714 | +0.0197 (+0.0190 to +0.0205) |
| 1,000–9,999 | 106,394 | +0.0269 (+0.0263 to +0.0276) |
| 10,000+ | 137,131 | +0.0260 (+0.0247 to +0.0272) |

## Standard test: any unread book

All 547,470 evaluated readers. 202,404 (37.0%) of the held-out books continue a series the reader had already started. Share of each model's hits that come from those easy cases: 55.4% for Popularity, 76.6% for Item-kNN.

### Overall

| Model | NDCG@20 | Recall@20 | Catalogue coverage | Mean readers of a recommended book |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 0.0567 (0.0563 to 0.0572) | 0.1288 (0.1279 to 0.1297) | 0.14% | 137,389 |
| Item-kNN | 0.1523 (0.1516 to 0.1530) | 0.3043 (0.3030 to 0.3055) | 67.10% | 62,933 |

### NDCG@20 by slice

| Held-out book | Readers | Popularity | Item-kNN |
| --- | ---: | ---: | ---: |
| All readers | 547,470 | 0.0567 (0.0563 to 0.0572) | 0.1523 (0.1516 to 0.1530) |
| In a started series | 202,404 | 0.0853 (0.0846 to 0.0862) | 0.3364 (0.3350 to 0.3378) |
| Outside them | 345,066 | 0.0400 (0.0395 to 0.0405) | 0.0442 (0.0437 to 0.0447) |
| Clean slice | 333,312 | 0.0371 (0.0366 to 0.0376) | 0.0930 (0.0923 to 0.0938) |
| Cold (under 20) | 14,387 | 0.0000 (0.0000 to 0.0000) | 0.0482 (0.0456 to 0.0507) |
| 0–4 | 1,477 | 0.0000 (0.0000 to 0.0000) | 0.0365 (0.0291 to 0.0448) |
| 5–19 | 12,910 | 0.0000 (0.0000 to 0.0000) | 0.0495 (0.0464 to 0.0521) |
| 20–99 | 33,943 | 0.0000 (0.0000 to 0.0000) | 0.0599 (0.0579 to 0.0618) |
| 100–999 | 96,578 | 0.0000 (0.0000 to 0.0000) | 0.0753 (0.0741 to 0.0765) |
| 1,000–9,999 | 167,505 | 0.0000 (0.0000 to 0.0000) | 0.0982 (0.0972 to 0.0992) |
| 10,000+ | 235,057 | 0.1321 (0.1312 to 0.1331) | 0.2422 (0.2409 to 0.2434) |

### Recall@20 by slice

| Held-out book | Readers | Popularity | Item-kNN |
| --- | ---: | ---: | ---: |
| All readers | 547,470 | 0.1288 (0.1279 to 0.1297) | 0.3043 (0.3030 to 0.3055) |
| In a started series | 202,404 | 0.1932 (0.1914 to 0.1949) | 0.6305 (0.6284 to 0.6327) |
| Outside them | 345,066 | 0.0911 (0.0901 to 0.0920) | 0.1129 (0.1118 to 0.1139) |
| Clean slice | 333,312 | 0.0853 (0.0843 to 0.0862) | 0.2079 (0.2065 to 0.2093) |
| Cold (under 20) | 14,387 | 0.0000 (0.0000 to 0.0000) | 0.1063 (0.1016 to 0.1116) |
| 0–4 | 1,477 | 0.0000 (0.0000 to 0.0000) | 0.0785 (0.0650 to 0.0921) |
| 5–19 | 12,910 | 0.0000 (0.0000 to 0.0000) | 0.1095 (0.1044 to 0.1152) |
| 20–99 | 33,943 | 0.0000 (0.0000 to 0.0000) | 0.1335 (0.1298 to 0.1372) |
| 100–999 | 96,578 | 0.0000 (0.0000 to 0.0000) | 0.1640 (0.1616 to 0.1664) |
| 1,000–9,999 | 167,505 | 0.0000 (0.0000 to 0.0000) | 0.2196 (0.2176 to 0.2216) |
| 10,000+ | 235,057 | 0.3000 (0.2981 to 0.3019) | 0.4590 (0.4569 to 0.4610) |

### NDCG@20 compared with Popularity

The average difference per reader. An interval that stays above zero means the model is better, beyond chance.

| Held-out book | Readers | Item-kNN |
| --- | ---: | ---: |
| All readers | 547,470 | +0.0955 (+0.0949 to +0.0962) |
| In a started series | 202,404 | +0.2511 (+0.2497 to +0.2525) |
| Outside them | 345,066 | +0.0043 (+0.0038 to +0.0048) |
| Clean slice | 333,312 | +0.0559 (+0.0552 to +0.0567) |
| Cold (under 20) | 14,387 | +0.0482 (+0.0456 to +0.0507) |
| 0–4 | 1,477 | +0.0365 (+0.0291 to +0.0448) |
| 5–19 | 12,910 | +0.0495 (+0.0464 to +0.0521) |
| 20–99 | 33,943 | +0.0599 (+0.0579 to +0.0618) |
| 100–999 | 96,578 | +0.0753 (+0.0741 to +0.0765) |
| 1,000–9,999 | 167,505 | +0.0982 (+0.0972 to +0.0992) |
| 10,000+ | 235,057 | +0.1100 (+0.1088 to +0.1112) |
