# Item-kNN tuning

`make tune` writes this file. Don't edit it by hand.

NDCG@20 on 20,000 validation readers picked at random. 508 of them have a cold held-out book (under 20 training readers), so the cold table is much noisier.

Best: 5 neighbours, power 8, where heavy readers count for less (0.1765).

## Heavy readers count for less

| Neighbours | Power 1 | Power 2 | Power 4 | Power 8 | Power 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.1726 | 0.1745 | 0.1742 | 0.1737 | 0.1730 |
| 5 | 0.1706 | 0.1754 | 0.1763 | 0.1765 | 0.1759 |
| 10 | 0.1569 | 0.1696 | 0.1744 | 0.1757 | 0.1753 |
| 20 | 0.1445 | 0.1628 | 0.1721 | 0.1745 | 0.1746 |
| 50 | 0.1353 | 0.1597 | 0.1720 | 0.1745 | 0.1746 |

## Every reader counts the same

| Neighbours | Power 1 | Power 2 | Power 4 | Power 8 | Power 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.1720 | 0.1749 | 0.1755 | 0.1743 | 0.1741 |
| 5 | 0.1652 | 0.1719 | 0.1751 | 0.1752 | 0.1747 |
| 10 | 0.1418 | 0.1549 | 0.1669 | 0.1719 | 0.1727 |
| 20 | 0.1272 | 0.1436 | 0.1606 | 0.1692 | 0.1708 |
| 50 | 0.1172 | 0.1355 | 0.1587 | 0.1688 | 0.1708 |

## Cold books only, heavy readers count for less

| Neighbours | Power 1 | Power 2 | Power 4 | Power 8 | Power 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.0560 | 0.0559 | 0.0600 | 0.0635 | 0.0626 |
| 5 | 0.0578 | 0.0576 | 0.0611 | 0.0649 | 0.0648 |
| 10 | 0.0505 | 0.0535 | 0.0595 | 0.0675 | 0.0663 |
| 20 | 0.0438 | 0.0499 | 0.0579 | 0.0675 | 0.0663 |
| 50 | 0.0329 | 0.0471 | 0.0576 | 0.0671 | 0.0663 |
