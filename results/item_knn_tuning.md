# Item-kNN tuning

`make tune` writes this file. Don't edit it by hand.

NDCG@20 on 20,000 readers picked at random from the discovery test, where series the reader has started don't count. 672 of them have a cold held-out book (under 20 training readers), so the cold table is much noisier.

Best: 8 neighbours, power 1, where heavy readers count the same as anyone (0.0749). The model uses this one.

On the cold books alone: 3 neighbours, power 1, where heavy readers count the same as anyone (0.0441).

## Every reader counts the same

| Neighbours | Power 1 | Power 2 | Power 4 | Power 8 |
| --- | ---: | ---: | ---: | ---: |
| 3 | 0.0580 | 0.0572 | 0.0562 | 0.0560 |
| 5 | 0.0701 | 0.0689 | 0.0678 | 0.0675 |
| 8 | 0.0749 | 0.0738 | 0.0728 | 0.0724 |
| 10 | 0.0740 | 0.0727 | 0.0715 | 0.0713 |
| 15 | 0.0723 | 0.0711 | 0.0702 | 0.0695 |
| 20 | 0.0690 | 0.0685 | 0.0682 | 0.0679 |
| 50 | 0.0651 | 0.0659 | 0.0665 | 0.0666 |

## Heavy readers count for less

| Neighbours | Power 1 | Power 2 | Power 4 | Power 8 |
| --- | ---: | ---: | ---: | ---: |
| 3 | 0.0512 | 0.0505 | 0.0500 | 0.0500 |
| 5 | 0.0646 | 0.0631 | 0.0619 | 0.0616 |
| 8 | 0.0707 | 0.0693 | 0.0681 | 0.0686 |
| 10 | 0.0706 | 0.0691 | 0.0684 | 0.0688 |
| 15 | 0.0682 | 0.0674 | 0.0672 | 0.0668 |
| 20 | 0.0673 | 0.0665 | 0.0663 | 0.0660 |
| 50 | 0.0647 | 0.0652 | 0.0655 | 0.0656 |

## Cold books only, every reader counts the same

| Neighbours | Power 1 | Power 2 | Power 4 | Power 8 |
| --- | ---: | ---: | ---: | ---: |
| 3 | 0.0441 | 0.0420 | 0.0408 | 0.0421 |
| 5 | 0.0400 | 0.0376 | 0.0367 | 0.0372 |
| 8 | 0.0356 | 0.0327 | 0.0317 | 0.0322 |
| 10 | 0.0300 | 0.0309 | 0.0298 | 0.0304 |
| 15 | 0.0236 | 0.0243 | 0.0258 | 0.0269 |
| 20 | 0.0218 | 0.0217 | 0.0231 | 0.0254 |
| 50 | 0.0179 | 0.0177 | 0.0214 | 0.0250 |

## Cold books only, heavy readers count for less

| Neighbours | Power 1 | Power 2 | Power 4 | Power 8 |
| --- | ---: | ---: | ---: | ---: |
| 3 | 0.0370 | 0.0396 | 0.0396 | 0.0392 |
| 5 | 0.0374 | 0.0405 | 0.0399 | 0.0397 |
| 8 | 0.0358 | 0.0379 | 0.0393 | 0.0393 |
| 10 | 0.0366 | 0.0397 | 0.0405 | 0.0409 |
| 15 | 0.0347 | 0.0375 | 0.0404 | 0.0411 |
| 20 | 0.0331 | 0.0367 | 0.0389 | 0.0398 |
| 50 | 0.0294 | 0.0365 | 0.0383 | 0.0403 |
