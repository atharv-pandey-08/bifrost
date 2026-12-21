"""Tests for bifrost.buckets, the shared "how well-read is this book" groups."""

import numpy as np

from bifrost.buckets import COLD_BELOW, EDGES, LABELS, bucket_of


def test_edges_fall_in_the_right_group() -> None:
    counts = np.array([0, 4, 5, 19, 20, 99, 100, 999, 1_000, 9_999, 10_000, 307_161])
    assert bucket_of(counts).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_every_group_has_a_readable_label() -> None:
    assert LABELS == ("0–4", "5–19", "20–99", "100–999", "1,000–9,999", "10,000+")
    assert len(LABELS) == len(EDGES)


def test_cold_is_made_of_whole_groups() -> None:
    # Otherwise the cold total would not equal a sum of rows in the reports.
    assert COLD_BELOW in EDGES
    assert COLD_BELOW == 20
