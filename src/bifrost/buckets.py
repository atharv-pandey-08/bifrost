"""Group books by how many readers they have in the training data.

The data report and the evaluation share these groups, so "cold" means the same
thing everywhere. They were fixed before any model was scored. See DECISIONS.md.
"""

import numpy as np

# The lowest reader count in each group. The last group has no upper limit.
EDGES = (0, 5, 20, 100, 1_000, 10_000)

# A book with fewer training readers than this is "cold".
COLD_BELOW = 20


def _label(low: int, next_low: int | None) -> str:
    return f"{low:,}+" if next_low is None else f"{low:,}–{next_low - 1:,}"


LABELS = tuple(map(_label, EDGES, (*EDGES[1:], None)))


def bucket_of(readers: np.ndarray) -> np.ndarray:
    """Return the group number (0 is the coldest) for each reader count."""
    # searchsorted counts how many edges are <= the value, so subtract 1 for the group.
    return np.searchsorted(EDGES, readers, side="right") - 1
