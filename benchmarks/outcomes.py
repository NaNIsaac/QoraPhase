"""The two numbers a multi-start result is scored on: how many starts share the largest outcome,
and how well those agree.

A median over all pairs of starts mixes the two. On dataset A the lab engine gave 0.090 in one set
of 20 runs and 0.127 in another with the same seeds, because a different number of runs left the
common outcome, while the runs inside it agreed as well as before.

The largest outcome is the set of starts within ``SAME`` of one start, for the start that has the
most such neighbours (ties: the smaller median error to them). Membership is measured from that
one start and not chained from neighbour to neighbour, because a chain joins more outcomes the
more starts there are, and the engines are compared on different numbers of starts.
"""

import math

import numpy as np

SAME = 0.15


def largest_outcome(errors, same=SAME):
    """Indices of the starts in the largest outcome of a symmetric matrix of mutual errors."""
    near = errors < same
    np.fill_diagonal(near, True)
    inside = [np.median(row[mask]) for row, mask in zip(errors, near, strict=True)]
    centre = min(range(len(errors)), key=lambda i: (-near[i].sum(), inside[i]))
    return np.flatnonzero(near[centre])


def inner_error(errors, members):
    """Median mutual error over the pairs of *members*, NaN for fewer than two."""
    if len(members) < 2:
        return math.nan
    return float(np.median(errors[np.ix_(members, members)][np.triu_indices(len(members), 1)]))


def wilson(count, n, z=1.96):
    """95% Wilson interval of a share, which stays inside 0 to 1 for the small counts here."""
    p, scale = count / n, 1 + z * z / n
    middle = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return middle - half, middle + half
