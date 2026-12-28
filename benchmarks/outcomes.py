"""The two numbers a multi-start result is scored on: how many starts share the largest outcome,
and how well those agree.

A median over all pairs of starts mixes the two. On dataset A the lab engine gave 0.090 in one set
of 20 runs and 0.127 in another with the same seeds, because a different number of runs left the
common outcome, while the runs inside it agreed as well as before.

The largest outcome is the set of starts within ``SAME`` of one start, for the start that has the
most such neighbours (ties: the smaller median error to them). Membership is measured from that
one start and not chained from neighbour to neighbour, because a chain joins more outcomes the
more starts there are, and the engines are compared on different numbers of starts.

The mutual error is that of ``measured.aligned`` without the ramp: the relative error left after
the best shift (to 0.1 pixel), global phase, scale and twin. ``mutual_errors`` computes it for all
pairs from objects cropped around their centre of mass, which is what makes 100 starts a row
affordable.
"""

import itertools
import math

import numpy as np
from scipy import fft

SAME = 0.15
BOX = (64, 48, 96)


def cropped(obj, box=BOX):
    """*obj* with its centre of mass moved to the centre of a smaller array, by whole pixels."""
    weight = np.abs(obj) ** 2
    out = obj
    for axis, size in enumerate(box):
        profile = weight.sum(tuple(a for a in range(obj.ndim) if a != axis))
        n = obj.shape[axis]
        turn = np.angle(profile @ np.exp(2j * np.pi * np.arange(n) / n)) * n / (2 * np.pi)
        out = np.roll(out, n // 2 - round(turn), axis)
        out = out.take(range(n // 2 - size // 2, n // 2 - size // 2 + size), axis)
    if np.count_nonzero(out) != np.count_nonzero(obj):
        raise ValueError(f"the object does not fit in {box}")
    return out.astype(np.complex64)


def _peak(spectrum):
    """Largest modulus of the correlation with this spectrum, over shifts to 0.1 pixel."""
    coarse = np.abs(fft.ifftn(spectrum))
    at = np.unravel_index(np.argmax(coarse), coarse.shape)
    local = spectrum
    for n, position in zip(spectrum.shape, at, strict=True):
        shifts = position + np.arange(-10, 11) / 10
        wave = np.exp(2j * np.pi * np.outer(np.fft.fftfreq(n), shifts)).astype(np.complex64) / n
        # The axis just summed goes to the end, so the next one is first again.
        local = np.tensordot(local, wave, (0, 0))
    return float(np.abs(local).max())


def mutual_errors(objects):
    """Symmetric matrix of mutual errors of the cropped *objects*."""
    spectra = [fft.fftn(o / np.linalg.norm(o)) for o in objects]
    errors = np.zeros((len(objects), len(objects)))
    for i, j in itertools.combinations(range(len(objects)), 2):
        # The twin's spectrum is the conjugate, so its correlation needs no second transform of i.
        overlap = max(_peak(spectra[i] * spectra[j].conj()), _peak(spectra[i] * spectra[j]))
        errors[i, j] = errors[j, i] = math.sqrt(max(0.0, 1 - overlap**2))
    return errors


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
