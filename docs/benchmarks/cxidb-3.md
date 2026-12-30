# CXIDB 3: six arms, not reproduced

The published reconstruction of CXIDB 3 is not reproduced. In six variants of the paper's method, 20 random starts each, the starts of a variant do not agree with each other, so there is no picture to set beside the published one. This does not show that the paper is wrong: it leaves open choices that had to be made here.

- H. N. Chapman et al., Nat. Phys. 2, 839 (2006), doi:10.1038/nphys461; data doi:10.11577/1096905. The preparation of the data and an earlier try are in [cxidb.md](cxidb.md).
- Runs of 2026-12-29 through QoraPhaseCU in single precision on an RTX 5070. Method, arms and decision in `benchmarks/cxidb3.py`; the decision was written before the scored runs.
- Mutual error of two starts after the best shift and twin: 0 for the same object, near 1 for objects with nothing in common.

| arm | change | median mutual error | best pair | support, px | support updates | Fourier residual |
|---|---|---:|---:|---:|---:|---:|
| A | the schedule of `cxidb.py` | 0.927 | 0.637 | 448 | 49 | 0.443 |
| D | A + the paper's stop rule | 0.991 | 0.980 | 35509 | 5 | 0.150 |
| F | A + the axis streaks left unmeasured | 0.972 | 0.856 | 630 | 49 | 0.370 |
| G | F + the stop rule | 0.997 | 0.995 | 18794 | 23 | 0.197 |
| H | G + the threshold on the intensity | 1.000 | 0.999 | 379332 | 0 | 0.063 |
| I | H + the flat-detector correction | 1.000 | 1.000 | 467341 | 0 | 0.038 |

All values but the best pair are medians. An average of 250 starts, as in the paper, was to be made for an arm with a median mutual error below 0.6. No arm has one.

## What the arms show

- A ends on a cross through the centre. The pattern has streaks along both detector axes, 10 to 20 times the level between them, as the straight edges of the 20 um window would give. With 16 px on each side of both axes left unmeasured (F) the cross is gone, and the starts still disagree. The streaks explain the cross, not the failure. Leaving them out is an addition made here; the paper does not mention it.
- A has the lowest mutual error because its starts share the cross, not because they are nearer to the object.
- A low Fourier residual goes with a loose support here. H and I fit the data best and hold noise.

## Limits

- The paper does not state its first support, the HIO feedback, how the reconstructions are aligned or whether any are rejected. Here: the library's autocorrelation support, 0.9, the best shift and twin, none rejected.
- The paper gives its image error by reference only. Here it is taken after 200 ER iterations.
- H and I return the first support unchanged, because the error passes 0.2 within the first updates. They therefore test neither the threshold on the intensity nor the detector correction.
- A tighter first support was not tried.

Physics check needed.
