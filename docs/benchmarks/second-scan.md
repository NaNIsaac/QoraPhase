# A second scan: the result on dataset A does not carry over

On a second scan of the same experiment (dataset B) neither engine gives a repeatable reconstruction. Of 60 starts of QoraPhase's matched recipe, and of 60 runs of the lab MATLAB engine, no two agree within the mutual error of 0.15 that defines an outcome. Keeping the best-fitting starts does not change that. The two outcomes and the selection by residual in [outcomes.md](outcomes.md) are therefore results on dataset A only.

- Dataset B has the same array size and the same preparation as dataset A ([measured.md](measured.md)), and the lab's saved parameters for it are A's apart from the scan's geometry, which the iteration does not use. It is not another sample or instrument. Summary numbers only.
- Runs of 2026-12-29; rule in `benchmarks/second.py`, written before any run on B. The residual cutoff, 0.519, is the pooled median of 40 pilot starts per engine; the runs below are new ones.

| engine | starts | share in the largest outcome (95% interval) | mutual error over all pairs, median (lowest) | Fourier residual, median |
|---|---:|---:|---:|---:|
| QoraPhase, matched (GPU), all | 60 | 2% (0-9%) | 0.399 (0.183) | 0.523 |
| QoraPhase, matched (GPU), kept | 23 | 4% (1-21%) | | 0.510 |
| lab engine, all | 60 | 2% (0-9%) | 0.401 (0.179) | 0.519 |
| lab engine, kept | 29 | 3% (1-17%) | | 0.508 |

- The error inside the outcome is not defined, since the largest outcome is a single start, so the engines cannot be compared on it. They fail alike: the same spread between starts and the same residual.
- The residual does not mark better starts here: among the 15 best-fitting ones the median mutual error is still 0.38 (QoraPhase) and 0.42 (lab engine). On dataset A it is 0.08 and 0.09.

## How the two scans differ

Looked at after the result.

| | dataset A | dataset B |
|---|---:|---:|
| counts in the prepared array | 110616 | 110358 |
| voxels with counts | 7476 | 13734 |
| distance from the centre that holds 90% of the counts, px | 13 | 25 |
| Fourier residual, median, both engines | 0.312 | 0.52 |
| residual that counting noise alone would give, estimate | 0.15 | 0.21 |

The same number of counts is spread over twice as many voxels in B. Noise alone does not explain B's residual, so the recipe misses something in these data. What has been tested since is below.

## Causes tested

Runs of 2026-12-31. Each test had its prediction written before it ran. The test scripts read the unpublished data and are not in the repository. Every run below is 20 starts of the matched recipe in QoraPhaseCU with one seed; "agree" is the number of starts in the largest outcome at the mutual error of 0.15.

| suspected cause | test | result | verdict |
|---|---|---|---|
| object too large for the array (oversampling) | autocorrelation extent from the intensity of B | oversampling of at least 2 on every axis | ruled out |
| pattern cut off by the array | share of counts within 4 voxels of a face | 0.0000 | ruled out |
| too few counts per speckle (B has 0.24 of A's) | A with its counts thinned to 0.244 | 13 of 20 agree, against 14 of 20 unthinned; residual 0.39 | ruled out |
| a second, separate peak in B's array, about 4% of the counts | B with that peak left unmeasured | 1 of 20 agree, as B as measured | not the cause |

One prediction was wrong. B's second peak, added to A at the same offset, was expected to change nothing; 8 of 20 starts then agree against 14 of 20 without it. The peak can therefore hurt, though removing it does not rescue B. One run of each, and the two intervals overlap.

What is left is B's main peak. Unlike A's, it shows no fringes. Strong strain and an object that is not one coherent crystal are not separated by these tests. Physics check needed.
