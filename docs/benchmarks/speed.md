# Time to one kept result on dataset A

On one GPU, QoraPhaseCU (single precision) takes 0.28 s for one kept result of the matched recipe and the lab MATLAB engine (double precision, as the lab runs it) 21.7 s: a factor of 58 to 106. An iteration takes 0.28 ms against 19.8 ms, all of a start's time included. The factor is between two programs, not two algorithms: about 60% of the lab engine's time, in one profiled run, is 3D Gaussians computed on the CPU.

A kept result is a start with a Fourier residual of 0.313 or below ([outcomes.md](outcomes.md)). Dataset A is the one in [measured.md](measured.md), 128 x 128 x 96 voxels; the data and the objects are not published.

- Runs of 2026-12-29 on an RTX 5070, driver 610.88, MATLAB R2026b; rule and method in `benchmarks/speed.py`, written before the timings.
- The same 20 starting objects, the lab engine's own, for both engines in one job. The kept share comes from 60 other random starts per engine.

| | QoraPhaseCU | lab engine |
|---|---:|---:|
| precision | single | double |
| iterations a start | 620 | 620 |
| support updates a start | 315 | 315 |
| s a start, median (range) | 0.172 (0.170-0.172) | 12.3 (12.2-13.5) |
| ms an iteration, all of the start's time included | 0.28 | 19.8 |
| first call, s a start | 0.38 | 13.5 |
| kept of 60 | 37 | 34 |
| starts per kept result | 1.62 | 1.76 |
| s per kept result (95% interval) | 0.28 (0.23-0.34) | 21.7 (18.0-27.5) |

The error inside the largest outcome after selection is 0.089 for QoraPhaseCU and 0.095 for the lab engine, a tie (difference -0.014 to +0.003). The 0.089 is below the target of 0.09 in [outcomes.md](outcomes.md), but the same recipe on the CPU gave 0.093, so the target is not claimed.

## What the times contain

- QoraPhaseCU: set-up, FFT plans, the transfer to the card, all iterations and support updates, and the transfer of objects and supports back. Its GPU code is compiled when the package is built, so nothing is compiled at run time.
- Lab engine: making the start, the transfer to the card, and all iterations and support updates. The transfer back and the saving of the result are left out. MATLAB's warm-up falls on the first run, which is in the table on its own.

| part of a QoraPhaseCU start | s | share |
|---|---:|---:|
| set-up and transfers | 0.028 | 16% |
| 315 support updates | 0.053 | 31% |
| 620 iterations | 0.090 | 53% |

The parts are differences between the whole call, the call without support updates and a call of one iteration.

## Where the lab engine's time goes

Two observations made after the comparison, to explain it:

- Precision is the smaller part. With single-precision input and the same 20 seeds the lab engine takes 10.9 s a start (10.7-13.1).
- One run under the MATLAB profiler took 14.7 s, 8.8 s of it in computing 3D Gaussians on the CPU: 940 of them, for the detector window and the blur of the support update. QoraPhaseCU evaluates the same functions on the card. The profiler slows the run and GPU calls return before they finish, so this split is approximate.

## Batches

One start at a time is fastest. Seconds a start for 20 starts, one timing each:

| batch | 1 | 2 | 4 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|---:|---:|
| s a start | 0.157 | 0.171 | 0.269 | 0.371 | 0.373 | 0.373 |

## Limits

- One dataset, one array size, one card.
- The two engines share the schedule, not every detail: the shrinkwrap width and the detector window change every iteration in the lab engine and take their mean over short runs of iterations in the matched recipe.
- From one start, the two libraries QoraPhase and QoraPhaseCU separate as fast as QoraPhase does from itself when the start is perturbed by 1e-7: HIO with shrinkwrap amplifies rounding. The comparison is therefore between sets of starts, not start by start.
