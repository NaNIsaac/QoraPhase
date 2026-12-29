# Two outcomes on dataset A, and selection by residual

On one measured 3D dataset, the starts of QoraPhase's matched recipe and the runs of the lab MATLAB engine fall into the same two outcomes. The common one fits the data better. Keeping only starts with a Fourier residual of 0.313 or below leaves almost only the common outcome in both engines, at a cost of about 1.7 starts per kept start. It lowers the error inside that outcome only slightly, and the two engines tie on it.

Selection prefers the better fit. It does not show that the outcome it keeps is the physical one. **Physics check needed**: that question is open.

- Dataset A is the one in [measured.md](measured.md). Summary numbers only; the data and the objects are not published.
- Runs of 2026-12-29. Methods and rules, each written before its runs: `benchmarks/share.py`, `benchmarks/keep.py`; clustering in `benchmarks/outcomes.py`.
- Error: the mutual error of two objects cut to their supports, after the best shift, global phase, scale and twin.
- Largest outcome: all starts within an error of 0.15 of its centre start. Intervals are 95% Wilson intervals.

## Selection, on fresh starts

The cutoff was chosen on earlier runs, 60 per engine. These are 60 new starts per engine.

| engine | starts | share in the largest outcome | error inside it, median | Fourier residual, median | phase agreement, lowest shell | starts per kept start |
|---|---:|---:|---:|---:|---:|---:|
| QoraPhase, matched, all | 60 | 80% (68-88%) | 0.097 | 0.312 | 0.51 | 1 |
| QoraPhase, matched, kept | 35 | 100% (90-100%) | 0.093 | 0.310 | 0.57 | 1.71 (1.43-2.19) |
| lab engine, all | 60 | 72% (59-81%) | 0.098 | 0.312 | 0.49 | 1 |
| lab engine, kept | 34 | 97% (85-99%) | 0.095 | 0.311 | 0.56 | 1.76 (1.46-2.27) |

- Selection works for both engines by the rule: the share's interval after selection lies above the one before.
- The target, an error of 0.09 or below at a residual of 0.311 or below, is not reached by either engine: the residual is, the error is not.
- The error inside the outcome after selection differs by -0.010 to +0.006 between the engines (QoraPhase minus lab, 95% bootstrap interval): a tie.
- The phase agreement stands in for the PRTF crossing. In the earlier runs the PRTF never fell below 1/e on these data, because its outer shells divide by almost no counts.

## Share per recipe

The earlier runs: 100 starts per row of the default recipe on the GPU, 60 of the matched recipe on the CPU, 60 of the lab engine.

| recipe | starts | share in the largest outcome | error inside it, median | share at cut 0.12 | share at cut 0.18 |
|---|---:|---:|---:|---:|---:|
| default | 100 | 43% (34-53%) | 0.149 | 8% | 60% |
| default, 80 support updates | 100 | 74% (65-82%) | 0.131 | 39% | 75% |
| matched | 60 | 65% (52-76%) | 0.090 | 63% | 65% |
| lab engine | 60 | 75% (63-84%) | 0.096 | 73% | 75% |

- The rule asked for the matched recipe's interval to lie above the default's. At the cut of 0.15 they overlap slightly (52.4% against 52.8%), so no step of the default recipe is named as the cause of its spread. The answer depends on the cut: the intervals separate at 0.12 and overlap at 0.18.
- The row with 80 support updates is therefore an observation, not a cause.
- The other six combinations of support threshold, start support and number of updates gave shares of 21% to 62%. Those with a threshold of 0.15 settled on a support 1.5 to 2 times as large.
- The matched recipe and the lab engine reach the same outcomes: runs of the common outcome differ by 0.098 between the engines, runs of the other by 0.112, and runs of different outcomes by about 0.24.

## Limits

- One dataset. The cutoff of 0.313 belongs to it and does not carry over to other data.
- The kept starts were chosen by residual, so their lower median residual follows from the selection.
- Time per start is not compared here: the matched recipe ran on the CPU and the lab engine on the GPU.
