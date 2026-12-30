# Five questions on measured data

What the benchmarks on measured data answer about QoraPhase and QoraPhaseCU, against the lab MATLAB engine and one published result. Two of five answers are positive. Each row links to the page with the method, the intervals and the limits.

| question | answer | number | page |
|---|---|---|---|
| Which step of the default recipe makes its starts disagree on dataset A? | not found | the default recipe reaches the common outcome in 43% of 100 starts (34-53%), the matched recipe in 65% of 60 (52-76%); the intervals overlap, so no step is named | [outcomes.md](outcomes.md) |
| Does keeping only well-fitting starts make the result repeatable on dataset A? | yes, for both engines | share in the common outcome 80% to 100% (QoraPhase), 72% to 97% (lab engine); the error inside it is a tie, 0.093 and 0.095, and misses the target of 0.09 | [outcomes.md](outcomes.md) |
| How long does one kept result take on one GPU? | QoraPhaseCU is faster | 0.28 s in single precision, the lab engine 21.7 s in double precision: a factor of 58 to 106 between two programs, not two algorithms | [speed.md](speed.md) |
| Does the result carry over to a second scan? | no | no two of 60 starts agree within 0.15 in either engine; median mutual error 0.40 in both | [second-scan.md](second-scan.md) |
| Is the published reconstruction of CXIDB 3 reproduced? | no | median mutual error 0.93 to 1.00 in six arms of 20 starts; the limit set beforehand was 0.6 | [cxidb-3.md](cxidb-3.md) |

## What this does not show

- That a reconstruction is right. Dataset A has two outcomes that both engines reach. The common one fits better, and no independent measurement says which one is the crystal.
- That QoraPhase reconstructs better than the lab engine on measured data. On dataset A the two tie, and on dataset B both fail.
- Anything about other samples, array sizes or cards. The positive answers come from one dataset, one array size and one card.
- That the paper behind CXIDB 3 is wrong. It leaves open choices that had to be made here.

Datasets A and B are not published; the pages give summary numbers only. CXIDB 3 is public. On simulated data, where the true object is known, see [bcdi-lab.md](bcdi-lab.md).

Physics check needed.
