# Findings

What this repository has shown so far. Each item links its evidence.

## Now (2026-12-30)

- Question: What do the benchmarks on measured BCDI data show about QoraPhase and QoraPhaseCU, against the lab MATLAB engine and one published result?
- Answer: Two of five answers are positive, both on one dataset. Keeping only well-fitting starts raises the share in the common outcome from 80% to 100% (QoraPhase) and from 72% to 97% (lab engine), and one kept result takes 0.28 s on QoraPhaseCU in single precision against 21.7 s on the lab engine in double precision. The error inside that outcome is a tie, 0.093 and 0.095.
- Not shown: That the common outcome is the physical one. The result does not carry over to a second scan, and the published CXIDB 3 reconstruction is not reproduced.
- Evidence: [Five questions on measured data](benchmarks/summary.md)
