"""Which combination of steps stops the default recipe's starts from splitting on dataset A.

    uv run --python 3.14+gil --extra plot --with scipy --with mat-io --with <qoraphasecu wheel> \
        python benchmarks/combine.py run --data <prepared intensity .mat> --out <local folder>
    ... python benchmarks/combine.py report --data ... --out ... --reference <reconstruction prefix>

``split.py`` switched one step at a time and no step alone was the cause. Here the three steps
that move the default recipe (D) towards the matched one (M) are switched in every combination:
shrinkwrap threshold 0.15 for 0.3, the box start support for the autocorrelation, and 80 shrinkwrap
updates for 8 in the same 400 iterations. Eight rows of 20 starts, on the GPU with QoraPhaseCU,
which draws other random starts than QoraPhase.

Rule, fixed before the first run:

- Setup: plain D has to split here too (median own-start error ``SPLIT`` or above), or no other row
  is read. A single step at ``AGREE`` or below withdraws the verdict ``split.py`` gave on ten
  starts.
- A row agrees when its median own-start error is ``AGREE`` or below and its largest outcome holds
  at least ``MOST`` of the 20 starts. The second condition is there because a median over pairs
  does not see a minority outcome: with 14 starts against 6 it is still the majority's own error.
- The answer is the smallest combination that agrees. If only all three together agree, all three
  are needed. If none does, the steps left out (detector mask, twin cut, HIO, the blur's schedule,
  the last ER) are part of the cause, and the report says so.
- Agreement on a looser support is not M's result: a row whose median support exceeds ``LOOSE``
  voxels, 1.25 times M's median of 5520, is reported as agreeing on a different support, and its
  lower Fourier residual is not counted as a better fit.
"""

import argparse
import itertools
import os
import time
from pathlib import Path

import numpy as np
from split import (
    AGREE,
    SPLIT,
    YIELD,
    box_support,
    default,
    load_intensity,
    path_of,
    preempt_requested,
    report,
)

import qoraphase as qp

STARTS = 20
MOST = 18
LOOSE = 6900


def rows(shape):
    """Row name to (start support, or None for the autocorrelation, and recipe)."""
    table = {}
    for low, box, often in sorted(itertools.product((False, True), repeat=3), key=sum):
        steps = [
            *(["threshold 0.15"] if low else []),
            *(["box start"] if box else []),
            *(["80 updates"] if often else []),
        ]
        table[", ".join(["D", *steps])] = (
            box_support(shape) if box else None,
            default(threshold=0.15 if low else 0.3, rounds=80 if often else 8),
        )
    return table


def run(args):
    import qoraphasecu as qpc

    if not qpc.cuda_available():
        raise SystemExit("no CUDA device")
    intensity = load_intensity(args.data)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    table = rows(intensity.shape)
    for name in args.rows or table:
        path = path_of(args.out, name)
        if path.exists():
            print(f"{name}: kept", flush=True)
            continue
        if preempt_requested():
            print("preempted; the next run goes on from here", flush=True)
            raise SystemExit(YIELD)
        support, recipe = table[name]
        # The same start support for both engines, not each one's own autocorrelation.
        support = np.asarray(qp.CDI(intensity, support=support).support)
        began = time.perf_counter()
        ens = qpc.reconstruct(
            intensity,
            support=support,
            recipe=recipe,
            starts=STARTS,
            batch=1,
            seed=0,
            backend="cuda",
        )
        seconds = (time.perf_counter() - began) / STARTS
        part = path.with_suffix(".part.npz")
        np.savez(
            part,
            objects=np.stack([r.object for r in ens]),
            supports=np.stack([r.support for r in ens]),
            seconds=seconds,
        )
        os.replace(part, path)
        print(f"{name}: {seconds:.2f} s a start", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=("run", "report"))
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True, help="local folder for the rows' .npz files")
    parser.add_argument("--reference", help="saved reconstruction prefix, for report")
    parser.add_argument("--rows", nargs="+", help="only these rows")
    args = parser.parse_args()
    if args.what == "run":
        run(args)
        return
    if not args.reference:
        parser.error("report needs --reference")
    args.rows = args.rows or list(rows(load_intensity(args.data).shape))
    print(f"agrees: {AGREE} or below and {MOST} of {STARTS}; splits: {SPLIT} or above")
    report(args)


if __name__ == "__main__":
    main()
