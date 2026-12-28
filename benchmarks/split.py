"""Which step makes the default recipe's starts split on a measured dataset.

    uv run --python 3.14+gil --extra plot --with scipy --with mat-io python benchmarks/split.py run \
        --data <prepared intensity .mat> --out <local folder> [--rows "D" "D, threshold 0.15"]
    uv run --python 3.14+gil --extra plot --with scipy --with mat-io python benchmarks/split.py report \
        --data <prepared intensity .mat> --out <local folder> --reference <reconstruction prefix>

``measured.py`` found that the starts of ``default_recipe`` (D) disagree with each other on
dataset A while those of ``matched_recipe`` (M) agree. The two differ in the start support, the
algorithm, the shrinkwrap threshold, how often shrinkwrap runs, the twin cut, the detector mask
and the length of the last ER. Each row here is D with one of these taken from M, or M with one
taken from D; everything else, the random keys included, stays as it is.

Rule, fixed before the first run: a step is the cause when switching it alone brings the median
mutual error among D's own starts to ``AGREE`` or below, and switching it back in M raises M's to
``SPLIT`` or above. A step that does only one of the two is reported as contributing. If none does
both, the report says that no single step is the cause.

The suspect, named before the first run, is the shrinkwrap threshold (0.3 in D, 0.15 in M): the
lab engine's rarer outcome on this dataset is also the one with the smallest support, and a higher
threshold cuts a smaller support. What refutes it:

- as the cause: "D, threshold 0.15" stays above ``AGREE``, or "M, threshold 0.3" stays below
  ``SPLIT``;
- as any part of it: "D, threshold 0.15" stays at ``SPLIT`` or above and "M, threshold 0.3" stays
  at ``AGREE`` or below;
- the mechanism, even if the step is the cause: D's starts fall into outcomes whose support sizes
  do not differ, or 0.15 does not give the larger support.

The two unswitched rows are the check on the setup: D has to split (``SPLIT`` or above) and M has
to agree (``AGREE`` or below) as they did in ``measured.md``, or no other row is read.

Every row is one ``.npz`` in ``--out``, kept outside the repository (the objects are lab data);
rows whose file exists are skipped, so a stopped run resumes. When the file named by
TEST_QUEUE_PREEMPT appears, the run stops after the current row and exits 75. The report prints
summary numbers only.
"""

import argparse
import itertools
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import qoraphase as qp

sys.path.insert(0, str(Path(__file__).parent))
from bcdi_lab_matlab import YIELD, preempt_requested
from legacy import BETA, box_support, matched_recipe
from measured import aligned, load_intensity, load_rec, oriented, residual

AGREE = 0.12
SPLIT = 0.20
# Two starts share an outcome when their mutual error is below this: between the 0.09 of the lab
# reruns among themselves and the 0.235 that separates their two outcomes.
SAME = 0.15


def default(*, algorithm=None, threshold=0.3, sigma=1.0, rounds=8, cut=True, last=200):
    """``qoraphase.default_recipe`` with its steps as keywords; ``rounds`` shares out the same 400
    iterations between more or fewer shrinkwrap updates."""
    step = algorithm or (lambda n: qp.RAAR(n))
    return qp.Recipe(
        step(50),
        *([qp.detwin(qp.HIO(20))] if cut else [qp.HIO(20)]),
        step(50),
        qp.repeat(rounds, step(400 // rounds), qp.Shrinkwrap(threshold, sigma)),
        qp.ER(last),
    )


def hio(n):
    return qp.HIO(n, BETA)


def raar_for_hio(name, n):
    return qp.ER(n) if name == "ER" else qp.RAAR(n, BETA)


def rows(shape):
    """Row name to (start support, or None for the autocorrelation, and recipe)."""
    box = box_support(shape)
    return {
        "D": (None, default()),
        "D, threshold 0.15": (None, default(threshold=0.15)),
        "D, box start": (box, default()),
        "D, HIO": (None, default(algorithm=hio)),
        "D, 80 updates": (None, default(rounds=80)),
        "D, sigma 1.5": (None, default(sigma=1.5)),
        "D, no twin cut": (None, default(cut=False)),
        "D, last ER 20": (None, default(last=20)),
        "M": (box, matched_recipe(shape)),
        "M, threshold 0.3": (box, matched_recipe(shape, threshold=0.3)),
        "M, autocorrelation start": (None, matched_recipe(shape)),
        "M, RAAR": (box, matched_recipe(shape, step=raar_for_hio)),
        "M, no twin cut": (box, matched_recipe(shape, cut=False)),
        "M, no detector mask": (box, matched_recipe(shape, windowed=False)),
    }


def path_of(out, name):
    return Path(out) / (name.replace(", ", "-").replace(" ", "_") + ".npz")


def run(args):
    intensity = load_intensity(args.data)
    table = rows(intensity.shape)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for name in args.rows or table:
        path = path_of(args.out, name)
        if path.exists():
            print(f"{name}: kept", flush=True)
            continue
        if preempt_requested():
            print("preempted; the next run goes on from here", flush=True)
            raise SystemExit(YIELD)
        support, recipe = table[name]
        problem = qp.CDI(intensity, support=support)
        began = time.perf_counter()
        ens = problem.reconstruct(recipe, starts=args.starts, seed=0)
        objects = np.stack([np.asarray(r.object) for r in ens])
        supports = np.stack([np.asarray(r.support) for r in ens])
        seconds = (time.perf_counter() - began) / args.starts
        part = path.with_suffix(".part.npz")
        np.savez(part, objects=objects, supports=supports, seconds=seconds)
        os.replace(part, path)
        print(f"{name}: {seconds:.1f} s a start", flush=True)


def groups(errors):
    """The outcomes, largest first: starts linked by a mutual error below ``SAME``."""
    n = len(errors)
    left, found = set(range(n)), []
    while left:
        reached, queue = set(), [left.pop()]
        while queue:
            i = queue.pop()
            reached.add(i)
            near = {j for j in left if errors[i, j] < SAME}
            left -= near
            queue += near
        found.append(sorted(reached))
    return sorted(found, key=len, reverse=True)


def report(args):
    intensity = load_intensity(args.data)
    amplitude = np.sqrt(np.clip(intensity, 0, None))
    saved = load_rec(f"{args.reference}-AMP.rec") * np.exp(
        1j * load_rec(f"{args.reference}-PH.rec")
    )
    support = load_rec(f"{args.reference}-SUP.rec") > 0.5
    iterate, support, *_ = oriented(saved, support, amplitude)
    reference = iterate * support

    lines = [
        "| row | own starts, median (max) | outcomes | vs saved, median | Fourier residual, median (best) | support voxels, median (range) | support voxels by outcome |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in args.rows or rows(intensity.shape):
        path = path_of(args.out, name)
        if not path.exists():
            continue
        kept = np.load(path)
        objects = kept["objects"] * kept["supports"]
        n = len(objects)
        errors = np.zeros((n, n))
        for i, j in itertools.combinations(range(n), 2):
            errors[i, j] = errors[j, i] = aligned(objects[i], objects[j], ramp=False)[0]
        np.save(path.with_suffix(".errors.npy"), errors)
        own = errors[np.triu_indices(n, 1)]
        against = [aligned(o, reference, ramp=False)[0] for o in objects]
        fits = [residual(o, amplitude) for o in objects]
        voxels = [int(s.sum()) for s in kept["supports"]]
        outcomes = groups(errors)
        lines.append(
            f"| {name} | {np.median(own):.3f} ({own.max():.3f}) "
            f"| {' + '.join(str(len(g)) for g in outcomes)} | {statistics.median(against):.3f} "
            f"| {statistics.median(fits):.3f} ({min(fits):.3f}) "
            f"| {statistics.median(voxels):.0f} ({min(voxels)}-{max(voxels)}) "
            f"| {', '.join(f'{statistics.median(voxels[i] for i in g):.0f}' for g in outcomes)} |"
        )
        print(lines[-1], flush=True)
    (Path(args.out) / "split.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=("run", "report"))
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True, help="local folder for the rows' .npz files")
    parser.add_argument("--reference", help="saved reconstruction prefix, for report")
    parser.add_argument("--starts", type=int, default=10)
    parser.add_argument("--rows", nargs="+", help="only these rows")
    args = parser.parse_args()
    if args.what == "report" and not args.reference:
        parser.error("report needs --reference")
    (run if args.what == "run" else report)(args)


if __name__ == "__main__":
    main()
