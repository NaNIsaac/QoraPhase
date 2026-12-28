"""How many starts share the largest outcome on dataset A, per recipe, and the lab engine's share.

    uv run --python 3.14+gil --extra plot --with scipy --with mat-io --with <qoraphasecu wheel> \
        python benchmarks/share.py run --data <prepared intensity .mat> --out <local folder> [--rows M]
    ... python benchmarks/share.py score --data ... --out ... [--rows ...] [--lab <folder>]
    ... python benchmarks/share.py table --out ...

``split.py`` (ten starts a row) and ``combine.py`` (twenty) scored a recipe by the median mutual
error over all pairs of its starts. That number is too noisy to rank recipes: ten of the same
twenty starts gave 0.162 to 0.253 for the default recipe. Here a recipe is scored by the share of
its starts in the largest outcome.

Fixed before the run:

- Distance: the mutual error of two objects cut to their supports, after the best shift (0.1
  pixel), global phase, scale and twin (``outcomes.mutual_errors``).
- Cut: 0.15. The largest outcome is every start within the cut of its centre start
  (``outcomes.largest_outcome``). The table repeats the share at the cuts in ``CUTS``; a verdict
  that changes between them is reported as depending on the cut.
- Starts: 100 for each of the eight combinations of ``combine.py`` on the GPU, 60 for the matched
  recipe (M) on the CPU, all with seeds no earlier run used, and the lab engine's 60 reruns. Each
  share carries its 95% Wilson interval for that number of starts. The centre is chosen from the
  same starts, which favours the share slightly, in every row alike.
- Setup: M's interval has to lie above the default recipe's (D). If the two overlap, the recipes
  do not differ on this score, there is no split to explain, and that is the result.
- A step or combination helps when its interval lies above D's. It accounts for the difference
  when it helps and its interval reaches M's. The smallest such combination is the answer; if none
  does, the steps left out (detector mask, twin cut, HIO, the blur's schedule, the last ER) are
  part of the cause. This is the D side only: it does not show that taking the step out of M
  breaks M.
- A row whose median support exceeds ``LOOSE`` voxels has settled on a different support: its
  share counts, but it is not M's result and its lower residual is not a better fit.

The objects are lab data and stay in ``--out``; the table has summary numbers only.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
from combine import LOOSE, rows
from outcomes import cropped, inner_error, largest_outcome, mutual_errors, wilson
from split import YIELD, box_support, load_intensity, path_of, preempt_requested, residual

import qoraphase as qp

SEED = 1
STARTS = 100
CHUNKS = 6
CHUNK = 10
CUTS = (0.12, 0.15, 0.18)


def save(path, objects, supports, amplitude, seconds):
    cut = [np.asarray(o) * np.asarray(s) for o, s in zip(objects, supports, strict=True)]
    part = path.with_suffix(".part.npz")
    np.savez(
        part,
        objects=np.stack([cropped(o) for o in cut]),
        fits=[residual(o, amplitude) for o in cut],
        voxels=[int(np.asarray(s).sum()) for s in supports],
        seconds=seconds,
    )
    os.replace(part, path)


def run(args):
    intensity = load_intensity(args.data)
    amplitude = np.sqrt(np.clip(intensity, 0, None))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = rows(intensity.shape)
    jobs = [n for n in args.rows or table if n != "M"]
    if args.rows and "M" in args.rows:
        jobs += [f"M.{args.seed + k}" for k in range(CHUNKS)]
    for name in jobs:
        path = path_of(out, name) if name in table else out / f"{name}.npz"
        if path.exists():
            print(f"{name}: kept", flush=True)
            continue
        if preempt_requested():
            print("preempted; the next run goes on from here", flush=True)
            raise SystemExit(YIELD)
        began = time.perf_counter()
        if name in table:
            import qoraphasecu as qpc

            support, recipe = table[name]
            support = np.asarray(qp.CDI(intensity, support=support).support)
            ens = qpc.reconstruct(
                intensity,
                support=support,
                recipe=recipe,
                starts=STARTS,
                batch=1,
                seed=args.seed,
                backend="cuda",
            )
        else:
            from legacy import matched_recipe

            problem = qp.CDI(intensity, support=box_support(intensity.shape))
            seed = int(name.partition(".")[2])
            ens = problem.reconstruct(matched_recipe(intensity.shape), starts=CHUNK, seed=seed)
            ens = [(np.asarray(r.object), np.asarray(r.support)) for r in ens]
        seconds = time.perf_counter() - began
        pairs = ens if isinstance(ens, list) else [(r.object, r.support) for r in ens]
        save(path, *zip(*pairs, strict=True), amplitude, seconds / len(pairs))
        print(f"{name}: {len(pairs)} starts, {seconds / len(pairs):.2f} s a start", flush=True)


def load_lab(folder, amplitude):
    from scipy.io import loadmat

    objects, fits, voxels = [], [], []
    for path in sorted(Path(folder).glob("lab-*.mat")):
        saved = loadmat(path)
        cut = np.asarray(saved["iterate"] * saved["support"], complex)
        objects.append(cropped(cut))
        fits.append(residual(cut, amplitude))
        voxels.append(int(saved["support"].sum()))
    return objects, fits, voxels


def score(args):
    out = Path(args.out)
    if args.lab:
        amplitude = np.sqrt(np.clip(load_intensity(args.data), 0, None))
        work = {"lab engine": load_lab(args.lab, amplitude)}
    else:
        work = {}
        for name in args.rows:
            paths = sorted(out.glob("M.*.npz")) if name == "M" else [path_of(out, name)]
            kept = [np.load(p) for p in paths]
            work[name] = [
                np.concatenate([k[f] for k in kept]) for f in ("objects", "fits", "voxels")
            ]
    for name, (objects, fits, voxels) in work.items():
        errors = mutual_errors(objects)
        # The lab runs have no cropped objects on file yet; the recipes' rows do.
        extra = {"objects": np.stack(objects)} if args.lab else {}
        np.savez(
            out / f"score-{path_of('', name).name}",
            name=name,
            errors=errors,
            fits=fits,
            voxels=voxels,
            **extra,
        )
        print(f"{name}: scored {len(objects)}", flush=True)


def table(args):
    lines = [
        "| row | starts | in the largest outcome (95% interval) | error inside it | "
        + " | ".join(f"share at cut {c}" for c in CUTS if c != 0.15)
        + " | Fourier residual, median inside (outside) | support voxels, median inside (outside) |",
        "|---|---:|---:|---:|" + "---:|" * (len(CUTS) + 1),
    ]
    for path in sorted(Path(args.out).glob("score-*.npz"), key=lambda p: (len(p.name), p.name)):
        kept = np.load(path)
        errors, fits, voxels = kept["errors"], kept["fits"], kept["voxels"]
        n = len(errors)
        inside = np.isin(np.arange(n), largest_outcome(errors))
        count = int(inside.sum())
        low, high = wilson(count, n)
        others = [len(largest_outcome(errors, c)) / n for c in CUTS if c != 0.15]

        def medians(values, digits, inside=inside):
            rest = f"{np.median(values[~inside]):.{digits}f}" if not inside.all() else "-"
            return f"{np.median(values[inside]):.{digits}f} ({rest})"

        lines.append(
            f"| {kept['name']}{' (loose support)' if np.median(voxels) > LOOSE else ''} | {n} "
            f"| {count / n:.0%} ({low:.0%}-{high:.0%}) "
            f"| {inner_error(errors, np.flatnonzero(inside)):.3f} "
            f"| {' | '.join(f'{s:.0%}' for s in others)} "
            f"| {medians(fits, 3)} | {medians(voxels, 0)} |"
        )
    text = "\n".join(lines) + "\n"
    (Path(args.out) / "share.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=("run", "score", "table"))
    parser.add_argument("--data")
    parser.add_argument("--out", required=True, help="local folder for the rows' .npz files")
    parser.add_argument("--rows", nargs="+", help="only these rows; M is the matched recipe")
    parser.add_argument("--seed", type=int, default=SEED, help="first seed, for run")
    parser.add_argument("--lab", help="folder of lab-<seed>.mat reruns, for score")
    args = parser.parse_args()
    if args.what != "table" and not args.data:
        parser.error(f"{args.what} needs --data")
    if args.what == "score" and not (args.rows or args.lab):
        parser.error("score needs --rows or --lab")
    {"run": run, "score": score, "table": table}[args.what](args)


if __name__ == "__main__":
    main()
