"""Time to one kept result on dataset A: 20 starts batched on the GPU against the lab engine.

    ... --with <qoraphasecu wheel> python benchmarks/speed.py check --data <intensity .mat> --out <folder>
    ... python benchmarks/speed.py time --data ... --out ...
    ... python benchmarks/speed.py fresh --data ... --out ...
    ... python benchmarks/speed.py table --out ... --lab <score-lab_engine.npz of keep.py's runs>

``keep.py`` found that the matched recipe and the lab engine tie on what a kept start looks like, so
the time a kept start costs is what can separate them. Both run on the same card: the matched recipe
through QoraPhaseCU (``gpu_recipe``), the lab engine through its own GPU path.

Fixed before the runs:

- Starts: the lab engine's own starting objects for 20 seeds (``starts_driver.m``), run by both.
- Seconds a start, QoraPhaseCU: one call from the array to 20 objects in host memory, transfers
  and FFT plans included, over 20. Batch sizes 1, 2, 4, 5, 10 and 20 are swept once on random
  starts, and the fastest is then timed five times on the lab's starts; the median counts. The
  first call of the process is reported on its own.
- Seconds a start, lab engine: the median over the 20 seeds of the time ``measured_driver.m`` takes
  from the start object to the last iterate, run in one session in the same job. Its first run,
  which carries the session's warm-up, is reported on its own.
- Starts per kept start: the residual cutoff of ``keep.py`` on 60 random starts of each engine: new
  ones here, the lab runs of ``keep.py`` there.
- The score is seconds a start times starts per kept start. The engines differ when the 95%
  bootstrap interval of the ratio, resampling starts and timings, excludes 1.
- The comparison stands only if the recipe on the GPU is the recipe scored before. From one lab
  start, after every segment of the first ``CHECKED`` iterations, QoraPhaseCU may lie at most ten
  times as far from QoraPhase as QoraPhase lies from itself when the start is perturbed by 1e-7
  (``check``). And ``keep.py`` on the 60 new starts must not find their error inside the outcome
  worse than the lab engine's.

Changed after the first check and before any timing: the limit was 1e-3 after 51 iterations. No
single-precision run can meet it, because HIO with shrinkwrap amplifies rounding: the two libraries
were 4e-6 apart after 25 iterations and 0.12 after 51, the perturbed QoraPhase run 0.13.

Added after the result, as an observation: the lab engine computes in double precision, as the lab
uses it, and QoraPhaseCU in single. ``measured_driver.m`` with 'single' on the same seeds, into the
folder ``single`` of ``--out``, separates the part of the ratio that is precision.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from legacy import THRESHOLD, box_support, matched_recipe, segments

BATCHES = (1, 2, 4, 5, 10, 20)
STARTS = 20
REPEATS = 5
FRESH = 60
CUTOFF = 0.313
DRAWS = 10000
CHECKED = 51


def gpu_recipe(count=None, updates=True):
    """``legacy.matched_recipe`` in QoraPhaseCU's operations: its first *count* segments, or all of
    it without the support *updates*."""
    import qoraphasecu as qpc

    stages = []
    for alg, shrink, cut, sigma, width, n in list(segments())[:count]:
        step = qpc.ER(1) if alg == "ER" else qpc.HIO(1, 0.9)
        if cut:
            step = qpc.detwin(step, cut="quadrant")
        body = qpc.repeat(
            n, *([qpc.Shrinkwrap(THRESHOLD, sigma)] if shrink and updates else []), step
        )
        stages.append(body if width >= 1 else qpc.window(body, width=width))
    return qpc.Recipe(*stages)


def lab_starts(out):
    from scipy.io import loadmat

    found = [loadmat(p) for p in sorted(Path(out).glob("start-*.mat"))]
    starts = np.stack([f["start"] for f in found])
    support = box_support(starts.shape[1:])
    if not all(np.array_equal(f["support"], support) for f in found):
        raise SystemExit("the lab engine's start support is not the box of the matched recipe")
    # MATLAB's inverse transform divides by n, the unitary one by sqrt(n).
    return (starts * np.sqrt(support.size)).astype(np.complex64)


def solve(intensity, starts, batch, recipe=None, **given):
    import qoraphasecu as qpc

    began = time.perf_counter()
    runs = qpc.reconstruct(
        intensity,
        support=box_support(intensity.shape),
        recipe=recipe or gpu_recipe(),
        starts=starts,
        batch=batch,
        backend="cuda",
        **given,
    )
    return time.perf_counter() - began, runs


def check(args):
    import jax
    import jax.numpy as jnp
    import qoraphasecu as qpc
    from split import load_intensity

    import qoraphase as qp
    from qoraphase.core.state import ReconState

    intensity = load_intensity(args.data)
    support = box_support(intensity.shape)
    start = lab_starts(args.out)[0]
    noise = np.random.default_rng(0).normal(size=start.shape)
    problem = qp.CDI(intensity, support=support)

    def begin(x):
        return ReconState(jnp.asarray(x), problem.support, jnp.int32(0), jax.random.key(0))

    def apart(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    exact, near = begin(start), begin((start * (1 + 1e-7 * noise)).astype(np.complex64))
    done, worst = 0, 0.0
    plan = zip(segments(), matched_recipe(intensity.shape).stages, strict=True)
    for count, (segment, stage) in enumerate(plan, 1):
        done += segment[-1]
        if done > CHECKED:
            break
        exact, near = stage.run(exact, problem)[0], stage.run(near, problem)[0]
        ours = qpc.reconstruct(
            intensity, support=support, recipe=gpu_recipe(count), init=start, backend="cuda"
        )
        theirs = np.asarray(exact.obj)
        distance, floor = apart(ours.object, theirs), apart(np.asarray(near.obj), theirs)
        worst = max(worst, distance / floor)
        print(f"after {done} iterations: GPU {distance:.1e}, perturbed {floor:.1e}", flush=True)
    if worst > 10:
        raise SystemExit("the GPU recipe does not follow the matched recipe")


def measure(args):
    from split import load_intensity

    intensity = load_intensity(args.data)
    began = solve(intensity, STARTS, STARTS, seed=1)[0]
    sweep = {}
    for batch in BATCHES:
        sweep[batch] = solve(intensity, STARTS, batch, seed=2)[0] / STARTS
        print(f"batch {batch}: {sweep[batch]:.3f} s a start", flush=True)
    best = min(sweep, key=sweep.get)
    starts = lab_starts(args.out)
    if len(starts) != STARTS:
        raise SystemExit(f"{len(starts)} lab starts in {args.out}, not {STARTS}")
    timed = []
    for _ in range(REPEATS):
        seconds, runs = solve(intensity, STARTS, best, init=starts)
        timed.append(seconds / STARTS)
    save(Path(args.out) / "same.npz", runs, intensity, timed)
    found = {"first": began / STARTS, "sweep": sweep, "batch": best, "seconds": timed}
    (Path(args.out) / "speed.json").write_text(json.dumps(found, indent=1), encoding="utf-8")
    print(found)


def parts(args):
    """Where a QoraPhaseCU call spends its time: the same call with one iteration, and with the
    support updates left out."""
    import qoraphasecu as qpc
    from split import load_intensity

    out = Path(args.out)
    batch = json.loads((out / "speed.json").read_text(encoding="utf-8"))["batch"]
    intensity = load_intensity(args.data)
    starts = lab_starts(args.out)
    recipes = {
        "whole": gpu_recipe(),
        "without support updates": gpu_recipe(updates=False),
        "one iteration": qpc.Recipe(qpc.ER(1)),
    }
    solve(intensity, STARTS, batch, init=starts)
    found = {name: [] for name in recipes}
    for _ in range(REPEATS):
        for name, recipe in recipes.items():
            seconds = solve(intensity, STARTS, batch, recipe, init=starts)[0]
            found[name].append(seconds / STARTS)
    found = {name: statistics.median(v) for name, v in found.items()}
    found["iterations"] = sum(s[-1] for s in segments())
    found["updates"] = sum(s[-1] for s in segments() if s[1])
    (out / "parts.json").write_text(json.dumps(found, indent=1), encoding="utf-8")
    print(found)


def save(path, runs, intensity, seconds):
    from share import save as save_share

    amplitude = np.sqrt(np.clip(intensity, 0, None))
    save_share(path, [r.object for r in runs], [r.support for r in runs], amplitude, seconds)


def fresh(args):
    from split import load_intensity

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    intensity = load_intensity(args.data)
    for k in range(args.count // STARTS):
        seconds, runs = solve(intensity, STARTS, 1, seed=args.seed + k)
        # The names share.py scores as the matched recipe.
        save(out / f"M.{k}.npz", runs, intensity, seconds / STARTS)


def table(args):
    from scipy.io import loadmat

    out = Path(args.out)
    found = json.loads((out / "speed.json").read_text(encoding="utf-8"))
    # In the order of the runs, so that the session's first comes first.
    paths = sorted(out.glob("lab-*.mat"), key=lambda p: int(p.stem.partition("-")[2]))
    lab_seconds = [loadmat(p, variable_names="seconds")["seconds"].item() for p in paths]
    ours = {
        "seconds": np.array(found["seconds"]),
        "first": found["first"],
        "fits": np.concatenate([np.load(out / f"M.{k}.npz")["fits"] for k in range(3)]),
    }
    lab = {
        "seconds": np.array(lab_seconds),
        "first": lab_seconds[0],
        "fits": np.load(args.lab)["fits"],
    }
    rng = np.random.default_rng(0)

    def cost(engine):
        pick = rng.integers(0, len(engine["fits"]), (DRAWS, len(engine["fits"])))
        kept = (engine["fits"][pick] <= CUTOFF).mean(1)
        pick = rng.integers(0, len(engine["seconds"]), (DRAWS, len(engine["seconds"])))
        return np.median(engine["seconds"][pick], 1) / kept

    drawn, middle = [], []
    lines = [
        (
            "| engine | s a start, median (range) | first call, s a start | kept of 60 "
            "| starts per kept start | s per kept start (95% interval) |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, engine in ((f"QoraPhaseCU, batch {found['batch']}", ours), ("lab engine", lab)):
        seconds, kept = engine["seconds"], int((engine["fits"] <= CUTOFF).sum())
        per = len(engine["fits"]) / kept
        drawn.append(cost(engine))
        middle.append(statistics.median(seconds) * per)
        low, high = np.quantile(drawn[-1], [0.025, 0.975])
        lines.append(
            f"| {name} | {np.median(seconds):.3g} ({seconds.min():.3g}-{seconds.max():.3g}) "
            f"| {engine['first']:.3g} | {kept} | {per:.2f} "
            f"| {middle[-1]:.3g} ({low:.3g}-{high:.3g}) |"
        )
    low, high = np.quantile(drawn[1] / drawn[0], [0.025, 0.975])
    verdict = "they differ" if low > 1 or high < 1 else "a tie"
    lines += [
        "",
        f"- lab engine over QoraPhaseCU: {middle[1] / middle[0]:.1f} ({low:.1f}-{high:.1f}), {verdict}",
        "- sweep, s a start: " + ", ".join(f"batch {b} {s:.3f}" for b, s in found["sweep"].items()),
    ]
    paths = sorted((out / "single").glob("lab-*.mat"))
    if paths:
        single = [loadmat(p, variable_names="seconds")["seconds"].item() for p in paths]
        middle_single = statistics.median(single)
        lines.append(
            f"- lab engine in single precision: {middle_single:.3g} s a start "
            f"({min(single):.3g}-{max(single):.3g}), {len(single)} runs; a start takes "
            f"{middle_single / np.median(ours['seconds']):.1f} times QoraPhaseCU's, in double "
            f"{np.median(lab['seconds']) / np.median(ours['seconds']):.1f} times"
        )
    text = "\n".join(lines) + "\n"
    (out / "speed.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=("check", "time", "fresh", "parts", "table"))
    parser.add_argument("--data")
    parser.add_argument("--out", required=True, help="local folder with the lab's start-<seed>.mat")
    parser.add_argument("--seed", type=int, default=100, help="first seed, for fresh")
    parser.add_argument("--count", type=int, default=FRESH, help="starts, for fresh")
    parser.add_argument("--lab", help="scores of the lab engine's 60 runs, for table")
    args = parser.parse_args()
    if args.what != "table" and not args.data:
        parser.error(f"{args.what} needs --data")
    if args.what == "table" and not args.lab:
        parser.error("table needs --lab")
    {"check": check, "time": measure, "fresh": fresh, "parts": parts, "table": table}[args.what](
        args
    )


if __name__ == "__main__":
    main()
