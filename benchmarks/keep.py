"""Keep only the best-fitting starts: does that leave one outcome, and what does it cost?

    ... python benchmarks/share.py run --rows M --seed 7 --data ... --out <folder>
    ... python benchmarks/share.py score --rows M --data ... --out <folder>
    ... python benchmarks/share.py score --lab <folder of lab-<seed>.mat> --data ... --out <folder>
    ... python benchmarks/keep.py --data <prepared intensity .mat> --out <folder>

``share.py`` found that the matched recipe (M) and the lab engine reach the same two outcomes on
dataset A, and that the rarer one fits the data worse. The Fourier residual needs no ground truth,
so it can be used to discard starts.

Fixed before the fresh starts were run:

- Cutoff: a start is kept when its Fourier residual, cut to its support and at its best real scale
  (``measured.residual``), is ``CUTOFF`` or below, the same number for both engines. It was chosen
  on the 60 starts of M and 60 lab runs of ``share.py``, where the best-fitting start outside the
  common outcome had 0.3142 (M) and 0.3161 (lab). Those runs are not used again here.
- Fresh starts: 60 for each engine, M with seeds 7 to 12 (ten starts each), the lab engine with
  seeds 100 to 159.
- Reported before and after selection: the share in the largest outcome (``outcomes.py``, cut
  0.15) with its 95% Wilson interval, the median mutual error inside it, the median residual, and
  the lowest agreement in phase over the shells of the transform (``agreement``). That last one
  stands in for the PRTF crossing: on the runs in hand neither the PRTF, whose outer shells divide
  by less than 0.1 counts a voxel, nor the agreement itself ever fell below 1/e. Cost: starts per
  kept start, with the interval that follows from the kept count.
- Selection works for an engine when the share's interval after selection lies above its interval
  before.
- The engines differ on the error inside the outcome after selection only when the 95% bootstrap
  interval of the difference, resampling starts, excludes zero. Otherwise they tie on it, and
  what separates the engines is the time a kept start costs.
- The target is a mutual error of 0.09 or below at a residual of 0.311 or below,
  both medians over the kept starts. It is reported as reached or not for each engine.

Selection prefers the better fit. It does not show that the outcome it keeps is the physical one.
"""

import argparse
from pathlib import Path

import numpy as np
from ladder import centered_fft
from outcomes import inner_error, largest_outcome, wilson
from split import load_intensity

from qoraphase.postprocess import align_to

CUTOFF = 0.313
DRAWS = 2000


def padded(obj, shape):
    """The cropped *obj* back in the centre of an array of the data's *shape*."""
    out = np.zeros(shape, obj.dtype)
    at = tuple(
        slice(n // 2 - m // 2, n // 2 - m // 2 + m) for n, m in zip(shape, obj.shape, strict=True)
    )
    out[at] = obj
    return out


def load(out, name):
    if name == "lab engine":
        kept = np.load(out / "score-lab_engine.npz")
        objects = kept["objects"]
    else:
        kept = np.load(out / "score-M.npz")
        objects = np.concatenate([np.load(p)["objects"] for p in sorted(out.glob("M.*.npz"))])
    return kept["errors"], kept["fits"], objects


def agreement(objects):
    """Lowest ratio, over the shells up to the array's edge, of the modulus of the mean transform
    of the aligned *objects* to their mean modulus: 1 for equal phases, about ``1/sqrt(n)`` for
    random ones."""
    first = objects[0] / np.linalg.norm(objects[0])
    total = modulus = 0
    for obj in objects:
        moved = np.asarray(align_to(obj / np.linalg.norm(obj), first, 10))
        wave = np.asarray(centered_fft(moved))
        total, modulus = total + wave, modulus + np.abs(wave)
    longest = max(first.shape)
    grid = np.meshgrid(*[np.arange(n) - n // 2 for n in first.shape], indexing="ij")
    radius = np.sqrt(sum((g / n) ** 2 for g, n in zip(grid, first.shape, strict=True)))
    shell = np.round(radius * longest).astype(int).ravel()
    ratio = np.bincount(shell, np.abs(total).ravel()) / np.bincount(shell, modulus.ravel())
    return float(ratio[: longest // 2 + 1].min())


def draws(errors, rng):
    """Bootstrap medians of the mutual error over resampled starts, pairs of a start with itself
    left out."""
    n = len(errors)
    found = []
    for _ in range(DRAWS):
        pick = rng.integers(0, n, n)
        i, j = np.triu_indices(n, 1)
        i, j = pick[i], pick[j]
        found.append(np.median(errors[i, j][i != j]))
    return np.array(found)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True, help="folder with the scores of share.py")
    parser.add_argument("--cutoff", type=float, default=CUTOFF, help="dataset A's by default")
    args = parser.parse_args()
    out = Path(args.out)
    intensity = load_intensity(args.data)
    rng = np.random.default_rng(0)

    lines = [
        (
            "| engine | starts | share in the largest outcome (95% interval) | error inside it "
            "| Fourier residual, median | phase agreement, lowest shell | starts per kept start |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    verdicts, boot = [], {}
    for name in ("QoraPhase, matched", "lab engine"):
        errors, fits, objects = load(out, name)
        spans = []
        for label, chosen in (
            ("all", np.arange(len(fits))),
            ("kept", np.flatnonzero(fits <= args.cutoff)),
        ):
            sub = errors[np.ix_(chosen, chosen)]
            inside = largest_outcome(sub)
            low, high = wilson(len(inside), len(chosen))
            spans.append((low, high))
            order = chosen[np.argsort(fits[chosen])]
            lowest = agreement([padded(objects[i], intensity.shape) for i in order])
            error = inner_error(sub, inside) if len(inside) > 1 else np.nan
            fit = np.median(fits[chosen])
            cost = "1"
            if label == "kept":
                least, most = wilson(len(chosen), len(fits))
                cost = f"{len(fits) / len(chosen):.2f} ({1 / most:.2f}-{1 / least:.2f})"
                pairs = sub[np.ix_(inside, inside)]
                boot[name] = draws(pairs, rng) if len(inside) > 1 else []
                reached = "reached" if error <= 0.09 and fit <= 0.311 else "not reached"
                verdicts.append(f"{name}: target {reached} ({error:.4f} at {fit:.4f})")
            lines.append(
                f"| {name}, {label} | {len(chosen)} | {len(inside) / len(chosen):.0%} "
                f"({low:.0%}-{high:.0%}) | {error:.3f} | {fit:.3f} | {lowest:.2f} | {cost} |"
            )
        works = "works" if spans[1][0] > spans[0][1] else "is not shown to work"
        verdicts.append(f"{name}: selection {works}")
    if all(len(b) for b in boot.values()):
        low, high = np.quantile(boot["QoraPhase, matched"] - boot["lab engine"], [0.025, 0.975])
        verdicts.append(
            f"error inside, QoraPhase minus lab: {low:+.3f} to {high:+.3f}, "
            + ("a tie" if low <= 0 <= high else "they differ")
        )
    else:
        verdicts.append("error inside: not defined, an engine's largest outcome is a single start")
    text = "\n".join(lines) + "\n\n" + "\n".join(f"- {v}" for v in verdicts) + "\n"
    (out / "keep.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
