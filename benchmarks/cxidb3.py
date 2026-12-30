"""CXIDB 3 again: which difference from the paper keeps the starts from agreeing?

    uv run --python 3.14+gil --with h5py --with <qoraphasecu wheel> python benchmarks/cxidb3.py \\
        --data <folder for the entry> --out <folder> --arm F --starts 20 --seed 1

Six arms, each a change to the one it names:

- A: the schedule of ``cxidb.py``. HIO, a support update every 70 iterations at 0.2 of the largest
  amplitude, blur from 3 px FWHM towards 0.7 px at iteration 5000; 3500 iterations, then 200 ER.
- D: A with the paper's stop rule. The support is the one found four updates before the image error
  passes 0.2.
- F: A with the streaks on both detector axes left unmeasured, 16 px on each side. The paper does
  not mention this. The width is where the streaks fall to twice the level beside them.
- G: F with the stop rule.
- H: G with the threshold at 0.2 of the largest intensity, as the paper states it.
- I: H with the pattern of the flat detector remapped to equal steps of the momentum transfer.

Fixed before the scored runs:

- 20 starts an arm, the same seeds in each, none rejected.
- Score: the median mutual error over all pairs of starts, after the best shift and twin.
- An average of 250 starts, as in the paper, is made only for the best arm and only when its median
  is below 0.6 and its median support above 200 px. Otherwise the entry is not reproduced.

The image error is the power of the modulus-projected object outside the support over its power
inside, as a root, after 200 ER iterations. During HIO it is above 0.2 from the first updates on
and does not grow steadily. The engine returns only the last support, so the update where the error
passes the limit is found by bisection over runs of different length from the same seed.
"""

import argparse
import json
import time
from pathlib import Path

import cxidb
import numpy as np
import qoraphasecu as qpc
import scipy.fft as sf
from scipy.ndimage import map_coordinates

import qoraphase as qp

SHAPE = (1200, 1296)
DISTANCE = 55e-3 / 20e-6  # sample to detector, in pixels
EVERY, ITERATIONS = 70, 3500
LIMIT, BACK = 0.2, 4
STREAK = 16
STOPPED, STREAKLESS, ON_INTENSITY, CURVED = "DGHI", "FGHI", "HI", "I"


def prepared(data, arm):
    entry = cxidb.ENTRIES[3]
    raw = cxidb.load(cxidb.fetch(entry, data), entry.dataset)
    intensity, mask, (cy, cx), _ = cxidb.cleaned(raw)
    y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in SHAPE), indexing="ij")
    if arm in CURVED:
        cos = np.sqrt(1 - (x**2 + y**2) / DISTANCE**2)
        at = [cy + y / cos, cx + x / cos]
    else:
        cos = np.ones(SHAPE)
        at = [round(cy) + y, round(cx) + x]
    bad = map_coordinates(mask.astype(float), at, order=1, cval=1.0) > 0.01
    if arm in STREAKLESS:
        bad |= (np.abs(x) < STREAK) | (np.abs(y) < STREAK)
    pattern = np.where(bad, 0, map_coordinates(intensity, at, order=1) / cos**3)
    support = np.asarray(qp.CDI(pattern, mask=bad).support)
    return pattern.astype(np.float32), bad, support


def spectrum(obj):
    return sf.fftshift(sf.fft2(sf.ifftshift(obj), workers=4))


class Arm:
    def __init__(self, data, arm):
        self.arm = arm
        self.intensity, self.mask, self.support = prepared(data, arm)
        self.amplitude = np.sqrt(self.intensity)

    def run(self, updates, seed):
        threshold = 0.2**0.5 if self.arm in ON_INTENSITY else 0.2
        steps = [qpc.HIO(EVERY, 0.9)]
        for i in range(1, updates + 1):
            fwhm = max(0.7, 3 - 2.3 * i * EVERY / 5000)
            steps += [qpc.Shrinkwrap(threshold, fwhm / 2.3548), qpc.HIO(EVERY, 0.9)]
        return qpc.reconstruct(
            self.intensity,
            support=self.support,
            mask=self.mask,
            recipe=qpc.Recipe(*steps, qpc.ER(200)),
            seed=seed,
            backend="cuda",
            variant="fused",
        )

    def image_error(self, result):
        f, seen = spectrum(result.object), ~self.mask
        measured = self.amplitude[seen]
        scale = (np.abs(f[seen]) * measured).sum() / (measured**2).sum()
        f = np.where(self.mask, f, scale * self.amplitude * np.exp(1j * np.angle(f)))
        power = np.abs(sf.fftshift(sf.ifft2(sf.ifftshift(f), workers=4))) ** 2
        inside = power[result.support].sum()
        return float(np.sqrt((power.sum() - inside) / inside))

    def updates(self, seed):
        last = ITERATIONS // EVERY - 1
        if self.arm not in STOPPED or self.image_error(self.run(last, seed)) <= LIMIT:
            return last
        low, high = 0, last
        while high - low > 1:
            middle = (low + high) // 2
            if self.image_error(self.run(middle, seed)) > LIMIT:
                high = middle
            else:
                low = middle
        return max(high - BACK, 0)

    def residual(self, obj):
        f, measured = np.abs(spectrum(obj))[~self.mask], self.amplitude[~self.mask]
        c = (f * measured).sum() / (f**2).sum()
        return float(np.linalg.norm(c * f - measured) / np.linalg.norm(measured))


def mutual_errors(objects):
    waves = [sf.fft2(o / np.linalg.norm(o), workers=4) for o in objects]
    errors = []
    for i, a in enumerate(waves):
        for b in waves[:i]:
            peak = max(np.abs(sf.ifft2(a * c, workers=4)).max() for c in (b.conj(), b))
            errors.append(float(np.sqrt(max(0, 1 - min(1, peak) ** 2))))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices="ADFGHI", required=True)
    parser.add_argument("--starts", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    arm, objects, runs = Arm(args.data, args.arm), [], []
    for seed in range(args.seed * 1000, args.seed * 1000 + args.starts):
        began = time.perf_counter()
        updates = arm.updates(seed)
        result = arm.run(updates, seed)
        objects.append(result.object.astype(np.complex64))
        run = {
            "seed": seed,
            "updates": updates,
            "residual": arm.residual(result.object),
            "support": int(result.support.sum()),
            "s": time.perf_counter() - began,
        }
        runs.append(run)
        print(args.arm, run, flush=True)

    errors = mutual_errors(objects)
    summary = {
        k: float(np.median([r[k] for r in runs])) for k in ("updates", "residual", "support")
    }
    if errors:
        summary |= {"mutual error, median": float(np.median(errors)), "lowest": min(errors)}
    name = f"{args.arm}-{args.seed}.json"
    (args.out / name).write_text(json.dumps({"summary": summary, "runs": runs}, indent=1))
    print(args.arm, summary)


if __name__ == "__main__":
    main()
