"""Does the result on dataset A carry over to a second scan (dataset B)?

    ... --with <qoraphasecu wheel> python benchmarks/speed.py fresh --data <B .mat> --out <pilot> \\
        --seed 300 --count 40
    ... python benchmarks/share.py score --rows M --data ... --out <pilot>
    ... python benchmarks/share.py score --lab <lab pilot runs> --data ... --out <pilot>
    ... python benchmarks/second.py --out <pilot>
    ... the same runs and scores with new seeds and 60 starts into <scored>
    ... python benchmarks/keep.py --data ... --out <scored> --cutoff <the pilot's>

Dataset B is another scan of the same experiment as dataset A, prepared the same way; the lab's
saved parameters for it are A's apart from the scan's geometry, which the iteration does not use.
It tests the recipe on other data, not on another instrument or sample preparation.

Fixed before any run on B:

- Recipe: the matched recipe through QoraPhaseCU and the lab engine, both unchanged from A.
- Cutoff: the median Fourier residual of 40 pilot starts of each engine, pooled, rounded up to
  three decimals. It uses no mutual error and no outcome. On A the same rule gives 0.312 or 0.313;
  0.313 was used there.
- Scored runs: 60 new starts of each engine, with seeds the pilot did not use.
- The scores and verdicts of ``keep.py``: the largest outcome at a mutual error of 0.15, the share
  in it before and after selection, whether selection works, and whether the engines differ. The
  target of 0.09 at 0.311 was set for A and is not judged on B.
- When the share before selection is already so high that its interval reaches 95%, selection has
  nothing to do on B, and that is the result.
- The result carries over when selection works for both engines and they tie on the error inside
  the outcome. Anything else is reported as not carrying over, with what failed.
"""

import argparse
import math
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, help="folder with the pilot's scores of share.py")
    out = Path(parser.parse_args().out)
    fits = [np.load(out / f"score-{name}.npz")["fits"] for name in ("M", "lab_engine")]
    if len(fits[0]) != len(fits[1]):
        raise SystemExit(f"the engines have {len(fits[0])} and {len(fits[1])} pilot starts")
    cutoff = math.ceil(np.median(np.concatenate(fits)) * 1000) / 1000
    print(f"medians {np.median(fits[0]):.4f} and {np.median(fits[1]):.4f}")
    print(f"cutoff {cutoff}")
    (out / "cutoff.txt").write_text(f"{cutoff}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
