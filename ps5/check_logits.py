"""Compare top-two traces from identical prompts. Stop when prefixes diverge."""
import argparse
import math
from pathlib import Path


def load(path):
    rows = []
    for line in path.read_text().splitlines():
        step, first, a, second, b = line.split()
        row = int(first), float(a), int(second), float(b)
        if (int(step) != len(rows) or min(row[0], row[2]) < 0 or row[0] == row[2]
                or not math.isfinite(row[1]) or not math.isfinite(row[3]) or row[1] < row[3]):
            raise ValueError(f"{path} invalid step {len(rows)}")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def compare(reference, candidate, tolerance):
    worst = 0.0
    runner = None
    for i, (a, b) in enumerate(zip(reference, candidate)):
        if a[0] != b[0]:
            print(f"First different token at step {i}, {a[0]} vs {b[0]}, "
                  f"top-two margins {a[1]-a[3]:.6g} vs {b[1]-b[3]:.6g}")
            return False
        worst = max(worst, abs(a[1]-b[1]))
        if a[2] == b[2]:
            worst = max(worst, abs(a[3]-b[3]))
        elif runner is None:
            runner = i
    if len(reference) != len(candidate):
        print(f"Different trace lengths {len(reference)} vs {len(candidate)}")
        return False
    print(f"{len(reference)} first choices matched, maximum shared logit difference {worst:.6g}")
    if runner is not None:
        print(f"First different second choice at step {runner}")
    return runner is None and worst <= tolerance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--atol", type=float, default=0.0)
    args = parser.parse_args()
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("Expected a finite nonnegative tolerance")
    try:
        ok = compare(load(args.reference), load(args.candidate), args.atol)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    raise SystemExit(0 if ok else 1)
