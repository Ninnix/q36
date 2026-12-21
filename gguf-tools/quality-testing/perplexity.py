#!/usr/bin/env python3
"""Score raw corpora with q36 and optionally gate the pooled log perplexity."""

import argparse
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys


def parse_score(text, ctx, limit):
    fields = text.split()
    row = dict(field.split("=", 1) for field in fields)
    if len(fields) != 8 or len(row) != 8:
        raise ValueError("expected one --perplexity-all summary")
    for key in ("tokens", "scored", "ctx", "windows"):
        row[key] = int(row[key])
    for key in ("nll", "avg_nll", "ppl"):
        row[key] = float(row[key])
    validate(row, ctx, limit)
    return row


def validate(row, ctx, limit):
    for key in ("tokens", "scored", "ctx", "windows"):
        if type(row[key]) is not int:
            raise ValueError(f"invalid {key}")
    n = row["scored"]
    expected = row["tokens"] - 32 if limit is None else limit
    if n <= 0 or n != expected or n > row["tokens"] - 32:
        raise ValueError(f"expected {expected} targets, got {n} from {row['tokens']} tokens")
    if row["ctx"] != ctx or row["windows"] != 1 + (n - 1) // (ctx - 32):
        raise ValueError("inconsistent context or window count")
    if not re.fullmatch("[0-9a-f]{16}", row["token_hash"]):
        raise ValueError("invalid token hash")
    for key in ("nll", "avg_nll", "ppl"):
        if type(row[key]) not in (int, float) or not math.isfinite(row[key]) or row[key] < 0:
            raise ValueError(f"invalid {key}")
    avg = row["nll"] / n
    if abs(row["avg_nll"] - avg) > 1.1e-9 or not math.isclose(
            row["ppl"], math.exp(avg), rel_tol=1.1e-9):
        raise ValueError("inconsistent log perplexity or perplexity")


def corpus_hash(path):
    data = path.read_bytes()
    if b"\0" in data:
        raise ValueError(f"{path}: embedded NUL")
    return hashlib.sha256(data).hexdigest()


def score(command, path, ctx, limit, digest):
    args = command + ["--perplexity-file", str(path), "--perplexity-all", "--ctx", str(ctx)]
    if limit is not None:
        args += ["-n", str(limit)]
    result = subprocess.run(args, stdout=subprocess.PIPE, text=True, check=True)
    row = parse_score(result.stdout, ctx, limit)
    if corpus_hash(path) != digest:
        raise ValueError(f"{path}: corpus changed during scoring")
    return dict(row, file=str(path), sha256=digest)


def summarize(rows, baseline=None):
    if baseline is not None:
        for row, old in zip(rows, baseline):
            for key in ("tokens", "scored", "token_hash"):
                if row[key] != old[key]:
                    raise ValueError(f"{row['file']}: {key} differs from baseline")
    count = sum(row["scored"] for row in rows)
    # Compare the printed sums before division so equality at the cutoff passes.
    nll = sum(Decimal(str(row["nll"])) for row in rows)
    avg = nll / count
    for i, row in enumerate(rows):
        line = (f"{row['file']} scored={row['scored']} windows={row['windows']} "
                f"avg_nll={row['avg_nll']:.9f} ppl={row['ppl']:.9f}")
        if baseline is not None:
            delta = (row["nll"] - baseline[i]["nll"]) / row["scored"]
            line += f" delta_avg_nll={delta:+.9f}"
        print(line)
    print(f"total scored={count} nll={nll:.9f} avg_nll={avg:.9f} ppl={math.exp(avg):.9f}")
    if baseline is not None:
        old = sum(Decimal(str(row["nll"])) for row in baseline)
        delta = float((nll - old) / count)
        print(f"baseline_avg_nll={old / count:.9f} delta_avg_nll={delta:+.9f} "
              f"ppl_change={100 * math.expm1(delta):+.6f}%")
        return delta


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__,
        epilog="Append -- ./q36 -m MODEL [options] to select a binary and runtime.")
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("-n", type=int, help="require exactly N targets per file (default: all)")
    parser.add_argument("--save", type=Path, help="write this run as JSON")
    parser.add_argument("--baseline", type=Path, help="compare with a saved run")
    parser.add_argument("--max-delta", type=float, help="fail above this increase in nats/token")
    parser.add_argument("files", nargs="+", type=Path)
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    command = argv[split + 1:] or ["./q36"]
    if args.ctx <= 32 or (args.n is not None and args.n < 1):
        parser.error("need --ctx > 32 and a positive target count")
    if args.max_delta is not None and (not args.baseline or not math.isfinite(args.max_delta)):
        parser.error("--max-delta requires a baseline and a finite limit")
    if args.save and args.save.resolve() in [p.resolve() for p in args.files + [args.baseline] if p]:
        parser.error("--save would overwrite an input")
    digests = [corpus_hash(path) for path in args.files]
    baseline = None
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())["scores"]
        if not isinstance(baseline, list) or len(baseline) != len(args.files):
            raise ValueError("missing scores or corpus count changed")
        for path, digest, old in zip(args.files, digests, baseline):
            validate(old, args.ctx, args.n)
            if old["sha256"] != digest:
                raise ValueError(f"{path}: SHA-256 differs from baseline")
    rows = [score(command, path, args.ctx, args.n, digest)
            for path, digest in zip(args.files, digests)]
    delta = summarize(rows, baseline)
    if args.save:
        args.save.write_text(json.dumps(dict(command=command, scores=rows), indent=2) + "\n")
    if args.max_delta is not None and delta > args.max_delta:
        print(f"log perplexity regression exceeds {args.max_delta} nats/token", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, subprocess.CalledProcessError) as e:
        sys.exit(f"perplexity: {e}")
