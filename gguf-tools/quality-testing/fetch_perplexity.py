#!/usr/bin/env python3
"""Prepare pinned code samples using the offsets in ds4/docs/MISTRAL5.md."""

import hashlib
from pathlib import Path
import sys
from urllib.request import urlopen


def source(path, revision, digest):
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen("https://raw.githubusercontent.com/" + revision, timeout=30) as f:
            data = f.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"{path}: unexpected source SHA-256")
    if not path.exists():
        path.write_bytes(data)
    return data


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} DIR")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    redis = source(out / "t_zset.c",
                   "redis/redis/6a5fee67583480de1fec323649f43fd000001b49/src/t_zset.c",
                   "ad8052e32c3b7c23cc1bcc3dcf3e2419b932f52f81f0852c764b9505d33e0fc0")
    # GitHub did not resolve 94b1ca84. Use the commit publishing the recipe.
    agent = source(out / "ds4_agent.c",
                   "antirez/ds4/e87db232f5a69b99e62ae00e659d3d18ff6b69d3/ds4_agent.c",
                   "4005462b68e8d9e73ebe2395bec932966d5ded7304db72e2b4ceb7c501095c58")
    (out / "redis.txt").write_bytes(redis[30612:30612 + 6986])
    (out / "agent.txt").write_bytes(agent[379202:379202 + 3426])


if __name__ == "__main__":
    try:
        main()
    except OSError as e:
        sys.exit(f"fetch_perplexity: {e}")
