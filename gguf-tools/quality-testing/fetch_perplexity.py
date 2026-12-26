#!/usr/bin/env python3
"""Extract pinned QuarkStar sources and, optionally, the Redis benchmark."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
REVISION = "24ec4592aa572a7c7b86fd706728e9dd7486f4a3"
REDIS_SHA256 = "148e2bf855b7eb2505c701b95ed4c7f5469e9040f102a3d2f20484dca359bcec"
SOURCES = {
    "q36.c": "9f8c3a85a322ff2ed4d7e3e4caea80a25f6e5354b4cbeb5e8c5978825b9e8da8",
    "q36_agent.c": "2b6d09e5ba2d367122b1603fae972dd6664d3d5dd62d3a8e4e24d984183c31a1",
}

# The first 32 tokens end at the same byte across the supported tokenizers
# on both short excerpts. Keep the long run disjoint from the engine excerpt.
SAMPLES = (
    ("q36-engine.txt", "q36.c", 606714, 5032),
    ("q36-agent.txt", "q36_agent.c", 308122, 4667),
    ("q36-long.txt", "q36.c", 307639, 155591),
)


def source(name):
    path = ROOT / name
    if path.is_file():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == SOURCES[name]:
            return data
    data = subprocess.check_output(["git", "show", f"{REVISION}:{name}"], cwd=ROOT)
    if hashlib.sha256(data).hexdigest() != SOURCES[name]:
        raise ValueError(f"{name}: unexpected SHA-256 at {REVISION}")
    return data


def prepare(out, redis=None):
    sources = {name: source(name) for name in SOURCES}
    if redis is not None:
        # Match the historical Redis excerpt, even if the rest of the file changed.
        excerpt = redis.read_bytes()[30612:37598]
        if hashlib.sha256(excerpt).hexdigest() != REDIS_SHA256:
            raise ValueError(f"{redis}: unexpected Redis excerpt at byte 30612")
    out.mkdir(parents=True, exist_ok=True)
    if redis is not None:
        (out / "redis.txt").write_bytes(excerpt)
    for file, name, start, size in SAMPLES:
        text = sources[name][start:start + size]
        if len(text) != size:
            raise ValueError(f"{name}: truncated excerpt")
        (out / file).write_bytes(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--redis", type=Path, metavar="T_ZSET_C", help="include the pinned Redis excerpt")
    args = parser.parse_args()
    try:
        prepare(args.out, args.redis)
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        sys.exit(f"fetch_perplexity: {e}")
