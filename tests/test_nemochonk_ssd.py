"""Run sequentially on one BC-250. Each process starts with an empty expert cache."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


cases = [
    ("default", {}),
    ("1024 slots", {}),
    ("late reads", {"Q36_NC_EARLY": "0"}),
    ("no prediction", {"Q36_SSD_ROUTE_PREFETCH": "0"}),
    ("serial reads", {"Q36_NC_ASYNC": "0", "Q36_SSD_ROUTE_PREFETCH": "0"}),
    ("defer resident", {"Q36_NC_RESIDENT": "0"}),
    ("wait for DOWN", {"Q36_NC_UP": "0"}),
    ("buffered", {"Q36_NC_DIRECT": "0"}),
    ("LRU", {"Q36_NC_FREQ": "0"}),
    ("one row", {}),
    ("repeat", {}),
]


def run(name, options, model, n):
    env = dict(os.environ, Q36_SSD_PROFILE="1")
    for _, switches in cases:
        for key in switches:
            env.pop(key, None)
    env.pop("Q36_VK_PREFILL_CHUNK", None)
    env.pop("Q36_NC_AHEAD", None)
    env.update(options)
    with tempfile.TemporaryDirectory() as out:
        cmd = ["./q36-bench", "-t", "12", "-m", model, "--vulkan", "--ssd-streaming",
               "--prompt-file", "tests/long_context_story_prompt.txt",
               "--ctx-start", str(n), "--ctx-max", str(n), "--ctx-alloc", str(n * 2),
               "--gen-tokens", "16", "--dump-frontier-logits-dir", out]
        if name == "one row":
            cmd += ["--prefill-chunk", "1"]
        if name == "1024 slots":
            cmd += ["--ssd-streaming-cache-experts", "1024"]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr)
        logits = json.loads((Path(out) / f"frontier_{n:06}.logits.json").read_text())["logits"]
    row = r.stdout.strip().splitlines()[-1].split(",")
    profile = next(line for line in r.stderr.splitlines() if "NemoChonk cache=" in line)
    stats = dict(re.findall(r"(\w+)=([\d/]+)", profile))
    peak = int(re.search(r"Vulkan memory bench .*?peak=(\d+)", r.stderr)[1])
    requests = sum(int(stats[k]) for k in ("hits", "reuse", "reads", "useful"))
    if requests != (int(row[1]) + int(row[3])) * 28 * 10:
        sys.exit(f"{name} lost an expert route")
    profiled = 0
    for line in r.stderr.splitlines():
        if "NemoChonk prefill rows=" not in line:
            continue
        p = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+) ", line)}
        profiled += p["rows"]
        if p["routes"] != p["rows"] * 280 or p["routes"] != sum(
                p[k] for k in ("resident", "reuse", "demand", "useful")):
            sys.exit(f"{name} prefill route count mismatch")
        if not (p["useful"] <= p["predicted"] and
                p["useful"] <= p["covered"] <= p["useful"] + p["reuse"]):
            sys.exit(f"{name} invalid prediction counters")
    if name != "one row" and 1 < n <= 4096 and profiled != n:
        sys.exit(f"{name} missing prefill counters")
    if options.get("Q36_NC_DIRECT") == "0" and int(stats["direct"]):
        sys.exit("buffered run used direct I/O")
    if options.get("Q36_SSD_ROUTE_PREFETCH") == "0" and int(stats["prefetched"]):
        sys.exit("unexpected speculative reads")
    if options.get("Q36_NC_RESIDENT") == "0" and int(stats["resident_early"]):
        sys.exit("unexpected early resident work")
    if options.get("Q36_NC_UP") == "0" and int(stats["up_early"]):
        sys.exit("unexpected early UP dispatch")
    total = int(stats["bytes"]) + int(stats["prefetch_bytes"])
    print(f'{name:16} {row[2]:>6} {row[4]:>6} {peak/2**30:6.2f} {total/1e9:7.3f} '
          f'{stats["cache"]:>10} {stats["useful"]:>5}/{stats["prefetched"]} '
          f'direct={stats["direct"]} fallback={stats["fallback"]} '
          f'evictions={stats["evictions"]} resident={stats["resident_early"]} '
          f'up={stats["up_early"]}', flush=True)
    return logits


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(f"usage: {sys.argv[0]} model.gguf [prompt-tokens]")
    n = int(sys.argv[2]) if len(sys.argv) == 3 else 128
    reference = None
    print("case             prompt decode    GiB read-GB      cache   used/ahead")
    for name, options in cases:
        logits = run(name, options, sys.argv[1], n)
        if reference is None:
            reference = logits
        if len(logits) != 262144 or logits != reference:
            sys.exit(f"{name} changed the prompt frontier")
    print("All 262144 prompt logits match across configurations.")
