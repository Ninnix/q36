#!/usr/bin/env python3
"""Compare MTP with plain decoding on a two-slot q36-server (Qwen4).

The same greedy chats run alone and together on both servers. Replies must be
identical, including a follow-up turn that extends the generated state."""
import argparse
import json
from pathlib import Path
import os
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CODE = "Write a C function that merges two sorted integer arrays, then a short main that tests it."
PROSE = "Explain in three paragraphs how tides work and why they differ between coasts."


def chat(url, messages, tokens=200, temperature=0):
    body = {"messages": messages, "max_tokens": tokens, "temperature": temperature,
            "seed": 7, "reasoning_effort": "none"}
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        reply = json.load(r)
    choice = reply["choices"][0]
    return choice["message"]["content"], choice["finish_reason"], reply["usage"]["completion_tokens"]


def workload(url):
    """Return the replies to compare and the decode speeds."""
    ask = lambda text: [{"role": "user", "content": text}]
    out, speed = {}, {}
    chat(url, ask("Reply with only OK."), 16)
    for name, prompt in (("code", CODE), ("prose", PROSE)):
        t = time.monotonic()
        out[name] = chat(url, ask(prompt))
        speed[name] = out[name][2] / (time.monotonic() - t)
    turn = ask(CODE) + [{"role": "assistant", "content": out["code"][0]}]
    out["follow-up"] = chat(url, turn + ask("Name the function only."), 40)
    out["short reply"] = chat(url, ask("Reply with only OK."), 40)

    both = {}
    def run(name, prompt):
        both[name] = chat(url, ask(prompt))
    threads = [threading.Thread(target=run, args=x) for x in
               (("code together", CODE + " Use const."), ("prose together", PROSE + " Be concrete."))]
    t = time.monotonic()
    for x in threads:
        x.start()
    for x in threads:
        x.join()
    speed["together"] = sum(x[2] for x in both.values()) / (time.monotonic() - t)
    out.update(both)
    sampled = chat(url, ask(PROSE), 60, 0.7)
    return out, speed, bool(sampled[0].strip())


def serve(args, mtp, log_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [args.server, "--vulkan", "-m", args.model, "--ctx", "8192", "--batched-session", "2",
           "--host", "127.0.0.1", "--port", str(port)] + args.options
    if mtp:
        cmd.append("--mtp")
    with log_path.open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, Q36_MTP_STATS="1"))
    try:
        deadline = time.monotonic() + 240
        while "listening on" not in log_path.read_text(errors="replace"):
            assert proc.poll() is None and time.monotonic() < deadline, log_path.read_text()[-2000:]
            time.sleep(0.2)
        return workload(f"http://127.0.0.1:{port}/v1")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default=str(ROOT / "q36-server"))
    p.add_argument("-m", "--model", default="gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
    p.add_argument("options", nargs="*", help="extra server options after --, e.g. -- -ctk q8_0 -ctv q4_0")
    args = p.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="q36-server-mtp."))
    plain, plain_speed, _ = serve(args, False, tmp / "plain.log")
    mtp, mtp_speed, sampled = serve(args, True, tmp / "mtp.log")
    failed = 0
    checks = [(f"{n}: identical reply ({v[2]} tokens, {v[1]})", mtp[n] == v) for n, v in plain.items()]
    stats = re.search(r"MTP stats calls=(\d+) drafted=(\d+) accepted=(\d+)",
                      (tmp / "mtp.log").read_text(errors="replace"))
    checks.append((f"drafts were accepted ({stats.group(0) if stats else 'no stats'})",
                   bool(stats) and int(stats.group(3)) > 0))
    checks.append(("sampled reply", sampled))
    for what, ok in checks:
        print(("PASS " if ok else "FAIL ") + what)
        failed += not ok
    for name in plain_speed:
        print(f"{name}: {plain_speed[name]:.1f} -> {mtp_speed[name]:.1f} t/s")
    (tmp / "replies.json").write_text(json.dumps({"plain": plain, "mtp": mtp}, indent=1))
    print(f"logs: {tmp}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
