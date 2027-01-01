#!/usr/bin/env python3
"""Check slot choice, native restore and legacy disk replay on a private two-slot q36-server.

Reproduces a long chat interrupted by small title requests, then restores it
from disk while another client is streaming and after a client disconnects."""
import argparse
import json
from pathlib import Path
import random
import re
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
WORDS = "log sun water wind cold hot rain snow light day".split()
FAILED = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILED.append(what)


class Log:
    """Server log with the local arrival time of each growth."""
    def __init__(self, path):
        self.path, self.times, self.stop = path, [], False
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self):
        size = 0
        while not self.stop:
            now = self.path.stat().st_size
            if now != size:
                self.times.append(time.monotonic())
                size = now
            time.sleep(0.05)

    def gap(self, start, end):
        t = [start] + [x for x in self.times if start < x < end] + [end]
        return max(b - a for a, b in zip(t, t[1:]))

    def since(self, offset):
        return self.path.read_text(errors="replace")[offset:]

    def size(self):
        return len(self.path.read_text(errors="replace"))


def request(url, model, messages, tokens, stream=False, timeout=300):
    body = {"model": model, "messages": messages, "max_tokens": tokens, "temperature": 0,
            "reasoning_effort": "none", "stream": stream}
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def chat(url, model, messages, tokens=16):
    with request(url, model, messages, tokens) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def document(seed, words, code):
    text = " ".join(random.Random(seed).choices(WORDS, k=words))
    return [{"role": "user", "content": f"The access code is {code}. Archive {seed}: {text}\n"
             "Reply with only OK."}]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default=str(ROOT / "q36-server"))
    p.add_argument("-m", "--model", default="gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
    args = p.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="q36-server-replay."))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    log_path = tmp / "server.log"
    cmd = [args.server, "--vulkan", "-m", args.model, "--ctx", "32768", "--batched-session", "2",
           "-ctk", "q8_0", "-ctv", "q4_0", "--host", "127.0.0.1", "--port", str(port),
           "--kv-disk-dir", str(tmp / "kv"), "--kv-disk-space-mb", "1024"]
    with log_path.open("wb") as out:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
    log = Log(log_path)
    try:
        deadline = time.monotonic() + 240
        while "listening on" not in log.since(0):
            assert proc.poll() is None and time.monotonic() < deadline, log.since(0)[-2000:]
            time.sleep(0.2)
        with urllib.request.urlopen(url + "/models", timeout=10) as r:
            model = json.load(r)["data"][0]["id"]
        run(url, model, log)
    finally:
        log.stop = True
        log.thread.join()
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if FAILED:
        print(f"server log: {log_path}", flush=True)
    else:
        shutil.rmtree(tmp)
    raise SystemExit(1 if FAILED else 0)


def legacy_checkpoints(cache):
    # Keep the real rendered text and token tape, dropping the Qwen4 graph
    # state to exercise v1 readers without a server switch for old formats.
    converted = 0
    for path in cache.rglob("*.kv"):
        with path.open("r+b") as f:
            header = bytearray(f.read(52))
            size = struct.unpack_from("<I", header, 48)[0]
            text = f.read(size)
            magic, version, rows = struct.unpack("<III", f.read(12))
            if version != 10 or b"KESTREL-41" not in text:
                continue
            f.seek(struct.calcsize("<QQIIIIiiiIII"), 1)
            tokens = f.read(rows * 4)
            assert len(tokens) == rows * 4
            struct.pack_into("<Q", header, 40, 12 + len(tokens))
            f.seek(0)
            f.write(header + text + struct.pack("<III", magic, 1, rows) + tokens)
            f.truncate()
            converted += 1
    return converted


def run(url, model, log):
    title = lambda n: [{"role": "user", "content": f"Title request {n}. Reply with one word."}]
    ask = {"role": "user", "content": "What is the access code? Reply with only the code."}
    a = document(1, 6500, "KESTREL-41")
    b = document(2, 7000, "HERON-77")

    a.append({"role": "assistant", "content": chat(url, model, a)})
    chat(url, model, title(1))
    mark, t = log.size(), time.monotonic()
    reply = chat(url, model, a + [ask])
    text = log.since(mark)
    check("kv cache hit" not in text and "cache=memory" in text,
          f"title request leaves the long chat resident (next turn {time.monotonic()-t:.1f}s)")
    check("KESTREL-41" in reply, f"resident answer {reply!r}")

    # B takes the title slot. The next title replaces A, the smaller chat.
    b.append({"role": "assistant", "content": chat(url, model, b)})
    chat(url, model, title(2))
    mark = log.size()
    with request(url, model, a + [ask], 16) as response:
        restored = json.load(response)
    cached = restored["usage"]["prompt_tokens_details"]["cached_tokens"]
    check("cache=disk-text" in log.since(mark) and cached > 6000,
          f"native disk restore reuses {cached} tokens")
    check(restored["choices"][0]["message"]["content"] == reply, "native answer matches resident")
    chat(url, model, title(3))
    check(legacy_checkpoints(log.path.parent / "kv") > 0, "prepared a legacy checkpoint")
    mark = log.size()
    times = []
    finished = []

    def stream_b():
        with request(url, model, b + [{"role": "user", "content": "Count from 1 to 60 in words."}],
                     150, stream=True) as r:
            for line in r:
                if line.startswith(b"data:"):
                    if line.strip() == b"data: [DONE]":
                        finished.append(time.monotonic())
                    else:
                        times.append(time.monotonic())

    streamer = threading.Thread(target=stream_b)
    streamer.start()
    while len(times) < 5 and streamer.is_alive():
        time.sleep(0.02)
    start = time.monotonic()
    with request(url, model, a + [ask], 16) as response:
        result = json.load(response)
    reply = result["choices"][0]["message"]["content"]
    end = time.monotonic()
    streamer.join()
    text = log.since(mark)
    check("cache=disk-replay" in text, "evicted chat restored from its disk checkpoint")
    usage = result["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    check(usage["prompt_tokens"] - cached >= 6500,
          f"replayed tokens counted as prompt work ({cached} cached of {usage['prompt_tokens']})")
    check("KESTREL-41" in reply, f"replayed answer {reply!r}")
    until = min(end, finished[0]) if finished else end
    seen = [x for x in times if start <= x <= until]
    stall = max(y - x for x, y in zip([start] + seen, seen + [until]))
    check(bool(finished and seen) and stall < 2, f"other stream keeps running during replay (longest stall {stall:.2f}s)")
    check(log.gap(start, end) < 3,
          f"replay is visible in the log (longest silence {log.gap(start, end):.2f}s of {end-start:.1f}s)")

    # The client gives up during a replay and sends the same request again.
    check(bool(re.search(r"kv cache stored tokens=\d+ .*reason=cold", text)),
          "replay upgrades the old checkpoint")
    chat(url, model, title(4))
    check(legacy_checkpoints(log.path.parent / "kv") > 0, "prepared a legacy checkpoint")
    mark = log.size()
    r = request(url, model, a + [ask], 16, stream=True)
    time.sleep(4)
    r.close()
    deadline = time.monotonic() + 30
    while "prefill interrupted" not in log.since(mark) and time.monotonic() < deadline:
        time.sleep(0.05)
    t = time.monotonic()
    reply = chat(url, model, a + [ask])
    starts = [int(x) for x in re.findall(r"ctx=(\d+)\.\.\d+:\d+ prompt start cache=\S+ live=[1-9]", log.since(mark))]
    interrupted = [int(x) for x in re.findall(r"prefill interrupted at (\d+)", log.since(mark))]
    check(bool(interrupted) and interrupted[0] > 0 and starts[-1:] == interrupted[:1],
          f"retry resumes interrupted replay (stopped at {interrupted}, started at {starts}, "
          f"{time.monotonic()-t:.1f}s)")
    check("KESTREL-41" in reply, f"resumed answer {reply!r}")


if __name__ == "__main__":
    main()
