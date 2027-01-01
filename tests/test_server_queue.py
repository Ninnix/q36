#!/usr/bin/env python3
"""Check API keys, the request queue and progress chunks on a live q36-server (Qwen4)."""
import argparse
import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
KEY = "test-key-two"
failed = 0


def check(what, ok, detail=""):
    global failed
    failed += not ok
    print(("PASS " if ok else "FAIL ") + what + (f" ({detail})" if detail != "" else ""), flush=True)


class Server:
    def __init__(self, port):
        self.port = port

    def open(self, method, path, body=None, headers=None, key=KEY):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        h = {"Content-Type": "application/json", **(headers or {})}
        if key:
            h["Authorization"] = "Bearer " + key
        c.request(method, path, json.dumps(body) if body is not None else None, h)
        return c, c.getresponse()

    def get(self, *args, **kw):
        c, r = self.open(*args, **kw)
        out = r.status, dict(r.getheaders()), r.read().decode()
        c.close()
        return out

    def metric(self, name):
        return int(re.search(rf"^{name} (\d+)", self.get("GET", "/metrics")[2], re.M).group(1))


class Chat(threading.Thread):
    """A streamed chat that records when each chunk arrived."""
    def __init__(self, server, prompt, tokens, start=True, **extra):
        super().__init__(daemon=True)
        self.body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": 0,
                     "seed": 7, "reasoning_effort": "none", "stream": True, **extra}
        self.server, self.t0, self.conn = server, time.monotonic(), None
        self.text, self.status, self.first, self.end = "", None, None, None
        self.progress, self.keys, self.ids, self.done = [], set(), set(), False
        if start:
            self.start()

    def run(self):
        try:
            self.conn, r = self.server.open("POST", "/v1/chat/completions", self.body)
            self.sock, self.status = r.fp.raw._sock, r.status
            for line in r:
                now = time.monotonic() - self.t0
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    self.done = True
                    break
                d = json.loads(line[6:])
                self.keys |= d.keys()
                self.ids.add(d["id"])
                if "prompt_progress" in d:
                    self.progress.append((now, d["prompt_progress"], d["choices"][0]["delta"], self.first is None))
                delta = d["choices"][0]["delta"].get("content") if d["choices"] else None
                if delta:
                    self.first = self.first or now
                    self.text += delta
            self.end = time.monotonic() - self.t0
        except (OSError, ValueError, AttributeError, http.client.HTTPException):
            pass    # The test closed this connection.

    def leave(self):
        wait_for(lambda: self.status, 5)
        self.sock.shutdown(socket.SHUT_RDWR)


def wait_for(cond, seconds):
    end = time.monotonic() + seconds
    while not cond():
        if time.monotonic() > end:
            return False
        time.sleep(0.05)
    return True


def test_keys(s):
    chat = {"messages": [{"role": "user", "content": "Reply with only OK."}], "max_tokens": 5}
    check("health needs no key", s.get("GET", "/health", key=None)[0] == 200)
    for path in ("/v1/models", "/metrics"):
        check(f"{path} needs a key", (s.get("GET", path, key=None)[0], s.get("GET", path)[0]) == (401, 200))
    for name, key in (("no key", None), ("a wrong key", "test-key"), ("both keys at once", "test-key-one,test-key-two")):
        code, head, body = s.get("POST", "/v1/chat/completions", chat, key=key)
        check(f"chat with {name}", code == 401 and head.get("WWW-Authenticate") == "Bearer" and
              json.loads(body)["error"]["message"] == "Invalid API Key", code)
    check("chat with a key", s.get("POST", "/v1/chat/completions", chat)[0] == 200)
    code, _, body = s.get("POST", "/v1/messages", chat, {"x-api-key": "test-key-one"}, key=None)
    check("messages with X-Api-Key", code == 200 and json.loads(body)["type"] == "message", code)
    code, _, body = s.get("POST", "/v1/messages", chat, {"x-api-key": "nope"}, key=None)
    check("messages error format", code == 401 and json.loads(body)["type"] == "error", code)
    big = {"messages": [{"role": "user", "content": "x" * 30_000_000}]}
    code, _, body = s.get("POST", "/v1/chat/completions", big, key=None)
    check("a refused 30 MB upload still sees the reply", code == 401 and "Invalid API Key" in body, code)
    preflight = s.get("OPTIONS", "/v1/chat/completions", headers={"Origin": "http://x"}, key=None)
    check("browser preflight needs no key", preflight[0] == 200 and
          "authorization" in preflight[1].get("Access-Control-Allow-Headers", "").lower())


def test_progress(s):
    text = "Summarize in one sentence: " + " ".join(f"Item {i} costs {i * 7 % 90} dollars." for i in range(400))
    plain = Chat(s, text, 40)
    plain.join()
    shown = Chat(s, "Again. " + text, 40, return_progress=True)
    shown.join()
    steps = [p for _, p, _, _ in shown.progress]
    counts = [p["processed"] for p in steps]
    check("chunks are unchanged without return_progress", not plain.progress and plain.done and plain.text)
    check("progress rises to the whole prompt", len(steps) > 2 and counts == sorted(counts) and
          counts[-1] == steps[-1]["total"], f"{len(steps)} chunks, last {steps[-1] if steps else None}")
    check("progress chunks are empty, come first and share one id", len(shown.ids) == 1 and
          all(delta == {} and early for _, _, delta, early in shown.progress))
    again = Chat(s, text, 40, return_progress=True)
    again.join()
    check("the reply is the same with progress", again.text == plain.text and again.done)


def test_queue(s, slots, limit):
    before = s.metric("q36_queue_full_total")
    long = [Chat(s, f"Write a detailed essay about the number {i}.", 700, ignore_eos=True) for i in range(slots)]
    check("sessions are busy", wait_for(lambda: s.metric("q36_requests_running") == slots, 20))
    queued = []
    for i in range(limit):
        queued.append(Chat(s, f"Reply with only the number {i}.", 5, return_progress=i < 2))
        wait_for(lambda: s.metric("q36_requests_waiting") == i + 1, 5)
    check(f"{limit} requests wait", s.metric("q36_requests_waiting") == limit)
    small = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5}
    code, head, body = s.get("POST", "/v1/chat/completions", small)
    check("the next one gets 503", code == 503 and head.get("Retry-After") == "5" and
          f"{limit} requests are already waiting" in body, body.strip())
    code, _, body = s.get("POST", "/v1/messages", small)
    check("and 529 on /v1/messages", code == 529 and json.loads(body)["error"]["type"] == "overloaded_error", code)
    t = time.monotonic()
    ok = s.get("GET", "/health", key=None)[0] == 200 and s.get("GET", "/v1/models")[0] == 200
    check("health and models answer meanwhile", ok, f"{(time.monotonic() - t) * 1000:.0f} ms")
    check("refusals are counted", s.metric("q36_queue_full_total") - before == 2)

    left = queued.pop(5)
    t = time.monotonic()
    left.leave()
    gone = wait_for(lambda: s.metric("q36_requests_waiting") <= limit - 1, 5)
    check("a client that leaves frees its place", gone, f"{time.monotonic() - t:.1f} s")
    queued.append(Chat(s, "Reply with only the word last.", 5))
    check("a new request takes it", wait_for(lambda: s.metric("q36_requests_waiting") == limit, 5))
    for c in long + queued:
        c.join(240)
    check("every accepted request finishes", all(c.done and c.status == 200 for c in long + queued))
    waits = [(round(t, 1), p["processed"]) for t, p, _, _ in queued[0].progress if p["processed"] == 0]
    check("progress arrives while waiting", len(waits) >= 2 and waits[0][0] < 3, waits)
    started = [c.t0 + (c.first or 1e9) for c in queued]
    order = sorted(range(len(queued)), key=started.__getitem__)
    check("requests run in arrival order", all(abs(i - n) < slots for n, i in enumerate(order)), order)
    check("no place is lost", (s.metric("q36_requests_waiting"), s.metric("q36_requests_running")) == (0, 0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default=str(ROOT / "q36-server"))
    p.add_argument("-m", "--model", default="gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
    p.add_argument("--single", action="store_true", help="use one session instead of two")
    p.add_argument("options", nargs="*", help="extra server options after --")
    args = p.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="q36-server-queue."))
    keys, log_path = tmp / "keys", tmp / "server.log"
    keys.write_text("# test keys\ntest-key-one\r\n" + KEY + "\n")
    keys.chmod(0o600)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [args.server, "-m", args.model, "--ctx", "16384", "--port", str(port), "--cors",
           "--api-key-file", str(keys)] + args.options
    if not args.single:
        cmd += ["--batched-session", "2"]
    with log_path.open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    try:
        assert wait_for(lambda: proc.poll() is not None or "listening on" in log_path.read_text(errors="replace"), 240)
        assert proc.poll() is None, log_path.read_text()[-2000:]
        s = Server(port)
        test_keys(s)
        test_progress(s)
        test_queue(s, 1 if args.single else 2, 20)
        busy = [Chat(s, f"Write a long essay about {i}.", 3000, ignore_eos=True) for i in range(6)]
        wait_for(lambda: s.metric("q36_requests_waiting") >= 4, 10)
        t = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        code = proc.wait(30)
        for c in busy:
            c.join(5)
        check("the server stops cleanly with requests waiting", code == 0, f"{time.monotonic() - t:.1f} s")
        text = log_path.read_text(errors="replace")
        check("keys are not in the log", "test-key" not in text and "API key required (2 loaded)" in text)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    print(f"log: {log_path}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
