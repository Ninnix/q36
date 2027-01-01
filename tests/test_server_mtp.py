#!/usr/bin/env python3
"""Compare MTP with plain decoding on q36-server (Qwen4), with two slots by default.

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


TOOLS = [{"type": "function", "function": {
    "name": "write_file", "description": "Write a text file.",
    "parameters": {"type": "object", "required": ["path", "content"], "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}}}}}]
WRITE = ("Use write_file to create list.html: an HTML page with a table of five planets, then a "
         "script with a for loop (i < 5) that logs each row. Call the tool now.")


def chat(url, messages, tokens=200, temperature=0, tools=None, effort="none"):
    body = {"messages": messages, "max_tokens": tokens, "temperature": temperature,
            "seed": 7, "reasoning_effort": effort}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        reply = json.load(r)
    choice = reply["choices"][0]
    text = (choice["message"].get("reasoning_content") or "") + (choice["message"]["content"] or "")
    calls = [x["function"] for x in choice["message"].get("tool_calls") or []]
    if calls:
        text = json.dumps([text, calls])
    return text, choice["finish_reason"], reply["usage"]["completion_tokens"]


def written(reply):
    """Return the file content if the reply is one valid write_file call."""
    if reply[1] != "tool_calls":
        return ""
    calls = json.loads(reply[0])[1]
    return json.loads(calls[0]["arguments"]).get("content", "") if len(calls) == 1 else ""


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

    t = time.monotonic()
    out["tool call"] = chat(url, ask(WRITE), 900, tools=TOOLS)
    speed["tool call"] = out["tool call"][2] / (time.monotonic() - t)
    content = written(out["tool call"])
    out["tool result"] = chat(url, ask(WRITE) + [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
         "function": {"name": "write_file", "arguments": json.dumps({"path": "list.html", "content": content})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"}], 60, tools=TOOLS)

    t = time.monotonic()
    out["reasoned tool call"] = chat(url, ask(
        "Use write_file to save fib.py, a Python script that prints 20 Fibonacci numbers."),
        900, tools=TOOLS, effort="medium")
    speed["reasoned tool call"] = out["reasoned tool call"][2] / (time.monotonic() - t)

    both = {}
    def run(name, prompt, tools=None):
        both[name] = chat(url, ask(prompt), tools=tools)
    threads = [threading.Thread(target=run, args=x) for x in
               (("code together", CODE + " Use const."), ("prose together", PROSE + " Be concrete.", TOOLS))]
    t = time.monotonic()
    for x in threads:
        x.start()
    for x in threads:
        x.join()
    speed["together"] = sum(x[2] for x in both.values()) / (time.monotonic() - t)
    out.update(both)
    sampled = chat(url, ask(PROSE), 60, 0.7)
    call = chat(url, ask(WRITE), 900, 0.7, TOOLS)
    return out, speed, bool(sampled[0].strip()) and bool(content) and "<" in written(call)


def serve(args, mtp, log_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [args.server, "--vulkan", "-m", args.model, "--ctx", "8192",
           "--host", "127.0.0.1", "--port", str(port)] + args.options
    if not args.single:
        cmd += ["--batched-session", "2"]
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
    p.add_argument("--single", action="store_true", help="use one slot; the paired chats then queue")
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
    checks.append(("sampled reply and sampled tool call", sampled))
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
