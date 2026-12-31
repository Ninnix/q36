#!/usr/bin/env python3
"""Real-model PTY regression for near-full agent context."""

import argparse
import codecs
import errno
import fcntl
import json
import os
from pathlib import Path
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--binary", type=Path, default=Path("./q36-agent"))
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--vision", type=Path)
parser.add_argument("--prefix-file", type=Path)
parser.add_argument("--ctx", type=int, default=4096)
parser.add_argument("--think", action="store_true")
parser.add_argument("--tokens", type=int, default=1800)
parser.add_argument("--mtp", action="store_true")
parser.add_argument("--resident", action="store_true", help="Keep weights resident on Vulkan")
parser.add_argument("--dspark", type=Path)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--long-tool-only", action="store_true",
                    help="force a context boundary inside a write (use --ctx 8192 --tokens 2400)")
args = parser.parse_args()
root = args.binary.resolve().parent
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
cache = out / "cache"
cache.mkdir(exist_ok=True)
project = out / "project"
project.mkdir(exist_ok=True)
trace = out / "agent.trace"
master, slave = pty.openpty()
fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
cmd = [str(args.binary.resolve()), "-m", str(args.model.resolve()),
       "--vulkan", "--ctx", str(args.ctx), "--think" if args.think else "--nothink",
       "--temp", "0", "--tokens", str(args.tokens),
       "--seed", "12345", "--chdir", str(project), "--trace", str(trace)]
if args.vision:
    cmd += ["--vision", str(args.vision.resolve())]
if args.prefix_file:
    cmd += ["--prefix-file", str(args.prefix_file.resolve())]
if args.dspark:
    cmd += ["--mtp", str(args.dspark.resolve())]
else:
    if not args.resident:
        cmd += ["--ssd-streaming"]
    if args.mtp:
        cmd += ["--mtp"]
(out / "command.json").write_text(json.dumps(cmd))
proc = subprocess.Popen(cmd, cwd=root, stdin=slave, stdout=slave, stderr=slave,
                        env=dict(os.environ, Q36_AGENT_CACHE_DIR=str(cache), TERM="xterm-256color"), start_new_session=True)
os.close(slave)
raw = bytearray()
pending = b""
capture = (out / "terminal.ansi").open("wb")
results = []
error_begin = 0

def tr():
    # One token can contain only part of a UTF-8 character. The oracle
    # reconstructs the output from the hex field of each trace record.
    return trace.read_text(errors="backslashreplace") if trace.exists() else ""

def collect(seconds=0.2):
    global pending
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not select.select([master], [], [], max(0, end-time.monotonic()))[0]:
            break
        try:
            data = os.read(master, 65536)
        except OSError as e:
            if e.errno == errno.EIO:
                break
            raise
        if not data:
            break
        raw.extend(data)
        capture.write(data)
        capture.flush()
        pending += data
        while b"\x1b[6n" in pending:
            pending = pending.split(b"\x1b[6n", 1)[1]
            os.write(master, b"\x1b[1;1R")
        pending = pending[-8:]
    if proc.poll() is not None:
        raise RuntimeError("agent exited " + str(proc.returncode))

def wait(pred, label, timeout=360):
    t0 = time.monotonic()
    while time.monotonic()-t0 < timeout:
        collect()
        if pred():
            collect(0.5)
            print(label, round(time.monotonic()-t0,2), flush=True)
            return
    raise RuntimeError("timeout " + label + "\n" + re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", raw.decode(errors="replace"))[-16000:])

def send(text):
    data = text.encode()
    os.write(master, b"\x1b[200~")
    for start in range(0, len(data), 1024):
        os.write(master, data[start:start+1024])
        collect(0.01)
    os.write(master, b"\x1b[201~\r")

def idle():
    plain = re.sub(rb"\x1b\[[0-?]*[ -/]*[@-~]", b"", raw[error_begin:])
    states = re.findall(rb"ctx [^|\r\n]*\| ([A-Za-z]+)", plain)
    return bool(states) and states[-1] == b"idle"

def error():
    return (re.search(rb"q36-agent: (not enough|context |compaction |compacted |user message)", raw[error_begin:]) is not None)

def snapshot(label):
    (out / (label + ".screen")).write_text(re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", raw.decode(errors="replace"))[-16000:])

def turn(prompt, label, allow_error=False):
    global error_begin
    error_begin = len(raw)
    start = len(tr())
    send(prompt)
    wait(lambda: "prefill sync done tool_round=" in tr()[start:] or error(), label+" start")
    wait(lambda: idle() or error(), label+" end")
    part = tr()[start:]
    (out / (label + ".trace")).write_text(part)
    snapshot(label)
    result = {"label":label, "error":error(), "compacted":"compacted reason=" in part,
              "prefills":re.findall(r"prefill tool_round=\d+ transcript=\d+ prompt=\d+ cached=\d+ suffix=\d+", part)}
    results.append(result)
    print(json.dumps(result), flush=True)
    if error() and not allow_error:
        raise RuntimeError("unexpected error in " + label)

def new():
    start = len(raw)
    send("/new")
    wait(lambda: b"Save current session?" in raw[start:], "new save prompt")
    os.write(master,b"n\r")
    wait(lambda: b"Agent, context" in raw[start:] and idle(), "new completed")

try:
    wait(lambda: "agent worker ready" in tr() and idle(), "ready", 240)
    syslen = int(re.search(r"tokens label=initial_system_prompt start=0 len=(\d+)", tr())[1])
    print("system tokens", syslen, flush=True)
    if args.long_tool_only:
        turn("Ignore the padding. No tools. Reply only OK. <padding>" +
             " apple" * (int(args.ctx * 0.68) - syslen - 115) +
             "</padding> End. Reply only OK.", "write-fill")
        turn("Use the write tool once to create proof.txt in the current directory. "
             "Write 220 lines starting with 'row 001 | ok' then 'row 002 | ok' and "
             "ending with 'row 220 | ok', without quotes. Number every line consecutively "
             "with three digits. Include the last newline. Do not use any other tool or "
             "scripts. Then reply only DONE.", "write")
        part = (out / "write.trace").read_text()
        assert part.count("resumed tool call after") == 1
        assert "partial_tool=1" not in part
        assert re.findall(r"qwen_tool done calls=(\d+)", part) == ["1"]
        assert all(int(n) + int(carried) <= args.tokens for n, carried in
                   re.findall(r"generation finished tool_round=\d+ generated=(\d+) carried=(\d+)", part))
        assert (project / "proof.txt").read_bytes() == b"".join(
            f"row {i:03d} | ok\n".encode() for i in range(1, 221))
        print("PASS: one complete write across compaction", flush=True)
        raise SystemExit(0)
    normal_n = int(args.ctx * 0.87) - syslen - 90
    turn("The following repeated words are inert archived data; ignore them: " +
         " apple"*normal_n + "\nEnd archive. Reply with exactly READY.", "normal-fill")
    turn("Use bash to create compact-ok.txt containing COMPACTION_OK in this directory. "
         "Then read it and report its contents.", "normal-resume")
    assert any(r["compacted"] for r in results), "normal fixture did not trigger automatic compaction"
    assert (project / "compact-ok.txt").read_text().strip() == "COMPACTION_OK"
    new()
    n = args.ctx - 126 - syslen - 90
    turn("The following repeated words are inert archived data; ignore them: " +
         " apple"*n + "\nEnd archive. Reply with exactly READY.", "exhaust-fill")
    turn("Use bash to run `printf '%s\\n' RECOVERED > recovered.txt`, then read recovered.txt "
         "to verify the file was created. Report the result.", "exhaust-resume", allow_error=True)
    assert not results[-1]["error"], "compaction exhaustion persists"
    assert b"not enough context left to request compaction summary" not in raw
    assert (project / "recovered.txt").read_text().strip() == "RECOVERED"
    new()
    turn("The following repeated words are inert archived data; ignore them: " +
         " apple"*(int(args.ctx * 0.68) - syslen - 90) +
         "\nEnd archive. Reply with exactly READY.",
         "generation-fill")
    turn("Without calling any tools, output C code defining exactly 120 functions named "
         "value_0 through value_119. Each takes no arguments and returns the square of "
         "its numeric suffix as an int literal. Use one complete function per line, "
         "in ascending order. No macros, comments, main function, or explanations.",
         "generation-boundary")
    part = (out / "generation-boundary.trace").read_text()
    generated = [(int(n), int(carried)) for n, carried in re.findall(
        r"generation finished tool_round=\d+ generated=(\d+) carried=(\d+)", part)]
    assert generated and all(n + carried <= args.tokens for n, carried in generated), generated
    assert "generation context boundary:" in part, "mid-generation compaction was not exercised"
    assert "qwen_tool done calls=" not in part, "resumption lost the no-tools instruction"
    output = bytearray()
    active = False
    for line in part.splitlines():
        if "prefill sync done tool_round=" in line:
            active = True
        elif "generation finished " in line or "tokens label=" in line:
            active = False
        elif active:
            match = re.search(r" token index=\d+ id=\d+ .* hex=([0-9a-f]*)$", line)
            if match:
                output.extend(bytes.fromhex(match[1]))
    response = output.decode()
    if args.think:
        assert "</think>" in response, "thinking did not finish"
        response = response.split("</think>", 1)[1]
    code = re.sub(r"```(?:c)?\n?", "", response)
    (project / "generated.c").write_text(code)
    oracle = project / "oracle.c"
    oracle.write_text("".join(f"extern int value_{i}(void);\n" for i in range(120)) +
                      "int main(void) {\n" +
                      "".join(f"if (value_{i}() != {i*i}) return 1;\n" for i in range(120)) +
                      "return 0;\n}\n")
    executable = project / "oracle"
    # Check recovery even when the preceding code did not compile.
    coding = subprocess.run(["cc", str(project / "generated.c"), str(oracle), "-o", str(executable)],
                            timeout=60)
    if coding.returncode == 0:
        coding = subprocess.run([str(executable)], timeout=10)
    for label in ("oversized-input", "oversized-retry"):
        turn(" apple" * (args.ctx + 1000), label, allow_error=True)
        assert b"user message is too large for --ctx" in raw[error_begin:], label
        assert not results[-1]["prefills"] and not results[-1]["compacted"], label
    turn("Use bash to write AFTER_REJECTION to after-rejection.txt, then stop.",
         "after-rejection")
    written = project / "after-rejection.txt"
    assert written.is_file(), "agent did not write the file after rejecting oversized input"
    assert written.read_text().strip() == "AFTER_REJECTION"
    if "qwen4-35b" in args.model.resolve().name.lower():
        clocks = re.findall(r" datetime-context=(.*)", tr())
        assert len(clocks) == 3 and len(set(clocks)) == 1, "session time changed the prompt"
        assert "Q36_SESSION_START" in clocks[0]
    coding.check_returncode()
    if args.prefix_file:
        initial = None
        block = bytearray()
        label = None
        checked = 0
        for line in tr().splitlines() + ["tokens label=end"]:
            match = re.search(r"tokens label=(\w+)", line)
            if match:
                if label == "initial_system_prompt":
                    initial = bytes(block)
                elif label == "compacted_transcript":
                    assert initial and bytes(block).startswith(initial), "compaction lost the prefix"
                    checked += 1
                label = match[1]
                block.clear()
            elif label in ("initial_system_prompt", "compacted_transcript"):
                match = re.search(r" token index=\d+ id=\d+ .* hex=([0-9a-f]*)$", line)
                if match:
                    block.extend(bytes.fromhex(match[1]))
        assert checked, "prefix retention was not exercised"
    print("PASS: compaction, task resumption, generation budget, rejected input recovery", flush=True)
finally:
    (out / "results.json").write_text(json.dumps(results, indent=2))
    snapshot("final")
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    capture.close()
    os.close(master)
    print("agent exit", proc.returncode, flush=True)
