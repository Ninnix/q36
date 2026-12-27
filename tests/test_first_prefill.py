#!/usr/bin/env python3
"""Exercise the first resident Vulkan prompt in a fresh process per frontend."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
from types import SimpleNamespace
import urllib.request

import test_server_clients as clients


def server(model, home, client, binary):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    trace = home / (client + ".trace")
    cmd = ["./q36-server", *model, "--host", "127.0.0.1", "--port", str(port),
           "--trace", trace]
    proc = subprocess.Popen(cmd)
    try:
        deadline = time.monotonic() + 300
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(url + "/models", timeout=2) as response:
                    info = json.load(response)["data"][0]
                break
            except OSError:
                time.sleep(0.25)
        else:
            raise RuntimeError(f"server not ready (exit {proc.poll()})")
        if binary:
            args = SimpleNamespace(trace=trace, pi_compact=None, save=None)
            clients.check(client, binary, url, info["id"], info["context_length"], clients.PROMPT, args)
        elif info["id"] == "qwen4-35b-a3b":
            clients.check_replay(url, info["id"])
        else:
            # Cross Inkling's 512-row prefill boundary.
            prompt = "Count these words. " * 160
            reply = clients.chat(url, dict(model=info["id"], max_tokens=4,
                                          messages=[dict(role="user", content=prompt)]))
            assert reply["usage"]["prompt_tokens"] > 512
            assert reply["usage"]["completion_tokens"] > 0
            assert reply["choices"][0]["finish_reason"] in ("length", "stop")
        meta, _ = next(clients.trace_requests(trace, 0))
        assert int(meta["effective_prompt_tokens"]) > 0 and int(meta["cached_tokens"]) == 0
        print(f"PASS {client} first prefill ({meta['effective_prompt_tokens']} tokens)", flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", type=Path)
    parser.add_argument("--pi", type=Path)
    parser.add_argument("--opencode", type=Path)
    args = parser.parse_args()
    model = ["-m", args.model.resolve()] if args.model else []
    with tempfile.TemporaryDirectory(prefix="q36-prefill-") as tmp:
        home = Path(tmp)
        server(model, home, "server", None)
        for name in ("pi", "opencode"):
            if getattr(args, name):
                server(model, home, name, getattr(args, name))

        def run(exe, *options, env=None, check=True):
            return subprocess.run(["./" + exe, *model, *options], env=env, timeout=300,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, check=check)

        prompt = "What is 23 plus 19? Answer with the number only."
        trace = home / "agent.trace"
        work = home / "work"
        work.mkdir()
        cache = os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache"))
        run("q36-agent", "--non-interactive", "--chdir", work, "--trace", trace,
            "-p", prompt, env=dict(os.environ, HOME=tmp, XDG_CACHE_HOME=cache))
        assert "prefill sync done tool_round=0" in trace.read_text()
        run("q36", "-p", prompt, "-n", "4")
        run("q36-bench", "--prompt-file", "tests/long_context_story_prompt.txt",
            "--ctx-max", "2048", "--gen-tokens", "4")
        # A wrong answer also exits 1. Check that the evaluator reached decode.
        trace = home / "eval.trace"
        result = run("q36-eval", "--plain", "--questions", "1", "-n", "2048",
                     "--trace", trace, check=False)
        assert result.returncode in (0, 1)
        assert re.search(r"^generated_tokens: [1-9]", trace.read_text(), re.M)
        print("PASS agent, CLI, bench and eval first prefill")


if __name__ == "__main__":
    main()
