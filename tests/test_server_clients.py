#!/usr/bin/env python3
"""Check file reads, tool replay and optional disk restores on an idle q36-server."""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time
import urllib.request

PROMPT = ("Read ticket.txt in the current directory using the file read tool. "
          "Use no other tool. Return only the exact ticket code from the file.")


def chat(url, body):
    # Tool schemas are part of the rendered prompt. Match client JSON spacing.
    raw = json.dumps(body, separators=(",", ":"), ensure_ascii=False)
    req = urllib.request.Request(url + "/chat/completions", data=raw.encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)


def check_replay(url, model):
    schema = {"name": "get_ticket", "description": "Get the ticket code for a station.",
              "parameters": {"type": "object", "properties": {"station": {"type": "string"}},
                             "required": ["station"]}}
    messages = [{"role": "user", "content": "Use get_ticket for station Rome. "
                 "You must call this tool before answering."}]

    body = {"model": model, "messages": messages, "max_tokens": 192, "temperature": 0,
            "reasoning_effort": "none", "tools": [{"type": "function", "function": schema}]}
    first = chat(url, body)
    assistant = first["choices"][0]["message"]
    call, = assistant["tool_calls"]
    assert call["function"]["name"] == "get_ticket"
    assert json.loads(call["function"]["arguments"]) == {"station": "Rome"}
    code = "PYR-" + secrets.token_hex(4)
    messages.extend([assistant, {"role": "tool", "tool_call_id": call["id"], "content": code}])
    reply = chat(url, body)
    assert code in reply["choices"][0]["message"]["content"]
    cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached >= first["usage"]["prompt_tokens"], "lost tool-call prefix"
    print(f"PASS tool replay with {cached} cached tokens", flush=True)


def configure(name, home, work, url, model, ctx, prompt):
    if name.startswith("pi"):
        api = {"pi": "openai-completions", "pi-responses": "openai-responses",
               "pi-messages": "anthropic-messages"}[name]
        provider = "openai" if name == "pi-responses" else "q36"
        settings = home / ".pi/agent"
        settings.mkdir(parents=True)
        config = {
            "api": api, "apiKey": "local",
            "baseUrl": url.removesuffix("/v1") if name == "pi-messages" else url,
            "models": [{"id": model, "name": model, "input": ["text"], "reasoning": True,
                        "thinkingLevelMap": {"off": "none"}, "contextWindow": ctx,
                        "maxTokens": 1024, "cost": dict(input=0, output=0, cacheRead=0, cacheWrite=0)}],
        }
        if name == "pi":
            config["compat"] = dict(supportsStore=False, supportsDeveloperRole=False,
                                    supportsReasoningEffort=True, supportsUsageInStreaming=True,
                                    supportsStrictMode=False, thinkingFormat="openai",
                                    maxTokensField="max_tokens")
        (settings / "models.json").write_text(json.dumps({"providers": {provider: config}}))
        return ["--no-session", "--provider", provider, "--model", model,
                "--thinking", "off", "-p", "--tools", "read", prompt]
    if name == "opencode":
        config = {
            "name": "QuarkStar", "package": "@ai-sdk/openai-compatible",
            "settings": {"baseURL": url, "apiKey": "local"},
            "models": {model: {
                "name": model, "limit": {"context": ctx, "output": 1024},
                "capabilities": {"tools": True, "reasoning": {"supported": True}},
                "variants": [{"id": "none", "body": {"reasoning_effort": "none"}}],
            }},
        }
        (work / "opencode.json").write_text(json.dumps({
            "model": "q36/" + model, "providers": {"q36": config}}))
        return ["run", "--standalone", "--model", "q36/" + model + "#none", prompt]
    if name == "openclaw":
        settings = home / ".openclaw"
        settings.mkdir(mode=0o700)
        config = {
            "agents": {"defaults": {
                "model": {"primary": "quarkstar/" + model}, "workspace": str(work),
                "skipBootstrap": True, "thinkingDefault": "off", "maxConcurrent": 1}},
            "tools": {"allow": ["read"], "fs": {"workspaceOnly": True}},
            "models": {"mode": "replace", "providers": {"quarkstar": {
                "baseUrl": url, "apiKey": "local", "api": "openai-completions",
                "models": [{
                    "id": model, "name": model, "reasoning": True, "input": ["text"],
                    "contextWindow": ctx, "maxTokens": 1024,
                    "compat": {"thinkingFormat": "qwen-chat-template", "supportsStore": False,
                               "supportsDeveloperRole": False, "supportsReasoningEffort": True,
                               "supportsUsageInStreaming": True, "supportsStrictMode": False,
                               "maxTokensField": "max_tokens"},
                }],
            }}},
        }
        (settings / "openclaw.json").write_text(json.dumps(config))
        return ["agent", "--local", "--agent", "main", "--session-id", "q36-read",
                "--thinking", "off", "--timeout", "240", "--json", "-m", prompt]
    settings = home / ".hermes"
    settings.mkdir()
    (settings / "config.yaml").write_text(f"""model:
  default: {model}
  provider: custom
  base_url: "{url}"
  api_key: local
  api_mode: chat_completions
  context_length: {ctx}
agent:
  reasoning_effort: none
  max_turns: 4
gateway:
  unmanaged_idle_exit_seconds: 5
""")
    return ["chat", "--oneshot", "--reasoning", "none", "--toolsets", "file",
            "--max-turns", "4", "-Q", "-q", prompt]


def check(name, binary, url, model, ctx, prompt, args):
    start = args.trace.stat().st_size if args.trace else 0
    with tempfile.TemporaryDirectory(prefix="q36-client-") as tmp:
        home = Path(tmp)
        work = home / "work"
        work.mkdir()
        code = "LIME-" + secrets.token_hex(4)
        (work / "ticket.txt").write_text(f"Ticket code {code}\n")
        # Never pass the developer's credentials, sessions or project settings to a client.
        env = dict(PATH=os.environ["PATH"], HOME=tmp, TERM="dumb", NO_COLOR="1", LANG="C.UTF-8",
                   NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1",
                   HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1",
                   PI_SKIP_VERSION_CHECK="1", OPENCODE_DISABLE_AUTOUPDATE="1",
                   OPENCODE_DISABLE_modelS_FETCH="1", OPENCODE_DISABLE_DEFAULT_PLUGINS="true",
                   OPENCODE_DISABLE_LSP_DOWNLOAD="true", OPENCODE_DISABLE_SHARE="true",
                   HERMES_HOME=str(home / ".hermes"), HERMES_DISABLE_UPDATE_CHECK="1",
                   HERMES_NO_TELEMETRY="1", OPENCLAW_DISABLE_BONJOUR="1",
                   OPENCLAW_SKIP_CHANNELS="1", OPENCLAW_SKIP_CRON="1")
        cmd = [binary.absolute(), *configure(name, home, work, url, model, ctx, prompt)]
        try:
            result = subprocess.run(cmd, env=env, cwd=work, stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, timeout=300)
        finally:
            # The detached Hermes gateway needs its home to complete its idle checks.
            if name == "hermes":
                for _ in range(60):
                    if not (home / ".hermes/gateway.pid").exists():
                        break
                    time.sleep(0.25)
        answer = result.stdout
        if name == "openclaw" and not result.returncode:
            data = json.loads(answer)
            answer = " ".join(p.get("text", "") for p in data["payloads"])
            assert data["meta"]["agentMeta"]["usage"]["cacheRead"] > 0, "OpenClaw cache miss"
        if result.returncode or code not in answer:
            raise SystemExit(f"{name} failed ({result.returncode})\n{result.stderr[-1000:]}\n"
                             f"{answer[-300:]}")
        if args.trace:
            check_trace(args, name, start, code)
        print(f"PASS {name} file read and tool result", flush=True)


def trace_requests(path, start):
    with path.open("rb") as f:
        f.seek(start)
        for block in f.read().decode(errors="replace").split("===== request ")[1:]:
            meta, sep, body = block.partition("--- raw request json ---\n")
            if sep:
                fields = dict(line.split(": ", 1) for line in meta.splitlines() if ": " in line)
                yield fields, json.JSONDecoder().raw_decode(body.lstrip())[0]


def check_trace(args, name, start, code):
    # The random ticket only enters the conversation in the tool result.
    before = 0
    for meta, body in trace_requests(args.trace, start):
        if code not in json.dumps(body):
            if "ticket.txt" in json.dumps(body):
                before = int(meta["effective_prompt_tokens"])
            continue
        cached = int(meta["cached_tokens"])
        assert before and cached >= before, f"{name} lost prefix ({cached} cached, expected >= {before})"
        print(f"{name}: {cached}/{meta['effective_prompt_tokens']} cached via {meta['cache_source']}")
        if args.save and name not in ("pi-responses", "pi-messages"):
            # Only save synthetic Chat Completions requests from this test.
            with (args.save / (name + ".json")).open("x") as f:
                json.dump({"code": code, "body": body}, f)
        return
    raise AssertionError(f"{name} tool result missing from trace")


def restore(args, url, model):
    files = sorted(args.restore.glob("*.json"))
    assert files, "no saved requests"
    for path in files:
        sample = json.loads(path.read_text())
        body = sample["body"]
        assert body["model"] == model
        body.update(stream=False, temperature=0, max_tokens=256)
        body.pop("stream_options", None)
        start = args.trace.stat().st_size
        t = time.monotonic()
        reply = chat(url, body)
        assert sample["code"] in reply["choices"][0]["message"]["content"], path.stem
        meta, _ = next(trace_requests(args.trace, start))
        assert int(meta["disk_cached_tokens"]) > 0, f"{path.stem} no disk prefix"
        print(f"PASS {path.stem} disk restore {meta['disk_cached_tokens']}/"
              f"{meta['effective_prompt_tokens']} tokens in {time.monotonic()-t:.2f}s", flush=True)


def compact(url, model):
    # Exercise the server after a history replacement, independent of each
    # client's automatic compaction threshold and local session format.
    notes = "".join(f"Task {i} is complete. " for i in range(160))
    messages = [{"role": "user", "content": notes + "The pending task is to read ticket.txt. "
                 "Summarize this project in one sentence. Include the pending filename."}]
    reply = chat(url, dict(model=model, messages=messages, temperature=0,
                           reasoning_effort="none", max_tokens=256))
    summary = reply["choices"][0]["message"]["content"]
    assert summary and "ticket.txt" in summary, "summary lost the pending task"
    print("PASS history summary", flush=True)
    return "Previous conversation summary:\n" + summary + "\n\n" + PROMPT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    for client in ("pi", "opencode", "hermes", "openclaw"):
        parser.add_argument("--" + client, type=Path)
    parser.add_argument("--pi-all", action="store_true", help="also test Responses and Messages")
    parser.add_argument("--compact", action="store_true", help="start clients with a model-generated summary")
    parser.add_argument("--trace", type=Path, help="server --trace file for cache assertions")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", type=Path, help="new directory for synthetic tool-result requests")
    mode.add_argument("--restore", type=Path, help="replay saved requests after restarting the server")
    args = parser.parse_args()
    if (args.save or args.restore) and not args.trace:
        parser.error("--save and --restore require --trace")
    url = f"http://127.0.0.1:{args.port}/v1"
    with urllib.request.urlopen(url + "/models", timeout=10) as response:
        info = json.load(response)["data"][0]
    model, ctx = info["id"], info["context_length"]
    if args.restore:
        return restore(args, url, model)
    if args.save:
        args.save.mkdir(mode=0o700)
    check_replay(url, model)
    prompt = compact(url, model) if args.compact else PROMPT
    for name in ("pi", "opencode", "hermes", "openclaw"):
        binary = getattr(args, name)
        if binary:
            check(name, binary, url, model, ctx, prompt, args)
    if args.pi and args.pi_all:
        for name in ("pi-responses", "pi-messages"):
            check(name, args.pi, url, model, ctx, prompt, args)


if __name__ == "__main__":
    main()
