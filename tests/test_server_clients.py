#!/usr/bin/env python3
"""Check file reads, tool replay and optional disk restores on an idle q36-server."""
import argparse
import json
import os
from pathlib import Path
import random
import secrets
import subprocess
import tempfile
from threading import Timer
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


def check_model(url):
    with urllib.request.urlopen(url + "/models", timeout=10) as response:
        info = json.load(response)["data"][0]
    model = info["id"]
    if model == "muse-glimmer-1.5":
        assert info["name"] == "Muse Glimmer 1.5 30B", info
    elif model == "qwen3.8-flash-next":
        assert info["name"] == "Qwen3.8 Flash Next", info
    with urllib.request.urlopen(url + "/models/" + model, timeout=10) as response:
        assert json.load(response) == info, "model metadata differs from listing"
    return model, info["context_length"]


def check_seed(url, model):
    body = {"model": model, "messages": [{"role": "user", "content": "Name the first five planets."}],
            "max_tokens": 24, "think": True, "seed": 4711}
    first = chat(url, body)["choices"][0]["message"]
    chat(url, dict(body, think=False, seed=0))
    for _ in range(2):
        assert chat(url, body)["choices"][0]["message"] == first, "seed depends on prompt history"
    print("PASS seeded generation across different prompt prefixes", flush=True)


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

    # External agents may return only the visible part of the final answer.
    messages.extend([{"role": "assistant", "content": reply["choices"][0]["message"]["content"]},
                     {"role": "user", "content": "Repeat that code without calling any tools."}])
    followup = chat(url, body)
    cached = followup["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached >= reply["usage"]["prompt_tokens"], "lost prefix after assistant reply"
    assert code in followup["choices"][0]["message"]["content"]
    print(f"PASS next user turn with {cached} cached tokens", flush=True)

    if model == "qwen4-35b-a3b":
        messages = [{"role": "user", "content": f"My ticket is {code}. Reply with only the code."}]
        body = dict(model=model, messages=messages, temperature=0, max_tokens=384, reasoning_effort="high")
        first = chat(url, body)
        answer = first["choices"][0]["message"]
        assert answer.get("reasoning_content") and code in answer["content"]
        messages.extend([{"role": "assistant", "content": answer["content"]},
                         {"role": "user", "content": "Repeat only the code."}])
        followup = chat(url, body)
        cached = followup["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert cached >= first["usage"]["prompt_tokens"], "lost prefix after omitted reasoning"
        assert code in followup["choices"][0]["message"]["content"]
        print(f"PASS omitted reasoning with {cached} cached tokens", flush=True)

    if model == "inkling-2-mini":
        # A second identical tool result adds a one-turn server reminder.
        # The next client message cannot echo that reminder.
        del messages[3:]
        second = dict(call, id=call["id"] + "_2")
        messages.extend([dict(assistant, tool_calls=[second]),
                         {"role": "tool", "tool_call_id": second["id"], "content": code}])
        answer = chat(url, body)["choices"][0]["message"]
        messages.extend([answer, {"role": "user", "content": "Repeat only the code."}])
        followup = chat(url, body)
        cached = followup["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert cached >= reply["usage"]["prompt_tokens"], "lost prefix after tool reminder"
        assert code in followup["choices"][0]["message"]["content"]
        print(f"PASS repeated tool result with {cached} cached tokens", flush=True)


def configure(name, home, work, url, model, ctx, prompt, image=False):
    inputs = ["text", "image"] if image else ["text"]
    if name.startswith("pi"):
        api = {"pi": "openai-completions", "pi-responses": "openai-responses",
               "pi-messages": "anthropic-messages"}[name]
        provider = "openai" if name == "pi-responses" else "q36"
        settings = home / ".pi/agent"
        settings.mkdir(parents=True)
        config = {
            "api": api, "apiKey": "local",
            "baseUrl": url.removesuffix("/v1") if name == "pi-messages" else url,
            "models": [{"id": model, "name": model, "input": inputs, "reasoning": True,
                        "thinkingLevelMap": {"off": "none"}, "contextWindow": ctx,
                        "maxTokens": 1024, "cost": dict(input=0, output=0, cacheRead=0, cacheWrite=0)}],
        }
        if name == "pi":
            config["compat"] = dict(supportsStore=False, supportsDeveloperRole=False,
                                    supportsReasoningEffort=True, supportsUsageInStreaming=True,
                                    supportsStrictMode=False, thinkingFormat="openai",
                                    maxTokensField="max_tokens")
        (settings / "models.json").write_text(json.dumps({"providers": {provider: config}}))
        cmd = ["--no-session", "--provider", provider, "--model", model,
               "--thinking", "off", "--tools", "read"]
        if prompt is None:
            (settings / "settings.json").write_text(json.dumps({"compaction": {
                "enabled": False, "keepRecentTokens": 128, "reserveTokens": 1024}}))
            return cmd + ["--mode", "rpc", "--no-extensions", "--no-skills"]
        return cmd + ["-p", prompt] + (["@ticket.png"] if image else [])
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
        if image:
            config["models"][model]["capabilities"]["input"] = inputs
        (work / "opencode.json").write_text(json.dumps({
            "model": "q36/" + model, "providers": {"q36": config}}))
        cmd = ["run", "--standalone", "--model", "q36/" + model + "#none"]
        if image:
            cmd += ["--file", str(work / "ticket.png")]
        return cmd + [prompt]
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
    vision = "  supports_vision: true\n" if image else ""
    (settings / "config.yaml").write_text(f"""model:
  default: {model}
  provider: custom
  base_url: "{url}"
  api_key: local
  api_mode: chat_completions
  context_length: {ctx}
{vision}agent:
  reasoning_effort: none
  max_turns: 4
gateway:
  unmanaged_idle_exit_seconds: 5
""")
    return ["chat", "--oneshot", "--reasoning", "none", "--toolsets", "file",
            "--max-turns", "4", "-Q", "-q", prompt] + (["--image", str(work / "ticket.png")] if image else [])


def pi_compact(cmd, work, env, size, prompt, trace):
    # Drive a single Pi session through a long response, native /compact and a tool call.
    def rpc(action, **params):
        proc.stdin.write(json.dumps(dict(type=action, **params)) + "\n")
        proc.stdin.flush()
        for line in proc.stdout:
            event = json.loads(line)
            if event["type"] == "response":
                assert event["success"], event
                if action == "compact":
                    return event["data"]["summary"]
            if event["type"] == "agent_end" and action == "prompt":
                message = event["messages"][-1]
                assert message["stopReason"] == "stop", message.get("errorMessage")
                return str(message["content"])
        raise AssertionError(f"Pi exited during {action}")

    previous = 0

    def turn(message):
        nonlocal previous
        start = trace.stat().st_size
        rpc("prompt", message=message)
        (meta, body), = trace_requests(trace, start)
        cached = int(meta["cached_tokens"])
        total = int(meta["effective_prompt_tokens"])
        assert body.get("tools") and cached >= previous - 1, f"Pi lost prefix ({cached}/{previous})"
        print(f"Pi prompt cached {cached}/{total} via {meta['cache_source']}", flush=True)
        previous = total

    words = "log sun water wind cold hot rain snow light day".split()
    archive = " ".join(random.Random(21).choices(words, k=size))
    notes = "Wind observations were completed without errors. "
    with subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as proc:
        timeout = Timer(1200, proc.kill)
        timeout.start()
        try:
            turn("Project Sailboat is a small Python weather tool. "
                 f"The following archive is closed and obsolete.\n<archive>\n {archive}\n</archive>\n"
                 "Acknowledge this archive by saying only OK.")
            turn("The project is Sailboat. Read the meeting notes below silently.\n"
                 + notes * 76 + "\nReply with a numbered list of 24 English weather terms, "
                 "each with a one-line definition. Do not use any tools.")
            turn("Now confirm the project name with one word. Do not use tools.\n"
                 + notes * 46 + "\nReply with the project name only.")
            # Pi rewrites the system prompt and conversation for its summarizer.
            # Only ordinary turns and the tool follow-up share a required prefix.
            start = trace.stat().st_size
            summary = rpc("compact", customInstructions="Summarize in under 100 words. Preserve the project name.")
            summaries = list(trace_requests(trace, start))
            assert summaries and summary, "Pi did not generate a summary"
            for meta, _ in summaries:
                print(f"Pi summary cached {meta['cached_tokens']}/{meta['effective_prompt_tokens']} "
                      f"via {meta['cache_source']}", flush=True)
            start = trace.stat().st_size
            answer = rpc("prompt", message=prompt)
            _, body = next(trace_requests(trace, start))
            history = json.dumps(body["messages"])
            assert json.dumps(summary)[1:-1] in history, "Pi lost its summary"
            assert f"<archive>\\n {archive}" not in history, "Pi kept the archive"
            return answer
        finally:
            timeout.cancel()
            proc.terminate()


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
        if name == "pi" and args.pi_compact:
            cmd = [binary.absolute(), *configure(name, home, work, url, model, ctx, None)]
            answer = pi_compact(cmd, work, env, args.pi_compact, prompt, args.trace)
            assert code in answer, "Pi lost the ticket after compaction"
            check_trace(args, name, start, code)
            print("PASS Pi compaction and tool replay", flush=True)
            return
        if args.image:
            (work / "ticket.png").write_bytes((Path(__file__).parent / "vision-fixtures/text.png").read_bytes())
            prompt = "Read the attached ticket image. Give only the train number, gate and access code, no tools."
        cmd = [binary.absolute(), *configure(name, home, work, url, model, ctx, prompt, args.image)]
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
        expected = ("482", "C7", "MINT-731") if args.image else (code,)
        if result.returncode or any(value not in answer for value in expected):
            raise SystemExit(f"{name} failed ({result.returncode})\n{result.stderr[-1000:]}\n"
                             f"{answer[-300:]}")
        if args.image:
            print(f"PASS {name} attached ticket OCR", flush=True)
            return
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
    parser.add_argument("--image", action="store_true", help="attach the OCR fixture to Pi, OpenCode or Hermes")
    parser.add_argument("--pi-all", action="store_true", help="also test Responses and Messages")
    parser.add_argument("--pi-compact", type=int, metavar="WORDS",
                        help="run Pi's native compact command on Muse after a synthetic archive")
    parser.add_argument("--compact", action="store_true", help="start clients with a model-generated summary")
    parser.add_argument("--trace", type=Path, help="server --trace file for cache assertions")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", type=Path, help="new directory for synthetic tool-result requests")
    mode.add_argument("--restore", type=Path, help="replay saved requests after restarting the server")
    args = parser.parse_args()
    if args.image and (args.openclaw or args.save or args.restore or args.pi_compact or args.compact):
        parser.error("--image uses a fresh Pi, OpenCode or Hermes conversation")
    if (args.save or args.restore) and not args.trace:
        parser.error("--save and --restore require --trace")
    if args.pi_compact is not None and (not args.pi or not args.trace or args.restore or args.pi_compact < 1):
        parser.error("--pi-compact requires a positive word count, --pi and --trace without --restore")
    url = f"http://127.0.0.1:{args.port}/v1"
    model, ctx = check_model(url)
    if args.pi_compact and model != "muse-glimmer-1.5":
        parser.error("--pi-compact requires muse-glimmer-1.5")
    if args.restore:
        return restore(args, url, model)
    if args.save:
        args.save.mkdir(mode=0o700)
    if model == "muse-glimmer-1.5":
        check_seed(url, model)
    if not args.image:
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
