#!/usr/bin/env python3
"""Read a fresh local ticket through each selected client on an idle Muse server."""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time
import urllib.request

MODEL = "muse-glimmer-1.5"
PROMPT = ("Read ticket.txt in the current directory using the file read tool. "
          "Use no other tool. Return only the exact ticket code from the file.")


def check_replay(url):
    schema = {"name": "get_ticket", "description": "Get the ticket code for a station.",
              "parameters": {"type": "object", "properties": {"station": {"type": "string"}},
                             "required": ["station"]}}
    messages = [{"role": "user", "content": "Use get_ticket for station Rome. "
                 "You must call this tool before answering."}]

    def chat():
        body = {"model": MODEL, "messages": messages, "max_tokens": 192, "temperature": 0,
                "reasoning_effort": "none", "tools": [{"type": "function", "function": schema}]}
        req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)

    first = chat()
    assistant = first["choices"][0]["message"]
    call, = assistant["tool_calls"]
    assert call["function"]["name"] == "get_ticket"
    assert json.loads(call["function"]["arguments"]) == {"station": "Rome"}
    code = "PYR-" + secrets.token_hex(4)
    messages.extend([assistant, {"role": "tool", "tool_call_id": call["id"], "content": code}])
    reply = chat()
    assert code in reply["choices"][0]["message"]["content"]
    cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached >= first["usage"]["prompt_tokens"], "lost tool-call prefix"
    print(f"PASS tool replay with {cached} cached tokens", flush=True)


def configure(name, home, work, url):
    if name.startswith("pi"):
        api = {"pi": "openai-completions", "pi-responses": "openai-responses",
               "pi-messages": "anthropic-messages"}[name]
        provider = "openai" if name == "pi-responses" else "q36"
        settings = home / ".pi/agent"
        settings.mkdir(parents=True)
        config = {
            "api": api, "apiKey": "local",
            "baseUrl": url.removesuffix("/v1") if name == "pi-messages" else url,
            "models": [{"id": MODEL, "name": "Muse", "input": ["text"], "reasoning": True,
                        "thinkingLevelMap": {"off": "none"}, "contextWindow": 65536,
                        "maxTokens": 1024, "cost": dict(input=0, output=0, cacheRead=0, cacheWrite=0)}],
        }
        if name == "pi":
            config["compat"] = dict(supportsStore=False, supportsDeveloperRole=False,
                                    supportsReasoningEffort=True, supportsUsageInStreaming=True,
                                    supportsStrictMode=False, thinkingFormat="openai",
                                    maxTokensField="max_tokens")
        (settings / "models.json").write_text(json.dumps({"providers": {provider: config}}))
        return ["--no-session", "--provider", provider, "--model", MODEL,
                "--thinking", "off", "-p", "--tools", "read", PROMPT]
    if name == "opencode":
        config = {
            "name": "QuarkStar", "package": "@ai-sdk/openai-compatible",
            "settings": {"baseURL": url, "apiKey": "local"},
            "models": {MODEL: {
                "name": "Muse", "limit": {"context": 65536, "output": 1024},
                "capabilities": {"tools": True, "reasoning": {"supported": True}},
                "variants": [{"id": "none", "body": {"reasoning_effort": "none"}}],
            }},
        }
        (work / "opencode.json").write_text(json.dumps({
            "model": "q36/" + MODEL, "providers": {"q36": config}}))
        return ["run", "--standalone", "--model", "q36/" + MODEL + "#none", PROMPT]
    settings = home / ".hermes"
    settings.mkdir()
    (settings / "config.yaml").write_text(f"""model:
  default: {MODEL}
  provider: custom
  base_url: "{url}"
  api_key: local
  api_mode: chat_completions
  context_length: 65536
agent:
  reasoning_effort: none
  max_turns: 4
gateway:
  unmanaged_idle_exit_seconds: 5
""")
    return ["chat", "--oneshot", "--reasoning", "none", "--toolsets", "file",
            "--max-turns", "4", "-Q", "-q", PROMPT]


def check(name, binary, url):
    with tempfile.TemporaryDirectory(prefix="q36-muse-") as tmp:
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
                   OPENCODE_DISABLE_MODELS_FETCH="1", OPENCODE_DISABLE_DEFAULT_PLUGINS="true",
                   OPENCODE_DISABLE_LSP_DOWNLOAD="true", OPENCODE_DISABLE_SHARE="true",
                   HERMES_HOME=str(home / ".hermes"), HERMES_DISABLE_UPDATE_CHECK="1",
                   HERMES_NO_TELEMETRY="1")
        cmd = [binary.absolute(), *configure(name, home, work, url)]
        try:
            result = subprocess.run(cmd, env=env, cwd=work, stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, timeout=240)
        finally:
            # The detached Hermes gateway needs its home to complete its idle checks.
            if name == "hermes":
                for _ in range(60):
                    if not (home / ".hermes/gateway.pid").exists():
                        break
                    time.sleep(0.25)
        if result.returncode or code not in result.stdout:
            raise SystemExit(f"{name} failed ({result.returncode})\n{result.stderr[-1000:]}\n"
                             f"{result.stdout[-300:]}")
        print(f"PASS {name} file read and tool result", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    for client in ("pi", "opencode", "hermes"):
        parser.add_argument("--" + client, type=Path)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/v1"
    with urllib.request.urlopen(url + "/models", timeout=10) as response:
        if json.load(response)["data"][0]["id"] != MODEL:
            raise SystemExit("expected a local Muse Glimmer 1.5 server")
    check_replay(url)
    if args.pi:
        for name in ("pi", "pi-responses", "pi-messages"):
            check(name, args.pi, url)
    if args.opencode:
        check("opencode", args.opencode, url)
    if args.hermes:
        check("hermes", args.hermes, url)


if __name__ == "__main__":
    main()
