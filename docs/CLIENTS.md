# Coding Agent Clients

[README](../README.md) | [Server](SERVER.md) | [Native agent](AGENT.md)

`q36-server` can be used by local coding agents that speak OpenAI-compatible
chat completions. Start the server first, and set the client context limit
no higher than the `--ctx` value you started the server with:

```sh
./q36-server --ctx 32768 --kv-disk-dir /tmp/q36-kv --kv-disk-space-mb 8192
```

On a BC-250 with 16 GB of unified memory, the default Qwen4-35B-A3B
UD-IQ2_XXS transformer and all experts stay resident. The Q8_0 engram stays
on SSD. Leave room for the live context, scratch buffers, OS and client.

The OpenCode and Pi examples allow 16384 output tokens within a 32768-token
context. Prompt, thinking, and output share that window. For [Hermes
Agent](#hermes-agent), start the server with `--ctx 65536`.

Qwen4 defaults to `high`. Choose `low`, `high` or `xhigh` in the client.
To turn thinking off, use `off` in Pi and `none` in OpenCode or Hermes.
The [server guide](SERVER.md#thinking-modes) covers other models and aliases.

## Muse Glimmer 1.5

Use model ID `muse-glimmer-1.5`. Pi's `off` and the other clients' `none`
hide reasoning, which still counts toward the output limit.

```sh
./q36-server --vulkan -m gguf/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
  --ctx 65536 --prefill-chunk 256
```

## NemoChonk Nano

Start the [Nano server](SERVER.md#nemochonk-nano) and set the client model
ID to `nemochonk-nano-95b-a7b`. Choose `low`, `high` (default) or `max`.
Disabling thinking selects `low` and hides the reasoning.

For images, [download the projector](MODELS.md#optional-nano-downloads)
and add `--vision "$base-mmproj-F16.gguf"` to the server command.
Run the attachment check in a second terminal. The test sends the same
ticket PNG to each client and checks the train number, gate and access
code. Omit flags for clients you do not have installed.

```sh
python3 tests/test_server_clients.py --image --pi "$(command -v pi)" \
  --opencode "$(command -v opencode)" --hermes "$(command -v hermes)"
```

## Server client tests

Start an idle server with the model you want to test. Use a private test
directory because traces and checkpoints contain prompt and tool text.
For example, with Muse and Hermes use a 65536-token context.

```sh
check_dir=$(mktemp -d)
./q36-server --vulkan -m gguf/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
  --ctx 65536 --prefill-chunk 256 --kv-disk-dir "$check_dir/kv" \
  --kv-cache-boundary-align-tokens 128 --kv-cache-min-tokens 128 \
  --trace "$check_dir/server.trace"
```

In another terminal, set `check_dir` to the same directory. Omit flags
for unavailable clients. The suite reads the model ID and context length
from `/v1/models` and creates a fresh home and ticket for each client.
`--pi-all` adds Responses and Anthropic Messages to Chat Completions.

```sh
python3 tests/test_server_clients.py --trace "$check_dir/server.trace" \
  --compact --save "$check_dir/requests" --pi "$(command -v pi)" --pi-all \
  --opencode "$(command -v opencode)" --hermes "$(command -v hermes)" \
  --openclaw "$(command -v openclaw)"
```

`--compact` asks the server to summarize a test history and starts each
client with that summary. It exercises the server after history replacement.
Each client's automatic compaction threshold stays outside the test.
With `--trace`, the test checks that the tool follow-up reuses the initial
prompt. `--save` records the synthetic Chat Completions tool-result requests.

Stop the server cleanly, restart it with the same options and run the
following command. It checks for a disk prefix and the correct ticket on
each saved request. See [KV caches](KV_CACHE.md) for model-specific formats.

```sh
python3 tests/test_server_clients.py --trace "$check_dir/server.trace" \
  --restore "$check_dir/requests"
```

To test [native Pi compaction on Muse](#pi-compaction-on-muse), run the
following against an idle server. The test uses a temporary home with
extensions disabled and `keepRecentTokens` set to 128. It checks prefix
reuse after a long reply, runs `/compact`, verifies that the summary
replaces the archive, then checks tool replay. The argument sets the
number of archive words. Use `42838` for roughly 44K input tokens with
`--ctx 65536`. Allow time for both the initial prefill and the summary.

```sh
python3 tests/test_server_clients.py --trace "$check_dir/server.trace" \
  --pi "$(command -v pi)" --pi-compact 2600
```

## OpenClaw

Tested with OpenClaw 2026.12.17 in local agent mode. Merge the provider
below into `~/.openclaw/openclaw.json`. Set `contextWindow` to the server's
`--ctx` and use the ID returned by `/v1/models` in both places.

```json
{
  "agents": {"defaults": {
    "model": {"primary": "quarkstar/muse-glimmer-1.5"},
    "thinkingDefault": "off"
  }},
  "models": {"providers": {"quarkstar": {
    "baseUrl": "http://127.0.0.1:8000/v1",
    "apiKey": "local",
    "api": "openai-completions",
    "models": [{
      "id": "muse-glimmer-1.5", "name": "Muse Glimmer 1.5",
      "reasoning": true, "input": ["text"],
      "contextWindow": 65536, "maxTokens": 1024,
      "compat": {
        "thinkingFormat": "qwen-chat-template",
        "supportsStore": false, "supportsDeveloperRole": false,
        "supportsReasoningEffort": true, "supportsUsageInStreaming": true,
        "supportsStrictMode": false, "maxTokensField": "max_tokens"
      }
    }]
  }}}
}
```

`qwen-chat-template` makes `--thinking off` send
`chat_template_kwargs.enable_thinking=false`. Without it the generic
provider can omit the setting and leave the server default active.

The [client suite](#server-client-tests) limits OpenClaw to workspace
file reads and checks both the ticket and reported cache use.

```sh
python3 tests/test_server_clients.py --openclaw "$(command -v openclaw)"
```

## OpenCode

For OpenCode 2.5.1, put this in the project's `opencode.json`. Each
variant sends an explicit `reasoning_effort`.

```json
{
  "model": "q36/qwen4-35b-a3b",
  "providers": {
    "q36": {
      "name": "QuarkStar",
      "package": "@ai-sdk/openai-compatible",
      "settings": {"baseURL": "http://127.0.0.1:8000/v1", "apiKey": "local"},
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4 MoE",
          "limit": {"context": 32768, "output": 16384},
          "capabilities": {"tools": true, "reasoning": {"supported": true}},
          "variants": [
            {"id": "none", "body": {"reasoning_effort": "none"}},
            {"id": "low", "body": {"reasoning_effort": "low"}},
            {"id": "high", "body": {"reasoning_effort": "high"}},
            {"id": "xhigh", "body": {"reasoning_effort": "xhigh"}}
          ]
        }
      }
    }
  }
}
```

Select a variant with `#level`. Add `--thinking` to display the reasoning.
OpenCode can send a separate request with effort `none` for the session
title. The main request uses the selected variant.

```sh
opencode run --standalone --model 'q36/qwen4-35b-a3b#low' --thinking 'What is 4+9?'
opencode run --standalone --model 'q36/qwen4-35b-a3b#none' 'What is 4+9?'
```

In OpenCode 2.0.29, manual compaction kept the system prompt and tools
but replaced the last user turn with the summary instructions. Muse can
reuse the matching prefix if the edit fits its
[saved attention window](SERVER.md#session-scheduling). A large last
message may fall outside that window. The first request after compaction
can also reuse a [disk checkpoint](KV_CACHE.md) of the unchanged system
prompt and tools.

## Pi

Add a provider to `~/.pi/agent/models.json`. This example sends
`reasoning_effort` for every level, including `none` for `off`. Pi 1.10.0
also supports `"thinkingFormat": "qwen"`, which sends `enable_thinking`
and, when enabled, the selected effort.

```json
{
  "providers": {
    "q36": {
      "name": "q36.c local",
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "q36-local",
      "compat": {
        "supportsStore": false,
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true,
        "supportsUsageInStreaming": true,
        "maxTokensField": "max_tokens",
        "supportsStrictMode": false,
        "thinkingFormat": "openai",
        "requiresReasoningContentOnAssistantMessages": true
      },
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen4 MoE (q36.c local)",
          "reasoning": true,
          "thinkingLevelMap": {
            "off": "none",
            "minimal": "low",
            "low": "low",
            "medium": "high",
            "high": "high",
            "xhigh": "xhigh",
            "max": "xhigh"
          },
          "input": ["text"],
          "contextWindow": 32768,
          "maxTokens": 16384,
          "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0
          }
        }
      ]
    }
  }
}
```

```sh
pi -p --provider q36 --model qwen4-35b-a3b --thinking low 'What is 4+9?'
pi -p --provider q36 --model qwen4-35b-a3b --thinking off 'What is 4+9?'
```

To make this the default Pi model, set these keys in `~/.pi/agent/settings.json`.

```json
{
  "defaultProvider": "q36",
  "defaultModel": "qwen4-35b-a3b"
}
```

### Pi compaction on Muse

Pi 0.74.0 sends a separate summary request with different system
instructions, no tools and the conversation flattened into one message.
This changes the first tokens, so a checkpoint of the original conversation
cannot skip the summary prefill. The first turn after `/compact` also
needs to process the new summary and retained messages. Subsequent
tool calls can reuse this shorter history. Lowering
`compaction.keepRecentTokens` in `~/.pi/agent/settings.json` reduces that
prefill at the cost of retaining fewer messages verbatim.

## Hermes Agent

Hermes Agent 1.0.4 requires at least 64000 context tokens for this provider.
Start `./q36-server --ctx 65536` and set the matching context in
`~/.hermes/config.yaml`. The custom provider sends `reasoning_effort` to
`/v1/chat/completions`.

```yaml
model:
  default: qwen4-35b-a3b
  provider: custom
  base_url: "http://127.0.0.1:8000/v1"
  api_key: local
  api_mode: chat_completions
  context_length: 65536
agent:
  reasoning_effort: high
```

If the server uses [API keys](SERVER.md#api-keys), or several agents share it,
define it as a named provider instead. Hermes reads the key from
`Q36_API_KEY` in `~/.hermes/.env`:

```yaml
model:
  provider: q36
  default: qwen4-35b-a3b
providers:
  q36:
    base_url: "http://127.0.0.1:8000/v1"
    api_key: ${Q36_API_KEY}
    api_mode: chat_completions
    extra_body:
      return_progress: true
delegation:
  max_concurrent_children: 4
```

`return_progress` keeps Hermes 1.0.6 from treating a long wait as a stalled
stream, since it ignores SSE comments. Hermes runs up to 10 subagents at once by
default; a lower limit shortens the [queue](SERVER.md#request-queue). It retries
a 503 from a full queue and does not retry a 401.

For [NemoChonk with vision](MODELS.md#vision), set `model.default` to
`nemochonk-nano-95b-a7b` and add `supports_vision: true` under `model`.
This sends the attachment directly to QuarkStar. Without that setting,
Hermes may run a separate image description request first.

```sh
hermes chat --oneshot --reasoning none --image tests/vision-fixtures/text.png \
  -q 'Read the train number, gate and access code.'
```

Use `--reasoning` to override the configured level for one session. Leave
enough room for both reasoning and the answer. If the server's `--tokens`
limit cuts off reasoning, Hermes can retry with effort `none`.

```sh
hermes chat --oneshot --reasoning low -q 'What is 4+9?'
hermes chat --oneshot --reasoning none -q 'What is 4+9?'
```

Hermes sends `/compress` as a separate model request. In build
`5be2d99` the summarizer changed the system instructions and omitted the
tools, so it needed a fresh prefill. Enable [disk caching](KV_CACHE.md)
to recover matching prefixes when Hermes returns to the main conversation.

The chat reasoning level does not automatically apply to compression.
To reduce time spent generating the summary on Muse, merge this setting
into `~/.hermes/config.yaml`.

```yaml
auxiliary:
  compression:
    reasoning_effort: none
```

## Inkling 2 Mini on one board

Download Inkling 2 Mini and start the native Vulkan server.

```sh
./download_model.sh inkling2-mini
./q36-server --vulkan -t 16 --ctx 16384 -m gguf/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
```

Enable image input with the separate projector.

```sh
./download_model.sh inkling2-mini-vision
./q36-server --vulkan -t 16 --ctx 16384 \
  -m gguf/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  --vision gguf/Inkling-2-Mini-mmproj-F16.gguf
```

QuarkStar reads the projector matrices from disk into a reusable 32 MiB Vulkan weight buffer. The same `--vision` flag enables `/read FILE [PROMPT]` in `q36` and `view_image` in `q36-agent`.

For OpenCode, use this project-local `opencode.json`. Each variant sends an explicit effort in the request body.

```json
{
  "model": "q36/inkling-2-mini",
  "providers": {
    "q36": {
      "name": "QuarkStar",
      "package": "@ai-sdk/openai-compatible",
      "settings": {"baseURL": "http://127.0.0.1:8000/v1", "apiKey": "local"},
      "models": {
        "inkling-2-mini": {
          "name": "Inkling 2 Mini",
          "limit": {"context": 16384, "output": 768},
          "capabilities": {"tools": true, "reasoning": {"supported": true}},
          "variants": [
            {"id": "none", "body": {"reasoning_effort": "none"}},
            {"id": "minimal", "body": {"reasoning_effort": "minimal"}},
            {"id": "low", "body": {"reasoning_effort": "low"}},
            {"id": "medium", "body": {"reasoning_effort": "medium"}},
            {"id": "high", "body": {"reasoning_effort": "high"}},
            {"id": "xhigh", "body": {"reasoning_effort": "xhigh"}}
          ]
        }
      }
    }
  },
  "websearch": {"provider": "tinyfish"}
}
```

For Pi, use the example above with model ID `inkling-2-mini`, `contextWindow` set to 16384, and `maxTokens` set to 768. In `thinkingLevelMap`, use `"minimal": "minimal"` and `"medium": "medium"`. Pi supplies its own tools. Web search requires a search extension.

```sh
opencode run --standalone --model 'q36/inkling-2-mini#low' 'Read README.md and give its first heading.'
pi -p --provider q36 --model inkling-2-mini --thinking medium 'Read README.md and give its first heading.'
```

## Claude Code

Use the Anthropic-compatible endpoint. Save this wrapper with a name
different from `claude`, such as `claude-q36`:

```sh
#!/bin/sh
unset ANTHROPIC_API_KEY

export ANTHROPIC_BASE_URL="${Q36_ANTHROPIC_BASE_URL:-http://127.0.0.1:8000}"
export ANTHROPIC_AUTH_TOKEN="${Q36_API_KEY:-q36-local}"
export ANTHROPIC_MODEL="qwen4-35b-a3b"

export ANTHROPIC_CUSTOM_MODEL_OPTION="qwen4-35b-a3b"
export ANTHROPIC_CUSTOM_MODEL_OPTION_NAME="Qwen4 MoE local q36"
export ANTHROPIC_CUSTOM_MODEL_OPTION_DESCRIPTION="q36.c local GGUF"

export ANTHROPIC_DEFAULT_SONNET_MODEL="qwen4-35b-a3b"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="qwen4-35b-a3b"
export ANTHROPIC_DEFAULT_OPUS_MODEL="qwen4-35b-a3b"
export CLAUDE_CODE_SUBAGENT_MODEL="qwen4-35b-a3b"

export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1
export CLAUDE_STREAM_IDLE_TIMEOUT_MS=600000

exec claude "$@"
```

Claude Code may send a large initial prompt, often around 25k tokens.
Qwen4 reuses the live prefix across requests and replays saved tokens
when restoring a checkpoint from disk.

The examples select Qwen4. For other models, use the model ID returned
by `/v1/models`. The `q36-local` API key is a placeholder for clients
that require a value; with [API keys](SERVER.md#api-keys) set, use a real one.
