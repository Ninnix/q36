# Serving Models

[README](../README.md) | [Client setup](CLIENTS.md) | [UI setup](UI.md)

## Start locally

```sh
./q36-server --ctx 32768
```

The default address is `http://127.0.0.1:8000`. Use `--host` and `--port`
to change it; pass `-m FILE` to select a supported GGUF. Run from the
repository root. For Apple Silicon and smaller Macs, see [Metal](METAL.md#server-and-agent).

Resident Vulkan uses [hybrid KV caches](KV_CACHE.md#precision) for
Qwen4-35B-A3B, Glimmer 1.5 and Inkling 2 Mini. Qwen3.6 and Qwen3.8 use
Q8_0 keys and Q4_0 values. Pass `-ctk q8_0 -ctv q4_0` to use that pair on
any of the three hybrid models.

With [speculative decoding](SPECULATIVE_DECODING.md#speculative-decoding-with-tools)
enabled, clients can leave tools available while the server drafts thinking
and ordinary text. The server handles tool boundaries automatically.

### NemoChonk Nano

On one BC-250, start the server with SSD streaming. On two boards, use
the [resident coordinator and worker](DISTRIBUTED.md#nemochonk-nano-95b-a7b)
and run `q36-server` on the coordinator. Both modes use [native FP8](KV_CACHE.md#nemochonk-nano).

```sh
./download_model.sh nemochonk
base=gguf/NemoChonk-Nano-95B-A7B-Preview
./q36-server --vulkan --ssd-streaming -m "$base-UD-IQ2_XXS.gguf" --ctx 65536
```

In another terminal, try a request at [low effort](#thinking-modes).

```sh
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-nano-95b-a7b","reasoning_effort":"low",
       "messages":[{"role":"user","content":"What is 2 + 2? Give only the number."}],
       "temperature":0,"max_tokens":256}'
```

For [vision or MTP](MODELS.md#optional-nano-downloads), add the corresponding
file option to the server command. The worker needs only the target GGUF.

## APIs

- `GET /v1/models`
- `GET /v1/models/<loaded-model-id>`
- `GET /metrics` ([Prometheus metrics](#usage-and-metrics))
- `POST /v1/chat/completions`
- `POST /v1/responses`
- `POST /v1/completions`
- `POST /v1/messages`

`/v1/chat/completions` accepts the usual OpenAI-style `messages`,
`max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `top_k`,
`min_p`, `presence_penalty`, `frequency_penalty`, `seed`, `stream`,
`stream_options.include_usage`, `tools`, and `tool_choice`. The server renders
schemas in the model's native format and maps generated calls back to OpenAI
tool calls.

### Prompt and thinking controls

All supported models accept `chat_template_kwargs`. This example turns
thinking off for the next answer and keeps earlier reasoning in the prompt.

```json
{
  "chat_template_kwargs": {
    "enable_thinking": false,
    "preserve_thinking": true
  }
}
```

`preserve_thinking` defaults to `true`, retaining earlier assistant reasoning
verbatim so later prompts remain a prefix-cache match. Set it to `false` to
strip reasoning before the latest user query. System and user messages may also
contain `<|think_on|>` or `<|think_off|>`; Q36 removes the control marker before
rendering and applies it to subsequent turns.

All four endpoints use the same [sampling defaults](#sampling-defaults).
Explicit values override individual settings, including zero.

`/v1/responses` accepts string or message-array input, instructions, direct
tool schemas, function-call continuations, function-call outputs, sampling
controls, reasoning controls, and `max_output_tokens`. It returns native
Responses API message, reasoning, and function-call output items.

With `stream:true`, `response.created` precedes the output items. Events have
increasing sequence numbers and stable item IDs. Reasoning and message text
arrive as deltas. Tool arguments declared as strings can stream while the
model writes them. Qwen buffers other values until the parameter closes.
For Inkling and Muse, the server previews leading string arguments of the
first invocation and sends the remaining arguments after validation. If a
stop sequence or a repeated-call check could suppress that invocation, the
server waits for the full call. Treat argument deltas as previews. The server
checks them against the final parsed calls before sending
`response.function_call_arguments.done`.

A successful stream ends with `response.completed`. A token limit produces
`response.incomplete` with `incomplete_details.reason` set to
`max_output_tokens`. A generation error or a preview that disagrees with
the final call produces `response.failed`. A truncated or rejected preview
never becomes an executable call in the terminal response.

`/v1/messages` is the Anthropic-compatible endpoint used by Claude Code
style clients. It accepts `system`, `messages`, `tools`, `tool_choice`,
`max_tokens`, `temperature`, `top_p`, `top_k`, `stream`, `stop_sequences`,
and thinking controls. Tool uses are returned as Anthropic `tool_use`
blocks.

Chat, Responses, and Anthropic support SSE streaming. In thinking mode,
reasoning is streamed in the native API shape instead of being mixed into
final text. OpenAI chat
streaming also streams tool calls as soon as the `<tool_call>` opening is
recognized: the tool header is sent first, then each completed native
parameter is forwarded as a `tool_calls[].function.arguments` delta while
generation continues. The Anthropic endpoint streams thinking and text live, then emits
structured `tool_use` blocks when the generated tool block is complete.

For `stream: true`, the server sends headers after validation, before
processing the prompt. During long waits it sends SSE comments about every
10 seconds. These keep the connection active without adding output tokens.
An absolute client deadline still needs to cover the full request.

Streams from `/v1/chat/completions` can set `return_progress: true`, a
llama.cpp extension, to get chunks with an empty `delta` and a
`prompt_progress` object instead of comments. `total`, `cache` and `processed`
count prompt tokens, and `processed` includes the cached ones. They arrive up
to once a second while the prompt is read, and every 10 seconds with
`processed: 0` while the request waits for a session.

While reading request headers or the body, the server allows 60 seconds
of inactivity between reads. Headers must arrive within 60 seconds in total,
and a body must average 64 KiB/s after its first minute. A stalled upload receives HTTP 408 with
error type `request_timeout` before it enters the inference queue. Malformed
requests and premature EOF still receive HTTP 400.

Pass `--cors` to add `Access-Control-Allow-Origin`, methods, and headers and
to answer browser `OPTIONS` preflight requests. CORS headers are disabled by
default.

For fixed-length greedy generation, requests may set `ignore_eos: true`
with an explicit `temperature: 0`. Context limits, stop strings, and client
stops still apply. Token counts are described in
[Usage and metrics](#usage-and-metrics).

Minimal OpenAI example:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"qwen4-35b-a3b",
    "messages":[{"role":"user","content":"List three Redis design principles."}],
    "stream":true
  }'
```

## API keys

By default anyone who can reach the port can use the server. Before using
`--host` with anything but the loopback address, put keys in a file, one per
line, that only you can read:

```sh
mkdir -p ~/.config/q36
(umask 077; openssl rand -hex 32 > ~/.config/q36/api-keys)
./q36-server --host 0.0.0.0 --api-key-file ~/.config/q36/api-keys
curl -H "Authorization: Bearer $(cat ~/.config/q36/api-keys)" http://127.0.0.1:8000/v1/models
```

Lines starting with `#` are comments. `--api-key KEY[,KEY...]`, `Q36_API_KEY`
and `Q36_API_KEY_FILE` add keys too. Keys given on the command line show up in
the process list. The options, headers and error match llama.cpp's server.

Clients send `Authorization: Bearer KEY`, or `X-Api-Key: KEY` as Anthropic
clients do. A missing or wrong key gets HTTP 401 before the body is read. Only
`GET /health`, `GET /v1/health` and `OPTIONS` work without one. The server
reads the keys at startup, so restart it after a change. It stops if the file
is unreadable or has no key.

Requests and keys travel unencrypted. On a network you do not trust, use a
VPN or an HTTPS proxy in front of the server.

## Request queue

A request that finds every session busy waits, in arrival order. Up to 20 may
wait; `--queue-max N` changes that, and 0 refuses requests at once when all
sessions are busy. Further requests get HTTP 503 with `Retry-After: 5` and
error type `overloaded_error`, or 529 on `/v1/messages`. A waiting request
whose client disconnects is dropped within about a second.

The server also accepts at most 64 connections beyond the running and waiting
requests, and 128 MiB of request bodies at once.

## Usage and metrics

Every reply reports its token counts in the API's own `usage` format:

| API | Cached prompt tokens | Reasoning tokens |
|---|---|---|
| Chat, Completions | `prompt_tokens_details.cached_tokens` | `completion_tokens_details.reasoning_tokens` |
| Responses | `input_tokens_details.cached_tokens` | `output_tokens_details.reasoning_tokens` |
| Anthropic Messages | `cache_read_input_tokens` | not reported |

Reasoning tokens are part of the output count and include the closing think
marker. They are counted even when reasoning text is not returned.
MTP drafts are not reported as `accepted_prediction_tokens`, which OpenAI
reserves for its Predicted Outputs feature.

Chat and Completions also return `timings`, a llama.cpp extension that is not
part of the OpenAI API. `prompt_n` and `prompt_per_second` cover only the
prompt tokens evaluated for this request; `cache_n` counts the reused ones.
Streams send `usage` and `timings` in the last chunk when the request sets
`stream_options.include_usage`.

With `--loop-file`, `timings` also holds `loop_passes` and `loop_reason`, plus
`loop_score` and `loop_ms` when the model judged the prompt. Requests can set
`loop_passes` to `"auto"`, 1, 2 or 3; see [Looped layers](MODELS.md#looped-layers).

`GET /metrics` returns server totals since startup in Prometheus text format:

- `q36_requests_total{endpoint,outcome}`: outcomes are `stop`, `length`,
  `tool_calls`, `error`, `cancelled` (the client left) and `rejected`
  (invalid or too long).
- `q36_prompt_tokens_total`, `q36_prompt_tokens_cached_total`,
  `q36_output_tokens_total`, `q36_reasoning_tokens_total`
- `q36_decode_steps_total`: output tokens divided by steps shows the MTP gain.
- `q36_requests_running`, `q36_requests_waiting`, `q36_sessions`,
  `q36_context_tokens`, `q36_info{model}`
- `q36_queue_limit`, `q36_queue_full_total`: requests refused with a full queue.
- `q36_unauthorized_total`: requests refused for a missing or wrong key.
- Histograms: `q36_request_queue_seconds`, `q36_time_to_first_token_seconds`,
  `q36_time_per_output_token_seconds`, `q36_request_duration_seconds`
- With `--loop-file`, `q36_loop_*_total{passes}`: requests, automatic choices,
  tokens, and the seconds spent on prefill, decode and choosing. Compare
  reasoning tokens and decode time per request between pass counts.

Requests are added when they end. An interrupted prefill counts as a request
but adds no prompt tokens. The endpoint exposes totals and the model name,
never prompts or replies. With [API keys](#api-keys) it needs one too:

```yaml
scrape_configs:
  - job_name: q36
    authorization:              # only with API keys
      credentials_file: /etc/prometheus/q36-key   # holds one key and nothing else
    static_configs:
      - targets: ["127.0.0.1:8000"]
```

## Session scheduling

Without extra options the server keeps one mutable backend/KV checkpoint and
uses one graph worker. Stateless clients that resend a longer version of the
same prompt can reuse that prefix instead of pre-filling from token zero.

Compaction changes the history and can require one full prefill. Keep tool
call IDs, earlier messages and tool definitions stable on following turns.
The log entry `ctx=45600..45630:30` means 45,600 tokens were reused and
only 30 were processed. A start of zero means the server found no reusable
prefix. The prompt start line includes the previous slot length (`live`),
the length of its matching token prefix (`common`) and the selected cache
source (`cache`). A small `common` suggests a change near the start, such
as different system instructions or tools. A large `common` with
`cache=none` means the matching tokens had no usable model state.
Use `--trace FILE` to see the first mismatch. Traces include the prompt
and tool contents.

On Vulkan, Muse saves 128-row pages of the sliding attention window
before decoding overwrites them. This lets a client omit private reasoning or replace the
last few prompt tokens even after a long reply (`memory-rewind`).
Once the window wraps, Q36 can usually rewind up to one prefill chunk
before the end of the latest text or image prompt. Earlier edits can require
a fresh prefill. Text requests can also use a disk checkpoint.
At `--ctx 65536` without DFlash each
full page costs 4.875 MiB with the default Glimmer F16 window. Saving
the entire window costs about 83 MiB per live slot in F16 or 34 MiB
with explicit `-ctk q8_0 -ctv q4_0`. The next prefill releases these pages.

On Vulkan, Qwen4 35B and Inkling keep a checkpoint at the end of the last
chat prompt. [Distributed Qwen4](DISTRIBUTED.md#chat-retries-and-rewritten-replies)
also supports this when both stages use resident Vulkan. Each stage saves
its own layers and the coordinator keeps the logits. If a client omits
reasoning or reformats a tool call, the server can resume there and process
just the returned reply and the new message (`memory-rewind`). A retry can
reuse the prompt logits without any prefill. Both paths require the same
tokens and images through the checkpoint. Earlier edits or a different
conversation replacing the slot can still require a fresh prefill.

Qwen4 saves recurrent state and the unfinished attention index group, about
64 MiB per slot including logits. Inkling saves the convolution history,
any active DSpark state and the 32-row pages generation would overwrite
in the local window. With the default cache layout and no DSpark, this
costs 4.42 MiB per slot plus 2.66 MiB per saved page, up to about 92 MiB.
Inkling saves before any one-turn warning about repeated tool results so
the client can omit the warning from the next request.

A positive `seed` on a Glimmer request starts prefill at token zero and
skips disk prefix loads. Prefill and decode can round the same prompt
differently. Replaying the prompt keeps the seed independent of earlier
requests at the cost of a full prefill. Omit `seed` to reuse prefixes.

## Multiple sessions

`--batched-session N` opts into `N` independent resident sessions:

```sh
./q36-server --ctx 32768 --batched-session 4
```

Use `--mixed-prefill-quantum N` to tune how many prefill tokens a batched
session runs per scheduling turn while another session is generating. The
default is 128; smaller values favor decode latency, larger values favor
prefill throughput.

Each active request owns one slot until it finishes; excess requests wait for
an idle slot. Assignment prefers the resident live/token prefix with the
longest match. When disk KV caching is enabled, an unmatched idle slot is
persisted before reuse. Thinking state, tool continuations, RNG, logits,
recurrent state, and full-attention KV remain session-local.

One coordinator owns model execution. Decode-ready slots coalesce for up to
2 ms and advance in one model step. Prefills run round-robin in bounded
quanta: 2048 tokens while no generation is active and 128 while any generation
is active. This prevents one large prompt from blocking every active decoder.
With resident Qwen4, `--mtp` also works here: the coordinator gives each
decode-ready slot its own draft and verify step in turn. Other models disable
MTP in batched mode.

Resident context memory is multiplied by `N`; startup prints both the
per-session estimate and the total. Choose `N` and `--ctx` so all session KV,
recurrent state, and graph scratch fit. Backend behavior is:

| Backend | Multi-session execution |
| --- | --- |
| Vulkan resident, 2-8 decode-ready rows | Native row-batched shared projections and FFN work with private positions, recurrent state, and typed KV when graph scratch can hold every row. F16/F16 and Q8_0/Q4_0 KV are supported; other KV pairs and unsupported shapes use ordered fallback. |
| Vulkan SSD streaming | Deterministic ordered fallback, preserving expert-cache ownership. |
| Metal resident, 2-8 decode-ready rows | Native row-batched graph execution where the kernel shape is supported; ordered exact fallback otherwise. |
| Metal SSD streaming | Deterministic ordered fallback, preserving bounded expert-cache ownership. |
| CPU, batches above 8, or forced `Q36_VK_SESSION_BATCH=0` | Deterministic ordered fallback. The compatibility environment variable also controls Metal session batching. |

Batch size one calls `q36_session_eval()` directly. If a batched step fails,
all members are invalidated so none can silently continue from a partially
advanced frontier. Ordered fallback preserves concurrency and scheduling
fairness, but does not provide the aggregate throughput gain of native GPU
batching.

## Images

Start with the matching language model and `--vision FILE`; see
[models and vision](MODELS.md#vision). OpenAI chat and Responses accept inline
PNG/JPEG data URIs. Anthropic accepts base64 image sources. Remote image URLs
are rejected. Vision execution currently requires Vulkan. For
[Muse Glimmer](MODELS.md#muse-vision), use the Q4_K_M projector. For
[NemoChonk Nano](MODELS.md#vision), use `./download_model.sh nemochonk-vision`
and pass its F16 projector to the SSD server or resident coordinator.

On Muse, resending the same images and editing the end of the conversation
can reuse the live KV or the saved prompt window. The server compares each
image's position, grid, token count and fingerprint. If an image changes,
moves or disappears, reuse stops before its opening marker in either
history. Image checkpoints stay in memory.

In the prompt log, `common` counts matching token IDs. `reusable` counts
the rows that can actually be reused from those IDs. Check `reason` for
the first difference and `window` for the available state. An `expired`
window means the next query needs rows that have already been overwritten.
Each image also reports its embedding source and whether the model reused
its KV or ran prefill again. An embedding cache hit alone saves only the
image encoding step.

The 32 MiB LRU holds encoded files and cached embeddings. The server reports
these byte counts separately, along with cache hits, misses and evictions.
`active_bytes` covers embedding buffers in all requests, including requests
being prepared or waiting for a slot. Muse releases these buffers after
prefill and keeps the image identities for tool continuations.
`session_kv_bytes` includes the shared text and image KV allocation.
On Muse, `image_target_kv_bytes` measures the
portion occupied by image rows still present in the target model's global
and sliding layers. It excludes draft and saved copies. Encoder scratch and
HTTP request bodies are separate allocations.

## Sampling defaults

The CLI, agent and server select defaults for each reply after resolving
thinking controls. A switch between modes keeps explicit settings.

| Model and mode | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices) and [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices), thinking | 1 | 0.95 | 20 | 0 | 0 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#best-practices), thinking | 1 | 0.95 | 20 | 0 | 1.5 |
| Qwen3.8 Flash Next, thinking | 1 | 1 | 0 | 0.05 | 0 |
| All Qwen models, thinking disabled | 0.7 | 0.8 | 20 | 0 | 1.5 |
| Inkling 2 Mini | 1 | 1 | 0 | 0 | 0 |
| Muse Glimmer 1.5 | 1 | 0.95 | 64 | 0 | 0 |
| [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview#usage-guidelines) | 1 | 1 | 0 | 0.005 | 0 |

Presence penalty subtracts a fixed amount from each token's logit once it
appears in the current reply. The CLI and agent accept `--presence-penalty`
from -2 to 2. Use `--presence-penalty 0` or send `"presence_penalty": 0` to
disable it. The server also accepts `frequency_penalty`, which defaults to
zero and scales with the occurrence count. Q36 applies no multiplicative
repetition penalty, equivalent to `repetition_penalty=1`.

`q36-eval` keeps a common baseline for all models and modes with temperature 1,
top-p 1, top-k 0, min-p 0.05 and no penalties.

## Thinking modes

Thinking is on by default. For chat completions send `"reasoning_effort":"low"`
to select a level or `"reasoning_effort":"none"` for a direct answer. Chat
and Responses also accept `reasoning.effort` and
`chat_template_kwargs.reasoning_effort`. Anthropic messages accept
`output_config.effort` and `thinking.type` (`enabled` or `disabled`).

| Model | Default | Other levels and aliases |
|---|---|---|
| Qwen4-35B-A3B | high | low, xhigh. Minimal maps to low, medium to high and max to xhigh. |
| Qwen3.8 | xhigh | low, medium. Minimal maps to low and high to xhigh. |
| Qwen3.6-35B-A3B | on | Positive efforts enable thinking. |
| Inkling 2 Mini | high | minimal, low, medium, xhigh. Max maps to xhigh. |
| NemoChonk Nano | high | low, max. Minimal maps to low, medium to high and xhigh to max. |

NemoChonk accepts `"reasoning_effort":"max"` even at short contexts.
QuarkStar sets the native `[MODEL_SETTINGS]` block before the first user
message. Changing effort can require a new prefill. The model has no native
off level, so disabling thinking requests `low` and hides the reasoning.

All models accept `none` and `off`. Clients can also disable thinking with
`enable_thinking: false`, `think: false`, `thinking: false`,
`reasoning.enabled: false` or `chat_template_kwargs.enable_thinking: false`.
Qwen4 puts the effort in the first system message and closes the opening
`<think>` immediately when off. Changing the level can require a fresh prefill.
OpenAI chat returns reasoning in `reasoning_content` and the answer in `content`.

For Qwen4 reasoning chats that start with a user message and have no tools
or images, QuarkStar supplies a short system instruction to prefer the
simplest interpretation supported by the message. Supply a system message
to set your own instructions. Direct answers use the original effort header
without this default.

Numeric effort strings map `"0"` to off, `"1"`–`"33"` to low, `"34"`–`"66"`
to medium, and `"67"`–`"100"` to xhigh. On Qwen3.6 and Qwen3.8, `max`
requests Think Max at `--ctx` of at least 98304 and falls back to high below it.

`thinking.budget_tokens` starts adaptive `</think>` ranking at that token count.
On Qwen3.8 it also selects low through 8000, medium through 16000, high
through 24000 and xhigh above 24000. Explicit `none` and `max` keep their mode.
On Qwen4 the budget leaves the requested level unchanged.

Chat, Responses and Messages use the same [repetition checks](AGENT.md#generation-and-thinking)
as the agent. On a match, the server closes the current reasoning block with
one native token and lets the model continue. It adds no reminder text.
This recovery skips raw `/v1/completions` and fixed-length `ignore_eos`
requests. Pass `--no-loop-escaping` at startup to disable it.

## Tool history

Muse Glimmer emits one ATEM invocation per tool message. Return the original
call ID so the server can reuse the prompt. If the ID is unknown or the tool
name or arguments change, the server renders the submitted call from JSON.

### Qwen tool history

Qwen3.6-35B-A3B emits tool calls in its native tagged format. Tool definitions
are provided in the system prompt inside `<tools>...</tools>`. A call has one
`<function=name>` block inside `<tool_call>`, with one
`<parameter=name>` block per argument:

```text
<tool_call>
<function=list_files>
<parameter=pattern>
*.c
</parameter>
<parameter=max_depth>
2
</parameter>
</function>
</tool_call>
```

Agent clients do not send that same text back on the next request: they send
normalized OpenAI/Anthropic JSON tool-call objects. **If the server
re-rendered those objects slightly differently, the rendered byte prefix
would no longer match the live KV checkpoint** and the next turn would have
to be rebuilt.

All markers are plain ASCII. Q36 keeps the exact replay and canonicalization
machinery inherited from `ds4`, because a sampled call and its next-turn API
rendering must still be byte-identical to avoid silent KV drift.

The first line of defense is exact replay. Every tool call gets an
unguessable API tool ID, and the server remembers `tool id -> exact sampled
<tool_call> block` in a bounded in-memory map backed by radix trees. When
the client later sends that tool ID back, the prompt renderer uses the exact
bytes the model sampled, not a freshly formatted approximation. This map
can also be saved inside KV cache files, so exact replay survives server
restarts for cached histories.

Chat Completions uses alphanumeric tool IDs so clients that strip
punctuation can return them unchanged. Muse and Inkling can generate
internal tokens that the client never sees. With thinking preservation
enabled, the server can replay these native tool turns from memory when
the call ID, name and arguments match.

If the exact sampled block is missing or `--disable-exact-tool-replay` is
set, the server renders native Qwen tags from JSON in schema property order.
It can append missing delimiters to a live text checkpoint before finishing
the response. If changing the checkpoint requires a full rebuild, the server
waits for the next request and uses its actual history to select a live or
disk prefix. This avoids an extra prefill before the client gets the result.

The server decodes native Qwen tool tags at `temperature=0`. Once Qwen4
emits `<tool_call>` in a chat with tools enabled, the server supplies the
newline and `<function` prefix. The model chooses the function and its
arguments. String values, including file contents and edit text, use the
request's normal sampling settings.

## Disk KV cache

Enable disk checkpoints to reuse compatible prefixes across slot changes
and server restarts:

```sh
./q36-server --ctx 32768 --kv-disk-dir /tmp/q36-kv --kv-disk-space-mb 8192
```

See [KV caches](KV_CACHE.md) for precision, save policy, exact tool replay,
and the on-disk format. For external coding agents, follow
[client setup](CLIENTS.md); for a separate web UI, see [UI setup](UI.md).
