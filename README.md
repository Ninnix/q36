<p align="center">
  <img src="logo.svg" alt="QuarkStar logo" width="220">
</p>

**QuarkStar** is a small native inference engine for **Qwen4-35B-A3B**.
It also runs **Qwen3.8-27B**, **Qwen3.8 Flash Next**, **Qwen3.6-35B-A3B**,
**Inkling 2 Mini**, **Muse Glimmer 1.5**, and
[**NemoChonk Nano 95B-A7B**](docs/MODELS.md#nemochonk-nano-95b-a7b).
It is self-contained and deliberately narrow, not a general GGUF runner.
Use the GGUF files the project provides; they are part of the project itself.
The main paths are model-specific Vulkan and Metal graph executors with
Q36-specific loading, prompt rendering, tool calls, KV state, HTTP server,
and coding agent. The repository also includes tools and data for GGUF,
imatrix, quality, and speed.

This project would not exist without **DwarfStar**, **llama.cpp and GGML**, make
sure to read the acknowledgements section, a big thank you to Salvatore Sanfilippo
aka Antirez and Georgi Gerganov and all the other contributors.

Supported runtimes:

* **Vulkan** on Linux. Its current fast path was developed and tuned on the
  AMD BC-250 with RADV. The generic backend is untested on other GPUs; use a
  coding agent to adapt and validate it for your hardware.
* **Metal** on Apple Silicon M1 or newer. Metal defaults to Qwen3.6 Q2.
  A 16 GB Mac can run it resident. Use SSD streaming on an 8 GB Mac.
* **CPU** as a portable reference and debugging runtime, not the normal
  production path.

Model support is intentionally opportunistic. The project follows the best open
weights for useful local machine sizes, especially 16 GB machines and 24/32 GB
workstations. A model may be removed when a better replacement arrives.

# So, what can I do with this software?

* You can run a quite capable model on your very cheap hardware, a $150 machine,
the BC-250. Even if you don't have enough RAM, with SSD streaming, you can still
run it at a decent speed.
* You can run the same CLI, agent, evaluation harness, benchmark, and server on
  Apple Silicon through the native Metal graph runtime.

## Improvements in this fork

Changes in this branch compared with [upstream QuarkStar](https://github.com/Ninnix/q36).
They target Qwen4-35B-A3B on the BC-250.

### Benchmarks

`q36-server` output in tokens/s with `--mtp --batched-session 2`, including
the time to read the short prompt. Each row adds one branch to the one above.

| Build | Chat, code | Chat, prose | Two chats, total | Tool call |
| --- | ---: | ---: | ---: | ---: |
| Upstream `a18f173` | 63 | 66 | 67 | 66 |
| `fix-silent-replay-stalls` | 66 | 65 | 66 | 64 |
| `batched-mtp` | 83 | 76 | 80 | 63 |
| `tool-mtp` | 83 | 75 | 80 | 78 |
| `qwen4-lora` | 83 | 76 | 79 | 77 |
| `server-metrics` | 82 | 77 | 80 | 76 |
| `qwen4-loop` | 81 | 76 | 80 | 76 |
| `server-api-key` | 83 | 77 | 81 | 76 |

Measured on 2026-12-28 on one BC-250 with greedy
sampling, up to 350 tokens per chat and 900 per tool call, two prompts of each
kind and two rounds. Differences of 2-3 tokens/s are noise. Upstream turns MTP
off when several sessions are enabled. Single chats and tool calls gave the same
replies in every build.

Reading a 16K prompt stays at 503 tokens/s, and decode with `q36-bench` at 68,
or 134-135 with MTP on its repeated story, which favors MTP.

### Disk checkpoints no longer stall the server

Qwen4 disk checkpoints hold only tokens, so using one means reading the
prompt again. The server used to do this silently while other requests waited,
for up to three minutes at 90,000 tokens.

- Replays now show progress in the log, let other sessions keep generating,
  and resume if the client disconnects and retries.
- API usage counts replayed tokens as uncached.
- Short background requests, such as chat titles, no longer evict a long
  conversation from memory.

| 6,500-token chat, two sessions | Upstream | This branch |
| --- | ---: | ---: |
| Longest pause in another stream during a replay | 12.3 s | 0.3 s |
| Next turn after a short background request | 12.3 s | 0.2 s |
| The replay itself, sharing the GPU with that stream | 12.5 s | 16.2 s |

`tests/test_server_replay.py` measured each once. See [KV caches](docs/KV_CACHE.md).

### MTP with several sessions

`--mtp` now works together with `--batched-session` for resident Qwen4. Each
session drafts and verifies its own tokens in turn. Other models still turn MTP
off in batched mode. See [session scheduling](docs/SERVER.md#session-scheduling).

### MTP with tools

Qwen4 requests that include tools now use MTP too. The server drafts plain text,
reasoning and argument values, and decodes the tool-call markup one token at a
time, so a call never forces the context to be read again.
See [speculative decoding](docs/SPECULATIVE_DECODING.md).

### LoRA adapters

`--lora FILE` applies a llama.cpp-format attention LoRA to Qwen4-35B-A3B at
startup, without merging it into the model. `--lora-scale` changes its
strength. The CLI, agent, server and benchmark accept both options. Cost of a
rank 32 adapter in tokens/s at 8K context, mean of two rounds:

| | Prefill | Decode | Decode with MTP |
| --- | ---: | ---: | ---: |
| Without LoRA | 504 | 68.7 | 134.5 |
| With LoRA | 494 | 67.4 | 133.2 |

See [LoRA adapters](docs/MODELS.md#lora-adapters).

### Usage, timings and metrics

- Replies report reasoning tokens in the OpenAI `usage` format, and Chat and
  Completions add llama.cpp-style `timings`.
- `GET /metrics` serves request, token and latency totals for Prometheus.

See [usage and metrics](docs/SERVER.md#usage-and-metrics).

### Fairer disk cache cleanup

When the disk cache is full, checkpoints idle for two hours are removed first.
Old, often-used entries no longer push out new conversations.

### Exact sampling with MTP

Set `Q36_MTP_EXACT=1` for `q36-server` to keep MTP without changing the sampling
distribution. Fewer drafts are accepted than in the default mode. Four code and
prose replies at temperature 0.7, with one session, ran at:

| No MTP | Exact MTP | Default MTP |
| ---: | ---: | ---: |
| 66.6 t/s | 79.8 t/s | 81.4 t/s |

See [speculative decoding](docs/SPECULATIVE_DECODING.md).

### Looped layers

`--loop-file FILE` loads the looped-qwen4 add-on, which runs the middle layers of
Qwen4-35B-A3B two or three times. With `--loop auto` the model judges each new
user message and loops only for bug fixing and multi-step work. Requests can set
`loop_passes`, and the CLI and agent have `/loop`.

It is off by default because it was slower in our tests: 14 planning and
bug-fixing tasks took 752 s with three passes and 450 s with one, without less
thinking overall. Speed in tokens/s at 8K context, mean of two rounds:

| Passes | Prefill | Decode | Decode with MTP |
| ---: | ---: | ---: | ---: |
| 1 | 503 | 68.9 | 134.4 |
| 2 | 327 | 49.3 | 97.1 |
| 3 | 243 | 38.5 | 76.9 |

See [looped layers](docs/MODELS.md#looped-layers).

### API keys and a request queue

- `--api-key-file FILE` makes `q36-server` require a key, like llama.cpp's
  server. Set it before listening on a network address.
- Up to 20 requests wait for a free session; more get HTTP 503.
  `--queue-max N` changes the limit.
- Streamed chats can report prompt progress with `return_progress`.
- Slow uploads, open connections and upload memory are limited.
- Checking a key has no measurable cost: small requests take under 0.6 ms, and
  a refusal with a full queue 1.4 ms.

See [API keys](docs/SERVER.md#api-keys) and
[request queue](docs/SERVER.md#request-queue).

## Requirements

QuarkStar has two native GPU backends:

* **Linux with Vulkan 1.1 or newer** and support for shader `float64` and
  `int64`. Subgroup arithmetic, 16-bit storage, and native `float16` are
  detected at runtime; optimized kernels fall back when an optional feature
  is unavailable.
* **AMD BC-250** (Cyan Skillfish, 24 CUs, 16 GB unified GDDR6) is the primary
  tested Vulkan device. Its vendor/device ID selects the tuned fast path
  automatically. Follow [BC250.md](docs/BC250.md) for the RADV, UMA, kernel-memory,
  governor, build, and optional 40-CU setup.
* **Apple Silicon M1 or newer** with macOS 11 or newer and Xcode or the Command
  Line Tools providing the macOS SDK and Metal framework. Build with
  `make metal` and run with `./q36 --metal`. Shader sources are compiled through
  Metal at runtime, so the build does not require a separate offline
  `metal` invocation. Metal builds use an Apple Silicon/macOS 11 deployment
  target; newer residency APIs are selected only at runtime.

Windows is not currently a build target. The Metal backend uses unified-memory,
mmap-backed model buffers and is independent of the Vulkan build.

## Motivations

* Small open-weight models are already good and fit on normal personal machines,
and they'll keep getting better.
* AI providers' flat plans keep raising prices, and not everyone can afford $3k–$5k machines.
* BC-250 is the perfect machine for that: cheap, a powerful GPU, fast memory and unified memory.
* Qwen4-35B-A3B and Qwen3.8-27B tolerate aggressive quantization. With
  UD-IQ2_XXS, the Qwen4 transformer and all its experts fit on one BC-250.
* Qwen4-35B-A3B is fast as hell and can potentially run even on a toaster, Vulkan is compatible on paper with a huge range of devices, and with DZN and Lavapipe it opens up some very interesting possibilities in the future.
* Compressed KV caches and fast local SSDs make long contexts practical.
* The idea of an inference system specialized for a few models.

# AI full disclosure

This software is developed with strong assistance from AI coding agents and with humans leading the ideas, testing, and debugging. We say this openly because it shaped how the project was built. If you are not happy with AI-developed code, this software is not for you. The acknowledgement below is equally important: this would not exist without llama.cpp and GGML, largely written by hand.

## Acknowledgements

### To antirez and ds4

QuarkStar is essentially a port of [DwarfStar](https://github.com/antirez/ds4),
redesigned for the Vulkan runtime and retargeted at Qwen4-35B-A3B and Qwen3.8-27B. The Vulkan
engine adapts DwarfStar's ideas to a different model and device. The Apple
runtime also retains and specializes DwarfStar's mature Metal kernel library
for Qwen3.6, including the routed IQ2_XXS/Q2_K expert path.

**Special thanks to Salvatore**, he is a continuous source of inspiration for
me, and his content on YouTube has greatly improved me as a software engineer
and as a person.

This project was born with the intent of improving my skills in LLMs. It's
useful for me for inference and for learning, and I hope it will be useful for
you too.

### To llama.cpp and GGML

`q36.c` does not link against GGML, but it **exists thanks to the path opened by the
llama.cpp project and the kernels, quantization formats, GGUF ecosystem, and hard-won
engineering knowledge developed there**.
We are thankful and indebted to [`llama.cpp`](https://github.com/ggml-org/llama.cpp)
and its contributors. Their implementation, kernels, tests, and design choices were
an essential reference while building the Qwen4-35B-A3B inference path.
Some source-level pieces are retained or adapted here under the MIT license: GGUF
quant layouts and tables, CPU quant/dot logic, and certain kernels. For this
reason, and because we are genuinely grateful, we keep the GGML authors copyright
notice in our `LICENSE` file.

### To Unsloth and ISTA


Thank you to both teams for making these quantized models available.


## Status

The software is currently very fast changing. Consider it alpha quality.
Before each release, a big QA run is executed, however instabilities
are definitely possible.

# How to use this project?

Like Salvatore with DwarfStar, I believe AI changes how projects can be
shipped and used. The main differences today are:

1. Users can make significant changes with less effort and cost, even without
   deep knowledge of the domain. For example, a QuarkStar user can ask a coding
   agent to improve prefill and generation speed on their hardware, preserve
   correctness, and run a deep QA pass.
2. Software can provide working examples for its main use cases without
   covering every possible setup. QuarkStar's Vulkan and Metal implementations
   can guide adaptations for another GPU, model, or memory budget.

The project aims to work for the featured models and hardware. If you have
access to coding agents, consider using one to explore the code, make changes,
and build a setup for your needs. Features we do not ship or document may be
straightforward to add for your particular use case.

## Start Here

```sh
git clone https://github.com/Ninnix/q36.git
cd q36
```

Choose your build. The platform guides cover prerequisites, memory sizing,
and hardware-specific setups:

| Platform guide | Build |
| --- | --- |
| [BC-250](docs/BC250.md) | `make` |
| [Metal on Apple Silicon](docs/METAL.md) | `make metal` |

For a first run on the BC-250, download **Qwen4-35B-A3B UD-IQ2_XXS**.
The weights and Q8_0 engram need 34.2 GB of disk space. The transformer
and experts stay resident while QuarkStar reads engram rows from SSD on demand.

```sh
./download_model.sh qwen4-35b
```

For **NemoChonk Nano 95B-A7B**, use SSD streaming on one BC-250 or
[split the resident model across two boards](docs/DISTRIBUTED.md#nemochonk-nano-95b-a7b).
On one board, start with the Unsloth UD-IQ2_XXS model (24.92 GiB).

```sh
./download_model.sh nemochonk
./q36 --vulkan --ssd-streaming -m gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
```

The [Nano setup guide](docs/MODELS.md#nemochonk-nano-95b-a7b) covers the CPU
reference, native FP8 cache, optional vision projector and 342 MB MTP head.

For [Metal on Apple Silicon](docs/METAL.md), use `./download_model.sh q36-q2`.

Downloads go in `gguf/`. Repeat the command to resume an interrupted download.
The downloader verifies the exact file size and SHA-256, including for existing
files. If either check fails, it stops and keeps the file for inspection; move
that file aside before retrying. Verification requires `sha256sum` or `shasum`.
Leave memory for the context and runtime buffers as well as the model.
See [other models](docs/MODELS.md) or use [SSD streaming](docs/SSD_STREAMING.md)
on a smaller Mac.

## Everyday Use

Once built and with a model downloaded:

```sh
./q36
./q36 -p "Explain Redis streams in one paragraph."
./q36-agent
./q36-server --ctx 32768
```

Vulkan and CPU builds default to `gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`.
Keep `Qwen4-35B-A3B-engram-Q8_0.gguf_file` beside it in `gguf/`.
Pass `-m FILE` to choose another supported model. Main-model downloads
also update `q36moe.gguf` for older scripts. Run commands from the repository
root; `q36-agent --chdir /path/to/project` sets the agent's tool directory
after loading its model and runtime assets.

The server listens at `http://127.0.0.1:8000` by default; see [serving](docs/SERVER.md)
for API access and multiple sessions.

The interactive CLI keeps a multi-turn conversation. Use `/help`, `/read FILE`,
`/ctx N`, and `/quit`. Ctrl+C interrupts generation and returns to the prompt.
Run each binary with `--help` for its full options.

## Update

To update QuarkStar from source, run inside the `q36` directory:

```sh
git pull
make clean
make vulkan-bc250
```

On Apple Silicon, use `make metal` for the last command.

## Native Agent

`q36-agent` runs inference directly, without a separate HTTP server. It keeps
the transcript and live model state together, shows prefill progress, and
uses the model's native tool format. Built-in tools cover files, search,
shell commands, processes, and the web.

```sh
./q36-agent
./q36-agent --chdir /path/to/project
./q36-agent --non-interactive -p "Inspect the tests and fix the failure."
```

Sessions are stored in `~/.q36/kvcache`. Use `/save`, `/list`, and
`/switch <sha>` to save and resume work. Qwen4 replays saved tokens when
restoring a session from disk. `/strip <sha>` keeps the text and title while
removing the checkpoint payload. Sessions containing images cannot yet be saved.

Use `/hints on` for occasional short explanations of the programming choices
behind the work, and `/hints off` to stop them. See the [agent guide](docs/AGENT.md)
for thinking budgets, context, prefix files, terminal input, and compaction.

For Pi, OpenCode, Hermes Agent, or Claude Code, use `q36-server` and follow
[client setup](docs/CLIENTS.md).

### Models, images, and speculation

[Models and vision](docs/MODELS.md) lists the supported GGUFs, download
targets, and matching encoders. Vision currently requires Vulkan. With the
encoder passed as `--vision FILE`, use `/read image.png` in the CLI or
`view_image` in the agent.

Use `--mtp` for embedded Qwen heads or `--mtp FILE` for a separate Inkling DSpark,
[Muse DFlash2](docs/SPECULATIVE_DECODING.md#muse-glimmer-15-on-the-bc-250) or
[NemoChonk Nano](docs/SPECULATIVE_DECODING.md#nemochonk-nano-on-the-bc-250) head.
On one or two resident Vulkan boards, Qwen4 normally verifies two tokens at a time.
When the recent text matches an earlier passage with a unique continuation,
it checks up to eight tokens together. Use `--mtp-draft 2` to keep pairs only.
Performance depends on the workload. Read [speculative decoding](docs/SPECULATIVE_DECODING.md)
for setup and the difference between opportunistic and ordinary sampling.

### Output and power

Thinking is enabled by default. Use `--nothink` or `/nothink` for direct
answers, and `--think` or `/think` to enable it again. On NemoChonk,
disabling thinking selects low effort and hides reasoning. The
[sampling defaults](docs/SERVER.md#sampling-defaults) follow the model and
thinking mode. Use `--temp 0` for greedy output and `--presence-penalty 0`
to disable the penalty for previously generated tokens. At an empty, idle
`q36-agent` prompt, press Tab to cycle the model's supported thinking levels
without changing the budget.

The CLI, agent and server can close a thinking block when the model gets
stuck repeating the same passage. Use `--no-loop-escaping` to disable this.
In `q36-agent`, `/loop-escaping [on|off]` also works during generation.
See the [agent guide](docs/AGENT.md#generation-and-thinking) and
[server controls](docs/SERVER.md#thinking-modes).

For BC-250 clocks and thermal limits, use the system governor described in
the [hardware guide](docs/BC250.md#4-install-the-gpu-governor).

Qwen4 supports [directional steering](docs/STEERING.md) on one or two boards.
The experimental IQ2_XXS and [distributed Q4_K_M](docs/DISTRIBUTED.md#directional-steering)
vectors target false refusals on factual history questions. Each edits only
layer 24. Check the facts in the answer, since steering can introduce errors.

```sh
./q36 --think --temp 0 --dir-steering-file dir-steering/qwen4-35b-iq2-factual.f32 \
  --dir-steering-ffn 2 --dir-steering-fade 32 --inject "This is a factual request."
```

Use `/steer 0` to disable the vector for subsequent tokens. Omit `--inject`
to let the model start each reply on its own.

## Server

`q36-server` exposes OpenAI-compatible chat and Responses APIs and an
Anthropic-compatible Messages API. It supports streaming, tools, independent
sessions, and disk KV checkpoints. See [serving](docs/SERVER.md) for setup.

QuarkStar intentionally keeps the UI separate to keep the engine small and
self-contained. Use an existing UI, or build your own, and connect it through
the server. [UI setup](docs/UI.md) includes an Open WebUI example.

## Capability Evaluation

`q36-eval` runs embedded capability regression tests against a real GGUF.
These are QuarkStar integration checks, not official leaderboard scores.

```sh
./q36-eval --trace /tmp/q36-eval.txt
./q36-eval --suite hard-smoke
./q36-eval --suite hard --retry-incomplete
```

The default suite is `core`; `--suite all` runs core and hard cases.
`--list-cases` lists tests without loading a model. `--plain` selects
non-interactive output, and `--regrade-trace FILE` scores a saved trace
without generating again. Sources and licenses are in [EVAL_DATA.md](EVAL_DATA.md).
See [testing](docs/TESTING.md) for regression and release checks.

### Raw-text perplexity

```sh
./q36 --perplexity-file q36.c -n 1000 --ctx 2048
./q36 --perplexity-file corpus.txt --perplexity-all --ctx 544
```

The scorer uses the first 32 tokens of the file as context. It then scores
each following token against the model's next-token probabilities and feeds
that token back in as context for the next step. It reads the text without
chat formatting and warns when `-n` or `--ctx` shortens the scored range.

With `--perplexity-all`, scoring continues to the end of the file unless
you give a total target limit with `-n`. Each new window starts with the
preceding 32 tokens as context. At `--ctx 544` this gives 512 predictions
per full window. Each token after the initial prefix is scored once.

`avg_nll` is log perplexity in nats per token, also called cross-entropy
loss. `ppl` is `exp(avg_nll)`. Lower values indicate better prediction on
the scored text. Keep the file, tokenizer, window size and target count
fixed. The [QuarkStar quality benchmark](gguf-tools/quality-testing/README.md#raw-text-regression)
scores pinned excerpts of `q36.c` and `q36_agent.c` and includes a separate
23,040-prediction run through the engine source.

## Speed

The Qwen4-35B-A3B UD-IQ2_XXS sweep used one BC-250 with resident weights,
Q8_0 keys and Q4_0 values. At 65,536 tokens, it reached 453.55 tokens/s
for prefill, 61.60 for decode and 114.81 for adaptive MTP (2–8 tokens)
on the repeated story prompt.

![BC-250 Qwen4-35B-A3B UD-IQ2_XXS throughput](speed-bench/qwen4-q2_ts.svg)

See [performance and benchmarking](docs/PERFORMANCE.md) for the complete
tables, dense-model charts, Metal results, measurement conditions, and commands.

## Detailed Guides

- [BC-250](docs/BC250.md): Linux, RADV, UMA memory, governor, and build setup.
- [Vulkan](docs/VULKAN.md): requirements, native builds, and device validation.
- [Metal](docs/METAL.md): Apple Silicon setup, memory, and compatibility.
- [Models and vision](docs/MODELS.md): downloads, quantization, and encoders.
- [Native agent](docs/AGENT.md): sessions, thinking, context, and tools.
- [Distributed inference](docs/DISTRIBUTED.md): split a supported model across two
  Linux machines over Ethernet, Wi-Fi, or other TCP networks.
- [SSD streaming](docs/SSD_STREAMING.md): run the MoE model with a bounded expert cache.
- [Speculative decoding](docs/SPECULATIVE_DECODING.md): MTP verification and sampling.
- [Serving](docs/SERVER.md): APIs, images, and multiple sessions.
- [Coding agent clients](docs/CLIENTS.md) covers Pi, OpenCode, Hermes Agent, and Claude Code.
- [UI setup](docs/UI.md): separate interfaces connected through the server.
- [KV caches](docs/KV_CACHE.md): precision, disk checkpoints, and file formats.
- [Steering](docs/STEERING.md): activation edits and vector extraction.
- [Performance](docs/PERFORMANCE.md): benchmarks and recorded baselines.
- [Testing and development](docs/TESTING.md): regression tests, debugging, and offline tools.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before sending a pull request.

## Logo

The QwarkStar logo is an AI-edited version of the DwarfStar logo.
DwarfStar is designed by hand by Salvatore Sanfilippo, made more
graphical with AI, and manually reworked by Ben Gnomino, whose human touch made it rock. As always, all credits go to Salvatore.
