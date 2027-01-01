# Models and Vision

[README](../README.md#start-here) | [Distributed inference](DISTRIBUTED.md) | [SSD streaming](SSD_STREAMING.md)

QuarkStar runs Qwen3.6-35B-A3B, dense Qwen3.8-27B, Qwen3.8 Flash Next, Qwen4-35B-A3B,
Inkling 2 Mini, Muse Glimmer 1.5 and NemoChonk Nano GGUFs. Use the download targets below for supported files.
`./download_model.sh --help` lists targets and options.

## Downloads

| Target | Model | File size | Use |
| --- | --- | --- | --- |
| `q36-q2` | Qwen3.6-35B-A3B IQ2_XXS/Q2_K | 12.1 GB | Default for Metal builds |
| `q36-q4` | Qwen3.6-35B-A3B IQ4_XS/Q4_K | 19.05 GiB | Two-board pipeline or SSD streaming |
| `q38-27b` | Qwen3.8-27B GSQ-RCO IQ3_XXS | 9.73 GiB | Resident dense model with embedded MTP |
| `q38-27b-q6` | Qwen3.8-27B UD-Q6_K | 20.5 GiB | [Two-board pipeline](DISTRIBUTED.md#qwen38-27b-q6_k) or CPU |
| `qwen4-35b` | Qwen4-35B-A3B UD-IQ2_XXS | 34.2 GB with Q8_0 engram | Default for Vulkan and CPU builds, with disk-backed n-grams |
| `qwen4-35b-q4` | Qwen4-35B-A3B UD-Q4_K_M | 45.4 GB with Q8_0 engram | CPU, Vulkan SSD streaming, or [distributed Vulkan](DISTRIBUTED.md#qwen4-35b-a3b-ud-q4_k_m) |
| `qwen4-vision` | Qwen4-35B-A3B F16 projector | 899 MB | Vulkan image requests |
| `q38-fn` | Qwen3.8 Flash Next GSQ-RCO Coder IQ2_XXS | 50.8 GB, two shards | Two-board pipeline or SSD streaming |
| `nemochonk` | [NemoChonk Nano 95B-A7B Preview UD-IQ2_XXS](#nemochonk-nano-95b-a7b) | 24.92 GiB | CPU, streamed Vulkan or two resident BC-250 stages |
| `nemochonk-vision` | [NemoChonk Nano Pixtral F16 projector](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-F16.gguf) | 3.11 GiB | [Disk-streamed Vulkan vision](#vision) |
| `nemochonk-mtp` | [NemoChonk Nano MTP IQ2_XXS 350M](https://huggingface.co/Ninnix96/NemoChonk-Nano-95B-A7B-Preview-MTP-GGUF) | 342 MB | [Default Vulkan draft head](SPECULATIVE_DECODING.md#nemochonk-nano-on-the-bc-250) |
| `glimmer15` | [Muse Glimmer 1.5 30B UD-IQ3_XXS](#muse-glimmer-15-30b) | 12.22 GiB | CPU text chat and Vulkan text or image chat with file-backed embeddings |
| `muse-vision` | Muse Glimmer 1.5 Q4_K_M projector | 1.55 GiB | Streams from disk for Vulkan image requests |
| `muse-dflash2` | [Muse Glimmer 1.5 DFlash2 Q2-600M](https://huggingface.co/Ninnix96/Muse-Glimmer-1.5-30B-DFlash2-GGUF) | 596.8 MB | [Supported Vulkan draft head](SPECULATIVE_DECODING.md#muse-glimmer-15-on-the-bc-250) |
| `inkling2-mini` | Inkling 2 Mini GSQ-RCO IQ3_S | 10.64 GiB | Single-board model with a file-backed BF16 embedding table |
| `inkling2-mini-dspark` | Inkling 2 Mini DSpark | 333 MB | [Speculative decoding](SPECULATIVE_DECODING.md#inkling-2-mini-on-the-bc-250) |
| `inkling2-mini-vision` | Inkling 2 Mini F16 projector | 639 MB | Vulkan image requests |
| `qwen36-vision` | Qwen3.6-35B-A3B F16 projector | 899 MB | Vulkan image requests |
| `qwen38-vision` | Qwen3.8-27B F16 projector | 928 MB | Vulkan image requests with either dense model |

For a first run on the BC-250:

```sh
./download_model.sh qwen4-35b
./q36
```

Qwen3.6 Q4 and Flash Next are suggested for [distributed inference](DISTRIBUTED.md)
on two BC-250s. Both also work with [SSD streaming](SSD_STREAMING.md) on one
board, with modest performance.

Files go in `gguf/`. Repeat an interrupted download to resume it. Public
weights normally need no authentication; the script uses `HF_TOKEN` or the
local Hugging Face token cache when present.

Main-model downloads update the legacy `q36moe.gguf` link. The binaries use
the default for their build unless you pass `-m FILE`. To select the latest
download explicitly, use `-m q36moe.gguf`.

Qwen4, Qwen3.6 and both dense Qwen3.8 downloads include an MTP head. Enable it with
`--mtp`; see [speculative decoding](SPECULATIVE_DECODING.md). Flash Next has
no implemented MTP head.

## NemoChonk Nano 95B-A7B

Download the [Unsloth Preview UD-IQ2_XXS GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf).
Pass `-m` explicitly. The default Linux model remains Qwen4.

```sh
./download_model.sh nemochonk
base=gguf/NemoChonk-Nano-95B-A7B-Preview
model=$base-UD-IQ2_XXS.gguf
./q36 --vulkan --ssd-streaming -m "$model" --ctx 32768 -p "What is the capital of Italy?"
```

| Hardware | How to run Nano |
| --- | --- |
| CPU | Text reference with `./q36 --cpu -t 16 -m "$model" --ctx 4096 --temp 0 -n 16 -p "What is 2 + 2?"` |
| One BC-250 | Use [SSD streaming](SSD_STREAMING.md#nemochonk-nano). The engine sizes the expert cache automatically. |
| Two BC-250s | Use [two resident stages](DISTRIBUTED.md#nemochonk-nano-95b-a7b). Set the split explicitly on both boards. |

Both Vulkan modes use the [native FP8 cache](KV_CACHE.md#nemochonk-nano)
and read input embeddings on demand from the mapped GGUF. This saves a
432 MiB Vulkan allocation. The CPU reference uses F16. Nano has no Metal
or single-board resident Vulkan path.

### Optional Nano downloads

| Download | Enable on the single board or coordinator |
| --- | --- |
| `./download_model.sh nemochonk-mtp` | `--mtp "$base-MTP-IQ2_XXS-350M.gguf"` for [speculative decoding](SPECULATIVE_DECODING.md#nemochonk-nano-on-the-bc-250) |
| `./download_model.sh nemochonk-vision` | `--vision "$base-mmproj-F16.gguf"` for [disk-streamed vision](#vision) |

The two files are independent. Omit `--mtp` to leave the draft head
unopened. Use the same model and backend options with `q36-agent`,
`q36-server`, `q36-bench` or `q36-eval`. See [agent effort levels](AGENT.md#generation-and-thinking),
[server setup](SERVER.md#nemochonk-nano) and [parity checks](TESTING.md#nemochonk-nano-95b-a7b).

## Muse Glimmer 1.5 30B

```sh
./download_model.sh glimmer15
model=gguf/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf
./q36 --vulkan -m "$model" --nothink --temp 0 -n 256 -p "What is the capital of Italy?"
```

Use `--cpu` for reference text generation. Muse always reasons. The CLI, agent
and server default to `xhigh`. Low, medium, high and xhigh select native
strengths 8, 32, 256 and 512. `--nothink`
selects the lowest effort and hides private messages. Headers and reasoning
still count toward the output limit.

### Muse vision

```sh
./download_model.sh muse-vision
vision=gguf/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
./q36 --vulkan -m "$model" --vision "$vision" --nothink -n 256
```

Try `/read tests/vision-fixtures/text.png What is the access code?` in the CLI.
Vulkan streams the projector through a 16 MiB buffer. Allow about 230 MiB
during encoding and up to 26 MiB and 1,026 context tokens per retained image.

### Muse context

Resident Vulkan grows the [hybrid cache](KV_CACHE.md#precision) on demand.
Global layers use Q4_1 from the first token and sliding layers use F16.
The estimates below assume the default prefill size and no DFlash2.
Saved pages for prompt rewind can add up to 83 MiB per session.

| Context tokens | Single-session KV before rewind pages |
| ---: | ---: |
| 65,536 | 343 MiB |
| 131,072 | 603 MiB |
| 262,144 | 1,123 MiB |

Use `-ctk f16 -ctv f16` for [parity](../tests/REGRESSIONS.md#muse-glimmer-15) and
[continuation scoring](../gguf-tools/quality-testing/README.md#muse-glimmer-15).
See [BC-250 context limits](PERFORMANCE.md#muse-glimmer-15-30b-ud-iq3_xxs) for DFlash2.

## Qwen3.6-35B-A3B

The Q2 recipe uses IQ2_XXS gate/up and Q2_K down projections for routed
experts, which account for most of the weights. Shared experts, projections,
routing, and other tensors retain higher precision. The 12.1 GB file includes
a 333 MB MTP head and leaves room for context and the OS on a BC-250.

Q4 uses IQ4_XS gate/up and Q4_K down experts. Its 19.05 GiB weights need a
two-board pipeline or SSD streaming on a single 16 GB board. The pipeline
split is `0:19` / `20:output`; follow the [two-machine walkthrough](DISTRIBUTED.md#start-the-pair).

Both downloads come from
[Ninnix96/Qwen3.6-35B-A3B-gguf](https://huggingface.co/Ninnix96/Qwen3.6-35B-A3B-gguf).

## Qwen3.8-27B

On a single BC-250, use the [ISTA-DASLab GSQ-RCO weights](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF).
The GPU runs their mixed formats, including BF16 recurrent projections, natively.

```sh
./download_model.sh q38-27b
./q36 -m gguf/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf
```

For [Unsloth Q6_K](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), use
`./download_model.sh q38-27b-q6` and follow the [two-board setup](DISTRIBUTED.md#qwen38-27b-q6_k).
Dense weights must fit in memory because SSD streaming applies only to routed
experts. The two quantizations share the `qwen38-vision` projector and have
distinct disk-cache and agent-checkpoint identities.

## Qwen3.8 Flash Next

The download contains about 22.0 GB of transformer weights and 28.8 GB of
disk-backed n-grams. Keep both shards together and select the first with `-m`:

```sh
./download_model.sh q38-fn
./q36 \
  -m gguf/Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-IQ2_XXS-00001-of-00002.gguf \
  --ssd-streaming --ctx 4096
```

This is the single-board SSD-streaming setup, with modest prefill and decode
performance. For the recommended resident two-board pipeline, use `0:23` on
the coordinator and `24:output` on the worker. Only the coordinator needs
the n-gram shard; see [distributed Flash Next](DISTRIBUTED.md#qwen38-flash-next).

N-gram rows are read from SSD on demand in either mode. The n-gram shard is
never loaded as a resident table. Checkpoints restore by replaying saved
tokens. This architecture supports Vulkan and the CPU reference; MTP, vision,
steering, and Metal are unavailable.

The shards come from
[Ninnix96/Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-gguf](https://huggingface.co/Ninnix96/Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-gguf).

## Qwen4-35B-A3B

Both Qwen4 download targets share the 21.76 GB
`Qwen4-35B-A3B-engram-Q8_0.gguf_file`. Keep it beside the model weights.
Vulkan and CPU builds default to `gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`.
For Q4, pass the first shard to `-m`. CPU and Vulkan read the engram rows from
disk on demand. In a layer pipeline, the coordinator reads them at layer 1.

On one BC-250 the UD-IQ2_XXS weights occupy 10.776 GiB in resident mode
or 11.229 GiB with MTP, before context and scratch buffers. Resident mode
keeps all routed experts in memory. [SSD streaming](SSD_STREAMING.md)
can limit the expert cache at a substantial speed cost.

The standalone Q8_0 engram takes precedence over a matching IQ4_NL shard.
Set `Q36_QWEN4_ENGRAM` to an explicit file to use the 11.52 GB IQ4_NL table
or to keep the shared Q8_0 file in a different directory.

```sh
Q36_QWEN4_ENGRAM=gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf \
  ./q36 --vulkan -m gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
```

The Unsloth [UD-IQ2_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ2_XXS)
and [UD-Q4_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M)
directories contain the optional IQ4_NL shards.

### LoRA adapters

Qwen4-35B-A3B can apply one llama.cpp-format LoRA GGUF at startup, without
merging it into the base weights:

```sh
./q36 --lora Qwen4-35B-A3B-hermes-adapted-lora-F16.gguf
```

`--lora-scale F` multiplies the adapter's own `alpha / rank` strength.
The default is 1, and 0 runs the base model. The CLI, server, agent and
benchmark accept both options.

- The adapter must hold F16 pairs for `attn_q`, `attn_k`, `attn_v` or
  `attn_output` on the full-attention layers. Any other target is an error.
- It works with `--mtp`. The draft head stays unadapted, so fewer drafts may be
  accepted; the adapted model verifies each one.
- Disk KV checkpoints store tokens and replay them through the active adapter.
- One adapter per process, on one Vulkan or CPU machine. Layer pipelines and
  Metal reject `--lora`.

### Looped layers

[Looped-Qwen4](https://github.com/internet-projects/looped-qwen4) v2.2 is a
94 MB add-on for Qwen4-35B-A3B. It runs layers 12-27 two or three times, with a
small trained bridge between passes. The base GGUF stays as it is. Its author
reports similar accuracy and about half the thinking tokens on planning and
bug fixing, but almost no saving on hard math and competition programming.

```sh
./q36-server --loop-file gguf/looped-qwen4-loop.gguf --loop auto
```

`--loop auto` lets the model decide per task. `--loop 1`, `2` or `3` fixes the
passes. The default is 1, the plain model, because looping was slower in our
measurements below. `q36-bench` accepts only a number.

In `auto` the model first answers a one-token question about each new user
message: is this bug fixing or a task with several dependent steps, or is it
math, competition code, or anything else? Only the first group runs with three
passes.

- A new conversation is judged from the message alone, before the prompt is
  read. This takes about 0.35 s on a BC-250.
- A follow-up is judged at the end of the cached conversation, which is then
  restored. This takes about 0.5 s.
- Changing passes means reading the prompt again, because each pass has its
  own caches. Auto does this only up to `--loop-switch-max` tokens (16000).
  `q36-agent` reads its system prompt at startup, so its first switch reads
  that again too, about 14 s.
- Tool results keep the current setting. Requests without thinking are not
  judged and never start looping. Messages with images are not judged either.

An explicit choice always wins: the `loop_passes` request field on the server
(`"auto"`, 1, 2 or 3), or `/loop` in `q36` and `q36-agent`.

Measured with UD-IQ2_XXS on a BC-250:

| Passes | Decode | With MTP | Long prefill |
|---|---|---|---|
| 1 | 69 t/s | 80 t/s | 470 t/s |
| 2 | 50 t/s | not measured | 312 t/s |
| 3 | 40 t/s | 49 t/s | 234 t/s |

Fourteen planning and bug-fixing tasks, one sample each with MTP, took 450 s
with one pass and 752 s with three. Thinking was not shorter overall (21,426
and 22,698 tokens): tasks that needed little thinking gained nothing, and of the
five longest, three did think less. Break-even needs about 40% fewer output tokens.
Seven of these tasks with the Hermes LoRA gave the same picture: 108 s and 175 s.
The automatic question separated 60 labelled English and Spanish prompts
without error, but we wrote those prompts, and very short bug reports can
score as ordinary requests.

Each looped session needs extra memory for its caches, released when it goes
back to one pass. The server prints the amount at startup. If it does not fit,
auto answers with the plain model and logs why, and an explicit request fails.
At 131072 tokens three passes reserve 759 MiB. With two sessions and vision on a
BC-250, only one of them can loop at a time.

Looping works with `--mtp`, quantized KV and disk checkpoints. `--lora` is
allowed with a warning, since the loop was trained on the plain model. Layer
pipelines, SSD streaming, steering and Metal reject `--loop-file`.

`make tests/test_loop` builds the live comparison of looped sessions; pass the
model and the loop file.

## Vision

For [NemoChonk Nano](#nemochonk-nano-95b-a7b), add the Unsloth F16 projector
to the downloaded UD-IQ2_XXS model.

```sh
./download_model.sh nemochonk-vision
./q36 --vulkan --ssd-streaming --ctx 262144 \
  -m gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf \
  --vision gguf/NemoChonk-Nano-95B-A7B-Preview-mmproj-F16.gguf
```

Try `/read tests/vision-fixtures/text.png What is the access code?`.
Nano rounds the target dimensions before patch alignment and uses
Mistral-compatible float32 area resampling. For comparison with the older
llama.cpp cubic resize, set `Q36_NC_VISION_CUBIC=1` before starting the process.
Use the same preprocessing mode when restoring an image session.
Startup reads the GGUF metadata and keeps only tensor offsets and an open
file descriptor. Image encoding reads at most 16 MiB of weights at a time
and releases the staging buffer and activations after each image. The
server can cache the resulting image embeddings. On a resident pair, pass
`--vision` and the optional `--mtp FILE` only to the coordinator.

For Qwen4-35B-A3B, download its F16 projector and pass it with the first model
shard.

```sh
./download_model.sh qwen4-vision
./q36 --vulkan -m gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  --vision gguf/Qwen4-35B-A3B-mmproj-F16.gguf
```

Qwen4 allocates its projector buffer when it encodes an image and releases it
afterward. Image turns use plain decode.

For Qwen3.6, download the matching encoder and start the CLI:

```sh
./download_model.sh qwen36-vision
./q36 -m gguf/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf \
  --vision gguf/Qwen3.6-35B-A3B-mmproj-F16.gguf
```

For dense Qwen3.8-27B, use the `qwen38-vision` target and pass
`--vision gguf/Qwen3.8-27B-mmproj-F16.gguf` with the selected dense model.

For Inkling 2 Mini, use the `inkling2-mini-vision` target and pass
`--vision gguf/Inkling-2-Mini-mmproj-F16.gguf` with the Inkling language model.
Inkling vision pads images to 40-pixel boundaries, with larger inputs resized to
a maximum padded area of 409,600 pixels. See the [Inkling launch example](CLIENTS.md#inkling-2-mini-on-one-board).

Encoder downloads do not change the legacy main-model link.

At the interactive prompt, `/read photo.jpg` submits an image turn.
Append a question after the filename to describe what you want. JPEG and PNG
decoding is built in. The matching projector stays disk-backed and streams
one weight tensor at a time through a reusable Vulkan buffer.

Vision execution requires Vulkan. `q36-agent --vision FILE` exposes
`view_image` for local files. The [server image API](SERVER.md#images) accepts
inline PNG/JPEG images; remote image URLs are rejected. Image fingerprints
and geometry participate in prefix reuse. Vision sessions cannot be saved
as agent sessions or disk KV checkpoints.

The vendored JPEG/PNG decoder in `third_party/iris` is Copyright (c) 2026
Salvatore Sanfilippo and distributed under its included MIT license.

## Build weights

See [GGUF tools](../gguf-tools/README.md) for conversion, quantization,
fine-tunes, and imatrix collection. The native quantizer accepts Q8, F16,
or BF16 inputs; imatrix collection uses the optional llama.cpp tooling.
