# Models and Vision

[README](../README.md#start-here) | [Distributed inference](DISTRIBUTED.md) | [SSD streaming](SSD_STREAMING.md)

QuarkStar runs Qwen3.6-35B-A3B, dense Qwen3.8-27B, Qwen3.8 Flash Next, Qwen4-35B-A3B,
Inkling 2 Mini and Muse Glimmer 1.5 GGUFs. Use the download targets below for supported files.
`./download_model.sh --help` lists filenames and options.

## Downloads

| Target | Model | File size | Use |
| --- | --- | --- | --- |
| `qwen4-35b` | Qwen4-35B-A3B UD-IQ2_XXS | 33.6 GB with Q8_0 engram | Default for Vulkan and CPU builds, with disk-backed n-grams |
| `q2` | Qwen3.6-35B-A3B IQ2_XXS/Q2_K | About 12.1 GB | Default for Metal builds |
| `q4` | Qwen3.6-35B-A3B IQ4_XS/Q4_K | 19.05 GiB | Recommended for two-machine distributed inference |
| `27b` | Qwen3.8-27B UD-IQ3_S | 11.21 GiB | Resident dense model |
| `27b-gsq` | Qwen3.8-27B GSQ-RCO IQ3_XXS | 9.73 GiB | Smaller dense weights, leaving more room for context |
| `muse-glimmer-1.5` | Muse Glimmer 1.5 30B UD-IQ3_XXS | 12.22 GiB | Text chat on CPU or Vulkan with file-backed embeddings |
| `inkling-2-mini` | Inkling 2 Mini UD-IQ3_XXS | About 10.9 GiB | Resident single-board model with an optional vision projector |
| `inkling-2-mini-gsq` | Inkling 2 Mini GSQ-RCO IQ3_S | About 10.6 GiB | Single-board model with a file-backed BF16 embedding table and lower GPU memory use |
| `qwen4-35b-q4` | Qwen4-35B-A3B UD-Q4_K_M | 45.4 GB with Q8_0 engram | CPU, Vulkan SSD streaming, or [distributed Vulkan](DISTRIBUTED.md#qwen4-35b-a3b-ud-q4_k_m) |
| `flash-next` | Qwen3.8 Flash Next GSQ-RCO Coder IQ2_XXS | About 50.8 GB, two shards | Recommended for two-machine distributed inference |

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

## Muse Glimmer 1.5 30B

```sh
./download_model.sh muse-glimmer-1.5
model=gguf/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf
./q36 --vulkan -m "$model" --nothink --temp 0 -n 256 -p "What is the capital of Italy?"
```

The [Unsloth quantization](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
uses a mix of IQ2_S, IQ3_XXS, IQ3_S, Q4_K and Q5_K weights. Input embeddings
stay in the mapped GGUF. Vulkan uploads 12.35 GB of weights on a BC-250.
Use `--cpu` for the reference path. Both paths support text only. Muse always
reasons, so `--nothink` selects the lowest effort and hides that part of the
reply. The generation limit includes reasoning and recipient headers.

Of the 52 layers, 13 retain the full prefix. The other 39 use a 2,048-token
sliding window. Vulkan keeps up to one extra batch minus one row in those
layers so earlier queries in a batch can still read their oldest keys.
KV buffers grow on demand.

On Vulkan, the CLI, server and benchmark choose the following cache types
when both `-ctk` and `-ctv` are omitted. The server counts the total planned
tokens across sessions. A single session uses a 512-token prefill batch
through 32,768 tokens and a 128-token batch above that to leave more room
for KV. Override this with `--prefill-chunk` up to 512.

| Planned context | Keys | Values | KV at the upper limit, one session |
| --- | --- | --- | ---: |
| Through 65,536 | F16 | F16 | 915 MiB |
| 65,537–131,072 | Q8_0 | Q4_0 | 710 MiB |
| 131,073–262,144 | Q4_0 | Q4_0 | 959 MiB |

On the BC-250, all three upper limits were checked by allocating the full
cache, zeroing every row and evaluating the last four positions. All three
produced finite logits. These synthetic checks measure whether the cache
fits. They say nothing about retrieval accuracy or sustained throughput
at those lengths. Memory for the desktop and other applications can reduce
the usable limit.

F16 is the reference setting. The compressed caches trade logit accuracy
for room to retain a longer prefix. Q8_0 / Q4_0 matched all nine CPU top
tokens on the short prompts but missed the strict top-list overlap checks
against the F16 CPU reference.

On GPUs with 64-lane subgroups, shuffle and arithmetic support, the Vulkan
attention kernel shares each KV load across 16 query heads, or four when
there are few queries and spans. It keeps the same 32-key reduction order,
cache sizes and scratch buffers. Other devices use the single-head kernel.

On the BC-250, single-token decode uses eight waves per four heads for up
to eight spans. Each wave computes 32 scores, then the group merges the
results in key order. All sliding layers use this path. Full-context layers
switch back to the single-wave kernel on longer prefixes. With Q8_0 keys
and Q4_0 values, these 13 layers store the scales at the start of each row
and pack four key bytes for the same lane together. The 39 sliding layers
keep the standard block layout for faster decode over the 2,048-token
window. Both layouts need the same number of bytes.

For full 128-token prefill tiles, the BC-250 transposes the activation
panel once so Q4_K and IQ3 projections can load pairs of tokens directly.
IQ2_S feed-forward projections pair the tokens in shared memory after
converting the activations to half precision. Partial tiles use the original
layout. During decode, Q4_K and IQ3_S split each integer dot product into
two 16-bit sums and combine them in 32 bits before applying the scale.
See the [Q8_0 / Q4_0 benchmarks](../speed-bench/README.md#muse-glimmer-15-on-vulkan)
for the combined effect of the matrix and attention changes.

Warmed BC-250 rates in tokens/s with F16 KV and a 512-token batch follow.
Each cell gives prefill / greedy decode. Prefill measures the added tokens.
The second step crosses the sliding cache wrap. All four builds produced
byte-identical dumps of the 202,048 logits before decode at each step.

| Context | Added | Single head | Grouped attention | First tuning pass | Second tuning pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 512 | 152.95 / 15.25 | 174.43 / 18.28 | 207.92 / 21.62 | 207.72 / 23.23 |
| 3,072 | 2,560 | 85.32 / 15.01 | 162.76 / 18.28 | 191.21 / 21.20 | 191.24 / 22.76 |
| 4,096 | 1,024 | 66.45 / 14.95 | 156.80 / 18.24 | 183.11 / 21.16 | 183.03 / 22.73 |

```sh
./q36-bench --vulkan -m "$model" --prompt-file tests/long_context_story_prompt.txt \
    --ctx-start 512 --ctx-max 4096 --step-incr 2560 --ctx-alloc 32768 \
    --gen-tokens 24 --warmup
```

In an earlier prefill-only comparison of single-head and grouped attention,
the initial 128 tokens were 1% slower
(136.54 to 135.18 tokens/s). Extending a live prefix from 4,096 to 8,192
tokens improved from 54.79 to 146.46 tokens/s. The seven complete logit
dumps matched byte for byte. Peak GPU temperature across both runs was
64 °C before and 65 °C after, with about 12.6 GiB of GTT memory in use.

```sh
./q36-bench --vulkan -m "$model" --prompt-file tests/long_context_story_prompt.txt \
    --ctx-start 128 --ctx-max 8192 --step-mul 2 --ctx-alloc 32768 --gen-tokens 0
```

For parity, build a current CPU llama.cpp with `muse-glimmer` support. Set
`LLAMA_CPP_DIR` and `LLAMA_BUILD_DIR` if it lives outside `llama.cpp/build`.

```sh
make test-muse-llama-parity
make test-muse-vulkan-parity
```

Both targets run three short chat prompts and two plain completions. Eight
of the nine greedy chat tokens are part of the recipient header, so the two
completions check another five tokens without the header. All 14 steps
passed both CPU versus llama.cpp `075e6c75d97b` and CPU versus Vulkan
with F16 KV on a BC-250 on 2026-12-19. See the
[quality test](../gguf-tools/quality-testing/README.md#muse-glimmer-15) for
hosted continuation scoring.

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

Both dense releases use the same CLI, server, agent, evaluation, and vision
projector. Download and run the smaller model:

```sh
./download_model.sh 27b-gsq
./q36 -m gguf/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf
```

For IQ3_S, use the `27b` target and select
`gguf/Qwen3.8-27B-UD-IQ3_S.gguf`. Dense weights must fit resident; the MoE
expert-streaming cache does not apply to them.

GSQ-RCO replaces the earlier unofficial UD-IQ3_XXS option. Its mixed formats,
including BF16 recurrent projections, run natively on the GPU. Each quant has
its own disk-cache and agent-checkpoint identity.

The downloads come from
[Unsloth](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) and
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF).

## Qwen3.8 Flash Next

The download contains about 22.0 GB of transformer weights and 28.8 GB of
disk-backed n-grams. Keep both shards together and select the first with `-m`:

```sh
./download_model.sh flash-next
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

An existing installation with the matching IQ4_NL second shard still works.
When both files are present, the standalone Q8_0 engram takes precedence.
Set `Q36_QWEN4_ENGRAM` to an explicit file to use the 11.52 GB IQ4_NL table
or to keep the shared Q8_0 file in a different directory.

```sh
Q36_QWEN4_ENGRAM=gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf \
  ./q36 --vulkan -m gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
```

The original [UD-IQ2_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ2_XXS)
and [UD-Q4_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M)
directories contain the legacy IQ4_NL shards.

## Vision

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

For Inkling 2 Mini, use the `inkling-2-mini-vision` target and pass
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
