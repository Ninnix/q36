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
| `muse-glimmer-1.5` | [Muse Glimmer 1.5 30B UD-IQ3_XXS](#muse-glimmer-15-30b) | 12.22 GiB | CPU text chat and Vulkan text or image chat with file-backed embeddings |
| `muse-vision` | Muse Glimmer 1.5 Q4_K_M projector | 1.55 GiB | Streams from disk for Vulkan image requests |
| `muse-dflash2` | [Muse Glimmer 1.5 DFlash2 Q2-600M](https://huggingface.co/Ninnix96/Muse-Glimmer-1.5-30B-DFlash2-GGUF) | 596.8 MB | [Supported Vulkan draft head](SPECULATIVE_DECODING.md#muse-glimmer-15-on-the-bc-250) |
| `muse-dflash-bf16` | Muse Glimmer 1.5 DFlash2 BF16 | 5.18 GiB | [Source for the native Vulkan draft head](SPECULATIVE_DECODING.md#muse-glimmer-15-on-the-bc-250) |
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

Vulkan grows the cache on demand. Defaults depend on total planned context
across sessions. Reserve space for both prompt and output.

| Planned tokens | Keys / values | Single-session KV at upper limit |
| --- | --- | ---: |
| Up to 65,536 | F16 / F16 | 915 MiB |
| 65,537–131,072 | Q8_0 / Q4_0 | 710 MiB |
| 131,073–262,144 | Q4_0 / Q4_0 | 959 MiB |

Use F16 for [parity](../tests/REGRESSIONS.md#muse-glimmer-15) and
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
