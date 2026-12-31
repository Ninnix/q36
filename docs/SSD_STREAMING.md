# Models Larger Than RAM

[README](../README.md) | [Models](MODELS.md) | [Metal setup](METAL.md#memory)

Use resident inference when the model and runtime fit: it is faster.
SSD streaming keeps a bounded cache of routed experts and reads missing
experts from the GGUF. Use a local SSD and leave memory for the OS.

The Qwen3.6 MoE model supports expert streaming. Dense Qwen3.8-27B weights
must fit resident. Flash Next has a separate streaming path described below.
Qwen3.6 Q4 and Flash Next are recommended for [distributed inference](DISTRIBUTED.md)
on two BC-250s; SSD streaming on one board offers modest performance.

For [NemoChonk Nano](#nemochonk-nano), use SSD streaming on one BC-250
or a fully resident [two-board pipeline](DISTRIBUTED.md#nemochonk-nano-95b-a7b).

For a growing context on one Vulkan board, see
[`--autotomy`](KV_CACHE.md#autotomy). It can start with fully resident layers
and return expert memory to the KV cache during inference.

## Start with the automatic budget

On a BC-250, use streaming for the larger Qwen3.6 Q4 model:

```sh
./download_model.sh q36-q4
./q36 -m gguf/Qwen3.6-35B-A3B-IQ4XS-Q4K-Q8.gguf --ssd-streaming
```

The planner keeps non-routed weights resident and reserves memory for context,
prefill scratch, server sessions, and staging before sizing the expert cache.
Startup reports the effective slot count and allocation. Prefer this automatic
budget for a first run.

Larger contexts and additional sessions can shrink the cache. A session fails
cleanly if the mandatory weights and minimum working cache cannot fit.
Starting successfully does not guarantee useful generation speed: try a short
conversation before committing to a long task.

## Adjusting the cache

To leave more memory for context or other sessions, set an expert byte budget:

```sh
./q36 -m gguf/Qwen3.6-35B-A3B-IQ4XS-Q4K-Q8.gguf \
  --ssd-streaming --ssd-streaming-cache-experts 1GB
```

A plain integer requests expert slots instead of bytes. Both forms are targets
capped by the available memory. Non-routed weights, KV state, activations,
and scratch are additional to this cache budget.

On Qwen3.6, the default hotlist biases eviction without reading expert weights at startup.
`--ssd-streaming-cold` starts empty; `--ssd-streaming-preload-experts N`
requests an actual startup read. These are useful for controlled measurements.

`--ssd-streaming-full-layers N` keeps the first `N` routed layers resident,
deducting their actual size from the dynamic cache budget. Leave its default
of zero on the BC-250: the dynamic-only cache is faster there.

For Apple Silicon commands and cache behavior, see [Metal](METAL.md#memory).

## NemoChonk Nano

[Download the model](MODELS.md#nemochonk-nano-95b-a7b), then run

```sh
./q36 --vulkan --ssd-streaming --ctx 262144 \
  -m gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
```

Leave cache size and prefill chunk unset for a first run. The automatic
budget accounts for available RAM, model weights, sessions, prefetch and
scratch. The router fills slots on demand. Nano does not support expert
preloading or pinning full layers.

- **Prefill.** The engine groups up to 4,096 rows to reuse expert reads.
  Under memory pressure it can halve the batch down to 32 rows without
  changing context length or [FP8 precision](KV_CACHE.md#nemochonk-nano).
  Setting `--prefill-chunk` or `Q36_VK_PREFILL_CHUNK` disables the retry.
- **Expert cache.** A slot holds both matrices for one expert. To cap the
  cache, use `--ssd-streaming-cache-experts 512` for a slot count or
  `--ssd-streaming-cache-experts 4GB` for a byte budget. The minimum is
  ten slots. An explicit cap disables borrowing from unused prefill and
  KV space. With automatic sizing the engine releases borrowed slots
  before the corresponding rows are needed.
- **Decode.** Frequency-based eviction favors recently useful experts.
  The optional [342 MB draft](SPECULATIVE_DECODING.md#nemochonk-nano-on-the-bc-250)
  leaves less room for experts. Compare against plain decode on the same
  prompt before enabling it for a workload.

The scheduler adapts [ds4’s Nano streaming design](https://github.com/antirez/ds4/blob/f2593ef876c0bdbd4456b4fcf98004f261edec6b/docs/MISTRAL5.md#ssd-streaming-on-nano-and-flash).
The router identifies ten experts per token before the mixer. UP and
DOWN reads overlap the mixer, shared FFN and resident expert computation.
An UP projection can begin while DOWN data arrives. Linux direct reads
fall back to buffered I/O when necessary. During prefill the next layer's
router predicts additional reads. Only exact routes contribute to the output.

Set `Q36_SSD_PROFILE=1` to see how much of the model is loaded. The
`NemoChonk resident` line reports fixed weights, cached experts and the
optional draft in MiB after prefill batches and every 128 rows of decode.
`weights` sums those three values and excludes empty slots, KV and scratch.
`slots` shows occupied slots over total capacity, including borrowed slots.

On a 16 GB BC-250 with the UD-IQ2_XXS model and the context above, a
2,049-token story prompt left 11.70 GiB of weights resident, or 11.51 GiB
with the 350M draft. Decode can retain more experts in idle prefill
buffers. As the context grows, KV writes reclaim the overlapping slots.
The amount loaded depends on the routes taken and available memory.

The same switch enables per-batch prefill and shutdown counters.
`hit` follows ds4 and includes repeated uses of an expert in the same
batch. `precision` is the fraction of speculative reads the exact router
used. `load_coverage` divides useful predictions by all distinct experts
that needed loading. `route_coverage` counts every token using a predicted
expert and divides by all routes, including the first routed layer where
no prediction was possible.

At shutdown, `hits` counts resident
IDs, `reuse` counts additional rows sharing those or newly loaded IDs,
and `useful` counts prefetched experts selected by the exact router.
`reads` counts demand loads. Their sum is 280 per token on one board.
`bytes` and `prefetch_bytes` count requested expert data, excluding
alignment padding. See the [BC-250 comparisons](TESTING.md#nemochonk-ssd-comparisons)
for the individual switches.

## Qwen3.8 Flash Next

Flash Next streams transformer weights through bounded Vulkan buffers and
reads n-gram rows from the second shard on demand:

```sh
./download_model.sh q38-fn
./q36 \
  -m gguf/Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-IQ2_XXS-00001-of-00002.gguf \
  --ssd-streaming --ctx 4096
```

Keep both shards together on the SSD. This path does not use the Qwen3.6
expert-cache controls. Prefill runs one token at a time, and checkpoint
restore replays tokens. For resident transformer weights across two boards,
see [distributed inference](DISTRIBUTED.md#qwen38-flash-next).

See [benchmarking](PERFORMANCE.md) for cache and throughput comparisons.
