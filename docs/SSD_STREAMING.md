# Models Larger Than RAM

[README](../README.md) | [Models](MODELS.md) | [Metal setup](METAL.md#memory)

Use resident inference when the model and runtime fit: it is faster.
SSD streaming keeps a bounded cache of routed experts and reads missing
experts from the GGUF. Use a local SSD and leave memory for the OS.

The Qwen3.6 MoE model supports expert streaming. Dense Qwen3.8-27B weights
must fit resident. Flash Next has a separate streaming path described below.
Qwen3.6 Q4 and Flash Next are recommended for [distributed inference](DISTRIBUTED.md)
on two BC-250s; SSD streaming on one board offers modest performance.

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

The default hotlist biases eviction without reading expert weights at startup.
`--ssd-streaming-cold` starts empty; `--ssd-streaming-preload-experts N`
requests an actual startup read. These are useful for controlled measurements.

`--ssd-streaming-full-layers N` keeps the first `N` routed layers resident,
deducting their actual size from the dynamic cache budget. Leave its default
of zero on the BC-250: the dynamic-only cache is faster there.

For Apple Silicon commands and cache behavior, see [Metal](METAL.md#memory).

## NemoChonk Nano

On Linux UMA devices the initial expert cache also respects currently
available RAM after accounting for the requested sessions, the prefetch
queue and 512 MiB of headroom. The streaming path still allocates the
configured KV capacity so unused rows can hold borrowed expert slots.
Opening another session checks the current budget again. If needed, it
releases whole expert banks and keeps at least one bank per active pool.

Automatic SSD prefill starts at up to 4,096 rows. Under memory pressure
the engine halves the batch and reports the change. It keeps at least
1,024 rows when the only alternative is trimming optional expert slots.
Tighter budgets or an arena allocation failure can reduce it to 32 rows.
An explicit `--prefill-chunk` or `Q36_VK_PREFILL_CHUNK` disables these
retries. The context limit and FP8 cache format stay the same.

The [NemoChonk](MODELS.md#nemochonk-nano-95b-a7b) single-board Vulkan path uses
84% of the device working set on a BC-250, including static weights,
context buffers and a 256 MiB staging margin. Devices with less than
14 GiB use 80%. Each of the 28 routed layers gets a share
of the remaining space. Packing each layer at its own quantized row
size saves padding. When the per-layer budget is 64 to 256 experts,
the allocator redistributes one seventh of each pool to the first
quarter of the network. The six routed layers there typically use
more distinct experts than later layers. Both the byte budget and
the slot limit still apply. A cache too small to hold ten experts per
layer shares slots across layers. The [two-board pipeline](DISTRIBUTED.md#nemochonk-nano-95b-a7b)
keeps all layers and experts resident and reads embeddings from the GGUF.

With a 262,144-token context, automatic sizing on the test BC-250 leaves
5,051 permanent slots for plain decode or 4,713 with the
[342 MB MTP head](SPECULATIVE_DECODING.md#nemochonk-nano-on-the-bc-250).
Plain decode and pair verification need at most two rows of the
4,096-row prefill arena. The unused ranges hold 282 more experts.
The prediction buffer holds 128 of the largest experts during prefill.
During decode it fits 172 of the smallest experts, bringing the totals
to 5,505 and 5,167 before borrowing unused context memory.

Prefill divides the unused bytes of the eight target attention buffers
among routed layers. Each partition holds whole UP and DOWN pairs at
that layer's quantized size. For a 2,049-token prompt this adds 848 slots,
for 6,353 in plain decode or 6,015 with MTP. During decode any layer can
reuse a slot large enough for its pair. Before writing new FP8 rows the
engine removes any overlapping experts, including those in the path of a
second verification row. All 262,144 positions remain available.

A new prompt batch after decode or a session switch releases the borrowed
slots before reuse. Set `Q36_NC_TAIL=0` to disable just the context
borrowing or `Q36_NC_SPARE=0` to disable all borrowing. Explicit cache
limits also disable borrowing. The fully resident pipeline has no SSD
expert cache and does not use this space.

The scheduler follows the [ds4 Mistral 5 streaming design](https://github.com/antirez/ds4/blob/f2593ef876c0bdbd4456b4fcf98004f261edec6b/docs/MISTRAL5.md#ssd-streaming-on-nano-and-flash).
The shortcut determines ten exact experts per token before the mixer.
Workers read UP and DOWN in parallel while Vulkan runs the mixer, shared
FFN and cached experts. Missing UP projections can start while DOWN
reads finish. Results are summed in router order. On Linux, aligned
direct reads fall back to buffered reads if needed.

Prefill groups all rows for the same expert and loads it once per batch.
The BC-250 issues up to ten rows per expert dispatch. Each workgroup
shares weight decoding across the largest group of up to seven rows that
divides the dispatch evenly. Seven rows share a single pass over the
weights, nine use three groups of three and ten use two groups of five.
The resident pipeline keeps its six-row groups. This applies to IQ2_XXS,
IQ1_S, IQ2_XS and IQ2_S. Row offsets point
into the session arena, so an early UP result stays with its token until
DOWN arrives. On a cold prompt, the scheduler borrows empty space in
later layers for the least frequent experts. It can pack a larger
expert across several smaller empty slots within a single Vulkan
allocation. This lets more exact reads start during the mixer. The
next router waits for the current layer before reusing those slots.
Borrowing never evicts a resident expert.

The next router samples up to 256 rows across the batch. Predictions
can fill up to 128 host slots or one per 16 cache slots, whichever is
smaller. `Q36_NC_AHEAD` changes the host limit up to 256. A fresh
route cancels pending predictions and copies only matches. The CPU
pool copies batches of eight or more matches in parallel. Prediction
needs at least 1,024 slots and eight rows on an empty cache or 64 rows
on a warm cache. Batches of 64 or more rows reset the frequency counts.
For batches of at least 512 rows, the last 256 rows count five times
as much as earlier rows so that experts used near the end of the prompt
are more likely to stay resident for decode. When active experts exceed
the available slots, the scheduler loads the lowest scoring misses first.
Batches shorter than 64 rows give each request twice the ordinary prompt
weight. Scores halve every 16 short batches, with age breaking ties.

With borrowing enabled, a batch of at least 2,048 rows changes the
weights and aging interval. The last 1,024 rows have weight 15, earlier
rows have weight 1 and short batches have weight 32. Over the last
256 rows, the scheduler counts how many of the ten experts also served
the preceding row in that layer. If the average is at least three, scores
halve every eight short batches so new routes can displace old bursts.
Otherwise scores halve every 32 short batches.

When a warm prompt pins the layer's hot experts, the first reads can use
unclaimed prediction slots. Once those reads finish and their results
have been consumed, the scheduler recycles up to 32 slots per pass.
This keeps a large group of cold misses from evicting the whole layer.

Set `Q36_SSD_PROFILE=1` for per-batch prefill and shutdown counters.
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
