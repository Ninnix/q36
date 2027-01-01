# KV Caches

[README](../README.md) | [Server](SERVER.md) | [Native agent sessions](AGENT.md#saved-sessions)

## Precision

On Vulkan, omit both `-ctk` and `-ctv` to let the CLI, server,
agent, benchmark or evaluator choose the layout after reading the model.
The table lists resident defaults in key/value order. Nano uses the same
format for SSD streaming and resident pipelines.

| Model | Global attention | Sliding window |
| --- | --- | --- |
| Glimmer 1.5 | Q4_1/Q4_1 | F16/F16 |
| Inkling 2 Mini | Q4_0/Q4_0 | Q8_0/Q8_0 |
| [NemoChonk Nano](#nemochonk-nano) | E4M3FN K, V and sparse index | — |
| Qwen4-35B-A3B | NVFP4/NVFP4 with an FP8 sparse index | — |
| Qwen3.6 MoE, Qwen3.8 27B and Flash Next | Q8_0/Q4_0 | — |

On Qwen4, `-ctk q4_0 -ctv q4_0` selects uniform Q4_0 with an FP32 index.
Both this layout and the NVFP4 default use 576 bytes per token per
attention layer for the main cache. The default stores one E4M3 scale
per 16 E2M1 values. The encoder tries up to 16 scales per block. It
minimizes squared error with a penalty for attenuation along the original
key direction or a change in the squared length of a value vector.
Both UD-IQ2_XXS and UD-Q4_K_M use the same encoder.
The sparse index rotates queries and pooled keys in groups of 128 and
rounds both to E4M3.
Each completed group of four tokens uses 128 bytes in the index instead
of 512. The three staging rows stay in FP32. With the index enabled, the
ten attention layers use 380 MiB at 65,536 slots, down from 440 MiB.

The default reads NVFP4 keys and values from the first token during prefill,
decode and speculative verification, including distributed inference.
The context estimate includes the index. The benchmark's K/V byte counter
reports the main cache only.

Glimmer uses the [hybrid layout in the model guide](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md#L329).
All 13 global layers store Q4_1 keys and values from the first token.
Each group of 32 channels uses a half-precision scale and offset plus
16 bytes of codes. The two KV heads together use 160 bytes per key row
and 160 per value row. The 39 sliding layers keep both in F16.

QuarkStar rotates each global query, key and value head with a 128-wide
Walsh–Hadamard transform. It reverses the value transform before applying
the output gate. For each block the encoder fits the scale and offset to
reduce reconstruction error. When fitting a key it also measures the
change in dot products with the current token's 16 queries sharing that
key. After rounding it can adjust up to two codes per block if that lowers
the combined error. The cache stores only the resulting Q4_1 block.
Checkpoints with an F16 global prefix require a fresh prefill.

Inkling rotates queries, keys and signed values in groups of 64 on its
sliding layers.

The higher precision window can cost more memory at short contexts.
When Glimmer wraps its sliding window, it saves the prompt rows about to
be overwritten in pages of 128 rows. Retries restore the original bytes.
DFlash tracks its own pages because its window wraps at a different row.
A long reply can still require a full copy of both windows. The session
byte count includes only saved pages, while the capacity estimate budgets
for the worst case.

Resident Metal defaults to Q8_0/Q4_0. CPU and non-Nano SSD streaming
default to F16/F16. On Vulkan models with configurable caches, setting
either flag disables the hybrid layout. Choose `f16`, `q8_0` or `q4_0` independently for keys and values
across all layers. An omitted key type then defaults to Q8_0 and an
omitted value type to Q4_0.

```sh
./q36 -ctk q8_0 -ctv q4_0 -p "Explain radix trees."
./q36-server -ctk q8_0 -ctv q8_0
./q36-agent -ctk q4_0 -ctv q4_0
./q36-server -ctk f16 -ctv f16
```

Qwen4-35B-A3B and Qwen3.8 Flash Next use F16 keys and values on CPU.
On Vulkan both support F16, Q8_0 and Q4_0 independently for K and V.
QuarkStar applies a normalized Hadamard rotation over 256 channels for K
or 64 for V before packing a quantized row. Queries use the same transform
as keys. The attention output gets the inverse value transform.

On the BC-250 Vulkan path, Qwen4 stores the FP16 scales together at the
start of each Q8_0 key and Q4_0 value row. This gives attention aligned
loads within the same 544-byte key and 288-byte value rows.

The following table describes uniform layouts. F16/F16 bypasses these optimizations.
A Q4_0 block always uses 18 bytes for 32 codes and one FP16 scale. The
scale search compares 27 candidates per block, allowing some clipping
to give other channels finer spacing. It averages the least-squares and
projection-preserving scales unless specified below.

| Model | Quantized KV behavior |
| --- | --- |
| Qwen3.6 MoE | Q4 values use the same error-based fit as Q4 keys. |
| Qwen3.8 27B | Q4/Q4 uses the scale search on V. Q8/Q4 keeps the original value fit. |
| Qwen4 | Q8/Q4 and Q4/Q4 use the scale search on V. |
| Qwen3.8 Flash Next | Q8/Q8 refits both scales by least squares. Q4/Q4 uses the scale search. Q8/Q4 keeps the projection fit. |
| Inkling 2 Mini | Q8/Q8, Q8/Q4 and Q4/Q4 rotate Q and K over 64 channels and signed V over 32. Q8/Q8 refits K by least squares. Q4/Q4 signs both Q and K and uses the least-squares scale from the search on V. |
| Glimmer 1.5 | Q8/Q8 rotates Q, K and signed V over 128 channels. Q8/Q4 uses 64 channels and the scale search on V. Q4/Q4 keeps the projection fit without rotation. |

For Inkling and Glimmer the value signs are fixed. Attention reverses the
rotation and signs before applying the gate. Different choices of basis
are recorded in the Vulkan checkpoint layout.

Checkpoints also identify the hybrid layout. Changing layouts requires a
fresh prefill.

## Context limits

`--ctx` covers the prompt and generated tokens together. QuarkStar uses the
GGUF training context up to 1,048,576 tokens. Run
`./q36 --cpu -m FILE --inspect` to check a model's training context.
If the field is absent, the ceiling stays at 262,144.

| Model | Maximum tokens |
| --- | ---: |
| Qwen4-35B-A3B, Inkling 2 Mini, Glimmer 1.5, NemoChonk Nano | 1,048,576 |
| Qwen3.6-35B-A3B, Qwen3.8 27B, Qwen3.8 Flash Next | 262,144 |

Available memory can limit the usable context. For a pipeline, see
[memory per board](DISTRIBUTED.md#context-size).

## Autotomy

Use `--autotomy` on a single Vulkan device when a long conversation could
outgrow the RAM left after loading the model. For example, with Qwen3.6
and its embedded predictor, run

```sh
./q36 --vulkan -m gguf/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf --mtp --autotomy --ctx 262144
```

The CLI, server, agent, benchmark and evaluator accept the flag. The
context size is an upper bound. MoE models can start even when keeping
every expert resident alongside the full context would exceed RAM.
QuarkStar allocates KV as the prompt and reply grow, normally in blocks
of 4,096 tokens. Near the memory limit it reduces the allocation to the
rows needed for the next write.
Autotomy checks available memory during inference and targets a reserve
of 256 MiB for the driver and other applications.

Dense Qwen3.8 and Muse keep all target layers resident. Before loading
MTP or DFlash, QuarkStar checks whether the target weights and the full
requested context for every planned session fit in the available budget.
The check includes KV, recurrent state and scratch space at the selected
precision. If the check fails, reduce `--ctx`. If it passes, the draft head
can use the space left by the growing KV cache. The interactive `/ctx`
command checks the same budget before replacing the current session.

1. While there is room, complete routed layers stay on the GPU. On
   Qwen and Inkling, the engine samples recent routes on the device
   so these layers can run without waiting for a CPU routing decision.
2. Under pressure, the engine releases the optional MTP, DSpark or
   DFlash head and its verification buffers across all sessions.
   Standard decoding continues from the committed state. Restarting
   the engine reloads the head.
3. On Qwen3.6 MoE, Qwen4, Inkling and Nano, the engine can also return
   memory from the routed expert cache. Layers with a smaller recent
   working set join the shared cache first. The cache keeps frequently
   used experts and reads missing weights from the GGUF. Nano starts
   with a shared SSD cache. Keep the model on a local SSD.

The router still chooses the same experts. Every selected expert runs
with the original weights and scales. KV precision and the existing
context stay intact. If the target state and the next write cannot fit,
inference reports an error. The model context limit still applies.

Use `--autotomy` by itself for automatic placement. An explicit SSD cache
size limits the cache and explicitly pinned layers stay resident.
Flash Next grows KV while using its existing whole-model SSD streaming path.
CPU, Metal and distributed pipelines do not support Autotomy.

## NemoChonk Nano

On Vulkan, Nano fixes K, V and the sparse index keys to the
[checkpoint’s FP8 format](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json#L24-L34).
Leave `-ctk` and `-ctv` unset. Each group of 128 E4M3FN values has one
FP32 power-of-two scale. As in Mistral's vLLM fork, the
[K/V writer](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py#L45-L66)
rounds scales up and the [indexer](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/indexer.py#L55-L56)
floors query and key peaks at `1e-10`. The BC-250 decodes FP8 in the shader
and computes attention in FP32. Q8_0 projection weights are independent
of the KV format. The CPU reference uses F16 throughout the cache.

Each of eight sparse layers needs 528 bytes for K and V together plus
132 bytes for the index per token. The 32 recurrent layers use a fixed
30.19 MiB of FP32 state per session. At 262,144 tokens, target KV and
index rows occupy 1,320 MiB. A separate [MTP head](SPECULATIVE_DECODING.md#nemochonk-nano-on-the-bc-250)
adds one 165 MiB draft cache at that length.

Enabling MTP leaves the target cache unchanged. The checkpoint's
[draft settings](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json#L87-L97)
set `fp8_indexer` to true and `fp8_kv_cache` to false. At runtime,
[Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/model_executor/models/config.py#L2119-L2128)
and [upstream vLLM](https://github.com/vllm-project/vllm/blob/5e068f6543b1c72edfa67a6c2ea0518e3fdc9c7e/vllm/model_executor/models/config.py#L2379-L2388)
default to `fp8_ds_mla` for sparse attention. The draft
[inherits that dtype](https://github.com/vllm-project/vllm/blob/5e068f6543b1c72edfa67a6c2ea0518e3fdc9c7e/vllm/config/speculative.py#L529-L532)
unless explicitly overridden. Quarkstar uses FP8 for both caches.

- [One board](SSD_STREAMING.md#nemochonk-nano) allocates the requested
  capacity up front and can temporarily use unfilled rows for expert weights.
- [Two boards](DISTRIBUTED.md#nemochonk-nano-95b-a7b) store only their own
  layers. The documented splits place four sparse layers on each board
  (660 MiB per board at 262,144 tokens). The draft cache stays on the coordinator.
  In-place growth avoids copying the previous allocation when extending
  a layer. It does not reduce the final bytes per token.

## BC-250 results for the hybrid defaults

The December 2026 tests used resident Vulkan weights on a BC-250.
Qwen4 used UD-IQ2_XXS on the compute queue. Inkling used GSQ-RCO-IQ3_S
and Glimmer used UD-IQ3_XXS on the graphics queue. The comparisons
below separate the effect of rotation from the change in cache format.

### Space at a fixed context

These are calculated sizes for live attention rows at the default
prefill width. They include the sliding window and Qwen4 sparse index.
They exclude weights, scratch, recurrent state, draft heads and saved
rewind pages. The 200,000-slot column is a projection. Each pair shows
uniform Q8_0/Q4_0 followed by the hybrid, in MiB.

| Model | 32,768 slots | 65,536 slots | Saved at 65,536 | 200,000 slots |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 | 300 → 190 | 600 → 380 | 36.67% | 1,831 → 1,160 |
| Inkling | 483 → 376 | 899 → 664 | 26.18% | 2,606 → 1,845 |
| Glimmer | 209 → 227 | 372 → 343 | 7.75% | 1,065 → 876 |

Glimmer pays for the F16 window even at short contexts. At 65,536 slots
its 13 global layers use 260 MiB and the window uses about 83 MiB.
Rewinding a long reply can require another 83 MiB. The hybrid saves
more as the global context grows.

### Quality and parity

With Q8_0/Q4_0 held fixed, adding Walsh–Hadamard rotation reduced
perplexity by 1.071% on Inkling (8,938 targets) and 0.065% on Glimmer
(2,462 targets). Only Inkling's paired 95% interval excluded zero.
Glimmer's subsequent value fit reduced log perplexity from 0.284885
to 0.281789. Qwen4 already used rotation in the baseline.

The next comparison uses 100 saved OpenRouter continuations per model.
Scores are mean negative log likelihood per target token in nats.
Lower is better. The QuarkStar Q8/Q4 control includes the rotation and
encoder fixes. The llama.cpp control used revision `333ab2e` for
[Qwen4](../gguf-tools/quality-testing/README.md#qwen4-35b-a3b-against-alibaba)
and `66ec941` for the other models.

| Model | Targets | QuarkStar Q8/Q4 | Hybrid | llama.cpp Q8/Q4 | Hybrid PPL change vs QuarkStar Q8/Q4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 2,312 | 0.362972 | 0.365663 | 0.366903 | +0.269% |
| Inkling | 4,517 | 0.688547 | 0.687487 | 0.686140 | −0.106% |
| Glimmer | 2,462 | 0.281789 | 0.278086 | 0.279310 | −0.370% |

Only Glimmer's improvement over the Q8/Q4 control excluded zero in a
paired 95% bootstrap interval. Qwen4's interval ranged from −1.19% to
+1.73%. On five separate Glimmer continuations crossing
the sliding window, perplexity rose 2.30% versus Q8/Q4. Across those
five, the 100 short cases and three code excerpts it changed by +0.009%.
The short scores alone cannot establish long-context quality.

The short [CPU F16 parity checks](TESTING.md) required the same winner
and at least 4/5, 15/20 and 40/64 shared tokens. Both Qwen4 models passed
9/9 steps. Minimum overlaps were 4/5, 15/20 and 45/64 on one BC-250
with UD-IQ2_XXS and 4/5, 15/20 and 43/64 on two with UD-Q4_K_M.
Inkling passed 9/9 with a minimum of 54/64 and Glimmer 27/27 with 46/64.
Glimmer ran the same three prompts with three template dates.
These fixtures informed tuning and serve as regression tests.

### Throughput

On one BC-250, Qwen4 UD-IQ2_XXS with the default cache processed a
2,048-token story prompt at 490.1 tokens/s and decoded at 67.0 tokens/s.
With MTP enabled, prefill reached 473.0 tokens/s and decode reached
142.3 tokens/s. These are medians from six warmed runs per mode with
128 greedy output tokens.

The [speed tests](../SPEEDUP.md) timed the last 2,048 prefill tokens
of a 32,768-token repeated story and 128 greedy output tokens with
speculative decoding enabled. Rates are active tokens per second.
The Q8/Q4 runs used `994b292`. The two builds were measured separately.

| Model | Q8/Q4 prefill | Hybrid prefill | Q8/Q4 MTP decode | Hybrid MTP decode |
| --- | ---: | ---: | ---: | ---: |
| Inkling | 209.50 | 205.39 | 80.60 | 78.99 |
| Glimmer | 129.96 | 129.27 | 30.92 | 38.38 |

Repetition helps draft acceptance. Rates exclude explicit cooling and
memory-pressure pauses. Including those pauses, the final Glimmer run
delivered 14.31 tokens/s during MTP decode.

Across 16 Glimmer cases, tuning the DFlash2 selector raised active MTP
decode from 29.07 to 32.65 tokens/s. Prefill changed from 165.96 to
166.49 and plain decode from 21.49 to 21.56. Both builds used Q4_1
from the first token. All 832 greedy tokens matched plain decode on
the final build. Sampling can change when draft block boundaries move.

## Server disk cache

Chat/completion APIs are stateless: agent clients usually resend the whole
conversation every request. `q36-server` first tries the cheap exact
token-prefix check, then falls back to comparing rendered prompt bytes with
decoded checkpoint bytes. The live in-memory checkpoint covers the current
session; the disk KV cache makes useful prefixes survive session switches
and server restarts.

The default server has one live KV cache. With `--batched-session N`, each
resident slot has one and active slots are never evicted. When an unrelated
request reuses an idle slot, its old checkpoint can only be resumed without
re-processing if it was written to the disk KV cache. A request that matches
no idle slot replaces the one with the fewest tokens, so short background
requests do not evict a long conversation.

For Muse, a short shared template can remain in memory after a session
switch. The server checks for a longer disk prefix before reusing that
partial match. Full live-prefix hits skip the disk lookup.

Enable it with:

```sh
./q36-server --kv-disk-dir /tmp/q36-kv --kv-disk-space-mb 8192
```

Hermes Agent can send background requests, such as session title generation,
between turns. With one live session, those requests replace the conversation
in memory. Enable disk caching to restore its saved prefix on the next turn.
The cache contains prompt text, so choose a directory with suitable access
permissions.

The cache key is the SHA1 of the rendered byte prefix, and files are named
`<sha1>.kv`. The Q36 payload still stores the exact token IDs and graph
state for that prefix. This matters for continued chats: the model may have
generated one token whose decoded text is later sent back by a client as two
canonical prompt tokens. A rendered byte-prefix hit can still reuse the
checkpoint and tokenize only the new suffix. The file is intentionally
written with ordinary `read`/`write` I/O, not `mmap`, so restoring cache
entries does not add more VM mappings to a process that already maps the
model.

Tool calls also keep a bounded exact-replay map keyed by unguessable tool
IDs, so client JSON history can be rendered back to the exact sampled text.
The RAM map keeps up to 100000 IDs by default; tune it with
`--tool-memory-max-ids`. Use `--disable-exact-tool-replay` to disable this
and fall back to canonical JSON-to-Qwen rendering.

## Save policy

The cache stores checkpoints at four moments:

- `cold`: after a long first prompt reaches a stable prefix, before
  generation.
- `continued`: when prefill or generation reaches the next absolute aligned
  frontier.
- `evict`: before an unrelated request replaces the live in-memory session.
- `shutdown`: when the server exits cleanly.

When a new checkpoint fits the disk budget, the server makes room by
evicting unused checkpoints first, oldest first. This lets a short prompt
after compaction survive alongside its reply when there is room for both.
Among previously reused checkpoints, the server considers token count,
file size and cache hits. The hit count used for eviction halves for every
six hours since last use. Below half a hit, a checkpoint ranks with unused
ones. A checkpoint larger than the budget cannot be retained.

Cold saves intentionally trim a small token suffix and align down to a
prefill chunk boundary. This avoids common BPE boundary retokenization
misses when a future request appends text to the same prompt. The defaults
are conservative: store prefixes of at least 512 tokens, cold-save prompts
up to 30000 tokens, trim 32 tail tokens, and align to 2048-token chunks.

Continued saves use the same alignment and are written only when the live
graph naturally reaches an absolute frontier. With the defaults this means
roughly every 10k tokens, independent of where the first cold checkpoint
landed, so long generations leave restart points behind without persisting
the fragile final few tokens.

Important knobs:

- `--kv-cache-min-tokens`
- `--kv-cache-cold-max-tokens`
- `--kv-cache-continued-interval-tokens`
- `--kv-cache-boundary-trim-tokens`
- `--kv-cache-boundary-align-tokens`
- `--tool-memory-max-ids`
- `--disable-exact-tool-replay`

The cache directory is disposable. If behavior looks suspicious, stop the
server and remove it. You can investigate what is cached with `hexdump`,
since the KV cache files include the verbatim prompt cached.

## On-disk format

On disk, a cache file is:

```text
KVC fixed header, 48 bytes
u32 rendered_text_bytes
rendered_text_bytes of UTF-8-ish token text
Q36 session payload, payload_bytes from the KVC header
optional tool-id map section
```

The fixed header is little-endian:

```text
0   u8[3]  magic = "KVC"
3   u8     version = 1
4   u8     representative model tensor quant bits: 1-6 or 8
5   u8     save reason: 0 unknown, 1 cold, 2 continued, 3 evict, 4 shutdown
6   u8     extension flags, bit 0 = appended tool-id map
7   u8     reserved
8   u32    cached token count
12  u32    hit count
16  u32    context size the snapshot was written for
20  u8[4]  reserved
24  u64    creation Unix time
32  u64    last-used Unix time
40  u64    Q36 session payload byte count
```

The rendered text is the tokenizer-decoded text for the cached token
prefix. It is both the human-inspectable prefix and the lookup identity:
its SHA1 is the filename, and a file is reusable only when those bytes are
a prefix of the incoming rendered prompt. After load, the exact checkpoint
tokens from the Q36 payload remain authoritative, and only the incoming
text suffix after the cached bytes is tokenized.

The optional tool-id map is present only when header extension bit 0 is
set. Appended sections use fixed bit order, so future extension bits can
add fields without ambiguity. The map stores unguessable API tool call IDs
back to the exact `<tool_call>` block the model sampled. Only mappings whose
block is present in the rendered cached text are stored. This lets restarted
servers render later client history byte-for-byte like the original model
output, even if the client reorders JSON arguments.

The current tool-id map section is:

```text
0   u8[3]  magic = "KTM"
3   u8     version = 1
4   u32    entry count

For each entry:
0   u32    tool id byte length
4   u32    sampled block byte length
8   bytes  tool id
... bytes  exact sampled <tool_call> block
```

The section is auxiliary replay memory, not model state. A cache hit
restores the session payload first, then loads the map if present. Before
rendering a request, the server can also scan cache files for the tool IDs
present in the client history and load just those mappings, so an exact
replay can survive server restarts even when the matching KV snapshot is
not the one ultimately used for the rendered-prefix hit.

The current Q36 session payload starts with fourteen little-endian `u32`
fields for version 2, or sixteen fields for typed-KV versions 3 and 4:

```text
0   magic = "Q36 "
1   payload version = 2 (f16 KV), 3 (typed KV), or 4 (typed KV with MTP)
2   saved context size
3   prefill chunk size
4   checkpoint token count
5   vocabulary size
6   layer count
7   KV head count
8   key head dimension
9   value head dimension
10  recurrent convolution width
11  recurrent convolution dimension
12  recurrent state dimension
13  recurrent dt rank
14  K cache type (versions 3 and 4)
15  V cache type (versions 3 and 4)
```

Then it stores:

- `u32[token_count]` checkpoint token IDs.
- `float32[vocab_size]` logits for the next token after that checkpoint.
- For each full-attention layer: a `u32` row count followed by all K and V
  rows in the selected `f16`, `q8_0`, or `q4_0` cache type.
- For each recurrent layer: its `float32` convolution history and recurrent
  state tensors.

### What restores without prefill

On a single Vulkan device, the server and agent can restore compatible
text checkpoints for every model family. Keep the same target weights,
KV layout, steering and draft configuration. A complete checkpoint includes
logits for the next token. A checkpoint saved in the middle of prefill may
only be useful when the request extends the saved prefix.

| Model | Payload | State saved alongside the token IDs |
|---|---|---|
| Qwen3.6 and Qwen3.8 27B | 2, 3 or 4 | Attention rows and recurrent state. Version 4 also saves MTP rows and the last target hidden state. |
| Inkling 2 Mini | 7 | KV pages, convolution history and, with DSpark, draft rows, pending features and batch boundaries. |
| Muse Glimmer 1.5 | 8 or 11 | Full attention rows, sliding rings and the furthest position written. Version 11 adds the DFlash2 rings and draft policy. |
| NemoChonk Nano | 9 | Recurrent state, KV and index rows, plus the draft cache and last hidden vector with MTP. |
| Qwen4 and Qwen3.8 Flash Next | 10 | Recurrent state, PLE history, KV and sparse index rows. Qwen4 with MTP also saves the predictor rows and last residual. |
| Two-stage Qwen Vulkan pipelines | 12 | Both layer ranges, including each board's KV layout and the draft on its owning board. |

The server separates Glimmer, Inkling, Qwen4 and Flash Next by model and
cache layout under `--kv-disk-dir`. Draft-enabled directories have a
`-dflash`, `-dspark` or `-mtp` suffix. Keep Glimmer's `--prefill-chunk`
unchanged across restarts. Qwen4 and Flash Next check the identity of
both the target file and the n-gram file. Even a short checkpoint needs
room for the full recurrent state. Check the disk budget when upgrading
from token-only files.

Version 1 stores tokens alone. Inkling version 5 stores batch boundaries
and version 6 can have incomplete pages. When a checkpoint needs replay,
the server schedules prefill with `cache=disk-replay`. Other slots can
decode between chunks and a retry can resume an interrupted prefill.
The API counts only reused state in `cached_tokens`. The trace field
`disk_cached_tokens` gives the length of the disk match, including tokens
that need prefill. When the prefix qualifies for a cold save, the server
can replace the old file with native state after replay. A new draft head
needs features absent from a target-only file. An incompatible file can
also result in a cold miss. Use `/save` to upgrade an old agent session
after loading it.

All [two-board Vulkan pipelines](DISTRIBUTED.md#disk-checkpoints) can
restore both stages from one file. The server keeps Qwen pipeline files in
a separate directory for each model family. Keep the same split and MTP
placement for direct restore. NemoChonk can change the split and can also
restore compatible CPU checkpoints. Image sessions and stripped agent
sessions [rebuild the context](AGENT.md#saved-sessions).

To check a local model, run `./q36_test --native-kv --model MODEL.gguf`.
Set `Q36_TEST_MTP` to the draft path (the target path for embedded MTP)
or `Q36_TEST_SSD_STREAMING=1` for Flash Next. The test restores into a
fresh session and compares logits before and after the next decode step.
It writes a temporary file in the working directory, syncs it and requests
page eviction on Linux. Timings exclude model startup.

The tensor payload is q36-specific KV/session state, not a generic
inference graph dump. It is expected to be portable only across compatible
`q36.c` builds for this model layout.
