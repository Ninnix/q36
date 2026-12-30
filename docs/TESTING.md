# Testing and Development

[README](../README.md) | [Performance](PERFORMANCE.md)

Read [CONTRIBUTING.md](../CONTRIBUTING.md) before proposing an inference
change. The [release QA guide](../QA_BEFORE_RELEASES.md) defines the hardware,
correctness, long-context, and speed checks. Record the model, backend,
commands, results, and any checks not completed.

## Regression checks

Build for the BC-250, then run the model-free tests and isolated GPU kernels:

```sh
make vulkan-bc250
make test
make test-vulkan
```

With `spirv-val` installed, `make test-tensor-ops` checks the shaders shared
by Qwen4 and Inkling without loading a model. Both test targets above include
this check. Run `make -B test-tensor-ops` after switching shader compilers.

To check the first resident prompt, run these commands from the repository
root. Each invocation runs the server, agent, CLI, benchmark and evaluator
one at a time. The optional Pi and OpenCode flags give each client its own
server and temporary workspace.

```sh
python3 tests/test_first_prefill.py --pi "$(command -v pi)" --opencode "$(command -v opencode)"
python3 tests/test_first_prefill.py -m gguf/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
```

The test leaves context, prefill chunk size and cache types at their defaults
for the server, agent and CLI. It checks Qwen4 tool replay, an uncached first
request and successful generation. The benchmark uses a single 2,048-token
frontier. The evaluator runs one question and checks that it reached decode
regardless of the grade.

With the release Q2 model downloaded, run generation and CPU/Vulkan parity:

```sh
make test-model
```

`make test-release` runs the release sequence, including reference vectors,
live HTTP checks, streaming checks, and the BC-250 performance gate. The
[release QA guide](../QA_BEFORE_RELEASES.md) covers the remaining session,
server, agent, long-context, and hardware checks. Distributed inference is
outside that release scope; see its [validation guide](DISTRIBUTED.md#validation).
For Apple Silicon checks, see [Metal](METAL.md#regression-checks).

## NemoChonk Nano 95B-A7B

`make test-nemochonk` exercises the router, recurrent updates, sparse
selection, image preprocessing and image token layout without weights. After [downloading the model](MODELS.md#nemochonk-nano-95b-a7b),
run the following checks separately. The optional llama.cpp comparison
needs a static CPU build with NemoChonk support. The reference run used
commit `075e6c75d97b12089026c8cfa78256ae3ba183da`.

```sh
make test-nemochonk-session
make test-nemochonk-llama-parity LLAMA_CPP_DIR=/path/to/llama.cpp LLAMA_BUILD_DIR=/path/to/llama.cpp/build
make test-nemochonk-vulkan
```

To check disk-backed vision, download the projector and run the live server
tests. They check OCR, spatial relationships, image order, cache isolation
and the server's memory mappings. Omit the MTP argument to run without it.

```sh
./download_model.sh nemochonk-vision
base=gguf/NemoChonk-Nano-95B-A7B-Preview
python3 tests/test_server_vision.py --model "$base-UD-IQ2_XXS.gguf" \
  --vision "$base-mmproj-F16.gguf" --mtp "$base-MTP-IQ2_XXS-350M.gguf" \
  --ctx 262144 --output misc/nemochonk-vision
```

Test native chat boundaries, tools and image session replay with

```sh
make q36_agent_test q36-agent
./q36_agent_test --nano "$base-UD-IQ2_XXS.gguf"
python3 tests/test_agent_sessions.py --model "$base-UD-IQ2_XXS.gguf" \
  --vision "$base-mmproj-F16.gguf" --output misc/nemochonk-sessions
make test-agent-api
```

Add `--compact` to the session test to summarize the restored chat and
check the image and native message boundaries again after compaction.
The API suite uses a loopback mock server, fake credentials and temporary
files. With libcurl enabled, set `Q36_AGENT_LOCAL_MODEL` to the GGUF path
to include a real API → local → API round trip.

The CPU comparison loads the Unsloth UD-IQ2_XXS GGUF in both engines.
It checks tokenization, then compares the full vocabulary at each step.
The fixed token IDs are
`1 12345 12345 4321 1024 32768`. Three short prompts test Italian, code
and arithmetic. With 12 threads and sequential llama.cpp evaluation,
all 15 comparisons had zero RMS and maximum absolute error. A separate
CPU run with eight prompt tokens, four greedy decode tokens and a 128-token
context measured 1.30 prefill and 1.32 decode tokens per second. Peak
process RSS was 5.97 GiB, including mapped weight pages.

The Vulkan test checks that grouping routes preserves each expert,
token and rank exactly once for batches up to 4,096 tokens. On the
BC-250 it compares all ten GPU router IDs and FP32 weights against
the CPU for 1,024 rows, including ties and underflow. A synthetic
expert checks every IQ2_XXS, IQ2_XS and IQ2_S sign pattern against the
CPU dequantizer. A synthetic Q6_K projection checks exact single-token
and four-token results when the uncorrected sum exceeds the FP32
integer precision limit. A 16-token Q8_0 batch selects a different
weight column per token and checks the output stride. An eight-token
batch selects one code from each of the eight scale groups. It checks
16- and 32-row Q4_K projections and Q5_K against CPU dequantization
with a padded output stride. The test also checks Q8_0 activation rounding, E4M3
storage, sparse selection and attention over 4,099 synthetic rows.
It checks that target and draft FP8 bytes survive a refused allocation,
a retry and two buffer growth steps. It also checks the context limit.
It compares paired index scores with scalar queries bit for bit and checks
causal ties across stripes at long context. On wave64 BC-250 boards,
`Q36_NC_SINGLE_INDEX=1` runs one query at a time and
`Q36_NC_SERIAL_SELECT=1` restores the single-workgroup selector for comparisons.
The parallel selector starts at 16,384 keys and reuses the projection buffer.
A 262,144-row test
places the only positive key in the final row, checks the selected
positions and reads the corresponding value. An eight-row test
checks each causal prefix against its expected mean. Another splits eight
queries into groups of five and three with alternating index weights.
It checks the selected keys and values for each row. The radix selector
is compared with CPU top-k with signed scores and ties, including mixed
positive and negative zero at the cutoff. When the packed kernels
are available, it compares Q4_K, Q5_K, Q6_K and Q8_0 projections against
the same rows in GGUF layout. On the BC-250 it recomputes each packed
32-code sum from the signed Q8_K inputs, including zero and adjacent
sums near opposite limits. It checks every Q, K and V output of an
eight-token recurrent projection against eight single-token projections.
It compares a streamed expert on two through ten routes with separate
single-route evaluations using reversed input rows and nonconsecutive
output slots. It checks the raw UP values before activation, including
the sign of zero, as well as the final DOWN output. It replays six fixed
tokens with the minimum ten-slot expert cache, then checks that both a
short batch and a full eight-token tile match incremental Vulkan logits
bit for bit. The test requires KL divergence
below 0.05 nats and the GPU choice within 0.1 of the best CPU logit.
The session tests also cover interruption, independent caches, prompt
edits, snapshot replay and prefill followed by decode.

For the full three-way check, use a [resident worker](DISTRIBUTED.md#nemochonk-nano-95b-a7b)
with layers `19:output`. This test listens on the coordinator, so start
the worker with `--coordinator 192.168.1.10 9911`. Replace the example
address on both boards with the coordinator's address. The test runs CPU,
single-board Vulkan and the two-board pipeline sequentially. The worker
waits for the first two runs to finish. Both boards need the same build.

```sh
model=gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
make tests/test_nemochonk_vk
Q36_NC_TEST_PROMPTS=1 Q36_VK_MEMORY_REPORT=1 \
  ./tests/test_nemochonk_vk "$model" 192.168.1.10 9911
```

Omit the address and port for the CPU and single-board check. With
`Q36_NC_TEST_PROMPTS=1` the three extra prompts follow the CPU's token
choices even if the GPU would choose a different token. The pair must
match every single-board Vulkan logit at each position. The coordinator
also checks the residency of all its weights except the mapped embedding
table.

On the BC-250, the 19/21 pair and single-board Vulkan produced identical
logits at all 15 positions. CPU and FP8 Vulkan agreed on all 15 top
choices. The largest CPU-to-Vulkan KL was 0.021979 nats. The ten-slot
run accounted for all 35,000 routes, including the batch replays, and
evicted 16,836 experts.

### NemoChonk MTP replay

Build the [shared-table draft blocks](../gguf-tools/README.md#nemochonk-nano-mtp)
and `make tests/nemochonk_mtp` on a BC-250. Capture once with the Unsloth
UD-IQ2_XXS target in SSD mode. The draft runs separately so all heads see
the same token IDs, normalized target states and greedy labels.

```sh
base=gguf/NemoChonk-Nano-95B-A7B-Preview
target=$base-UD-IQ2_XXS.gguf
src=gguf/mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf
tool=./tests/nemochonk_mtp
dir=$(mktemp -d)
"$tool" capture "$target" "$dir/dev" 128 < tests/test-vectors/nemochonk/mtp.txt
"$tool" capture "$target" "$dir/validation" 80 < tests/test-vectors/nemochonk/mtp-validation.txt
# Join the rows under one eight-byte trace header.
{ cat "$dir/dev"; tail -c +9 "$dir/validation"; } > "$dir/states"
"$tool" bench "$src" - "$dir/states" > "$dir/original"
"$tool" bench "$src" "$target" "$dir/states" > "$dir/shared"
for size in 920 800 500 400 350 300; do
    "$tool" bench "$base-MTP-IQ2_XXS-${size}M.gguf" "$target" "$dir/states" > "$dir/$size"
done
```

The binary trace contains prompt information. The capture command creates a
new file and refuses to overwrite an existing trace. The second argument to
`bench` selects the embedding and vocabulary matrices. Use `-` for the
original head's own BF16 tables. Standard output contains prompt number,
position, target ID and draft ID. Each prompt warms its own draft attention
history before scoring starts.

**Greedy** counts exact top-1 matches at every labeled position. **Accepted**
simulates one-token speculation. A match consumes the next position, so
the next proposal comes two positions later. The draft KV history still
advances at every position. **ms/row** includes the full vocabulary
projection, readback and greedy selection, excluding prompt rows and the
first scored row. This measures standalone draft cost. It excludes target
verification and cannot predict an end-to-end decoding speedup by itself.
Set `Q36_VK_MEMORY_REPORT=1` for the Vulkan allocation report. The replay
allocates its own output table and one 262144-position FP8 cache. It
does not allocate the target transformer layers.

On one BC-250 the development set produced 2,047 predictions. It was
used to select the channel budgets and projection precisions. The final
12 prompts added 960 validation predictions after selection. The table
shows combined results with validation acceptance reported separately.
The source row uses the original BF16 tables and MXFP4 experts. The
shared row uses the same block with the target's Q4_K and Q5_K tables.

| Draft | GGUF MB | Greedy | Accepted | Validation accepted | ms/row | Peak Vulkan GB |
|---|---:|---:|---:|---:|---:|---:|
| Unsloth original | 5113.1 | 71.10% | 1233/1785 (69.08%) | 411/553 (74.32%) | 5.589 | 4.198 |
| Unsloth shared | 5113.1 | 71.40% | 1237/1782 (69.42%) | 409/556 (73.56%) | 2.769 | 2.604 |
| IQ2_XXS 920M | 919.2 | 70.67% | 1224/1794 (68.23%) | 406/557 (72.89%) | 2.279 | 1.651 |
| IQ2_XXS 800M | 796.5 | 71.20% | 1234/1784 (69.17%) | 412/551 (74.77%) | 2.251 | 1.528 |
| IQ2_XXS 500M | 497.7 | 69.47% | 1219/1798 (67.80%) | 408/555 (73.51%) | 2.309 | 1.230 |
| IQ2_XXS 400M | 393.9 | 68.47% | 1208/1808 (66.81%) | 397/564 (70.39%) | 2.259 | 1.126 |
| IQ2_XXS 350M | 342.0 | 67.71% | 1203/1814 (66.32%) | 401/561 (71.48%) | 2.261 | 1.074 |
| IQ2_XXS 300M | 290.1 | 66.71% | 1185/1831 (64.72%) | 397/565 (70.27%) | 2.249 | 1.022 |

These are short, greedy sequences with native E4M3FN K/V and index
storage. The sample does not establish a quality advantage for differences
of a few accepted tokens. Timing is one run per file. The reference MXFP4
kernel prioritizes matching the source values. All IQ2 runs use
the BC-250 integer dot kernels with quantized activations.

Refitting DOWN after pruning raised development acceptance from 63.98%
to 65.19% at 400M and from 61.15% to 62.24% at 300M. Switching the
refitted 300M shared UP projection to Q8_0 added 6.3 MB with no change
in accepted proposal count, so it remains Q4_K.

Replay plans Vulkan allocations using the draft's tensor sizes. The
peaks include the vocabulary projection, scratch buffers and full draft
cache. The 500M and smaller heads were timed and measured together.
The larger heads retain the original timings with peak allocations
remeasured on 80 rows.

### NemoChonk resident capacity

The BC-250 pair used the Unsloth UD-IQ2_XXS model, 64-row prefill
chunks and native FP8 K, V and index rows. MTP used the 350M head
and `--mtp-draft 8` on the coordinator. Each timing used 8,192
story tokens and 64 greedy output tokens. All generated IDs and full
pre-decode logit dumps matched. Both MTP splits accepted 54 of 57
in-block proposals and reused six prefixes across calls.

| Resident layers | Prefill tok/s | Decode tok/s | Coordinator KV rows | Worker KV rows |
| --- | ---: | ---: | ---: | ---: |
| 19/21 plain, paged | 288.74 | 46.62 | 262,144 | 262,144 |
| 19/21 MTP, flat | 288.25 | 80.01 | 147,456 | 262,144 |
| 19/21 MTP, paged | 288.93 | 80.15 | 163,840 | 262,144 |
| 18/22 MTP, paged | 282.49 | 74.88 | 262,144 | 262,144 |

After timing, a temporary probe extended each live stage to successive
16,384-row boundaries, writing every new page. The table shows the last
successful allocation with the engine's 512 MiB reserve. Capacity depends
on desktop activity. Rates above are for the measured prompt length.
In another 18/22 MTP run, a test harness allocated and wrote all
262,144 rows on both boards **before** timing the same 8,192-token
prompt. With all nine buffers resident it measured 283.06 tok/s
prefill and 76.60 tok/s decode, with identical prompt logits and 64
output IDs. Immediately after allocation, the coordinator reported
1,063 MiB available and the worker 553 MiB. The worker had little
margin for other applications. A separate Vulkan test checks index
selection and value gathering at the last position using a synthetic
cache. Throughput on a 262,144-token prompt was not measured.

The last decode in a NemoChonk benchmark needs no snapshot because
there is no following prefix to restore. Its CSV row reports zero
snapshot bytes. Earlier steps in a sweep still save and restore state.

### NemoChonk live MTP

The Vulkan test first compares the draft's FP8 cache after batched
prefill and scalar replay, including index keys and scales. It generates
48 ordinary greedy tokens, resets the session and repeats with speculation.
It compares all token IDs and all 262,144 FP32 logits byte for byte at
each block end. Both acceptance and rejection must occur. The SSD test
uses a low confidence threshold to exercise rejections. The resident
test also checks prefix reuse across blocks and stops at the token limit.
The first accepted pair exercises one-token rewind, regeneration, a disk
checkpoint, a divergent token and native restore. The remaining blocks
check continuation against ordinary decode. Use `Q36_NC_TEST_EXPERTS=N`
to cap the test's SSD expert count without reducing the context.

The model-free Vulkan tests compare two, four, six and eight causal index
queries against scalar scores. They also check the shared value gather,
a simulated arena allocation failure and KV growth. For kernel comparisons
set one of `Q36_NC_SINGLE_VALUE`, `Q36_NC_SINGLE_INDEX`, `Q36_NC_SINGLE_MIX`
or `Q36_NC_SINGLE_ROUTER` to 1. Unset the variable to restore automatic
dispatch.

On one BC-250 a 3,072-token story prefill and 96 greedy MTP tokens used
the 350M head, a margin of 3, 4,713 permanent SSD expert slots and a
262,144-token context. The comparison used the same build with the
previous two-query indexer and single-row dispatches as the baseline.
The run order was baseline, tiled, tiled, baseline.

| Dispatch | Prefill tok/s | MTP decode tok/s |
| --- | ---: | ---: |
| Previous | 91.08, 91.51 | 13.54, 13.38 |
| Tiled | 91.52, 91.32 | 13.72, 13.88 |

All four runs matched the complete frontier logits and 96 token IDs.
Each accepted 44 proposals and skipped eight. The prefill difference
was smaller than the variation between baseline runs.

The resident 19/21 pair used the same dispatch comparison with MTP off,
8,192 prompt tokens, 64 greedy tokens and a 262,144-token context. The
four runs matched all prompt logits and generated IDs. The order of the
two dispatches reversed in the second comparison.

| Dispatch | Prefill tok/s | Plain decode tok/s |
| --- | ---: | ---: |
| Previous | 282.44, 273.78 | 44.71, 44.47 |
| Tiled | 277.43, 279.44 | 44.66, 44.72 |

Neither dual-board rate showed a repeatable improvement. In a separate
MTP growth run with native checkpoint restore and one-token rewind, the
coordinator reached 792 MiB available. The worker's peak Vulkan allocation
was 12.41 GiB. Keep a RAM monitor active when testing on a desktop.

```sh
make tests/test_nemochonk_vk q36-bench
base=gguf/NemoChonk-Nano-95B-A7B-Preview
target=$base-UD-IQ2_XXS.gguf
head=$base-MTP-IQ2_XXS-350M.gguf
Q36_MTP_PROFILE=1 ./tests/test_nemochonk_vk "$target" "$head"
# With a resident worker already running, use the coordinator's address.
Q36_MTP_PROFILE=1 ./tests/test_nemochonk_vk "$target" "$head" 192.168.1.10 9911
```

The default test prefix is 19 layers. For the 18/22 split, start the
worker with `--layers 18:output` and set `Q36_NC_TEST_PREFIX=18` on the
coordinator. Set `Q36_NC_TEST_GROW=1` for a 4,088-token prompt.
Ordinary decode then crosses the initial 4,096-row boundary. Speculative
replay uses the enlarged buffers and checks token IDs and full logits
against the ordinary run.

On the BC-250 pair, the growth test passed all 48 IDs and every block's
logits. The worker's live Vulkan allocation grew by 30.94 MiB, the size
of 12,288 additional FP8 rows in four layers. The single-board run with
the default SSD cache held 4,713 experts and passed the same checks on
the short prompt. Both used the 350M head and a 262,144-token limit.

The minimum available RAM sampled on the local board was 838 MiB in
the growth test and 942 MiB in the SSD test. These are observations
from individual runs. An external monitor was configured to stop the
local process below 768 MiB, independently of the engine's 512 MiB reserve.
Neither run reached that threshold. A separate model-free test grew
both stage layouts through all 16 steps to 262,144 rows.

For throughput comparisons, use the same arguments with and without the
last line. For the [resident pair](DISTRIBUTED.md#nemochonk-nano-95b-a7b),
replace `--ssd-streaming` with
`--role coordinator --layers 0:18 --listen 192.168.1.10 9911`
and use `--mtp-draft 8` on the coordinator.

```sh
Q36_VK_MEMORY_REPORT=1 Q36_MTP_PROFILE=1 ./q36-bench --vulkan -t 12 \
  -m "$target" --ssd-streaming --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2049 --ctx-max 2049 --ctx-alloc 262144 --gen-tokens 128 \
  --mtp "$head" --mtp-draft 2 --mtp-margin 3
```

The initial BC-250 runs used 64-token resident batches, the 342 MB head
and native E4M3FN caches.
All configurations matched the 128 generated IDs and full-logit checksums
at shared positions. Peak Vulkan allocations exclude host memory and
mapped files. The coordinator is listed first. Timings include token
and logit tracing and exclude startup. SSD rates span two runs per
configuration. The resident figures use one run per configuration.

| Setup | Prefill tok/s | Decode tok/s | Accepted / verified guesses | Peak GiB |
|---|---:|---:|---:|---:|
| SSD plain | 85.09–85.97 | 10.96–11.18 | — | 12.27 |
| SSD MTP | 83.26–85.18 | 12.09–12.47 | 52/54 | 12.27 |
| Resident 19/21 plain | 272.90 | 45.27 | — | 12.82 / 13.00 |
| Resident 19/21 MTP | 264.07 | 70.62 | 99/117 | 13.32 / 13.00 |

SSD skipped 21 low-confidence guesses on this prompt. The 52/54
acceptance rate counts only verified guesses. The dual run attempted
one guess per worker step until a rejection or the block limit.
These prompt-specific rates differ from the 28-prompt replay average.
On the shorter 65-token prefix with 96 generated tokens, SSD decode
went from 10.48 to 10.91 tok/s. Only 20 of 23 verified guesses were
accepted and 53 were skipped. Treat small differences as indicative.

The coordinator had about 200 MiB of available system memory at the
low point of the dual MTP run. Check available memory before starting
other workloads at this context size.

#### Batched draft prefill and recurrent state banks

The same traced story benchmark after the changes gave the following
results. The SSD runs verified 52 of 54 guesses successfully. Both
resident runs accepted 99 of 117 in-block guesses and reused eight
prefixes across block boundaries. Every token and the full-logit hashes
at block ends matched ordinary decode. The 28-prompt replay produced
the same 3,007 predictions and 1,203 accepts in 1,814 attempts.

| Setup | Prefill tok/s | Decode tok/s | Peak GiB |
|---|---:|---:|---:|
| SSD MTP, two runs | 84.26–85.81 | 12.86–13.66 | 12.49 |
| Resident 19/21 MTP, 64 rows | 271.20 | 76.19 | 13.32 / 13.00 |
| Resident 19/21 MTP, 96 rows | 251.13 | 75.68 | 13.32 / 13.01 |
| Resident 19/21 plain, 96 rows | 278.03 | 42.65 | 12.83 / 13.01 |

SSD demand reads during story decode fell from 3,249 to 2,966.
The prediction buffer now counts toward Vulkan usage during both
phases. On the 65-token prefix, decode reached 11.55 tok/s. Switching
to `tests/long_context_security_prompt.txt` at 2,049 tokens gave
14.55 before and 14.63 tok/s after. The difference on that prompt
is small enough to be run-to-run variation.

An isolated replay alternated the old and batched input projection
on the same 2,048 token and hidden-state pairs. Median draft cache
construction time over four warm runs fell from 160.5 to 67.8 ms.
Every cache byte matched. End-to-end prefill also depends on the
worker. On one loaded pair, two 96-row passes averaged 280.2 tok/s
with draft catch-up and 285.4 without. These passes alternated on
the same allocation. First-run timings above include pipeline setup.

With the final worker and stock `q36-bench --warmup`, the 64-row
resident pair measured 308.34 prefill and 76.92 decode tok/s with
MTP, versus 310.48 and 46.52 with plain decode. At 96 rows MTP
measured 285.01 and 77.18 tok/s. The default stays at 64. These are
single runs and include no full-logit tracing. Available system memory
on the coordinator dropped to about 215 MiB in the warm 64-row MTP run.

To exercise the warm SSD cache, add `--warmup` to the story command.
It prefills the prompt and generates eight tokens before starting
the measurement. With all 4,713 permanent slots in use, recycling
one bank at a time raised repeated prefill from 97.18 to 122.35 tok/s
and subsequent decode from 8.01 to 12.73 tok/s in single runs. Total
demand reads including warm-up fell from 19,741 to 16,991. All 128
measured tokens and 76 block-end logit hashes matched plain decode.

#### Expert retention and sparse attention

These comparisons use the same UD-IQ2_XXS weights and 342 MB head as
above. The baseline is `d0e9193`. Both versions allocated 262,144 tokens,
used E4M3FN for K, V and index keys and traced generated IDs and hashes
of all 262,144 FP32 logits at each block end. Rates exclude loading.

On the 19/21 resident pair, use the story command above with
`--ctx-start 8193 --ctx-max 8193 --gen-tokens 96`, 64-row chunks and
`--mtp-draft 8 --mtp-margin 0` for MTP. Plain decode matched the 96
baseline IDs and hashes. Both MTP runs produced the same IDs, matched
the 14 block-end hashes and accepted 82 of 85 proposals. This high
acceptance is specific to the continuation.

| Resident pair | Prefill tok/s before → after | Decode tok/s before → after | Peak GiB, both runs |
|---|---:|---:|---:|
| Plain | 272.18 → 279.17 | 44.63 → 45.93 | 12.82 / 13.00 |
| MTP | 272.80 → 285.14 | 79.50 → 82.05 | 13.32 / 13.00 |

These are individual first passes. Peak allocations are Vulkan totals,
coordinator first. Free system memory is tight with both models loaded.
The minimum sampled `MemAvailable` on the coordinator was 178 MiB with MTP.

The single-board SSD runs used 2,049 prompt tokens and 128 generated
tokens with a cold expert cache. The second prompt was
`tests/long_context_security_prompt.txt`. Reduce the final `reads`
counter by the initial prefill's `demand` to count decode reads. Both
plain and MTP matched all generated IDs and block-end hashes on both
prompts. The story accepted 52 of 54 proposals and the second prompt
accepted 37 of 37 with the SSD confidence gate.

| SSD run | Prefill tok/s before → after | Decode tok/s before → after | Decode reads before → after |
|---|---:|---:|---:|
| Story, plain | 85.97 → 84.45 | 11.18 → 12.87 | 3,327 → 2,585 |
| Story, MTP (two runs) | 84.26–85.81 → 84.12–84.75 | 12.86–13.66 → 12.40–13.40 | 2,966 → 2,966 |
| Security, plain | 83.83 → 85.55 | 15.04 → 17.74 | 2,302 → 1,680 |
| Security, MTP | 84.47 → 81.38 | 14.63 → 18.32 | 2,388 → 1,865 |

SSD prefill and story MTP decode showed no consistent gain. Plain
decode borrowed 410 slots. Its Vulkan peak rose from 12.27 to
12.50 GiB because the prediction buffer moved from ordinary host
memory to a host-visible Vulkan allocation. The MTP peak stayed at
12.49 GiB. The last 256 prompt rows shared an average of 2.16 experts
with their preceding rows on the story and 3.72 on the security prompt.
This selected aging intervals of 32 and eight batches respectively.

The 2,049-token story prefill had 573,720 routes across 28 layers and 10,552
distinct layer/expert pairs. In a traced run, 1,612 of 1,619 predictions
were useful. They covered 58.85% of routes and 15.28% of distinct
loads. The 98.44% hit rate includes reuse within the batch. To measure
the upper bound, count each expert's exact routes per layer, discard the
first layer and sum the 128 largest counts per remaining layer. Even
with all predictions correct and timely, that covers 82.53% of routes
on this prompt. Sampling contiguous groups of eight rows and increasing
staging to 192 slots covered 14.54% of loads and cost 117 MiB more.

Splitting small demand reads into two or four pieces gave no consistent
gain. Predicting two experts per layer during SSD decode added 536
speculative reads for 375 hits and ran at 12.32 tok/s on the story.
One prediction ran at 12.74 tok/s. The default still uses exact routes
during decode and predicts only during prefill.

Alternating the old and new shaders on each board gave these median
times. The index and selection tests used one query at 131,072 keys.
The IQ2_XXS test used single-token DOWN groups with real expert weights.
All output bytes matched.

| Kernel | Coordinator µs before → after | Worker µs before → after |
|---|---:|---:|
| Sparse index | 354.90 → 293.74 | 488.65 → 399.25 |
| Select 2,048 keys | 603.98 → 498.15 | 499.00 → 416.28 |
| IQ2_XXS DOWN per route | 4.17 → 3.61 | 4.80 → 4.32 |

Alternate Q4_K and Q5_K panel layouts and row counts gave mixed results
across the boards. Deferring the resident MTP prefix readback and varying
the submission limit also gave no repeatable gain. With a 65-token
prefix, 96 generated tokens and a limit of 32, warm runs reached
69.38–69.57 tok/s with immediate readback and 69.25–69.53 with deferred
readback. Both paths matched all 96 IDs and 50 block-end checksums.

#### Retaining experts in unused context memory

Compare the story command above with and without `Q36_NC_TAIL=0`.
Keep `--ctx-alloc 262144` on both runs. For a prompt spanning multiple
chunks, subtract the sum of all prompt batches' `demand` counters from
the final `reads`. Exclude two-row verification batches from the sum.

On one BC-250 the 2,049-token story prompt left room for 712 additional
experts. These are individual runs against `92c941b`, with 128 greedy
tokens, 12 threads, 4,096-row prefill chunks and the 342 MB draft head
at margin 3 for MTP. Both modes matched the baseline token IDs and all
262,144 FP32 logits at each recorded endpoint, including prefill.

| SSD mode | Decode loads before → after | Prefill tok/s before → after | Decode tok/s before → after | Peak GiB, both runs |
|---|---:|---:|---:|---:|
| Plain | 2,585 → 1,889 | 82.49 → 83.08 | 12.60 → 16.07 | 12.50 |
| MTP | 2,966 → 2,213 | 83.34 → 83.51 | 13.35 → 16.86 | 12.49 |

With `--ctx-start 5760 --ctx-max 5760 --gen-tokens 96`, prefill used
4,096 and 1,664 rows. Decode passed the 5,809th position, where a new
FP8 row overlaps the next set of temporary slots. The 96 token IDs and
51 logit vectors matched the original MTP run byte for byte. Decode
loads fell from 4,168 to 3,708 and throughput rose from 7.83 to 8.82
tok/s. Peak allocation was 12.49 GiB in both runs.

The resident 19/21 pair bypasses this cache. With the same weights and
context, both builds matched all token IDs and every recorded logit
on the 8,193-token and 2,049-token prompts. On the shorter prompt the
resident pair also matched single-board SSD decode. Neither board
allocated an SSD expert cache.

The following rates use total tokens divided by total time across four
passes per build, two in each build order, on 8,193 input and 96 output
tokens. The benchmark captured logits on the first pass of each process.
The MTP runs used `--mtp-draft 8 --mtp-margin 0`. MTP decode varied
from 69.08 to 81.71 tok/s before and 65.46 to 79.08 after, with system
paging during both builds.

| Resident mode | Prefill tok/s before → after | Decode tok/s before → after | Peak GiB, coordinator / worker |
|---|---:|---:|---:|
| Plain | 274.45 → 272.37 | 45.71 → 45.46 | 12.82 / 13.00 |
| MTP | 256.32 → 258.30 | 76.81 → 71.77 | 13.32 / 13.00 |

To time a longer decode without writing logit traces, run the standard
`q36-bench` binary with the same resident MTP settings and
`--gen-tokens 1024`. In one run per build, prefill went from 278.69 to
279.90 tok/s and decode from 81.63 to 81.89 tok/s. Both accepted 861 of
917 proposals. The short-run slowdown did not repeat in this test.

### NemoChonk SSD comparisons

With the Unsloth UD-IQ2_XXS GGUF, a BC-250 ran the same story prompt
before and after packing borrowed expert slots by weight size and tuning
the Vulkan expert kernels. Both release builds used 12 threads, automatic
SSD sizing, 262,144 context positions and FP8 E4M3 K, V and index rows.
MTP used the 350M head with draft length 2 and margin 3. Each row is a
single paired run. Compare within rows because the prompt lengths differ.

| Prompt / generated tokens | Decode expert loads | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: |
| 2,049 / 160 plain | 2,392 → 2,234 | 66.40 → 66.94 | 13.85 → 14.39 |
| 3,072 / 192 MTP | 3,043 → 2,822 | 91.02 → 90.65 | 14.89 → 15.51 |

All generated IDs and complete pre-decode logit dumps matched within
each pair. Both MTP runs accepted 89 drafts. For these single-batch
prompts, subtract prefill `demand` from shutdown `reads` in
`Q36_SSD_PROFILE=1` output to count decode loads. One expert load
covers both UP and DOWN. Including prefill and prediction, requested
expert data fell from 21.04 to 20.80 GB for plain decode and from 23.02
to 22.69 GB with MTP. Prefill throughput was within 1% either way.

A separate BC-250 profile with 2,048 story tokens, eight generated
tokens and a fixed 2,048-expert cache disabled borrowing to isolate
the kernels. With `Q36_VK_PROF_KERNEL=1`, expert projections used
57,690,560 workgroups instead of 61,402,240 and took 3,358 ms
instead of 3,384 ms. This fixed cache is for the profile only.

Run the switches sequentially on one BC-250 with the Unsloth UD-IQ2_XXS GGUF.

```sh
python3 tests/test_nemochonk_ssd.py "$model"
```

These runs used 12 threads, 128 input tokens from
`tests/long_context_story_prompt.txt`, a 256-token context and 16 greedy
decode steps. All 262,144 prompt logits matched across configurations.
The scheduler accounted for all 40,320 expert routes in each run.
The table counts logical expert bytes, including speculation. All rows
use the same executable and weights. Filesystem cache state can affect
timings. The rates exclude startup.

| Change from automatic settings | Prefill tok/s | Decode tok/s | Expert GB |
| --- | ---: | ---: | ---: |
| Automatic, 6,217 slots | 8.74 | 12.59 | 11.100 |
| Limit the cache to 1,024 slots | 9.02 | 3.25 | 13.960 |
| Delay reads until after mixer, `Q36_NC_EARLY=0` | 8.62 | 14.56 | 11.102 |
| Disable prediction, `Q36_SSD_ROUTE_PREFETCH=0` | 8.61 | 15.15 | 11.091 |
| Serial reads without prediction, `Q36_NC_ASYNC=0` | 5.32 | 11.88 | 11.091 |
| Defer resident experts, `Q36_NC_RESIDENT=0` | 8.90 | 14.02 | 11.101 |
| Wait for DOWN before UP, `Q36_NC_UP=0` | 8.82 | 15.19 | 11.100 |
| Buffered reads, `Q36_NC_DIRECT=0` | 6.71 | 11.61 | 11.098 |
| Evict by age, `Q36_NC_FREQ=0` | 8.84 | 9.64 | 11.347 |
| Single-row prefill, `--prefill-chunk 1` | 6.35 | 14.08 | 11.196 |
| Repeat automatic | 8.81 | 12.82 | 11.100 |

Peak Vulkan allocation rose from 4.40 GiB with 1,024 slots to 12.27 GiB
with automatic sizing. Evictions fell from 2,540 to 271. The first
automatic run ended with 6,059 occupied slots and used 602 of 607
predictions. All 13,696 matrix reads used direct I/O. Compare serial
reads with the no-prediction run to isolate concurrency. The effects of
early resident execution and UP overlap were small on this short prompt.

### NemoChonk long prefill

The same story with 2,049 input tokens and 64 greedy decode steps
crosses the 2,048-key sparse selection threshold. Peak allocations
below are Vulkan device allocations on each board, coordinator first.
They exclude host buffers and file-backed pages. Rates exclude model
loading. Each SSD run starts with an empty expert cache.

The full-context comparison allocates 262,144 tokens on every board.
Both resident stages keep their weights in memory and use 64-token
chunks with three in flight. The faster board always runs layers
0 through 18. The single board uses a 4,096-token prefill limit and
5,051 expert slots.

| BC-250 setup | Prefill tok/s | Decode tok/s | Peak GiB |
| --- | ---: | ---: | ---: |
| SSD before grouping | 81.53 | 11.63 | 12.27 |
| SSD with grouped experts and parallel Q8_0 blocks | 81.24 | 12.21 | 12.27 |
| SSD with batched sparse attention and recent route weighting | 81.41 | 12.98 | 12.27 |
| SSD with paired Q4_K and Q5_K projections | 82.55 | 13.42 | 12.27 |
| SSD with up to six routes per expert group | 83.66 | 12.19 | 12.27 |
| SSD with eight-lane grouped UP | 83.15 | 11.84 | 12.27 |
| SSD with 16 output rows per Q4_K and Q5_K workgroup | 83.37 | 12.38 | 12.27 |
| SSD with shared IQ2 sign masks and eight-lane UP for all routes | 86.15 | 12.36 | 12.27 |
| SSD with exact FP32 partial sums and tiled Q8_0 | 85.80 | 13.13 | 12.27 |
| SSD with 16- and 32-row projections and one token per output lane | 85.83 | 11.55 | 12.27 |
| Resident 19/21 before grouping | 151.11 | 38.60 | 12.82 and 13.00 |
| Resident 19/21 with grouped experts and parallel Q8_0 blocks, run 1 | 182.70 | 39.10 | 12.82 and 13.00 |
| Same resident pair, run 2 | 183.66 | 42.23 | 12.82 and 13.00 |
| Resident 19/21 with batched sparse attention | 185.62 | 41.88 | 12.82 and 13.00 |
| Resident 19/21 with shared IQ2_XS and IQ2_S decoding and GPU routing | 194.48 | 46.44 | 12.82 and 13.00 |
| Same resident pair with 64 routes per dispatch | 188.33 | 46.24 | 12.82 and 13.00 |
| Same resident pair with paired Q4_K and Q5_K projections | 223.39 | 45.45 | 12.82 and 13.00 |
| Same resident pair with up to six routes per expert group | 239.53 | 46.82 | 12.82 and 13.00 |
| Same resident pair with eight-lane grouped UP and up to 190 routes per dispatch | 254.35 | 47.04 | 12.82 and 13.00 |
| Same resident pair with 16 output rows per Q4_K and Q5_K workgroup | 262.96 | 46.90 | 12.82 and 13.00 |
| Same resident pair with shared IQ2 sign masks and eight-lane UP for all routes | 263.41 | 47.94 | 12.82 and 13.00 |
| Same resident pair with exact FP32 partial sums and tiled Q8_0 | 254.99 | 49.28 | 12.82 and 13.00 |
| Same resident pair with 16- and 32-row projections and one token per output lane | 264.73 | 49.04 | 12.82 and 13.00 |

Separate capture runs compared all 262,144 prompt logits, 64 generated
IDs and 16,777,216 decode logits against the original Vulkan output.
Both the resident pair and the single-board SSD path matched bit for bit.
The timing runs above exclude the extra writes for recording decode logits.
Before the paired projections, capture measured 195.27 prefill and
44.79 decode tok/s on the pair, and 80.38 and 13.18 on one board.
With the paired projections, capture measured 233.28 and 44.14 on the
pair, and 84.93 and 11.97 on one board. With the larger expert
groups, capture measured 217.00 and 45.32 on the pair, and 84.62
and 12.03 on one board. With eight-lane grouped UP, capture measured
233.21 and 45.85 on the pair, and 82.95 and 12.53 on one board.
With 16-row projections, capture measured 261.90 and 45.19 on the
pair, and 83.01 and 12.55 on one board. With shared IQ2 sign masks,
capture measured 258.55 and 47.57 on the pair, and 85.06 and 12.14
on one board. With exact FP32 partial sums and tiled Q8_0, capture
measured 282.59 and 47.83 on the pair, and 84.70 and 12.37 on one
board. With the new paired reduction, capture measured 274.93 and
48.08 on the pair, and 82.29 and 12.44 on one board. Both captures
again matched bit for bit.

Six consecutive runs in one resident session with the paired projections
gave a median of 242.05 prefill and 45.86 decode tok/s. Prefill ranged
from 230.36 to 251.97 and decode from 44.60 to 46.80. Each run started
at position zero, processed all 2,049 prompt tokens and matched the
saved prompt logits. The first run included pipeline setup. The five
repeats reused the connection and the resident weights.

Repeating that test with up to six routes sharing an expert and
wider row tiles gave a median of 256.17 prefill and 46.70 decode
tok/s. The ranges were 242.22–260.85 and 45.26–47.18. All six
prompt distributions matched. The prefill median rose 5.8%.
The decode ranges overlap. The lowest available memory samples
were 479 MiB on the coordinator and 1,491 MiB on the worker.

With eight-lane grouped UP and up to 190 routes per dispatch, the
six-run median reached 270.51 prefill and 46.95 decode tok/s. Prefill
ranged from 254.15 to 276.54 and decode from 45.21 to 47.50. All
six prompt distributions matched. This raised median prefill by 5.6%.
The lowest available memory samples were 539 MiB on the coordinator
and 1,501 MiB on the worker.

Using 16 output rows per Q4_K and Q5_K workgroup raised median
prefill another 4.8% to 283.39 tok/s. Median decode was 46.89 tok/s.
The six runs ranged from 257.48 to 288.67 prefill and 45.47 to
47.21 decode tok/s. All six prompt distributions matched. The lowest
available memory samples were 636 MiB and 1,510 MiB respectively on
the coordinator and worker.

With shared IQ2 sign masks and eight-lane UP for all routes, the
six-run median was 278.31 prefill and 46.97 decode tok/s. All six
prompt distributions matched. Prefill ranged from 264.84 to 296.18
and decode from 44.86 to 49.05. The prefill median fell 1.8% across
sessions despite the lower expert GPU time.

To compare the kernels under the same conditions, both boards kept
their weights loaded and switched expert kernels together. Each
kernel ran one warm-up followed by six measured 2,049-token prompts
with 64 decode steps each. The previous kernel ran first in three
pairs and second in three. All 14 prompt distributions matched.
The new kernel was faster in five of six pairs for both phases.
Rates below divide total tokens by total time, excluding warm-ups.

| Phase | Previous tok/s | New tok/s | Change |
| --- | ---: | ---: | ---: |
| Prefill | 240.82 | 246.42 | +2.3% |
| Decode | 42.79 | 44.26 | +3.4% |

With exact FP32 partial sums and tiled Q8_0, the six-run median was
282.71 prefill and 46.99 decode tok/s. The ranges were 269.78–302.37
and 46.85–48.84 respectively. All six prompt distributions matched.
In a separate session both stages switched between the previous and
new projection shaders using the same paired test as above. The new
shader was faster in five of six prefill pairs and all six decode
pairs. All 14 prompt distributions matched. Across the 384 measured
decode steps per shader, total worker wait fell from 5.15 to 5.01 s.

| Phase | Previous tok/s | New tok/s | Change |
| --- | ---: | ---: | ---: |
| Prefill | 252.36 | 257.34 | +2.0% |
| Decode | 44.33 | 45.37 | +2.4% |

With the new paired reduction, the six-run median was 285.62 prefill
and 47.29 decode tok/s. The ranges were 271.22–307.05 and 41.06–49.59.
In the separate alternating comparison against `487ff4f`, the new
shader won five of six prefill pairs. Dividing tokens by total time
gave 252.93 tok/s for the previous shader and 257.66 for the new one
(+1.9%). Decode split three wins each at 45.59 and 45.70 tok/s.
All six standalone and 14 alternating prompt distributions matched.

The grouped kernels reuse IQ2_XXS, IQ1_S, IQ2_XS and IQ2_S grids.
In a separate profile of 2,048 prompt tokens, the
worker spent 421 ms in IQ2_S DOWN, compared with 684 ms before sharing.
The worker has five such layers. Its other ten routed layers use IQ1_S
for DOWN. All 15 use IQ2_XXS for UP.

On the worker, a test with 640 routes and fixed activations compared
24 and 64 routes per dispatch using the same GGUF weights. Median
time for UP, activation and DOWN fell from 6.515 to 6.417 ms with
IQ1_S DOWN and from 6.428 to 6.324 ms with IQ2_S DOWN. All outputs
matched bit for bit. In eight alternating end-to-end trials, the four
64-route runs measured 203.72, 201.33, 185.37 and 177.43 prefill tok/s.
The four 24-route runs measured 187.87, 191.60, 181.15 and 178.49.
The variation between runs exceeds the isolated kernel gain. In the
profile with shared IQ2 grids, projections took 56.4% of worker GPU
time and routed expert products took 30.6%.

The paired projection kernel sign-extends Q8_K activations into pairs
of 16-bit integers. It keeps the original scales, block sums and
floating-point reduction order. With the worker's GGUF weights, all
eight Q4_K and Q5_K matrix shapes matched the previous kernel bit for
bit on both boards. Including packing, the worker's median time per
token fell from 51.57 to 27.10 microseconds for the 3,072 by 12,288
Q4_K projection and from 20.15 to 11.85 for the 3,072 by 4,608 Q5_K
projection. The smaller Q6_K matrices did not consistently benefit.

On the same 2,048-token prefill, the worker issued 24,064 Q4_K and
Q5_K projections in both profiles. GPU time for these projections
fell from 4,394 to 2,422 ms, plus 26 ms to pack the activations.
That saves 44.3% including packing. The paired kernel took 34.0% of
worker GPU time, the remaining K-quant and Q8_0 projections took
10.8%, and routed expert products took 38.4%. Single-token decode
uses the original projections and skips packing.

The next test kept the 64-route limit and compared the previous
groups of one, two and four with groups of one through six. On
640 fixed routes with mixed expert frequencies, eight timings per
variant used the worker's IQ2_XXS UP weights. Median UP, activation
and DOWN time fell from 6.798 to 6.101 ms for IQ1_S DOWN and from
6.618 to 5.992 ms for IQ2_S DOWN. All 491,520 output values matched
bit for bit. On the same 2,048-token profile, worker expert GPU time
fell from 2,736 to 2,552 ms in prefill and from 156 to 145 ms across
64 decode steps. The extra group sizes increased prefill dispatches
from 10,976 to 12,430. Expert products took 36.4% of worker prefill
GPU time and paired projections took 35.2%.

Four more single-board SSD runs used the previous, new, new and
previous builds in that order. The previous build measured 83.14
and 83.86 prefill tok/s, with 12.26 and 12.88 decode tok/s. The
new build measured 83.45 and 83.29 prefill tok/s, with 13.08 and
12.28 decode tok/s. All four runs matched the saved prompt logits
and missed 1,484 of 17,920 decode routes. Neither rate changed
consistently on SSD.

The next worker test varied the grouped UP kernel and the number
of routes per dispatch separately. It used the same 640 routes and
eight timings per configuration. Each entry is median time in ms
for UP, activation and DOWN. All 491,520 outputs matched bit for bit.

| DOWN format | 32 lanes, 64 routes | 8 lanes, 64 routes | 8 lanes, 190 routes |
| --- | ---: | ---: | ---: |
| IQ1_S | 6.100 | 5.394 | 5.357 |
| IQ2_S | 5.997 | 5.287 | 5.239 |

With one route, the original 32-lane UP was faster in that single-board
SSD test. With two to six routes per group, the eight-lane kernel
reduces each block separately and adds the three results in the
same order as the BC-250's 32-lane sum.
It preserves the positive zero contributed by the empty fourth block.

On the worker's 2,048-token prefill, the eight-lane kernel and larger
dispatches reduced UP and DOWN launches from 12,430 to 7,168. Expert
GPU time fell 16.6%, from 2,552 to 2,128 ms. Activation launches fell
from 6,215 to 3,584 for the same 4,915,200 blocks. Total worker GPU
time fell from 7,017 to 6,600 ms. Paired Q4_K and Q5_K projections
accounted for 37.5% and expert products for 32.2%. Single-token decode
used the same 1,920 expert launches as before.

The 16-row kernel shares the eight-token panel across two adjacent
weight tiles. Packing also combines adjacent 32-code sums into one
word. Q5_K combines the integer corrections before scaling. Q4_K
keeps four partial corrections through the final FP32 reduction.
All eight worker matrix shapes matched the eight-row kernel bit for
bit on both boards with five input patterns. The table gives median
microseconds per token on the worker, including packing, over nine
trials of 26 projections. Trial order alternated.

| Weight type | Inputs × outputs | 8 rows | 16 rows |
| --- | ---: | ---: | ---: |
| Q4_K | 3,072 × 9,216 | 30.83 | 26.47 |
| Q4_K | 3,072 × 12,288 | 27.40 | 24.97 |
| Q4_K | 12,288 × 3,072 | 31.63 | 23.61 |
| Q5_K | 1,536 × 3,072 | 4.78 | 4.01 |
| Q5_K | 3,072 × 3,072 | 8.69 | 6.99 |
| Q5_K | 3,072 × 4,096 | 11.02 | 9.75 |
| Q5_K | 3,072 × 4,608 | 11.78 | 9.85 |
| Q5_K | 4,096 × 3,072 | 11.45 | 9.02 |

In the 2,048-token worker profile, the same 24,064 launches issued
7,315,456 workgroups, down from 14,630,912. Projection time fell
17.3%, from 2,475 to 2,047 ms. The 15,360 panel packs took 27 ms
in both runs, giving a 17.1% saving including packing. Total worker
GPU time fell from 6,600 to 6,168 ms. Paired projections took 33.2%
of that time and expert products took 34.5%.

The next expert kernel reads IQ2 codes as halfwords and builds the
sign masks for both halves of each eight-weight grid together. It uses
eight lanes per UP row even for single routes. For batches of distinct
experts, each IQ1_S DOWN workgroup now computes three rows. The same
640-route test on the worker gave the following median times for UP,
activation and DOWN over eight trials per build. All 491,520 outputs
matched bit for bit in each trial.

| DOWN format | Previous ms | New ms | Time saved |
| --- | ---: | ---: | ---: |
| IQ1_S | 5.358 | 4.855 | 9.4% |
| IQ2_S | 5.239 | 4.600 | 12.2% |

On the worker's 2,048-token prefill, the same 7,168 expert launches
used 46,957,312 workgroups, down from 49,136,640. Expert GPU time fell
5.6%, from 2,127 to 2,007 ms. Total worker GPU time fell from 6,168
to 6,122 ms. Paired projections took 34.1% and expert products took
32.8%. During decode the 1,920 expert launches took 126 ms, down
13.7% from 146 ms. Total worker GPU time for decode went from 590
to 587 ms, with 47.8% spent in `nemochonk_mm.spv`.

The general projection kernel now uses FP32 multiply-add for bounded
integer sums. Q6_K combines two exact partial sums and subtracts the
zero-point correction in int32. Large Q8_0 projections share weights
across four tokens. Isolated comparisons with the previous shader
matched bit for bit on both boards across five activation patterns.
The decode test covered 16 coordinator and 17 worker matrix shapes.

With `Q36_VK_PROF_KERNEL=1` and `Q36_VK_PROF_SHAPE=1`, the worker
reported the following GPU times for 2,048 prefill and 64 decode tokens.
The 22,144 prefill dispatches issued 10,829,824 workgroups, down from
21,889,024. The paired eight-token Q4_K and Q5_K kernel was unchanged.

| Worker GPU time | Previous ms | New ms |
| --- | ---: | ---: |
| Q6_K prefill | 495.0 | 408.9 |
| 32-token Q8_0 prefill | 216.4 | 155.2 |
| All `nemochonk_mm.spv` prefill | 797.3 | 648.0 |
| All prefill kernels | 6,100.9 | 5,826.0 |
| Q4_K and Q5_K decode | 209.4 | 202.6 |
| All `nemochonk_mm.spv` decode | 267.3 | 262.1 |
| All decode kernels | 560.4 | 570.0 |

The paired projection kernel now reduces eight tokens in the same
4, 2, 1 lane order, keeping half the tokens after each step. Each lane
writes one token. Workgroups cover 32 rows for the 3,072-input Q4_K
matrices and 16 for the other shapes. With five input patterns, every
output bit matched the previous shader on all seven coordinator and
eight worker shapes. Including panel packing, the weighted sum of median
times fell from 1.141 to 1.072 ms per token on the worker and from
0.764 to 0.723 ms on the coordinator. Each median used nine trials
of 26 projections with alternating order.

On the worker's 2,048-token prefill, the same 24,064 paired launches
issued 5,865,472 workgroups, down from 7,315,456. Their GPU time
fell 4.4% from 2,026 to 1,938 ms. Panel packing took 27 ms. Total
worker GPU time fell from 5,826 to 5,811 ms. The paired kernel took
33.3% of that time and expert products took 34.2%. Single-token
decode does not use this kernel.

Three SSD timing runs with eight-lane grouped UP measured 83.15,
83.38 and 84.42 prefill tok/s and 11.84, 12.33 and 11.53 decode
tok/s. The previous build's three-run medians were 83.45 prefill
and 12.28 decode tok/s. The new medians were 83.38 and 11.84. The decode
median was lower despite the unchanged single-route layout. All
three runs matched the prompt logits and had 1,484 decode misses.

With 16-row paired projections the three SSD runs measured 83.37,
84.06 and 84.08 prefill tok/s and 12.38, 12.70 and 12.48 decode
tok/s. The prefill median rose 0.8% to 84.06, within the previous
range. The decode median was 12.48. Single-token decode skips this
kernel. All three prompt distributions matched and each run again
had 1,484 decode misses.

With the expert sign masks and eight-lane UP on every route, the
three SSD runs measured 86.15, 84.62 and 87.22 prefill tok/s and
12.36, 13.11 and 12.67 decode tok/s. The medians rose to 86.15
and 12.67. Each run matched the prompt logits and had 1,484 decode
misses with the same 5,051 slots.

With the updated projection kernel the three SSD runs measured
85.80, 85.77 and 86.67 prefill tok/s and 13.13, 12.42 and 12.78
decode tok/s. Both medians, 85.80 and 12.78, fell within the previous
ranges. The prompt logits and decode miss counts were unchanged.

With the new paired reduction, SSD prefill measured 85.83, 86.19 and
84.56 tok/s. Decode measured 11.55, 12.46 and 12.15 tok/s. To check
the lower decode median, four more runs started with empty expert
caches in previous, new, new, previous order. Total tokens divided
by elapsed time per phase gave 84.37 and 84.81 prefill tok/s, and
12.74 and 12.44 decode tok/s, for the previous and new shader
respectively. Each shader won one pair in each phase. All seven
prompt distributions matched and each run had 1,484 decode misses.

The narrow Q8_0 kernel computes four blocks in parallel and adds the
products in the same order as the single-row reference. In isolated
single-token tests on the coordinator, the 3,072-column alpha and beta
projections took 9.83 and 9.71 microseconds, down from 20.97 and 18.96.
The Q8_0 tensors in the GGUF and the FP8 cache format are unchanged.

The [19/21 split](DISTRIBUTED.md#nemochonk-nano-95b-a7b) minimizes
peak model weight size across all 39 layer boundaries without MTP. The faster board
used an ACE compute queue and ran the shorter prefix. The worker used
the graphics queue fallback. Across the two grouped timing runs, the
lowest samples of available system memory were 462 MiB on the coordinator
and 1,525 MiB on the worker. Both ran the same 2,049-token prompt.
This tests allocation and short-prompt inference. The time to process
a full 262,144-token prompt was not measured.

Before grouping, 48, 64 and 96 tokens per chunk gave 149.34,
151.11 and 150.54 prefill tokens/s respectively, with three chunks
in flight. Each run matched the 2,304-slot reference prompt logits.
The default remains 64.

After grouping, a second sweep tested larger chunks, four chunks in
flight, overlapping the mixer with routing on the CPU, and alternating
shared buffers for recurrent reductions. With 128-token local chunks
and 64-token transfers, prefill reached 163.53 tok/s. The unchanged
64-token configuration measured 190.38 at the start of this sweep
and 164.80 at the end. The fastest variant reached 194.27, a gain
smaller than the variation between baseline runs. All nine runs
matched the reference logits. Separate
Q4_K and Q5_K kernel tests tried different reduction groups, loop
orders and tile sizes. None consistently improved both boards.

On the single board with 5,051 expert slots, giving the last 256
rows of this prompt five times the weight in cache retention reduced
decode misses from 1,596 to 1,484 out of 17,920 requests. The change
affects cache priority. The exact router still chooses all ten experts.
The three timing runs with the new weights gave 81.05–82.23 prefill
and 11.86–12.03 decode tok/s including logit capture. Submitting DOWN
in groups of 32 gave 81.54–84.99 prefill tok/s but covered fewer
distinct loads with prediction. Adaptive prediction depth paired with
either sampled blocks of 32 rows or every row gave 79.13 and 79.41
prefill tok/s. The default retains the fixed prediction limit,
evenly spaced samples and the existing UP and DOWN schedule.

The 81.41 tok/s run used 1,756 of 1,767 speculative reads. That
is 99.38% precision and 16.64% coverage of the 10,552 distinct
loads. The predicted experts served 59.96% of routes. Including
563,168 repeated uses gives a 98.47% hit rate. The SSD served 24,094
direct reads with zero fallbacks, including the 64 decode steps.

Earlier measurements with 2,304 context slots gave 154.95 prefill
and 38.38 decode tokens/s on the resident pair, and 82.11 and 16.40
on one board with SSD streaming. That smaller KV allocation left room
for 991 extra expert slots. On that SSD run, 573,720 routes used
10,552 distinct layer/expert pairs. The router predicted 1,879 reads
and used 1,868 of them. The remaining 8,684 distinct experts were
demand reads. The
[ds4 hit rate](https://github.com/antirez/ds4/blob/f2593ef876c0bdbd4456b4fcf98004f261edec6b/docs/MISTRAL5.md#ssd-streaming-on-nano-and-flash)
was 98.49% including 563,168 repeated uses. Prediction precision was
99.41%. The predictions covered 17.70% of distinct loads and 61.52%
of all routes. The cache filled all 6,042 slots. Decode missed 1,011 of
17,920 requests. Total expert data including speculation and decode
was 18.78 GB. Prediction coverage varies with SSD and GPU timing.

The previous build measured 79.11 prefill and 13.99 decode tokens/s
with 1,239 decode misses on the same sequence. Redistributing slots
toward the first six routed layers reduced misses by 18.4%. In separate
trials with 96 and 192 speculative slots, prefill reached 80.58 and
82.31 tokens/s respectively. Reading every expert in the first routed
layer during the dense prefix raised the hit rate to 98.58% but dropped
prefill to 79.69 tokens/s. The default retains 128 speculative slots
and starts with exact routing.

The BC-250 processes recurrent updates and attention in groups of eight
tokens. A tile stops at the 2,048-key dense attention boundary. After
that boundary, each query selects its own 2,048 keys from its causal
prefix. The router and the ordered expert sum handle up to 32 tokens
per dispatch. On a 32-token prompt with four decode steps,
the FP32 router kernels went from 52.92 ms to 9.98 ms of GPU time.

#### Sparse prefill through 32K

The resident 19/21 pair used 262,144 context slots, 64-token chunks
and three chunks in flight. Each row adds one change to the preceding
build. Rates are in tokens per second for successive intervals of
one session per build, with 1K equal to 1,024 tokens. The first
interval includes pipeline startup and uses dense attention only.
All timings exclude weight loading.

| Change | 0–2K | 2–4K | 4–8K | 8–16K | 16–32K | All 32K | Decode 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 185.76 | 154.92 | 143.19 | 123.44 | 107.98 | 120.94 | — |
| Batched | 177.65 | 187.91 | 175.91 | 156.21 | 141.70 | 153.28 | — |
| Wider top-k | 188.40 | 188.15 | 174.65 | 157.08 | 144.62 | 155.56 | 33.91 |
| Shared IQ2 grids and GPU routing | 182.88 | 193.22 | 191.59 | 170.23 | 154.66 | 166.14 | 39.21 |
| 64 routes | 187.47 | 193.57 | 190.46 | 168.07 | 153.58 | 165.13 | 37.73 |
| Paired projections | 235.72 | 237.28 | 233.92 | 207.90 | 186.42 | 202.12 | 35.24 |
| Larger expert groups | 235.21 | 245.02 | 244.15 | 221.40 | 194.02 | 211.01 | 37.23 |
| 8-lane UP and 190 routes | 246.27 | 257.10 | 256.88 | 228.72 | 199.56 | 218.24 | 38.03 |
| 16-row paired projections | 253.80 | 269.54 | 269.00 | 240.98 | 211.63 | 230.26 | 39.37 |
| Shared IQ2 sign masks and eight-lane UP for all routes | 247.29 | 276.06 | 261.41 | 231.91 | 205.32 | 223.69 | 39.63 |
| Exact FP32 partial sums and tiled Q8_0 | 277.31 | 282.21 | 272.04 | 236.90 | 208.89 | 229.61 | 39.97 |
| 16- and 32-row projections, one token per output lane | 272.81 | 283.84 | 268.82 | 236.90 | 210.12 | 229.93 | 39.02 |

Paired projections cut prefill time from 198.43 to 162.12
seconds. Larger expert groups cut it to 155.29 seconds and eight-lane
UP with larger dispatches brought it to 150.14 seconds. The 16-row
kernel cut prefill to 142.31 seconds, a 5.5% increase in throughput.
The run with shared IQ2 sign masks took 146.49 seconds. During the
last 16K, local computation fell from 50.33 to 45.05 seconds and
worker wait rose from 26.79 to 34.43 seconds.
With the new projection kernel, prefill took 142.71 seconds. During
the last 16K, local computation took 47.30 seconds and worker wait
took 30.81 seconds. The lowest available memory samples were 445 MiB
on the coordinator and 1,484 MiB on the worker.
With the new paired reduction, prefill took 142.51 seconds. During
the last 16K, local computation took 45.46 seconds and worker wait
took 32.20 seconds. Available memory stayed above 586 MiB and
1,487 MiB respectively in the recorded samples.
These are individual runs. All 262,144 FP32 logits matched the
original Vulkan run at each of the five boundaries.
With paired projections and the earlier group sizes, one continuous
32,768-token prompt in the release benchmark
measured 202.51 prefill and 38.22 decode tok/s. All final prompt
logits matched again.

After the short alternating trials, the same resident session processed
the 32K prompt twice in 2,048-token intervals. Both stages switched
expert kernels together using the sequence `ABBA BAAB BAAB ABBA`,
where A used the previous kernel and B used the new sign masks and
eight-lane UP. The second pass swapped A and B. Each kernel saw every
interval once at the same context length. The new kernel was faster
in all 16 intervals. Summing times by kernel gave 161.37 seconds for
A and 157.71 for B, or 203.06 and 207.77 tok/s (+2.3%). All prompt
logits matched between the two passes at all 16 boundaries. Both
passes also matched the original five saved distributions.

Repeating this comparison for the general projection kernel gave
157.40 seconds for the previous shader and 154.48 for the new one,
or 208.18 and 212.12 tok/s (+1.9%). The new shader was faster in
all 16 intervals. Worker wait fell from 65.17 to 63.62 seconds.
The two passes produced identical logits at every boundary and
matched the five saved distributions.

With the new paired reduction, the previous shader took 158.25
seconds and the new one took 155.06, or 207.07 and 211.33 tok/s
(+2.1%). The new shader won 15 of 16 intervals. Worker wait fell
from 69.24 to 67.71 seconds. All 16 distributions were identical
between passes, including exact matches to the five saved references.

The BC-250 selector uses 1,024 threads per query and eight histograms
to spread out atomic updates for ties. Reusing attention scores for
index ranking saved 976,784 bytes of peak Vulkan allocation per board.
The eight queries share the buffer through 32K. Beyond that point
the engine processes as many prefixes at once as fit, down to one at
262,144. K, V and index keys retain the same E4M3 representation and
five FP32 scales per sparse layer per token.

To reproduce the run, start the [resident worker](DISTRIBUTED.md#nemochonk-nano-95b-a7b)
and use the coordinator's address for `host`. Use a fresh output directory
for each build and compare the five `frontier_*.logits.json` files.
For a separate decode measurement after 32K, set `--ctx-start 32768`
and `--gen-tokens 64`.

```sh
out=$(mktemp -d)
story=tests/long_context_story_prompt.txt
cat "$story" "$story" > "$out/long.txt"
./q36-bench --vulkan -t 12 -m "$model" --role coordinator --layers 0:18 \
  --listen "$host" 9911 --prompt-file "$out/long.txt" --ctx-alloc 262144 \
  --ctx-start 2048 --step-mul 2 --ctx-max 32768 --gen-tokens 0 \
  --dump-frontier-logits-dir "$out"
```

#### Earlier pipeline experiments

Both resident stages keep all their experts. Only the coordinator
reads input embeddings from disk. An earlier 16-step test varied the batch size
on both boards and the coordinator's window, holding the weights and
token sequence fixed. These measurements preceded the K-quant shader changes.

| Tokens per chunk | In flight | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 128 | 2 | 132.86 | 35.68 |
| 64 | 2 | 136.04 | 37.38 |
| 64 | 3 | 146.02 | 36.38 |
| 32 | 3 | 138.61 | 38.16 |

In a separate parity run, we recorded the token ID and 262,144 FP32
logits after each of 64 decode steps. Streamed Vulkan, both resident
orientations and the previous Vulkan build matched byte for byte across
all 64 IDs and 16,777,216 logits. The 19-layer coordinator and 21-layer
worker also reproduced the entire sequence with 262,144 slots allocated.
The table excludes the cost of recording those results.

To repeat the single-board run, set `model` as above and run

```sh
out=$(mktemp -d)
Q36_SSD_PROFILE=1 ./q36-bench -t 12 -m "$model" --vulkan --ssd-streaming \
  --prompt-file tests/long_context_story_prompt.txt --ctx-start 2049 \
  --ctx-max 2049 --ctx-alloc 2304 --gen-tokens 64 --dump-frontier-logits-dir "$out"
```

For the pair, start the worker with `--ctx 2304` and replace
`--ssd-streaming` with the [coordinator options](DISTRIBUTED.md#nemochonk-nano-95b-a7b).
To test the maximum allocation, change the worker's `--ctx` and the
coordinator's `--ctx-alloc` to `262144`, leaving the prompt length
unchanged. Set `Q36_VK_MEMORY_REPORT=1` on both processes. Use a
different output directory for each run and compare the `logits` arrays
in `frontier_002049.logits.json`. The two model paths can differ.

## Capability evaluation

`q36-eval` is a real-model integration benchmark, not a leaderboard runner.
Its 92 embedded questions are a regression subset: 25 GPQA Diamond, 25
curated SuperGPQA, 25 AIME 2025, and 17 COMPSEC cases. It loads the GGUF,
renders Qwen3.6 chat prompts, streams sampled tokens in a TUI, grades the final
answers, and prints prompt-token, generated-token, and pass/fail results.

```sh
./q36-eval --trace /tmp/q36-eval.txt
```

The default run uses a 16000-token generation budget and thinking mode. The
context is sized from the largest selected prompt plus that budget, up to the
model's 262144-token native context. Press `p` to pause, `q` to stop and print
the report, Up/Down to select a question, and Enter to queue it next. `--plain`
disables the TUI.

Use `--regrade-trace /path/to/trace.txt` to rerun the current answer extractor
and scorer on a saved trace without loading the model. A short deterministic
smoke run is:

```sh
./q36-eval --plain --questions 4 --tokens 2048 --temp 0
```

`q36-eval --suite hard-smoke` selects 12 harder cases; `--suite hard` selects all
50. The original 92 cases remain the default `core` suite. Use `--list-cases`,
`--validate-cases`, and `--source`, `--domain`, or `--case-id` to inspect or filter
cases. `--retry-incomplete` retries answers that hit their output limit.
[EVAL_DATA.md](../EVAL_DATA.md) records sources and licenses.

See [tests/REGRESSIONS.md](../tests/REGRESSIONS.md) for serial model and client checks.

## Reference vectors

`tests/test-vectors/qwen3.6-35b-a3b` contains committed short and long-context
continuation vectors captured from llama.cpp with the Qwen3.6 Q8_0 reference
GGUF. Checkpoint-scoped directories keep fixtures from different model
revisions separate. They are the default offline reference, so building and
testing Q36 does not require llama.cpp or GGML libraries.

The fixtures use greedy decoding, thinking disabled, and `top_logprobs=20`.
Private vectors are generated by the optional local llama.cpp capture tool and
compared by token bytes, so tokenizer/template or attention regressions show
up before they become long generation failures.

Run the tracked reference comparison with:

```sh
make test-reference
```

For a resident Vulkan cache comparison, run the same fixtures once with
the [model default](KV_CACHE.md#precision) and once with the previous
uniform Q8_0/Q4_0 layout. Leave the CPU reference at F16 in both runs.
For example, with `MUSE_MODEL` set to the Glimmer GGUF path, run

```sh
make q36_test
Q36_TEST_REQUIRE_BACKEND=1 ./q36_test --vulkan-cpu-parity --model "$MUSE_MODEL" --case short,muse_
Q36_TEST_REQUIRE_BACKEND=1 Q36_TEST_VK_CACHE_TYPE_K=q8_0 Q36_TEST_VK_CACHE_TYPE_V=q4_0 \
  ./q36_test --vulkan-cpu-parity --model "$MUSE_MODEL" --case short,muse_
```

The `test-muse-vulkan-parity` and `test-inkling-vulkan-parity` make targets
pin both sides to F16 unless overridden.

To replay the same Qwen3.6 vectors on Vulkan with Q8_0 keys and Q4_0 values, run

```sh
make q36_test
Q36_TEST_REQUIRE_BACKEND=1 Q36_TEST_CACHE_TYPE_K=q8_0 Q36_TEST_CACHE_TYPE_V=q4_0 \
  ./q36_test --model gguf/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf --gpu-logprob-vectors
```

Optional local capture and live llama.cpp comparisons are described in
[tests/REGRESSIONS.md](../tests/REGRESSIONS.md). They need a separate
llama.cpp build; normal builds and tracked fixtures do not.

Hosted official-model comparisons use OpenRouter and the native Q36 scorer;
see [quality scoring](../gguf-tools/quality-testing/README.md). The API key and
private response captures stay outside version control.

For kernel, KV cache and quantization changes, compare
[raw-text log perplexity](../gguf-tools/quality-testing/README.md#raw-text-regression)
alongside throughput. The local check uses pinned `q36.c` and `q36_agent.c`
samples through the normal prefill and single-token decode paths.
`make test-quality` exercises the scorer
and comparison logic without a model or network access.

## Investigating output

When a generation looks wrong, three small tools are usually enough to get
a first answer:

```sh
./q36 --dump-tokens -p "..."
./q36 --dump-logprobs /tmp/out.json --logprobs-top-k 20 --temp 0 -p "..."
./q36-server --trace /tmp/q36-trace.txt
```

- `--dump-tokens` tokenizes the `-p` or `--prompt-file` string exactly as
  written, recognizes Qwen protocol specials (`<|im_start|>`, `<|im_end|>`,
  `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tools>`,
  `</tools>`), and then exits before inference starts. Useful for confirming
  that a tool block tokenizes the way you expect: the closing marker
  `</tool_call>` is plain ASCII and splits as ordinary BPE tokens, not as a
  single special.
- `--dump-logprobs` stores a greedy continuation with the top local
  alternatives at each step, which helps separate sampling choices from
  logit/model issues.
- `q36-server --trace` writes the rendered prompts, cache decisions,
  generated text, and tool-parser events for a whole agent session.

## Offline tools

- [GGUF conversion and quantization](../gguf-tools/README.md).
- [Calibration corpus](../gguf-tools/imatrix/dataset/README.md).
- [Hosted quality comparisons](../gguf-tools/quality-testing/README.md).
- [Directional steering](../dir-steering/README.md).
- [Benchmark scripts and charts](../speed-bench/README.md).
