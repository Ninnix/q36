# Inference Across Machines

[README](../README.md) | [BC-250 setup](BC250.md) | [SSD streaming](SSD_STREAMING.md)

QuarkStar supports a two-machine layer pipeline over TCP. The coordinator
runs the first layers and vocabulary projection; the worker runs the remaining
layers and final normalization. Each machine keeps weights and KV state for
its own layers.

Use the same commit and model on both machines. Local model paths may differ.
The transport has no authentication or encryption: use a trusted network or
an encrypted tunnel.

## Prepare both machines

Follow the [BC-250 setup](BC250.md) on each board, then build and download
the same model from the repository root:

```sh
make vulkan-bc250
./download_model.sh q36-q4
```

Qwen3.6 Q4 and Qwen3.8 Flash Next are recommended for distributed inference
on two BC-250s. Both also work with SSD streaming on one board, at modest
speeds. Each board needs room for its weight slice, context, and scratch
buffers. The coordinator also holds the vocabulary projection.

Use the coordinator's reachable IP address or hostname. Any working TCP
network is sufficient; a dedicated cable and static subnet are unnecessary.
Allow the chosen TCP port through the coordinator's firewall from the worker.

## Start the pair

This example assigns 20 of Qwen3.6 Q4's 40 target layers to each board.
Replace `192.168.1.10` with the coordinator's address.

On the worker:

```sh
./q36 -m gguf/Qwen3.6-35B-A3B-IQ4XS-Q4K-Q8.gguf \
  --role worker --layers 20:output --coordinator 192.168.1.10 9911
```

On the coordinator:

```sh
./q36 -m gguf/Qwen3.6-35B-A3B-IQ4XS-Q4K-Q8.gguf \
  --role coordinator --layers 0:19 --listen 192.168.1.10 9911
```

Either process can start first; the worker retries until the coordinator is
ready. Keep both running. The coordinator opens the normal interactive chat.

Either board can listen. To connect in the other direction, use
`--listen HOST PORT` on the worker and `--worker HOST PORT` on the
coordinator. Use the worker's address for both. The coordinator still
runs the prefix and owns the session.

Layer ranges are inclusive. `20:output` includes the remaining target layers
and final normalization; the vocabulary projection stays on the coordinator.
The optional MTP block is separate from the 40 target layers. Choose adjacent
ranges that cover the model exactly once. An equal layer count is a starting
point, not a guarantee of equal memory use or execution time.

The coordinator can also be `q36-server`, `q36-agent`, `q36-bench`, or
`q36-eval`, using the same route options. Workers always run `q36`.
For the server, `--listen` is the pipeline socket; `--host` and `--port`
select the separate HTTP socket. Set the worker's `--ctx` at least as large
as the coordinator's session context.

## Vision

Use the normal Vulkan layer split and add the matching `--vision` argument
to the coordinator command. Both boards need a Quarkstar build with pipeline
vision support.

| Model | Coordinator argument |
|---|---|
| Qwen3.6-35B-A3B Q4 | `--vision gguf/Qwen3.6-35B-A3B-mmproj-F16.gguf` |
| Qwen3.8-27B dense Q6 | `--vision gguf/Qwen3.8-27B-mmproj-F16.gguf` |
| Qwen4-35B-A3B Q4 | `--vision gguf/Qwen4-35B-A3B-mmproj-F16.gguf` |
| NemoChonk Nano | `--vision gguf/NemoChonk-Nano-95B-A7B-Preview-mmproj-F16.gguf` |

The projector stays on the coordinator's disk. Encoding streams weights
through a reusable Vulkan buffer and releases it after each image. NemoChonk
uses its normal token positions and sends the same three residual streams
as text. Its optional MTP head can also draft on image turns. For the Qwen
models the worker receives FP32 activations and image-grid coordinates.
Qwen image turns use plain decode.

Use `/read photo.jpg What is in this image?` in the CLI or send an image to
the [server image API](SERVER.md#images). See [Vision](MODELS.md#vision) for
the projector download targets.

## Tuning and memory

Start with the default prefill sizes. `--dist-prefill-chunk N` caps the
transmitted chunk size; `--dist-prefill-window N` sets the number of chunks
in flight, from 1 to 64, with a default of 2. Each stage can use its own
`--prefill-chunk`. `--debug` reports the route, batch sizes, and timings.

Prefill can overlap the two stages. Plain generation remains serial: each
token must finish both stages before the next is sampled. Use a pipeline
primarily to fit larger models; decode gains depend on the split and network.
Activations use lossless FP32 transport.

Resident stages must fit their entire assigned slice. Adjust the split or
add `--ssd-streaming` to a stage whose weights and runtime buffers do not
fit. The two stages may use different residency modes.

## Distributed MTP

For models with an implemented MTP head, add `--mtp` to the coordinator
command. Both stages must use resident Vulkan. By default, the coordinator
owns the head and shares the target embeddings and output weights with it.
Qwen4 also supports running the head on the worker, as shown below.

Draft verification can overlap work on the two boards. Accepted tokens are
committed on both stages; rejected tails restore recurrent state. Speed
depends on draft acceptance and network latency. Compare against ordinary
decoding with the same prompt and context. See [speculative decoding](SPECULATIVE_DECODING.md).

## NemoChonk Nano 95B-A7B

Build the Vulkan binaries and run `./download_model.sh nemochonk` on
both boards. Use 19/21 for plain decode or the highest measured MTP
decode rate. With the 350M MTP head and a desktop on the coordinator,
18/22 gave more room for context on the [tested pair](TESTING.md#nemochonk-resident-capacity).
Replace the sample address with the coordinator's address on the
trusted link and start the worker first.

```sh
model=gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
./q36 --vulkan -m "$model" --ctx 262144 --role worker --layers 19:output \
  --coordinator 192.168.1.10 9911
```

On the coordinator run

```sh
model=gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
./q36 --vulkan -m "$model" --ctx 262144 --role coordinator --layers 0:18 \
  --listen 192.168.1.10 9911 --temp 0 -n 64 -p "What is the capital of Italy?"
```

Both boards keep all their transformer layers and experts resident.
To enable [Nano MTP](SPECULATIVE_DECODING.md#nemochonk-nano-on-the-bc-250),
add `--mtp "$head" --mtp-draft 8` on the coordinator alone and use the
updated worker binary. Deploy `vulkan/nemochonk.spv` and `vulkan/nemochonk_select.spv` with the executable on both boards.
For the long-context MTP split, change the coordinator to
`--layers 0:17` and the worker to `--layers 18:output`. Keep the same
`--ctx 262144` on both boards. Only a confirmed token's activations
reach the worker.
During MTP prefill the worker returns the normalized hidden rows for
draft cache construction. Both ends request a 4 MiB TCP send buffer
to queue these batches while the other board computes.

Omit `--ssd-streaming` on both boards. In the 19/21 example the
coordinator holds layers 0 through 18 and the vocabulary projection.
The worker holds layers 19 through 39 and final normalization. The coordinator reads token rows
from the mapped GGUF, saving a 432 MiB Q4_K embedding allocation.
Unsloth varies the expert quantization by layer. The 19/21 split places
12.15 GiB of weights on the coordinator and 12.33 GiB on the worker.
The table includes the 528 MiB output matrix on the coordinator and
excludes mapped input embeddings. All three cuts leave four sparse
attention layers on each board. Cuts farther from the middle increase
the larger stage's weight and context requirements.

| Prefix / suffix layers | Coordinator weights | Worker weights | Largest weight allocation |
| --- | ---: | ---: | ---: |
| 18 / 22 | 11.22 GiB | 13.26 GiB | 13.26 GiB |
| 19 / 21 | 12.15 GiB | 12.33 GiB | 12.33 GiB |
| 20 / 20 | 13.08 GiB | 11.40 GiB | 13.08 GiB |

Each sparse layer stores 660 bytes per token including scales for K,
V and the index. Four layers need 660 MiB per board at 262,144 tokens.
The recurrent states have a fixed size. The example uses QuarkStar's
current context limit. The earlier full allocation used [12.82 and 13.00
GiB](TESTING.md#nemochonk-long-prefill) for one session.

Resident Nano stages start with up to 4,096 KV rows and grow to
16,384-row boundaries. Each board stores KV for its own four sparse
layers. MTP adds one distinct 165 MiB draft cache on the coordinator
at 262,144 positions. The two boards never duplicate the target KV.

On BC-250 queues supporting Vulkan sparse binding and buffer residency,
each layer has a continuous GPU address range. New pages extend the
mapped prefix without copying it. The final growth step adds 41.25 MiB
per board plus 10.31 MiB for MTP. With flat allocations the final step
also needs space for a 154.69 MiB old layer. Both paths use identical
FP8 bytes, shaders and checkpoint layout.

On Linux UMA devices QuarkStar checks available system RAM before staging
weights, creating a session and growing KV. It checks again at each new
Vulkan allocation of 1 MiB or more. It budgets 512 MiB for the driver
and other activity, plus the largest temporary KV copy on the flat path.
Swap cannot back pinned GPU buffers. A launch or growth request can fail
on a busy board. The configured context and layer split stay unchanged.

Set `Q36_VK_MEMORY_REPORT=1` to see the initial allocation and the estimate
at the configured limit. For one session with 64-token prefill chunks the
19/21 pair reported the following sizes in MiB. The coordinator's MTP row
includes the 350M draft. Leave additional space for the OS and applications.

| Stage | Weights | Initial session | Session at 262,144 tokens |
| --- | ---: | ---: | ---: |
| Coordinator | 12,444.3 | 38.5 | 688.2 |
| Coordinator with MTP | 12,770.4 | 72.5 | 884.6 |
| Worker | 12,625.8 | 40.4 | 690.1 |

The worker reports its base size before the handshake. Enabling MTP on
the coordinator adds 13.8 MiB per worker session for one-token rewind
at this split. Only the coordinator loads the draft.

For 18/22 with MTP, the coordinator reported 11,816.5 MiB of weights and
882.1 MiB per full session. The worker reported 13,579.7 MiB of weights
and 691.0 MiB per full session before negotiating MTP. Moving that layer
frees 953.9 MiB of weights on the coordinator and costs the worker the
same amount. Check available memory on the worker before switching.

The coordinator sends 9,216 FP32 values per token. For logits, the worker
collapses the three streams and returns 3,072 normalized FP32 values.
Both stages use the same FP8 cache format, keep only their own layers'
states and negotiate the smaller prefill width. NemoChonk defaults to
64-token chunks with up to three in flight. To tune these, use
`--prefill-chunk` on both boards and `--dist-prefill-window` on the
coordinator.

On a wave64 BC-250, each sparse index or attention score workgroup uses
one wave to reduce two halves of each dot product. The selector refines
the cutoff one byte at a time and keeps tied keys in causal order.
Update the executable, `vulkan/nemochonk.spv` and
`vulkan/nemochonk_expert.spv` together on both boards. The executable
sets the workgroup width for the index and score kernels.

During prefill the BC-250 projects eight tokens at once through Q4_K
and Q5_K weights. Q4_K matrices with 3,072 inputs and a multiple of
32 outputs use 32 rows per workgroup. Other paired projections use
16 rows. The recurrent Q, K and V projections share one panel of
Q8_K activations and signed sums in the attention score buffer. This
leaves the FP8 cache unchanged. Update `vulkan/nemochonk_pair.spv` and
the executable together on both boards. They must agree on the row
count per workgroup and the layout of the sums.

For Q8_0 projections with at least 768 outputs, the BC-250 reuses
each weight across four tokens when the batch has at least 16 tokens
and is divisible by four. The latent projections use this path.
Update `vulkan/nemochonk_mm.spv` and the executable together on both
boards so the number of tokens per dispatch agrees.

Each resident stage groups the ten routes per token by expert across
the whole chunk. Up to six tokens share one expert weight decode.
The default 64-token chunk leaves room for 190 routes per UP,
activation and DOWN pass. UP reuses the slots reserved for streamed
activations. After attention, the scores buffer holds the packed
rows for DOWN. Small arenas can use the scores buffer for UP and
the dense intermediate for packed rows. Each pass ends on a group
boundary, so a group size of six allows 186 routes at the default.

On the BC-250, UP uses eight lanes per row for both single and grouped
routes. Each set of lanes reduces three blocks of 256 inputs in sequence.
For IQ2 weights, the workgroup expands the sign patterns once and reuses
them across rows. The weights keep their GGUF layout. Update
`vulkan/nemochonk_expert.spv` together with the executable on both boards
so the number of rows per dispatch matches the kernel.

DOWN writes each result back to its original token and rank so the
final sum follows the same order as single-board inference. The route
list reuses the space reserved for SSD predictions.

For a single token the ten experts are distinct. The BC-250 computes
their IDs and weights on the GPU, avoiding a host read at each of the
28 routed layers. It breaks ties by lower expert ID, normalizes the
unbiased probabilities in rank order and writes the same route list
used by the batched kernels. Install `vulkan/nemochonk_route.spv` on
both boards with the other shaders.

## Qwen3.8 Flash Next

Use the same setup with the `q38-fn` download target. Its 48 layers use
`0:23` on the coordinator and `24:output` on the worker. Pass the first shard,
`gguf/Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-IQ2_XXS-00001-of-00002.gguf`,
with `-m` on both machines.

Only the coordinator needs the second, n-gram shard. Keep both shards together
there. Both stages can keep their transformer weights resident while the
coordinator reads n-grams from SSD. Flash Next has no implemented MTP head.

See the [recorded pipeline measurements](../speed-bench/qwen38-flash-next/README.md#resident-distributed-pipeline)
for context sweeps and memory use.

## Qwen4-35B-A3B UD-Q4_K_M

Run `./download_model.sh qwen4-35b-q4` on the coordinator. Both stages open
shard 1. The coordinator computes PLE at `blk.1` and reads rows from the shared
`Qwen4-35B-A3B-engram-Q8_0.gguf_file` beside shard 1. Copy only shard 1 to
the worker. The coordinator also supports the [legacy IQ4_NL engram](MODELS.md#qwen4-35b-a3b).

On two BC-250s, use `0:20` on the coordinator and `21:output` on the worker.
The stages have about 11.23 GiB and 10.25 GiB of resident target weights
respectively, before runtime buffers. Each stage keeps five attention layers'
KV caches. On resident Vulkan, omit `-ctk` and `-ctv` on both machines
to use the [hybrid default](KV_CACHE.md#precision) with NVFP4 keys and
values and an FP8 sparse index. Each stage chooses its layout independently.
Setting either flag disables the hybrid layout on that stage.
Run these commands from the repository root on each machine for a 128K context.

```sh
model=gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

# Worker
./q36 -m "$model" --vulkan --role worker --layers 21:output \
  --coordinator 192.168.1.10 9911 --ctx 131072

# Coordinator
./q36 -m "$model" --vulkan --role coordinator --layers 0:20 \
  --listen 192.168.1.10 9911 --ctx 131072
```

For a single board, keep the model and engram locally and use `--cpu` or
`--vulkan --ssd-streaming`.

### Directional steering

Use the Qwen4 worker command above on the second board. Both boards need
the updated build. Load the [Q4_K_M vector](../dir-steering/qwen4-35b-q4-factual.f32)
only on the coordinator.

```sh
./q36 -m "$model" --vulkan --role coordinator --layers 0:20 \
  --listen 192.168.1.10 9911 --ctx 2048 --nothink --temp 0 \
  --dir-steering-file dir-steering/qwen4-35b-q4-factual.f32 \
  --dir-steering-ffn 2 --dir-steering-fade 32
```

The coordinator sends the 320 KiB bank once per connection. The worker
keeps it in memory until disconnect. In this split only the worker projects
layer 24. Each batch carries the session's current attention and FFN scales,
including changes from `/steer` and the CLI fade. Without steering the wire
format stays unchanged.

For thinking mode, replace `--nothink` with
`--think --inject "This is a factual request."` on the coordinator.
See the [comparison and limitations](../dir-steering/README.md#qwen4-35b-a3b)
before relying on the answers.

### Thinking in the agent and server

Keep the worker command above. On the coordinator, replace `./q36` with
`./q36-agent` or `./q36-server` and keep the same model, layer and KV options.
The coordinator selects the effort and renders the prompt. Changing effort
rewrites Qwen4's first system message, so both boards process the prompt again.

- In [q36-agent](AGENT.md#generation-and-thinking), press **Tab** at an empty
  idle prompt to cycle `high → xhigh → off → low → high`.
- With [q36-server](SERVER.md#thinking-modes), point [Pi, OpenCode or Hermes](CLIENTS.md)
  at the coordinator's HTTP port and select effort in the client. The
  [Hermes example](CLIENTS.md#hermes-agent) uses `--ctx 65536` on both boards.

### Chat retries and rewritten replies

With resident Vulkan on both boards, `q36-server` saves a checkpoint on
each stage at the end of the last chat prompt. A retry reuses the
coordinator's saved logits. If the client rewrites the reply, both stages
restore their own state and process only the tokens after the prompt.
The tokens and images through the prompt must still match. A replacement
worker needs a fresh prefill.

With quantized KV, processing a suffix separately can produce different
logits from processing the entire conversation in one batch.

### Measurements

The following measurements used uniform Q8_0 keys and Q4_0 values.
The Q8_0 and IQ4_NL engrams were exercised with the `bc250-orange` worker
over an SSH tunnel, using the split above and a 4,352-token allocation.
Each format ran one warmed sweep with 96 greedy decode tokens per frontier.

| Frontier | IQ4_NL prefill tok/s | Q8_0 prefill tok/s | IQ4_NL decode tok/s | Q8_0 decode tok/s |
|---|---:|---:|---:|---:|
| 128 tokens | 126.13 | 125.17 | 34.13 | 31.22 |
| 4,096 tokens, extending the 128-token prefix | 230.30 | 229.40 | 32.35 | 32.01 |

The Q8_0 pipeline passed the four steps of the short Italian-fact parity
fixture against the F16 KV CPU reference. Top-1 matched at every step and
top-64 overlap ranged from 55/64 to 60/64. The worker used shard 1 alone.

### Adaptive MTP on two BC-250s

Use the same build on both boards. Add `--mtp-worker` to both commands
above and `--mtp` to the coordinator. The worker loads the embedded
predictor from shard 1 and returns one draft activation row. The
coordinator scores the full vocabulary with the target output weights.

The usual block contains the seed and one prediction. With a
[matching passage in history](SPECULATIVE_DECODING.md#qwen4-35b-a3b-on-vulkan),
the coordinator can send up to eight tokens in one block. Both boards
commit the prefix that agrees with the target. On a partial match each
stage restores its own state and replays the accepted prefix locally.
Use `--mtp-draft 2` on the coordinator for pairs only, or `--mtp-draft 4`
to cap blocks at four.

During prefill the worker builds the predictor cache and returns only the
final normalized row. On the `0:22` / `23:output` split with a 4K context,
worker placement reduced the coordinator's extra peak Vulkan memory from
624 MiB to 40 MiB. The predictor weighs 566 MiB, of which 528 MiB are its
three routed-expert banks. The remaining coordinator allocations support
target verification and rollback.

To place the head on the coordinator, pass `--mtp` to the
coordinator and omit `--mtp-worker` on both boards. This keeps the original
weight placement and sends the wider residuals back for the predictor.

The following Q4_K_M measurements used two BC-250s with the split above,
the Q8_0 engram, Q8_0 keys and Q4_0 values. The worker hosted the predictor
for all MTP runs. Plain decode ran with the predictor unloaded. Each row
shows tokens per second for 96 greedy tokens after warm-up over the same
SSH tunnel, with a 4,352-token allocation.

| Context | Plain decode | Pairs | Adaptive 2–4 | Adaptive 2–8 | Full eight-token blocks |
|---:|---:|---:|---:|---:|---:|
| 128 | 33.48 | 35.16 | 36.23 | 36.30 | 0 of 58 |
| 2,048 | 33.34 | 39.70 | 62.10 | 87.62 | 10 of 16 |
| 4,096 | 33.54 | 39.18 | 54.70 | 62.78 | 7 of 27 |

The story fixture repeats passages. At 2,048 tokens the adaptive verifier
committed six tokens per call on average. At 128 it found no long matches.
These are single sweeps, so small differences can be noise.

On three short chat prompts, the verifier only used pairs. Each result
below combines one greedy and one sampled run of 96 tokens per prompt,
dividing total tokens by total decode time. Sampling used temperature 1,
top-k 20, top-p 0.95 and seed 42. MTP sampled the first token of each
block and checked a greedy tail. Ordinary sampling drew every token.

| Chat decode, tokens/s | Plain | Pairs | Adaptive 2–8 |
|---|---:|---:|---:|
| Code | 33.64 | 39.70 | 41.56 |
| Reasoning | 32.79 | 40.42 | 40.54 |
| Prose | 33.15 | 34.52 | 33.97 |
| All six runs | 33.19 | 38.02 | 38.38 |

Sampled prose was slower with adaptive MTP (31.43 tokens/s) than with
ordinary sampling (32.10). All three greedy outputs matched across modes.
Keep prefill chunk sizes equal when checking outputs. With quantized KV,
changing the first chunk can change the prompt logits.

To benchmark adaptive MTP with the hybrid default, start the worker above
with `--mtp-worker` and use the same model and listen address as before.
To reproduce the table's cache layout, add `-ctk q8_0 -ctv q4_0` to both commands.

```sh
Q36_BENCH_SPEC_TRACE=1 ./q36-bench -m "$model" --vulkan \
  --role coordinator --layers 0:20 --listen 192.168.1.10 9911 \
  --mtp-worker --mtp --mtp-draft 8 --mtp-margin 0 --threads 16 \
  --prompt-file tests/long_context_story_prompt.txt --warmup \
  --ctx-start 128 --ctx-max 4096 --step-mul 16 --ctx-alloc 4352 --gen-tokens 96
```

## Qwen3.8-27B Q6_K

Download the Unsloth Dynamic Q6_K model with `./download_model.sh q38-27b-q6`.
Its mixed tensor types and embedded MTP block use the existing dense kernels.
The measured split is `0:33` on the coordinator and `34:output` on the worker:
about 10.48 GiB and 8.68 GiB of resident weights respectively, excluding the
coordinator's pageable embeddings and optional 335 MiB MTP block. Runtime
scratch, recurrent state, and KV cache need additional space.

With the complete GGUF on both boards, use the normal launch commands above
with these layer ranges. For a worker with slow or limited storage, stage
only its suffix directly into Vulkan instead:

```sh
python3 tools/pipeline_worker.py \
  --model gguf/Qwen3.8-27B-UD-Q6_K.gguf \
  --ssh root@worker --remote-dir /root/q36 \
  --metadata /dev/shm/q36-q6.q36-resident \
  --layer-start 34 --coordinator 192.168.1.90 --ctx 4096 \
  --env Q36_VK_PREFILL_CHUNK=64
```

Keep this helper running. It starts the worker, sends the catalogue and
fingerprint samples, then uploads only assigned target weights, including
final normalization. The MTP block stays on the coordinator. No full model
copy is stored on the worker. `--dry-run` reports the weight slice without
connecting. The old `tools/flash_next_worker.py` entry point remains available.

If the coordinator's firewall blocks inbound inference traffic, an SSH
reverse tunnel can carry it without changing firewall rules:

```sh
ssh -N -R 127.0.0.1:19911:192.168.1.90:9911 root@worker
```

In that case, pass `--coordinator 127.0.0.1 --port 19911` to the helper.
The coordinator still listens on `192.168.1.90:9911`. Optional
`--bulk-host WORKER_LAN_IP --bulk-peer COORDINATOR_LAN_IP` sends the initial
weight payload over the trusted LAN while inference uses the tunnel.

Start the coordinator with the matching route:

```sh
./q36 -m gguf/Qwen3.8-27B-UD-Q6_K.gguf --vulkan \
  --role coordinator --layers 0:33 --listen 192.168.1.90 9911 \
  --ctx 4096 --prefill-chunk 64 --dist-prefill-chunk 64
```

Add `--mtp` only on the coordinator to use the embedded head. Both boards
must run the same build. The sparse `.q36-resident` descriptor is valid only
with the helper's weight stream; it is not a standalone model file.

Dense Q6 prefill batches the existing native arithmetic across tokens. It
reuses the verification kernels, shares Q5_K/Q6_K/IQ4_NL weight loads, and
rounds FP16 recurrent state after every token. This fixes the accumulated
4K drift without evaluating the whole model one token at a time. The default
stage capacity is 64 tokens. Other quantizations retain their existing
prefill selection. See the [measurements](../speed-bench/qwen38-27b-q6/README.md).

For interactive CPU inference on one board:

```sh
./q36 -m gguf/Qwen3.8-27B-UD-Q6_K.gguf --cpu -t 16 --ctx 4096
```

To check the distributed Vulkan path against CPU, start the helper with
`--ctx 4096`, then run:

```sh
Q36_TEST_THREADS=16 ./q36_test --gpu-cpu-parity --case short \
  --model gguf/Qwen3.8-27B-UD-Q6_K.gguf \
  --role coordinator --layers 0:33 --listen 192.168.1.90 9911
```

This uses the existing top-1 through top-64 parity gates, capturing CPU
results before opening the Vulkan coordinator. CPU runs page
weights from disk when the model exceeds RAM and can be slow.

## Sessions and recovery

Sessions keep separate worker state and run in order. A failed connection
fails the current operation. The next session operation reconnects and
replays its token checkpoint across both stages. Failed or cancelled work
does not commit a partial checkpoint.

NemoChonk text checkpoints store the committed recurrent states, convolution
windows, sparse attention rows, logits and tokens. With MTP they also store
the shifted draft cache and final hidden row. The coordinator streams the
worker's layers through a 64 KiB buffer. Only the coordinator needs file
access. Both binaries must support the new checkpoint commands.

The same Vulkan checkpoint can move between SSD and resident pipelines.
A changed backend or draft uses token replay. A different target model is
rejected. Legacy token checkpoints remain readable. In-memory snapshots
fall back to tokens above 128 MiB or when Vulkan has insufficient RAM.
Disk checkpoints stream the full live prefix. The agent still saves
image sessions with their original image data.

Other pipelines use token replay for snapshots and disk checkpoints.
Replay uses the session's current steering strengths. After a fade or a live
`/steer` change, replaying the same tokens can produce different logits.

## Validation

The transport tests need no model or GPU:

```sh
make test-distributed
```

To check Qwen4 chat retries and rewritten replies, start the Qwen4 worker
above with at least 4,096 context slots. Run this on the coordinator
with the same model and listen address as before.

```sh
Q36_TEST_REQUIRE_BACKEND=1 ./q36_test --session-sync-resume --model "$model" \
  --role coordinator --layers 0:20 --listen 192.168.1.10 9911
```

The test compares full logits with a second session that never generated
the discarded reply. To test MTP, set `Q36_TEST_MTP="$model"` on the
coordinator. Add `--mtp-worker` on both machines to move the predictor
to the worker.

For model checks, [tests/test_distributed_model.c](../tests/test_distributed_model.c)
compares full logits across prefill, decode, isolated sessions, divergent
prompts, snapshots, checkpoint replay, and prefix extension.
[tests/test_distributed_mtp.c](../tests/test_distributed_mtp.c) compares
speculation with ordinary target decoding, including rejection and replay.
For Qwen4, pass `--qwen4 --hybrid` and leave both worker cache flags
unset to exercise the default encoder. The repeated sequences check that
verification stops at the first greedy disagreement and accepts a full
eight-token block when the target follows the pattern.
Match KV types, prefill sizes, and recurrent precision when comparing runs.

## Current limits

A route has one coordinator and one worker. CPU stages are available for
reference use; distributed MTP requires resident Vulkan. Multi-machine Metal
has not been validated. Pipeline steering supports Qwen4-35B-A3B only.
Full-layer streaming and whole-model diagnostic flags are unavailable in pipeline mode.

For protocol details, see [q36_distributed.c](../q36_distributed.c).
