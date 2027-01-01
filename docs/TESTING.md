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
make test-agent-api
```

`make test-agent-api` exercises the optional [remote agent](AGENT.md#optional-chat-completions-endpoint)
against a local mock server. It requires a build with libcurl. Set
`Q36_AGENT_LOCAL_MODEL` to a supported GGUF to test switching back to local inference.

With `spirv-val` installed, `make test-tensor-ops` checks the shared Qwen4
and Inkling shaders, Muse vision and all NemoChonk shaders without loading
a model. `make test` and `make test-vulkan` include this check. Run
`make -B test-tensor-ops` after switching shader compilers.

If Nano crashes in RADV on the first prefill, check the deployed shader with
`spirv-val --target-env vulkan1.1 vulkan/nemochonk_mm.spv`. Older sources
compiled with glslang 16.4 or 16.6 can reference an undefined `%narrow` in
`OpSpecConstantOp`. Rebuild from updated sources on both stages with
`make vulkan-bc250`, then restart the worker and coordinator.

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

For generation and CPU/Vulkan parity, select the Qwen3.6 fixture model
explicitly so a different default GGUF cannot change the test.

```sh
./download_model.sh q36-q2
Q36_TEST_MODEL=gguf/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf make test-model
```

`make test-release` runs the release sequence, including reference vectors,
live HTTP checks, streaming checks, and the BC-250 performance gate. The
[release QA guide](../QA_BEFORE_RELEASES.md) covers the remaining session,
server, agent, long-context, and hardware checks. Distributed inference is
outside that release scope; see its [validation guide](DISTRIBUTED.md#validation).
For Apple Silicon checks, see [Metal](METAL.md#regression-checks).

## NemoChonk Nano 95B-A7B

Run the checks separately from the repository root. Start with the
weight-free CPU tests, then [download the Unsloth target](MODELS.md#nemochonk-nano-95b-a7b)
for session and Vulkan tests.

```sh
make test-nemochonk
./download_model.sh nemochonk
make test-nemochonk-session
make test-nemochonk-vulkan
```

For the optional CPU comparison, build a static CPU version of llama.cpp
with NemoChonk support. The reference run used commit
`075e6c75d97b12089026c8cfa78256ae3ba183da`.

```sh
make test-nemochonk-llama-parity LLAMA_CPP_DIR=/path/to/llama.cpp LLAMA_BUILD_DIR=/path/to/llama.cpp/build
```

The CPU check compares tokenization and full logits using identical weights,
the IDs `1 12345 12345 4321 1024 32768` and three short prompts. The
12-thread reference run matched llama.cpp exactly at all 15 positions.

Vulkan uses [FP8](KV_CACHE.md#nemochonk-nano) and the CPU uses F16.
The Vulkan test requires KL divergence below 0.05 nats and a GPU choice
within 0.1 of the best CPU logit. Single-board and distributed Vulkan
must agree bit for bit.

For a three-way check, start the [19/21 worker](DISTRIBUTED.md#nemochonk-nano-95b-a7b).
On the coordinator run the following command using its own address.
Omit the address and port for CPU and single-board Vulkan only.

```sh
model=gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
make tests/test_nemochonk_vk
Q36_NC_TEST_PROMPTS=1 Q36_VK_MEMORY_REPORT=1 \
  ./tests/test_nemochonk_vk "$model" 192.168.1.10 9911
```

`Q36_NC_TEST_PROMPTS=1` adds the three short prompts and forces the CPU's
token choices on both Vulkan runs. On the reference BC-250 pair, Vulkan
matched the single board at all 15 positions. CPU and Vulkan agreed on
all 15 top choices, with a maximum KL divergence of 0.021979 nats.

### NemoChonk live MTP

Download the [350M head](SPECULATIVE_DECODING.md#nemochonk-nano-on-the-bc-250).
The first invocation tests SSD streaming. The second requires a resident
worker with a 262,144-token context. Use the coordinator’s own address.

```sh
make tests/test_nemochonk_vk q36-bench
base=gguf/NemoChonk-Nano-95B-A7B-Preview
target=$base-UD-IQ2_XXS.gguf
head=$base-MTP-IQ2_XXS-350M.gguf
Q36_MTP_PROFILE=1 ./tests/test_nemochonk_vk "$target" "$head"
# With a resident worker already running, use the coordinator's address.
Q36_MTP_PROFILE=1 ./tests/test_nemochonk_vk "$target" "$head" 192.168.1.10 9911
```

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

The default test prefix is 19 layers. For the 18/22 split, start the
worker with `--layers 18:output` and set `Q36_NC_TEST_PREFIX=18` on the
coordinator. Set `Q36_NC_TEST_GROW=1` for a 4,088-token prompt.
Ordinary decode then crosses the initial 4,096-row boundary. Speculative
replay uses the enlarged buffers and checks token IDs and full logits
against the ordinary run.

### NemoChonk resident capacity

Both MTP splits reached 262,144 KV rows on each BC-250 with the
Unsloth UD-IQ2_XXS model, 64-row prefill chunks and native FP8 K, V
and index rows. The coordinator used the 350M head with `--mtp-draft 8`
and `--mtp-margin 0`. The probe grew the paged FP8 buffers in
16,384-row steps and checked every byte after each write. The timings
below use 8,192 story tokens and 64 greedy output tokens with the full
buffers allocated. All three runs matched on the 64 IDs and the full
pre-decode logit vector.

| Resident layers | Prefill tok/s | Decode tok/s | Coordinator free MiB | Worker free MiB |
| --- | ---: | ---: | ---: | ---: |
| 19/21 plain | 245.34 | 43.30 | 470 | 1,556 |
| 19/21 MTP | 245.68 | 72.23 | 249 | 1,531 |
| 18/22 MTP | 243.10 | 69.29 | 1,045 | 578 |

In a separate 19/21 MTP run, `q36-bench` processed 262,079 source-code
tokens at 149.35 tok/s and generated 64 tokens at 47.40 tok/s with
`--ctx-alloc 262144`. All 262,144 pre-decode logits were finite.

Free memory is the engine's UMA estimate immediately after growing KV.
Use 19/21 for speed when the coordinator has enough available memory.
Use 18/22 if the desktop needs more room and the worker can take the
extra layer. Capacity varies with desktop activity.
Use `Q36_VK_MEMORY_REPORT=1` on both stages.

### NemoChonk SSD comparisons

Run the [scheduler checks](SSD_STREAMING.md#nemochonk-nano) on one BC-250.
The script starts a fresh process for each configuration and compares the
full prompt logits. The [test cases](../tests/test_nemochonk_ssd.py) cover
the expert cache, routing predictions,
asynchronous reads, resident expert execution, UP/DOWN overlap, direct I/O,
eviction and prefill batching.

```sh
make q36-bench
model=gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
python3 tests/test_nemochonk_ssd.py "$model"
```

Compare plain and speculative throughput with the same model, prompt,
context and generation length. Remove the last line and its preceding
backslash for plain decode.

```sh
base=gguf/NemoChonk-Nano-95B-A7B-Preview
Q36_SSD_PROFILE=1 Q36_MTP_PROFILE=1 ./q36-bench --vulkan -t 12 \
  -m "$base-UD-IQ2_XXS.gguf" --ssd-streaming --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2049 --ctx-max 2049 --ctx-alloc 262144 --gen-tokens 128 \
  --mtp "$base-MTP-IQ2_XXS-350M.gguf" --mtp-draft 2 --mtp-margin 3
```

### NemoChonk long prefill

On a [resident pair](DISTRIBUTED.md#nemochonk-nano-95b-a7b), start the
19/21 worker, then run this on the coordinator. Replace `host` with its
own address. Use a fresh directory per build and compare the `logits`
arrays at each of the five frontiers.

```sh
host=192.168.1.10
model=gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
out=$(mktemp -d)
story=tests/long_context_story_prompt.txt
cat "$story" "$story" > "$out/long.txt"
./q36-bench --vulkan -t 12 -m "$model" --role coordinator --layers 0:18 \
  --listen "$host" 9911 --prompt-file "$out/long.txt" --ctx-alloc 262144 \
  --ctx-start 2048 --step-mul 2 --ctx-max 32768 --gen-tokens 0 \
  --dump-frontier-logits-dir "$out"
```

### NemoChonk vision and agent sessions

With the target and MTP head downloaded, run the server and agent tests
one at a time. Use a fresh output directory for each run. Omit
`--mtp FILE` to test vision without speculation.

```sh
./download_model.sh nemochonk-vision
make q36-server q36-agent q36_agent_test
base=gguf/NemoChonk-Nano-95B-A7B-Preview
out=$(mktemp -d)
python3 tests/test_server_vision.py --model "$base-UD-IQ2_XXS.gguf" \
  --vision "$base-mmproj-F16.gguf" --mtp "$base-MTP-IQ2_XXS-350M.gguf" \
  --ctx 262144 --output "$out/vision"
./q36_agent_test --nano "$base-UD-IQ2_XXS.gguf"
python3 tests/test_agent_sessions.py --model "$base-UD-IQ2_XXS.gguf" \
  --vision "$base-mmproj-F16.gguf" --compact --output "$out/sessions"
```

These cover image encoding, cache isolation, native chat and tool
boundaries, session restore and compaction. When changing the shared
vision shaders, compare Muse as well as Nano. Check full image embeddings
and greedy replies in addition to OCR and spatial assertions.

### NemoChonk MTP replay

Use the [head builder](../gguf-tools/README.md#nemochonk-nano-mtp) to
prepare the original BF16 file and all six compact heads. The replay
compares the same target states and greedy labels across sizes.

```sh
make tests/nemochonk_mtp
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
first scored row. This measures standalone draft cost and excludes target verification.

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

## Capability evaluation

`q36-eval` is a real-model integration benchmark, not a leaderboard runner.
Its 92 embedded questions are a regression subset: 25 GPQA Diamond, 25
curated SuperGPQA, 25 AIME 2025, and 17 COMPSEC cases. It loads the GGUF,
renders the loaded model’s chat prompts, streams sampled tokens in a TUI, grades the final
answers, and prints prompt-token, generated-token, and pass/fail results.

```sh
./q36-eval --trace /tmp/q36-eval.txt
```

The default run uses a 16000-token generation budget and thinking mode. The
context is sized from the largest selected prompt plus that budget, up to the
model's [context limit](KV_CACHE.md#context-limits). Press `p` to pause, `q` to stop and print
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
Q36_TEST_MODEL=gguf/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf make test-reference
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
