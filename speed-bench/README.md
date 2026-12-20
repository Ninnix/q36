## Benchmarking

Here we collect prefill and generation speed obtained with the BC-250.

Run `q36-bench` as:

```
./q36-bench \
  -m gguf/Qwen3.6-35B-A3B-AntirezExperts-IQ2XXS-gateup-Q2K-down-Q8rest.gguf \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 \
  --ctx-max 32768 \
  --step-incr 2048 \
  --gen-tokens 128 \
  -ctk q8_0 -ctv q4_0 \
  --csv speed-bench/bc250.csv
```

The current tokenizer produces 34392 tokens from the story fixture, making
32768 the last complete 2048-token frontier.

To generate an SVG graph from a CSV file:

```
python3 speed-bench/plot_speed.py speed-bench/bc250.csv --title "BC-250 Q2 t/s"
```

## Muse Glimmer 1.5 on Vulkan

On one BC-250 with Q8_0 keys and Q4_0 values, each engine processed
the same final 512 prompt tokens and 64 continuation tokens after warmup.
Rates are prefill / decode in tokens/s, excluding sampling.

| Context | QuarkStar | [llama.cpp 66ec941](https://github.com/ggml-org/llama.cpp/commit/66ec941668edabe27c88a0dfcd1c2a4825d6ceea) |
| ---: | ---: | ---: |
| 512 | 206.42 / 23.28 | 151.41 / 18.38 |
| 3,072 | 183.53 / 22.92 | 146.58 / 18.16 |
| 16,384 | 157.25 / 21.76 | 137.79 / 17.37 |

## Muse DFlash2

The [64K graph](muse_glimmer_1_5_ts.svg) uses 16 threads, 256-token batches
and the same KV formats. Each point adds 2,048 tokens of the repeated
[story](../tests/long_context_story_prompt.txt) and generates 128 greedy tokens.
On short story, prose, code and reasoning prompts, the [Q2 head](../docs/SPECULATIVE_DECODING.md#muse-glimmer-15-on-the-bc-250)
raised greedy decode from 23.82 to 31.72 tokens/s (1.33×) and sampled
decode from 23.64 to 30.26 (1.28×). Each prompt generated 96 tokens.

## Concurrent sessions

Build and run one concurrency/context cell per process:

```sh
make speed-bench/session_concurrency_bench
./speed-bench/session_concurrency_bench \
  -m gguf/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf \
  --prompt-file tests/long_context_story_prompt.txt \
  --concurrency 2 --ctx 128 --gen-tokens 64 --prefill-chunk 128 --verify
```

The Vulkan harness staggers each stream's position in the corpus, warms the decode
pipelines with sixteen tokens, then rebuilds the prompts before timing. It
reports aggregate and per-stream throughput, step latency percentiles, and GPU
memory accounting. Repeat cells at 128, 2048, and 4096 prompt tokens and widths
1, 2, and 4; serialize all runs as required by [SPEEDUP.md](../SPEEDUP.md).
Use `--cold` to measure the first decode without the warmup.

`--append-tokens 128` resumes another prefilled session during decoding and
reports the combined step's delay. `--mode serial-spec --mtp` measures the
existing per-session speculative cycles. Verification runs outside the timing
window and compares every output token with ordinary single-stream greedy
decode.

Incomplete work and verification failures return an error. Exit status 77
means the cell exceeds the conservative memory budget and was skipped before
allocating sessions.

The existing resident batch decoder can disagree with single-stream greedy
output at longer contexts. Two streams with 4096 story tokens, 32 output
tokens, and prefill chunk 1024 reproduce a mismatch at stream 1, output index
13, with both warm and `--cold` runs. Keep `--verify` enabled when evaluating
batching changes.
