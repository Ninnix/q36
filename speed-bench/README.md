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

The [Q8_0 key and Q4_0 value comparison](muse_glimmer_q8_q4.csv) uses
`Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf` on a 24-CU BC-250 at 1,500 MHz
with Mesa 26.3.2. Q36 and [llama.cpp 66ec941668ed](https://github.com/ggml-org/llama.cpp/commit/66ec941668edabe27c88a0dfcd1c2a4825d6ceea)
ran separately on 2026-12-19 with 16 CPU threads and a 32,768-token context.

Both engines used the same token IDs from `tests/long_context_story_prompt.txt`.
After warmup, each row times the last 512 prompt tokens ending at that
context (128 for the first row), then the next 64 story tokens one at a
time with logits returned at each step. This excludes sampling and the work
to reach each timed batch. The baseline is the Q36 build immediately
before the five changes below (`q36_baseline` in the CSV). The CSV also
preserves the measurements before the first tuning pass (`q36_before`)
and two earlier runs (`q36_previous` and `q36_initial`).

| Context | Baseline prefill | Q36 prefill | llama.cpp prefill | Baseline decode | Q36 decode | llama.cpp decode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 172.05 | 175.35 | 127.64 | 22.24 | 24.00 | 18.68 |
| 512 | 204.17 | 206.42 | 151.41 | 21.60 | 23.28 | 18.38 |
| 2,048 | 185.71 | 187.91 | 148.13 | 21.19 | 22.85 | 17.74 |
| 3,072 | 181.19 | 183.53 | 146.58 | 21.29 | 22.92 | 18.16 |
| 4,096 | 178.88 | 181.49 | 145.90 | 20.89 | 22.51 | 18.12 |
| 8,192 | 169.20 | 172.64 | 143.17 | 20.64 | 22.38 | 17.92 |
| 16,384 | 153.04 | 157.25 | 137.79 | 20.17 | 21.76 | 17.37 |

Rates are tokens/s from one warmed run per build. Against the Q36 baseline,
prefill improved by 1.1–2.8% and decode by 7.7–8.5%. The 13 full-context
layers still attend to the entire prefix. From 512 to 16,384 tokens, Q36
prefill fell 23.8% and decode fell 6.5%.

The Q36 runs saved all 202,048 logits after prefill and after the 64th
decode token at each length. All 14 vectors matched byte for byte. Both
runs peaked at 11.95 GiB of GTT memory and 67 °C. Average reported power
while the GPU ran at 1,500 MHz rose from 118.5 W to 118.9 W. The complete
run including warmup and prefix construction took 154 s, down from 157 s.

For llama.cpp, all 53 layers ran on Vulkan with flash attention. The default
full sliding cache and output reservation exhausted memory on this machine.
The successful run used memory-mapped input embeddings (`LLAMA_LOAD_MODE_MMAP`,
`no_host=true`, `use_extra_bufts=false`), `swa_full=false` and
`n_outputs_max=1`. The 39 sliding layers then needed 39.61 MiB of KV
instead of 507 MiB.

The second tuning pass tested five changes. The first four rows below
measure individual operations on the BC-250. Their timings do not add up
to an end-to-end speedup.

| Change | Work measured | Before | After |
| --- | --- | ---: | ---: |
| Unroll the RMSNorm reduction | One 6,656-element row | 14.06 µs | 5.28 µs |
| Accumulate IQ3_S products in pairs of 16-bit integers | Decode, 19,968 inputs to 6,656 outputs | 183 µs | 177 µs |
| Align Q8_0 keys and Q4_0 values | One attention layer, 512 queries over 16,384 keys | 48.81 ms | 43.81 ms |
| Specialize Q4_K decode and IQ2_S prefill | 256-output KV projection / 512-token FFN projection | 7.85 µs / 14.33 ms | 6.60 µs / 12.79 ms |
| Fuse residual addition, normalization and Q8_K packing | Vulkan dispatches per decode token at 512 | 1,502 | 1,296 |

Fusion raised mean decode from 23.01 to 23.23 tokens/s with the other
changes enabled. Eight runs alternated fusion off and on in a balanced
order, four per setting, using 64 fixed story tokens per run. All 16 logit
vectors matched the earlier build. The aligned layout slowed decode over
2,048 keys from about 52 to 60 µs, so only the full-context layers use it.
The fastest IQ2_S variant changed some projection outputs.
The retained version preserves the reference half-precision rounding.

The separate Q36 greedy benchmark times the entire extension to each
context, followed by 64 generated tokens. These results use the same
Q8_0 / Q4_0 cache. The 3,072-token row crosses the sliding-window boundary.

| Context | Added | Before tuning | Baseline | After five changes |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 512 | 179.15 / 17.77 | 203.72 / 21.53 | 206.02 / 23.07 |
| 3,072 | 2,560 | 165.85 / 17.85 | 187.27 / 21.22 | 189.68 / 22.83 |
| 4,096 | 1,024 | 159.37 / 17.84 | 179.27 / 20.90 | 181.93 / 22.52 |

Each cell gives prefill / greedy decode in tokens/s. The three full logit
dumps before generation matched the baseline byte for byte. The benchmark
reported 74,743,968 bytes of KV cache throughout both runs.

```sh
./q36-bench --vulkan -m gguf/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
    --prompt-file tests/long_context_story_prompt.txt --threads 16 \
    --ctx-start 512 --step-incr 2560 --ctx-max 4096 --ctx-alloc 32768 \
    --prefill-chunk 512 -ctk q8_0 -ctv q4_0 --gen-tokens 64 --warmup
```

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
