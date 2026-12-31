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

### Muse server with tools

On one BC-250, `q36-server` generated 256 tokens each for prose, Python
and arithmetic with one unused `get_ticket` function. Both builds loaded
Glimmer 1.5 UD-IQ3_XXS and DFlash2 Q2-600M with draft 4, margin 0, the
default hybrid KV cache, 16 threads and seed 42. The context limit was
131,072 tokens. The prompts with tools used 447–491 tokens. Rates are
total output tokens per decode second.

| Temperature | Tools, serial | Tools, DFlash2 | No tools, DFlash2 |
| ---: | ---: | ---: | ---: |
| 0 | 22.25 | 29.92 | 31.84 |
| 0.7 | 22.20 | 29.38 | 31.57 |

All 768 greedy tokens matched with the same tool definition. At 0.7,
[opportunistic sampling](../docs/SPECULATIVE_DECODING.md#sampling) changed
the output. Gains with tools ranged from 7% on sampled prose to 75% on
sampled arithmetic. A separate greedy request that called the function
ran at 22.41 tokens/s on both builds. With the governor capped at
1,500 MHz, Tctl peaked at 68.4°C and the GPU VRM at 120°C.

In separate file-read tests, OpenCode, Pi and Hermes Agent each returned
the exact ticket code from a local file. Server traces showed accepted
draft tokens before and after the read and prompt cache reuse on the
follow-up. Pi passed with Chat Completions, Responses and Anthropic
Messages. Local `q36-agent` accepted 37 draft tokens and produced the
same 89 greedy tokens as ordinary decoding across the two rounds.

## Qwen and Inkling with tools

On one BC-250, `q36-server` generated 96 tokens each for prose, inline
Python and arithmetic at temperatures 0 and 0.7 with an unused `get_ticket`
function. Both runs loaded the full model and draft head. The control
used `Q36_MTP_SPEC_DISABLE=1`. Settings were draft 8, margin 0, default
KV, 16 threads, seed 42 and an 8,192-token context limit. Rates include
thinking and divide 576 generated tokens by total decode time.

| Model | Serial tokens/s | Speculative tokens/s | Gain |
| --- | ---: | ---: | ---: |
| Qwen3.6 35B A3B IQ2XXS-Q2K-Q8 | 78.13 | 110.58 | 41.5% |
| Qwen3.8 27B GSQ-RCO-IQ3_XXS | 24.51 | 35.16 | 43.5% |
| Qwen4 35B A3B UD-IQ2_XXS | 62.81 | 81.56 | 29.8% |
| Inkling 2 Mini GSQ-RCO-IQ3_S, DSpark 333M | 47.48 | 60.96 | 28.4% |

Inkling spent the short prose and code runs in hidden thinking. With
the Hermes tool definitions and a 1,024-token limit it produced visible
Python code at 58.73 versus 45.30 tokens/s including thinking. Greedy
responses matched the controls, including streamed tool calls. Immediate
Qwen calls accepted no draft tokens. The slowest of these was 2% slower
on sampled Qwen3.6. The server sweep peaked at 66.1°C Tctl and 105°C GPU
VRM with the governor capped at 1,500 MHz.

### Context sweep without tools

As a separate engine check, `q36-bench` generated 96 greedy tokens from
the [story fixture](../tests/long_context_story_prompt.txt) at each context
size. Each cell gives plain / speculative tokens per second. The repeated
passages allow longer drafts from prompt lookup.

| Model | 128 | 2,048 | 4,096 |
| --- | ---: | ---: | ---: |
| Qwen3.6 35B A3B | 90.90 / 126.91 | 87.05 / 149.33 | 87.09 / 150.19 |
| Qwen3.8 27B | 25.16 / 36.18 | 24.68 / 32.51 | 24.43 / 33.66 |
| Qwen4 35B A3B | 65.92 / 84.83 | 67.79 / 155.07 | 67.83 / 137.63 |
| Inkling 2 Mini | 50.50 / 51.34 | 46.76 / 104.19 | 46.83 / 102.49 |

Inkling slowed by 9.9%, 5.8% and 2.8% at 256, 512 and 1,024 tokens
respectively. The saved pre-decode logits matched at all six context
sizes for every model. Tctl peaked at 69.6°C and the GPU VRM at 119°C.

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
