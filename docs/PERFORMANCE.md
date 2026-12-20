# Performance and Benchmarking

[README](../README.md#speed)

## Context sweeps

Compare the same model, quantization, context, sampling settings, and power
state. Record the commit and whether weights were resident, streamed, or
distributed. Keep other GPU workloads idle and repeat comparisons.

`q36-bench` measures prefill and generation at successive context frontiers:

```sh
./q36-bench --prompt-file tests/long_context_story_prompt.txt
```

Each prefill number measures the newly added token interval. Generation uses
128 greedy non-EOS tokens, then restores the prefix before continuing.
Defaults cover 2K through 32K context in 2K steps. Output is CSV.
`--warmup` runs an untimed prefill and eight decode tokens at every frontier.
Keep cold startup, prefix replay, and resident inference timings separate.

Apple Silicon commands and results are in [Metal](METAL.md#recorded-measurements).

## BC-250 context sweeps

These recorded BC-250 sweeps use resident models, Q8_0 keys and Q4_0 values.
Prefill measures the newly added interval. Decode measures 128 greedy
generation tokens per frontier. The Qwen charts use the embedded MTP head
with `--mtp-draft 8 --mtp-margin 0`. All rates are in tokens per second.

### Qwen3.6-35B-A3B

`gguf/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf`

Prefill was measured on 2026-11-19 at commit `a16e88c` with Mesa 26.3.0. The
sweep covers 2,048 through 65,536 tokens in 2,048-token intervals with
1,024-token prefill chunks. The decode and MTP decode rates were recorded on
2026-10-25.

| Context | Prefill | Decode | MTP decode |
| ---: | ---: | ---: | ---: |
| 2,048 | 883.45 | 90.63 | 151.22 |
| 4,096 | 892.49 | 91.21 | 131.39 |
| 8,192 | 708.66 | 89.37 | 127.17 |
| 16,384 | 508.80 | 83.78 | 143.14 |
| 32,768 | 320.70 | 74.43 | 77.96 |
| 65,536 | 181.86 | 64.72 | 83.00 |

![BC-250 Qwen3.6-35B-A3B prefill, decode, and MTP decode](../speed-bench/qwen36_ts.svg)

### Qwen3.8-27B

`gguf/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf`

| Context | Prefill | Decode | MTP decode |
| ---: | ---: | ---: | ---: |
| 2,048 | 207.64 | 27.07 | 36.44 |
| 4,096 | 194.88 | 26.94 | 40.31 |
| 8,192 | 169.60 | 26.22 | 34.53 |
| 16,384 | 135.21 | 25.11 | 37.49 |
| 32,768 | 95.43 | 22.06 | 30.61 |
| 65,536 | 59.48 | 20.18 | 25.32 |

![BC-250 Qwen3.8-27B prefill, decode, and MTP decode](../speed-bench/qwen38-xxs_ts.svg)

### Qwen3.8-27B (IQ3_S)

`gguf/Qwen3.8-27B-UD-IQ3_S.gguf`

| Context | Prefill | Decode | MTP decode |
| ---: | ---: | ---: | ---: |
| 2,048 | 212.70 | 25.61 | 39.47 |
| 4,096 | 199.71 | 25.45 | 47.52 |
| 8,192 | 173.53 | 24.80 | 45.21 |
| 16,384 | 137.72 | 23.82 | 34.88 |
| 32,768 | 96.68 | 21.48 | 29.32 |
| 65,536 | 59.46 | 19.28 | 26.01 |

![BC-250 Qwen3.8-27B IQ3_S prefill, decode, and MTP decode](../speed-bench/qwen38-iq3s_ts.svg)

Both Qwen3.8 sweeps were recorded on 2026-10-25.

### Qwen4-35B-A3B MoE (UD-IQ2_XXS)

On 2026-12-16 at `e19a080`, one BC-250 ran the full transformer and all
experts in resident Vulkan mode. The [Q8_0 engram](MODELS.md#qwen4-35b-a3b)
stayed on disk. Each run used the same repeated [story prompt](../tests/long_context_story_prompt.txt)
in 2,048-token intervals with 128-token prefill chunks. Prefill comes from
the plain run.

The chart shows adaptive MTP, the default when enabling `--mtp` in the
CLI, server or agent. To reproduce it in `q36-bench`, pass
`--mtp --mtp-draft 8 --mtp-margin 0`. Repeated passages allow longer
drafts, so this workload particularly favors adaptive MTP. The table
also includes `--mtp-draft 2` for comparison with the previous sweep.

| Context | Prefill | Decode | Adaptive MTP 2–8 | Fixed MTP 2 |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 503.39 | 66.96 | 135.96 | 92.26 |
| 4,096 | 475.29 | 66.51 | 109.50 | 83.04 |
| 8,192 | 474.25 | 65.63 | 132.10 | 90.74 |
| 16,384 | 471.75 | 61.36 | 131.29 | 87.78 |
| 32,768 | 465.56 | 63.92 | 129.39 | 87.40 |
| 65,536 | 453.55 | 61.60 | 114.81 | 82.16 |

![Single BC-250 Qwen4-35B-A3B UD-IQ2_XXS prefill, decode, and adaptive MTP decode](../speed-bench/qwen4-q2_ts.svg)

### Muse Glimmer 1.5 30B (UD-IQ3_XXS)

![BC-250 Muse prefill, plain decode and DFlash2 decode to 64K](../speed-bench/muse_glimmer_1_5_ts.svg)

The [596.8 MB DFlash2 head](SPECULATIVE_DECODING.md#muse-glimmer-15-on-the-bc-250)
raised aggregate decode from 20.99 to 35.21 tokens/s (1.68×). All 4,096
greedy tokens matched. The repeated story favors speculation. See the
[short prompts and test method](../speed-bench/README.md#muse-dflash2).

At 65,536 prompt tokens, plain prefill reached 99.22 tokens/s and decode
rose from 19.09 to 33.01 with DFlash2, leaving 1.37 GiB available.
A separate DFlash2 run reached 131,072 tokens including output at 28.66
tokens/s with 1.03 GiB available. The 155,648-token allocation test used
partly synthetic KV and measured memory capacity only.

## Earlier measurements

The earlier BC-250 runs cover Qwen3.6 resident and SSD-streaming inference.
[Historical BC-250 chart](../speed-bench/bc250_ts.svg)

The October measurements used a 40-CU unlock, a 500–2000 MHz governor
range, and an 85 °C thermal ceiling. A stock 24-CU board will be slower.

## MTP measurements

### Qwen3.6 MoE

BC-250 resident Vulkan measurements with the embedded head and Q8_0 K / Q4_0 V
cover prose, code, reasoning with thinking enabled, and structured output.
The table gives MTP speedups over ordinary decode in the same build:

| Workload | Greedy speedup | Sampled speedup |
| --- | ---: | ---: |
| Prose | 1.17–1.28× | 1.20–1.24× |
| Code | 1.21–1.99× | 1.48–1.58× |
| Reasoning | 1.40–1.50× | 1.51–1.60× |
| JSON | 1.39–1.50× | 1.52–1.62× |

These are serialized, warmed sweeps at 128, 2K, and 4K context with 192
generated tokens, draft ceiling eight, and margin zero. All 24 greedy cases
produce identical token sequences with MTP enabled or disabled. The 12
sampled cases use temperature 0.6 and seed 42; opportunistic MTP samples each
block boundary and uses a verified greedy tail, so its sampling distribution
differs from ordinary per-token sampling.

## What to compare next

- For SSD streaming, record the effective cache and separate cold startup from
  warm-cache inference.
- For multiple sessions, report individual latency and aggregate throughput.
- For MTP, compare ordinary decode with the same prompt and context.
- For distributed inference, keep the model and prompt equal. Resident weights
  on two boards versus streamed weights on one measures capacity as well as
  parallel execution.
