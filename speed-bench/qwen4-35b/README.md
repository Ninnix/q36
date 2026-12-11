# Qwen4-35B-A3B UD-IQ2_XXS on BC-250

## Engram Q8_0 and IQ4_NL

The Q8_0 engram occupies 21.76 GB on disk. The legacy IQ4_NL shard occupies
11.52 GB. Both are read on demand from SSD. The
[model guide](../../docs/MODELS.md#qwen4-35b-a3b) shows how to select either file.

### OpenRouter reference

Quarkstar with the PLE fix and llama.cpp at `39e0748` scored both engrams
on the BC-250 with Vulkan and F16 KV. The UD-IQ2_XXS transformer weights,
rendered prompts, continuation token IDs, and scoring code were identical.
The saved reference was `qwen/qwen4-35b-a3b` on Alibaba through OpenRouter,
with reasoning disabled, temperature zero, a 24-token limit, and up to
five alternative token logprobs. The scorer evaluated 2,312 continuation
tokens across all 100 prompts in the
[quality corpus](../../gguf-tools/quality-testing/prompts.jsonl).

| Runtime | Engram | Mean NLL | First-token matches | API top-1 agreement | API top-N recall |
|---|---|---:|---:|---:|---:|
| llama.cpp Vulkan | IQ4_NL | 0.33677 | 91/100 | 89.82% | 74.98% |
| llama.cpp Vulkan | Q8_0 | 0.33426 | 92/100 | 89.91% | 75.34% |
| Quarkstar Vulkan | IQ4_NL | 0.33755 | 94/100 | 89.95% | 74.96% |
| Quarkstar Vulkan | Q8_0 | 0.34156 | 91/100 | 89.82% | 75.04% |

API agreement covers the 99 cases with matching token boundaries, or 2,289
tokens. Both aligned comparisons passed `validate_scores.py`. Q8_0 lowered
NLL on 51 prompts in llama.cpp and 47 in Quarkstar. The paired 95% bootstrap
intervals for the Q8_0 minus IQ4_NL NLL difference were
[`-0.00811`, `+0.00289`] for llama.cpp and [`-0.00279`, `+0.01117`] for
Quarkstar, using 10,000 resamples of the prompts. Both intervals include zero.

Before the PLE fix, the same Quarkstar quality run gave mean NLL of 0.33967
with IQ4_NL and 0.34140 with Q8_0.

Both runtimes also scored the same 2,312 tokens with Q8_0 keys and Q4_0
values. This is Quarkstar's default Vulkan cache.

| Runtime | IQ4_NL mean NLL | Q8_0 mean NLL |
|---|---:|---:|
| llama.cpp Vulkan `39e0748` | 0.334504114 | 0.336725672 |
| Quarkstar Vulkan | 0.341411451 | 0.343168607 |

The paired 95% intervals for Q8_0 minus IQ4_NL were
[`-0.00329`, `+0.00772`] for llama.cpp and [`-0.00679`, `+0.00987`]
for Quarkstar. API agreement again covered 99 cases with matching token
boundaries. At a 4,096-token allocation, llama.cpp's logged KV buffers
totaled 43.1 MiB with Q8_0 K and Q4_0 V and 100 MiB with F16 K/V.
The [OpenRouter scorer](../../gguf-tools/quality-testing/README.md)
accepts `-ctk q8_0 -ctv q4_0` for this comparison.

### FP32 projection experiment

This Q8_0 experiment kept FP32 activations in most dense and routed
expert projections on resident BC-250 Vulkan.
The GGUF weights retain their original quantization. The same 100
saved OpenRouter continuations were scored with F16 K/V on Vulkan.

| Runtime and path | Engram | Mean NLL |
|---|---|---:|
| Quarkstar integer-dot path | IQ4_NL | 0.337548588 |
| Quarkstar integer-dot path | Q8_0 | 0.341562102 |
| Quarkstar FP32 projection control | IQ4_NL | 0.339781908 |
| Quarkstar FP32 projections | Q8_0 | 0.335483742 |
| llama.cpp `39e0748` | Q8_0 | 0.334257918 |

FP32 reduced Q8_0 NLL by 1.78% on this corpus. It ran at 18.58 prefill
and 8.92 decode tokens/s at 128 tokens. The generic dense projections
accounted for 94% of prefill GPU time and 84% of decode GPU time. Those
kernels unpack each weight and accumulate in FP64. Q8_0 uses the packed
integer-dot projections by default.

An isolated llama.cpp projection with the same weights and input showed
a 1.64% relative L2 difference between the CPU's Q8_K activation path
and the dequantized reference for the first HC up projection. Vulkan
matched the dequantized reference within `2.5e-7` relative L2. This
identifies an early precision difference. The effect on corpus NLL depends
on the rest of the graph.

Fitting activation scales while preserving the packed integer layout
gave Q8_0 mean NLL of 0.344561 for Q8_K blocks, 0.342236 for Q8_0 blocks,
0.341486 for both, and 0.343362 for the HC gate alone. These trials used
the same 2,312 continuation tokens and F16 K/V. The IQ4_NL baseline was
0.337549.

### Throughput

The local runs kept the UD-IQ2_XXS transformer weights fixed and swapped the
engram on one BC-250 with 16 host threads and the
[story prompt](../../tests/long_context_story_prompt.txt). Vulkan results are
the medians of three warmed runs with alternating arm order, Q8_0 K, Q4_0 V,
and 96 greedy decode tokens per run. CPU used F16 KV and one warmed run per
format with 16 greedy decode tokens. The CPU timings include demand paging.
These throughput measurements predate the PLE rounding change below.

| Backend | Prompt tokens | IQ4_NL prefill tok/s | Q8_0 prefill tok/s | IQ4_NL decode tok/s | Q8_0 decode tok/s |
|---|---:|---:|---:|---:|---:|
| CPU | 32 | 0.87 | 1.73 | 1.50 | 1.47 |
| Vulkan | 128 | 446.18 | 454.54 | 61.44 | 64.60 |
| Vulkan | 4,096 | 468.44 | 467.25 | 62.22 | 62.33 |

The [distributed Q4_K_M measurements](../../docs/DISTRIBUTED.md#qwen4-35b-a3b-ud-q4_k_m)
use the same engram files with a two-board Vulkan pipeline.

Serial F16 K/V comparisons used a 128-token prefill batch, 32 greedy
decode tokens, and a 4,352-token allocation on the same board. The
prefill column counts the new tokens evaluated at each frontier.

| Runtime | Engram | Context | New prefill tokens | Prefill tok/s | Decode tok/s |
|---|---|---:|---:|---:|---:|
| Quarkstar | IQ4_NL | 128 | 128 | 238.53 | 63.51 |
| Quarkstar | Q8_0 | 128 | 128 | 268.56 | 63.83 |
| llama.cpp `39e0748` | Q8_0 | 128 | 128 | 182.45 | 62.99 |
| Quarkstar | IQ4_NL | 2,048 | 1,920 | 457.04 | 60.24 |
| Quarkstar | Q8_0 | 2,048 | 1,920 | 461.68 | 61.69 |
| Quarkstar | IQ4_NL | 4,096 | 2,048 | 426.40 | 60.84 |
| Quarkstar | Q8_0 | 4,096 | 2,048 | 425.76 | 61.34 |
| llama.cpp `39e0748` | Q8_0 | 4,096 | 3,968 | 282.94 | 52.97 |

The Q8_0 run's GPU edge temperature went from 38 to 46 °C. Both Quarkstar
engram runs used 85 MiB of populated K/V at 4,096 tokens. The llama.cpp
4,096-token row timed a longer prefill span. The decode columns use the
same populated context.

### Logit parity

The first difference on the code-completion fixture appeared in the PLE
convolution at zero-based token position 3. Both runtimes read identical
engram rows. Quarkstar summed rounded products in FP64. The llama.cpp
depthwise convolution fused each multiply-add into its FP32 accumulator.
The layer 1 residual differed by up to `5.96e-8`, and the difference grew
through later layers. Qwen4 now uses the fused recurrence on CPU and Vulkan.

| Comparison with Quarkstar CPU | Engram | Steps | Top-64 before | Top-64 after | Max logit error after |
|---|---|---:|---:|---:|---:|
| Quarkstar Vulkan, F16 KV | Q8_0 | 9 | 64/64 | 64/64 | 0 |
| llama.cpp CPU, F16 KV | Q8_0 | 9 | 53–62/64 | 64/64 | 0 |
| llama.cpp CPU, code-completion fixture | IQ4_NL | 2 | 52–56/64 | 64/64 | 0 |

Both llama.cpp comparisons passed strict parity after the change. The
Vulkan PLE kernel test also matched CPU exactly across prompt chunks and
single-token decode. [llama.cpp 39e0748](https://github.com/ggml-org/llama.cpp/commit/39e0748777b8a47d1cf513f5f094fe7fc27f62df)

## Q8/Q4 prefill tuning

The 2,048-input Q4_K projection now shares each weight load across 16
tokens. The 12,288-output projection took 5.87 ms for 512 tokens, down
from 6.46 ms. Packed 16-bit arithmetic also covers the 2,048-input Q6_K
projection. The 8,192-output Q6_K projection fell from 5.15 to 4.13 ms.
Both comparisons preserved every output bit. The first Q8/Q4 attention
change transposed the key bytes and aligned the value blocks in up to
3.5 MiB of the gate buffer for prompts through 4,096 tokens. The persistent
cache still used the original layout. In the 512-token kernel test, the aligned
value blocks reduced dense attention from 7.03 to 6.40 ms and sparse
attention from 9.97 to 9.55 ms, with identical output bits.
Running the Q4_K minimum correction in a separate pass reduced the
512-token projection from 5.88 to 5.19 ms in the same-process kernel test.
The two passes retain the original dot and minimum accumulation orders.
Widening the reusable projection panels reduced the number of Q8_0 and
Q6_K launches for 512-token chunks.

The Q4_K correction now reuses the 32-value activation sums formed during
packing. The layout holds two sums per word in the same buffer. On the
2,048-input, 12,288-output projection at 512 tokens, median kernel time
including packing went from 5.16 ms to 4.85 ms with a separate correction
pass. Combining the dot and correction in one workgroup brought it down
to 4.76 ms and writes the result once. Every output bit matched.

A serial run kept one model resident and alternated the original, packed
and combined kernels. Each arm started with an empty Q8/Q4 cache at
each prompt length and generated 96 greedy tokens. Median prefill rates
are in tokens per second.

| Prompt tokens | Original | Packed sums | Combined |
|---:|---:|---:|---:|
| 128 | 433.31 | 436.93 | 435.82 |
| 2,048 | 510.93 | 514.15 | 516.86 |
| 4,096 | 500.30 | 504.20 | 506.39 |

Decode at 4,096 tokens was 59.75, 59.77, and 59.78 tokens/s, respectively.
All six arms matched the full logits and generated tokens at every
context. All four Vulkan cache formats passed the nine FP16 CPU parity
checks. Peak GPU residency was 11,256 MiB and peak process RSS was 410
MiB. Available shared RAM stayed above 1,690 MiB. GPU temperature peaked
at 58 °C.

The following runs used 4,096 prose tokens and 96 greedy decode steps.
The warmed runs prefilled the full prompt and generated eight tokens,
then cleared the session before timing. Every Quarkstar batch width
reproduced the previous build's 248,320 frontier logits bit for bit.
[llama.cpp a105b1924](https://github.com/ggml-org/llama.cpp/commit/a105b192467c08611c1a00aec4f322bb947275ee)

| Runtime | Prefill batch | Prefill tokens/s | Decode tokens/s | Peak GPU MiB |
|---|---:|---:|---:|---:|
| Quarkstar, previous build | 128 | 422.13 | 58.31 | 11,023.2 |
| Quarkstar | 128 | 437.02 | 58.23 | 11,023.8 |
| Quarkstar | 256 | 458.74 | 58.33 | 11,116.2 |
| Quarkstar, warmed | 512 | 481.45 | 58.73 | 11,295.3 |
| Quarkstar, split Q4_K correction | 256 | 465.67 | 57.21 | 11,121.5 |
| Quarkstar, split Q4_K correction, warmed | 512 | 489.77 | 57.37 | 11,302.0 |
| Quarkstar, wider projection panels, warmed | 512 | 495.31 | 57.28 | 11,305.9 |
| Quarkstar, wider projection panels, warmed repeat | 512 | 493.81 | 57.13 | 11,309.4 |
| Quarkstar, on-demand panels and reused gate buffer, warmed | 512 | 495.87 | 57.31 | 11,304.0 |
| Quarkstar, on-demand panels and reused gate buffer, warmed repeat | 512 | 497.86 | 57.16 | 11,307.2 |
| Quarkstar, aligned key/value panel | 512 | 488.91 | 57.56 | 11,304.7 |
| Quarkstar, aligned key/value panel, warmed | 512 | 500.37 | 57.34 | 11,304.0 |
| Quarkstar, aligned key/value panel, warmed repeat | 512 | 499.53 | 46.54 | 11,305.1 |
| Quarkstar, aligned key/value panel, third warmed run | 512 | 500.38 | 57.47 | 11,303.2 |
| Quarkstar, reused attention partials, warmed | 512 | 500.27 | 57.26 | 11,237.5 |
| Quarkstar, aligned cache rows, warmed | 512 | 500.99 | 57.29 | 11,242.6 |
| Quarkstar, aligned rows with 32-lane subgroups, warmed | 512 | 495.79 | 57.87 | 11,236.2 |
| Quarkstar, updated decode projections, warmed | 512 | 504.51 | 60.41 | 11,235.7 |
| Quarkstar, combined Q4_K correction, warmed | 512 | 505.98 | 60.02 | 11,237.3 |
| Quarkstar, vector-packed expert inputs, warmed | 512 | 517.42 | 59.72 | 11,240.8 |
| llama.cpp | 512 | 502.12 | 58.99 | 11,262.2 |
| llama.cpp, warmed | 512 | 516.86 | 57.50 | 11,331.2 |
| llama.cpp, warmed repeat for vector-packed experts | 512 | 520.43 | 59.02 | 11,329.7 |

The aligned panel's three warmed 4,096-token runs peaked at 55 °C, 61 °C,
and 57 °C. At 2,048 prose tokens, warmed Quarkstar measured 508.85
prefill and 57.52 decode. Warmed llama.cpp measured 544.37 and 60.70.
Peak GPU residency was 11,286.4 MiB and 11,309.0 MiB, respectively. Peak
host RSS was 430.4 MiB and 11,480.6 MiB, respectively. At 128 tokens,
Quarkstar measured 251.60 prefill without warmup and 433.80 after warmup.

At 65,536 tokens, both runs started without warmup. Quarkstar used a
512-token batch and measured 430.77 prefill and 51.47 decode, versus
324.78 and 47.43 for llama.cpp. Peak GPU residency was 11,867.0 MiB
and 11,998.6 MiB, respectively. Quarkstar peaked at 403.9 MiB host RSS
and 58 °C GPU temperature. With aligned K/V through 4,096 tokens, the
65,536-token repeat measured 430.20 prefill and 52.40 decode.

Extending the key/value panel through 16,384 tokens reached 484.63 and
486.37 prefill in alternating runs with the model kept resident. The
4,096-token panel limit measured 473.84 on the first run and 480.52 on its
repeat. All 248,320 frontier logits and all 16 greedy tokens matched.
The longer panel fits in the same gate buffer at a 512-token batch width.
The 16,384-token run with 96 greedy steps and no warmup measured 484.90
prefill and 55.91 decode. The matched llama.cpp run measured 418.36 and
52.47. Peak GPU residency was 11,415.6 MiB and 11,426.8 MiB, respectively.

Vulkan now combines attention in two groups of queries for batches above
256 tokens. At a batch width of 512, the groups reuse 68.5 MiB of
partial-result storage. The previous layout used 137.1 MiB. The same
allocation also serves QSA scoring. Dense and sparse Q8/Q4 kernel tests
produced identical output bits with both layouts. The 512-token sparse
test took 12.04 ms with grouped queries and 11.96 ms with the full
allocation. The warmed 4,096-token model run kept all 248,320 frontier
logits bit-identical and peaked at 54 °C. For that run, the trunk started
with a cold file cache and the benchmark build limited disk read-ahead
to 64 MiB during weight upload.

For Q8/Q4, the gate buffer also fit the aligned K/V panel
through 32,768 cached tokens at a batch width of 512. The 32K sparse
kernel test reduced packing, attention and combination time from 13.26
to 11.74 ms and preserved every output bit. This test used synthetic
queries over the full cache range.

The resident Q8/Q4 path now writes aligned rows directly into the cache.
The FP16 scales and quantized payload retain their exact bits and byte
counts. In a synthetic 64K test with 512 queries, sparse attention and
combination fell from 13.43 to 11.67 ms. With layer 3 of the actual model,
the original rows and aligned rows produced identical residuals at every
tested frontier from 128 through 65,536 tokens and on the next decode step.
The warmed 4,096-token model run matched all 248,320 previous frontier
logits and passed all nine strict parity steps against the FP16 CPU
captures. It peaked at 54 °C and 406.1 MiB host RSS. The same process
replayed the captures before warmup and timed a fresh session.
At 16,384 tokens without warmup, aligned rows measured 480.08 prefill
and 56.04 decode with 11,347.5 MiB peak GPU residency. The previous
panel build measured 484.90 and 55.91 with 11,415.6 MiB. All 248,320
frontier logits matched bit for bit.
Using 32-lane subgroups with aligned rows reduced the 512-query sparse
attention test at 64K from 11.74 to 11.05 ms. The single-query test at
64K fell from 99.4 to 94.9 microseconds. Both matched every output bit.
In an alternating warmed run with one resident model, 64-lane subgroups
measured 502.04 prefill twice and 57.84 decode on the completed sample.
The two completed 32-lane samples measured 504.27 and 504.39 prefill,
with 58.14 and 58.04 decode. All four prefill frontiers and the three
completed 96-token sequences had matching checksums. The memory guard
stopped the process during decode of the fourth sample.

### Routed-expert prefill

In the 4,096-token Q8/Q4 profile with 512-token batches, routed expert
projections accounted for 2.17 seconds of the 7.96 seconds attributed
to GPU kernels. Each dot-product lane now loads its four activation
pairs together. The input panel and resident weights keep their original
byte counts. In the 512-token kernel tests, including packing, median
times dropped by 5.8–9.7% across all six gate, up and down tensor shapes.
Every output bit matched at the tested sizes from 32 to 512 tokens.

A serial A/B/B/A run shared one resident model and cleared the cache
before each prompt. Each prefill was followed by 96 greedy tokens.
Median rates are in tokens per second.

| Prompt tokens | Before prefill / decode | After prefill / decode |
|---:|---:|---:|
| 128 | 437.45 / 62.52 | 444.61 / 62.54 |
| 2,048 | 517.25 / 60.00 | 521.17 / 60.00 |
| 4,096 | 506.72 / 59.75 | 517.23 / 59.86 |

The two updated 2,048-token samples measured 514.16 and 528.18 prefill.
All arms matched the full logits and generated tokens at every context.
F16/F16, Q8/Q8, Q8/Q4, and Q4/Q4 each passed nine checks against the
FP16 CPU reference. Peak GPU residency was 11,260 MiB, peak process RSS
was 439 MiB, and shared-system available memory stayed above 1,878 MiB.
The GPU peaked at 55 °C.

The production run and the fresh llama.cpp run verified identical
4,096-token prompts. Both started with a cold model file cache and warmed
up inference with eight decode steps. The 96 measured greedy steps
produced different sequences across engines. Both runs peaked at 51 °C,
and shared-system available memory stayed above 2,013 MiB across the two
runs. Quarkstar matched all 248,320 logits from its alternating test.

## Plain decode projections

The Q4_K decode projection now unpacks each block's scales before the dot
loop and applies both minimum corrections together on the four lanes
that own them. The 2,048-input, 12,288-output kernel took 46.9 microseconds
in the last alternating sample, down from 62.3. The HC residual mix uses
the same grouping and the correctly rounded reciprocal already used by
the router. Its final input sample took 16.2 microseconds, down from 19.35.

The Q6_K decode projection accumulates two exact four-group partials and
combines them as integers before applying the original correction.
The 4,096-input, 2,048-output kernel took 47.9 microseconds at the median,
down from 54.4. All three kernel tests matched every output bit.

A serial A/B/B/A test shared one resident model and reset the context
before each 2,048- or 4,096-token Q8/Q4 prefill. Each run then generated
96 greedy tokens. Median rates are in tokens per second.

| Prompt tokens | Before prefill / decode | After prefill / decode |
|---:|---:|---:|
| 2,048 | 511.67 / 57.83 | 511.67 / 60.06 |
| 4,096 | 501.24 / 57.59 | 501.13 / 59.79 |

All four arms matched the full logits and generated tokens at both
contexts. F16/F16, Q8/Q8, Q8/Q4, and Q4/Q4 each passed nine checks
against the FP16 CPU reference. Peak GPU residency was 11,257 MiB,
peak process RSS was 421 MiB, and shared-system available memory stayed
above 1,657 MiB. GPU temperature peaked at 56 °C.

A separate production run started with a cold model file cache and warmed
up inference before timing 4,096 tokens. All 248,320 logits matched the
alternating run. Weight upload took 32.77 seconds. Available shared
memory stayed at or above 1,799 MiB, process RSS peaked at 448 MiB, and
the GPU peaked at 52 °C. The process had zero resident MTP or n-gram pages.

## Current resident Vulkan comparison

Each process starts with an empty KV cache and generates 96 greedy non-EOS
tokens. Both runtimes use the same model and prompt tokens. Quarkstar uses
128-token prefill batches and llama.cpp uses up to 512. GPU temperature peaks
were 48–52 °C at 4,096 tokens and 54–56 °C at 65,536 tokens. Rates are tokens
per second. Memory columns show per-process peak resident GPU allocation and
peak CPU RSS in MiB.
[llama.cpp a105b1924](https://github.com/ggml-org/llama.cpp/commit/a105b192467c08611c1a00aec4f322bb947275ee)

| Prompt tokens | K/V | Quarkstar prefill / decode | llama.cpp prefill / decode | Quarkstar GPU / RSS | llama.cpp GPU / RSS |
|---:|---|---:|---:|---:|---:|
| 128 | F16/F16 | 325.02 / 61.81 | 180.66 / 62.26 | 10,960.5 / 436.7 | 10,911.8 / 11,480.8 |
| 2,048 | F16/F16 | 423.62 / 59.28 | 509.98 / 62.46 | 11,032.1 / 427.7 | 11,283.1 / 11,480.3 |
| 4,096 | F16/F16 | 429.18 / 58.83 | 526.75 / 59.95 | 11,075.4 / 435.5 | 11,337.3 / 11,480.8 |
| 4,096 | Q8/Q8 | 410.21 / 58.67 | 528.99 / 60.81 | 11,034.4 / 434.8 | 11,271.2 / 11,480.3 |
| 4,096 | Q8/Q4 | 422.13 / 58.31 | 502.12 / 58.99 | 11,023.2 / 435.4 | 11,262.2 / 11,479.4 |
| 4,096 | Q4/Q4 | 409.55 / 58.23 | 501.63 / 60.04 | 11,011.5 / 390.8 | 11,236.4 / 11,466.2 |
| 65,536 | F16/F16 | 395.59 / 53.26 | 393.34 / 47.66 | 12,352.9 / 433.3 | 12,987.4 / 11,480.2 |
| 65,536 | Q8/Q8 | 393.47 / 53.15 | 391.70 / 44.77 | 11,748.2 / 447.1 | 12,224.5 / 11,480.9 |
| 65,536 | Q8/Q4 | 391.95 / 52.74 | 324.78 / 47.43 | 11,586.2 / 402.8 | 11,998.6 / 11,480.5 |
| 65,536 | Q4/Q4 | 394.16 / 52.81 | 313.76 / 44.31 | 11,426.7 / 436.6 | 11,758.3 / 11,480.4 |

The first 4,096-token F16 run measured 368.19 prefill and 59.04 decode.
The table gives the repeat at the same batch size. At 192 and 256 tokens
per batch, F16 prefill reached 441.78 and 443.31 tokens/s. Decode stayed
near 59 tokens/s and GPU residency increased by about 90 MiB in both runs.

## Initial resident Vulkan measurements

Quarkstar Vulkan and llama.cpp Vulkan use the same two GGUF shards, raw
story prefix, and 32 greedy non-EOS decode steps. Each process starts
with an empty KV cache. Prompt lengths are 128, 2,048 and 4,096 tokens.
Each engine runs the four K/V pairs F16/F16, Q8_0/Q8_0, Q8_0/Q4_0 and
Q4_0/Q4_0. All model runs execute serially.

Quarkstar was built from the Qwen4 changes on `bb60f42`. The llama.cpp
reference is [a4e5552dbb](https://github.com/ggml-org/llama.cpp/commit/a4e5552dbbb8128d5a3335b7dafba40a45a24eac).
Its driver uses the upstream C API to time the same prose and greedy decode
loop as q36-bench. Both Vulkan runs use a resident trunk, lazy n-gram access
and disabled MTP. llama.cpp batches up to 512 prompt tokens. The resident Quarkstar run uses
128-token prefill batches, the Inkling packed K projection, four query heads per attention span workgroup and single-token decode.

Rates are tokens per second. The CSV includes 128-token and 2,048-token runs, memory samples and temperatures. [Full measurements](bc250.csv)

| 4,096-token K/V | Quarkstar prefill | llama.cpp prefill | Quarkstar decode | llama.cpp decode | Quarkstar GPU MiB | llama.cpp GPU MiB |
|---|---:|---:|---:|---:|---:|---:|
| F16/F16 | 345.8 | 524.3 | 56.4 | 58.7 | 11092.4 | 11338.4 |
| Q8/Q8 | 330.2 | 521.1 | 48.9 | 57.8 | 11060.9 | 11277.8 |
| Q8/Q4 | 325.9 | 499.3 | 51.8 | 58.0 | 11050.5 | 11260.0 |
| Q4/Q4 | 320.8 | 500.4 | 54.2 | 56.3 | 11033.5 | 11247.6 |

## Correctness

The production CPU used FP16 K/V for all comparisons. The three short
fixtures cover an Italian fact, code completion and reasoning, with nine
teacher-forced steps in total. Each Vulkan run matched every CPU top token.
The overlaps below are the minimum across the nine steps. The error is the
largest absolute logit difference among the CPU's top 20 tokens.

| Vulkan K/V | Passed | Top 5 | Top 20 | Top 64 | Max top-20 error |
|---|---:|---:|---:|---:|---:|
| F16/F16 | 9/9 | 5 | 20 | 64 | 0.00000191 |
| Q8/Q8 | 9/9 | 4 | 17 | 53 | 1.40741 |
| Q8/Q4 | 9/9 | 4 | 15 | 54 | 2.04246 |
| Q4/Q4 | 9/9 | 4 | 15 | 52 | 2.35960 |

Run `make test-qwen4-kv-parity` to repeat the four comparisons serially.
Run the same target with `Q36_TEST_SSD_STREAMING=1` to exercise the expert cache.
Quarkstar CPU also passed all nine steps against the pinned llama.cpp CPU build.
The newer upstream revision passed the same nine steps. [llama.cpp a105b1924](https://github.com/ggml-org/llama.cpp/commit/a105b192467c08611c1a00aec4f322bb947275ee)
The pinned llama.cpp Vulkan build matched the CPU's top token at all nine steps
in every cache format. Each format passed eight of the nine full overlap checks.

## What accounts for the Vulkan gap

The BC-250 reports FP16 arithmetic, 64 KiB of workgroup shared memory and
software integer dot products. The largest measured prefill difference is
the 2,048-input, 12,288-output Q4_K projection in the 30 recurrent layers.
In a 512-token section of the same story, llama.cpp took 3.46 ms for one
projection after warmup. Quarkstar took about 8.8 ms across four 128-token
tiles before its signed 16-bit change. That difference contributed about
160 ms per 512 tokens. llama.cpp reported an FP16-accumulating matrix
pipeline and shares weight and activation tiles across the workgroup.
Quarkstar now combines two tokens' Q4_K dot products into signed 16-bit
lanes. A four-product integer sum fits in each lane. The block scales
and eight CPU accumulation chains keep their original precision and order.
Six alternating 2K runs with the model kept resident gave median prefill
rates of 353.79 before and 371.44 after the change. [llama.cpp Vulkan matrix kernel](https://github.com/ggml-org/llama.cpp/blob/a4e5552dbbb8128d5a3335b7dafba40a45a24eac/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp)

The separate Q4_K decode pipeline processes two output rows together.
The 2,048-by-12,288 projection took about 57 µs, down from 77 µs in an
alternating kernel benchmark, with all output bits preserved. Prefill
shares input loads across two output rows when a tile has at least 64
tokens. The 128-token projection fell from 1.94 ms to 1.84 ms.
Separating the minimum correction into its own pass within that workgroup
raised measured F16 prefill from 392.91 to 398.37 tokens/s at 4,099 tokens.
All frontier logits and 64 greedy tokens matched in the alternating runs.

Specializing the four-token and eight-token routed expert tiles reduced
their register use. In four alternating F16 runs at 4,099 tokens, median
prefill increased from 406.77 to 422.36 tokens/s. All frontier logits and
64 greedy tokens matched in every run.

The 4,096-input Q6_K prefill projection packs two tokens into signed
16-bit lanes and shares their activation loads across two output rows.
In alternating tests of a 2,048-output matrix, the warmed kernel took
about 549 µs for 128 tokens and 2.08 ms for 512 tokens, down from 684 µs
and 2.65 ms. Every output bit matched at both batch sizes. The runtime
selects the original exact kernel when the packed shader is unavailable.
In the 4,096-token F16 GPU profile, the full set of K-quant projection
tiles took 3.12 seconds and the routed expert tiles took 2.74 seconds.
The earlier profile recorded 3.29 and 3.05 seconds for the same work.

Vulkan reads the following prompt batch's n-gram rows while the GPU
processes the current batch. At 8,193 F16 tokens, the projection change
and overlapping disk reads brought median prefill from 339.85 to
359.88 tokens/s in alternating resident runs. The frontier logits and
64 greedy tokens matched in every arm, including after an interruption
and resume. At the default 128-token batch size the temporary host
buffer holds 1 MiB of decoded rows.

| 4,096-token K/V with overlapped disk reads | Quarkstar prefill | llama.cpp prefill | Quarkstar decode | llama.cpp decode |
|---|---:|---:|---:|---:|
| F16/F16 | 371.81 | 524.30 | 57.64 | 58.73 |
| Q8/Q8 | 366.37 | 521.10 | 55.43 | 57.78 |
| Q8/Q4 | 364.87 | 499.26 | 55.92 | 58.05 |
| Q4/Q4 | 358.38 | 500.44 | 56.37 | 56.27 |

vLLM's AMD runtime pools four index keys, retains the incomplete group and
selects sparse-attention blocks on the GPU. Quarkstar now stores three raw
rows and one FP32 pooled key per complete four-token block per attention
layer. The GPU selects the 512 highest-scoring blocks, with ties resolved
in token order. At 1,024 blocks the selection kernel took 15.8 µs, down
from 32.9 µs. Its results matched CPU sorting through 65,536 blocks.
These are source comparisons for vLLM. The measured engines on this board
are Quarkstar Vulkan and llama.cpp Vulkan. [vLLM AMD QSA indexer](https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/vllm/models/qwen4_exp/amd/qsa_indexer.py) · [vLLM AMD selector](https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/vllm/models/qwen4_exp/amd/ops/qsa.py)

vLLM's AMD runtime also folds the previous hyperconnection residual
addition into the next RMS normalization and uses a small-batch AITER
path. On this board, a Vulkan prototype of the residual and RMS fusion
preserved every output bit. It took 10.3 µs at one token versus 9.3 µs
for the separate dispatches in the same test. The current RMS kernel
assigns four of the original FP64 sum chains to each lane.
Median F16 prefill at 4,099 tokens rose from 403.85 to 410.22 tokens/s
with identical frontier logits and 64 greedy tokens. [vLLM AMD hyperconnections](https://github.com/vllm-project/vllm/blob/a4355878766db3707ffde3fe45b918ff3950309f/vllm/models/qwen4_exp/amd/hyperconnection.py)

The following F16 runs used 12,288 prompt tokens and 32 generated tokens.
Both native measurements preceded the signed 16-bit matrix change.

| Runtime | Prefill tokens/s | Decode tokens/s | Peak GPU MiB | Peak process RSS MiB |
|---|---:|---:|---:|---:|
| Quarkstar before GPU selection and compact keys | 286.06 | 43.01 | 11,302.5 | 415.3 |
| Quarkstar with GPU selection and compact keys | 314.41 | 44.50 | 11,258.4 | 421.4 |
| llama.cpp | 498.40 | 57.93 | 11,524.0 | 11,464.7 |

Three alternating, fresh-process 4,096-token F16 runs before the compact
index change gave median prefill/decode rates of 336.23/52.24 for Quarkstar
and 527.33/59.27 for llama.cpp. Each run generated 32 tokens. Decode varied
from 47.60 to 54.58 for Quarkstar and from 57.07 to 59.28 for llama.cpp.

## Longer contexts

The latest prefill path computes FP32 index scores with an error bound.
It recomputes scores close enough to change selection using the original
FP64 reduction. At 24,576 tokens, alternating runs at a fixed 128-token
batch width moved median prefill from 310.16 to 333.51 tokens/s. All
248,320 output logits matched bit for bit at the benchmark frontier.
The kernel test also checks ties and partial four-token blocks.

Exact index scoring now folds the first two reduction stages into each
lane. At 65,536 tokens, a 640-step Q8/Q4 teacher-forced comparison
alternated between the original and eight-lane kernels after one
shared prefill. The warmed 64-step segments went from a median of
46.99 to 48.09 tokens/s.

The next build shared an index key across four prefill queries, narrowed
decode selection to the cutoff histogram bin, and processed four GDN
state columns per lane. At 24,577 Q8/Q4 tokens, a serial run measured
369.45 prefill and 51.46 decode with 64 generated tokens. The previous
build measured 349.05 and 48.22. The 248,320 frontier logits matched
bit for bit.

With the paired key loads, fused GDN input and striped cache stores,
the same 24,577-token run reached 383.53 prefill and 50.68 decode.
Its frontier logits were identical to the earlier runs.

Fusing the routed SwiGLU with Q8_K activation packing and combining the
routed and shared expert outputs in the residual kernel raised that run
to 389.60 prefill and 52.41 decode. All 248,320 frontier logits remained
identical.
The specialized expert tiles also produced identical frontier logits
after restoring the 24,545-token checkpoint and extending it by 32
tokens in Q8/Q4.

Using the histogram cutoff for batched selection increased median Q8/Q4
prefill at 65,536 tokens from 360.98 to 365.68 tokens/s. Four alternating
runs produced identical frontier logits and 64 greedy tokens.
Coalesced loads now gather the cutoff bin in one pass. Selection builds
per-lane masks and scatters only the winning blocks in token order. In
an alternating 640-step teacher-forced run at the same context length,
warmed 64-token segments rose from 51.72 to about 52.8 decode tokens/s.
The test with random scores, ties and partial blocks matched the original
selection exactly.

Starting cutoff refinement as soon as the prompt exceeds 512 complete
index blocks raised median F16 prefill from 391.73 to 396.11 tokens/s
at 4,099 tokens, from 379.26 to 389.10 at 8,193, and from 379.20 to
385.26 at 12,289. Each comparison alternated six runs with the model
resident and preserved the frontier logits and 64 generated tokens.

F16 prefill now reads two adjacent value channels per lane. In alternating
runs, median prefill increased from 388.41 to 401.39 tokens/s at 4,099 tokens,
from 377.67 to 392.91 at 16,385, and from 372.37 to 386.91 at 32,768.
All frontier logits and 64 greedy tokens matched at each context length.
The paired loads also raised median prefill at 16,385 tokens by roughly
1% for Q8/Q8, Q8/Q4 and Q4/Q4, with identical logits and generated tokens.

These are serial fresh-process runs with 32 greedy decode steps.
The earlier Quarkstar build used 128-token batches. The optimized build
used 256-token batches, both GPU selection passes and final-layer
cropping. The run with eight-lane scoring used 128-token batches.
The prompt bytes and llama.cpp build were shared.

| Prompt tokens | K/V | Runtime | Prefill tokens/s | Decode tokens/s | Peak GPU MiB | Peak process RSS MiB |
|---:|---|---|---:|---:|---:|---:|
| 16,384 | F16/F16 | Quarkstar before cutoff refinement | 318.18 | 50.49 | 11,345.1 | 444.8 |
| 16,384 | F16/F16 | Quarkstar with cutoff refinement | 346.91 | 47.40 | 11,432.5 | 406.5 |
| 16,384 | F16/F16 | llama.cpp | 484.88 | 56.24 | 11,656.6 | 11,465.2 |
| 32,768 | F16/F16 | Quarkstar before cutoff refinement | 292.44 | 44.05 | 11,684.4 | 447.5 |
| 32,768 | F16/F16 | Quarkstar with cutoff refinement | 332.59 | 42.33 | 11,775.7 | 426.1 |
| 32,768 | F16/F16 | llama.cpp | 426.25 | 51.30 | 12,107.1 | 11,466.4 |
| 65,536 | F16/F16 | Quarkstar before cutoff refinement | 249.95 | 33.06 | 12,366.9 | 401.7 |
| 65,536 | F16/F16 | Quarkstar with cutoff refinement | 303.85 | 34.06 | 12,459.3 | 415.0 |
| 65,536 | F16/F16 | llama.cpp | 393.49 | 46.45 | 12,989.9 | 11,466.6 |
| 65,536 | Q8/Q4 | Quarkstar before cutoff refinement | 250.25 | 33.19 | 11,601.0 | 420.2 |
| 65,536 | Q8/Q4 | Quarkstar with cutoff refinement | 301.21 | 39.39 | 11,695.5 | 448.3 |
| 65,536 | Q8/Q4 | Quarkstar with eight-lane scoring and overlapped disk reads | 328.59 | 40.28 | 11,591.8 | 425.2 |
| 65,536 | Q8/Q4 | llama.cpp | 324.89 | 38.56 | 11,998.3 | 11,466.2 |

Two repeats of the last Q8/Q4 comparison put Quarkstar at 327.55–328.64
in prefill and 42.47–42.87 in decode. llama.cpp reached 321.76–323.58
and 45.24–46.51. Quarkstar's peak GPU residency in both repeats was
about 11,592 MiB, roughly 400 MiB lower than llama.cpp.

Both engines generated 96 tokens from the same 65,536-token Q8/Q4 prompt
in the next comparison. Quarkstar's tiled index scoring, cutoff-bin
selection and four-column GDN kernel reached 348.07 prefill and 46.59
decode at 11,595 MiB peak GPU residency and 415 MiB peak process RSS.
llama.cpp reached 323.53 and 47.26 at 11,999 MiB GPU and 11,466 MiB RSS.
At F16/F16 the same comparison reached 342.63 prefill and 44.52 decode
for Quarkstar, and 393.47 and 47.69 for llama.cpp. Peak GPU residency
was 12,364 MiB and 12,986 MiB respectively.

The next 65,536-token comparison used vectorized RMS, decode cache headroom
and the coalesced selector. Each process generated 96 greedy tokens.
GPU temperatures peaked at 55 °C. Quarkstar's allocation tracker recorded
600 MiB less at peak for Q8/Q4 and 1,360 MiB less for F16/F16 once the first
decode step stopped resizing the prompt cache. [llama.cpp a105b1924](https://github.com/ggml-org/llama.cpp/commit/a105b192467c08611c1a00aec4f322bb947275ee)

| 65,536-token K/V | Quarkstar prefill | llama.cpp prefill | Quarkstar decode | llama.cpp decode | Quarkstar GPU MiB | llama.cpp GPU MiB | Quarkstar RSS MiB | llama.cpp RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F16/F16 | 377.31 | 393.34 | 53.07 | 47.66 | 12,357.5 | 12,987.4 | 418.3 | 11,480.2 |
| Q8/Q4 | 373.18 | 324.78 | 52.55 | 47.43 | 11,588.5 | 11,998.6 | 435.1 | 11,480.5 |

The default prefill batch remains 128 tokens. In the 4,096-token F16
run, doubling the batch to 256 moved prefill from 351.26 to 354.35 tokens/s
and added 177 MiB of peak GPU residency. A batch of 512 reached 368.31
tokens/s and added 295 MiB. The runtime accepts either override through
`--prefill-chunk` and the layer tests cover 512 tokens.

## Run a Quarkstar measurement

```sh
make gpu
model=gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
prompt=tests/long_context_story_prompt.txt
./q36-bench --vulkan -m "$model" --prompt-file "$prompt" \
  --ctx-start 4096 --ctx-max 4096 --gen-tokens 96 --threads 16 -ctk q8_0 -ctv q4_0
```

The 64K comparisons used the first 65,536 tokens of this corpus, with
SHA-256 `87b1a0e60544d356b2ad88db3182a49307bf23c1d3387cfcb5d3a02e48d9354d`.

```sh
prompt=$(mktemp)
vectors=tests/test-vectors/qwen3.6-35b-a3b/prompts
cat tests/long_context_story_prompt.txt > "$prompt"
for part in "$vectors/long_memory_archive.txt" tests/long_context_security_prompt.txt "$vectors/long_code_audit.txt"; do
  printf '\n\n' >> "$prompt"
  cat "$part" >> "$prompt"
done
./q36-bench --vulkan -m "$model" --prompt-file "$prompt" \
  --ctx-start 65536 --ctx-max 65536 --gen-tokens 96 --threads 16 -ctk q8_0 -ctv q4_0
```

The CPU correctness check uses F16 KV and 16 threads. Run
`make test-qwen4-llama-parity` with `LLAMA_CPP_DIR` and `LLAMA_BUILD_DIR`
pointing to the source and build directories of an external llama.cpp CPU build.
The CPU loader maps the GGUF read-only and faults in weights as inference
accesses them. Only resident Vulkan stages the full trunk at startup.

## Memory measurements

The machine has an AMD BC-250 with 8 CPU cores, 16 hardware threads and
14.90 GiB of unified memory available to Vulkan. Before each measurement,
the benchmark reader warmed the 10.61 GiB trunk and released cached pages
for the draft head and the n-gram shard. This measures warm file-backed
inference. Weight loading, tokenization and session setup precede the timers.
Peak memory includes startup.

In normal Vulkan mode Quarkstar uploads 881 tensors, including the token
embedding and every routed expert, totaling 10.558 GiB. The embedded MTP
head occupies 464.24 MiB on disk. The second shard holds the 10.73 GiB
n-gram table. Each token reads sixteen 72-byte rows from that file.
During Qwen4 Vulkan startup, the disk reader stays within a 64 MiB
read-ahead window, down from 512 MiB, and releases uploaded source pages.
The early 89–150 MiB measurements came from a path that read each matrix
through staging buffers and bypassed the expert cache. Qwen4 SSD streaming
now uses the resident shared weights and the same budgeted routed-expert
cache as the Qwen3 MoE runtime. The 128-token F16 run uploaded 1.89 GiB
of shared weights, loaded 5,440 experts and recorded 45,760 cache hits.
It reached 7.36 prefill and 14.51 decode tokens/s at 7,441 MiB peak GPU
residency and 448 MiB peak RSS. The process had zero resident MTP or
n-gram pages. With a 128-slot limit, a separate run recorded 11,132 evictions.
Cached GGUF expert rows use the resident kernels' dot-product and
reduction order. SSD streaming passed all nine CPU parity checks in
each of the four cache formats. F16 maximum absolute logit error was
below 0.000004.

- Process peak RSS is the high-water mark from `/proc/PID/status`. Its
  file-backed component can include reclaimable model pages.
- GPU memory is peak per-process resident VRAM plus GTT from AMD DRM
  `fdinfo`. These allocations share system RAM on the BC-250. Adding peak
  RSS and peak GPU bytes can count the same memory twice.
- Model file-cache residency comes from `mincore`. Draft-head process
  residency comes from `/proc/PID/pagemap` over complete pages belonging
  exclusively to the 30 draft tensors. Pages shared with trunk weights at
  the two boundaries are excluded.
- The reference ran with `load_mtp=false` and lazy embeddings. During its
  4,096-token F16 Vulkan run, 427 MiB of draft-head file pages were briefly
  present in its CPU mapping. The n-gram shard ended with 70 MiB in the
  system file cache.
- Quarkstar's KV byte count is the allocation at the end of prefill. The
  buffers grow on demand up to the context limit, which covers the
  prompt, generated tokens and one extra position. When a Qwen4 prompt
  needs a larger cache, Vulkan prefill also reserves room for up to
  128 decode tokens. The QSA index, GDN state and other work buffers
  are separate.
- The 10 full-attention layers store 512 key and 512 value elements per
  token. At 4,096 cached positions this is 80 MiB for F16/F16, 42.5 MiB
  for Q8/Q8, 32.5 MiB for Q8/Q4 and 22.5 MiB for Q4/Q4, including block
  scales. The CPU and Vulkan F16 cache rows use the same FP16 rounding.
- The comparison tables report individual runs. The alternating tests report
  medians. GPU and CPU temperatures are sampled from hwmon. The process and
  device samples are taken during each run. Short-lived peaks can fall between
  samples.
