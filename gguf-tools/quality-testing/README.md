# QuarkStar quality testing

Use pinned QuarkStar source code to check inference changes locally. Use
the OpenRouter scorer to compare a GGUF with a hosted model's predictions
on fixed answers.

## Raw-text regression

Run from the repository root. The preparation script verifies the SHA-256
of each source file. If the working copy has changed, it reads the pinned
revision from local Git history. Keep that revision available when testing
a different checkout.

```sh
dir=gguf-tools/quality-testing
out=$dir/local/quarkstar-24ec459
model=gguf/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf
python3 "$dir/fetch_perplexity.py" "$out"
python3 "$dir/perplexity.py" --save "$out/base.json" \
    "$out/q36-engine.txt" "$out/q36-agent.txt" -- \
    ./q36 --vulkan -m "$model" -ctk q8_0 -ctv q4_0
```

All offsets are zero-based bytes at QuarkStar commit
`24ec4592aa572a7c7b86fd706728e9dd7486f4a3`. Both short samples begin
with context from the original source. The long sample covers attention,
cache management and inference code in a separate part of the engine.

| Sample | Source | Offset | Bytes |
| --- | --- | ---: | ---: |
| `q36-engine.txt` | `q36.c` | 606714 | 5032 |
| `q36-agent.txt` | `q36_agent.c` | 308122 | 4667 |
| `q36-long.txt` | `q36.c` | 307639 | 155591 |

### Redis and QuarkStar code comparison

To include the original Redis sorted-set sample, pass a local copy of
`t_zset.c`. The extractor verifies the 6,986 bytes starting at byte 30,612
against the historical sample. It does not download any files.

```sh
python3 "$dir/fetch_perplexity.py" "$out" --redis "$dir/local/perplexity/t_zset.c"
python3 "$dir/perplexity.py" --save "$out/code-q8-q4.json" \
    "$out/redis.txt" "$out/q36-engine.txt" "$out/q36-agent.txt" -- \
    ./q36 --vulkan -m "$model" -ctk q8_0 -ctv q4_0
python3 "$dir/perplexity.py" --baseline "$out/code-q8-q4.json" \
    "$out/redis.txt" "$out/q36-engine.txt" "$out/q36-agent.txt" -- \
    ./q36 --vulkan -m "$model"
```

This compares the explicit baseline with the model's automatic cache.
Keep the per-file scores. The excerpts can be too short to trigger sparse
selection, so measure long prompts separately when testing the index.

### Comparing builds

After rebuilding, compare the same inputs in the same order. The example
fails if pooled log perplexity rises by more than 0.001 nats per target.
Omit `--max-delta` to report the change without a cutoff.

```sh
python3 "$dir/perplexity.py" --baseline "$out/base.json" --max-delta 0.001 \
    "$out/q36-engine.txt" "$out/q36-agent.txt" -- \
    ./q36 --vulkan -m "$model" -ctk q8_0 -ctv q4_0
```

Each file starts a fresh sequence with a 32-token prefix. The runner
checks input hashes, token ID fingerprints, target counts and window
sizes. Keep the weights, backend, engram and KV formats fixed except for
the change under test. Review each file's delta alongside the pooled
result. Pooled log perplexity is total negative log likelihood divided
by total scored tokens. The relative change in perplexity is
`100 * expm1(candidate_avg_nll - baseline_avg_nll)` percent.

For a longer check, run 45 windows of 512 predictions. Replace `--save`
with `--baseline` and the same JSON path for the candidate run.

```sh
python3 "$dir/perplexity.py" --ctx 544 -n 23040 --save "$out/engine-23k.json" \
    "$out/q36-long.txt" -- ./q36 --vulkan -m "$model" -ctk q8_0 -ctv q4_0
```

The runner accepts any raw text. Keep evaluation and calibration data
separate. By default it uses `--ctx 4096` and `--perplexity-all` to score
every target, including the final partial window. It tokenizes the whole
file in memory. Each window resets the session and prefills the preceding
32 tokens. An explicit `-n` requires exactly that many predictions per file.

### Single-board leaderboard

For the five GGUFs listed here, the first 32 tokens cover 145 bytes of
the engine sample and 133 bytes of the agent sample. This leaves 4,887
and 4,534 scored bytes respectively. We verified each tokenizer's decoded
bytes, prefix boundaries and token ID fingerprints. Calculate pooled bits
per byte (BPB) as `(engine_nll + agent_nll) / (9421 * ln(2))`. Lower is
better. Recheck the byte boundaries before adding a new tokenizer.

The 23,040 predictions cover different byte ranges in the long sample.
Use that score for regressions with identical token IDs. The short
samples measure code prediction on two parts of QuarkStar.

On December 21–22, 2026, we ran these GGUFs serially on one AMD
BC-250 with Vulkan, Q8_0 keys and Q4_0 values. Transformer weights and
routed experts were resident, with no expert streaming, distributed
inference or speculative decoding. Qwen4 used its disk-backed Q8_0
engram. Qwen3.6 and Qwen3.8 used the corrected tokenizer.

| Model | Engine BPB | Agent BPB | Pooled BPB | Excerpts log PPL | Engine 23,040 log PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Muse Glimmer 1.5 30B UD-IQ3_XXS | 0.653449 | 0.220572 | 0.445120 | 1.096867 | 0.863395 |
| Inkling 2 Mini GSQ-RCO IQ3_S | 0.665801 | 0.233275 | 0.457641 | 0.843246 | 0.753854 |
| Qwen4 35B-A3B UD-IQ2_XXS | 0.684929 | 0.248922 | 0.475094 | 1.075366 | 0.912282 |
| Qwen3.8 27B GSQ-RCO IQ3_XXS | 0.692671 | 0.249520 | 0.479397 | 1.085106 | 0.943802 |
| Qwen3.6 35B-A3B IQ2_XXS/Q2_K | 0.769104 | 0.320165 | 0.553045 | 1.251807 | 1.068138 |

Each Qwen file scored 2,885 targets on the two excerpts. Inkling
scored 3,544 and Glimmer scored 2,650. In the 45-window engine
run, Qwen scored 72,274 bytes, Inkling 57,611 and Glimmer 82,773.

### Qwen tokenizer check

The earlier Qwen3.6 and Qwen3.8 tokenizer split indentation into single
spaces and split some punctuation differently from the GGUF tokenizer.
On the agent sample it produced 2,090 tokens instead of 1,325. The corrected
path uses the existing Unicode pre-tokenizer and matched llama.cpp's token
IDs for all three QuarkStar inputs.

We ran the same GGUFs and Vulkan settings with the old and corrected
tokenizers. In both runs we scored from byte 145 in the engine sample
and byte 133 in the agent sample. For the old engine sample we subtracted
the first eight predictions from the total to reach byte 145.

| Model | Agent BPB before | Agent BPB after | Pooled BPB before | Pooled BPB after |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8 27B GSQ-RCO IQ3_XXS | 0.333870 | 0.249520 | 0.547741 | 0.479397 |
| Qwen3.6 35B-A3B IQ2_XXS/Q2_K | 0.368992 | 0.320165 | 0.592961 | 0.553045 |

Changing the tokenizer changes the number of predictions. Compare BPB
over the same bytes when evaluating a tokenizer change.

## OpenRouter Reference

### Qwen4 35B-A3B against Alibaba

In December 2026 we replayed 100 saved Alibaba continuations for
`qwen/qwen4-35b-a3b` on a BC-250. QuarkStar and
[llama.cpp](https://github.com/ggml-org/llama.cpp/commit/333ab2e26dcde7a169f85dade54aa1de3845265d)
used [Unsloth UD-IQ2_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/d44f94284f70cc3d40d186a92cefa765ff3c0e0b/UD-IQ2_XXS)
with the Q8_0 engram. Both ran on Vulkan with identical prompt and
continuation IDs, a 4,096-token context and speculative decoding disabled.

| Engine | K/V | Top-1 agreement with Alibaba | Perplexity |
| --- | --- | ---: | ---: |
| QuarkStar | F16/F16 | 89.03% | 1.43504 |
| llama.cpp | F16/F16 | 88.60% | 1.43380 |
| QuarkStar | NVFP4/NVFP4 with FP8 index | 88.90% | 1.44147 |
| QuarkStar | Q8_0/Q4_0 | 88.82% | 1.43760 |
| llama.cpp | Q8_0/Q4_0 | 88.86% | 1.44326 |

Perplexity covers 2,312 visible targets. Top-1 agreement covers 2,289
positions across 99 answers. One answer ended with an extra replacement
character in the provider log, so we excluded that answer from agreement.
All 100 rendered prompt lengths matched the provider's counts. The
provider did not return prompt token IDs.

With F16 caches the engines agreed with each other on 2,185 of 2,312
predictions (94.51%). The longest case was 69 tokens including the answer.

On the two [code excerpts](#raw-text-regression) with Q8_0/Q4_0,
perplexity was 3.03652 in QuarkStar and 3.02300 in llama.cpp. Both
engines scored the same 2,885 tokens after a 32-token prefix per file.

### Qwen3.8 27B against Alibaba

On December 12, 2026, OpenRouter returned 100 answers to `prompts.jsonl`
for `qwen/qwen3.8-27b` with Alibaba as the provider and fallback disabled.
We replayed this fixed set on a single BC-250 with Vulkan, Q8_0 keys,
Q4_0 values and a 2,048-token context. We disabled speculative decoding.
The hosted precision is unknown.

The requests used the system message "Answer the user's request.",
reasoning effort none, temperature 1, top-p 1, top-k 0, up to 48 answer
tokens and five log probabilities per step. The rendered prompts matched
all provider-reported token counts. OpenRouter did not return prompt token
IDs. We checked each answer token against its recorded bytes, excluding
eight terminal markers absent from the visible text.

| Model | Log PPL | Target logprob MAE | Top-1 agreement | Top-5 recall |
| --- | ---: | ---: | ---: | ---: |
| Alibaba on its own answers | 0.567012 | — | — | — |
| GSQ-RCO IQ3_XXS | 0.657073 | 0.212816 | 90.01% | 83.90% |

All 4,375 targets contributed to log perplexity and mean absolute error
(MAE) in nats. The scorer mapped 4,374 top choices and 21,839 of 21,875
top-five entries. These scores measure how well GSQ-RCO predicts
Alibaba's continuations. Free-form answer accuracy requires a separate test.

A Vulkan cross-check with llama.cpp `bbad387cf9` on the same token IDs
gave 0.656779 log PPL for GSQ-RCO. The QuarkStar scorer matched
the NLL from replaying the recorded target IDs on every prompt to nine
decimal places. Before the Qwen tokenizer correction, joining and
re-tokenizing the answers changed the token boundaries in 10 of 100
cases. Regenerate baselines made with the old tokenizer.

### Qwen3.6 hosted reference

Hosted reference model:

```text
qwen/qwen3.6-35b-a3b
```

Local standard model:

```text
gguf/Qwen3.6-35B-A3B-AntirezExperts-IQ2XXS-gateup-Q2K-down-Q8rest.gguf
```

Do not put the API key in commands, scripts, or committed files:

```sh
export OPENROUTER_API_KEY=...
```

Collect short hosted continuations and response metadata from OpenRouter. The
reference is pinned to Parasail FP8 without provider fallback:

```sh
make reference-openrouter
```

The default output is `gguf-tools/quality-testing/local/openrouter/`, which is
ignored by Git. Override `OPENROUTER_MODEL`, `OPENROUTER_OUT`, or
`OPENROUTER_COUNT` when needed.

The collector writes:

```text
gguf-tools/quality-testing/local/openrouter/manifest.tsv
gguf-tools/quality-testing/local/openrouter/prompts/case_*.txt
gguf-tools/quality-testing/local/openrouter/continuations/case_*.txt
gguf-tools/quality-testing/local/openrouter/responses/case_*.json
```

`manifest.tsv` is the input for local scoring. The prompt text is rendered
through the Q36 chat template inside the local scorer, and the OpenRouter
continuation is scored token by token with local logits.

## Muse Glimmer 1.5

Inworld returned no token logprobs on 2026-12-19. Collect the reasoning
continuation and score it locally, excluding the native recipient header.

```sh
dir=gguf-tools/quality-testing
out=$dir/local/muse
python3 "$dir/collect_openrouter.py" --model meta/muse-glimmer-1.5 \
  --provider-order inworld --reasoning-effort low --reasoning-continuation \
  --top-logprobs 0 --max-tokens 28 --out "$out"
make q36-quality-score
"$dir/score_openrouter" gguf/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
  "$out/manifest.tsv" "$out/scores.tsv" 4096 --vulkan \
  --assistant-prefix ' to=self<|message|>' -ctk f16 -ctv f16
```

Across 100 prompts and 2,462 tokens, local F16 KV log perplexity was
**0.279482 nats/token** (perplexity 1.322444). The hosted prompt was eight
tokens longer. These scores measure local likelihood of the continuations.
Comparing logits requires aligned provider probabilities.

## Local Q36 Score

Build the scorer:

```sh
make q36-quality-score
```

Score the mixed model with Vulkan and SSD streaming:

```sh
gguf-tools/quality-testing/score_openrouter \
  gguf/Qwen3.6-35B-A3B-AntirezExperts-IQ2XXS-gateup-Q2K-down-Q8rest.gguf \
  gguf-tools/quality-testing/data/qwen36-openrouter/manifest.tsv \
  gguf-tools/quality-testing/data/qwen36-standard.tsv \
  4096 \
  --vulkan \
  --ssd-streaming \
  --ssd-streaming-cache-experts 10GB \
  --threads 12
```

This path is for the mixed Q36 runtime. It avoids the full-RAM assumption by
using the runtime SSD-streaming mode and a bounded expert cache.

The scorer defaults to F16 keys and values. Pass `-ctk auto -ctv auto`
to score with the model's [runtime defaults](../../docs/KV_CACHE.md#precision).
Use `-ctk q8_0 -ctv q4_0` for the uniform Q8/Q4 control. Keep the cache
formats fixed when comparing engrams.

To compare two local score files:

```sh
python3 gguf-tools/quality-testing/compare_scores.py \
  gguf-tools/quality-testing/data/old.tsv \
  gguf-tools/quality-testing/data/new.tsv
```

Lower `avg_nll` is better. The scorer also reports local-vs-API target-logprob
error, top-logprob coverage and error, top-1 agreement, top-N recall, and
pairwise ordering agreement.

API agreement requires matching bytes at every local token boundary; equal
token counts alone are insufficient. A failed alignment check skips API
agreement while retaining continuation likelihood scoring. Top-1 agreement
accepts any mapped alternative with the maximum reported logprob, counts ties
once, and skips unmappable maxima without substituting a lower-probability token.

## Prompt Set

`prompts.jsonl` is the fixed 100-prompt quality corpus. Its
tool-format cases request a generic JSON schema.
Render it for manual generation checks:

```sh
python3 gguf-tools/quality-testing/render_q36_quality_prompts.py
```

These prompts are for quality checks. The imatrix workflow uses the larger
Q36 imatrix dataset under `gguf-tools/imatrix/dataset/`.

## Strict validation and rendered prompts

The scorer parses logprobs structurally and rejects missing, null, or non-finite
values. Local scoring also rejects any non-finite entry in the full vocabulary.
`--rendered-prompt` treats manifest prompts as already rendered chat text;
`--dump-first-logits FILE` writes the first scoring frontier using hexadecimal
float notation. `--max-cases N` requires at least N manifest cases.

Use `validate_scores.py --help` to validate complete score tables against an
explicit manifest before comparing scores. The validator checks coverage,
uniqueness, counts, finite values, and consistent aggregate rows.

`q36-bench --dump-frontier-logits-dir DIR` writes complete float32 logit vectors
at each prefill frontier. `compare_frontier_logits.py` requires explicit model,
backend, context, quantization, vocabulary, and frontier expectations and checks
every finite float32 bit. Pass directories containing only the frontier JSON
files; its verdict covers those frontiers, not generation quality.

Run the parser and validator regressions with `make test-quality`.
