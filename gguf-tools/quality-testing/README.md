# Q36 Quality Testing

Use raw text to compare inference changes locally or replay hosted model
continuations with the OpenRouter scorer.

## Raw-text regression

The [ds4 Mistral 5 quality checks](https://github.com/antirez/ds4/blob/main/docs/MISTRAL5.md#quality-checks)
give byte offsets for two samples. From the repository root, fetch the
sources once and save a baseline with the reference build.

```sh
dir=gguf-tools/quality-testing
out=$dir/local/perplexity
model=gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
python3 "$dir/fetch_perplexity.py" "$out"
python3 "$dir/perplexity.py" --save "$out/base.json" \
    "$out/redis.txt" "$out/agent.txt" -- ./q36 --vulkan -m "$model"
```

The fetcher checks the SHA-256 of each source and reuses local copies.
Offsets are zero-based and lengths are in bytes.

| Sample | Source revision | Offset | Length |
| --- | --- | ---: | ---: |
| `redis.txt` | [Redis src/t_zset.c](https://github.com/redis/redis/blob/6a5fee67583480de1fec323649f43fd000001b49/src/t_zset.c) | 30612 | 6986 |
| `agent.txt` | [ds4_agent.c](https://github.com/antirez/ds4/blob/e87db232f5a69b99e62ae00e659d3d18ff6b69d3/ds4_agent.c) | 379202 | 3426 |

GitHub could not resolve the documented agent revision `94b1ca84`. The
fetcher uses `e87db232`, the public commit that introduced those instructions.
The agent excerpt may differ from the original. Qwen4 also uses a different
tokenizer, so the Mistral token counts and scores do not apply.

After rebuilding with a candidate change, run the same inputs in the
same order. The example fails if pooled log perplexity increases by more
than 0.001 nats per token. Choose a tolerance for your experiment or omit
`--max-delta` to report the change without a cutoff.

```sh
python3 "$dir/perplexity.py" --baseline "$out/base.json" --max-delta 0.001 \
    "$out/redis.txt" "$out/agent.txt" -- ./q36 --vulkan -m "$model"
```

The runner scores files serially, each with a fresh 32-token prefix.
It checks file hashes, token ID fingerprints, target counts and window
sizes. Keep the model, backend, engram and KV formats fixed except for the
change under test. Record the build and runtime settings with the results.
Review each file's delta as well as the total. The total is the sum of
negative log probabilities divided by the number of predictions. The
relative change in perplexity is `100 * expm1(candidate_avg_nll - baseline_avg_nll)` percent.

For a longer check, use 45 windows of 512 targets from the start of the
pinned Redis source. This is a QuarkStar corpus with the same target count
as ds4's 23,040-prediction run. The original held-out data is unknown.

```sh
python3 "$dir/perplexity.py" --ctx 544 -n 23040 --save "$out/redis-23k.json" \
    "$out/t_zset.c" -- ./q36 --vulkan -m "$model"
```

Any raw text files can replace these samples. Keep evaluation text separate
from calibration data. The runner defaults to `--ctx 4096` and uses
`--perplexity-all` to score all targets, including the final partial window.
It tokenizes a whole file in memory. Each window resets the session and
prefills the preceding 32 tokens. An explicit `-n` requires exactly that
many predictions per file and fails if a file is too short.

### Qwen4 reference run

On 2026-12-21 the commands above used the inference engine at `21e314b`
with the new CLI on one AMD BC-250 (RADV Vulkan). The resident Qwen4-35B-A3B
UD-IQ2_XXS model used the disk-backed Q8_0 engram, Q8_0 keys and Q4_0
values. Both excerpts matched the original single-window scorer to nine
decimal places.

| Input | Context | Targets | Avg NLL | Perplexity |
| --- | ---: | ---: | ---: | ---: |
| Redis excerpt | 4096 | 2145 | 0.564227152 | 1.758088522 |
| Agent excerpt | 4096 | 924 | 0.795361802 | 2.215242331 |
| Both excerpts pooled | 4096 | 3069 | 0.633816079 | 1.884789378 |
| Redis from byte zero | 544 | 23040 | 0.869991374 | 2.386890265 |

The longer run overlaps the Redis excerpt. Compare each row with its
counterpart on the candidate build.

### Single-board leaderboard

On 2026-12-21 we ran six more GGUFs one at a time on the same BC-250,
using Vulkan, Q8_0 keys and Q4_0 values. Transformer weights and routed
experts ran resident. Input embeddings used the normal memory-mapped
lookup. Expert streaming, distributed inference and speculative decoding
were off. The table includes the earlier Qwen4 run for comparison.

Models split the same code into different tokens. For the ranking we
measured bits per byte (BPB) on exactly the same 10,162 target bytes.
The last two columns give log perplexity in nats per token with the
original 32-token prefix. Lower is better in every column.

| Model | Redis BPB | Agent BPB | Pooled BPB | Excerpts log PPL | Redis 23,040 log PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B-A3B UD-IQ2_XXS | 0.253099 | 0.319739 | 0.274818 | 0.633816 | 0.869991 |
| Muse Glimmer 1.5 30B UD-IQ3_XXS | 0.270684 | 0.288312 | 0.276429 | 0.686566 | 0.948901 |
| Inkling 2 Mini UD-IQ3_XXS | 0.319706 | 0.305108 | 0.314948 | 0.621880 | 0.967248 |
| Inkling 2 Mini GSQ-RCO IQ3_S | 0.321122 | 0.303405 | 0.315348 | 0.622046 | 0.990014 |
| Qwen3.8 27B GSQ-RCO IQ3_XXS | 0.344349 | 0.419921 | 0.368980 | 0.625429 | 1.063291 |
| Qwen3.6 35B-A3B IQ2_XXS/Q2_K | 0.334818 | 0.451820 | 0.372952 | 0.631389 | 0.956080 |
| Qwen3.8 27B UD-IQ3_S | 0.348621 | 0.515638 | 0.403055 | 0.683370 | 1.137019 |

For BPB we verified that every token sequence decoded to the original
file. The first shared token boundaries after at least 32 tokens were
byte 136 of `redis.txt` and byte 114 of `agent.txt`. We kept the preceding
text as context and subtracted its scored NLL from each file's NLL.
To repeat the subtraction, run the same file at `--ctx 4096` with `-n`
set to the following number of initial targets, in Redis and agent order.
Qwen3.6 and both Qwen3.8 files used 5 and 10, both Inklings used 9 and 7,
Qwen4 used 4 and 2, and Glimmer needed no subtraction. Divide the sum of
the remaining NLLs by `10162 * ln(2)`.

The 23,040-target run covered 59,113 bytes for Qwen3.6 and Qwen3.8,
69,605 for Inkling, 78,906 for Qwen4 and 85,811 for Glimmer. Use this
column for regressions with matching token IDs. These code samples give
limited evidence about other workloads.

## OpenRouter Reference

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

The scorer defaults to F16 keys and values. Pass `-ctk q8_0 -ctv q4_0` to
score with the resident Vulkan runtime's default cache formats. Keep the
cache formats fixed when comparing engrams.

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

`prompts.jsonl` is the tracked 100-prompt quality corpus shared with DS4. Its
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
