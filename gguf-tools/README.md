# Q36 GGUF Tools

Tools for building the Q36 mixed quant of `Qwen3.6-35B-A3B` from:

```text
gguf/Qwen3.6-35B-A3B-Q8_0.gguf
```

The default recipe is:

- `blk.N.ffn_gate_exps.weight` -> `IQ2_XXS`
- `blk.N.ffn_up_exps.weight` -> `IQ2_XXS`
- `blk.N.ffn_down_exps.weight` -> `Q2_K`
- every other tensor stays at the source type, normally `Q8_0`

The quantizer can also promote a routed expert layer window to `Q4_K`.
For the Antirez last-six expert window, use `--q4-expert-last 6`.
On the local Qwen3.6 model this resolves to layers `34..39`.

For community fine-tunes or abliterated models that retain the 41st speculative MTP
layer (e.g. `blk.40.*`), `--strip-nextn` (or `--strip-mtp`) strips those tensors,
drops `nextn_predict_layers` KV metadata, and adjusts `block_count` from 41 to 40.
Omit the flag to keep the MTP block for use with q36's `--mtp` option.

Shared experts, router/gating tensors, embeddings, output heads, norms,
attention, SSM tensors, and other non-routed tensors are explicit keep-list
entries in `qwen36-quantize.c`. Unknown tensor names fail the dry-run.
The quantizer also retains the Qwen3.6 MTP block (`blk.40.*`) and its nextn
weights when they are present. Existing Q4_K MTP experts stay Q4_K; BF16,
F16, and Q8_0 MTP experts follow the same IQ2_XXS/Q2_K recipe as the trunk.
`--q4-expert-last` counts only trunk layers 0..39.

MTP expert types can be set separately from the trunk recipe with
`--mtp-gate-up TYPE` and `--mtp-down TYPE`. Both accept `iq2_xxs`, `q2_k`,
`q4_k`, or `q8_0`. Start from BF16/F16/Q8 source tensors; quantized sources
are only copied when their type already matches. For a head-only GGUF with
the twenty separate `blk.40` tensors, this recipe produces a 332.78 MB block:

```sh
gguf-tools/qwen36-quantize --in mtp-bf16.gguf --out mtp-iq2-q4k.gguf \
  --mtp-gate-up iq2_xxs --mtp-down q4_k --allow-synthetic-imatrix --threads 8
python3 gguf-tools/embed_mtp.py \
  --base gguf/Qwen3.6-35B-A3B-AntirezExperts-IQ2XXS-gateup-Q2K-down-Q8rest.gguf \
  --head mtp-iq2-q4k.gguf --out gguf/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf
```

Use the original Qwen3.6 MTP tensors from
[Unsloth's BF16 shards](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/tree/main/BF16).
Expand its BF16 router and shared-expert gate to F32 before quantization;
norms already use F32. Other non-routed BF16 tensors become Q8_0.
The published imatrix has no block-40 entries, so this recipe uses
weight-energy importance for IQ2_XXS, with no claim of activation calibration.
Q2_K gate/up with Q4_K down produces the larger 370.53 MB alternative.

The embedder copies the trunk tensor payloads and tokenizer metadata without
requantization, replaces any existing block 40, and sets the MTP metadata.
It rejects heads at or above 500 MB and existing output paths. Embeddings
and output weights are shared with the target. The head's added bytes,
rather than the size of a standalone GGUF containing duplicated embedding
and output tensors, determine its inference weight overhead.

## Build

```sh
make -C gguf-tools
make -C gguf-tools test
```

`qwen36-quantize` is plain C. It mmaps the input GGUF and decodes converted
tensors in small chunks before writing their mixed quantized form.

BF16 and F16 inputs are decoded in the same bounded chunks. Repeat `--in` in
shard order for split models; tensors remain mmap-backed in their source shard.
Keep-list BF16/F16 tensors become Q8_0, while F32 tensors remain F32, producing
the same target type layout as the Q8-source recipe.

```sh
gguf-tools/qwen36-quantize \
  --in gguf/Qwen3.6-35B-A3B-BF16-00001-of-00002.gguf \
  --in gguf/Qwen3.6-35B-A3B-BF16-00002-of-00002.gguf \
  --imatrix gguf/Qwen3.6-35B-A3B-chat-v2-routed-moe-q36.dat \
  --imatrix-strict \
  --threads 12 \
  --out gguf/Qwen3.6-35B-A3B-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-v2-imatrix-bf16.gguf
```

## Workflow

1. Start from the local Q8 GGUF:

```text
gguf/Qwen3.6-35B-A3B-Q8_0.gguf
```

2. Build the JSONL calibration corpus:

```sh
python3 gguf-tools/imatrix/dataset/build_q36_imatrix_dataset.py
```

3. Render the corpus with the Qwen3.6 chat template:

```sh
python3 gguf-tools/imatrix/dataset/render_q36_prompts.py \
  --in gguf-tools/imatrix/dataset/prompts.jsonl
```

This writes `rendered_prompts.txt`, `rendered_prompts_think.txt`, and
`rendered_prompts_nothink.txt`. Use the combined file for normal calibration.

4. Collect imatrix statistics locally with llama.cpp and mmap:

```sh
llama.cpp/build/bin/llama-imatrix \
  -m gguf/Qwen3.6-35B-A3B-Q8_0.gguf \
  -f gguf-tools/imatrix/dataset/rendered_prompts.txt \
  --mmap \
  --parse-special \
  --output-format dat \
  -o gguf/q36-qwen36-imatrix.dat
```

5. Dry-run and audit the quantization plan:

```sh
gguf-tools/qwen36-quantize \
  --in gguf/Qwen3.6-35B-A3B-Q8_0.gguf \
  --imatrix gguf/q36-qwen36-imatrix.dat \
  --imatrix-strict \
  --audit gguf/q36-mixed-audit.tsv \
  --dry-run
```

Expected Q36 plan: 80 gate/up routed tensors to `IQ2_XXS`, 40 down routed
tensors to `Q2_K`, and all remaining tensors kept Q8.

For the last-six Q4 expert variant:

```sh
gguf-tools/qwen36-quantize \
  --in gguf/Qwen3.6-35B-A3B-Q8_0.gguf \
  --imatrix gguf/imatrix_unsloth.gguf_file \
  --imatrix-strict \
  --q4-expert-last 6 \
  --audit gguf/q36-unsloth-last6-q4-quant-audit.tsv \
  --dry-run
```

Expected plan: layers `34..39`, 68 gate/up routed tensors to `IQ2_XXS`,
34 down routed tensors to `Q2_K`, 18 routed tensors to `Q4_K`, and all
remaining tensors kept at their source type.

6. Write the mixed GGUF:

```sh
gguf-tools/qwen36-quantize \
  --in gguf/Qwen3.6-35B-A3B-Q8_0.gguf \
  --imatrix gguf/q36-qwen36-imatrix.dat \
  --imatrix-strict \
  --audit gguf/q36-mixed-audit.tsv \
  --out gguf/Qwen3.6-35B-A3B-Q36-IQ2XXS-gateup-Q2K-down-Q8rest.gguf
```

Or write the last-six Q4 expert variant:

```sh
gguf-tools/qwen36-quantize \
  --in gguf/Qwen3.6-35B-A3B-Q8_0.gguf \
  --imatrix gguf/imatrix_unsloth.gguf_file \
  --imatrix-strict \
  --q4-expert-last 6 \
  --audit gguf/q36-unsloth-last6-q4-quant-audit.tsv \
  --out gguf/Qwen3.6-35B-A3B-Layers34-39Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-AProjQ8-SExpQ8-OutQ8-unsloth-imatrix.gguf
```

7. Run quality testing with the OpenRouter reference set and the native Q36
scorer. See `gguf-tools/quality-testing/README.md`.

## Community Fine-tunes & Abliterated Models (41 Layers / MTP)

Official Qwen3.6 MoE models consist of 40 transformer layers. Many popular community
fine-tunes (such as `Huihui-Qwen3.6-35B-A3B-abliterated`, RavenX, etc.) package an
additional 41st speculative MTP (Multi-Token Prediction) layer (`blk.40.*`), setting
`block_count = 41` and `nextn_predict_layers = 1`.

Attempting to run these models directly causes runtime dimension and layer mismatches in Q36.
To quantize these fine-tunes for Q36:

1. **Quantize with `--strip-nextn`:**
```sh
gguf-tools/qwen36-quantize \
  --in /path/to/Community-Qwen3.6-35B-A3B-Q8_0.gguf \
  --strip-nextn \
  --threads 8 \
  --out gguf/Community-Qwen3.6-35B-A3B-Q36-IQ2XXS.gguf
```
This safely:
- Strips all 41st layer / nextn tensors (`blk.40.*` and `.nextn_`).
- Removes the `nextn_predict_layers` KV metadata record.
- Updates the GGUF `block_count` metadata from 41 to 40.

2. **Run with Q36:**
The output model runs directly across all Q36 binaries using the `-m` option:

```sh
# Interactive CLI
./q36 -m gguf/Community-Qwen3.6-35B-A3B-Q36-IQ2XXS.gguf

# Single prompt execution
./q36 -m gguf/Community-Qwen3.6-35B-A3B-Q36-IQ2XXS.gguf -p "Hello! Explain quantum computing."

# OpenAI / Anthropic compatible local API server
./q36-server -m gguf/Community-Qwen3.6-35B-A3B-Q36-IQ2XXS.gguf --port 8000

# Benchmark throughput
./q36-bench -m gguf/Community-Qwen3.6-35B-A3B-Q36-IQ2XXS.gguf \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 32 --ctx-max 64 --ctx-alloc 128 --gen-tokens 8
```

## NemoChonk Nano MTP

For the prebuilt 350M head, use [the Nano download](../docs/SPECULATIVE_DECODING.md#nemochonk-nano-on-the-bc-250).
To build the heads locally, download the [Unsloth BF16 head](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/mtp/mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf)
into `gguf/`. The builder verifies its SHA-256 before conversion. It needs
Python 3.11+, NumPy and a C compiler for the bundled quantizers.
The measured compact heads use a short calibration run on the BC-250.
The eight calibration prompts are separate from the benchmark.

```sh
src=gguf/mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf
target=gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
make tests/nemochonk_mtp
dir=$(mktemp -d)
./tests/nemochonk_mtp capture "$target" "$dir/cal" 56 < tests/test-vectors/nemochonk/mtp-calibrate.txt
OPENBLAS_NUM_THREADS=1 python3 gguf-tools/nemochonk_mtp.py "$src" gguf --jobs 12 --calibration "$dir/cal"
```

By default this writes all six GGUFs. Add `--size 400 350 300` to build
only the three smallest heads. Budgets use decimal MB.
Existing outputs are never overwritten. Each file contains
only the 27 tensors of block 40. It needs the tokenizer, Q4_K embedding
and Q5_K output from the matching Unsloth UD-IQ2_XXS target.

The original expert banks are MXFP4. Both banks become IQ2_XXS. All 512
experts and the ten-way router remain. The 920, 800, 500, 400, 350 and
300 MB budgets retain 4096, 3584, 2048, 1536, 1280 and 1024 channels per
expert respectively. Pruning removes matching UP rows and DOWN columns
independently per expert.
Each channel's score multiplies the sum of squared activations by the
squared norm of the matching DOWN column.
At 400 MB and below, the converter also fits a correction to each DOWN
matrix by ridge regression. It predicts the original expert's output
from the activations of the retained, quantized UP rows. This corrects
part of the loss from pruning and quantization without adding tensors
or work at inference time. The fit uses up to 1024 trace rows.
Omitting `--calibration` estimates activation energy from the UP weights
alone and skips the correction. The full-width head is independent of
the calibration trace.

The 800 MB variant uses Q4_K for attention output and the two shared
expert projections. At 500 MB and below the narrower experts leave enough space
to use Q4_K only for the shared UP projection. Other BF16 projections
use Q8_0. The router and norms stay in FP32.

Run `make -C gguf-tools test-nemochonk-mtp` for the weight-free tests.

Use the [Vulkan replay tool](../docs/TESTING.md#nemochonk-mtp-replay)
to compare heads. For [live Vulkan decoding](../docs/SPECULATIVE_DECODING.md#nemochonk-nano-on-the-bc-250),
pass the shared-table GGUF to `--mtp`. The 342 MB file has the suffix
`-MTP-IQ2_XXS-350M.gguf`.

## Muse Glimmer 1.5 DFlash2

Use [the prebuilt head](../docs/SPECULATIVE_DECODING.md#muse-glimmer-15-on-the-bc-250)
for inference. To rebuild it, download the [Unsloth BF16 source](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash/dflash-Muse-Glimmer-1.5-30B-BF16.gguf)
into `gguf/` and run the converter with Python 3.11+ and NumPy.
The bundled selection keeps 13,184 of 19,968 feed-forward channels per layer.

```sh
src=gguf/dflash-Muse-Glimmer-1.5-30B-BF16.gguf
python3 gguf-tools/muse_dflash.py "$src" gguf/muse-rebuilt.gguf
```

To recalibrate the selection with the full-width head, run

```sh
model=gguf/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf
make tests/test_mtp
full=gguf/Muse-Glimmer-1.5-30B-DFlash2-Q2.gguf
python3 gguf-tools/muse_dflash.py --mode full "$src" "$full"
./tests/test_mtp "$model" "$full" --calibrate gguf/muse-energy.bin
python3 gguf-tools/muse_dflash.py --stats gguf/muse-energy.bin "$src" gguf/muse-recalibrated.gguf
```
