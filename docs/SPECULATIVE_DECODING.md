# Speculative Decoding

[README](../README.md) | [Models](MODELS.md) | [Performance](PERFORMANCE.md#mtp-measurements)

MTP is opt-in. It drafts several tokens and verifies them against the target
model. Plain decoding remains the default; speedups depend on the prompt,
context, and accepted draft length.

## Enable MTP

The Qwen3.6 `q36-q2` download includes its MTP support in the main GGUF;
enable it explicitly with `--mtp`.
Embedded heads are supported in 41-block MoE GGUFs and in both supported
65-block Qwen3.8-27B GGUFs. Use `--mtp` without a filename to select the
embedded head, or `--mtp FILE` for a separate support GGUF. In `q36`,
`q36-server`, and `q36-agent`, this enables the tuned BC-250 configuration:
up to eight tokens, adaptive draft confidence (`--mtp-margin 0`), and
opportunistic sampling. Explicit depth, margin, and sampling options override
these defaults regardless of argument order. The embedding and output weights
remain shared. With `--mtp` omitted, the runtime excludes the extra block from
the resident GPU weight cache.

The Qwen server path uses ordinary decoding for requests that include tools. A tool call
can end or change sampling inside a speculative block, and restoring that
boundary currently requires replaying the context. Other server requests can
still use MTP.

The MoE build `gguf/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf` retains the
Antirez target tensors and embeds a 332.78 MB MTP block quantized from
Unsloth's original BF16 weights. Its draft gate/up experts use IQ2_XXS,
down experts use Q4_K, projections and shared experts use Q8_0, and
routers/norms remain F32. Enable it with:

```sh
./q36 -m gguf/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf --mtp --temp 0 \
  -p "Write a C function that reverses a linked list."
```

## Dense verification

For greedy Vulkan generation with the dense embedded head:

```sh
./q36 -m gguf/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf --mtp --temp 0 \
  -p "Write a C function that reverses a linked list."
```

The verifier uses up to eight tokens per pass. Draft rejection restores the
accepted recurrent state without replaying target matrices. The MTP cache
is populated during prefill and corrected from accepted target hidden states.
Verification shares quantized weights across rows and keeps token selection
on the GPU. The draft output head and target verifier score the full
vocabulary.

Resident Vulkan chooses recursive MTP lengths between two and four rows from
the current draft's confidence. With `--mtp-draft 8`,
a matching 12–16-token suffix can supply a longer copied tail after MTP
confirms its first proposal. Positive `--mtp-margin` values use MTP alone.
The regression tests compare committed tokens and every target logit with
ordinary decode, including quantized KV, checkpoint restore and verifier
widths up to eight. MTP also matches a separate ordinary engine with MTP disabled.
The IQ2_XXS/Q2_K MoE target also verifies rows together, retaining ordinary
decode routing, shared-expert and recurrent arithmetic. Other MoE tensor
mixes and SSD streaming retain scalar verification.

## Testing speculative decoding

`make tests/test_mtp` builds the Vulkan comparison for Qwen MTP, Inkling
DSpark and Muse DFlash. Pass the target, draft file, draft width and
generation length. For an embedded head, pass the target path twice.

```sh
make tests/test_mtp
model=gguf/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf
./tests/test_mtp "$model" "$model" 4 16
./tests/test_mtp gguf/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  gguf/Inkling-2-Mini-DSpark-333M.gguf 4 16
```

The greedy test compares tokens and the full next-token distribution
at each committed block boundary against serial decoding. `--sample`
checks prefill parity and block accounting on shorter cases. DFlash
also checks retries after its sliding window wraps. Only the full-width
Muse head supports the separate `--calibrate FILE` mode.

## Inkling 2 Mini on the BC-250

Download `inkling2-mini` and `inkling2-mini-dspark` with
`download_model.sh`. In `q36`, `q36-server`, or `q36-agent`, pass the target
GGUF with `-m` and the 333 MB draft GGUF with `--mtp FILE`. The three-layer
head shares Inkling's token embedding and output projection. Each block begins
with a target token and can propose up to seven more from the full vocabulary.
The target checks the proposals and commits their matching prefix. Inkling
DSpark runs on single-board Vulkan.

With the default margin, Inkling can also reuse text from the last 65,536
tokens. It matches 12 to 128 tokens including the target's first token.
If equally long matches disagree, DSpark handles short matches itself.
For matches longer than 16 tokens, it can reuse the shared continuation.
After a rejected continuation, an early retry needs two matches that agree
on the entire block. The same target verifier checks both sources.

## Muse Glimmer 1.5 on the BC-250

The [596.8 MB Q2-600M head](https://huggingface.co/Ninnix96/Muse-Glimmer-1.5-30B-DFlash2-GGUF)
shares embeddings and output weights with [Muse](MODELS.md#muse-glimmer-15-30b)
and keeps all 202,048 tokens. QuarkStar officially supports this head only.
The 787.3 MB full-width variant is an experimental manual download.

```sh
./download_model.sh glimmer15
./download_model.sh muse-dflash2
model=gguf/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf
small=gguf/Muse-Glimmer-1.5-30B-DFlash2-Q2-600M.gguf
./q36 --vulkan -m "$model" --mtp "$small" --mtp-draft 4 --mtp-margin 0 \
  --ctx 8192 --prefill-chunk 256 --temp 0 \
  -p "Write a Python function to merge two sorted lists."
```

At margin zero the verifier adapts the block size up to four tokens.
With the hybrid cache and Q2-600M head, the draft adds one quarter of
the selector's transition score to each candidate logit. This improves
acceptance on short blocks. The target still verifies each proposed token.
Use `--temp 0` for exact greedy decoding. Sampling can change the output.
To check tokens and logits against plain decoding, run
`make tests/test_mtp` then `./tests/test_mtp "$model" "$small" 4 96`.
See [calibration](../gguf-tools/README.md#muse-glimmer-15-dflash2) and
[BC-250 results](../speed-bench/README.md#muse-dflash2).

## Qwen4 35B A3B on Vulkan

On resident Vulkan, `--mtp` in the CLI, server and agent
sets an eight-token maximum. The GGUF's one-layer predictor normally
proposes one token alongside the seed. With zero margin the engine can
also copy a draft from history. It looks for the longest matching suffix,
counting the seed as part of both the match and the draft.

- A 4–11-token suffix needs at least two earlier matches. All equally
  long matches must agree on the entire draft.
- For 12–16 matching tokens, one occurrence suffices. If equally long
  matches diverge, the engine can use their shared prefix when it covers
  at least four draft tokens.
- If a 16-token match overlaps the current position, the engine extends
  the repeating pattern through the draft.

The target verifies every proposed token and stops at the first mismatch.

The pair verifier retains the seed's recurrent state. For longer drafts
the verifier saves the state before the block and replays the accepted
prefix on rejection. Only committed tokens update the predictor's history.
Repetitive text benefits most. Plain runs leave the predictor weights
out of GPU memory.

On one board with adaptive drafting, six consecutive rejected predictor
proposals trigger three target-only steps before the next probe. History
matches can still supply a draft during this pause. An accepted draft or
new prompt resets the miss count.

Use `--mtp-draft 2` for pairs only or `--mtp-draft 4` to limit history
drafts to four tokens. A positive `--mtp-margin` disables history lookup
and filters predictor proposals by confidence.

On a [two-stage Vulkan pipeline](DISTRIBUTED.md#qwen4-35b-a3b-ud-q4_k_m),
pass `--mtp` on the coordinator. Add `--mtp-worker` on both
boards to place the predictor on the worker. The coordinator reuses its
output weights to score the full vocabulary for drafting and verification.
It commits the accepted prefix on both boards.

```sh
./q36-bench --vulkan --mtp --mtp-draft 8 --mtp-margin 0 \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 128 --ctx-max 4096 --step-mul 2 --gen-tokens 96 --warmup
```

## NemoChonk Nano on the BC-250

Nano tool requests can use MTP in the agent and on the non-batched server
path. Verification stops at native thinking and tool controls, possible
JSON endings and EOS. This allows the parser to finish a call before
another draft is accepted. Server requests with tools and `ignore_eos`
or a frequency penalty use ordinary decoding. Use `--temp 0` for greedy
parity tests.

Download the [350M draft](https://huggingface.co/Ninnix96/NemoChonk-Nano-95B-A7B-Preview-MTP-GGUF)
or [build it locally](../gguf-tools/README.md#nemochonk-nano-mtp).
QuarkStar pairs this 341,986,656-byte head with the Unsloth UD-IQ2_XXS target.
The draft shares the target's disk-backed embedding and resident output
matrix. Its extra attention layer stores K, V and index keys in E4M3FN
with the same scales as the target.

```sh
./download_model.sh nemochonk
./download_model.sh nemochonk-mtp
base=gguf/NemoChonk-Nano-95B-A7B-Preview
head=$base-MTP-IQ2_XXS-350M.gguf
./q36 --vulkan --ssd-streaming -t 12 -m "$base-UD-IQ2_XXS.gguf" \
  --ctx 262144 --mtp "$head" --mtp-draft 2 --mtp-margin 3 \
  --temp 0 -n 128 -p "Write a Python function to merge two sorted lists."
```

The optional [vision projector](MODELS.md#vision) stays on disk. The target
and draft consume the same projected image rows during prefill. Omit
`--mtp`, pass `--mtp-draft 1` or set `Q36_MTP_SPEC_DISABLE=1` to leave the
Nano head unopened and keep the full plain-decode expert cache.

On one board the target verifies the seed and one guess together to
share expert reads. The SSD confidence gate compares the two highest
draft logits. A zero margin selects the default gap of 3. Raising the
gap skips more reads for uncertain guesses. The [automatic expert
cache](SSD_STREAMING.md#nemochonk-nano) borrows unused prefill rows and
the space beyond the active target KV prefix. It releases overlapping
experts before writing either verification row. An explicit expert
cache limit disables borrowing. Short or unpredictable requests can
run faster with plain decode.

For known prompt tokens the draft batches the input projection and
fills its shifted attention cache without running the experts. During
verification the target writes tentative recurrent state into a second
bank. A fourth convolution slot preserves the last three committed
inputs. Acceptance switches banks and a rejection leaves the committed
bank selected. Greedy selection reads two IDs from Vulkan. Requesting
the full logits still returns the complete FP32 vector.

On the [resident pair](DISTRIBUTED.md#nemochonk-nano-95b-a7b), pass
`--mtp "$head" --mtp-draft 8` only to the coordinator. Use 19/21 for
speed or try 18/22 when the coordinator needs more room for KV. While
the worker finishes the current token, the coordinator drafts and runs
the next prefix. The worker always sees confirmed tokens. At a block
limit the coordinator can keep one tentative prefix for the next call.
It reuses the work only if the caller selects that token. The SSD
confidence gate is unused in this mode.

If an agent or server discards the last token of a multi-token acceptance,
the engine can select the previous recurrent bank, move the FP8 frontier
back one row and project the saved hidden vector. The next step overwrites
the discarded row. On a resident pair the worker retains the previous
state and the coordinator keeps a third bank for the tentative prefix.
Longer rewrites still require replay.

Use `Q36_MTP_PROFILE=1` for counts at session close. The `reused`
counter reports cross-block matches separately from in-block acceptance. See
[live tests](TESTING.md#nemochonk-live-mtp) for acceptance, memory and
throughput. Use temperature zero for greedy parity.

## Sampling

Opportunistic sampling is the default with `--mtp` at a positive temperature:

```sh
./q36 -m gguf/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf --mtp --temp 1 \
  -p "Write a C function that reverses a linked list."
```

Each block samples its first token with the requested temperature, top-k,
top-p and min-p, then accepts the draft tail while it matches the target's
greedy continuation. The verifier applies the presence penalty to tokens
already emitted and to earlier tokens in the same block. Rejected tokens
have no effect on later samples. Accepting greedy tails changes the sampling
distribution. The next block samples again from the last committed target
state. Target logits, KV updates and rejection rollback use the same
verifier as greedy MTP. This also works in `q36-agent` and in `q36-server`
for non-batched text requests without a frequency penalty. Tool requests
are supported on the Nano path described above.
Use `--no-mtp-opportunistic` to sample every token at
positive temperature while retaining exact greedy MTP at temperature zero.
`--mtp-draft 1` disables speculative blocks.

With `--mtp-margin 0`, dense Vulkan drafting uses the MTP head's
confidence to choose its length. It verifies at least one proposal and
extends up to four rows while the top-two logit gap is at least 1.0.
Confirmed history tails can still extend to eight. This avoids wider
verification of weak prefixes and removes wall-clock timing from
block-length decisions. Target acceptance still checks every proposed token.

## Backend limits

The row-batched verifier described above is the resident Vulkan path.
Nano uses the two schedules described above. Other SSD and MoE tensor
mixes use scalar verification. The server
disables MTP with `--batched-session`; choose speculation for one session or
batched serving for several.

See [recorded MTP measurements](PERFORMANCE.md#mtp-measurements) for the
workloads, sampling conditions, historical comparisons, and validation.
