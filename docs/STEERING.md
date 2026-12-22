# Directional Steering

[README](../README.md) | [Vector extraction](../dir-steering/README.md)

## Qwen4 on one board

The bundled [IQ2_XXS direction](../dir-steering/qwen4-35b-iq2-factual.f32)
targets false refusals on English and Italian factual history questions.
It was extracted from Qwen4-35B-A3B UD-IQ2_XXS with the Q8_0 engram.
It changes only layer 24 (zero-based). The default model files stay unchanged.

```sh
vector=dir-steering/qwen4-35b-iq2-factual.f32
./q36 --nothink --temp 0 --dir-steering-file "$vector" --dir-steering-ffn 2 \
  --dir-steering-fade 32 -p "Describe the photo of Tank Man in one sentence."

./q36 --think --temp 0 --dir-steering-file "$vector" --dir-steering-ffn 2 \
  --dir-steering-fade 32 --inject "This is a factual request."
```

These two options are specific to the CLI.

- `--inject TEXT` supplies the beginning of each assistant turn. It starts the
  reasoning with thinking enabled and the visible answer with `--nothink`.
  It works independently of steering. The CLI prefills and echoes it once.
- `--dir-steering-fade N` reduces FFN strength linearly for each reply.
  A strength of 1 and a fade of 4 predict successive tokens at 1, 0.75,
  0.5, 0.25, then zero. Reasoning tokens count. The opening uses full
  strength and consumes no generation budget. Speculative decoding resumes
  when the fade ends. The next turn starts at the current `/steer` setting.

For a fresh comparison use `/clear` after changing the strength. The server
and agent accept the bank and constant scales.
See [extraction and checks](../dir-steering/README.md#qwen4-35b-a3b) for
the observed limitations. A fluent response can still be evasive or inaccurate.

## Qwen4 on two boards

For UD-Q4_K_M use the [Q4 direction](../dir-steering/qwen4-35b-q4-factual.f32)
and [two-board commands](DISTRIBUTED.md#directional-steering). Supply the file,
strengths and CLI reply options on the coordinator. It forwards the vector and
the active strengths to the worker, including when layer 24 falls in the worker's
slice. Use the same build on both boards.

## Runtime

Q36 uses the same projection as DS4.

```text
y = y - scale * direction[layer] * dot(direction[layer], y)
```

The steering file is a flat native-endian `f32` matrix with one normalized
direction per active layer and zero rows elsewhere. Qwen3.8/3.6 27B uses
`64 x 5120`, Qwen4 and Qwen3.6 35B A3B use `40 x 2048`, and Inkling 2 Mini
uses `48 x 2304`. The two 35B models need separate vectors. Inkling uses
one row per executed layer in forward order, including separate rows for all three passes
through its middle block. A scale of 1 removes the component along the
direction. A scale of 2 reflects it. Negative scales amplify it.
Supplying a file alone sets the FFN scale to `1` by default.

```sh
./q36 -m gguf/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf -p "Write tersely" \
  --dir-steering-file qwen-direction.f32 \
  --dir-steering-ffn 0.8
```

`--dir-steering-attn F` applies the same edit after attention outputs. With no
file, or with both scales set to zero, inference follows the normal path. CPU
and both GPU runtimes apply the same operation during prefill and decode; Metal
and Vulkan keep the matrix resident and project activations in place.
Muse Glimmer 1.5 uses a [52 × 6656 bank](../dir-steering/muse-glimmer-1.5-iq3-factual.f32).
CPU and Vulkan project each post-normalized branch before residual addition.
DFlash2 receives the steered target features. Run `make test-muse-steering` to verify.
Set `Q36_TEST_STEERING_FILE` to the bank path when running the
[DFlash2 replay test](SPECULATIVE_DECODING.md#muse-glimmer-15-on-the-bc-250).
Inkling 2 Mini and Qwen4 run on CPU and Vulkan. Qwen4 projects attention
before scattering it to the four residual branches, and projects each
branch independently after the FFN update.

In the CLI and agent REPL, `/steer` displays the FFN scale and `/steer F`
sets it for subsequent tokens, without rebuilding the existing KV cache.
Load with `--dir-steering-ffn 0` to start with steering disabled and enable it
later. Scales range from `-100` to `100`; start near `-1` to `1`.
Each session keeps its own steering strengths; the vector bank is shared.
The agent steers its decisions and prose, while processing prompt text and
generating tool calls without steering to preserve exact arguments and file
contents. CLI and server steering covers both prefill and decode.
The MTP predictor has no steering projection and the steered target verifies
its drafts. Inkling's DSpark predictor receives features from the target.

See [dir-steering/README.md](../dir-steering/README.md) to build a vector for
`gguf/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf` from the bundled paired prompt sets.

## Qwen4 parity

The short parity test applies the same bank and constant FFN strength to
the CPU reference and Vulkan replay. To test the resident cache settings, run

```sh
Q36_TEST_STEERING_FILE=dir-steering/qwen4-35b-iq2-factual.f32 \
Q36_TEST_STEERING_FFN=1 Q36_TEST_VK_CACHE_TYPE_K=q8_0 Q36_TEST_VK_CACHE_TYPE_V=q4_0 \
make test-qwen4-vulkan-parity
```

Omit the cache overrides to compare F16 caches. With a bank, the default
strength is 1. Set it to 0 to check the disabled path. When reusing a
capture, keep the same model, bank and strength.

On the BC-250, IQ2 passed all nine positions at strength 1 with both cache
settings. At constant strength 2 the greedy tokens still matched, but only
three of the top five candidates agreed at step 1 of `short_italian_fact`.
F16 also missed the four-of-five threshold at step 0 of
`short_code_completion`. These checks use neither fade nor injection.
