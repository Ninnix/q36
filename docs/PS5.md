# QuarkStar on PS5

**QuarkStar** (`PPSA99576`) is an experimental, standalone homebrew title.
Its native C interface offers local chat, QuarkStar Agent and browser chat.
It can also run a single prompt in the background. The package includes
the engine, RADV, embedded SPIR-V, the title runtime and the icon. It requires
a homebrew-enabled console and a compatible GGUF. You do not need to install
PS5LM, llama.cpp or a separate Vulkan runtime. MikeM64 verified the earlier
single-prompt build on a PS5 Pro. The new features need console testing.

## Install and run

1. Copy the complete `PPSA99576` folder to `/data/homebrew/PPSA99576` and
   register it with ShadowMountPlus. Give the title access to `/data`.
2. Copy the GGUF to `/data/q36/model.gguf`. To reuse a file elsewhere, put
   its absolute console path on the first line of `/data/q36/model.txt`.
   This file takes precedence. Remove it to use the default again.
3. Connect a DualSense and launch **QuarkStar**. Select **QuarkStar Agent**
   with the D-pad and press **Cross**. Watch the weights load on the TV.
   If you already have a prompt or server configuration, set `ui=agent`
   in `/data/q36/config.txt` to open Agent directly. Save `smoke.log`
   before launching again if you need diagnostics.

Use `./download_model.sh 27b-gsq` on a PC to get the Qwen3.8 27B model from
[issue #14](https://github.com/Ninnix/q36/issues/14). Its SHA-256 is
`63f29a2189a6b4cc31f81e093d3856ad293a5583114439f41ae1ed7af4093262`.
Keep the model outside the title folder. A USB path must be visible to the title.

On OnionHEN, include `PPSA99576` in `app_jailbreak.exact_title_ids`. If
`/data/q36` is unavailable the launcher requests access through
`/download0/etahen_jailbreak` and waits up to ten seconds. If it still cannot
open the log, it tries `/download0/q36` and then
`/mnt/sandbox/PPSA99576_<slot>/download0/q36`. Both `model.gguf` and the
optional `model.txt` are resolved beside the writable log.

## DualSense and QuarkStar Agent

For a first test, put the following in `/data/q36/config.txt`.

```ini
ui=agent
ctx=2048
tokens=512
think=0
```

Press **R2** once for a request to create `hello.c`, then **Options** to
send it. Review the proposed file and press **Options** again to save it
or **Circle** to decline. Start a new chat with **Triangle**, then press
**R2** twice to list files or three times to read and explain `hello.c`.

| Screen | Controls |
|---|---|
| Launcher | D-pad or left stick to select, Cross to open, Circle to quit |
| Keyboard | D-pad or left stick to move, Cross to type, Triangle for space, Square to erase, L2 to clear |
| Keyboard | L1 for case, R1 for symbols, R2 for three examples and then `prompt.txt`, Options to send, Circle for the menu |
| Generating | Circle to stop decoding and clear the conversation |
| Reply | Up/down to scroll, Cross to reply, Triangle for a new conversation, Circle for the menu |
| File review | Scroll to the end of the proposed file with Down to enable Options. Circle declines the change and clears the conversation |
| HTTP server | Circle to stop serving and return to the menu |

Weights stay resident when switching modes. Each mode starts with a fresh
conversation. The on-screen font covers printable ASCII. Local replies
appear on the TV. Single-prompt runs write `output.txt`.

Agent uses the Qwen tool-call format. It can list, read, write and edit
files in `workspace/` beside `smoke.log` (normally `/data/q36/workspace/`).
Use a private directory with simple filenames of up to 64 letters, digits,
dots, underscores or hyphens. Leading dots and subdirectories are excluded.
Use ASCII text with LF endings, up to 8 KiB per file. File contents must
also fit in the remaining context. An edit replaces one unique match.
Every write shows the entire proposed file for approval. A request can use
up to six tools. There is no shell or code execution. Chat CLI and HTTP
clients cannot invoke the file tools.

## Background runs

With no `ui` setting, a nonzero `port` starts the server, and a
`prompt.txt` or `validate=1` runs a single prompt. Otherwise the launcher
opens. Set `ui=1` to show the launcher even with an existing prompt or
server configuration. If video or controller initialization fails, check
`smoke.log`. The fallback runs one prompt unless a port was configured,
in which case startup stops to avoid opening a listener.

Set `ui=0` alone for the original smoke test, equivalent to this invocation
with MTP disabled.

```sh
Q36_THREADS=2 ./q36 --vulkan -m /data/q36/model.gguf \
  --ctx 2048 -t 2 --temp 0 -n 64 -p "Explain what a radix tree is."
```

## Custom prompts

Put a UTF-8 prompt in `prompt.txt` beside `model.txt`. The whole file is
the prompt, including newlines, up to 16 KiB. Omit it for the original
radix tree question. For longer direct replies, create `config.txt` there.

```ini
ctx=4096
tokens=512
think=0
warmup=1
```

The file accepts one setting per line, up to 2 KiB. Lines starting with
`#` are ignored. Unknown or repeated settings stop startup.

| Setting | Default | Meaning |
|---|---:|---|
| `ctx` | 2048 | 128 to 32768 tokens, subject to available memory |
| `ui` | auto | `agent` opens Agent, `1` opens the launcher, `0` runs in the background. Validation requires background mode |
| `tokens` | 512 interactive, 64 background | 1 to 8192, below `ctx`. Stops at EOS or remaining context |
| `think` | 0 interactive, 1 background | Set to 0 for direct answers. Agent always requests direct answers |
| `mtp` | 0 | Embedded Qwen draft block, 2 to 8. Start with 2 for Qwen4 or 3 for Qwen3 |
| `warmup` | 0 | Set to 1 to prefill and decode a small prompt before the first request, then clear the session |
| `cache` | 1 | Save and reuse Vulkan pipelines in `pipelines.bin` when supported |
| `tune` | 1 interactive, 0 background | Set to 1 for optimized prefill, decode and MTP verification on compatible AMD GPUs |
| `validate` | 0 | Set to 1 to capture top-two scores in `logits.txt` for one prompt with MTP off |
| `port` | 0 | No automatic listener. A configured port from 1024 to 65535 requires a key |
| `key` | unset | 16 to 96 printable ASCII characters without spaces |
| `loopback` | 0 | Set to 1 for connections from the same device only |

Use the same model, prompt and settings when comparing runs. MTP increases
memory use and first-launch pipeline creation time. Start with the defaults,
then change one setting at a time. Delete `pipelines.bin` with the title
closed to measure cold startup. Cache files are checked against the driver,
device and pipeline UUID before reuse.

## Qwen4 35B-A3B Q2

Use `./download_model.sh qwen4-35b` on a PC. For the UD-IQ2_XXS model,
copy both files to the same directory on the console.

| Source | Console path |
|---|---|
| `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` | `/data/q36/model.gguf` |
| `Qwen4-35B-A3B-engram-Q8_0.gguf_file` | `/data/q36/Qwen4-35B-A3B-engram-Q8_0.gguf_file` |

If you use `model.txt`, put the engram beside the GGUF it names. Keep
the engram filename intact. Only the rows needed by the prompt and
generated tokens are read from this 20.27 GiB table. No second copy
of the transformer or external draft model is needed.

Start with this `config.txt` for the accelerated path.

```ini
ui=0
ctx=1024
tokens=64
think=0
warmup=1
tune=1
mtp=2
```

Look for `Qwen4 packed panels=1`, `910/910 tensors` and `40/40 layers`
in the log. The packed path needs the capabilities below plus
`VK_KHR_shader_fma`. Use `mtp=0` for plain decode or score validation
(880 tensors). Keep `tune=1` when comparing to the BC-250 fast path.
Generic Qwen4 kernels use different arithmetic and can change token scores.

## GPU tuning

Start with `warmup=1` and `tune=1`. Look for `RDNA2 compute kernels=1`
in `smoke.log`. A zero means the generic path is active. The fast path
requires wave64 with selectable wave32, subgroup arithmetic, shuffle and
clustered operations, FP16, 8/16-bit storage and arithmetic, and integer
dot products. Queue selection and memory allocation stay on the PS5 path.

The title shares packed matrix kernels with the BC-250 build. For long
Qwen3 prompts a wave processes four state columns together, preserving
the original PS5 summation order and half-precision stores every 128
tokens. The BC-250 prefill default rounds the recurrent state differently.
Compare scores with the same driver, GGUF, prompt and context.

Measure plain generation with `mtp=0`. For Qwen GGUFs with an embedded
draft block, repeat with `mtp=3`. Glimmer's separate DFlash head is
outside the title's embedded MTP path. Use the generation line after
warmup and compare the same token count. The first run can include
compilation of pipelines that the warmup prompt did not exercise.

Glimmer spends some tokens on hidden reasoning even at minimum effort.
If `output.txt` is empty despite successful generation, try `think=0` and
allow more tokens and context for the answer.

## Browser chat and HTTP

Use a trusted private network. HTTP carries the key and messages in clear
text. Keep the port off the public internet. Select **HTTP server** in the
launcher to listen on port 8080 with a temporary access key shown on the TV.
Use the IP address in the console's Network settings. If you configure a key,
use that key instead. To start the server automatically, generate a fresh
`config.txt` on a PC and copy it to `/data/q36/`.

```sh
key=$(python3 -c 'import secrets; print(secrets.token_hex(24))')
printf 'port=8080\nkey=%s\ntokens=512\nthink=0\nwarmup=1\n' "$key" > config.txt
```

Launch QuarkStar and wait for `HTTP ready` in the log. Open
`http://<console-ip>:8080/` on a PC or phone and enter the key. Everyone
with the key shares **one conversation**. Requests run one at a time.
**New chat** clears history while keeping the model loaded. On context
exhaustion, shorten the prompt or start a new chat. HTTP mode ignores
`prompt.txt` and sends replies directly to the client.

The API uses a plain UTF-8 body, a content length and bearer authentication.
Each request closes its connection. Use the same key as the browser.

```sh
url=http://192.168.1.50:8080  # replace with the console address
curl -H "Authorization: Bearer $key" --data-binary 'What is a radix tree?' "$url/chat"
curl -H "Authorization: Bearer $key" --data-binary 'Give me an example.' "$url/chat"
curl -H "Authorization: Bearer $key" -X POST "$url/reset"
curl -H "Authorization: Bearer $key" -X POST "$url/shutdown"
```

Remove `port` or set it to 0 to stop automatic startup on the next launch.
Keep `config.txt`, cache files, private prompts and replies out of bug reports.

## GPU self-test

Before opening the GGUF, QuarkStar runs one workgroup of the embedded
`add.spv` shader. It reads back four sums and checks every result. A failure
stops startup before weight loading. You can try this with just the title
folder. Leave both `model.gguf` and `model.txt` absent and look for these
lines in `smoke.log`.

```text
q36-ps5: submitting GPU self-test
q36-ps5: submission 1 accepted
q36-ps5: fence 1 completed
q36-ps5: GPU self-test passed, 4/4 sums verified
```

With no model, the subsequent `cannot open model` and exit status 1 are
expected. With a model present, the same launch continues into inference.

## Model loading

The PS5 loader keeps GGUF v3 metadata, vocabulary and tensor descriptors in a
stable prefix of up to 32 MiB. It fills that prefix in 64 KiB increments as
the parser advances. It uses the engine's resident tensor plan to allocate
host-visible Vulkan buffers, then reads each tensor directly into its final
buffer with `pread`. The loader needs neither a file-backed mapping nor a
second copy of the weights in RAM. The CPU reads individual token embedding
rows on demand. Disabled draft tensors stay on disk.

Qwen4 packs eight-row groups into their final Vulkan buffers with a
reusable 2 MiB staging buffer. Unpacked tensors still load directly.
The title accepts resident Qwen4 35B-A3B Q2, Qwen3 27B, Qwen3 35B-A3B
and Muse Glimmer text variants. The weights, context, driver and working
buffers must fit in available memory. Vision, external draft models,
distributed inference and SSD expert streaming are outside this title's
current scope.

## Reading the log

- The log reports raw heap budgets and usage at startup, after upload,
  at the first token and at generation end. The UMA summary adds the
  positive budget balances across the shared pool. If the driver
  lacks memory budget reporting, the log gives total capacity and marks
  available memory unknown.
- The first four submissions log queue acceptance and fence completion
  separately. Later summaries give the accepted count and the latest
  completed submission. A failed submission or fence includes its `VkResult`.
- The reported Qwen file has 866 tensor descriptors. Expect
  `850/850 tensors, 9676118016 bytes resident` after upload or
  `865/865 tensors, 10024587264 bytes resident` with embedded MTP.
- During the first prompt batch, the log reports completed layers as GPU
  fences signal. A batch can finish several layers at once. Expect
  `64/64 layers` for Qwen3.8 27B and `52/52 layers` for Glimmer 1.5.
- `first token generated` records the token ID, prompt processing time,
  request time and elapsed time since the launcher opened the log.
  Compare the generation lines separately from warmup. Pipeline timing is
  cumulative. Each decode group can commit several tokens with MTP.

A completed single-prompt run should produce `output.txt`, generation statistics,
`q36-ps5: one-prompt returned 0` and `q36-ps5: finished status=0`.
If the log says `launcher log only`, the title could not redirect stdio.
The GPU, loading and generation markers still go directly to the log.

For console reports, include `smoke.log`, `build-info.txt`,
`radv-PROVENANCE.txt`, the model name and SHA-256, console model, firmware,
HEN and ShadowMountPlus versions. Save the kernel log if the title stops.

## PS5 Pro report

[MikeM64's report on #14](https://github.com/Ninnix/q36/issues/14#issuecomment-7879101532)
used a CFI-7119 on firmware 13.20 with kstuff-lite 1.15-dr-test3-stable and
ShadowMountPlus 1.7 Beta 12. PS5LM worked on the same console. Registration
required adding `sce_sys/icon0.png`. The [log](https://github.com/user-attachments/files/36602718/smoke.log)
from `94e64e7` shows that `/data/q36` was writable, then startup exited with
status 1 before calling the CLI. The launcher had tried to change directories
and only printed `errno` after more system calls. That message cannot identify
a mount failure. No shader read, Vulkan initialization or model load occurred.

The title now includes the icon and embeds its SPIR-V in `eboot.bin`.
[MikeM64's follow-up](https://github.com/Ninnix/q36/issues/14#issuecomment-7899687174)
confirmed three successful 64-token runs on `0e96e14` with Qwen3.8 27B.
They decoded at 24.32, 30.65 and 30.73 tokens/s with MTP off. The
[upstream RADV fix](https://github.com/mihawk-99/PS5_Mesa/commit/75238ae4db3249803df3deeba47340f6de27962e)
below corrects the doubled memory usage in those logs.

## Compare token scores

Run the console with `validate=1` and save `logits.txt`. Each row contains
the zero-based step, top token ID and logit, and runner-up ID and logit.
Readback affects timing. Compare to the same GGUF and prompt on a Linux
Vulkan machine after building the title shaders. Use a fresh directory
for each loader. The reference build disables PCI-specific kernel selection.

```sh
bash tests/ps5_reference.sh
work=$(mktemp -d)
for mode in mapped direct; do
    mkdir "$work/$mode"
    realpath gguf/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf > "$work/$mode/model.txt"
    echo validate=1 > "$work/$mode/config.txt"
    build/ps5/reference/"$mode" "$work/$mode" || exit 1
done
python3 ps5/check_logits.py "$work/mapped/logits.txt" "$work/direct/logits.txt"
python3 ps5/check_logits.py "$work/direct/logits.txt" /path/to/console/logits.txt
```

The comparison requires identical IDs and exact scores by default.
`--atol` sets an absolute logit tolerance. Once the first choices differ,
later steps have different input histories. The tool stops there and
reports both margins. A matching top-two trace covers only those scores.

Run the following on a compatible Linux GPU to compare `tune=0` and
`tune=1` with the direct loader. The script checks exact top-two scores
across a longer prompt, then times separate runs with readback disabled
and checks for nonempty, byte-identical replies. It loads one model at
a time. Omit the second argument for models without embedded MTP. Use
longer generations for sustained throughput measurements.

```sh
bash tests/ps5_tune.sh gguf/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf 3
bash tests/ps5_tune.sh gguf/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf
```

For Qwen4 on a BC-250, use the mapped BC-250 implementation as the
reference for the tuned direct loader. The harness checks which
kernels actually ran, compares top-two traces and checks both plain
and MTP replies.

```sh
bash tests/ps5_tune.sh --bc250 gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf 2
```

After building the reference executables, run the chat regression on
the same Qwen3.8 GGUF. It starts a temporary loopback server with MTP,
checks authentication and history, resets twice and tests a longer prompt.

```sh
python3 tests/ps5_chat.py gguf/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf
```

## Toolchain

Use x86-64 Linux and the public homebrew tools used by PS5LM. No console or
proprietary firmware is needed for compilation. Host prerequisites are listed
in PS5LM's [BUILDING.md](https://github.com/cobanov/PS5LM/blob/main/docs/BUILDING.md)
and [native CI workflow](https://github.com/cobanov/PS5LM/blob/main/.github/workflows/native-build.yml).
The PS5 title links the platform SDK, RADV and its C++ compiler runtime.

The build uses three driver patches from a pinned PS5LM checkout. The checkout
is only needed to apply the patches. Skip its submodules.

```sh
git clone --filter=blob:none --sparse https://github.com/cobanov/PS5LM.git /tmp/PS5LM
git -C /tmp/PS5LM sparse-checkout set patches/mesa
git -C /tmp/PS5LM checkout 80a38fe2d0092a97cbd7ff0d7548c30d54eb2b07
mkdir -p /tmp/quarkstar-ps5/.deps/src
cd /tmp/quarkstar-ps5/.deps/src
git clone https://github.com/mihawk-99/PS5_Vulkan.git
git -C PS5_Vulkan checkout f410e67a0241b3e8edcdbcd2a9b285dfc4a412ed
git clone https://github.com/mihawk-99/PS5_PayloadSDK.git
git -C PS5_PayloadSDK checkout b83202be73e930050e00de0f1b4d9ec46c0391bf
git clone https://github.com/mihawk-99/PS5_Mesa.git
git -C PS5_Mesa checkout 1ba9874f478657ccf6da72ce55f0260164cc0bd0
git -C PS5_Mesa am /tmp/PS5LM/patches/mesa/*.patch
git -C PS5_Mesa cherry-pick 75238ae4db3249803df3deeba47340f6de27962e
export PS5_VULKAN_ROOT=/tmp/quarkstar-ps5/.deps/src/PS5_Vulkan
cd "$PS5_VULKAN_ROOT"
bash tools/setup-native-dependencies.sh
PS5_MESA_REVISION=$(git -C ../PS5_Mesa rev-parse HEAD) bash tools/build-radv.sh release
make libc
mkdir -p build/host
cp build/runtime-shim/ps5-native-tool build/host/
```

Keep the terminal environment and return to the q36 checkout to run these commands.

```sh
make test-ps5                       # launcher, Agent, GPU self-test, GGUF, ICD dispatch and shaders
BUILD_JOBS=2 make ps5               # compile, link and sign the native title
```

`ps5/build.sh --objects-only` compiles target objects and all SPIR-V without
requiring a built RADV archive or signing tool. `VULKAN_HEADERS_ROOT` can name
the host directory containing `vulkan/` and `vk_video/` (default `/usr/include`).
All generated files live under `build/ps5`, separate from host binaries and
objects. The title folder `build/ps5/title/PPSA99576` contains `eboot.bin`,
`sce_sys/param.json`, `sce_sys/icon0.png` and `sce_module/libc.prx`. Loose
`vulkan/*.spv` files from earlier builds are ignored.
`build-info.txt` records the engine, PS5_Vulkan, and SDK revisions.
`radv-PROVENANCE.txt` records the driver build.

The Vulkan entry points are resolved from the statically linked RADV ICD after
instance creation. No Linux Vulkan loader or BC-250 device-ID requirement is
used. The SDK compiler targets `x86_64-sie-ps5`, with Zen 2 CPU instructions.
The RADV link recipe supplies direct-memory allocation and thread wrappers.
`isatty` reports no terminal. `posix_fadvise` is a local cache
hint stub because no title module exports it. Engine error exits use the same
title shutdown path as normal completion.

To compare every embedded module with the compiler output after a build, run
the host test from a directory without loose shaders.

```sh
cc -std=c11 -Ibuild/ps5 tests/ps5_shaders_test.c -o build/ps5/check-shaders
mkdir -p build/ps5/empty
(cd build/ps5/empty && ../check-shaders ..)
```
