# QuarkStar on PS5

**QuarkStar** (`PPSA99576`) is an experimental, standalone homebrew title.
It runs one fixed prompt, writes `smoke.log` and exits. The package includes
the engine, RADV, embedded SPIR-V, the title runtime and the icon. It requires
a homebrew-enabled console and a compatible GGUF. You do not need to install
PS5LM, llama.cpp or a separate Vulkan runtime. Generation on PS5 hardware
remains **unverified**.

## Install and run

1. Copy the complete `PPSA99576` folder to `/data/homebrew/PPSA99576` and
   register it with ShadowMountPlus. Give the title access to `/data`.
2. Copy the GGUF to `/data/q36/model.gguf`. To reuse a file elsewhere, put
   its absolute console path on the first line of `/data/q36/model.txt`.
   This file takes precedence. Remove it to use the default again.
3. Launch **QuarkStar** from the home screen and retrieve
   `/data/q36/smoke.log` before the next launch overwrites it.
   There is no progress display on the TV.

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

The default launch is equivalent to this invocation with MTP disabled.

```sh
Q36_THREADS=2 ./q36 --vulkan -m /data/q36/model.gguf \
  --ctx 2048 -t 2 --temp 0 -n 64 -p "Explain what a radix tree is."
```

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

The title accepts the engine's resident Qwen3 27B, Qwen3 35B-A3B and Muse
Glimmer text variants. The weights, context, driver and working buffers must
fit in available memory. Qwen4, vision, draft models, distributed inference
and SSD expert streaming are outside this title's current scope.

## Reading the log

- Each GPU heap reports its estimated available bytes, budget and usage at
  startup, after upload, at the first token and at generation end. Available
  memory is the driver's budget minus usage, floored at zero. If the driver
  lacks memory budget reporting, the log gives total capacity and marks
  available memory unknown.
- The first four submissions log queue acceptance and fence completion
  separately. Later summaries give the accepted count and the latest
  completed submission. A failed submission or fence includes its `VkResult`.
- The reported Qwen file has 866 tensor descriptors. Expect
  `850/850 tensors, 9676118016 bytes resident` after upload.
- During the first prompt batch, the log reports completed layers as GPU
  fences signal. A batch can finish several layers at once. Expect
  `64/64 layers` for Qwen3.8 27B and `52/52 layers` for Glimmer 1.5.
- `first token generated` records the first non-EOS token ID and prompt
  processing time. The final generation line gives the status and token count.

A completed inference run should produce text, generation statistics,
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

The title now includes the icon and embeds its SPIR-V in `eboot.bin`. It
checks the module headers before redirecting stdout and stderr. The next
console test can reuse the reported GGUF, whose SHA-256 matches `27b-gsq`.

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
make test-ps5                       # launcher, GPU self-test, GGUF, ICD dispatch and shaders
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
