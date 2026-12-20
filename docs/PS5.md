# Native PS5 smoke test

This branch prepares the native homebrew title requested in
[PS5LM issue #48](https://github.com/cobanov/PS5LM/issues/48#issuecomment-6555518117).
It targets the PS5 SDK and PS5_Vulkan's RADV, with the same one-prompt invocation
proposed at q36 `d9a665a`. The engine sources come from this branch, including
subsequent upstream fixes. Retail-console model loading and generation are
**unverified**.

The output is a separate title, `PPSA99576`, named **q36 smoke test**. It runs
the existing q36 CLI once, writes a log, and closes through
`sceSystemServiceLoadExec("exit")`. There is no dashboard or engine selector.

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

Prepare the same revisions as PS5LM's native build at
`80a38fe2d0092a97cbd7ff0d7548c30d54eb2b07`. The PS5LM checkout supplies the three
Mesa patches. You can skip its llama.cpp and UI submodules.

```sh
git clone https://github.com/cobanov/PS5LM.git /tmp/PS5LM
git -C /tmp/PS5LM checkout 80a38fe2d0092a97cbd7ff0d7548c30d54eb2b07
mkdir -p /tmp/PS5LM/.deps/src
cd /tmp/PS5LM/.deps/src
git clone https://github.com/mihawk-99/PS5_Vulkan.git
git -C PS5_Vulkan checkout f410e67a0241b3e8edcdbcd2a9b285dfc4a412ed
git clone https://github.com/mihawk-99/PS5_PayloadSDK.git
git -C PS5_PayloadSDK checkout b83202be73e930050e00de0f1b4d9ec46c0391bf
git clone https://github.com/mihawk-99/PS5_Mesa.git
git -C PS5_Mesa checkout 1ba9874f478657ccf6da72ce55f0260164cc0bd0
git -C PS5_Mesa am /tmp/PS5LM/patches/mesa/*.patch
export PS5_VULKAN_ROOT=/tmp/PS5LM/.deps/src/PS5_Vulkan
cd "$PS5_VULKAN_ROOT"
bash tools/setup-native-dependencies.sh
PS5_MESA_REVISION=$(git -C ../PS5_Mesa rev-parse HEAD) bash tools/build-radv.sh release
make libc
mkdir -p build/host
cp build/runtime-shim/ps5-native-tool build/host/
```

Keep the terminal environment and return to the q36 checkout to run these commands.

```sh
make test-ps5                       # launcher, ICD dispatch, cleanup and shader lookup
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

## What Kyty can test

The launcher writes directly to the log descriptor and reads the first line
of `model.txt` with `read`. When `fdopen` works, the CLI shares that descriptor
through one unbuffered stream. If it fails, `smoke.log` still records the
arguments, the file mapping attempt and any return status.

On 2026-12-20 the signed title passed both static inspections and the host
test matched all 326 embedded modules byte for byte. On a BC-250,
[KytyPS5-Native](https://github.com/MastaG/KytyPS5-Native) nightly
`3524ab1` entered the CLI, completed Vulkan initialization and opened
`Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf`. The last line of the guest log was
`q36-ps5: file-backed mmap, 13124419872 bytes`. This is the size requested.
Kyty [only implements anonymous mappings](https://github.com/MastaG/KytyPS5-Native/blob/3524ab1fff8c39c66cc689dfdcaf9097a16cea31/src/libs/libKernel.cpp#L2285-L2299)
and stopped there before reading the model tensors or generating tokens.

To repeat the startup check on Linux, set `KYTY` to an absolute path to a
standalone `kyty_emulator`. To test the mapping step, set `MODEL` to an
absolute GGUF path. Without it the title tries the console's default path.

```sh
title="$PWD/build/ps5/title/PPSA99576"
work=$(mktemp -d)
(
    cd "$work" || exit 1
    export HOME="$work" XDG_CONFIG_HOME="$work/config" XDG_CACHE_HOME="$work/cache"
    export XDG_DATA_HOME="$work/share" XDG_STATE_HOME="$work/state"
    data=_DownloadData/PPSA99576/q36
    mkdir -p "$data"
    if [ -n "${MODEL:-}" ]; then
        ln -s "$MODEL" "$data/model.gguf"
        echo /download0/q36/model.gguf > "$data/model.txt"
    fi
    status=0
    KYTY_NATIVE_GPU=0 timeout -k 3s 15s "$KYTY" --game "$title" --no-splash || status=$?
    cat "$data/smoke.log"
    exit "$status"
)
```

Kyty supplies its own mounts. It cannot verify ShadowMountPlus registration
or the console's permissions. Checking SPIR-V headers does not execute any
shaders. Linux Vulkan inference on the BC-250 exercises a different driver.

## Console handoff

Use the HEN, ShadowMountPlus, and firmware combination already working with
PS5LM. This branch establishes no additional supported firmware versions.
Close PS5LM before testing so its GPU allocations are released. Install the
complete title folder under `/data/homebrew/PPSA99576`, register it through
ShadowMountPlus, and launch **q36 smoke test** from the home screen for the
foreground user. Sending `eboot.elf` directly to elfldr would run the wrong
kind of process and is not this test.

Allow the new title access to `/data`, as PS5LM requires. For OnionHEN that means
adding `PPSA99576` to `app_jailbreak.exact_title_ids`. The title sends the same
`/download0/etahen_jailbreak` PID request as PS5LM and waits up to ten seconds.
The default model path is

```text
/data/PS5LM/models/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf
```

Download the model on the PC with `./download_model.sh 27b-gsq` and transfer
it with the console's payload FTP server, or reuse the existing file. Do not
bundle the model into the title. For a different location, place its absolute
console path on the first line of `/data/q36/model.txt`. The app uses
`/download0/q36` when it cannot write `/data/q36/smoke.log`, then tries
`/mnt/sandbox/PPSA99576_<slot>/download0/q36` if necessary. It reads `model.txt`
beside `smoke.log`. A USB model path must also be visible to the title.

Each launch uses these fixed arguments with MTP disabled.

```sh
Q36_THREADS=2 ./q36 --vulkan \
  -m /data/PS5LM/models/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf \
  --ctx 2048 -t 2 --temp 0 -n 64 \
  -p "Explain what a radix tree is."
```

Save `smoke.log` before relaunching. Each run replaces it. Look for the
embedded shader count, CLI arguments, Vulkan device and file mapping size
in that order. If the log says `launcher log only`, CLI output and the Vulkan
device name may be missing.
After a normal run, the log includes the generated text,
q36's generation statistics, `q36-ps5: one-prompt returned 0`, and
`q36-ps5: finished status=0`. A nonzero status or missing completion line is
not a pass. Check that generation actually produced tokens. The TV has no progress UI.

For the issue, share the log, `build-info.txt`, `radv-PROVENANCE.txt`, model
filename and SHA-256, firmware, HEN and ShadowMountPlus versions. Include the
Vulkan device/features, model-load result, generated output and token count.
If it fails, keep the log and kernel log from that run. Memory mapping, pool
capacity, shader execution, shutdown and performance all still need testing
on a retail console.
