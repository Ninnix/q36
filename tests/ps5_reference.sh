#!/usr/bin/env bash
# Build both loaders against the same embedded shaders and host driver.
set -euo pipefail
cd "$(dirname "$0")/.."
out=build/ps5/reference
mkdir -p "$out"
test -f build/ps5/shaders.inc || { echo 'Build the PS5 shaders first.' >&2; exit 1; }
cc=${CC:-clang}
flags=(-std=c11 -O2 -march=native -D_GNU_SOURCE -fno-finite-math-only -I. -Ibuild/ps5)
for src in q36_ssd q36_distributed q36_image ps5/shaders ps5/inference ps5/http; do
    "$cc" "${flags[@]}" -c "$src.c" -o "$out/${src##*/}.o"
done
for mode in direct mapped; do
    opts=()
    if [[ $mode == direct ]]; then opts=(-DQ36_PS5_DIRECT); fi
    "$cc" "${flags[@]}" "${opts[@]}" -DQ36_EMBED_SHADERS tests/ps5_reference.c \
        q36.c q36_vulkan.c "$out"/{q36_ssd,q36_distributed,q36_image,shaders,inference,http}.o \
        -lm -pthread -ldl -lvulkan -o "$out/$mode"
done
