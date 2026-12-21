#!/usr/bin/env bash
# Compare the title's two dispatch paths on one Vulkan device and driver.
set -euo pipefail
if [[ $# != 1 && ( $# != 2 || ! $2 =~ ^[2-8]$ ) ]]; then
    echo "usage: $0 model.gguf [mtp-depth]" >&2
    exit 2
fi
model=$(realpath -e "$1")
mtp=${2:-0}
cd "$(dirname "$0")/.."
work=$(mktemp -d)
echo "PS5 tuning logs in $work"

# Cross the 32-token prefill threshold and the 128-token state boundary.
printf 'Read these notes and answer the question that follows. ' > "$work/prompt.txt"
for i in {1..9}; do
    printf 'A database stores keys in a radix tree and logs changes to disk before committing the transaction. '
done >> "$work/prompt.txt"
printf 'Which data structure stores the keys? Reply with its name only.' >> "$work/prompt.txt"

run() {
    local dir="$work/$1-$2"
    mkdir "$dir"
    ln -s "$model" "$dir/model.gguf"
    cp "$work/prompt.txt" "$dir/prompt.txt"
    printf 'tune=%d\nwarmup=1\nthink=0\ntokens=256\nvalidate=%d\nmtp=%d\n' "$2" "$3" "$4" > "$dir/config.txt"
    build/ps5/reference/direct "$dir"
    grep -qx "q36-ps5: RDNA2 compute kernels=$2" "$dir/smoke.log" ||
        { echo "Requested kernel path unavailable in $dir" >&2; exit 1; }
    grep -q 'generation status=0, tokens=[1-9]' "$dir/smoke.log"
    grep -q '[^[:space:]]' "$dir/output.txt" ||
        { echo "No visible answer in $dir/output.txt" >&2; exit 1; }
    if [[ $3 == 0 ]]; then
        printf '%s tune=%d ' "$1" "$2"
        grep '^q36: prefill:' "$dir/smoke.log" | tail -1
    fi
}

# Score readbacks serialize the GPU. Time independent runs without them.
for tune in 0 1; do run scores "$tune" 1 0; done
python3 ps5/check_logits.py "$work"/scores-{0,1}/logits.txt
for tune in 0 1; do
    run plain "$tune" 0 0
    cmp "$work/scores-0/output.txt" "$work/plain-$tune/output.txt"
    if ((mtp)); then
        run mtp "$tune" 0 "$mtp"
        cmp "$work/scores-0/output.txt" "$work/mtp-$tune/output.txt"
    fi
done
