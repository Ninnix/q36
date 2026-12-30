#!/bin/sh
set -eu

Q36_REPO="Ninnix96/Qwen3.6-35B-A3B-gguf"
Q38_REPO="ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF"
Q38_FLASH_REPO="Ninnix96/Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-gguf"
Q4_35B_REPO="unsloth/Qwen4-35B-A3B-GGUF"
MUSE_REPO="unsloth/Muse-Glimmer-1.5-30B-GGUF"
MUSE_DFLASH2_REPO="Ninnix96/Muse-Glimmer-1.5-30B-DFlash2-GGUF"
INKLING_2_REPO="ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF"
INKLING_DSPARK_REPO="Ninnix96/Inkling-2-Mini-DSpark-GGUF"
NEMOCHONK_REPO="unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"
NEMOCHONK_MTP_REPO="Ninnix96/NemoChonk-Nano-95B-A7B-Preview-MTP-GGUF"

Q2_FILE="Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf"
Q4_FILE="Qwen3.6-35B-A3B-IQ4XS-Q4K-Q8.gguf"
DENSE_FILE="Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf"
DENSE_Q6_FILE="Qwen3.8-27B-UD-Q6_K.gguf"
QWEN4_FILE="Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
QWEN4_Q4_FILE="Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
QWEN4_ENGRAM_FILE="Qwen4-35B-A3B-engram-Q8_0.gguf_file"
FLASH_FILE="Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-IQ2_XXS-00001-of-00002.gguf"
FLASH_NGRAM_FILE="Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-IQ2_XXS-00002-of-00002.gguf"
INKLING_FILE="Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
INKLING_DSPARK_FILE="Inkling-2-Mini-DSpark-333M.gguf"
MUSE_FILE="Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf"
MUSE_DFLASH2_FILE="Muse-Glimmer-1.5-30B-DFlash2-Q2-600M.gguf"
NEMOCHONK_FILE="NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
NEMOCHONK_MTP_FILE="NemoChonk-Nano-95B-A7B-Preview-MTP-IQ2_XXS-350M.gguf"

INKLING_VISION_REPO="unsloth/Inkling-2-Mini-GGUF"
Q36_VISION_REPO="unsloth/Qwen3.6-35B-A3B-GGUF"
Q38_Q6_VISION_REPO="unsloth/Qwen3.8-27B-GGUF"
VISION_REMOTE="mmproj-F16.gguf"
VISION_FILE="Qwen3.6-35B-A3B-mmproj-F16.gguf"
DENSE_VISION_FILE="Qwen3.8-27B-mmproj-F16.gguf"
QWEN4_VISION_FILE="Qwen4-35B-A3B-mmproj-F16.gguf"
INKLING_VISION_FILE="Inkling-2-Mini-mmproj-F16.gguf"
NEMOCHONK_VISION_FILE="NemoChonk-Nano-95B-A7B-Preview-mmproj-F16.gguf"
MUSE_VISION_FILE="mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OUT_DIR=${Q36_GGUF_DIR:-"$ROOT/gguf"}
case "$OUT_DIR" in
    /*) ;;
    *) OUT_DIR="$ROOT/$OUT_DIR" ;;
esac
TOKEN=${HF_TOKEN:-}

usage() {
    cat <<EOF
QuarkStar GGUF downloader

Usage:
  ./download_model.sh q36-q2 [--token TOKEN]
  ./download_model.sh q36-q4 [--token TOKEN]
  ./download_model.sh q38-27b [--token TOKEN]
  ./download_model.sh q38-27b-q6 [--token TOKEN]
  ./download_model.sh qwen4-35b [--token TOKEN]
  ./download_model.sh qwen4-35b-q4 [--token TOKEN]
  ./download_model.sh qwen4-vision [--token TOKEN]
  ./download_model.sh q38-fn [--token TOKEN]
  ./download_model.sh glimmer15 [--token TOKEN]
  ./download_model.sh muse-vision [--token TOKEN]
  ./download_model.sh muse-dflash2 [--token TOKEN]
  ./download_model.sh inkling2-mini [--token TOKEN]
  ./download_model.sh inkling2-mini-dspark [--token TOKEN]
  ./download_model.sh inkling2-mini-vision [--token TOKEN]
  ./download_model.sh nemochonk [--token TOKEN]
  ./download_model.sh nemochonk-mtp [--token TOKEN]
  ./download_model.sh nemochonk-vision [--token TOKEN]
  ./download_model.sh qwen36-vision [--token TOKEN]
  ./download_model.sh qwen38-vision [--token TOKEN]

Targets:
  q36-q2
       Qwen3.6 MoE quant from $Q36_REPO, about 12.1 GB on disk.
       Routed MoE experts use IQ2_XXS for gate/up and Q2_K for down.
       The rest of the tensors are left at higher precision. This model
       fits a BC-250 with 16 GB of unified GDDR6 fully resident.
       Includes a 333 MB MTP head. Enable it with --mtp.

  q36-q4
       Qwen3.6 MoE IQ4_XS gate/up and Q4_K down, about 19.05 GiB.
       Use SSD streaming on one BC-250, or a two-board layer pipeline.

  q38-27b
       Dense Qwen3.8 27B GSQ-RCO IQ3_XXS from $Q38_REPO, about 9.73 GiB.
       Includes an embedded MTP head. Enable it with --mtp.
       Uses the qwen38-vision projector.

  q38-27b-q6
       Dense Qwen3.8 27B Dynamic Q6_K quant from $Q38_Q6_VISION_REPO, about 20.5 GiB.
       Use a two-board layer pipeline on BC-250. Includes an embedded MTP
       head. Enable it with --mtp on the coordinator. CPU inference supported.

  qwen4-35b
       Qwen4-35B-A3B UD-IQ2_XXS from $Q4_35B_REPO.
       Downloads the model and shared Q8_0 engram (34.2 GB total).
       Default for Vulkan and CPU builds. Keep both files together.

  qwen4-35b-q4
       Qwen4-35B-A3B UD-Q4_K_M from $Q4_35B_REPO.
       Downloads the model and shared Q8_0 engram (45.4 GB total) for CPU,
       Vulkan SSD streaming, or a distributed coordinator. Pass the first shard with -m.

  qwen4-vision
       Qwen4-35B-A3B F16 vision projector from $Q4_35B_REPO.
       Pass --vision "$OUT_DIR/$QWEN4_VISION_FILE" for Vulkan vision.

  q38-fn
       Qwen3.8 Flash Next GSQ-RCO Coder from $Q38_FLASH_REPO.
       Downloads both required GGUF shards, about 50.8 GB in total.
       Keep them together and pass the first shard with -m. The n-gram
       shard stays on the coordinator in distributed mode. No MTP head.

  glimmer15
       Muse Glimmer 1.5 30B UD-IQ3_XXS from $MUSE_REPO, about 12.2 GiB.

  muse-vision
       Muse Glimmer 1.5 Q4_K_M vision projector from $MUSE_REPO, about 1.55 GiB.
       Pass --vision "$OUT_DIR/$MUSE_VISION_FILE" for disk-streamed Vulkan vision.

  muse-dflash2
       Supported 596.8 MB Muse Glimmer 1.5 DFlash2 head from $MUSE_DFLASH2_REPO.
       Pass --mtp "$OUT_DIR/$MUSE_DFLASH2_FILE" with the Muse target on Vulkan.

  inkling2-mini
       Inkling-2-Mini GSQ-RCO IQ3_S from $INKLING_2_REPO, about 10.6 GiB.
       Its file-backed embedding table leaves more GPU memory for context.

  inkling2-mini-dspark
       Optional 333 MB speculative decoding head for Inkling-2-Mini
       from $INKLING_DSPARK_REPO. Pass --mtp "$OUT_DIR/$INKLING_DSPARK_FILE"
       alongside the Inkling target on a single BC-250.

  inkling2-mini-vision
       Inkling-2-Mini F16 vision projector from $INKLING_VISION_REPO.
       It is downloaded as $INKLING_VISION_FILE for disk-streamed Vulkan vision.

  nemochonk
       NemoChonk Nano 95B-A7B Preview UD-IQ2_XXS from
       $NEMOCHONK_REPO, about 24.9 GiB.

  nemochonk-mtp
       QuarkStar's default 350M speculative decoding head (342 MB)
       from $NEMOCHONK_MTP_REPO. Use it with the nemochonk target
       on Vulkan. On two boards, pass --mtp only on the coordinator.

  nemochonk-vision
       NemoChonk Nano F16 vision projector from $NEMOCHONK_REPO, about 3.11 GiB.
       Pass --vision "$OUT_DIR/$NEMOCHONK_VISION_FILE" for disk-streamed vision.

  qwen36-vision
       Qwen3.6 35B A3B F16 vision projector from $Q36_VISION_REPO.
       It is downloaded as $VISION_FILE and does not update ./q36moe.gguf.

  qwen38-vision
       Qwen3.8 27B F16 vision projector from $Q38_Q6_VISION_REPO.
       It is downloaded as $DENSE_VISION_FILE and does not update ./q36moe.gguf.

Options:
  --token TOKEN  Hugging Face token. Otherwise HF_TOKEN or the local HF
                 token cache is used if present. The main repository is
                 public, so a token is usually not required.

Environment:
  Q36_GGUF_DIR   Directory used for downloaded GGUF files.
                 Default: ./gguf

After a main-model download the script updates the legacy link:
  ./q36moe.gguf -> <download directory>/<selected model>

Every file is checked against its expected size and SHA-256 before use,
including existing downloads. A mismatch stops the script and keeps the file
for inspection. Move it aside before retrying. Requires sha256sum or shasum.

With the default output directory, use qwen4-35b for Vulkan and CPU or q36-q2 for Metal:
  ./q36 -p "Hello"
  ./q36-server --ctx 32768

Enable the embedded Qwen4 MTP head on resident Vulkan:
  ./q36 --mtp --mtp-draft 2 -p "Hello"

EOF
}

if [ $# -eq 0 ]; then
    usage
    exit 1
fi

MODEL=$1
shift
LINK_MODEL=1
MODEL_REMOTE=
MODEL_EXTRA_REMOTE=

case "$MODEL" in
    q36-q2) MODEL_REPO=$Q36_REPO; MODEL_FILE=$Q2_FILE ;;
    q36-q4) MODEL_REPO=$Q36_REPO; MODEL_FILE=$Q4_FILE ;;
    q38-27b) MODEL_REPO=$Q38_REPO; MODEL_FILE=$DENSE_FILE ;;
    q38-27b-q6) MODEL_REPO=$Q38_Q6_VISION_REPO; MODEL_FILE=$DENSE_Q6_FILE ;;
    qwen4-35b)
        MODEL_REPO=$Q4_35B_REPO
        MODEL_REMOTE=UD-IQ2_XXS/$QWEN4_FILE
        MODEL_FILE=$QWEN4_FILE
        MODEL_EXTRA_REMOTE=engram/$QWEN4_ENGRAM_FILE
        ;;
    qwen4-35b-q4)
        MODEL_REPO=$Q4_35B_REPO
        MODEL_REMOTE=UD-Q4_K_M/$QWEN4_Q4_FILE
        MODEL_FILE=$QWEN4_Q4_FILE
        MODEL_EXTRA_REMOTE=engram/$QWEN4_ENGRAM_FILE
        ;;
    qwen4-vision)
        MODEL_REPO=$Q4_35B_REPO
        MODEL_REMOTE=$VISION_REMOTE
        MODEL_FILE=$QWEN4_VISION_FILE
        LINK_MODEL=0
        ;;
    q38-fn)
        MODEL_REPO=$Q38_FLASH_REPO
        MODEL_FILE=$FLASH_FILE
        MODEL_EXTRA_REMOTE=$FLASH_NGRAM_FILE
        ;;
    glimmer15) MODEL_REPO=$MUSE_REPO; MODEL_FILE=$MUSE_FILE ;;
    muse-vision)
        MODEL_REPO=$MUSE_REPO
        MODEL_FILE=$MUSE_VISION_FILE
        LINK_MODEL=0
        ;;
    muse-dflash2)
        MODEL_REPO=$MUSE_DFLASH2_REPO
        MODEL_FILE=$MUSE_DFLASH2_FILE
        LINK_MODEL=0
        ;;
    inkling2-mini) MODEL_REPO=$INKLING_2_REPO; MODEL_FILE=$INKLING_FILE ;;
    nemochonk) MODEL_REPO=$NEMOCHONK_REPO; MODEL_FILE=$NEMOCHONK_FILE ;;
    nemochonk-vision)
        MODEL_REPO=$NEMOCHONK_REPO
        MODEL_REMOTE=$VISION_REMOTE
        MODEL_FILE=$NEMOCHONK_VISION_FILE
        LINK_MODEL=0
        ;;
    nemochonk-mtp)
        MODEL_REPO=$NEMOCHONK_MTP_REPO
        MODEL_FILE=$NEMOCHONK_MTP_FILE
        LINK_MODEL=0
        ;;
    inkling2-mini-dspark)
        MODEL_REPO=$INKLING_DSPARK_REPO
        MODEL_FILE=$INKLING_DSPARK_FILE
        LINK_MODEL=0
        ;;
    inkling2-mini-vision)
        MODEL_REPO=$INKLING_VISION_REPO
        MODEL_REMOTE=$VISION_REMOTE
        MODEL_FILE=$INKLING_VISION_FILE
        LINK_MODEL=0
        ;;
    qwen36-vision)
        MODEL_REPO=$Q36_VISION_REPO
        MODEL_REMOTE=$VISION_REMOTE
        MODEL_FILE=$VISION_FILE
        LINK_MODEL=0
        ;;
    qwen38-vision)
        MODEL_REPO=$Q38_Q6_VISION_REPO
        MODEL_REMOTE=$VISION_REMOTE
        MODEL_FILE=$DENSE_VISION_FILE
        LINK_MODEL=0
        ;;
    -h|--help|help)
        usage
        exit 0
        ;;
    *)
        echo "Unknown model: $MODEL" >&2
        echo >&2
        usage >&2
        exit 1
        ;;
esac

while [ $# -gt 0 ]; do
    case "$1" in
        --token)
            shift
            if [ $# -eq 0 ]; then
                echo "Missing value after --token" >&2
                exit 1
            fi
            TOKEN=$1
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
    shift
done

if [ -z "$MODEL_REMOTE" ]; then
    MODEL_REMOTE=$MODEL_FILE
fi

if [ -z "$TOKEN" ] && [ -n "${HOME:-}" ] && [ -s "$HOME/.cache/huggingface/token" ]; then
    TOKEN=$(cat "$HOME/.cache/huggingface/token")
fi

if ! command -v sha256sum >/dev/null 2>&1 && ! command -v shasum >/dev/null 2>&1; then
    echo "Download verification requires sha256sum or shasum." >&2
    exit 1
fi

# Sizes and SHA-256 hashes from the Hugging Face LFS metadata.
artifact_identity() {
    case "$1" in
        "$Q2_FILE")
            expected_bytes=12070095168
            expected_sha=4dab0f76b675cc1215b7ee599e85d2a5bbc97a20bd6fca18a8f35e343d90c013
            ;;
        "$Q4_FILE")
            expected_bytes=20458702976
            expected_sha=17597eb07526022e9f0c73730174cad3daf5ae53b2ce4a64ddfe4461323dc5fe
            ;;
        "$DENSE_FILE")
            expected_bytes=10442827840
            expected_sha=63f29a2189a6b4cc31f81e093d3856ad293a5583114439f41ae1ed7af4093262
            ;;
        "$DENSE_Q6_FILE")
            expected_bytes=21980441504
            expected_sha=6cac55f876015d6d4b94b1656d23f79f424ac9b583652aedf0633dba116576a8
            ;;
        "$QWEN4_FILE")
            expected_bytes=12396617824
            expected_sha=ec9685f94d5e0340e5a13c1064d6aaaf0b595fc7720ac4c2bc808fc5a5d5fa80
            ;;
        "$QWEN4_Q4_FILE")
            expected_bytes=23664328800
            expected_sha=d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433
            ;;
        "$QWEN4_ENGRAM_FILE")
            expected_bytes=21760487616
            expected_sha=0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec
            ;;
        "$FLASH_FILE")
            expected_bytes=21986609760
            expected_sha=f519acc9e3c6d570299224f589b5d1b0a7868698ea1736809480f87dbb07a1e9
            ;;
        "$FLASH_NGRAM_FILE")
            expected_bytes=28800138432
            expected_sha=316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113
            ;;
        "$MUSE_FILE")
            expected_bytes=13124419872
            expected_sha=918bf98a2073289dae48e07bfcd3de764140a68ae1fda41e472cc99328ad4de1
            ;;
        "$MUSE_VISION_FILE")
            expected_bytes=1664293824
            expected_sha=117d56155de6e58119cc05d29ec1a7a9870c27430ec519648c3323bd3179a629
            ;;
        "$MUSE_DFLASH2_FILE")
            expected_bytes=596810112
            expected_sha=f74d02d90ab892954f92b9aa76715c256cf0886e8dba617a7bf04e0af0a6120e
            ;;
        "$NEMOCHONK_FILE")
            expected_bytes=26760020512
            expected_sha=72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839
            ;;
        "$NEMOCHONK_VISION_FILE")
            expected_bytes=3339516384
            expected_sha=35d858593cc3a0e5a235e830a02a1aa01956e7f9ffc515475902eef2ae8776c0
            ;;
        "$NEMOCHONK_MTP_FILE")
            expected_bytes=341986656
            expected_sha=52196ae8cec47eb156e6f642c6656d94b14dd69ba8818045d0de8f7b4ddb5baa
            ;;
        "$INKLING_FILE")
            expected_bytes=11425259648
            expected_sha=8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb
            ;;
        "$INKLING_DSPARK_FILE")
            expected_bytes=333053536
            expected_sha=89cddd423e0b05a55ee97384c6cc3b45e608e683f5a70030892bfceb9dfa6f05
            ;;
        "$VISION_FILE")
            expected_bytes=899283680
            expected_sha=8971ee4f331ff0a4c609374f32984b3d4e6dc086c0aa35f1d637fad1829e887f
            ;;
        "$DENSE_VISION_FILE")
            expected_bytes=927607488
            expected_sha=cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e
            ;;
        "$QWEN4_VISION_FILE")
            expected_bytes=899283200
            expected_sha=3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6
            ;;
        "$INKLING_VISION_FILE")
            expected_bytes=639348160
            expected_sha=3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f
            ;;
        *)
            echo "Missing artifact identity: $1" >&2
            exit 1
            ;;
    esac
}

file_sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sum=$(sha256sum < "$1")
    else
        sum=$(shasum -a 256 < "$1")
    fi
    printf '%s\n' "${sum%% *}"
}

verify_download() {
    artifact_identity "$1"
    if [ "$(wc -c < "$2")" -ne "$expected_bytes" ]; then
        echo "Incorrect file size: $2. Move the file aside and retry." >&2
        exit 1
    fi
    echo "Verifying SHA-256: $2"
    if [ "$(file_sha256 "$2")" != "$expected_sha" ]; then
        echo "Checksum mismatch: $2. Move the file aside and retry; it was not accepted." >&2
        exit 1
    fi
}

download_one() {
    repo=$1
    remote=$2
    file=$3
    out="$OUT_DIR/$file"
    part="$out.part"
    # The two Qwen4 targets can publish the same verified engram independently.
    if [ "$file" = "$QWEN4_ENGRAM_FILE" ]; then
        part="$out.$MODEL.part"
    fi
    aria2_part="$out.aria2"
    url="https://huggingface.co/$repo/resolve/main/$remote"

    mkdir -p "$OUT_DIR"

    # Refuse to interleave with a half-done aria2 download. The user
    # probably wanted that one to finish, not a parallel curl.
    if [ -e "$aria2_part" ]; then
        echo "Found incomplete aria2 download sidecar: $aria2_part" >&2
        echo "Finish or remove that partial download before using this curl downloader." >&2
        exit 1
    fi

    # Unsloth replaced the first shard in place. Only upgrade a known
    # predecessor and keep it usable until the new file verifies.
    previous_bytes=11876524128
    previous_sha=a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b
    if [ "$file" = "$QWEN4_FILE" ] && [ -f "$out" ] &&
       [ "$(wc -c < "$out")" -eq "$previous_bytes" ] &&
       [ "$(file_sha256 "$out")" = "$previous_sha" ]; then
        echo "Updating $file"
    elif [ -e "$out" ]; then
        verify_download "$file" "$out"
        echo "Already downloaded: $out"
        return
    fi

    echo "Downloading $remote as $file"
    echo "from https://huggingface.co/$repo"
    echo "If the download stops, run the same command again to resume it."

    if [ -n "$TOKEN" ]; then
        printf 'Authorization: Bearer %s\n' "$TOKEN" |
            curl -fL --progress-meter -C - -H @- -o "$part" "$url"
    else
        curl -fL --progress-meter -C - -o "$part" "$url"
    fi

    verify_download "$file" "$part"
    mv "$part" "$out"
}

download_one "$MODEL_REPO" "$MODEL_REMOTE" "$MODEL_FILE"
if [ -n "$MODEL_EXTRA_REMOTE" ]; then
    download_one "$MODEL_REPO" "$MODEL_EXTRA_REMOTE" "${MODEL_EXTRA_REMOTE##*/}"
fi

if [ "$MODEL" = "qwen36-vision" ]; then
    echo
    echo "Vision projector downloaded. Use it with Qwen3.6:"
    echo "  ./q36 -m \"$OUT_DIR/$Q2_FILE\" --vision \"$OUT_DIR/$VISION_FILE\""
elif [ "$MODEL" = "qwen38-vision" ]; then
    echo
    echo "Vision projector downloaded. Use it with the dense model:"
    echo "  ./q36 -m \"$OUT_DIR/$DENSE_FILE\" --vision \"$OUT_DIR/$DENSE_VISION_FILE\""
elif [ "$MODEL_FILE" = "$MUSE_VISION_FILE" ]; then
    echo
    echo "  ./q36 --vulkan -m \"$OUT_DIR/$MUSE_FILE\" --vision \"$OUT_DIR/$MUSE_VISION_FILE\""
    echo "  /read photo.png Describe the image."
elif [ "$MODEL_FILE" = "$MUSE_DFLASH2_FILE" ]; then
    echo
    echo "  ./q36 --vulkan -m \"$OUT_DIR/$MUSE_FILE\" --mtp \"$OUT_DIR/$MUSE_DFLASH2_FILE\" --mtp-draft 4 --mtp-margin 0"
elif [ "$MODEL_FILE" = "$INKLING_VISION_FILE" ]; then
    echo
    echo "Vision projector downloaded. Use it with Inkling-2-Mini:"
    echo "  ./q36 --vulkan -m \"$OUT_DIR/$INKLING_FILE\" --vision \"$OUT_DIR/$INKLING_VISION_FILE\""
elif [ "$MODEL_FILE" = "$INKLING_DSPARK_FILE" ]; then
    echo
    echo "  ./q36 --vulkan -m \"$OUT_DIR/$INKLING_FILE\" --mtp \"$OUT_DIR/$INKLING_DSPARK_FILE\""
elif [ "$MODEL_FILE" = "$NEMOCHONK_VISION_FILE" ]; then
    echo
    echo "  ./q36 --vulkan --ssd-streaming -m \"$OUT_DIR/$NEMOCHONK_FILE\" --vision \"$OUT_DIR/$NEMOCHONK_VISION_FILE\""
    echo "  /read photo.png Describe the image."
elif [ "$MODEL_FILE" = "$NEMOCHONK_MTP_FILE" ]; then
    echo
    echo "  ./q36 --vulkan --ssd-streaming -m \"$OUT_DIR/$NEMOCHONK_FILE\" --mtp \"$OUT_DIR/$NEMOCHONK_MTP_FILE\" --mtp-draft 2 --mtp-margin 3"
    echo "For two resident boards, use --mtp \"$OUT_DIR/$NEMOCHONK_MTP_FILE\" --mtp-draft 8 on the coordinator only."
elif [ "$LINK_MODEL" -eq 1 ]; then
    cd "$ROOT"
    ln -sfn "$OUT_DIR/$MODEL_FILE" q36moe.gguf
    echo "Linked ./q36moe.gguf -> $OUT_DIR/$MODEL_FILE"
    case "$MODEL_FILE" in
        "$Q2_FILE"|"$DENSE_FILE")
            echo "Enable the embedded MTP head with:"
            echo "  ./q36 -m \"$OUT_DIR/$MODEL_FILE\" --mtp"
            ;;
        "$DENSE_Q6_FILE")
            echo "For two BC-250s, see docs/DISTRIBUTED.md and enable --mtp on the coordinator."
            ;;
        "$NEMOCHONK_FILE")
            echo "Download the optional 350M head with ./download_model.sh nemochonk-mtp"
            echo "Download the optional vision projector with ./download_model.sh nemochonk-vision"
            ;;
        "$FLASH_FILE")
            echo "Both GGUF shards are required. Run using the first shard:"
            echo "  ./q36 -m \"$OUT_DIR/$MODEL_FILE\" --vulkan --ssd-streaming"
            ;;
    esac
fi

echo
echo "Done."
