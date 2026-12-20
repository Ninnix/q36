#!/bin/sh
set -e

REPO="Ninnix96/Qwen3.6-35B-A3B-gguf"
DENSE_REPO="unsloth/Qwen3.8-27B-GGUF"
DENSE_SMALL_REPO="ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF"
QWEN4_REPO="unsloth/Qwen4-35B-A3B-GGUF"
FLASH_REPO="Ninnix96/Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-gguf"
MUSE_REPO="unsloth/Muse-Glimmer-1.5-30B-GGUF"
MUSE_DFLASH2_REPO="Ninnix96/Muse-Glimmer-1.5-30B-DFlash2-GGUF"
INKLING_REPO="unsloth/Inkling-2-Mini-GGUF"
INKLING_GSQ_REPO="ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF"
INKLING_DSPARK_REPO="Ninnix96/Inkling-2-Mini-DSpark-GGUF"
VISION_REPO="unsloth/Qwen3.6-35B-A3B-GGUF"
Q2_FILE="Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf"
Q4_FILE="Qwen3.6-35B-A3B-IQ4XS-Q4K-Q8.gguf"
DENSE_FILE="Qwen3.8-27B-UD-IQ3_S.gguf"
DENSE_Q6_FILE="Qwen3.8-27B-UD-Q6_K.gguf"
DENSE_SMALL_FILE="Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf"
QWEN4_FILE="Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
QWEN4_Q4_FILE="Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
QWEN4_ENGRAM_FILE="Qwen4-35B-A3B-engram-Q8_0.gguf_file"
FLASH_FILE="Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-IQ2_XXS-00001-of-00002.gguf"
FLASH_NGRAM_FILE="Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-IQ2_XXS-00002-of-00002.gguf"
MUSE_FILE="Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf"
MUSE_DFLASH2_FILE="Muse-Glimmer-1.5-30B-DFlash2-Q2-600M.gguf"
MUSE_DFLASH_FILE="dflash-Muse-Glimmer-1.5-30B-BF16.gguf"
MUSE_VISION_FILE="mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
INKLING_FILE="Inkling-2-Mini-UD-IQ3_XXS.gguf"
INKLING_GSQ_FILE="Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
INKLING_DSPARK_FILE="Inkling-2-Mini-DSpark-333M.gguf"
VISION_REMOTE="mmproj-F16.gguf"
VISION_FILE="Qwen3.6-35B-A3B-mmproj-F16.gguf"
DENSE_VISION_FILE="Qwen3.8-27B-mmproj-F16.gguf"
QWEN4_VISION_FILE="Qwen4-35B-A3B-mmproj-F16.gguf"
INKLING_VISION_FILE="Inkling-2-Mini-mmproj-F16.gguf"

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
  ./download_model.sh q2 [--token TOKEN]
  ./download_model.sh q4 [--token TOKEN]
  ./download_model.sh 27b [--token TOKEN]
  ./download_model.sh 27b-gsq [--token TOKEN]
  ./download_model.sh 27b-q6 [--token TOKEN]
  ./download_model.sh qwen4-35b [--token TOKEN]
  ./download_model.sh qwen4-35b-q4 [--token TOKEN]
  ./download_model.sh qwen4-vision [--token TOKEN]
  ./download_model.sh flash-next [--token TOKEN]
  ./download_model.sh muse-glimmer-1.5 [--token TOKEN]
  ./download_model.sh muse-vision [--token TOKEN]
  ./download_model.sh muse-dflash2 [--token TOKEN]
  ./download_model.sh muse-dflash-bf16 [--token TOKEN]
  ./download_model.sh inkling-2-mini [--token TOKEN]
  ./download_model.sh inkling-2-mini-gsq [--token TOKEN]
  ./download_model.sh inkling-2-mini-dspark [--token TOKEN]
  ./download_model.sh inkling-2-mini-vision [--token TOKEN]
  ./download_model.sh qwen36-vision [--token TOKEN]
  ./download_model.sh qwen38-vision [--token TOKEN]

Targets:
  q2
       Qwen3.6 MoE quant from $REPO, about 12.1 GB on disk.
       Routed MoE experts use IQ2_XXS for gate/up and Q2_K for down.
       The rest of the tensors are left at higher precision. This model
       fits a BC-250 with 16 GB of unified GDDR6 fully resident.
       Includes a 333 MB MTP head; enable it with --mtp.

  q4
       Qwen3.6 MoE IQ4_XS gate/up and Q4_K down, about 19.05 GiB.
       Use SSD streaming on one BC-250, or a two-board layer pipeline.

  27b
       Dense Qwen3.8 27B Dynamic 3.0 IQ3_S quant from $DENSE_REPO.

  27b-gsq
       Dense Qwen3.8 27B GSQ-RCO IQ3_XXS from $DENSE_SMALL_REPO.
       Smaller weights leave more memory for context. Includes an embedded
       MTP head; enable it with --mtp. Uses the qwen38-vision projector.

  27b-q6
       Dense Qwen3.8 27B Dynamic Q6_K quant from $DENSE_REPO, about 20.5 GiB.
       Use a two-board layer pipeline on BC-250. Includes an embedded MTP
       head; enable it with --mtp on the coordinator. CPU inference supported.

  qwen4-35b
       Qwen4-35B-A3B UD-IQ2_XXS from $QWEN4_REPO.
       Downloads the model and shared Q8_0 engram (33.6 GB total).
       Default for Vulkan and CPU builds. Keep both files together.

  qwen4-35b-q4
       Qwen4-35B-A3B UD-Q4_K_M from $QWEN4_REPO.
       Downloads the model and shared Q8_0 engram (45.4 GB total) for CPU,
       Vulkan SSD streaming, or a distributed coordinator. Pass the first shard with -m.

  qwen4-vision
       Qwen4-35B-A3B F16 vision projector from $QWEN4_REPO.
       Pass --vision "$OUT_DIR/$QWEN4_VISION_FILE" for Vulkan vision.

  flash-next (also qwen38-flash-next)
       Qwen3.8 Flash Next GSQ-RCO Coder from $FLASH_REPO.
       Downloads both required GGUF shards, about 50.8 GB in total.
       Keep them together and pass the first shard with -m. The n-gram
       shard stays on the coordinator in distributed mode. No MTP head.

  muse-glimmer-1.5
       Muse Glimmer 1.5 30B UD-IQ3_XXS from $MUSE_REPO, about 12.2 GiB.

  muse-vision
       Muse Glimmer 1.5 Q4_K_M vision projector from $MUSE_REPO, about 1.55 GiB.
       Pass --vision "$OUT_DIR/$MUSE_VISION_FILE" for disk-streamed Vulkan vision.

  muse-dflash2
       Supported 596.8 MB Muse Glimmer 1.5 DFlash2 head from $MUSE_DFLASH2_REPO.
       Pass --mtp "$OUT_DIR/$MUSE_DFLASH2_FILE" with the Muse target on Vulkan.

  muse-dflash-bf16
       Original Muse DFlash2 BF16 weights for gguf-tools/muse_dflash.py, about 5.2 GiB.
       Leaves the current target model link unchanged.

  inkling-2-mini
       Inkling-2-Mini UD-IQ3_XXS from $INKLING_REPO, about 10.9 GiB.

  inkling-2-mini-gsq
       Inkling-2-Mini GSQ-RCO IQ3_S from $INKLING_GSQ_REPO, about 10.6 GiB.
       Its file-backed embedding table leaves more GPU memory for context.

  inkling-2-mini-dspark
       Optional 333 MB speculative decoding head for Inkling-2-Mini
       from $INKLING_DSPARK_REPO. Pass --mtp "$OUT_DIR/$INKLING_DSPARK_FILE"
       alongside the Inkling target on a single BC-250.

  inkling-2-mini-vision
       Inkling-2-Mini F16 vision projector from $INKLING_REPO.
       It is downloaded as $INKLING_VISION_FILE for disk-streamed Vulkan vision.

  qwen36-vision
       Qwen3.6 35B A3B F16 vision projector from $VISION_REPO.
       It is downloaded as $VISION_FILE and does not update ./q36moe.gguf.

  qwen38-vision
       Qwen3.8 27B F16 vision projector from $DENSE_REPO.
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

With the default output directory, use qwen4-35b for Vulkan and CPU or q2 for Metal:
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
MODEL_REPO=$REPO
MODEL_REMOTE=
MODEL_EXTRA_REMOTE=

case "$MODEL" in
    q2) MODEL_FILE=$Q2_FILE ;;
    q4) MODEL_FILE=$Q4_FILE ;;
    27b) MODEL_REPO=$DENSE_REPO; MODEL_FILE=$DENSE_FILE ;;
    27b-gsq) MODEL_REPO=$DENSE_SMALL_REPO; MODEL_FILE=$DENSE_SMALL_FILE ;;
    27b-q6) MODEL_REPO=$DENSE_REPO; MODEL_FILE=$DENSE_Q6_FILE ;;
    muse-glimmer-1.5|muse) MODEL_REPO=$MUSE_REPO; MODEL_FILE=$MUSE_FILE ;;
    muse-vision|muse-glimmer-1.5-vision)
        MODEL_REPO=$MUSE_REPO
        MODEL_FILE=$MUSE_VISION_FILE
        LINK_MODEL=0
        ;;
    muse-dflash2|muse-glimmer-1.5-dflash2)
        MODEL_REPO=$MUSE_DFLASH2_REPO
        MODEL_FILE=$MUSE_DFLASH2_FILE
        LINK_MODEL=0
        ;;
    muse-dflash-bf16)
        MODEL_REPO=$MUSE_REPO
        MODEL_FILE=$MUSE_DFLASH_FILE
        MODEL_REMOTE=dflash/$MODEL_FILE
        LINK_MODEL=0
        ;;
    inkling-2-mini) MODEL_REPO=$INKLING_REPO; MODEL_FILE=$INKLING_FILE ;;
    inkling-2-mini-gsq) MODEL_REPO=$INKLING_GSQ_REPO; MODEL_FILE=$INKLING_GSQ_FILE ;;
    inkling-2-mini-dspark)
        MODEL_REPO=$INKLING_DSPARK_REPO
        MODEL_FILE=$INKLING_DSPARK_FILE
        LINK_MODEL=0
        ;;
    inkling-2-mini-vision|inkling-vision)
        MODEL_REPO=$INKLING_REPO
        MODEL_REMOTE=$VISION_REMOTE
        MODEL_FILE=$INKLING_VISION_FILE
        LINK_MODEL=0
        ;;
    qwen4-35b)
        MODEL_REPO=$QWEN4_REPO
        MODEL_REMOTE=UD-IQ2_XXS/$QWEN4_FILE
        MODEL_FILE=$QWEN4_FILE
        MODEL_EXTRA_REMOTE=engram/$QWEN4_ENGRAM_FILE
        ;;
    qwen4-35b-q4)
        MODEL_REPO=$QWEN4_REPO
        MODEL_REMOTE=UD-Q4_K_M/$QWEN4_Q4_FILE
        MODEL_FILE=$QWEN4_Q4_FILE
        MODEL_EXTRA_REMOTE=engram/$QWEN4_ENGRAM_FILE
        ;;
    qwen4-vision)
        MODEL_REPO=$QWEN4_REPO
        MODEL_REMOTE=$VISION_REMOTE
        MODEL_FILE=$QWEN4_VISION_FILE
        LINK_MODEL=0
        ;;
    flash-next|qwen38-flash-next)
        MODEL_REPO=$FLASH_REPO
        MODEL_FILE=$FLASH_FILE
        MODEL_EXTRA_REMOTE=$FLASH_NGRAM_FILE
        ;;
    qwen36-vision)
        MODEL_REPO=$VISION_REPO
        MODEL_REMOTE=$VISION_REMOTE
        MODEL_FILE=$VISION_FILE
        LINK_MODEL=0
        ;;
    qwen38-vision)
        MODEL_REPO=$DENSE_REPO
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

if [ -z "$TOKEN" ] && [ -s "$HOME/.cache/huggingface/token" ]; then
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
            expected_bytes=12040883104
            expected_sha=d847e2c1e4aa276e4b7b8e9ad7628050e61e165d49ab995407bc36677a6f3864
            ;;
        "$DENSE_Q6_FILE")
            expected_bytes=21980441504
            expected_sha=6cac55f876015d6d4b94b1656d23f79f424ac9b583652aedf0633dba116576a8
            ;;
        "$DENSE_SMALL_FILE")
            expected_bytes=10442827840
            expected_sha=63f29a2189a6b4cc31f81e093d3856ad293a5583114439f41ae1ed7af4093262
            ;;
        "$QWEN4_FILE")
            expected_bytes=11876524128
            expected_sha=a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b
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
        "$MUSE_DFLASH_FILE")
            expected_bytes=5558099616
            expected_sha=0ef1a45525ce9ef643c0b6a5d8d9f42e9abfed4992e3bb46387d73ee2c41e180
            ;;
        "$INKLING_FILE")
            expected_bytes=11663310784
            expected_sha=fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657
            ;;
        "$INKLING_GSQ_FILE")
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

verify_download() {
    artifact_identity "$1"
    if [ "$(wc -c < "$2")" -ne "$expected_bytes" ]; then
        echo "Incorrect file size: $2. Move the file aside and retry." >&2
        exit 1
    fi
    echo "Verifying SHA-256: $2"
    if command -v sha256sum >/dev/null 2>&1; then
        actual_sha=$(sha256sum < "$2")
    else
        actual_sha=$(shasum -a 256 < "$2")
    fi
    actual_sha=${actual_sha%% *}
    if [ "$actual_sha" != "$expected_sha" ]; then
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

    if [ -e "$out" ]; then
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
    echo "  ./q36 -m $OUT_DIR/$DENSE_FILE --vision $OUT_DIR/$DENSE_VISION_FILE"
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
elif [ "$LINK_MODEL" -eq 1 ]; then
    cd "$ROOT"
    ln -sfn "$OUT_DIR/$MODEL_FILE" q36moe.gguf
    echo "Linked ./q36moe.gguf -> $OUT_DIR/$MODEL_FILE"
    if [ "$MODEL_FILE" = "$Q2_FILE" ] || [ "$MODEL_FILE" = "$DENSE_SMALL_FILE" ]; then
        echo "Enable the embedded MTP head with:"
        echo "  ./q36 -m $OUT_DIR/$MODEL_FILE --mtp"
    elif [ "$MODEL_FILE" = "$FLASH_FILE" ]; then
        echo "Both GGUF shards are required. Run using the first shard:"
        echo "  ./q36 -m \"$OUT_DIR/$MODEL_FILE\" --vulkan --ssd-streaming"
    fi
fi

echo
echo "Done."
