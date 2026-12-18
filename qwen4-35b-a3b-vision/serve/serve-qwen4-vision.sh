#!/bin/sh
# Serve Qwen4-35B-A3B WITH image input on one Arc Pro B70: 4 streams, one request up to 850k tokens (700k with audio
# input, docs/EARS.md), optional KV offload to a drive (docs/RECIPE.md). Derived from the archived 10-stream recipe's serve-qwen4.sh; the differences are no
# --language-model-only, 4 streams, the draft vocabulary trim, and the offload helpers.
# Usage: VENV=/opt/b70/vllm-qwen4 MODEL=/models/Qwen4-35B-A3B-W4A16-G128-FP8PLE sh serve-qwen4-vision.sh <port>
#
# Variables (all optional except VENV and MODEL):
#   VENV         venv dir (holds venv/ and src/, vLLM main built for XPU, patched; docs/RECIPE.md)
#   MODEL        model dir: the int4 AutoRound checkpoint with the fp8 n-gram table, as downloaded
#   SERVED_NAME  model id clients send (default qwen4)
#   CARD         Level Zero device index for ZE_AFFINITY_MASK (default 0)
#   EMBED_UVA, LMHEAD_FP8, PLE_CACHE, INT4_BACKEND   the base patch's switches and the int4 backend (docs/RECIPE.md)
#   STREAMS      --max-num-seqs (default 4 here)
#   DRAFT_VOCAB  rows the MTP draft head scores (default 98304; 0 = the full vocabulary). Needs
#                ../patches/patch_qwen4_drafttrim.py applied.
#   KV_DIR       folder of the KV offload file tier (default /kvcache). When it exists, the launcher caps it at
#                KV_CAP_GIB (default 24) with ../scripts/kv-janitor.sh and frees the offload RAM tier on exit.
#   EXTRA_FILE   default ./qwen4-vision.extra (copy qwen4-vision.extra.example)
#   EARS_ADAPTER audio input (docs/EARS.md): the adapter folder from build_adapter.py. When set, the plug-in in this
#                folder (vllm_qwen4_ears/) goes on PYTHONPATH and the flags file must select it (qwen4-ears.extra.example).
#
# Measured 2026-12-12 with qwen4-vision.extra.example (docs/RESULTS.md): 92-124 tok/s on one stream in real
# agent sessions, KV pool 936,175 tokens, a 736k context restored from an SSD in 18 s.
# These are the flags of the seat we measured, with our paths turned into variables.
HERE=$(cd "$(dirname "$0")" && pwd)
V=${VENV:?set VENV to the venv dir}
MODEL=${MODEL:?set MODEL to the Qwen4 W4A16 model dir}
PORT=${1:?usage: serve-qwen4.sh <port>}
PY="$V/venv/bin/python"
EXTRA_FILE=${EXTRA_FILE:-$HERE/qwen4-vision.extra}
KV_DIR=${KV_DIR:-/kvcache}
unset PYTHONPATH VIRTUAL_ENV
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
if [ -n "$EARS_ADAPTER" ]; then
  [ -f "$EARS_ADAPTER/model.safetensors" ] || { echo "EARS_ADAPTER=$EARS_ADAPTER has no model.safetensors (serve/build_adapter.py)" >&2; exit 1; }
  # vLLM inspects the model class in a subprocess: the plug-in must be on PYTHONPATH, sys.path alone is not enough
  export PYTHONPATH="$HERE" QWEN4_EARS_ADAPTER="$EARS_ADAPTER"
fi
export PATH="$V/venv/bin:$PATH"
export LD_LIBRARY_PATH="$V/venv/lib:$LD_LIBRARY_PATH"
export VLLM_TARGET_DEVICE=xpu ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE PYTORCH_ALLOC_CONF=expandable_segments:True
# torch 2.13+ picks the card the Level Zero way; ONEAPI_DEVICE_SELECTOR would fight ZE_AFFINITY_MASK.
unset ONEAPI_DEVICE_SELECTOR
export ZE_AFFINITY_MASK="${CARD:-0}"
# The first load compiles Triton kernels and captures graphs: about 4 to 5 minutes here.
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_XPU_INC_WNA16_BACKEND="${INT4_BACKEND:-w4a16}"
export B70_EMBED_UVA="${EMBED_UVA:-1}"
export B70_TARGET_LMHEAD_FP8="${LMHEAD_FP8:-1}"
export B70_PLE_CACHE_SLOTS="${PLE_CACHE:-4194304}"
[ "${DRAFT_VOCAB:-98304}" != "0" ] && export B70_DRAFT_VOCAB="${DRAFT_VOCAB:-98304}"
# A killed engine leaves its KV-offload RAM tier behind; two of them fill an 8 GiB /dev/shm.
rm -f /dev/shm/vllm_offload_*.mmap /dev/shm/vllm_offload_*.mmap.* 2>/dev/null
# One compile cache per flag combination: a changed flag must not reuse a stale cache.
if [ -s "$EXTRA_FILE" ]; then
  TAG=$(tr -d '\r' < "$EXTRA_FILE" | md5sum | cut -c1-8)
else
  TAG=eager
fi
export VLLM_CACHE_ROOT="$V/cache/qwen4-$TAG"
mkdir -p "$VLLM_CACHE_ROOT"
# Run from the venv dir: a folder named vllm in the current directory would be imported instead of the install.
cd "$V" || exit 1
# $EXTRA is word-split on purpose; keep any JSON in the .extra free of spaces. set -f stops [ ] globbing.
set -f
EXTRA=$(tr -d '\r' < "$EXTRA_FILE" 2>/dev/null)
if [ -d "$KV_DIR" ]; then
  KV_DIR="$KV_DIR" sh "$HERE/../scripts/kv-janitor.sh" "${KV_CAP_GIB:-24}" $$ &
  setsid sh "$HERE/../scripts/kv-shm-clean.sh" $$ &
fi
exec "$PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --served-model-name "${SERVED_NAME:-qwen4}" \
  --port "$PORT" \
  --trust-remote-code \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --max-num-seqs "${STREAMS:-4}" \
  --gpu-memory-utilization 0.9 \
  --enforce-eager \
  --no-enable-prefix-caching \
  --engram-config.cpu_offload true --engram-config.disk_offload true \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --enable-prompt-tokens-details $EXTRA
