#!/bin/sh
# Serve Qwen4-35B-A3B (int4 routed experts) on one Arc Pro B70 with a vLLM main XPU venv (docs/RECIPE.md).
# Usage: VENV=/opt/b70/vllm-qwen4 MODEL=/models/Qwen4-35B-A3B-W4A16-G128-FP8PLE sh serve-qwen4.sh <port>
#
# Variables (all optional except VENV and MODEL):
#   VENV         venv dir (holds venv/ and src/, vLLM main built for XPU, ../../qwen4-35b-a3b-vision/patches/patch_qwen4_b70.py applied)
#   MODEL        model dir: chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE as downloaded
#   SERVED_NAME  model id clients send (default qwen4)
#   CARD         Level Zero device index for ZE_AFFINITY_MASK (default 0; on our 2-card box 0 = first, 1 = second)
#   STREAMS      --max-num-seqs (default 10)
#   EMBED_UVA    1 (default) = input embedding table in pinned host RAM (needs the patch and the two
#                --cpu-offload flags in the .extra)
#   LMHEAD_FP8   1 (default) = fp8 output head (needs the patch)
#   PLE_CACHE    host cache slots in front of the on-disk n-gram table (default 4194304 = 512 MiB; 0 = off)
#   INT4_BACKEND int4 expert backend (default w4a16). Leave it unless your CPU has AVX-512: vLLM's default picks the
#                auto_round_kernel library, which dies with SIGILL on a CPU without it (docs/PITFALLS.md).
#   EXTRA_FILE   plain flags appended LAST, the last flag wins (default ./qwen4.extra; copy qwen4.extra.example)
#
# Measured 2026-12-11 with qwen4.extra.example (MTP-2 with Qwen's 12-08 head in int4; docs/RESULTS.md):
#   109.6 / 333.8 / 547.0 tok/s at 1 / 4 / 10 streams on short prompts, KV pool 999,762 tokens (100k per stream at 10).
HERE=$(cd "$(dirname "$0")" && pwd)
V=${VENV:?set VENV to the venv dir}
MODEL=${MODEL:?set MODEL to the Qwen4 W4A16 model dir}
PORT=${1:?usage: serve-qwen4.sh <port>}
PY="$V/venv/bin/python"
EXTRA_FILE=${EXTRA_FILE:-$HERE/qwen4.extra}
unset PYTHONPATH VIRTUAL_ENV
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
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
exec "$PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --served-model-name "${SERVED_NAME:-qwen4}" \
  --port "$PORT" \
  --trust-remote-code \
  --language-model-only \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --max-num-seqs "${STREAMS:-10}" \
  --gpu-memory-utilization 0.9 \
  --enforce-eager \
  --no-enable-prefix-caching \
  --engram-config.cpu_offload true --engram-config.disk_offload true \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --enable-prompt-tokens-details $EXTRA
