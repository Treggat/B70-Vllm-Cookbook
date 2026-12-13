#!/bin/sh
# Serve NVIDIA Nemotron 3.5 Lightning 30B-A3B (W4A16) on one Arc Pro B70 with a vLLM main XPU venv (commit 0b77a0f7,
# built as in ../../qwen4-35b-a3b-vision/docs/RECIPE.md): 10 streams, a 400k window, and optional KV offload to a drive.
# The vLLM 0.32 launcher (16 streams, 131k) is one commit back; KV offload hangs on 0.32 (docs/PITFALLS.md).
# Usage: VENV=/opt/b70/vllm-qwen4 MODEL=/models/nemotron-3.5-lightning-w4a16 sh serve-nemotron.sh <port>
#
# Variables (all optional except VENV and MODEL):
#   VENV         venv dir (holds venv/ and src/)
#   MODEL        model dir: useful-quants/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-W4A16 as downloaded
#   SERVED_NAME  model id clients send (default nemotron)
#   CARD         Level Zero device index for ZE_AFFINITY_MASK (default 0; on our 2-card box 0 = first, 1 = second)
#   SSM_CONFIGS  folder with the tuned Mamba state-update config (default ../ssm-configs); empty = vLLM's default
#   LMHEAD_FP8   1 (default) = fp8 lm_head; needs ../patches/lmhead-fp8 applied to the venv, else it does nothing
#   PLUGIN_DIR   folder with nemoeffort/ + its dist-info (default ../plugin); empty = no effort -> budget mapping
#   NEMO_EFFORT_BUDGETS, NEMO_DEFAULT_BUDGET   the plugin's thinking budgets (defaults below, see docs/RECIPE.md)
#   EXTRA_FILE   plain flags appended LAST, the last flag wins (default ./nemotron.extra; copy nemotron.extra.example)
#   KV_DIR       folder of the KV offload file tier (default /kvcache). When the .extra turns offload on and the
#                folder exists, the launcher caps it at KV_CAP_GIB (default 40) with the Qwen4 vision recipe's
#                kv-janitor.sh and frees the offload RAM tier on exit with its kv-shm-clean.sh.
#
# Measured on vLLM main 0b77a0f7, 2026-12-13, with nemotron.extra.example (docs/RESULTS.md):
#   200.9 / 459.3 / 577.6 / 750.1 tok/s at 1 / 4 / 6 / 10 streams, KV pool 2,728,813 tokens (6.8 streams of 400k).
HERE=$(cd "$(dirname "$0")" && pwd)
V=${VENV:?set VENV to the venv dir (venv/ and src/)}
MODEL=${MODEL:?set MODEL to the Nemotron W4A16 model dir}
PORT=${1:?usage: serve-nemotron.sh <port>}
PY="$V/venv/bin/python"
EXTRA_FILE=${EXTRA_FILE:-$HERE/nemotron.extra}
unset PYTHONPATH VIRTUAL_ENV
export PYTHONDONTWRITEBYTECODE=1
export PATH="$V/venv/bin:$PATH"
export LD_LIBRARY_PATH="$V/venv/lib:$LD_LIBRARY_PATH"
export VLLM_TARGET_DEVICE=xpu ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE PYTORCH_ALLOC_CONF=expandable_segments:True
# torch 2.13+ picks the card the Level Zero way; ONEAPI_DEVICE_SELECTOR would fight ZE_AFFINITY_MASK.
unset ONEAPI_DEVICE_SELECTOR
export ZE_AFFINITY_MASK="${CARD:-0}"
# Tuned selective_state_update config for this card (163 -> 86 us per call at 16 streams). vLLM ships B70 configs
# too, but our driver names the card "Intel(R)_Graphics_[0xe223]", so the bundled ones never match.
SSM_CONFIGS=${SSM_CONFIGS-$HERE/../ssm-configs}
[ -n "$SSM_CONFIGS" ] && export VLLM_TUNED_CONFIG_FOLDER="$SSM_CONFIGS"
# fp8 lm_head (riceharvest helper, ../patches/lmhead-fp8): +11 % at 1 stream, +5 % at 16 on 0.32, more KV pool.
export VLLM_XPU_INC_WNA16_BACKEND=w4a16
export B70_TARGET_LMHEAD_FP8="${LMHEAD_FP8:-1}"
# reasoning_effort -> thinking budget (../plugin): graded 700 went 540 (no budget) -> 557-567 with budgets.
PLUGIN_DIR=${PLUGIN_DIR-$HERE/../plugin}
if [ -n "$PLUGIN_DIR" ]; then
  export PYTHONPATH="$PLUGIN_DIR"
  export NEMO_EFFORT_BUDGETS="${NEMO_EFFORT_BUDGETS:-minimal=512,low=2048,medium=4096,high=8192}"
  export NEMO_DEFAULT_BUDGET="${NEMO_DEFAULT_BUDGET-8192}"
fi
# One compile cache per flag combination: a changed flag must not reuse a stale cache.
if [ -s "$EXTRA_FILE" ]; then
  TAG=$(tr -d '\r' < "$EXTRA_FILE" | md5sum | cut -c1-8)
else
  TAG=eager
fi
export VLLM_CACHE_ROOT="$V/cache/nemotron-$TAG"
mkdir -p "$VLLM_CACHE_ROOT"
# Run from the venv dir: a folder named vllm in the current directory would be imported instead of the install.
cd "$V" || exit 1
# KV offload helpers: vLLM's file tier never deletes, and a killed engine leaves its RAM tier in /dev/shm.
KV_DIR=${KV_DIR:-/kvcache}
KV_SCRIPTS="$HERE/../../qwen4-35b-a3b-vision/scripts"
rm -f /dev/shm/vllm_offload_*.mmap /dev/shm/vllm_offload_*.mmap.* 2>/dev/null
if grep -q "kv-offloading-size" "$EXTRA_FILE" 2>/dev/null && [ -d "$KV_DIR" ]; then
  KV_DIR="$KV_DIR" sh "$KV_SCRIPTS/kv-janitor.sh" "${KV_CAP_GIB:-40}" $$ &
  setsid sh "$KV_SCRIPTS/kv-shm-clean.sh" $$ &
fi
# $EXTRA is word-split on purpose; keep any JSON in the .extra free of spaces. set -f stops [ ] globbing.
set -f
EXTRA=$(cat "$EXTRA_FILE" 2>/dev/null)
exec "$PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --served-model-name "${SERVED_NAME:-nemotron}" \
  --port "$PORT" \
  --max-model-len 400000 \
  --max-num-seqs 10 \
  --gpu-memory-utilization 0.9 \
  --kv-cache-dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser nemotron_v3 \
  --enable-prompt-tokens-details $EXTRA
