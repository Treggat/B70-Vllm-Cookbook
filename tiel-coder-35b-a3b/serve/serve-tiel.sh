#!/bin/sh
# Serve Tiel-Coder 35B-A3B (W4A16 experts) on one Arc Pro B70 with the vLLM 0.32 XPU venv
# (../../qwen38-709l/scripts/build_venv.sh) patched as in ../docs/RECIPE.md.
#   usage: VLLM_HOME=/path/to/engine MODEL=/path/to/Tiel-Coder-35B-A3B-W4A16-GPTQ-XPU-MTP \
#          DRAFT=/path/to/tiel-coder-mtp-w4a16 sh serve-tiel.sh [port]
# VLLM_HOME holds venv/ (the serving venv) and moegemv/b70_moe_gemv2.so (built from ../kernels/).
# Every flag and variable of the config we run is in this file. First start after a change: about 5.5 minutes.
set -e
: "${VLLM_HOME:?set VLLM_HOME}" "${MODEL:?set MODEL}" "${DRAFT:?set DRAFT}"
PORT="${1:-8000}"
PY="$VLLM_HOME/venv/bin/python"
[ -f "$VLLM_HOME/moegemv/b70_moe_gemv2.so" ] || { echo "expert kernel b70_moe_gemv2.so missing (see kernels/build.py)" >&2; exit 1; }
"$PY" - <<'EOF' || { echo "TurboQuant spec-decode patch missing: without it the 4-bit KV cache writes garbage" >&2; exit 1; }
import pathlib, vllm, sys
p = pathlib.Path(vllm.__file__).parent / "v1/attention/backends/turboquant_attn.py"
sys.exit(0 if "B70_TQ_SPEC_DECODE" in p.read_text() else 1)
EOF
unset PYTHONPATH VIRTUAL_ENV ONEAPI_DEVICE_SELECTOR
export PYTHONDONTWRITEBYTECODE=1
export PATH="$VLLM_HOME/venv/bin:$PATH"
export LD_LIBRARY_PATH="$VLLM_HOME/venv/lib:$LD_LIBRARY_PATH"
export VLLM_TARGET_DEVICE=xpu ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE PYTORCH_ALLOC_CONF=expandable_segments:True
export ZE_AFFINITY_MASK="${ZE_AFFINITY_MASK:-0}"     # which card: 0 or 1
export B70_EMBED_UVA=1                 # embedding table in pinned host RAM (riceharvest patch_embed_uva)
export B70_DRAFT_OWN_QUANT=1           # load the int4 drafter with its own quant config (patch_draft_own_quant)
export B70_TARGET_LMHEAD_FP8=1         # fp8 lm_head (riceharvest patch_target_lmhead_fp8)
export B70_MOE2=1                      # our expert kernel for decode steps of up to 64 rows (patch_moe_gemv2)
export B70_MOE2_SO="$VLLM_HOME/moegemv/b70_moe_gemv2.so"
export B70_MOE2_TABLE=32:1,64:63
export B70_TQ_SPEC_DECODE=1            # REQUIRED with the 4-bit KV cache and a drafter (patch_tq_spec_decode)
export VLLM_CACHE_ROOT="$VLLM_HOME/cache/tiel"
mkdir -p "$VLLM_CACHE_ROOT"
exec "$PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --served-model-name tiel \
  --port "$PORT" \
  --chat-template "$MODEL/chat_template.jinja" \
  --language-model-only \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --max-num-seqs 16 \
  --no-enforce-eager \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,12,16,20,24,32]}' \
  --kv-cache-dtype turboquant_4bit_nc \
  --enable-prefix-caching \
  --prefix-match-unit 64 \
  --gpu-memory-utilization 0.96 \
  --max-num-batched-tokens 4096 \
  --cpu-offload-gb 2 \
  --cpu-offload-params embed_tokens \
  --speculative-config "{\"method\":\"mtp\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":1}" \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --enable-prompt-tokens-details
