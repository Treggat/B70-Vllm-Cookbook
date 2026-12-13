# Recipe: Tiel-Coder 35B-A3B on one B70

[← Tiel-Coder page](../README.md)

The config we tested and withdrew on 2026-11-27 (we served it to our coding agents for about an hour; it was too slow
at real context depth, see [RESULTS](RESULTS.md#depth-why-we-withdrew-it)): vLLM 0.32.0 (XPU), one Arc Pro B70, 16 streams, 131k context limit, MTP-1 drafter,
TurboQuant 4-bit KV cache. Paths below are relative to this recipe's folder unless they start with `$`.

## 1. The engine

Build the cookbook's vLLM 0.32 XPU venv with [`../../qwen38-709l/scripts/build_venv.sh`](../../qwen38-709l/scripts/build_venv.sh)
(torch 2.14.0+xpu, triton 3.8.0+xpu, vllm-xpu-kernels 0.1.15.4). Two things matter for this model:

- **Use the stock attention library.** Tiel's attention heads are 256 wide. A venv with a head-64-only attention
  build fails at load with "Paged decode kernel not compiled for this configuration".
- **Patch a copy, not a shared tree.** The patches below edit files inside the vLLM source and inside
  `vllm_xpu_kernels`. If your venvs share files by hard link, copy the file before patching it. Two of our patch
  scripts refuse to run on a hard-linked file.

In the commands below `$VLLM_HOME` is the engine folder (it holds `venv/` and the vLLM source tree `src/`), and
`$VLLM_SRC` is the `vllm` package folder inside that source tree, `$VLLM_HOME/src/vllm`.

## 2. The weights

Download [arcitech-psp/Tiel-Coder-35B-A3B-W4A16-GPTQ-XPU-MTP](https://huggingface.co/arcitech-psp/Tiel-Coder-35B-A3B-W4A16-GPTQ-XPU-MTP)
(22 GB; routed experts GPTQ int4 with group 128, the rest BF16, MTP head inside) to `$MODEL`.

Then make the drafter folder. The checkpoint's MTP head has BF16 experts; this script quantizes them to int4 (RTN,
symmetric, group 128) and leaves the rest of the head in BF16. Run it with the serving venv's python, from this
recipe's folder:

```sh
$VLLM_HOME/venv/bin/python scripts/quant_tiel_mtp.py $MODEL $DRAFT
```

## 3. The patches

Six patches, each behind its own environment variable, so an unset variable leaves the engine as it was. Run them
from this recipe's folder, in this order:

```sh
export VLLM_SRC=$VLLM_HOME/src/vllm
PY=$VLLM_HOME/venv/bin/python
$PY patches/riceharvest/patch_embed_uva.py          # embedding table in pinned host RAM      B70_EMBED_UVA=1
$PY patches/riceharvest/patch_target_lmhead_fp8.py  # fp8 output head                         B70_TARGET_LMHEAD_FP8=1
$PY patches/patch_draft_own_quant.py                # drafter loads with its own quant config B70_DRAFT_OWN_QUANT=1
$PY patches/riceharvest/patch_moe_gemv.py           # riceharvest's expert GEMV dispatch      B70_MOE_GEMV=1 (we leave it off)
$PY patches/patch_moe_gemv2.py                      # our expert kernel, by row count         B70_MOE2=1
$PY patches/patch_tq_spec_decode.py                 # 4-bit KV correct with a drafter         B70_TQ_SPEC_DECODE=1
```

`patch_moe_gemv2.py` needs `patch_moe_gemv.py` applied first, because it hooks into the function that patch adds.
We do not set `B70_MOE_GEMV`, so riceharvest's own kernel is not loaded.

## 4. The expert kernel

Build [`kernels/moe_int4_gemv2.sycl`](../kernels/moe_int4_gemv2.sycl) with `icpx` 2026 and the serving venv's
torch. A build with `icpx` 2025.3 compiles but will not load, because it links an older SYCL runtime than torch
2.14.0+xpu ships. From this recipe's folder, with the 2026 compiler on `PATH`:

```sh
TORCH_XPU_ARCH_LIST=bmg-g31 MAX_JOBS=2 $VLLM_HOME/venv/bin/python kernels/build.py $VLLM_HOME/moegemv
```

It takes about 80 seconds and writes `$VLLM_HOME/moegemv/b70_moe_gemv2.so`.

To check a kernel change without loading the model, run the standalone bench with the serving venv's python and the
card pinned. It compares every variant you name against the stock grouped GEMM and prints the largest row error:

```sh
ZE_AFFINITY_MASK=0 B70_MOE2_SO=$VLLM_HOME/moegemv/b70_moe_gemv2.so IMPLS=cutlass,v1,v63 \
  $VLLM_HOME/venv/bin/python bench/gemv_bench.py /tmp/gemv.jsonl
```

## 5. Serve

From this recipe's folder:

```sh
VLLM_HOME=$VLLM_HOME MODEL=$MODEL DRAFT=$DRAFT ZE_AFFINITY_MASK=0 sh serve/serve-tiel.sh 8000
```

[`serve/serve-tiel.sh`](../serve/serve-tiel.sh) holds every flag and variable. The ones that carry the recipe:

| flag or variable | why |
|---|---|
| `--kv-cache-dtype turboquant_4bit_nc` | 4-bit keys and values: 1,729,511 tokens of pool instead of 992,142 |
| `B70_TQ_SPEC_DECODE=1` | without it that cache writes garbage with a drafter in graphs |
| `--speculative-config {"method":"mtp",...,"num_speculative_tokens":1}` | MTP-1 keeps the pool above 100k per stream; MTP-3 gives 92.7k |
| `--compilation-config` with `FULL_DECODE_ONLY` and sizes up to 32 | XPU graphs for decode; 16 streams x 2 tokens = 32 |
| `--prefix-match-unit 64` | prefix-cache hits at 64-token steps instead of only at 2,176-token block edges |
| `--max-num-batched-tokens 4096` | the engine caps scheduled tokens at 2,048 for MTP otherwise |
| `--cpu-offload-gb 2 --cpu-offload-params embed_tokens` with `B70_EMBED_UVA=1` | the embedding table lives in host RAM |
| `B70_TARGET_LMHEAD_FP8=1` | fp8 output head |
| `B70_MOE2=1`, `B70_MOE2_TABLE=32:1,64:63` | our kernel for steps of up to 64 expert rows, CUTLASS above |

The first start after any change compiles for about 5.5 minutes. Later starts take about 2.5 minutes.

## 6. Check it

With the server up, run the sane-or-broken check from this recipe's folder, first quick, then with thinking on and
16 requests at once. Both must pass before you trust a speed number:

```sh
python bench/kvsanity.py --model tiel --base http://localhost:8000
THINK=1 WORKERS=16 N=32 python bench/kvsanity.py --model tiel --base http://localhost:8000
```

Ours print `SANITY 12/12` and `SANITY 32/32`. The same config without `B70_TQ_SPEC_DECODE=1` prints 5/12.

To check the expert kernel inside the model, start the server once with `--enforce-eager` and
`B70_MOE_GEMV_CHECK=1`. Every call of our kernel is then recomputed with CUTLASS, and any row more than 1% off is
dumped and logged as `[B70] MOE2 MISMATCH`. We have no saved output of that run, so this page gives no mismatch count.

## Using it

- Sampling: temperature 0.6, top_p 0.95, top_k 20 (the model card's values).
- Thinking is on by default. A small `max_tokens` can be spent entirely on reasoning and return an empty answer.
  Turn it off per request with `chat_template_kwargs: {"enable_thinking": false}`.
- Tool calls use the `qwen3_coder` parser, reasoning the `qwen3` parser.
- For honesty-sensitive work add a system line telling it to say when it does not know. It cut made-up answers from
  11 of 80 to 4 of 80 in our test ([RESULTS](RESULTS.md#bake-off-against-nemotron)).
