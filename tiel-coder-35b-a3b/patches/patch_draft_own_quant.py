"""Qwen3.5 MTP drafter: build its layers with the DRAFT model folder quantization config instead of the target one
(stock 0.32 reuses the target config, so a separately quantized draft folder is loaded as unquantized and fails).
Gate: B70_DRAFT_OWN_QUANT=1. Idempotent, fail-closed."""
import sys
p = __import__("os").environ["VLLM_SRC"] + "/model_executor/models/qwen3_5_mtp.py"   # VLLM_SRC = the vllm package folder
s = open(p).read()
if "B70_DRAFT_OWN_QUANT" in s: print("already"); sys.exit(0)
a = "        model_config = vllm_config.model_config\n        quant_config = vllm_config.quant_config\n"
b = ("        model_config = vllm_config.model_config\n        quant_config = vllm_config.quant_config\n"
     "        _b70_own = __import__(\"os\").environ.get(\"B70_DRAFT_OWN_QUANT\") == \"1\"  # B70_DRAFT_OWN_QUANT\n"
     "        if _b70_own:\n"
     "            from vllm.model_executor.models.utils import get_draft_quant_config as _b70_gdq\n"
     "            quant_config = _b70_gdq(vllm_config)\n")
c = "        original_quant = vllm_config.quant_config\n"
d = c + "        if _b70_own:\n            vllm_config.quant_config = quant_config\n"
if s.count(a) != 1 or s.count(c) != 1: sys.exit("anchor not found")
s = s.replace(a, b).replace(c, d); compile(s, p, "exec"); open(p, "w").write(s); print("patched")
