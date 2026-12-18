"""vLLM plug-in that gives the served Qwen 4 ears (audio input) with the projector trained in this repo.

Nothing in the vLLM tree is edited: the seat points vLLM at our model class with
  --model-class-overrides '{"Qwen4MoeForConditionalGeneration": "vllm_qwen4_ears.model:Qwen4EarsForConditionalGeneration"}'
and at the adapter folder (encoder + projector weights, built by serve/build_adapter.py) with QWEN4_EARS_ADAPTER.
"""
