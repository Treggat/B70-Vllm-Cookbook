"""Gate test: can we train an audio projector through the frozen int4 Qwen 4?

Runs Qwen4-35B-A3B (chwar W4A16-G128-FP8PLE checkpoint) in plain PyTorch +
transformers' qwen4_moe code, with no quantization library and no
auto_round kernel (that one needs AVX-512, which our box's CPU lacks):

- routed experts stay int4 on the card (GPTQ v1 packing, sym, g128) and are
  dequantized per expert inside a custom autograd function, so the backward
  pass needs no saved bf16 weights;
- the fp8 n-gram (PLE) table stays on disk, read row by row through numpy
  memmaps, like vLLM's disk offload;
- everything else is bf16 on the card.

A small trainable projector maps fake encoder features (1280-d, the
Qwen3-Omni audio encoder width) into <|audio_pad|> slots. The script then
runs one forward + backward and checks that the projector gets a finite,
non-zero gradient. PASS = training a projector this way is possible.

  python gate_backward.py --model DIR --device cpu --layers 2          # code-path smoke, ~4 GB host RAM
  ONEAPI_DEVICE_SELECTOR=level_zero:1 python gate_backward.py --model DIR --device xpu   # the real gate (a free card)
  ... --ref-prompt "The capital of France is"                            # also print next-token top-5 to compare with vLLM
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from q4model import *  # noqa: F401,F403  (model loading lives in q4model.py)
from q4model import AUDIO_END, AUDIO_PAD, AUDIO_START, Int4Experts, build, route_contexts


# ---------------------------------------------------------------- the gate
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--layers", type=int, help="keep only the first N layers (CPU smoke)")
    ap.add_argument("--audio-tokens", type=int, default=64)
    ap.add_argument("--text-tokens", type=int, default=192)
    ap.add_argument("--ref-prompt", help="also print the next-token top-5 for this prompt (no audio)")
    ap.add_argument("--batch", type=int, default=1, help="clips per step")
    ap.add_argument("--experts", choices=["grouped", "loop"], default="grouped")
    ap.add_argument("--steps", type=int, default=1, help="timed steps (the first includes kernel warm-up)")
    ap.add_argument("--mem-fraction", type=float, default=0.90, help="cap on the card's memory for this process")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = torch.device(args.device)
    if dev.type == "xpu":
        # A card that runs out makes the xe driver push buffers into host RAM, outside any container limit; on
        # 2026-12-15 that ran the box out of host memory (global OOM kill) and reset the other card. Cap the allocator so an
        # oversized batch fails here with a normal OOM error instead.
        torch.xpu.set_per_process_memory_fraction(args.mem_fraction)
    Int4Experts.grouped = args.experts == "grouped"
    model, lm_head, tc = build(args.model, dev, args.layers)
    for p in list(model.parameters()) + list(lm_head.parameters()):
        p.requires_grad_(False)
    model.train()  # HF only checkpoints layers in training mode; Qwen 4 has no dropout to switch on
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False, "context_fn": route_contexts})
        except Exception as e:
            print(f"gradient checkpointing not enabled: {e}")

    def lm_forward(input_ids, inputs_embeds, keep_from: int = 0):
        out = model(inputs_embeds=inputs_embeds, ple_input_ids=input_ids, use_cache=False)
        return lm_head(out.last_hidden_state[:, keep_from:])  # vocab logits only where the loss needs them

    if args.ref_prompt:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        ids = torch.tensor([tok.encode(args.ref_prompt)], device=dev)
        with torch.no_grad():
            model.eval()
            logits = lm_forward(ids, model.embed_tokens(ids))[0, -1].float()
            model.train()
        lp = torch.log_softmax(logits, -1)
        top = torch.topk(lp, 5)
        print("ref next-token top-5:", [(tok.decode([int(i)]), round(float(v), 3)) for v, i in zip(top.values, top.indices)])

    # sequence: [text prefix] <|audio_start|> pad*N <|audio_end|> [text tail = the caption we train on]
    A, T, B = args.audio_tokens, args.text_tokens, args.batch
    pre = torch.randint(1000, 100000, (B, 16))
    tail = torch.randint(1000, 100000, (B, T))
    ids = torch.cat([pre, torch.full((B, 1), AUDIO_START), torch.full((B, A), AUDIO_PAD), torch.full((B, 1), AUDIO_END), tail], 1).to(dev)
    audio_mask = ids == AUDIO_PAD

    projector = nn.Sequential(nn.Linear(1280, tc.hidden_size), nn.GELU(), nn.Linear(tc.hidden_size, tc.hidden_size)).to(dev, torch.bfloat16)
    feats = torch.randn(B * A, 1280, device=dev, dtype=torch.bfloat16)

    times = []
    for step in range(args.steps):
        for p in projector.parameters():
            p.grad = None
        if dev.type == "xpu":
            torch.xpu.reset_peak_memory_stats(); torch.xpu.synchronize()
        t0 = time.time()
        emb = model.embed_tokens(ids)
        audio = projector(feats)
        emb = emb.masked_scatter(audio_mask.unsqueeze(-1), audio.to(emb.dtype))
        start = 16 + 1 + A                              # position of <|audio_end|>: predicts the first tail token
        logits = lm_forward(ids, emb, keep_from=start)[:, :-1]
        labels = ids[:, start + 1:]
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1))
        if dev.type == "xpu":
            torch.xpu.synchronize()
        t1 = time.time()
        loss.backward()
        if dev.type == "xpu":
            torch.xpu.synchronize()
        t2 = time.time()
        times.append((t1 - t0, t2 - t1))
        print(f"step {step}: forward {t1 - t0:.1f} s, backward {t2 - t1:.1f} s, {(t2 - t0) / B:.2f} s per clip", flush=True)

    gn = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in projector.parameters() if p.grad is not None))
    ok = math.isfinite(float(loss)) and math.isfinite(gn) and gn > 0
    print(f"batch {B} x {ids.shape[1]} tokens ({A} audio), layers {tc.num_hidden_layers}, experts {args.experts}")
    print(f"loss {float(loss):.4f} (random tail, ~ln(vocab)={math.log(tc.vocab_size):.2f} expected order)")
    print(f"projector grad norm {gn:.4e}")
    if dev.type == "xpu":
        print(f"peak card memory {torch.xpu.max_memory_allocated() / 2**30:.2f} GiB")
    print("GATE PASS" if ok else "GATE FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
