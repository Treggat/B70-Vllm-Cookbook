"""Build the adapter folder vLLM loads next to the Qwen 4 model: the Qwen3-Omni audio encoder (from the cached
encoder folder, see ears/cache_encoder.py) plus the trained projector from a train.py checkpoint.

  /opt/b70/vllm-qwen4/venv/bin/python build_adapter.py --ckpt /opt/b70/qwen4-ears/ckpt-mixed/ckpt-0020000.pt \
      --encoder /opt/b70/qwen4-ears/encoder --out /opt/b70/qwen4-ears/adapter

Writes model.safetensors (audio_tower.* bf16 + audio_projector.* fp32), config.json and preprocessor_config.json.
CPU only, about a minute.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ENC_PREFIX = "thinker.audio_tower."
AUDIO_START, AUDIO_PAD, AUDIO_END = 248070, 248076, 248071


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True, help="train.py checkpoint (.pt) with the projector")
    ap.add_argument("--encoder", type=Path, default=Path("/opt/b70/qwen4-ears/encoder"))
    ap.add_argument("--out", type=Path, default=Path("/opt/b70/qwen4-ears/adapter"))
    ap.add_argument("--max-audio-seconds", type=int, default=120,
                    help="longest clip the seat accepts (profiling + request limit); training clips were <= 30 s")
    args = ap.parse_args()
    t0 = time.time()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    proj = {k: v.to(torch.float32).contiguous() for k, v in ck["projector"].items()}
    d_in, d_hidden = proj["fc1.weight"].shape[1], proj["fc1.weight"].shape[0]
    d_out = proj["fc2.weight"].shape[0]

    index = json.loads((args.encoder / "model.safetensors.index.json").read_text())["weight_map"]
    state: dict[str, torch.Tensor] = {}
    for f in sorted(set(index.values())):
        with safe_open(str(args.encoder / f), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith(ENC_PREFIX):
                    state["audio_tower." + k[len(ENC_PREFIX):]] = sf.get_tensor(k).to(torch.bfloat16).contiguous()
    n_enc = len(state)
    for k, v in proj.items():
        state["audio_projector." + k] = v

    enc_cfg = json.loads((args.encoder / "config.json").read_text())["thinker_config"]["audio_config"]
    keep = {"activation_function", "attention_dropout", "activation_dropout", "dropout", "conv_chunksize", "d_model",
            "downsample_hidden_size", "encoder_attention_heads", "encoder_ffn_dim", "encoder_layers",
            "initializer_range", "max_source_positions", "n_window", "n_window_infer", "num_mel_bins", "output_dim",
            "scale_embedding", "model_type"}
    audio_config = {k: v for k, v in enc_cfg.items() if k in keep}

    args.out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(args.out / "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(args.encoder / "preprocessor_config.json", args.out / "preprocessor_config.json")
    (args.out / "config.json").write_text(json.dumps({
        "audio_config": audio_config,
        "projector": {"d_in": d_in, "d_hidden": d_hidden, "d_out": d_out},
        "projector_step": ck.get("step"),
        "projector_source": str(args.ckpt),
        "audio_token_id": AUDIO_PAD, "audio_start_token_id": AUDIO_START, "audio_end_token_id": AUDIO_END,
        "max_audio_seconds": args.max_audio_seconds,
        "built": time.strftime("%F %T"),
    }, indent=1))
    size = sum(t.numel() * t.element_size() for t in state.values()) / 1e9
    print(f"{n_enc} encoder tensors + {len(proj)} projector tensors ({d_in}->{d_hidden}->{d_out}), "
          f"{size:.2f} GB -> {args.out} in {time.time() - t0:.0f} s; projector step {ck.get('step')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
