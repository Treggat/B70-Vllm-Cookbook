"""Ask Qwen 4 about a sound: encoder -> trained projector -> Qwen 4 -> text answer.

  python listen.py --ckpt /opt/b70/qwen4-ears/ckpt-clotho-check/latest.pt  clip.wav  other.mp3 ...
  python listen.py --ckpt ... --prompt "What instruments do you hear?" /data/exam/
  python listen.py --ckpt none ...      # no projector: what Qwen 4 says with untrained ears (baseline)

Any file ffmpeg can read works (wav, mp3, flac, m4a, mkv, mp4...): audio is decoded to 16 kHz mono and
cut to --seconds from --start. A folder means every media file in it. Answers print and are appended to
--out (jsonl) with the checkpoint step, so runs can be compared later.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q4model import AUDIO_PAD, build  # noqa: E402
from train import Projector, encoder_output_lengths, load_audio_encoder, load_chat  # noqa: E402

MEDIA = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".aif", ".aiff", ".mkv", ".mp4", ".webm", ".mov"}


def decode(path: Path, start: float, seconds: float) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-t", str(seconds), "-i", str(path),
           "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32)


@torch.no_grad()
def answer(model, lm_head, encoder, projector, fe, chat, tok, wav, prompt, dev, max_new, temperature):
    mel = fe(wav, sampling_rate=16000, return_tensors="np", padding="do_not_pad", truncation=False)["input_features"][0]
    mel_t = torch.from_numpy(mel).to(dev, torch.bfloat16)
    n_audio = int(encoder_output_lengths(torch.tensor(mel.shape[1])))
    msgs = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt}]}]
    ids = chat.render_tokens(msgs, add_generation_prompt=True, enable_thinking=False)
    i = ids.index(AUDIO_PAD)
    ids = ids[:i] + [AUDIO_PAD] * n_audio + ids[i + 1:]
    ids_t = torch.tensor([ids], device=dev)

    emb = model.embed_tokens(ids_t)
    if projector is not None:
        audio = encoder(input_features=mel_t, feature_lens=torch.tensor([mel.shape[1]], device=dev)).last_hidden_state
        emb = emb.masked_scatter((ids_t == AUDIO_PAD).unsqueeze(-1), projector(audio).to(emb.dtype))
    out = model(inputs_embeds=emb, ple_input_ids=ids_t, use_cache=True)
    cache = out.cache
    logits = lm_head(out.last_hidden_state[:, -1])
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    new = []
    for _ in range(max_new):
        if temperature > 0:
            nxt = int(torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1))
        else:
            nxt = int(logits.argmax(-1))
        if nxt in stop:
            break
        new.append(nxt)
        step = torch.tensor([[nxt]], device=dev)
        out = model(input_ids=step, cache=cache, use_cache=True)
        cache = out.cache
        logits = lm_head(out.last_hidden_state[:, -1])
    return tok.decode(new).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--ckpt", required=True, help="projector checkpoint (.pt), or 'none' for the untrained baseline")
    ap.add_argument("--prompt", default="Describe the audio.")
    ap.add_argument("--model", type=Path, default=Path("/models/Qwen4-35B-A3B-W4A16-G128-FP8PLE"))
    ap.add_argument("--captioner", type=Path, default=Path("/data/models/Qwen3-Omni-30B-A3B-Captioner"))
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--out", type=Path, default=Path("/opt/b70/qwen4-ears/logs/listen.jsonl"))
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--mem-fraction", type=float, default=0.90)
    ap.add_argument("--layers", type=int, help="first N layers only (CPU smoke test of the code path)")
    args = ap.parse_args()

    from transformers import WhisperFeatureExtractor

    dev = torch.device(args.device)
    if dev.type == "xpu":
        torch.xpu.set_per_process_memory_fraction(args.mem_fraction)
    files = []
    for p in args.paths:
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in MEDIA) if p.is_dir() else [p]
    if not files:
        print("no media files given"); return 1

    t0 = time.time()
    model, lm_head, tc = build(args.model, dev, args.layers)
    model.eval()
    encoder = load_audio_encoder(args.captioner, dev)
    projector, step = None, None
    if args.ckpt != "none":
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        projector = Projector(d_in=encoder.config.output_dim, d_out=tc.hidden_size)
        projector.load_state_dict(ck["projector"]); projector.to(dev).eval()
        step = ck.get("step")
    fe = WhisperFeatureExtractor.from_pretrained(args.captioner)
    tok, chat = load_chat(args.model)
    print(f"loaded in {time.time() - t0:.0f} s; checkpoint {args.ckpt} (step {step}); {len(files)} file(s)\n", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as fh:
        for f in files:
            try:
                wav = decode(f, args.start, args.seconds)
            except subprocess.CalledProcessError as e:
                print(f"== {f.name}: could not decode ({e.stderr.decode(errors='replace')[:120]})\n"); continue
            t = time.time()
            text = answer(model, lm_head, encoder, projector, fe, chat, tok, wav, args.prompt, dev,
                          args.max_new, args.temperature)
            print(f"== {f.name} ({len(wav) / 16000:.1f} s, {time.time() - t:.1f} s)\n{text}\n", flush=True)
            fh.write(json.dumps({"time": time.strftime("%F %T"), "file": str(f), "ckpt": args.ckpt, "step": step,
                                 "prompt": args.prompt, "start": args.start, "seconds": len(wav) / 16000,
                                 "answer": text}, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
