"""Copy only the Captioner's audio encoder (thinker.audio_tower.*, ~1.3 GB) plus its configs to a local folder
laid out like the Captioner, so load_audio_encoder() reads it from a local NVMe instead of the download share."""
import json
import shutil
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
prefix = "thinker.audio_tower."
state = {}
for f in sorted({f for k, f in index.items() if k.startswith(prefix)}):
    with safe_open(str(src / f), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k.startswith(prefix):
                state[k] = sf.get_tensor(k).clone()
save_file(state, str(dst / "audio_tower.safetensors"))
(dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {k: "audio_tower.safetensors" for k in state}}))
for name in ("config.json", "preprocessor_config.json"):
    shutil.copy(src / name, dst / name)
print(len(state), "tensors,", round(sum(t.numel() * t.element_size() for t in state.values()) / 1e9, 2), "GB ->", dst)
