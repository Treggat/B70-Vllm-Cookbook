"""Write one TSV per public dataset: url <TAB> relative path <TAB> expected bytes.

download.sh reads them; sizes let it skip finished files and
check each download. Order in SETS = download order (smallest first).

  python tools/make_download_lists.py --out data/download-lists
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "qwen4-ears-downloader"}


def get_json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return json.load(r)


def head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(r.headers.get("Content-Length") or 0)


def hf(repo: str, keep=lambda p: True):
    d = get_json(f"https://huggingface.co/api/datasets/{repo}?blobs=true")
    rows = []
    for s in d["siblings"]:
        p = s["rfilename"]
        if p.startswith(".") or not keep(p):
            continue
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(p)}"
        rows.append((url, p, s.get("size") or 0))
    return rows


def zenodo(record: int, keep=lambda k: True):
    d = get_json(f"https://zenodo.org/api/records/{record}")
    return [(f["links"]["self"], f["key"], f["size"]) for f in d["files"] if keep(f["key"])]


def plain(urls: list[str]):
    return [(u, u.rsplit("/", 1)[1], head_size(u)) for u in urls]


SETS = [
    ("ravdess-audio", lambda: zenodo(1188976, lambda k: k.startswith("Audio_"))),
    ("clotho-aqa", lambda: zenodo(6473207)),
    ("song-describer", lambda: zenodo(10072001)),
    ("clotho", lambda: hf("CLAPv2/Clotho")),
    ("fsd50k", lambda: zenodo(4060432)),
    ("nsynth", lambda: plain([f"http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-{s}.jsonwav.tar.gz"
                              for s in ("valid", "test", "train")])),
    ("audiocaps", lambda: hf("OpenSound/AudioCaps")),
    ("common-voice-17-en", lambda: hf("fsicoli/common_voice_17_0",
                                      lambda p: p.startswith(("audio/en/train/", "audio/en/dev/", "audio/en/test/", "transcript/en/"))
                                      or p in ("README.md", "common_voice_17_0.py"))),
    # openslr.org's TLS certificate expired 2026-12; the HF copy stores everything twice, all/ is enough
    ("librispeech", lambda: hf("openslr/librispeech_asr", lambda p: p.startswith("all/") or p == "README.md")),
    ("vggsound", lambda: hf("Loie/VGGSound")),
    ("peoples-speech-clean", lambda: hf("MLCommons/peoples_speech",
                                        lambda p: p.split("/")[0] in ("clean", "clean_sa", "validation", "test")
                                        or p in ("README.md", "n_shards.json"))),
    ("wavcaps", lambda: hf("cvssp/WavCaps")),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "download-lists")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    total = 0
    order = []
    for i, (name, fn) in enumerate(SETS, 1):
        rows = fn()
        size = sum(r[2] for r in rows)
        total += size
        fname = f"{i:02d}-{name}.tsv"
        with (args.out / fname).open("w", encoding="utf-8", newline="\n") as fh:
            for url, rel, n in rows:
                fh.write(f"{url}\t{name}/{rel}\t{n}\n")
        order.append(fname)
        print(f"{fname:32s} {len(rows):6d} files {size / 1e9:8.1f} GB", flush=True)
    (args.out / "ORDER").write_text("\n".join(order) + "\n", encoding="utf-8", newline="\n")
    print(f"total {total / 1e12:.2f} TB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
