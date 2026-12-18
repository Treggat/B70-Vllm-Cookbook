"""Pull a few held-out clips (eval split) out of the shards into a folder, with their reference text,
so listen.py can be compared against what a human wrote. Nothing here was ever trained on."""
import glob
import json
import sys
import tarfile
from pathlib import Path

shards, out = Path(sys.argv[1]), Path(sys.argv[2])
want = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {"clotho": 3, "audiocaps": 3, "librispeech": 1, "ravdess": 1}
split = sys.argv[4] if len(sys.argv) > 4 else "eval"
out.mkdir(parents=True, exist_ok=True)
refs = []
for src, n in want.items():
    got = 0
    for t in sorted(glob.glob(str(shards / src / split / "*.tar"))):
        with tarfile.open(t) as tf:
            members = {}
            try:
                for m in tf:
                    members[m.name] = m
            except tarfile.ReadError:  # a shard still being written: use the members read so far
                pass
            for name, m in members.items():
                if not name.endswith(".json") or got >= n:
                    continue
                meta = json.loads(tf.extractfile(m).read())
                if meta["duration"] < 4:
                    continue
                key = name[:-5]
                (out / f"{src}-{got}.flac").write_bytes(tf.extractfile(members[key + ".flac"]).read())
                refs.append({"file": f"{src}-{got}.flac", "task": meta["task"], "reference": meta["target"]})
                got += 1
        if got >= n:
            break
old = json.loads((out / "references.json").read_text()) if (out / "references.json").exists() else []
refs = [r for r in old if r["file"] not in {x["file"] for x in refs}] + refs
(out / "references.json").write_text(json.dumps(refs, indent=1, ensure_ascii=False))
for r in refs:
    print(r["file"], "|", r["reference"][:100])
