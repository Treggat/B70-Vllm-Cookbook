"""Pack a source dataset into WebDataset tar shards that train.py reads.

One sample = <key>.flac (16 kHz mono, at most --max-seconds) + <key>.json:
  {"source": "clotho", "task": "caption", "prompt": "...", "target": "...", "duration": 12.3, "id": "..."}

Shards go to <out>/<source>/<source>-000000.tar ... (about 1 GB each). Each source has an adapter that
yields (id, audio bytes or path, task, target); the prompt is picked from the task's phrasings by a
stable hash of the id, so a rerun writes identical shards.

  python pack_shards.py clotho --src /data/public/clotho --out /data/shards
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import re
import sys
import time
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SR = 16000

PROMPTS = {
    "caption": [
        "Describe the audio.",
        "What can you hear in this recording?",
        "Describe the sounds in this clip.",
        "Write a short description of what you hear.",
        "What is happening in this audio?",
    ],
    "transcribe": [
        "Transcribe the speech.",
        "What is being said? Write it down word for word.",
        "Write out exactly what the speaker says.",
    ],
    "music": [
        "Describe this music.",
        "What does this piece of music sound like?",
        "Describe the instruments, mood and style of this music.",
    ],
    "label": [
        "What sound is this?",
        "Name the sounds you hear in this clip.",
        "What kind of sound is this? Answer briefly.",
    ],
    # LibriSpeech transcripts are upper case with no punctuation: say so, so the model does not learn that all
    # speech is written that way
    "transcribe_plain": [
        "Transcribe the speech in lowercase without punctuation.",
        "Write down what is said, lowercase, no punctuation.",
    ],
    "music_id": [
        "What song is this?",
        "Name this song and the artist.",
        "Which song is playing, and who is it by?",
    ],
    "genre": [
        "What genre is this music?",
        "What style of music is this?",
        "Which genres does this song belong to?",
    ],
    "lyrics": [
        "Transcribe the lyrics.",
        "What are the lyrics in this part of the song?",
        "Write down the words being sung.",
    ],
    "stem": [
        "Which instrument is playing on its own here?",
        "What do you hear in this isolated track?",
        "Which part of the band is this?",
    ],
    "voice": [
        "Describe the speaker's voice and how they sound.",
        "Who is speaking, what do they say, and how do they feel?",
        "Describe the voice and emotion in this clip.",
    ],
}


def pick_prompt(task: str, sid: str) -> str:
    opts = PROMPTS[task]
    return opts[int(hashlib.sha1(sid.encode()).hexdigest(), 16) % len(opts)]


def to_flac16k(data: bytes, max_seconds: float) -> tuple[bytes, float]:
    """Any soundfile-readable audio (wav/flac/ogg/mp3) -> 16 kHz mono FLAC bytes, cut to max_seconds."""
    import soundfile as sf

    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
    except sf.LibsndfileError:  # video containers (VGGSound mp4) and FLACs libsndfile rejects: ffmpeg decodes
        import os
        import subprocess
        import tempfile
        # a file, not a pipe: mp4s with the index (moov) at the end cannot be demuxed from a pipe
        fd, tmp = tempfile.mkstemp(suffix=".bin")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", tmp, "-vn", "-ac", "1", "-ar", str(SR),
                                  "-t", str(max_seconds), "-f", "f32le", "pipe:1"],
                                 capture_output=True, check=True).stdout
        finally:
            os.unlink(tmp)
        wav, sr = np.frombuffer(pcm, dtype=np.float32).copy(), SR
        if not wav.size:
            raise ValueError("ffmpeg produced no audio")
    if sr != SR:
        try:
            import soxr  # light and fast
            wav = soxr.resample(wav, sr, SR).astype(np.float32)
        except ImportError:
            import torch
            import torchaudio.functional as AF
            wav = AF.resample(torch.from_numpy(wav), sr, SR).numpy()
    wav = wav[: int(max_seconds * SR)]
    peak = float(np.abs(wav).max()) if wav.size else 0.0
    if peak > 1.0:
        wav = wav / peak
    buf = io.BytesIO()
    sf.write(buf, wav, SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue(), wav.shape[0] / SR


# ---------------------------------------------------------------- adapters
def adapt_clotho(src: Path):
    """CLAPv2/Clotho parquet: audio.bytes + text (the clip's captions joined into one string)."""
    import pyarrow.parquet as pq

    for split in ("train", "valid", "test"):
        for f in sorted(glob.glob(str(src / "data" / split / "*.parquet"))):
            t = pq.read_table(f, columns=["index", "audio", "text"])
            for row in t.to_pylist():
                text = (row["text"] or "").strip()
                if not text or not row["audio"] or not row["audio"].get("bytes"):
                    continue
                yield {"id": f"clotho/{split}/{row['index']}", "split": "eval" if split == "test" else "train",
                       "audio": row["audio"]["bytes"], "task": "caption", "target": text}


def _split_of(name: str) -> str:
    return "eval" if re.search(r"(^|[^a-z])(test|dev|valid|validation)([^a-z]|$)", name.lower()) else "train"


def adapt_audiocaps(src: Path):
    """OpenSound/AudioCaps parquet: audio.bytes + one caption per row (train/val/test in the file name)."""
    import pyarrow.parquet as pq

    for f in sorted(glob.glob(str(src / "data" / "*.parquet"))):
        split = "eval" if Path(f).name.startswith("test") else "train"
        for row in pq.read_table(f, columns=["audiocap_id", "audio", "caption"]).to_pylist():
            if row["caption"] and row["audio"] and row["audio"].get("bytes"):
                yield {"id": f"audiocaps/{row['audiocap_id']}", "split": split, "audio": row["audio"]["bytes"],
                       "task": "caption", "target": row["caption"].strip()}


def adapt_librispeech(src: Path):
    """openslr/librispeech_asr all/<split>/*.parquet: flac bytes + upper-case transcript."""
    import pyarrow.parquet as pq

    for d in sorted(glob.glob(str(src / "all" / "*"))):
        split = _split_of(Path(d).name)
        for f in sorted(glob.glob(d + "/*.parquet")):
            for row in pq.read_table(f, columns=["id", "audio", "text"]).to_pylist():
                if row["text"] and row["audio"] and row["audio"].get("bytes"):
                    yield {"id": f"librispeech/{row['id']}", "split": split, "audio": row["audio"]["bytes"],
                           "task": "transcribe_plain", "target": row["text"].strip().lower()}


def adapt_common_voice(src: Path):
    """fsicoli/common_voice_17_0 en: audio/en/<split>/*.tar of mp3 + transcript/en/<split>.tsv (path -> sentence)."""
    import csv
    import tarfile

    csv.field_size_limit(10**7)
    for split_dir, tsv in (("train", "train"), ("dev", "dev"), ("test", "test")):
        sent = {}
        with open(src / "transcript" / "en" / f"{tsv}.tsv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
                sent[r["path"]] = r["sentence"]
        for tf in sorted(glob.glob(str(src / "audio" / "en" / split_dir / "*.tar"))):
            with tarfile.open(tf) as t:
                for m in t:
                    name = Path(m.name).name
                    if not m.isfile() or name not in sent or not sent[name].strip():
                        continue
                    yield {"id": f"common-voice/{name}", "split": "train" if split_dir == "train" else "eval",
                           "audio": t.extractfile(m).read(), "task": "transcribe", "target": sent[name].strip()}


def adapt_song_describer(src: Path):
    """Song Describer: audio.zip (<dir>/<track_id>.2min.mp3) + song_describer.csv (caption per track, several)."""
    import csv
    import zipfile

    caps: dict[str, list[str]] = {}
    with open(src / "song_describer.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            caps.setdefault(str(r["track_id"]), []).append(r["caption"].strip())
    with zipfile.ZipFile(src / "audio.zip") as z:
        for name in z.namelist():
            if not name.lower().endswith(".mp3"):
                continue
            tid = Path(name).name.split(".")[0]
            for i, c in enumerate(caps.get(tid, [])):
                if c:
                    yield {"id": f"song-describer/{tid}/{i}", "split": "eval" if int(tid) % 10 == 0 else "train",
                           "audio": z.read(name), "task": "music", "target": c}


RAVDESS_EMOTION = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad", "05": "angry", "06": "fearful",
                   "07": "disgusted", "08": "surprised"}
RAVDESS_LINE = {"01": "Kids are talking by the door", "02": "Dogs are sitting by the door"}


def adapt_ravdess(src: Path):
    """RAVDESS audio zips; the file name says everything:
    modality-channel(01 speech, 02 song)-emotion-intensity(01 normal, 02 strong)-statement-repetition-actor."""
    import zipfile

    for zname in ("Audio_Speech_Actors_01-24.zip", "Audio_Song_Actors_01-24.zip"):
        with zipfile.ZipFile(src / zname) as z:
            for name in z.namelist():
                if not name.lower().endswith(".wav"):
                    continue
                p = Path(name).stem.split("-")
                if len(p) != 7:
                    continue
                _, chan, emo, inten, stmt, _, actor = p
                who = "A woman" if int(actor) % 2 == 0 else "A man"
                verb = "sings" if chan == "02" else "says"
                how = ("very " if inten == "02" and emo != "01" else "") + RAVDESS_EMOTION[emo]
                target = f'{who} {verb} "{RAVDESS_LINE[stmt]}." The voice sounds {how}.'
                yield {"id": f"ravdess/{Path(name).stem}", "split": "eval" if int(actor) in (23, 24) else "train",
                       "audio": z.read(name), "task": "voice", "target": target}


def adapt_fsd50k(src: Path):
    """FSD50K split zips + ground_truth.zip (dev.csv: fname,labels,mids,split; eval.csv). Labels are AudioSet
    names, most specific first: 'Electric_guitar,Guitar,Plucked_string_instrument,Musical_instrument,Music'."""
    import csv
    import zipfile

    labels = {}
    with zipfile.ZipFile(src / "FSD50K.ground_truth.zip") as gz:
        for name in gz.namelist():
            if name.endswith((".csv",)) and Path(name).stem in ("dev", "eval"):
                for r in csv.DictReader(io.TextIOWrapper(gz.open(name), encoding="utf-8")):
                    labels[(Path(name).stem, r["fname"])] = r["labels"]
    for part, split in (("dev", "train"), ("eval", "eval")):
        z = open_split_zip(src / f"FSD50K.{part}_audio.zip")
        for name in z.namelist():
            if not name.endswith(".wav"):
                continue
            lab = labels.get((part, Path(name).stem))
            if not lab:
                continue
            names = [x.replace("_", " ").replace(" and ", " and ").lower() for x in lab.split(",")][:3]
            target = ", ".join(names).capitalize() + "."
            yield {"id": f"fsd50k/{part}/{Path(name).stem}", "split": split, "audio": z.read(name),
                   "task": "label", "target": target}


NSYNTH_SOURCE = {"acoustic": "acoustic", "electronic": "electronic", "synthetic": "synthesized"}
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def adapt_nsynth(src: Path, keep_every: int = 4):
    """NSynth jsonwav tars, read as a stream. The file name says it all: <family>_<source>_<id>-<pitch>-<velocity>.
    300k four-second notes are very repetitive, so only every 4th train note is kept."""
    import tarfile

    for name, split in (("nsynth-train", "train"), ("nsynth-valid", "train"), ("nsynth-test", "eval")):
        with tarfile.open(src / f"{name}.jsonwav.tar.gz", "r|gz") as tf:
            k = 0
            for m in tf:
                if not m.isfile() or not m.name.endswith(".wav"):
                    continue
                k += 1
                if split == "train" and k % keep_every:
                    continue
                stem = Path(m.name).stem
                try:
                    inst, pitch, vel = stem.rsplit("-", 2)
                    fam, source, _ = inst.rsplit("_", 2)
                    pitch, vel = int(pitch), int(vel)
                except ValueError:
                    continue
                note = f"{NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"
                loud = "softly" if vel < 50 else "loudly" if vel > 100 else "at medium loudness"
                target = (f"A single {NSYNTH_SOURCE.get(source, source)} {fam.replace('_', ' ')} note, {note} "
                          f"(MIDI {pitch}), played {loud}.")
                yield {"id": f"nsynth/{stem}", "split": split, "audio": tf.extractfile(m).read(),
                       "task": "music", "target": target}


def adapt_clotho_aqa(src: Path):
    """Clotho-AQA: audio_files.zip + clotho_aqa_{train,val,test}.csv (file_name, QuestionText, answer, confidence);
    each question was answered by three people: keep the majority answer, the question becomes the prompt."""
    import csv
    import zipfile
    from collections import Counter

    with zipfile.ZipFile(src / "audio_files.zip") as z:
        by_name = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".wav")}
        for csv_name, split in (("clotho_aqa_train.csv", "train"), ("clotho_aqa_val.csv", "train"),
                                ("clotho_aqa_test.csv", "eval")):
            answers: dict[tuple[str, str], Counter] = {}
            with open(src / csv_name, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    answers.setdefault((r["file_name"], r["QuestionText"].strip()), Counter())[r["answer"].strip()] += 1
            for (fname, q), c in answers.items():
                if fname not in by_name or not q:
                    continue
                ans = c.most_common(1)[0][0]
                ans = ans[:1].upper() + ans[1:]
                ans = ans if ans.endswith((".", "!", "?")) else ans + "."
                qid = int(hashlib.sha1(q.encode()).hexdigest(), 16) % 10**8
                yield {"id": f"clotho-aqa/{fname}/{qid}", "split": split, "audio": z.read(by_name[fname]),
                       "task": "qa", "prompt": q, "target": ans}


def _eval_pick(sid: str, one_in: int = 200) -> bool:
    """Stable 1-in-N eval split for sets that ship without one."""
    return int(hashlib.sha1(sid.encode()).hexdigest()[:8], 16) % one_in == 0


SKIP: set[str] = set()  # keys already packed (--resume): adapters drop these before reading any audio


def _packed(sid: str) -> bool:
    return bool(SKIP) and hashlib.sha1(sid.encode()).hexdigest()[:16] in SKIP


def adapt_wavcaps(src: Path):
    """WavCaps (cvssp/WavCaps): Zip_files/<part>/<part>.zip split archives of <id>.flac + json_files/<part>/*_final.json
    ({"data": [{"id", "caption", "duration", ...}]}). AudioSet_SL and FreeSound overlap the AudioCaps test set: the
    shipped blacklist drops those. Sampled (FreeSound every 3rd, AudioSet_SL every 2nd): this run cannot use 400k."""
    jsons = {"AudioSet_SL": "as_final.json", "BBC_Sound_Effects": "bbc_final.json", "FreeSound": "fsd_final.json",
             "SoundBible": "sb_final.json"}
    keep = {"AudioSet_SL": 2, "BBC_Sound_Effects": 1, "FreeSound": 3, "SoundBible": 1}
    black = json.loads((src / "json_files/blacklist/blacklist_exclude_test_ac.json").read_text(encoding="utf-8"))
    drop = {Path(x).stem for x in black.get("AudioSet", [])} | {str(x) for x in black.get("FreeSound", [])}
    for part in ("SoundBible", "BBC_Sound_Effects", "AudioSet_SL", "FreeSound"):
        rows = json.loads((src / "json_files" / part / jsons[part]).read_text(encoding="utf-8"))["data"]
        caps = {Path(str(r["id"])).stem: r["caption"] for r in rows if r.get("caption")}
        z = open_split_zip(src / "Zip_files" / part / f"{part}.zip")
        k = 0
        for name in z.namelist():
            stem = Path(name).stem
            if not name.endswith(".flac") or stem in drop or stem not in caps:
                continue
            k += 1
            if k % keep[part]:
                continue
            sid = f"wavcaps/{part}/{stem}"
            if _packed(sid):
                continue
            cap = caps[stem].strip()
            try:
                audio = z.read(name)
            except (zipfile.BadZipFile, zlib.error, EOFError, OSError) as e:  # damaged member: skip, report
                print(f"  skip {sid}: {type(e).__name__}: {e}", flush=True)
                continue
            yield {"id": sid, "split": "eval" if _eval_pick(sid) else "train", "audio": audio,
                   "task": "caption", "target": cap if cap.endswith(".") else cap + "."}


def adapt_peoples_speech(src: Path, keep_every: int = 8):
    """MLCommons People's Speech, clean subset: clean/{train,test}-*.parquet with audio.bytes (flac), text (lower
    case, no punctuation), duration_ms. 1.5M train clips is far more than this run sees: every 8th train file."""
    import pyarrow.parquet as pq

    files = sorted((src / "clean").glob("*.parquet"))
    train = [f for f in files if f.name.startswith("train-")][::keep_every]
    test = [f for f in files if f.name.startswith("test-")][:2]
    for f, split in [(f, "train") for f in train] + [(f, "eval") for f in test]:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            for r in pf.read_row_group(rg, columns=["id", "audio", "text"]).to_pylist():
                text = (r["text"] or "").strip()
                if not text:
                    continue
                yield {"id": f"peoples-speech/{Path(r['id']).stem}", "split": split, "audio": r["audio"]["bytes"],
                       "task": "transcribe_plain", "target": text}


def adapt_vggsound(src: Path, keep_every: int = 2):
    """VGGSound: vggsound_NN.tar.gz of <ytid>_<start:06d>.mp4 (10 s clips, video + audio; ffmpeg pulls the audio)
    + vggsound.csv (ytid, start, label, train|test). Every 2nd train clip; all test clips."""
    import csv
    import tarfile

    meta = {}
    with open(src / "vggsound.csv", encoding="utf-8") as fh:
        for r in csv.reader(fh):
            if len(r) < 4:
                continue
            ytid, start, label, split = r[0], r[1], ",".join(r[2:-1]), r[-1]
            meta[f"{ytid}_{int(start):06d}"] = (label, "eval" if split.strip() == "test" else "train")
    kref = [0]  # clip counter shared across archives, so the every-2nd pick stays the same on reruns
    for tgz in sorted(src.glob("vggsound_*.tar.gz")):
        try:
            yield from _vgg_one(tgz, meta, keep_every, kref)
        except (tarfile.ReadError, EOFError, OSError, zlib.error) as e:  # damaged archive: keep what was read, go on
            print(f"  damaged archive {tgz.name}: {type(e).__name__}: {e}; moving to the next one", flush=True)


def _vgg_one(tgz: Path, meta: dict, keep_every: int, kref: list):
    import tarfile

    with tarfile.open(tgz, "r|gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".mp4"):
                continue
            stem = Path(m.name).stem
            if stem not in meta:
                continue
            label, split = meta[stem]
            kref[0] += 1
            if split == "train" and kref[0] % keep_every:
                continue
            if _packed(f"vggsound/{stem}"):
                continue
            yield {"id": f"vggsound/{stem}", "split": split, "audio": tf.extractfile(m).read(),
                   "task": "label", "target": label.strip().capitalize() + "."}


ADAPTERS = {"wavcaps": adapt_wavcaps, "peoples-speech": adapt_peoples_speech, "vggsound": adapt_vggsound,
            "fsd50k": adapt_fsd50k, "nsynth": adapt_nsynth, "clotho-aqa": adapt_clotho_aqa, "clotho": adapt_clotho,
            "audiocaps": adapt_audiocaps, "librispeech": adapt_librispeech, "common-voice": adapt_common_voice,
            "song-describer": adapt_song_describer, "ravdess": adapt_ravdess}


# ---------------------------------------------------------------- packing
class ShardWriter:
    """Rotating tar writer (WebDataset layout). webdataset's own ShardWriter opens paths through gopen, which reads
    a Windows drive letter ("C:") as a URL scheme and fails; this opens plain files, so it works on the PC too."""

    def __init__(self, pattern: str, maxsize: float = 1e9, maxcount: int = 100000, start: int = 0):
        self.pattern, self.maxsize, self.maxcount = pattern, maxsize, maxcount
        self.shard, self.tar, self.count, self.size = start, None, 0, 0

    def _next(self):
        import webdataset as wds

        self.close()
        self.fh = open(self.pattern % self.shard, "wb")
        self.tar = wds.TarWriter(self.fh)
        self.shard += 1
        self.count = self.size = 0

    def write(self, sample: dict):
        if self.tar is None or self.count >= self.maxcount or self.size >= self.maxsize:
            self._next()
        self.tar.write(sample)
        self.count += 1
        self.size += sum(len(v) for k, v in sample.items() if isinstance(v, (bytes, bytearray)))

    def close(self):
        if self.tar is not None:
            self.tar.close()
            self.fh.close()
            self.tar = None


def resume_state(split_dir: Path, include_last: bool = False) -> tuple[set[str], int]:
    """Keys already packed in a crashed run, and the shard number to continue at. The newest shard of a split was
    still open when the run died, so it is rewritten (its keys are not counted); every older shard was closed."""
    import tarfile

    from concurrent.futures import ThreadPoolExecutor

    def keys(t: Path) -> set[str]:  # one sequential pass per shard; headers only, over SMB this is latency-bound
        with tarfile.open(t, "r|") as tf:
            return {m.name.split(".", 1)[0] for m in tf}

    shards = sorted(split_dir.glob("*.tar"))
    done: set[str] = set()
    with ThreadPoolExecutor(16) as pool:
        for ks in pool.map(keys, shards if include_last else shards[:-1]):
            done |= ks
    return done, max(0, len(shards) - 1)


def encode(item: dict, max_seconds: float):
    try:
        flac, dur = to_flac16k(item["audio"], max_seconds)
    except Exception as e:  # unreadable audio: skip, report
        return None, f"{item['id']}\t{type(e).__name__}: {e}"
    meta = {"source": item["id"].split("/")[0], "task": item["task"],
            "prompt": item.get("prompt") or pick_prompt(item["task"], item["id"]),
            "target": item["target"], "duration": round(dur, 3), "id": item["id"], "split": item.get("split", "train")}
    return (item["id"], flac, meta), None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=sorted(ADAPTERS))
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--resume", action="store_true", help="continue a crashed run: skip keys in its closed shards")
    ap.add_argument("--skip-from", help="a finished source whose keys to skip (a top-up into a new folder, so the "
                                         "shards training is reading are never rewritten)")
    args = ap.parse_args()

    done: set[str] = set()
    start = {"train": 0, "eval": 0}
    for split in ("train", "eval"):
        (args.out / args.source / split).mkdir(parents=True, exist_ok=True)
        if args.resume:
            keys, start[split] = resume_state(args.out / args.source / split)
            done |= keys
    if args.resume:
        print(f"resuming {args.source}: {len(done)} samples already packed, continuing at shards "
              f"train {start['train']} / eval {start['eval']}", flush=True)
    if args.skip_from:
        for split in ("train", "eval"):
            done |= resume_state(args.out / args.skip_from / split, include_last=True)[0]
        print(f"skipping {len(done)} samples already in {args.skip_from}", flush=True)
    SKIP.update(done)
    writers = {s: ShardWriter(str(args.out / args.source / s / f"{args.source}-%06d.tar"), start=start[s])
               for s in ("train", "eval")}
    errlog = (args.out / args.source / "_errors.log").open("a", encoding="utf-8")
    n = seconds = errors = 0
    t0 = time.time()
    items = ADAPTERS[args.source](args.src)
    with ProcessPoolExecutor(args.workers) as pool:
        batch = []

        def flush(batch):
            nonlocal n, seconds, errors
            for res, err in pool.map(encode, batch, [args.max_seconds] * len(batch)):
                if err:
                    errors += 1
                    errlog.write(err + "\n")
                    continue
                sid, flac, meta = res
                key = hashlib.sha1(sid.encode()).hexdigest()[:16]
                writers[meta["split"]].write({"__key__": key, "flac": flac, "json": json.dumps(meta, ensure_ascii=False).encode()})
                n += 1
                seconds += meta["duration"]
            if n and n % 1000 < len(batch):
                print(f"  {n} samples, {seconds / 3600:.1f} h, {errors} errors, {n / (time.time() - t0):.1f}/s", flush=True)

        for item in items:
            if done and hashlib.sha1(item["id"].encode()).hexdigest()[:16] in done:
                continue
            batch.append(item)
            if len(batch) == 64:
                flush(batch); batch = []
            if args.limit and n + len(batch) >= args.limit:
                break
        if batch:
            flush(batch)
    for w in writers.values():
        w.close()
    print(f"done {args.source}: {n} samples, {seconds / 3600:.2f} h, {errors} errors in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
