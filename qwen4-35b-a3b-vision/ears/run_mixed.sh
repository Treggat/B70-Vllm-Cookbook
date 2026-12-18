#!/bin/bash
# Mixed run on both cards (NPROC=1 for one card). Resumes from /opt/b70/qwen4-ears/ckpt-mixed/latest.pt when it
# exists, so adding a source = edit MIX and start this script again. Log: /opt/b70/qwen4-ears/logs/train.log
#
# Weights = how often a source is drawn, not its size (speech would swamp everything otherwise):
#   sound captions: clotho 2 (its 5 captions are joined into one text), audiocaps 3
#   speech: librispeech 2, common-voice 2, peoples-speech 1.5; emotion: ravdess 0.5; ... (docs/EARS.md has the mix we ran)
MIX=${MIX:-clotho=1,audiocaps=3,librispeech=2,common-voice=2,ravdess=0.5,clotho-aqa=1,nsynth=0.5,fsd50k=2,peoples-speech=1.5,vggsound=1.5,wavcaps=2}
cd /opt/b70/qwen4-ears/tools
exec /opt/b70/vllm-qwen4/venv/bin/torchrun --nproc_per_node ${NPROC:-2} --master_port 29513 train.py \
  --shards /data/shards --mix "$MIX" --steps 20000 --warmup 300 --lr 1e-3 \
  --captioner /opt/b70/qwen4-ears/encoder --init /opt/b70/qwen4-ears/ckpt-clotho-check/best-step500.pt \
  --eval-every 500 --eval-batches 24 --save-every 500 --log-every 20 --workers 3 \
  --out /opt/b70/qwen4-ears/ckpt-mixed >> /opt/b70/qwen4-ears/logs/train.log 2>&1
