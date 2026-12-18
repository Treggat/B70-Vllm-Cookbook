#!/bin/bash
# Wait for the Clotho pack to finish, then a short run on two cards (NPROC=1 for one) that shows the projector learns
# (eval loss on Clotho's test split every 250 steps). Log: /opt/b70/qwen4-ears/logs/train.log
while pgrep -f "pack_shards.py clotho" >/dev/null; do sleep 30; done
echo "$(date '+%F %T') clotho pack finished, starting check run" >> /opt/b70/qwen4-ears/logs/jobs.log
cd /opt/b70/qwen4-ears/tools
exec /opt/b70/vllm-qwen4/venv/bin/torchrun --nproc_per_node ${NPROC:-2} --master_port 29512 train.py \
  --shards /data/shards --mix clotho=1 --steps 1500 --warmup 100 --lr 1e-3 \
  --eval-every 250 --eval-batches 16 --save-every 250 --log-every 10 --workers 3 \
  --out /opt/b70/qwen4-ears/ckpt-clotho-check > /opt/b70/qwen4-ears/logs/train.log 2>&1
