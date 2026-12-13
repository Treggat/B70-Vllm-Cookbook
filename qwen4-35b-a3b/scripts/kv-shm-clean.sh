#!/bin/sh
# usage: kv-shm-clean.sh PID [PREFIX]   (2026-12-12, Claude)
# Waits for the engine PID to exit, then removes its KV-offload buffers from /dev/shm. A killed engine leaves them
# behind (7 GiB of RAM held until the seat next starts, and /dev/shm full after two loads).
PID=$1; PREFIX=${2:-vllm_offload_}
while kill -0 "$PID" 2>/dev/null; do sleep 2; done
sleep 3
rm -f /dev/shm/"$PREFIX"*.mmap /dev/shm/"$PREFIX"*.mmap.*
echo "[kv-shm-clean] $(date +%T) pid $PID gone, cleared /dev/shm/$PREFIX*"
