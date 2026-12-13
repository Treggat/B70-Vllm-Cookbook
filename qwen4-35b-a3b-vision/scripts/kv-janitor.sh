#!/bin/sh
# KV-offload size cap (2026-12-12, Claude). vLLM's "fs" offload tier never deletes, so this keeps the offload folder under a budget.
# usage: [KV_DIR=/kvcache] kv-janitor.sh CAP_GIB [WATCH_PID|-] [once]
# Deletes the oldest-written .bin files (FIFO: our cache drive is mounted noatime, so there is no last-read time) until the
# folder is under 90% of the cap. With WATCH_PID it loops every 60 s and exits when that process is gone.
# The engine treats a missing file as a cache miss and recomputes.
DIR=${KV_DIR:-/kvcache}
CAP_MB=$(( ${1:-24} * 1024 ))
WATCH=${2:--}
ONCE=$3
[ -d "$DIR" ] || exit 0

sweep() {
  USED=$(du -sm "$DIR" 2>/dev/null | cut -f1)
  [ "${USED:-0}" -gt "$CAP_MB" ] || return 0
  NEED_BYTES=$(( (USED - CAP_MB * 9 / 10) * 1048576 ))
  find "$DIR" -type f -name '*.bin' -printf '%T@ %s %p\n' | sort -n |
    awk -v need="$NEED_BYTES" '{ if (freed >= need) exit; freed += $2; print $3 }' |
    while read -r f; do rm -f "$f"; done
  find "$DIR" -mindepth 2 -type d -empty -delete 2>/dev/null
  echo "[kv-janitor] $(date +%T) was ${USED} MB, cap ${CAP_MB} MB, now $(du -sm "$DIR" | cut -f1) MB"
}

while :; do
  sweep
  [ -n "$ONCE" ] && exit 0
  [ "$WATCH" = "-" ] && exit 0
  kill -0 "$WATCH" 2>/dev/null || exit 0
  sleep 60
done
