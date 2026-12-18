#!/bin/bash
# Download the public datasets listed in download-lists/*.tsv (url <TAB> relpath <TAB> bytes).
# Resumable: a file whose size matches is skipped, a partial one is continued (curl -C -).
# Runs in the audio-train container:  setsid nohup bash /opt/b70/qwen4-ears/tools/download.sh &
#   LISTS  default /opt/b70/qwen4-ears/data/download-lists
#   DEST   default /data/public
#   JOBS   parallel downloads, default 4
set -u
LISTS=${LISTS:-/opt/b70/qwen4-ears/data/download-lists}
DEST=${DEST:-/data/public}
JOBS=${JOBS:-4}
TRIES=${TRIES:-5}   # Zenodo drops long transfers; resume works, so slow hosts may need many tries
LOG=$DEST/_logs
mkdir -p "$LOG"

fetch() {  # url rel bytes
  local url=$1 rel=$2 want=$3 out="$DEST/$2" have=0 try
  have=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$want" -gt 0 ] && [ "$have" -eq "$want" ]; then return 0; fi
  mkdir -p "$(dirname "$out")"
  # Some hosts (Zenodo) ignore Range and send the whole file again, and curl -C - then APPENDS it: a resumed
  # file grows past its real size. Probe once: 206 = resumable; anything else = every try starts from zero.
  local resume=(-C - --retry 5 --retry-delay 10)
  if [ "$(curl -sL -r 0-0 -o /dev/null -w '%{http_code}' --connect-timeout 30 "$url")" != 206 ]; then
    resume=(--retry 0)
    rm -f "$out"
  fi
  for try in $(seq 1 "$TRIES"); do
    curl -sSL --fail --connect-timeout 30 "${resume[@]}" -o "$out" "$url" 2>>"$LOG/curl-errors.log"
    have=$(stat -c %s "$out" 2>/dev/null || echo 0)
    if [ "$want" -eq 0 ] || [ "$have" -eq "$want" ]; then
      echo "$(date '+%F %T') ok $have $rel" >>"$LOG/done.log"; return 0
    fi
    if [ "$have" -gt "$want" ]; then rm -f "$out"; fi   # bad partial (e.g. an error page): start over
    sleep $(( try < 10 ? try * 30 : 300 ))
  done
  echo "$(date '+%F %T') FAIL have=$have want=$want $rel" >>"$LOG/failed.log"
  return 1
}
export -f fetch
export DEST LOG TRIES

echo "$(date '+%F %T') start, jobs=$JOBS" >>"$LOG/progress.log"
while read -r list; do
  [ -z "$list" ] && continue
  echo "$(date '+%F %T') list $list" >>"$LOG/progress.log"
  tr '\t' '\037' <"$LISTS/$list" | xargs -P "$JOBS" -d '\n' -I{} bash -c 'IFS=$'"'"'\037'"'"' read -r u r b <<<"$1"; fetch "$u" "$r" "$b"' _ {}
  echo "$(date '+%F %T') list done $list" >>"$LOG/progress.log"
done <"$LISTS/${ORDER:-ORDER}"
echo "$(date '+%F %T') all lists done" >>"$LOG/progress.log"
