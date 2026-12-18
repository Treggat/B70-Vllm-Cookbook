#!/bin/bash
# Restart the mixed run with a new MIX right after its next checkpoint save (resumes from it: no steps lost).
#   setsid bash restart_mix.sh "clotho=2,audiocaps=3,..."      (LISTEN=1 in the env: listen test before the restart)
MIX=$1; L=/opt/b70/qwen4-ears/logs
log() { echo "$(date '+%F %T') restart_mix: $*" >> $L/jobs.log; }
for s in $(echo "$MIX" | tr ',' '\n' | cut -d= -f1); do
  [ -f /data/shards/$s/_done ] || { log "refused: $s has no _done marker"; exit 1; }
done
saves=$(grep -c "saved step" $L/train.log)
log "waiting for the next checkpoint save (seen $saves), then MIX=$MIX"
evals=$(grep -c "eval step" $L/train.log)
until [ "$(grep -c "saved step" $L/train.log)" -gt "$saves" ]; do sleep 20; done
# the eval for that step is logged about a minute after the save: wait for it (up to 10 min) so it is not lost
for i in $(seq 30); do [ "$(grep -c "eval step" $L/train.log)" -gt "$evals" ] && break; sleep 20; done
pkill -f "torchrun --nproc_per_node ${NPROC:-2} --master_port 29513"
while pgrep -f "train.py" >/dev/null; do sleep 5; done
if [ -n "$LISTEN" ]; then  # LISTEN=1: listen test on the exam clips with the checkpoint just saved (cards are free)
  step=$(grep "saved step" $L/train.log | tail -1 | grep -o "step [0-9]*" | cut -d" " -f2)
  log "listen test at step $step"
  cd /opt/b70/qwen4-ears/tools && timeout 3600 /opt/b70/vllm-qwen4/venv/bin/python listen.py \
    /opt/b70/qwen4-ears/exam/*.flac --ckpt /opt/b70/qwen4-ears/ckpt-mixed/latest.pt > $L/listen-step$step.log 2>&1 \
    || log "listen test failed or timed out (see listen-step$step.log); restarting anyway"
fi
echo "===== $(date '+%F %T') mixed run restart: $MIX =====" >> $L/train.log
log "restarting"
MIX="$MIX" exec setsid bash /opt/b70/qwen4-ears/tools/run_mixed.sh
