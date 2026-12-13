#!/bin/sh
# One line of the engine counters a draft-count comparison needs (2026-12-12, Claude).
# decode t/s over an interval = (gen2 - gen1) / (decode_s2 - decode_s1); accepted per draft = d(acc) / d(drafts).
curl -s -m 8 ${METRICS:-http://localhost:8000/metrics} | awk '
/^vllm:generation_tokens_total/ {g=$2}
/^vllm:request_decode_time_seconds_sum/ {d=$2}
/^vllm:request_prefill_time_seconds_sum/ {p=$2}
/^vllm:prompt_tokens_total/ {pt=$2}
/^vllm:spec_decode_num_drafts_total/ {n=$2}
/^vllm:spec_decode_num_accepted_tokens_total/ {a=$2}
/^vllm:spec_decode_num_accepted_tokens_per_pos_total/ {pp=pp" "$2}
/^vllm:request_success_total/ {r+=$2}
END {printf "gen=%d decode_s=%.1f prefill_s=%.1f prompt=%d drafts=%d acc=%d pos=%s reqs=%d\n", g,d,p,pt,n,a,pp,r}'
