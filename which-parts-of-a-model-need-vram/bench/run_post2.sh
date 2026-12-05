#!/bin/bash
# Round 2 follow-ups, run after bench/run_round2.sh finished:
#  1. Q4_K_M MMLU again with the v2/v3 extraction and 1024-token cap (the first run used a 16-token cap, kept as
#     results/Q/Q4_K_M-mmlu-cap16.jsonl), same server flags as bench/run_Q.sh.
#  2. gen_check.py: is the F text normal, a repetition loop, or recited from memory? Same server config as the F
#     trace runs (uncapped, all experts in RAM + 7680 MiB cache), 1024 greedy tokens per text type.
#  3. Rescore every MMLU file with the current (v3) extraction so all cores are scored by the same rule.
# Run on the GPU box: nohup bash bench/run_post2.sh > results/post2-run.txt 2>&1 &
set -u
cd /opt/vrambench
until grep -q "round 2 done" results/round2-run.txt; do sleep 30; done
M=/models/qwen4-35b-a3b
E=$M/engram/Qwen4-35B-A3B-engram
C=$M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
X="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"
SP=
stop() { [ -n "$SP" ] && kill -TERM $SP 2>/dev/null && wait $SP 2>/dev/null; SP=; sleep 3; }
trap stop EXIT
up() {  # port logname args...
  local port=$1 log=$2; shift 2
  /opt/llama.cpp/build/bin/llama-server "$@" --host 127.0.0.1 --port $port > results/logs/$log 2>&1 &
  SP=$!
  for i in $(seq 1 200); do curl -sf 127.0.0.1:$port/health >/dev/null && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 2; done
  return 1
}
echo "== post2 start $(date -u +%FT%TZ)"
if up 8091 Q-Q4_K_M-mmlu2-server.log -m $C --ple $E-IQ4_NL.gguf_file -ngl 99 --fit off -fa on -np 4 -c 16384 -t 12 --seed 42 $X; then
  python3 bench/qeval.py run mmlu data/mmlu-2000.jsonl results/Q/Q4_K_M-mmlu.jsonl --port 8091 --workers 4 | tee -a results/Q/summary.txt
else echo "!! Q4_K_M server did not start"; fi
stop
if up 8090 F-gencheck-server.log -m $C --ple $E-IQ4_NL.gguf_file -ngl 99 --fit off -fa on -np 1 -c 8192 -t 12 --seed 42 \
     --cache-ram 0 --no-cache-prompt --spec-type none $X --n-cpu-moe 40 --moe-cache-mib 7680; then
  python3 bench/gen_check.py 8090 bench/prompts data/src2 results/F-gencheck.jsonl docs code math de zh
else echo "!! gen_check server did not start"; fi
stop
for f in results/Q/*-mmlu.jsonl; do python3 bench/qeval.py rescore mmlu $f; done | tee -a results/Q/summary.txt
echo "== post2 done $(date -u +%FT%TZ)"
