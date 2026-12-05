#!/bin/bash
# Experiment F: does the MoE expert cache still work on other kinds of text?
# Same configs as E (Q4_K_M core, IQ4_NL table in RAM, -c 8192), five 4096-token prompts:
#   f_docs (= p4096, round 1), f_code (Python), f_math (GSM8K text), f_de (German prose), f_zh (Chinese prose).
# Labels:
#   F-gpu              uncapped, everything on the GPU (no cache): reference, routing cannot matter here
#   Ftrace-<type>      uncapped, all experts in RAM + 7680 MiB cache, LLAMA_MOE_CACHE_TRACE on, 1 run x 1024 tokens
#                      (routing does not depend on the cache size, so one trace per type serves both budgets)
#   F12-cache / -cold  12 GiB budget, --n-cpu-moe 40 --moe-cache-mib 7680 (E12 best), warm / server restart per run
#   F12-static         12 GiB budget, --n-cpu-moe 25 (E12 static split, no cache)
#   F8-cache / -cold   8 GiB budget, --n-cpu-moe 40 --moe-cache-mib 3584 (E8 best)
#   F8-static          8 GiB budget, --n-cpu-moe 33
# Warm runs: per prompt 1 discarded warm-up request, then 3 measured runs. Prompts run in the order above in one
# server, so the cache arrives from the previous type and gets one warm-up request of the new type.
set -u
cd /opt/vrambench
. bench/lib_fit.sh
. bench/ballast.sh
EXP=F
M=/models/qwen4-35b-a3b
T=$M/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
C=$M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
X="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"
PR=f_docs,f_code,f_math,f_de,f_zh
H() { python3 bench/vrambench.py --exp $EXP --ple $T --model $C --outdir /opt/vrambench/results "$@"; }
mkdir -p results/trace
trap 'stop_ballast' EXIT
echo "== F start $(date -u +%FT%TZ)"

H --label F-gpu --extra "$X" --prompts $PR
for t in docs code math de zh; do
  LLAMA_MOE_CACHE_TRACE=/opt/vrambench/results/trace/F-$t.bin \
    H --label Ftrace-$t --extra "$X --n-cpu-moe 40 --moe-cache-mib 7680" --prompts f_$t --runs 1 --n-predict 1024 --no-probe
done

for B in 12 8; do
  if [ $B = 12 ]; then MC=7680; NS=25; else MC=3584; NS=33; fi
  start_ballast $B || exit 1
  N="budget $B GiB, ballast $(tail -1 results/E-ballast.jsonl)"
  H --label F$B-cache --extra "$X --n-cpu-moe 40 --moe-cache-mib $MC" --prompts $PR --allow-apps 1 --note "$N"
  H --label F$B-cache-cold --extra "$X --n-cpu-moe 40 --moe-cache-mib $MC" --prompts $PR --allow-apps 1 --note "$N" \
    --restart-per-run --no-probe
  H --label F$B-static --extra "$X --n-cpu-moe $NS" --prompts $PR --allow-apps 1 --note "$N" --no-probe
  stop_ballast
done
echo "== F done $(date -u +%FT%TZ)"
