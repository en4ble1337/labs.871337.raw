#!/bin/bash
# C7 control (added after C7): the C7 runs repeat the same prompt (greedy, same output) after a warm-up on
# the same text, so the MoE cache is primed with exactly the experts the measured run needs. Here the
# server is restarted before every measured run (cache empty; only the 8-token "The capital of France is"
# warm-up of --restart-per-run runs first), so the cache has to fill during the measured request.
set -u
bash /opt/vrambench/bench/run_C5b.sh > /opt/vrambench/results/C5b-run.txt 2>&1
cd /opt/vrambench
M=/models/qwen4-35b-a3b
C=$M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
T=$M/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
X="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU --n-cpu-moe 40"
for m in 0 2048 4096 8192; do
  python3 bench/vrambench.py --exp C7cold --label C7cold-m$(printf %04d $m) --model $C --ple $T \
      --extra "$X --moe-cache-mib $m" --restart-per-run --no-probe --outdir /opt/vrambench/results
done
echo "C7cold done $(date -u +%FT%TZ)"
