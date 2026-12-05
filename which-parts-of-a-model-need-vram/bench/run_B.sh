#!/bin/bash
# Experiment B: table precision only. Core UD-Q4_K_M on the GPU (-ngl 99),
# table in RAM (private copy, same flags as A2), table file swapped with --ple.
# Run on the GPU box: nohup bash bench/run_B.sh > results/B-run.txt 2>&1 &
set -u
cd /opt/vrambench
M=/models/qwen4-35b-a3b
C=$M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
E=$M/engram/Qwen4-35B-A3B-engram
X="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"
for t in IQ4_NL:B1 Q5_1:B2 Q8_0:B3 BF16:B4; do
  q=${t%%:*}; l=${t##*:}
  python3 bench/vrambench.py --exp B --label $l --model $C --ple $E-$q.gguf_file --watch $E-$q.gguf_file \
      --extra "$X" --outdir /opt/vrambench/results
done
echo "B done $(date -u +%FT%TZ)"
