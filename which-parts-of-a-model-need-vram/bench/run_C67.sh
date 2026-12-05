#!/bin/bash
# Experiment C6 + C7: expert spill curve and GPU expert cache on UD-Q4_K_M.
# Table IQ4_NL in RAM (A2 flags), so C6 can be checked against prediction P5,
# which was computed for the Q4 core. C7 uses the same base as C6 n=40.
# C6 pass 2 runs the same configs in reverse order without the probe (noise check, as in B).
# Run on the GPU box: nohup bash bench/run_C67.sh > results/C67-run.txt 2>&1 &
set -u
cd /opt/vrambench
M=/models/qwen4-35b-a3b
C=$M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
T=$M/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
X="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"
B="python3 bench/vrambench.py --model $C --ple $T --outdir /opt/vrambench/results"
for n in 0 4 8 12 16 20 24 32 40; do
  $B --exp C6 --label C6-n$(printf %02d $n) --extra "$X --n-cpu-moe $n"
done
for m in 0 2048 4096 8192; do
  $B --exp C7 --label C7-m$(printf %04d $m) --extra "$X --n-cpu-moe 40 --moe-cache-mib $m"
done
for n in 40 32 24 20 16 12 8 4 0; do
  $B --exp C6pass2 --label C6-n$(printf %02d $n) --extra "$X --n-cpu-moe $n" --no-probe
done
echo "C67 done $(date -u +%FT%TZ)"
