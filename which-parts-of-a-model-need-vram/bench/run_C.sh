#!/bin/bash
# Experiment C1-C5: how far can 32 GB go. Table Q8_0 in RAM (A2 flags), core on the GPU (-ngl 99),
# routed experts of the first N layers in RAM where needed (--n-cpu-moe N).
# Fit searches use bench/fitprobe.py (results/C-fit.jsonl).
# Run on the GPU box: nohup bash bench/run_C.sh > results/C-run.txt 2>&1 &
set -u
cd /opt/vrambench
. bench/lib_fit.sh
M=/models/qwen4-35b-a3b
T=$M/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file
X="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"
core() { echo $M/UD-$1/Qwen4-35B-A3B-UD-$1-00001-of-00002.gguf; }
B() { python3 bench/vrambench.py --exp C --ple $T --outdir /opt/vrambench/results "$@"; }

B --label C1 --model $(core Q4_K_M) --extra "$X"
B --label C2 --model $(core Q5_K_M) --extra "$X"
# C3: Q6_K fully on the GPU, if it fits at -c 8192
if fit C C3-n00 $(core Q6_K) $T "$X --n-cpu-moe 0"; then
  B --label C3 --model $(core Q6_K) --extra "$X"
  C3N=0
else
  out=$(min_ncmoe C C3 $(core Q6_K) $T "$X" 1 40); echo "$out"; C3N=$(echo "$out" | sed -n 's/^MIN_N=//p' | tail -1)
  B --label C3-n$(printf %02d $C3N) --model $(core Q6_K) --extra "$X --n-cpu-moe $C3N"
fi
echo "C3 minimal N = $C3N"
# C4: spill curve on Q6_K (n=0 is C3 when it fits)
for n in 4 8 16 24 40; do
  B --label C4-n$(printf %02d $n) --model $(core Q6_K) --extra "$X --n-cpu-moe $n"
done
# C5: Q8_K_XL, minimal N that fits, then +8 and 40
out=$(min_ncmoe C C5 $(core Q8_K_XL) $T "$X" 0 40); echo "$out"; C5N=$(echo "$out" | sed -n 's/^MIN_N=//p' | tail -1)
echo "C5 minimal N = $C5N"
for n in $C5N $((C5N + 8)) 40; do
  [ $n -gt 40 ] && continue
  B --label C5-n$(printf %02d $n) --model $(core Q8_K_XL) --extra "$X --n-cpu-moe $n"
done
echo "C done $(date -u +%FT%TZ)"
