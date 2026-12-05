#!/bin/bash
# Side check added after C6 (not in the plan): with experts in RAM, decode had rare 100-240 ms stalls
# between tokens and big run-to-run swings. Hypothesis: -t 12 uses every vCPU of the container, so the
# CPU expert threads compete with the CUDA driver thread, the harness and nvidia-smi samplers.
# Same config as C6 n=20 (Q4_K_M core, IQ4_NL table in RAM), only the CPU thread count changes.
# Later -t on the command line overrides the -t 12 in the base args.
set -u
cd /opt/vrambench
M=/models/qwen4-35b-a3b
C=$M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
T=$M/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
X="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU --n-cpu-moe 20"
for t in 12 11 10 8 6; do
  python3 bench/vrambench.py --exp C6t --label C6t-n20-t$t --model $C --ple $T --extra "$X -t $t" --no-probe \
      --outdir /opt/vrambench/results
done
echo "C6t done $(date -u +%FT%TZ)"
