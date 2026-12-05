#!/bin/bash
# Quality (KLD vs the B reference: UD-Q8_K_XL core + BF16 table) for the cores used in C and E.
# Same corpus slice and flags as bench/run_quality.sh. Placement does not change the weights, so each
# core runs with whatever placement fits (all on the GPU unless noted).
# Run on the GPU box: nohup bash bench/run_quality_CE.sh > results/quality-CE-run.txt 2>&1 &
set -u
cd /opt/vrambench
M=/models/qwen4-35b-a3b
E=$M/engram/Qwen4-35B-A3B-engram
P=/opt/llama.cpp/build/bin/llama-perplexity
F=/opt/vrambench/data/wikitext-2-raw/wiki.test.raw
REF=/opt/vrambench/data/kld-ref-UD-Q8_K_XL-BF16.bin
COMMON="-f $F -c 512 --chunks 100 -b 512 -ub 512 -t 12 --fit off -fa on -ngl 99 --seed 42"
TABLE_RAM="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"
K="--kl-divergence-base $REF --kl-divergence"
mkdir -p results/logs
gpu_free() {
  while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
    echo "$(date -u +%T) GPU busy: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')"; sleep 15
  done
}
run() {  # label core table extra...
  local label=$1 core=$2 table=$3; shift 3
  gpu_free
  echo "== $label $(date -u +%FT%TZ)"
  local cmd="$P -m $M/$core --ple $table $COMMON $TABLE_RAM $*"
  echo "$cmd" > results/logs/quality-$label.cmd
  /usr/bin/time -v $cmd > results/logs/quality-$label.log 2>&1
  echo "   exit=$? $(date -u +%FT%TZ)"
  grep -E "Mean    KLD|99.0%   KLD|Same top p|Maximum resident" results/logs/quality-$label.log
}
c() { echo UD-$1/Qwen4-35B-A3B-UD-$1-00001-of-00002.gguf; }
# C: bigger cores with the Q8_0 table
run Q5-Q8_0 $(c Q5_K_M) $E-Q8_0.gguf_file $K
run Q6-Q8_0 $(c Q6_K) $E-Q8_0.gguf_file $K
run Q8-Q8_0 $(c Q8_K_XL) $E-Q8_0.gguf_file $K --n-cpu-moe 14
# E: cores with the IQ4_NL table
run Q6-IQ4_NL $(c Q6_K) $E-IQ4_NL.gguf_file $K
for q in IQ1_S IQ1_M IQ2_XXS IQ2_M IQ3_XXS IQ4_XS; do
  run $q-IQ4_NL $(c $q) $E-IQ4_NL.gguf_file $K
done
echo "quality CE done $(date -u +%FT%TZ)"
