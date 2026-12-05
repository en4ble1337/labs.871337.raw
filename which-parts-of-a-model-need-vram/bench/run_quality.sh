#!/bin/bash
# Quality for B and the "quantize harder" baselines: llama-perplexity with KL-divergence
# against the highest-precision setup we can run (UD-Q8_K_XL core + BF16 table).
# Same corpus slice for every run: wikitext-2 raw test, -c 512, --chunks 100, -b 512.
# Run on the GPU box: nohup bash bench/run_quality.sh > results/quality-run.txt 2>&1 &
set -u
cd /opt/vrambench
M=/models/qwen4-35b-a3b
E=$M/engram/Qwen4-35B-A3B-engram
P=/opt/llama.cpp/build/bin/llama-perplexity
F=/opt/vrambench/data/wikitext-2-raw/wiki.test.raw
REF=/opt/vrambench/data/kld-ref-UD-Q8_K_XL-BF16.bin
COMMON="-f $F -c 512 --chunks 100 -b 512 -ub 512 -t 12 --fit off -fa on -ngl 99 --seed 42"
TABLE_RAM="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"
mkdir -p results/logs

gpu_free() {   # wait until no compute app on the GPU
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
  grep -E "Final estimate|Mean PPL\(Q\)|Mean    KLD|99.0%   KLD|Same top p|Maximum resident" results/logs/quality-$label.log
}

if [ ! -f "$REF" ]; then
  run REF UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf $E-BF16.gguf_file --n-cpu-moe 14 --kl-divergence-base $REF
fi
K="--kl-divergence-base $REF --kl-divergence"
run Q4-IQ4_NL UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf  $E-IQ4_NL.gguf_file $K   # = B1 (shipped table)
run Q4-Q5_1   UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf  $E-Q5_1.gguf_file   $K   # B2
run Q4-Q8_0   UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf  $E-Q8_0.gguf_file   $K   # B3
run Q4-BF16   UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf  $E-BF16.gguf_file   $K   # B4
run Q2-IQ4_NL UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf $E-IQ4_NL.gguf_file $K  # quantize-harder baseline
run Q3-IQ4_NL UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf $E-IQ4_NL.gguf_file $K  # quantize-harder baseline
echo "quality done $(date -u +%FT%TZ)"
