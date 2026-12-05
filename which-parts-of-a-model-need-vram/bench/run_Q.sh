#!/bin/bash
# Experiment Q: scored tasks instead of KLD. GSM8K test (1319) + MMLU sample (2000, seed 42).
# Weights decide quality, not placement, so each core runs with a placement that fits on the full 32 GB card.
# Server: 4 parallel slots (-np 4, 4096 tokens each), thinking off, temperature 0. Batching with 4 slots can
# change greedy outputs slightly between runs; the comparison between cores is what counts.
#   Q8      UD-Q8_K_XL core + Q8_0 table (closest to the reference), --n-cpu-moe as low as fits
#   Q4      UD-Q4_K_M + IQ4_NL (the small-card config's weights: E12/E8 Ec2)
#   Q2      UD-Q2_K_XL + IQ4_NL (the 16 GB "smaller quant" pick, E16 Ea)
#   IQ2_XXS UD-IQ2_XXS + IQ4_NL (the 12 GB "smaller quant" pick, E12 Ea)
set -u
cd /opt/vrambench
M=/models/qwen4-35b-a3b
E=$M/engram/Qwen4-35B-A3B-engram
X="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"
PORT=8091
OUT=results/Q; mkdir -p $OUT results/logs
DL=data/dl
if [ ! -f data/mmlu-2000.jsonl ]; then
  mkdir -p $DL/mmlu/x && tar -xf $DL/mmlu/data.tar -C $DL/mmlu/x --no-same-owner data/test
  python3 -I bench/qeval.py prep-mmlu $DL/mmlu/x/data/test data/mmlu-2000.jsonl 2000 42
fi
c() { echo $M/UD-$1/Qwen4-35B-A3B-UD-$1-00001-of-00002.gguf; }
SP=
stop() { [ -n "$SP" ] && kill -TERM $SP 2>/dev/null && wait $SP 2>/dev/null; SP=; sleep 3; }
trap stop EXIT
start() {  # label core table extra -> 0 if healthy and a test request works
  local label=$1 core=$2 table=$3 extra=$4
  echo "$(date -u +%T) start $label: $extra"
  /opt/llama.cpp/build/bin/llama-server -m $core --ple $table -ngl 99 --fit off -fa on -np 4 -c 16384 -t 12 \
    --seed 42 --host 127.0.0.1 --port $PORT $X $extra > results/logs/Q-$label-server.log 2>&1 &
  SP=$!
  for i in $(seq 1 200); do
    kill -0 $SP 2>/dev/null || { echo "   server died"; SP=; return 1; }
    curl -sf 127.0.0.1:$PORT/health >/dev/null && break; sleep 2
  done
  python3 bench/qeval.py run gsm8k $DL/gsm8k/test.jsonl /tmp/q-smoke-$$.jsonl --port $PORT --limit 8 --workers 4 \
    > /dev/null 2>&1 && kill -0 $SP 2>/dev/null
  local ok=$?; rm -f /tmp/q-smoke-$$.jsonl; return $ok
}
evalcore() {  # label core table extra
  local label=$1
  for task in gsm8k mmlu; do
    data=$DL/gsm8k/test.jsonl; [ $task = mmlu ] && data=data/mmlu-2000.jsonl
    python3 bench/qeval.py run $task $data $OUT/$label-$task.jsonl --port $PORT --workers 4 | tee -a $OUT/summary.txt
  done
}
echo "== Q start $(date -u +%FT%TZ)"
for q in Q4_K_M Q2_K_XL IQ2_XXS; do
  if start $q $(c $q) $E-IQ4_NL.gguf_file ""; then evalcore $q; else echo "!! $q did not start"; fi
  stop
done
for n in 14 16 18 20 24; do
  if start Q8_K_XL $(c Q8_K_XL) $E-Q8_0.gguf_file "--n-cpu-moe $n"; then
    echo "Q8_K_XL runs with --n-cpu-moe $n" | tee -a $OUT/summary.txt; evalcore Q8_K_XL; stop; break
  fi
  stop
done
echo "== Q done $(date -u +%FT%TZ)"
