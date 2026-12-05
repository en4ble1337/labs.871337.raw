#!/bin/bash
# GPU partial-offload smoke test: experts of first 10 layers on CPU, n-gram table forced to CPU, lazy mode off.
M=/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
set -x
(while sleep 2; do nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader; done) > /opt/setup/smoke2-nvsmi.log &
W=$!
/usr/bin/time -v /opt/llama.cpp/build/bin/llama-completion -m $M -ngl 99 --n-cpu-moe 10 -ot per_layer_token_embd=CPU --lazy-mode off --fit off -c 4096 -t 12 -p "The capital of France is" -n 32 --temp 0 -no-cnv -v
echo SMOKE_EXIT=$?
kill $W
