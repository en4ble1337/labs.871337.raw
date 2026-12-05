#!/bin/bash
M=/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
set -x
/usr/bin/time -v /opt/llama.cpp/build/bin/llama-completion -m $M -ngl 0 --fit off -c 4096 -t 12 -p "The capital of France is" -n 24 --temp 0 -no-cnv
echo SMOKE_EXIT=$?
