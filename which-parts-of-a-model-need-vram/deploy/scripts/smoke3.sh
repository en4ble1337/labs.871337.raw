#!/bin/bash
# --ple check: Q4_K_M core + engram IQ4_NL .gguf_file (unmodified, no set_split.py), full GPU offload, table on CPU.
M=/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
T=/models/qwen4-35b-a3b/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
set -x
/opt/llama.cpp/build/bin/llama-completion -m $M --ple $T -ngl 99 -ot per_layer_token_embd=CPU --fit off -c 4096 -t 12 -p "The capital of France is" -n 16 --temp 0 -no-cnv -v
echo SMOKE_EXIT=$?
