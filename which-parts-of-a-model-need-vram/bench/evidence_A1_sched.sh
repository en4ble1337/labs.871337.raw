#!/bin/bash
# Evidence for A1: where does the scheduler run the table lookup when the IQ4_NL
# table sits in VRAM? GGML_SCHED_DEBUG=2 prints the graph splits per backend.
set -u
M=/models/qwen4-35b-a3b
C=$M/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
T=$M/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
GGML_SCHED_DEBUG=2 /opt/llama.cpp/build/bin/llama-completion -m $C --ple $T -ngl 99 --fit off -fa on -c 512 -t 12 \
  --lazy-mode off -ot per_layer_token_embd=CUDA0 -p "The capital of France is" -n 2 --temp 0 -no-cnv -v \
  > /opt/vrambench/results/logs/A1-sched-debug.log 2>&1
echo "exit=$?"
grep -nE "per_layer_token_embd|SPLIT|split #|CPU|CUDA_Host" /opt/vrambench/results/logs/A1-sched-debug.log | head -60
