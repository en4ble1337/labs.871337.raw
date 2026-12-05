#!/bin/bash
# Experiment A extra (added after A1 showed the IQ4_NL table cannot be read on the GPU):
# does a table type that HAS a CUDA get_rows kernel run fast from VRAM?
# Core UD-Q2_K_XL (smallest core that leaves room) + engram Q5_1 table.
# A1b = table in VRAM, A2b = table in RAM (same flags as A2).
set -u
cd /opt/vrambench
M=/models/qwen4-35b-a3b
C=$M/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf
T=$M/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
B="python3 bench/vrambench.py --exp A --model $C --ple $T --watch $T --outdir /opt/vrambench/results"
$B --label A1b --extra "--lazy-mode off -ot per_layer_token_embd=CUDA0"
$B --label A2b --extra "--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"
echo "A extra done $(date -u +%FT%TZ)"
