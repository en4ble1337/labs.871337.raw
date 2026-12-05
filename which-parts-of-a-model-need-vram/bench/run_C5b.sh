#!/bin/bash
# Added after C5: n=7 passed the fit probe (start + p4096 + 16 tokens, peak 32,105 of 32,110 MiB free) but
# the measured server then died with "CUDA error: out of memory" in ggml_cuda_graph_launch_chunk during
# the first measured p512 request. So the smallest N that really works is checked here: n=8.
set -u
cd /opt/vrambench
M=/models/qwen4-35b-a3b
python3 bench/vrambench.py --exp C --label C5-n08 --model $M/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
    --ple $M/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file --outdir /opt/vrambench/results \
    --extra "--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU --n-cpu-moe 8"
echo "C5b done $(date -u +%FT%TZ)"
