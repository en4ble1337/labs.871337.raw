#!/bin/bash
# Experiment A: placement of the n-gram table only (core + table precision fixed).
# Core UD-Q3_K_XL on the GPU (-ngl 99), table = engram IQ4_NL via --ple.
# Run on the GPU box: nohup bash bench/run_A.sh > results/A-run.txt 2>&1 &
set -u
cd /opt/vrambench
M=/models/qwen4-35b-a3b
C=$M/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
T=$M/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
B="python3 bench/vrambench.py --exp A --model $C --ple $T --watch $T --outdir /opt/vrambench/results"

$B --label A1  --extra "--lazy-mode off -ot per_layer_token_embd=CUDA0"                     # table in VRAM
$B --label A2  --extra "--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"      # table in RAM (private copy)
$B --label A2m --extra "--lazy-mode off -ot per_layer_token_embd=CPU"                       # table in RAM via mmap (CPU_Mapped)
$B --label A3  --extra "--lazy-mode on"                                                     # table on SSD, page cache warm
$B --label A3r --extra "--lazy-mode on" --restart-per-run                                   # control for A4: restart, no eviction
$B --label A4  --extra "--lazy-mode on" --restart-per-run --evict $T                        # table on SSD, cold (vmtouch -e before each run)
echo "A done $(date -u +%FT%TZ)"
