#!/bin/bash
# Optional E check: the 12 GiB budget E-b placement (UD-Q4_K_M core, experts of the first N layers in RAM,
# IQ4_NL table in RAM) on ik_llama.cpp instead of mainline, to see if its CPU MoE path is faster.
# ik has no --ple; it has --ngram-file (alias --ple-file), so no set_split.py copy is needed if that loads.
# ik has no --load-mode; -nmm (no mmap) gives the private-copy equivalent of --load-mode none.
# ik's server does not reuse a port that still has TIME_WAIT sockets ("couldn't bind to server socket"), which
# broke the first attempt right after the mainline runs on 8090. So: port 8091, wait until no socket uses it
# before each start, and no -v probe start inside the harness (--no-probe).
# Usage: bash bench/run_Eik.sh <N from mainline E12 E-b>
set -u
cd /opt/vrambench
. bench/lib_fit.sh
. bench/ballast.sh
N=$1; BUD=12; EXP=Eik
IK=/opt/ik_llama.cpp/build/bin/llama-server
M=/models/qwen4-35b-a3b
C=$M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
T=$M/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
BASE="-ngl 99 -fa on -np 1 -c 8192 -t 12 --no-warmup -s 42 -cram 0 --spec-type none --host 127.0.0.1 --port 8091"
export VRAMBENCH_PORT=8091
waitport() { while ss -tan | grep -q ":8091 "; do sleep 2; done; }
# Attempt 2 with --ngram-file failed: ik auto-loads the core's own shard 00002 (the IQ4_NL table, same tensor
# data as engram IQ4_NL, sha256 differs only in 3 split-numbering header bytes) and then refuses the duplicate
# ("tensor 'per_layer_token_embd.weight' is in both the model and the n-gram file"). So: no --ngram-file, the
# table comes from UD-Q4_K_M/...-00002-of-00002.gguf. T is kept only for the record.
X="-nmm -ot per_layer_token_embd=CPU"
ikfit() { waitport; python3 bench/fitprobe.py --exp $EXP --label "$1" --model $C --extra "$2" --allow-apps 1 --server $IK --base-args "$BASE"; }
trap 'stop_ballast' EXIT
start_ballast $BUD || exit 1
NI=$N
if ! ikfit ik-n$(printf %02d $N) "$X -ncmoe $N"; then
  NI=none
  for n in $((N+1)) $((N+2)) $((N+4)) $((N+6)) 40; do
    [ $n -gt 40 ] && continue
    if ikfit ik-n$(printf %02d $n) "$X -ncmoe $n"; then NI=$n; break; fi
  done
fi
echo "ik N: $NI"
[ "$NI" = none ] && exit 0
waitport
python3 bench/vrambench.py --no-probe --exp $EXP --label ik-n$(printf %02d $NI) --model $C --server $IK --base-args "$BASE" \
    --extra "$X -ncmoe $NI" --allow-apps 1 --note "ik_llama.cpp, budget 12 GiB, ballast $(tail -1 results/E-ballast.jsonl)" \
    --outdir /opt/vrambench/results
echo "Eik done $(date -u +%FT%TZ)"
