#!/bin/bash
# Experiment D: long context on small cards. Q4_K_M core, IQ4_NL table in RAM.
# Prompts: d_32000 / d_64000 / d_128000 = llama.cpp docs + tool READMEs (same kind of text as p4096),
# exact token counts. Context -c 32768 / 65536 / 131072 (prompt + 256 generated tokens fit).
# Labels (exp D):
#   D-gpu-c<ctx>          uncapped, everything on the GPU (reference)
#   D<B>-cache-c<ctx>     budget B GiB, all experts in RAM + the largest --moe-cache-mib that fits at this context
#   D<B>-n40-c<ctx>       only if no cache fits: all experts in RAM, no cache
# Fit tries (incl. failures) go to results/D-fit.jsonl. 8K baselines are E12/E8 (p4096, -c 8192).
set -u
cd /opt/vrambench
. bench/lib_fit.sh
. bench/ballast.sh
EXP=D
M=/models/qwen4-35b-a3b
T=$M/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
C=$M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
X="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"
H() { python3 bench/vrambench.py --exp $EXP --ple $T --model $C --outdir /opt/vrambench/results "$@"; }
runs() { [ $1 = 131072 ] && echo 2 || echo 3; }
ok_runs() { python3 -c "import json; print(sum(1 for l in open('results/D.jsonl') if json.loads(l).get('label')=='$1' and json.loads(l).get('status')=='ok'))" 2>/dev/null || echo 0; }
P() { case $1 in 32768) echo d_32000;; 65536) echo d_64000;; 131072) echo d_128000;; esac; }
trap 'stop_ballast' EXIT
echo "== D start $(date -u +%FT%TZ)"

for c in 32768 65536 131072; do
  H --label D-gpu-c$c --extra "$X -c $c" --prompts $(P $c) --runs $(runs $c)
done

for B in 12 8; do
  start_ballast $B || exit 1
  N="budget $B GiB, ballast $(tail -1 results/E-ballast.jsonl)"
  for c in 32768 65536 131072; do
    out=$(max_cache D D$B-cache-c$c $C $T "$X --n-cpu-moe 40 -c $c" 1); echo "$out"
    MC=$(echo "$out" | sed -n 's/^MAX_CACHE=//p' | tail -1)
    echo "D$B c=$c: max cache $MC MiB"
    if [ "$MC" -gt 0 ]; then
      # a config can pass the fit probe and still run out of memory later (C5): then retry with 512 MiB less
      for k in 1 2 3; do
        H --label D$B-cache-c$c-m$MC --extra "$X --n-cpu-moe 40 --moe-cache-mib $MC -c $c" --prompts $(P $c) \
          --runs $(runs $c) --allow-apps 1 --note "$N"
        [ "$(ok_runs D$B-cache-c$c-m$MC)" -ge $(runs $c) ] && break
        echo "!! D$B-cache-c$c-m$MC did not complete; cache -512"; MC=$((MC - 512)); [ $MC -le 0 ] && break
      done
    elif fit D D$B-n40-c$c $C $T "$X --n-cpu-moe 40 -c $c" 1; then
      H --label D$B-n40-c$c --extra "$X --n-cpu-moe 40 -c $c" --prompts $(P $c) --runs $(runs $c) --allow-apps 1 --note "$N"
    else
      echo "D$B c=$c: does not fit even with all experts in RAM and no cache"
    fi
  done
  stop_ballast
done
echo "== D done $(date -u +%FT%TZ)"
