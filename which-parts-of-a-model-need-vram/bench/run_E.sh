#!/bin/bash
# Experiment E: emulated smaller cards (VRAM capped with the ballast). Table IQ4_NL in RAM for all configs.
# Usage (on the GPU box): bash bench/run_E.sh <budget_GiB>
#   E-a: largest core that fits fully on the GPU (-c 8192)          -> exp E<budget>, label Ea-<quant>
#   E-b: UD-Q4_K_M core, minimal --n-cpu-moe N                       -> label Eb-n<N>
#   E-c: E-b plus the largest --moe-cache-mib that still fits        -> label Ec-n<N>-m<MiB> (+ -cold)
#   E-c2: all experts in RAM (N=40) + the largest cache that fits    -> label Ec2-n40-m<MiB> (+ -cold)
#   E-d: UD-Q6_K core, minimal N (24 and 16 GiB only)                 -> label Ed-n<N>
# Fit tries (incl. failures) go to results/E<budget>-fit.jsonl, ballast calibration to results/E-ballast.jsonl.
set -u
cd /opt/vrambench
. bench/lib_fit.sh
. bench/ballast.sh
BUD=$1
EXP=E$BUD
M=/models/qwen4-35b-a3b
T=$M/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
X="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"
core() { echo $M/UD-$1/Qwen4-35B-A3B-UD-$1-00001-of-00002.gguf; }
H() { python3 bench/vrambench.py --exp $EXP --ple $T --outdir /opt/vrambench/results --allow-apps 1 \
        --note "budget ${BUD} GiB, ballast $(tail -1 results/E-ballast.jsonl)" "$@"; }
# ok_runs <label>: number of status=ok records for this label (6 = all p512 + p4096 runs worked)
ok_runs() { python3 -c "import json,sys; print(sum(1 for l in open('results/$EXP.jsonl') if json.loads(l).get('label')=='$1' and json.loads(l).get('status')=='ok'))" 2>/dev/null || echo 0; }
# Hn <label-prefix> <core> <extra-without-ncmoe> <N>: run the harness at N; if the server dies during the
# runs (C5 showed a config can pass the fit probe and still OOM later, in CUDA graph launch), retry N+1 (up to +3).
Hn() {
  local pre=$1 cq=$2 ex=$3 n=$4 k
  for k in 0 1 2 3; do
    [ $((n + k)) -gt 40 ] && return 1
    H --label $pre-n$(printf %02d $((n + k))) --model $(core $cq) --extra "$ex --n-cpu-moe $((n + k))"
    [ "$(ok_runs $pre-n$(printf %02d $((n + k))))" -ge 6 ] && { echo "$pre works at N=$((n + k))"; LASTN=$((n + k)); return 0; }
    echo "!! $pre-n$((n + k)) did not complete all runs, trying N+1"
  done
  return 1
}
trap 'stop_ballast' EXIT
echo "== $EXP start $(date -u +%FT%TZ)"
start_ballast $BUD || exit 1
echo "free before E-a: $(gpu_free_mib) MiB"

# E-a: biggest core that fits fully (try every candidate not larger than ~budget, largest first)
EA=none
for q in Q4_K_M IQ4_XS Q3_K_XL IQ3_XXS Q2_K_XL IQ2_M IQ2_XXS IQ1_M IQ1_S; do
  sz=$(stat -c %s $(core $q))
  [ $sz -gt $(( (BUD * 1024 + 2048) * 1048576 )) ] && continue   # file > budget + 2 GiB: cannot fit, skip
  if fit $EXP Ea-$q $(core $q) $T "$X" 1; then
    H --label Ea-$q --model $(core $q) --extra "$X"
    if [ "$(ok_runs Ea-$q)" -ge 6 ]; then EA=$q; break; fi
    echo "!! Ea-$q passed the fit probe but did not complete all runs; trying the next smaller core"
  fi
done
echo "E-a result: $EA"

# E-b: Q4_K_M with minimal N
out=$(min_ncmoe $EXP Eb $(core Q4_K_M) $T "$X" 0 40 1); echo "$out"; NB=$(echo "$out" | sed -n 's/^MIN_N=//p' | tail -1)
echo "E-b minimal N: $NB"
if [ "$NB" = 0 ] && [ "$EA" = Q4_K_M ]; then
  echo "E-b n=0 is the same config as E-a (Q4_K_M fully on the GPU): not run again"
else
  Hn Eb Q4_K_M "$X" $NB && NB=$LASTN
fi

# E-c: E-b + the largest --moe-cache-mib that still fits at the same N (C7: bigger cache = faster).
# E-c2 (added): all experts in RAM (N=40) + the largest cache that fits, i.e. spend the VRAM on the cache
# instead of on whole expert layers. Both also run with a cold cache (server restarted before each run).
if [ "$NB" -gt 0 ]; then
  out=$(max_cache $EXP Ec-n$(printf %02d $NB) $(core Q4_K_M) $T "$X --n-cpu-moe $NB" 1); echo "$out"
  MC=$(echo "$out" | sed -n 's/^MAX_CACHE=//p' | tail -1)
  echo "E-c cache at N=$NB: $MC"
  if [ "$MC" -gt 0 ]; then
    for k in 1 2 3; do
      H --label Ec-n$(printf %02d $NB)-m$MC --model $(core Q4_K_M) --extra "$X --n-cpu-moe $NB --moe-cache-mib $MC"
      [ "$(ok_runs Ec-n$(printf %02d $NB)-m$MC)" -ge 6 ] && break
      echo "!! Ec-n$NB-m$MC did not complete all runs; cache -512"; MC=$((MC - 512)); [ $MC -le 0 ] && break
    done
    H --label Ec-n$(printf %02d $NB)-m$MC-cold --model $(core Q4_K_M) --extra "$X --n-cpu-moe $NB --moe-cache-mib $MC" --restart-per-run --no-probe
  fi
  out=$(max_cache $EXP Ec2-n40 $(core Q4_K_M) $T "$X --n-cpu-moe 40" 1); echo "$out"
  MC2=$(echo "$out" | sed -n 's/^MAX_CACHE=//p' | tail -1)
  echo "E-c2 cache at N=40: $MC2"
  if [ "$MC2" -gt 0 ]; then
    for k in 1 2 3; do
      H --label Ec2-n40-m$MC2 --model $(core Q4_K_M) --extra "$X --n-cpu-moe 40 --moe-cache-mib $MC2"
      [ "$(ok_runs Ec2-n40-m$MC2)" -ge 6 ] && break
      echo "!! Ec2-n40-m$MC2 did not complete all runs; cache -512"; MC2=$((MC2 - 512)); [ $MC2 -le 0 ] && break
    done
    H --label Ec2-n40-m$MC2-cold --model $(core Q4_K_M) --extra "$X --n-cpu-moe 40 --moe-cache-mib $MC2" --restart-per-run --no-probe
  fi
fi

# E-d: Q6_K with minimal N (24 and 16 only)
if [ "$BUD" -ge 16 ]; then
  out=$(min_ncmoe $EXP Ed $(core Q6_K) $T "$X" 0 40 1); echo "$out"; ND=$(echo "$out" | sed -n 's/^MIN_N=//p' | tail -1)
  echo "E-d minimal N: $ND"
  Hn Ed Q6_K "$X" $ND
fi
echo "free at end: $(gpu_free_mib) MiB"
echo "== $EXP done $(date -u +%FT%TZ)"
