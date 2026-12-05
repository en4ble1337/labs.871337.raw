#!/bin/bash
# VRAM ballast calibration for experiment E (emulated smaller cards).
# start_ballast <budget_GiB>: start /opt/vram-ballast/vram-ballast so that nvidia-smi memory.free is
# budget - 0.5 GiB (+-32 MiB), i.e. what a real card of that size would leave after the driver/desktop.
# Iterates: start, read memory.free, adjust size, restart. Writes results/E-ballast.jsonl.
# Sets BALLAST_PID. stop_ballast kills it and waits until the GPU is empty again.
BALLAST_BIN=/opt/vram-ballast/vram-ballast
BALLAST_PID=
gpu_free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
stop_ballast() {
  [ -n "$BALLAST_PID" ] && kill "$BALLAST_PID" 2>/dev/null && wait "$BALLAST_PID" 2>/dev/null
  BALLAST_PID=
  for i in $(seq 1 120); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && [ "$(gpu_used_mib)" -lt 50 ] && break
    sleep 0.5
  done
}
start_ballast() {
  local budget=$1 target gib free i
  target=$(( budget * 1024 - 512 ))
  free=$(gpu_free_mib)
  gib=$(python3 -c "print(round(($free - $target - 1010) / 1024, 3))")   # ~1010 MiB = CUDA context + rounding (SETUP.md sec. 8)
  for i in 1 2 3 4 5 6; do
    $BALLAST_BIN $gib > /opt/vrambench/results/logs/E-ballast-$budget.log 2>&1 &
    BALLAST_PID=$!
    for j in $(seq 1 60); do grep -q holding /opt/vrambench/results/logs/E-ballast-$budget.log && break; sleep 0.5; done
    sleep 2
    local f=$(gpu_free_mib) u=$(gpu_used_mib)
    echo "{\"budget_gib\": $budget, \"target_free_mib\": $target, \"try\": $i, \"ballast_gib\": $gib, \"free_mib\": $f, \"used_mib\": $u, \"ballast_out\": \"$(head -1 /opt/vrambench/results/logs/E-ballast-$budget.log)\", \"time_utc\": \"$(date -u +%FT%TZ)\"}" >> /opt/vrambench/results/E-ballast.jsonl
    echo "ballast try $i: $gib GiB -> free $f MiB (target $target)"
    local d=$(( f - target ))
    if [ ${d#-} -le 32 ]; then return 0; fi
    stop_ballast
    gib=$(python3 -c "print(round($gib + ($d) / 1024, 3))")
  done
  echo "!! ballast calibration did not converge"; return 1
}
