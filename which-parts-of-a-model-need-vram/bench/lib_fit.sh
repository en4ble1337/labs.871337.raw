#!/bin/bash
# Helpers for fit searches (sourced by run_C.sh / run_E.sh).
# fit <exp> <label> <core> <table> <extra> [allow_apps] -> exit 0 if it fits (see fitprobe.py)
fit() {
  python3 bench/fitprobe.py --exp "$1" --label "$2" --model "$3" --ple "$4" --extra "$5" \
      --allow-apps "${6:-0}" --outdir /opt/vrambench/results
}
# min_ncmoe <exp> <prefix> <core> <table> <extra> <lo> <hi> [allow_apps]
# Binary search for the smallest --n-cpu-moe N in [lo,hi] that fits (assumes "fits" is monotone in N
# and that hi fits). Prints the result as the last line "MIN_N=<n>".
min_ncmoe() {
  local exp=$1 pre=$2 core=$3 table=$4 extra=$5 lo=$6 hi=$7 apps=${8:-0} mid
  while [ "$lo" -lt "$hi" ]; do
    mid=$(( (lo + hi) / 2 ))
    if fit "$exp" "$pre-n$(printf %02d $mid)" "$core" "$table" "$extra --n-cpu-moe $mid" "$apps"; then hi=$mid; else lo=$((mid + 1)); fi
  done
  echo "MIN_N=$lo"
}
# max_cache <exp> <prefix> <core> <table> <extra> [allow_apps]
# Binary search (512 MiB steps, 512..16384) for the largest --moe-cache-mib that fits. Prints "MAX_CACHE=<MiB>"
# (0 = not even 512 MiB fits).
max_cache() {
  local exp=$1 pre=$2 core=$3 table=$4 extra=$5 apps=${6:-0} lo=0 hi=32 mid
  while [ "$lo" -lt "$hi" ]; do
    mid=$(( (lo + hi + 1) / 2 ))
    if fit "$exp" "$pre-m$(( mid * 512 ))" "$core" "$table" "$extra --moe-cache-mib $(( mid * 512 ))" "$apps"; then lo=$mid; else hi=$((mid - 1)); fi
  done
  echo "MAX_CACHE=$(( lo * 512 ))"
}
