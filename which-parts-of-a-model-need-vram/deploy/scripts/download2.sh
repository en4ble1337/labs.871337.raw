#!/bin/bash
# Revised plan (coordinator update): engram/ folder in full, core shards (00001) only for other quants.
# Waits for the still-running UD-Q2_K_XL download (started by download.sh) to finish first.
set -u
REPO=unsloth/Qwen4-35B-A3B-GGUF
REV=85a51187d937d87d799be9a10fa30732ee31432c
DEST=/models/qwen4-35b-a3b
HF=/opt/hfvenv/bin/hf
MINFREE_GB=40
while pgrep -f "hf download .*UD-Q2_K_XL" >/dev/null; do sleep 10; done
echo "=== $(date -Is) UD-Q2_K_XL hf process finished"
# priority order; sizes in bytes from HF API
items=(
 "engram/*IQ4_NL* 11520258240"
 "engram/*Q8_0* 21760487616"
 "engram/*Q5_1* 15360344256"
 "engram/*BF16* 40960917696"
 "engram/README.md 6000"
 "engram/set_split.py 1000"
 "UD-Q3_K_XL/*-00001-of-00002.gguf 19360743520"
 "UD-Q6_K/*-00001-of-00002.gguf 29186981984"
 "UD-Q5_K_M/*-00001-of-00002.gguf 27017822816"
 "UD-Q2_K_XL/*-00001-of-00002.gguf 16161538144"
 "UD-Q8_K_XL/*-00001-of-00002.gguf 40530169952"
)
for it in "${items[@]}"; do
  pat=${it% *}; sz=${it##* }
  free=$(df -B1 --output=avail / | tail -1)
  if (( free - sz < MINFREE_GB*1000000000 )); then
    echo "=== $(date -Is) SKIP $pat (free=$free need=$sz, would drop below ${MINFREE_GB} GB)"; continue
  fi
  echo "=== $(date -Is) start $pat"
  ok=0
  for try in 1 2 3; do
    if $HF download "$REPO" --revision "$REV" --include "$pat" --local-dir "$DEST" --format quiet; then
      echo "=== $(date -Is) done $pat"; ok=1; break
    else
      echo "=== $(date -Is) FAILED $pat (try $try)"; sleep 30
    fi
  done
done
echo "=== $(date -Is) ALL DONE"
