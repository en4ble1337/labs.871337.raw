#!/bin/bash
# Extra core shards (00001 only) for small-card tests. Runs after download2.sh finishes.
set -u
REPO=unsloth/Qwen4-35B-A3B-GGUF
REV=85a51187d937d87d799be9a10fa30732ee31432c
DEST=/models/qwen4-35b-a3b
HF=/opt/hfvenv/bin/hf
MINFREE_GB=40
while pgrep -f /opt/setup/download2.sh >/dev/null; do sleep 15; done
echo "=== $(date -Is) download2.sh finished"
items=(
 "UD-IQ1_S/*-00001-of-00002.gguf 9752076384"
 "UD-IQ2_XXS/*-00001-of-00002.gguf 11876524128"
 "UD-IQ2_M/*-00001-of-00002.gguf 15092736096"
 "UD-IQ3_XXS/*-00001-of-00002.gguf 17214963808"
 "UD-IQ4_XS/*-00001-of-00002.gguf 20516282464"
 "UD-Q4_K_XL/*-00001-of-00002.gguf 24719106144"
 "UD-IQ1_M/*-00001-of-00002.gguf 10825818208"
 "UD-Q5_K_XL/*-00001-of-00002.gguf 27838636640"
 "UD-Q6_K_XL/*-00001-of-00002.gguf 30450999392"
)
for it in "${items[@]}"; do
  pat=${it% *}; sz=${it##* }
  free=$(df -B1 --output=avail / | tail -1)
  if (( free - sz < MINFREE_GB*1000000000 )); then
    echo "=== $(date -Is) SKIP $pat (free=$free need=$sz, would drop below ${MINFREE_GB} GB)"; continue
  fi
  echo "=== $(date -Is) start $pat (free=$free)"
  for try in 1 2 3; do
    if $HF download "$REPO" --revision "$REV" --include "$pat" --local-dir "$DEST" --format quiet; then
      echo "=== $(date -Is) done $pat"; break
    else
      echo "=== $(date -Is) FAILED $pat (try $try)"; sleep 30
    fi
  done
done
echo "=== $(date -Is) ALL DONE"
