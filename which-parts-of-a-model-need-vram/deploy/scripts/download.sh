#!/bin/bash
# Sequential downloads, Q4_K_M first (needed for the smoke test).
set -u
export HF_HUB_ENABLE_HF_TRANSFER=1
REPO=unsloth/Qwen4-35B-A3B-GGUF
REV=85a51187d937d87d799be9a10fa30732ee31432c
DEST=/models/qwen4-35b-a3b
HF=/opt/hfvenv/bin/hf
for pat in "UD-Q4_K_M/*" "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" "UD-Q2_K_XL/*" "UD-Q3_K_XL/*" "UD-Q6_K/*"; do
  echo "=== $(date -Is) start $pat"
  for try in 1 2 3; do
    if $HF download "$REPO" --revision "$REV" --include "$pat" --local-dir "$DEST" --format quiet; then
      echo "=== $(date -Is) done $pat"; break
    else
      echo "=== $(date -Is) FAILED $pat (try $try)"; sleep 30
    fi
  done
done
echo "=== $(date -Is) ALL DONE"
