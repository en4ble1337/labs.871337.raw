#!/bin/bash
# Verify sha256 of the IQ4_NL table shards, then hardlink UD-Q2_K_XL 00002 -> UD-Q4_K_M 00002 if identical.
set -u
M=/models/qwen4-35b-a3b
A=$M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
B=$M/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf
E=$M/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
EXP=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
EXPE=da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b
echo "== $(date -Is) before"; ls -li $A $B $E
sa=$(sha256sum $A | cut -d" " -f1); echo "$sa  $A"
sb=$(sha256sum $B | cut -d" " -f1); echo "$sb  $B"
se=$(sha256sum $E | cut -d" " -f1); echo "$se  $E"
echo "expected shard2 (HF API): $EXP"; echo "expected engram IQ4_NL (HF API): $EXPE"
cmp -l $A $E | head -20 | sed 's/^/cmp shard2-vs-engram: /'; echo "cmp differing bytes: $(cmp -l $A $E | wc -l)"
if [ "$sa" = "$EXP" ] && [ "$sb" = "$EXP" ]; then
  ln -f $A $B && echo "== hardlinked $B -> $A"
  echo "after: $(sha256sum $B)"; ls -li $A $B
else
  echo "== NOT hardlinking: sha mismatch"
fi
echo "== $(date -Is) DEDUPE_DONE"
