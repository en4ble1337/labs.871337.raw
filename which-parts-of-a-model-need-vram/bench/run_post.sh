#!/bin/bash
# Added after the first pass:
# 1. quality extra: UD-Q8_K_XL core + IQ4_NL table vs the reference (same core, BF16 table)
#    = the table's own quantization error, with the core held at the reference precision.
# 2. B pass 2 in reverse order (B4..B1), to check run-to-run / order noise in pass 1.
set -u
cd /opt/vrambench
M=/models/qwen4-35b-a3b
E=$M/engram/Qwen4-35B-A3B-engram
P=/opt/llama.cpp/build/bin/llama-perplexity
F=/opt/vrambench/data/wikitext-2-raw/wiki.test.raw
REF=/opt/vrambench/data/kld-ref-UD-Q8_K_XL-BF16.bin
COMMON="-f $F -c 512 --chunks 100 -b 512 -ub 512 -t 12 --fit off -fa on -ngl 99 --seed 42"
TABLE_RAM="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"
label=Q8-IQ4_NL
cmd="$P -m $M/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf --ple $E-IQ4_NL.gguf_file $COMMON $TABLE_RAM --n-cpu-moe 14 --kl-divergence-base $REF --kl-divergence"
echo "$cmd" > results/logs/quality-$label.cmd
echo "== $label $(date -u +%FT%TZ)"
/usr/bin/time -v $cmd > results/logs/quality-$label.log 2>&1
echo "   exit=$? $(date -u +%FT%TZ)"

C=$M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
X="--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU"
for t in BF16:B4 Q8_0:B3 Q5_1:B2 IQ4_NL:B1; do
  q=${t%%:*}; l=${t##*:}
  python3 bench/vrambench.py --exp Bpass2 --label $l --model $C --ple $E-$q.gguf_file --watch $E-$q.gguf_file \
      --extra "$X" --outdir /opt/vrambench/results --no-probe
done
echo "post done $(date -u +%FT%TZ)"
