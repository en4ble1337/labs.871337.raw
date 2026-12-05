#!/bin/bash
# Round 2 prep (experiments D, F, Q): build source texts and exact-length prompts.
# Run on the GPU box after the downloads in data/dl/ (see bench/prompts/SOURCE-round2.txt).
set -eu
cd /opt/vrambench
D=data/dl
S=data/src2
mkdir -p $S
strip_pg() { sed -n '/\*\*\* START OF/,/\*\*\* END OF/p' "$1" | sed '1d;$d'; }
# F sources (one per text type)
cp /opt/llama.cpp/gguf-py/gguf/gguf_writer.py $S/code.txt   # Python source, MIT
python3 -I -c "
import json,sys
out=open('$S/math.txt','w')
for l in open('$D/gsm8k/test.jsonl'):
    r=json.loads(l); out.write('Question: '+r['question']+'\nAnswer: '+r['answer']+'\n\n')"
strip_pg $D/de/pg22367.txt > $S/de.txt
strip_pg $D/zh/pg24264.txt > $S/zh.txt
# D source: all llama.cpp docs, sorted, then tool READMEs (one English technical text, same type as p4096)
( find /opt/llama.cpp/docs -name '*.md' | sort; find /opt/llama.cpp/tools -name 'README.md' | sort ) | xargs cat > $S/longdocs.txt
wc -c $S/*
# tokenizer server (CPU only, tiny context): only /tokenize and /detokenize are used
M=/models/qwen4-35b-a3b
/opt/llama.cpp/build/bin/llama-server -m $M/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf \
  --ple $M/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file -ngl 0 -c 512 --port 8099 --host 127.0.0.1 \
  > results/logs/prep2-tokenizer.log 2>&1 &
TP=$!
trap 'kill $TP 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -sf 127.0.0.1:8099/health >/dev/null && break; sleep 2; done
P=bench/prompts
for t in code math de zh; do python3 bench/make_prompts.py $S/$t.txt 4096 $P/f_$t.txt 8099; done
cp $P/p4096.txt $P/f_docs.txt
for n in 32000 64000 128000; do python3 bench/make_prompts.py $S/longdocs.txt $n $P/d_$n.txt 8099; done
sha256sum $P/f_*.txt $P/d_*.txt
