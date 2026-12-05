#!/bin/bash
# After chain C: C7 cold-cache control, thread side check, then E at 24/16/12/8 GiB.
cd /opt/vrambench
while ! grep -q "chain C done" results/chain.txt 2>/dev/null; do sleep 20; done
bash bench/run_C7cold.sh > results/C7cold-run.txt 2>&1
bash bench/run_C6t.sh > results/C6t-run.txt 2>&1
for b in 24 16 12 8; do bash bench/run_E.sh $b > results/E$b-run.txt 2>&1; done
echo "chain E done $(date -u +%FT%TZ)" >> results/chain.txt
