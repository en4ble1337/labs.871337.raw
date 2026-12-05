#!/bin/bash
# Wait for run_C67.sh to finish, then C1-C5, then the quality runs.
cd /opt/vrambench
while ! grep -q "C67 done" results/C67-run.txt 2>/dev/null; do sleep 20; done
bash bench/run_C.sh > results/C-run.txt 2>&1
bash bench/run_quality_CE.sh > results/quality-CE-run.txt 2>&1
echo "chain C done $(date -u +%FT%TZ)" >> results/chain.txt
