#!/bin/bash
# Round 2 chain: F (text types), D (long context), Q (scored tasks). Run on the GPU box:
#   nohup bash bench/run_round2.sh > results/round2-run.txt 2>&1 &
cd /opt/vrambench
bash bench/run_F.sh
bash bench/run_D.sh
bash bench/run_Q.sh
echo "== round 2 done $(date -u +%FT%TZ)"
