#!/bin/bash
cd /opt/vrambench
bash bench/run_A_extra.sh > results/A-extra-run.txt 2>&1
bash bench/evidence_A1_sched.sh > results/A1-sched-run.txt 2>&1
bash bench/run_B.sh > results/B-run.txt 2>&1
bash bench/run_quality.sh > results/quality-run.txt 2>&1
echo "chain done $(date -u +%FT%TZ)" >> results/chain.txt
