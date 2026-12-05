#!/usr/bin/env python3
"""Markdown table from results/raw/quality_vs_speed.csv for rows whose config_id matches a regex.
Usage: qvs_table.py <quality_vs_speed.csv> <regex>"""
import csv, re, sys
rx = re.compile(sys.argv[2])
print("| Config | Core | Table | N in RAM | Cache MiB | VRAM MiB (server) | Host RSS MiB | Decode p512 | Decode p4096 | TTFT p4096 s | Mean KLD | Same top % |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in csv.DictReader(open(sys.argv[1])):
    if not rx.search(r["config_id"]): continue
    k = f"{float(r['kld_mean']):.4f}" if r["kld_mean"] else "not measured"
    st = f"{float(r['same_top_pct']):.2f}" if r["same_top_pct"] else "-"
    v = f"{float(r['vram_peak_mib']):.0f}" if r["vram_peak_mib"] else "-"
    print(f"| {r['config_id']} | {r['core_quant']} | {r['table_quant']} | {r['n_cpu_moe']} | {r['moe_cache_mib']} | {v} | "
          f"{r['host_rss_mib']} | {r['decode_tps_p512']} | {r['decode_tps_p4096']} | {r['ttft_s_p4096']} | {k} | {st} |")
