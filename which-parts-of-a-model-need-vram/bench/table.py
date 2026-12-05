#!/usr/bin/env python3
"""Print a markdown table (median [min-max]) from a <exp>-summary.csv."""
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
def f(r, m, nd=1):
    try:
        a, b, c = (float(r[f"{m}_{k}"]) for k in ("median", "min", "max"))
    except ValueError:
        return "-"
    fmt = f"{{:.{nd}f}}"
    return f"{fmt.format(a)} [{fmt.format(b)}–{fmt.format(c)}]"
print("| Config | Prompt | TTFT s | Prefill tok/s | Decode tok/s | Peak VRAM MiB | Host RSS MiB (anon / file / shmem) | J/token | GPU util % | PCIe rx / tx MB/s | CPU cores | Disk read MB |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if r["prompt"] == "FAILED": continue
    rss = f"{float(r['rss_peak_mib_median']):.0f} ({float(r['rss_anon_peak_mib_median']):.0f} / {float(r['rss_file_peak_mib_median']):.0f} / {float(r.get('rss_shmem_peak_mib_median') or 0):.0f})"
    print(f"| {r['label']} | {r['prompt']} | {f(r,'ttft_s',3)} | {f(r,'prefill_tps',0)} | {f(r,'decode_tps',1)} | "
          f"{float(r['vram_peak_mib_median']):.0f} | {rss} | {f(r,'j_per_gen_token',2)} | {float(r['gpu_util_avg_median']):.0f} | "
          f"{float(r['pcie_rx_avg_mbs_median']):.0f} / {float(r['pcie_tx_avg_mbs_median']):.0f} | {float(r['cpu_cores_used_median']):.2f} | {f(r,'disk_read_mb',1)} |")
