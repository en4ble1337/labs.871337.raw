#!/usr/bin/env python3
"""Summarize results/raw/<exp>.jsonl into results/raw/<exp>-summary.csv.

One row per (label, prompt): median, min, max over the measured runs.
Usage: summarize.py <exp.jsonl> [<out.csv>]
"""
import csv, json, statistics, sys

src = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else src.replace(".jsonl", "-summary.csv")

METRICS = [
    ("ttft_s", lambda r: r["ttft_s"]),
    ("prefill_tps", lambda r: r["prefill_tps"]),
    ("decode_tps", lambda r: r["decode_tps"]),
    ("vram_peak_mib", lambda r: r["vram_peak_mib"]),
    ("rss_peak_mib", lambda r: r["rss_peak_kb"] / 1024 if r.get("rss_peak_kb") else None),
    ("rss_anon_peak_mib", lambda r: r["rss_anon_peak_kb"] / 1024 if r.get("rss_anon_peak_kb") else None),
    ("rss_file_peak_mib", lambda r: r["rss_file_peak_kb"] / 1024 if r.get("rss_file_peak_kb") else None),
    ("rss_shmem_peak_mib", lambda r: r["rss_shmem_peak_kb"] / 1024 if r.get("rss_shmem_peak_kb") is not None else None),
    ("power_avg_w", lambda r: (r.get("power_w") or {}).get("avg")),
    ("j_per_gen_token", lambda r: r.get("j_per_gen_token")),
    ("j_per_token_decode", lambda r: r.get("j_per_token_decode")),
    ("gpu_util_avg", lambda r: (r.get("gpu_util") or {}).get("avg")),
    ("pcie_rx_avg_mbs", lambda r: (r.get("pcie_rx_mbs") or {}).get("avg")),
    ("pcie_tx_avg_mbs", lambda r: (r.get("pcie_tx_mbs") or {}).get("avg")),
    ("cpu_cores_used", lambda r: r.get("cpu_cores_used")),
    ("majflt_proc", lambda r: r.get("majflt_proc")),
    ("pgmajfault_sys", lambda r: r.get("pgmajfault_sys")),
    ("proc_read_mb", lambda r: r.get("proc_read_mb")),
    ("disk_read_mb", lambda r: r.get("disk_read_mb")),
    ("table_resident_pct_before", lambda r: next(iter([v.get("pct") for k, v in (r.get("residency_before") or {}).items()
                                                        if "engram" in k or "00002" in k]), None)),
]

rows = [json.loads(l) for l in open(src) if l.strip()]
groups = {}
for r in rows:
    if r.get("status") != "ok":
        continue
    groups.setdefault((r["label"], r["prompt"]), []).append(r)

fail = [r for r in rows if r.get("status") != "ok"]
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    hdr = ["label", "prompt", "runs", "prompt_tokens", "gen_tokens", "output_sha_set"]
    for m, _ in METRICS:
        hdr += [f"{m}_median", f"{m}_min", f"{m}_max"]
    w.writerow(hdr)
    for (label, prompt), rs in groups.items():
        row = [label, prompt, len(rs), rs[0]["prompt_tokens"], rs[0]["gen_tokens"],
               "|".join(sorted(set(r["output_sha"] for r in rs)))]
        for m, f in METRICS:
            v = [f(r) for r in rs]
            v = [x for x in v if x is not None]
            if v:
                row += [round(statistics.median(v), 3), round(min(v), 3), round(max(v), 3)]
            else:
                row += ["", "", ""]
        w.writerow(row)
    for r in fail:
        w.writerow([r.get("label"), "FAILED", 0, "", "", r.get("error", "")[:200]])
print(f"wrote {out}: {len(groups)} groups, {len(fail)} failures")
