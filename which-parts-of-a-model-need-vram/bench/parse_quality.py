#!/usr/bin/env python3
"""Parse llama-perplexity logs (results/logs/quality-<label>.log) into
quality.jsonl and quality-summary.csv.

Usage: parse_quality.py <logdir> <out_dir>
"""
import csv, glob, json, os, re, sys

logdir, outdir = sys.argv[1], sys.argv[2]
PAT = {
    "ppl_final": r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)",
    "ppl_q": r"Mean PPL\(Q\)\s*:\s*([\d.]+) ±\s*([\d.]+)",
    "ppl_base": r"Mean PPL\(base\)\s*:\s*([\d.]+) ±\s*([\d.]+)",
    "ln_ppl_ratio": r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*([-\d.]+) ±\s*([\d.]+)",
    "kld_mean": r"Mean    KLD:\s*([-\d.]+) ±\s*([\d.]+)",
    "kld_max": r"Maximum KLD:\s*([-\d.]+)",
    "kld_p999": r"99\.9%   KLD:\s*([-\d.]+)",
    "kld_p99": r"99\.0%   KLD:\s*([-\d.]+)",
    "kld_median": r"Median  KLD:\s*([-\d.]+)",
    "same_top_p": r"Same top p:\s*([\d.]+) ±\s*([\d.]+) %",
    "dp_rms": r"RMS Δp\s*:\s*([\d.]+) ±\s*([\d.]+) %",
    "max_rss_kb": r"Maximum resident set size \(kbytes\): (\d+)",
    "wall": r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)",
    "exit_status": r"Exit status: (\d+)",
    "n_chunks": r"calculating perplexity over (\d+) chunks",
    "kld_chunks": r"computing over (\d+) chunks",
}
rows = []
for f in sorted(glob.glob(os.path.join(logdir, "quality-*.log"))):
    label = os.path.basename(f)[len("quality-"):-len(".log")]
    txt = open(f, errors="replace").read()
    r = dict(label=label)
    cmdf = f[:-4] + ".cmd"
    if os.path.exists(cmdf): r["cmd"] = open(cmdf).read().strip()
    for k, p in PAT.items():
        m = re.search(p, txt)
        if m:
            r[k] = m.group(1)
            if m.lastindex and m.lastindex > 1: r[k + "_err"] = m.group(2)
    bufs = re.findall(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB", txt)
    r["model_buffers_mib"] = bufs
    rows.append(r)

with open(os.path.join(outdir, "quality.jsonl"), "w") as fh:
    for r in rows: fh.write(json.dumps(r) + "\n")
cols = ["label", "ppl_final", "ppl_final_err", "ppl_q", "ppl_q_err", "ppl_base", "ln_ppl_ratio", "ln_ppl_ratio_err",
        "kld_mean", "kld_mean_err", "kld_median", "kld_p99", "kld_p999", "kld_max", "same_top_p", "same_top_p_err",
        "dp_rms", "max_rss_kb", "wall", "exit_status"]
with open(os.path.join(outdir, "quality-summary.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(cols)
    for r in rows: w.writerow([r.get(c, "") for c in cols])
print(f"parsed {len(rows)} logs")
