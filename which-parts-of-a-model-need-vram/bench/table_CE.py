#!/usr/bin/env python3
"""Markdown tables for EXPERIMENT-C.md / EXPERIMENT-E.md, straight from the raw jsonl files.

Values: median [min-max] over the measured runs (pooled over all given exps for the same label+prompt).
Median gap = median inter-token gap of each run (streaming timestamps), then the median over runs:
it ignores the rare long stalls that pull the mean decode tok/s down.
VRAM: server's own peak (memory.used peak minus memory.used before start; ballast subtracted in E).

Usage: table_CE.py <raw dir> <exp>[,<exp2>...] [label-regex]
"""
import json, os, re, statistics, sys

raw, exps = sys.argv[1], sys.argv[2].split(",")
rx = re.compile(sys.argv[3]) if len(sys.argv) > 3 else None
recs, toks, before = {}, {}, {}
for e in exps:
    for l in open(os.path.join(raw, f"{e}.jsonl")):
        r = json.loads(l)
        if rx and not rx.search(r["label"]): continue
        if r.get("status") != "ok":
            recs.setdefault((r["label"], "FAILED"), []).append(r); continue
        recs.setdefault((r["label"], r["prompt"]), []).append(r)
    p = os.path.join(raw, f"{e}-tokens.jsonl")
    if os.path.exists(p):
        for l in open(p):
            t = json.loads(l)
            if t["gaps_ms"]: toks.setdefault((t["label"], t["prompt"]), []).append(statistics.median(t["gaps_ms"]))
    p = os.path.join(raw, f"{e}-placement.jsonl")
    if os.path.exists(p):
        for l in open(p):
            t = json.loads(l)
            if t.get("allow_apps"): before[t["label"]] = t.get("gpu_used_before_mib") or 0


def f(v, nd):
    v = [x for x in v if x is not None]
    if not v: return "-"
    fm = f"{{:.{nd}f}}"
    return f"{fm.format(statistics.median(v))} [{fm.format(min(v))}–{fm.format(max(v))}]"


def m(v, nd=0):
    v = [x for x in v if x is not None]
    return f"{statistics.median(v):.{nd}f}" if v else "-"


print("| Config | Prompt | Runs | TTFT s | Prefill tok/s | Decode tok/s | Median gap ms | VRAM MiB | Host RSS MiB | J/token | PCIe rx MB/s | CPU cores |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for (lab, p), rs in recs.items():
    if p == "FAILED":
        print(f"| {lab} | FAILED | 0 | {rs[0].get('error', '')[:80]} | | | | | | | | |"); continue
    ub = before.get(lab, 0)
    print(f"| {lab} | {p} | {len(rs)} | {f([r['ttft_s'] for r in rs], 3)} | {f([r['prefill_tps'] for r in rs], 0)} | "
          f"{f([r['decode_tps'] for r in rs], 1)} | {m(toks.get((lab, p), []), 2)} | "
          f"{m([r['vram_peak_mib'] - ub for r in rs])} | {m([r['rss_peak_kb'] / 1024 for r in rs])} | "
          f"{m([r.get('j_per_gen_token') for r in rs], 2)} | {m([(r.get('pcie_rx_mbs') or {}).get('avg') for r in rs])} | "
          f"{m([r['cpu_cores_used'] for r in rs], 1)} |")
