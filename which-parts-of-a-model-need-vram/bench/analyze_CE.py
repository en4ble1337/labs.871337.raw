#!/usr/bin/env python3
"""Analysis for experiments C and E (runs on the pulled results/raw files, stdlib only).

Writes into results/raw/:
  <exp>-gaps.csv        per (label, prompt): median / p90 / max inter-token gap (ms) and stall count,
                        from <exp>-tokens.jsonl (stalls = gaps > 3x the run's median gap)
  C6-pooled.csv         C6 + C6pass2 pooled (6 runs per point) + the linear fits printed to stdout
  quality_vs_speed.csv  one row per config across A-E (chart input)

VRAM in E: nvidia-smi memory.used counts the whole GPU, ballast included. The CSV column vram_peak_mib is
the server's own share: peak memory.used minus memory.used right before the server started
(placement record gpu_used_before_mib). For A-C nothing else was on the GPU, so it is the plain peak.

Usage: analyze_CE.py <results/raw dir>
"""
import csv, glob, json, os, re, statistics, sys

RAW = sys.argv[1] if len(sys.argv) > 1 else "results/raw"


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def linfit(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys)); ss_tot = sum((y - my) ** 2 for y in ys)
    return a, b, 1 - ss_res / ss_tot if ss_tot else 1.0


# ------------------------------------------------------------ gaps
def gap_rows(exp):
    rows = load(os.path.join(RAW, f"{exp}-tokens.jsonl"))
    g = {}
    for r in rows:
        gaps = r["gaps_ms"]
        if not gaps: continue
        s = sorted(gaps); m = statistics.median(s)
        g.setdefault((r["label"], r["prompt"]), []).append(dict(
            med=m, p90=s[int(len(s) * 0.9)], max=s[-1], stalls=sum(x > 3 * m for x in s),
            stall_ms=sum(x - m for x in s if x > 3 * m), ttft_ms=r.get("ttft_ms")))
    return g


def write_gaps(exp):
    g = gap_rows(exp)
    if not g: return g
    with open(os.path.join(RAW, f"{exp}-gaps.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "prompt", "runs", "median_gap_ms_median", "median_gap_ms_min", "median_gap_ms_max",
                    "p90_gap_ms_median", "max_gap_ms_max", "stalls_per_run", "stall_ms_per_run"])
        for (l, p), rs in g.items():
            mg = [r["med"] for r in rs]
            w.writerow([l, p, len(rs), round(statistics.median(mg), 3), round(min(mg), 3), round(max(mg), 3),
                        round(statistics.median([r["p90"] for r in rs]), 3), round(max(r["max"] for r in rs), 1),
                        "|".join(str(r["stalls"]) for r in rs), "|".join(str(round(r["stall_ms"])) for r in rs)])
    return g


# ------------------------------------------------------------ helpers on run records
def parse_cmd(cmd):
    d = {}
    m = re.search(r"-m (\S+)", cmd); d["core"] = re.sub(r".*/(UD-[^/]+)/.*", r"\1", m.group(1)) if m else ""
    m = re.search(r"--ple (\S+)", cmd); d["table"] = re.sub(r".*engram-(\S+)\.gguf_file", r"\1", m.group(1)) if m else ""
    # ik_llama.cpp: no --ple; it loads the table from the core's own 00002 shard (IQ4_NL). KLD not measured on ik.
    if not m and "ik_llama" in cmd: d["table"] = "IQ4_NL(core shard, ik)"
    ns = re.findall(r"(?:--n-cpu-moe|-ncmoe) (\d+)", cmd); d["n_cpu_moe"] = int(ns[-1]) if ns else 0
    cs = re.findall(r"--moe-cache-mib (\d+)", cmd); d["moe_cache_mib"] = int(cs[-1]) if cs else 0
    ts = re.findall(r"-ot per_layer_token_embd=(\S+)", cmd); d["table_place"] = ts[-1] if ts else ""
    if "--lazy-mode on" in cmd: d["table_place"] = "SSD(lazy)"
    elif d["table_place"] == "CPU": d["table_place"] = "RAM"
    elif d["table_place"] == "CUDA0": d["table_place"] = "VRAM"
    th = re.findall(r"(?:^| )-t (\d+)", cmd); d["threads"] = int(th[-1]) if th else None
    return d


def group(exps):
    g = {}
    for e in exps:
        for r in load(os.path.join(RAW, f"{e}.jsonl")):
            if r.get("status") != "ok": continue
            g.setdefault((r["label"], r["prompt"]), []).append(r)
    return g


def used_before(exps):
    d = {}
    for e in exps:
        for p in load(os.path.join(RAW, f"{e}-placement.jsonl")):
            if p.get("gpu_used_before_mib") is not None and p.get("allow_apps"):
                d[p["label"]] = p["gpu_used_before_mib"]
    return d


# ------------------------------------------------------------ quality lookup
QUAL = {}
for r in csv.DictReader(open(os.path.join(RAW, "quality-summary.csv"))) if os.path.exists(os.path.join(RAW, "quality-summary.csv")) else []:
    QUAL[r["label"]] = r


def qkey(core, table):
    c = core.replace("UD-", "")
    short = {"Q2_K_XL": "Q2", "Q3_K_XL": "Q3", "Q4_K_M": "Q4", "Q5_K_M": "Q5", "Q6_K": "Q6", "Q8_K_XL": "Q8"}.get(c, c)
    return f"{short}-{table}"


def main():
    for e in ["C", "C6", "C6pass2", "C7", "C7cold", "C6t", "E24", "E16", "E12", "E8", "Eik"]:
        write_gaps(e)

    # ---------------- C6 pooled + fits
    g = group(["C6", "C6pass2"]); gp = {}
    for e in ["C6", "C6pass2"]:
        for k, v in gap_rows(e).items(): gp.setdefault(k, []).extend(v)
    out = []
    for (l, p), rs in sorted(g.items()):
        n = parse_cmd(rs[0]["cmdline"])["n_cpu_moe"]
        dec = [r["decode_tps"] for r in rs]; tt = [r["ttft_s"] for r in rs]; pf = [r["prefill_tps"] for r in rs]
        mg = [x["med"] for x in gp.get((l, p), [])]
        out.append(dict(label=l, prompt=p, n_cpu_moe=n, runs=len(rs),
                        decode_tps_median=round(med(dec), 2), decode_tps_min=min(dec), decode_tps_max=max(dec),
                        ms_per_token_from_median_decode=round(1000 / med(dec), 3),
                        median_gap_ms=round(med(mg), 3) if mg else None,
                        ttft_s_median=round(med(tt), 4), ttft_s_min=min(tt), ttft_s_max=max(tt),
                        prefill_tps_median=round(med(pf), 1),
                        vram_peak_mib=med([r["vram_peak_mib"] for r in rs]),
                        rss_peak_mib=round(med([r["rss_peak_kb"] for r in rs]) / 1024),
                        cpu_cores_used=med([r["cpu_cores_used"] for r in rs]),
                        pcie_rx_avg_mbs=med([(r.get("pcie_rx_mbs") or {}).get("avg") for r in rs]),
                        j_per_gen_token=med([r.get("j_per_gen_token") for r in rs])))
    if out:
        with open(os.path.join(RAW, "C6-pooled.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
        for p in ["p512", "p4096"]:
            pts = sorted([o for o in out if o["prompt"] == p], key=lambda o: o["n_cpu_moe"])
            xs = [o["n_cpu_moe"] for o in pts]
            for key in ["ms_per_token_from_median_decode", "median_gap_ms", "ttft_s_median"]:
                ys = [o[key] for o in pts]
                if None in ys or len(xs) < 3: continue
                a, b, r2 = linfit(xs, ys)
                unit = "s" if key.startswith("ttft") else "ms"
                print(f"C6 {p} {key}: intercept {a:.4f} {unit}, slope {b:.4f} {unit}/layer, R^2 {r2:.3f}")

    # ---------------- quality_vs_speed.csv
    rows = []
    def add(conf_id, budget, recs_by_prompt, extra_note="", ub=None):
        any_r = next(iter(recs_by_prompt.values()))[0]
        d = parse_cmd(any_r["cmdline"])
        q = QUAL.get(qkey(d["core"], d["table"]), {})
        p4 = recs_by_prompt.get("p4096", []); p5 = recs_by_prompt.get("p512", [])
        allr = p4 + p5
        vram = med([r["vram_peak_mib"] for r in allr])
        if ub is not None and vram is not None: vram = vram - ub
        rows.append(dict(config_id=conf_id, budget_gb=budget, core_quant=d["core"].replace("UD-", "UD-"),
                         table_quant=d["table"], table_place=d["table_place"], n_cpu_moe=d["n_cpu_moe"],
                         moe_cache_mib=d["moe_cache_mib"], runs_per_prompt=len(p4),
                         vram_peak_mib=vram, host_rss_mib=round(med([r["rss_peak_kb"] for r in allr]) / 1024) if allr else None,
                         decode_tps_p512=round(med([r["decode_tps"] for r in p5]), 2) if p5 else None,
                         decode_tps_p4096=round(med([r["decode_tps"] for r in p4]), 2) if p4 else None,
                         ttft_s_p4096=round(med([r["ttft_s"] for r in p4]), 4) if p4 else None,
                         kld_mean=q.get("kld_mean", ""), kld_p99=q.get("kld_p99", ""), same_top_pct=q.get("same_top_p", ""),
                         note=extra_note))

    def by_label(exps):
        g = group(exps); d = {}
        for (l, p), rs in g.items(): d.setdefault(l, {})[p] = rs
        return d

    for l, recs in sorted(by_label(["A"]).items()):
        add(l, 32, recs, "exp A")
    bp = by_label(["B", "Bpass2"])
    for l, recs in sorted(bp.items()):
        add(l, 32, recs, "exp B, pooled pass 1+2")
    for l, recs in sorted(by_label(["C"]).items()):
        add(l, 32, recs, "exp C")
    for l, recs in sorted(by_label(["C6", "C6pass2"]).items()):
        add(l, 32, recs, "exp C6, pooled pass 1+2")
    for l, recs in sorted(by_label(["C7"]).items()):
        add(l, 32, recs, "exp C7")
    for l, recs in sorted(by_label(["C7cold"]).items()):
        add(l, 32, recs, "exp C7 cold-cache control (server restarted before each run)")
    for l, recs in sorted(by_label(["C6t"]).items()):
        add(l, 32, recs, "exp C6t (thread-count side check)")
    for bud in [24, 16, 12, 8]:
        ub = used_before([f"E{bud}"])
        for l, recs in sorted(by_label([f"E{bud}"]).items()):
            add(f"E{bud}-{l}", bud, recs, f"exp E, {bud} GiB budget; VRAM = server share (ballast subtracted)", ub.get(l))
    for l, recs in sorted(by_label(["Eik"]).items()):
        ub = used_before(["Eik"])
        add(f"Eik-{l}", 12, recs, "ik_llama.cpp, 12 GiB budget", ub.get(l))
    if rows:
        with open(os.path.join(RAW, "quality_vs_speed.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(f"quality_vs_speed.csv: {len(rows)} rows")


if __name__ == "__main__":
    main()
