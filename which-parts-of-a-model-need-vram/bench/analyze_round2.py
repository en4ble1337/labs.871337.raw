#!/usr/bin/env python3
"""Tables for round 2 (F, D, Q) from results/raw/{F,D}-summary.csv and results/raw/Q/*.jsonl.

Usage: analyze_round2.py <results/raw dir>
Medians over the measured runs (see summarize.py). Q: accuracy with a 95% Wilson interval, and an exact
McNemar test (paired, two-sided) of every core against UD-Q4_K_M on the same questions.
"""
import csv, glob, json, math, os, sys

R = sys.argv[1] if len(sys.argv) > 1 else "results/raw"


def rows(exp):
    p = os.path.join(R, f"{exp}-summary.csv")
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def f(x, d=1):
    try:
        return f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return "-"


def table_F():
    rs = rows("F")
    if not rs:
        return
    types = ["f_docs", "f_code", "f_math", "f_de", "f_zh"]
    labels = [l for l in dict.fromkeys(r["label"] for r in rs) if not l.startswith("Ftrace")]
    d = {(r["label"], r["prompt"]): r for r in rs}
    print("## F: decode tok/s (median) by text type\n")
    print("| config | " + " | ".join(t[2:] for t in types) + " | worst vs docs |")
    print("|---|" + "---|" * (len(types) + 1))
    for l in labels:
        v = [float(d[(l, t)]["decode_tps_median"]) if (l, t) in d else None for t in types]
        worst = min(x for x in v if x) / v[0] - 1 if v[0] and all(v) else None
        print(f"| {l} | " + " | ".join(f(x) for x in v) + f" | {f(100 * worst) + '%' if worst is not None else '-'} |")
    print("\n## F: TTFT s (median), 4096-token prompt\n")
    print("| config | " + " | ".join(t[2:] for t in types) + " |")
    print("|---|" + "---|" * len(types))
    for l in labels:
        print(f"| {l} | " + " | ".join(f(d[(l, t)]["ttft_s_median"], 2) if (l, t) in d else "-" for t in types) + " |")
    print()


def table_D():
    rs = rows("D")
    if not rs:
        return
    print("## D: long context (median)\n")
    print("| config | prompt tokens | TTFT s | prefill tok/s | decode tok/s | peak VRAM MiB | host RSS MiB |")
    print("|---|---|---|---|---|---|---|")
    for r in rs:
        print(f"| {r['label']} | {r['prompt_tokens']} | {f(r['ttft_s_median'], 1)} | {f(r['prefill_tps_median'], 0)} | "
              f"{f(r['decode_tps_median'])} | {f(r['vram_peak_mib_median'], 0)} | {f(r['rss_peak_mib_median'], 0)} |")
    print()


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def table_Q():
    qd = os.path.join(R, "Q")
    files = sorted(glob.glob(os.path.join(qd, "*-gsm8k.jsonl")) + glob.glob(os.path.join(qd, "*-mmlu.jsonl")))
    if not files:
        return
    data = {}
    for p in files:
        core, task = os.path.basename(p)[:-len(".jsonl")].rsplit("-", 1)
        data[(core, task)] = {json.loads(l)["id"]: json.loads(l) for l in open(p)}
    order = [c for c in ["Q8_K_XL", "Q4_K_M", "Q2_K_XL", "IQ2_XXS"] if any(k[0] == c for k in data)]
    for task in ["gsm8k", "mmlu"]:
        print(f"## Q: {task}\n")
        print("| core | correct | accuracy | 95% CI | vs Q4_K_M (points) | only Q4 right / only this right | McNemar p | no answer | hit max tokens |")
        print("|---|---|---|---|---|---|---|---|---|")
        base = data.get(("Q4_K_M", task))
        for c in order:
            dd = data.get((c, task))
            if not dd:
                continue
            n = len(dd); k = sum(r["correct"] for r in dd.values()); lo, hi = wilson(k, n)
            na = sum(r["pred"] is None for r in dd.values()); cap = sum(r.get("finish") == "length" for r in dd.values())
            cmp = "-"; bc = "-"; p = "-"
            if base and c != "Q4_K_M":
                ids = set(dd) & set(base)
                b = sum(base[i]["correct"] and not dd[i]["correct"] for i in ids)
                cc = sum(dd[i]["correct"] and not base[i]["correct"] for i in ids)
                kb = sum(base[i]["correct"] for i in ids); kd = sum(dd[i]["correct"] for i in ids)
                cmp = f"{100 * (kd - kb) / len(ids):+.1f}"; bc = f"{b} / {cc}"; p = f"{mcnemar(b, cc):.2g}"
            print(f"| {c} | {k}/{n} | {100 * k / n:.1f}% | {100 * lo:.1f}–{100 * hi:.1f} | {cmp} | {bc} | {p} | {na} | {cap} |")
        print()


table_F(); table_D(); table_Q()
