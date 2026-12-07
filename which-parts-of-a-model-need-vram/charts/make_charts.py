#!/usr/bin/env python3
"""Draw the article charts as SVG from charts/data/*.csv. Standard library only.

Usage: python3 make_charts.py <output-dir>

Every number comes from the CSVs (measured) or is marked "calculated" in the
chart itself. Style: white card, site blue #2F6BFF, greys #5F6368 / #9CA0A8,
red #D9534F only for the trap.
"""
import csv
import os
import sys
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
BLUE, LBLUE, DGREY, LGREY, RED = "#2F6BFF", "#8DB0FF", "#5F6368", "#9CA0A8", "#D9534F"
INK, MUTED, GRID, BAND = "#1F2328", "#5F6368", "#E9EBEE", "#F1F3F5"
FONT = "Inter, Segoe UI, Helvetica, Arial, sans-serif"


def rows(name):
    with open(os.path.join(DATA, name), newline="") as f:
        return list(csv.DictReader(f))


def t(x, y, s, size=14, fill=INK, anchor="start", weight="400"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>')


def card(w, h, title, subtitle, body, foot):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{FONT}">',
           f'<rect x="0.75" y="0.75" width="{w-1.5}" height="{h-1.5}" rx="16" fill="#FFFFFF" stroke="#E3E5E8" stroke-width="1.5"/>',
           t(40, 48, title, 22, INK, weight="700"), t(40, 74, subtitle, 15, MUTED)]
    out += body
    y = h - 22 - 16 * (len(foot) - 1)
    for line in foot:
        out.append(t(40, y, line, 12, MUTED))
        y += 16
    out.append("</svg>")
    return "\n".join(out)


def band_v(x0, x1, y0, y1, label):
    """Vertical band (for horizontal-bar charts): Bart's 20-30 tok/s bar."""
    return [f'<rect x="{x0:.1f}" y="{y0}" width="{x1-x0:.1f}" height="{y1-y0}" fill="{BAND}"/>',
            t((x0 + x1) / 2, y0 - 6, label, 12, MUTED, "middle")]


def band_h(x0, x1, y_lo, y_hi, label=None):
    """Horizontal band (for column charts). label=None: use band_key() in the legend instead."""
    out = [f'<rect x="{x0}" y="{y_hi:.1f}" width="{x1-x0}" height="{y_lo-y_hi:.1f}" fill="{BAND}"/>']
    if label:
        out.append(t(x1 - 6, y_hi - 5, label, 12, MUTED, "end"))
    return out


def band_key(x, y):
    """Legend entry for the band, for charts where bars would hide a label inside the plot."""
    return [f'<rect x="{x}" y="{y}" width="14" height="14" fill="{BAND}" stroke="{LGREY}" stroke-width="1"/>',
            t(x + 20, y + 12, "fast enough for me: 20–30", 13, MUTED)]


def y_axis(x0, x1, y0, y1, vmax, step, fmt="{:.0f}"):
    out, v = [], 0
    while v <= vmax + 1e-9:
        y = y0 - (y0 - y1) * v / vmax
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(t(x0 - 8, y + 4, fmt.format(v), 12, MUTED, "end"))
        v += step
    return out


# 1. Table placement --------------------------------------------------------
def table_placement():
    d = rows("table_placement.csv")
    labels = {"VRAM": "Table in VRAM", "RAM": "Table in RAM",
              "NVMe SSD, warm": "Table on SSD (warm)", "NVMe SSD, cold": "Table on SSD (cold)"}
    colors = {"VRAM": RED, "RAM": BLUE, "NVMe SSD, warm": DGREY, "NVMe SSD, cold": LGREY}
    x0, x1, vmax = 230, 900, 200
    sx = lambda v: x0 + (x1 - x0) * v / vmax
    body = band_v(sx(20), sx(30), 120, 120 + 4 * 62, "fast enough for me: 20–30")
    y = 128
    for r in d:
        k, v = r["n_gram_table_in"], float(r["decode_tok_s"])
        body.append(t(x0 - 12, y + 28, labels[k], 15, INK, "end", "600"))
        body.append(f'<rect x="{x0}" y="{y}" width="{max(sx(v)-x0, 3):.1f}" height="42" rx="3" fill="{colors[k]}"/>')
        note = f"{v:.1f} tok/s" + ("  ← about 80x slower" if k == "VRAM" else "")
        body.append(t(sx(v) + 10, y + 27, note, 15, RED if k == "VRAM" else INK, weight="700" if k == "VRAM" else "400"))
        y += 62
    body.append(t(x0, y + 22, "Decode speed, tokens per second (higher is better)", 13, MUTED))
    svg = card(1000, 470, "Where the n-gram table lives", "Same model, only the 11.5 GB table moved",
               body, ["UD-Q3_K_XL core + IQ4_NL table, 4,096-token prompt, median of 3 runs. Cold SSD = file pages dropped before every run.",
                      "Wait for the first token: RAM 0.61 s, SSD cold 1.36 s, VRAM 4.26 s. llama.cpp b13001, RTX 5090 at 450 W."])
    return "chart-table-placement.svg", svg


# 2. Layer split vs cache ---------------------------------------------------
def spill_vs_cache():
    sp, ca = rows("spill.csv"), rows("cache.csv")
    X0, X1, Y0, Y1, xmax, ymax = 90, 940, 410, 150, 24, 200
    sx = lambda gb: X0 + (X1 - X0) * gb / xmax
    sy = lambda v: Y0 - (Y0 - Y1) * v / ymax
    body = y_axis(X0, X1, Y0, Y1, ymax, 50)
    body += band_h(X0, X1, sy(20), sy(30), "fast enough for me: 20–30")
    for g in range(0, 25, 4):
        body.append(t(sx(g), Y0 + 20, f"{g}", 12, MUTED, "middle"))
    body.append(t((X0 + X1) / 2, Y0 + 40, "VRAM used (GB)", 13, MUTED, "middle"))
    body.append(t(X0 - 60, Y1 - 14, "tok/s", 13, MUTED))
    pts_s = [(int(r["vram_mib"]) / 1024, float(r["decode_tok_s"]), int(r["expert_layers_in_ram"])) for r in sp]
    pts_c = [(int(r["vram_mib"]) / 1024, float(r["decode_tok_s_warm"]), int(r["cache_gib"])) for r in ca]
    for pts, col in ((pts_s, DGREY), (pts_c, BLUE)):
        path = " ".join(f"{'M' if i == 0 else 'L'}{sx(g):.1f},{sy(v):.1f}" for i, (g, v, _) in enumerate(sorted(pts)))
        body.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="3"/>')
        for g, v, _ in pts:
            body.append(f'<circle cx="{sx(g):.1f}" cy="{sy(v):.1f}" r="5" fill="{col}"/>')
    # same-VRAM comparison
    gs = [p for p in pts_s if p[2] == 24][0]
    gc = [p for p in pts_c if p[2] == 8][0]
    xm = sx((gs[0] + gc[0]) / 2)
    body.append(f'<line x1="{xm:.1f}" y1="{Y1}" x2="{xm:.1f}" y2="{Y0}" stroke="{INK}" stroke-dasharray="5 5"/>')
    body.append(t(xm + 8, sy(gc[1]) - 12, f"Expert cache: {gc[1]:.1f}", 15, BLUE, weight="700"))
    body.append(t(xm + 8, sy(gs[1]) + 24, f"Layer split: {gs[1]:.1f}", 15, DGREY, weight="700"))
    body.append(t(xm + 8, Y1 + 4, "same ~11.6 GB of VRAM", 13, INK))
    top = [p for p in pts_s if p[2] == 0][0]
    body.append(t(sx(top[0]) - 6, sy(top[1]) - 12, f"all on GPU: {top[1]:.1f}", 13, DGREY, "end"))
    # legend
    body.append(f'<rect x="90" y="98" width="14" height="14" fill="{BLUE}"/>')
    body.append(t(112, 110, "Expert cache (all experts in RAM)", 13))
    body.append(f'<rect x="360" y="98" width="14" height="14" fill="{DGREY}"/>')
    body.append(t(382, 110, "Layer split (--n-cpu-moe)", 13))
    svg = card(1000, 540, "More speed from the same VRAM", "Decode speed vs VRAM used, Q4 model",
               body, ["UD-Q4_K_M + IQ4_NL table in RAM, 512-token prompt, warm cache, median of 3 runs.",
                      "Layer split: 0, 8, 16, 24, 32, 40 expert layers in RAM. Cache: 0, 2, 4, 8 GiB. llama.cpp b13001, RTX 5090 at 450 W."])
    return "chart-spill-vs-cache.svg", svg


# 3. Quality ----------------------------------------------------------------
def quality():
    d = rows("quality.csv")
    names = {"UD-Q8_K_XL": "Q8", "UD-Q4_K_M": "Q4", "UD-Q2_K_XL": "Q2", "UD-IQ2_XXS": "2-bit (IQ2_XXS)"}
    body = []
    panels = [("MMLU (2,000 questions)", "mmlu", 74, 86, 70), ("GSM8K (1,319 math problems)", "gsm8k", 92, 100, 540)]
    for title, k, lo, hi, px in panels:
        x0, x1 = px + 130, px + 400
        sx = lambda v: x0 + (x1 - x0) * (v - lo) / (hi - lo)
        body.append(t(px, 112, title, 16, INK, weight="700"))
        for v in range(lo, hi + 1, 2):
            body.append(f'<line x1="{sx(v):.1f}" y1="128" x2="{sx(v):.1f}" y2="368" stroke="{GRID}"/>')
            body.append(t(sx(v), 388, f"{v}%", 12, MUTED, "middle"))
        y = 150
        for r in d:
            m, ci_l, ci_h = float(r[k + "_pct"]), float(r[k + "_ci_low"]), float(r[k + "_ci_high"])
            col = BLUE if r["model"] == "UD-Q4_K_M" else (RED if (k == "mmlu" and r["model"] == "UD-IQ2_XXS") else DGREY)
            body.append(t(x0 - 14, y + 5, names[r["model"]], 14, INK, "end", "600"))
            body.append(f'<line x1="{sx(ci_l):.1f}" y1="{y}" x2="{sx(ci_h):.1f}" y2="{y}" stroke="{col}" stroke-width="3"/>')
            body.append(f'<circle cx="{sx(m):.1f}" cy="{y}" r="7" fill="{col}"/>')
            body.append(t(sx(ci_h) + 8, y + 5, f"{m:.1f}%", 13, col, weight="600"))
            y += 60
    body.append(t(70, 420, "Only one gap is clearly real: 2-bit on MMLU, 3.2 points below Q4. GSM8K can't tell any of them apart.", 14, INK))
    svg = card(1000, 500, "Does the quant change the answers?", "Accuracy with 95% intervals (dot = score, line = range it could really be)",
               body, ["Thinking off, temperature 0. MMLU: fixed 2,000-question sample. GSM8K: all 1,319 problems.",
                      "Q6 was not scored. llama.cpp b13001, RTX 5090 at 450 W."])
    return "chart-quality.svg", svg


# 4. Long context -----------------------------------------------------------
def long_context():
    d = rows("long_context.csv")
    setups = [("Full card", DGREY), ("12 GB", BLUE), ("8 GB", LBLUE)]
    ctxs = [32768, 65536, 131072]
    X0, X1, Y0, Y1, ymax = 90, 940, 380, 120, 200
    sy = lambda v: Y0 - (Y0 - Y1) * v / ymax
    body = y_axis(X0, X1, Y0, Y1, ymax, 50)
    body += band_h(X0, X1, sy(20), sy(30))
    body += band_key(90, 92)
    gw = (X1 - X0) / 3
    bw = 70
    for gi, c in enumerate(ctxs):
        gx = X0 + gi * gw + (gw - 3 * bw - 20) / 2
        for si, (s, col) in enumerate(setups):
            r = [r for r in d if int(r["context_tokens"]) == c and r["setup"] == s][0]
            v, ttft = float(r["decode_tok_s"]), float(r["ttft_s"])
            x = gx + si * (bw + 10)
            body.append(f'<rect x="{x:.1f}" y="{sy(v):.1f}" width="{bw}" height="{Y0-sy(v):.1f}" fill="{col}"/>')
            body.append(t(x + bw / 2, sy(v) - 8, f"{v:.0f}", 13, INK, "middle", "600"))
            body.append(t(x + bw / 2, Y0 + 20, f"wait {ttft:.0f} s", 12, RED if ttft > 60 else MUTED, "middle", "600" if ttft > 60 else "400"))
        body.append(t(X0 + gi * gw + gw / 2, Y0 + 44, f"{c // 1024}K context", 14, INK, "middle", "700"))
    body.append(t(X0 - 60, Y1 - 14, "tok/s", 13, MUTED))
    lx = 560
    for s, col in setups:
        body.append(f'<rect x="{lx}" y="92" width="14" height="14" fill="{col}"/>')
        body.append(t(lx + 20, 104, s, 13))
        lx += 110
    svg = card(1000, 500, "Long context on a small card", "Decode speed, and the wait before the first token",
               body, ["Q4 + IQ4_NL table in RAM; 12 GB and 8 GB = all experts in RAM + the biggest cache that fits next to the context.",
                      "Small cards emulated on an RTX 5090 (450 W) by holding VRAM. llama.cpp b13001."])
    return "chart-long-context.svg", svg


# 5. Text types -------------------------------------------------------------
def text_types():
    d = {r["config"]: r for r in rows("text_types.csv")}
    series = [("12 GB, cache (warm)", "12 GB, expert cache", BLUE),
              ("12 GB, static split", "12 GB, layer split", DGREY),
              ("8 GB, cache (warm)", "8 GB, expert cache", LBLUE),
              ("8 GB, static split", "8 GB, layer split", LGREY)]
    kinds = [("docs", "Docs"), ("code", "Code"), ("math", "Math"), ("german", "German"), ("chinese", "Chinese*")]
    X0, X1, Y0, Y1, ymax = 90, 940, 390, 130, 175
    sy = lambda v: Y0 - (Y0 - Y1) * v / ymax
    body = y_axis(X0, X1, Y0, Y1, ymax, 25)
    body += band_h(X0, X1, sy(20), sy(30))
    gw, bw = (X1 - X0) / 5, 34
    for gi, (k, label) in enumerate(kinds):
        gx = X0 + gi * gw + (gw - 4 * bw - 12) / 2
        for si, (cfg, _, col) in enumerate(series):
            v = float(d[cfg][k])
            x = gx + si * (bw + 4)
            body.append(f'<rect x="{x:.1f}" y="{sy(v):.1f}" width="{bw}" height="{Y0-sy(v):.1f}" fill="{col}"/>')
            body.append(t(x + bw / 2, sy(v) - 6, f"{v:.0f}", 11, INK, "middle"))
        body.append(t(X0 + gi * gw + gw / 2, Y0 + 22, label, 14, INK, "middle", "700"))
    body.append(t(X0 - 60, Y1 - 14, "tok/s", 13, MUTED))
    lx, ly = 90, 92
    for _, label, col in series:
        body.append(f'<rect x="{lx}" y="{ly}" width="14" height="14" fill="{col}"/>')
        body.append(t(lx + 20, ly + 12, label, 13))
        lx += 165
    body += band_key(lx, ly)
    svg = card(1000, 490, "The cache wins on every kind of text", "Decode speed by kind of text, 4,096-token prompt",
               body, ["*Chinese output fell into a repetition loop, so that column is not a fair test. Q4 + IQ4_NL table in RAM, median of 3 runs.",
                      "Small cards emulated on an RTX 5090 (450 W). llama.cpp b13001."])
    return "chart-text-types.svg", svg


# 6. What fits on a 32 GB card (measured VRAM + measured table size; some rows calculated)
def fit_32gb():
    MIB = 1024.0
    table = 11000  # MiB: table-in-VRAM minus table-in-RAM, measured (A1 vs A2)
    q4, q6, q8_8 = 22739, 27675, 31303   # measured peak VRAM, table in RAM
    q8_full = q8_8 + 8 * 816             # calculated: + 8 expert layers of 816 MiB
    card_mib = 32607
    rowsx = [("Q4, table in VRAM", q4, table, False, "doesn't fit (calculated)"),
             ("Q4, table in RAM", q4, 0, True, "184.5 tok/s"),
             ("Q6, table in VRAM", q6, table, False, "doesn't fit (calculated)"),
             ("Q6, table in RAM", q6, 0, True, "182.1 tok/s  ← same speed as Q4"),
             ("Q8, table in RAM", q8_full, 0, False, "doesn't fit (calculated)"),
             ("Q8, table + 8 expert layers in RAM", q8_8, 0, True, "86.5 tok/s  ← half speed")]
    x0, x1, gmax = 290, 770, 40
    sx = lambda mib: x0 + (x1 - x0) * (mib / MIB) / gmax
    body, y = [], 120
    for label, core, tab, ok, note in rowsx:
        body.append(t(x0 - 12, y + 24, label, 14, INK, "end", "600"))
        if ok:
            body.append(f'<rect x="{x0}" y="{y}" width="{sx(core)-x0:.1f}" height="36" rx="3" fill="{BLUE}"/>')
            speed, _, remark = note.partition("  ← ")
            body.append(t(sx(core) - 10, y + 23, f"{core / MIB:.1f} GB · {speed}", 13, "#FFFFFF", "end", "600"))
            if remark:
                body.append(t(sx(card_mib) + 12, y + 23, remark, 13, BLUE, weight="700"))
            y += 54
            continue
        else:
            body.append(f'<rect x="{x0}" y="{y}" width="{sx(core)-x0:.1f}" height="36" rx="3" fill="#EEF0F3" stroke="{LGREY}" stroke-dasharray="5 4"/>')
            if tab:
                body.append(f'<rect x="{sx(core):.1f}" y="{y}" width="{sx(core+tab)-sx(core):.1f}" height="36" rx="3" fill="#E3E5E8" stroke="{LGREY}" stroke-dasharray="5 4"/>')
                body.append(t(sx(core) + 8, y + 23, "+ table", 12, MUTED))
        end = sx(core + tab)
        body.append(t(end + 10, y + 16, f"{(core + tab) / MIB:.1f} GB", 13, INK, weight="600"))
        body.append(t(end + 10, y + 32, note, 12, BLUE if ok else MUTED, weight="600" if ok else "400"))
        y += 54
    cx = sx(card_mib)
    body.append(f'<line x1="{cx:.1f}" y1="104" x2="{cx:.1f}" y2="{y}" stroke="{RED}" stroke-width="2.5"/>')
    body.append(t(cx, 98, "RTX 5090: 32 GB", 13, RED, "middle", "700"))
    for g in range(0, 41, 10):
        body.append(t(sx(g * MIB), y + 20, f"{g} GB", 12, MUTED, "middle"))
    svg = card(1000, 520, "What fits on a 32 GB card", "VRAM needed per setup (blue = runs, dashed = doesn't fit)",
               body, ["Measured peak VRAM at 8K context (GB = MiB / 1,024). Table in VRAM adds 11,000 MiB (measured with a Q3 core).",
                      "Calculated rows: measured core + measured table, or + 8 Q8 expert layers of 816 MiB each. llama.cpp b13001."])
    return "fit-32gb.svg", svg


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    for fn in (table_placement, spill_vs_cache, quality, long_context, text_types, fit_32gb):
        name, svg = fn()
        with open(os.path.join(out, name), "w") as f:
            f.write(svg)
        print("wrote", name)


if __name__ == "__main__":
    main()
