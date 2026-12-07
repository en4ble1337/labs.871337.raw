#!/usr/bin/env python3
"""Animated SVG: layer split vs expert cache at the same VRAM. Standard library only.

Usage: python3 make_anim_split_vs_cache.py <output-dir>

A teaching picture, not data: 6 layers x 12 experts stand in for 40 x 256.
The "popular" experts and the picks are illustrative. The two speeds in the
captions are measured (79.8 vs 150.3 tok/s at ~11.6 GB of VRAM).
"""
import os
import sys

BLUE, DGREY, LGREY, INK, MUTED = "#2F6BFF", "#5F6368", "#9CA0A8", "#1F2328", "#5F6368"
LAYERS, EXPERTS, POPULAR = 6, 12, 4          # experts 0-3 of every layer are the popular ones
SQ, GAP = 14, 4
TOKENS = 3                                   # picks loop over 3 tokens
DUR = 7.5                                    # seconds per loop
# picks[token][layer] = two expert indices (mostly popular, one miss per token)
PICKS = [
    [(0, 2), (1, 3), (0, 1), (2, 3), (0, 3), (1, 9)],
    [(1, 2), (0, 3), (2, 7), (0, 1), (1, 2), (0, 3)],
    [(0, 3), (5, 1), (1, 3), (0, 2), (2, 3), (0, 1)],
]


def text(x, y, s, size=14, fill=INK, anchor="start", weight="400"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def flash_css(name, token, color):
    a = 100.0 * token / TOKENS
    b = a + 100.0 / TOKENS
    return (f"@keyframes {name} {{ 0%,{a:.1f}% {{fill-opacity:0}} {a+2:.1f}% {{fill-opacity:1}} "
            f"{b-4:.1f}% {{fill-opacity:1}} {b-1:.1f}%,100% {{fill-opacity:0}} }}\n"
            f".{name} {{ fill:{color}; fill-opacity:0; animation:{name} {DUR}s linear infinite; }}\n")


def fly_css(name, token, dx, dy):
    a = 100.0 * token / TOKENS
    b = a + 100.0 / TOKENS
    return (f"@keyframes {name} {{ 0%,{a+3:.1f}% {{transform:translate(0,0); opacity:0}} {a+4:.1f}% {{opacity:1}} "
            f"{a+18:.1f}% {{transform:translate({dx}px,{dy}px); opacity:1}} {b-2:.1f}% {{transform:translate({dx}px,{dy}px); opacity:1}} "
            f"{b-1:.1f}%,100% {{transform:translate({dx}px,{dy}px); opacity:0}} }}\n"
            f".{name} {{ opacity:0; animation:{name} {DUR}s linear infinite; }}\n")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    css, body = [], []
    n = 0

    def square(x, y, fill, stroke=None):
        s = f' stroke="{stroke}" stroke-width="1.5"' if stroke else ""
        return f'<rect x="{x}" y="{y}" width="{SQ}" height="{SQ}" rx="2" fill="{fill}"{s}/>'

    for panel, px in (("split", 30), ("cache", 510)):
        title = "Layer split (the usual flag)" if panel == "split" else "Expert cache"
        body.append(text(px, 108, title, 17, INK, weight="700"))
        # GPU box
        body.append(f'<rect x="{px}" y="120" width="460" height="150" rx="12" fill="#EEF3FF" stroke="{BLUE}" stroke-width="2"/>')
        body.append(text(px + 14, 142, "GPU · same 12 GB of VRAM", 13, BLUE, weight="700"))
        # RAM box
        body.append(f'<rect x="{px}" y="290" width="460" height="170" rx="12" fill="#F7F8FA" stroke="{LGREY}" stroke-width="2"/>')
        body.append(text(px + 14, 312, "RAM · the CPU does the work here", 13, MUTED, weight="700"))
        gpu_pos, ram_pos = {}, {}
        if panel == "split":
            # layers 1-2 fully on GPU, layers 3-6 fully in RAM
            for L in range(LAYERS):
                if L < 2:
                    y = 160 + L * 22
                    body.append(text(px + 14, y + 12, f"layer {L+1}", 11, MUTED))
                    for e in range(EXPERTS):
                        x = px + 80 + e * (SQ + GAP)
                        body.append(square(x, y, BLUE, None))
                        gpu_pos[(L, e)] = (x, y)
                else:
                    y = 326 + (L - 2) * 22
                    body.append(text(px + 14, y + 12, f"layer {L+1}", 11, MUTED))
                    for e in range(EXPERTS):
                        x = px + 80 + e * (SQ + GAP)
                        body.append(square(x, y, LGREY))
                        ram_pos[(L, e)] = (x, y)
            body.append(text(px + 14, 248, "whole layers 1–2, popular or not", 12, BLUE))
            body.append(text(px + 14, 446, "layers 3–6: every pick here runs on the CPU", 12, MUTED))
        else:
            # popular copies of every layer on GPU; everything in RAM
            for L in range(LAYERS):
                y = 152 + L * 18
                for e in range(POPULAR):
                    x = px + 80 + e * (SQ + GAP)
                    body.append(square(x, y, BLUE))
                    gpu_pos[(L, e)] = (x, y)
                body.append(text(px + 14, y + 12, f"layer {L+1}", 11, MUTED))
            body.append(text(px + 195, 200, "copies of the popular", 12, BLUE))
            body.append(text(px + 195, 216, "experts of every layer", 12, BLUE))
            for L in range(LAYERS):
                y = 322 + L * 20
                for e in range(EXPERTS):
                    x = px + 80 + e * (SQ + GAP)
                    body.append(square(x, y, LGREY))
                    ram_pos[(L, e)] = (x, y)
            body.append(text(px + 310, 380, "all experts", 12, MUTED))
            body.append(text(px + 310, 396, "live here", 12, MUTED))
        # picks
        for k, tok in enumerate(PICKS):
            for L, pair in enumerate(tok):
                for e in pair:
                    n += 1
                    name = f"f{n}"
                    if (L, e) in gpu_pos:
                        x, y = gpu_pos[(L, e)]
                        css.append(flash_css(name, k, "#FFB020"))
                        body.append(f'<rect class="{name}" x="{x-2}" y="{y-2}" width="{SQ+4}" height="{SQ+4}" rx="3"/>')
                    else:
                        x, y = ram_pos[(L, e)]
                        css.append(flash_css(name, k, "#FFB020"))
                        body.append(f'<rect class="{name}" x="{x-2}" y="{y-2}" width="{SQ+4}" height="{SQ+4}" rx="3"/>')
                        if panel == "cache":
                            # a miss: copy this one expert up to the GPU
                            gx, gy = px + 80 + 4 * (SQ + GAP) + 6, 152 + L * 18
                            fly = f"m{n}"
                            css.append(fly_css(fly, k, gx - x, gy - y))
                            body.append(f'<rect class="{fly}" x="{x}" y="{y}" width="{SQ}" height="{SQ}" rx="2" fill="#FFB020" stroke="{INK}" stroke-width="1"/>')

    # token counter
    for k in range(TOKENS):
        name = f"tk{k}"
        a = 100.0 * k / TOKENS
        b = a + 100.0 / TOKENS
        css.append(f"@keyframes {name} {{ 0%,{a:.1f}% {{opacity:0}} {a+1:.1f}% {{opacity:1}} {b-1:.1f}% {{opacity:1}} {b:.1f}%,100% {{opacity:0}} }}\n"
                   f".{name} {{ opacity:0; animation:{name} {DUR}s linear infinite; }}\n")
        body.append(f'<text class="{name}" x="960" y="48" font-size="15" fill="{MUTED}" text-anchor="end" font-weight="600">token {k+1}: each layer picks 2 experts</text>')

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 580" width="1000" height="580" font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif">',
           "<style>\n" + "".join(css) +
           "@media (prefers-reduced-motion: reduce) { rect[class], text[class] { animation: none !important; } }\n</style>",
           '<rect x="0.75" y="0.75" width="998.5" height="578.5" rx="16" fill="#FFFFFF" stroke="#E3E5E8" stroke-width="1.5"/>',
           text(40, 48, "Where each token finds its experts", 22, INK, weight="700"),
           text(40, 74, "Yellow = an expert this token picked. Most picks go to a few popular experts.", 15, MUTED)]
    svg += body
    svg += [text(30, 492, "Many picks land in RAM, so the CPU does a lot of the work:", 14, INK),
            text(30, 512, "79.8 tok/s", 18, DGREY, weight="700"),
            text(510, 492, "Most picks hit a copy on the GPU. A miss copies one expert up:", 14, INK),
            text(510, 512, "150.3 tok/s", 18, BLUE, weight="700"),
            text(40, 556, "Teaching picture: 6 layers x 12 experts stand in for 40 x 256; picks are illustrative. Speeds measured at ~11.6 GB of VRAM (Q4, llama.cpp b13001).", 12, MUTED),
            "</svg>"]
    with open(os.path.join(out, "anim-split-vs-cache.svg"), "w") as f:
        f.write("\n".join(svg))
    print("wrote anim-split-vs-cache.svg")


if __name__ == "__main__":
    main()
