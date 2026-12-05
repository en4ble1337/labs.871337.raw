# Experiment C: how far can 32 GB go?

Run 2026-12-05 01:11–03:25 UTC on `<gpu-host>` (same box as A/B: RTX 5090 32 GB at 450 W, Gen4 x16, 12 vCPU LXC,
125 GB RAM). Questions: which cores fit fully on the GPU once the n-gram table is in RAM, what does it cost to
spill routed experts to RAM (`--n-cpu-moe N`), and does the GPU expert cache (`--moe-cache-mib`) win that back?

## Setup

- Engine: mainline llama.cpp `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f` (build 13001), same as A/B.
- Harness: `bench/vrambench.py` (same as A/B; two optional flags were added for E, defaults unchanged),
  runners `bench/run_C67.sh` (C6, C7, C6 pass 2), `bench/run_C.sh` (C1–C5), `bench/run_C5b.sh` (C5 n=8),
  `bench/run_C7cold.sh` (C7 cold-cache control), `bench/run_C6t.sh` (thread side check).
  Fit searches: `bench/fitprobe.py` + `bench/lib_fit.sh`, records in `results/raw/C-fit.jsonl`.
- Workload as A/B: `/completion`, prompts p512 and p4096, 256 generated tokens, `ignore_eos`, temperature 0,
  seed 42, `cache_prompt=false`, 1 discarded warm-up per prompt, then 3 measured runs. Values: median [min–max].
- Base command (A/B), table in RAM with the A2 flags, plus the per-config flags below:

```bash
llama-server -m <core> --ple <table> -ngl 99 --fit off -fa on -np 1 -c 8192 -t 12 --no-warmup --seed 42 \
  --cache-ram 0 --no-cache-prompt --spec-type none --host 127.0.0.1 --port 8090 \
  --lazy-mode off --load-mode none -ot per_layer_token_embd=CPU [--n-cpu-moe N] [--moe-cache-mib M]
```

- Tables: C1–C5 use the **Q8_0** table (`engram/...-Q8_0.gguf_file`). C6 and C7 use the **IQ4_NL** table, so the
  C6 curve matches the Q4 numbers prediction P5 was computed from, and C7 m=0 equals C6 n=40.
- GPU idle and no foreign GPU process before every run (harness check; it never had to wait).
- "Fits" (fit probe) = server starts with all buffers allocated **and** serves the p4096 prompt + 16 tokens.
- New column "Median gap": median time between streamed tokens in each run, then the median over runs. It is a
  steadier decode number than tok/s here, because of the stalls described under "Anything odd".
- VRAM = peak `memory.used` during the request (nothing else on the GPU in C). Host RSS = peak VmRSS of the server.

## Buffers per config (from the `-v` probe start, MiB)

| Config | Core | Table | N | CUDA0 model | CUDA_Host model (pinned) | CPU model | CUDA0 compute | KV + RS (CUDA0) | VRAM after load |
|---|---|---|---|---|---|---|---|---|---|
| C1 | UD-Q4_K_M | Q8_0 | 0 | 21,657.78 | 21,085.86 | – | 157.23 | 200 + 63.09 | 22,685 |
| C2 | UD-Q5_K_M | Q8_0 | 0 | 24,747.41 | 21,085.86 | – | 157.23 | 200 + 63.09 | 25,775 |
| C3 | UD-Q6_K | Q8_0 | 0 | 26,553.78 | 21,150.27 | – | 157.23 | 200 + 63.09 | 27,581 |
| C4-n04 | UD-Q6_K | Q8_0 | 4 | 24,305.78 | 23,398.27 | – | 296.74 | 200 + 63.09 | 25,479 |
| C4-n08 | UD-Q6_K | Q8_0 | 8 | 22,057.78 | 25,646.27 | – | 296.74 | 200 + 63.09 | 23,235 |
| C4-n16 | UD-Q6_K | Q8_0 | 16 | 17,561.78 | 30,142.27 | – | 296.74 | 200 + 63.09 | 18,747 |
| C4-n24 | UD-Q6_K | Q8_0 | 24 | 12,521.78 | 35,182.27 | – | 296.74 | 200 + 63.09 | 13,717 |
| C4-n40 | UD-Q6_K | Q8_0 | 40 | 2,441.78 | 45,262.27 | – | 296.74 | 200 + 63.09 | 3,657 |
| C5-n07 | UD-Q8_K_XL | Q8_0 | 7 | 30,776.00 | 26,979.73 | – | 358.74 | 200 + 63.09 | 32,019 |
| C5-n08 | UD-Q8_K_XL | Q8_0 | 8 | 29,960.00 | 27,795.73 | – | 358.74 | 200 + 63.09 | 31,205 |
| C5-n15 | UD-Q8_K_XL | Q8_0 | 15 | 24,248.00 | 33,507.73 | – | 358.74 | 200 + 63.09 | 25,505 |
| C5-n40 | UD-Q8_K_XL | Q8_0 | 40 | 3,848.00 | 53,907.73 | – | 358.74 | 200 + 63.09 | 5,145 |
| C6-n00 | UD-Q4_K_M | IQ4_NL | 0 | 21,657.78 | 333.44 | 10,986.57 | 157.23 | 200 + 63.09 | 22,645 |
| C6-n04 … n32 | UD-Q4_K_M | IQ4_NL | 4…32 | −448 per layer (19,865.78 at 4, 6,937.78 at 32) | +448 per layer | 10,986.57 | 262.74 | 200 + 63.09 | 20,963 … 8,059 |
| C6-n40 / C7 | UD-Q4_K_M | IQ4_NL | 40 | 2,441.78 | 19,549.44 | 10,986.57 | 284.74 | 200 + 63.09 | 3,595 |

All configs: CUDA_Host compute 22.25 MiB, CUDA_Host output 0.95 MiB. KV = 160 + 40 MiB (two K/V caches for the 10
attention layers), RS = DeltaNet state. The Q8_0 table always lands in pinned CUDA_Host memory (21,085.86 MiB incl.
the 333.44 MiB token_embd; C3 shows 21,150.27 because the Q6_K core's token_embd is bigger), the IQ4_NL table in a
plain CPU buffer (as in A/B). Routed experts per layer, from the buffer steps: **UD-Q4_K_M 448 MiB, UD-Q6_K
602.8 MiB, UD-Q8_K_XL 816 MiB**. C7 adds the MoE cache, allocated at start: log line `CUDA0 MoE cache size =
2045.45 / 4092.72 / 8191.20 MiB for 19216.00 MiB of host experts, 0% of the misses on the CPU`.

## C1–C5: bigger cores (Q8_0 table in RAM)

| Config | Prompt | Runs | TTFT s | Prefill tok/s | Decode tok/s | Median gap ms | VRAM MiB | Host RSS MiB | J/token | PCIe rx MB/s | CPU cores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 Q4_K_M | p512 | 3 | 0.152 [0.142–0.166] | 3412 [3130–3658] | 184.5 [184.3–184.6] | 5.37 | 22779 | 22142 | 1.24 | 4 | 1.1 |
| C1 Q4_K_M | p4096 | 3 | 0.613 [0.593–0.613] | 6769 [6759–7004] | 178.6 [177.2–180.7] | 5.52 | 22779 | 22216 | 2.06 | 51 | 1.5 |
| C2 Q5_K_M | p512 | 3 | 0.166 [0.166–0.176] | 3121 [2945–3125] | 186.2 [186.0–188.8] | 5.31 | 25869 | 22121 | 1.41 | 3 | 1.2 |
| C2 Q5_K_M | p4096 | 3 | 0.592 [0.591–0.605] | 6980 [6840–6987] | 189.8 [189.5–189.8] | 5.21 | 25869 | 22196 | 2.16 | 209 | 1.6 |
| C3 Q6_K | p512 | 3 | 0.167 [0.148–0.172] | 3099 [3012–3508] | 182.1 [181.6–183.0] | 5.44 | 27675 | 22183 | 1.39 | 4 | 1.1 |
| C3 Q6_K | p4096 | 3 | 0.592 [0.578–0.611] | 6984 [6770–7162] | 185.5 [184.8–185.6] | 5.34 | 27675 | 22255 | 2.20 | 47 | 1.5 |
| C4-n04 Q6_K | p512 | 3 | 0.235 [0.205–0.354] | 2198 [1457–2521] | 132.7 [126.2–145.6] | 7.04 | 25577 | 24432 | 1.74 | 32 | 10.8 |
| C4-n04 Q6_K | p4096 | 3 | 1.188 [1.185–1.197] | 3469 [3442–3478] | 121.5 [84.3–132.8] | 7.41 | 25577 | 24504 | 2.82 | 2948 | 8.2 |
| C4-n08 Q6_K | p512 | 3 | 0.269 [0.269–0.275] | 1918 [1881–1922] | 121.6 [91.4–123.3] | 7.99 | 23333 | 26681 | 1.91 | 56 | 10.8 |
| C4-n08 Q6_K | p4096 | 3 | 1.827 [1.681–1.892] | 2249 [2174–2448] | 91.3 [48.2–96.3] | 8.58 | 23333 | 26753 | 3.55 | 4188 | 8.1 |
| C4-n16 Q6_K | p512 | 3 | 0.429 [0.423–0.433] | 1200 [1189–1216] | 88.6 [88.2–88.9] | 11.12 | 18849 | 31174 | 2.01 | 110 | 10.7 |
| C4-n16 Q6_K | p4096 | 3 | 2.631 [2.628–3.205] | 1562 [1281–1563] | 86.3 [44.0–87.5] | 11.28 | 18849 | 31249 | 3.49 | 8296 | 7.0 |
| C4-n24 Q6_K | p512 | 3 | 0.566 [0.565–0.616] | 909 [834–911] | 67.0 [60.7–70.2] | 14.00 | 13821 | 36215 | 2.31 | 97 | 10.6 |
| C4-n24 Q6_K | p4096 | 3 | 3.846 [3.579–4.020] | 1066 [1020–1146] | 62.7 [53.7–75.3] | 13.12 | 13821 | 36289 | 4.04 | 9104 | 6.7 |
| C4-n40 Q6_K | p512 | 3 | 0.807 [0.806–0.845] | 637 [609–637] | 54.1 [53.5–54.8] | 18.11 | 3767 | 46295 | 2.53 | 4888 | 10.5 |
| C4-n40 Q6_K | p4096 | 3 | 5.752 [5.383–6.499] | 713 [631–762] | 30.6 [28.5–53.2] | 18.28 | 3767 | 46369 | 5.79 | 9346 | 7.6 |
| C5-n07 Q8_K_XL | – | 0 | **failed**: server died during the first measured p512 run (see below) | | | | | | | | |
| C5-n08 Q8_K_XL | p512 | 3 | 0.400 [0.354–0.498] | 1290 [1034–1456] | 86.5 [85.2–94.8] | 10.34 | 31303 | 28800 | 2.35 | 48 | 10.8 |
| C5-n08 Q8_K_XL | p4096 | 3 | 2.081 [2.080–2.083] | 1974 [1971–1975] | 72.2 [67.7–98.1] | 9.97 | 31303 | 28872 | 4.63 | 7735 | 7.9 |
| C5-n15 Q8_K_XL | p512 | 3 | 0.527 [0.520–0.736] | 976 [699–989] | 71.7 [67.9–73.0] | 13.38 | 25605 | 34512 | 2.78 | 70 | 10.6 |
| C5-n15 Q8_K_XL | p4096 | 3 | 3.364 [3.356–3.654] | 1220 [1123–1223] | 64.9 [48.9–75.7] | 12.97 | 25605 | 34584 | 5.03 | 10626 | 7.1 |
| C5-n40 Q8_K_XL | p512 | 3 | 1.063 [1.055–1.390] | 483 [369–486] | 39.4 [25.6–40.3] | 23.79 | 5255 | 54911 | 3.65 | 3705 | 10.5 |
| C5-n40 Q8_K_XL | p4096 | 3 | 7.165 [7.148–7.998] | 574 [572–579] | 40.1 [35.6–44.4] | 24.11 | 5255 | 54983 | 6.39 | 12067 | 6.3 |

C3 (Q6_K, all on the GPU) fits at `-c 8192` with room to spare: fit probe peak 29,656 MiB, measured peak 27,675 of
32,110 MiB free. So C4 n=0 is C3; no fallback was needed. C4 sweep: 0/4/8/16/24/40 as planned.

**C5 fit search** (`results/raw/C-fit.jsonl`, binary search over N):

| N | Fit probe | Peak MiB | Note |
|---|---|---|---|
| 20 | fits | 23,052 | |
| 10 | fits | 29,663 | |
| 5 | **no** | 507 | `allocating 32408.00 MiB on device 0: cudaMalloc failed: out of memory` at load |
| 8 | fits | 31,287 | |
| 6 | **no** | 32,107 | loaded, then `CUDA error: out of memory` during the probe request |
| 7 | fits | 32,105 (of 32,110 free) | **but** the measured server died: `CUDA error: out of memory ... in function ggml_cuda_graph_launch_chunk` during the first measured p512 request, after the p512 warm-up had worked |

So the smallest N that really works for UD-Q8_K_XL + Q8_0 table at `-c 8192` is **8**. It was added as C5-n08
(`bench/run_C5b.sh`); then +8 (n=15, planned from the probe's n=7) and n=40 as planned.

## C6: spill curve on UD-Q4_K_M (IQ4_NL table in RAM), pooled 2 passes

Pass 1 ran N = 0 → 40, pass 2 (exp `C6pass2`, no probe) 40 → 0, as in B. Pooled: 6 runs per point.

| Config | Prompt | Runs | TTFT s | Prefill tok/s | Decode tok/s | Median gap ms | VRAM MiB | Host RSS MiB | J/token | PCIe rx MB/s | CPU cores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C6-n00 | p512 | 6 | 0.150 [0.136–0.152] | 3460 [3420–3832] | 191.6 [190.9–192.0] | 5.16 | 22739 | 12377 | 1.26 | 4 | 1.2 |
| C6-n00 | p4096 | 6 | 0.592 [0.563–0.620] | 6992 [6662–7350] | 187.4 [187.0–187.5] | 5.28 | 22739 | 12450 | 2.10 | 29 | 1.5 |
| C6-n04 | p512 | 6 | 0.196 [0.189–0.319] | 2643 [1615–2747] | 146.2 [113.9–151.8] | 6.52 | 21061 | 14169 | 1.45 | 36 | 10.9 |
| C6-n04 | p4096 | 6 | 1.023 [1.012–1.215] | 4027 [3387–4071] | 135.8 [103.6–147.1] | 6.75 | 21061 | 14244 | 2.39 | 2912 | 8.4 |
| C6-n08 | p512 | 6 | 0.247 [0.245–0.458] | 2091 [1124–2105] | 113.0 [77.4–122.0] | 8.16 | 19273 | 15964 | 1.68 | 60 | 10.9 |
| C6-n08 | p4096 | 6 | 1.450 [1.390–1.592] | 2837 [2582–2959] | 117.4 [57.6–121.7] | 8.32 | 19273 | 16036 | 2.77 | 5303 | 7.9 |
| C6-n12 | p512 | 6 | 0.296 [0.294–0.362] | 1745 [1422–1758] | 102.5 [84.4–114.4] | 8.61 | 17421 | 17820 | 1.90 | 77 | 10.8 |
| C6-n12 | p4096 | 6 | 1.775 [1.772–1.898] | 2315 [2165–2319] | 96.1 [63.9–109.4] | 8.82 | 17421 | 17892 | 2.98 | 7436 | 7.7 |
| C6-n16 | p512 | 6 | 0.352 [0.350–0.360] | 1462 [1430–1473] | 97.8 [61.1–101.7] | 9.71 | 15571 | 19677 | 1.82 | 92 | 10.8 |
| C6-n16 | p4096 | 6 | 2.197 [2.191–2.575] | 1869 [1595–1874] | 95.3 [65.5–98.1] | 9.96 | 15571 | 19749 | 3.50 | 6239 | 7.3 |
| C6-n20 | p512 | 6 | 0.405 [0.401–0.883] | 1270 [581–1284] | 90.2 [65.8–90.8] | 10.86 | 13721 | 21530 | 1.97 | 89 | 10.7 |
| C6-n20 | p4096 | 6 | 2.563 [2.555–2.969] | 1602 [1382–1606] | 82.2 [66.4–89.4] | 11.08 | 13721 | 21605 | 3.52 | 8002 | 7.1 |
| C6-n24 | p512 | 6 | 0.460 [0.453–0.463] | 1119 [1111–1138] | 79.8 [65.4–81.9] | 12.05 | 11869 | 23387 | 2.06 | 107 | 10.7 |
| C6-n24 | p4096 | 6 | 2.949 [2.927–3.637] | 1392 [1128–1402] | 76.4 [59.0–80.6] | 12.23 | 11869 | 23461 | 3.51 | 11063 | 7.1 |
| C6-n32 | p512 | 6 | 0.556 [0.551–0.560] | 926 [917–936] | 69.4 [55.1–70.5] | 14.09 | 8167 | 27099 | 2.24 | 144 | 10.7 |
| C6-n32 | p4096 | 6 | 3.604 [3.600–3.750] | 1138 [1094–1140] | 63.6 [55.3–68.8] | 14.34 | 8167 | 27173 | 3.94 | 10443 | 6.9 |
| C6-n40 | p512 | 6 | 0.673 [0.670–0.873] | 764 [589–767] | 59.6 [44.7–60.3] | 16.46 | 3705 | 31595 | 2.40 | 4765 | 10.6 |
| C6-n40 | p4096 | 6 | 4.441 [4.408–4.632] | 924 [885–930] | 46.4 [30.9–55.6] | 16.67 | 3705 | 31669 | 4.71 | 10412 | 7.1 |

Pooled per-point values (incl. ms/token and fits): `results/raw/C6-pooled.csv` (`bench/analyze_CE.py`).

**Slope (least squares over the 9 points, calculated):**

| Prompt | Fit on | Intercept | Slope per offloaded layer | R² |
|---|---|---|---|---|
| p512 | median gap | 5.42 ms | **0.275 ms** | 0.996 |
| p4096 | median gap | 5.60 ms | **0.276 ms** | 0.996 |
| p512 | 1000 / median decode tok/s | 5.91 ms | 0.273 ms | 0.985 |
| p4096 | 1000 / median decode tok/s | 5.34 ms | 0.363 ms | 0.964 |
| p512 | TTFT | 0.144 s | **13.1 ms** | 0.999 |
| p4096 | TTFT | 0.648 s | **94.6 ms** (≈ 11.8 ms per 512-token ubatch) | 0.999 |

The same fit on the other cores (median gap, calculated): **UD-Q6_K (C3 + C4, 6 points) 0.321 ms/layer (p512,
R² 0.993), 0.312 (p4096, R² 0.994)**; TTFT 16.2 ms/layer (p512), 128.1 ms/layer (p4096). **UD-Q8_K_XL (n=15 → 40,
2 points) 0.416 / 0.446 ms/layer**; TTFT 21.4 / 152 ms/layer. Per-layer cost grows with the expert bytes per
layer (448 / 603 / 816 MiB): 0.275 / 0.32 / 0.42–0.45 ms.

All-in-RAM vs all-on-GPU (n=40 vs n=0, pooled medians): decode 3.2x slower at p512 (4.0x at p4096 by tok/s,
3.2x by median gap), prefill 4.5x slower at p512 and 7.6x at p4096, TTFT 4.5x / 7.5x longer.

## C7: GPU expert cache, UD-Q4_K_M, all experts in RAM (n=40), IQ4_NL table

| Config | Prompt | Runs | TTFT s | Prefill tok/s | Decode tok/s | Median gap ms | VRAM MiB | Host RSS MiB | J/token | PCIe rx MB/s | CPU cores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C7-m0000 | p512 | 3 | 0.671 [0.667–0.671] | 768 [767–770] | 56.8 [45.4–58.8] | 16.59 | 3705 | 31597 | 2.41 | 4209 | 10.7 |
| C7-m0000 | p4096 | 3 | 4.435 [4.433–4.915] | 925 [835–925] | 57.0 [42.5–59.4] | 16.84 | 3705 | 31669 | 4.35 | 10787 | 6.6 |
| C7-m2048 | p512 | 3 | 0.655 [0.647–0.656] | 784 [784–794] | 76.4 [75.5–76.5] | 12.18 | 5763 | 31626 | 2.45 | 12411 | 1.1 |
| C7-m2048 | p4096 | 3 | 4.144 [4.142–4.222] | 990 [972–990] | 70.7 [69.2–71.2] | 13.99 | 5763 | 31698 | 4.39 | 17370 | 1.1 |
| C7-m4096 | p512 | 3 | 0.591 [0.573–0.596] | 869 [862–897] | 105.7 [105.5–105.9] | 8.88 | 7811 | 31626 | 2.00 | 12124 | 1.1 |
| C7-m4096 | p4096 | 3 | 3.730 [3.729–3.785] | 1100 [1084–1100] | 92.6 [92.1–93.4] | 10.64 | 7811 | 31698 | 3.92 | 14935 | 1.1 |
| C7-m8192 | p512 | 3 | 0.449 [0.445–0.479] | 1146 [1072–1156] | 150.3 [148.8–150.8] | 6.48 | 11909 | 31626 | 1.78 | 7332 | 1.1 |
| C7-m8192 | p4096 | 3 | 2.888 [2.867–2.906] | 1421 [1412–1431] | 135.2 [133.7–135.5] | 7.17 | 11909 | 31698 | 3.23 | 9634 | 1.1 |

**Cold-cache control (C7cold, added).** In C7 the measured runs repeat the warm-up text exactly (greedy, same output),
so the cache already holds the experts the run needs. In C7cold the server is restarted before every measured run
(harness `--restart-per-run`: only an 8-token "The capital of France is" request runs before the measured one), so
the cache starts empty and fills during the measured request:

| Config | Prompt | Runs | TTFT s | Prefill tok/s | Decode tok/s | Median gap ms | VRAM MiB | Host RSS MiB | J/token | PCIe rx MB/s | CPU cores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C7cold-m0000 | p512 | 3 | 0.945 [0.849–1.313] | 544 [391–605] | 49.0 [39.5–53.4] | 16.43 | 3685 | 31574 | 2.67 | 3895 | 10.3 |
| C7cold-m0000 | p4096 | 3 | 4.606 [4.599–5.110] | 890 [802–892] | 56.0 [48.7–59.9] | 16.54 | 3685 | 31644 | 4.43 | 10785 | 6.6 |
| C7cold-m2048 | p512 | 3 | 0.883 [0.872–1.448] | 581 [354–589] | 74.3 [74.2–74.4] | 12.54 | 5731 | 31584 | 2.58 | 13557 | 1.1 |
| C7cold-m2048 | p4096 | 3 | 4.472 [4.442–4.527] | 917 [906–923] | 69.3 [69.3–69.7] | 14.13 | 5731 | 31653 | 4.45 | 17980 | 1.1 |
| C7cold-m4096 | p512 | 3 | 0.838 [0.837–0.858] | 612 [598–614] | 99.6 [99.6–99.7] | 9.40 | 7779 | 31584 | 2.18 | 8183 | 1.1 |
| C7cold-m4096 | p4096 | 3 | 4.235 [4.225–4.312] | 968 [951–971] | 89.1 [89.0–89.3] | 10.93 | 7779 | 31653 | 4.06 | 13126 | 1.1 |
| C7cold-m8192 | p512 | 3 | 0.853 [0.831–0.889] | 602 [577–617] | 135.3 [135.0–135.4] | 6.76 | 11877 | 31584 | 1.86 | 7478 | 1.1 |
| C7cold-m8192 | p4096 | 3 | 4.248 [4.219–4.351] | 965 [943–972] | 120.9 [120.5–121.0] | 7.72 | 11877 | 31653 | 3.77 | 14836 | 1.2 |

What C7 shows:

- **Yes, caching hot experts on the GPU wins most of the speed back for decode.** At 8 GiB of cache (43 % of the
  19,216 MiB of host experts) decode goes from 56.8 to 150.3 tok/s warm (p512) and 135.3 tok/s cold. Even 2 GiB
  lifts decode to 74.3 tok/s cold, vs 56.8–59.6 without a cache.
- **Same VRAM, two ways to spend it.** C7-m8192 peaks at 11,909 MiB; C6-n24 (16 expert layers on the GPU, 24 in
  RAM) peaks at 11,869 MiB. Decode p512: **150.3 (warm) / 135.3 (cold) vs 79.8 tok/s**. Spending the VRAM on a cache
  of the hot experts beats spending it on whole expert layers.
- With the cache on, the CPU does no expert math: CPU use drops from ~10.7 to ~1.1 cores, PCIe rx goes up (misses are
  copied to the GPU: the log says "0% of the misses on the CPU", `--moe-cache-cpu-share` default 0), and the long
  decode stalls of C6 disappear (decode min–max within 2 %).
- **Prefill does not get the cache benefit when the cache is cold.** C7cold TTFT p4096 4.25 s at 8 GiB vs 4.61 s
  without cache (both after a restart); warm C7 TTFT 2.89 s. The warm number is the "same text again" best case.
  (The research notes say the cache is used only for batches ≤ 32 tokens; I did not check that in the source.)
- The warm/cold gap for decode is small (−3 % at 2 GiB, −6 % at 4 GiB, −10 % at 8 GiB, p512): the cache fills within
  the first tokens of a request. A real chat with changing topics sits somewhere between the two; not measured.

## C6t: thread-count side check (added, not in the plan)

Why the stalls? Hypothesis: `-t 12` gives the CPU expert math every vCPU of the container, so those threads compete
with the CUDA launch thread, the HTTP thread, the harness and the `nvidia-smi` samplers, and a thread that gets
descheduled holds up the others at the next sync point. Test: C6 n=20 (Q4_K_M, IQ4_NL table) with only the thread
count changed (`-t 12/11/10/8/6`, given after the base args, so it overrides `-t 12`). `bench/run_C6t.sh`, no probe.

| Config | Prompt | Runs | TTFT s | Prefill tok/s | Decode tok/s | Median gap ms | VRAM MiB | Host RSS MiB | J/token | PCIe rx MB/s | CPU cores |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C6t-n20-t12 | p512 | 3 | 0.402 [0.402–0.406] | 1280 [1269–1281] | 88.5 [81.5–90.9] | 10.89 | 14224 | 21530 | 1.93 | 98 | 10.7 |
| C6t-n20-t12 | p4096 | 3 | 2.636 [2.567–3.184] | 1557 [1288–1599] | 87.5 [74.4–88.7] | 11.06 | 13721 | 21604 | 3.36 | 13702 | 7.0 |
| C6t-n20-t11 | p512 | 3 | 0.402 [0.399–0.407] | 1280 [1264–1289] | 88.8 [84.9–89.6] | 11.10 | 13721 | 21530 | 1.94 | 102 | 9.9 |
| C6t-n20-t11 | p4096 | 3 | 2.562 [2.562–2.603] | 1602 [1577–1602] | 86.3 [83.7–87.2] | 11.30 | 13721 | 21605 | 3.37 | 9416 | 6.5 |
| C6t-n20-t10 | p512 | 3 | 0.409 [0.402–0.608] | 1257 [845–1280] | 86.6 [85.5–88.7] | 11.34 | 13721 | 21530 | 1.91 | 94 | 9.0 |
| C6t-n20-t10 | p4096 | 3 | 2.564 [2.564–2.565] | 1601 [1600–1601] | 86.9 [85.5–87.0] | 11.32 | 13721 | 21604 | 3.19 | 9732 | 6.0 |
| C6t-n20-t8 | p512 | 3 | 0.407 [0.406–0.410] | 1264 [1253–1269] | 83.7 [83.2–84.0] | 11.77 | 13721 | 21530 | 1.98 | 102 | 7.3 |
| C6t-n20-t8 | p4096 | 3 | 2.567 [2.566–2.574] | 1599 [1595–1600] | 83.0 [78.8–83.0] | 11.89 | 13721 | 21604 | 3.18 | 9318 | 4.9 |
| C6t-n20-t6 | p512 | 3 | 0.412 [0.409–0.416] | 1249 [1236–1257] | 74.5 [74.3–74.8] | 13.22 | 13721 | 21529 | 2.17 | 337 | 5.5 |
| C6t-n20-t6 | p4096 | 3 | 2.573 [2.572–2.573] | 1595 [1595–1596] | 74.3 [73.9–74.6] | 13.26 | 13721 | 21604 | 3.43 | 8374 | 4.0 |

Stalls (gaps > 3x the run's median gap, per run, `results/raw/C6t-gaps.csv`): t12 0/1/9 and 1/1/0, t11 0/0/1 and
1/0/0, **t10, t8, t6: none**. Longest gap: t12 585 ms, t11 109 ms, t10 28 ms.

So the stalls come from using every vCPU. With `-t 10` they are gone and decode is steady (85.5–88.7 tok/s), at the
cost of a 4 % slower median gap (11.34 vs 10.89 ms). Fewer threads than that is slower again (t6: 13.2 ms). All C and
E numbers keep `-t 12` (same as A/B), so their tok/s include these stalls; the median gap and the slope do not.
(The VRAM 14,224 MiB of t12 p512 is a foreign blip, see "Anything odd".)

## Quality (KLD vs the B reference: UD-Q8_K_XL core + BF16 table)

Same method and corpus slice as B (`bench/run_quality_CE.sh`, logs in `results/logs/quality/`). Placement does not
change the weights, so each core ran with whatever placement fits: everything on the GPU except UD-Q8_K_XL, which ran
with `--n-cpu-moe 14` like the reference.

| Core | Table | Mean KLD | Median KLD | 99 % KLD | Same top % | Max RSS GiB (perplexity) | Used in |
|---|---|---|---|---|---|---|---|
| UD-Q4_K_M | Q8_0 | 0.046355 ± 0.000785 | 0.015948 | 0.498035 | 91.369 ± 0.176 | 21.86 | C1 (= B3, measured in B) |
| UD-Q5_K_M | Q8_0 | **0.035702 ± 0.000607** | 0.012234 | 0.390750 | 92.584 ± 0.164 | 21.84 | C2 |
| UD-Q6_K | Q8_0 | **0.032819 ± 0.000587** | 0.010998 | 0.350222 | 92.725 ± 0.163 | 21.90 | C3, C4 |
| UD-Q8_K_XL | Q8_0 | **0.019717 ± 0.000354** | 0.006367 | 0.218095 | 94.388 ± 0.144 | 33.15 (14 expert layers in RAM) | C5 |
| UD-Q8_K_XL | IQ4_NL | 0.028352 ± 0.000544 | 0.009084 | 0.330306 | 93.518 ± 0.154 | 23.61 | (B extra) |
| UD-Q4_K_M | IQ4_NL | 0.049137 ± 0.000843 | 0.016702 | 0.563956 | 91.141 ± 0.178 | 12.32 | C6, C7 (= B1) |

Parsed into `results/raw/quality.jsonl` / `quality-summary.csv` (all A–E quality runs).

## Anything odd

- **Decode with experts on the CPU has rare long stalls.** In every config with N > 0 and no cache, a few
  inter-token gaps per run are 100 ms to 1.2 s instead of ~8–17 ms (`results/raw/C6-gaps.csv`, `C6pass2-gaps.csv`,
  `C-gaps.csv`). They make decode tok/s swing (e.g. C6-n08 p4096: 57.6 to 121.7) while the median gap stays within
  ~2–3 %. N = 0 has none (CPU ~1.2 cores), and the cache configs have none (CPU ~1.1 cores). The server uses
  `-t 12` = every vCPU of the container. See C6t for the thread check. Because of this, the slope uses the median gap,
  and the tables show both.
- **C5 n=7 passed the fit probe and then died.** The probe (start + 4096-token prompt + 16 tokens) peaked at
  32,105 of 32,110 MiB. The measured server then hit `CUDA error: out of memory` in `ggml_cuda_graph_launch_chunk`
  on the first measured request. "It loads" is not "it runs"; at the edge, leave a margin. For E the runner now
  retries N+1 when a measured config does not finish.
- **Full-GPU decode is flat across Q4 → Q6** (C1 184.5, C2 186.2, C3 182.1 tok/s p512; 5.3–5.4 ms/token), even
  though Q6 reads more bytes per token. At ~5.3 ms per token the GPU is far from its bandwidth limit
  (P1 roofline: 1.78 ms for Q4), so per-token overhead, not bytes, sets decode speed when everything is on the GPU.
  C2 is fastest at p4096 (189.8) — inside the noise seen in B.
- **Prefill copies are cheaper than predicted.** If every offloaded layer's experts (470 MB for Q4) were copied for
  every 512-token ubatch, 13.1 ms per layer would mean ~36 GB/s, above the 28.45 GB/s host-to-device measured with
  nvbandwidth. So less than the full layer is moved per ubatch (my guess: only the experts that ubatch routes to).
  Not checked in the source.
- C7cold-m0000 has a longer TTFT than C7-m0000 (0.945 vs 0.671 s at p512): first long request after a restart, as
  in A3r. Compare C7cold rows with each other, not with C7.
- **Something else uses the GPU now and then.** In 7 measured runs across A, B and C, peak VRAM was 0.5–2.5 GiB above
  the same config's other runs (A1 p512 run 2; Bpass2 B3 p4096 run 0; C4-n24 p512 run 0; C6pass2 n12 p4096 runs 0–1;
  C6t t12 p512 runs 1–2; C7cold m0000 p4096 run 2, m4096 p512 run 2). Steps of ~500 MiB look like CUDA contexts. The
  container's `nvidia-smi --query-compute-apps` showed nothing foreign before any run, so it is probably a process
  outside this container that the container cannot see (shared GPU). Those runs stay in the data; their speeds are
  not outliers in an obvious way (e.g. C6t t12 p512: 88.5 and 81.5 vs 90.9 tok/s). The harness's "no foreign GPU
  process" check cannot see such a process; only memory.used shows it.
- Host RSS grows with N, because experts move into pinned host memory: Q4 + IQ4_NL table 12.4 GB at n=0 → 31.6 GB at
  n=40; Q6 + Q8_0 table 22.2 → 46.3 GB; Q8_K_XL n=40 54.9 GB.

## vs prediction (results/PREDICTIONS.md)

- **P5, decode slows roughly linearly with N, ~0.2–0.4 ms per offloaded layer. Held.** Measured 0.275 ms/layer
  (p512) and 0.276 (p4096) from the median gap, linear with R² 0.996. The bandwidth-only number was 0.21 ms
  (15.7 MB at 69.8 GB/s); measured is 1.3x that, i.e. ~57 GB/s effective. It stayed linear all the way to N = 40.
- **P5 roofline table (N = 10 / 20 / 40: ≤ ~260 / 170 / 96 tok/s).** Measured n=8 113.0, n=12 102.5, n=20 90.2,
  n=40 59.6 tok/s (p512). Below every ceiling, as expected; the ceilings were too optimistic because the base
  per-token time is 5.2 ms, not 1.78 ms.
- **P5, prefill falls much faster than decode; TTFT is where expert offload hurts most. Held.** n=40 vs n=0:
  prefill 7.6x slower and TTFT 7.5x longer at p4096 (4.5x at p512), decode 3.2x slower (median gap).
- **P5, ~18 ms per layer per ubatch for prefill. Did not hold, cheaper.** Measured ~13.1 ms (p512, one ubatch) and
  ~11.8 ms (p4096, 94.6 ms over 8 ubatches) per layer.
- **P6, Q4/Q5/Q6 fit fully on the GPU; decode falls in proportion to bytes read (Q6 ~15–25 % slower than Q4); all
  far above 50 tok/s.** Fit: held (Q6 peak 27,675 MiB with the table in RAM). Speed drop: **did not hold**: Q6 was
  −1.3 % (p512) and +3.9 % (p4096) vs Q4, inside run-to-run noise. Above 50 tok/s: held (182–190).
- **P6, Q8_K_XL needs ~8+ GB of experts in RAM (~16+ layers); ~100–170 tok/s ceiling, real 40–90 tok/s.**
  RAM part: ~16+ layers did not hold, it needed **8 layers (8 x 816 MiB = 6.4 GiB of experts)** at `-c 8192` (7 loads but crashes).
  Speed: **held**, 86.5 tok/s p512 / 72.2 p4096 at n=8, 39.4 / 40.1 with every expert in RAM.

## What this does not show

- One box, one model, one engine build. All "fits" numbers are for `-c 8192`, `-np 1`, flash attention on.
- C7's warm numbers are a best case (identical text). C7cold is the worst case for decode within one request. Real
  multi-topic chat was not measured.
- The CPU side is 12 vCPUs of a shared EPYC 7352 with 8-channel DDR4-2400. Spill costs scale with the reader's RAM
  bandwidth and core count; the cache results scale with PCIe bandwidth.

Raw: `results/raw/C.jsonl`, `C6.jsonl`, `C6pass2.jsonl`, `C7.jsonl`, `C7cold.jsonl`, `C6t.jsonl` (+ `-summary.csv`,
`-tokens.jsonl`, `-placement.jsonl`, `-gaps.csv`), `C-fit.jsonl`, `C6-pooled.csv`, `quality_vs_speed.csv`;
logs in `results/logs/` (`C-*`, `C6-*`, `C6pass2-*`, `C7-*`, `C7cold-*`, `C6t-*`).
