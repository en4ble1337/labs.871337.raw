# Predictions (written BEFORE any benchmark ran)

Written 2026-12-04, before experiments A–E. Do not edit after results come in.
Corrections go in REPORT.md, next to the measured value.

## Inputs

| Input | Value | Source |
|---|---|---|
| GPU memory bandwidth | 1792 GB/s | RTX 5090 spec sheet (NOT measured) |
| Host RAM bandwidth | 69.8 GB/s | STREAM Triad, median of 3, 12 threads (measured) |
| PCIe host->device | 28.45 GB/s | nvbandwidth pinned CE, median of 3 (measured) |
| NVMe sequential read | ~4.0 GB/s | fio 1M QD16, 1 run (measured) |
| NVMe random 4k QD1 | 50 µs mean, 19.7k IOPS | fio, 1 run (measured) |
| NVMe random 4k QD32x4 | 205k IOPS | fio, 1 run (measured) |
| Per-token reads | from `results/inventory-UD-Q4_K_M.txt` | calculated |

Model facts used (UD-Q4_K_M, calculated by `bench/inventory.py`):
- Read per token, all classes: 3190 MB. Hot dense parts (read/stored = 1):
  ~2.56 GB stored, ~2.56 GB read per token (80% of all reads).
- Routed experts: 20.15 GB stored, 630 MB read per token (~15.7 MB per layer).
- N-gram table: 11.52 GB stored, 16 rows x 72 B ≈ 1.15 KB read per token.

## P1. Roofline ceiling, all weights on GPU (Q4 core + table)
Bandwidth-only ceiling: 1.78 ms/token -> **at most ~560 tok/s**.
Expect real decode far below this (small 3B-active model: kernel launch and
sync overhead dominate, not bandwidth). Guess: 150–300 tok/s.
The useful thing is the *ratio* between placements, not this ceiling.

## P2. Table in RAM vs table on GPU (A2 vs A1)
Bytes moved per token: ~1.15 KB lookup + ~8 KB of dequantized rows to the GPU.
At 28 GB/s that is < 1 µs of transfer. The cost is a CPU step + sync.
**Prediction: decode within 5% of A1. TTFT within 10%.**
VRAM saved: 11.5 GB (IQ4_NL table).

## P3. Table on SSD (A3 warm / A4 cold)
Warm (pages already in page cache): same as A2 (it is RAM then).
**A3 prediction: within 5% of A2.**
Cold: 16 random 4k reads per token. At QD1 50 µs each and serial,
worst case +0.8 ms/token. If reads are issued in parallel, much less.
**A4 prediction: first tokens up to ~15–40% slower decode, recovering as the
cache warms. Prefill hit is larger: a 4K-token prompt = ~64K random reads ->
~0.3 s extra TTFT at 205k IOPS, more if issued serially (up to ~3 s).**

## P4. Table precision (B1–B4)
Lookup bytes per token grow with precision (BF16 row = 256 B vs 72 B),
still ~4 KB per token. **Prediction: decode speed flat (within 5%) across
IQ4_NL -> BF16. RAM use: +11.5 / 15.4 / 21.8 / 41 GB. Quality: small or no
gain; unknown — this is the real question B answers.**

## P5. Expert offload (`--n-cpu-moe N`, table in RAM)
Roofline with experts computed on CPU from RAM at 69.8 GB/s:
| Expert layers in RAM | VRAM saved (Q4) | ceiling ms/token | ceiling tok/s |
|---|---|---|---|
| 0 | 0 | 1.78 | ~560 |
| 10 | ~5.0 GB | 3.82 | ~260 |
| 20 | ~10.1 GB | 5.91 | ~170 |
| 40 (all) | ~20.2 GB | 10.45 | ~96 |
Each offloaded expert layer adds ~0.21 ms/token (15.7 MB / 69.8 GB/s).
**Prediction: decode slows roughly linearly with N, ~0.2–0.4 ms per layer
(real CPU matmul on 12 vCPUs will not reach STREAM bandwidth).**
The 12-vCPU limit may make CPU compute, not RAM bandwidth, the bottleneck.

Prefill with experts in RAM: llama.cpp copies expert weights to the GPU for
big batches. Per layer ~0.5 GB at 28.45 GB/s ≈ 18 ms per layer per ubatch.
**Prediction: prefill (tok/s) falls much faster than decode as N grows.
TTFT is where expert offload hurts most.**

## P6. Bigger cores (C1–C5, table Q8_0 in RAM)
Hot dense parts grow with quant precision; experts dominate size.
- Q4_K_M, Q5_K_M, Q6_K cores fit fully on GPU. **Prediction: decode falls
  roughly in proportion to bytes read per token (Q6 maybe ~15–25% slower
  than Q4), all far above "usable" (>50 tok/s).**
- Q8_K_XL core (40.5 GB) needs ~8+ GB of experts in RAM (~16+ layers).
  **Prediction: ~100–170 tok/s ceiling, real maybe 40–90 tok/s.**

## P7. Small cards (E, VRAM capped with ballast)
Capacity is exact; speed is optimistic (a capped 5090 still has 1.8 TB/s).
| Budget | Best guess config | Predicted |
|---|---|---|
| 24 GB | Q4_K_M core on GPU, table in RAM | same speed as uncapped Q4 (fits) |
| 16 GB | Q4 with ~16–20 expert layers in RAM, or IQ2_M/Q2 core fully on GPU | Trade-off: speed (small core) vs quality (bigger core + offload). This is the key result. |
| 12 GB | IQ2_XXS core (11.9 GB) won't fit with context; Q2/Q4 + heavy expert offload | ~60–120 tok/s ceiling |
| 8 GB | IQ1_S core (9.75 GB) does NOT fit; must offload experts. Q4 with all experts in RAM needs ~3–4 GB VRAM for hot parts | ~96 tok/s ceiling, real much lower |
**Headline prediction: with the table in RAM and experts spilled, an 8 GB card
can run the full Q4 model at usable decode speed, because ~80% of per-token
reads are in ~2.5 GB of hot weights. Prefill/TTFT will be the pain point.**

## What would prove the thesis wrong
- A2 is much slower than A1 (>15%): table lookup on the CPU is not "free".
- Decode speed does not track bytes-read-per-token across placements.
- Expert offload hurts decode far more than the bandwidth model says
  (would mean sync/launch overhead, not bandwidth, decides placement).
