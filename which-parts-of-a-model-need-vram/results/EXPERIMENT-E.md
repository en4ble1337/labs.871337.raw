# Experiment E: what do smaller cards get? (24 / 16 / 12 / 8 GB, emulated with a VRAM ballast)

Run 2026-12-05 03:24–04:47 UTC (mainline), 04:47–04:52 UTC (optional ik_llama.cpp check) on `<gpu-host>` (same box
as A–C: RTX 5090 32 GB at 450 W, Gen4 x16, 12 vCPU LXC, 125 GB RAM). The 5090 was capped to a smaller card's
memory by a ballast process that holds VRAM. Question: with the n-gram table in RAM, what is the best way to spend
24, 16, 12 or 8 GB: a smaller core fully on the GPU, the Q4 core with routed experts spilled to RAM, or the Q4 core
with all experts in RAM and the freed VRAM spent on the GPU expert cache?

**Capacity is real; speed is optimistic.** A capped 5090 still has 1.8 TB/s, a 5090's compute and a Gen4 x16 link.
A real 8–16 GB card is slower on the GPU part. The fit results (what loads in N MiB) transfer; the tok/s do not.

## Setup

- Engine: mainline llama.cpp `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f` (build 13001), same as A–C.
- Harness: `bench/vrambench.py` with `--allow-apps 1` (the ballast is the one allowed GPU co-tenant; the teardown
  waits until only the ballast is left). Runner `bench/run_E.sh <budget>`, ballast `bench/ballast.sh`, fit searches
  `bench/fitprobe.py` + `bench/lib_fit.sh`. Optional ik check: `bench/run_Eik.sh 25`.
- Workload as A–C: `/completion`, p512 and p4096, 256 generated tokens, `ignore_eos`, temperature 0, seed 42,
  `cache_prompt=false`, 1 discarded warm-up per prompt, 3 measured runs. Values: median [min–max].
- Table: **IQ4_NL in RAM for every config** (A2 flags). Base command for every E config:

```bash
llama-server -m <core> --ple .../engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file -ngl 99 --fit off -fa on -np 1 \
  -c 8192 -t 12 --no-warmup --seed 42 --cache-ram 0 --no-cache-prompt --spec-type none --host 127.0.0.1 \
  --port 8090 --lazy-mode off --load-mode none -ot per_layer_token_embd=CPU [--n-cpu-moe N] [--moe-cache-mib M]
```

- Configs per budget (labels in the raw files):
  - **E-a** `Ea-<quant>`: largest core that fits fully on the GPU. Tried largest first (Q4_K_M, IQ4_XS, Q3_K_XL,
    IQ3_XXS, Q2_K_XL, IQ2_M, IQ2_XXS, IQ1_M, IQ1_S); a core file > budget + 2 GiB was skipped without a try.
  - **E-b** `Eb-n<N>`: UD-Q4_K_M, minimal `--n-cpu-moe N` (binary search over 0–40).
  - **E-c** `Ec-n<N>-m<M>`: E-b plus the largest `--moe-cache-mib` that fits at the same N (512 MiB steps).
  - **E-c2** `Ec2-n40-m<M>` (added): all experts in RAM (N = 40) plus the largest cache that fits, i.e. spend the
    VRAM on the cache instead of on whole expert layers. Also run with a cold cache (`-cold`: server restarted
    before every run, `--restart-per-run`), because the warm number is a best case (same text every run).
  - **E-d** `Ed-n<N>`: UD-Q6_K, minimal N (24 and 16 GB only).
- "Fits" = server starts with all buffers allocated **and** serves p4096 + 16 tokens (fit probe). After C5-n07
  (passed the probe, then OOM'd), the runner also checks that all 6 measured runs finish, else retries N+1. It
  never had to.
- VRAM column = the server's own share: peak `memory.used` minus `memory.used` right before the server started
  (= ballast + its CUDA context). Host RSS = peak VmRSS of the server.

## Ballast calibration

Target: `memory.free` = budget − 0.5 GiB (± 32 MiB), standing in for what a real card loses to its own CUDA
context and the desktop. `bench/ballast.sh` starts `/opt/vram-ballast/vram-ballast <GiB>`, reads `memory.free`,
corrects and restarts. It converged on the second try every time (`results/raw/E-ballast.jsonl`).

| Budget | Target free MiB | Ballast GiB (try 2) | Free MiB | Used MiB (ballast + its context) |
|---|---|---|---|---|
| 24 GB | 24,064 | 7.363 | 24,064 | 8,047 |
| 16 GB | 15,872 | 15.363 | 15,872 | 16,239 |
| 12 GB | 11,776 | 19.363 | 11,776 | 20,335 |
| 8 GB | 7,680 | 23.363 | 7,680 | 24,431 |

The ik run recalibrated at 12 GB with the same result (19.363 GiB → 11,776 MiB free). Total = 32,111 MiB every time.

## Results (VRAM = server share, ballast subtracted)

KLD = mean KLD vs the B reference (UD-Q8_K_XL core + BF16 table), all with the IQ4_NL table. Decode tok/s median
[min–max] over 3 runs. Median gap = median inter-token gap (steadier than tok/s, see C "Anything odd").

| Budget | Config | VRAM MiB | Host RSS MiB | Decode p512 | Decode p4096 | Median gap p512 ms | TTFT p4096 s | Mean KLD | Same top % |
|---|---|---|---|---|---|---|---|---|---|
| 24 | Ea UD-Q4_K_M (= Eb, N = 0) | 22,735 | 12,414 | 191.9 [191.8–192.3] | 187.9 [187.8–188.2] | 5.14 | 0.560 | 0.0491 | 91.1 |
| 24 | Ed UD-Q6_K n07 | 23,849 | 16,388 | 119.8 [106.9–125.8] | 114.0 [91.2–119.6] | 8.19 | 1.513 | 0.0356 | 92.4 |
| 16 | Ea UD-Q2_K_XL | 15,743 | 12,351 | 197.1 [197.0–197.3] | 193.0 [192.7–193.4] | 5.01 | 0.598 | 0.1167 | 86.2 |
| 16 | Eb Q4 n16 | 15,567 | 19,711 | 95.1 [91.6–99.5] | 97.5 [88.4–97.7] | 9.73 | 2.209 | 0.0491 | 91.1 |
| 16 | Ec2 Q4 n40 + cache 11,776 warm | 15,489 | 31,662 | 165.8 [165.6–165.8] | 157.4 [153.6–157.8] | 6.00 | 2.261 | 0.0491 | 91.1 |
| 16 | Ec2 same, cold cache | 15,457 | 31,619 | 139.4 [139.2–139.7] | 131.1 [130.9–131.3] | 6.53 | 4.317 | 0.0491 | 91.1 |
| 16 | Ed UD-Q6_K n21 | 15,663 | 24,596 | 81.2 [61.8–82.1] | 80.2 [79.8–81.0] | 12.04 | 3.177 | 0.0356 | 92.4 |
| 12 | Ea UD-IQ2_XXS | 11,657 | 12,371 | 201.9 [201.4–201.9] | 197.3 [196.9–197.4] | 4.89 | 0.587 | 0.2365 | 80.3 |
| 12 | Eb Q4 n25 | 11,401 | 23,887 | 79.3 [79.2–81.2] | 74.5 [69.8–77.1] | 12.15 | 3.004 | 0.0491 | 91.1 |
| 12 | Ec2 Q4 n40 + cache 7,680 warm | 11,391 | 31,662 | 147.8 [147.6–148.0] | 130.6 [129.3–131.3] | 6.54 | 2.995 | 0.0491 | 91.1 |
| 12 | Ec2 same, cold cache | 11,359 | 31,619 | 133.0 [132.6–133.1] | 117.6 [117.6–118.1] | 6.91 | 4.305 | 0.0491 | 91.1 |
| 8 | Ea: **nothing fits** (IQ1_S needs a 8,552.77 MiB CUDA0 buffer) | – | – | – | – | – | – | – | – |
| 8 | Eb Q4 n33 | 7,625 | 27,698 | 64.5 [51.0–68.6] | 62.1 [45.0–67.9] | 14.35 | 3.838 | 0.0491 | 91.1 |
| 8 | Ec2 Q4 n40 + cache 3,584 warm | 7,293 | 31,662 | 97.9 [97.3–98.1] | 87.6 [86.8–87.6] | 9.55 | 3.904 | 0.0491 | 91.1 |
| 8 | Ec2 same, cold cache | 7,261 | 31,619 | 92.5 [92.2–92.5] | 83.9 [83.9–84.2] | 10.14 | 4.300 | 0.0491 | 91.1 |
| 12 | **ik_llama.cpp** Q4 n25 (optional) | 10,739 | 25,209 | 78.7 [60.0–83.8] | 79.2 [66.5–79.9] | 11.87 | 7.947 | not measured | – |

E-c (cache on top of the minimal N) did not fit at any budget, not even 512 MiB: the minimal N leaves less than
one 512 MiB step of headroom by definition. At 24 GB E-b is N = 0, so E-c/E-c2 were not run (nothing to cache).

Full tables with TTFT p512, prefill tok/s, J/token, PCIe rx and CPU cores (generated with
`bench/table_CE.py results/raw E24` etc.):

| Config | Prompt | TTFT s | Prefill tok/s | J/token | PCIe rx MB/s | CPU cores |
|---|---|---|---|---|---|---|
| E24 Ea-Q4_K_M | p512 / p4096 | 0.146 / 0.560 | 3554 / 7386 | 1.46 / 1.75 | 4 / 51 | 1.1 / 1.3 |
| E24 Ed-n07 | p512 / p4096 | 0.260 / 1.513 | 1987 / 2717 | 1.65 / 2.98 | 53 / 7100 | 10.8 / 7.7 |
| E16 Ea-Q2_K_XL | p512 / p4096 | 0.138 / 0.598 | 3766 / 6916 | 1.20 / 2.12 | 4 / 6 | 1.1 / 1.4 |
| E16 Eb-n16 | p512 / p4096 | 0.350 / 2.209 | 1469 / 1859 | 1.80 / 3.14 | 1635 / 8956 | 10.8 / 7.1 |
| E16 Ec2-n40-m11776 | p512 / p4096 | 0.406 / 2.261 | 1269 / 1816 | 1.54 / 3.04 | 10 / 5437 | 1.1 / 1.3 |
| E16 Ec2-n40-m11776-cold | p512 / p4096 | 0.830 / 4.317 | 618 / 950 | 1.83 / 3.74 | 6997 / 14310 | 1.1 / 1.2 |
| E16 Ed-n21 | p512 / p4096 | 0.482 / 3.177 | 1066 / 1291 | 2.09 / 3.65 | 100 / 8245 | 10.6 / 6.7 |
| E12 Ea-IQ2_XXS | p512 / p4096 | 0.138 / 0.587 | 3775 / 7044 | 1.21 / 1.94 | 5 / 9 | 1.1 / 1.4 |
| E12 Eb-n25 | p512 / p4096 | 0.467 / 3.004 | 1102 / 1366 | 2.04 / 3.60 | 122 / 8215 | 10.7 / 7.0 |
| E12 Ec2-n40-m7680 | p512 / p4096 | 0.462 / 2.995 | 1114 / 1370 | 1.59 / 3.47 | 1267 / 7283 | 1.1 / 1.2 |
| E12 Ec2-n40-m7680-cold | p512 / p4096 | 0.835 / 4.305 | 614 / 953 | 1.83 / 3.89 | 1808 / 15351 | 1.1 / 1.3 |
| E8 Eb-n33 | p512 / p4096 | 0.658 / 3.838 | 781 / 1069 | 2.41 / 4.14 | 163 / 7594 | 10.6 / 6.9 |
| E8 Ec2-n40-m3584 | p512 / p4096 | 0.604 / 3.904 | 850 / 1051 | 2.11 / 3.98 | 10121 / 15341 | 1.1 / 1.1 |
| E8 Ec2-n40-m3584-cold | p512 / p4096 | 0.836 / 4.300 | 614 / 954 | 2.28 / 4.12 | 10791 / 15719 | 1.1 / 1.2 |
| Eik ik-n25 | p512 / p4096 | 1.060 / 7.947 | 485 / 516 | 2.26 / 4.45 | 95 / 170 | 11.6 / 11.4 |

Calculated from the tables above (not separate measurements):

- Cache vs plain spill at the same budget (p512 decode, warm / cold): 16 GB 1.74x / 1.47x, 12 GB 1.86x / 1.68x,
  8 GB 1.52x / 1.43x. The cache configs also drop CPU use from ~10.7 to ~1.1 cores and have no stalls.
- Warm-cache TTFT p4096 equals the plain-spill TTFT (2.26 vs 2.21 s at 16 GB, 3.00 vs 3.00 at 12, 3.90 vs 3.84 at 8).
  Cold it is ~4.3 s at every budget, close to C6-n40 (4.44 s): prefill with a cold cache uploads the experts it needs.
- Cache size as a share of the 19,216 MiB of host experts: 61 % (16 GB), 40 % (12 GB), 19 % (8 GB).
- At 32 GB without ballast, C7 m8192 gave 150.3 tok/s warm at 11,909 MiB; E12 m7680 gives 147.8 at 11,391 MiB.
  Consistent: the ballast itself does not slow anything down.

## Buffers per config (from the `-v` probe start, MiB)

| Config | CUDA0 model | CUDA_Host model (pinned) | CPU model (table) | CUDA0 compute | MoE cache (CUDA0) |
|---|---|---|---|---|---|
| E24 Ea-Q4_K_M | 21,657.78 | 333.44 | 10,986.57 | 157.23 | – |
| E24 Ed-n07 (Q6) | 22,619.78 | 4,331.85 | 10,986.57 | 296.74 | – |
| E16 Ea-Q2_K_XL | 14,665.32 | 272.81 | 10,986.57 | 157.23 | – |
| E16 Eb-n16 | 14,361.78 | 7,629.44 | 10,986.57 | 262.74 | – |
| E16 Ec2-n40-m11776 | 2,441.78 | 19,549.44 | 10,986.57 | 284.74 | 11,776 requested |
| E16 Ed-n21 (Q6) | 14,411.78 | 12,539.85 | 10,986.57 | 296.74 | – |
| E12 Ea-IQ2_XXS | 10,578.81 | 272.81 | 10,986.57 | 157.23 | – |
| E12 Eb-n25 | 10,185.78 | 11,805.44 | 10,986.57 | 262.74 | – |
| E12 Ec2-n40-m7680 | 2,441.78 | 19,549.44 | 10,986.57 | 284.74 | 7,680 requested |
| E8 Eb-n33 | 6,375.78 | 15,615.44 | 10,986.57 | 284.74 | – |
| E8 Ec2-n40-m3584 | 2,441.78 | 19,549.44 | 10,986.57 | 284.74 | 3,584 requested |
| Eik ik-n25 | 9,273.78 | 23,704.01 (incl. the table) | – | 489.00 | – |

All mainline configs: KV 200 + RS 63.09 MiB on CUDA0, CUDA_Host compute 22.25, output 0.95. ik: KV 253.88,
CUDA_Host compute 48.59.

## Fit searches (`results/raw/E<budget>-fit.jsonl`, every try incl. failures)

| Budget | Search | Tries (fit = ✓) | Result |
|---|---|---|---|
| 24 | E-a | Q4_K_M ✓ | Q4_K_M |
| 24 | E-b | n20 ✓, n10 ✓, n05 ✓, n02 ✓, n01 ✓, n00 ✓ | N = 0 (= E-a) |
| 24 | E-d Q6 | n20 ✓, n10 ✓, n05 ✗ (23,743.78 MiB alloc), n08 ✓, n07 ✓, n06 ✗ (296.74 MiB compute alloc) | N = 7 |
| 16 | E-a | IQ3_XXS ✗ (15,669.95 MiB alloc), Q2_K_XL ✓ | Q2_K_XL (IQ4_XS, Q3_K_XL skipped: file > 18 GiB) |
| 16 | E-b | n20 ✓, n10 ✗, n15 ✗ (262.74 MiB compute), n18 ✓, n17 ✓, n16 ✓ | N = 16 |
| 16 | E-c at n16 | m8192 … m512 all ✗ | none |
| 16 | E-c2 | m8192 ✓, m12288 ✗ (CUDA OOM at run), m10240 ✓, m11264 ✓, m11776 ✓ | 11,776 |
| 16 | E-d Q6 | n20 ✗, n30 ✓, n25 ✓, n23 ✓, n22 ✓, n21 ✓ | N = 21 |
| 12 | E-a | IQ2_XXS ✓ | IQ2_XXS (larger cores skipped: file > 14 GiB) |
| 12 | E-b | n20 ✗, n30 ✓, n25 ✓, n23 ✗ (160 MiB alloc), n24 ✗ (started, then `CUDA error: out of memory` in the request) | N = 25 |
| 12 | E-c at n25 | m8192 … m512 all ✗ | none |
| 12 | E-c2 | m8192 ✗ (CUDA OOM), m4096 ✓, m6144 ✓, m7168 ✓, m7680 ✓ | 7,680 |
| 8 | E-a | IQ1_S ✗ (8,552.77 MiB alloc) | none (IQ1_M skipped: file > 10 GiB) |
| 8 | E-b | n20 ✗, n30 ✗, n35 ✓, n33 ✓, n32 ✗ (63.09 MiB RS alloc) | N = 33 |
| 8 | E-c at n33 | m8192 … m512 all ✗ | none |
| 8 | E-c2 | m8192 ✗, m4096 ✗ (CUDA OOM), m2048 ✓, m3072 ✓, m3584 ✓ | 3,584 |
| 12 (ik) | ik E-b | n25 ✓ (attempt 3) | N = 25 |

## Quality (KLD vs the B reference: UD-Q8_K_XL core + BF16 table)

Same method and corpus slice as B/C (`bench/run_quality_CE.sh`, logs in `results/logs/quality/`): `llama-perplexity
--kl-divergence`, wikitext-2 test, `-c 512 --chunks 100`. Every core with the IQ4_NL table in RAM, fully on the GPU.
Run for every E-a candidate, not just the winners, so the size/quality curve is complete.

| Core (+ IQ4_NL table) | Core file GB | Mean KLD | 99 % KLD | Same top % | Used in |
|---|---|---|---|---|---|
| UD-IQ1_S | 9.75 | 0.3643 | 3.1026 | 75.8 | (8 GB E-a candidate, did not fit) |
| UD-IQ1_M | 10.83 | 0.2875 | 2.5406 | 78.3 | – |
| UD-IQ2_XXS | 11.88 | 0.2365 | 2.2134 | 80.3 | E12 Ea |
| UD-IQ2_M | 15.09 | 0.1352 | 1.3653 | 84.9 | – |
| UD-Q2_K_XL | 16.16 | 0.1167 | 1.2324 | 86.2 | E16 Ea |
| UD-IQ3_XXS | 17.21 | 0.0948 | 0.9699 | 87.5 | (16 GB E-a candidate, did not fit) |
| UD-Q3_K_XL | – | 0.0700 | 0.6913 | 89.2 | – |
| UD-IQ4_XS | – | 0.0671 | 0.7411 | 90.0 | – |
| UD-Q4_K_M | 23.66 | 0.0491 | 0.5640 | 91.1 | E-b, E-c2 (all budgets) |
| UD-Q6_K | 29.19 | 0.0356 | 0.3772 | 92.4 | E-d |

Placement does not change the weights, so one KLD per core covers every N / cache variant. Not measured on ik.
Parsed into `results/raw/quality.jsonl` / `quality-summary.csv`.

## Anything odd

- **The cache cannot sit on top of the minimal N.** Minimal N means "the last layer that still fits", so there is
  never a free 512 MiB left. The useful cache config is the opposite one: all experts in RAM, VRAM spent on the cache
  (E-c2). It beat spilling whole layers at every budget, and it wins most where the budget is mid-sized (12–16 GB).
- **The cache is sized against the host experts.** At n16 a requested 8,192 MiB cache tried to allocate 7,299.56 MiB
  (`E16-fit.jsonl`, Ec-n16-m8192): the cache does not grow beyond what there is to cache.
- **Edge configs fail late, not early.** E12 Eb-n24 and the E-c2 tries one step above the winner (m12288 at 16 GB,
  m8192 at 12, m4096 at 8) allocated all buffers, started, and then died with `CUDA error: out of memory` during the
  4096-token probe request. The probe caught them, which is why it serves a real request. The chosen configs left
  72–420 MiB of the 32,110 MiB free at the probe's peak (E8 Eb-n33: 72 MiB).
- **Spill configs still have the decode stalls from C** (gaps of 0.1–1.9 s, `E*-gaps.csv`): e.g. E8 Eb-n33 p4096
  run 0 had 7 stalls, 1.86 s in total, which is why its min is 45.0 tok/s. The cache configs have none (CPU ~1.1
  cores instead of ~10.7). Same `-t 12` cause as in C (see C6t).
- **Q2_K_XL fit in 16 GB, IQ3_XXS did not**, although IQ3_XXS is the smaller quant name: its file is 1 GB bigger
  (17.2 vs 16.2 GB). Sort by bytes, not by name.
- **No foreign VRAM blips in the measured E runs** (VRAM spread within each config ≤ 200 MiB). One fit try had less
  free VRAM than calibrated (E24 Eb-n10: 22,534 instead of 24,064 MiB free before start); it still fit and was not a
  measured run. `wait_free_restored()` (waits until free VRAM is back at the calibrated value before each measured
  start) never had to wait.
- **ik_llama.cpp took three attempts.** (1) Every start failed with `couldn't bind to server socket`: port 8090 still
  had TIME_WAIT sockets from the mainline runs (`raw/Eik-fit-attempt1-portbind.jsonl`, `logs/runners/
  Eik-run-attempt1-portbind.txt`). Fix: port 8091 (`VRAMBENCH_PORT`), wait until no socket uses it, no `-v` probe
  start. (2) `--ngram-file` (ik's `--ple`) failed with `tensor 'per_layer_token_embd.weight' is in both the model and
  the n-gram file`: ik also auto-loads the core's own shard 00002, which holds the IQ4_NL table
  (`raw/Eik-fit-attempt2-ngramfile.jsonl`, `logs/Eik-ik-n*-fit-verbose-attempt2-ngramfile.log`). (3) Without
  `--ngram-file` it worked: the table comes from `UD-Q4_K_M/...-00002-of-00002.gguf` (checked before the run: the two files
  differ only in 3 split-numbering header bytes). The runner stdout of attempt 3 was lost (sent to /dev/null by
  mistake); the jsonl, fit record and server logs are complete.
- **ik vs mainline at 12 GB, same N = 25:** decode the same (78.7 vs 79.3 tok/s p512; median gap 11.87 vs 12.15 ms),
  but prefill 2.3–2.6x slower (485 / 516 vs 1,102 / 1,366 tok/s) and TTFT p4096 7.95 vs 3.00 s. PCIe rx during
  p4096 is 170 MB/s on ik vs 8,215 MB/s on mainline, and ik uses 11.4 cores vs 7.0: ik does prefill of the
  host-side experts on the CPU, mainline copies them to the GPU. ik's CUDA0 model buffer is 912 MiB smaller
  (9,273.78 vs 10,185.78) at the same N; not investigated. ik engine: build 5376, commit `0ca5f15b`, `-nmm` (no mmap)
  in place of `--load-mode none`; its `-ot per_layer_token_embd=CPU` puts the table in pinned CUDA_Host memory.

## vs prediction (results/PREDICTIONS.md, P7)

- **24 GB: Q4_K_M core on the GPU, table in RAM, same speed as uncapped. Held.** It fits at N = 0 (22,735 MiB) and runs
  191.9 / 187.9 tok/s vs 191.6 for C6-n00 without ballast.
- **16 GB: Q4 with ~16–20 expert layers in RAM, or IQ2_M/Q2 fully on the GPU; speed vs quality is the key trade-off.
  Held**, with numbers: Q2_K_XL fully on GPU 197.1 tok/s at KLD 0.117; Q4 with 16 layers in RAM 95.1 tok/s at KLD
  0.049. The prediction missed the third option, which beats plain spill: Q4 + all experts in RAM + 11.5 GiB cache,
  165.8 warm / 139.4 cold tok/s at KLD 0.049, but TTFT p4096 2.3–4.3 s vs 0.6 s for Q2.
- **12 GB: IQ2_XXS won't fit with context. Did not hold.** It fits fully (11,657 MiB server share, 11,776 free) and
  is the fastest config at 12 GB (201.9 tok/s), at the worst quality measured in E (KLD 0.237). **Q2/Q4 + heavy
  offload, ~60–120 tok/s ceiling: held for plain spill** (Q4 n25 79.3 tok/s); the cache config goes above the
  ceiling (147.8 warm / 133.0 cold), because the ceiling assumed experts are read from RAM every token.
- **8 GB: IQ1_S does not fit; must offload experts. Held** (IQ1_S needs a 8,552.77 MiB buffer, 7,680 MiB free).
  Minimal N for Q4 was 33. **~96 tok/s ceiling, real much lower: held for plain spill** (64.5); the cache config
  reaches it (97.9 warm / 92.5 cold).
- **Headline: an 8 GB card can run the full Q4 model at usable decode speed, prefill/TTFT is the pain point. Held.**
  64.5 (spill) to 97.9 (cache, warm) tok/s at the Q4 core's quality, but TTFT p4096 3.8–4.3 s vs 0.56 s for Q4
  fully on a 24 GB card, and the host needs ~28–32 GB of RAM for it.

## What this does not show

- A real 8–16 GB card. Fit numbers transfer; speed does not (5090 bandwidth and compute, Gen4 x16).
- One box, one model, `-c 8192`, `-np 1`. More context or slots means more VRAM per config and a higher minimal N.
- Warm-cache numbers are a best case (identical text each run); cold is the worst case for one request. Real
  multi-topic chat sits in between and was not measured.
- The CPU side is 12 vCPUs of a shared EPYC 7352 with 8-channel DDR4-2400. Spill speed scales with RAM bandwidth
  and core count; cache speed with PCIe bandwidth.

Raw: `results/raw/E24.jsonl`, `E16.jsonl`, `E12.jsonl`, `E8.jsonl`, `Eik.jsonl` (+ `-summary.csv`, `-tokens.jsonl`,
`-placement.jsonl`, `-gaps.csv`, `-fit.jsonl`), `E-ballast.jsonl`, `Eik-fit-attempt1-portbind.jsonl`,
`Eik-fit-attempt2-ngramfile.jsonl`, `quality_vs_speed.csv` (one row per config across A–E); logs in `results/logs/`
(`E24-*`, `E16-*`, `E12-*`, `E8-*`, `Eik-*`, `runners/E*-run.txt`, `quality/`).
