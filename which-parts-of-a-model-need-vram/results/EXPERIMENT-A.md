# Experiment A: where should the n-gram table live?

Run 2026-12-05 00:10–00:34 UTC on `<gpu-host>` (RTX 5090 32 GB at 450 W, Gen4 x16,
12 vCPU LXC, 125 GB RAM, Samsung 990 PRO under LVM-thin). One variable: where the
n-gram table (`per_layer_token_embd.weight`) lives. Core and table precision fixed.

## Setup

- Engine: mainline llama.cpp `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f` (build 13001).
- Core: `UD-Q3_K_XL` shard 00001 (sha256 `3ecae346a732f093...`), all 40 layers on the GPU (`-ngl 99`).
- Table: `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (sha256 `da740466adc6ca45...`), 10,986 MiB, via `--ple`.
- Q3_K_XL was enough for A1: core + table + context fit (29,713 MiB after load, 29,799 peak). No need to drop to Q2.
- Harness: `bench/vrambench.py`, runner `bench/run_A.sh` (+ `bench/run_A_extra.sh` for A1b/A2b).
- Workload: `/completion` endpoint (no chat template), prompts `bench/prompts/p512.txt` (512 tokens) and
  `p4096.txt` (4096 tokens), 256 generated tokens, `ignore_eos`, temperature 0, seed 42, `cache_prompt=false`.
  1 discarded warm-up per prompt, then 3 measured runs. Values: median [min–max].
- GPU idle and no foreign GPU process before every run (checked by the harness; it never had to wait).
  1-min load average before runs: 1.31–3.08 (our own server threads included).

Base command (all configs):

```bash
llama-server -m <core> --ple <table> -ngl 99 --fit off -fa on -np 1 -c 8192 -t 12 --no-warmup --seed 42 \
  --cache-ram 0 --no-cache-prompt --spec-type none --host 127.0.0.1 --port 8090 <placement flags>
```

| Config | Table lives in | Placement flags | Buffer the log shows for the table |
|---|---|---|---|
| A1 | VRAM | `--lazy-mode off -ot per_layer_token_embd=CUDA0` | CUDA0 (model buffer 28,702.9 MiB) **plus a 11,000.8 MiB CUDA_Host compute buffer** |
| A2 | RAM, private copy | `--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU` | CPU 10,986.57 MiB (IQ4_NL "cannot be used with preferred buffer type CUDA_Host, using CPU instead") |
| A2m | RAM, mmap | `--lazy-mode off -ot per_layer_token_embd=CPU` | CPU_Mapped 11,259.38 MiB (table + token_embd) |
| A3 | SSD, page cache warm | `--lazy-mode on` | CPU_Mapped 11,259.38 MiB, "lazy read enabled", "enabling prefetch" |
| A3r | same as A3, server restarted before each run | `--lazy-mode on`, harness `--restart-per-run` | same as A3 |
| A4 | SSD, cold | `--lazy-mode on`, harness `--restart-per-run --evict <table>` | same as A3 |
| A1b (extra) | VRAM, Q5_1 table, UD-Q2_K_XL core | `--lazy-mode off -ot per_layer_token_embd=CUDA0` | CUDA0 29,314.09 MiB, CUDA_Host compute only 18.25 MiB |
| A2b (extra) | RAM, Q5_1 table, UD-Q2_K_XL core | `--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU` | CUDA_Host (pinned) 14,921.58 MiB |

Buffer sizes come from a separate `-v` start of the same command (`results/logs/A-<cfg>-probe-verbose.log`);
the non-verbose server log does not print them.

A4 method: `vmtouch -e` cannot evict pages that a running process has mapped (tested: 1.67 % resident before
and after `vmtouch -e` with the server up). So for A4 the harness stops the server, runs `vmtouch -e` on the
table (0 % resident, checked), restarts the server, sends a 5-token warm-up ("The capital of France is", 8
tokens out), then measures. Table residency right before the measured run: 0.00679 %. A3r is the same
procedure without the eviction, so **A4 vs A3r isolates the cold page cache**. A3 vs A2 is the warm case.

## Results

| Config | Prompt | TTFT s | Prefill tok/s | Decode tok/s | Peak VRAM MiB | Host RSS MiB (anon / file / shmem) | J/token | GPU util % | PCIe rx / tx MB/s | CPU cores | Disk read MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | p512 | 0.957 [0.956–0.959] | 536 [535–537] | 2.4 [2.4–2.5] | 29799 | 12271 (802 / 456 / 11013) | 39.36 [39.32–39.39] | 99 | 0 / 31387 | 1.00 | 0.0 [0.0–0.0] |
| A1 | p4096 | 4.262 [4.245–4.280] | 962 [958–966] | 2.4 [2.4–2.4] | 29799 | 12341 (872 / 457 / 11013) | 41.69 [41.33–41.72] | 99 | 1 / 31008 | 1.01 | 0.0 [0.0–0.1] |
| A2 | p512 | 0.145 [0.145–0.152] | 3571 [3413–3587] | 194.5 [193.9–194.9] | 18799 | 12298 (11807 / 184 / 307) | 1.29 [1.11–1.33] | 51 | 4 / 110 | 1.16 | 0.0 [0.0–0.0] |
| A2 | p4096 | 0.607 [0.578–0.756] | 7151 [6813–7161] | 190.1 [189.4–190.1] | 18799 | 12372 (11881 / 184 / 307) | 2.04 [1.70–2.22] | 48 | 50 / 90 | 1.35 | 0.0 [0.0–0.0] |
| A2m | p512 | 0.153 [0.151–0.155] | 3402 [3341–3433] | 194.9 [194.4–195.1] | 18799 | 12298 (820 / 11443 / 34) | 1.42 [1.25–1.58] | 56 | 4 / 110 | 1.19 | 0.0 [0.0–0.0] |
| A2m | p4096 | 0.632 [0.597–0.649] | 6534 [6373–6920] | 190.1 [189.9–190.4] | 18799 | 12372 (895 / 11443 / 34) | 2.28 [2.27–2.44] | 71 | 8 / 87 | 1.81 | 0.0 [0.0–0.0] |
| A3 | p512 | 0.159 [0.155–0.161] | 3253 [3214–3362] | 193.8 [193.6–194.0] | 18799 | 1897 (820 / 1043 / 34) | 1.34 [1.27–1.42] | 50 | 5 / 110 | 1.18 | 0.0 [0.0–0.0] |
| A3 | p4096 | 0.614 [0.593–0.650] | 6735 [6357–6979] | 189.5 [189.4–189.6] | 18799 | 4424 (895 / 3496 / 34) | 2.40 [2.04–2.42] | 74 | 7 / 99 | 1.44 | 0.0 [0.0–0.0] |
| A3r | p512 | 0.347 [0.342–0.348] | 1485 [1483–1508] | 192.5 [192.3–192.7] | 18791 | 1867 (797 / 1036 / 34) | 1.31 [1.29–1.34] | 33 | 4 / 109 | 1.15 | 0.0 [0.0–0.0] |
| A3r | p4096 | 0.855 [0.824–0.871] | 4821 [4733–5004] | 186.8 [186.5–187.1] | 18791 | 3980 (865 / 3080 / 34) | 2.09 [1.75–2.15] | 36 | 50 / 84 | 1.57 | 0.0 [0.0–0.0] |
| A4 | p512 | 0.429 [0.410–0.443] | 1197 [1161–1255] | 185.9 [185.3–186.2] | 18791 | 1326 (797 / 495 / 34) | 1.31 [1.24–1.42] | 28 | 4 / 110 | 1.14 | 39.8 [39.8–39.8] |
| A4 | p4096 | 1.356 [1.321–1.451] | 3033 [2833–3114] | 181.3 [181.0–181.8] | 18791 | 1545 (866 / 645 / 34) | 2.47 [2.16–2.57] | 53 | 32 / 56 | 1.46 | 198.2 [198.2–198.2] |
| A1b | p512 | 0.153 [0.142–0.153] | 3407 [3390–3640] | 197.3 [196.7–197.3] | 30381 | 1322 (834 / 458 / 30) | 1.26 [1.25–1.32] | 38 | 4 / 110 | 1.15 | 0.0 [0.0–0.0] |
| A1b | p4096 | 0.677 [0.603–0.681] | 6101 [6067–6858] | 192.7 [192.4–192.8] | 30381 | 1396 (908 / 458 / 30) | 2.15 [1.56–2.25] | 64 | 50 / 84 | 1.68 | 0.0 [0.0–0.0] |
| A2b | p512 | 0.139 [0.138–0.149] | 3752 [3476–3766] | 198.0 [197.9–198.2] | 15775 | 15974 (834 / 184 / 14956) | 1.36 [1.12–1.43] | 51 | 4 / 146 | 1.16 | 0.0 [0.0–0.0] |
| A2b | p4096 | 0.584 [0.582–0.610] | 7078 [6785–7110] | 193.0 [192.1–193.3] | 15775 | 16049 (908 / 185 / 14956) | 2.34 [1.85–2.41] | 75 | 189 / 85 | 1.35 | 0.0 [0.0–0.0] |

Notes on the columns: Host RSS = peak VmRSS of llama-server (anon / file-mapped / shmem; pinned CUDA host
memory shows up as shmem). J/token = GPU energy over the whole request (prefill + decode) / 256, from
`power.draw.instant` sampled every 200 ms, so short runs are coarse. PCIe rx/tx from `nvidia-smi dmon` at 1 s.
Disk read = `/proc/diskstats` delta of the model disk (same as `/proc/<pid>/io` read_bytes here).
Major page faults (process and system) were 0 in every run, including A4: the cold rows came in through the
prefetch (`madvise`) path, not as major faults.

Same output text in every config for a given prompt (output sha256 `468c104b...` for p512, `79011b14...` for
p4096, A1 through A4). Placement did not change the result, only the speed.

Decode over the 256 tokens (mean inter-token gap, ms, from streaming timestamps, `results/raw/A-tokens.jsonl`):

| Config | p512 tokens 1–16 / 129–255 | p4096 tokens 1–16 / 129–255 |
|---|---|---|
| A3r (warm, restarted) | 6.04–6.05 / 5.13–5.14 | 6.93–7.00 / 5.23–5.25 |
| A4 (cold, restarted) | 6.23–6.29 / 5.28–5.30 | 7.18–7.23 / 5.37–5.39 |

A4 read 39.8 MB in 9,548 reads (p512) and 198.2 MB in 47,575 reads (p4096) per run. The table was 0.35 % and
1.73 % resident after those runs. The slowdown does not fade over the 256 tokens: every new token makes new
n-grams, so its rows are new cold reads.

## Anything odd

- **A1 is a disaster, and not because of the hardware.** With the IQ4_NL table in VRAM, decode is 2.44 tok/s
  (A2: 194.5). `nvidia-smi dmon` shows ~31 GB/s device-to-host the whole time, GPU "util" 99 % at ~96 W.
  `GGML_SCHED_DEBUG=2` (`results/logs/A1-sched-debug-excerpt.log`) shows the table lookup (`GET_ROWS`) in a
  CPU split whose input is the whole `per_layer_token_embd.weight (10986)`. Cause in the source:
  `ggml-cuda.cu` only allows `GET_ROWS` on IQ4_NL when `ne[0] % QK_K == 0` (256); this table's rows are 128
  wide. So the scheduler copies the full 11 GB table from VRAM to a CPU buffer (the 11,000.8 MiB CUDA_Host
  compute buffer) for every graph: ~0.41 s per token. This is a runtime gap for this one type and row width,
  not a property of "table on GPU".
- **A1b/A2b (added because of A1).** Q5_1 has a CUDA `GET_ROWS` kernel. With a Q5_1 table, VRAM and RAM are
  the same speed: decode 197.3 vs 198.0 tok/s (p512), 192.7 vs 193.0 (p4096). The VRAM copy costs 14,606 MiB
  more VRAM (30,381 vs 15,775 MiB peak). Different core (UD-Q2_K_XL, the only one with room for a Q5_1 table),
  so compare A1b with A2b only, not with A1–A4.
- A3r is slower than A3 on prefill (TTFT 0.347 vs 0.159 s at p512). That is the first long request after a
  fresh start, not the disk (the table was 100 % cached). That is why A4 is compared with A3r.
- With `--load-mode none`, the IQ4_NL table goes to a plain CPU buffer, but Q5_1/Q8_0/BF16 tables go to pinned
  CUDA_Host memory (A2b, and all of B2–B4). Same flags, different buffer type, depending on the table type.
- In lazy mode `-ot per_layer_token_embd=...` is not applied to the table (no override line in the probe log).

## GPU memory bandwidth (measured once, before A)

`nvbandwidth` v1.0.0, 3 runs, GPU idle (`deploy/logs/gpu-bandwidth.txt`): **device_local_read_sm 1,705.95 GB/s**
(median; 95 % of the 1,792 GB/s spec), device_local_write_sm 1,693.91, device_local_copy (CE) 1,528.61,
device_local_copy_sm 1,524.76. The copy tests count read + write traffic (2 x size), per the nvbandwidth source.
Read bandwidth is the one that matters for decode.

## vs prediction (results/PREDICTIONS.md)

- **P2, A2 vs A1: decode within 5 %, TTFT within 10 %. Did not hold.** A2 (RAM) was 80x faster than A1 (VRAM):
  194.5 vs 2.44 tok/s decode, TTFT 0.145 vs 0.957 s (p512) and 0.607 vs 4.262 s (p4096). The prediction was
  about link bytes; the real cost was a missing GPU kernel that forced an 11 GB copy per token. With a table
  type that has the kernel (A1b vs A2b, Q5_1), decode held (RAM within +0.4 % / +0.2 % of VRAM). TTFT held for
  p512 (RAM 9 % faster) but not for p4096 (RAM 14 % faster: 0.584 vs 0.677 s; ranges 0.582–0.610 vs 0.603–0.681
  overlap slightly). VRAM saved by moving the IQ4_NL table: 11,000 MiB peak (29,799 vs 18,799), as predicted (11.5 GB).
- **P3, A3 within 5 % of A2. Held.** Decode 193.8 vs 194.5 (-0.4 %) and 189.5 vs 190.1 (-0.3 %). TTFT 0.159 vs
  0.145 s (+10 %) at p512, 0.614 vs 0.607 s (+1 %) at p4096.
- **P3, A4: first tokens 15–40 % slower decode, recovering; ~0.3 s (up to ~3 s) extra TTFT at 4K. Partly held.**
  Decode was only 3.4 % and 2.9 % slower than A3r (185.9 vs 192.5 and 181.3 vs 186.8 tok/s; first 16 tokens +3–4 %),
  and it did not recover over 256 tokens. Extra TTFT vs A3r: +0.50 s at p4096 (1.356 vs 0.855 s) and +0.08 s
  at p512, inside the predicted 0.3–3 s range, at the low (parallel reads) end. Calculated: 198 MB in ~0.5 s
  extra is ~0.4 GB/s, ~95k reads/s, between the fio QD1 (19.7k IOPS) and QD32x4 (205k IOPS) numbers.

## What this does not show

- One box, one model, one engine build. The A1 result is tied to this llama.cpp build and the IQ4_NL type with
  128-wide rows; re-test it on any new build.
- A4 cold reads hit an NVMe shared with other guests through LVM-thin. The page cache was warm for the core.
- Only one request at a time (`-np 1`), 8K context, 256 output tokens.

Raw: `results/raw/A.jsonl` (one line per run, with command, commit, model sha256 prefixes and all metrics),
`A-summary.csv`, `A-tokens.jsonl`, `A-placement.jsonl`; logs in `results/logs/` (`A-*`).
