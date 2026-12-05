# Experiment B: does a higher-precision table buy quality for free?

Run 2026-12-05 00:35–01:04 UTC on `<gpu-host>` (same box as A). One variable: the precision of the n-gram
table. Core and placement fixed.

## Setup

- Engine: mainline llama.cpp `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f` (build 13001).
- Core: `UD-Q4_K_M` shard 00001 (sha256 `e726deb276e49404...`), all layers on the GPU (`-ngl 99`).
- Table in RAM, same flags as A2: `--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU`.
- Table swapped with `--ple` (files in `engram/`):

| Config | Table | File sha256 prefix | Table buffer in the log | Load time |
|---|---|---|---|---|
| B1 | IQ4_NL (the table Q4_K_M ships with) | `da740466adc6ca45` | CPU 10,986.57 MiB | 13.5 s |
| B2 | Q5_1 | `00cb6246372f4365` | CUDA_Host (pinned) 14,982.2 MiB incl. 333.4 MiB token_embd | 26.0 s |
| B3 | Q8_0 | `0d6fdae2bf06db3d` | CUDA_Host 21,085.86 MiB incl. token_embd | 54.6 s |
| B4 | BF16 | `a58ad32bc6398722` | CUDA_Host 39,396.81 MiB incl. token_embd | 120.1 s |

(Load time = first measured start, page cache partly warm. B1's table lands in a plain CPU buffer, B2–B4 in
pinned host memory: same flags, the runtime picks the buffer type per tensor type.)

- Speed: same harness and workload as A (`bench/vrambench.py`, `bench/run_B.sh`): base command as in
  EXPERIMENT-A.md plus the flags above; p512 and p4096 prompts, 256 tokens, 1 warm-up + 3 measured runs.
- Pass 1 (B1→B4) showed a few slow outliers, so I ran **pass 2 in reverse order (B4→B1)** (`bench/run_post.sh`,
  exp `Bpass2`). Both passes are below, plus the pooled 6-run medians.
- Quality: `llama-perplexity` with KL-divergence (`bench/run_quality.sh`, `bench/run_post.sh`).
  - Corpus: wikitext-2 raw test, from `https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip`
    (zip sha256 `ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11`), file `wiki.test.raw`
    (1,290,590 bytes, sha256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`).
  - Same slice for every run: `-c 512 --chunks 100 -b 512 -ub 512` (n_seq=1). KLD is scored on the second half
    of each chunk: 100 x 255 tokens.
  - Reference: highest precision we can run, **UD-Q8_K_XL core + BF16 table**, experts of the first 14 layers
    in RAM (`--n-cpu-moe 14`) to fit. Took 3 min 28 s, so no need for the Q6_K fallback. Saved with
    `--kl-divergence-base` (12,664,728,820 bytes, kept on the box at `/opt/vrambench/data/`).

```bash
# reference
llama-perplexity -m UD-Q8_K_XL/...-00001-of-00002.gguf --ple engram/...-engram-BF16.gguf_file \
  -f wiki.test.raw -c 512 --chunks 100 -b 512 -ub 512 -t 12 --fit off -fa on -ngl 99 --seed 42 \
  --lazy-mode off --load-mode none -ot per_layer_token_embd=CPU --n-cpu-moe 14 --kl-divergence-base kld-ref.bin
# every other config: same, with its own -m / --ple, without --n-cpu-moe, plus
  --kl-divergence-base kld-ref.bin --kl-divergence
```
  Exact command per run: `results/logs/quality/quality-<label>.cmd`.

## Speed results

Pass 1 (B1→B4):

| Config | Prompt | TTFT s | Prefill tok/s | Decode tok/s | Peak VRAM MiB | Host RSS MiB (anon / file / shmem) | J/token | GPU util % | PCIe rx / tx MB/s | CPU cores | Disk read MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | p512 | 0.148 [0.145–0.153] | 3495 [3404–3591] | 192.3 [192.3–192.4] | 22741 | 12375 (11823 / 184 / 368) | 1.28 [1.25–1.37] | 50 | 4 / 225 | 1.18 | 0.0 [0.0–0.0] |
| B1 | p4096 | 0.565 [0.564–0.567] | 7317 [7289–7333] | 187.9 [187.7–188.0] | 22741 | 12450 (11898 / 185 / 368) | 2.02 [1.74–2.14] | 44 | 51 / 110 | 1.34 | 0.0 [0.0–0.0] |
| B2 | p512 | 0.169 [0.151–0.172] | 3081 [3032–3448] | 183.9 [177.8–184.0] | 22767 | 16037 (837 / 183 / 15016) | 1.29 [1.14–1.31] | 43 | 4 / 110 | 1.17 | 0.0 [0.0–0.0] |
| B2 | p4096 | 0.548 [0.547–0.627] | 7563 [6614–7564] | 187.1 [179.4–187.2] | 22767 | 16111 (911 / 184 / 15016) | 1.81 [1.70–2.15] | 43 | 7 / 147 | 1.35 | 0.0 [0.0–0.0] |
| B3 | p512 | 0.147 [0.144–0.163] | 3550 [3181–3610] | 185.0 [185.0–185.7] | 22779 | 22142 (837 / 185 / 21120) | 1.35 [1.33–1.36] | 32 | 5 / 110 | 1.09 | 0.0 [0.0–0.0] |
| B3 | p4096 | 0.552 [0.548–0.590] | 7492 [7028–7555] | 188.2 [183.1–188.2] | 22779 | 22216 (911 / 185 / 21120) | 1.89 [1.73–1.92] | 42 | 53 / 100 | 1.36 | 0.0 [0.0–0.0] |
| B4 | p512 | 0.165 [0.163–0.169] | 3151 [3076–3191] | 185.5 [185.4–189.8] | 22815 | 40453 (837 / 185 / 39431) | 1.38 [1.37–1.38] | 43 | 6 / 110 | 1.17 | 0.0 [0.0–0.0] |
| B4 | p4096 | 0.596 [0.586–0.652] | 6947 [6357–7072] | 180.6 [180.3–181.1] | 22815 | 40528 (911 / 185 / 39431) | 2.28 [2.17–2.48] | 52 | 9 / 132 | 1.42 | 0.0 [0.0–0.0] |

Pass 2 (B4→B1):

| Config | Prompt | TTFT s | Prefill tok/s | Decode tok/s | Peak VRAM MiB | Host RSS MiB (anon / file / shmem) | J/token | GPU util % | PCIe rx / tx MB/s | CPU cores | Disk read MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B4 | p512 | 0.149 [0.125–0.171] | 3488 [3038–4157] | 188.2 [183.9–192.3] | 22815 | 40453 (837 / 185 / 39431) | 1.20 [1.18–1.67] | 38 | 4 / 102 | 1.17 | 0.0 [0.0–0.0] |
| B4 | p4096 | 0.548 [0.544–0.587] | 7551 [7059–7607] | 188.2 [179.7–188.2] | 22815 | 40527 (911 / 185 / 39431) | 1.68 [1.63–1.75] | 44 | 52 / 97 | 1.34 | 0.0 [0.0–0.0] |
| B3 | p512 | 0.139 [0.120–0.170] | 3747 [3049–4340] | 191.9 [184.4–192.6] | 22779 | 22142 (837 / 185 / 21120) | 1.53 [1.50–1.60] | 65 | 5 / 146 | 1.15 | 0.0 [0.0–0.0] |
| B3 | p4096 | 0.591 [0.547–0.591] | 7017 [7014–7568] | 181.5 [173.3–188.2] | 22779 | 22216 (911 / 185 / 21120) | 2.19 [1.81–2.37] | 53 | 64 / 116 | 1.36 | 0.0 [0.0–0.0] |
| B2 | p512 | 0.138 [0.137–0.145] | 3762 [3577–3804] | 191.3 [191.0–191.8] | 22767 | 16038 (837 / 185 / 15016) | 1.26 [1.09–1.32] | 38 | 5 / 146 | 1.18 | 0.0 [0.0–0.0] |
| B2 | p4096 | 0.547 [0.545–0.548] | 7569 [7552–7595] | 186.9 [183.2–187.1] | 22767 | 16113 (911 / 185 / 15016) | 2.33 [1.79–2.42] | 74 | 6 / 110 | 1.35 | 0.0 [0.0–0.0] |
| B1 | p512 | 0.154 [0.145–0.156] | 3371 [3339–3574] | 191.5 [189.0–191.6] | 22739 | 12376 (11823 / 185 / 368) | 1.38 [1.26–1.41] | 33 | 4 / 110 | 1.17 | 0.0 [0.0–0.0] |
| B1 | p4096 | 0.618 [0.564–0.618] | 6688 [6683–7332] | 187.3 [187.2–187.3] | 22739 | 12451 (11898 / 185 / 368) | 2.15 [2.12–2.17] | 70 | 8 / 110 | 1.84 | 0.0 [0.0–0.0] |

Pooled, both passes (6 runs each), decode tok/s median [min–max]:

| Config | p512 | p4096 | p4096 TTFT s (median) | Peak VRAM MiB | Host RSS MiB |
|---|---|---|---|---|---|
| B1 IQ4_NL | 191.9 [189.0–192.4] | 187.5 [187.2–188.0] | 0.566 | 22,741 | 12,450 |
| B2 Q5_1 | 187.5 [177.8–191.8] | 187.0 [179.4–187.2] | 0.547 | 22,767 | 16,111 |
| B3 Q8_0 | 185.4 [184.4–192.6] | 185.6 [173.3–188.2] | 0.571 | 22,779 | 22,216 |
| B4 BF16 | 186.9 [183.9–192.3] | 180.9 [179.7–188.2] | 0.587 | 22,815 | 40,528 |

VRAM is flat (+74 MiB from B1 to B4: a slightly bigger compute/host-side footprint, the table itself is not on
the GPU). Host RAM grows with the table: +11.5 / +15.4 / +21.8 / +41.0 GB of table (decimal GB, file sizes).

## Quality results

KLD and "same top" vs the reference (UD-Q8_K_XL core + BF16 table). PPL(Q) from the KLD runs, PPL of the
reference on the same tokens: 7.538035. (The reference run's own final estimate is 7.5497 ± 0.12754; I did
not dig into why the two differ.)

| Config | Core | Table | Mean KLD | Median KLD | 99 % KLD | Same top token % | PPL(Q) ± | Max RSS GiB (perplexity) |
|---|---|---|---|---|---|---|---|---|
| B1 | UD-Q4_K_M | IQ4_NL | 0.049137 ± 0.000843 | 0.016702 | 0.563956 | 91.141 ± 0.178 | 7.5270 ± 0.1267 | 12.32 |
| B2 | UD-Q4_K_M | Q5_1 | 0.047615 ± 0.000820 | 0.016056 | 0.516428 | 91.169 ± 0.178 | 7.5207 ± 0.1264 | 15.90 |
| B3 | UD-Q4_K_M | Q8_0 | 0.046355 ± 0.000785 | 0.015948 | 0.498035 | 91.369 ± 0.176 | 7.5178 ± 0.1264 | 21.86 |
| B4 | UD-Q4_K_M | BF16 | 0.046455 ± 0.000783 | 0.015930 | 0.522769 | 91.369 ± 0.176 | 7.5156 ± 0.1265 | 39.74 |
| baseline | UD-Q3_K_XL | IQ4_NL | 0.069969 ± 0.001081 | 0.026875 | 0.691320 | 89.169 ± 0.195 | 7.1763 ± 0.1164 | 12.26 |
| baseline | UD-Q2_K_XL | IQ4_NL | 0.116719 ± 0.001619 | 0.045756 | 1.232365 | 86.208 ± 0.216 | 7.0557 ± 0.1126 | 12.27 |
| extra | UD-Q8_K_XL | IQ4_NL | 0.028352 ± 0.000544 | 0.009084 | 0.330306 | 93.518 ± 0.154 | 7.5389 ± 0.1273 | 23.61 (14 expert layers in RAM) |

Parsed by `bench/parse_quality.py` into `results/raw/quality.jsonl` and `quality-summary.csv`.

## Anything odd

- **PPL goes the wrong way.** Q2_K_XL and Q3_K_XL have a *lower* PPL than the reference (7.06 and 7.18 vs
  7.54), while their KLD is 2.4x and 1.4x worse than Q4_K_M and top-token agreement drops to 86–89 %. On this
  corpus slice PPL is not a usable quality signal for this model. KLD and same-top are the metrics to use.
- **Speed noise is about the size of the effect.** Single runs swing up to 8 % (e.g. B3 p4096: 173.3 to 188.2 tok/s
  across passes), and pass 2 reversed some of pass 1's ordering. No foreign GPU process showed up. I did not
  find the cause (host CPU neighbours are a guess, not checked).
- B1 has the tightest spread and is the only config whose table is in a plain CPU buffer (B2–B4: pinned
  CUDA_Host). I cannot separate "type" from "buffer type" with this data.
- The Q8_K_XL + IQ4_NL extra (added after the main runs): with the core at reference precision, swapping only
  the table from BF16 to IQ4_NL costs KLD 0.0284 and 6.5 % of top tokens. With a Q4_K_M core the same table
  upgrade (B1→B4) moves KLD only from 0.0491 to 0.0465. KLD does not add up linearly, so I only state the two
  numbers.

## vs prediction (results/PREDICTIONS.md)

- **P4, decode flat within 5 % from IQ4_NL to BF16. Held.** Pooled medians vs B1: p512 -2.3 % (B2), -3.4 % (B3),
  -2.6 % (B4); p4096 -0.3 %, -1.0 %, -3.5 %. All inside 5 %, but run-to-run noise is of the same size.
  TTFT p4096 0.547–0.587 s for all four.
- **P4, RAM +11.5 / 15.4 / 21.8 / 41 GB. Held.** Table buffers 10,986.57 / 14,648.8 / 20,752.4 / 39,063.4 MiB
  (= 11.52 / 15.36 / 21.76 / 40.96 GB; B2–B4 after subtracting the 333.44 MiB token_embd that shares the buffer).
  Server peak RSS 12,450 / 16,111 / 22,216 / 40,528 MiB (p4096 runs).
- **P4, quality "small or no gain; unknown". Small gain, measured.** Mean KLD 0.0491 → 0.0476 → 0.0464 → 0.0465
  (-5.7 % from IQ4_NL to Q8_0, then flat to BF16). Top-token agreement 91.14 → 91.37 % (+0.23 points, inside the
  ±0.18 error per value). PPL differences (≤ 0.012) are far inside the ±0.127 error. Q8_0 already gets all of
  the gain BF16 gets, for 21.8 GB of RAM instead of 41 GB.
- For the "quantize harder" question (input for later): keeping the Q4_K_M core and moving the table to RAM
  gives KLD 0.049; dropping to Q3_K_XL or Q2_K_XL gives 0.070 and 0.117.

## What this does not show

- One corpus (wikitext-2, English encyclopedic text), 25,500 scored tokens, one reference that is itself
  quantized (Q8_K_XL core). Task accuracy (code, math, JSON, retrieval) was not measured here.
- n-gram tables may matter more on other text (code, other languages); not tested.
- Speed differences between B configs are not resolved by 6 runs on this box.

Raw: `results/raw/B.jsonl`, `Bpass2.jsonl` (+ `-summary.csv`, `-tokens.jsonl`, `-placement.jsonl`),
`results/raw/quality.jsonl`, `quality-summary.csv`; logs in `results/logs/` (`B-*`, `Bpass2-*`) and
`results/logs/quality/`.
