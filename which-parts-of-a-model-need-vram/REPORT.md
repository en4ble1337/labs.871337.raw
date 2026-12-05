# REPORT: Which Parts of a Model Actually Need to Live in VRAM?

Tested: 2026-12-04 (round 1: A, B, C, E) and 2026-12-05 (round 2: D, F, Q).
Status: all experiments complete. Article not written yet.

Every number here is **measured** unless marked *calculated* or *predicted*.
Per-experiment detail, exact commands and min/max are in
`results/EXPERIMENT-{A,B,C,D,E,F,Q}.md`. Raw runs: `results/raw/`. Predictions were
written before each round: `results/PREDICTIONS.md` (round 1) and
`results/PREDICTIONS-2.md` (round 2), both unchanged since.

## 1. Question

A 35.2 GB model, a 32 GB card. The usual answer is "pick a smaller quant until
it fits." Is that the right answer, and what does a reader with an 8–24 GB
card do?

## 2. Durable thesis

A model's parts are read at very different rates per token. Size on disk does
not decide where a part should live; **bytes read per token** does, together
with **whether the runtime can actually run that part's operation on that
device**. Place hot parts on the GPU and cold parts in RAM or on SSD, then
check the logs to see that the runtime did what you asked.

For MoE experts, "hot" is not a fixed list: it depends on the text (F). A cache
that follows usage beats any static choice. And the quality you keep by
placing instead of quantizing harder is real but smaller than KLD suggests
(Q), so measure it on your own tasks before you pay for it.

## 3. Environment

| Item | Value |
|---|---|
| GPU | RTX 5090 32 GB (32607 MiB), **power limit 450 W** (default 575 W), driver 580.82.09 |
| GPU link | PCIe Gen4 x16 (Gen5 card in a Gen4 host) |
| Host | Proxmox LXC, 12 vCPU of an AMD EPYC 7352, 125 GB DDR4-2400 (8 channels) |
| Disk | Samsung 990 Pro 2 TB NVMe Gen4, LVM-thin (shared with other guests) |
| OS | Ubuntu 22.04.5, kernel 6.17.4-2-pve, CUDA toolkit 12.9.2 |
| Engine | llama.cpp b13001, commit fb8774a79 (contains Qwen4 support 74e7f44 / #33626) |
| Side engine | ik_llama.cpp commit 0ca5f15b (one comparison run only) |
| Model | unsloth/Qwen4-35B-A3B-GGUF, repo commit 85a51187, 14 core quants + 4 table files |

Measured speed limits (`deploy/SETUP.md`, `deploy/logs/`):

| Path | Measured | Note |
|---|---|---|
| GPU memory read | 1,706 GB/s | nvbandwidth, 95% of 1,792 spec |
| Host RAM | 69.8 GB/s | STREAM Triad, 12 threads (Copy 97.7) |
| PCIe host→device | 28.45 GB/s | pinned, copy engine |
| NVMe | 4.0 GB/s seq, 205k IOPS 4k QD32x4, 50 µs QD1 | fio, 1 run |

## 4. Method

1. **Inventory** (`bench/inventory.py`, works on any GGUF): sort every tensor
   into a class, then compute stored bytes and bytes read per token.
2. **Predict** with a bandwidth roofline from measured bandwidths, and write
   it down before testing.
3. **Measure** one variable at a time: placement (A), table precision (B),
   bigger cores and spill (C), VRAM budget (E), long context (D), text type (F),
   scored tasks (Q).
4. **Quality** = KL divergence of output token probabilities vs a reference
   (UD-Q8_K_XL core + BF16 table), on a fixed wikitext-2 slice. Perplexity was
   rejected: Q2 and Q3 scored *better* perplexity than the reference while
   their KLD was far worse. Round 2 adds scored tasks (GSM8K, MMLU) to check
   what the KLD gap means in answers (Q).
5. Common settings: `--fit off -fa on -np 1 -c 8192`, MTP off, temperature 0,
   prompts of 512 and 4096 tokens, 256 generated tokens, 1 warm-up + 3 runs,
   median reported. Run-to-run noise is up to ~8%: small differences were
   re-run in reverse order and pooled.

## 5. Inventory (calculated, UD-Q4_K_M)

| Class | Stored | % stored | Read per token | % of reads |
|---|---|---|---|---|
| Routed experts (256, 8 active) | 20.15 GB | 57% | 630 MB | 20% |
| N-gram table (`per_layer_token_embd`) | 11.52 GB | 33% | ~1.15 KB | ~0% |
| Always-read parts (DeltaNet, attention, output head, hyper-connections, shared expert, router, indexer) | ~2.56 GB | ~7% | ~2.56 GB | ~80% |
| Token embedding | 0.35 GB | 1% | ~1.4 KB | ~0% |
| MTP layer (unused unless speculative) | 0.59 GB | 2% | 0 | — |

**About 7% of the model does about 80% of the per-token reading.**

## 6. Results

### A. Placement only (UD-Q3_K_XL core + IQ4_NL table)

| Table lives in | Decode p512 / p4096 tok/s | TTFT p4096 | VRAM |
|---|---|---|---|
| VRAM (A1) | **2.44 / 2.44** | 4.26 s | 29,799 MiB |
| RAM (A2) | 194.5 / 190.1 | 0.61 s | 18,799 MiB |
| SSD, warm (A3) | 193.8 / 189.5 | 0.61 s | 18,799 MiB |
| SSD, cold (A4, restart + evict each run) | 185.9 / 181.3 | 1.36 s | 18,791 MiB |
| Q5_1 table in VRAM (A1b, Q2 core) | 197.3 / 192.7 | 0.68 s | 30,381 MiB |
| Q5_1 table in RAM (A2b, Q2 core) | 198.0 / 193.0 | 0.58 s | 15,775 MiB |

- **A1 is a trap.** This llama.cpp build has no CUDA `GET_ROWS` for IQ4_NL
  rows of width 128 (the kernel needs multiples of 256). The scheduler copies
  the whole 11 GB table to the CPU every token (~31 GB/s device-to-host seen
  in `nvidia-smi dmon`) to read 16 rows. Evidence:
  `results/logs/A1-sched-debug-excerpt.log` and the source line in
  EXPERIMENT-A.md. With Q5_1 (which has the kernel), VRAM and RAM were within
  0.4%.
- A cold table on NVMe costs 3–4% decode and +0.5 s TTFT at 4K tokens.
  It does not "warm up" within 256 tokens, because each new token brings new
  n-grams and so new cold rows.

### B. Table precision only (UD-Q4_K_M core, table in RAM)

| Table | Extra RAM | Decode p512 | Mean KLD | Same top % |
|---|---|---|---|---|
| IQ4_NL | 11.5 GB | 191.9 | 0.0491 | 91.14 |
| Q5_1 | 15.4 GB | 187.5 | 0.0476 | 91.17 |
| Q8_0 | 21.8 GB | 185.4 | 0.0464 | 91.37 |
| BF16 | 41.0 GB | 186.9 | 0.0465 | 91.37 |

Speed is flat. Quality gain from IQ4_NL→Q8_0 is 5.7% KLD; BF16 adds nothing.
For comparison, the core quant moves KLD far more: Q3_K_XL 0.0700, Q2_K_XL 0.1167.

### C. Bigger cores and the spill curve

Bigger cores, all on GPU, Q8_0 table in RAM:

| Core | VRAM | Decode p512 | KLD |
|---|---|---|---|
| Q4_K_M | 22,779 MiB | 184.5 | 0.0464 |
| Q5_K_M | 25,869 MiB | 186.2 | 0.0357 |
| Q6_K | 27,675 MiB | 182.1 | 0.0328 |
| Q8_K_XL, 8 expert layers in RAM | 31,303 MiB | 86.5 | 0.0197 |

**Q4→Q6 decode is flat.** Decode runs at ~1/3 of the bandwidth ceiling
(calculated ceiling ~560 tok/s, measured ~190), so it is limited by overhead
(kernel launches, sync), not by bytes. While that is true, a higher-precision
core that still fits costs nothing in decode speed.

Spill curve, UD-Q4_K_M + IQ4_NL table, `--n-cpu-moe N`:

| N (expert layers in RAM) | VRAM | Decode p512 | TTFT p4096 |
|---|---|---|---|
| 0 | 22,739 MiB | 191.6 | 0.59 s |
| 8 | 19,273 MiB | 113.0 | 1.45 s |
| 16 | 15,571 MiB | 97.8 | 2.20 s |
| 24 | 11,869 MiB | 79.8 | 2.95 s |
| 32 | 8,167 MiB | 69.4 | 3.60 s |
| 40 (all) | 3,705 MiB | 59.6 | 4.44 s |

- **Linear: +0.275 ms per offloaded layer (R² 0.996).** The roofline said
  0.21 ms (15.7 MB / 69.8 GB/s), so the CPU expert path reaches ~76% of STREAM
  bandwidth. The cost of an offloaded expert layer is predictable from your own
  RAM bandwidth.
- Prefill hurts more: from N=0 to N=40, decode is 3.2x slower but prefill is
  7.6x slower. TTFT grows ~95 ms per layer at a 4K prompt.

Hot-expert cache (`--moe-cache-mib`, all 40 expert layers in RAM):

| Cache | VRAM | Decode p512 warm / cold |
|---|---|---|
| 0 | 3,705 MiB | 56.8 / 49.0 |
| 2 GiB | 5,763 MiB | 76.4 / 74.3 |
| 4 GiB | 7,811 MiB | 105.7 / 99.6 |
| 8 GiB | 11,909 MiB | 150.3 / 135.3 |

At the same ~11.9 GB VRAM, the 8 GiB cache gives 150 tok/s against 79.8 for
the static layer split (N=24). **Placing by how often an expert is used
beats placing by which layer it is in.**

### E. Smaller cards (VRAM capped with a ballast allocation)

| Budget | Option | VRAM | Host RSS | Decode p512 / p4096 | TTFT p4096 | KLD |
|---|---|---|---|---|---|---|
| 24 GB | Q4_K_M, all on GPU | 22,735 MiB | 12.4 GB | 191.9 / 187.9 | 0.56 s | 0.049 |
| 24 GB | Q6_K, 7 expert layers in RAM | 23,849 MiB | 16.4 GB | 119.8 / 114.0 | 1.51 s | 0.036 |
| 16 GB | Smaller quant: Q2_K_XL | 15,743 MiB | 12.4 GB | 197.1 / 193.0 | 0.60 s | 0.117 |
| 16 GB | Q4_K_M, 16 layers in RAM | 15,567 MiB | 19.7 GB | 95.1 / 97.5 | 2.21 s | 0.049 |
| 16 GB | **Q4_K_M, all experts in RAM + 11.5 GiB cache** | 15,489 MiB | 31.7 GB | **165.8 / 157.4** (cold 139.4) | 2.26 s (cold 4.32) | **0.049** |
| 12 GB | Smaller quant: IQ2_XXS | 11,657 MiB | 12.4 GB | 201.9 / 197.3 | 0.59 s | 0.236 |
| 12 GB | Q4_K_M, 25 layers in RAM | 11,401 MiB | 23.9 GB | 79.3 / 74.5 | 3.00 s | 0.049 |
| 12 GB | **Q4_K_M, all experts in RAM + 7.5 GiB cache** | 11,391 MiB | 31.7 GB | **147.8 / 130.6** (cold 133.0) | 3.00 s (cold 4.31) | **0.049** |
| 8 GB | Smaller quant | nothing fits (IQ1_S needs 8,553 MiB) | — | — | — | — |
| 8 GB | Q4_K_M, 33 layers in RAM | 7,625 MiB | 27.7 GB | 64.5 / 62.1 | 3.84 s | 0.049 |
| 8 GB | **Q4_K_M, all experts in RAM + 3.5 GiB cache** | 7,293 MiB | 31.7 GB | **97.9 / 87.6** (cold 92.5) | 3.90 s (cold 4.30) | **0.049** |

Main result: at 12 GB, the "smaller quant" option is ~37% faster in decode
but has **4.8x the KLD** (0.236 vs 0.049). Placing the parts smartly keeps Q4
quality at 148 tok/s. At 8 GB nothing fits fully, and placement is the only
way to run the model at all. The cost moves to **system RAM (~32 GB)** and
**TTFT (~3–4 s at a 4K prompt)**.

What the KLD gap means in answers: see Q. On MMLU, IQ2_XXS is 3.2 points
below Q4_K_M; on GSM8K the gap is 0.6 points and not significant.

ik_llama.cpp at the 12 GB budget (25 layers in RAM): same decode (78.7) but
2.6x slower TTFT (7.95 s), because it runs host experts on the CPU in prefill
instead of copying them to the GPU (PCIe 170 vs 8,215 MB/s observed).

### D. Long context on the small-card setup (`results/EXPERIMENT-D.md`)

Same setup as E (Q4_K_M, all experts in RAM, the largest cache that fits).
The KV cache comes out of the same VRAM as the expert cache.

| Context | KV cache | Cache left, 12 GB | Decode 12 GB | TTFT 12 GB | Cache left, 8 GB | Decode 8 GB | TTFT 8 GB | Full card decode / TTFT |
|---|---|---|---|---|---|---|---|---|
| 32K | 800 MiB | 7168 MiB | 109.2 | 25.5 s | 3072 MiB | 72.2 | 31.9 s | 176.2 / 3.9 s |
| 64K | 1600 MiB | 6144 MiB | 106.3 | 54.5 s | 2048 MiB | 66.2 | 66.5 s | 169.1 / 7.8 s |
| 128K | 3200 MiB | 4608 MiB | 91.8 | 119.2 s | 512 MiB | 41.4 | 142.1 s | 153.4 / 16.4 s |

- KV grows exactly 25 MiB per 1K tokens, because only 10 of 40 layers keep a
  KV cache (the other 30 are Gated DeltaNet with a fixed 63 MiB state).
- 12 GB works to 128K. 8 GB works to 64K; at 128K the cache is gone and
  decode (41.4) falls below the 8K static split (62.1).
- **The real cost of long context on a small card is TTFT** (prefill ~1000
  tok/s vs ~8000), not decode.

### F. Other kinds of text (`results/EXPERIMENT-F.md`)

Five 4096-token prompts: docs, Python code, GSM8K math, German prose, Chinese
prose. Decode tok/s, median:

| Config | docs | code | math | de | zh |
|---|---|---|---|---|---|
| Full card | 186.5 | 187.1 | 187.1 | 186.9 | 186.8 |
| 12 GB, cache, warm / cold | 131.0 / 117.9 | 120.3 / 108.9 | 127.3 / 120.8 | 151.3 / 141.9 | 154.9 / 144.5 |
| 12 GB, static split | 76.3 | 77.6 | 69.3 | 80.0 | 79.5 |
| 8 GB, cache, warm / cold | 87.6 / 83.9 | 84.6 / 80.9 | 87.2 / 84.7 | 128.3 / 121.8 | 140.9 / 133.6 |
| 8 GB, static split | 67.2 | 61.4 | 67.9 | 67.6 | 67.9 |

- **The cache beats the static split on every type, at both budgets.**
- **There is no universal hot set.** Routing traces show a cache filled with
  one type's top experts catches only 22–63% of another type's picks. The
  cache works anyway because it refills during the new prompt's prefill:
  cold runs are only 3–10% below warm.
- Recency matters: at 8 GB a simulated LRU cache beats the best fixed set
  for docs (79.6% vs 70.4% hits).
- German routed to far fewer experts and ran faster; its output was checked
  to be new, normal text. The Chinese output fell into a repetition loop, so
  the zh numbers are unconfirmed.

### Q. Scored tasks (`results/EXPERIMENT-Q.md`)

Thinking off, temperature 0. GSM8K all 1319; MMLU 2000-question sample.

| Core | KLD | GSM8K | MMLU | MMLU vs Q4 (McNemar p) |
|---|---|---|---|---|
| Q8_K_XL | 0.020 | 96.1% | 81.3% | −0.3 (0.74) |
| Q4_K_M | 0.049 | 96.5% | 81.7% | – |
| Q2_K_XL | 0.117 | 96.0% | 80.2% | −1.5 (0.085) |
| IQ2_XXS | 0.236 | 95.9% | 78.4% | **−3.2 (0.0004)** |

- GSM8K is saturated: it cannot tell the cores apart.
- On MMLU, IQ2_XXS loses a real 3.2 points. Part of that is format: it gave
  no clear letter 58 times vs 10 for Q4_K_M.
- **KLD ranked the cores right but overstated the size of the gap.** 4.8x the
  KLD became 0.6–3.2 points.
- The first MMLU run used a 16-token cap and was wrong (71.15%). It is kept
  as evidence; all MMLU files were rescored with one fixed rule.

## 7. Predictions vs measured

| # | Prediction | Result |
|---|---|---|
| P1 | Real decode far below the ~560 tok/s ceiling | Held (~190) |
| P2 | Table in RAM within 5% of table in VRAM | **Failed** for IQ4_NL (80x faster in RAM, missing kernel). Held for Q5_1 (0.4%). |
| P3 | Warm SSD ≈ RAM; cold SSD 15–40% slower decode | Warm held. Cold was only 3–4% slower. TTFT +0.5 s, inside the predicted range. |
| P4 | Table precision: flat speed, small quality gain | Held |
| P5 | 0.2–0.4 ms per offloaded layer; prefill hurts more | Held (0.275 ms, R² 0.996). Prefill cost per layer was lower than predicted (12–13 vs 18 ms per ubatch). |
| P6 | Q6 15–25% slower than Q4 | **Failed:** flat (overhead-bound decode). Q8_K_XL needed 8 layers in RAM, not 16+. |
| P7 | 8 GB runs full Q4 at usable speed | Held: 64–98 tok/s, but ~4 s TTFT and ~32 GB host RAM. At 12 GB, IQ2_XXS fit (predicted it would not). |

Round 2 (`PREDICTIONS-2.md`, full tables in EXPERIMENT-D/F/Q):

| # | Prediction | Result |
|---|---|---|
| D | Cache left, decode and TTFT at 32K–128K; 8 GB works to 64K, not 128K | Held (12 GB decode at 32K a bit below range) |
| F1–F4 | Same speed on every type on the full card; capped types within 15–20% of docs, all above static; cold ~10% below warm | Held (spread larger than expected, upward) |
| F5 | Hot sets overlap 60–80% between English types | **Failed:** 28–62%. Hot sets depend on the text. |
| Q (sizes) | Q2_K_XL −3 to −8 / IQ2_XXS −5 to −15 points on GSM8K | **Failed:** −0.5 / −0.6, not significant |
| Q (MMLU) | IQ2_XXS −3 to −8 | Held (−3.2, p = 0.0004) |
| Q2 | Q4_K_M within 2 points of Q8_K_XL | Held |
| Q3 | IQ2_XXS significant loss on GSM8K | **Failed** (it shows on MMLU instead) |

## 8. Surprises and failures

- **The A1 trap**: "keep everything in VRAM" was the slowest option by 80x.
  It took one debug log to find. Lesson: placement is a request, not a
  guarantee; the runtime may need an op that the device does not have.
- Configs at the edge passed startup and then hit OOM on the first real
  request (C5 at 7 layers, E12 at 24 layers). Always test with a real request.
- The cache option (`--moe-cache-mib`) was not in the original plan. It cannot
  be combined with the minimal static split (it never fit). Instead, put all
  experts in RAM and spend the freed VRAM on the cache.
- Rare 0.1–1.9 s stalls with experts on CPU at `-t 12` (all vCPUs); they
  went away at `-t ≤ 10`. Medians are reported.
- Something outside the container sometimes took 0.5–2.5 GiB of VRAM. It hit
  7 measured runs in A–C (kept in the data, flagged), none in E.
- **The MMLU cap mistake (Q):** a 16-token output cap cut off 1104 of 2000
  answers, because the model explains first. Found from the score (71%) and
  the "length-capped" count. Lesson: read some raw outputs before you trust
  a score.
- The llama.cpp MoE cache does not print its hit rate in this build. A
  routing trace (`LLAMA_MOE_CACHE_TRACE`) plus offline analysis replaced it.
- Greedy Chinese continuation fell into a loop after ~200 tokens (F).

## 9. What transfers to other hardware

- **The method transfers:** inventory → read/stored per class → roofline with
  your own measured bandwidths → measure → check the logs.
- **Lookup tables** (embeddings, n-gram/Engram-style tables) are nearly free
  to keep in RAM or even on NVMe, *if* the runtime does the lookup where the
  data is.
- **Expert offload cost ≈ (expert MB per layer) / (your effective RAM
  bandwidth)** per token. We saw ~76% of STREAM. Readers with dual-channel
  desktop DDR5 (~60–80 GB/s) should see a similar slope. Readers with less
  RAM bandwidth will see a steeper one.
- **Usage-based caching beats a static layer split** for MoE, on every kind
  of text tested. Do not pin a fixed "hot expert" list chosen on one workload:
  the hot set changes with the text.
- **Check KV MiB per 1K tokens** in your model's load log before planning
  context on a small card. Here it is small (hybrid layers); a model with KV
  in every layer runs out of room ~4x sooner (calculated).
- **KLD is a cheap alarm, not a price.** Use it to rank options, then score the
  finalists on a task close to your own work. Pick a task that the model does
  not already pass at ~96% (GSM8K here could not tell 2-bit from 8-bit).
- Capacity results (what fits where) transfer exactly to real smaller cards.

## 10. What does NOT transfer, or is version-bound

- **Speeds in E are an upper bound.** A capped 5090 still has 1.7 TB/s and
  5090 compute. Real 8–16 GB cards are slower on the GPU side, and many run
  at PCIe x8, which makes prefill with offloaded experts slower.
- The A1 trap depends on llama.cpp b13001 kernel coverage. It may be fixed
  soon. Re-test before quoting it.
- `--moe-cache-mib`, `--ple`, `--lazy-mode` and `--load-mode` are new flags and
  may change.
- Flat Q4→Q6 decode is specific to a small-active MoE on a very fast GPU.
  On slower GPUs, or with dense models, decode is more bandwidth-bound.
- All results are at a 450 W power cap.

## 11. What this does not prove

- One model, one engine (plus one ik_llama.cpp run), one box.
- Quality is KLD plus two public single-turn tasks (Q), thinking off. No
  tool calling, agentic or long-context quality was scored. D measures speed
  at long context, not answer quality.
- Batch size 1, one user. Concurrency changes expert reuse and the cache hit rate.
- The cold SSD test restarts the server to evict pages. A long-running
  server under memory pressure may behave differently.

## 12. Artifacts

- `bench/inventory.py`: reusable inventory and roofline tool.
- `bench/`: harness (`vrambench.py`, run scripts, fit probe, ballast wrapper).
- `deploy/`: setup log, build scripts, tensor dump, VRAM ballast source, bandwidth logs.
- `results/`: predictions, per-experiment write-ups, raw JSONL/CSV,
  `raw/quality_vs_speed.csv` (60 configs, chart input).
- `bench/analyze_trace.py`: expert routing analysis from a llama.cpp MoE
  cache trace (concentration, cache hit rate by size, cross coverage).
- `bench/qeval.py`: GSM8K/MMLU scorer for any llama-server; `analyze_round2.py`
  adds intervals and paired tests.
- `bench/gen_check.py`: checks whether generated text is a loop or recited.
- `research/ENGINES.md`: engine survey with sources.
