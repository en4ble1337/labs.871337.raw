# PLAN: Which Parts of a Model Actually Need to Live in VRAM?

Status: done (plan as written before the tests; results in REPORT.md). Created 2026-12-04.

## Thesis (durable, no version number)

A model is not one block. Each part is read at a different rate for every
token. Place each part by how many bytes it reads per token, not by its total
size: hot parts on the GPU, cold parts in RAM or on SSD.

Key contrast to test: "quantize harder so it fits" vs "keep the quality and
move the cold parts out".

## Why now (the trigger, not the topic)

Qwen4-35B-A3B Q4_K_M is 35.2 GB. The RTX 5090 has 32 GB. So the usual answer
("pick a smaller quant") is forced, and we can test if it is the right one.

## Test vehicle facts (from the model cards, 2026-12-04, re-check before publishing)

Sources: https://huggingface.co/Qwen/Qwen4-35B-A3B and
https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF

- 35B params, 3B active, plus 20B n-gram embedding and 2B MTP.
- 256 experts, 8 routed + 1 shared active per token.
- N-gram embedding: 10,000,000 entries (bigrams/trigrams at layer 2).
- Layout: 10 x (3 x (Gated DeltaNet -> MoE) -> 1 x (Qwen Sparse Attention -> MoE)).
- GGUF arch name: `qwen4exp`.
- Unsloth claims Engram can offload to SSD ("Unsloth Desktop automates this").
  No technical detail. Unverified.
- No recurrent / looped computation in this model. Do not claim it.
- GGUF sizes (GB): UD-Q2_K_XL 27.7, UD-IQ3_XXS 28.7, UD-Q3_K_XL 30.9,
  UD-Q4_K_M 35.2, UD-Q5_K_M 42.4, UD-Q6_K 50.9, Q8_0 60, BF16 113.

## Intro section: the parts of a model

| Part | What it does | Read per token | Hot / cold |
|---|---|---|---|
| Token embedding | Turns each token into a vector | 1 row | Cold |
| N-gram table (Engram/PLE) | Lookup for 2- and 3-token combos, 20B params | Every token, but only a few rows | Sparse (cold bytes) |
| Attention / DeltaNet | Looks back at earlier text | All of it | Hot |
| Router | Picks which experts run | All, but tiny | Hot |
| Shared expert | Always-on expert | All of it | Hot |
| Routed experts | 256 specialists, 8 run per token | ~3% | Warm |
| Output head | Scores the next token | All of it | Hot |
| MTP head | Drafts extra tokens for speed | Only if enabled | Optional |
| KV cache / state | Conversation memory, not weights | Grows with context | Hot |

Lesson: size on disk is not cost per token.

## Method (the part the reader keeps)

1. **Inventory.** List every tensor in the GGUF, grouped by part, with sizes.
   No GPU needed. Script goes in `bench/`.
2. **Predict.** Per part: bytes read per token / link bandwidth (PCIe or RAM)
   = expected slowdown if moved off the GPU.
3. **Measure** on the 5090.
4. **Decide.** Move the coldest parts out first. Stop when the slowdown is
   not worth it.

If step 2 predicts step 3 well, readers can skip most testing.

## Step 0: qualification gate

- Does llama.cpp load `qwen4exp`?
- Can `-ot` (tensor override) move the n-gram tensors to CPU?
- Does `--n-cpu-moe` work for this arch?

If no runtime can place the n-gram table, stop. Record the failure as evidence.

## Test matrix (RTX 5090) — revised 2026-12-04

Revised after a second opinion: change ONE variable per experiment.
Same prompt, same output length, same harness as
`stop-tuning-flags-you-havent-measured-find-the-bottleneck-first/`.
MTP off in A–D (it changes memory and speed; separate optional test later).

CONFIRMED on the HF file tree (2026-12-04): each quant folder has 2 shards.
Shard 00001 = everything except the table (UD-Q4_K_M: 23.7 GB). Shard 00002 =
only `per_layer_token_embd.weight` (128 x 160,003,584, ~20.5B params).
`engram/` ships table-only files: IQ4_NL 11.52 GB, Q5_1 15.36 GB, Q8_0
21.76 GB, BF16 40.96 GB. llama.cpp `--ple <file>` swaps the table. So table
precision and placement change without touching the main model.
Core shard sizes (HF repo commit 85a51187, decimal GB): UD-Q2_K_XL 16.16,
UD-Q3_K_XL 19.36, UD-Q4_K_M 23.66, UD-Q5_K_M 27.02, UD-Q6_K 29.19,
UD-Q8_K_XL 40.53. VRAM is 32607 MiB = 34.19 GB. So every core up to Q6
fits on the GPU with the table in RAM (Q6 leaves ~5 GB for context and
buffers, before runtime overhead). Q8_K_XL core does not fit: needs
expert offload. Bundled table per quant: IQ4_NL for Q2–Q4, Q5_1 for Q5,
Q8_0 for Q6/Q8 (sha256 identical across quants sharing a table).
Resolved: "10M entries" vs 160,003,584 rows = 2 n-gram orders x 8 hash
heads = 16 sub-tables of ~10M rows (inference from config.json, cite it).
Old note — the official card says "10,000,000" n-gram entries but the
tensor has 160,003,584 rows. Explain how they relate before publishing.

**A. Placement only** (weights and quants fixed)
| Test | Main | Table quant | Table lives in |
|---|---|---|---|
| A1 | Q3_K_XL | IQ4_NL | GPU (if the runtime allows; else record why not) |
| A2 | Q3_K_XL | IQ4_NL | RAM |
| A3 | Q3_K_XL | IQ4_NL | SSD, warm page cache |
| A4 | Q3_K_XL | IQ4_NL | SSD, cold page cache (drop caches) |

**B. Table precision only** (main model and placement fixed)
| Test | Main | Table quant | Table lives in |
|---|---|---|---|
| B1 | Q4_K_M | IQ4_NL | RAM |
| B2 | Q4_K_M | Q5_1 | RAM |
| B3 | Q4_K_M | Q8_0 | RAM |
| B4 | Q4_K_M | BF16 | RAM |
Question: does a higher-precision table buy quality for free (no VRAM cost)?

**C. How far can 32 GB go** (table Q8_0 in RAM)
| Test | Main | Expert offload (`--n-cpu-moe`) |
|---|---|---|
| C1 | Q4_K_M | none |
| C2 | Q5_K_M | none |
| C3 | Q6_K | none, if it fits |
| C4 | Q6_K | sweep 0/4/8/16/24 |
| C5 | Q8_K_XL | sweep |
Stop a sweep when decode speed is no longer practical.

**Baseline for the "just quantize harder" question:** smallest quant that
fits fully on the GPU (Q2/Q3 incl. table, if possible) vs the best A–C config.

**E. Smaller cards: VRAM budget sweep** (added 2026-12-04, user goal: show
that people with 8–24 GB cards can use this technique)
Emulate smaller cards on the 5090 by holding VRAM with a ballast allocation
(a small CUDA program that allocates and holds N GB), so llama.cpp sees
only the budget. Budgets: 8, 12, 16, 24, 32 GB.
For each budget: find the best placement (core quant, table in RAM,
`--n-cpu-moe` / `--moe-cache-mib`), and record decode tok/s, TTFT and
quality. Also test "bleeding over": Q8_K_XL core (40.5 GB) with a growing
number of expert layers in RAM, to show how speed falls as more spills.
Honest limits to state in the article:
- A capped 5090 keeps its 1.8 TB/s memory and its compute. Real smaller
  cards are slower on the GPU side, so our speeds are an upper bound.
  The CAPACITY result (what fits where) transfers exactly; speed does not.
- Many small cards run at PCIe x8 (e.g. some 16 GB cards). Expert offload
  is PCIe/RAM bound, so name that.
- Use the prediction model with the reader's own card bandwidth to adjust.

**D. Usability (optional)**: best 2–3 configs at 2K / 8K / 32K / 64K context.
Answers: does placement leave room for real context, not just "it loads"?

Metrics (3 runs each, report median; pin llama.cpp commit and GGUF revisions):
- Prefill tok/s, decode tok/s, TTFT
- Peak VRAM, host RSS
- PCIe RX/TX (`nvidia-smi dmon -s pucvmt -d 1`), disk I/O (`iostat -xz 1`),
  major page faults (for SSD tests)
- CPU and GPU utilization, GPU power, joules per token (note 450 W cap)
- Quality: objectively scored tasks (code, math, JSON, facts, long-context
  retrieval) + perplexity on a fixed corpus. tok/s is only a proxy.
- Output chart: quality vs speed, mark the Pareto frontier (configs where you
  cannot win on one axis without losing on the other).

Record all variables listed in AGENTS.md "Metric validity".

## Prediction model (refined)

Not just "bytes / PCIe speed". Per offloaded part, name the bottleneck:
| Offload behavior | Main bottleneck |
|---|---|
| CPU table lookup | Random RAM access + lookup overhead |
| CPU expert compute | CPU compute + RAM bandwidth |
| Expert copied to GPU | PCIe bandwidth + sync |
| Table on SSD | Random I/O latency + page-cache hit rate |
Token time ≈ GPU + CPU + transfer + I/O + sync (some overlap, so approximate).
Use MEASURED bandwidths from deploy/SETUP.md, not spec-sheet numbers.

Key nuance for the article: the n-gram table is read EVERY token, but only a
few rows of it. Stored size is huge, bytes touched per token are tiny. The
output head is the opposite: similar shape, but a full matmul every token.

## Open inputs (needed for predictions)

- [x] System RAM: 125 GB usable, DDR4-2400, 8 DIMMs, AMD EPYC 7352 (8 memory
      channels). Theoretical peak ~153.6 GB/s (calculated, not measured).
- [x] PCIe link: Gen4 x16 max (5090 is a Gen5 card, the host limits it).
      Theoretical ~32 GB/s per direction (calculated, not measured).
- [x] VRAM 32607 MiB, driver 580.82.09 (read 2026-12-04).
- [x] GPU power limit set to **450 W** (default 575 W, max 600 W). Mention in
      the article: all results are at the 450 W cap.
- [x] Storage: Samsung 990 Pro 2 TB NVMe, PCIe Gen4, under LVM-thin. Fair for
      the "n-gram table on SSD" test.
- [x] Test runs in a Proxmox LXC container: Ubuntu 22.04.5, 12 vCPUs,
      kernel 6.17.4-2-pve. Another container shares the same GPU: keep it idle
      during runs.
- [ ] llama.cpp: not installed on the host yet. Install and record build.
- [ ] Measure real RAM bandwidth and real PCIe host-to-device bandwidth
      before making predictions. Theoretical numbers are not enough.

## Article shape

1. Hook: 35.2 GB model, 32 GB card. "Just quantize harder?"
2. Parts tour (table above)
3. Hot vs cold: the method
4. Prediction, then 5090 results
5. Surprises and failures
6. What transfers / what is version-bound (Engram support, runtime flags)
7. What this does not prove
8. Link to harness and raw data

## Sanitize before commit

No hostnames, LAN IPs, endpoints. Use `<host-ip>`.
