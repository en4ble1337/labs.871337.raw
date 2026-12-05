# Experiment D: does the small-card setup leave room for long context?

Run 2026-12-05 13:46–14:49 UTC on `<gpu-host>` (same box as A–E: RTX 5090 32 GB at 450 W, Gen4 x16, 12 vCPU
LXC, 125 GB RAM). Predictions: `PREDICTIONS-2.md` (written before the run).

Question: on an emulated 8 or 12 GB card, the context (KV cache) has to come out of the same VRAM as the expert
cache. Does the setup from E still work at 32K, 64K and 128K tokens of context, and what does it cost?

**Capacity is real; speed is optimistic** (same limit as E: a capped 5090 keeps its bandwidth and compute).

## Setup

- Engine, flags, table placement, ballast: as E (`bench/run_D.sh`, `bench/vrambench.py`, `bench/lib_fit.sh`,
  `bench/ballast.sh`). Core UD-Q4_K_M, IQ4_NL table in RAM, all routed experts in RAM (`--n-cpu-moe 40`), plus
  the largest `--moe-cache-mib` that fits at that context (binary search, 512 MiB steps, fit tries in
  `raw/D-fit.jsonl`). Reference: uncapped card, everything on the GPU.
- Context `-c 32768 / 65536 / 131072`. Prompts `bench/prompts/d_32000.txt`, `d_64000.txt`, `d_128000.txt`:
  llama.cpp `docs/**/*.md` then `tools/*/README.md` (MIT), cut to exact token counts. Same kind of text as the E
  prompt (p4096 = `docs/build.md`), so the expert cache sees the same kind of routing.
- 256 generated tokens, `ignore_eos`, temperature 0, 1 discarded warm-up, 3 measured runs (2 at 128K).
  Values are medians. Decode tok/s is measured with the full prompt already in the context.

## Results

Memory (from the server's buffer log):

| Context | KV cache (VRAM) | Recurrent state | Expert cache that fits, 12 GB | Expert cache that fits, 8 GB |
|---|---|---|---|---|
| 8K (E) | 200 MiB | 63 MiB | 7680 MiB | 3584 MiB |
| 32K | 800 MiB | 63 MiB | 7168 MiB | 3072 MiB |
| 64K | 1600 MiB | 63 MiB | 6144 MiB | 2048 MiB |
| 128K | 3200 MiB | 63 MiB | 4608 MiB | 512 MiB |

KV grows exactly 25 MiB per 1K tokens: only 10 of the 40 layers keep a KV cache (the other 30 are Gated DeltaNet
layers with a fixed-size state). Every MiB of KV comes straight out of the expert cache.

Speed (median):

| Config | Prompt | TTFT | Prefill tok/s | Decode tok/s |
|---|---|---|---|---|
| Full card, all on GPU | 32K | 3.9 s | 8333 | 176.2 |
| Full card, all on GPU | 64K | 7.8 s | 8218 | 169.1 |
| Full card, all on GPU | 128K | 16.4 s | 7845 | 153.4 |
| 12 GB, cache 7168 MiB | 32K | 25.5 s | 1257 | 109.2 |
| 12 GB, cache 6144 MiB | 64K | 54.5 s | 1175 | 106.3 |
| 12 GB, cache 4608 MiB | 128K | 119.2 s | 1075 | 91.8 |
| 8 GB, cache 3072 MiB | 32K | 31.9 s | 1004 | 72.2 |
| 8 GB, cache 2048 MiB | 64K | 66.5 s | 964 | 66.2 |
| 8 GB, cache 512 MiB | 128K | 142.1 s | 901 | 41.4 |

For comparison (E, 8K context, p4096): 12 GB cache 130.6, 12 GB static split 74.5; 8 GB cache 87.6, 8 GB static
split 62.1 tok/s.

Raw: `raw/D.jsonl`, `raw/D-summary.csv`, `raw/D-placement.jsonl`, `raw/D-tokens.jsonl`, `raw/D-fit.jsonl`.

## Reading

- **12 GB holds up to 128K.** Decode stays above the 8K static split at every context (91.8 at 128K vs 74.5).
- **8 GB holds to 64K.** At 128K the KV cache eats the expert cache (512 MiB left) and decode falls to 41.4,
  below the 8K static split (62.1). Practical limit for 8 GB with this model: ~64K.
- **The real cost of long context on a small card is TTFT, not decode.** Prefill runs at ~1000–1250 tok/s with
  the experts in RAM vs ~8000 on the full card, so a 128K prompt waits 2 minutes instead of 16 s. Decode loses
  only 15–40%.
- **Why it works here:** 3 of every 4 layers have no KV cache. If all 40 layers kept a KV cache of the same size per
  layer, KV per token would be 4x bigger and the cache would run out 4x sooner (calculated, not measured). Check KV MiB per 1K tokens in your
  own model's load log before you plan a context size.

## Predictions vs measured

| Prediction | Measured | Verdict |
|---|---|---|
| Cache left, 12 GB: ~7.0 / ~6.2 / ~4.5 GB at 32K / 64K / 128K | 7168 / 6144 / 4608 MiB | held |
| Cache left, 8 GB: ~2.9 / ~2.0 / ~0.4 GB or no fit | 3072 / 2048 / 512 MiB | held |
| Decode, 12 GB: 115–130 / 100–125 / 80–110 | 109.2 / 106.3 / 91.8 | 32K a bit below range, others held |
| Decode, 8 GB: 70–85 / 60–80 / near static split | 72.2 / 66.2 / 41.4 | held; 128K worse than the static split |
| D1: full card at 32K within 10% of 4K (186.5) | 176.2 (−5.5%) | held |
| D2: TTFT ~30 s at 32K capped, 5–10 s uncapped | 25.5–31.9 s capped, 3.9 s uncapped | held capped; uncapped faster than predicted |
| D3: 8 GB works to 64K, not 128K | yes | held |

## What this does not show

- Speed at long context is decode speed with a filled context, not answer quality at long context. No retrieval
  or long-document task was scored.
- One kind of text (English docs). F shows the cache depends on the text type.
- A capped 5090: TTFT on a real small card will be longer (prefill uploads experts over PCIe and computes on the
  slower GPU).
