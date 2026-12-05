# Predictions, round 2 (written BEFORE experiments D, F and Q ran)

Written 2026-12-05. Do not edit after results come in.
Corrections go in REPORT.md, next to the measured value.

Why round 2: the small-card result (E) rests on the MoE expert cache, tested
with one kind of text (English technical docs), at 8K context, with quality
measured only as KLD. These three tests check those three gaps.

## Inputs (all measured in round 1 unless marked)

| Input | Value | Source |
|---|---|---|
| 12 GB budget, Q4_K_M, all experts in RAM + 7680 MiB cache, p4096 decode | 130.6 tok/s | E12 `Ec2-n40-m7680` |
| same, static split (`--n-cpu-moe 25`, no cache), p4096 decode | 74.5 tok/s | E12 `Eb-n25` |
| 8 GB budget, Q4_K_M, all experts in RAM + 3584 MiB cache, p4096 decode | 87.6 tok/s | E8 `Ec2-n40-m3584` |
| same, static split (`--n-cpu-moe 33`), p4096 decode | 62.1 tok/s | E8 `Eb-n33` |
| Cache at 12 GB holds 39.9% of all expert slots ("12.8 tokens worth") | log line | E12 probe log |
| KV cache at 8K context: 160 + 40 MiB, recurrent state 63 MiB | log line | E12 probe log |

## F. Does the cache still work on other kinds of text?

Prompts: 4096 tokens each of English docs (the round-1 prompt), Python code,
math word problems, German prose, Chinese prose. 256 generated tokens.

- **F1. All on the GPU (no cache), uncapped:** decode speed is the same for
  every text type, within 3%. Work per token does not depend on the content.
- **F2. 12 GB, warm cache:** every text type stays within 15% of the docs
  prompt (130.6). Worst: Chinese or code. Every type stays above the static
  split (74.5).
- **F3. 8 GB, warm cache:** every type within 20% of docs (87.6). Every type
  stays above the static split (62.1).
- **F4. Cold cache** (server restarted before each run): ~10% below warm for
  every type, as it was for docs in round 1.
- **F5. Routing trace** (which experts each token picks): the most-used 40%
  of experts in each layer overlap 60–80% between the English types, and
  less for Chinese.

What would break the small-card claim: any text type where the cache falls
to the static-split speed or below.

## D. Long context on small cards

KV + recurrent state grow ~25 MiB per 1K tokens (calculated from 200 MiB
per 8K; the recurrent state does not grow). VRAM for context comes out of
the expert cache.

| Budget | Context | Predicted cache left | Predicted decode |
|---|---|---|---|
| 12 GB | 32K | ~7.0 GB | 115–130 tok/s |
| 12 GB | 64K | ~6.2 GB | 100–125 tok/s |
| 12 GB | 128K | ~4.5 GB | 80–110 tok/s |
| 8 GB | 32K | ~2.9 GB | 70–85 tok/s |
| 8 GB | 64K | ~2.0 GB | 60–80 tok/s |
| 8 GB | 128K | ~0.4 GB or does not fit | near static-split speed |

- **D1.** All on the GPU (uncapped): decode at a full 32K context is within
  10% of the 4K speed. Only 10 of 40 layers keep a KV cache.
- **D2.** TTFT grows about linearly with prompt length: ~30 s for a 32K
  prompt on the capped configs (~1000 tok/s prefill), 5–10 s uncapped.
- **D3.** The smallest budget/context pair that still beats the static split
  at 8K is the practical limit. Prediction: 8 GB works to 64K, not 128K.

## Q. Scored tasks instead of KLD

GSM8K test set (1319 grade-school math problems, exact-number answer) and a
fixed 2000-question sample of MMLU (4-choice knowledge questions).
Thinking mode off, temperature 0. Weights are what matter here, not
placement, so each core runs with whatever placement fits.

| Core (KLD from round 1) | Predicted GSM8K vs Q4_K_M | Predicted MMLU vs Q4_K_M |
|---|---|---|
| UD-Q8_K_XL (0.020) | +0 to +2 points | +0 to +1.5 points |
| UD-Q4_K_M (0.049) | baseline | baseline |
| UD-Q2_K_XL (~0.12) | −3 to −8 points | −2 to −5 points |
| UD-IQ2_XXS (0.236) | −5 to −15 points | −3 to −8 points |

- **Q1.** Accuracy ranks the cores in the same order as KLD.
- **Q2.** Q4_K_M is within 2 points of Q8_K_XL on both tasks.
- **Q3.** IQ2_XXS (the "just quantize harder" pick for 12 GB) loses a clear,
  statistically real amount (paired test, p < 0.05) on GSM8K.

What would weaken the article: IQ2_XXS within 2 points of Q4_K_M on both
tasks. Then "4.8x worse KLD" would not mean much in practice.
