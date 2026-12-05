# Experiment Q: does the KLD gap show up on real tasks?

Run 2026-12-05 14:49–18:36 UTC on `<gpu-host>` (RTX 5090 32 GB at 450 W, uncapped VRAM). Predictions:
`PREDICTIONS-2.md` (written before the run).

Question: round 1 measured quality as KLD (how far the output probabilities move from a near-lossless
reference). The "smaller quant" options for 12 and 16 GB had 2.4x and 4.8x the KLD of the Q4 core that the
placement setup keeps. Does that gap show up as wrong answers on scored tasks?

## Setup

- Engine as A–F (llama.cpp b13001, `bench/run_Q.sh`, `bench/qeval.py`). Weights decide quality, not placement, so
  every core runs on the full card with a placement that fits. Q8_K_XL needs 14 expert layers in RAM
  (`--n-cpu-moe 14`); the others fit on the GPU.
- Cores (n-gram table in RAM for all):

  | Label | Core | Table | KLD (round 1) | Where it comes from |
  |---|---|---|---|---|
  | Q8_K_XL | UD-Q8_K_XL | Q8_0 | 0.020 | closest to the reference |
  | Q4_K_M | UD-Q4_K_M | IQ4_NL | 0.049 | the weights the 8/12 GB placement setup keeps (E) |
  | Q2_K_XL | UD-Q2_K_XL | IQ4_NL | 0.117 | the 16 GB "smaller quant" pick (E) |
  | IQ2_XXS | UD-IQ2_XXS | IQ4_NL | 0.236 | the 12 GB "smaller quant" pick (E) |

- Tasks:
  - GSM8K test set, all 1319 problems. Score: the number after the last `####`, else the last number.
  - MMLU, fixed 2000-question sample (`qeval.py prep-mmlu`, seed 42) from the 14042-question test set. 4 choices.
- Chat endpoint, thinking off (`enable_thinking: false`), temperature 0, seed 42, max 1024 output tokens.
  Server `-np 4 -c 16384` (4 parallel requests). Batching can change a greedy output slightly between runs; the
  same setup is used for every core.
- Statistics (`bench/analyze_round2.py`): Wilson 95% interval per score; paired McNemar test against Q4_K_M
  (same questions, counts only the questions where exactly one of the two cores is right).

## A mistake, kept on record

The first Q4_K_M MMLU run used a 16-token output cap and took the first standalone letter. The model often
explains before it answers, so 1104 of 2000 outputs were cut off and 320 had no letter: 71.15%. That run is kept
as `raw/Q/Q4_K_M-mmlu-cap16.jsonl` and is not used. The cap went to 1024 and the answer rule changed to "the final
stated answer" (v2). After the Q2_K_XL run, 71 outputs still had no match (a bare letter on the last line, or
`\boxed{B}`), so the rule got two more patterns (v3, in `qeval.py extract()`). Q4_K_M MMLU was run again with the
1024 cap, and **every MMLU file was rescored with v3** (`qeval.py rescore`), so all four cores are scored by the
same rule. The rule was changed after seeing outputs, but it only looks for the answer letter; it does not look at
which core wrote the output. An output with no letter counts as wrong.

## Results

GSM8K (1319 problems):

| Core | Correct | Accuracy | 95% CI | vs Q4_K_M | Only Q4 right / only this right | McNemar p |
|---|---|---|---|---|---|---|
| Q8_K_XL | 1268 | 96.1% | 95.0–97.0 | −0.4 | 20 / 15 | 0.50 |
| Q4_K_M | 1273 | 96.5% | 95.4–97.4 | – | – | – |
| Q2_K_XL | 1266 | 96.0% | 94.8–96.9 | −0.5 | 23 / 16 | 0.34 |
| IQ2_XXS | 1265 | 95.9% | 94.7–96.8 | −0.6 | 28 / 20 | 0.31 |

MMLU (2000 questions):

| Core | Correct | Accuracy | 95% CI | vs Q4_K_M | Only Q4 right / only this right | McNemar p | No answer found |
|---|---|---|---|---|---|---|---|
| Q8_K_XL | 1627 | 81.3% | 79.6–83.0 | −0.3 | 120 / 114 | 0.74 | 16 |
| Q4_K_M | 1633 | 81.7% | 79.9–83.3 | – | – | – | 10 |
| Q2_K_XL | 1603 | 80.2% | 78.3–81.8 | −1.5 | 157 / 127 | 0.085 | 34 |
| IQ2_XXS | 1568 | 78.4% | 76.5–80.1 | **−3.2** | 196 / 131 | **0.0004** | 58 |

MMLU accuracy on the questions where a letter was found (calculated from the same files): Q4_K_M 82.1%,
Q8_K_XL 82.0%, Q2_K_XL 81.5%, IQ2_XXS 80.7%.

Raw: `raw/Q/<core>-gsm8k.jsonl`, `raw/Q/<core>-mmlu.jsonl` (id, gold answer, model output, score; no question
text), `raw/Q/summary.txt`, `raw/post2-run.txt`.

## Reading

- **GSM8K cannot tell these cores apart.** All four land at 95.9–96.5%, inside each other's intervals. The test
  is too easy for this model with these settings (saturated): the remaining ~4% wrong is mostly the same hard
  problems for every core. A task that every option passes cannot pick between them.
- **MMLU can, at the low end.** IQ2_XXS loses 3.2 points, and the paired test says this is not luck (p = 0.0004).
  Q2_K_XL loses 1.5 points, which is not significant here (p = 0.085). Q8 and Q4 are the same.
- **Part of the IQ2_XXS loss is format, not knowledge.** It gave no clear letter 58 times vs 10 for Q4_K_M. On the
  questions it did answer, the gap is 1.3 points. The low-bit core follows the "answer with only the letter"
  instruction less often. For a tool-calling agent, a missed format is a failed call, so this part of the loss
  matters as much as the wrong answers.
- **KLD got the order right but not the size.** 4.8x the KLD became −0.6 points on GSM8K and −3.2 on MMLU. KLD is
  a good alarm (it ranks the cores, and it is cheap), but it does not say how many answers you lose. Only a
  scored task on your own kind of work says that.
- **For the article:** the placement setup keeps Q4 quality (81.7% MMLU) on a 12 GB budget where the smaller quant
  gives 78.4%. The gap is real but small. The bigger value of placement is the choice: you can keep the
  weights you trust and pay with speed instead of with quality.

## Predictions vs measured

| Prediction | Measured | Verdict |
|---|---|---|
| Q8_K_XL: GSM8K +0 to +2, MMLU +0 to +1.5 | −0.4 / −0.3 (not significant) | failed (no gain, same as Q4) |
| Q2_K_XL: GSM8K −3 to −8, MMLU −2 to −5 | −0.5 / −1.5 (not significant) | **failed**: much smaller |
| IQ2_XXS: GSM8K −5 to −15, MMLU −3 to −8 | −0.6 / −3.2 (MMLU p = 0.0004) | GSM8K **failed**, MMLU held |
| Q1: accuracy ranks the cores in KLD order | MMLU: Q4 ≥ Q8 > Q2 > IQ2_XXS; GSM8K: same, all within noise | held for the low end; Q8 vs Q4 is a tie |
| Q2: Q4_K_M within 2 points of Q8_K_XL on both | 0.4 / 0.3 | held |
| Q3: IQ2_XXS clear, significant loss on GSM8K | −0.6, p = 0.31 | **failed** (it shows on MMLU instead) |
| "Weakens the article": IQ2_XXS within 2 points of Q4 on both tasks | within 2 on GSM8K, not on MMLU (−3.2) | not triggered, but close |

## What this does not show

- Two public tasks, single-turn, thinking off. No tool calling, no long context, no agentic tasks. With thinking
  on, the gaps may grow (longer reasoning gives errors more room) or shrink (the model can correct itself).
- MMLU and GSM8K questions may be in the training data. That lifts every core, and can hide a gap.
- One sample of 2000 MMLU questions. Gaps under ~1.5 points are not resolved at this size.
- The answer rule for MMLU was finished after seeing outputs (see "A mistake"). It is the same rule for all cores.
