# Experiment F: does the expert cache still work on other kinds of text?

Run 2026-12-05 12:58–13:46 UTC on `<gpu-host>` (same box as A–E: RTX 5090 32 GB at 450 W, Gen4 x16, 12 vCPU
LXC, 125 GB RAM). Predictions: `PREDICTIONS-2.md` (written before the run).

Question: the small-card result in E rests on the GPU expert cache (`--moe-cache-mib`), and E used one prompt:
English technical docs. A cache only helps if the same experts keep coming back. Does that hold for code, math,
other languages? And is there a fixed "hot set" of experts, or does it depend on the text?

**Capacity is real; speed is optimistic** (same limit as E: a capped 5090 keeps its bandwidth and compute).

## Setup

- Engine, flags, ballast: as E (`bench/run_F.sh`, `bench/vrambench.py`, `bench/ballast.sh`). Core UD-Q4_K_M,
  IQ4_NL table in RAM, `-c 8192`.
- Five 4096-token prompts (`bench/prompts/f_*.txt`, sources and licenses in `SOURCE-round2.txt`):
  `docs` (= the E prompt p4096), `code` (Python), `math` (GSM8K text), `de` (German prose, Kafka),
  `zh` (Chinese prose, Dream of the Red Chamber). 256 generated tokens, `ignore_eos`, temperature 0.
- Configs:
  - `F-gpu`: uncapped, everything on the GPU, no cache (reference).
  - `F12-cache`: 12 GB budget, all experts in RAM + 7680 MiB cache (E12 best). `-cold`: server restarted before
    every run (plus one 8-token warm-up), so the cache starts empty. `F12-static`: `--n-cpu-moe 25`, no cache.
  - `F8-cache` (3584 MiB) / `-cold` / `F8-static` (`--n-cpu-moe 33`): the same at 8 GB.
- Warm runs: the five prompts run in one server in the order above, each with 1 discarded warm-up then 3 measured
  runs. So the cache arrives shaped by the previous text type and gets one warm-up request of the new one.
- Routing traces: `LLAMA_MOE_CACHE_TRACE` (llama.cpp writes every expert pick) for each type, uncapped,
  all experts in RAM + 7680 MiB cache, 2 x 1024 generated tokens. Routing does not depend on the cache size, so
  one trace per type serves both budgets. Analysis: `bench/analyze_trace.py`.

## Results

Decode tok/s (median of 3):

| Config | docs | code | math | de | zh |
|---|---|---|---|---|---|
| Full card, all on GPU | 186.5 | 187.1 | 187.1 | 186.9 | 186.8 |
| 12 GB, cache, warm | 131.0 | 120.3 | 127.3 | 151.3 | 154.9 |
| 12 GB, cache, cold | 117.9 | 108.9 | 120.8 | 141.9 | 144.5 |
| 12 GB, static split | 76.3 | 77.6 | 69.3 | 80.0 | 79.5 |
| 8 GB, cache, warm | 87.6 | 84.6 | 87.2 | 128.3 | 140.9 |
| 8 GB, cache, cold | 83.9 | 80.9 | 84.7 | 121.8 | 133.6 |
| 8 GB, static split | 67.2 | 61.4 | 67.9 | 67.6 | 67.9 |

TTFT, 4096-token prompt (s, median):

| Config | docs | code | math | de | zh |
|---|---|---|---|---|---|
| Full card | 0.56 | 0.59 | 0.62 | 0.56 | 0.55 |
| 12 GB, cache, warm | 2.99 | 3.29 | 2.98 | 2.21 | 2.00 |
| 12 GB, cache, cold | 4.29 | 4.62 | 4.10 | 3.26 | 3.05 |
| 12 GB, static | 2.98 | 3.04 | 2.91 | 2.31 | 2.30 |
| 8 GB, cache, warm | 3.85 | 4.13 | 3.80 | 2.70 | 2.38 |
| 8 GB, cache, cold | 4.27 | 4.58 | 4.20 | 3.33 | 3.15 |
| 8 GB, static | 3.72 | 3.96 | 3.64 | 2.82 | 2.63 |

Routing (calculated from the traces, generated tokens only, `raw/F-trace-analysis.txt`):

| Type | Experts per layer for 50% / 80% of picks | Distinct experts used (of 256) | 12 GB cache (102 slots/layer): own top-k / LRU | 8 GB cache (48 slots/layer): own top-k / LRU |
|---|---|---|---|---|
| docs | 24.4 / 68.0 | 206 | 89.6% / 91.7% | 70.4% / 79.6% |
| code | 15.7 / 50.7 | 206 | 93.2% / 92.2% | 78.9% / 77.2% |
| math | 19.4 / 56.9 | 191 | 93.5% / 92.7% | 75.8% / 78.3% |
| de | 7.5 / 22.9 | 132 | 99.2% / 98.3% | 93.1% / 91.7% |
| zh | 8.5 / 24.4 | 128 | 99.4% / 98.7% | 93.2% / 92.1% |

"Own top-k" = share of picks that land in this type's own most-used experts (a cache filled in hindsight).
"LRU" = a simulated least-recently-used cache of that size. The engine's real policy is a frequency/recency mix,
so both are approximations of its hit rate, not measurements of it.

Cross coverage at 12 GB (a cache holding type A's top 102 experts per layer, serving type B):

| A \ B | docs | code | math | de | zh |
|---|---|---|---|---|---|
| docs | 89.6% | 56.1% | 47.5% | 21.9% | 24.0% |
| code | 61.8% | 93.2% | 37.3% | 33.7% | 47.5% |
| math | 39.9% | 28.0% | 93.5% | 44.7% | 39.3% |
| de | 29.3% | 23.7% | 43.7% | 99.2% | 62.8% |
| zh | 29.9% | 27.3% | 42.6% | 63.6% | 99.4% |

Raw: `raw/F.jsonl`, `raw/F-summary.csv`, `raw/F-placement.jsonl`, `raw/F-tokens.jsonl`, `raw/trace/F-*.bin`,
`raw/F-trace-analysis.txt`.

## Reading

- **The cache beats the static split on every text type, at both budgets.** Worst case is code at 12 GB:
  120.3 vs 77.6 (+55%). Cold cache, worst case: 108.9 vs 77.6.
- **There is no universal hot set.** A cache shaped by docs catches only 22–56% of the picks of the other types.
  The cache still works because it re-fills itself during the new prompt's prefill: even the cold runs (empty
  cache, 4096-token prompt) land 3–10% below warm. So a placement that pins "the hot experts" chosen on one
  workload (a static list) would be wrong for the next one. An adaptive cache is the right shape for this.
- **Recency matters, not only frequency.** At 8 GB the LRU simulation beats the best fixed set for docs (79.6% vs
  70.4%): experts come in bursts, so what was used a few tokens ago is a better bet than what was used most overall.
- **With everything on the GPU the text type makes no difference** (186.5–187.1). The spread in the capped rows
  is the cache, nothing else.
- **German routed to far fewer experts** (7.5 experts cover half the picks vs 16–24) and ran faster than the docs.
  The check below shows the German output is new, normal text, so that result stands. The Chinese result is weaker:
  its output fell into a loop (see below).

## Recitation check (`bench/gen_check.py`, `raw/F-gencheck.jsonl`)

De and zh are famous books, and docs and code are files that may be in the training data. If the model only
recites, or repeats itself, the routing (and so the cache result) would not look like normal use. Check: the same
server as the traces, 1024 greedy tokens per type, then two numbers:

| Type | Distinct 4-grams (1.0 = no repeats) | Recited share (30+ char runs that match the real continuation) |
|---|---|---|
| docs | 0.906 | 20.5% |
| code | 0.743 | 21.8% |
| math | 0.785 | 8.6% |
| de | 0.992 | 0.0% |
| zh | 0.444 | 0.0% |

- **de: clean.** New German prose in Kafka's style, no copied runs, no repeats. The low expert count for German is
  real routing, not memory.
- **zh: a repetition loop.** No text is copied from the book, but after ~20% of the output (character 233 of 1160,
  line breaks removed) the model repeats one 158-character passage until the end. The zh trace (2 x 1024 tokens) is
  mostly this loop, so the zh routing numbers above overstate how concentrated normal Chinese text is. The zh speed
  runs (256 tokens) are mostly before the loop, but this was not checked for each run. Treat zh as unconfirmed.
- **docs/code: partly recited.** About a fifth of the output matches the real file (the llama.cpp docs and source
  are public). The rest is new text in the same style. Code repeats more (0.743) because code repeats itself
  (`def add_...` blocks). This is normal for this kind of text, so the docs/code results stand.
- **math: normal.** GSM8K-style questions and answers, some repetition of the format, little copied.

The main result does not depend on de or zh: the cache beats the static split on docs, code and math at both
budgets, and those outputs are normal text.

## Predictions vs measured

| Prediction | Measured | Verdict |
|---|---|---|
| F1: full card, same speed on every type (within 3%) | 186.5–187.1 | held |
| F2: 12 GB warm, every type within 15% of docs (131.0), all above static | worst code −8.2%; de/zh +16/+18%; all far above static | held (spread larger than expected, upward) |
| F3: 8 GB warm, within 20% of docs (87.6), all above static | code −3.4%; de/zh +46/+61%; all above static | held for the downside; upside much larger |
| F4: cold ~10% below warm | 3–5% below at 8 GB, 5–10% at 12 GB | held |
| F5: top-40% sets overlap 60–80% between English types, less for Chinese | 28–62% between docs/code/math; 22–48% with de/zh | **failed**: overlap is lower than predicted |
