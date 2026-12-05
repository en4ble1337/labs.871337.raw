# Chart and table prompts for Codex

Nine images for the article "Which Parts of a Model Actually Need to Live in VRAM?".
Every number is already in `charts/data/*.csv`. These values were measured or calculated in this folder.
The article already contains the image lines, so when each PNG is in place the article picks it up.
The paste snippet is listed only so you can check the filename.

## Paths (relative to the workspace root `labs.871337/`)

- Data: `labs.871337.raw/which-parts-of-a-model-need-vram/charts/data/`
- Scripts go here: `labs.871337.raw/which-parts-of-a-model-need-vram/charts/` (one `make_<name>.py` per image)
- PNGs go here: `labs.871337.xyz/content/labs/which-parts-of-a-model-need-vram/`

## Rules for every image (paste this block above each prompt)

```text
Rules:
- Read the numbers ONLY from the CSV named below. Never type, round differently, invent or "fix" a number.
  Show values as they are in the CSV (1 decimal for tok/s and %, as stored).
- Python 3 + matplotlib only. One script per image, saved next to the data as charts/make_<name>.py.
  The script reads the CSV with csv or pandas and writes the PNG. Re-running it must give the same image.
- Style must match the existing chart labs.871337.xyz/content/labs/stop-tuning-flags-you-havent-measured-find-the-bottleneck-first/chart-three-configs.png:
  white background, DejaVu Sans, bold title (~20 pt), one-line subtitle under it saying what the axis
  measures and "higher is better" / "lower is better", light grey horizontal gridlines, no top/right spines,
  value labels on top of every bar, a small one-line footnote at the bottom with the test conditions.
- Colors: the option the article recommends (expert cache / Q4 kept) = #2F6BFF (blue).
  Baselines = #9CA0A8 (light grey) and #5F6368 (dark grey). The "bad" or "trap" value = #D9534F (red), only
  where the prompt says so. Nothing else. No gradients, no 3D, no shadows, no emoji.
- Size: 2500 x 1480 px (figsize 12.5 x 7.4 in, dpi 200), PNG, tight but with the footnote visible.
- Text in plain words. No hype words in titles ("massive", "game-changer", "unlock"). Use the exact titles given.
- Tables (images whose name starts with "table-"): same look as
  labs.871337.xyz/content/labs/stop-tuning-flags-you-havent-measured-find-the-bottleneck-first/settings_table.png:
  dark background #1E1F22, header row #2B2D31 with bold white text, body text #E6E6E6, thin #3A3C41 cell
  lines, model names and flags in a monospace font, left-aligned. Render with matplotlib table or draw it
  with text boxes; width 2000 px, height to fit.
- After writing each PNG, open it and check: every number on the image matches the CSV, nothing overlaps,
  nothing is cut off.
```

---

## 1. table-model-parts.png

Snippet already in the article:
`![Each part of the model: how big it is, and how much of it is read for every token](table-model-parts.png)`

```text
Make a table image from charts/data/parts.csv. Save the script as charts/make_table_model_parts.py and the image
as labs.871337.xyz/content/labs/which-parts-of-a-model-need-vram/table-model-parts.png.

Columns, in this order, with these headers:
  Part | What it does | Stored | % of file | Read per token | % of reads | Hot or cold | Where it lives on a small card
"Stored" = stored_gb with " GB" added. Keep every other value exactly as in the CSV.
The "Total" row is the last row, bold, with a slightly lighter background (#2B2D31).
Color only the "Hot or cold" cell text: Hot = #FF8A80, Warm = #FFD180, Cold = #82B1FF, Unused = #9CA0A8.
Title above the table, white bold: "About 7% of the model does 80% of the reading"
Footnote, small grey: "Qwen4-35B-A3B, UD-Q4_K_M core + IQ4_NL n-gram table, 35.17 GB. Calculated from tensor sizes (bench/inventory.py), not measured."
```

## 2. chart-table-placement.png

Snippet: `![Decode speed with the n-gram table in VRAM, RAM, and on an NVMe SSD](chart-table-placement.png)`

```text
Bar chart from charts/data/table_placement.csv. Script charts/make_chart_table_placement.py.
Four bars, x = n_gram_table_in (in CSV order), y = decode_tok_s. Linear y axis from 0 to 220.
Colors: VRAM bar #D9534F (red, it is the trap), the other three #2F6BFF.
Value label on every bar. The VRAM bar is tiny (2.44): put its label just above it, and add an annotation arrow
pointing at it with the text: "No GPU kernel for this table format:\nthe whole 11 GB table was copied to the CPU every token"
Under each x label, a second smaller grey line with the TTFT: "TTFT 0.61 s" etc. from ttft_s_4k_prompt.
Title: "Where the n-gram table lives"
Subtitle: "Decode speed, tokens per second (higher is better)"
Footnote: "RTX 5090 (450 W), llama.cpp b13001, UD-Q3_K_XL core + IQ4_NL table, 4,096-token prompt, 256 output tokens, median of 3. Tested 2026-12-04."
```

## 3. chart-spill-vs-cache.png

Snippet: `![Decode speed vs number of expert layers moved to RAM, with the expert cache at the same VRAM](chart-spill-vs-cache.png)`

```text
Line chart from charts/data/spill.csv and charts/data/cache.csv. Script charts/make_chart_spill_vs_cache.py.
x axis = VRAM used (MiB), shown as GB with 1 decimal (MiB / 1024), reversed so it goes from most VRAM (left) to least (right).
Line 1, dark grey #5F6368, round markers: spill.csv vram_mib vs decode_tok_s. Label each point with
"N layers in RAM" using expert_layers_in_ram (e.g. "0", "8", ... "40") as a small grey tag, plus the tok/s value.
Line 2, blue #2F6BFF, square markers: cache.csv vram_mib vs decode_tok_s_warm. Label each point with
"cache 0 / 2 / 4 / 8 GiB" and the tok/s value.
Legend: "Static split: whole layers of experts in RAM" and "All experts in RAM + GPU cache for the used ones".
Add one annotation at about 11.9 GB VRAM: a vertical dotted grey line, and the text
"Same VRAM: 79.8 vs 150.3 tok/s" (take both numbers from the CSVs: spill row 24, cache row 8).
y axis 0 to 210.
Title: "Move experts by how often they're used, not by layer"
Subtitle: "Decode speed, tokens per second (higher is better)"
Footnote: "RTX 5090 (450 W), full 32 GB, llama.cpp b13001, UD-Q4_K_M + IQ4_NL table in RAM, 512-token prompt, median of 3. Tested 2026-12-04."
```

## 4. table-small-cards.png

Snippet: `![Options per VRAM budget: smaller quant vs static split vs expert cache, with speed, wait time, RAM and quality](table-small-cards.png)`

```text
Table image from charts/data/small_cards.csv. Script charts/make_table_small_cards.py.
Columns and headers:
  VRAM budget | Option | Model | VRAM used | System RAM | Decode tok/s | Wait (TTFT, 4K prompt) | MMLU | KLD
Format: budget as "24 GB"; vram_mib as "22,735 MiB"; system_ram_gb as "12.4 GB"; ttft as "0.56 s"; mmlu as "81.7%".
Empty cells show "—". The 8 GB "Smaller quant" row: put the model text "nothing fits (IQ1_S needs 8,553 MiB)"
in the Model cell and "—" in the rest, text in #FF8A80.
Group rows by budget with a thicker line between budgets, and show the budget only on the first row of each group.
Highlight the three "all experts in RAM + ... cache" rows: text #FFFFFF bold, background #22324F.
Title: "What a smaller card buys you: three ways to fit a 35 GB model"
Footnote: "Small cards emulated on an RTX 5090 (450 W) by holding VRAM with a ballast: what fits is real, speed is a best case. MMLU: 2,000-question sample, thinking off. Same Q4 weights = same quality score. Tested 2026-12-04/05."
```

## 5. chart-text-types.png

Snippet: `![Decode speed by kind of text: expert cache vs static split at 12 GB and 8 GB](chart-text-types.png)`

```text
Grouped bar chart from charts/data/text_types.csv. Script charts/make_chart_text_types.py.
Two panels side by side, sharing the y axis (0 to 200): left "12 GB", right "8 GB".
In each panel, x = the five kinds of text (labels: Docs, Code, Math, German, Chinese).
Three bars per kind: "cache (warm)" #2F6BFF, "cache (cold)" lighter blue #8FB0FF, "static split" #9CA0A8.
Value labels on the bars, small font, so they don't overlap.
Draw the "Full card, all on GPU" row as a thin dashed dark grey horizontal line across each panel at its
values (they are 186.5–187.1, a single line at each text type's own value is fine), labeled once "full card".
Put a small grey footnote marker "*" after the "Chinese" label and add to the footnote:
"* Chinese output fell into a repetition loop; treat as unconfirmed."
Title: "The cache wins on every kind of text"
Subtitle: "Decode speed, tokens per second (higher is better)"
Footnote: "RTX 5090 (450 W) capped to 12 / 8 GB with a ballast, UD-Q4_K_M, 4,096-token prompts, 256 output tokens, median of 3. Cold = server restarted, cache empty. Tested 2026-12-05."
```

## 6. chart-hot-set-overlap.png

Snippet: `![How well a cache filled for one kind of text serves another kind](chart-hot-set-overlap.png)`

```text
Heatmap from charts/data/hot_set_overlap.csv. Script charts/make_chart_hot_set_overlap.py.
Rows = cache_filled_for, columns = the text being served. Labels: Docs, Code, Math, German, Chinese.
Cell value = % (show "89.6%" etc. in every cell, black text on light cells, white on dark).
Colormap: white (0%) to #2F6BFF (100%), fixed range 0–100. Outline the diagonal cells with a thin dark border.
y axis label: "Cache filled with the top experts of..."   x axis label: "...serving this kind of text"
Title: "There is no single hot set of experts"
Subtitle: "Share of expert picks a 12 GB cache would catch (higher is better)"
Footnote: "Calculated from llama.cpp routing traces (every expert pick logged), 102 of 256 experts per layer cached, 2 x 1,024 generated tokens per text type. Chinese trace includes a repetition loop. Tested 2026-12-05."
```

## 7. chart-long-context.png

Snippet: `![Decode speed and wait time at 32K, 64K and 128K context on the full card, 12 GB and 8 GB](chart-long-context.png)`

```text
Two-panel line chart from charts/data/long_context.csv. Script charts/make_chart_long_context.py.
x axis in both panels: context 32K, 64K, 128K (categorical, from context_tokens).
Three lines in both panels: "Full card" #5F6368, "12 GB" #2F6BFF, "8 GB" #8FB0FF. Markers on points, value labels.
Left panel: decode_tok_s, y 0 to 200, panel title "Decode speed (tok/s, higher is better)".
Right panel: ttft_s, y 0 to 160, panel title "Wait before the first token (s, lower is better)".
In the left panel, next to the 8 GB point at 128K, a small note: "expert cache down to 512 MiB" (expert_cache_mib).
Title: "Long context on a small card costs wait time first"
No subtitle (the panel titles do the job).
Footnote: "RTX 5090 (450 W) capped with a ballast, UD-Q4_K_M, all experts in RAM + the largest expert cache that fits next to the KV cache. 256 output tokens, median. Tested 2026-12-05."
```

## 8. chart-quality.png

Snippet: `![Accuracy on GSM8K and MMLU for four quantizations, with 95% intervals](chart-quality.png)`

```text
Two-panel bar chart from charts/data/quality.csv. Script charts/make_chart_quality.py.
Left panel "GSM8K (1,319 problems)": bars = gsm8k_pct, error bars from gsm8k_ci_low / gsm8k_ci_high.
Right panel "MMLU (2,000 questions)": bars = mmlu_pct, error bars from mmlu_ci_low / mmlu_ci_high.
y axis in both panels from 70 to 100 (say "axis starts at 70%" in the footnote, so nobody misreads it).
x = model, in CSV order. Under each model name, a small grey second line "KLD 0.020" etc.
Colors: UD-Q4_K_M #2F6BFF; UD-Q8_K_XL #5F6368; UD-Q2_K_XL #9CA0A8; UD-IQ2_XXS #D9534F.
Value label on each bar (e.g. "96.5%").
Right panel only: above the IQ2_XXS bar write "−3.2 pts, p = 0.0004"; above Q2_K_XL "−1.5 pts, p = 0.085".
Title: "4.8x the KLD, but only a few points on real tasks"
Subtitle: "Accuracy, % correct (higher is better), 95% intervals"
Footnote: "Thinking off, temperature 0. p = paired McNemar test vs UD-Q4_K_M. Axis starts at 70%. Tested 2026-12-05."
```

## 9. (optional) cover.webp

Only if you want a cover like the Proxmox article. Not linked in the article yet.

```text
Make a simple napkin-style sketch, black ink on off-white paper, slightly rough lines, no color except one blue
accent (#2F6BFF). Left: a GPU card drawn as a small box labeled "VRAM" holding three small blocks labeled
"attention", "router", "hot experts". Right: a bigger box labeled "RAM" holding a big block "n-gram table" and a
pile of small blocks "cold experts". Blue arrows: a few small blocks move from RAM to VRAM, labeled "cache".
Hand-written title at the top: "What actually needs VRAM?". No logos, no brand names, no people, no extra text.
1600 x 900, save as labs.871337.xyz/content/labs/which-parts-of-a-model-need-vram/cover.webp.
```

If you add the cover, add this to the article front matter:

```yaml
cover:
  image: "cover.webp"
  alt: "Napkin sketch: hot parts of the model in VRAM, the n-gram table and cold experts in RAM, a few experts cached back to the GPU"
  relative: true
```
