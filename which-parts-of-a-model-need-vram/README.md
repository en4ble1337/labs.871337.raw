# which-parts-of-a-model-need-vram

Proof folder for the Labs article "Which Parts of a Model Actually Need to Live in VRAM?"

- `REPORT.md`: full findings (start here)
- `RUN-IT-YOURSELF.md`: step-by-step guide to check your own model on your own box
- `PLAN.md`: experiment plan
- `results/PREDICTIONS.md`, `results/PREDICTIONS-2.md`: predictions written before each round ran
- `results/EXPERIMENT-*.md`, `results/raw/`: per-experiment detail and raw runs
- `bench/inventory.py`: run it on your own GGUF to see which parts are hot and which are cold
- `bench/analyze_trace.py`: see which experts your own workload uses, and what cache size catches them
- `bench/qeval.py`: score any llama-server on GSM8K or MMLU (stdlib Python only)
- `bench/`: benchmark harness
- `deploy/`: setup log, builds, bandwidth tests
- `research/ENGINES.md`: engine survey
- `charts/`: chart data (`charts/data/*.csv`, all measured or calculated here) and the prompts used to draw the article images

Tested 2026-12-04 and 2026-12-05 on an RTX 5090 (450 W cap), PCIe Gen4, llama.cpp b13001.
