# Run it on your own box

Companion to the Labs article
[Which Parts of a Model Actually Need to Live in VRAM?](https://labs.871337.xyz/labs/which-parts-of-a-model-need-vram/).

My numbers are from my box. Yours will be different. The method carries over.

You need your model as a GGUF file, llama.cpp, Python 3, and the scripts in `bench/`.
The full results are in [`REPORT.md`](REPORT.md).

## 1. Find out what's hot

Run the inventory on your model (give it all the shards):

```bash
python3 bench/inventory.py <your-model>.gguf
```

For every part of the model it shows two numbers: GB stored and GB read per token.

- Big and barely read, like a lookup table: it can go to RAM.
- Read for every token, like the core path: it stays on the GPU.
- The experts sit in between.

## 2. Measure your RAM speed, then predict

Every byte you move out of VRAM gets read at RAM speed instead. Spec sheets are
optimistic, so measure it. I used [STREAM](https://www.cs.virginia.edu/stream/) and
took the Triad number (mine: ~70 GB/s). For the GPU, the spec number is close enough
(mine measured 95% of it). How I built and ran both tests: `deploy/SETUP.md`.

Then ask the inventory what a placement should do:

```bash
python3 bench/inventory.py <your-model>.gguf --gpu-bw <GPU GB/s> --ram-bw <RAM GB/s> --cpu <part>
```

Use the part names from step 1, like `ngram_table` or `routed_experts`. `--cpu` can be
given more than once. It prints a best case, and real speed is always lower. But if a
test lands way below it, something is wrong. That's how the "everything in VRAM" trap
stood out: predicted about the same as RAM, measured 80x slower.

## 3. Move the lookup tables out first

They're big and barely read, so this is the cheapest VRAM you'll ever get back. In
llama.cpp, `-ot <tensor-name>=CPU` keeps a tensor in RAM. Use the tensor names the
inventory shows (`--list-other` prints the ones it couldn't sort).

## 4. Then the experts: try both ways on the same VRAM

- **Layer split:** the smallest `--n-cpu-moe N` that fits.
- **Expert cache:** all experts in RAM (`--n-cpu-moe` set to every layer) plus the
  biggest `--moe-cache-mib` that fits. A cache on top of a partial layer split never
  fit for me.

"Fits" means it survives a real request, not just a clean start. Some of my configs
loaded fine, then ran out of memory on the first real prompt. `bench/lib_fit.sh` shows
how I searched: a binary search on `N`, and on the cache size in 512 MiB steps.

Leave room for context. The load log shows the KV cache size, and it comes out of the
same VRAM (mine: 25 MiB per 1K tokens). A model that keeps a KV cache in every layer
uses a lot more.

With experts on the CPU, leave a core or two free. With all 12 vCPUs I got short
stalls. `-t 10` fixed them.

## 5. Check what the engine actually did

Placement is a request, not a guarantee. While it's generating, watch the PCIe traffic:

```bash
nvidia-smi dmon -s t
```

A steady flood close to your PCIe limit means something gets copied every token. In
the trap, I saw ~31 GB/s the whole time. To see which device runs each step, run with
`GGML_SCHED_DEBUG=2`. `bench/evidence_A1_sched.sh` is the exact run that found the trap.

## 6. Score quality on your own work

Pick a test the model doesn't already ace. GSM8K scored 2-bit the same as 8-bit here,
so it couldn't tell them apart. `qeval.py` scores any running llama-server on GSM8K or
MMLU (Python standard library only):

```bash
python3 bench/qeval.py run gsm8k <data.jsonl> <out.jsonl> --port <port> --workers 4
```

Read some raw answers before you trust a score. My first MMLU run said 71% because I
cut the answers off too short. The real score was 81.7%.

## Optional: see which experts your work uses

Set `LLAMA_MOE_CACHE_TRACE=<file>` when you start llama-server with the expert cache,
run your own kind of text, then:

```bash
python3 bench/analyze_trace.py --frac <cache share> <name>=<trace file>
```

It shows how many experts per layer cover most of the picks, and what cache size would
catch them. The `--frac` value comes from the cache line in the server log. Details are
at the top of the script.

## Optional: fake a smaller card

I tested the 12 GB and 8 GB budgets on the 5090 by holding the rest of the VRAM with a
small CUDA program (`deploy/vram-ballast.cu`, calibrated by `bench/ballast.sh`). What
fits is real. Speed is a best case: a real small card has less bandwidth, and often a
narrower PCIe link.

## What carries over and what doesn't

- Carries over: place parts by bytes read per token, not by size. Lookup tables are
  cheap anywhere, if the engine reads them where they live. The cost of experts in RAM
  follows your RAM bandwidth. A cache that follows usage beats a fixed split. What fits
  in a VRAM budget is the same on a real card.
- Doesn't: every tok/s, the flag names (`--moe-cache-mib` is new), the table trap
  (a missing GPU kernel in llama.cpp b13001, probably fixed soon), and Q6 running at
  Q4 speed (a model that reads little per token, on a very fast GPU).

More in `REPORT.md`, sections 9 to 11.
