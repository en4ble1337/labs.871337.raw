# Engine research: which engine lets us place each part of Qwen4-35B-A3B?

Researched 2026-12-04. Web only. Nothing was run, installed, or tested.
Every claim has a link. "Not found" means I looked and did not find it.
"Inference" means I worked it out from sources; it was not stated anywhere.

## Recommendation

- **Primary: mainline llama.cpp, build b12969 or newer** (Qwen4 landed in PR #33626, release b12969, commit 74e7f44, 2026-12-03).
  It gives a separate control for every component class: the n-gram table (`--lazy-mode` + `--load-mode` + `-ot`), routed experts (`-cmoe` / `-ncmoe` / `-ot`), shared expert and attention/DeltaNet (`-ot`), and the output head (`-ot`). It runs from GGUF, so the tensor names in the file are the names the placement flags match. And it has `--moe-cache-mib`, an LRU GPU cache for host-side experts, which is a direct test of the "hot vs cold" thesis.
- **Backup: ik_llama.cpp, main after PR #3083** (Qwen4 and Qwen4-MoE, merged 2026-12-04, which is today).
  It has the same `-ot` / `-cmoe` / `-ncmoe` controls, plus `-dple` to keep the n-gram table on the file. It is very new, and multi-sequence QSA is not supported (keep `-np 1`).
- **Not suitable for this article:** vLLM and SGLang. They can place the n-gram table on GPU, in pinned RAM, or on disk. But they give no per-class control over experts, shared expert, or attention. Neither one is documented on an RTX 5090, and there is no GGUF path for this architecture. FP8 GPU weights are 39.7 GB, which does not fit in 32 GB.
- **Unsloth Desktop** wraps llama.cpp and picks the placement for you. That is the opposite of what the article needs.
- **KTransformers:** no Qwen4 support found.

## Engine x criteria

| Engine | (a) qwen4exp on a 5090 today | (b) per-component placement | (c) tensor names visible | (d) reader can reproduce | (e) speed (reported, not ours) |
|---|---|---|---|---|---|
| llama.cpp mainline b12969+ | Yes for Qwen4 support ([#33626](https://github.com/ggml-org/llama.cpp/pull/33626)). The qwen4exp arch was already benchmarked on an RTX 5090 with PCIe 4.0 x16 in [#29887](https://github.com/ggml-org/llama.cpp/pull/29887), using Qwen3.8-Flash-Next. No public Qwen4-35B-A3B run on a 5090 found. | Yes, for all five classes (flags below) | Yes. GGUF names, `-ot` regex on names, and the load log | Yes. Prebuilt release tarballs plus HF GGUF | 1.77x to 2.20x decode from `--moe-cache-mib` on a 5090 (Qwen3.8-Flash-Next) |
| ik_llama.cpp main (after #3083) | Probably. qwen4exp MTP was tested on an "RTX 5090 (32 GB, sm_120)" in [#2369](https://github.com/ikawrakow/ik_llama.cpp/pull/2369). Qwen4 itself was tested only on GB10 and a 4070 ([#3083](https://github.com/ikawrakow/ik_llama.cpp/pull/3083)). | Yes: `-ot`, `-cmoe`, `-ncmoe`, `-dple` | Yes (GGUF) | Medium. Build from source; support is one day old | 57.1 t/s TG (63.9 with MTP) on a 4070 with routed experts on CPU (#3083) |
| vLLM (`vllm/vllm-openai:qwen4`, PR #71659) | Not documented for a 5090. FP8 GPU weights are 39.7 GB, which does not fit. | n-gram table only (`EngramConfig.cpu_offload` / `disk_offload`). No per-class expert placement found. | No GGUF names. HF safetensors names. | Low on 32 GB | n/a |
| SGLang (`lmsysorg/sglang:qwen4`) | Not documented for a 5090. Has SM120 Qwen4 perf PRs (#55375, #55378). | n-gram table only (`--ple-offload-embedding`, `--ple-offload-backend file`, `--no-ple-offload-embedding`). Documented for Qwen3.8-Flash-Next. | No GGUF | Low on 32 GB | n/a |
| KTransformers | Not found | n/a | n/a | n/a | n/a |
| Unsloth Desktop | Yes (wraps llama.cpp) | Automatic, hidden | No | Yes, but not controllable | n/a |

## Model facts that matter for placement (checked)

From the official [config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json):

- `hidden_size: 2048`, `vocab_size: 248320`, `num_hidden_layers: 40`, `max_position_embeddings: 1048576`.
- `num_experts: 256`, `num_experts_per_tok: 8`, `moe_intermediate_size: 512`, `shared_expert_intermediate_size: 512`.
- `layer_types`: 3x `linear_attention` then 1x `full_attention`, repeated, which gives 10 full-attention layers (indices 3, 7, ..., 39).
- n-gram table: `ple_layer_ids: [2]`, `ple_embed_dim: 2048`, `ngram_size: 3`, `ngram_vocab_size_base: 10000000`, `heads_per_ngram: 8`, `ple_conv_kernel_size: 4`, `split_ngram_parts: 128`.
- Sparse attention: `indexer_budget: 2048`, `indexer_compress_ratio: 4`.
- MTP: `mtp_num_hidden_layers: 1`, `mtp_use_dedicated_embeddings: false`.

### Unsloth GGUF files (checked on the HF file tree)

[`UD-Q4_K_M/`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M) (the folder is `UD-Q4_K_M`; there is no plain `Q4_K_M`):

| File | Size | Contents |
|---|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23.7 GB | everything except the n-gram table (MTP head included, per the Unsloth MTP doc) |
| `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11.5 GB | only `per_layer_token_embd.weight`, at IQ4_NL |

[`engram/`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram):

| File | Size on tree | Size in README |
|---|---|---|
| `Qwen4-35B-A3B-engram-BF16.gguf_file` | 41 GB | 40.96 GB |
| `Qwen4-35B-A3B-engram-Q8_0.gguf_file` | 21.8 GB | 21.76 GB |
| `Qwen4-35B-A3B-engram-Q5_1.gguf_file` | 15.4 GB | 15.36 GB |
| `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | 11.5 GB | 11.52 GB |
| `README.md`, `set_split.py` | 5 kB, 350 B | |

[`MTP/`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP): `mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.01 GB. The [Unsloth MTP doc](https://unsloth.ai/docs/models/mtp.md) says Qwen4 "includes its MTP head in the first GGUF split" and needs no separate draft download. So this file looks optional. The `mtp_only` path in the converter ([#33626](https://github.com/ggml-org/llama.cpp/pull/33626/files)) suggests it is an MTP-only GGUF. Unverified.

**Important for the article:** the non-table part (shard 1) is 23.7 GB. It fits in 32 GB of VRAM on its own. The 11.5 GB table is what pushes the 35.2 GB file past 32 GB.

## llama.cpp mainline: details

### Support history

- qwen4exp arch added for Qwen3.8-Flash-Next: [#27742](https://github.com/ggml-org/llama.cpp/pull/27742), merged around b10660. MoE in that model is 512 experts, top-10; Qwen4 is different.
- Lazy tensor reads: [#27794](https://github.com/ggml-org/llama.cpp/pull/27794) (`TENSOR_READ_LAZY`, merged 2026-08-27, commit fac889f). Byte ranges of lazy tensors go to `llama_mmap`, which skips prefetch and sets `MADV_RANDOM` on them.
- [#27837](https://github.com/ggml-org/llama.cpp/pull/27837) (merged 2026-08-30): "If tensor is decided to be "lazy-read", it will be mmap'ed no matter what." Lazy-read wins over `--load-mode` and `-ot`.
- [#27969](https://github.com/ggml-org/llama.cpp/pull/27969) (merged 2026-08-30, commit bebc935): renamed `--tensor-read-lazy` to `--lazy-mode` / `-lzm`.
- qwen4exp attention fix: [#29751](https://github.com/ggml-org/llama.cpp/pull/29751) (merged 2026-10-01).
- MoE GPU expert cache: [#29887](https://github.com/ggml-org/llama.cpp/pull/29887) (merged 2026-10-07).
- iGPU lazy-mode fallback fix: [#31957](https://github.com/ggml-org/llama.cpp/pull/31957). Merge status not confirmed.
- **Qwen4: [#33626](https://github.com/ggml-org/llama.cpp/pull/33626), "model: qwen4", merged 2026-12-03, commit 74e7f44, release [b12969](https://github.com/ggml-org/llama.cpp/releases/tag/b12969).** It maps `Qwen4MoeForCausalLM` / `Qwen4MoeForConditionalGeneration` onto the existing qwen4exp converter and graph, adds a `qwen4` pre-tokenizer and the chat template.
- b12969 Linux assets: `llama-b12969-bin-ubuntu-cuda-12.8-x64.tar.gz` and `llama-b12969-bin-ubuntu-cuda-13.5-x64.tar.gz` (plus `cudart-...` tarballs).

### Flags (quoted from the [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md))

- `-lm, --load-mode MODE`: `auto` (mmap unless a device lacks it), `none`, `mmap`, `mlock`, `mmap+mlock`, `dio`. Env `LLAMA_ARG_LOAD_MODE`. `--no-mmap` and `--mlock` no longer exist as flags.
- `-lzm, --lazy-mode MODE`: "on: read the rows of such tensors from disk on demand instead of keeping them resident (requires mmap)". `auto` = on, but only for tensors larger than 4 GiB. `off` = always resident.
- `-ot, --override-tensor`: "override tensor buffer type".
- `-cmoe, --cpu-moe`: "keep all Mixture of Experts (MoE) weights in the CPU".
- `-ncmoe, --n-cpu-moe N`: MoE weights of the first N layers in the CPU.
- `--moe-cache-mib`: "GPU cache size in MiB for the MoE experts kept in the CPU." Default 0 (off).
- `--ple, --shard FNAME,...`: "extra GGUF shards for the model". `--ple` is an alias for `--shard`. This is how you swap in a different table precision.
- `--fit`: auto-adjusts unset arguments to fit device memory. **Default on.**
- `-ngl`: number of layers in VRAM (`auto` default).
- `--spec-type`: includes `draft-mtp`. `--spec-draft-n-max` default 3.

### Tensor names

- n-gram table: `per_layer_token_embd.weight`, one global tensor (no `blk.N.` prefix), shape 128 x 160,003,584. In `llama-arch.cpp` it is `LLM_TENSOR_LAYER_INPUT` with `GGML_OP_GET_ROWS` ([llama-arch.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-arch.cpp)). Input-layer tensors live on the host by default.
- Other name formats exist in `llama-arch.cpp`: `blk.%d.ffn_{gate,up,down}_exps`, `blk.%d.nextn.*`, `blk.%d.hc_*`, `blk.%d.ssm_*`, `blk.%d.indexer.*`. **Which of these qwen4exp actually uses was not confirmed.** The inventory script (gguf dump of shard 1) must be the source of truth.

### Placement recipes (built from the flags above; none were tested)

Base: `llama-server -m <shard1>.gguf -ngl all -fa on --jinja -c 32768 -np 1 --fit off`

`--fit off` matters: with fit on, llama.cpp may change unset placement to fit memory, which would muddle the experiment.

| Component | GPU | RAM | Disk (SSD) |
|---|---|---|---|
| n-gram table `per_layer_token_embd` | `--lazy-mode off -ot per_layer_token_embd=CUDA0` (untested; needs about 11.5 GB free, so pair it with experts on CPU) | `--lazy-mode off --load-mode mmap+mlock` (table goes to the host by default as an input-layer tensor; `-ot per_layer_token_embd=CPU` makes it explicit) | `--lazy-mode on --load-mode mmap` (`-ot` is ignored for lazy tensors per #27837). Caveat: page cache, see risks |
| Routed experts (all) | default with `-ngl all` | `-cmoe` | `-cmoe --load-mode mmap` plus memory pressure (no explicit "disk" mode for experts found) |
| Routed experts (some layers) | | `-ncmoe N`, or `-ot "blk\.(0\|1\|2)\.ffn_.*_exps=CPU"` | |
| Hot experts cached on GPU | `-cmoe --moe-cache-mib <MiB>` (start around 10% of expert size, per #29887) | | |
| Shared expert | default | `-ot "ffn_.*_shexp=CPU"` (assumes the `_shexp` suffix; confirm in the dump) | |
| Attention / DeltaNet / indexer | default | `-ot "blk\.\d+\.(attn_\|ssm_\|indexer).*=CPU"` (assumes names; confirm in the dump) | |
| Output head | default with `-ngl all` | `-ot "^output\.weight=CPU"` | |
| MTP head | `--spec-type draft-mtp --spec-draft-n-max 2` | | |

Unsloth's own command is `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` ([Unsloth MTP doc](https://unsloth.ai/docs/models/mtp.md)). Per #27837 the `-ot` part does nothing when lazy mode is on. Since the table is 11.5 GB (more than 4 GiB), `--lazy-mode auto`, the default, already acts as `on`.

### MTP

- Generic MTP: [#22673](https://github.com/ggml-org/llama.cpp/pull/22673), merged 2026-05-16. `--spec-type draft-mtp`.
- qwen4exp MTP: [#29761](https://github.com/ggml-org/llama.cpp/pull/29761) was merged 2026-10-01 into branch `aman/qwen4-opt`, **not master**. A fork commit says "upstream merged Qwen4Exp MTP itself (#29761)". The older [#27836](https://github.com/ggml-org/llama.cpp/pull/27836) is still an open draft.
- The [HF Qwen4 blog](https://huggingface.co/blog/qwen4) shows llama.cpp with `--spec-type draft-mtp --spec-draft-n-max 3`. [Unsloth](https://unsloth.ai/docs/models/qwen4) recommends depth 2 (about 1.3x decode).
- Conclusion: probably works in b12969, but I could not confirm the exact master commit. Check that the load log shows the MTP head and that draft acceptance is reported.

### Blackwell / sm_120

- [#28403](https://github.com/ggml-org/llama.cpp/issues/28403): CUDA SOFT_MAX "invalid argument" on qwen4exp on Blackwell cc 12.0 (b10808). Closed for AI-policy reasons, with no fix PR. A commenter says the root cause was a CUDA 12 runtime linked against a CUDA 13 driver.
- Our driver 580.82.09 is a CUDA 13.0 driver. **Prefer the CUDA 12.8 release tarball, or build with a toolkit no newer than 13.0.** The CUDA 13.5 tarball may need a newer driver (not verified).

## ik_llama.cpp: details

- qwen4exp base: [#2365](https://github.com/ikawrakow/ik_llama.cpp/pull/2365) (merged 2026-08-27, Qwen3.8-Flash-Next). It says the table "stays cold under mmap". The PLE gate ops `ggml_abs` / `ggml_sgn` had no CUDA kernels then; a later commit in #2369 says "cuda: dispatch the ABS and SGN unary ops".
- MTP: [#2369](https://github.com/ikawrakow/ik_llama.cpp/pull/2369), merged. Tested on an RTX 5090 (sm_120) with `-ncmoe`.
- PLE row prefetch: [#2692](https://github.com/ikawrakow/ik_llama.cpp/pull/2692) "prefetch qwen4exp PLE rows before the graph" (merged 2026-10-17).
- Hybrid offload: [#2913](https://github.com/ikawrakow/ik_llama.cpp/pull/2913) "qwen4exp pp improvements with partial GPU offload" (merged 2026-11-14).
- **Qwen4: [#3083](https://github.com/ikawrakow/ik_llama.cpp/pull/3083), merged 2026-12-04.** Tested on Unsloth's 2-shard `UD-IQ1_S` ("PLE table in shard 2") and a plain Q4_K_M. "`-dple` works." Reading the table from the file matches holding it in memory, "so the 41 GB BF16 table can stay on disk." MTP works with the head inside the GGUF. **"Not supported: multi-sequence QSA"** (server `-np` > 1).
- Flags (from [common.cpp](https://raw.githubusercontent.com/ikawrakow/ik_llama.cpp/main/common/common.cpp)):
  - `-dple, --defer-ple`: "keep sparse tables (PLE, engram) on the file instead of resident in memory"
  - `--ngram-file FNAME` (alias `--ple-file`): load the n-gram tables from a separate GGUF
  - `-ot`, `-cmoe`, `-ncmoe N`, `-nmm` / `--no-mmap`, `-rtr`
  - MTP: `--spec-type mtp:n_max=1,p_min=0.0` (`-mtp` is now a legacy error)
- Advantage for this article: the same name-based placement, plus a different PLE path. That makes a useful cross-check: "is the table placement result engine-specific?" I found no `--moe-cache-mib` equivalent in ik_llama.cpp.

## vLLM: details

- Qwen4: [#71659](https://github.com/vllm-project/vllm/pull/71659) "[Model] Add Qwen4 MoE", merged 2026-12-04 (commit 937ab38). No release number found. Day-0 image `vllm/vllm-openai:qwen4` ([blog](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b), [recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)).
- Table placement: [`EngramConfig`](https://docs.vllm.ai/en/latest/api/vllm/config/engram/): `cpu_offload` (default True, pinned host memory) and `disk_offload` (default False; keeps Qwen4Exp PLE tables in the checkpoint files and reads each step's rows). A third-party card uses `--engram-config.disk_offload true` ([Tech2wild W4A16](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE)).
- Memory: GPU weights 39.7 GB (FP8) or 72.7 GB (BF16). Host table 20.5 GB (FP8) or 41 GB (BF16) (recipe). **FP8 does not fit a 32 GB card.** The only 4-bit option found is the third-party W4A16 checkpoint (45.7 GB total, tested on 2x RTX 3090, not a 5090).
- SM12x: the blog says NVFP4 KV covers SM12x. A PR #71659 commenter says `Qwen4ExpQSAImpl` rejects cc 12 for NVFP4 KV, and the author says sm12x NVFP4 KV is "definitely planned". These conflict.
- GGUF: vLLM GGUF is "highly experimental" and moved to a plugin ([docs](https://docs.vllm.ai/en/latest/features/quantization/gguf.html)). qwen4exp GGUF support: not found.
- Per-class expert / shared-expert / attention placement: not found. (`--cpu-offload-gb` exists in vLLM in general, but it is not per-component and was not checked for Qwen4.)

## SGLang: details

- Qwen4 image `lmsysorg/sglang:qwen4` ([HF blog](https://huggingface.co/blog/qwen4)). Several Qwen4 PRs opened 2026-12-04, including SM120 kernels ([#55375](https://github.com/sgl-project/sglang/pull/55375), [#55378](https://github.com/sgl-project/sglang/pull/55378)). Merge state not confirmed.
- Table flags documented for Qwen3.8-Flash-Next ([cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next)): `--ple-offload-embedding` (pinned host), `--ple-offload-backend file` + `--ple-offload-dir` (NVMe-backed, page cache capped by `SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB`, default 8 GiB), `--no-ple-offload-embedding` (GPU). Not confirmed for Qwen4-35B-A3B.
- RTX 5090: not mentioned. GGUF: not mentioned. Expert CPU offload: not mentioned.

## KTransformers / Unsloth Desktop

- KTransformers: no Qwen4 or qwen4exp support found. The newest notes mention Qwen3.5 MoE.
- Unsloth Desktop: Unsloth docs say Studio is "powered by llama.cpp". `unsloth run --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` places the table in RAM if there is room, otherwise on SSD. Its MoE cache hint maps to llama.cpp `--moe-cache-mib`. Fine for readers who just want it to run; bad for a placement experiment.

## Claims checked (second opinion)

| # | Claim | Verdict | Source |
|---|---|---|---|
| 1a | GGUF split into two shards; shard 2 holds only the n-gram table | **True** | [engram/README.md](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md), [UD-Q4_K_M tree](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M) |
| 1b | "PLE" = Per-Layer N-gram Embeddings | **True** (HF blog uses "Per-Layer N-gram Embedding (PLE)") | [HF blog](https://huggingface.co/blog/qwen4) |
| 1c | engram/README.md exists | **True** | link above |
| 1d | Table files: IQ4_NL 11.52, Q5_1 15.36, Q8_0 21.76, BF16 40.96 GB | **True** (README values; tree rounds to 11.5 / 15.4 / 21.8 / 41). Filenames are in the table above. | [engram tree](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram) |
| 2a | `-ot per_layer_token_embd=CPU` | **True** as a valid `-ot` use (used in Unsloth docs). But it is **ignored when lazy mode is on** | [#27837](https://github.com/ggml-org/llama.cpp/pull/27837) |
| 2b | `--ple` loads a separately quantized table | **True** in mainline; `--ple` is an alias for `--shard` ("extra GGUF shards"). The PR that added it: **not found** | [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) |
| 2c | `--lazy-mode` on/off, on-demand reads from disk | **True**. Values on / auto / off. Added as `--tensor-read-lazy` in [#27794](https://github.com/ggml-org/llama.cpp/pull/27794) (fac889f), renamed in [#27969](https://github.com/ggml-org/llama.cpp/pull/27969) (bebc935) | |
| 2d | llama.cpp FORCES host placement, so a full-GPU table is impossible | **Not proven, probably false as stated.** Default is host (input-layer tensor), and lazy mode forces mmap and ignores `-ot`. With `--lazy-mode off`, I found nothing that blocks `-ot per_layer_token_embd=CUDA0`, but I also found no one who ran it. Needs a test. vLLM (`cpu_offload=false`) and SGLang (`--no-ple-offload-embedding`) do support a GPU-resident table. | |
| 3a | 160,003,584 rows x 128 values, ~20.48B params | **True.** Rows x 128 from the README. 160,003,584 x 128 = 20,480,458,752 (calculated) | README |
| 3b | 16 row lookups per token (8 bigram + 8 trigram) | **True.** "Each token reads just 16 rows"; 8 for the last two tokens, 8 for the last three | [HF blog](https://huggingface.co/blog/qwen4) |
| 3c | 72 bytes per IQ4_NL row | **True** (calculated). IQ4_NL is 18 bytes per 32 values, so 128 values = 72 bytes. 160,003,584 x 72 = 11.520 GB, matching the file exactly. Q8_0 = 136 B/row (21.760 GB), Q5_1 = 96 B/row (15.360 GB), BF16 = 256 B/row (40.961 GB), all matching. | calculation |
| 3d | How "10,000,000 entries" relates to 160M rows | **Resolved (inference from config).** `ngram_vocab_size_base: 10000000`, `heads_per_ngram: 8`, n-gram orders 2 and 3, so 2 x 8 = 16 hash tables of about 10M rows each. 160,003,584 / 16 = 10,000,224 (padding/rounding, cause not confirmed). Each row is 128 wide, and 16 x 128 = 2048 = `ple_embed_dim`. So "10M entries" is per hash head, not the whole table. | [config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json) |
| 4a | hidden size 2048 | **True** | config.json |
| 4b | padded vocab 248,320 | **True** that `vocab_size` is 248320. Whether it is "padded": not found | config.json |
| 4c | 40 decoder layers | **True** | config.json |
| 4d | Sparse attention selects up to ~2048 previous tokens | **True.** `indexer_budget: 2048`; blog: "up to 2,048 selected tokens and at most three more at the end" | config.json, HF blog |
| 4e | ~1M native context | **True**, 1,048,576 | config.json |
| 4f | ~3 to 3.8B active | **Both appear.** Model name and card say 3B; the HF blog says "~3.8B active parameters per token" | HF blog, model card |
| 5 | Qwen4 PLE is the same as DeepSeek Engram | **Related, not proven identical.** The Engram paper ([arXiv 2601.07372](https://arxiv.org/abs/2601.07372), DeepSeek-AI + Peking University) uses hashed 2/3-grams, K hash heads per order (8 in Engram-27B), a gate, and a kernel-4 causal conv, best at layer 2. Qwen4's config matches that shape (orders up to 3, 8 heads per order, conv kernel 4, layer 2). The Qwen/HF blog never says "Engram"; Unsloth does. Differences: Engram-27B uses layers 2 and 15, Qwen4 only layer 2. Also note: llama.cpp reuses the name `per_layer_token_embd` from Gemma 3n PLE, which is a different mechanism (per-token, not hashed n-grams). | paper, config |

Useful for the thesis: the Engram paper says lookup indices depend only on token IDs, so rows can be prefetched while earlier blocks compute. It measured at most 2.8% throughput loss with a 100B-parameter table in host DRAM. It proposes, but does not benchmark, an HBM / DRAM / NVMe cache hierarchy based on the Zipfian n-gram distribution.

Back-of-envelope (calculated): 16 rows x 72 B = **1,152 bytes of table read per token** at IQ4_NL. That is out of 11.5 GB. Compare it with the routed experts, where every token touches 8 of 256 experts in each of 40 layers.

## Open risks

1. **Page cache hides the SSD.** The box has 125 GB of RAM. After warm-up, an mmap'd "on disk" table will sit in the page cache, and the test becomes a RAM test. You need a per-run way to evict the file. Options: `posix_fadvise(DONTNEED)` on the file, a tool like `vmtouch -e`, or a cgroup memory limit on the LXC. `echo 3 > /proc/sys/vm/drop_caches` is not namespaced and may not be allowed inside an unprivileged LXC. Not verified on our box.
2. **`--fit` defaults to on** and may change placement. Use `--fit off` and read the load log for actual buffer sizes.
3. **`-ot` on the table is silently ignored when lazy mode is on** (#27837). Check the `LLAMA_LOG_INFO` lazy-read line.
4. **mlock inside LXC** needs a memlock ulimit (SGLang docs need `--ulimit memlock=-1` for the same reason). Not verified on our LXC.
5. **CUDA runtime vs driver.** Driver 580.82.09 = CUDA 13.0. Use the cuda-12.8 tarball or a toolkit no newer than 13.0 (see #28403).
6. **MTP for qwen4exp in master** is not pinned to a commit (#29761 merged into a side branch). Verify at run time.
7. **Tensor names for qwen4exp** (`_exps`, `_shexp`, `ssm_`, `attn_`, `indexer`, `hc_`, `nextn`) are not confirmed for this arch. Dump shard 1 first, then write the regexes.
8. **Qwen4 support is one day old** in every engine. Expect fixes. Record the build number and commit for every run.
9. **`--moe-cache-mib` works only for batches of 32 tokens or fewer** (#29887). It helps decode, not prefill. Hit-rate stats need `-lv 4` (per a commenter).
10. **Ubuntu 22.04 glibc vs the prebuilt `ubuntu` tarballs:** not checked. Building from source is the fallback.

## Could NOT verify

- That any engine has run Qwen4-35B-A3B on an RTX 5090. Only the qwen4exp arch (Qwen3.8-Flash-Next) has published 5090 numbers.
- Whether `-ot per_layer_token_embd=CUDA0` with `--lazy-mode off` works. No report found.
- The exact master commit carrying qwen4exp MTP in llama.cpp.
- The full qwen4exp tensor list in llama.cpp (the `llama-arch.cpp` excerpt did not show the per-arch list).
- That `-cmoe` / `-ncmoe` match Qwen4's expert tensors. They worked on qwen4exp Qwen3.8-Flash-Next (#29887, #2369), so this is likely.
- Whether the `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` file is needed. Unsloth says no.
- Why the per-head table size is 10,000,224 rather than 10,000,000.
- Whether `vocab_size` 248320 is padded.
- The PR that added `--ple` / `--shard` to llama.cpp: not found.
- Merge state of llama.cpp [#31957](https://github.com/ggml-org/llama.cpp/pull/31957) and SGLang #55375 / #55378.
- Which SM architectures the b12969 CUDA 12.8 tarball is built for (sm_120 included?).
- vLLM release number containing #71659; SGLang Qwen4 table flags for the 35B model.
- KTransformers Qwen4 support: not found.
- A ik_llama.cpp equivalent of `--moe-cache-mib`: not found.

## Secondary sources seen but not relied on

Blogs and aggregators (openclawdc, byteiota, modelfit, ramgpt, developersdigest, X posts) were used only as leads. Every claim above links to a GitHub PR, release, official docs page, HF file, or the paper.
