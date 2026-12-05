# SETUP: test box for "Which parts of a model need VRAM?"

Setup log for `<gpu-host>`, written 2026-12-04 (all times UTC). Everything
below was run on the box over SSH as root. Raw outputs are in `logs/`, the
scripts in `scripts/`. No benchmarks were run during setup. The smoke test
speeds below are only there to show the model runs. They were taken while
builds and downloads were still loading the box, so do not quote them as
results.

## The box

| Item | Value |
|---|---|
| Type | Proxmox LXC container (privileged, `container=lxc`), Ubuntu 22.04.5 LTS |
| Kernel | 6.17.4-2-pve (host kernel) |
| CPU | AMD EPYC 7352 24-core (host has 48 threads), container cpuset = 12 vCPUs, 1 NUMA node |
| RAM | 125 GB visible, no swap |
| GPU | RTX 5090 32 GB (32607 MiB), sm_120, driver 580.82.09 (CUDA 13.0 driver) from the host, power limit 450 W (left alone) |
| PCIe | `nvidia-smi` link max Gen4 x16 (at idle it drops to Gen1 x16 to save power) |
| Disk | `/` = ext4 on an LVM-thin volume, thin pool on a Samsung 990 PRO 2 TB NVMe. Other guests have volumes in the same pool |
| Free disk after all downloads | 44,986,904,576 bytes (~45.0 GB) of 528 GB |

Nothing NVIDIA-driver related was installed or changed in the container. The
GPU was idle (0 MiB, 0 %, no processes) before every GPU step. I saw no
process from the other container at any point.

DNS: the main session fixed flaky DNS on the box while downloads ran
(`/etc/resolv.conf` now points to systemd-resolved with public upstreams, PVE
resolv.conf rewrite disabled, backup of the old file kept on the box). I did
not change it. Before the fix, a few lookups failed with "Temporary failure in
name resolution". The hf downloads did not fail because of it.

## 1. Model downloads

Repo `unsloth/Qwen4-35B-A3B-GGUF`, pinned to commit
`85a51187d937d87d799be9a10fa30732ee31432c`. Full repo file list with sizes and
LFS sha256 from the HF API: `logs/repo-files.txt`.

Tools: venv `/opt/hfvenv`, `huggingface_hub` 2.6.0 (`hf` CLI), `hf-xet`
1.8.0, `hf_transfer` 0.1.9 (installed but not used: hub 2.x ignores
`HF_HUB_ENABLE_HF_TRANSFER` and downloads through Xet). Target dir
`/models/qwen4-35b-a3b/`. Downloads ran with `nohup setsid` so they survived
SSH drops:

```bash
python3 -m venv /opt/hfvenv && /opt/hfvenv/bin/pip install -U pip huggingface_hub hf_transfer
/opt/hfvenv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
    --revision 85a51187d937d87d799be9a10fa30732ee31432c \
    --include "<pattern>" --local-dir /models/qwen4-35b-a3b --format quiet
```

Scripts: `scripts/download.sh` (first plan), `scripts/download2.sh` and
`scripts/download3.sh` (revised plan: whole `engram/` folder, core shards only
for the other quants, 40 GB free-space floor). Logs: `logs/download*.txt`.

### Repo layout (what I found)

- Every quant folder has 2 files. `-00001-of-00002.gguf` is the **core**
  (everything except the n-gram table). `-00002-of-00002.gguf` holds only
  `per_layer_token_embd.weight`, the n-gram table.
- The table shard is the same file for every quant that uses the same table
  type (same sha256): IQ4_NL for UD-IQ1_S up to UD-Q4_K_XL, Q5_1 for the Q5
  quants, Q8_0 for UD-Q6_K, UD-Q6_K_XL and UD-Q8_K_XL.
- `engram/` has table-only files at 4 precisions (`.gguf_file`), plus
  `README.md` and `set_split.py`.
- `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` is a separate MTP file. The cores also
  contain an MTP layer (`blk.40`, see the tensor section).
- No BF16 or Q8_0 main model files were downloaded, as asked.

### Core vs table sizes (bytes, from the HF API, matched on disk)

| Quant | Core shard 00001 | Table it ships with | Table shard 00002 | Downloaded |
|---|---:|---|---:|---|
| UD-IQ1_S | 9,752,076,384 | IQ4_NL | 11,520,258,240 | core only |
| UD-IQ1_M | 10,825,818,208 | IQ4_NL | 11,520,258,240 | core only |
| UD-IQ2_XXS | 11,876,524,128 | IQ4_NL | 11,520,258,240 | core only |
| UD-IQ2_M | 15,092,736,096 | IQ4_NL | 11,520,258,240 | core only |
| UD-Q2_K_XL | 16,161,538,144 | IQ4_NL | 11,520,258,240 | core + table (table is a hardlink, see below) |
| UD-IQ3_XXS | 17,214,963,808 | IQ4_NL | 11,520,258,240 | core only |
| UD-Q3_K_XL | 19,360,743,520 | IQ4_NL | 11,520,258,240 | core only |
| UD-IQ4_XS | 20,516,282,464 | IQ4_NL | 11,520,258,240 | core only |
| UD-Q4_K_M | 23,664,328,800 | IQ4_NL | 11,520,258,240 | core + table (reference pair) |
| UD-Q4_K_XL | 24,719,106,144 | IQ4_NL | 11,520,258,240 | core only |
| UD-Q5_K_M | 27,017,822,816 | Q5_1 | 15,360,344,256 | core only |
| UD-Q5_K_XL | 27,838,636,640 | Q5_1 | 15,360,344,256 | core only |
| UD-Q6_K | 29,186,981,984 | Q8_0 | 21,760,487,616 | core only |
| UD-Q6_K_XL | 30,450,999,392 | Q8_0 | 21,760,487,616 | **skipped**: free space would drop to ~14.5 GB, below the 40 GB floor |
| UD-Q8_K_XL | 40,530,169,952 | Q8_0 | 21,760,487,616 | core only |

Table-only files (`engram/`, all downloaded):

| File | Table type | Bytes |
|---|---|---:|
| `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | IQ4_NL | 11,520,258,240 |
| `Qwen4-35B-A3B-engram-Q5_1.gguf_file` | Q5_1 | 15,360,344,256 |
| `Qwen4-35B-A3B-engram-Q8_0.gguf_file` | Q8_0 | 21,760,487,616 |
| `Qwen4-35B-A3B-engram-BF16.gguf_file` | BF16 | 40,960,917,696 |

Also downloaded: `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2,006,805,984 bytes).
It came in before the plan changed to "skip MTP"; I kept it.

Download order and times (from the logs): UD-Q4_K_M pair 22:32-22:37, MTP
22:37-22:38, UD-Q2_K_XL pair 22:38-22:42, engram IQ4_NL / Q8_0 / Q5_1 / BF16
22:42-23:01, cores Q3_K_XL, Q6_K, Q5_K_M, Q8_K_XL 23:01-23:19, then IQ1_S,
IQ2_XXS, IQ2_M, IQ3_XXS, IQ4_XS, Q4_K_XL, IQ1_M, Q5_K_XL 23:19-23:40.

### sha256 (computed on the box after download, `sha256sum`)

All 21 LFS files match the HF API sha256 (0 mismatches). Raw output:
`logs/sha256-computed.txt`.

| File | sha256 |
|---|---|
| `UD-IQ1_S/...-00001-of-00002.gguf` | `83f6df72874c45d9340bb44a4de493a20484422035cb1c9b25cbf36d807a9a96` |
| `UD-IQ1_M/...-00001-of-00002.gguf` | `0e9808d380980e82a8bee74e3c5df7d009b0c2534d9649f277a6cb22d1e3a7bf` |
| `UD-IQ2_XXS/...-00001-of-00002.gguf` | `514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295` |
| `UD-IQ2_M/...-00001-of-00002.gguf` | `01099c649b59bf60a5560403b198c0b95267fa631393d108e8ad2580b130be38` |
| `UD-Q2_K_XL/...-00001-of-00002.gguf` | `3f2281d1735242bfc7d44d28f151e54a3b3d963c2796b320a2621eca7ef0f75a` |
| `UD-Q2_K_XL/...-00002-of-00002.gguf` | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `UD-IQ3_XXS/...-00001-of-00002.gguf` | `5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb` |
| `UD-Q3_K_XL/...-00001-of-00002.gguf` | `3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967` |
| `UD-IQ4_XS/...-00001-of-00002.gguf` | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| `UD-Q4_K_M/...-00001-of-00002.gguf` | `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` |
| `UD-Q4_K_M/...-00002-of-00002.gguf` | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `UD-Q4_K_XL/...-00001-of-00002.gguf` | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| `UD-Q5_K_M/...-00001-of-00002.gguf` | `413a0f1842e227860408ab126e40f484a9651b46710dc0d08f4383e8c5112d6e` |
| `UD-Q5_K_XL/...-00001-of-00002.gguf` | `763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a` |
| `UD-Q6_K/...-00001-of-00002.gguf` | `51a62faf719e54096d462a20aa7cb8061213bc5a875c6ba59697461ad3cf52f4` |
| `UD-Q8_K_XL/...-00001-of-00002.gguf` | `fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7` |
| `engram/...-engram-IQ4_NL.gguf_file` | `da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b` |
| `engram/...-engram-Q5_1.gguf_file` | `00cb6246372f4365b26eeda2fbda9c73f3a4292477e856be90e61aaf5759d0ae` |
| `engram/...-engram-Q8_0.gguf_file` | `0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec` |
| `engram/...-engram-BF16.gguf_file` | `a58ad32bc6398722fb79ea3a67f3cce6ac43888cec3842aefd0e10d52016a68f` |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89` |
| `engram/README.md` (not LFS) | `cffb12414a3fa7e89fae3aab43c425980820627864e99ff1ae9696c3a92b2c12` |
| `engram/set_split.py` (not LFS) | `eb3be9761e83ed4e32f200680b62e85c8ad5dffc654452f77a8a11b5da1a45c5` |

### Dedupe (hardlink)

`scripts/dedupe.sh`, log `logs/dedupe.txt`. The UD-Q2_K_XL and UD-Q4_K_M
table shards had the same computed sha256 (`419b9385...`, same as the HF API),
so I replaced the UD-Q2_K_XL one with a hardlink (`ln -f`) to the UD-Q4_K_M
one. sha256 after the link is unchanged. Saves 11.5 GB.

Correction to the brief: the engram IQ4_NL file is **not** byte-identical to
the IQ4_NL table shards. Its sha256 is different (`da740466...`). `cmp -l` finds
exactly 3 differing bytes, at byte positions 45, 70 and 103 (1-based) of the
GGUF header. Those
are the split numbering values, which matches what `engram/README.md` says.
The tensor data is the same. So I did not hardlink anything to the engram
file.

### Pairing a core with a table file (from `engram/README.md` and `set_split.py`, plus one test)

- **With `--ple` (mainline llama.cpp):** no preparation needed. Pass the core
  as `-m` and the `.gguf_file` as `--ple`. Tested (smoke test 3 below): the
  log says `skipping GGUF split ...-00002-of-00002.gguf, per-layer embedding
  table given separately` and `appended extra GGUF shard ...engram-IQ4_NL.gguf_file
  (declared split numbering ignored)`. It ran fine. The quant's own 00002 file
  can be missing in this mode (per the README; I only tested with it present).
- **Without `--ple` (hand swap, e.g. for ik_llama.cpp, which has no
  `--ple`):** llama.cpp checks `split.no` / `split.count` in each file. So the
  `.gguf_file` must be stamped as file 2 of 2 first, then put in place of the
  quant's 00002 file:

  ```bash
  python engram/set_split.py engram/Qwen4-35B-A3B-engram-BF16.gguf_file 2 2   # edits the file in place
  mv UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf UD-Q6_K/engram-Q8_0.bak   # if present
  cp engram/Qwen4-35B-A3B-engram-BF16.gguf_file UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf
  ```

  `set_split.py` searches the first 16 MiB for the `split.no` and
  `split.count` keys and overwrites their uint16 values in place. Nothing else
  in the file changes. Note that it **modifies the file**: it will no longer
  match the HF sha256. Work on a copy (or a reflink) if the original must stay
  verifiable. Not tested yet.

## 2. Toolchain

`scripts/install.sh`, log `logs/install.txt`.

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb && apt-get update
apt-get install -y --no-install-recommends build-essential git ninja-build libcurl4-openssl-dev \
    pkg-config fio python3-venv python3-pip wget ca-certificates libssl-dev
apt-get install -y --no-install-recommends cuda-toolkit-12-9
python3 -m venv /opt/buildvenv && /opt/buildvenv/bin/pip install -U pip cmake
# later:
apt-get install -y vmtouch libboost-program-options-dev
```

A dry run (`apt-get install -s cuda-toolkit-12-9`) showed no driver packages.
The only package with "driver" in its name was `cuda-driver-dev-12-9` (the
`libcuda.so` link stub for building, not a driver). I picked CUDA 12.9, not
13.x: driver 580.82.09 is a CUDA 13.0 driver, and 12.9 is the safe choice for
both engines.

| Package / tool | Version |
|---|---|
| cuda-toolkit-12-9 | 12.9.2-1 (nvcc 12.9.86, `release 12.9, V12.9.86`) |
| libcublas-dev-12-9 | 12.9.2.10-1 |
| cuda-cudart-dev-12-9 / cuda-driver-dev-12-9 | 12.9.79-1 |
| gcc | 11.4.0 (Ubuntu 11.4.0-1ubuntu1~22.04.2) |
| cmake | 4.5.1 (pip, in `/opt/buildvenv`; apt's 3.22 not used) |
| ninja-build | 1.10.1 |
| libcurl4-openssl-dev | 7.81.0-1ubuntu1.30 |
| git | 2.34.1 |
| fio | 3.28 |
| vmtouch | 1.3.1 |
| libboost-program-options-dev | 1.74.0.3 (for nvbandwidth) |
| gguf (python, from llama.cpp `gguf-py`) | 0.19.0, venv `/opt/ggufvenv`, numpy 2.2.6 |

## 3. Engine builds

### Mainline llama.cpp: `/opt/llama.cpp`

- Commit `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f` (2026-12-04, tag
  `b13001`, "hexagon: FlashAttention optimizations ... (#33741)").
- Contains the Qwen4 support commit `74e7f4465 model: qwen4 (#33626)`
  (checked with `git merge-base --is-ancestor 74e7f44 HEAD`). Build b13001 is
  newer than the required b12969.
- `llama-cli --version`: `version: 1.1.1-dev (build 13001, commit fb8774a79)`,
  `built with GNU 11.4.0 for Linux x86_64`.

```bash
export PATH=/usr/local/cuda-12.9/bin:/opt/buildvenv/bin:$PATH
cd /opt/llama.cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_CURL=ON
cmake --build build --config Release -j 12
```

Result: `BUILD_EXIT=0`, 593/593 targets. Notes from the configure log:
CMake replaced arch `120` with `120a` by itself
(`Using CMAKE_CUDA_ARCHITECTURES=120a`), `LLAMA_CURL is deprecated and will be
ignored`, and the web UI asset download failed (`UI: download dist.tar.gz.sha256
from b13001 failed`). That last one only affects the built-in web page, not
the API. Log: `logs/build-llama.txt`. `system_info` at runtime: `CUDA : ARCHS
= 1200 | ... NATIVE_FP8 = 1 | BLACKWELL_NATIVE_FP4 = 1`.

Flags present in this build (`logs/llama-server-help.txt`): `-ot,
--override-tensor`; `--ple, --shard FNAME,...` (`--ple` is an alias for
`--shard`); `-lzm, --lazy-mode on|auto|off` (auto = lazy for tensors over 4
GiB, needs mmap); `-ncmoe, --n-cpu-moe N`; `-cmoe, --cpu-moe`; `-fit, --fit
on|off`; `-lm, --load-mode auto|none|mmap|mlock|mmap+mlock|dio`;
`--moe-cache-mib N` and `--moe-cache-cpu-share F`. Not present: `-dple`.

### ik_llama.cpp: `/opt/ik_llama.cpp`

- Commit `0ca5f15b31c296215f49ed1f48c98bb59b9382ef` (2026-12-04, "Faster dup
  on CUDA (#3100)").
- Contains `5f8a9f89 model: Qwen4 and Qwen4-MoE (qwen4exp arch) (#3083)`.
- `llama-cli --version`: `version: 5376 (0ca5f15b)`, `built with cc (Ubuntu
  11.4.0-1ubuntu1~22.04.2) 11.4.0 for x86_64-linux-gnu`.

```bash
cd /opt/ik_llama.cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --config Release -j 12
```

Result: `BUILD_EXIT=0`, 610 targets. Configure log: `Enabling IQK Flash
Attention kernels`, `Including all IQK FA kernels`, `Using CUDA architectures:
120`. The build took about 36 minutes (23:02 to 23:38; it ran next to
downloads and the CPU smoke test). Log: `logs/build-ik.txt`.

Flags present (`logs/ik-llama-server-help.txt`): `-ot`; `-ncmoe,
--n-cpu-moe`; `-cmoe, --cpu-moe`; `--fit` (a switch here, no on/off value);
`--moe-cache-mib N`; `-dple, --defer-ple` ("keep sparse tables (PLE, engram)
on the file instead of resident in memory"); `-rtr`; `-ser`; `-nmm,
--no-mmap`. Not present: `--ple`, `--shard`, `--lazy-mode`, `--load-mode`. So
with ik, swapping the table precision means the `set_split.py` hand swap.

ik_llama.cpp was built only. I did not load the model with it yet.

## 4. Smoke tests (mainline llama.cpp, UD-Q4_K_M)

**Not benchmarks.** During tests 1 and 2 the ik_llama.cpp build ran 12 nvcc
jobs at the same time (load average ~27 on 12 vCPUs), and downloads were
writing to the same disk. Speeds below only show that it runs.

| # | Command (all with `--fit off -c 4096 -t 12 --temp 0 -no-cnv`, prompt "The capital of France is") | Result |
|---|---|---|
| 1 | `llama-completion -m <Q4_K_M core> -ngl 0 -n 24` (CPU only) | **Loads and runs.** Output: "Paris. The capital of Spain is Madrid. The capital of Italy is Rome. The capital of Germany is Berlin. The". Very slow under that load: 0.03 tok/s decode. Max RSS 23,228,044 kB (`/usr/bin/time -v`) |
| 2 | `llama-completion -m <Q4_K_M core> -ngl 99 --n-cpu-moe 10 -ot per_layer_token_embd=CPU --lazy-mode off -n 32 -v` (partial offload) | **Runs.** Output starts " Paris". 1.14 tok/s decode under load. CUDA0 model buffer 17,145.78 MiB, peak VRAM in use 18,443 MiB (nvidia-smi every 2 s), max RSS 33,740,340 kB |
| 3 | `llama-completion -m <Q4_K_M core> --ple engram/...IQ4_NL.gguf_file -ngl 99 -ot per_layer_token_embd=CPU -n 16 -v` (lazy mode left at default `auto`) | **Runs**, see the `--ple` notes above. CUDA0 model buffer 21,657.78 MiB |

Logs: `logs/smoke1-cpu.txt`, `logs/smoke2-gpu.txt`, `logs/smoke2-nvsmi.txt`,
`logs/smoke3-ple.txt`. Scripts: `scripts/smoke1.sh`, `smoke2.sh`, `smoke3.sh`.

Answers to the qualification questions:

- **Does mainline load `qwen4exp`?** Yes. CPU only and with GPU offload.
- **Does it auto-load shard 2?** Yes. Passing only the 00001 file as `-m`
  loads the 00002 table shard next to it.
- **Where did the table end up?**
  - Test 2 (`--lazy-mode off -ot per_layer_token_embd=CPU`): log says
    `tensor per_layer_token_embd.weight (10986 MiB iq4_nl) buffer type
    overridden to CPU`, plus a warning `tensor overrides to CPU are used with
    mmap enabled - consider using --load-mode none for better performance`. The
    table shows up as `CPU_Mapped model buffer size = 10986.57 MiB`: it is
    memory-mapped from the file (load mode was `mmap`), not copied into a
    private buffer.
  - Test 3 (lazy mode default `auto`): log says `tensor
    per_layer_token_embd.weight (size = 10986 MiB) lazy read enabled` and
    `enabling prefetch for 'per_layer_token_embd.weight'`. There is **no**
    "overridden to CPU" line for the table, so `-ot` was not applied to it
    in lazy mode. It still shows as a 10986.57 MiB `CPU_Mapped` buffer.
- **Does `--n-cpu-moe` work for this arch?** Yes. With `--n-cpu-moe 10` the
  `ffn_{gate,up,down}_exps` of layers 0-9 were `overridden to CUDA_Host`, and
  the CUDA0 model buffer dropped from 21,657.78 MiB (test 3, everything on the
  GPU) to 17,145.78 MiB (test 2).
- **MTP layer:** in all three runs the loader prints `model has unused tensor
  blk.40.* -- ignoring` for the whole MTP layer (attention, indexer, experts,
  shared expert, `nextn.*`). Without speculative decoding it is not loaded.
- Other buffers in test 2 (at `-c 4096`): KV cache 80.00 MiB (K 40 + V 40,
  f16, 10 layers), a second K-only cache of 20.00 MiB (also 10 layers; I
  assume it is the indexer keys, not checked), recurrent state (RS) 63.09 MiB
  for 40 layers, CUDA0 compute buffer 519.66 MiB, CUDA_Host compute 21.19 MiB.
  The KV caches only cover the 10 attention layers (3, 7, ..., 39). The other
  30 are DeltaNet layers with a fixed-size state.

## 5. Tensor dump (UD-Q4_K_M, both shards)

`tensors-q4_k_m.txt`: metadata, then every tensor (name, type, shape, element
count, bytes), then bytes per group, for shard 1 and shard 2. Script:
`scripts/dump_tensors.py` (llama.cpp `gguf-py` 0.19.0):

```bash
/opt/ggufvenv/bin/python -I dump_tensors.py \
    UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf > tensors-q4_k_m.txt
```

Key metadata: `general.architecture = qwen4exp`, `block_count = 41` (40 layers
+ 1 MTP layer), `embedding_length = 2048`, `expert_count = 256`,
`expert_used_count = 8`, `expert_feed_forward_length = 512`,
`expert_shared_feed_forward_length = 512`, `full_attention_interval = 4`,
`nextn_predict_layers = 1`, `ple.layers = [1]`, `ple.ngram_size = 3`,
`ple.heads_per_ngram = 8`, `embedding_length_per_layer_input = 128`, 16
`ple.head_vocab_sizes` of about 10.0M each (sum = 160,003,584 rows).

Tensor name patterns (N = layer):

| Part | Tensor names | Notes |
|---|---|---|
| N-gram table | `per_layer_token_embd.weight` | Only tensor in shard 2. 128 x 160,003,584, IQ4_NL, 11,520,258,048 bytes |
| Table read-in (layer 1 only) | `blk.1.ple_key`, `ple_value`, `ple_norm_key`, `ple_norm_query`, `ple_norm_conv`, `ple_conv1d` | BF16/F16/F32, 42.1 MB |
| Routed experts | `blk.N.ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` | 2048x512x256 each |
| Router | `blk.N.ffn_gate_inp` | F32 2048x256 |
| Shared expert | `blk.N.ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`, `ffn_gate_inp_shexp` | |
| DeltaNet (layers where N mod 4 != 3) | `blk.N.attn_qkv_gate`, `ssm_out`, `ssm_a`, `ssm_beta_alpha`, `ssm_conv1d`, `ssm_dt.bias`, `ssm_norm` | |
| Sparse attention (layers 3, 7, ..., 39) | `blk.N.attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_q_norm`, `attn_k_norm` | |
| Attention indexer (same layers) | `blk.N.indexer.q_proj`, `k_proj`, `q_norm`, `k_norm` | BF16/F32 |
| Hyper-connections | `blk.N.hc_attn_{norm,up,down_inject}`, `blk.N.hc_ffn_{norm,up,down_inject}`, `output_hc_{norm,up,down}` | No plain `attn_norm`/`ffn_norm` tensors |
| Token embedding | `token_embd.weight` | Q5_K 2048x248320 |
| Output head | `output.weight` | Q8_0 2048x248320, 540,344,320 bytes |
| MTP | all of `blk.40.*`: `blk.40.nextn.{eh_proj,enorm,hnorm,hc_head_norm,hc_head_down,hc_head_up}` plus its own attention, indexer, router, experts and shared expert | 593,886,208 bytes for the whole layer |

Bytes by group, Q4_K_M shard 1 (computed from the dump; `blk.40` tensors
are counted in their normal groups, the MTP-only `nextn.*` tensors on their
own):

| Group | Tensors | Bytes | GB |
|---|---:|---:|---:|
| Routed experts | 123 | 20,703,084,544 | 20.703 |
| DeltaNet | 210 | 1,077,680,640 | 1.078 |
| Output head | 1 | 540,344,320 | 0.540 |
| Hyper-connections | 246 | 367,800,320 | 0.368 |
| Token embedding | 1 | 349,634,560 | 0.350 |
| Full attention | 66 | 308,434,944 | 0.308 |
| Shared expert | 164 | 136,192,000 | 0.136 |
| Router | 41 | 85,983,232 | 0.086 |
| Table read-in (`blk.1.ple_*`) | 6 | 42,106,880 | 0.042 |
| Attention indexer | 44 | 28,847,104 | 0.029 |
| MTP `nextn.*` | 6 | 8,724,480 | 0.009 |
| Output hyper-connection | 3 | 4,489,216 | 0.004 |
| **Shard 1 total** | 911 | 23,653,322,240 | 23.653 |
| N-gram table (shard 2) | 1 | 11,520,258,048 | 11.520 |

## 6. Speed limits of the box

Run with `scripts/bandwidth.sh` after all downloads, builds and sha256 checks
had finished. GPU idle (0 MiB, 0 %, P8, no processes) before and after each
block, load average 1.28 at the start. Full output: `logs/bandwidth.txt`.

### Host RAM: STREAM

`stream.c` from `https://www.cs.virginia.edu/stream/FTP/Code/stream.c`
(sha256 `a52bae5e175bea3f7832112af9c085adab47117f7d2ce219165379849231692b`).

```bash
gcc -O3 -fopenmp -march=native -DSTREAM_ARRAY_SIZE=400000000 -DNTIMES=20 -mcmodel=medium stream.c -o stream
OMP_NUM_THREADS=12 ./stream
```

400M doubles per array = 3.2 GB per array, 9.6 GB total. `-mcmodel=medium` is
needed for static arrays that big. Best rate in MB/s (10^6 bytes/s):

| Kernel | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| Copy | 96,928.8 | 98,028.5 | 97,684.6 | **97,684.6** |
| Scale | 63,912.4 | 64,488.8 | 63,843.6 | **63,912.4** |
| Add | 69,668.7 | 71,144.3 | 69,836.4 | **69,836.4** |
| Triad | 69,763.8 | 69,816.7 | 69,808.5 | **69,808.5** |

12 threads only (the container's cpuset). The host CPU has 24 cores, so this
is what this container can pull, not the whole socket.

### PCIe host <-> device: nvbandwidth

NVIDIA nvbandwidth v1.0.0, commit `96b7eede230ed274be8ece738234d464c2a79d4b`,
built with CUDA 12.9 for sm_120 (`logs/build-nvbandwidth.txt`). It uses pinned
host memory. CUDA runtime 12.9, driver API 13.0.

```bash
nvbandwidth -t host_to_device_memcpy_ce device_to_host_memcpy_ce host_to_device_memcpy_sm device_to_host_memcpy_sm
```

| Test (GB/s) | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| Host -> device, copy engine (pinned) | 28.45 | 28.45 | 28.45 | **28.45** |
| Device -> host, copy engine (pinned) | 28.58 | 28.66 | 28.66 | **28.66** |
| Host -> device, SM copy kernel | 26.29 | 26.29 | 26.29 | 26.29 |
| Device -> host, SM copy kernel | 2.66 | 2.66 | 2.66 | 2.66 |

The copy-engine numbers are the ones that matter for `cudaMemcpy`-style
transfers. Note the very low SM device-to-host number. I only report it; I
did not look into why.

### NVMe: fio

fio 3.28, test file `/models/fio-testfile`, 4 GiB, deleted after the run (`ls`
confirms it is gone). I kept the file at 4 GiB so free space stayed above the
40 GB floor. Each test ran once, 30 s, `--direct=1 --ioengine=libaio`. The
seq read pass reads the 4 GiB file about 28 times over.

| Test | Settings | Result |
|---|---|---|
| Sequential read | `--rw=read --bs=1M --iodepth=16 --numjobs=1` | **3,848 MiB/s (4,035 MB/s)**, 3,847 IOPS. Per-second samples swung between 1,088 and 5,058 MiB/s |
| Random read 4k, deep queue | `--rw=randread --bs=4k --iodepth=32 --numjobs=4` | **205k IOPS, 800 MiB/s (838 MB/s)**, mean latency 625 us |
| Random read 4k, QD1 (extra) | `--rw=randread --bs=4k --iodepth=1 --numjobs=1` | **19.7k IOPS, 76.8 MiB/s (80.5 MB/s)**, mean latency 50.4 us |

I added the QD1 run because it is closer to how page faults hit a
memory-mapped table one row at a time. Caveat: the thin pool is shared with
other guests on the same NVMe, so their I/O can show up in these numbers.

## 7. Page cache control (for the SSD tests later)

Log: `logs/pagecache-check.txt`.

- `echo 1 > /proc/sys/vm/drop_caches` **does not work** in this container:
  `/proc/sys` is mounted read-only (`Read-only file system`). Nothing on the
  host or cgroups was changed.
- `vmtouch -e <file>` **works**: a 2 GiB test file went from 100 % resident to
  0 % after `vmtouch -e`, and back to 100 % after reading it again. So cold
  cache tests can evict the table file itself with `vmtouch -e`.

## 8. VRAM ballast tool

Source: `vram-ballast.cu` (also on the box at
`/opt/vram-ballast/vram-ballast.cu`, binary `/opt/vram-ballast/vram-ballast`).
It does `cudaMalloc(N GiB)`, `cudaMemset` to touch every page, prints `holding
N GiB`, then waits until killed (SIGTERM/SIGINT exit cleanly).

```bash
nvcc -O2 -arch=sm_120 -o vram-ballast vram-ballast.cu
./vram-ballast 4 &   # hold 4 GiB
```

Test (`logs/vram-ballast-test.txt`): before 0 MiB used. With `vram-ballast 4`
running: `holding 4 GiB (4294967296 bytes); device free 26.86 GiB of 31.36
GiB`, nvidia-smi memory.used 5,106 MiB, the process itself shows 4,594 MiB. So
the CUDA context adds about 500 MiB on top of the ballast, and the whole GPU
shows ~1 GiB more than asked. Keep that in mind when emulating a card size:
measure free VRAM with the ballast running instead of trusting N. After `kill`
it exited with code 0. One second later nvidia-smi still showed 1,533 MiB and
100 % util (teardown). A few seconds later it was back to 0 MiB, 0 %, P8.

## 9. Disk state on the box

`/models/qwen4-35b-a3b/` after setup: all files listed above. A hidden
`/models/qwen4-35b-a3b/.cache/huggingface/` holds the hf download metadata
(small). Free space: ~45.0 GB right after the last download, 42 GB (`df -h`) at the end of setup.

Other things on the box from this setup: `/opt/setup/` (scripts and raw logs),
`/opt/hfvenv`, `/opt/buildvenv`, `/opt/ggufvenv`, `/opt/llama.cpp`,
`/opt/ik_llama.cpp`, `/opt/bench/stream`, `/opt/bench/nvbandwidth`,
`/opt/vram-ballast`.

## Not done / not tested

- UD-Q6_K_XL core: skipped, not enough disk above the 40 GB floor.
- The `set_split.py` hand swap is documented but not run.
- ik_llama.cpp: built, not loaded with the model yet.
- No benchmarks, no quality tests, as asked.
