#!/usr/bin/env python3
"""
inventory.py - Which parts of a model need to live in VRAM?

Reads a GGUF model (all split shards), sorts every tensor into a component
class, and reports for each class:
  - stored bytes (what it costs in memory)
  - bytes READ per generated token (what it costs in bandwidth)
  - the ratio between the two ("hotness")

Optionally predicts decode speed for a placement (which classes live on the
GPU vs in system RAM), from bandwidths YOU measured on your own box.

Works on any GGUF. Classification is by tensor name. Unknown names are
reported as "other" so you can see what the rules missed.

Usage:
  python3 inventory.py model-00001-of-00002.gguf [more shards or --ple table.gguf]
  python3 inventory.py --from-dump tensors.txt          # dump made by dump_tensors.py
  python3 inventory.py shard1.gguf shard2.gguf --gpu-bw 1500 --ram-bw 100 \
      --cpu routed_experts:0-7 --cpu ngram_table

Bandwidths are in GB/s (1e9). Use MEASURED numbers (e.g. STREAM for RAM),
not spec-sheet peaks.

Limits of the prediction (read before trusting it):
  - It is a bandwidth roofline: time = bytes / bandwidth per device, summed.
    It ignores compute limits, kernel launch overhead, CPU<->GPU sync, and
    overlap between devices. Real decode is slower; the gap is the overhead.
  - Routed-expert reads assume each token touches n_used / n_experts of the
    expert bytes in each layer (no reuse across tokens, batch size 1).
  - Lookup tables (token embedding, n-gram table) count only the rows read.
  - KV cache / recurrent state reads are not counted (they grow with context).
"""
import argparse
import re
import sys
from collections import defaultdict

# ---------------------------------------------------------------------------
# Classification rules: first match wins. Order matters.
# (class, regex on tensor name, short description)
RULES = [
    ("ngram_table",    r"^per_layer_token_embd\.",            "n-gram / per-layer embedding lookup table"),
    ("token_embd",     r"^token_embd\.",                      "token embedding lookup table"),
    ("output_head",    r"^output\.weight$",                   "output head (vocab projection, full matmul)"),
    ("routed_experts", r"\.ffn_(gate|up|down|gate_up)_exps\.", "routed MoE experts"),
    ("shared_expert",  r"\.ffn_(gate|up|down)_shexp\.",       "shared expert (always on)"),
    ("router",         r"\.ffn_gate_inp(_shexp)?\.",          "MoE router / shared-expert gate"),
    ("dense_ffn",      r"\.ffn_(gate|up|down)\.",             "dense feed-forward (non-MoE models)"),
    ("indexer",        r"\.indexer\.",                        "sparse-attention indexer"),
    ("attention",      r"\.attn_",                            "attention projections"),
    ("linear_attn",    r"\.ssm_",                             "linear attention / SSM (e.g. Gated DeltaNet)"),
    ("hyper_conn",     r"(^|\.)(output_)?hc_",                "hyper-connections (residual mixing)"),
    ("ple_misc",       r"\.(ple|per_layer)_",                 "per-layer-embedding projections"),
    ("norm",           r"norm",                               "normalization weights"),
]
LOOKUP_CLASSES = {"ngram_table", "token_embd"}
# Classes whose per-token read is a fraction (routed experts) or rows (lookups).


def classify(name):
    for cls, rx, _ in RULES:
        if re.search(rx, name):
            return cls
    return "other"


def layer_of(name):
    m = re.match(r"^blk\.(\d+)\.", name)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# Loading

def load_gguf(paths):
    try:
        from gguf import GGUFReader  # pip install gguf
    except ImportError:
        sys.exit("pip install gguf  (or use --from-dump)")
    meta, tensors = {}, []
    for p in paths:
        r = GGUFReader(p)
        for k, f in r.fields.items():
            try:
                v = f.contents()
            except Exception:
                continue
            meta.setdefault(k, v)
        for t in r.tensors:
            shape = [int(x) for x in t.shape]
            tensors.append(dict(name=t.name, type=t.tensor_type.name,
                                shape=shape, n_bytes=int(t.n_bytes)))
    return meta, tensors


def load_dump(path):
    """Parse the text dump written by deploy/dump_tensors.py."""
    meta, tensors, seen = {}, [], set()
    in_tensors = False
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("## tensors:"):
            in_tensors = True
            continue
        if line.startswith("##"):
            in_tensors = False
            continue
        if in_tensors and " | " in line:
            name, typ, shape, _n, nb = [x.strip() for x in line.split("|")]
            if name in seen:
                continue
            seen.add(name)
            tensors.append(dict(name=name, type=typ,
                                shape=[int(x) for x in shape.split("x")],
                                n_bytes=int(nb)))
        elif " = " in line and not line.startswith("#"):
            k, v = line.split(" = ", 1)
            k = k.strip()
            try:
                v = eval(v, {"True": True, "False": False}) if v[:1] in "[0123456789-" else v
            except Exception:
                pass
            meta.setdefault(k, v)
        elif line.startswith("qwen") or line.startswith("llama"):
            # "extra" section: "key [a, b, c]"
            parts = line.split(" ", 1)
            if len(parts) == 2 and parts[1].startswith("["):
                try:
                    meta[parts[0]] = eval(parts[1], {"True": True, "False": False})
                except Exception:
                    pass
    return meta, tensors


def m(meta, suffix, default=None):
    """Find a metadata key by suffix, whatever the arch prefix is."""
    for k, v in meta.items():
        if k.endswith("." + suffix):
            return v
    return default


# ---------------------------------------------------------------------------
# Per-token read model

def per_token_bytes(t, cls, meta):
    nb = t["n_bytes"]
    n_exp = m(meta, "expert_count")
    n_used = m(meta, "expert_used_count")
    if cls == "routed_experts" and n_exp and n_used:
        return nb * n_used / n_exp
    if cls == "token_embd":
        rows = t["shape"][-1]
        return nb / rows                     # one row per token
    if cls == "ngram_table":
        rows = t["shape"][-1]
        n = m(meta, "ple.ngram_size", 3)
        heads = m(meta, "ple.heads_per_ngram", 8)
        lookups = (n - 1) * heads            # bigram..n-gram orders x hash heads
        return nb / rows * lookups
    return nb                                # dense: every byte, every token


def mtp_layers(meta):
    blocks = m(meta, "block_count")
    nextn = m(meta, "nextn_predict_layers", 0) or 0
    if blocks and nextn:
        return set(range(blocks - nextn, blocks))
    return set()


# ---------------------------------------------------------------------------

def parse_placement(specs):
    """--cpu routed_experts:0-7 --cpu ngram_table  ->  {cls: set(layers) or None}"""
    out = {}
    for s in specs or []:
        if ":" in s:
            cls, rng = s.split(":", 1)
            a, b = rng.split("-") if "-" in rng else (rng, rng)
            out.setdefault(cls, set()).update(range(int(a), int(b) + 1))
        else:
            out[s] = None  # all layers
    return out


def on_cpu(cls, layer, placement):
    if cls not in placement:
        return False
    layers = placement[cls]
    return layers is None or (layer is not None and layer in layers)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", nargs="*", help="GGUF file(s): all shards of one model, optionally a swapped table")
    ap.add_argument("--from-dump", help="text dump from dump_tensors.py instead of GGUF files")
    ap.add_argument("--include-mtp", action="store_true", help="count the MTP layer as read every token")
    ap.add_argument("--gpu-bw", type=float, help="measured GPU memory bandwidth, GB/s")
    ap.add_argument("--ram-bw", type=float, help="measured host RAM bandwidth, GB/s")
    ap.add_argument("--cpu", action="append", help="class[:first-last layer] placed in system RAM (repeatable)")
    ap.add_argument("--list-other", action="store_true", help="print tensor names classified as 'other'")
    a = ap.parse_args()

    if a.from_dump:
        meta, tensors = load_dump(a.from_dump)
    elif a.gguf:
        meta, tensors = load_gguf(a.gguf)
    else:
        ap.error("give GGUF files or --from-dump")

    mtp = set() if a.include_mtp else mtp_layers(meta)
    placement = parse_placement(a.cpu)

    stored = defaultdict(int)
    read = defaultdict(float)
    count = defaultdict(int)
    types = defaultdict(set)
    gpu_stored = cpu_stored = 0
    gpu_read = cpu_read = 0.0
    mtp_bytes = 0
    others = []

    recurrent = m(meta, "attention.recurrent_layers") or []
    for t in tensors:
        cls = classify(t["name"])
        layer = layer_of(t["name"])
        # Hybrid models: projections named attn_* inside recurrent (linear
        # attention) layers belong to the linear-attention block.
        if cls == "attention" and layer is not None and layer < len(recurrent) and recurrent[layer]:
            cls = "linear_attn"
        if layer in mtp:
            mtp_bytes += t["n_bytes"]
            cls_key = "mtp_layer"
            stored[cls_key] += t["n_bytes"]
            count[cls_key] += 1
            types[cls_key].add(t["type"])
            continue
        r = per_token_bytes(t, cls, meta)
        stored[cls] += t["n_bytes"]
        read[cls] += r
        count[cls] += 1
        types[cls].add(t["type"])
        if cls == "other":
            others.append(t["name"])
        if on_cpu(cls, layer, placement):
            cpu_stored += t["n_bytes"]; cpu_read += r
        else:
            gpu_stored += t["n_bytes"]; gpu_read += r

    total_s = sum(stored.values())
    total_r = sum(read.values())
    arch = m(meta, "architecture") or meta.get("general.architecture", "?")
    print(f"# arch: {arch}   tensors: {len(tensors)}   stored: {total_s/1e9:.2f} GB"
          f"   read/token: {total_r/1e6:.1f} MB")
    if mtp:
        print(f"# MTP layer(s) {sorted(mtp)} listed separately, not counted as read per token"
              f" (use --include-mtp if you run speculative decoding)")
    print()
    hdr = f"{'class':<16} {'tensors':>7} {'stored GB':>10} {'% stored':>9} {'read/token MB':>14} {'% read':>7} {'read/stored':>12}  types"
    print(hdr); print("-" * len(hdr))
    order = sorted(stored, key=lambda c: -stored[c])
    for c in order:
        s, r = stored[c], read.get(c, 0.0)
        ratio = (r / s) if s else 0
        rr = "-" if c == "mtp_layer" else f"{r/1e6:14.3f}"
        rp = "-" if c == "mtp_layer" else f"{100*r/total_r:6.1f}%"
        print(f"{c:<16} {count[c]:>7} {s/1e9:>10.3f} {100*s/total_s:>8.1f}% {rr:>14} {rp:>7} {ratio:>12.2e}  {','.join(sorted(types[c]))}")
    print()
    print("read/stored = fraction of the class touched per token. 1.0 = every byte, every token (hot).")
    print("Tiny values = huge but rarely touched (candidates for system RAM).")

    if others and a.list_other:
        print("\n# unclassified tensors:")
        for n in others:
            print("  ", n)

    if placement:
        print(f"\n## placement: CPU/RAM = {a.cpu}")
        print(f"VRAM weights: {gpu_stored/1e9:.2f} GB   RAM weights: {cpu_stored/1e9:.2f} GB")
        print(f"read/token on GPU: {gpu_read/1e6:.1f} MB   read/token on CPU: {cpu_read/1e6:.1f} MB")
    if a.gpu_bw and a.ram_bw:
        t_gpu = gpu_read / (a.gpu_bw * 1e9)
        t_cpu = cpu_read / (a.ram_bw * 1e9)
        t = t_gpu + t_cpu
        print(f"\n## roofline prediction (bandwidth only, upper bound on speed)")
        print(f"GPU part: {t_gpu*1e3:.3f} ms   CPU part: {t_cpu*1e3:.3f} ms   total: {t*1e3:.3f} ms/token")
        print(f"=> at most ~{1/t:.0f} tok/s decode (real will be lower; the gap is overhead)")


if __name__ == "__main__":
    main()
