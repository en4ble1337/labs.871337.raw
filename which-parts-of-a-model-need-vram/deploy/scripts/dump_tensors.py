import os, re, sys
from collections import defaultdict
from gguf import GGUFReader, GGUFValueType

def group(name):
    if name == "per_layer_token_embd.weight": return "ngram_table (per_layer_token_embd)"
    if name == "token_embd.weight": return "token_embd"
    if name.startswith("output.") : return "output_head (output.weight)"
    if name.startswith("output_hc"): return "output_hc (hyper-connection head)"
    if ".nextn." in name: return "mtp_nextn (blk.N.nextn.*)"
    if re.search(r"ffn_(gate|up|down)_exps", name): return "routed_experts (ffn_*_exps)"
    if "shexp" in name: return "shared_expert (ffn_*_shexp, ffn_gate_inp_shexp)"
    if "ffn_gate_inp" in name: return "router (ffn_gate_inp)"
    if ".indexer." in name: return "sparse_attn_indexer (indexer.*)"
    if re.search(r"\.ssm_|attn_qkv_gate", name): return "deltanet (ssm_*, attn_qkv_gate)"
    if ".attn_" in name: return "full_attention (attn_q/k/v/output, norms)"
    if ".ple_" in name: return "ple_layer_proj (blk.1.ple_*)"
    if ".hc_" in name: return "hyper_connection (hc_*)"
    return "other"

for path in sys.argv[1:]:
    r = GGUFReader(path, "r")
    print(f"##### file: {os.path.basename(path)}")
    print(f"# {len(r.fields)} fields, {len(r.tensors)} tensors")
    print("## metadata (arrays longer than 16 and strings longer than 200 chars shown as length only)")
    for name, f in r.fields.items():
        if name.startswith("GGUF."):
            continue
        try:
            if f.types and f.types[0] == GGUFValueType.ARRAY and len(f.data) > 16:
                print(f"{name} = <array len {len(f.data)}>")
                continue
            v = f.contents()
            if isinstance(v, str) and len(v) > 200:
                print(f"{name} = <string len {len(v)}>")
            else:
                print(f"{name} = {v}")
        except Exception as e:
            print(f"{name} = <unreadable: {e}>")
    print("## tensors: name | type | shape (ggml order, ne0 first) | n_elements | n_bytes")
    tot = 0
    g = defaultdict(lambda: [0, 0, set()])
    for t in r.tensors:
        shape = "x".join(str(int(x)) for x in t.shape)
        print(f"{t.name} | {t.tensor_type.name} | {shape} | {int(t.n_elements)} | {int(t.n_bytes)}")
        tot += int(t.n_bytes)
        k = group(t.name); g[k][0] += 1; g[k][1] += int(t.n_bytes); g[k][2].add(t.tensor_type.name)
    print(f"## total tensor bytes: {tot}")
    print("## bytes by group (computed from n_bytes above): group | tensors | bytes | GB (1e9) | types")
    for k, (n, b, ty) in sorted(g.items(), key=lambda x: -x[1][1]):
        print(f"{k} | {n} | {b} | {b/1e9:.3f} | {','.join(sorted(ty))}")
    print()
