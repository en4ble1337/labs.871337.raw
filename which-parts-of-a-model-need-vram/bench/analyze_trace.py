#!/usr/bin/env python3
"""analyze_trace.py - how concentrated is expert routing, and does it depend on the kind of text?

Reads llama.cpp MoE cache traces (LLAMA_MOE_CACHE_TRACE=<file>, format "MCT1", see
src/llama-moe-cache.cpp write_trace_header / write_trace). Routing does not depend on the cache size,
so one trace per text type answers the question for any cache size.

Usage: analyze_trace.py --frac 0.399 --frac 0.186 name1=trace1.bin name2=trace2.bin ...

--frac = share of all expert slots the cache holds (from the server log line
"N layers, <type>: S slots (P%, T tokens worth)"). k = round(frac * n_expert) slots per layer.

Reports, per text type, on generated tokens only (records with exactly one token):
  - concentration: experts per layer needed to cover 50% / 80% of picks (mean over layers)
  - own top-k coverage: share of picks that land in this type's k most-used experts per layer
    (an upper bound for a cache that could pick its contents in hindsight; CALCULATED)
  - LRU hit rate: k-slot LRU per layer, fed with every record in order (prefill too), hits counted on
    generated tokens only. An approximation: the engine uses a frequency/recency policy (CRF), not LRU.
  - cross coverage: share of type B's picks that land in type A's top-k set (a cache shaped by A
    serving B)
"""
import argparse, collections, struct, sys


def read_trace(path):
    b = open(path, "rb").read()
    assert b[:4] == b"MCT1", f"{path}: not an MCT1 trace"
    o = 4
    def u32():
        nonlocal o; v = struct.unpack_from("<I", b, o)[0]; o += 4; return v
    def u64():
        nonlocal o; v = struct.unpack_from("<Q", b, o)[0]; o += 8; return v
    def f64():
        nonlocal o; v = struct.unpack_from("<d", b, o)[0]; o += 8; return v
    n_layer, n_used, n_group = u32(), u32(), u32()
    n_expert = None
    for _ in range(n_group):
        u32(); n_expert = u32(); nl = u32()
        for _ in range(nl): u32()
        f64(); f64(); u64(); u64(); u64()
        nt = u32()
        for _ in range(nt): u64()
    recs = []
    while o + 12 <= len(b):
        il, nu, nids = struct.unpack_from("<iii", b, o); o += 12
        if o + 4 * nids > len(b):
            break  # truncated tail (server stopped mid-write)
        ids = struct.unpack_from(f"<{nids}i", b, o); o += 4 * nids
        recs.append((il, nu, ids))
    return dict(n_layer=n_layer, n_used=n_used, n_expert=n_expert, recs=recs)


def decode_counts(t):
    c = collections.defaultdict(collections.Counter)
    n = collections.Counter()
    for il, nu, ids in t["recs"]:
        if len(ids) == nu:  # one token = a generated token
            c[il].update(ids); n[il] += 1
    return c, n


def topk(counter, k):
    return {e for e, _ in counter.most_common(k)}


def cover(counter, need):
    tot = sum(counter.values()); acc = 0
    for i, (_, v) in enumerate(counter.most_common(), 1):
        acc += v
        if acc >= need * tot:
            return i
    return len(counter)


def lru_hit(t, k):
    caches = collections.defaultdict(collections.OrderedDict)
    hit = tot = 0
    for il, nu, ids in t["recs"]:
        c = caches[il]
        gen = len(ids) == nu
        for e in dict.fromkeys(ids):  # unique experts in this record, in order
            if e in c:
                c.move_to_end(e)
                if gen: hit += 1
            else:
                c[e] = 1
                if len(c) > k: c.popitem(last=False)
            if gen: tot += 1
    return hit / tot if tot else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frac", type=float, action="append", required=True)
    ap.add_argument("traces", nargs="+")
    a = ap.parse_args()
    T = {}
    for s in a.traces:
        name, path = s.split("=", 1)
        T[name] = read_trace(path)
    names = list(T)
    ne = T[names[0]]["n_expert"]; nu = T[names[0]]["n_used"]
    C = {n: decode_counts(T[n]) for n in names}
    print(f"# n_expert={ne} n_used={nu}; generated tokens per type: "
          + ", ".join(f"{n}={max(C[n][1].values())}" for n in names))
    print("\n## concentration (generated tokens): experts per layer to cover 50% / 80% of picks (mean over layers)")
    for n in names:
        c = C[n][0]
        print(f"{n:<6} 50%: {sum(cover(c[l], .5) for l in c) / len(c):5.1f}   80%: {sum(cover(c[l], .8) for l in c) / len(c):5.1f}"
              f"   distinct used: {sum(len(c[l]) for l in c) / len(c):5.1f} of {ne}")
    for f in a.frac:
        k = round(f * ne)
        print(f"\n## cache = {100 * f:.1f}% of experts = {k} slots per layer")
        print(f"{'type':<6} {'own top-k coverage':>19} {'LRU hit rate':>13}")
        for n in names:
            c = C[n][0]
            own = sum(sum(c[l][e] for e in topk(c[l], k)) for l in c) / sum(sum(c[l].values()) for l in c)
            print(f"{n:<6} {100 * own:18.1f}% {100 * lru_hit(T[n], k):12.1f}%")
        print("\ncross coverage: row = cache shaped by type A (its top-k), column = text type B served")
        print("A \\ B  " + "".join(f"{n:>8}" for n in names))
        for A in names:
            row = []
            for B in names:
                ca, cb = C[A][0], C[B][0]
                hit = sum(sum(cb[l][e] for e in topk(ca[l], k)) for l in cb)
                row.append(100 * hit / sum(sum(cb[l].values()) for l in cb))
            print(f"{A:<6} " + "".join(f"{v:7.1f}%" for v in row))


if __name__ == "__main__":
    main()
