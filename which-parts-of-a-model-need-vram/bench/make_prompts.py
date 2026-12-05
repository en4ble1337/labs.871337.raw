#!/usr/bin/env python3
"""Cut fixed-length prompts (exact token counts) from a source text, using a
running llama-server's /tokenize and /detokenize (same tokenizer as the runs).

Usage: make_prompts.py <source.txt> <n_tokens> <out.txt> [port]
"""
import http.client, json, sys

src, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
port = int(sys.argv[4]) if len(sys.argv) > 4 else 8090

def post(path, body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
    return json.loads(c.getresponse().read())

text = open(src).read()
toks = post("/tokenize", {"content": text})["tokens"]
assert len(toks) >= n, f"source has only {len(toks)} tokens"
k = n
for _ in range(50):
    cut = post("/detokenize", {"tokens": toks[:k]})["content"]
    m = len(post("/tokenize", {"content": cut})["tokens"])
    if m == n: break
    k += (n - m)
open(out, "w").write(cut)
print(f"{out}: {m} tokens (source {len(toks)} tokens)")
