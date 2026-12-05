#!/usr/bin/env python3
"""gen_check.py - is the generated text in experiment F normal text, a repetition loop, or recited from memory?

Talks to a running llama-server (same request as the F trace runs: raw /completion, greedy, ignore_eos,
1024 tokens). For each text type it saves the full output and reports:
  - distinct 4-gram ratio of the generated tokens (1.0 = no repeats; a loop drives it toward 0)
  - recited share: share of generated characters covered by 30+ character runs that also appear in the
    source text right after the prompt (the model reproducing the real book/file from memory)

Usage: gen_check.py <port> <prompt_dir> <src_dir> <out.jsonl> type1 type2 ...
  prompt_dir/f_<type>.txt = the prompt, src_dir/<type>.txt = the full source text it was cut from.
"""
import difflib, http.client, json, sys

port, pdir, sdir, out = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]


def post(path, body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    return json.loads(c.getresponse().read())


with open(out, "w") as fh:
    for t in sys.argv[5:]:
        prompt = open(f"{pdir}/f_{t}.txt").read()
        r = post("/completion", dict(prompt=prompt, n_predict=1024, temperature=0.0, seed=42, ignore_eos=True,
                                     cache_prompt=False))
        gen = r["content"]
        toks = post("/tokenize", {"content": gen})["tokens"]
        grams = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
        distinct = len(set(grams)) / len(grams) if grams else 0.0
        src = open(f"{sdir}/{t}.txt").read()
        start = src.find(prompt[-200:])
        truth = src[start + 200:start + 200 + 3 * len(gen)] if start >= 0 else ""
        sm = difflib.SequenceMatcher(None, gen, truth, autojunk=False)
        recited = sum(b.size for b in sm.get_matching_blocks() if b.size >= 30) / max(1, len(gen))
        rec = dict(type=t, gen_tokens=len(toks), distinct_4gram=round(distinct, 3), recited_share=round(recited, 3),
                   prompt_found_in_source=start >= 0, output=gen)
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{t:<5} tokens={len(toks)} distinct4={distinct:.3f} recited={recited:.3f} (prompt found: {start >= 0})",
              flush=True)
