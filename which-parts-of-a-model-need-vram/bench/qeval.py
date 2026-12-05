#!/usr/bin/env python3
"""qeval: score a running llama-server on GSM8K or an MMLU sample. Python 3 stdlib only.

  qeval.py prep-mmlu <data/test dir with *_test.csv> <out.jsonl> [n=2000] [seed=42]
  qeval.py run <gsm8k|mmlu> <data.jsonl> <out.jsonl> --port 8091 --workers 4 [--limit N]
  qeval.py rescore <gsm8k|mmlu> <out.jsonl>     # re-apply the current answer extraction to stored outputs

Chat endpoint, thinking off (chat_template_kwargs enable_thinking=false), temperature 0, seed 42.
One JSON line per item: id, gold, pred, correct, completion tokens, raw output. Resumable: ids
already in <out.jsonl> are skipped.

Answer extraction (fixed before any model was scored):
  gsm8k: the number after the last '####'; if there is none, the last number in the output.
         Commas and a leading '$' are removed; compared as floats.
  mmlu:  v1 (first Q4_K_M run only, kept as *-cap16.jsonl): first standalone A/B/C/D, 16-token cap.
         v2/v3 (all scored runs): 1024-token cap, the final stated answer (see extract()). Final scores are
         `rescore`d with v3, so every core is scored by the same rule.
"""
import argparse, concurrent.futures as cf, csv, glob, http.client, json, os, random, re, sys, threading, time

GSM_PROMPT = ("{q}\n\nSolve the problem step by step. On the last line, write the final answer "
              "as a plain number in the form: #### <number>")
MMLU_PROMPT = ("The following is a multiple choice question about {subject}.\n\n{q}\n"
               "A. {a}\nB. {b}\nC. {c}\nD. {d}\n\nAnswer with only the letter (A, B, C or D).")
NUM = r"-?\d[\d,]*(?:\.\d+)?"


def prep_mmlu(d, out, n=2000, seed=42):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*_test.csv"))):
        subj = os.path.basename(f)[:-len("_test.csv")]
        for i, r in enumerate(csv.reader(open(f, newline="", encoding="utf-8"))):
            rows.append(dict(id=f"{subj}/{i}", subject=subj.replace("_", " "), q=r[0], a=r[1], b=r[2], c=r[3], d=r[4],
                             gold=r[5].strip()))
    random.Random(seed).shuffle(rows)
    with open(out, "w") as fh:
        for r in sorted(rows[:n], key=lambda r: r["id"]):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{out}: {min(n, len(rows))} of {len(rows)} questions")


def load(task, path):
    items = []
    for i, l in enumerate(open(path)):
        r = json.loads(l)
        if task == "gsm8k":
            gold = r["answer"].split("####")[-1].strip().replace(",", "")
            items.append(dict(id=str(i), gold=gold, prompt=GSM_PROMPT.format(q=r["question"])))
        else:
            items.append(dict(id=r["id"], gold=r["gold"],
                              prompt=MMLU_PROMPT.format(subject=r["subject"], q=r["q"], a=r["a"], b=r["b"], c=r["c"], d=r["d"])))
    return items


def extract(task, text):
    if task == "gsm8k":
        m = re.findall(r"####\s*\$?\s*(" + NUM + ")", text)
        cand = m[-1] if m else (re.findall(NUM, text) or [None])[-1]
        return cand.replace(",", "") if cand else None
    # v2 (2026-12-05, after the first Q4_K_M run with a 16-token cap: 1104 of 2000 answers were cut off while
    # the model was still explaining). The model often explains first, so take the final stated answer.
    # v3 (same day, after Q2_K_XL: 71 misses were a bare letter on the last line or \boxed{X}). Applied to every
    # stored output with `qeval.py rescore`, so all cores are scored by the same rule.
    t = text.strip()
    one = r"[\*\s\$]*\(?([ABCD])\)?[\.\):]?[\*\s\$]*"
    m = re.fullmatch(one, t)                                                                       # just "B", "**B**", "(B)."
    if m: return m.group(1)
    m = re.findall(r"\\boxed\{\s*\(?([ABCD])\b", t)                                                 # $\boxed{A}$
    if m: return m[-1]
    m = re.fullmatch(one, t.splitlines()[-1]) if t else None                                       # bare letter, last line
    if m: return m.group(1)
    m = re.findall(r"(?:[Aa]nswer|correct (?:option|choice))(?: is)?[\s:\*#]*\(?([ABCD])\b", t)    # "Answer: B", "correct option is A"
    if m: return m[-1]
    m = re.findall(r"\*\*\(?([ABCD])[\)\.:]?(?:\*\*|\s)", t)                                      # bold letter
    if m: return m[-1]
    m = re.match(r"\(?([ABCD])[\)\.:]\s", t)                                                     # starts "B. ..." / "B) ..."
    return m.group(1) if m else None


def same(task, pred, gold):
    if pred is None:
        return False
    if task == "gsm8k":
        try:
            return abs(float(pred) - float(gold)) < 1e-6
        except ValueError:
            return False
    return pred == gold


def ask(port, prompt, max_tokens):
    body = dict(messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=0.0, seed=42,
                chat_template_kwargs={"enable_thinking": False})
    for attempt in range(3):
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = json.loads(c.getresponse().read())
            m = r["choices"][0]
            return m["message"].get("content") or "", r["usage"]["completion_tokens"], m.get("finish_reason")
        except Exception as e:  # server hiccup: retry, then record the error
            err = repr(e); time.sleep(5)
    return "", 0, "error: " + err


def run(a):
    items = load(a.task, a.data)
    if a.limit:
        items = items[:a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out)}
    todo = [it for it in items if it["id"] not in done]
    lock = threading.Lock()
    max_tokens = 1024   # mmlu was 16 in the first Q4_K_M run (see extract): too short, the model explains first
    t0 = time.time()
    with open(a.out, "a") as fh, cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(ask, a.port, it["prompt"], max_tokens): it for it in todo}
        for k, f in enumerate(cf.as_completed(futs)):
            it = futs[f]
            text, ntok, fin = f.result()
            pred = extract(a.task, text)
            rec = dict(id=it["id"], gold=it["gold"], pred=pred, correct=same(a.task, pred, it["gold"]),
                       completion_tokens=ntok, finish=fin, output=text)
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    recs = [json.loads(l) for l in open(a.out)]
    acc = sum(r["correct"] for r in recs) / len(recs)
    print(f"{a.task} {a.out}: {sum(r['correct'] for r in recs)}/{len(recs)} = {100 * acc:.2f}%  "
          f"(no answer: {sum(r['pred'] is None for r in recs)}, length-capped: {sum(r['finish'] == 'length' for r in recs)})")


def rescore(task, path):
    """Re-apply the current extract() to stored outputs (in place); prints the new score."""
    recs = [json.loads(l) for l in open(path)]
    for r in recs:
        r["pred"] = extract(task, r["output"]); r["correct"] = same(task, r["pred"], r["gold"])
    with open(path, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    k = sum(r["correct"] for r in recs)
    print(f"{task} {path}: {k}/{len(recs)} = {100 * k / len(recs):.2f}%  (no answer: "
          f"{sum(r['pred'] is None for r in recs)}, length-capped: {sum(r['finish'] == 'length' for r in recs)}) [rescored]")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rescore":
        rescore(sys.argv[2], sys.argv[3])
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "prep-mmlu":
        prep_mmlu(sys.argv[2], sys.argv[3], *(int(x) for x in sys.argv[4:6]))
        sys.exit()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("task", choices=["gsm8k", "mmlu"])
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    run(ap.parse_args())
