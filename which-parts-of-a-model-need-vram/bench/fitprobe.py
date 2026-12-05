#!/usr/bin/env python3
"""fitprobe: does one placement config fit in the VRAM that is free right now?

Added for experiments C and E (finding the minimal --n-cpu-moe N, and the
largest core that fits a VRAM budget). Uses the same server binary and base
arguments as vrambench.py (-c 8192, --fit off, -fa on, -np 1, ...).

A config "fits" when llama-server starts (all buffers allocated, /health ok)
AND serves the 4096-token prompt plus 16 generated tokens without error.

One JSON line per try goes to <outdir>/<exp>-fit.jsonl: fit yes/no, the error
(log tail), free VRAM before the try, peak VRAM used during the try, and the
buffer sizes from the -v startup log (also for failed starts: they show what
it tried to allocate). Exit code 0 = fits, 3 = does not fit.

Usage: fitprobe.py --exp E24 --label Eb-n08 --model <core> --ple <table> --extra "<flags>" [--allow-apps 1]
"""
import argparse, json, os, shlex, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vrambench as vb

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--ple", default=None)
ap.add_argument("--extra", default="")
ap.add_argument("--allow-apps", type=int, default=0)
ap.add_argument("--note", default=None)
ap.add_argument("--server", default=vb.SERVER)
ap.add_argument("--base-args", default=None)
ap.add_argument("--outdir", default="/opt/vrambench/results")
a = ap.parse_args()

os.makedirs(os.path.join(a.outdir, "logs"), exist_ok=True)
vb.SERVER_BIN[0] = a.server
base = shlex.split(a.base_args) if a.base_args is not None else vb.BASE_ARGS
args = ["-m", a.model] + (["--ple", a.ple] if a.ple else []) + base + shlex.split(a.extra) + ["-v"]
cmdline = " ".join(shlex.quote(x) for x in [a.server] + args)
tag = f"{a.exp}-{a.label}"
logpath = os.path.join(a.outdir, "logs", f"{tag}-fit-verbose.log")

waited, seen = vb.wait_gpu_clear(a.allow_apps, lambda m: print(m, flush=True))
free_wait = vb.wait_free_restored(lambda m: print(m, flush=True)) if a.allow_apps else (0.0, None)
vb.BASELINE.update(apps=a.allow_apps, mem_mib=vb.gpu_mem_used() if a.allow_apps else 0.0)
rec = dict(exp=a.exp, label=a.label, cmdline=cmdline, note=a.note, allow_apps=a.allow_apps,
           time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           gpu_free_before_mib=vb.gpu_mem_free(), gpu_used_before_mib=vb.gpu_mem_used(),
           gpu_apps_before=vb.gpu_apps(), foreign_wait_s=waited, foreign_seen=seen,
           free_wait_s=free_wait[0], free_low_seen_mib=free_wait[1])
gq = vb.GpuQuery(); gq.start()
t0 = vb.now()
srv = vb.Server(args, logpath)
ok, info = srv.start()
rec["start_ok"] = ok; rec["start_info"] = info
err = None
if ok:
    try:
        p4096 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", "p4096.txt")).read()
        _, _, tt, _, fin = vb.stream_completion(p4096, 16)
        rec["probe_request"] = dict(prompt_n=fin["timings"]["prompt_n"], predicted_n=fin["timings"]["predicted_n"],
                                    prefill_tps=round(fin["timings"]["prompt_per_second"], 1),
                                    decode_tps=round(fin["timings"]["predicted_per_second"], 1))
    except Exception as e:
        err = repr(e)
srv.stop()
t1 = vb.now()
gq.stop()
txt = open(logpath, errors="replace").read()
rec["fit"] = bool(ok and err is None)
rec["error"] = None if rec["fit"] else (err or str(info))
rec["log_errors"] = [l.strip()[:300] for l in txt.splitlines()
                     if any(k in l.lower() for k in ("out of memory", "failed", "error", "unable to allocate"))][:20]
rec["vram_peak_used_mib"] = max((s["mem"] for s in gq.samples(t0, t1)), default=None)
pb = vb.parse_buffers(txt)
rec["buffers_totals"] = pb["totals"]
rec["wall_s"] = round(t1 - t0, 1)
with open(os.path.join(a.outdir, f"{a.exp}-fit.jsonl"), "a") as fh:
    fh.write(json.dumps(rec) + "\n")
print(f"{tag}: fit={rec['fit']} free_before={rec['gpu_free_before_mib']} peak={rec['vram_peak_used_mib']} "
      f"err={(rec['error'] or '')[:120]} {rec['log_errors'][:2]} buffers={pb['totals']}", flush=True)
sys.exit(0 if rec["fit"] else 3)
