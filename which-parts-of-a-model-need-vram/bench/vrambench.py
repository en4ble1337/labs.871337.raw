#!/usr/bin/env python3
"""vrambench: launch llama-server with one placement config and measure it.

Runs ON the GPU box, Python 3 stdlib only.

Per config:
  1. optional placement probe: start the server with -v, wait for ready, keep
     the debug log (per-tensor "buffer type overridden" lines), stop it;
  2. start the measured server (no -v), wait for ready, save the startup log
     and the parsed buffer sizes (CUDA0 / CPU / CPU_Mapped / KV / RS / compute);
  3. per prompt: 1 discarded warm-up request, then N measured requests;
  4. one JSON line per measured request into <outdir>/<exp>.jsonl, plus the
     per-token arrival times into <outdir>/<exp>-tokens.jsonl.

Metrics per request: TTFT (first streamed token, client clock), prefill and
decode tok/s (server timings), peak VRAM, GPU power / energy / J per token,
GPU util, PCIe rx/tx (nvidia-smi dmon), host RSS (anon/file), CPU use of the
server process, major page faults (process + system), disk reads (process
read_bytes + /proc/diskstats for the model disk), page-cache residency of
selected files (vmtouch).

Requests use the raw /completion endpoint (no chat template), temperature 0,
fixed seed, ignore_eos, cache_prompt false.
"""
import argparse, hashlib, http.client, json, os, re, shlex, signal, statistics, subprocess
import sys, threading, time

LLAMA_DIR = "/opt/llama.cpp"
SERVER = f"{LLAMA_DIR}/build/bin/llama-server"
PORT = int(os.environ.get("VRAMBENCH_PORT", "8090"))   # env override added for the ik run (port reuse)
SHA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sha256-models.txt")
MODELS_ROOT = "/models/qwen4-35b-a3b"

# Co-tenant allowance for VRAM-capped runs (experiment E): the VRAM ballast is a
# GPU compute app that must stay up. --allow-apps N tells the harness that N
# compute apps are expected before our server starts, and the teardown check
# waits for memory.used to drop back to the level seen before the server
# started (instead of < 50 MiB). Defaults keep the A/B behavior unchanged.
BASELINE = dict(apps=0, mem_mib=0.0)
SERVER_BIN = [SERVER]   # --server overrides it (optional ik_llama.cpp run in E)

BASE_ARGS = ["-ngl", "99", "--fit", "off", "-fa", "on", "-np", "1", "-c", "8192",
             "-t", "12", "--no-warmup", "--seed", "42", "--cache-ram", "0", "--no-cache-prompt",
             "--spec-type", "none", "--host", "127.0.0.1", "--port", str(PORT)]


def now():
    return time.monotonic()


# ---------------------------------------------------------------- samplers
class LineSampler(threading.Thread):
    """Run a command that prints one line per sample; keep (t_arrival, line)."""
    def __init__(self, cmd):
        super().__init__(daemon=True)
        self.cmd = cmd; self.rows = []; self.proc = None
    def run(self):
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        for line in self.proc.stdout:
            self.rows.append((now(), line.rstrip("\n")))
    def stop(self):
        if self.proc:
            self.proc.terminate()
            try: self.proc.wait(5)
            except Exception: self.proc.kill()


class GpuQuery(LineSampler):
    FIELDS = "memory.used,utilization.gpu,power.draw.instant,clocks.sm,clocks.mem,temperature.gpu,pcie.link.gen.current"
    def __init__(self, interval_ms=200):
        super().__init__(["nvidia-smi", f"--query-gpu={self.FIELDS}", "--format=csv,noheader,nounits",
                          f"-lms", str(interval_ms)])
    def samples(self, t0, t1):
        out = []
        for t, line in self.rows:
            if t0 <= t <= t1:
                try:
                    f = [float(x) for x in line.split(",")]
                    out.append(dict(t=t, mem=f[0], util=f[1], power=f[2], sm=f[3], memclk=f[4], temp=f[5], gen=f[6]))
                except ValueError:
                    pass
        return out


class Dmon(LineSampler):
    """nvidia-smi dmon -s pucvmt -d 1 ; we keep rxpci / txpci (MB/s) and sm %."""
    def __init__(self):
        super().__init__(["nvidia-smi", "dmon", "-s", "pucvmt", "-d", "1"])
        self.cols = None
    def samples(self, t0, t1):
        out = []
        for t, line in self.rows:
            if line.startswith("# gpu"):
                self.cols = line[1:].split(); continue
            if line.startswith("#") or not self.cols: continue
            if not (t0 < t <= t1 + 1.0):   # each line covers the previous ~1 s
                continue
            f = line.split()
            if len(f) != len(self.cols): continue
            d = dict(zip(self.cols, f))
            try:
                out.append(dict(t=t, rx=float(d["rxpci"]), tx=float(d["txpci"]), sm=float(d["sm"]), pwr=float(d["pwr"])))
            except (KeyError, ValueError):
                pass
        return out


class ProcSampler(threading.Thread):
    """Sample /proc/<pid>/status RSS fields every interval."""
    def __init__(self, pid, interval=0.2):
        super().__init__(daemon=True)
        self.pid = pid; self.interval = interval; self.rows = []; self.ev = threading.Event()
    def run(self):
        while not self.ev.is_set():
            r = read_status(self.pid)
            if r: self.rows.append((now(), r))
            self.ev.wait(self.interval)
    def stop(self):
        self.ev.set()
    def samples(self, t0, t1):
        return [r for t, r in self.rows if t0 <= t <= t1]


def read_status(pid):
    try:
        d = {}
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                k, _, v = line.partition(":")
                if k in ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmHWM", "VmLck", "VmPin"):
                    d[k] = int(v.split()[0])  # kB
        return d
    except Exception:
        return None


def proc_stat(pid):
    with open(f"/proc/{pid}/stat") as fh:
        s = fh.read()
    f = s[s.rfind(")") + 2:].split()
    # f[0] is field 3 (state). field N -> f[N-3]
    return dict(majflt=int(f[12 - 3]), utime=int(f[14 - 3]), stime=int(f[15 - 3]))


def proc_io(pid):
    d = {}
    try:
        with open(f"/proc/{pid}/io") as fh:
            for line in fh:
                k, _, v = line.partition(":"); d[k] = int(v)
    except Exception:
        pass
    return d


def vmstat():
    d = {}
    with open("/proc/vmstat") as fh:
        for line in fh:
            k, v = line.split()
            if k in ("pgmajfault", "pgpgin"): d[k] = int(v)
    return d


def disk_dev():
    """major:minor of the block device holding the models (dm-* name)."""
    st = os.stat(MODELS_ROOT)
    maj, mnr = os.major(st.st_dev), os.minor(st.st_dev)
    return maj, mnr


def diskstats(maj, mnr):
    with open("/proc/diskstats") as fh:
        for line in fh:
            f = line.split()
            if int(f[0]) == maj and int(f[1]) == mnr:
                return dict(dev=f[2], reads=int(f[3]), sectors_read=int(f[5]))
    return {}


def cpu_total():
    with open("/proc/stat") as fh:
        f = fh.readline().split()[1:]
    v = [int(x) for x in f]
    idle = v[3] + v[4]
    return sum(v), idle


def residency(path):
    """vmtouch page-cache residency of a file, in percent."""
    try:
        out = subprocess.check_output(["vmtouch", path], text=True, stderr=subprocess.STDOUT)
        m = re.search(r"Resident Pages:\s+(\d+)/(\d+)\s+\S+/\S+\s+([\d.]+)%", out)
        if m: return dict(resident_pages=int(m.group(1)), total_pages=int(m.group(2)), pct=float(m.group(3)))
        m = re.search(r"Resident Pages:.*?([\d.]+)%", out)
        return dict(pct=float(m.group(1))) if m else dict(raw=out.strip()[-200:])
    except Exception as e:
        return dict(error=str(e))


def evict(path):
    out = subprocess.run(["vmtouch", "-e", path], capture_output=True, text=True)
    return (out.stdout + out.stderr).strip()[-300:]


def gpu_apps():
    out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                   "--format=csv,noheader"], text=True).strip()
    return [l for l in out.splitlines() if l.strip()]


def gpu_mem_used():
    return float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                         text=True).strip())


def gpu_mem_free():
    return float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                         text=True).strip())


def wait_free_restored(log, max_wait=900, path="/opt/vrambench/results/E-ballast.jsonl"):
    """E only (ballast running): something outside this container sometimes holds 0.5-2.5 GiB of VRAM for a few
    seconds; nvidia-smi in the container cannot see that process. Before a start, wait until memory.free is back
    to the calibrated value (last line of E-ballast.jsonl, minus 64 MiB). Returns (waited_s, lowest free seen)."""
    try:
        want = json.loads(open(path).read().strip().splitlines()[-1])["free_mib"] - 64
    except Exception:
        return 0.0, None
    t0 = now(); low = None
    while True:
        f = gpu_mem_free()
        if f >= want:
            return round(now() - t0, 1), low
        if low is None or f < low:
            low = f; log(f"!! free VRAM {f} MiB < calibrated {want + 64} MiB (foreign use?) -- waiting")
        if now() - t0 > max_wait:
            log("!! gave up waiting for free VRAM"); return round(now() - t0, 1), low
        time.sleep(2)


def wait_gpu_clear(expected, log, max_wait=3600):
    """Wait until the number of GPU compute apps == expected. Returns (waited_s, foreign list seen)."""
    t0 = now(); seen = []
    while True:
        apps = gpu_apps()
        if len(apps) <= expected:
            return round(now() - t0, 1), seen
        if not seen or apps != seen[-1]:
            seen.append(apps)
            log(f"!! foreign GPU process(es) present ({len(apps)} apps, expected {expected}): {apps} -- waiting")
        if now() - t0 > max_wait:
            log("!! gave up waiting for foreign GPU process"); return round(now() - t0, 1), seen
        time.sleep(10)


# ---------------------------------------------------------------- log parsing
BUF_RES = [
    ("model", re.compile(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB")),
    ("kv", re.compile(r"llama_kv_cache:\s+(\S+) KV buffer size =\s+([\d.]+) MiB")),
    ("rs", re.compile(r"llama_memory_recurrent:\s+(\S+) RS buffer size =\s+([\d.]+) MiB")),
    ("compute", re.compile(r"sched_reserve:\s+(\S+) compute buffer size =\s+([\d.]+) MiB")),
    ("output", re.compile(r"llama_context:\s+(\S+)\s+output buffer size =\s+([\d.]+) MiB")),
]


def parse_buffers(text):
    bufs = []
    for kind, rx in BUF_RES:
        for m in rx.finditer(text):
            bufs.append(dict(kind=kind, buffer=m.group(1), mib=float(m.group(2))))
    tot = {}
    for b in bufs:
        k = f"{b['kind']}:{b['buffer']}"; tot[k] = round(tot.get(k, 0) + b["mib"], 2)
    notes = []
    for rx in (r".*per_layer_token_embd.*", r".*lazy read.*", r".*prefetch.*", r".*load_mode.*",
               r".*tensor overrides to CPU.*", r".*system_info.*", r".*n_threads.*", r".*error.*", r".*failed.*",
               r".*cannot be used with preferred buffer type.*", r".*appended extra GGUF shard.*",
               r".*skipping GGUF split.*"):
        for m in re.finditer(rx, text, re.I):
            s = m.group(0).strip()
            if s not in notes: notes.append(s[:400])
    return dict(buffers=bufs, totals=tot, notes=notes[:60])


# ---------------------------------------------------------------- server
class Server:
    def __init__(self, args, logpath):
        self.args = args; self.logpath = logpath; self.proc = None
    def start(self, timeout=900):
        self.fh = open(self.logpath, "w")
        self.proc = subprocess.Popen([SERVER_BIN[0]] + self.args, stdout=self.fh, stderr=subprocess.STDOUT,
                                     preexec_fn=os.setsid)
        t0 = now()
        while now() - t0 < timeout:
            if self.proc.poll() is not None:
                return False, f"server exited with code {self.proc.returncode}"
            try:
                c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
                c.request("GET", "/health"); r = c.getresponse(); r.read()
                if r.status == 200:
                    return True, round(now() - t0, 1)
            except Exception:
                pass
            time.sleep(0.5)
        return False, "timeout waiting for /health"
    def stop(self):
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try: self.proc.wait(60)
            except Exception: os.killpg(self.proc.pid, signal.SIGKILL); self.proc.wait()
        self.fh.close()
        # wait for GPU teardown
        for _ in range(120):
            try:
                if len(gpu_apps()) <= BASELINE["apps"] and gpu_mem_used() < BASELINE["mem_mib"] + 50: break
            except Exception: pass
            time.sleep(0.5)


def post_json(path, body, timeout=600):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    c.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
    r = c.getresponse(); data = r.read()
    return json.loads(data)


def stream_completion(prompt, n_predict, seed=42, timeout=3600):
    body = dict(prompt=prompt, n_predict=n_predict, temperature=0.0, seed=seed, ignore_eos=True,
                cache_prompt=False, stream=True)
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    t0 = now()
    c.request("POST", "/completion", body=json.dumps(body), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:300]}")
    tok_t = []; text = []; final = None
    while True:
        line = r.readline()
        if not line: break
        line = line.strip()
        if not line.startswith(b"data: "): continue
        j = json.loads(line[6:])
        piece = j.get("content", "")
        if j.get("stop"):
            final = j
            if piece: tok_t.append(now()); text.append(piece)
            break
        tok_t.append(now()); text.append(piece)
    t_end = now()
    return t0, t_end, tok_t, "".join(text), final


# ---------------------------------------------------------------- main
def sha_lookup():
    d = {}
    if os.path.exists(SHA_FILE):
        for line in open(SHA_FILE):
            p = line.split()
            if len(p) == 2: d[os.path.normpath(os.path.join(MODELS_ROOT, p[1]))] = p[0]
    return d


def git_commit():
    try:
        d = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(SERVER_BIN[0]))))
        return subprocess.check_output(["git", "-C", d, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def stat_summary(vals):
    v = [x for x in vals if x is not None]
    if not v: return None
    return dict(avg=round(statistics.mean(v), 2), max=round(max(v), 2), min=round(min(v), 2), n=len(v))


def integrate(samples, key, t0, t1):
    """Trapezoid integral of samples[key] over [t0,t1] (W*s = J). Edges held flat."""
    pts = [(s["t"], s[key]) for s in samples]
    if not pts: return None
    if len(pts) == 1: return pts[0][1] * (t1 - t0)
    e = 0.0
    e += pts[0][1] * (pts[0][0] - t0)
    for (ta, va), (tb, vb) in zip(pts, pts[1:]):
        e += (va + vb) / 2 * (tb - ta)
    e += pts[-1][1] * (t1 - pts[-1][0])
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", required=True, help="core GGUF (-m)")
    ap.add_argument("--ple", default=None, help="table file (--ple)")
    ap.add_argument("--extra", default="", help="extra server args (placement flags)")
    ap.add_argument("--prompts", default="p512,p4096")
    ap.add_argument("--prompt-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts"))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--evict", default=None, help="file to evict from page cache (vmtouch -e) before each measured run")
    ap.add_argument("--watch", default=None, help="comma list of files whose page-cache residency is recorded")
    ap.add_argument("--no-probe", action="store_true", help="skip the -v probe server (per-tensor placement log)")
    ap.add_argument("--restart-per-run", action="store_true",
                    help="stop the server before each measured run (then evict, if --evict), restart it, send a tiny "
                         "warm-up, then measure. Needed for cold page-cache runs: pages mapped by a running "
                         "process cannot be evicted with vmtouch -e.")
    ap.add_argument("--outdir", default="/opt/vrambench/results")
    ap.add_argument("--allow-apps", type=int, default=0,
                    help="number of GPU compute apps allowed before our server starts (1 = VRAM ballast running)")
    ap.add_argument("--server", default=SERVER, help="server binary (default: mainline llama-server)")
    ap.add_argument("--base-args", default=None, help="replace the base args (default: BASE_ARGS, as in A/B)")
    ap.add_argument("--note", default=None, help="free-text note stored in the placement record (e.g. ballast size)")
    a = ap.parse_args()

    os.makedirs(os.path.join(a.outdir, "logs"), exist_ok=True)
    tag = f"{a.exp}-{a.label}"
    runlog = open(os.path.join(a.outdir, "logs", f"{tag}-harness.txt"), "a")
    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"; print(line, flush=True); runlog.write(line + "\n"); runlog.flush()

    SERVER_BIN[0] = a.server
    base = shlex.split(a.base_args) if a.base_args is not None else BASE_ARGS
    args = ["-m", a.model] + (["--ple", a.ple] if a.ple else []) + base + shlex.split(a.extra)
    cmdline = " ".join(shlex.quote(x) for x in [a.server] + args)
    shas = sha_lookup()
    files = [f for f in [a.model, a.ple] if f]
    model_files = [dict(path=f, bytes=os.path.getsize(f), sha256_prefix=(shas.get(os.path.normpath(f)) or "")[:16])
                   for f in files]
    watch = [w for w in (a.watch.split(",") if a.watch else []) if w]
    if a.evict and a.evict not in watch: watch.append(a.evict)
    commit = git_commit()
    maj, mnr = disk_dev()
    prompts = {}
    for p in a.prompts.split(","):
        with open(os.path.join(a.prompt_dir, p + ".txt")) as fh: prompts[p] = fh.read()

    log(f"== {tag}: {cmdline}")
    waited, seen = wait_gpu_clear(a.allow_apps, log)
    free_wait = wait_free_restored(log) if a.allow_apps else (0.0, None)
    BASELINE.update(apps=a.allow_apps, mem_mib=gpu_mem_used() if a.allow_apps else 0.0)
    if waited: log(f"waited {waited}s for GPU to be free before start")

    placement = dict(exp=a.exp, label=a.label, cmdline=cmdline, commit=commit, model_files=model_files,
                     gpu_free_before_mib=gpu_mem_free(), gpu_used_before_mib=gpu_mem_used(),
                     gpu_apps_before=gpu_apps(), allow_apps=a.allow_apps, note=a.note,
                     free_wait_s=free_wait[0], free_low_seen_mib=free_wait[1])
    log(f"GPU before start: free {placement['gpu_free_before_mib']} MiB, used {placement['gpu_used_before_mib']} MiB, "
        f"apps {placement['gpu_apps_before']}")
    if not a.no_probe:
        probe_log = os.path.join(a.outdir, "logs", f"{tag}-probe-verbose.log")
        s = Server(args + ["-v"], probe_log)
        ok, info = s.start(); s.stop()
        txt = open(probe_log, errors="replace").read()
        over = sorted(set(re.findall(r"tensor (\S+) \(([^)]*)\) buffer type overridden to (\S+)", txt)))
        placement["probe_ok"] = ok; placement["probe_info"] = info
        placement["overrides"] = [dict(tensor=t, info=i, buffer=b) for t, i, b in over]
        placement["probe"] = parse_buffers(txt)   # the non-verbose server log does not print buffer sizes
        log(f"probe ok={ok} ({info}); {len(over)} override lines; totals {placement['probe']['totals']}")
        if not ok:
            log(f"!! probe failed: {info}\n{txt[-3000:]}")

    gq = GpuQuery(); gq.start(); dm = Dmon(); dm.start()
    state = dict(srv=None, ps=None, n_apps=1, starts=0)

    def start_server():
        state["starts"] += 1
        srv_log = os.path.join(a.outdir, "logs", f"{tag}-server{'' if state['starts'] == 1 else '-' + str(state['starts'])}.log")
        srv = Server(args, srv_log)
        g0 = gpu_mem_used()
        ok, info = srv.start()
        txt = open(srv_log, errors="replace").read()
        if not ok:
            log(f"!! server failed: {info}\n{txt[-3000:]}")
            placement.update(startup_ok=False, startup_info=info, log_tail=txt[-4000:], gpu_mem_before_mib=g0)
            with open(os.path.join(a.outdir, f"{a.exp}-placement.jsonl"), "a") as fh: fh.write(json.dumps(placement) + "\n")
            with open(os.path.join(a.outdir, f"{a.exp}.jsonl"), "a") as fh:
                fh.write(json.dumps(dict(exp=a.exp, label=a.label, status="failed", error=str(info), cmdline=cmdline,
                                         commit=commit, model_files=model_files, log_tail=txt[-2000:])) + "\n")
            srv.stop(); gq.stop(); dm.stop(); sys.exit(2)
        time.sleep(2)
        if state["starts"] == 1:
            placement.update(startup_ok=True, load_s=info, gpu_mem_before_mib=g0, gpu_mem_after_load_mib=gpu_mem_used(),
                             rss_after_load_kb=read_status(srv.proc.pid), gpu_apps_after_load=gpu_apps(),
                             residency_after_load={w: residency(w) for w in watch})
            log(f"ready in {info}s; VRAM {placement['gpu_mem_after_load_mib']} MiB")
            with open(os.path.join(a.outdir, f"{a.exp}-placement.jsonl"), "a") as fh: fh.write(json.dumps(placement) + "\n")
        ps = ProcSampler(srv.proc.pid); ps.start()
        state.update(srv=srv, ps=ps, n_apps=len(gpu_apps()))
        return info

    def stop_server():
        if state["ps"]: state["ps"].stop()
        if state["srv"]: state["srv"].stop()
        state.update(srv=None, ps=None)

    start_server()
    hz = os.sysconf("SC_CLK_TCK"); ncpu = os.cpu_count()
    SHORT = "The capital of France is"

    try:
        for pname, ptext in prompts.items():
            # warm-up (discarded)
            wait_gpu_clear(state["n_apps"], log)
            t0, t1, tt, txt_out, fin = stream_completion(ptext, a.n_predict)
            log(f"warmup {pname}: {fin['timings']['prompt_n']} prompt tok, decode {fin['timings']['predicted_per_second']:.1f} tok/s")
            for run in range(a.runs):
                restart_info = None
                if a.restart_per_run:
                    stop_server()
                ev = None
                if a.evict:
                    ev = evict(a.evict)
                res_evicted = {w: residency(w) for w in watch} if a.evict else None
                if a.restart_per_run:
                    rs = start_server()
                    _, _, _, _, wfin = stream_completion(SHORT, 8)   # tiny warm-up after restart
                    restart_info = dict(load_s=rs, warmup_prompt=SHORT, warmup_prompt_n=wfin["timings"]["prompt_n"],
                                        warmup_n_predict=8)
                waited, seen = wait_gpu_clear(state["n_apps"], log)
                res_before = {w: residency(w) for w in watch}
                pid = state["srv"].proc.pid
                time.sleep(1.0)
                load1 = os.getloadavg()[0]
                st0 = proc_stat(pid); io0 = proc_io(pid); vm0 = vmstat(); dk0 = diskstats(maj, mnr); ct0 = cpu_total()
                t0, t1, tt, out_text, fin = stream_completion(ptext, a.n_predict)
                st1 = proc_stat(pid); io1 = proc_io(pid); vm1 = vmstat(); dk1 = diskstats(maj, mnr); ct1 = cpu_total()
                time.sleep(1.3)  # let the next dmon / query lines arrive
                res_after = {w: residency(w) for w in watch}
                tm = fin["timings"]
                wall = t1 - t0
                ttft = tt[0] - t0 if tt else None
                gs = gq.samples(t0, t1)
                gs_dec = gq.samples(tt[0], t1) if tt else []
                dms = dm.samples(t0, t1)
                rss = state["ps"].samples(t0, t1)
                e_tot = integrate(gs, "power", t0, t1) if gs else None
                e_dec = integrate(gs_dec, "power", tt[0], t1) if gs_dec else None
                n_gen = tm.get("predicted_n")
                cpu_s = (st1["utime"] + st1["stime"] - st0["utime"] - st0["stime"]) / hz
                sys_busy = 1 - (ct1[1] - ct0[1]) / max(1, (ct1[0] - ct0[0]))
                gaps = [round((b - a_) * 1000, 2) for a_, b in zip(tt, tt[1:])]
                rec = dict(
                    exp=a.exp, label=a.label, prompt=pname, run=run, status="ok",
                    time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    prompt_tokens=tm.get("prompt_n"), gen_tokens=n_gen, streamed_chunks=len(tt),
                    ttft_s=round(ttft, 4) if ttft else None,
                    prefill_tps=round(tm.get("prompt_per_second"), 2), decode_tps=round(tm.get("predicted_per_second"), 2),
                    server_prompt_ms=round(tm.get("prompt_ms"), 2), server_predicted_ms=round(tm.get("predicted_ms"), 2),
                    wall_s=round(wall, 4),
                    vram_peak_mib=max((s["mem"] for s in gs), default=None),
                    gpu_util=stat_summary([s["util"] for s in gs]),
                    gpu_util_decode=stat_summary([s["util"] for s in gs_dec]),
                    power_w=stat_summary([s["power"] for s in gs]),
                    power_w_decode=stat_summary([s["power"] for s in gs_dec]),
                    energy_j=round(e_tot, 1) if e_tot is not None else None,
                    j_per_gen_token=round(e_tot / n_gen, 3) if e_tot and n_gen else None,
                    j_per_token_decode=round(e_dec / max(1, n_gen - 1), 3) if e_dec and n_gen else None,
                    sm_clock=stat_summary([s["sm"] for s in gs]), pcie_gen=stat_summary([s["gen"] for s in gs]),
                    pcie_rx_mbs=stat_summary([d["rx"] for d in dms]), pcie_tx_mbs=stat_summary([d["tx"] for d in dms]),
                    dmon_samples=len(dms), gpu_samples=len(gs),
                    rss_peak_kb=max((r.get("VmRSS", 0) for r in rss), default=None),
                    rss_anon_peak_kb=max((r.get("RssAnon", 0) for r in rss), default=None),
                    rss_file_peak_kb=max((r.get("RssFile", 0) for r in rss), default=None),
                    rss_shmem_peak_kb=max((r.get("RssShmem", 0) for r in rss), default=None),
                    vmhwm_kb=max((r.get("VmHWM", 0) for r in rss), default=None),
                    cpu_s=round(cpu_s, 3), cpu_cores_used=round(cpu_s / wall, 2),
                    cpu_util_pct_of_container=round(100 * cpu_s / wall / ncpu, 1),
                    system_cpu_busy_pct=round(100 * sys_busy, 1),
                    majflt_proc=st1["majflt"] - st0["majflt"],
                    pgmajfault_sys=vm1["pgmajfault"] - vm0["pgmajfault"],
                    pgpgin_kb_sys=vm1["pgpgin"] - vm0["pgpgin"],
                    proc_read_mb=round((io1.get("read_bytes", 0) - io0.get("read_bytes", 0)) / 1e6, 2),
                    disk_read_mb=round((dk1.get("sectors_read", 0) - dk0.get("sectors_read", 0)) * 512 / 1e6, 2),
                    disk_reads=dk1.get("reads", 0) - dk0.get("reads", 0), disk_dev=dk0.get("dev"),
                    residency_after_evict=res_evicted, residency_before=res_before, residency_after=res_after,
                    evict_out=ev, restart=restart_info,
                    loadavg_1m_before=round(load1, 2), foreign_wait_s=waited, foreign_seen=seen,
                    output_sha=hashlib.sha256(out_text.encode()).hexdigest()[:16], output_head=out_text[:120],
                    gap_ms=stat_summary(gaps),
                    cmdline=cmdline, commit=commit, model_files=model_files,
                    n_predict=a.n_predict, sampling="temperature=0 seed=42 ignore_eos cache_prompt=false",
                )
                with open(os.path.join(a.outdir, f"{a.exp}.jsonl"), "a") as fh: fh.write(json.dumps(rec) + "\n")
                with open(os.path.join(a.outdir, f"{a.exp}-tokens.jsonl"), "a") as fh:
                    fh.write(json.dumps(dict(exp=a.exp, label=a.label, prompt=pname, run=run,
                                             ttft_ms=round(ttft * 1000, 2) if ttft else None, gaps_ms=gaps)) + "\n")
                log(f"{pname} run{run}: pt={rec['prompt_tokens']} ttft={rec['ttft_s']}s prefill={rec['prefill_tps']} "
                    f"decode={rec['decode_tps']} vram={rec['vram_peak_mib']} rss={rec['rss_peak_kb']} "
                    f"majflt={rec['majflt_proc']} disk={rec['disk_read_mb']}MB J/tok={rec['j_per_gen_token']} "
                    f"res={ {k.split('/')[-1]: v.get('pct') for k, v in res_before.items()} }")
    except Exception as e:
        log(f"!! run error: {e!r}")
        with open(os.path.join(a.outdir, f"{a.exp}.jsonl"), "a") as fh:
            fh.write(json.dumps(dict(exp=a.exp, label=a.label, status="error", error=repr(e), cmdline=cmdline)) + "\n")
    finally:
        stop_server(); gq.stop(); dm.stop()
        log(f"== {tag} done")


if __name__ == "__main__":
    main()
