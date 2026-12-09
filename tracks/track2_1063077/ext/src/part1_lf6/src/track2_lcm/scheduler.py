"""Queue-directory GPU scheduler — extension of the track2_lcm controller (control.py).

Reuses the controller's atomic publication (atomic.py), its verified-idle GPU snapshot idea and its
owned-worker recovery, but takes jobs from a queue directory instead of a frozen registry.

Layout (all relative to repo ROOT)
  queue/pending/<name>.json   job specs waiting (atomic submit via `scheduler submit`)
  queue/running/<name>.json   adopted specs + runtime fields (pid, gpu, attempt, micro_batch)
  queue/done/<name>.json      finished OK (or SKIPPED_DUPLICATE)
  queue/failed/<name>.json    FAILED / CANCELLED after retries
  queue/cancel/<name>         touch to cancel a pending or running job (only our own child is signalled)
  queue/batch_cache.json      batch_key -> last successful micro batch
  queue/STATUS.md             human-readable state (rewritten every poll)
  results/scheduler/completed.json          config_hash -> output dir (skip rule)
  results/scheduler/logs/<name>/attempt_N.log
  results/jobs/<name>__<hash8>/             T2_OUTPUT_DIR handed to the job

Job spec (JSON):
  {"name": str, "cmd": [..], "config": {...}, "priority": int,
   "resource": {"gpu": bool, "gpu_mem_gb": float, "cpu_workers": int, "omp_threads": int,
                "micro_batch": int, "effective_batch": int, "min_micro_batch": int, "bn_model": bool,
                "batch_key": str}}
  "python" as cmd[0] is replaced by the project interpreter. The job receives env:
  CUDA_VISIBLE_DEVICES, OMP/MKL/OPENBLAS_NUM_THREADS, T2_JOB_NAME, T2_CONFIG_HASH, T2_OUTPUT_DIR, T2_MICRO_BATCH,
  T2_EFFECTIVE_BATCH, T2_NUM_WORKERS, T2_ATTEMPT. A job signals OOM by exit code 75 or by printing a CUDA OOM
  message; the scheduler halves T2_MICRO_BATCH (effective batch unchanged -> gradient accumulation) and requeues.

Rules: never touch processes we did not launch; prefer fully empty GPUs, else free VRAM >= need + 2 GB; sum of
(omp_threads + cpu_workers) over running jobs <= 48; completed config hashes are skipped; 2 retries then FAILED.
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, shutil, signal, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
from .atomic import atomic_json, atomic_text, lock
from .contracts import ROOT

PYTHON = __import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'conda_envs/eeg_challenge_track2_nb04/bin/python')
QUEUE = ROOT / "queue"
STATES = ("pending", "running", "done", "failed", "cancel")
SCHED = ROOT / "results/scheduler"
JOBS = ROOT / "results/jobs"
# 2026-10-16 throughput tuning (user): our jobs are small (≈ 1 CPU core, < 1 GB VRAM each) on a shared 8×3090 / 64-core box
# where another user holds ≈ 4 GB and ≈ 12 cores; the limiter was the 8-job cap and the 30-s poll on 1–2-min jobs.
DEFAULTS = dict(poll_seconds=10, cpu_core_cap=56, max_gpu_jobs=16, max_own_jobs_per_gpu=3, headroom_gb=2.0,
                empty_gpu_used_mib=600, max_attempts=3, max_oom_retries=4, per_job_omp_cap=8, per_job_worker_cap=8,
                launch_reserve_seconds=180)
OOM_PATTERNS = re.compile(r"CUDA out of memory|OutOfMemoryError|cudaErrorMemoryAllocation|CUBLAS_STATUS_ALLOC_FAILED", re.I)
EXIT_OOM = 75


def now():
    return datetime.now(timezone.utc).isoformat()


def config_hash(spec: dict) -> str:
    cmd = [PYTHON if c == "python" else c for c in spec["cmd"]]
    payload = dict(cmd=cmd, config=spec.get("config", {}), effective_batch=spec.get("resource", {}).get("effective_batch"))
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_spec(spec: dict, settings=None) -> dict:
    s = dict(DEFAULTS, **(settings or {}))
    if not isinstance(spec.get("name"), str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", spec["name"]):
        raise ValueError("spec.name must match [A-Za-z0-9._-]{1,120}")
    if not isinstance(spec.get("cmd"), list) or not spec["cmd"] or not all(isinstance(c, str) for c in spec["cmd"]):
        raise ValueError("spec.cmd must be a non-empty list of strings")
    r = dict(gpu=True, gpu_mem_gb=6.0, cpu_workers=4, omp_threads=4, micro_batch=None, effective_batch=None,
             min_micro_batch=1, bn_model=False, batch_key=None)
    r.update(spec.get("resource", {}))
    r["omp_threads"] = int(min(max(int(r["omp_threads"]), 1), s["per_job_omp_cap"]))
    r["cpu_workers"] = int(min(max(int(r["cpu_workers"]), 0), s["per_job_worker_cap"]))
    r["gpu_mem_gb"] = float(r["gpu_mem_gb"])
    if r["micro_batch"] is not None:
        r["micro_batch"] = int(r["micro_batch"])
        r["effective_batch"] = int(r["effective_batch"] or r["micro_batch"])
        if r["micro_batch"] > r["effective_batch"]:
            raise ValueError("micro_batch cannot exceed effective_batch")
    spec = dict(spec, resource=r, priority=int(spec.get("priority", 0)), config=spec.get("config", {}))
    spec["config_hash"] = config_hash(spec)
    return spec


# ----------------------------------------------------------------------------- GPU / process snapshots
def gpu_snapshot():
    """List of dicts: index, uuid, used_mib, free_mib, total_mib, util, n_procs. Empty list if nvidia-smi fails."""
    try:
        rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.free,memory.total,utilization.gpu",
                                        "--format=csv,noheader,nounits"], text=True, timeout=20).splitlines()
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
                                       text=True, timeout=20).splitlines()
    except Exception:
        return []
    procs = {}
    for a in apps:
        parts = [p.strip() for p in a.split(",")]
        if len(parts) >= 2 and parts[0]:
            procs.setdefault(parts[0], []).append(int(parts[1]) if parts[1].isdigit() else -1)
    out = []
    for r in rows:
        p = [x.strip() for x in r.split(",")]
        if len(p) < 6:
            continue
        out.append(dict(index=int(p[0]), uuid=p[1], used_mib=float(p[2]), free_mib=float(p[3]), total_mib=float(p[4]),
                        util=float(p[5]), pids=procs.get(p[1], [])))
    return out


def stable_snapshot(delay=1.0):
    a = gpu_snapshot()
    if not a:
        return []
    time.sleep(delay)
    b = {g["uuid"]: g for g in gpu_snapshot()}
    merged = []
    for g in a:
        h = b.get(g["uuid"])
        if h is None:
            continue
        merged.append(dict(g, used_mib=max(g["used_mib"], h["used_mib"]), free_mib=min(g["free_mib"], h["free_mib"]),
                           util=max(g["util"], h["util"]), pids=sorted(set(g["pids"]) | set(h["pids"]))))
    return merged


def choose_gpu(snapshot, need_gb, running, settings, now_ts=None):
    """Pick a GPU uuid for a job needing ``need_gb``; None if nothing qualifies.

    Preference: fully empty GPU (no compute process, little memory used); else the GPU with the largest effective
    free memory where effective free = free - memory reserved by our own recently launched jobs that may not have
    allocated yet, and effective free >= need + headroom. Own-job count per GPU is capped.
    """
    now_ts = time.time() if now_ts is None else now_ts
    own = {}
    reserved = {}
    for r in running:
        if r.get("gpu_uuid"):
            own[r["gpu_uuid"]] = own.get(r["gpu_uuid"], 0) + 1
            if now_ts - r.get("started_ts", 0) < settings["launch_reserve_seconds"] and r.get("pid") not in _pids_on(snapshot, r["gpu_uuid"]):
                reserved[r["gpu_uuid"]] = reserved.get(r["gpu_uuid"], 0) + r["resource"]["gpu_mem_gb"] * 1024
    need_mib = (need_gb + settings["headroom_gb"]) * 1024
    empties, partial = [], []
    for g in snapshot:
        if own.get(g["uuid"], 0) >= settings["max_own_jobs_per_gpu"]:
            continue
        eff_free = g["free_mib"] - reserved.get(g["uuid"], 0)
        if not g["pids"] and g["used_mib"] <= settings["empty_gpu_used_mib"] and own.get(g["uuid"], 0) == 0 and eff_free >= need_mib:
            empties.append(g)
        elif eff_free >= need_mib:
            partial.append((eff_free, -g["util"], g))
    if empties:
        return sorted(empties, key=lambda g: g["index"])[0]["uuid"]
    if partial:
        return sorted(partial, key=lambda t: (-t[0], -t[1]))[0][2]["uuid"]
    return None


def _pids_on(snapshot, uuid):
    for g in snapshot:
        if g["uuid"] == uuid:
            return set(g["pids"])
    return set()


def proc_alive(pid):
    try:
        st = Path(f"/proc/{pid}/stat").read_text().split()
        return st[2] != "Z"
    except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError):
        return False


def owned_job_pid(pid, name):
    """True only if ``pid`` is alive, ours, and carries T2_JOB_NAME=<name> in its environment."""
    try:
        p = Path(f"/proc/{pid}")
        if p.stat().st_uid != os.getuid() or not proc_alive(pid):
            return False
        env = p.joinpath("environ").read_bytes().split(b"\0")
        return f"T2_JOB_NAME={name}".encode() in env
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False


# ----------------------------------------------------------------------------- scheduler
class Scheduler:
    def __init__(self, settings=None, snapshot_fn=None, python=PYTHON, root=ROOT):
        self.settings = dict(DEFAULTS, **(settings or {}))
        self.snapshot_fn = snapshot_fn or stable_snapshot
        self.python = python
        self.root = Path(root)
        self.queue = self.root / "queue"
        self.sched = self.root / "results/scheduler"
        self.jobs_dir = self.root / "results/jobs"
        for s in STATES:
            (self.queue / s).mkdir(parents=True, exist_ok=True)
        (self.sched / "logs").mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.children = {}  # name -> Popen
        self.completed = self._load_json(self.sched / "completed.json", {})
        self.batch_cache = self._load_json(self.queue / "batch_cache.json", {})

    # ---- helpers
    @staticmethod
    def _load_json(path, default):
        try:
            return json.loads(Path(path).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return default

    def _specs(self, state):
        out = []
        for f in sorted((self.queue / state).glob("*.json")):
            try:
                out.append(json.loads(f.read_text()))
            except json.JSONDecodeError:
                continue
        return out

    def _move(self, spec, src, dst, **fields):
        spec = dict(spec, **fields)
        atomic_json(self.queue / dst / f"{spec['name']}.json", spec)
        (self.queue / src / f"{spec['name']}.json").unlink(missing_ok=True)
        return spec

    def _write(self, spec, state):
        atomic_json(self.queue / state / f"{spec['name']}.json", spec)

    def _log_path(self, spec):
        d = self.sched / "logs" / spec["name"]
        d.mkdir(parents=True, exist_ok=True)
        return d / f"attempt_{spec.get('attempt', 1):02d}.log"

    def output_dir(self, spec):
        return self.jobs_dir / f"{spec['name']}__{spec['config_hash'][:8]}"

    # ---- lifecycle
    def submit(self, spec):
        spec = validate_spec(spec, self.settings)
        for s in ("pending", "running"):
            if (self.queue / s / f"{spec['name']}.json").exists():
                raise FileExistsError(f"job {spec['name']} already {s}")
        spec.update(submitted_at=now(), attempt=0, oom_retries=0, history=[])
        self._write(spec, "pending")
        return spec

    def adopt_running(self):
        """After a restart: re-attach to our live children, settle finished ones."""
        for spec in self._specs("running"):
            name, pid = spec["name"], spec.get("pid")
            if pid and owned_job_pid(pid, name):
                continue  # still alive; polled via /proc
            self._settle(spec, exit_code=self._read_exit_code(spec))

    def _read_exit_code(self, spec):
        f = self.output_dir(spec) / f"EXIT_CODE.attempt_{spec.get('attempt', 1):02d}"
        try:
            return int(f.read_text().strip())
        except (FileNotFoundError, ValueError):
            return None

    def cancel_requests(self):
        for f in sorted((self.queue / "cancel").iterdir()):
            name = f.name
            pend = self.queue / "pending" / f"{name}.json"
            if pend.exists():
                spec = json.loads(pend.read_text())
                self._move(spec, "pending", "failed", status="CANCELLED", finished_at=now())
            run = self.queue / "running" / f"{name}.json"
            if run.exists():
                spec = json.loads(run.read_text())
                pid = spec.get("pid")
                if pid and owned_job_pid(pid, name):
                    try:
                        os.killpg(os.getpgid(pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                # Record the request even if the process already exited: the settle step then marks CANCELLED
                # instead of retrying.
                spec["cancel_requested_ts"] = time.time()
                self._write(spec, "running")
            f.unlink(missing_ok=True)

    def _cpu_in_use(self, running):
        return sum(r["resource"]["omp_threads"] + r["resource"]["cpu_workers"] for r in running)

    def launch(self, spec, gpu_uuid):
        spec = dict(spec)
        spec["attempt"] = int(spec.get("attempt", 0)) + 1
        r = spec["resource"]
        if r.get("micro_batch") is not None and r.get("batch_key"):
            cached = self.batch_cache.get(r["batch_key"])
            if cached and cached < r["micro_batch"]:
                r = dict(r, micro_batch=int(cached))
                spec["resource"] = r
        out = self.output_dir(spec)
        out.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(PYTHONPATH=str(self.root / "src") + os.pathsep + str(self.root), OMP_NUM_THREADS=str(r["omp_threads"]),
                   MKL_NUM_THREADS=str(r["omp_threads"]), OPENBLAS_NUM_THREADS=str(r["omp_threads"]), MPLCONFIGDIR=str(self.root / ".runtime/matplotlib"),
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", HF_HUB_OFFLINE="1", T2_JOB_NAME=spec["name"],
                   LOKY_MAX_CPU_COUNT=str(max(1, r["omp_threads"] + r["cpu_workers"])), NUMEXPR_NUM_THREADS=str(r["omp_threads"]), T2_CONFIG_HASH=spec["config_hash"],
                   T2_OUTPUT_DIR=str(out), T2_NUM_WORKERS=str(r["cpu_workers"]), T2_ATTEMPT=str(spec["attempt"]),
                   CUDA_VISIBLE_DEVICES=gpu_uuid if gpu_uuid else "")
        if r.get("micro_batch") is not None:
            env["T2_MICRO_BATCH"] = str(r["micro_batch"])
            env["T2_EFFECTIVE_BATCH"] = str(r["effective_batch"])
        cmd = [self.python if c == "python" else c for c in spec["cmd"]]
        exit_file = out / f"EXIT_CODE.attempt_{spec['attempt']:02d}"
        wrapper = ["bash", "-c", 'exec "$@" ; ', "--"]  # placeholder replaced below
        script = 'trap "" HUP; "$@"; code=$?; echo $code > "$T2_EXIT_FILE"; exit $code'
        wrapper = ["bash", "-c", script, "t2job"] + cmd
        env["T2_EXIT_FILE"] = str(exit_file)
        log = self._log_path(spec)
        handle = log.open("a")
        handle.write(f"# {now()} launch attempt {spec['attempt']} gpu={gpu_uuid or 'CPU'} micro_batch={r.get('micro_batch')} cmd={cmd}\n")
        handle.flush()
        proc = subprocess.Popen(wrapper, cwd=spec.get("cwd", str(self.root)), env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        self.children[spec["name"]] = (proc, handle)
        atomic_json(out / "job_spec.json", spec)
        spec.update(status="RUNNING", pid=proc.pid, gpu_uuid=gpu_uuid or "", started_at=now(), started_ts=time.time(), log=str(log.relative_to(self.root)),
                    output_dir=str(out.relative_to(self.root)))
        self._write(spec, "running")
        (self.queue / "pending" / f"{spec['name']}.json").unlink(missing_ok=True)
        print("LAUNCHED", spec["name"], "gpu=", gpu_uuid or "CPU", "attempt", spec["attempt"], flush=True)
        return spec

    def _poll_children(self):
        for spec in self._specs("running"):
            name = spec["name"]
            child = self.children.get(name)
            if child is not None:
                proc, handle = child
                code = proc.poll()
                if code is None:
                    if spec.get("cancel_requested_ts") and time.time() - spec["cancel_requested_ts"] > 30:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    continue
                handle.close()
                del self.children[name]
                self._settle(spec, exit_code=code)
            else:
                pid = spec.get("pid")
                if pid and owned_job_pid(pid, name):
                    continue
                self._settle(spec, exit_code=self._read_exit_code(spec))

    def _tail(self, spec, n=4000):
        try:
            return (self.root / spec["log"]).read_text(errors="replace")[-n:]
        except (KeyError, FileNotFoundError):
            return ""

    def _settle(self, spec, exit_code):
        r = spec["resource"]
        hist = spec.get("history", []) + [dict(attempt=spec.get("attempt"), exit_code=exit_code, gpu=spec.get("gpu_uuid", ""), micro_batch=r.get("micro_batch"), finished_at=now())]
        spec = dict(spec, history=hist, pid=None)
        if spec.get("cancel_requested_ts"):
            self._move(spec, "running", "failed", status="CANCELLED", finished_at=now())
            return
        if exit_code == 0:
            self.completed[spec["config_hash"]] = dict(name=spec["name"], output_dir=spec.get("output_dir"), finished_at=now())
            atomic_json(self.sched / "completed.json", self.completed)
            if r.get("micro_batch") is not None and r.get("batch_key"):
                self.batch_cache[r["batch_key"]] = int(r["micro_batch"])
                atomic_json(self.queue / "batch_cache.json", self.batch_cache)
            self._move(spec, "running", "done", status="DONE", finished_at=now())
            print("DONE", spec["name"], flush=True)
            return
        tail = self._tail(spec)
        oom = exit_code == EXIT_OOM or bool(OOM_PATTERNS.search(tail))
        if oom and spec.get("oom_retries", 0) < self.settings["max_oom_retries"]:
            spec["oom_retries"] = spec.get("oom_retries", 0) + 1
            mb = r.get("micro_batch")
            if mb is not None and (mb // 2) >= max(1, r.get("min_micro_batch", 1)) and not (r.get("bn_model") and mb // 2 < r.get("min_micro_batch", 1)):
                spec["resource"] = dict(r, micro_batch=mb // 2)
                note = f"OOM: micro_batch {mb}->{mb // 2} (effective {r.get('effective_batch')})"
            else:
                spec["resource"] = dict(r, gpu_mem_gb=max(r["gpu_mem_gb"] * 1.5, r["gpu_mem_gb"] + 4))
                note = f"OOM at minimal batch (bn_model={r.get('bn_model')}); waiting for >= {spec['resource']['gpu_mem_gb']:.1f} GB"
            spec["last_error"] = note
            self._move(spec, "running", "pending", status="RETRY_OOM")
            print("RETRY_OOM", spec["name"], note, flush=True)
            return
        if spec.get("attempt", 1) < self.settings["max_attempts"]:
            spec["last_error"] = f"exit {exit_code}; log tail: {tail[-600:]}"
            self._move(spec, "running", "pending", status="RETRY")
            print("RETRY", spec["name"], "exit", exit_code, flush=True)
            return
        spec["last_error"] = f"exit {exit_code}; log tail: {tail[-1500:]}"
        self._move(spec, "running", "failed", status="FAILED", finished_at=now())
        print("FAILED", spec["name"], "exit", exit_code, flush=True)

    def schedule_once(self):
        self.cancel_requests()
        self._poll_children()
        running = self._specs("running")
        pending = sorted(self._specs("pending"), key=lambda s: (-s.get("priority", 0), s.get("submitted_at", "")))
        snapshot = None
        running_hashes = {x["config_hash"] for x in running}
        for spec in pending:
            if spec["config_hash"] in running_hashes and spec.get("status") not in ("RETRY", "RETRY_OOM"):
                continue  # identical job already running: wait, then skip as duplicate
            if spec["config_hash"] in self.completed and spec.get("status") not in ("RETRY", "RETRY_OOM"):
                done = self.completed[spec["config_hash"]]
                self._move(spec, "pending", "done", status="SKIPPED_DUPLICATE", duplicate_of=done, finished_at=now())
                print("SKIPPED_DUPLICATE", spec["name"], "->", done["name"], flush=True)
                continue
            r = spec["resource"]
            if self._cpu_in_use(running) + r["omp_threads"] + r["cpu_workers"] > self.settings["cpu_core_cap"]:
                continue
            gpu_uuid = None
            if r["gpu"]:
                if sum(1 for x in running if x.get("gpu_uuid")) >= self.settings["max_gpu_jobs"]:
                    continue
                if snapshot is None:
                    snapshot = self.snapshot_fn()
                gpu_uuid = choose_gpu(snapshot, r["gpu_mem_gb"], running, self.settings)
                if gpu_uuid is None:
                    continue
            launched = self.launch(spec, gpu_uuid)
            running.append(launched)
            running_hashes.add(launched["config_hash"])
            if r["gpu"]:
                snapshot = self.snapshot_fn()
        if snapshot is None:
            snapshot = self.snapshot_fn()  # idle polling keeps the GPU table in STATUS.md current
        self.publish(running, snapshot)

    def publish(self, running, snapshot):
        pending, done, failed = self._specs("pending"), self._specs("done"), self._specs("failed")
        state = dict(updated_at=now(), scheduler_pid=os.getpid(), settings=self.settings, running=[{k: r.get(k) for k in ("name", "pid", "gpu_uuid", "attempt", "started_at", "resource")} for r in running],
                     counts=dict(pending=len(pending), running=len(running), done=len(done), failed=len(failed)), cpu_in_use=self._cpu_in_use(running),
                     gpus=snapshot or [])
        atomic_json(self.sched / "scheduler_state.json", state)
        lines = [f"# Scheduler status (auto-generated {state['updated_at']}, pid {os.getpid()})", "",
                 f"pending {len(pending)} · running {len(running)} · done {len(done)} · failed {len(failed)} · CPU threads in use {state['cpu_in_use']}/{self.settings['cpu_core_cap']}", "",
                 "| state | job | attempt | gpu | micro_batch | status | note |", "|---|---|---|---|---|---|---|"]
        for st, rows in (("running", running), ("pending", pending), ("failed", failed), ("done", done[-15:])):
            for s in rows:
                lines.append(f"| {st} | {s['name']} | {s.get('attempt', 0)} | {str(s.get('gpu_uuid', ''))[:12]} | {s['resource'].get('micro_batch')} | {s.get('status', '')} | {str(s.get('last_error', ''))[:80].replace(chr(10), ' ')} |")
        if snapshot:
            lines += ["", "| gpu | used MiB | free MiB | util | procs |", "|---|---|---|---|---|"]
            lines += [f"| {g['index']} | {g['used_mib']:.0f} | {g['free_mib']:.0f} | {g['util']:.0f} | {len(g['pids'])} |" for g in snapshot]
        atomic_text(self.queue / "STATUS.md", "\n".join(lines) + "\n")

    def run(self, max_iterations=None):
        self.adopt_running()
        i = 0
        while max_iterations is None or i < max_iterations:
            try:
                self.schedule_once()
            except Exception as err:  # keep the loop alive; record the error
                atomic_json(self.sched / "last_loop_error.json", dict(error=repr(err), time=now()))
                print("LOOP_ERROR", repr(err), flush=True)
            i += 1
            if max_iterations is None or i < max_iterations:
                time.sleep(self.settings["poll_seconds"])


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(prog="track2_lcm.scheduler")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run the scheduler loop (use scripts/sched_launch.sh for tmux)")
    r.add_argument("--poll", type=float, default=None)
    r.add_argument("--iterations", type=int, default=None)
    s = sub.add_parser("submit", help="validate a job spec JSON and place it in queue/pending")
    s.add_argument("spec", nargs="+")
    sub.add_parser("status")
    c = sub.add_parser("cancel")
    c.add_argument("name")
    a = ap.parse_args(argv)
    if a.command == "submit":
        sched = Scheduler()
        for p in a.spec:
            spec = sched.submit(json.loads(Path(p).read_text()))
            print("SUBMITTED", spec["name"], spec["config_hash"][:12])
        return
    if a.command == "status":
        print((QUEUE / "STATUS.md").read_text() if (QUEUE / "STATUS.md").exists() else "no STATUS.md yet")
        return
    if a.command == "cancel":
        (QUEUE / "cancel").mkdir(parents=True, exist_ok=True)
        (QUEUE / "cancel" / a.name).touch()
        print("cancel requested", a.name)
        return
    settings = {}
    if a.poll:
        settings["poll_seconds"] = max(5.0, a.poll)
    SCHED.mkdir(parents=True, exist_ok=True)
    with lock(SCHED / "scheduler.lock", blocking=False):
        Scheduler(settings).run(max_iterations=a.iterations)


if __name__ == "__main__":
    main()
