"""Minimal job queue: runs the commands of a job list, one job per GPU (plus a few CPU jobs), in list order.

    python src/gpu_queue.py configs/jobs_all.txt [--gpus 0,1,2,3,4,5,6,7] [--floor 8000] [--cpu 2] [--retries 2]

Job list, one job per line (blank lines and lines starting with # are ignored):
    <name> | <gpu or cpu> | <files that must exist first, comma separated, or -> | <command>
Paths are relative to $T3_ROOT (the work root; every job runs with that directory as cwd).  `{SRC}` in a command is replaced by $T3_SRC.
A GPU job gets CUDA_VISIBLE_DEVICES=<one free card>; a card is free when no job of this queue runs on it and it has at least
--floor MiB of free memory.  CPU jobs run with CUDA_VISIBLE_DEVICES="".
Output of a job goes to runs/logs/<name>.log; a finished job leaves runs/logs/<name>.ok and is skipped when the queue is started again.
A job that exits with a non-zero code is retried up to --retries times (its log is kept as <name>.fail<k>.log).
Start time, end time, card and exit code of every attempt are appended to runs/logs/queue_times.tsv.
Only one queue may run per work root (runs/logs/queue.lock)."""
import argparse
import os
import shlex
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("jobs")
ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
ap.add_argument("--floor", type=int, default=8000)
ap.add_argument("--cpu", type=int, default=2)
ap.add_argument("--retries", type=int, default=2)
a = ap.parse_args()
ROOT, SRC = os.environ["T3_ROOT"], os.environ["T3_SRC"]
LOGS = os.path.join(ROOT, "runs/logs")
os.makedirs(LOGS, exist_ok=True)
lock = os.path.join(LOGS, "queue.lock")
if os.path.exists(lock):
    pid = open(lock).read().strip()
    if pid.isdigit() and os.path.exists(f"/proc/{pid}"):
        sys.exit(f"another queue is running (pid {pid})")
open(lock, "w").write(str(os.getpid()))

jobs = []
for line in open(a.jobs, encoding="utf-8"):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    name, kind, need, cmd = [x.strip() for x in line.split("|", 3)]
    assert kind in ("gpu", "cpu"), line
    jobs.append({"name": name, "kind": kind, "need": [] if need == "-" else [x.strip() for x in need.split(",")],
                 "cmd": cmd.replace("{SRC}", SRC), "tries": 0, "state": "wait"})
assert len({j["name"] for j in jobs}) == len(jobs), "duplicate job names"
for j in jobs:
    if os.path.exists(os.path.join(LOGS, j["name"] + ".ok")):
        j["state"] = "done"
GPUS = [int(g) for g in a.gpus.split(",")]
running = {}                                       # name → (Popen, card or None, start time, log file handle)


def free_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return {int(l.split(",")[0]): int(l.split(",")[1]) for l in out.strip().splitlines() if l.strip()}


def own_cards():
    """Cards used by jobs that a queue started in this work root, also by an earlier queue (such jobs carry the variable T3_JOB)."""
    out = set()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if os.path.realpath(f"/proc/{pid}/cwd") != os.path.realpath(ROOT):
                continue
            env = open(f"/proc/{pid}/environ", errors="replace").read().split("\0")
            if not any(e.startswith("T3_JOB=") for e in env):
                continue
            g = next((e.split("=", 1)[1] for e in env if e.startswith("CUDA_VISIBLE_DEVICES=")), "")
            if g.isdigit():
                out.add(int(g))
        except OSError:
            continue
    return out


def start(j, card):
    env = dict(os.environ, T3_JOB=j["name"], CUDA_VISIBLE_DEVICES="" if card is None else str(card), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4", HDF5_USE_FILE_LOCKING="FALSE")
    f = open(os.path.join(LOGS, j["name"] + ".log"), "w")
    p = subprocess.Popen(shlex.split(j["cmd"]), cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    running[j["name"]] = (p, card, time.time(), f)
    j["state"], j["tries"] = "run", j["tries"] + 1
    print(f"[queue] {time.strftime('%H:%M:%S')} start {j['name']} on {'cpu' if card is None else 'gpu ' + str(card)} (attempt {j['tries']})", flush=True)


while True:
    for j in jobs:                                 # reap
        if j["state"] != "run":
            continue
        p, card, t0, f = running[j["name"]]
        code = p.poll()
        if code is None:
            continue
        f.close()
        del running[j["name"]]
        with open(os.path.join(LOGS, "queue_times.tsv"), "a") as t:
            t.write(f"{j['name']}\t{'cpu' if card is None else card}\t{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0))}\t"
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{time.time() - t0:.0f}\t{code}\n")
        if code == 0:
            open(os.path.join(LOGS, j["name"] + ".ok"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
            j["state"] = "done"
        else:
            os.replace(os.path.join(LOGS, j["name"] + ".log"), os.path.join(LOGS, f"{j['name']}.fail{j['tries']}.log"))
            j["state"] = "wait" if j["tries"] <= a.retries else "failed"
        print(f"[queue] {time.strftime('%H:%M:%S')} end   {j['name']} · exit {code} · {time.time() - t0:.0f} s · {j['state']}", flush=True)
    busy = {c for _, c, _, _ in running.values() if c is not None} | own_cards()
    ncpu = sum(1 for _, c, _, _ in running.values() if c is None)
    free = None
    for j in jobs:                                 # launch, in list order
        if j["state"] != "wait" or not all(os.path.exists(os.path.join(ROOT, n)) for n in j["need"]):
            continue
        if j["kind"] == "cpu":
            if ncpu < a.cpu:
                start(j, None)
                ncpu += 1
            continue
        if free is None:
            free = free_mib()
        card = next((g for g in GPUS if g not in busy and free.get(g, 0) >= a.floor), None)
        if card is None:
            continue
        start(j, card)
        busy.add(card)
        time.sleep(20)                             # let the job allocate its memory before the next card is judged
        free = None
    if not running and not any(j["state"] == "wait" and all(os.path.exists(os.path.join(ROOT, n)) for n in j["need"]) for j in jobs):
        break
    time.sleep(5)
left = [j["name"] for j in jobs if j["state"] != "done"]
print(f"[queue] {time.strftime('%H:%M:%S')} finished · done {sum(j['state'] == 'done' for j in jobs)}/{len(jobs)}"
      + (f" · not done: {left}" if left else ""), flush=True)
os.remove(lock)
sys.exit(1 if left else 0)
