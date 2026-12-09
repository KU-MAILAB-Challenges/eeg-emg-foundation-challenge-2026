"""Gate specs of the sprint 11/20 packages (agent P; scripts/build_sprint_pkg.py): the same jobs as the wgkh1s gates (scripts/wgk_seed_specs.py), per package
  short  C5 short official-image CPU docker (2 streams, 2 runs)              rnd   C2 round k0 p1 with logged inputs (package code on the round folder)
  14     14 public sessions, shipped config (C5 score sanity, C6 timers)    off14 C4 gate off + base head config (= wgkh1s; compare with H1S14)
  pre    C5 pre-flight (our env, GPU)                                       logic C2 round logic (after rnd): scripts/sprint_pkg_logic.py --rlg <p2|fast> --t1 dbp
Specs -> queue/specs/sprint_pkg/<key>_<kind>.json (one file per submit).   python scripts/sprint_pkg_specs.py --which rlgf|rlg|rlgw144 [--prio N] [--prefix spk3]"""
import argparse, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; PK = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages')); RUNS = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/sprint_pkg/runs')); OUT = ROOT / "queue/specs/sprint_pkg"
NAMES = {"rlg": ("wgkh1s_rlg_dbp_jm", "p1", "P1", "p2"), "rlgf": ("wgkh1s_rlgf_dbp_jm", "p2", "P2", "fast"),
         "rlgw144": ("wgkh1s_rlg_dbp_w144_jm", "p3", "R2", "p2")}   # R2 = P1 + WinPrior2 W 144 (C2 logic replays WP2_144; off_a10 keeps W 36 -> C4 vs H1S14)
WP2_W = {"rlgw144": 144}   # default 36
# mem_gb (16:10 rev 2): measured host peaks of the same jobs for wgkh1s / wgk1g (queue/done host_peak_gb): d1_check child 3.9-4.7 GB, pre-flight 3.7-4.5, logic 3.0;
# the docker job's container memory is not in host_peak (0.03) -> 10 GB kept as an upper bound.
GPU = dict(gpu=True, gpu_mem_gb=8.0, cpu_workers=0, omp_threads=1, mem_gb=6.0, cpu_procs=1, mem_key="k0g_gpu")
CPU = dict(gpu=False, gpu_mem_gb=0.0, cpu_workers=0, omp_threads=1, micro_batch=None, effective_batch=None, min_micro_batch=1, bn_model=False, batch_key=None)
CFG = {"buf": "auth16", "seed": "r5a2", "lf": 0.5, "blocks": [["gsgtop4", 0.75], ["sgw43", 0.125]], "wp2": [36, 0.5], "rh2": 0.5}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--which", required=True, choices=sorted(NAMES)); ap.add_argument("--prio", type=int, default=13); ap.add_argument("--prefix", default="spk2"); a = ap.parse_args()
    name, key, T, rl = NAMES[a.which]; pk = PK / name / name; C = PK / name / "check"; R = RUNS / key; OUT.mkdir(parents=True, exist_ok=True)
    child = lambda pkg, tag, out, rnd=False, log=False: ["python", "-B", "-W", "ignore", "scripts/d1_check.py", "child", "--pkg", str(pkg), "--tag", tag] + \
        (["--round", "p1", "--k", "0"] if rnd else []) + (["--log-inputs"] if log else []) + ["--out", str(out)]
    J = {"short": (["env", "SHORT_STREAMS=2", "bash", "scripts/k0g_platform_like_short.sh", str(PK / name / f"PROTEUS_{name}.zip"), "2"],
                   dict(CPU, mem_gb=10.0, cpu_procs=2, mem_key="k0g_plc"), "C5 SHORT official-image CPU docker (2 streams, 2 runs)"),
         "rnd": (child(C / "round_k0_p1", f"{T}R", R / "rnd", True, True), GPU, "C2 round inputs for the logic test + C6 timers"),
         "14": (child(pk, f"{T}14", R / "s14"), GPU, "C5 score sanity on 14 public sessions (shipped config) + C6 timers"),
         "off14": (child(C / "off_a10", f"{T}OFF", R / "off14"), GPU, "C4 gate off + base head config == wgkh1s (H1S14), 14 sessions"),
         "pre": (["env", "PYTHONDONTWRITEBYTECODE=1", "bash", "scripts/check_submission.sh", str(pk)], dict(GPU, mem_gb=6.0), "C5 pre-flight (our env, GPU)"),
         "logic": (["python", "-B", "scripts/sprint_pkg_logic.py", "--run", str(R / "rnd"), "--tag", f"{T}R", "--pkg", str(C / "round_k0_p1"), "--out", str(R),
                    "--cfg", json.dumps(dict(CFG, wp2=[WP2_W.get(a.which, 36), 0.5])), "--rlg", rl, "--t1", "dbp"], dict(CPU, mem_gb=5.0, cpu_procs=1, mem_key="d1v2_logic"), "C2 round logic: package inputs into the scored replay code")}
    for k, (cmd, res, chk) in J.items():
        s = dict(name=f"{a.prefix}_{key}_{k}", priority=a.prio, cmd=cmd, config=dict(experiment="sprint 11/20 sealed-candidate package gates (agent P)", package=name, check=chk, script_rev=1), resource=res)
        (OUT / f"{a.prefix}_{key}_{k}.json").write_text(json.dumps(s, indent=1)); print(OUT.relative_to(ROOT) / f"{a.prefix}_{key}_{k}.json", " ".join(cmd)[-120:])


if __name__ == "__main__":
    main()
