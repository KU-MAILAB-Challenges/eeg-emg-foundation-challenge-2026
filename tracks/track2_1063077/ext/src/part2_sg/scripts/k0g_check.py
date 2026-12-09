"""Checks C1-C6 of the K0 / K0 + G packages (scripts/build_k0g_package.py; results/tables/k0g_package.md). GPU modes go through the queue
(queue/specs/k0g_pkg/); CPU modes are seconds to minutes, one process.

  fitcmp --a DIR --b DIR             (CPU, C1) two independent fits of scripts/k0g_fit.py: every array of every npz and the config compared bitwise
  unit   --fit DIR                   (CPU, C2 member level / C4 / C6) the package module lcm_sg.SGMembers (from the BUILT package folder --pkg, or
                                     src/track2_lcm/pkg_lcm_sg.py) streamed window by window over the fit's test sessions (B = 1, recording order, 1 thread)
                                     vs the offline member posteriors of the fit (offline_post.npz); session isolation (A then reset then B = B alone; deepcopy +
                                     reset_state clears t / EA sum / running sums); ms per window -> <out>/unit_<tag>.json
  child  --pkg DIR --tag T [--round p1 --k 0]   (GPU) s_r5a2_lf6_check.child2 (official streaming path) with the package's lcm_sg posterior log switched on
                                     -> preds_T.csv, run_T.json, lf_T.npz, sg_T.npz (G posteriors per window, streaming order)
  pair   --pkgs T1=DIR,T2=DIR        (GPU) child for each package back to back in one job (same GPU / host conditions) -> timing_pair.json
  sgcmp  --a DIR --ta T --fit DIR    (CPU, C2) the package run's G posteriors (sg_T.npz) vs the fit's offline posteriors, matched on the window
  dec    --a DIR --ta T --b DIR --tb T [--sess S]   (CPU, C3 / C4) decisions and posteriors of two runs (optionally only session S of run A)"""
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import sys
sys.dont_write_bytecode = True
import argparse, copy, importlib.util, json, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; JMDATA = Path(__import__("os").environ.get("JM", __import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_jm'))) / "results/analysis"


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def fitcmp(a, b, out):
    a, b = Path(a), Path(b); S = dict(a=str(a), b=str(b), files={}); ok = True
    for f in sorted(p.name for p in a.glob("*.npz")):
        za, zb = np.load(a / f, allow_pickle=True), np.load(b / f, allow_pickle=True); r = {}
        for k in za.files:
            eq = bool(np.array_equal(za[k], zb[k])); r[k] = dict(equal=eq, shape=list(za[k].shape)); ok &= eq
            if not eq and za[k].dtype.kind == "f": r[k]["max_abs_diff"] = float(np.abs(za[k].astype(np.float64) - zb[k].astype(np.float64)).max())
        S["files"][f] = r
    ca, cb = json.loads((a / "lcm_sg_config.json").read_text()), json.loads((b / "lcm_sg_config.json").read_text()); S["config_equal"] = ca == cb; ok &= ca == cb
    fa, fb = json.loads((a / "fit.json").read_text()), json.loads((b / "fit.json").read_text())
    S["C_cv_equal"] = all(fa["fits"][m]["C"] == fb["fits"][m]["C"] and fa["fits"][m]["cv"] == fb["fits"][m]["cv"] for m in fa["fits"])
    S["finite"] = {m: dict(train=v["finite_train"], test_stream=v["finite_test_stream"], d=v["d"]) for m, v in fa["fits"].items()}; S["n_test_windows"] = fa["n_test"]
    S["identical"] = bool(ok and S["C_cv_equal"]); Path(out).mkdir(parents=True, exist_ok=True); (Path(out) / "fitcmp.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1))


def unit(fit, pkg, out, tag):
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    fit = Path(fit); src = (Path(pkg) if str(pkg).endswith(".py") else Path(pkg) / "lcm_sg.py") if pkg else ROOT / "src/track2_lcm/pkg_lcm_sg.py"; L = _mod("lcm_sg_unit", src)   # --pkg: folder or a .py module
    cfg = json.loads((fit / "lcm_sg_config.json").read_text()); z = np.load(fit / "offline_post.npz", allow_pickle=True); rows, sess, P0 = z["rows"], z["sess"].astype(str), z["probs"].astype(np.float64)
    X = np.load(JMDATA / "windows_X.npy", mmap_mode="r"); base = L.SGMembers(fit, cfg); P = np.empty_like(P0); ms = []; order = list(pd.unique(sess))
    for s in order:
        mdl = copy.deepcopy(base); mdl.reset_state()
        for i in np.flatnonzero(sess == s):
            x = np.asarray(X[rows[i]], np.float32); t0 = time.perf_counter(); P[i] = mdl.step(x); ms.append(1000 * (time.perf_counter() - t0))
    d = np.abs(P - P0); S = dict(tag=tag, module=str(src), fit=str(fit), n=int(len(rows)), sessions=len(order), max_abs_diff=float(d.max()), windows_any_diff=int((d.max((1, 2)) > 0).sum()),
                                 member_argmax_differing=int((P.argmax(-1) != P0.argmax(-1)).sum()), ms_per_window_median=float(np.median(ms)), ms_per_window_mean=float(np.mean(ms)),
                                 ms_per_window_p90=float(np.percentile(ms, 90)), host_load=os.getloadavg()[0], threads=1)
    # session isolation: A then (deepcopy + reset_state) B == B alone; a model that ran A, reset_state(), then B == B alone; state cleared by reset
    A_, B_ = order[0], order[1]; iA, iB = np.flatnonzero(sess == A_), np.flatnonzero(sess == B_)
    m1 = copy.deepcopy(base); m1.reset_state()
    for i in iA: m1.step(np.asarray(X[rows[i]], np.float32))
    st = dict(t=m1.t, acc_is_none=m1.acc is None, s1_zero=all(not v.any() for v in m1.s1))
    m2 = copy.deepcopy(m1); m2.reset_state(); cleared = dict(t=m2.t, acc_is_none=m2.acc is None, s1_zero=all(not v.any() for v in m2.s1), s2_zero=all(not v.any() for v in m2.s2))
    PB2 = np.stack([m2.step(np.asarray(X[rows[i]], np.float32)) for i in iB]); m1.reset_state(); PB1 = np.stack([m1.step(np.asarray(X[rows[i]], np.float32)) for i in iB])
    S["isolation"] = dict(A=A_, B=B_, state_after_A=st, state_after_deepcopy_reset=cleared, B_after_A_deepcopy_reset_vs_B_alone_max_abs=float(np.abs(PB2 - P[iB]).max()),
                          B_after_A_reset_vs_B_alone_max_abs=float(np.abs(PB1 - P[iB]).max()), original_untouched=dict(t=base.t, acc_is_none=base.acc is None))
    Path(out).mkdir(parents=True, exist_ok=True); (Path(out) / f"unit_{tag}.json").write_text(json.dumps(S, indent=1, default=str)); print(json.dumps(S, indent=1, default=str))


def child(pkg, tag, out, rnd, k):
    pkg = Path(pkg); S = _mod("s_chk", ROOT / "scripts/s_r5a2_lf6_check.py"); sg = None
    if (pkg / "lcm_sg.py").exists():
        sys.path.insert(0, str(pkg)); import lcm_sg as sg            # the package's own module object: the package import below reuses it (sys.modules)
        sg._SG_LOG = []; st0 = sg.SGMembers.step; tsg = []

        def _timed(self, x):                                           # in-package cost of the four members per window (C6), same process / threads as the stream
            t0 = time.perf_counter(); r = st0(self, x); tsg.append(1000 * (time.perf_counter() - t0)); return r
        sg.SGMembers.step = _timed
    S.child2(str(pkg), tag, out, rnd, k)
    if sg is not None:
        cfg = json.loads((pkg / "lcm_sg_config.json").read_text()); np.savez_compressed(Path(out) / f"sg_{tag}.npz", probs=np.stack(sg._SG_LOG), vote=cfg["vote"], members=np.array([m["name"] for m in cfg["members"]]), ms=np.array(tsg))
        import torch
        (Path(out) / f"sgtime_{tag}.json").write_text(json.dumps(dict(n=len(tsg), ms_median=float(np.median(tsg)), ms_mean=float(np.mean(tsg)), ms_p90=float(np.percentile(tsg, 90)), torch_threads=torch.get_num_threads(),
                                                                     omp=os.environ.get("OMP_NUM_THREADS"), host_load=os.getloadavg()[0])))
        print("K0G_SG_LOG", tag, len(sg._SG_LOG), "sg ms median", float(np.median(tsg)), flush=True)


def pair(pkgs, out, rnd, k):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1"); res = []
    runs = [p.split("=", 1) for p in pkgs.split(",")]
    for tag, pkg in runs:
        r = subprocess.run([sys.executable, "-W", "ignore", str(Path(__file__).resolve()), "child", "--pkg", pkg, "--tag", tag, "--out", str(out)] + (["--round", rnd, "--k", str(k)] if rnd else []), env=env, cwd=str(ROOT))
        if r.returncode: raise SystemExit(f"child {tag} failed")
        res.append(json.loads((out / f"run_{tag}.json").read_text()))
    keys = ("tag", "solver", "batched_path", "load_s", "stream_s", "total_s", "ms_per_window", "adapter_ms_per_window", "wall_ms_median", "torch_peak_mb", "host_load_start", "host_load_end", "gpu",
            "other_processes_on_gpu_start", "other_processes_on_gpu_end", "official")
    S = dict(runs=[{q: r.get(q) for q in keys} for r in res], ms_per_window_minus_first=[round(r["ms_per_window"] - res[0]["ms_per_window"], 1) for r in res],
             wall_ms_median_minus_first=[round(r["wall_ms_median"] - res[0]["wall_ms_median"], 1) for r in res])
    (out / "timing_pair.json").write_text(json.dumps(S, indent=1)); print("K0G_PAIR_DONE", json.dumps(S), flush=True)


def sgcmp(a, ta, fit, out):
    T = pd.read_csv(Path(a) / f"preds_{ta}.csv", dtype={"subject": str, "session": str}); G = np.load(Path(a) / f"sg_{ta}.npz")["probs"]; assert len(G) == len(T)
    z = np.load(Path(fit) / "offline_post.npz", allow_pickle=True); P0 = z["probs"].astype(np.float64)
    if "row" in T.columns: key = T.row.values; idx = pd.Series(np.arange(len(z["rows"])), index=z["rows"]).loc[key].values
    else:
        M = pd.read_csv(JMDATA / "windows_meta.csv"); M["sess"] = M.subject + "_s" + M.session.astype(str)
        lut = {(s, int(r), round(float(st), 4)): i for i, (s, r, st) in enumerate(zip(M.sess.values, M.run.values, M.start.values))}
        start = T.onset.values + 1.0 if "start" not in T.columns else T.start.values                     # official onset = cue; window start = cue + 1 s (jm 'start')
        rowk = np.array([lut[(f"{p}_s{s}", int(r), round(float(st), 4))] for p, s, r, st in zip(T.subject, T.session, T.run, start)]); idx = pd.Series(np.arange(len(z["rows"])), index=z["rows"]).loc[rowk].values
    d = np.abs(G - P0[idx]); S = dict(run=f"{a}:{ta}", fit=str(fit), n=int(len(T)), max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()), windows_any_diff=int((d.max((1, 2)) > 0).sum()),
                                      member_argmax_differing=int((G.argmax(-1) != P0[idx].argmax(-1)).sum()), pass_1e6=bool(d.max() <= 1e-6))
    Path(out).mkdir(parents=True, exist_ok=True); (Path(out) / f"sgcmp_{ta}.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1))


def dec(a, ta, b, tb, out, sess=None):
    rd = lambda d, t: pd.read_csv(Path(d) / f"preds_{t}.csv", dtype={"subject": str, "session": str}); A, B = rd(a, ta), rd(b, tb); pc = ["post0", "post1", "post2"]
    if sess: A = A[(A.subject + "_s" + A.session) == sess].reset_index(drop=True); B = B[(B.subject + "_s" + B.session) == sess].reset_index(drop=True)
    assert len(A) == len(B) and (A.onset.values == B.onset.values).all() and (A.subject.values == B.subject.values).all() and (A.truth.values == B.truth.values).all()
    d = A.pred.values != B.pred.values; S = dict(a=f"{a}:{ta}", b=f"{b}:{tb}", session=sess, n=int(len(A)), differing=int(d.sum()), max_abs_posterior_diff=float(np.abs(A[pc].values - B[pc].values).max()))
    fa, fb = Path(a) / f"sg_{ta}.npz", Path(b) / f"sg_{tb}.npz"
    if fa.exists() and fb.exists():
        ga, gb = np.load(fa)["probs"], np.load(fb)["probs"]
        if sess:
            Af = pd.read_csv(Path(a) / f"preds_{ta}.csv", dtype={"subject": str, "session": str}); Bf = pd.read_csv(Path(b) / f"preds_{tb}.csv", dtype={"subject": str, "session": str})
            ga, gb = ga[((Af.subject + "_s" + Af.session) == sess).values], gb[((Bf.subject + "_s" + Bf.session) == sess).values]
        S["sg_max_abs_diff"] = float(np.abs(ga - gb).max())
    Path(out).mkdir(parents=True, exist_ok=True); (Path(out) / f"dec_{ta}_{tb}{'_' + sess if sess else ''}.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--pkg"); ap.add_argument("--pkgs"); ap.add_argument("--tag", default="u"); ap.add_argument("--out", default=os.environ.get("T2_OUTPUT_DIR"))
    ap.add_argument("--round", default=None); ap.add_argument("--k", type=int, default=0); ap.add_argument("--fit"); ap.add_argument("--sess")
    for q in ("a", "b", "ta", "tb"): ap.add_argument(f"--{q}")
    a = ap.parse_args()
    if a.mode == "fitcmp": fitcmp(a.a, a.b, a.out)
    elif a.mode == "unit": unit(a.fit, a.pkg, a.out, a.tag)
    elif a.mode == "child": child(a.pkg, a.tag, a.out, a.round, a.k)
    elif a.mode == "pair": pair(a.pkgs, a.out, a.round, a.k)
    elif a.mode == "sgcmp": sgcmp(a.a, a.ta, a.fit, a.out)
    elif a.mode == "dec": dec(a.a, a.ta, a.b, a.tb, a.out, a.sess)
    else: raise SystemExit(__doc__)
