"""Final-stage training (2026-10-26): every member of the best model (fxallx16 + TTA v2a) re-trained on ALL public PROTEUS
data (10 participants, all 14 sessions), with exactly the functions, recipes and seeds (seed set k = 0) used on the
leaderboard rounds. Only the training set changes: a pseudo-round "all" (no held-out participant, every session).
Outputs use the round name "all": results/fx_cache/<tag>_proteus_k0_all.pt, results/xform/cache/<v>_k0_all.pt and
xc_<v>_all.pkl, so the packer (final_pack.py) reads them like any round.

Steps (stage 1 has no dependency; stage 2 needs fx (+ fxb, fxc, fxseg) of stage 1):
  stage 1: fx fxb fxc fxd fxe fxseg fxseg2 xc
  stage 2: fxs fxpA fxW1 fxW2 fxW3 fxw xf:<v> (12 transform members)
  v4 (2026-11-09): rie = the Riemannian member groups of xmix.py (FX sets x3, spec2d x3, dgcnn x2, focal x2, ts/icoh)
  python final_train.py --steps fx,fxb          (one process per GPU; claims make concurrent processes safe)
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import bbcore as B, fx, tech, xform, dg
C = B.C
K = 0
RND = {"round": "all", "U": [], "partition": 0}                       # --round all | wu (set in __main__)
_round_sets = C.round_sets
WARMUP_TEST = ("P04", "P09")                                         # official split == "test" = the Codabench warm-up test participants


def round_sets_all(M, rnd):
    """pseudo-rounds: 'all' = every window of every public session is training data (final stage);
    'wu' = every session of the 8 participants that are NOT warm-up test participants (official split train + val)."""
    if rnd.get("round") == "all": return np.arange(len(M)), np.arange(0), np.full(len(M), "L")
    if rnd.get("round") == "wu":
        tr = np.flatnonzero(~M.subject.isin(WARMUP_TEST).values)
        assert set(M.subject.values[M.split.values == "test"]) == set(WARMUP_TEST), "official test split changed"
        assert not set(M.subject.values[tr]) & set(WARMUP_TEST), "warm-up test participant in the training set"
        return tr, np.arange(0), np.full(len(M), "L")
    return _round_sets(M, rnd)


C.round_sets = round_sets_all                                         # fx / tech / xform call C.round_sets at run time

FX_STEPS = {                                                         # tag: (function, seed_off, FX_SET, teacher tags) — as on the rounds
    "fx": ("train", 0, "", None), "fxb": ("train", 50000, "", None), "fxc": ("train", 70000, "c", None),
    "fxd": ("train", 110000, "d", None), "fxe": ("train", 130000, "", None),
    "fxseg": ("seg", 190000, "", None), "fxseg2": ("seg", 230000, "", None),
    "fxs": ("student", 90000, "", ["fx", "fxb", "fxc"]), "fxpA": ("pstudent", 250000, "", ["fx", "fxb", "fxc"]),
}
WSETS = {"fxW1": 0, "fxW2": 1000, "fxW3": 2000}


def xf_train(v, data, device, log):
    X, M, ch = data; tr, _, _ = C.round_sets(M, RND); base, _, sx = v.partition("-s"); out = xform.NETCACHE / f"{v}_k{K}_{RND['round']}.pt"
    if out.exists(): return
    t0 = time.time(); Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); Xt = torch.as_tensor(Xa, device=device)
    pt_all = tech.teacher_probs("fx", K, RND, X, ch, Xt, device); del Xt; torch.cuda.empty_cache()
    net = tech.train(dict(model=base), Xa, M.y.values[tr].astype(np.int64), M.sess.values[tr], pt_all, 17000 + 100 * K + 1000 * int(sx or 0), device, ch)
    xform.NETCACHE.mkdir(parents=True, exist_ok=True); torch.save({kk: vv.cpu() for kk, vv in net.state_dict().items()}, out)
    log(f"xf {v} {RND['round']} in {time.time() - t0:.0f}s")


def xc_train(v, data, log):
    """classical member fit, identical to xform.classical_one's fitting part (C by grouped CV over participants)."""
    import pickle
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    X, M, ch = data; name, ss = v.replace("_ss", ""), v.endswith("_ss"); mf = xform.NETCACHE / f"xc_{v}_{RND['round']}.pkl"
    if mf.exists(): return
    t0 = time.time(); tr, _, _ = C.round_sets(M, RND); Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); Xa = Xa.astype(np.float64)
    y = M.y.values[tr]; ctx = {"csp": xform.csp_filters(Xa, y)} if name == "fbcsp" else {}
    Ftr = xform.chunked(lambda Z: xform.feat_classical(name, Z, ctx), Xa); mu0, sd0 = Ftr.mean(0), Ftr.std(0) + 1e-6; sess = M.sess.values[tr]
    if ss:
        for s_ in np.unique(sess):
            i = sess == s_; Ftr[i] = (Ftr[i] - Ftr[i].mean(0)) / (Ftr[i].std(0) + 1e-6)
    else: Ftr = (Ftr - mu0) / sd0
    grp = M.subject.values[tr]; best = (-1, None)
    for Cc in (1e-3, 1e-2, 1e-1, 1.0):
        sc = []
        for a_, b_ in GroupKFold(3).split(Ftr, y, grp):
            p = LogisticRegression(C=Cc, max_iter=3000, class_weight="balanced").fit(Ftr[a_], y[a_]).predict(Ftr[b_])
            sc.append(np.mean([(p[y[b_] == c] == c).mean() for c in np.unique(y[b_])]))
        if np.mean(sc) > best[0]: best = (np.mean(sc), Cc)
    clf = LogisticRegression(C=best[1], max_iter=3000, class_weight="balanced").fit(Ftr, y)
    xform.NETCACHE.mkdir(parents=True, exist_ok=True); mf.write_bytes(pickle.dumps(dict(name=name, ss=ss, ctx=ctx, mu0=mu0, sd0=sd0, clf=clf)))
    log(f"xc {v} {RND['round']} C={best[1]} in {time.time() - t0:.0f}s")


def run_step(s, data, device, log):
    X, M, ch = data
    if s in FX_STEPS:
        fn, off, fset, teachers = FX_STEPS[s]; os.environ["FX_SET"] = fset; d = {"proteus": data}
        if fn == "train": fx.train_only("proteus", K, RND, d, device, log, s, off)
        elif fn == "seg": fx.train_seg("proteus", K, RND, d, device, log, s, off)
        elif fn == "student": fx.student_only("proteus", K, RND, d, device, log, s, off, teachers)
        elif fn == "pstudent": fx.priv_student("proteus", K, RND, d, device, log, s, off, teachers, (0, 240))
        os.environ["FX_SET"] = ""
    elif s in WSETS: tech.train_wset(K, RND, data, device, log, s, WSETS[s])                      # student wide2+halfmask+kdA
    elif s == "fxw": tech.cache_members("wide+halfmask+kdA", K, RND, data, device, log, "fxw", 3)
    elif s.startswith("xf:"): xf_train(s[3:], data, device, log)
    elif s == "xc":
        for v in xform.XC4: xc_train(v, data, log)
    elif s == "rie":                                                   # v4: every Riemannian group (xmix.build, same recipes / seeds)
        import xmix; xmix.build(K, RND, data, device, log)              # -> results/xform/cache_rie/k0_<round>/; needs stage-1 fx (teachers)
    else: raise KeyError(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", required=True); ap.add_argument("--worker", default="0")
    ap.add_argument("--round", default="all", choices=["all", "wu"]); a = ap.parse_args(); RND["round"] = a.round
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID": raise SystemExit("set CUDA_DEVICE_ORDER=PCI_BUS_ID")
    data = B.load("proteus"); logf = open(dg.LOGS / f"final_train_{a.worker}.log", "a")
    log = lambda m: (logf.write(time.strftime("%H:%M:%S ") + m + "\n"), logf.flush(), print(m, flush=True))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for s in a.steps.split(","):
        try: t0 = time.time(); run_step(s, data, dev, log); log(f"step {s} done ({time.time() - t0:.0f}s)")
        except Exception:
            import traceback; log(f"ERROR step {s}\n" + traceback.format_exc())
