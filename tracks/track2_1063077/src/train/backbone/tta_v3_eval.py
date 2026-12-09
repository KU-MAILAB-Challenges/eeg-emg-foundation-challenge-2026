"""tta_v3 evaluation: tta_core / tta_ops / tta_ops2 pipelines on a ROUND SUBSET of the feature dumps, paired against v2a, with a
per-job result cache (results/xform/tta_v3/jobs_<ds>.csv) and per-job auxiliary statistics from the streamed TRAINING dumps
(results/xform/tta_v3/cache/aux_<ds>_k<k>_<round>.npz: per-member temperature / vector-scaling bias, per-head raw-feature mean / sd).

  python tta_v3_eval.py --ds both --split dev --specs v2a,v2a_B30 [--ref v2a] [--workers 16] [--force]
  python tta_v3_eval.py --ds both --split dev --specs '{"name": [["T3A", {"label": "ens"}], ["Ens", {}]]}'   (or --specs @file.json)

Differences to tta_v2_eval: info gets `temp`, `temp_oracle` (fitted on the TEST dump with labels; diagnostics only), `vbias`, `tstat`,
`Wb`, `names`; the per-window Z dict also carries the RAW head-input feature under ("raw", i). --split test refuses to run unless
results/xform/tta_v3/PREREG.md exists."""
import argparse, glob, json, os, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import tta_core as T, tta_eval as E, tta_v2_eval as V
import tta_ops2  # noqa: F401

OUT = ROOT / "results" / "xform" / "tta_v3"; CACHE = OUT / "cache"
TGRID = np.exp(np.linspace(np.log(0.3), np.log(5.0), 61))


def fit_T(P, y):
    L = np.log(np.maximum(P, 1e-12)); best = (np.inf, 1.0)
    for t in TGRID:
        q = T.softmax(L / t); nll = -np.log(np.maximum(q[np.arange(len(y)), y], 1e-12)).mean()
        if nll < best[0]: best = (nll, t)
    return best[1]


def fit_vec(P, y, T0):
    """vector scaling: minimise NLL over (log T, b1, b2) (b0 = 0), starting from the grid temperature."""
    L = np.log(np.maximum(P, 1e-12)); idx = np.arange(len(y))

    def nll(x):
        b = np.array([0.0, x[1], x[2]]); q = T.softmax((L + b) / np.exp(x[0])); return -np.log(np.maximum(q[idx, y], 1e-12)).mean()
    r = minimize(nll, np.array([np.log(T0), 0.0, 0.0]), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-6, maxiter=400))
    b = np.array([0.0, r.x[1], r.x[2]]); return float(np.exp(r.x[0])), b - b.mean()


def aux(f, ds):
    """auxiliary statistics for one dump (cached)."""
    k, r = re.search(r"k(\d)_(\w+)\.npz$", f).groups(); p = CACHE / f"aux_{ds}_k{k}_{r}.npz"
    if p.exists(): return dict(np.load(p))
    M = E.meta(ds); z = np.load(f); ft = Path(f).parent / f"train_k{k}_{r}.npz"; zt = np.load(ft)
    y = M.y.values[z["rows"]].astype(int); yt = M.y.values[zt["rows"]].astype(int); hid = z["head_ids"].tolist(); Mn = len(z["names"])
    out = {}
    temp = np.ones(Mn); temp_o = np.ones(Mn); vb = np.zeros((Mn, 3))
    for i in range(Mn):
        Pt = zt["probs"][:, i, 0].astype(np.float64); P = z["probs"][:, i, 0].astype(np.float64)
        temp[i] = fit_T(Pt, yt); temp_o[i] = fit_T(P, y); tv, b = fit_vec(Pt, yt, temp[i]); vb[i] = b; temp[i] = temp[i]      # keep grid T; bias from the joint fit
        out[f"tvec_{i}"] = np.array([tv])
    out.update(temp=temp, temp_oracle=temp_o, vbias=vb)
    for i in hid:
        F = zt[f"feat_{i}"].astype(np.float64); out[f"mu_{i}"] = F.mean(0); out[f"sd_{i}"] = F.std(0) + 1e-6
    CACHE.mkdir(parents=True, exist_ok=True); tmp = p.with_name(f"{p.stem}.{os.getpid()}.tmp.npz"); np.savez(tmp, **out)
    try: tmp.replace(p)                                                     # several workers may build the same job's aux concurrently
    except FileNotFoundError: pass
    return out


def load_info2(z, a):
    info = T.load_info(z); hid = z["head_ids"].tolist(); info["names"] = z["names"].astype(str)
    info["temp"] = {i: float(a["temp"][i]) for i in range(len(a["temp"]))}; info["temp_oracle"] = {i: float(a["temp_oracle"][i]) for i in range(len(a["temp"]))}
    info["vbias"] = {i: a["vbias"][i].astype(np.float64) for i in range(len(a["temp"]))}
    info["tstat"] = {i: (a[f"mu_{i}"].astype(np.float64), a[f"sd_{i}"].astype(np.float64)) for i in hid if f"mu_{i}" in a}
    info["Wb"] = {i: (z[f"W_{i}"].astype(np.float64), z[f"b_{i}"].astype(np.float64)) for i in hid}
    return info


def run_job2(f, spec, meta, ds):
    import tta_ops2  # noqa: F401  (register the operators inside joblib workers, where this module's imports did not run)
    z = np.load(f); a = aux(f, ds); info = load_info2(z, a); hid = z["head_ids"].tolist(); P = z["probs"][:, :, 0].astype(np.float64); rows = z["rows"]
    Fr = {i: z[f"feat_{i}"].astype(np.float64) for i in hid}; F = {i: T.normalize(Fr[i]) for i in hid}
    sess = meta.sess.values[rows]; ad = T.Adapter(info, spec); pred = np.empty(len(rows), int); prev = None
    for t in range(len(rows)):
        if sess[t] != prev: ad.reset(); prev = sess[t]
        Z = {i: F[i][t] for i in hid}; Z.update({("raw", i): Fr[i][t] for i in hid})
        pred[t] = int(ad.step(P[t], Z).argmax())
    return T.official(meta, rows, pred), pred, rows


def one(f, name, spec, ds):
    t0 = time.time(); M = E.meta(ds); s, pred, rows = run_job2(f, spec, M, ds)
    z = np.load(f); U = set(z["U"].tolist()); Tm = M.loc[rows].assign(pred=pred)
    cells = [(g.subject.iloc[0] in U, np.mean([(g.pred.values[g.y.values == c] == c).mean() for c in np.unique(g.y.values)])) for _, g in Tm.groupby(["sess", "context"])]
    k, r = re.search(r"k(\d)_(\w+)\.npz$", f).groups()
    return dict(spec=name, k=int(k), round=r, s=s, U=np.mean([b for u, b in cells if u]), L=np.mean([b for u, b in cells if not u]) if any(not u for u, _ in cells) else np.nan, sec=time.time() - t0)


def resolve(specs):
    if specs.startswith("@"): specs = open(specs[1:]).read()
    if specs.startswith("{"): return {n: [tuple(x) for x in sp] for n, sp in json.loads(specs).items()}
    return {n: T.PIPELINES[n] for n in specs.split(",")}


def run(ds, split, specs, workers=16, force=False, ref="v2a"):
    if split in ("test", "all") and not (OUT / "PREREG.md").exists(): raise SystemExit("write PREREG.md before touching the test split")
    OUT.mkdir(parents=True, exist_ok=True); cache = OUT / f"jobs_{ds}.csv"
    old = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["spec", "k", "round", "s", "U", "L", "sec"])
    fs = V.files(ds, split); todo = []
    for n, sp in specs.items():
        done = set(map(tuple, old[old.spec == n][["k", "round"]].values)) if not force else set()
        for f in fs:
            k, r = re.search(r"k(\d)_(\w+)\.npz$", f).groups()
            if (int(k), r) not in done: todo.append((f, n, sp))
    if todo:
        new = pd.DataFrame(Parallel(n_jobs=min(workers, len(todo)))(delayed(one)(f, n, sp, ds) for f, n, sp in todo))
        old = pd.read_csv(cache) if cache.exists() else old
        if force: old = old[~old.spec.isin(specs)]
        old = pd.concat([old, new], ignore_index=True).drop_duplicates(["spec", "k", "round"], keep="last"); old.to_csv(cache, index=False)
    return summary(ds, split, list(specs), ref)


def summary(ds, split, names, ref="v2a", jobs=None):
    R = jobs if jobs is not None else pd.read_csv(OUT / f"jobs_{ds}.csv"); rounds = set(V.SPLITS[split][ds])
    R = R[R["round"].isin(rounds)]; base = R[R.spec == ref].set_index(["k", "round"]); out = []
    for n in names:
        g = R[R.spec == n].set_index(["k", "round"])
        if not len(g): continue
        d = (g.s - base.s).dropna(); dk = d.groupby(level=0).mean()
        out.append(dict(spec=n[:70], jobs=len(g), score=100 * g.s.mean(), delta=100 * d.mean(), se=100 * dk.std(ddof=1) / np.sqrt(len(dk)) if len(dk) > 1 else np.nan,
                        wins=f"{int((d > 0).sum())}/{len(d)}", per_k="/".join(f"{100 * v:+.2f}" for v in dk.values),
                        dU=100 * (g.U - base.U).mean(), dL=100 * (g.L - base.L).mean(), sec=g.sec.mean()))
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ds", default="both"); ap.add_argument("--split", default="dev"); ap.add_argument("--specs", default="v2a")
    ap.add_argument("--ref", default="v2a"); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    specs = resolve(a.specs)
    for ds in (["proteus"] if a.ds == "both" else [a.ds]):
        S = run(ds, a.split, specs, a.workers, a.force, a.ref)
        print(f"## {ds} {a.split} (ref {a.ref})")
        with pd.option_context("display.width", 250, "display.max_colwidth", 70): print(S.round(3).to_string(index=False))
