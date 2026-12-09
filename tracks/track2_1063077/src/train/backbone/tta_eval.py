"""Offline evaluation of tta_core pipelines on the feature dumps (all 27 jobs), paired against a reference pipeline.
  python tta_eval.py --specs base,chainA [--ref base] [--dumps results/xform/fdump] [--ds proteus] [--workers 16]
A spec is a PIPELINES name or a JSON list of [op, kwargs]. Output: per-job scores CSV + summary (mean, paired delta,
SE over seed sets, wins, U / L deltas)."""
import argparse, glob, json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import tta_core as T

META = {"proteus": ROOT / "results" / "analysis" / "windows_meta.csv"}


def meta(ds):
    M = pd.read_csv(META[ds]); M["sess"] = M.subject + "_s" + M.session.astype(str); M["context"] = M.iface.astype(str); return M


def one(path, name, spec, ds, src):
    M = meta(ds); s, pred, rows = T.run_job(path, spec, M, src)
    z = np.load(path); U = set(z["U"].tolist()); Tm = M.loc[rows].assign(pred=pred)
    cells = [(g.subject.iloc[0] in U, np.mean([(g.pred.values[g.y.values == c] == c).mean() for c in np.unique(g.y.values)])) for _, g in Tm.groupby(["sess", "context"])]
    k, r = re.search(r"k(\d)_(\w+)\.npz$", path).groups()
    return dict(spec=name, k=int(k), round=r, s=s, U=np.mean([b for u, b in cells if u]), L=np.mean([b for u, b in cells if not u]) if any(not u for u, _ in cells) else np.nan)


def evaluate(specs, ds="proteus", dumps=None, ref="base", workers=16, srcdir=None):
    dumps = Path(dumps or ROOT / "results" / "xform" / ("fdump" if ds == "proteus" else f"fdump_{ds}"))
    files = sorted(glob.glob(str(dumps / "k*_*.npz")))
    srcf = lambda f: (str(Path(srcdir or dumps) / ("src_" + Path(f).name)) if (Path(srcdir or dumps) / ("src_" + Path(f).name)).exists() else None)
    todo = [(f, n, (T.PIPELINES[n] if n in T.PIPELINES else json.loads(n))) for n in specs for f in files]
    R = pd.DataFrame(Parallel(n_jobs=workers)(delayed(one)(f, n, sp, ds, srcf(f)) for f, n, sp in todo))
    base = R[R.spec == ref].set_index(["k", "round"]); out = []
    for n, g in R.groupby("spec", sort=False):
        g = g.set_index(["k", "round"]); d = (g.s - base.s).dropna(); dk = d.groupby(level=0).mean()
        out.append(dict(spec=n[:90], jobs=len(g), score=100 * g.s.mean(), delta=100 * d.mean(), se=100 * dk.std(ddof=1) / np.sqrt(len(dk)) if len(dk) > 1 else np.nan,
                        wins=f"{int((d > 0).sum())}/{len(d)}", dU=100 * (g.U - base.U).mean(), dL=100 * (g.L - base.L).mean()))
    return R, pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--specs", default="base,chainA"); ap.add_argument("--ref", default="base"); ap.add_argument("--ds", default="proteus")
    ap.add_argument("--dumps", default=None); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--out", default=None); a = ap.parse_args()
    specs = json.loads(a.specs) if a.specs.startswith("[[") else a.specs.split(",")
    R, S = evaluate(specs, a.ds, a.dumps, a.ref, a.workers)
    if a.out: R.to_csv(a.out, index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90): print(S.round(3).to_string(index=False))
