"""tta_v2 study helper: evaluate tta_core / tta_ops pipelines on a ROUND SUBSET (dev = p1-p6 / s1-s6, test = p7-p9 / s7-s9)
of the feature dumps, with a per-job result cache so configurations accumulate across calls.

  python tta_v2_eval.py --ds proteus --split dev --specs base,chainA,v2a [--workers 16] [--tag name]
  python tta_v2_eval.py --ds both --split dev --specs '{"name": [["T3A", {"label": "ens"}], ["Ens", {}]]}'

Specs: PIPELINES names (tta_core + tta_ops) or a JSON dict {name: spec}. Results: results/xform/tta_v2/jobs_<ds>.csv
(one row per spec x job, appended; a spec already present is not recomputed unless --force) and a printed summary table
(score, paired delta vs --ref, SE over seed sets, wins, dU / dL) — identical definitions to tta_eval.evaluate.
Pre-registration rule: --split test refuses to run unless results/xform/tta_v2/PREREG.md exists."""
import argparse, glob, json, os, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import tta_core as T, tta_eval as E

OUT = ROOT / "results" / "xform" / "tta_v2"
DEV = {"proteus": ["p1", "p2", "p3", "p4", "p5", "p6"]}
TEST = {"proteus": ["p7", "p8", "p9"]}
SPLITS = {"dev": DEV, "test": TEST, "devA": {"proteus": ["p1", "p2", "p3"]},
          "devB": {"proteus": ["p4", "p5", "p6"]}, "all": {k: DEV[k] + TEST[k] for k in DEV}}


def files(ds, split):
    d = ROOT / "results" / "xform" / "fdump"
    fs = sorted(glob.glob(str(d / "k*_*.npz"))); rounds = set(SPLITS[split][ds])
    return [f for f in fs if re.search(r"k\d_(\w+)\.npz$", f).group(1) in rounds]


def one(f, name, spec, ds):
    src = str(Path(f).parent / ("src_" + Path(f).name)); t0 = time.time()
    r = E.one(f, name, spec, ds, src if os.path.exists(src) else None); r["sec"] = time.time() - t0; return r


def resolve(specs):
    if specs.startswith("{"): return json.loads(specs)
    return {n: T.PIPELINES[n] for n in specs.split(",")}


def run(ds, split, specs, workers=16, force=False, ref="base"):
    if split == "test" and not (OUT / "PREREG.md").exists(): raise SystemExit("write PREREG.md before touching the test split")
    OUT.mkdir(parents=True, exist_ok=True); cache = OUT / f"jobs_{ds}.csv"
    old = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["spec", "k", "round", "s", "U", "L", "sec"])
    fs = files(ds, split); todo = []
    for n, sp in specs.items():
        done = set(map(tuple, old[old.spec == n][["k", "round"]].values)) if not force else set()
        for f in fs:
            k, r = re.search(r"k(\d)_(\w+)\.npz$", f).groups()
            if (int(k), r) not in done: todo.append((f, n, sp))
    if todo:
        new = pd.DataFrame(Parallel(n_jobs=min(workers, len(todo)))(delayed(one)(f, n, sp, ds) for f, n, sp in todo))
        old = pd.read_csv(cache) if cache.exists() else old                 # re-read: another run may have added rows meanwhile
        if force: old = old[~old.spec.isin(specs)]
        old = pd.concat([old, new], ignore_index=True).drop_duplicates(["spec", "k", "round"], keep="last"); old.to_csv(cache, index=False)
    return summary(ds, split, list(specs), ref)


def summary(ds, split, names, ref="base", jobs=None):
    R = jobs if jobs is not None else pd.read_csv(OUT / f"jobs_{ds}.csv"); rounds = set(SPLITS[split][ds])
    R = R[R["round"].isin(rounds)]; base = R[R.spec == ref].set_index(["k", "round"]); out = []
    for n in names:
        g = R[R.spec == n].set_index(["k", "round"])
        if not len(g): continue
        d = (g.s - base.s).dropna(); dk = d.groupby(level=0).mean()
        out.append(dict(spec=n[:60], jobs=len(g), score=100 * g.s.mean(), delta=100 * d.mean(), se=100 * dk.std(ddof=1) / np.sqrt(len(dk)) if len(dk) > 1 else np.nan,
                        wins=f"{int((d > 0).sum())}/{len(d)}", per_k="/".join(f"{100 * v:+.2f}" for v in dk.values),
                        dU=100 * (g.U - base.U).mean(), dL=100 * (g.L - base.L).mean(), sec=g.sec.mean()))
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ds", default="proteus"); ap.add_argument("--split", default="dev"); ap.add_argument("--specs", default="base,chainA")
    ap.add_argument("--ref", default="base"); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    specs = resolve(a.specs)
    for ds in (["proteus"] if a.ds == "both" else [a.ds]):
        S = run(ds, a.split, specs, a.workers, a.force, a.ref)
        print(f"## {ds} {a.split}");
        with pd.option_context("display.width", 250, "display.max_colwidth", 60): print(S.round(3).to_string(index=False))
