"""Scoring: W-bMAE per recording as in the competition, robustness to corrupted input, paired comparison of two runs.

    python eval.py runs/a_f0 runs/b_f0 ...     table of scores (with columns for corrupted input if those predictions exist)
    python eval.py --vs runs/a runs/b          difference b - a in each of the five folds

W-bMAE: within a recording, the MAE in the ranges [0, 40), [40, 90), [90, 300) and [300, 600] s is averaged with the weights 10, 5, 3 and 1 (empty
ranges are left out); then the mean over recordings.  val = unseen participants, test = a new night of seen participants,
MACRO = (val + test) / 2.  The mean and SD over folds are printed only when all five folds exist.
Corruptions (one per held-out recording, seeded by its number): drop = one channel is NaN from some window on; flat = the same part is constant;
imp = gain change, noise and mains line in that part; motion = 1-3 Hz bumps (100-500 uV) in 15 % of the windows."""
import sys

import numpy as np

import data

EDGES = (0.0, 40.0, 90.0, 300.0, 600.0)
WEIGHTS = np.array([10.0, 5.0, 3.0, 1.0])
KINDS = ("drop", "flat", "imp", "motion")


def wbmae(y, p):
    """W-bMAE of one recording."""
    b = np.searchsorted(EDGES[1:-1], y, side="right")
    err = np.abs(p.astype(np.float64) - y)
    n = np.bincount(b, minlength=4)
    mae = np.bincount(b, weights=err, minlength=4) / np.maximum(n, 1)
    return float((WEIGHTS * mae)[n > 0].sum() / WEIGHTS[n > 0].sum())


def scores(d, pred, fold):
    lab = data.split(d, data.score_fold(fold))
    out = {}
    for sp in ("val", "test"):
        recs = np.flatnonzero(lab == sp)
        out[sp] = float(np.mean([wbmae(d["y"][d["rec"] == r], pred[d["rec"] == r]) for r in recs]))
    out["macro"] = (out["val"] + out["test"]) / 2
    return out


def corrupt(X, rec, kind, seed=0):
    """Copy of X with one corruption per recording.  X (n, 4, 640) in microvolts · rec (n,) recording index (windows in chronological order)."""
    X = X.astype(np.float32, copy=True)
    t = np.arange(640) / 128.0
    for r in np.unique(rec):
        j = np.flatnonzero(rec == r)
        g = np.random.default_rng([seed, int(r), KINDS.index(kind)])
        c, s = int(g.integers(4)), int(j[g.integers(len(j))])
        sl = slice(s, int(j[-1]) + 1)
        if kind == "drop":
            X[sl, c] = np.nan
        elif kind == "flat":
            X[sl, c] = g.normal(0, 100)
        elif kind == "imp":
            line = g.uniform(0, 30) * np.sin(2 * np.pi * g.choice([50, 60]) * t + g.uniform(0, 2 * np.pi))
            X[sl, c] = (X[sl, c] * np.exp(g.uniform(np.log(0.5), np.log(2.0)))
                        + g.normal(0, g.uniform(10, 50), X[sl, c].shape) + line)
        elif kind == "motion":
            for i in j[g.random(len(j)) < 0.15]:
                dur = g.uniform(0.5, 2.0)
                t0 = g.uniform(0, 5 - dur)
                env = np.where((t >= t0) & (t < t0 + dur), np.sin(np.pi * (t - t0) / dur) ** 2, 0.0)
                bump = g.uniform(100, 500) * env * np.sin(2 * np.pi * g.uniform(1, 3) * (t - t0))
                X[i] += (bump[None] * g.uniform(0.5, 1.5, (4, 1))).astype(np.float32)
    return X


def run_scores(d, run):
    """Scores of one run on clean input and, if stored, for every corruption and their mean."""
    with np.load(f"{run}/pred.npz") as z:
        keys = z.files
        fold = int(z["fold"])
        preds = {k: z[k] for k in keys if k != "fold"}
    s = {"clean": scores(d, preds["pred"], fold)}
    kinds = [k for k in KINDS if f"pred_{k}" in preds]
    for k in kinds:
        s[k] = scores(d, preds[f"pred_{k}"], fold)
    if len(kinds) == len(KINDS):
        s["corr"] = {m: float(np.mean([s[k][m] for k in KINDS])) for m in ("val", "test", "macro")}
    return fold, s


def main(runs):
    d = data.load()
    cv = {}
    print("| run | val (unseen) | test (seen) | MACRO | corrupted MACRO |\n|---|---|---|---|---|")
    for run in runs:
        fold, s = run_scores(d, run)
        c, cr = s["clean"], s.get("corr")
        print(f"| {run} | {c['val']:.3f} | {c['test']:.3f} | {c['macro']:.3f} | "
              f"{cr['macro']:.3f} |" if cr else f"| {run} | {c['val']:.3f} | {c['test']:.3f} | {c['macro']:.3f} | – |")
        if 0 <= fold < data.NF:
            cv.setdefault(run.rsplit("_f", 1)[0], {})[fold] = s
    for name, f in cv.items():
        if sorted(f) != list(range(data.NF)):
            continue
        ms = lambda part, k: (np.mean([f[i][part][k] for i in f]), np.std([f[i][part][k] for i in f], ddof=1))
        row = [ms("clean", k) for k in ("val", "test", "macro")]
        row.append(ms("corr", "macro") if all("corr" in f[i] for i in f) else None)
        print(f"| {name} 5-fold CV | " + " | ".join("–" if v is None else f"{v[0]:.3f} ± {v[1]:.3f}" for v in row) + " |")


def versus(a, b):
    """Difference b - a in every fold (negative = b is better), for clean input and, if stored, for corrupted input."""
    d = data.load()
    print(f"| fold | {a} | {b} | Δ MACRO | Δ val | Δ test | Δ corrupted MACRO |\n|---|---|---|---|---|---|---|")
    deltas = []
    for k in range(data.NF):
        _, sa = run_scores(d, f"{a}_f{k}")
        _, sb = run_scores(d, f"{b}_f{k}")
        dm = sb["clean"]["macro"] - sa["clean"]["macro"]
        dc = sb["corr"]["macro"] - sa["corr"]["macro"] if "corr" in sa and "corr" in sb else np.nan
        deltas.append((dm, sb["clean"]["val"] - sa["clean"]["val"], sb["clean"]["test"] - sa["clean"]["test"], dc))
        print(f"| f{k} | {sa['clean']['macro']:.3f} | {sb['clean']['macro']:.3f} | {dm:+.3f} | "
              f"{deltas[-1][1]:+.3f} | {deltas[-1][2]:+.3f} | {dc:+.3f} |")
    D = np.array(deltas)
    print(f"| mean | | | {D[:, 0].mean():+.3f} ({(D[:, 0] < 0).sum()}/5) | {D[:, 1].mean():+.3f} | "
          f"{D[:, 2].mean():+.3f} | {np.nanmean(D[:, 3]):+.3f} ({(D[:, 3] < 0).sum()}/5) |")


if __name__ == "__main__":
    if sys.argv[1] == "--vs":
        versus(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1:])
