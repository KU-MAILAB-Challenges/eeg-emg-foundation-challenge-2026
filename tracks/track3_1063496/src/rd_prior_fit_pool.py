"""Fits the correction table: multipliers that fit the pool to a statistical prior observed in the training recordings (README section 6; CPU).

    python rd_prior_fit_pool.py --out c16 --mem pdnex:0.35,pdsp:0.35,...,wwd8cw:1,wwd8at:1

Pools the out-of-fold log posteriors of ps_dumpc_gpu.py (all five folds, front cuts of 24-72 windows = 2-6 minutes) with the weights --mem and
fits one multiplier per elapsed bucket (5) and label group (9).  The sequence member has no fold models and is not part of this pool.
Output: work/tables/rd_prior_final_<out>.npz (r = multipliers 5 x 9, kc = label group of each of the 121 bins, edges = bucket edges in windows).
Also prints the cross-validated W-bMAE of the pool on these streams without the table and with a table fitted without the scored fold, in
total and by stream length."""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402

REPO = os.environ["T3_ROOT"]                    # work root
SP = REPO + "/work"
ap = argparse.ArgumentParser()
ap.add_argument("--mem", required=True)         # run:weight,run:weight,...
ap.add_argument("--out", required=True)
a = ap.parse_args()
MEM = [(m.split(":")[0], float(m.split(":")[1])) for m in a.mem.split(",")]
FOLDS, CS = [0, 1, 2, 3, 4], [24, 36, 48, 60, 72]       # folds; numbers of windows removed at the start of a stream

d = data.load()
Y = d["y"].astype(np.float64)                   # label of every window (seconds to first N2, clipped to 600)
REC = d["rec"].astype(np.int64)                 # recording index of every window
NREC = int(REC.max()) + 1
EDGES = np.array([40.0, 90.0, 300.0])           # ranges of the metric
W = np.array([10.0, 5.0, 3.0, 1.0])             # and their weights
BIN = np.searchsorted(EDGES, Y, side="right")   # metric range of every window
SPL = {}                                        # held-out recordings of every fold
for k in FOLDS:
    lab = data.split(d, data.score_fold(k))
    SPL[k] = {sp: np.flatnonzero(lab == sp) for sp in ("val", "test")}

kb = np.searchsorted(EDGES, np.arange(121) * 5.0, side="right")                                        # metric range of each of the 121 bins
KC = np.r_[np.searchsorted([20, 40, 65, 90, 150, 300, 450], np.arange(120) * 5.0, side="right"), 8]    # label group of each bin
EDG = np.array([12, 36, 72, 144])               # edges of the elapsed buckets in windows (1, 3, 6 and 12 minutes)
ONE = np.eye(9)[KC]
print(f"pool {MEM} -> rd_prior_final_{a.out}.npz", flush=True)


def wtab(run, k):
    return torch.load(f"{REPO}/runs/{run}_f{k}/weights.pt", map_location="cpu", weights_only=True)["state"]["wtab"].double().numpy()


for run, _ in MEM:                              # every head must have the reading table of the basic head (pd...) with the same encoder, up to a factor per row
    if not run.startswith("wwd8"):
        h = next(x for x in ("nex", "sp", "tc") if run.endswith(x))
        for k in FOLDS:
            R = np.log(wtab(run, k)) - np.log(wtab(f"pd{h}", k))
            assert np.abs(R - R[:, -1:]).max() < 1e-3, (run, k, "reading table differs from that of the pd head")
WT = {k: wtab("pdsp", k) for k in FOLDS}        # reading table of every fold (that of pdsp), used for the scores below
NB, OUT = {}, {}                                # per fold: training windows in each metric range; mask of the held-out recordings
for k in FOLDS:
    lab = data.split(d, k)
    NB[k] = np.bincount(BIN[np.flatnonzero(lab[REC] == "train")], minlength=4).astype(np.float64)
    OUT[k] = np.zeros(NREC, bool)
    OUT[k][np.r_[SPL[k]["val"], SPL[k]["test"]]] = True


def pool(mem):
    """Weighted mean of the members' log posteriors -> {(cut, fold): (window numbers, elapsed counts, pooled log posteriors)}."""
    D = {}
    for C in CS:
        for k in FOLDS:
            ev0, e0, acc, ws = None, None, 0.0, 0.0
            for run, w in mem:
                with np.load(f"{SP}/psc/{run}_f{k}_c{C}.npz") as z:
                    ev, e, lp = z["ev"], z["e"], z["lp"]
                lp = lp.astype(np.float64)
                if ev0 is None:
                    ev0, e0 = ev, e
                assert (ev == ev0).all(), (run, k, C)
                acc, ws = acc + w * lp, ws + w
            D[(C, k)] = (ev0, e0, acc / ws)
    return D


def fit(D, k_out=None):
    """Multipliers r (5, 9).  k_out = None: fitted on all folds (the submitted table; 60 updates).  Otherwise fold k_out is left out, together
    with its held-out recordings in the other folds (40 updates; used for the cross-validated score)."""
    P, Yc, Eb = [], [], []
    for C in CS:
        for k in FOLDS:
            if k == k_out:
                continue
            ev, e, pl = D[(C, k)]
            m = np.ones(len(ev), bool) if k_out is None else ~OUT[k_out][REC[ev]]
            p = np.exp(pl[m] - pl[m].max(1, keepdims=True)) * NB[k][kb][None, :]       # takes the training loss weights out
            P.append(p / p.sum(1, keepdims=True)); Yc.append(KC[np.rint(Y[ev][m] / 5).astype(int)]); Eb.append(np.searchsorted(EDG, e[m], side="right"))
    P, Yc, Eb = np.concatenate(P), np.concatenate(Yc), np.concatenate(Eb)
    r = np.ones((5, 9))
    for b in range(5):
        q = Eb == b
        F = (np.bincount(Yc[q], minlength=9) + 0.5) / (q.sum() + 4.5)                  # frequency of each label group in this bucket
        Pq = P[q]
        for _ in range(60 if k_out is None else 40):
            pp = Pq * r[b][KC][None, :]
            r[b] *= F / np.maximum(((pp / pp.sum(1, keepdims=True)) @ ONE).mean(0), 1e-9)
            r[b] /= r[b][0]
    return r


def readout(lp, w):
    """Weighted median in seconds (same formula as Net.seconds in submission.py)."""
    q = np.exp(lp - lp.max(-1, keepdims=True)) * w
    c = np.cumsum(q, -1) / q.sum(-1, keepdims=True)
    j = np.minimum((c < 0.5).sum(-1), 120)
    c0 = np.where(j > 0, np.take_along_axis(c, np.maximum(j - 1, 0)[:, None], -1)[:, 0], 0.0)
    cj = np.take_along_axis(c, j[:, None], -1)[:, 0]
    return np.clip((j - 0.5 + (0.5 - c0) / np.maximum(cj - c0, 1e-12)) * 5.0, 0.0, 600.0)


def score(D, tabs):
    """(W-bMAE of each fold: mean over the cuts of (unseen + seen) / 2 · one row per stream: its W-bMAE and its number of windows)."""
    out, rows = np.zeros(5), []
    for k in FOLDS:
        for C in CS:
            ev, e, pl = D[(C, k)]
            wt = WT[k][np.minimum(e, 299)] * tabs[k][np.searchsorted(EDG, e, side="right")][:, KC]
            pred = readout(pl, wt)
            key = REC[ev] * 4 + BIN[ev]
            s = np.bincount(key, weights=np.abs(pred - Y[ev]), minlength=NREC * 4).reshape(NREC, 4)
            c = np.bincount(key, minlength=NREC * 4).reshape(NREC, 4)
            den = (W[None, :] * (c > 0)).sum(1)
            rs = np.where(c.sum(1) > 0, (W[None, :] * (s / np.maximum(c, 1)) * (c > 0)).sum(1) / np.maximum(den, 1e-9), np.nan)
            out[k] += 0.5 * (np.nanmean(rs[SPL[k]["val"]]) + np.nanmean(rs[SPL[k]["test"]])) / len(CS)
            j = np.r_[SPL[k]["val"], SPL[k]["test"]]
            j = j[np.isfinite(rs[j])]
            rows.append(np.c_[rs[j], c[j].sum(1)])
    return out, np.concatenate(rows)


Dn = pool(MEM)
a0, s0 = score(Dn, {k: np.ones((5, 9)) for k in FOLDS})
a1, s1 = score(Dn, {k: fit(Dn, k) for k in FOLDS})
print(f"cross-validated W-bMAE of the pool on the front-cut streams · without the table {a0.mean():.3f} · with a table fitted without the scored "
      f"fold {a1.mean():.3f} · change per fold " + " ".join(f"{x:+.3f}" for x in a1 - a0), flush=True)
for lo, hi in ((1, 36), (36, 72), (72, 144), (144, 10 ** 6)):
    m = (s0[:, 1] >= lo) & (s0[:, 1] < hi)
    print(f"  streams of {lo}-{hi - 1 if hi < 10 ** 6 else '...'} windows ({int(m.sum())}): {s0[m, 0].mean():.2f} -> {s1[m, 0].mean():.2f}", flush=True)
r = fit(Dn)
os.makedirs(f"{SP}/tables", exist_ok=True)
np.savez(f"{SP}/tables/rd_prior_final_{a.out}.npz", r=r, kc=KC, edges=EDG)
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print("submitted table (fitted on all folds; rows = elapsed buckets, columns = label groups):\n", r)
print(f"[done] rd_prior_final_{a.out}.npz", flush=True)
