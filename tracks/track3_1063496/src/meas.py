"""Feature table of the sequence member: 45 values for every Muse and PSG window (CPU).

    python meas.py        needs work/features/gssc_feat.npz from gsscfeat_gpu.py

40 measures of the current window (same formulas as measure_np in train_seq_g.py and seq_measure in submission.py) and the 5 GSSC stage
probabilities (mean of the two derivations).  Output: work/features/meas.npz (M_muse, M_psg, y_psg, rec_psg)."""
import os
import sys
import numpy as np
import torch
SP = os.environ["T3_ROOT"] + "/work"            # work/ folder of the work root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
torch.set_num_threads(4)
BANDS = {"d": (0.6, 4), "t": (4, 8), "a": (8, 12), "s": (12, 16), "b": (16, 30), "g": (30, 45)}
fq = np.arange(321) * 0.2
tt = torch.arange(640, dtype=torch.float32) - 319.5
han = torch.hann_window(640, periodic=False)


def cur_feats(X):
    N = len(X)
    P = np.zeros((N, 4, 7), np.float32); LL = np.zeros((N, 4), np.float32); IQ = np.zeros((N, 4), np.float32)
    for i in range(0, N, 8192):
        x = torch.nan_to_num(torch.from_numpy(X[i:i + 8192].astype(np.float32)), nan=0.0, posinf=0.0, neginf=0.0)
        x = x - x.mean(-1, keepdim=True)
        x = x - (x * tt).sum(-1, keepdim=True) / (tt * tt).sum() * tt
        q = torch.quantile(x, torch.tensor([0.25, 0.75]), dim=-1)
        IQ[i:i + 8192] = (q[1] - q[0]).numpy()
        LL[i:i + 8192] = (x[..., 1:] - x[..., :-1]).abs().mean(-1).numpy()
        S = (torch.fft.rfft(x * han, dim=-1).abs() ** 2).numpy()
        for j, (lo, hi) in enumerate(BANDS.values()):
            P[i:i + 8192, :, j] = S[..., (fq >= lo) & (fq < hi)].mean(-1)
        P[i:i + 8192, :, 6] = S[..., (fq >= 0.2) & (fq < 0.6)].mean(-1)
    alive = IQ > 1e-3
    lp = np.where(alive[..., None], np.log(P + 1e-6), np.nan)
    ll = np.where(alive, np.log(LL + 1e-6), np.nan)
    with np.errstate(all="ignore"):
        tp, af = np.nanmean(lp[:, [0, 3]], 1), np.nanmean(lp[:, [1, 2]], 1)
        tot_tp = np.log(np.nanmean(np.where(alive[:, [0, 3], None], P[:, [0, 3], :6], np.nan).sum(-1), 1) + 1e-6)
        tot_af = np.log(np.nanmean(np.where(alive[:, [1, 2], None], P[:, [1, 2], :6], np.nan).sum(-1), 1) + 1e-6)
        ll_tp, ll_af = np.nanmean(ll[:, [0, 3]], 1), np.nanmean(ll[:, [1, 2]], 1)
    bn = list(BANDS)
    cols = []
    for pv, tot in ((tp, tot_tp), (af, tot_af)):
        cols += [pv[:, j] for j in range(6)] + [pv[:, j] - tot for j in range(6)]
        cols += [pv[:, bn.index(a_)] - pv[:, bn.index(b_)] for a_, b_ in (("t", "a"), ("d", "b"), ("s", "t"), ("a", "d"))] + [tot]
    cols += [af[:, 6], ll_tp, ll_af, lp[:, 0, 2] - lp[:, 3, 2], lp[:, 1, 0] - lp[:, 2, 0], alive.sum(1).astype(np.float32)]
    return np.stack(cols, 1).astype(np.float32)


d = data.load()
p = data.load_psg()
with np.load(SP + "/features/gssc_feat.npz") as z:
    mf, pf = z["mf"], z["pf"]
g = lambda t: 0.5 * (np.exp(t[:, :5]) + np.exp(t[:, 5:]))            # noqa: E731
Mm = np.c_[cur_feats(d["X"]), g(mf)].astype(np.float32)
Mp = np.c_[cur_feats(p["X"]), g(pf)].astype(np.float32)
print("Muse", Mm.shape, "PSG", Mp.shape)
np.savez(SP + "/features/meas.npz", M_muse=Mm, M_psg=Mp, y_psg=p["y"].astype(np.float32), rec_psg=p["rec"])
