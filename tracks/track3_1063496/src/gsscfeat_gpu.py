"""Sleep-stage probabilities of GSSC 0.0.9 for every Muse and PSG window (EEG pathway of the signal network, frozen).

    python gsscfeat_gpu.py --fold 0 --name gsscfeat --gpu 0        needs the unpacked wheel in ext/gssc and data/psg_stage.npz

Input: the last 30 s (6 windows of raw signal) of the derivations -TP9 and -TP10; detrended, 0.3-30 Hz, resampled to 2,560 points, divided by
the robust standard deviation (IQR / 1.349) and multiplied by a scale c.
(1) c is the value out of 0.5, 0.75 and 1.0 with the highest AUC of P(wake) for wake against N1 in the PSG segments before first N2 (only
    segments whose six windows have the same stage).  The result, 0.5, is the constant GSSC_C of submission.py.
(2) Output: work/features/gssc_feat.npz, the log probabilities of W, N1, N2, N3 and REM for both derivations (mf: Muse, pf: PSG; early windows
    of a recording: missing history filled by repeating the first window).  mp and pp are the same for other start positions; not used later.
The weights are loaded with weights_only=True and a list of allowed classes."""
import argparse
import collections
import os
import sys
import time

import numpy as np
import torch

REPO = os.environ["T3_ROOT"]                    # work root
SP = REPO + "/work"
GSSC_DIR = os.environ.get("T3_GSSC") or REPO + "/ext/gssc"   # unpacked gssc-0.0.9 wheel
ap = argparse.ArgumentParser()
ap.add_argument("--fold", default="0")               # not used
ap.add_argument("--name", default="gsscfeat")        # not used
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--nmax", type=int, default=0)       # for testing: only the first n windows of Muse and of PSG (0 = all)
ap.add_argument("--ncal", type=int, default=20000)   # sample size per stage for choosing the scale
a = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, GSSC_DIR)
import data                                          # noqa: E402
import gssc.networks as GN                           # noqa: E402
import torch.nn as nn                                # noqa: E402

dev = torch.device(f"cuda:{a.gpu}" if a.gpu >= 0 else "cpu")
torch.serialization.add_safe_globals([
    GN.ResSleep, GN.ResSignal, GN.ResBlock, GN.ResBottleneck, GN.ResMixer, GN.ResDecision, GN.SleepGRU,
    nn.Sequential, nn.Conv1d, nn.LeakyReLU, nn.Linear, nn.ModuleDict, nn.ModuleList, nn.GroupNorm, nn.AvgPool1d,
    nn.Identity, nn.LogSoftmax, nn.GRU, nn.Dropout, collections.OrderedDict, set,
    (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("int64")), type(np.dtype("float64"))])
net = torch.load(GSSC_DIR + "/gssc/nets/sig_net_v1.pt", map_location="cpu", weights_only=True).to(dev).eval()
print(f"[gssc] signal network {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters · {dev}", flush=True)

fq = torch.arange(1921, device=dev) / 30.0           # rfft bins of 3,840 points (30 s)
gain = torch.ones(1921, device=dev)
gain = torch.where(fq < 0.3, 0.5 - 0.5 * torch.cos(torch.pi * fq / 0.3), gain)
gain = torch.where(fq > 30.0, 0.5 + 0.5 * torch.cos(torch.pi * (fq - 30.0).clamp(max=7.5) / 7.5), gain)
tt = torch.arange(3840, device=dev, dtype=torch.float32) - 1919.5


@torch.no_grad()
def stage_lp(x, cs):
    """x (B, 3840): 30 s in original units -> list with the log probabilities (B, 5) for every scale c in cs."""
    x = x - x.mean(-1, keepdim=True)
    x = x - (x * tt).sum(-1, keepdim=True) / (tt * tt).sum() * tt
    x = torch.fft.irfft((torch.fft.rfft(x, dim=-1) * gain)[:, :1281], n=2560, dim=-1) * (2560 / 3840)
    q = torch.quantile(x, torch.tensor([0.25, 0.75], device=dev), dim=-1)
    sd = ((q[1] - q[0]) / 1.349).unsqueeze(-1)
    x = torch.where(sd > 1e-3, x / sd.clamp(min=1e-3), torch.zeros_like(x))
    return [net({"eeg": (x * c).unsqueeze(1)})[:, :, 0].float() for c in cs]


def epochs_of(D, idx, start, p):
    """Derivation D (N, 640), window numbers idx (B,), position p (None = complete history, windows idx-5 .. idx; 0-4 = the stream starts at idx-p and that window is repeated) -> (B, 3840)."""
    off = torch.arange(-5, 1, device=D.device).view(1, -1)
    w = idx.view(-1, 1) + off
    if p is not None:
        w = torch.maximum(w, (idx - p).view(-1, 1))
    return D[w].reshape(len(idx), -1)


def elapsed(rec):
    st = np.r_[0, np.flatnonzero(np.diff(rec)) + 1]
    return np.arange(len(rec)) - np.repeat(st, np.diff(np.r_[st, len(rec)]))


def table(X, rec, c, tag):
    """All windows -> complete history (N, 10) and repeated start (N, 5, 10).  Entries that cannot be formed are 0; where the elapsed count is below 5, the first table takes the value with the repeated start of that elapsed count."""
    N = len(X)
    e = torch.from_numpy(elapsed(rec)).to(dev)
    D = [torch.nan_to_num(-torch.from_numpy(X[:, ch].astype(np.float32)), nan=0.0, posinf=0.0, neginf=0.0).to(dev) for ch in (0, 3)]
    full, pad = torch.zeros(N, 10, device=dev), torch.zeros(N, 5, 10, device=dev)
    t0 = time.time()
    for k, Dk in enumerate(D):
        for p in (None, 0, 1, 2, 3, 4):
            ok = torch.nonzero(e >= (5 if p is None else p)).squeeze(1)
            for i in range(0, len(ok), 2048):
                j = ok[i:i + 2048]
                lp = stage_lp(epochs_of(Dk, j, None, p), [c])[0]
                if p is None:
                    full[j, 5 * k:5 * k + 5] = lp
                else:
                    pad[j, p, 5 * k:5 * k + 5] = lp
            print(f"[gssc] {tag} derivation {k} position {p} · segments {len(ok)} · {time.time() - t0:.0f} s", flush=True)
    early = torch.nonzero(e < 5).squeeze(1)
    full[early] = pad[early, e[early]]
    return full.cpu().numpy(), pad.cpu().numpy()


# ---- (1) scale c: wake against N1 on PSG ----
P = data.load_psg()
with np.load(REPO + "/data/psg_stage.npz") as z:
    stage = z["stage"]
assert len(stage) == len(P["y"])
ep = elapsed(P["rec"])
same = np.ones(len(stage), bool)
for k in range(1, 6):
    same[k:] &= stage[k:] == stage[:-k]
cand = {s: np.flatnonzero((stage == s) & same & (ep >= 5)) for s in ("W", "N1")}
rng = np.random.default_rng(0)
pick = {s: np.sort(rng.choice(v, min(a.ncal, len(v)), replace=False)) for s, v in cand.items()}
print(f"[gssc] choosing the scale · PSG segments W {len(cand['W'])} · N1 {len(cand['N1'])} (six windows of the same stage) -> sample {len(pick['W'])} · {len(pick['N1'])}", flush=True)
CS = [0.5, 0.75, 1.0]
from sklearn.metrics import roc_auc_score            # noqa: E402
auc = np.zeros((2, len(CS)))
for k, ch in enumerate((0, 3)):
    Dk = torch.nan_to_num(-torch.from_numpy(P["X"][:, ch].astype(np.float32))).to(dev)
    out = {s: [[] for _ in CS] for s in pick}
    for s, v in pick.items():
        vv = torch.from_numpy(v).to(dev)
        for i in range(0, len(vv), 2048):
            for ci, lp in enumerate(stage_lp(epochs_of(Dk, vv[i:i + 2048], None, None), CS)):
                out[s][ci].append(lp.cpu().numpy())
    for ci in range(len(CS)):
        w, n1 = np.concatenate(out["W"][ci]), np.concatenate(out["N1"][ci])
        auc[k, ci] = roc_auc_score(np.r_[np.ones(len(w)), np.zeros(len(n1))], np.r_[w[:, 0], n1[:, 0]])
        print(f"[gssc] derivation {k} c {CS[ci]}: AUC of P(W), W against N1 {auc[k, ci]:.4f} · most probable stage in W segments " +
              " ".join(f"{x:.2f}" for x in np.bincount(w.argmax(1), minlength=5) / len(w)) + " · in N1 segments " +
              " ".join(f"{x:.2f}" for x in np.bincount(n1.argmax(1), minlength=5) / len(n1)), flush=True)
    del Dk
c = CS[int(auc.mean(0).argmax())]
print(f"[gssc] chosen scale c = {c} (AUC averaged over the derivations {auc.mean(0).round(4).tolist()})", flush=True)

# ---- (2) tables ----
d = data.load()
nm, npg = (a.nmax or len(d["y"])), (a.nmax or len(P["y"]))
mf, mp = table(d["X"][:nm], d["rec"][:nm], c, "Muse")
pf, pp = table(P["X"][:npg], P["rec"][:npg], c, "PSG")
if not a.nmax:
    os.makedirs(SP + "/features", exist_ok=True)
    tmp = SP + "/features/gssc_feat.tmp.npz"
    np.savez(tmp, mf=mf, mp=mp, pf=pf, pp=pp, c=c, auc=auc)
    os.replace(tmp, SP + "/features/gssc_feat.npz")
# for information: mean stage probabilities on Muse by time left to first N2 (complete history, mean of both derivations)
y = d["y"][:nm]
pm = (np.exp(mf[:, :5]) + np.exp(mf[:, 5:])) / 2
for lo, hi in ((0, 40), (40, 90), (90, 300), (300, 600), (600, 601)):
    m = (y >= lo) & (y < hi)
    print(f"[gssc] Muse, {lo}-{hi} s left · windows {int(m.sum())} · mean P(W N1 N2 N3 REM) " + " ".join(f"{x:.3f}" for x in pm[m].mean(0)), flush=True)
print("[done]", flush=True)
