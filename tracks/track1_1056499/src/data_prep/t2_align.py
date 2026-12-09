"""Fit the linear device map THINGS-EEG2 -> Alljoined (Jun-Mo Kim, 2026-11-15) from image-specific evoked responses of the SAME training images.
  python t2_align.py <data dir> [round ...]        rounds a1..a5 (Alljoined TRAINING subjects of the round only, held-out images excluded) and 'all'
Model per window: x_alljoined(t) ~ W x_things2(t - lag).  Because the THINGS-EEG2 image ERPs are noisy regressors, W is estimated with the
split-half (instrumental-variable) covariance: W = C_yx C_xx^-1 with C_xx = cross-covariance of two disjoint THINGS-EEG2 subject halves (noise-free in
expectation).  Two forms: 'full' (32x32, eigenvalue floor) and 'reref' = diag(g) (I - 1 r^T) (re-reference + channel gain, 64 parameters).
Checks on 2,000 images not used for the fit, and on the grand-average ERP, which never enters the fit (image ERPs are mean-removed).
Writes things2_map_<round>.npz (W_full, W_reref, lag)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch
D = Path(sys.argv[1]); RS = sys.argv[2:] or ["all"]; torch.manual_seed(0)
ROUNDS = {"a1": [6, 9, 14, 20], "a2": [5, 11, 17, 18], "a3": [3, 10, 13, 19], "a4": [2, 8, 15, 16], "a5": [1, 4, 7, 12], "all": []}
CH = json.loads((D / "info.json").read_text())["ch_names"]; C = len(CH)
ma = pd.read_csv(D / "meta_train.csv", usecols=["subject", "img"]); sa = ma.subject.str.split("/").str[-1].astype(int).values; ia = ma.img.values
XA = np.load(D / "X_train.npy", mmap_mode="r"); me = np.load(D / "things2_meta.npz"); XT = np.load(D / "things2_X32.npy", mmap_mode="r"); st, it = me["subject"], me["img"]
HO = np.flatnonzero(np.isin(np.load(D / "img_concept.npy"), np.random.RandomState(2026).permutation(1654)[:200]))
imgs = np.setdiff1d(np.intersect1d(np.unique(ia), np.unique(it)), HO); rng = np.random.RandomState(0); te_im = np.sort(rng.choice(imgs, 2000, replace=False)); tr_im = np.setdiff1d(imgs, te_im); NI = int(max(ia.max(), it.max())) + 1
def sums(X, im, mask, chunk=40000):
    """per-image sum and count over the windows in mask -> (NI, C, T), (NI,); also the grand mean"""
    rows = np.flatnonzero(mask); S = torch.zeros(NI, C, X.shape[2]); n = torch.zeros(NI)
    for i in range(0, len(rows), chunk):
        r = rows[i:i + chunk]; x = torch.from_numpy(np.asarray(X[r])).float(); idx = torch.from_numpy(im[r].astype(np.int64)); S.index_add_(0, idx, x); n.index_add_(0, idx, torch.ones(len(r)))
    return S, n
def erp(S, n):
    E = S / n.clamp(min=1)[:, None, None]; g = S.sum(0) / n.sum(); return E - g, g
tu = np.unique(st); St1, nt1 = sums(XT, it, np.isin(st, tu[::2]) & ~np.isin(it, HO)); St2, nt2 = sums(XT, it, np.isin(st, tu[1::2]) & ~np.isin(it, HO))
ET1, _ = erp(St1, nt1); ET2, _ = erp(St2, nt2); ET, GT = erp(St1 + St2, nt1 + nt2); print("things2 image ERPs done", flush=True)
def cc(x, y): return float(torch.corrcoef(torch.stack([x.reshape(-1), y.reshape(-1)]))[0, 1])
def sh(E, k): ar = torch.arange(E.shape[-1]); return E[..., (ar - k).clamp(0, E.shape[-1] - 1)]
def flat(E, im): return E[im].permute(1, 0, 2).reshape(C, -1)
for r in RS:
    Sa, na = sums(XA, ia, ~np.isin(sa, ROUNDS[r]) & ~np.isin(ia, HO)); EA, GA = erp(Sa, na); best = None
    for lag in (3, 4, 5, 6, 7):
        X1, X2, X, Y = flat(sh(ET1, lag), tr_im), flat(sh(ET2, lag), tr_im), flat(sh(ET, lag), tr_im), flat(EA, tr_im)
        Cxx = (X1 @ X2.T + X2 @ X1.T) / 2; Cyx = (Y @ X1.T + Y @ X2.T) / 2; ev, U = torch.linalg.eigh(Cxx); keep = ev > 0.02 * ev.max()
        Wf = Cyx @ (U[:, keep] / ev[keep]) @ U[:, keep].T
        g = torch.ones(C, requires_grad=True); rr = torch.zeros(C, requires_grad=True); opt = torch.optim.Adam([g, rr], 0.02); sc = Cyx.norm()
        for _ in range(3000):
            W = g[:, None] * (torch.eye(C) - torch.ones(C, 1) * rr[None, :]); loss = ((Cyx - W @ Cxx) / sc).pow(2).sum(); opt.zero_grad(); loss.backward(); opt.step()
        Wr = (g[:, None] * (torch.eye(C) - torch.ones(C, 1) * rr[None, :])).detach()
        yt, xt = EA[te_im], sh(ET, lag)[te_im]; res = dict(lag=lag, rank=int(keep.sum()), ident=cc(yt, xt), full=cc(yt, torch.einsum("cd,ndt->nct", Wf, xt)), reref=cc(yt, torch.einsum("cd,ndt->nct", Wr, xt)), Wf=Wf, Wr=Wr, g=g.detach(), rr=rr.detach())
        print(f"[{r}] lag {lag}: held-out image-ERP corr  identity {res['ident']:.4f} | full map (rank {res['rank']}) {res['full']:.4f} | re-reference map {res['reref']:.4f}", flush=True)
        if best is None or res["reref"] > best["reref"]: best = res
    lag, Wf, Wr = best["lag"], best["Wf"], best["Wr"]; gt = sh(GT, lag)
    pc = lambda W: " ".join(f"{c}:{cc(GA[i], (W @ gt)[i]):+.2f}" for i, c in enumerate(CH))
    print(f"[{r}] chosen lag {lag}. Grand-average ERP (not used in the fit), per-channel corr alljoined vs things2:\n   identity  {pc(torch.eye(C))}\n   full map  {pc(Wf)}\n   re-ref    {pc(Wr)}")
    print(f"   mean over channels: identity {np.mean([cc(GA[i], gt[i]) for i in range(C)]):+.3f} | full {np.mean([cc(GA[i], (Wf @ gt)[i]) for i in range(C)]):+.3f} | re-ref {np.mean([cc(GA[i], (Wr @ gt)[i]) for i in range(C)]):+.3f}")
    print("   re-reference weights r (largest):", " ".join(f"{CH[i]}:{float(best['rr'][i]):+.2f}" for i in torch.argsort(-best["rr"].abs())[:8].tolist()), "| sum", round(float(best["rr"].sum()), 2), "| gains g: min %.2f median %.2f max %.2f" % (float(best["g"].min()), float(best["g"].median()), float(best["g"].max())))
    rt = np.sort(rng.choice(len(XT), 20000, replace=False)); ra_ = np.sort(rng.choice(len(XA), 20000, replace=False)); xt_ = torch.from_numpy(np.asarray(XT[rt])).float(); xa_ = torch.from_numpy(np.asarray(XA[ra_])).float()
    for nm, W in (("identity", torch.eye(C)), ("full", Wf), ("re-ref", Wr)):
        print(f"   single-window std, mapped things2 / alljoined ({nm}): median over channels {float((torch.einsum('cd,ndt->nct', W, xt_).std(dim=(0, 2)) / xa_.std(dim=(0, 2))).median()):.2f}")
    np.savez(D / f"things2_map_{r}.npz", W_full=Wf.numpy(), W_reref=Wr.numpy(), lag=lag)
