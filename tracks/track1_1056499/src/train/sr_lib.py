"""Sealed-regime scoring library (jm, 2026-11-12) -- shared by dg_train.py (--holdout), sr_rescore.py and jm_lb.py.

Sealed final phase (Codabench 17974): predictions of one (participant, image) are averaged -> L2 normalise -> cosine against
the gallery (= all unique evaluation targets, ~40,000 images) -> top-5.  The cohort has ~2-3 repetitions per image.
Here: predictions are averaged in disjoint random k-chunks of the repetitions of one (subject, image) (k = number of
repetitions averaged; k = 0 -> all), each chunk = one query, ranked against a large gallery.

Per subject and k one row [t5, t1, t5e, p01, p1, mlr, n]:
  t5   top-5 hit rate in this gallery                      t1   top-1 hit rate
  t5e  '40k-equivalent' top-5: hit if the target is within the same PERCENTILE as top-5 of a 40,000 gallery
       (rank < 5 * N / 40000, fractional part interpolated) -- comparable with the Codabench numbers
  p01  target within the top 0.1 % of the gallery          p1   within the top 1 %
  mlr  mean log10(rank + 1) (lower = better; continuous, the most powerful statistic for small differences)
  n    number of queries
Galleries are given as boolean masks over one embedding matrix G (None = all rows)."""
import numpy as np
import torch
import torch.nn.functional as F

KEYS = ("t5", "t1", "t5e", "p01", "p1", "mlr", "n")
N_GALLERY = 16740                                                                 # public Alljoined images (rows 0..16739 of G)


def chunks(grp, k, seed):
    """disjoint random k-chunks inside each group of `grp` -> (kept rows, chunk id of each kept row, group key of each chunk)."""
    uk, inv = np.unique(grp, return_inverse=True); inv = inv.reshape(-1)
    rng = np.random.default_rng(seed); perm = rng.permutation(len(inv)); order = perm[np.argsort(inv[perm], kind="stable")]
    first = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]; cnt = np.diff(np.r_[first, len(order)])
    pos = np.empty(len(inv), np.int64); pos[order] = np.arange(len(order)) - np.repeat(first, cnt)
    full = np.ones(len(inv), bool) if k == 0 else pos < (cnt[inv] // k) * k
    uq, cinv = np.unique(inv[full].astype(np.int64) * 1000 + (0 if k == 0 else pos[full] // k), return_inverse=True)
    return np.flatnonzero(full), cinv.reshape(-1), uk[uq // 1000]


def load_gallery(D, dev="cuda"):
    """G = [16,740 public targets ; never-shown THINGS images (gallery_extra.npy, optional)], L2-normalised."""
    T = torch.from_numpy(np.load(D / "targets_dinov2.npy")).float()
    ex = D / "gallery_extra.npy"
    if ex.exists(): T = torch.cat([T, torch.from_numpy(np.load(ex).astype(np.float32))])
    return F.normalize(T, dim=-1).to(dev)


@torch.no_grad()
def sr_scores(P, subj, img, G, masks, ks=(1, 2, 3, 4), seed=0, n_eq=40000):
    """P (N, D) raw predictions; subj, img (N,) numpy (img = row of the target in G) -> {gallery: {k: {subject: row}}}."""
    dev = G.device; P = P.to(dev).float(); grp = subj.astype(np.int64) * 100000 + img; out = {g: {} for g in masks}
    for k in ks:
        keep, cid, gq = chunks(grp, k, seed)
        if not len(keep): continue
        Q = torch.zeros(int(cid.max()) + 1, P.shape[1], device=dev).index_add_(0, torch.from_numpy(cid).to(dev), P[torch.from_numpy(keep).to(dev)])
        t = torch.from_numpy(gq % 100000).to(dev); sq = gq // 100000; rk = {g: [] for g in masks}
        for i in range(0, len(Q), 2048):
            S = F.normalize(Q[i:i + 2048], dim=-1) @ G.T; gt = S > S.gather(1, t[i:i + 2048, None])
            for g, m in masks.items(): rk[g].append((gt if m is None else gt & m).sum(1))
        for g, m in masks.items():
            r = torch.cat(rk[g]).cpu().numpy(); N = int(G.shape[0] if m is None else m.sum()); ke = 5 * N / n_eq; kf = int(ke)
            e = (r < kf) + (ke - kf) * (r == kf)
            out[g][str(k)] = {str(int(x)): [float((r[sq == x] < 5).mean()), float((r[sq == x] < 1).mean()), float(e[sq == x].mean()),
                                            float((r[sq == x] < 0.001 * N).mean()), float((r[sq == x] < 0.01 * N).mean()),
                                            float(np.log10(r[sq == x] + 1).mean()), int((sq == x).sum())] for x in np.unique(sq)}
    return out
