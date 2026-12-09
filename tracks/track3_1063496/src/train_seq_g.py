"""Trains the sequence member (SeqMember in submission.py), a second model that shares no encoder with the other members (CPU).

    python train_seq_g.py --fold all --name seqgd --pdrop 1,6 --gssc 1

Input per window: 40 measures (measure_np; same formulas as submission.seq_measure) and, with --gssc 1, 5 GSSC stage probabilities, standardised
with the median and IQR of the Muse training windows (PSG windows: with those of the PSG windows), plus the elapsed count.
Model: two-layer GRU from the start of the stream and attention over its earlier hidden states -> distribution over 121 bins.
Training: 12 Muse recordings and 12 PSG nights per step; loss = HL-Gauss cross-entropy, weighted by the inverse number of windows in each metric
range, + 0.1 x prediction of the next window's values (auxiliary loss as in Dynamic-DeepHit); AdamW 1e-3, weight decay 0.05, one-cycle, 30 epochs.
Start of the training streams: with --pdrop a,b (the submitted run) every stream starts S whole minutes late, S uniform on {a..b}; if fewer
than 12 windows would remain, the last 12 are used (see crop).  The GSSC values of the first five windows after the cut still use the earlier
windows.  Without --pdrop (not used in the submission) half of the streams are cut at a random window instead.
With 4 CPU threads a run gives bit-identical weights.
Output: runs/<name>_<f0 ... f4 | all>/seq.pt; for a fold also lp.npz (log posteriors of the held-out windows)."""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import data
SP_ = os.environ["T3_ROOT"] + "/work"           # work/ folder of the work root
from submission import NB, SeqMember

BANDS = {"d": (0.6, 4), "t": (4, 8), "a": (8, 12), "s": (12, 16), "b": (16, 30), "g": (30, 45)}
BIN4 = np.r_[np.zeros(8, int), np.ones(10, int), np.full(42, 2), np.full(61, 3)]        # 121 bins -> the four ranges of the metric (edges at 40, 90 and 300 s)
EDGE = torch.cat([(torch.arange(NB) - 0.5) * 5.0, torch.tensor([1e9])])


def measure_np(X):
    """Windows X (N, 4, 640) -> 40 measures (N, 40) float32 (NaN where flat channels make a value impossible).  Same formulas as submission.seq_measure, in batches with numpy."""
    fq = np.arange(321) * 0.2
    tt = torch.arange(640, dtype=torch.float32) - 319.5
    han = torch.hann_window(640, periodic=False)
    N = len(X)
    P = np.zeros((N, 4, 7), np.float32)
    LL = np.zeros((N, 4), np.float32)
    IQ = np.zeros((N, 4), np.float32)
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


def robust(M, ref):
    """Standardises M with the median and IQR / 1.349 of ref; missing values become 0; clipped to +-5 -> (Z, med, sc)."""
    med = np.nanmedian(ref, 0)
    q = np.nanpercentile(ref, [25, 75], axis=0)
    sc = np.maximum((q[1] - q[0]) / 1.349, 1e-3)
    return np.clip(np.nan_to_num((M - med) / sc, nan=0.0), -5, 5).astype(np.float32), med, sc


def hlg(y):
    """Labels in seconds (n,) -> target distributions over the 121 bins: a Gaussian with sigma 3.75 s integrated over each 5-s bin (HL-Gauss)."""
    c = 0.5 * (1 + torch.erf((EDGE.view(1, -1) - y.view(-1, 1)) / (3.75 * math.sqrt(2))))
    t = c[:, 1:] - c[:, :-1]
    return t / t.sum(1, keepdim=True)


def forward_train(net, x, el, mask):
    """Same computation as SeqMember.forward plus the auxiliary output: (logits (B, L, 121), predicted values of the next window (B, L, din))."""
    e = net.emb(torch.cat([x, (torch.log1p(el) / math.log(301.0)).unsqueeze(-1)], -1))
    h, _ = net.rnn(e)
    L = x.shape[1]
    s = torch.einsum("bld,bmd->blm", net.q(e), net.k(h)) / math.sqrt(h.shape[-1])
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool), diagonal=-1).unsqueeze(0) & mask.unsqueeze(1)
    s = s.masked_fill(~causal, -1e9)
    a = torch.softmax(s, -1) * causal.any(-1, keepdim=True)
    c = torch.einsum("blm,bmd->bld", a, h)
    return net.out(torch.cat([c, e, h], -1)), net.nxt(h)


def batch(seqs, Z, y):
    L = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), L, Z.shape[1])
    el = torch.zeros(len(seqs), L)
    mk = torch.zeros(len(seqs), L, dtype=torch.bool)
    yy = torch.zeros(len(seqs), L)
    for b, s in enumerate(seqs):
        x[b, :len(s)] = torch.from_numpy(Z[s])
        el[b, :len(s)] = torch.arange(len(s)).float()
        mk[b, :len(s)] = True
        yy[b, :len(s)] = torch.from_numpy(y[s])
    return x, el, mk, yy


def loss_of(net, x, el, mk, yy, wbin, beta):
    z, nx = forward_train(net, x, el, mk)
    zf, yf = z[mk], yy[mk]
    kb = torch.clamp(torch.round(yf / 5.0).long(), max=NB - 1)
    w = torch.from_numpy(wbin[BIN4[kb.numpy()]]).float()
    ce = (-(hlg(yf) * torch.log_softmax(zf, -1)).sum(-1) * w).sum() / w.sum()
    m2 = mk[:, 1:] & mk[:, :-1]
    ax = F.smooth_l1_loss(nx[:, :-1][m2], x[:, 1:][m2])
    return ce, ax, ce + beta * ax


PD = None                                          # --pdrop a,b (minutes): every training stream starts S minutes late, because the opening minutes of the sealed recordings are not delivered


def crop(idx, rng):
    """With --pdrop: removes the first S minutes, S uniform on {a..b} (the last 12 windows if fewer would remain).  Without it: half of the
    streams are cut at a random window, keeping at least 12 windows.  The elapsed count starts at 0 after the cut."""
    if PD is not None:
        off = 12 * int(rng.integers(PD[0], PD[1] + 1))
        return idx[off:] if len(idx) - off >= 12 else idx[-12:]
    if rng.random() < 0.5 and len(idx) > 12:
        idx = idx[rng.integers(0, len(idx) - 11):]
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="seq")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--psg", type=int, default=12)            # PSG nights per step
    ap.add_argument("--beta", type=float, default=0.1)        # weight of the auxiliary next-window loss
    ap.add_argument("--gssc", type=int, default=0)                # 1 = adds the 5 GSSC stage probabilities (last 5 columns of work/features/meas.npz) to the 40 measures
    ap.add_argument("--pdrop", default="")                    # 'a,b' in minutes: front cut of the training streams (see crop)
    a = ap.parse_args()
    global PD
    PD = tuple(int(v) for v in a.pdrop.split(",")) if a.pdrop else None
    torch.set_num_threads(4)
    t00 = time.time()
    d = data.load()
    y_all, rec = d["y"].astype(np.float32), d["rec"]
    M = measure_np(d["X"])
    if a.gssc:                                                    # 5 GSSC probabilities for Muse and PSG; checks that the 40 Muse measures equal those in meas.npz
        _mz = np.load(SP_ + "/features/meas.npz")
        assert np.allclose(M, _mz["M_muse"][:, :40], atol=1e-3, equal_nan=True), float(np.nanmax(np.abs(M - _mz["M_muse"][:, :40])))
        M = np.c_[M, _mz["M_muse"][:, 40:45]].astype(np.float32)
    p = data.load_psg()
    yp, recp = p["y"].astype(np.float32), p["rec"]
    assert (np.diff(recp) >= 0).all()
    Mp_ = measure_np(p["X"])
    if a.gssc:
        assert (_mz["rec_psg"] == p["rec"]).all()
        Mp_ = np.c_[Mp_, _mz["M_psg"][:, 40:45]].astype(np.float32)
    Zp, _, _ = robust(*[Mp_] * 2)
    del p
    stp = np.r_[0, np.flatnonzero(np.diff(recp)) + 1]
    pseq = [np.arange(s, s + n) for s, n in zip(stp, np.diff(np.r_[stp, len(Zp)]))]
    kbp = np.minimum(np.rint(yp / 5.0).astype(int), NB - 1)
    cntp = np.bincount(BIN4[kbp], minlength=4)
    st = np.r_[0, np.flatnonzero(np.diff(rec)) + 1]
    starts = {int(rec[s]): np.arange(s, s + n) for s, n in zip(st, np.diff(np.r_[st, len(M)]))}
    kb = np.minimum(np.rint(y_all / 5.0).astype(int), NB - 1)
    k = -1 if a.fold == "all" else int(a.fold)
    ks = 9 if k < 0 else k
    torch.manual_seed(a.seed * 100 + ks)
    rng = np.random.default_rng(a.seed * 100 + ks)
    if k < 0:
        tr, ev = np.arange(len(M)), np.zeros(0, int)
    else:
        tr = np.flatnonzero(data.split(d, k)[rec] == "train")
        ev = np.flatnonzero(data.split(d, data.score_fold(k))[rec] != "train")
    Z, med, sc = robust(M, M[tr])
    cnt = np.bincount(BIN4[kb[tr]], minlength=4)
    wbin = 1.0 / cnt
    wbin = wbin / wbin[BIN4[kb[tr]]].mean()
    wbp = 1.0 / cntp
    wbp = wbp / wbp[BIN4[kbp]].mean()
    net = SeqMember(Z.shape[1])
    rs = np.unique(rec[tr])
    R = 12
    steps = -(-len(rs) // R)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.epochs * steps, pct_start=0.1, anneal_strategy="cos")
    print(f"[seq] {a.name} · fold {a.fold} · Muse recordings {len(rs)} · PSG nights {len(pseq)} ({a.psg} per step) · values per window {Z.shape[1]}", flush=True)
    for ep in range(a.epochs):
        net.train()
        perm = rng.permutation(rs)
        tot = np.zeros(2)
        for i in range(0, len(perm), R):
            ce, ax, loss = loss_of(net, *batch([crop(starts[int(r)], rng) for r in perm[i:i + R]], Z, y_all), wbin, a.beta)
            if a.psg:
                _, _, lp_ = loss_of(net, *batch([crop(pseq[int(j)], rng) for j in rng.integers(0, len(pseq), a.psg)], Zp, yp), wbp, a.beta)
                loss = loss + lp_
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += [ce.item(), ax.item()]
        if ep in (0, 9, 19, a.epochs - 1):
            print(f"  epoch {ep + 1:2d} · cross-entropy {tot[0] / steps:.4f} · next-window loss {tot[1] / steps:.4f} · {time.time() - t00:.0f} s", flush=True)
    net.eval()
    with torch.no_grad():
        net.med.copy_(torch.from_numpy(med.astype(np.float32)))
        net.sc.copy_(torch.from_numpy(sc.astype(np.float32)))
    run = f"runs/{a.name}_{'all' if k < 0 else f'f{k}'}"
    os.makedirs(run, exist_ok=True)
    torch.save({"din": int(Z.shape[1]), "state": net.state_dict(), "med": net.med.clone(), "sc": net.sc.clone(), "gssc": bool(a.gssc)}, f"{run}/seq.pt")
    if k >= 0:
        lp = np.zeros((len(ev), NB), np.float32)
        pos = {int(w_): i for i, w_ in enumerate(ev)}
        with torch.no_grad():
            for r in np.unique(rec[ev]):
                s = starts[int(r)]
                z = net(torch.from_numpy(Z[s]).unsqueeze(0), torch.arange(len(s)).float().unsqueeze(0), torch.ones(1, len(s), dtype=torch.bool))
                lp[[pos[int(w_)] for w_ in s]] = torch.log_softmax(z[0], -1).numpy()
        np.savez(f"{run}/lp.npz", ev=ev, lp=lp.astype(np.float16))
    print(f"[done] {run} · {time.time() - t00:.0f} s", flush=True)


if __name__ == "__main__":
    main()
