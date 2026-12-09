"""Trains every network member: stages 0, 1 and 2 (README sections 1, 5 and 6).  The model is defined in submission.py.

    stage 0   python train.py --fold -1 --name viewpsg --psg pre ...                        60-s window model on public PSG
    stage 1   python train.py --fold all --name viewwinvw ... --init runs/viewpsg_psg       the same network, continued on Muse
    stage 2   python train.py --fold all --name pdnex ... --ctx 48 --freeze 1 --init runs/viewwinvw       context head

Stage 0 of the four encoders other than EEGNeX is started through arch_pretrain.py.  The complete commands are in configs/jobs_all.txt and
their options are explained in README section 9.

Stages 0 and 1 (--ctx 0): batches of 64 views, drawn with replacement with probability proportional to 1 / (training windows in the metric range).
Stage 2 (--ctx 48): one step is 12 Muse streams and 12 PSG sequences; the loss of each window is weighted by 1 / (Muse training windows in its
metric range), with --drw N only after the first N epochs.
Loss: cross-entropy with HL-Gauss targets on 121 bins (sigma 0.75 bins; Farebrother et al. 2024); with --td the target is the distributional
TD(lambda) target of td_target (Maystre and Russo 2022).
Reading table: exact_read (--xread 1).  Time-stretching: vwarp_batch (--vwarp).  Short histories (--rstart): the repeated windows that exist only
at the start of a recording must not become a shortcut for "far from N2".
The weights after the last epoch are used; no recording is used to choose an epoch.  The [done] line scores the validation and test recordings
of the fold, which are held out from training.  With --fold all nothing is held out, and the line scores those of the official split in-sample.
Terms: a window is 5 s of EEG; a view is the encoder input (the current window and the 11 before it, 60 s); a token is the encoder output for one
view (160 values); the metric ranges are [0, 40), [40, 90), [90, 300) and [300, 600] s to first N2; the 121 label bins are 5 s wide; the elapsed
count of a window is the number of windows of its stream before it.
Output: runs/<name>_<psg | f0 ... f4 | all>/weights.pt ({cfg, state}) and pred.npz (predictions for all Muse windows and, for the scored
recordings, with four kinds of corrupted input)."""
import argparse
import math
import os
import time

import numpy as np
import torch

import data
import eval as board
from submission import NB, STEP, TMAX, Net, spectral, view_index

torch.backends.cudnn.allow_tf32 = False         # true fp32 (no TF32), as in submission.Model; submit.py checks the stored GPU predictions against the CPU stream of the zip (tolerance 0.05 s)
torch.backends.cuda.matmul.allow_tf32 = False
SIGMA = 0.75 * STEP
PLATE = None                                   # --plate p,lo,hi: with probability p a stage-2 sequence is only the last L ~ U{lo..hi} windows before first N2 (late entry)
PDROP = None                                    # --pdrop a,b: stage-2 Muse sequences start S whole minutes after the first window of the recording, S ~ U{a..b} (front cut); the PSG sequences get the lengths of these sequences (train_records)


# Metric range 0–3 of a label in seconds: [0, 40), [40, 90), [90, 300), [300, 600].
def bin_of(y):
    return np.searchsorted(board.EDGES[1:-1], y, side="right")


def hlg_target(y, nb=NB):
    """y (B,) seconds -> (B, nb): N(y, σ²) integrated over the bins [5k − 2.5, 5k + 2.5) and renormalised (nb = 121)."""
    edges = torch.arange(nb + 1, device=y.device) * STEP - STEP / 2
    cdf = torch.special.ndtr((edges - y.unsqueeze(-1)) / SIGMA)
    p = cdf[:, 1:] - cdf[:, :-1]
    return p / p.sum(-1, keepdim=True)


def metric_weight(y, rec):
    """Metric weight of each window, W_b / (n_rb · S_r): the weight of the metric range divided by the number of windows of that range in the
    recording and by the sum of the weights of the non-empty ranges."""
    b = bin_of(y)
    a = np.zeros(len(y))
    for r in np.unique(rec):
        j = np.flatnonzero(rec == r)
        n = np.bincount(b[j], minlength=4)
        a[j] = board.WEIGHTS[b[j]] / (n[b[j]] * board.WEIGHTS[n > 0].sum())
    return a


# Reading weights without the elapsed count (NB,), used when --xread is 0 (stages 0 and 1): per label bin, the mean metric weight of the
# training windows divided by their mean loss weight (emph), scaled to a maximum of 1.
def read_weights(y, rec, emph):
    k = np.rint(y / STEP).astype(int)
    cnt = np.bincount(k, minlength=NB).clip(min=1)
    a = np.bincount(k, weights=metric_weight(y, rec), minlength=NB) / cnt
    s = np.bincount(k, weights=emph, minlength=NB) / cnt
    w = np.where(s > 0, a / np.where(s > 0, s, 1.0), 0.0)
    return torch.tensor(w / w.max(), dtype=torch.float32)


def bin_weights(n):
    """Metric weight of one window in each of the four metric ranges, for a recording of n windows (4,).  The last window is 0–5 s before first N2,
    so the ranges hold up to 8, 10 and 42 windows and the remaining n − 60."""
    cnt = np.array([min(n, 8), np.clip(n - 8, 0, 10), np.clip(n - 18, 0, 42), max(n - 60, 0)])
    return np.where(cnt > 0, board.WEIGHTS / (np.maximum(cnt, 1) * board.WEIGHTS[cnt > 0].sum()), 0.0)


def exact_read(y, rec, emph, nb=NB):
    """Reading table (TMAX, nb): for elapsed count t and candidate bin k, the metric weight that a window with label bin k has in a recording
    of t + k + 1 windows, divided by the mean training loss weight of bin k (emph).  For the last bin (600 s or more) the weight is averaged
    over the complete training recordings with at least t + nb windows; if there is none, a recording of t + nb windows is used.
    y = labels clipped at 600 s; nb = number of bins of the head (121)."""
    k = np.rint(y / STEP).astype(int)
    s = np.bincount(k, weights=emph, minlength=NB) / np.bincount(k, minlength=NB).clip(min=1)
    s = np.r_[s, np.full(nb - NB, s[-1])]
    n_tr = np.bincount(rec)[np.unique(rec)]
    kb = bin_of(np.arange(nb) * STEP)
    A = np.zeros((TMAX, nb))
    for t in range(TMAX):
        A[t, :-1] = [bin_weights(t + j + 1)[kb[j]] for j in range(nb - 1)]
        big = n_tr[n_tr >= t + nb]
        A[t, -1] = np.mean([bin_weights(n)[3] for n in big]) if len(big) else bin_weights(t + nb)[3]
    w = np.where(s > 0, A / np.where(s > 0, s, 1.0), 0.0)
    return torch.tensor(w / w.max(), dtype=torch.float32)


def augment_seq(X, sid, t, p=0.5, pre=0):
    """Synthetic corruption that persists along a sequence (as eval.corrupt): for each sequence, with probability p, one kind, one channel and one
    start t0 are drawn.  Dropped channel, flat value and impedance change (gain, noise, mains line; values fixed per sequence) are applied to
    that channel in every window with t >= t0; motion bumps are added to all four channels in 15 % of these windows.
    X (M, 4, 640), sid (M,) sequence number, t (M,) window position in the sequence.
    t0 ~ U{tmin − pre, ..., tmax}; pre > 0 allows a corruption that began before the first window of the sequence."""
    dev, M = X.device, len(X)
    S = int(sid.max()) + 1
    X = X.clone()
    t = t.float()
    tmin = torch.full((S,), math.inf, device=dev).scatter_reduce(0, sid, t, "amin")
    tmax = torch.full((S,), -math.inf, device=dev).scatter_reduce(0, sid, t, "amax")
    lo = tmin - pre
    t0 = lo + torch.floor(torch.rand(S, device=dev) * (tmax - lo + 1))
    on = torch.rand(S, device=dev) < p
    kind = torch.randint(0, 4, (S,), device=dev)
    ch = torch.randint(0, 4, (S,), device=dev)
    U = lambda n, lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
    hit = on[sid] & (t >= t0[sid])
    k = kind[sid]
    tt = torch.arange(640, device=dev) / 128.0
    j = torch.nonzero(hit & (k == 0)).squeeze(1)
    X[j, ch[sid[j]]] = 0.0
    j = torch.nonzero(hit & (k == 1)).squeeze(1)
    X[j, ch[sid[j]]] = (torch.randn(S, device=dev) * 100)[sid[j]].unsqueeze(-1).expand(-1, 640)
    j = torch.nonzero(hit & (k == 2)).squeeze(1)
    if len(j):
        q = sid[j]
        gain = torch.exp(U(S, math.log(0.5), math.log(2.0)))[q].unsqueeze(-1)
        sig, amp, ph = U(S, 10, 50)[q].unsqueeze(-1), U(S, 0, 30)[q].unsqueeze(-1), U(S, 0, 2 * math.pi)[q].unsqueeze(-1)
        f = torch.where(torch.rand(S, device=dev) < 0.5, 50.0, 60.0)[q].unsqueeze(-1)
        c = ch[q]
        X[j, c] = X[j, c] * gain + torch.randn(len(j), 640, device=dev) * sig + amp * torch.sin(2 * math.pi * f * tt + ph)
    j = torch.nonzero(hit & (k == 3) & (torch.rand(M, device=dev) < 0.15)).squeeze(1)
    n = len(j)
    if n:
        dur = U(n, 0.5, 2.0).unsqueeze(-1)
        t0 = torch.rand(n, 1, device=dev) * (5 - dur)
        env = ((tt >= t0) & (tt < t0 + dur)) * torch.sin(math.pi * (tt - t0) / dur) ** 2
        bump = U(n, 100, 500).unsqueeze(-1) * env * torch.sin(2 * math.pi * U(n, 1, 3).unsqueeze(-1) * (tt - t0))
        X[j] += bump.unsqueeze(1) * torch.empty(n, 4, 1, device=dev).uniform_(0.5, 1.5)
    return X


# Cross-entropy between the HL-Gauss target of y (or tgt) and softmax(z), averaged with the window weights w.
def loss_fn(z, y, w=None, tgt=None):
    t = hlg_target(y, z.shape[-1]) if tgt is None else tgt
    lp = torch.log_softmax(z, -1)
    e = -(t * lp).sum(-1)
    return e.mean() if w is None else (w * e).sum() / w.sum()


@torch.no_grad()
def td_target(p, y, lens, lam):
    """--td λ: distributional TD(λ) target (the survival TD of Maystre & Russo 2022, written for the 121 bins).  From one window to the next the label
    falls by exactly 5 s = one bin (the top bin, 600 s, absorbs), so the prediction for the next window, shifted by one bin, is a one-step target
    for this window.  Every sequence of a step ends with the last window of its recording; with m = number of windows left to that end:
        target_t = B_t + λ^m hlg(y_t),   B_t = shift[(1 − λ) p_{t+1} + λ B_{t+1}],   B_end = 0
    p = softmax of the same forward pass, without gradient.  B_t has mass 1 − λ^m."""
    M, L = len(lens), max(lens)
    n = torch.as_tensor(lens, device=p.device)
    row = torch.repeat_interleave(torch.arange(M, device=p.device), n)
    m = n[row] - 1 - torch.cat([torch.arange(k, device=p.device) for k in lens])
    col = L - 1 - m                                 # aligned at the end
    P = p.new_zeros(M, L, p.shape[-1])
    P[row, col] = p
    B = p.new_zeros(M, L, p.shape[-1])
    for c in range(L - 2, -1, -1):
        q = (1 - lam) * P[:, c + 1] + lam * B[:, c + 1]
        B[:, c, 1:] = q[:, :-1]
        B[:, c, -1] += q[:, -1]
    return B[row, col] + lam ** m.unsqueeze(-1).float() * hlg_target(y, p.shape[-1])


@torch.no_grad()
def predict(net, X, rec, dev):
    """Predicted seconds for all windows.  Each recording is processed as one sequence, causally from its first window, and the elapsed count
    starts there (same values as in streaming, up to float32 rounding)."""
    net.eval()
    out = np.zeros(len(X), np.float32)
    put = lambda j: torch.nan_to_num(torch.from_numpy(X[j]).to(dev), nan=0.0, posinf=0.0, neginf=0.0)  # same clean-up as Model.predict
    st = np.r_[0, np.flatnonzero(np.diff(rec)) + 1]
    e = np.arange(len(rec)) - np.repeat(st, np.diff(np.r_[st, len(rec)]))     # elapsed window count
    pos = lambda j: torch.from_numpy(e[j]).to(dev)
    rs = np.unique(rec)
    for i in range(0, len(rs), 16):
        j = np.flatnonzero(np.isin(rec, rs[i:i + 16]))
        lens = np.bincount(rec[j])[rs[i:i + 16]].tolist()
        out[j] = net.seconds(net.logits(put(j), lens), pos(j)).cpu().numpy()
    return out


def view_batch(net, a, X, V_all, s_all, idx):
    """Batch of views idx (B,) for stage 0, and for stage 1 without --vwarp (with --vwarp, as in the submitted stage-1 runs, vwarp_batch builds
    every batch) -> logits (B, 121).  --rstart q: with probability q the history inside the view is cut to m ~ U{0, ..., K−1} windows; the
    slots before it repeat the first kept window, as at the start of a stream.  The corruption persists along the view (augment_seq)."""
    K, B, dev = net.cfg["view"], len(idx), idx.device
    v = V_all[idx]
    if a.rstart:
        cut = torch.rand(B, device=dev) < a.rstart
        hh = torch.randint(0, K, (B,), device=dev)
        v = torch.maximum(v, torch.where(cut, torch.maximum(s_all[idx], idx - hh), s_all[idx]).view(-1, 1))
    xs = X[v.reshape(-1)].float()                   # PSG windows are stored as float16
    if a.aug:
        xs = augment_seq(xs, torch.arange(B, device=dev).repeat_interleave(K), v.reshape(-1), pre=K - 1)
    fw = net.front(xs).view(B, K, 4, 640)
    first = v == v[:, :1]
    fw = torch.where(first.view(B, K, 1, 1), fw[torch.arange(B, device=dev), first.sum(1) - 1].unsqueeze(1), fw)
    h = net.embed(fw.permute(0, 2, 1, 3).reshape(B, 4, -1))
    return net.out(h)


def vwarp_batch(net, a, X, s_all, T_all, idx, yb):
    """--vwarp p (stage 1): with probability p a view is read at speed r ~ logU(0.5, 2); r = 1 gives the view of view_batch.  Slot k is taken at position
    q_k = e − r (K − 1 − k) (e = elapsed window count), rounded to half windows (u + 0.5 = second half of window u and first half of window
    u + 1); positions before the start of the recording repeat the first slot.  The signal inside a slot is not resampled: a slot is
    always 5 s of the recording at 128 Hz, and only the spacing of the 12 slots changes.  Label: clip((T − 5 e) / r, 0, 600) with T = seconds from
    the first window to first N2, i.e. a night that passes through the same states r times as fast.  Short histories (--rstart, m slots = m r
    windows) and corruption as in view_batch.
    -> (logits (B, 121), labels (B,) (unchanged for views that are not stretched))"""
    K, B, dev = net.cfg["view"], len(idx), idx.device
    s = s_all[idx]
    e = (idx - s).float()
    on = torch.rand(B, device=dev) < a.vwarp
    r = torch.where(on, torch.empty(B, device=dev).uniform_(math.log(0.5), math.log(2.0)).exp(), torch.ones(B, device=dev))
    q2 = torch.round((e.view(-1, 1) - r.view(-1, 1) * torch.arange(K - 1, -1, -1, device=dev)) * 2)   # in half windows; the last slot is 2 e
    lo2 = torch.zeros(B, device=dev)
    if a.rstart:
        cut = torch.rand(B, device=dev) < a.rstart
        hh = torch.randint(0, K, (B,), device=dev)
        lo2 = torch.where(cut, torch.round((e - hh * r) * 2), lo2)
    q2 = torch.maximum(q2, lo2.clamp(min=0).view(-1, 1)).long()
    v = (s.view(-1, 1) + q2 // 2).reshape(-1)
    hb = (q2 % 2 == 1).reshape(-1)
    xs = X[v].float()
    if hb.any():
        xs[hb] = torch.cat([xs[hb][..., 320:], X[v[hb] + 1][..., :320].float()], -1)
    if a.aug:
        xs = augment_seq(xs, torch.arange(B, device=dev).repeat_interleave(K), (q2 / (2 * r.view(-1, 1))).reshape(-1),
                         pre=K - 1)
    fw = net.front(xs).view(B, K, 4, 640)
    first = q2 == q2[:, :1]
    fw = torch.where(first.view(B, K, 1, 1), fw[torch.arange(B, device=dev), first.sum(1) - 1].unsqueeze(1), fw)
    yw = ((T_all[idx] - 5 * e) / r).clamp(0, 600)
    h = net.body(net.vnorm(fw.permute(0, 2, 1, 3).reshape(B, 4, -1)))
    return net.out(h), torch.where(on, yw, yb)


def train_windows(net, a, X, y, b, dev, g, rec):
    """Stages 0 and 1: each epoch draws len(y) views with replacement, with probability proportional to 1 / (training windows in the metric range), in
    batches of 64."""
    w = torch.from_numpy(1.0 / np.bincount(b)[b])                  # 1 / (training windows in the metric range)
    K = net.cfg["view"]
    st = np.r_[0, np.flatnonzero(np.diff(rec)) + 1]                # first window of each recording
    assert len(st) == len(np.unique(rec)), "recordings are not contiguous"
    n = np.diff(np.r_[st, len(rec)])
    V_all = view_index(n, K, dev)                                  # view indices of each window (before the start of the recording the first window is repeated)
    s_all = torch.from_numpy(np.repeat(st, n)).to(dev)
    print(f"  view {K} windows · recordings {len(st)} · short histories {a.rstart}", flush=True)
    if a.vwarp:                                     # T of each window's recording: the label of window e is clip(T − 5 e, 0, 600)
        y_np = y.cpu().numpy()
        T_np = np.zeros(len(y_np), np.float32)
        for s0, m in zip(st, n):
            yy = y_np[s0:s0 + m]
            i0 = int(np.flatnonzero(yy < 600)[0])
            T_np[s0:s0 + m] = 5 * i0 + float(yy[i0])
            assert np.abs(np.clip(T_np[s0] - 5 * np.arange(m), 0, 600) - yy).max() < 1e-3
        T_all = torch.from_numpy(T_np).to(dev)
        print(f"  time-stretching inside the view · probability {a.vwarp} · r ~ logU(0.5, 2)", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=a.wd)
    steps = -(-len(y) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=a.epochs * steps,
                                                pct_start=0.1, anneal_strategy="cos")
    if a.wd != 0.05:
        print(f"  window stage AdamW · wd {a.wd} · peak lr 1e-4", flush=True)
    for ep in range(a.epochs):
        net.train()
        t0, tot = time.time(), 0.0
        order = torch.multinomial(w, len(y), replacement=True, generator=g).to(dev)
        for idx in order.split(64):
            yb = y[idx]
            if a.vwarp:
                z, yb = vwarp_batch(net, a, X, s_all, T_all, idx, yb)
            else:
                z = view_batch(net, a, X, V_all, s_all, idx)
            loss = loss_fn(z, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        print(f"  epoch {ep + 1:2d} · loss {tot / len(y):.4f} · {time.time() - t0:.0f} s", flush=True)


def crop_start(j, rng):
    """--crop 1: the windows of a stage-2 Muse sequence, taken from the windows j of one recording (always with --pdrop)."""
    if PLATE is not None and rng.random() < PLATE[0]:   # late entry (--plate): only the last L windows; the elapsed count starts at 0 there
        L = int(rng.integers(PLATE[1], PLATE[2] + 1))
        return j[-L:] if len(j) > L else j
    off = int(rng.integers(PDROP[0], PDROP[1] + 1)) * 12    # front cut (--pdrop): start S ~ U{a..b} minutes late, as the opening minutes of the sealed recordings are not delivered; keep at least 12 windows
    return j[off:] if len(j) - off >= 12 else j[-12:]


def view_head(net, a, vparts, X, Xp, dev):
    """Stage 2 (frozen encoder): tokens for the sequences of one step.  vparts: per sequence (source 0 Muse / 1 PSG, window indices).
    The windows from the first to the last window of each sequence are loaded, one gain per sequence and channel (--gain) and a persistent
    corruption (--aug, augment_seq) are applied, and each window gets the view of its last K windows; before the first window of the sequence
    that window is repeated, as at the start of a stream.
    -> tokens h (N, EMB), spectral values s of the current window (None without --spec)"""
    with torch.no_grad():
        K = net.cfg["view"]
        W, sid, tt, rows, o = [], [], [], [], 0
        for q, (src, idx) in enumerate(vparts):
            A = Xp if src else X
            lo = int(idx.min())
            nf = int(idx.max()) - lo + 1
            W.append(A[lo:lo + nf].float())
            tt.append(torch.arange(nf, device=dev, dtype=torch.float32))
            sid.append(torch.full((nf,), q, device=dev))
            r = (torch.from_numpy(idx - lo).to(dev).view(-1, 1) - (K - 1) + torch.arange(K, device=dev)).clamp(min=0)
            rows.append(o + r)
            o += nf
        W, sid, tt, V = torch.cat(W), torch.cat(sid), torch.cat(tt), torch.cat(rows)
        if a.gain:
            W = W * torch.exp(torch.empty(len(vparts), 4, 1, device=dev).uniform_(math.log(0.5), math.log(2.0)))[sid]   # one gain per sequence and channel (0.5–2, log-uniform)
        if a.aug:
            W = augment_seq(W, sid, tt)    # corruption probability 0.5 (the default of augment_seq)
        Fw = net.front(W)
        h = net.tokens(Fw, V)
        s = net.spec_feat(net.prep(W[V[:, -1]])) \
            if net.cfg["spec"] else None
    return h, s


def train_records(net, a, X, y, b, rec, tr, dev, g, psg=None):
    """Stage 2: trains the context head.  One step is 12 Muse sequences (crop_start) and, with --psg mix, 12 PSG sequences.  A PSG sequence is the last L
    windows of a PSG night with at least L windows, with L drawn from the lengths of the Muse sequences (n_pool; with --plate, with probability p,
    from its range), so that the elapsed count relates to the time left as in Muse."""
    w_all = np.zeros(len(b), np.float32)
    w_bin = 1.0 / np.bincount(b[tr], minlength=4)      # loss weight of a metric range: 1 / training windows in the range
    w_all[tr] = w_bin[b[tr]]
    w_bin /= w_all[tr].mean()
    w_all = torch.from_numpy(w_all / w_all[tr].mean()).to(dev)
    rs = np.unique(rec[tr])
    starts = {r: np.flatnonzero(rec == r) for r in rs}
    n_pool = np.array([len(starts[r]) for r in rs])
    if PDROP is not None:                           # lengths of the front-cut Muse sequences (every recording and every S; at least 12 windows); the PSG sequence lengths are drawn from them
        n_pool = np.array([max(n - 12 * s, 12) for n in n_pool for s in range(PDROP[0], PDROP[1] + 1)])
        print(f"  [pdrop] sequences without their first {PDROP[0]}–{PDROP[1]} minutes · median length {np.median(n_pool):.0f} windows (uncut {np.median([len(starts[r]) for r in rs]):.0f})", flush=True)
    if PLATE is not None:                           # prints the length distribution with a separate random generator (the training generator is not touched)
        _r = np.random.default_rng(12345)
        _l = np.array([len(crop_start(starts[r], _r)) for r in rs for _ in range(3)])
        print(f"  [plate] late entry · probability {PLATE[0]} · last {PLATE[1]}–{PLATE[2]} windows → median sequence length {np.median(_l):.0f} windows · share below 36 windows {np.mean(_l < 36):.3f} · below 12 windows {np.mean(_l < 12):.3f}", flush=True)
    rng = np.random.default_rng(a.seed)
    if psg is not None:
        Xp, yp = torch.from_numpy(psg["X"]).to(dev), torch.from_numpy(psg["y"]).to(dev)
        wp = torch.from_numpy(w_bin[bin_of(psg["y"])].astype(np.float32)).to(dev)
        sp = np.r_[0, np.flatnonzero(np.diff(psg["rec"])) + 1]
        np_p = np.diff(np.r_[sp, len(psg["y"])])
        print(f"  PSG sequences mixed in · recordings {len(sp)} · windows {len(yp)}", flush=True)
    is_enc = lambda n: n.startswith(("body.", "out."))
    for n, p in net.named_parameters():             # the encoder and its output layer stay fixed (--freeze 1); only the context head is trained
        p.requires_grad_(not is_enc(n))
    head = [p for n, p in net.named_parameters() if not is_enc(n)]
    opt = torch.optim.AdamW(head, lr=1e-3, weight_decay=a.wd)
    R = 12
    steps = -(-len(rs) // R)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.epochs * steps,
                                                pct_start=0.1, anneal_strategy="cos")
    if a.drw:
        print(f"  [loss options] drw {a.drw}", flush=True)
    for ep in range(a.epochs):
        net.train()
        net.body.eval()
        t0, tot, cnt = time.time(), 0.0, 0
        perm = rs[torch.randperm(len(rs), generator=g).numpy()]
        for i in range(0, len(perm), R):
            seqs = [crop_start(starts[r], rng) if a.crop else starts[r] for r in perm[i:i + R]]
            idx = torch.from_numpy(np.concatenate(seqs)).to(dev)
            yb, wb = y[idx], w_all[idx]
            vparts = [(0, s) for s in seqs]
            lens = [len(s) for s in seqs]
            if psg is not None:
                ps = []
                for _ in range(R):                     # PSG sequences per step: R = 12 as for Muse
                    L = int(rng.integers(PLATE[1], PLATE[2] + 1)) if (PLATE is not None and rng.random() < PLATE[0]) else int(rng.choice(n_pool))
                    q = np.flatnonzero(np_p >= L)
                    k = int(q[rng.integers(len(q))])
                    ps.append(np.arange(sp[k] + np_p[k] - L, sp[k] + np_p[k]))
                ip = torch.from_numpy(np.concatenate(ps)).to(dev)
                yb, wb = torch.cat([yb, yp[ip]]), torch.cat([wb, wp[ip]])
                vparts += [(1, s) for s in ps]
                lens += [len(s) for s in ps]
            h, s = view_head(net, a, vparts, X, Xp if psg is not None else None, dev)   # gain, corruption and tokens
            z = net.head_logits(h, lens, s)
            tgt = td_target(torch.softmax(z.detach(), -1), yb, lens, a.td) if a.td < 1 else None
            if a.drw and ep < a.drw:                # --drw (deferred re-weighting, Cao et al. 2019): no loss weights during the first drw epochs, the weights of the metric ranges afterwards
                wb = torch.ones_like(wb)
            loss = loss_fn(z, yb, wb, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head, 1.0)
            opt.step()
            sched.step()
            tot, cnt = tot + loss.item(), cnt + 1
        print(f"  epoch {ep + 1:2d} · loss {tot / cnt:.4f} · {time.time() - t0:.0f} s", flush=True)


def main():
    # The options are described in README section 9.
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="-1")             # −1: official split of the kit · 0–4: cross-validation fold · all: every recording (final models)
    ap.add_argument("--gpu", type=int, default=0)           # CUDA device index (−1 = CPU)
    ap.add_argument("--seed", type=int, default=0)          # seed of the PyTorch and NumPy generators
    ap.add_argument("--arch", default="")               # encoder architecture (submission.ARCHS; empty = EEGNeX)
    ap.add_argument("--name", default="nexhlg")             # run name (folder runs/<name>_<tag>)
    ap.add_argument("--aug", type=int, default=0)           # 1: synthetic corruption with probability 0.5 per view or sequence (augment_seq)
    ap.add_argument("--guard", type=int, default=0)         # 1: clean-up before the spectral values (NaN / inf to 0, channel mean removed, flat channels to 0); the front end always applies it
    ap.add_argument("--ctx", type=int, default=0)           # positions that each attention layer of the context head sees, the current one included (0 = no head)
    ap.add_argument("--freeze", type=int, default=0)        # must be 1 with --ctx: stage 2 trains only the context head; the encoder and its output layer stay fixed
    ap.add_argument("--crop", type=int, default=0)          # 1: stage-2 sequences are cut by crop_start (needs --pdrop)
    ap.add_argument("--gain", type=int, default=0)          # 1: random gain per sequence and channel in stage 2
    ap.add_argument("--psg", default="", choices=["", "pre", "mix"])  # pre: train on the PSG windows only (stage 0) · mix: 12 PSG sequences in every stage-2 step
    ap.add_argument("--init", default="")                   # run to start from (folder, or name without the fold tag)
    ap.add_argument("--xread", type=int, default=0)         # 1: reading table by elapsed count (exact_read)
    ap.add_argument("--spec", type=int, default=0, choices=[0, 1, 2, 3])  # 1: spectral values of the current window in the head tokens (2, 3: also their running mean, or their mean over the first minute)
    ap.add_argument("--srob", type=int, default=0, choices=[0, 1])  # 1: per channel pair the minimum over the live channels instead of the mean
    ap.add_argument("--fine", type=int, default=0, choices=[0, 1, 2, 3, 4])   # 1: 1-Hz bands (1–40 Hz) and two centroids; 2–4 add coherence, within-window SD or 40–56 Hz (submission.spectral)
    ap.add_argument("--epochs", type=int, default=0)        # 0 = 40 in stages 0 and 1, 30 in stage 2
    ap.add_argument("--warp", type=int, default=0, choices=[0])     # 0 in all stage-2 commands (no time-stretching of the stage-2 sequences); no other value exists
    ap.add_argument("--td", type=float, default=1.0)        # λ of the TD(λ) target (1 = labels only)
    ap.add_argument("--view", type=int, default=12)         # windows in the encoder input (12 = 60 s)
    ap.add_argument("--front", type=int, default=1, choices=[1, 2])      # 1: front end per window (Net.front: detrend, 35 Hz low-pass, robust scaling, clip at ±20) · 2: scaling per view (Net.vnorm)
    ap.add_argument("--tdep", type=int, default=0)          # additional dilated convolution blocks of EEGNeX
    ap.add_argument("--sd", type=float, default=0.0)        # their stochastic depth
    ap.add_argument("--rstart", type=float, default=0.0)    # probability of a shortened history inside a view (stages 0 and 1)
    ap.add_argument("--vwarp", type=float, default=0.0)          # probability of time-stretching a view in stage 1 (vwarp_batch)
    ap.add_argument("--hdim", type=int, default=64)              # width of the context head (dim of submission.Net; 4 attention heads)
    ap.add_argument("--hlayers", type=int, default=2)            # number of attention layers of the context head
    ap.add_argument("--plate", default="")                       # p,lo,hi: late entry; with probability p a stage-2 sequence is only the last lo–hi windows before first N2
    ap.add_argument("--pdrop", default="")                       # a,b in minutes: front cuts in stage 2, as the opening minutes of the sealed recordings are not delivered (announcement of 16 November)
    ap.add_argument("--wd", type=float, default=0.05)            # AdamW weight decay
    ap.add_argument("--drw", type=int, default=0)                     # deferred re-weighting (Cao et al. 2019): no loss weights during the first N epochs (N = this value), the weights of the metric ranges afterwards (0 = off)
    a = ap.parse_args()
    global PDROP, PLATE
    assert a.view >= 1, "--view must be at least 1"
    if a.plate:
        _p = a.plate.split(",")
        PLATE = (float(_p[0]), int(_p[1]), int(_p[2]))
        assert 0 < PLATE[0] < 1 and 1 <= PLATE[1] <= PLATE[2] and a.ctx and a.crop and a.pdrop, "--plate only for context heads with --pdrop"
    if a.drw:
        assert a.ctx, "--drw only for the context head"
    if a.pdrop:
        lo, hi = (int(v) for v in a.pdrop.split(","))
        assert 0 <= lo <= hi and a.ctx and a.crop, "--pdrop needs --ctx and --crop 1"
        PDROP = (lo, hi)
    assert not a.crop or a.pdrop, "--crop 1 needs --pdrop"
    a.epochs = a.epochs or (30 if a.ctx else 40)
    a.fold = data.NF if a.fold == "all" else int(a.fold)
    tag = "psg" if a.psg == "pre" else "off" if a.fold < 0 else "all" if a.fold >= data.NF else f"f{a.fold}"
    run = f"runs/{a.name}_{tag}"
    os.makedirs(run, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = torch.device("cpu") if a.gpu < 0 else torch.device(f"cuda:{a.gpu}")

    d = data.load()
    lab = data.split(d, a.fold)[d["rec"]]
    tr = np.flatnonzero(lab == "train")
    X = torch.from_numpy(d["X"]).to(dev)
    y = torch.from_numpy(d["y"]).to(dev)
    b = bin_of(d["y"])
    g = torch.Generator().manual_seed(a.seed)

    assert a.spec or not a.srob, "--srob needs --spec"
    assert 0.0 < a.td <= 1.0 and (a.td == 1.0 or a.ctx), "--td only for a distributional context head"
    assert not a.rstart or not a.ctx, "--rstart only in stages 0 and 1"
    assert not a.ctx or a.freeze, "a context head needs --freeze 1"
    assert 0.0 <= a.vwarp < 1.0 and (not a.vwarp or (not a.ctx and a.psg != "pre")), "--vwarp only in stage 1"
    assert (a.hdim, a.hlayers) == (64, 2) or (a.ctx and a.hdim > 0 and a.hdim % 4 == 0 and a.hlayers > 0), \
        "--hdim and --hlayers only for a context head (width divisible by the 4 heads)"
    net = Net(ctx=a.ctx, guard=a.guard, xread=a.xread, spec=a.spec, srob=a.srob,
              fine=a.fine, view=a.view, front=a.front, tdep=a.tdep, sd=a.sd,
              dim=a.hdim, layers=a.hlayers, arch=a.arch).to(dev)
    if a.init:
        f = f"{a.init}/weights.pt" if os.path.exists(f"{a.init}/weights.pt") else f"{a.init}_{tag}/weights.pt"
        ck = torch.load(f, map_location=dev, weights_only=True)
        # the starting checkpoint must have the same encoder settings and neither of the variants fro and coarse of submission.Net, which this script does not train
        assert all(ck["cfg"].get(k, 0) == getattr(a, k) for k in ("view", "front", "tdep")) and ck["cfg"].get("fro", 0) == 0, ("encoder configuration", ck["cfg"])
        assert ck["cfg"].get("coarse", 0) == 0, ("coarse-branch configuration", ck["cfg"])
        missing, extra = net.load_state_dict({k: v for k, v in ck["state"].items() if k != "wtab"}, strict=False)
        assert not extra and all(not k.startswith(("body.", "out.")) for k in missing), \
            (missing, extra)
    if a.psg == "pre":                              # stage 0: pretraining on the public PSG windows only (one run, independent of the folds)
        p = data.load_psg()
        bp = bin_of(p["y"])
        net.wread.copy_(read_weights(p["y"], p["rec"], 1.0 / np.bincount(bp)[bp]).to(dev))
        print(f"[train] {run} · {vars(a)} · PSG recordings {len(p['name'])} · windows {len(bp)}", flush=True)
        train_windows(net, a, torch.from_numpy(p["X"]).to(dev), torch.from_numpy(p["y"]).to(dev), bp, dev, g, p["rec"])
        del p
    else:
        emph = 1.0 / np.bincount(b[tr])[b[tr]]      # the reading table takes the same loss weights out again
        net.wread.copy_(read_weights(d["y"][tr], d["rec"][tr], emph).to(dev))
        if net.cfg["xread"]:
            net.wtab.copy_(exact_read(d["y"][tr], d["rec"][tr], emph, net.nbx).to(dev))
        if net.cfg["spec"]:                         # standardisation of the spectral values: median and IQR / 1.349 over the training windows (clean input, after the guard)
            with torch.no_grad():
                put = lambda j: torch.nan_to_num(X[torch.from_numpy(j).to(dev)], nan=0.0, posinf=0.0, neginf=0.0)
                Sf = torch.cat([spectral(net.prep(put(tr[i:i + 4096])), net.cfg["srob"], net.cfg["fine"])
                                for i in range(0, len(tr), 4096)])
                q = torch.quantile(Sf, torch.tensor([0.25, 0.5, 0.75], device=dev), dim=0)
            net.fmu.copy_(q[1])
            net.fsd.copy_(((q[2] - q[0]) / 1.349).clamp(min=1e-3))
            del Sf
        print(f"[train] {run} · {vars(a)} · training windows {len(tr)}", flush=True)
        if a.ctx:
            train_records(net, a, X, y, b, d["rec"], tr, dev, g, data.load_psg() if a.psg else None)
        else:
            trm = torch.from_numpy(tr).to(dev)
            train_windows(net, a, X[trm], y[trm], b[tr], dev, g, d["rec"][tr])

    torch.save({"cfg": net.cfg, "state": net.state_dict()},
               f"{run}/weights.pt")
    out = {"pred": predict(net, d["X"], d["rec"], dev), "fold": a.fold}
    ev = np.flatnonzero(data.split(d, data.score_fold(a.fold))[d["rec"]] != "train")
    for k in board.KINDS:  # predictions with corrupted input
        p = np.full(len(d["y"]), np.nan, np.float32)
        p[ev] = predict(net, board.corrupt(d["X"][ev], d["rec"][ev], k), d["rec"][ev], dev)
        out[f"pred_{k}"] = p
    np.savez(f"{run}/pred.npz", **out)
    _, s = board.run_scores(d, run)
    c, cr = s["clean"], s["corr"]
    print(f"[done] {run} · W-bMAE val {c['val']:.3f} · test {c['test']:.3f} · MACRO {c['macro']:.3f}"
          f" · corrupted MACRO {cr['macro']:.3f} (" + " · ".join(f"{k} {s[k]['macro']:.2f}" for k in board.KINDS) + ")",
          flush=True)


if __name__ == "__main__":
    main()
