"""S2 campaign, agent a (2026-11-14): SIGNED SLOW-PATH member family (linear baselines + small neural nets).

Hypothesis (docs/S2_CAMPAIGN_1114.md, docs/PROTOCOL_IDEAS_1112.md): the signed low-frequency time course (gaze-linked slow
potentials, feedback onset at sample 240) carries class information that the 53 power / covariance members do not see.
The existing member sp_sl8_ea_hp reads it with a logistic regression on 41 x 8 bin means. This module reads it "properly":

  input  one window (41, 480) @ 120 Hz -> alignment (raw | ea, exactly as xe1_conn / xp_slow) -> optional derivations ->
         optional per-window baseline (dm: mean removed, dt: linear trend removed) -> linear operator F (480 -> T'):
         reflect-padded Hamming windowed-sinc low-pass at fc Hz followed by block means of q samples (fc None = plain bins)
         -> per-session standardisation of every (channel, time) value: training = session statistics, test = causal
         running statistics with the training prior (n0 = 8), i.e. xe1_conn.stream_std ("ft") or the same mean with one
         scale per channel ("ch") -> optional clipping.
  model  lin  : lr | slda on the flattened (C', T') values or on a temporal basis (first K DCT-II coefficients per channel)
         net  : small torch nets on (C', T'): scn (spatial 1x1 conv + temporal conv blocks, timing kept, no squaring),
                tcn (dilated residual temporal convs), gru (spatial projection + GRU), bil (low-rank bilinear = "linear net").
                Seeds 5k .. 5k + nseed - 1 for seed set k; the member is the logit average of the seed nets and is exported
                as ONE linear head: feat = concatenated penultimate features, W = concatenated last layers / nseed, b = mean.
  output results/xform/e/s2a_<name>/k<k>_<p>.npz in the xe_eval dump format (probs (n, 1, 3), rows, names, grp, kinds,
         head_ids, feat_0, W_0, b_0) + a model file results/xform/s2/a/models/<name>_k<k>_<p>.npz (numpy weights only).

Builders are round-independent: build_member(name, cfg, rnd, k, X, M, ch) takes a round dict (round, U, partition), trains on
the round's training participants only (C.round_sets) and streams the round's test sessions causally.
Only the fast rounds p1-p3 may be built here (assert); the coordinator lifts the guard with XS2A_ALLOW_HELD=1 after PREREG.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import xe1_conn as E1                                               # noqa: E402  (alignment, classifiers, causal standardisation)
import xp_slow as SP                                                # noqa: E402  (derivations)
B, C = E1.B, E1.C
EDIR = E1.EDIR; OUT = ROOT / "results" / "xform" / "s2" / "a"; MDIR = OUT / "models"; REF = OUT / "ref"
FDUMP = Path(os.environ.get("XV4_FD", str(E1.FDUMP)))
FS = 120.0; N0 = 8.0; FASTR = ("p1", "p2", "p3")


def guard(r):
    assert r in FASTR or os.environ.get("XS2A_ALLOW_HELD") == "1", f"round {r}: only p1-p3 here (coordinator: XS2A_ALLOW_HELD=1 after PREREG)"


# ------------------------------------------------------------------------------------------------ input transform
_OPS = {}


def lowdec_op(T, q, fc):
    """(T, T // q) operator: x @ F = block means (q samples) of the low-passed window (reflect padding); fc None = no filter."""
    key = (T, q, fc)
    if key in _OPS: return _OPS[key]
    I = np.eye(T)
    if fc is not None:
        nt = int(round(1.65 * FS / fc)); n = np.arange(-nt, nt + 1); h = np.sinc(2 * fc / FS * n) * np.hamming(2 * nt + 1); h /= h.sum()
        P = np.pad(I, ((0, 0), (nt, nt)), mode="reflect")           # rows = input samples, columns = padded time
        # y[t] = sum_j h[j] xpad[t + j]  -> operator rows: input sample i contributes P[i, t + j] h[j]
        I = np.stack([P[:, t:t + 2 * nt + 1] @ h for t in range(T)], 1)
    F = I.reshape(T, T // q, q).mean(-1); _OPS[key] = F; return F


def dct_basis(Tp, K):
    """(Tp, K) orthonormal DCT-II basis (k = 0 .. K-1): k-th function has k half-cycles over the window."""
    t = (np.arange(Tp) + 0.5) / Tp; Bm = np.cos(np.pi * np.outer(t, np.arange(K))) * np.sqrt(2.0 / Tp); Bm[:, 0] /= np.sqrt(2.0); return Bm


def transform(spec, X, ch):
    """X (n, C, 480) aligned windows -> (n, C', T') signed low-frequency values (float64)."""
    X = X.astype(np.float64); d = spec.get("deriv", "all")
    if d != "all":
        SP.CH[0] = list(ch); D = SP.deriv(X); X = D if d == "slg" else np.concatenate([X, D], 1)
    bl = spec.get("bl", "")
    if bl == "dm": X = X - X.mean(-1, keepdims=True)
    elif bl == "dt":
        t = np.linspace(-1, 1, X.shape[-1]); X = X - X.mean(-1, keepdims=True); X = X - (X @ t)[..., None] * t / (t @ t)
    seg = spec.get("seg")
    if seg is not None: X = X[..., seg[0]:seg[1]]
    return X @ lowdec_op(X.shape[-1], spec.get("q", 6), spec.get("fc", 8.0))


def _isqrt(S, gam, pw=0.5):
    """S^-pw of the shrunk covariance (1 - gam) S + gam tr(S) / C I (pw 0.5 = whitening), scaled so that pw = 1 keeps unit level."""
    c = S.shape[0]; S = (1 - gam) * S + gam * np.trace(S) / c * np.eye(c); w, V = np.linalg.eigh(S); w = np.clip(w, 1e-10 * w.max(), None)
    return (V * (w ** -pw * np.mean(w) ** (pw - 0.5))) @ V.T


def _whpar(mode):
    a = mode[2:].split("p"); return float(a[0] or 0.05), (float(a[1]) if len(a) > 1 else 0.5)


def std_train(Z, sess, mode="ft"):
    """per-session standardisation of the training values; returns the standardised copy and the test-time prior.
    ft: mean and scale per (channel, time);  ch: mean per (channel, time), one scale per channel;
    wh<g>: mean per (channel, time), then SPATIAL WHITENING with the session covariance of the mean-removed slow values
           (C x C, pooled over windows and time, shrinkage g, default 0.05) = session-adaptive noise whitening of the slow path."""
    n, c, t = Z.shape; mu0 = Z.mean(0); sd0 = Z.std(0) + 1e-6; out = np.empty_like(Z); wh = mode.startswith("wh"); gam, pw = _whpar(mode) if wh else (0.0, 0.5); S0 = []
    for s_ in np.unique(sess):
        i = sess == s_; m = Z[i].mean(0); sd = Z[i].std(0) + 1e-6
        if wh:
            Zc = Z[i] - m; S = np.einsum("nct,ndt->cd", Zc, Zc) / (len(Zc) * t); S0.append(S); out[i] = np.einsum("cd,ndt->nct", _isqrt(S, gam, pw), Zc); continue
        if mode == "ch": sd = np.sqrt((sd ** 2).mean(-1, keepdims=True)) * np.ones((1, t))
        out[i] = (Z[i] - m) / sd
    return out, ((mu0, sd0, np.mean(S0, 0)) if wh else (mu0, sd0))


def std_stream(Z, prior, mode="ft", n0=N0):
    """causal running standardisation of one test session (stream order) with the training prior, as xe1_conn.stream_std."""
    mu0, sd0 = prior[0], prior[1]; cs = np.cumsum(Z, 0); t = np.arange(1, len(Z) + 1)[:, None, None]; m = (n0 * mu0 + cs) / (n0 + t)
    if mode.startswith("wh"):
        gam, pw = _whpar(mode); tp = Z.shape[-1]; acc = n0 * (prior[2] + mu0 @ mu0.T / tp); out = np.empty_like(Z)
        for i, z in enumerate(Z):
            acc = acc + z @ z.T / tp; S = acc / (n0 + i + 1) - m[i] @ m[i].T / tp; out[i] = _isqrt(S, gam, pw) @ (z - m[i])
        return out
    cs2 = np.cumsum(Z ** 2, 0); v2 = (n0 * (sd0 ** 2 + mu0 ** 2) + cs2) / (n0 + t) - m ** 2
    if mode == "ch": v2 = v2.mean(-1, keepdims=True)
    return (Z - m) / np.sqrt(np.clip(v2, 1e-12, None))


def test_stream(M, rnd):
    tr, te, _ = C.round_sets(M, rnd); T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"]); return tr, T


_PREP = {}


def prep(spec, rnd, X, M, ch):
    """training tensor (session-standardised) and the causal test stream of a round for an input spec (cached per process)."""
    key = (rnd["round"], tuple(sorted(rnd["U"])), json.dumps(spec, sort_keys=True))
    if key in _PREP: return _PREP[key]
    tr, T = test_stream(M, rnd); sess = M.sess.values[tr]; align = spec.get("align", "ea"); mode = spec.get("std", "ft")
    Xa, prior = E1.align_train(X[tr], sess, align); Ztr, st = std_train(transform(spec, Xa, ch), sess, mode); Zte = []
    for s_, g in T.groupby("sess", sort=True):
        Zte.append(std_stream(transform(spec, E1.align_test(X[g.row.values], prior, align), ch), st, mode))
    Zte = np.concatenate(Zte); clip = spec.get("clip")
    if clip: Ztr = np.clip(Ztr, -clip, clip); Zte = np.clip(Zte, -clip, clip)
    D = dict(Ztr=Ztr.astype(np.float32), y=M.y.values[tr].astype(int), sess=sess, subj=M.subject.values[tr], iface=M.iface.values[tr],
             Zte=Zte.astype(np.float32), rows=T.row.values, prior=prior, st=st)
    if len(_PREP) > 12: _PREP.clear()
    _PREP[key] = D; return D


# ------------------------------------------------------------------------------------------------ linear members
def lin_feats(cfg, Z):
    K = cfg.get("dct")
    if K: Z = Z @ dct_basis(Z.shape[-1], K)
    return Z.reshape(len(Z), -1).astype(np.float64)


def fit_lin(cfg, D):
    """lr (C by GroupKFold over training participants) | slda (Ledoit-Wolf) | sldaS (fixed shrinkage) on the flattened values.
    Returns probs of the test stream and the linear head (feat, W, b); everything is plain numpy after fitting."""
    Ftr = lin_feats(cfg, D["Ztr"]); Fte = lin_feats(cfg, D["Zte"]); kind = cfg.get("clf", "lr"); info = {}
    if kind == "lr":
        clf, info = E1.fit_clf("lr", Ftr, D["y"], D["subj"]); W, b = clf.coef_, clf.intercept_
    elif kind == "lrC":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(C=cfg["C"], max_iter=3000, class_weight="balanced").fit(Ftr, D["y"]); W, b = clf.coef_, clf.intercept_
    else:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        sh = cfg.get("shrink", "auto"); clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=sh, priors=np.ones(3) / 3).fit(Ftr, D["y"])
        W, b = clf.coef_, clf.intercept_
    lg = Fte @ W.T + b; lg = lg - lg.max(1, keepdims=True); p = np.exp(lg); p /= p.sum(1, keepdims=True)
    return p.astype(np.float32), Fte.astype(np.float32), W.astype(np.float32), b.astype(np.float32), info


# ------------------------------------------------------------------------------------------------ neural members
def make_net(cfg, Cn, Tp):
    import torch, torch.nn as nn

    class Feat(nn.Module):
        """returns the head-input feature vector (B, d)."""

        def __init__(s):
            super().__init__(); a = cfg["arch"]; F = cfg.get("F", 8); H = cfg.get("H", 16); p = cfg.get("drop", 0.5); s.a = a
            s.din = nn.Dropout(cfg.get("drop_in", 0.0))
            if a == "bil":                                            # low-rank bilinear: spatial filters x time bins, linear
                nb = cfg.get("nb", 8); s.sp = nn.Conv1d(Cn, F, 1, bias=False); s.pool = nn.AdaptiveAvgPool1d(nb); s.d = F * nb
            elif a == "scn":                                          # spatial 1x1 -> [conv - BN - ELU - avgpool] x 2, timing kept
                k1 = cfg.get("k1", 9); k2 = cfg.get("k2", 5); p1 = cfg.get("p1", 4); nb = cfg.get("nb", 8)
                s.sp = nn.Conv1d(Cn, F, 1, bias=False)
                if cfg.get("odd"):                                    # odd-symmetric net f(-x) = -f(x): bias-free convs + tanh, no BN ->
                    g = cfg.get("gain", 1.0)                          # it can only read SIGNED information (power is even in x)
                    s.b1 = nn.Sequential(nn.Conv1d(F, H, k1, padding=k1 // 2, bias=False), nn.Tanh(), nn.AvgPool1d(p1), nn.Dropout(p * 0.5))
                    s.b2 = nn.Sequential(nn.Conv1d(H, H, k2, padding=k2 // 2, bias=False), nn.Tanh(), nn.AdaptiveAvgPool1d(nb))
                    for m_ in (s.b1[0], s.b2[0]): nn.init.xavier_uniform_(m_.weight, gain=g)
                else:
                    s.b1 = nn.Sequential(nn.Conv1d(F, H, k1, padding=k1 // 2, bias=False), nn.BatchNorm1d(H), nn.ELU(), nn.AvgPool1d(p1), nn.Dropout(p * 0.5))
                    s.b2 = nn.Sequential(nn.Conv1d(H, H, k2, padding=k2 // 2, bias=False), nn.BatchNorm1d(H), nn.ELU(), nn.AdaptiveAvgPool1d(nb))
                s.d = H * nb + (F * nb if cfg.get("skip", True) else 0); s.pool = nn.AdaptiveAvgPool1d(nb)
            elif a == "tcn":                                          # spatial 1x1 -> dilated residual blocks -> bins
                k = cfg.get("k", 5); nb = cfg.get("nb", 8); L = cfg.get("L", 3); s.sp = nn.Conv1d(Cn, H, 1, bias=False)
                s.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(H, H, k, padding=(k // 2) * 2 ** i, dilation=2 ** i, bias=False), nn.BatchNorm1d(H), nn.ELU(), nn.Dropout(p * 0.5)) for i in range(L)])
                s.pool = nn.AdaptiveAvgPool1d(nb); s.d = H * nb
            elif a == "gru":                                          # spatial 1x1 -> avgpool -> (bi)GRU -> bins of the outputs
                p1 = cfg.get("p1", 4); nb = cfg.get("nb", 4); bi = cfg.get("bi", True); s.sp = nn.Conv1d(Cn, F, 1, bias=False); s.pre = nn.AvgPool1d(p1)
                s.rnn = nn.GRU(F, H, batch_first=True, bidirectional=bi); s.pool = nn.AdaptiveAvgPool1d(nb); s.d = H * (2 if bi else 1) * nb
            else: raise KeyError(a)
            s.do = nn.Dropout(p)

        def forward(s, x):
            x = s.din(x)
            if s.a == "bil": f = s.pool(s.sp(x)).flatten(1)
            elif s.a == "scn":
                u = s.sp(x); f = s.b2(s.b1(u)).flatten(1)
                if cfg.get("skip", True): f = torch.cat([f, s.pool(u).flatten(1)], 1)
            elif s.a == "tcn":
                u = s.sp(x)
                for blk in s.blocks: u = u + blk(u)
                f = s.pool(u).flatten(1)
            else:
                u = s.pre(s.sp(x)).transpose(1, 2); o, _ = s.rnn(u); f = s.pool(o.transpose(1, 2)).flatten(1)
            return f

    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.feat = Feat(); s.head = nn.Linear(s.feat.d, 3); na = cfg.get("aux", 0)
            s.aux = nn.Linear(s.feat.d, na) if na else None
            s.msc = nn.Parameter(torch.tensor(float(np.log(cfg.get("meta", {}).get("sc0", 10.0))))) if cfg.get("meta") else None

        def forward(s, x, both=False):
            f = s.feat(x); o = s.head(s.feat.do(f))
            return (o, f) if both else o

    return Net()


def augment(x, cfg, gen):
    """signed-signal augmentation in the standardised space: amplitude scale, small time shift, channel dropout, noise."""
    import torch
    Bn, Cn, Tn = x.shape; a = cfg.get("aug", {})
    if a.get("scale", 0): x = x * torch.empty(Bn, 1, 1, device=x.device).uniform_(1 - a["scale"], 1 + a["scale"], generator=gen)
    if a.get("shift", 0):
        sh = torch.randint(-a["shift"], a["shift"] + 1, (Bn,), device=x.device, generator=gen)
        idx = (torch.arange(Tn, device=x.device)[None, :] - sh[:, None]).clamp(0, Tn - 1); x = torch.gather(x, 2, idx[:, None, :].expand(Bn, Cn, Tn))
    if a.get("chdrop", 0): x = x * (torch.rand(Bn, Cn, 1, device=x.device, generator=gen) > a["chdrop"]).float()
    if a.get("noise", 0): x = x + a["noise"] * torch.randn(x.shape, device=x.device, generator=gen)
    return x


def meta_loss(net, Xt, yt, sidx, meta, cfg, gen, cg):
    """personal-head episode (R2D2-style): one training session, a support set with noisy labels -> closed-form centred ridge
    on the L2-normalised features (the PHead recipe: linear kernel, lam x mean diagonal) -> cross-entropy on the query set.
    Trains the feature space for what p1a does with a head member at test time (kernel ridge on session pseudo-labels)."""
    import torch, torch.nn.functional as Fn
    ids = sidx[int(torch.randint(len(sidx), (1,), generator=cg))]; ids = ids[torch.randperm(len(ids), generator=cg).to(ids.device)]
    lo, hi = meta.get("ns", (30, 120)); ns = int(torch.randint(lo, hi + 1, (1,), generator=cg)); S = ids[:ns]; Q = ids[ns:ns + meta.get("nq", 64)]
    f = Fn.normalize(net.feat(torch.cat([augment(Xt[S], cfg, gen), Xt[Q]])), dim=1); fS, fQ = f[:ns], f[ns:]; yS = yt[S].clone()
    flip = torch.rand(ns, generator=cg).to(yS.device) < meta.get("flip", 0.2)
    yS[flip] = torch.randint(3, (int(flip.sum()),), generator=cg).to(yS.device); Y = Fn.one_hot(yS, 3).float(); yb = Y.mean(0, keepdim=True)
    m = fS.mean(0, keepdim=True); A = fS - m; Kc = A @ A.T; lam = meta.get("lam", 0.1) * Kc.diagonal().mean().clamp(min=1e-8)
    alpha = torch.linalg.solve(Kc + lam * torch.eye(ns, device=Kc.device), Y - yb); q = yb + (fQ - m) @ A.T @ alpha
    return Fn.cross_entropy(net.msc.exp() * q, yt[Q])


def train_net(cfg, D, seed, device):
    """one net: AdamW + one-cycle, class-balanced CE with label smoothing, optional mixup / auxiliary interface head."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed); Xt = torch.as_tensor(D["Ztr"], device=device); yt = torch.as_tensor(D["y"], device=device)
    net = make_net(cfg, Xt.shape[1], Xt.shape[2]).to(device); gen = torch.Generator(device=device).manual_seed(seed); cg = torch.Generator().manual_seed(seed)
    ep = cfg.get("epochs", 60); bs = cfg.get("bs", 64); lr = cfg.get("lr", 2e-3); n = len(Xt); spe = max(1, n // bs); steps = ep * spe
    cnt = torch.bincount(yt, minlength=3).float(); cw = cnt.sum() / (3 * cnt.clamp(min=1)); ls = cfg.get("ls", 0.1)
    lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=ls); mix = cfg.get("mixup", 0.0); auxw = cfg.get("auxw", 0.0)
    meta = cfg.get("meta"); sidx = [torch.as_tensor(np.flatnonzero(D["sess"] == s_), device=device) for s_ in np.unique(D["sess"])] if meta else None
    if net.aux is not None: ia = torch.as_tensor((np.asarray(D["iface"]) == "Graz").astype(np.int64), device=device)
    dec = [p for nme, p in net.named_parameters() if p.ndim > 1]; nod = [p for nme, p in net.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=dec, weight_decay=cfg.get("wd", 0.05)), dict(params=nod, weight_decay=0.0)], lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15, anneal_strategy="cos"); net.train(); step = 0
    while step < steps:
        perm = torch.randperm(n, generator=cg).to(device)
        for i in range(spe):
            if step >= steps: break
            b = perm[i * bs:(i + 1) * bs]; x = augment(Xt[b], cfg, gen); y = yt[b]
            if mix > 0:
                lam = float(np.random.beta(mix, mix)); pb = torch.randperm(len(b), generator=cg).to(device); x = lam * x + (1 - lam) * x[pb]
                o, f = net(x, both=True); loss = lam * lossf(o, y) + (1 - lam) * lossf(o, y[pb])
            else:
                o, f = net(x, both=True); loss = lossf(o, y)
                if net.aux is not None and auxw > 0: loss = loss + auxw * nn.functional.cross_entropy(net.aux(net.feat.do(f)), ia[b])
            if meta: loss = loss + meta.get("w", 1.0) * meta_loss(net, Xt, yt, sidx, meta, cfg, gen, cg)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sched.step(); step += 1
    return net.eval()


def net_predict(net, Z, device, bs=512):
    import torch
    fs, os_ = [], []
    with torch.no_grad():
        for i in range(0, len(Z), bs):
            o, f = net(torch.as_tensor(Z[i:i + bs], device=device), both=True); fs.append(f.cpu().numpy()); os_.append(o.cpu().numpy())
    return np.concatenate(os_), np.concatenate(fs)


def fit_net(cfg, D, k, device):
    """seed nets 5k .. 5k + nseed - 1 -> logit-average member with ONE concatenated linear head."""
    ns = cfg.get("nseed", 5); feats, Ws, bs_, lgs, nets = [], [], [], [], []
    for sd in range(5 * k, 5 * k + ns):
        net = train_net(cfg, D, sd, device); lg, f = net_predict(net, D["Zte"], device); feats.append(f); lgs.append(lg); nets.append(net)
        Ws.append(net.head.weight.detach().cpu().numpy() / ns); bs_.append(net.head.bias.detach().cpu().numpy() / ns)
    feat = np.concatenate(feats, 1); W = np.concatenate(Ws, 1); b = np.sum(bs_, 0); lg = feat @ W.T + b
    assert np.abs(lg - np.mean(lgs, 0)).max() < 1e-3, "exported head differs from the logit average"
    lg = lg - lg.max(1, keepdims=True); p = np.exp(lg); p /= p.sum(1, keepdims=True)
    return p.astype(np.float32), feat.astype(np.float32), W.astype(np.float32), b.astype(np.float32), nets


# ------------------------------------------------------------------------------------------------ solo metrics
def solo_metrics(M, rows, probs, U):
    """official-style solo score (mean balanced accuracy over session x interface cells), U / L, class recalls, acq / online."""
    Tm = M.iloc[rows].assign(yt=M.y.values[rows], yp=np.asarray(probs).argmax(1)); isU = Tm.subject.isin(set(U)).values
    cell = lambda g: C.balanced_accuracy(g.yt.values, g.yp.values)
    cs = [(cell(g), bool(g.subject.iloc[0] in set(U))) for _, g in Tm.groupby(["sess", "context"])]
    d = dict(solo=float(np.mean([c for c, _ in cs])), soloU=float(np.mean([c for c, u in cs if u])),
             soloL=float(np.mean([c for c, u in cs if not u])) if any(not u for _, u in cs) else np.nan)
    for c in range(3): d[f"rec{c}"] = float((Tm.yp[Tm.yt == c] == c).mean())
    for md in ("acq", "online"): g = Tm[Tm["mode"] == md]; d[md] = float(np.mean([(g.yp[g.yt == c] == c).mean() for c in range(3)]))
    return d


def phi_ref(k, r, rows, probs, y):
    """error correlation with the B1 prediction of job (k, r) (results/xform/s2/a/ref, written by xs2a_eval.py ref)."""
    f = REF / f"k{k}_{r}.npz"
    if not f.exists(): return {}
    z = np.load(f); assert np.array_equal(z["rows"], rows); e = (np.asarray(probs).argmax(1) != y).astype(float); eb = (z["pred_b1"] != y).astype(float)
    return dict(phi=float(np.corrcoef(e, eb)[0, 1]), rescue=float(100 * ((e == 0) & (eb == 1)).mean()))


# ------------------------------------------------------------------------------------------------ build + dump
def write_dump(name, k, r, probs, rows, feat, W, b, kind="fbcnet"):
    cdir = EDIR / f"s2a_{name}"; cdir.mkdir(parents=True, exist_ok=True); o = cdir / f"k{k}_{r}.npz"; tmp = o.with_name(o.name + f".{os.getpid()}.tmp.npz")
    extra = dict(head_ids=np.array([0]), feat_0=feat.astype(np.float32), W_0=W.astype(np.float32), b_0=b.astype(np.float32)) if kind != "xc" else {}
    np.savez(tmp, probs=probs[:, None, :].astype(np.float32), rows=rows, names=np.array([f"s2a:{name}"]), grp=np.array([f"s2a_{name}"]), kinds=np.array([kind]), **extra)
    os.replace(tmp, o); return o


def build_member(name, cfg, rnd, k, X, M, ch, device="cpu", dump=True, save_model=False):
    """train config cfg on round rnd (training participants only) with seed set k, stream the test sessions, dump, return metrics."""
    r = rnd["round"]; guard(r); t0 = time.time(); D = prep(cfg["inp"], rnd, X, M, ch); y_te = M.y.values[D["rows"]]
    ref = np.load(FDUMP / f"k0_{r}.npz")["rows"]; assert np.array_equal(ref, D["rows"]), f"rows differ from fdump for {r}"
    if cfg["model"] == "lin": probs, feat, W, b, info = fit_lin(cfg, D); nets = None
    else: probs, feat, W, b, nets = fit_net(cfg, D, k, device); info = {}
    if dump: write_dump(name, k, r, probs, D["rows"], feat, W, b, cfg.get("kind", "fbcnet"))
    if save_model:
        MDIR.mkdir(parents=True, exist_ok=True); extra = {}
        if nets is not None:
            for i, net in enumerate(nets): extra.update({f"net{i}:{kk}": v.detach().cpu().numpy() for kk, v in net.state_dict().items()})
        pr = D["prior"] if D["prior"] is not None else np.zeros(0)
        if len(D["st"]) > 2: extra["S0"] = D["st"][2]
        np.savez(MDIR / f"{name}_k{k}_{r}.npz", cfg=json.dumps(cfg), W=W, b=b, prior=pr, mu0=D["st"][0], sd0=D["st"][1], ch=np.array(ch), **extra)
    return dict(name=name, k=k, r=r, d=int(feat.shape[1]), **solo_metrics(M, D["rows"], probs, rnd["U"]), **phi_ref(k, r, D["rows"], probs, y_te),
                secs=round(time.time() - t0, 1), **{f"i_{a}": v for a, v in info.items()})


def rounds_of(names):
    R = [r for r in C.rounds("proteus", "main") if r["round"] in names]; [guard(r["round"]) for r in R]; return R
