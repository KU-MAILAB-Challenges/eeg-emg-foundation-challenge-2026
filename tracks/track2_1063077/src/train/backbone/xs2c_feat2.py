"""S2 campaign, agent c — second-wave feature blocks (registered into xs2c_feat.BLOCKS / FITS / FAMILY on import).

  ms<k>[band]   more microstate settings: k in {3, 5, 10, 12} on 2-20 Hz, k = 6 on theta / beta / low-gamma / 1-45 Hz
  msx<k>        microstate sequence statistics beyond coverage: log mean duration per state, sequence entropy / entropy rate,
                switching rate, coverage in 4 quarters of the window (time course of occupancy)
  mproj<k>      time courses of the window projected on the k microstate templates: kurtosis, skewness, Hjorth mobility,
                envelope CV per template (non-Gaussian spatial-source statistics; no variance / power term)
  lzc           Lempel-Ziv complexity (LZ76 phrase count, median-binarised, 60 Hz and 30 Hz sampling) of 8 ROI means
  burstsync     spatial burst synchrony: share of channels simultaneously above 1.5 x their window-median envelope
                (mean / CV / time above 50 %), ROI-pair burst co-occurrence (Jaccard), alpha and beta
  acfper        periodicity of slow global signals (autocorrelation of temporal / frontal / global-field-power signals at
                0.35-1.3 s lags: pulse / rhythm-of-task proxies)
  mscale        multiscale structure: ratio statistics of coarse-grained signals (multiscale sample-entropy-like variance and
                line-length ratios at scales 2, 4, 8) per channel
"""
import numpy as np
import xs2c_feat as F
from xs2c_feat import Ctx, seg, moments, flat, fz, corr_rows, EPS, FS, ROIS, block, BLOCKS, FITS, FAMILY, _gfp, _ms_feats, ms_fit, _sampen

F.BANDS.update(hp1=(1, 58), th2=(3, 9))

# ------------------------------------------------------------------------------------------------ more microstate settings
for _k in (3, 5, 10, 12):
    FITS[f"ms{_k}"] = (lambda X, ch, k=_k: ms_fit(X, ch, k))
    BLOCKS[f"ms{_k}"] = (lambda c, k=_k: _ms_feats(c, c.aux[f"ms{k}"]))
for _tag, _band in (("t", "theta"), ("b", "beta"), ("g", "lgam"), ("w", "bb")):
    FITS[f"ms{_tag}6"] = (lambda X, ch, b=_band: ms_fit(X, ch, 6, band=b))
    BLOCKS[f"ms{_tag}6"] = (lambda c, n=f"ms{_tag}6": _ms_feats(c, c.aux[n]))


def _labels(c, aux):
    Tm = aux["T"]; x, g = _gfp(c, aux["band"]); xs = seg(x, "w"); u = xs / (np.linalg.norm(xs, axis=1, keepdims=True) + EPS)
    A = np.abs(np.einsum("kc,nct->ntk", Tm, u)); return A.argmax(-1), A.max(-1), xs


def _msx(c, aux):
    lab, am, xs = _labels(c, aux); k = len(aux["T"]); n, T = lab.shape; oh = (lab[..., None] == np.arange(k)); cov = oh.mean(1)
    st = np.concatenate([np.ones((n, 1), bool), lab[:, 1:] != lab[:, :-1]], 1); occ = (oh & st[..., None]).sum(1)
    dur = np.log((oh.sum(1) + 1.0) / (occ + 1.0)); H = -(cov * np.log(cov + EPS)).sum(-1) / np.log(k)
    tr = lab[:, :-1] * k + lab[:, 1:]; P = np.stack([np.bincount(t_, minlength=k * k) for t_ in tr]).reshape(n, k, k).astype(float)
    Pc = P / (P.sum(-1, keepdims=True) + EPS); Hr = -((P / (P.sum((1, 2), keepdims=True) + EPS)) * np.log(Pc + EPS)).sum((1, 2)) / np.log(k)   # entropy rate
    q = oh[:, :T // 4 * 4].reshape(n, 4, T // 4, k).mean(2).reshape(n, -1)
    return np.concatenate([dur, np.stack([H, Hr, st.mean(-1), am.mean(-1), am.std(-1)], 1), q], 1)


def _mproj(c, aux):
    Tm = aux["T"]; x, g = _gfp(c, aux["band"]); xs = seg(x, "w"); s = np.einsum("kc,nct->nkt", Tm, xs)
    cv, sk, ku = moments(s); d1 = np.diff(s, axis=-1); mob = np.log(np.sqrt((d1.var(-1) + EPS) / (s.var(-1) + EPS)))
    a = np.abs(s); acv = np.log(moments(a)[0] + 1e-6); sh = np.log(s.var(-1) / (s.var(-1).sum(-1, keepdims=True) + EPS) + EPS)
    return flat(np.stack([np.log(ku), np.abs(sk), mob, acv], 1)), sh


for _k in (4, 6, 8):
    FITS[f"msx{_k}"] = FITS[f"ms{_k}"]; BLOCKS[f"msx{_k}"] = (lambda c, k=_k: _msx(c, c.aux[f"msx{k}"]))
    FITS[f"mproj{_k}"] = FITS[f"ms{_k}"]; BLOCKS[f"mproj{_k}"] = (lambda c, k=_k: _mproj(c, c.aux[f"mproj{k}"])[0])
    FITS[f"mshare{_k}"] = FITS[f"ms{_k}"]; BLOCKS[f"mshare{_k}"] = (lambda c, k=_k: _mproj(c, c.aux[f"mshare{k}"])[1])   # control: variance share per template (covariance information)


# ------------------------------------------------------------------------------------------------ complexity
def _lz76(s):
    """number of phrases of the LZ76 parsing of a 0/1 sequence (Kaspar-Schuster)."""
    n = len(s); i, k, l, c, kmax = 0, 1, 1, 1, 1
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n: c += 1; break
        else:
            kmax = max(kmax, k); i += 1
            if i == l:
                c += 1; l += kmax
                if l + 1 > n: break
                i, k, kmax = 0, 1, 1
            else: k = 1
    return c


@block("lzc")
def lzc(c):
    x = c.real("lp30"); x = np.stack([x[:, c.ix(names)].mean(1) for names in ROIS.values()], 1)[..., F.EDGE:-F.EDGE]; out = []
    for st in (2, 4):
        xs = x[..., ::st]; b = (xs > np.median(xs, -1, keepdims=True)).astype(np.uint8); n = b.shape[-1]
        out.append(np.array([[_lz76(bytes(r)) for r in w] for w in b]) * np.log2(n) / n)
    return flat(np.stack(out, 1))


@block("mscale")
def mscale(c):
    """coarse-graining ratios: log of (sd of the scale-s block-mean signal / sd at scale 1) and of the normalised line length
    at scales 2, 4, 8 (shape of the multiscale variance curve without overall power)."""
    x = seg(c.real("bb"), "w"); sd1 = x.std(-1) + EPS; out = []
    for s in (2, 4, 8):
        y = x[..., :x.shape[-1] // s * s].reshape(*x.shape[:-1], -1, s).mean(-1); out += [np.log(y.std(-1) / sd1 + EPS), np.log(np.abs(np.diff(y, axis=-1)).mean(-1) / (y.std(-1) + EPS) + EPS)]
    return flat(np.stack(out, 1))


# ------------------------------------------------------------------------------------------------ spatial burst synchrony
@block("burstsync")
def burstsync(c):
    out = []; names = list(ROIS); iu = np.triu_indices(len(names), 1)
    for b in ("alpha", "beta"):
        e = seg(c.env(b), "w"); ab = e > 1.5 * (np.median(e, -1, keepdims=True) + EPS); sh = ab.mean(1); cv = moments(sh)[0]
        R = np.stack([ab[:, c.ix(ROIS[r])].mean(1) > 0.5 for r in names], 1).astype(float)                      # (n, 8, T) ROI in burst
        inter = R @ R.transpose(0, 2, 1); tot = R.sum(-1); jac = inter / (tot[:, :, None] + tot[:, None, :] - inter + 1.0)
        out.append(np.concatenate([np.stack([sh.mean(-1), np.log(cv + 1e-6), (sh > 0.5).mean(-1), sh.max(-1)], 1), jac[:, iu[0], iu[1]], tot / R.shape[-1]], 1))
    return np.concatenate(out, 1)


# ------------------------------------------------------------------------------------------------ slow periodicity
@block("acfper")
def acfper(c):
    r = F._raw_ctx(c); x = r.real("lp15"); m = lambda L: x[:, r.ix(L)].mean(1); _, g = _gfp(r, "mid")
    sig = [m(["TP7", "TP8", "PO7", "PO8"]) - m(["Cz", "CPz", "FCz"]), m(["AF3", "AF4"]), m(["TP8", "PO8", "P6"]) - m(["TP7", "PO7", "P5"]), g, r.env("hfb").mean(1)]
    lags = (42, 54, 66, 78, 90, 108, 126, 156); out = []
    for v in sig:
        v = seg(v, "w"); v = v - v.mean(-1, keepdims=True); den = (v ** 2).sum(-1) + EPS
        a = np.stack([(v[:, l:] * v[:, :-l]).sum(-1) / den for l in lags], 1); out.append(np.concatenate([a, a.max(1, keepdims=True), a.argmax(1)[:, None] / len(lags)], 1))
    return np.concatenate(out, 1)


FAMILY["spa2"] = ["ms3", "ms5", "ms10", "ms12", "mst6", "msb6", "msg6", "msw6", "msx4", "msx6", "msx8", "mproj4", "mproj6", "mproj8", "mshare6", "burstsync"]
FAMILY["cpx2"] = ["lzc", "mscale"]
FAMILY["ocu2"] = ["acfper"]
F.RAW_ONLY.add("acfper")


# ================================================================================================ generic "bag of instantaneous maps" (vector quantisation)
# vq_<band>_<k>    real average-referenced maps, polarity-invariant templates (= microstates), no transition counts
# vqt_<band>_<k>   the same + transition counts            vqo_<band>_<k>  coverage / occurrence / post - pre only
# vqc_<band>_<k>   complex (analytic) maps, phase-invariant templates: instantaneous spatial PHASE patterns (travelling-wave like)
# vqe_<band>_<k>   envelope maps (channel-mean removed): which relative amplitude pattern is present at each instant
def _vq_maps(c, kind, band):
    if kind == "r": x, g = _gfp(c, band); return seg(x, "w"), seg(g, "w")
    if kind == "c": z = seg(c.an(band), "w"); z = z - z.mean(1, keepdims=True); return z, np.sqrt((np.abs(z) ** 2).mean(1))
    e = seg(c.env(band), "w"); e = e - e.mean(1, keepdims=True); return e, np.sqrt((e ** 2).mean(1))


def _vq_sim(A, kind): return A.real if kind == "e" else np.abs(A)


def vq_fit(X, ch, kind, band, k, per_win=20, iters=40, restarts=3, seed=0):
    rng = np.random.default_rng(seed); maps = []
    for i in range(0, len(X), 32):
        x, g = _vq_maps(Ctx(X[i:i + 32], ch), kind, band)
        for a in range(len(x)):
            if kind == "r":
                pk = np.flatnonzero((g[a, 1:-1] > g[a, :-2]) & (g[a, 1:-1] >= g[a, 2:])) + 1
                if len(pk) > per_win: pk = rng.choice(pk, per_win, replace=False)
            else: pk = rng.choice(x.shape[-1], per_win, replace=False)
            maps.append(x[a][:, pk].T)
    Mp = np.concatenate(maps); Mp = Mp / (np.linalg.norm(Mp, axis=1, keepdims=True) + EPS); best = (-1, None)
    for _ in range(restarts):
        Tm = Mp[rng.choice(len(Mp), k, replace=False)].copy()
        for _ in range(iters):
            lab = _vq_sim(Mp @ Tm.conj().T, kind).argmax(1)
            for j in range(k):
                Mj = Mp[lab == j]
                if len(Mj) < 2: continue
                if kind == "e": t = Mj.mean(0); Tm[j] = t / (np.linalg.norm(t) + EPS)
                else: w, V = np.linalg.eigh(Mj.T @ Mj.conj()); Tm[j] = V[:, -1]
        q = float((_vq_sim(Mp @ Tm.conj().T, kind).max(1) ** 2).mean())
        if q > best[0]: best = (q, Tm.copy())
    Tm = best[1]; order = np.argsort(-np.bincount(_vq_sim(Mp @ Tm.conj().T, kind).argmax(1), minlength=k))
    return dict(T=Tm[order], gev=best[0], band=band, kind=kind)


def _vq_feats(c, aux, mode):
    Tm, kind = aux["T"], aux["kind"]; k = len(Tm); x, g = _vq_maps(c, kind, aux["band"]); n, _, T = x.shape
    u = x / (np.linalg.norm(x, axis=1, keepdims=True) + EPS); S = _vq_sim(np.einsum("kc,nct->ntk", Tm.conj(), u), kind); lab = S.argmax(-1); am = S.max(-1)
    oh = (lab[..., None] == np.arange(k)); cov = oh.mean(1); st = np.concatenate([np.ones((n, 1), bool), lab[:, 1:] != lab[:, :-1]], 1)
    occ = (oh & st[..., None]).sum(1) / (T / FS); h = T // 2; diff = oh[:, h:].mean(1) - oh[:, :h].mean(1); out = [cov, occ, diff]
    if mode != "o":
        g2 = g ** 2; out += [(oh * (g2 * am ** 2)[..., None]).sum(1) / (g2.sum(-1, keepdims=True) + EPS), (oh * am[..., None]).sum(1) / (oh.sum(1) + 1e-9)]
    if mode == "t":
        tr = lab[:, :-1] * k + lab[:, 1:]; ch_ = lab[:, :-1] != lab[:, 1:]
        TR = np.stack([np.bincount(tr[i][ch_[i]], minlength=k * k) for i in range(n)]).astype(float); out.append((TR / (TR.sum(-1, keepdims=True) + 1.0))[:, ~np.eye(k, dtype=bool).ravel()])
    return np.concatenate(out, 1)


def _reg(name, kind, band, k, mode):
    FITS[name] = (lambda X, ch: vq_fit(X, ch, kind, band, k)); BLOCKS[name] = (lambda c: _vq_feats(c, c.aux[name], mode))


VQ = []
for _b in ("mid", "bb", "delta", "theta", "alpha", "beta", "lgam"):
    for _k in (4, 8, 16): _reg(f"vq_{_b}_{_k}", "r", _b, _k, ""); VQ.append(f"vq_{_b}_{_k}")
for _k in (4, 6, 8): _reg(f"vqt_mid_{_k}", "r", "mid", _k, "t"); _reg(f"vqo_mid_{_k}", "r", "mid", _k, "o"); VQ += [f"vqt_mid_{_k}", f"vqo_mid_{_k}"]
for _b in ("mid", "theta", "alpha", "beta", "lgam"):
    for _k in (4, 8, 16): _reg(f"vqc_{_b}_{_k}", "c", _b, _k, ""); VQ.append(f"vqc_{_b}_{_k}")
for _b in ("theta", "alpha", "beta", "lgam"):
    for _k in (4, 8, 16): _reg(f"vqe_{_b}_{_k}", "e", _b, _k, ""); VQ.append(f"vqe_{_b}_{_k}")
FAMILY["vq"] = VQ
