"""feature blocks of the C1 members (functions verbatim from backbone/xs2c_feat.py and xs2c_feat2.py; block registrations as there)."""
import numpy as np
FS = 120.0
EDGE = 24
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'lgam': (30, 45), 'hfa': (44, 48), 'hfb': (52, 58), 'bb': (1, 45), 'mid': (2, 20), 'b2': (16, 26), 'mu': (6, 30), 'lp10': (0.5, 10), 'lp15': (-1, 15), 'lp30': (1, 30), 'hp1': (1, 58), 'th2': (3, 9)}
B5 = ('delta', 'theta', 'alpha', 'beta', 'lgam')
EPS = 1e-12
_MASK = {}
BLOCKS = {}


def bandmask(T, lo, hi, smooth=1.0):
    """one-sided FFT mask (x2) with raised-cosine edges of `smooth` Hz (same construction as xform.band_masks)."""
    f = np.fft.fftfreq(T, 1 / FS)
    m = np.clip(np.minimum((f - lo) / smooth + 0.5, (hi - f) / smooth + 0.5), 0, 1)
    m = 0.5 - 0.5 * np.cos(np.pi * m); m[f <= 0] = 0; return 2 * m


class Ctx:
    """lazy per-chunk cache.  X (n, C, T) float64 (any alignment), ch = channel names of the ORIGINAL montage, Xraw = the
    unaligned windows (ocular blocks always read the physical channels)."""

    def __init__(self, X, ch, Xraw=None, aux=None):
        X = np.asarray(X, dtype=np.float64); self.X = X - X.mean(-1, keepdims=True); self.ch = list(ch); self.n, self.C, self.T = X.shape
        self.Xraw = self.X if Xraw is None else np.asarray(Xraw, dtype=np.float64) - np.asarray(Xraw, dtype=np.float64).mean(-1, keepdims=True)
        self.aux = aux or {}; self._f = None; self._an = {}; self._env = {}; self._misc = {}

    def fft(self):
        if self._f is None: self._f = np.fft.fft(self.X, axis=-1)
        return self._f

    def an(self, band):
        if band not in self._an:
            key = (self.T, band)
            if key not in _MASK: _MASK[key] = bandmask(self.T, *BANDS[band])
            self._an[band] = np.fft.ifft(self.fft() * _MASK[key], axis=-1)
        return self._an[band]

    def real(self, band): return self.an(band).real

    def env(self, band):
        if band not in self._env: self._env[band] = np.abs(self.an(band))
        return self._env[band]

    def ix(self, names): return [self.ch.index(n) for n in names]

    def memo(self, key, fn):
        if key not in self._misc: self._misc[key] = fn()
        return self._misc[key]


def seg(a, s):
    """trimmed whole window / pre-feedback half / feedback half of the last axis."""
    T = a.shape[-1]
    return a[..., EDGE:T - EDGE] if s == "w" else (a[..., EDGE:T // 2] if s == "a" else a[..., T // 2:T - EDGE])


def moments(a):
    """coefficient of variation, skewness, kurtosis along the last axis."""
    m = a.mean(-1, keepdims=True); d = a - m; d2 = d * d; s2 = d2.mean(-1) + EPS; s = np.sqrt(s2)      # products, not ** 3 / ** 4 (10x faster)
    return s / (np.abs(m[..., 0]) + EPS), (d2 * d).mean(-1) / (s2 * s), (d2 * d2).mean(-1) / (s2 * s2)


def flat(*parts): return np.concatenate([np.asarray(p).reshape(len(p), -1) for p in parts], 1)


def block(name):
    def deco(fn): BLOCKS[name] = fn; return fn
    return deco


@block("env_stat")
def env_stat(c):
    out = []
    for b in B5:
        cv, sk, ku = moments(seg(c.env(b), "w")); out += [np.log(cv + 1e-6), sk, np.log(ku)]
    return flat(np.stack(out, 1))


@block("env_slope")
def env_slope(c):
    """envelope before vs after the feedback onset: log power ratio post / pre, log-power slope inside each half (4 bins),
    temporal centroid of the envelope."""
    out = []; t4 = np.arange(4) - 1.5
    for b in B5:
        p = c.env(b) ** 2; a, d = seg(p, "a"), seg(p, "b"); w = seg(p, "w")
        out.append(np.log(d.mean(-1) + EPS) - np.log(a.mean(-1) + EPS))
        for h in (a, d):
            q = np.log(h.reshape(*h.shape[:-1], 4, -1).mean(-1) + EPS); out.append((q * t4).sum(-1) / (t4 ** 2).sum())
        tt = np.linspace(-1, 1, w.shape[-1]); out.append((w * tt).sum(-1) / (w.sum(-1) + EPS))
    return flat(np.stack(out, 1))


@block("env_acf")
def env_acf(c):
    out = []
    for b in ("theta", "alpha", "beta"):
        e = seg(c.env(b), "w"); e = e - e.mean(-1, keepdims=True); v = (e ** 2).sum(-1) + EPS
        out += [(e[..., l:] * e[..., :-l]).sum(-1) / v for l in (6, 15, 30, 60)]
    return flat(np.stack(out, 1))


def _gfp(c, band):
    def f():
        x = c.real(band); x = x - x.mean(1, keepdims=True); return x, x.std(1)
    return c.memo("gfp_" + band, f)


def _ms_feats(c, aux):
    """back-fit every sample to the best-matching template (|spatial correlation|): coverage, explained-variance share,
    occurrence rate, mean match per state, normalised transition counts, post - pre coverage."""
    Tm = aux["T"]; k = len(Tm); x, g = _gfp(c, aux["band"]); xs = seg(x, "w"); gs = seg(g, "w"); n, _, T = xs.shape
    u = xs / (np.linalg.norm(xs, axis=1, keepdims=True) + EPS); A = np.abs(np.einsum("kc,nct->ntk", Tm, u)); lab = A.argmax(-1); am = A.max(-1)
    oh = (lab[..., None] == np.arange(k)); cov = oh.mean(1); g2 = gs ** 2
    gev = (oh * (g2 * am ** 2)[..., None]).sum(1) / (g2.sum(-1, keepdims=True) + EPS)
    st = np.concatenate([np.ones((n, 1), bool), lab[:, 1:] != lab[:, :-1]], 1); occ = (oh & st[..., None]).sum(1) / (T / FS)
    mc = (oh * am[..., None]).sum(1) / (oh.sum(1) + 1e-9)
    tr = lab[:, :-1] * k + lab[:, 1:]; ch_ = lab[:, :-1] != lab[:, 1:]
    TR = np.stack([np.bincount(tr[i][ch_[i]], minlength=k * k) for i in range(n)]).astype(float)
    TR = TR / (TR.sum(-1, keepdims=True) + 1.0); off = ~np.eye(k, dtype=bool).ravel(); h = T // 2
    return np.concatenate([cov, gev, occ, mc, TR[:, off], oh[:, h:].mean(1) - oh[:, :h].mean(1)], 1)


def _vq_maps(c, kind, band):
    if kind == "r": x, g = _gfp(c, band); return seg(x, "w"), seg(g, "w")
    if kind == "c": z = seg(c.an(band), "w"); z = z - z.mean(1, keepdims=True); return z, np.sqrt((np.abs(z) ** 2).mean(1))
    e = seg(c.env(band), "w"); e = e - e.mean(1, keepdims=True); return e, np.sqrt((e ** 2).mean(1))


def _vq_sim(A, kind): return A.real if kind == "e" else np.abs(A)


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


BLOCKS["msb6"] = (lambda c, n="msb6": _ms_feats(c, c.aux[n]))
BLOCKS["vq_beta_4"] = (lambda c, n="vq_beta_4", mode="": _vq_feats(c, c.aux[n], mode))
BLOCKS["vq_mid_4"] = (lambda c, n="vq_mid_4", mode="": _vq_feats(c, c.aux[n], mode))
BLOCKS["vqc_alpha_8"] = (lambda c, n="vqc_alpha_8", mode="": _vq_feats(c, c.aux[n], mode))
BLOCKS["vqt_mid_6"] = (lambda c, n="vqt_mid_6", mode="t": _vq_feats(c, c.aux[n], mode))
