"""S2 campaign, agent c (2026-11-14): per-window feature blocks that are NOT power / covariance / spectrogram, phase-lag
connectivity (E1), signed slow potentials (agent a) or feedback-locked evoked waveforms (agent b).

numpy only (usable in the submission library): every block maps windows X (n, C, 480) at 120 Hz to (n, d) real features and
uses nothing but the window itself (+ fixed constants / templates fitted on the training participants, block `ms*`).
Families:
  pac    cross-frequency phase-amplitude coupling (mean vector length, complex MVL, Tort MI, cross-site, pre / post feedback)
  aac    cross-frequency amplitude-amplitude coupling (within channel, across regions)
  env    temporal dynamics of band envelopes (distribution shape, bursts, pre / post slope, autocorrelation)
  cpx    time-domain complexity (Hjorth, line length, permutation / sample entropy, Higuchi FD, 1/f slope, instantaneous
         frequency, waveform shape / time-reversal asymmetry / 2:1 phase coupling)
  ocu    ocular / muscle events as information (blink peaks, saccade-like steps, 44-58 Hz power, artefact statistics)
  spa    spatial-pattern dynamics (global field power peaks, microstate-like cluster occupancy / transitions)
Shared per-chunk context `Ctx` caches the FFT, analytic band signals and envelopes so a group of blocks pays for them once.
"""
import numpy as np

FS = 120.0
EDGE = 24                                                            # samples dropped at both ends of FFT-Hilbert signals (0.2 s)
BANDS = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30), lgam=(30, 45), hfa=(44, 48), hfb=(52, 58),
             bb=(1, 45), mid=(2, 20), b2=(16, 26), mu=(6, 30), lp10=(0.5, 10), lp15=(-1, 15), lp30=(1, 30))
B5 = ("delta", "theta", "alpha", "beta", "lgam")
ROIS = dict(FL=["AF3", "F5", "F3", "F1"], FR=["AF4", "F6", "F4", "F2"], FM=["Fz", "FCz", "FC1", "FC2", "Cz"],
            CL=["FC5", "FC3", "C5", "C3", "C1", "CP5", "CP3", "CP1"], CR=["FC6", "FC4", "C6", "C4", "C2", "CP6", "CP4", "CP2"],
            PL=["P5", "P3", "P1", "PO7", "TP7"], PR=["P6", "P4", "P2", "PO8", "TP8"], PM=["CPz", "Pz"])
EPS = 1e-12


def bandmask(T, lo, hi, smooth=1.0):
    """one-sided FFT mask (x2) with raised-cosine edges of `smooth` Hz (same construction as xform.band_masks)."""
    f = np.fft.fftfreq(T, 1 / FS)
    m = np.clip(np.minimum((f - lo) / smooth + 0.5, (hi - f) / smooth + 0.5), 0, 1)
    m = 0.5 - 0.5 * np.cos(np.pi * m); m[f <= 0] = 0; return 2 * m


_MASK = {}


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


def corr_rows(A, B_):
    """Pearson correlation along the last axis of A and B_ (broadcast)."""
    A = A - A.mean(-1, keepdims=True); B_ = B_ - B_.mean(-1, keepdims=True)
    return (A * B_).sum(-1) / (np.sqrt((A ** 2).sum(-1) * (B_ ** 2).sum(-1)) + EPS)


def fz(r): return np.arctanh(np.clip(r, -0.999, 0.999))


BLOCKS = {}                                                          # name -> fn(ctx) -> (n, d)
FITS = {}                                                            # name -> fit(Xtrain (n, C, T) float64, ch) -> aux dict (training-only constants)


def block(name):
    def deco(fn): BLOCKS[name] = fn; return fn
    return deco


# ================================================================================================ pac
def _mvl(c, pbands, abands, s="w", src=None):
    """complex mean vector length z = <a e^{i phi}> / <a> per channel: (n, len(pbands) * len(abands), C)."""
    out = []
    for pb in pbands:
        if src is None: z = seg(c.an(pb), s); u = z / (np.abs(z) + EPS)
        else: u = src[pb]
        for ab in abands:
            a = seg(c.env(ab), s); out.append((a * u).mean(-1) / (a.mean(-1) + EPS))
    return np.stack(out, 1)


@block("pac_mvl")
def pac_mvl(c): return flat(np.abs(_mvl(c, ("theta", "alpha"), ("beta", "lgam"))))


@block("pac_cplx")
def pac_cplx(c): z = _mvl(c, ("theta", "alpha"), ("beta", "lgam")); return flat(z.real, z.imag)


@block("pac_low")
def pac_low(c):
    z = _mvl(c, ("delta",), ("theta", "alpha", "beta", "lgam")); z2 = _mvl(c, ("theta",), ("alpha",)); return flat(np.abs(z), np.abs(z2))


@block("pac_seg")
def pac_seg(c):
    a = np.abs(_mvl(c, ("theta", "alpha"), ("beta", "lgam"), "a")); b = np.abs(_mvl(c, ("theta", "alpha"), ("beta", "lgam"), "b")); return flat(a, b)


@block("pac_mi")
def pac_mi(c, nb=12):
    """Tort modulation index (KL divergence of the phase-binned amplitude distribution from uniform), log scale."""
    out = []
    for pb in ("theta", "alpha"):
        idx = np.clip(((np.angle(seg(c.an(pb), "w")) + np.pi) / (2 * np.pi) * nb).astype(int), 0, nb - 1)
        oh = [(idx == b) for b in range(nb)]; cnt = [o.sum(-1) + 1e-9 for o in oh]
        for ab in ("beta", "lgam"):
            a = seg(c.env(ab), "w"); P = np.stack([(a * o).sum(-1) / n_ for o, n_ in zip(oh, cnt)], -1); P = P / (P.sum(-1, keepdims=True) + EPS)
            out.append(np.log((np.log(nb) + (P * np.log(P + EPS)).sum(-1)) / np.log(nb) + 1e-6))
    return flat(np.stack(out, 1))


@block("pac_x")
def pac_x(c):
    """cross-site PAC: phase of frontal-midline theta / parietal-midline alpha x beta, low-gamma amplitude at every channel."""
    def ph(names, band):
        z = seg(c.an(band)[:, c.ix(names)].mean(1, keepdims=True), "w"); return z / (np.abs(z) + EPS)
    src = dict(theta=ph(["Fz", "FCz", "F1", "F2", "FC1", "FC2"], "theta"), alpha=ph(["Pz", "P1", "P2", "CPz"], "alpha"))
    z = _mvl(c, ("theta", "alpha"), ("beta", "lgam"), "w", src); return flat(np.abs(z), z.real, z.imag)


# ================================================================================================ aac
@block("aac_within")
def aac_within(c):
    """within-channel correlation of log-envelopes between the 5 bands (10 pairs x C), Fisher z."""
    L = [np.log(seg(c.env(b), "w") + 1e-6) for b in B5]
    return flat(np.stack([fz(corr_rows(L[i], L[j])) for i in range(5) for j in range(i + 1, 5)], 1))


def _roi_env(c):
    def f():
        return np.stack([np.stack([seg(c.env(b)[:, c.ix(names)].mean(1), "w") for names in ROIS.values()], 1) for b in B5], 1)   # (n, 5, 8, T')
    return c.memo("roi_env", f)


@block("aac_roi")
def aac_roi(c):
    """cross-band, cross-region correlation of ROI-mean envelopes (5 bands x 8 ROIs; same-band pairs excluded = 640)."""
    E = _roi_env(c); n = len(E); Z = np.log(E.reshape(n, 40, -1) + 1e-6); Z = Z - Z.mean(-1, keepdims=True)
    Z = Z / (np.linalg.norm(Z, axis=-1, keepdims=True) + EPS); R = Z @ Z.transpose(0, 2, 1)
    i, j = np.triu_indices(40, 1); keep = (i // 8) != (j // 8); return fz(R[:, i[keep], j[keep]])


# ================================================================================================ env
@block("env_stat")
def env_stat(c):
    out = []
    for b in B5:
        cv, sk, ku = moments(seg(c.env(b), "w")); out += [np.log(cv + 1e-6), sk, np.log(ku)]
    return flat(np.stack(out, 1))


@block("env_burst")
def env_burst(c):
    """bursts relative to the window's own median envelope (power-free): fraction of time / rate / mean duration above
    1.5 x median, fraction above 2.5 x median."""
    out = []
    for b in ("theta", "alpha", "beta", "lgam"):
        e = seg(c.env(b), "w"); med = np.median(e, -1, keepdims=True) + EPS; ab = e > 1.5 * med
        frac = ab.mean(-1); cnt = (ab[..., 1:] & ~ab[..., :-1]).sum(-1) + ab[..., 0]
        out += [frac, cnt / (e.shape[-1] / FS), np.log((frac * e.shape[-1] + 1) / (cnt + 1)), (e > 2.5 * med).mean(-1)]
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


# ================================================================================================ cpx
def _hj(x):
    d1 = np.diff(x, axis=-1); d2 = np.diff(d1, axis=-1); v0, v1, v2 = x.var(-1) + EPS, d1.var(-1) + EPS, d2.var(-1) + EPS
    mob = np.sqrt(v1 / v0); return np.log(mob), np.log(np.sqrt(v2 / v1) / mob)


@block("hjorth")
def hjorth(c):
    x = c.real("bb"); out = []
    for s in "wab": out += list(_hj(seg(x, s)))
    return flat(np.stack(out, 1))


@block("linelen")
def linelen(c):
    x = seg(c.real("bb"), "w"); d = np.diff(x, axis=-1)
    ll = np.log(np.abs(d).mean(-1) / (x.std(-1) + EPS) + EPS); zc = (x[..., 1:] * x[..., :-1] < 0).mean(-1); ex = (d[..., 1:] * d[..., :-1] < 0).mean(-1)
    return flat(np.stack([ll, zc, ex], 1))


def _pe(x, order, lag):
    """normalised permutation entropy along the last axis (ordinal patterns from pairwise comparisons)."""
    n = x.shape[-1] - (order - 1) * lag; v = [x[..., i * lag:i * lag + n] for i in range(order)]; code = np.zeros(v[0].shape, dtype=np.int64); b = 0
    for i in range(order):
        for j in range(i + 1, order): code += (v[i] < v[j]).astype(np.int64) << b; b += 1
    nc = 1 << b; sh = code.shape[:-1]; m = int(np.prod(sh)); flatc = code.reshape(m, n) + nc * np.arange(m)[:, None]
    P = np.bincount(flatc.ravel(), minlength=m * nc).reshape(m, nc) / n
    H = -(P * np.log(P + EPS)).sum(-1) / np.log(float(np.prod(np.arange(1, order + 1)))); return H.reshape(sh)


@block("pe")
def pe(c):
    x = seg(c.real("bb"), "w"); return flat(np.stack([_pe(x, 3, l) for l in (1, 2, 4, 8)] + [_pe(x, 4, l) for l in (1, 2)], 1))


def _higuchi(x, kmax=8):
    N = x.shape[-1]; L = []
    for k in range(1, kmax + 1):
        Lk = 0
        for m in range(k):
            idx = np.arange(m, N, k); Lk = Lk + np.abs(np.diff(x[..., idx], axis=-1)).sum(-1) * (N - 1) / ((len(idx) - 1) * k) / k
        L.append(np.log(Lk / k + EPS))
    L = np.stack(L, -1); lk = np.log(1.0 / np.arange(1, kmax + 1)); lk = lk - lk.mean(); return (L * lk).sum(-1) / (lk ** 2).sum()


@block("higuchi")
def higuchi(c): x = c.real("bb"); return flat(np.stack([_higuchi(seg(x, s)) for s in "wab"], 1))


def _sampen(x, m=2, r=0.2):
    """sample entropy of every row of x (C, N): -log(A / B), Chebyshev distance, tolerance r x sd."""
    x = (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + EPS); N = x.shape[-1]
    D = np.abs(x[:, :, None] - x[:, None, :]); n = N - m
    d2 = D[:, :n, :n].copy()
    for i in range(1, m): np.maximum(d2, D[:, i:i + n, i:i + n], out=d2)
    Bc = (d2 < r).sum((1, 2)) - n; np.maximum(d2, D[:, m:m + n, m:m + n], out=d2); Ac = (d2 < r).sum((1, 2)) - n
    return -np.log((Ac + 1.0) / (Bc + 1.0))


@block("sampen")
def sampen(c):
    x = c.real("lp30")[..., EDGE:-EDGE:2]; return np.stack([_sampen(xi) for xi in x])


@block("sampen_roi")
def sampen_roi(c):
    x = c.real("lp30"); x = np.stack([x[:, c.ix(names)].mean(1) for names in ROIS.values()], 1)[..., EDGE:-EDGE]
    return flat(np.stack([_sampen(xi[:, ::2]) for xi in x]), np.stack([_sampen(xi[:, ::4]) for xi in x]))


def _welch(c):
    def f():
        w = np.hanning(122)[1:-1]; S = []
        for s0 in range(0, c.T - 119, 60):
            x = c.X[..., s0:s0 + 120]; S.append(np.abs(np.fft.rfft((x - x.mean(-1, keepdims=True)) * w, axis=-1)) ** 2)
        return np.stack(S, 2)                                         # (n, C, 7, 61), 1 Hz bins
    return c.memo("welch", f)


def _slope(P, f, m):
    x = np.log10(f[m]); x = x - x.mean(); y = np.log10(P[..., m] + EPS); return (y * x).sum(-1) / (x ** 2).sum()


@block("specslope")
def specslope(c):
    """1/f exponent (log-log slope of the Welch spectrum over 2-6 + 14-40 Hz, i.e. without the alpha peak) for the whole
    window / pre / post feedback, a high-range slope (20-45 Hz), spectral entropy and centroid (2-45 Hz)."""
    S = _welch(c); f = np.arange(S.shape[-1], dtype=float); lo = ((f >= 2) & (f <= 6)) | ((f >= 14) & (f <= 40)); hi = (f >= 20) & (f <= 45)
    Pw, Pa, Pb = S.mean(2), S[:, :, :3].mean(2), S[:, :, 4:].mean(2); r = (f >= 2) & (f <= 45); q = Pw[..., r] / (Pw[..., r].sum(-1, keepdims=True) + EPS)
    return flat(np.stack([_slope(Pw, f, lo), _slope(Pa, f, lo), _slope(Pb, f, lo), _slope(Pw, f, hi),
                          -(q * np.log(q + EPS)).sum(-1), np.log((q * f[r]).sum(-1))], 1))


@block("ifreq")
def ifreq(c):
    """instantaneous frequency of the band-limited analytic signal: power-weighted mean and (robust) spread for 4 bands,
    plus the post - pre feedback shift of the alpha and beta frequency."""
    out = []
    for b in ("theta", "alpha", "beta", "lgam"):
        z = seg(c.an(b), "w"); p = z[..., 1:] * z[..., :-1].conj(); out.append(np.angle(p.sum(-1)) * FS / (2 * np.pi))
        fi = np.angle(p) * FS / (2 * np.pi); med = np.median(fi, -1, keepdims=True); out.append(np.log(np.median(np.abs(fi - med), -1) + 1e-3))
    for b in ("alpha", "beta"):
        z = c.an(b); fa, fb = [np.angle((seg(z, s)[..., 1:] * seg(z, s)[..., :-1].conj()).sum(-1)) * FS / (2 * np.pi) for s in "ab"]; out.append(fb - fa)
    return flat(np.stack(out, 1))


@block("wshape")
def wshape(c):
    """waveform shape / non-linearity: amplitude skewness and kurtosis (1-45 Hz), time-reversal asymmetry (skewness of the
    increments at lags 1, 2, 4), peak-trough and rise-decay asymmetry of the 6-30 Hz signal, alpha-beta 2:1 phase coupling
    (bicoherence-like, complex + magnitude)."""
    x = seg(c.real("bb"), "w"); _, sk, ku = moments(x); out = [sk, np.log(ku)]
    for l in (1, 2, 4): out.append(moments(x[..., l:] - x[..., :-l])[1])
    m = seg(c.real("mu"), "w"); out += [moments(m)[1], moments(np.diff(m, axis=-1))[1]]
    za, zb = seg(c.an("alpha"), "w"), seg(c.an("b2"), "w"); bc = (za ** 2 * zb.conj()).mean(-1) / ((np.abs(za) ** 2 * np.abs(zb)).mean(-1) + EPS)
    out += [bc.real, bc.imag, np.abs(bc)]
    return flat(np.stack(out, 1))


# ================================================================================================ ocu
def _raw_ctx(c): return c.memo("rawctx", lambda: c if c.Xraw is c.X else Ctx(c.Xraw, c.ch))


def _slide_max(x, h):
    """centred running maximum over 2h + 1 samples (edge padded) along the last axis."""
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(h, h)], mode="edge")
    return np.lib.stride_tricks.sliding_window_view(xp, 2 * h + 1, axis=-1).max(-1)


def _binstat(x, nb=8):
    b = x[..., :x.shape[-1] // nb * nb].reshape(*x.shape[:-1], nb, -1); return b.max(-1), b.min(-1)


@block("blink")
def blink(c):
    """blink-like deflections of the frontal-pole mean and of frontal - parietal (0.5-10 Hz): per 0.5 s bin maximum / minimum,
    window range, number of peaks above 30 / 60 / 100 uV (>= 0.2 s apart), time and size of the largest peak, largest 50 ms step."""
    r = _raw_ctx(c); x = r.real("lp10"); m = lambda L: x[:, r.ix(L)].mean(1)
    sig = [m(["AF3", "AF4"]), m(["AF3", "AF4", "F1", "F2", "Fz"]) - m(["Pz", "P1", "P2", "CPz"])]; out = []
    for v in sig:
        v = v - np.median(v, -1, keepdims=True); mx, mn = _binstat(v); pk = (v >= _slide_max(v, 12))
        rng = v.max(-1) - v.min(-1); st = np.abs(v[:, 6:] - v[:, :-6]).max(-1)
        out.append(np.concatenate([mx, mn, np.stack([v.max(-1), v.min(-1), np.log1p(rng), v.std(-1), np.argmax(v, -1) / v.shape[-1], np.log1p(st)]
                                                    + [(pk & (v > th)).sum(-1).astype(float) for th in (30, 60, 100)], 1)], 1))
    return np.concatenate(out, 1)


@block("sacc")
def sacc(c):
    """saccade-like steps: d(t) = mean of the next 50 ms - mean of the previous 50 ms (25 ms gap) of lateral-frontal and
    vertical derivations (< 15 Hz).  Per 0.5 s bin the largest positive / negative step, window extremes, number of steps
    beyond +-10 / +-20 uV, total step activity."""
    r = _raw_ctx(c); x = r.real("lp15"); g = lambda n: x[:, r.ch.index(n)]; m = lambda L: x[:, r.ix(L)].mean(1)
    sig = [g("F6") - g("F5"), g("FC6") - g("FC5"), m(["F6", "FC6", "F4"]) - m(["F5", "FC5", "F3"]), m(["AF3", "AF4", "F1", "F2", "Fz"]) - m(["Pz", "P1", "P2", "CPz"])]
    out = []
    for v in sig:
        cs = np.concatenate([np.zeros((len(v), 1)), np.cumsum(v, -1)], 1); mean6 = (cs[:, 6:] - cs[:, :-6]) / 6       # mean6[t] = mean v[t:t+6]
        d = mean6[:, 9:] - mean6[:, :-9]; d = d[:, :d.shape[-1] // 8 * 8]; mx, mn = _binstat(d); cnt = []
        for th in (10, 20):
            up = d > th; dn = d < -th
            cnt += [((up[:, 1:] & ~up[:, :-1]).sum(-1) + up[:, 0]).astype(float), ((dn[:, 1:] & ~dn[:, :-1]).sum(-1) + dn[:, 0]).astype(float)]
        out.append(np.concatenate([mx, mn, np.stack([d.max(-1), d.min(-1), np.log1p(np.abs(d).mean(-1))] + cnt, 1)], 1))
    return np.concatenate(out, 1)


@block("hf")
def hf(c):
    """44-48 + 52-58 Hz (muscle range, 50 Hz line excluded): log power pre / post feedback, ratio to 30-45 Hz, envelope
    burstiness (CV, kurtosis) per channel."""
    r = _raw_ctx(c); p = r.env("hfa") ** 2 + r.env("hfb") ** 2; a, b = seg(p, "a"), seg(p, "b"); e = np.sqrt(seg(p, "w")); cv, _, ku = moments(e)
    lg = seg(r.env("lgam") ** 2, "w").mean(-1)
    return flat(np.stack([np.log(a.mean(-1) + EPS), np.log(b.mean(-1) + EPS), np.log(seg(p, "w").mean(-1) + EPS) - np.log(lg + EPS), np.log(cv + 1e-6), np.log(ku)], 1))


@block("hf_asym")
def hf_asym(c):
    """high-frequency power asymmetry (right - left log power) of 14 homologous pairs + frontal vs posterior / temporal vs
    central contrasts, pre / post feedback."""
    r = _raw_ctx(c); p = r.env("hfa") ** 2 + r.env("hfb") ** 2; out = []
    pairs = [("F6", "F5"), ("F4", "F3"), ("F2", "F1"), ("AF4", "AF3"), ("FC6", "FC5"), ("FC4", "FC3"), ("FC2", "FC1"), ("C6", "C5"), ("C4", "C3"), ("C2", "C1"),
             ("TP8", "TP7"), ("CP6", "CP5"), ("P6", "P5"), ("PO8", "PO7")]
    for s in "ab":
        L = np.log(seg(p, s).mean(-1) + EPS); g = lambda n: L[:, r.ch.index(n)]; m = lambda Ln: L[:, r.ix(Ln)].mean(1)
        out += [g(a_) - g(b_) for a_, b_ in pairs]
        out += [m(["AF3", "AF4", "F5", "F6"]) - m(["P1", "P2", "Pz", "CPz"]), m(["TP7", "TP8", "FC5", "FC6", "C5", "C6"]) - m(["C1", "C2", "Cz", "CPz", "FCz"]), L.std(-1)]
    return np.stack(out, 1)


@block("artstat")
def artstat(c):
    r = _raw_ctx(c); x = r.Xraw; xm = x - np.median(x, -1, keepdims=True); sd = x.std(-1) + EPS; d = np.abs(np.diff(x, axis=-1))
    g = xm.std(1); gm = np.median(g, -1, keepdims=True) + EPS
    glob = np.stack([np.log1p((g > 3 * gm).sum(-1)), np.log1p((np.abs(xm) > 100).any(-1).sum(-1)), np.log(g.max(-1) / gm[:, 0])], 1)
    return flat(np.stack([np.log(np.abs(xm).max(-1) + EPS), np.log(d.max(-1) + EPS), np.log(np.abs(xm).max(-1) / sd)], 1), glob)


# ================================================================================================ spa
def _gfp(c, band):
    def f():
        x = c.real(band); x = x - x.mean(1, keepdims=True); return x, x.std(1)
    return c.memo("gfp_" + band, f)


def _gfp_feats(c, band):
    x, g = _gfp(c, band); out = []
    for s in "wab":
        gs = seg(g, s); pk = (gs[:, 1:-1] > gs[:, :-2]) & (gs[:, 1:-1] >= gs[:, 2:]); out.append(pk.sum(-1) / (gs.shape[-1] / FS))
    gs = seg(g, "w"); cv, sk, ku = moments(gs); xs = seg(x, "w"); u = xs / (np.linalg.norm(xs, axis=1, keepdims=True) + EPS)
    gmd = np.sqrt(np.clip(2 - 2 * np.abs((u[..., 1:] * u[..., :-1]).sum(1)), 0, None)).mean(-1)                    # polarity-invariant map change per sample
    for s in "ab":                                                    # omega-like spatial complexity: participation ratio of the spatial covariance spectrum
        xx = seg(x, s); w = np.linalg.eigvalsh(xx @ xx.transpose(0, 2, 1) / xx.shape[-1]); w = np.clip(w, 0, None); out.append(np.log(w.sum(-1) ** 2 / ((w ** 2).sum(-1) + EPS)))
    return np.stack(out + [np.log(cv + 1e-6), sk, np.log(ku), gmd], 1)


@block("gfp")
def gfp(c): return np.concatenate([_gfp_feats(c, b) for b in ("mid", "alpha", "bb")], 1)


def ms_fit(X, ch, k, band="mid", per_win=20, iters=40, restarts=4, seed=0):
    """polarity-invariant (modified) k-means of the average-referenced maps at global-field-power peaks of the training windows."""
    rng = np.random.default_rng(seed); maps = []
    for i in range(0, len(X), 32):
        c = Ctx(X[i:i + 32], ch); x, g = _gfp(c, band); x, g = seg(x, "w"), seg(g, "w")
        for a in range(len(x)):
            pk = np.flatnonzero((g[a, 1:-1] > g[a, :-2]) & (g[a, 1:-1] >= g[a, 2:])) + 1
            if len(pk) > per_win: pk = rng.choice(pk, per_win, replace=False)
            maps.append(x[a][:, pk].T)
    Mp = np.concatenate(maps); Mp = Mp / (np.linalg.norm(Mp, axis=1, keepdims=True) + EPS); best = (-1, None)
    for _ in range(restarts):
        Tm = Mp[rng.choice(len(Mp), k, replace=False)].copy()
        for _ in range(iters):
            A = Mp @ Tm.T; lab = np.abs(A).argmax(1)
            for j in range(k):
                Mj = Mp[lab == j]
                if len(Mj) > 1: w, V = np.linalg.eigh(Mj.T @ Mj); Tm[j] = V[:, -1]
        A = np.abs(Mp @ Tm.T); gev = float((A.max(1) ** 2).mean())
        if gev > best[0]: best = (gev, Tm.copy())
    Tm = best[1]; order = np.argsort(-np.bincount(np.abs(Mp @ Tm.T).argmax(1), minlength=k)); return dict(T=Tm[order], gev=best[0], band=band)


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


for _k in (4, 6, 8):
    FITS[f"ms{_k}"] = (lambda X, ch, k=_k: ms_fit(X, ch, k))
    BLOCKS[f"ms{_k}"] = (lambda c, k=_k: _ms_feats(c, c.aux[f"ms{k}"]))
FITS["msa6"] = lambda X, ch: ms_fit(X, ch, 6, band="alpha")
BLOCKS["msa6"] = lambda c: _ms_feats(c, c.aux["msa6"])

FAMILY = dict(pac=["pac_mvl", "pac_cplx", "pac_low", "pac_seg", "pac_mi", "pac_x"], aac=["aac_within", "aac_roi"],
              env=["env_stat", "env_burst", "env_slope", "env_acf"],
              cpx=["hjorth", "linelen", "pe", "higuchi", "sampen", "sampen_roi", "specslope", "ifreq", "wshape"],
              ocu=["blink", "sacc", "hf", "hf_asym", "artstat"], spa=["gfp", "ms4", "ms6", "ms8", "msa6"])
RAW_ONLY = {"blink", "sacc", "hf", "hf_asym", "artstat"}             # read the physical channels whatever the alignment


def compute(names, X, ch, Xraw=None, aux=None, chunk=16):
    """feature blocks `names` of windows X (n, C, T) -> dict name -> (n, d) float32."""
    out = {b: [] for b in names}
    for i in range(0, len(X), chunk):
        c = Ctx(X[i:i + chunk], ch, None if Xraw is None else Xraw[i:i + chunk], aux)
        for b in names: out[b].append(BLOCKS[b](c))
    return {b: np.concatenate(v).astype(np.float32) for b, v in out.items()}

import xs2c_feat2  # noqa: E402,F401  second-wave blocks register themselves into BLOCKS / FITS / FAMILY (joblib workers import only this module)
