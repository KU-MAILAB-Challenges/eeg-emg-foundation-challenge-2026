"""S6 (fork MEM, 2026-11-15, docs/PLUS3_PLAN_1115.md T4): feature blocks of the third new-member search. numpy only.

Block name grammar (xs6_core.parse_block):
  tdc-<band>-<tau>-<p>-<m>     time-delay (augmented) covariance of the m whitened principal components of the band signal,
                               lags 0, tau, .., (p-1) tau samples -> tangent space at the training mean   [fit: W, Rih]
  ts<mode>-<m>[-mb]            segment tangent space (theta, mu, beta; -mb = mu, beta): mode pre | post | diff | q (4 quarters)
                               in the m whitened principal components, reference = training mean of the whole window   [fit]
  <feat>[~<montage>]           per-channel features on a spatial-derivative montage (none | lap4 | lap8 | bip):
      bp9    log power in 9 bands                  psd2   log periodogram, 2 Hz bins 2-44 Hz
      erdF   log band power in 8 half-second bins (theta, mu, beta, low gamma)      erdR  the same minus the window mean
      erdD   DCT coefficients 1-3 of that trajectory
      segd   post-feedback minus pre-feedback log band power (5 bands)              segpp  [pre, post]
      spsh   spectral shape: entropy, centroid, alpha / beta centre of gravity, 1/f slope + offset, alpha / beta residual, SEF90
      mod    modulation spectrum of the mu and beta envelopes (0.25-8 Hz, relative to the mean envelope power)
All functions take float64 (n, C, T) windows (aligned or raw) and return (n, d).
"""
import numpy as np

FS = 120.0
BANDS5 = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
BANDS9 = [(1, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 45)]
BANDS4 = [(4, 8), (8, 13), (13, 30), (30, 45)]
TDCB = {"bb": (4, 40), "mu": (8, 13), "be": (13, 30), "th": (4, 8), "lo": (1, 8), "hi": (30, 45), "a": (8, 30), "w": (1, 45), "bg": (13, 45), "tb": (4, 30), "lb": (1, 30)}
TSB = [(4, 8), (8, 13), (13, 30)]
EPS = 1e-12


def _mask(n, lo, hi, tw=1.0):
    f = np.fft.rfftfreq(n, 1 / FS); a = np.clip((f - (lo - tw / 2)) / tw, 0, 1); b = np.clip(((hi + tw / 2) - f) / tw, 0, 1)
    return np.sin(0.5 * np.pi * a) ** 2 * np.sin(0.5 * np.pi * b) ** 2


def bandpass(X, lo, hi):
    n = X.shape[-1]; return np.fft.irfft(np.fft.rfft(X, axis=-1) * _mask(n, lo, hi), n=n, axis=-1)


def envelope2(X, lo, hi):
    """squared analytic amplitude of the band signal."""
    n = X.shape[-1]; Fx = np.fft.rfft(X, axis=-1) * _mask(n, lo, hi); full = np.zeros(X.shape[:-1] + (n,), complex); full[..., :Fx.shape[-1]] = 2 * Fx
    z = np.fft.ifft(full, axis=-1); return z.real ** 2 + z.imag ** 2


_MONT = {}


def montage(ch, kind):
    """(C', C) spatial-derivative operator from the standard 10-05 positions."""
    key = (tuple(ch), kind)
    if key not in _MONT:
        C = len(ch)
        if kind == "none": A = np.eye(C)
        else:
            import warnings, mne
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
            P = np.array([pos[c] for c in ch]); D = np.linalg.norm(P[:, None] - P[None], axis=-1); np.fill_diagonal(D, np.inf)
            if kind.startswith("lap"):
                k = int(kind[3:]); A = np.eye(C)
                for i in range(C): A[i, np.argsort(D[i])[:k]] -= 1.0 / k
            elif kind == "bip":
                pairs = sorted({tuple(sorted((i, int(j)))) for i in range(C) for j in np.argsort(D[i])[:3]}); A = np.zeros((len(pairs), C))
                for r, (i, j) in enumerate(pairs): A[r, i] = 1.0; A[r, j] = -1.0
            else: raise KeyError(kind)
        _MONT[key] = A
    return _MONT[key]


# ------------------------------------------------------------------------------------------------ per-channel blocks
def f_bp(X, bands):
    n = X.shape[-1]; P = np.abs(np.fft.rfft(X, axis=-1)) ** 2 / n ** 2
    return np.concatenate([np.log((P * _mask(n, lo, hi) ** 2).sum(-1) + EPS) for lo, hi in bands], 1)


def f_psd2(X):
    n = X.shape[-1]; w = np.hanning(n); P = np.abs(np.fft.rfft(X * w, axis=-1)) ** 2 / (w ** 2).sum(); f = np.fft.rfftfreq(n, 1 / FS)
    return np.concatenate([np.log(P[..., (f >= a) & (f < a + 2)].mean(-1) + EPS) for a in range(2, 44, 2)], 1)


def _traj(X, bands, nbin=8):
    n = X.shape[-1]; out = []
    for lo, hi in bands: out.append(np.log(envelope2(X, lo, hi).reshape(X.shape[0], X.shape[1], nbin, n // nbin).mean(-1) + EPS))
    return np.stack(out, 1)                                               # (n, nb, C, nbin)


def f_erd(X, mode):
    L = _traj(X, BANDS4)
    if mode == "F": return L.reshape(len(X), -1)
    if mode == "R": return (L - L.mean(-1, keepdims=True)).reshape(len(X), -1)
    from scipy.fft import dct
    return dct(L, type=2, norm="ortho", axis=-1)[..., 1:4].reshape(len(X), -1)


def f_seg(X, mode):
    a = f_bp(X[..., :240], BANDS5); b = f_bp(X[..., 240:], BANDS5); return b - a if mode == "d" else np.concatenate([a, b], 1)


def f_spsh(X):
    n = X.shape[-1]; w = np.hanning(n); P = np.abs(np.fft.rfft(X * w, axis=-1)) ** 2 / (w ** 2).sum() + EPS; f = np.fft.rfftfreq(n, 1 / FS)
    k = (f >= 2) & (f <= 45); Pk = P[..., k]; fk = f[k]; q = Pk / Pk.sum(-1, keepdims=True); ent = -(q * np.log(q)).sum(-1) / np.log(k.sum())
    def cog(lo, hi): m = (fk >= lo) & (fk <= hi); return (Pk[..., m] * fk[m]).sum(-1) / Pk[..., m].sum(-1)
    fit = ((fk >= 2) & (fk < 7)) | ((fk > 14) & (fk <= 40)); A = np.stack([np.log(fk[fit]), np.ones(fit.sum())], 1); pinv = np.linalg.pinv(A)
    co = np.log(Pk[..., fit]) @ pinv.T; res = np.log(Pk) - (co[..., :1] * np.log(fk) + co[..., 1:])
    ares = res[..., (fk >= 8) & (fk <= 13)].mean(-1); bres = res[..., (fk >= 15) & (fk <= 28)].mean(-1)
    cs = np.cumsum(q, -1); sef = fk[np.clip((cs < 0.9).sum(-1), 0, len(fk) - 1)]
    return np.concatenate([ent, cog(4, 30), cog(7, 14), cog(14, 30), co[..., 0], co[..., 1], ares, bres, sef], 1)


def f_mod(X):
    out = []; MB = [(0.25, 1), (1, 2), (2, 4), (4, 8)]
    for lo, hi in ((8, 13), (13, 30)):
        e = envelope2(X, lo, hi); m = e.mean(-1, keepdims=True); P = np.abs(np.fft.rfft(e - m, axis=-1)) ** 2 / e.shape[-1] ** 2; f = np.fft.rfftfreq(e.shape[-1], 1 / FS)
        out += [np.log(P[..., (f >= a) & (f < b)].mean(-1) + EPS) - 2 * np.log(m[..., 0] + EPS) for a, b in MB]
    return np.concatenate(out, 1)


CH_FEATS = {"bp9": lambda X: f_bp(X, BANDS9), "psd2": f_psd2, "erdF": lambda X: f_erd(X, "F"), "erdR": lambda X: f_erd(X, "R"), "erdD": lambda X: f_erd(X, "D"),
            "segd": lambda X: f_seg(X, "d"), "segpp": lambda X: f_seg(X, "pp"), "spsh": f_spsh, "mod": f_mod}


# ------------------------------------------------------------------------------------------------ covariance blocks
def _isqrt(Cm):
    w, V = np.linalg.eigh(Cm); w = np.clip(w, 1e-10 * w.max(), None); return (V / np.sqrt(w)) @ V.T


def _pca_w(Xb, m):
    """whitened top-m principal components of the pooled covariance of the band signal (m x C)."""
    Xc = Xb - Xb.mean(-1, keepdims=True); C0 = np.einsum("nct,ndt->cd", Xc, Xc) / (Xc.shape[0] * Xc.shape[-1]); w, V = np.linalg.eigh(C0); m = min(m, len(w))
    return (V[:, -m:] / np.sqrt(np.clip(w[-m:], 1e-12 * w.max(), None))).T


def tangent(Cv, Rih):
    S = Rih @ Cv @ Rih; S = 0.5 * (S + S.transpose(0, 2, 1)); w, V = np.linalg.eigh(S); L = (V * np.log(np.clip(w, 1e-10, None))[:, None, :]) @ V.transpose(0, 2, 1)
    iu = np.triu_indices(S.shape[-1]); return L[:, iu[0], iu[1]] * np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))


def tdc_cov(Y, tau, p):
    Tn = Y.shape[-1] - (p - 1) * tau; Z = np.concatenate([Y[..., i * tau:i * tau + Tn] for i in range(p)], axis=1); Z = Z - Z.mean(-1, keepdims=True)
    return Z @ Z.transpose(0, 2, 1) / Tn


def fit_tdc(Xtr, band, tau, p, m):
    Xb = bandpass(Xtr, *TDCB[band]); W = _pca_w(Xb, m); Cm = tdc_cov(W @ Xb, tau, p).mean(0); return dict(W=W, Rih=_isqrt(Cm + 1e-8 * np.eye(len(Cm))))


def f_tdc(X, aux, band, tau, p):
    return tangent(tdc_cov(aux["W"] @ bandpass(X, *TDCB[band]), tau, p), aux["Rih"])


def _cov(Y):
    Y = Y - Y.mean(-1, keepdims=True); return Y @ Y.transpose(0, 2, 1) / Y.shape[-1]


def fit_ts(Xtr, m, bands):
    out = []
    for lo, hi in bands:
        Xb = bandpass(Xtr, lo, hi); W = _pca_w(Xb, m); Cm = _cov(W @ Xb).mean(0); out.append(dict(W=W, Rih=_isqrt(Cm + 1e-8 * np.eye(len(Cm)))))
    return out


SEGS = {"pre": [(0, 240)], "post": [(240, 480)], "diff": [(0, 240), (240, 480)], "q": [(0, 120), (120, 240), (240, 360), (360, 480)]}


def f_ts(X, aux, mode, bands):
    out = []
    for (lo, hi), a in zip(bands, aux):
        Y = a["W"] @ bandpass(X, lo, hi); t = [tangent(_cov(Y[..., s:e]), a["Rih"]) for s, e in SEGS[mode]]
        out.append(t[1] - t[0] if mode == "diff" else np.concatenate(t, 1))
    return np.concatenate(out, 1)


def chunked(fn, X, n=128):
    return np.concatenate([fn(np.asarray(X[i:i + n], dtype=np.float64)) for i in range(0, len(X), n)])


# ------------------------------------------------------------------------------------------------ wave 3: regional / segment / envelope time-delay covariance
REG = {"cen": ("C", "CP", "FC"), "mot": ("C", "CP"), "par": ("P", "PO", "TP"), "fro": ("F", "AF"), "pos": ("CP", "P", "PO", "TP"), "ant": ("F", "AF", "FC")}


def region_idx(ch, reg):
    """channel indices of a scalp region (by the letter part of the 10-20 name); 'left' / 'right' / 'all' by the number."""
    let = [c.rstrip("0123456789z") for c in ch]
    if reg == "all": return np.arange(len(ch))
    if reg in ("left", "right"): return np.array([i for i, c in enumerate(ch) if c[-1].isdigit() and (int(c[-1]) % 2 == 1) == (reg == "left")] + [i for i, c in enumerate(ch) if c.endswith("z")])
    return np.array([i for i, l in enumerate(let) if l in REG[reg]])


def f_tdcs(X, aux, band, tau, p, mode):
    Y = aux["W"] @ bandpass(X, *TDCB[band]); t = [tangent(tdc_cov(Y[..., s:e], tau, p), aux["Rih"]) for s, e in SEGS[mode]]
    return t[1] - t[0] if mode == "diff" else np.concatenate(t, 1)


def _logenv(X, Ws):
    return np.concatenate([0.5 * np.log(envelope2(W @ X, lo, hi) + EPS) for (lo, hi), W in zip(((8, 13), (13, 30)), Ws)], axis=1)


def fit_edc(Xtr, tau, p, m):
    Ws = [_pca_w(bandpass(Xtr, lo, hi), m) for lo, hi in ((8, 13), (13, 30))]; Cm = tdc_cov(_logenv(Xtr, Ws), tau, p).mean(0); return dict(Ws=Ws, Rih=_isqrt(Cm + 1e-8 * np.eye(len(Cm))))


def f_edc(X, aux, tau, p): return tangent(tdc_cov(_logenv(X, aux["Ws"]), tau, p), aux["Rih"])
