"""time-delay-covariance features of the bundle-M members (functions verbatim from backbone/xs6_feat.py; `block` = the two
branches of xs6_core.parse_block that the members use)."""
import numpy as np
FS = 120.0
TDCB = {'bb': (4, 40), 'mu': (8, 13), 'be': (13, 30), 'th': (4, 8), 'lo': (1, 8), 'hi': (30, 45), 'a': (8, 30), 'w': (1, 45), 'bg': (13, 45), 'tb': (4, 30), 'lb': (1, 30)}
SEGS = {'pre': [(0, 240)], 'post': [(240, 480)], 'diff': [(0, 240), (240, 480)], 'q': [(0, 120), (120, 240), (240, 360), (360, 480)]}
EPS = 1e-12


def _mask(n, lo, hi, tw=1.0):
    f = np.fft.rfftfreq(n, 1 / FS); a = np.clip((f - (lo - tw / 2)) / tw, 0, 1); b = np.clip(((hi + tw / 2) - f) / tw, 0, 1)
    return np.sin(0.5 * np.pi * a) ** 2 * np.sin(0.5 * np.pi * b) ** 2


def bandpass(X, lo, hi):
    n = X.shape[-1]; return np.fft.irfft(np.fft.rfft(X, axis=-1) * _mask(n, lo, hi), n=n, axis=-1)


def tangent(Cv, Rih):
    S = Rih @ Cv @ Rih; S = 0.5 * (S + S.transpose(0, 2, 1)); w, V = np.linalg.eigh(S); L = (V * np.log(np.clip(w, 1e-10, None))[:, None, :]) @ V.transpose(0, 2, 1)
    iu = np.triu_indices(S.shape[-1]); return L[:, iu[0], iu[1]] * np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))


def tdc_cov(Y, tau, p):
    Tn = Y.shape[-1] - (p - 1) * tau; Z = np.concatenate([Y[..., i * tau:i * tau + Tn] for i in range(p)], axis=1); Z = Z - Z.mean(-1, keepdims=True)
    return Z @ Z.transpose(0, 2, 1) / Tn


def f_tdc(X, aux, band, tau, p):
    return tangent(tdc_cov(aux["W"] @ bandpass(X, *TDCB[band]), tau, p), aux["Rih"])


def f_tdcs(X, aux, band, tau, p, mode):
    Y = aux["W"] @ bandpass(X, *TDCB[band]); t = [tangent(tdc_cov(Y[..., s:e], tau, p), aux["Rih"]) for s, e in SEGS[mode]]
    return t[1] - t[0] if mode == "diff" else np.concatenate(t, 1)


def block(name, X, aux):
    """feature block of xs6_core.parse_block: tdr-<region>-<band>-<tau>-<p> (regional, channel indices aux["i"]) or
    tdcs<mode>-<band>-<tau>-<p>-<m> (segments of the window); X float64 (n, C, T) EA windows -> (n, d)."""
    q = name.split("-")
    if name.startswith("tdr-"): return f_tdc(X[:, aux["i"]], aux, q[2], int(q[3]), int(q[4]))
    assert name.startswith("tdcs") and q[0][4:] in SEGS, name
    return f_tdcs(X, aux, q[1], int(q[2]), int(q[3]), q[0][4:])


# ---- shared computation for all members of the bundle (final_pack9.py speed stage): the same arithmetic as bandpass / f_tdc / f_tdcs
_MASKS = {}


class Ctx:
    """one window (1, C, T) float64: its FFT once, each band-passed signal once."""
    def __init__(self, X): self.X = X; self.n = X.shape[-1]; self.F = np.fft.rfft(X, axis=-1); self.bp = {}

    def band(self, b):
        if b not in self.bp:
            k = (self.n, b)
            if k not in _MASKS: _MASKS[k] = _mask(self.n, *TDCB[b])
            self.bp[b] = np.fft.irfft(self.F * _MASKS[k], n=self.n, axis=-1)
        return self.bp[b]


def block_ctx(name, c, aux):
    """block(name, c.X, aux) from the shared context."""
    q = name.split("-")
    if name.startswith("tdr-"): return tangent(tdc_cov(aux["W"] @ c.band(q[2])[:, aux["i"]], int(q[3]), int(q[4])), aux["Rih"])
    mode = q[0][4:]; assert name.startswith("tdcs") and mode in SEGS, name
    Y = aux["W"] @ c.band(q[1]); t = [tangent(tdc_cov(Y[..., s:e], int(q[2]), int(q[3])), aux["Rih"]) for s, e in SEGS[mode]]
    return t[1] - t[0] if mode == "diff" else np.concatenate(t, 1)
