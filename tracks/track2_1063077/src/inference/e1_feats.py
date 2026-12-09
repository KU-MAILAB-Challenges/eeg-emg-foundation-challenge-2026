"""connectivity features of the E1 members (functions verbatim from backbone/xe1_conn.py)."""
import numpy as np
FS = 120.0
BANDSETS = {'std': [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)], 'fine': [(1, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 45)], 'fine2': [(4, 6), (6, 8), (8, 10), (10, 12), (12, 14), (14, 16), (16, 18), (18, 20), (20, 22), (22, 24), (24, 26), (26, 28), (28, 30)], 'mu_beta': [(8, 13), (13, 30)]}
_MASKS = {}


def band_masks_np(T, bands, smooth=1.0):
    """numpy copy of xform.band_masks for an arbitrary band list: (nb, T) one-sided masks with 1 Hz raised-cosine edges."""
    f = np.fft.fftfreq(T, 1 / FS); out = []
    for lo, hi in bands:
        m = np.clip(np.minimum((f - lo) / smooth + 0.5, (hi - f) / smooth + 0.5), 0, 1)
        m = 0.5 - 0.5 * np.cos(np.pi * m); m[f <= 0] = 0; out.append(2 * m)
    return np.stack(out)


def analytic(X, bands):
    """X (n, C, T) float64 -> complex analytic band signals (n, nb, C, T)."""
    key = (X.shape[-1], tuple(bands))
    if key not in _MASKS: _MASKS[key] = band_masks_np(X.shape[-1], bands)
    m = _MASKS[key]; return np.fft.ifft(np.fft.fft(X, axis=-1)[:, None] * m[None, :, None, :], axis=-1)


def _cross(z):
    """z (n, C, T) complex -> S (n, C, C) = z z^H / T, and the power vector (n, C)."""
    S = z @ z.conj().transpose(0, 2, 1) / z.shape[-1]; return S, np.real(np.einsum("nii->ni", S))


def conn_matrix(name, z):
    """one band: z (n, C, T) complex analytic -> (n, C, C) connectivity (symmetric or antisymmetric)."""
    n, Cn, T = z.shape
    if name == "icoh":
        S, p = _cross(z); return S.imag / np.sqrt(p[:, :, None] * p[:, None, :] + 1e-12)
    if name == "lagcoh":                                              # Pascual-Marqui 2007: Im^2 / (Sxx Syy - Re^2)
        S, p = _cross(z); den = p[:, :, None] * p[:, None, :] - S.real ** 2
        return np.sqrt(np.clip(S.imag ** 2 / np.clip(den, 1e-12, None), 0, 1))
    if name in ("wpli", "dwpli"):
        out = np.empty((n, Cn, Cn))
        for i in range(n):                                            # (C, C, T) imaginary part of the cross-spectrum per sample
            Im = np.imag(z[i][:, None, :] * z[i][None, :, :].conj())
            if name == "wpli": out[i] = np.abs(Im.mean(-1)) / (np.abs(Im).mean(-1) + 1e-12)
            else:                                                     # Vinck 2011 debiased estimator
                s1 = Im.sum(-1); s2 = (Im ** 2).sum(-1); a1 = np.abs(Im).sum(-1)
                out[i] = (s1 ** 2 - s2) / (a1 ** 2 - s2 + 1e-12)
        return out
    if name == "oaec":                                                # Hipp 2012: orthogonalise y on x, envelope correlation, symmetrised
        out = np.empty((n, Cn, Cn)); a = np.abs(z); u = z / (a + 1e-12)
        ac = a - a.mean(-1, keepdims=True); ac = ac / (np.linalg.norm(ac, axis=-1, keepdims=True) + 1e-12)
        for i in range(n):
            yo = np.abs(np.imag(z[i][None, :, :] * u[i][:, None, :].conj()))   # (C_x, C_y, T): |y orthogonalised on x|
            yo = yo - yo.mean(-1, keepdims=True); yo = yo / (np.linalg.norm(yo, axis=-1, keepdims=True) + 1e-12)
            r = np.einsum("xt,xyt->xy", ac[i], yo); out[i] = 0.5 * (r + r.T)
        return out
    raise KeyError(name)


def psi_feats(X, bands, seg=120, hop=60):
    """phase-slope index (Nolte 2008) from Welch cross-spectra (1 Hz bins, Hann, 50 % overlap): per band the upper triangle of
    Im( sum_f conj(C(f)) C(f + 1) ), C = complex coherency.  X (n, C, T) -> (n, nb * C(C-1)/2)."""
    n, Cn, T = X.shape; w = np.hanning(seg + 2)[1:-1]; starts = range(0, T - seg + 1, hop)
    Z = np.stack([np.fft.rfft((X[..., s:s + seg] - X[..., s:s + seg].mean(-1, keepdims=True)) * w, axis=-1) for s in starts], 2)   # (n, C, nseg, F)
    S = np.einsum("nisf,njsf->nfij", Z, Z.conj()) / len(starts)                                                    # (n, F, C, C)
    p = np.real(np.einsum("nfii->nfi", S)); Cf = S / np.sqrt(p[..., :, None] * p[..., None, :] + 1e-12)
    f = np.fft.rfftfreq(seg, 1 / FS); iu = np.triu_indices(Cn, 1); out = []
    for lo, hi in bands:
        k = np.flatnonzero((f >= lo) & (f < hi) & (f + 1 <= f[-1]))
        psi = np.imag((Cf[:, k].conj() * Cf[:, k + 1]).sum(1)); out.append(psi[:, iu[0], iu[1]])
    return np.concatenate(out, 1)


def features(spec, X):
    """spec = [(feat, bandset, seg)]; X (n, C, T) float64 -> (n, d)."""
    out = []
    for name, bs, seg in spec:
        Xs = X if seg is None else X[..., seg[0]:seg[1]]; bands = BANDSETS[bs]
        if name == "psi": out.append(psi_feats(Xs, bands)); continue
        Z = analytic(Xs, bands); iu = np.triu_indices(X.shape[1], 1)
        out += [conn_matrix(name, Z[:, b])[:, iu[0], iu[1]] for b in range(len(bands))]
    return np.concatenate(out, 1)
