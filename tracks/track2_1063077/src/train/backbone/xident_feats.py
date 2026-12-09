"""Label-free participant-identity features computed from RAW 4 s windows (no Euclidean alignment, no whitening).

All features are per window, deterministic, and depend only on that window (so any causal per-session statistic
can be formed from them later).  Input X: (n, C, T) float32 in microvolts at 120 Hz (T = 480).

Families (name -> (n, d) float32):
  psd    log10 Welch PSD, 1-40 Hz in 1 Hz bins, every channel                       (C*40)
  rpsd   psd minus its per-channel mean over 1-40 Hz  = per-channel spectral SHAPE (gain-free)   (C*40)
  gpsd   channel-average of psd (whole-scalp spectrum)                               (40)
  grpsd  channel-average of rpsd (whole-scalp spectral shape)                       (40)
  bp     log10 band power per channel, bands delta(1-4) theta(4-7) alpha(7-13) beta1(13-20) beta2(20-30) gamma(30-40)  (C*6)
  rbp    bp minus per-channel log total power 1-40 Hz (relative band power)         (C*6)
  cov    log-Euclidean tangent vector (upper triangle of logm) of the 1-40 Hz covariance   (C(C+1)/2)
  corr   same for the correlation matrix (per-channel gain removed)                 (C(C+1)/2)
  lcov   logm of the 1-13 Hz (delta-theta-alpha) covariance                          (C(C+1)/2)
  lcorr  logm of the 1-13 Hz correlation matrix                                      (C(C+1)/2)
  acorr  logm of the 7-13 Hz (alpha) correlation matrix                              (C(C+1)/2)
  acov   logm of the 7-13 Hz covariance (gain kept; ablation of gain-invariance)      (C(C+1)/2)
  tcorr  logm of the 4-7 Hz (theta) correlation matrix                               (C(C+1)/2)
  bcorr  logm of the 13-30 Hz (beta) correlation matrix                              (C(C+1)/2)
  wcorr  logm of the 6-14 Hz (wide alpha) correlation matrix                         (C(C+1)/2)
  ap     aperiodic / periodic summary per channel: 1/f slope, 1/f offset (fit of log10 PSD on log10 f over
         2-40 Hz excluding 6-14 Hz), alpha peak frequency (argmax of PSD residual in 6-14 Hz, 0.5 Hz grid) and
         alpha peak height above the 1/f fit                                        (C*4)
Welch: Hann, nperseg 240 (0.5 Hz), noverlap 120.  Band-pass filters: zero-phase 4th-order Butterworth.
"""
import numpy as np
from scipy.signal import welch, butter, sosfiltfilt

FS = 120.0
BANDS = [(1, 4), (4, 7), (7, 13), (13, 20), (20, 30), (30, 40)]


def _logm_sym(S, eps=1e-6):
    w, V = np.linalg.eigh(S)
    w = np.clip(w, eps * w.max(axis=-1, keepdims=True), None)
    return np.einsum("...ij,...j,...kj->...ik", V, np.log(w), V)


def _triu(S):
    C = S.shape[-1]; iu = np.triu_indices(C)
    w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))[None].astype(np.float32)
    return S[..., iu[0], iu[1]] * w


def _cov(Xb):
    Xc = Xb - Xb.mean(-1, keepdims=True)
    return np.einsum("nct,ndt->ncd", Xc, Xc) / Xb.shape[-1]


def _corr(S):
    d = np.sqrt(np.einsum("nii->ni", S)); return S / (d[:, :, None] * d[:, None, :])


def _bandpass(X, lo, hi):
    sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, X.astype(np.float64), axis=-1)


def _aperiodic(f, L):
    """L: (n, C, F) log10 PSD on 0.5 Hz grid. Fit slope/offset on 2-40 Hz excluding 6-14 Hz; alpha peak in 6-14."""
    fit = (f >= 2) & (f <= 40) & ~((f >= 6) & (f <= 14))
    lf = np.log10(f[fit]); A = np.stack([np.ones_like(lf), lf], 1)                     # (F', 2)
    coef = np.linalg.lstsq(A, L[..., fit].reshape(-1, fit.sum()).T, rcond=None)[0]   # (2, n*C)
    off, slope = coef[0].reshape(L.shape[:2]), coef[1].reshape(L.shape[:2])
    al = (f >= 6) & (f <= 14); fa = f[al]
    resid = L[..., al] - (off[..., None] + slope[..., None] * np.log10(fa)[None, None])
    k = resid.argmax(-1); peakf = fa[k]; peakh = np.take_along_axis(resid, k[..., None], -1)[..., 0]
    return np.stack([slope, off, peakf, peakh], -1).reshape(L.shape[0], -1)


def compute_features(X, families=None):
    X = np.asarray(X, np.float32); n, C, T = X.shape
    f, P = welch(X, fs=FS, nperseg=240, noverlap=120, axis=-1, window="hann")
    L = np.log10(P + 1e-12)                                                             # (n, C, 121), 0.5 Hz
    out = {}
    # 1 Hz bins 1..40 (average of the two 0.5 Hz bins)
    bins = [np.flatnonzero((f >= k - 0.25) & (f < k + 0.75)) for k in range(1, 41)]
    psd = np.stack([L[..., b].mean(-1) for b in bins], -1)                              # (n, C, 40)
    out["psd"] = psd.reshape(n, -1)
    rpsd = psd - psd.mean(-1, keepdims=True); out["rpsd"] = rpsd.reshape(n, -1)
    out["gpsd"] = psd.mean(1); out["grpsd"] = rpsd.mean(1)
    tot = np.log10(np.stack([P[..., (f >= 1) & (f < 40)].sum(-1)], -1) + 1e-12)       # (n, C, 1)
    bp = np.log10(np.stack([P[..., (f >= lo) & (f < hi)].sum(-1) for lo, hi in BANDS], -1) + 1e-12)
    out["bp"] = bp.reshape(n, -1); out["rbp"] = (bp - tot).reshape(n, -1)
    out["ap"] = _aperiodic(f, L).astype(np.float32)
    Xw = _bandpass(X, 1, 40); S = _cov(Xw)
    out["cov"] = _triu(_logm_sym(S)); out["corr"] = _triu(_logm_sym(_corr(S)))
    Xl = _bandpass(X, 1, 13); S = _cov(Xl)
    out["lcov"] = _triu(_logm_sym(S)); out["lcorr"] = _triu(_logm_sym(_corr(S)))
    S = _cov(_bandpass(X, 7, 13)); out["acorr"] = _triu(_logm_sym(_corr(S))); out["acov"] = _triu(_logm_sym(S))
    out["tcorr"] = _triu(_logm_sym(_corr(_cov(_bandpass(X, 4, 7)))))
    out["bcorr"] = _triu(_logm_sym(_corr(_cov(_bandpass(X, 13, 30)))))
    out["wcorr"] = _triu(_logm_sym(_corr(_cov(_bandpass(X, 6, 14)))))
    out = {k: v.astype(np.float32) for k, v in out.items()}
    return out if families is None else {k: out[k] for k in families}


def load_or_compute(X, cache_path):
    """Compute all families once; cache as npz at cache_path (created if absent)."""
    from pathlib import Path
    p = Path(cache_path)
    if p.exists():
        z = np.load(p); return {k: z[k] for k in z.files}
    F = compute_features(X); p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, **F); return F
