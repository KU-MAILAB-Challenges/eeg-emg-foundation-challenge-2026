"""signed slow-path transform and whitening of the A1 members (functions verbatim from backbone/xs2a_core.py)."""
import numpy as np
import sp_feats as SP
FS = 120.0; N0 = 8.0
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
