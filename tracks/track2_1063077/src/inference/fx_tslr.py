"""filter-bank tangent-space features (verbatim from scripts/fx_tslr.py)."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]; FS = 120.0
SOS = [butter(4, b, btype="band", fs=FS, output="sos") for b in BANDS]
IU = None


def feats(Xa):
    global IU
    out = []
    for sos in SOS:
        Xf = sosfiltfilt(sos, Xa, axis=-1); Cv = np.einsum("nct,ndt->ncd", Xf, Xf) / Xf.shape[-1]
        n = Cv.shape[-1]; tr = np.trace(Cv, axis1=1, axis2=2)[:, None, None]
        Cv = 0.9 * Cv + 0.1 * tr / n * np.eye(n)
        w, V = np.linalg.eigh(Cv); L = (V * np.log(w)[:, None, :]) @ V.transpose(0, 2, 1)
        IU = IU or np.triu_indices(n); coef = np.where(IU[0] == IU[1], 1.0, np.sqrt(2))
        out.append(L[:, IU[0], IU[1]] * coef)
    return np.concatenate(out, 1)
