"""Non-deep ensemble member for the FX fusion study: filter-bank tangent-space + logistic regression.
EA-aligned input (per-session EA for training, causal EA with the n0 = 8 prior for test, exactly as the streaming
models), 5 bands (1-4, 4-8, 8-13, 13-30, 30-45 Hz), shrinkage covariance, log map at the identity (EA makes the
session mean ~ I), standardised, multinomial LR (class-balanced). Deterministic, so one result per round.
Output: results/fx_probs/tslr_<ds>_<round>.npz (probs (n, 3), rows in streaming order)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "backbone"))
import bbcore as B
C = B.C; BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]; FS = 120.0
SOS = [butter(4, b, btype="band", fs=FS, output="sos") for b in BANDS]
IU = None


def inv_sqrt(R):
    w, V = np.linalg.eigh(R); w = np.clip(w, 1e-10 * w.max(), None); return (V / np.sqrt(w)) @ V.T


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


def causal_ea(X, R0, n0=8):
    acc = R0 * n0; out = np.empty_like(X)
    for t, x in enumerate(X):
        xc = x - x.mean(-1, keepdims=True); acc = acc + xc @ xc.T / x.shape[-1]; out[t] = inv_sqrt(acc / (n0 + t + 1)) @ x
    return out


def one(ds, rnd, X, M):
    out = ROOT / "results" / "fx_probs" / f"tslr_{ds}_{rnd['round']}.npz"
    if out.exists(): return
    tr, te, _ = C.round_sets(M, rnd); Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea")
    sc = StandardScaler().fit(Ftr := feats(Xa))
    clf = LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced").fit(sc.transform(Ftr), M.y.values[tr])
    T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"]); P = []
    for s, g in T.groupby("sess", sort=True):
        P.append(clf.predict_proba(sc.transform(feats(causal_ea(X[g.row.values], R0)))))
    np.savez_compressed(out, probs=np.concatenate(P).astype(np.float32), rows=T.row.values)
    print(rnd["round"], "done", flush=True)


if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "proteus"; X, M, ch = B.load(ds)
    Parallel(n_jobs=9)(delayed(one)(ds, r, X.astype(np.float64), M) for r in C.rounds(ds, "main"))
