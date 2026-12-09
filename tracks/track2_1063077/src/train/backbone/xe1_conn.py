"""E1 (2026-11-12): phase-lag / connectivity member family on top of v4a + p1a (docs/NEXT_PLAN_1112.md, docs/E_CAMPAIGN.md).

Why: the two imaginary-coherence classifiers (xc:icoh_ss, R_icoh) are the most indispensable members of v4a (LOO -0.77 / -0.53,
error correlation with the rest ~0.1) although they score ~45 % alone. This script screens more members of that kind.

Members are classical (deterministic, seed-independent): features of one window -> (per-session standardisation) -> linear
classifier. Training = the round's training windows aligned per session with full-session statistics (EA: bbcore.prepare_train;
Riemannian: xobj.rie_train, LAM 0.3); test = the round's test windows streamed causally exactly as the submission does
(EA: xform.fx_causal_ea with the n0 = 8 training prior; Riemannian: xobj.RieStream._align arithmetic; feature standardisation:
causal running mean / var with the training prior, n0 = 8, as xform.ClassicalMember). Same recipe as xform.classical_one /
xmix.fit_classical, which this script reproduces for icoh_ss as a check (`check`).

Features (numpy, per window, any band list): icoh (imaginary coherency), wpli, dwpli (debiased wPLI), lagcoh (lagged
coherence, Pascual-Marqui 2007), oaec (orthogonalised amplitude-envelope correlation, Hipp 2012), psi (phase-slope index,
Nolte 2008; directed, upper triangle). Analytic band signals = xform.band_masks (FFT masks with 1 Hz raised-cosine edges).
Classifiers: lr (C by GroupKFold(3) over training participants, balanced), slda (shrinkage LDA, Ledoit-Wolf), mlp (small MLP).

Outputs (vote-only candidates, kind xc): results/xform/e/e1_<name>/k<k>_<p>.npz (probs (n, m, 3), rows, names, grp, kinds),
identical for k0..k2 (rows are identical across seed sets, checked). Scoring with xe_eval (results/xform/e/e1/*.csv).

  python xe1_conn.py build --cfg wpli_ea,lagcoh_ea --rounds p1,p2,p3 --workers 6       # members -> dumps (+ solo / phi rows)
  python xe1_conn.py group --name grpA --members wpli_ea,lagcoh_ea                   # multi-member candidate from dumps
  python xe1_conn.py score --cand wpli_ea,lagcoh_ea --part fast --workers 6           # xe_eval marginal deltas
  python xe1_conn.py solo --cand wpli_ea --part fast                                  # solo score, phi vs base, per job
  python xe1_conn.py check                                                            # reproduce xc:icoh_ss of fdump (p1)
  python xe1_conn.py time --cfg wpli_ea,...                                           # ms / window per member
"""
import argparse, json, os, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import bbcore as B, xform, xobj                                     # noqa: E402
C = B.C
FS = 120.0; LAM = 0.3; N0 = 8.0
EDIR = ROOT / "results" / "xform" / "e"; OUT = EDIR / "e1"; MDIR = OUT / "models"; FDUMP = ROOT / "results" / "xform" / "fdump"
BANDSETS = {"std": [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)],
            "fine": [(1, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 45)],
            "fine2": [(4, 6), (6, 8), (8, 10), (10, 12), (12, 14), (14, 16), (16, 18), (18, 20), (20, 22), (22, 24), (24, 26), (26, 28), (28, 30)],
            "mu_beta": [(8, 13), (13, 30)]}
# name -> feature list [(feat, bandset, seg)], alignment, classifier.  seg = (a, b) samples of the 480-sample window or None.
CFGS = {
    # --- estimator variants, EA input, standard 5 bands, LR
    "wpli_ea":    dict(feats=[("wpli", "std", None)], align="ea", clf="lr"),
    "dwpli_ea":   dict(feats=[("dwpli", "std", None)], align="ea", clf="lr"),
    "lagcoh_ea":  dict(feats=[("lagcoh", "std", None)], align="ea", clf="lr"),
    "oaec_ea":    dict(feats=[("oaec", "std", None)], align="ea", clf="lr"),
    "psi_ea":     dict(feats=[("psi", "std", None)], align="ea", clf="lr"),
    # --- icoh variants: finer bands, sub-segments, raw input
    "icohf_ea":   dict(feats=[("icoh", "fine", None)], align="ea", clf="lr"),
    "icohf2_ea":  dict(feats=[("icoh", "fine2", None)], align="ea", clf="lr"),
    "icohA_ea":   dict(feats=[("icoh", "std", (0, 240))], align="ea", clf="lr"),
    "icohB_ea":   dict(feats=[("icoh", "std", (240, 480))], align="ea", clf="lr"),
    "icoh_raw":   dict(feats=[("icoh", "std", None)], align="raw", clf="lr"),
    # --- Riemannian input
    "wpli_rie":   dict(feats=[("wpli", "std", None)], align="rie", clf="lr"),
    "lagcoh_rie": dict(feats=[("lagcoh", "std", None)], align="rie", clf="lr"),
    "icohf_rie":  dict(feats=[("icoh", "fine", None)], align="rie", clf="lr"),
    "psi_rie":    dict(feats=[("psi", "std", None)], align="rie", clf="lr"),
    # --- classifier variants on the existing icoh features (EA input, standard bands)
    "icoh_ea_slda": dict(feats=[("icoh", "std", None)], align="ea", clf="slda"),
    "icoh_ea_mlp":  dict(feats=[("icoh", "std", None)], align="ea", clf="mlp"),
    "wpli_ea_slda": dict(feats=[("wpli", "std", None)], align="ea", clf="slda"),
    # --- reproduction of the existing member (check only)
    "icoh_ea":    dict(feats=[("icoh", "std", None)], align="ea", clf="lr"),
}


# ------------------------------------------------------------------------------------------------ features (numpy)
def band_masks_np(T, bands, smooth=1.0):
    """numpy copy of xform.band_masks for an arbitrary band list: (nb, T) one-sided masks with 1 Hz raised-cosine edges."""
    f = np.fft.fftfreq(T, 1 / FS); out = []
    for lo, hi in bands:
        m = np.clip(np.minimum((f - lo) / smooth + 0.5, (hi - f) / smooth + 0.5), 0, 1)
        m = 0.5 - 0.5 * np.cos(np.pi * m); m[f <= 0] = 0; out.append(2 * m)
    return np.stack(out)


_MASKS = {}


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


def chunked(fn, X, n=16): return np.concatenate([fn(X[i:i + n]) for i in range(0, len(X), n)])


# ------------------------------------------------------------------------------------------------ alignment
def _np_fn(R, f):
    w, V = np.linalg.eigh(R); w = np.clip(w, 1e-10 * w.max(), None); return (V * f(w)[None, :]) @ V.T


def rie_causal(X, L0, lam=LAM, n0=N0):
    """xobj.RieStream._align in numpy: causal running shrunk log-Euclidean mean with the training prior; float32 like torch."""
    lacc = np.asarray(L0, np.float64) * n0; out = np.empty_like(X, dtype=np.float32); n = X.shape[1]
    for t, x in enumerate(X):
        xd = x.astype(np.float64); xc = xd - xd.mean(-1, keepdims=True); Cv = xc @ xc.T / x.shape[-1]
        lacc = lacc + _np_fn((1 - lam) * Cv + lam * np.trace(Cv) / n * np.eye(n), np.log)
        A = _np_fn(_np_fn(lacc / (n0 + t + 1), np.exp), lambda w: 1 / np.sqrt(w)).astype(np.float32)
        out[t] = A @ x.astype(np.float32)
    return out


def align_train(X, sess, align):
    if align == "ea": Xa, R0 = B.prepare_train(X, sess, "ea"); return Xa, R0
    if align == "rie": Xa, L0 = xobj.rie_train(X, sess, LAM); return Xa, np.asarray(L0)
    return X.astype(np.float32), None


def align_test(X, prior, align):
    if align == "ea": return xform.fx_causal_ea(X.astype(np.float64), prior).astype(np.float32)
    if align == "rie": return rie_causal(X, prior)
    return X.astype(np.float32)


# ------------------------------------------------------------------------------------------------ classifiers
def fit_clf(kind, F, y, grp):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    if kind == "lr":
        best = (-1, None)
        for Cc in (1e-3, 1e-2, 1e-1, 1.0):
            sc = []
            for a_, b_ in GroupKFold(3).split(F, y, grp):
                p = LogisticRegression(C=Cc, max_iter=3000, class_weight="balanced").fit(F[a_], y[a_]).predict(F[b_])
                sc.append(np.mean([(p[y[b_] == c] == c).mean() for c in np.unique(y[b_])]))
            if np.mean(sc) > best[0]: best = (np.mean(sc), Cc)
        return LogisticRegression(C=best[1], max_iter=3000, class_weight="balanced").fit(F, y), dict(C=best[1], cv=best[0])
    if kind == "slda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=np.ones(3) / 3).fit(F, y), {}
    if kind == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier((64,), alpha=1.0, max_iter=400, random_state=0, early_stopping=False).fit(F, y), {}
    raise KeyError(kind)


# ------------------------------------------------------------------------------------------------ build one member per round
def _limit():
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)


def stream_std(Fs, mu0, sd0, n0=N0):
    """causal running standardisation with the training prior (xform.ClassicalMember / classical_one)."""
    cs = np.cumsum(Fs, 0); cs2 = np.cumsum(Fs ** 2, 0); t = np.arange(1, len(Fs) + 1)[:, None]
    m = (n0 * mu0 + cs) / (n0 + t); v2 = (n0 * (sd0 ** 2 + mu0 ** 2) + cs2) / (n0 + t) - m ** 2
    return (Fs - m) / np.sqrt(np.clip(v2, 1e-12, None))


def build_one(name, rnd, X, M, force=False):
    """train the member of config `name` on round rnd, stream the test windows, write the dumps for k0..k2 + a model pickle."""
    _limit(); cfg = CFGS[name]; r = rnd["round"]; cdir = EDIR / f"e1_{name}"; outs = [cdir / f"k{k}_{r}.npz" for k in range(3)]
    mf = MDIR / f"{name}_{r}.pkl"
    if all(o.exists() for o in outs) and mf.exists() and not force: return dict(name=name, r=r, skipped=True)
    t0 = time.time(); tr, te, _ = C.round_sets(M, rnd); sess = M.sess.values[tr]; y = M.y.values[tr]
    Xa, prior = align_train(X[tr], sess, cfg["align"]); Xa = Xa.astype(np.float64)
    Ftr = chunked(lambda Z: features(cfg["feats"], Z), Xa); mu0, sd0 = Ftr.mean(0), Ftr.std(0) + 1e-6
    for s_ in np.unique(sess):
        i = sess == s_; Ftr[i] = (Ftr[i] - Ftr[i].mean(0)) / (Ftr[i].std(0) + 1e-6)
    clf, info = fit_clf(cfg["clf"], Ftr, y, M.subject.values[tr]); t1 = time.time()
    T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"]); probs = []
    for s_, g in T.groupby("sess", sort=True):
        Xs = align_test(X[g.row.values], prior, cfg["align"]).astype(np.float64)
        Fs = stream_std(chunked(lambda Z: features(cfg["feats"], Z), Xs), mu0, sd0); probs.append(clf.predict_proba(Fs))
    probs = np.concatenate(probs).astype(np.float32); rows = T.row.values
    ref = np.load(FDUMP / f"k0_{r}.npz")["rows"]; assert np.array_equal(ref, rows), f"rows differ from fdump for {r}"
    cdir.mkdir(parents=True, exist_ok=True); MDIR.mkdir(parents=True, exist_ok=True)
    mf.write_bytes(pickle.dumps(dict(name=name, cfg=cfg, mu0=mu0, sd0=sd0, clf=clf, prior=prior, info=info, d=Ftr.shape[1])))
    for o in outs:
        tmp = o.with_name(o.name + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, probs=probs[:, None, :], rows=rows, names=np.array([f"e1:{name}"]), grp=np.array([f"e1_{name}"]), kinds=np.array(["xc"]))
        os.replace(tmp, o)
    y_te = M.y.values[rows]; pred = probs.argmax(1)
    cells = [C.balanced_accuracy(g.y_true.values, g.y_pred.values) for _, g in M.iloc[rows].assign(y_true=y_te, y_pred=pred).groupby(["sess", "context"])]
    return dict(name=name, r=r, d=int(Ftr.shape[1]), solo=float(np.mean(cells)), train_s=round(t1 - t0, 1), stream_s=round(time.time() - t1, 1), **info)


def build(names, rounds_, workers, force=False):
    from joblib import Parallel, delayed, parallel_backend
    X, M, ch = B.load("proteus"); R = [r for r in C.rounds("proteus", "main") if r["round"] in rounds_]
    with parallel_backend("loky", inner_max_num_threads=1):
        out = Parallel(n_jobs=workers)(delayed(build_one)(n, r, X, M, force) for n in names for r in R)
    D = pd.DataFrame(out); OUT.mkdir(parents=True, exist_ok=True); f = OUT / "build_log.csv"
    D.to_csv(f, mode="a", header=not f.exists(), index=False); print(D.to_string(index=False)); return D


def group(name, members):
    """multi-member candidate e1_<name>: concatenation of the member dumps (the group's vote is split equally by xe_eval)."""
    cdir = EDIR / f"e1_{name}"; cdir.mkdir(parents=True, exist_ok=True)
    for f in sorted((EDIR / f"e1_{members[0]}").glob("k*_p*.npz")):
        zs = [np.load(EDIR / f"e1_{m}" / f.name) for m in members]
        assert all(np.array_equal(z["rows"], zs[0]["rows"]) for z in zs)
        np.savez(cdir / f.name, probs=np.concatenate([z["probs"] for z in zs], 1), rows=zs[0]["rows"],
                 names=np.concatenate([z["names"] for z in zs]), grp=np.array([f"e1_{name}"] * len(members)), kinds=np.array(["xc"] * len(members)))
    (cdir / "members.json").write_text(json.dumps(members)); print(name, "<-", members, len(list(cdir.glob('k*_p*.npz'))), "files")


# ------------------------------------------------------------------------------------------------ solo score and error correlation
def solo(cands, jobs):
    import xe_eval as E, xv4 as V
    rows = []
    for k, r in jobs:
        j = V.Job(k, r, feats=False, rie=True); base = E.base_pred(k, r); eb = (base != j.y).astype(float)
        for c in cands:
            z = np.load(EDIR / f"e1_{c}" / f"k{k}_{r}.npz"); assert np.array_equal(z["rows"], j.rows)
            p = z["probs"].mean(1).argmax(1); e = (p != j.y).astype(float); s = j.score(p)
            rows.append(dict(cand=c, k=k, r=r, solo=100 * s["s"], soloU=100 * s["U"], soloL=100 * s["L"], phi=float(np.corrcoef(e, eb)[0, 1]),
                             rescue=100 * float(((p == j.y) & (base != j.y)).mean()), base=100 * j.score(base)["s"]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ check: reproduce xc:icoh_ss
def check(r="p1"):
    """stream the cached xc_icoh_ss model of round r with this script's EA stream + standardisation and compare with fdump."""
    X, M, ch = B.load("proteus"); rnd = [x for x in C.rounds("proteus", "main") if x["round"] == r][0]; tr, te, _ = C.round_sets(M, rnd)
    m = pickle.loads((ROOT / "results" / "xform" / "cache" / f"xc_icoh_ss_{r}.pkl").read_bytes())
    _, R0 = align_train(X[tr], M.sess.values[tr], "ea"); T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"]); P = []
    for s_, g in T.groupby("sess", sort=True):
        Xs = align_test(X[g.row.values], R0, "ea").astype(np.float64)
        P.append(m["clf"].predict_proba(stream_std(chunked(lambda Z: features([("icoh", "std", None)], Z), Xs), m["mu0"], m["sd0"])))
    P = np.concatenate(P); z = np.load(FDUMP / f"k0_{r}.npz"); i = list(z["names"]).index("xc:icoh_ss"); Q = z["probs"][:, i, 0, :]
    print(f"icoh_ss {r}: max |dp| = {np.abs(P - Q).max():.2e}, argmax agreement = {np.mean(P.argmax(1) == Q.argmax(1)):.4f}")
    # Riemannian stream vs xobj.RieStream (torch) on the first session
    import torch
    Xr, L0 = align_train(X[tr], M.sess.values[tr], "rie"); g = next(iter(T.groupby("sess", sort=True)))[1]; Xs = X[g.row.values[:12]]
    rs = xobj.RieStream([], L0, "cpu", "dump", LAM); A = np.stack([rs._align(torch.as_tensor(x)).numpy() for x in Xs])
    print(f"rie stream vs RieStream: max |dx| = {np.abs(A - rie_causal(Xs, L0)).max():.2e} (|x| ~ {np.abs(A).mean():.2e})")
    # band masks
    print(f"band masks vs xform: {np.abs(band_masks_np(480, BANDSETS['std']) - xform.band_masks(480).numpy()).max():.2e}")


# ------------------------------------------------------------------------------------------------ inference time per window
def timeit(names, r="p1", n=60):
    _limit(); X, M, ch = B.load("proteus"); rows = []
    for name in names:
        m = pickle.loads((MDIR / f"{name}_{r}.pkl").read_bytes()); cfg = m["cfg"]; x = X[:n].astype(np.float32)
        Xa = align_test(x, m["prior"], cfg["align"]).astype(np.float64)                      # alignment is shared with the existing members
        features(cfg["feats"], Xa[:1]); t0 = time.perf_counter()
        for i in range(n): f = features(cfg["feats"], Xa[i:i + 1])
        t1 = time.perf_counter()
        for i in range(n): m["clf"].predict_proba(((f - m["mu0"]) / m["sd0"]))
        t2 = time.perf_counter(); rows.append(dict(name=name, d=m["d"], feat_ms=1000 * (t1 - t0) / n, clf_ms=1000 * (t2 - t1) / n))
    D = pd.DataFrame(rows); D["ms"] = D.feat_ms + D.clf_ms; print(D.round(2).to_string(index=False)); return D


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "group", "score", "solo", "check", "time"])
    ap.add_argument("--cfg", default=""); ap.add_argument("--cand", default=""); ap.add_argument("--rounds", default="p1,p2,p3")
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--name", default=""); ap.add_argument("--members", default="")
    ap.add_argument("--part", default="fast"); ap.add_argument("--votes", default="0.1,0.25,0.5,1.0"); ap.add_argument("--tag", default="")
    ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    names = [c for c in (a.cfg or a.cand).split(",") if c]
    if a.cmd == "build": build(names, a.rounds.split(","), a.workers, a.force)
    elif a.cmd == "group": group(a.name, a.members.split(","))
    elif a.cmd == "check": check(a.rounds.split(",")[0])
    elif a.cmd == "time": timeit(names, a.rounds.split(",")[0])
    else:
        import xe_eval as E
        jobs = E.PARTS[a.part]; OUT.mkdir(parents=True, exist_ok=True); tag = a.tag or "+".join(names)
        if a.cmd == "solo":
            D = solo(names, jobs); D.to_csv(OUT / f"solo_{tag}_{a.part}.csv", index=False)
            with pd.option_context("display.width", 200): print(D.groupby("cand")[["solo", "soloU", "soloL", "phi", "rescue"]].mean().round(3).to_string())
        else:
            df = E.run(jobs, [f"e1_{c}" for c in names], tuple(float(v) for v in a.votes.split(",")), None, a.workers)
            df.to_csv(OUT / f"eval_{tag}_{a.part}.csv", index=False); S = E.summary(df); S.to_csv(OUT / f"summary_{tag}_{a.part}.csv", index=False)
            with pd.option_context("display.width", 220): print(S.round(3).to_string(index=False))
