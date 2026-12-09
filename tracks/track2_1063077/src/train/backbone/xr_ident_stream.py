"""xr_ident_stream (R campaign / RC, 2026-11-12): STREAMING participant identifier for packaging = the offline `hg_near` signal of
backbone/xident.py + xident_feats.py (results/xform/ident/hg_near_<round>.npz) as a numpy-only class that sees one RAW window at a
time, exactly as the official streaming harness delivers them (raw, un-aligned (C, 480) windows at 120 Hz; one session = one stream).

    from xr_ident_stream import IdentStream
    ident = IdentStream()                         # hg_near: acorr, d 10, no whitening (ridge inf), unseen 'near', a 0.7, prior .5
    ident.fit(Xtr, subj_tr, pos_tr)               # Xtr (n, C, 480) raw training windows, participant id per window, stream position
                                                  #   of every window inside its session (None = the given order per participant)
    ident.save("ident_tables.npz"); ident = IdentStream.load("ident_tables.npz")      # static tables only (about 1.9 MB)
    ident.reset()                                 # at the start of every test session
    p = ident.step(x)                             # x (C, 480) raw window -> posterior (K + 1,) over ident.subjects + 'unseen' (last)
  The posterior is what tta_ops_e4.PHeadSeed / IdentPrior read as Z["ident"]; info["ident_subj"] = ident.subjects.

What it computes (identical to the offline pipeline; every quantity is causal, label-free and reset per session):
  feature   acorr(x) = upper triangle (sqrt(2)-weighted off-diagonal) of logm(correlation matrix) of the 7-13 Hz band-passed window.
            Band-pass = zero-phase 4th-order Butterworth applied to THIS window only (scipy sosfiltfilt, odd padding 27 samples, steady-
            state initial conditions) -> a fixed linear map of the window, stored as the static matrix A (480 x 480): xb = x @ A.T.
  space     standardise (training mean / sd) -> PCA d (training windows) -> global scale W (ridge inf) or shrunk within-class whitening
  model     zbar_t = running mean of the projected features of windows 1..t;  seen s: N(mu_s, (a nu + c/t) I);
            unseen 'near': (1/K) sum_s N(mu_s, (nu + c/t) I)  ('centre': N(mu_0, (su2 + c/t) I));  prior pi_u for unseen.
  calibration (training set only): nu, su2 by leave-one-training-participant-out refits, c from first-half vs second-half session means.
Static tables: A, mu, sd, pca_mean, P, W, means, m0, nu, su2, c (+ config). numpy only (no scipy / torch); deterministic.
The offline reference stored float32 features and did the standardisation / PCA in float32; fit() and step() reproduce those dtypes so
that the posteriors agree to float32 rounding (see results/xform/r/rc/REPORT.md, T4, for the measured differences).

    python xr_ident_stream.py verify [--rounds p1,p2] [--ds proteus]     equality with the offline npz, ms / window, table size
"""
import json
import numpy as np

FS = 120.0


# ------------------------------------------------------------------------------------------------- zero-phase band-pass as a matrix
def butter_bandpass_sos(order, lo, hi, fs):
    """Butterworth band-pass as second-order sections (numpy re-derivation of scipy.signal.butter(order, [lo, hi], 'band', fs=fs,
    output='sos'); the section pairing differs from scipy's, the overall filter is the same)."""
    wn = np.array([lo, hi], np.float64) / (fs / 2); warped = 4.0 * np.tan(np.pi * wn / 2.0)           # pre-warp (bilinear fs = 2)
    p = -np.exp(1j * np.pi * np.arange(-order + 1, order, 2) / (2 * order))                           # analog low-pass prototype poles
    bw = warped[1] - warped[0]; wo = np.sqrt(warped[0] * warped[1])
    plp = p * bw / 2; pbp = np.concatenate([plp + np.sqrt(plp ** 2 - wo ** 2), plp - np.sqrt(plp ** 2 - wo ** 2)]); k = bw ** order
    fs2 = 4.0; pz = (fs2 + pbp) / (fs2 - pbp); kz = k * np.real(fs2 ** order / np.prod(fs2 - pbp))             # bilinear: `order` zeros at +1 and at -1
    pos = pz[pz.imag > 0]; pos = pos[np.argsort(np.abs(pos))]; assert len(pos) == order
    sos = np.zeros((order, 6))
    for q, pp in enumerate(pos): sos[q] = [1.0, 0.0, -1.0, 1.0, -2.0 * pp.real, abs(pp) ** 2]        # zeros (+1, -1) with one conjugate pole pair
    sos[0, :3] *= kz; return sos


def _sos_zi(sos):
    """steady-state initial conditions of every section for a unit step input (scipy.signal.sosfilt_zi)."""
    zi = np.zeros((len(sos), 2)); scale = 1.0
    for q, s in enumerate(sos):
        b, a = s[:3], s[3:]; M = np.array([[1.0 + a[1], -1.0], [a[2], 1.0]]); B = np.array([b[1] - a[1] * b[0], b[2] - a[2] * b[0]])
        zi[q] = scale * np.linalg.solve(M, B); scale *= b.sum() / a.sum()
    return zi


def filtfilt_matrix(sos, T):
    """A (T, T) with sosfiltfilt(sos, x) == x @ A.T for every x of length T (default scipy padding: odd extension of
    3 * (2 * sections + 1) samples, steady-state initial conditions scaled by the first sample of each pass)."""
    ns = len(sos); padlen = 3 * (2 * ns + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))); assert T > padlen
    X = np.eye(T); ext = np.concatenate([2 * X[:, :1] - X[:, padlen:0:-1], X, 2 * X[:, -1:] - X[:, -2:-padlen - 2:-1]], axis=1)
    zi = _sos_zi(sos)

    def run(v):                                                       # direct-form II transposed cascade, every section's zi scaled by the first sample
        x0 = v[:, 0]; out = v.copy()
        for q, s in enumerate(sos):
            b0, b1, b2, _, a1, a2 = s; z0 = zi[q][0] * x0; z1 = zi[q][1] * x0; nxt = np.empty_like(out)
            for t in range(out.shape[1]):
                xt = out[:, t]; yt = b0 * xt + z0; z0 = b1 * xt - a1 * yt + z1; z1 = b2 * xt - a2 * yt; nxt[:, t] = yt
            out = nxt
        return out

    y = run(ext); y = run(y[:, ::-1])[:, ::-1]; return np.ascontiguousarray(y[:, padlen:-padlen].T)      # column j = response to e_j


# ------------------------------------------------------------------------------------------------- feature
def _logm_sym(S, eps=1e-6):
    w, V = np.linalg.eigh(S); w = np.clip(w, eps * w.max(axis=-1, keepdims=True), None)
    return np.einsum("...ij,...j,...kj->...ik", V, np.log(w), V)


def acorr_features(X, A):
    """X (n, C, T) raw windows -> (n, C (C + 1) / 2) float32, = xident_feats.compute_features(X)['acorr'] (band-pass via A)."""
    X = np.asarray(X, np.float32).astype(np.float64); Xb = X @ A.T; Xc = Xb - Xb.mean(-1, keepdims=True)
    S = np.einsum("nct,ndt->ncd", Xc, Xc) / Xb.shape[-1]; d = np.sqrt(np.einsum("nii->ni", S)); L = _logm_sym(S / (d[:, :, None] * d[:, None, :]))
    C = L.shape[-1]; iu = np.triu_indices(C); w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))[None].astype(np.float32)
    return (L[..., iu[0], iu[1]] * w).astype(np.float32)


# ------------------------------------------------------------------------------------------------- space / calibration (xident)
def _fit_space(Ztr, subj_tr, d, ridge):
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    Zs = (Ztr - mu) / sd; pm = Zs.mean(0); Zc = Zs - pm
    _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
    P = Vt[:d].T; P = P * np.sign(P[np.abs(P).argmax(0), np.arange(d)])[None]                    # deterministic sign
    Zp = Zc @ P; subs = sorted(set(subj_tr)); K = len(subs)
    means = np.stack([Zp[subj_tr == s].mean(0) for s in subs])
    R = np.concatenate([Zp[subj_tr == s] - means[i] for i, s in enumerate(subs)]); Sw = R.T @ R / (len(R) - K)
    if np.isinf(ridge): W = np.eye(d) / np.sqrt(np.trace(Sw) / d)                                # plain PCA metric (global scale only)
    else:
        Sw += ridge * np.trace(Sw) / d * np.eye(d); w, V = np.linalg.eigh(Sw); W = V @ np.diag(w ** -0.5) @ V.T
    mw = means @ W
    return dict(mu=mu, sd=sd, pca_mean=pm, P=P, W=W, means=mw, m0=mw.mean(0), subs=subs, d=d)


def _transform(m, Z): return (((Z - m["mu"]) / m["sd"] - m["pca_mean"]) @ m["P"]) @ m["W"]


class IdentStream:
    TABLES = ("A", "mu", "sd", "pca_mean", "P", "W", "means", "m0")

    def __init__(self, d=10, ridge=np.inf, unseen="near", a=0.7, pi_u=0.5, band=(7.0, 13.0), order=4, fs=FS):
        self.cfg = dict(d=int(d), ridge=float(ridge), unseen=unseen, a=float(a), pi_u=float(pi_u), band=[float(band[0]), float(band[1])], order=int(order), fs=float(fs))
        self.subjects = None; self.t = 0

    # ---- training-time (static tables) ----
    def fit(self, X, subj, pos=None, feats=None):
        """X (n, C, T) raw training windows; subj (n,) participant ids; pos (n,) stream position of each window inside its session
        (None: the order given, per participant). feats: optional precomputed acorr features (n, C(C+1)/2) (skips the filtering)."""
        c = self.cfg; subj = np.asarray(subj).astype(str); n = len(subj)
        T_ = X.shape[-1] if X is not None else 480
        self.A = filtfilt_matrix(butter_bandpass_sos(c["order"], c["band"][0], c["band"][1], c["fs"]), T_)
        Z = np.asarray(feats, np.float32) if feats is not None else np.concatenate([acorr_features(X[i:i + 64], self.A) for i in range(0, n, 64)])
        if pos is None:
            pos = np.zeros(n, int)
            for s in set(subj): m = subj == s; pos[m] = np.arange(m.sum())
        pos = np.asarray(pos); d, ridge = c["d"], c["ridge"]; m = _fit_space(Z, subj, d, ridge); near, cen = [], []
        for h in m["subs"]:                                                                       # leave-one-participant-out calibration
            keep = subj != h; mh = _fit_space(Z[keep], subj[keep], d, ridge); zb = _transform(mh, Z[~keep]).mean(0)
            near.append(((zb - mh["means"]) ** 2).sum(1).min() / d); cen.append(((zb - mh["m0"]) ** 2).sum() / d)
        Y = _transform(m, Z); cc = []
        for s_ in m["subs"]:                                                                      # within-session autocorrelation factor
            ms = subj == s_; half = np.median(pos[ms]); a_ = ms & (pos < half); b_ = ms & (pos >= half)
            cc.append(((Y[a_].mean(0) - Y[b_].mean(0)) ** 2).sum() / d / (1.0 / a_.sum() + 1.0 / b_.sum()))
        for k_ in ("mu", "sd", "pca_mean", "P", "W", "means", "m0"): setattr(self, k_, m[k_])
        self.nu, self.su2, self.c = float(np.median(near)), float(np.median(cen)), float(np.mean(cc)); self.subjects = [str(s) for s in m["subs"]]; self._prep(); self.reset(); return self

    def _prep(self):
        C = int(round((np.sqrt(8 * len(self.mu) + 1) - 1) / 2)); self.C = C; self._iu = np.triu_indices(C)
        self._tw = np.where(self._iu[0] == self._iu[1], 1.0, np.sqrt(2.0)).astype(np.float32); self.K = len(self.subjects); self._d = self.means.shape[1]
        c = self.cfg; self._lps = np.log((1 - c["pi_u"]) / self.K); self._lpu = np.log(c["pi_u"]); self._At = np.ascontiguousarray(self.A.T)

    def tables(self):
        out = {k: getattr(self, k) for k in self.TABLES}; out.update(nu=np.float64(self.nu), su2=np.float64(self.su2), c=np.float64(self.c),
                                                                 subjects=np.array(self.subjects), config=np.array(json.dumps(self.cfg)))
        return out

    def table_bytes(self): return int(sum(np.asarray(v).nbytes for v in self.tables().values()))
    def save(self, path): np.savez(path, **self.tables())

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False); cfg = json.loads(str(z["config"])); o = cls(**cfg)
        for k in cls.TABLES: setattr(o, k, z[k])
        o.nu, o.su2, o.c = float(z["nu"]), float(z["su2"]), float(z["c"]); o.subjects = [str(s) for s in z["subjects"]]; o._prep(); o.reset(); return o

    # ---- test-time (causal, label-free, one window at a time) ----
    def reset(self):
        self.t = 0; self.acc = None

    def feature(self, x):
        """acorr feature (C (C + 1) / 2,) float32 of ONE raw window x (C, T)."""
        xb = np.asarray(x, np.float32).astype(np.float64) @ self._At; xc = xb - xb.mean(-1, keepdims=True); S = xc @ xc.T / xb.shape[-1]
        dg = np.sqrt(np.diag(S)); w, V = np.linalg.eigh(S / (dg[:, None] * dg[None, :])); w = np.clip(w, 1e-6 * w.max(), None)
        L = (V * np.log(w)) @ V.T; return (L[self._iu] * self._tw).astype(np.float32)

    def step(self, x):
        """x (C, T) raw window -> posterior (K + 1,) float64 over self.subjects + 'unseen' given windows 1..t of this session."""
        return self.step_feat(self.feature(x))

    def step_feat(self, f):
        y = (((f - self.mu) / self.sd - self.pca_mean) @ self.P) @ self.W
        self.acc = y.astype(np.float64) if self.acc is None else self.acc + y; self.t += 1
        c = self.cfg; t = float(self.t); zbar = self.acc / t; noise = self.c / t; d = self._d
        d2 = ((zbar[None, :] - self.means) ** 2).sum(-1); v_s = c["a"] * self.nu + noise; ll_s = -0.5 * d2 / v_s - 0.5 * d * np.log(v_s) + self._lps
        if c["unseen"] == "near":
            v_u = self.nu + noise; ll_u = np.logaddexp.reduce(-0.5 * d2 / v_u - 0.5 * d * np.log(v_u)) - np.log(self.K) + self._lpu
        else:
            v_u = self.su2 + noise; ll_u = -0.5 * ((zbar - self.m0) ** 2).sum() / v_u - 0.5 * d * np.log(v_u) + self._lpu
        ll = np.append(ll_s, ll_u); ll -= ll.max(); p = np.exp(ll); return p / p.sum()


# ------------------------------------------------------------------------------------------------- verification (uses scipy / xident)
def verify(rounds=("p1", "p2"), ds="proteus", hi=0.5, T0=10, tag="hg_near"):
    import sys, time
    from pathlib import Path
    import pandas as pd
    HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
    import xident as XI, xident_feats as XF
    from scipy.signal import butter, sosfiltfilt
    ROOT = HERE.parent; d = ROOT / "results" / XI.DATA_DIR[ds]; X = np.load(d / "windows_X.npy", mmap_mode="r"); M = pd.read_csv(d / "windows_meta.csv"); M["sess"] = M.subject + "_s" + M.session.astype(str)
    Fc = np.load(XI.OUT / "cache" / ("feats.npz" if ds == "proteus" else f"feats_{ds}.npz"))["acorr"]; R = json.loads((ROOT / "results" / "sim" / "splits.json").read_text())[ds]
    T_ = X.shape[-1]; sos_np = butter_bandpass_sos(4, 7, 13, FS); A = filtfilt_matrix(sos_np, T_); sos_sp = butter(4, [7, 13], btype="band", fs=FS, output="sos")
    rng = np.random.default_rng(0); xr = rng.standard_normal((8, T_)).cumsum(1); ref = sosfiltfilt(sos_sp, xr, axis=-1)
    print(f"[filter] numpy filtfilt matrix vs scipy.sosfiltfilt on random walks: max |diff| {np.abs(xr @ A.T - ref).max():.2e} (signal sd {ref.std():.2f}); A {A.shape} {A.nbytes / 1e6:.2f} MB")
    out = []
    for rn in rounds:
        rnd = [q for q in R if q["round"] == rn][0]; tr, te = XI.round_sets(M, rnd); z = np.load(XI.OUT / f"{tag}_{rn}.npz", allow_pickle=True); cfg = json.loads(str(z["config"]))
        idn = IdentStream(d=cfg["d"], ridge=float(cfg["ridge"]), unseen=cfg["unseen"], a=cfg["a"]); t0 = time.perf_counter()
        idn.fit(np.asarray(X[tr]), M.subject.values[tr], XI.stream_pos(M, tr)); tfit = time.perf_counter() - t0
        rows, sess, subj = XI.stream_order(M, te); assert np.array_equal(rows, z["rows"]) and idn.subjects == [str(s) for s in z["subjects"]]
        mo = XI.fit_hg(Fc[tr], M.subject.values[tr], cfg["d"], float(cfg["ridge"]), XI.stream_pos(M, tr))          # offline tables
        tabd = {k: float(np.abs(np.asarray(getattr(idn, k), np.float64) - np.asarray(mo[k], np.float64)).max()) for k in ("mu", "sd", "pca_mean", "P", "W", "means")}
        tabd.update({k: abs(getattr(idn, k) - mo[k]) for k in ("nu", "c")})
        Pq = np.empty((len(rows), idn.K + 1)); fd = 0.0; fdn = 0; tt = 0.0; prev = None
        for q, rr in enumerate(rows):
            if sess[q] != prev: idn.reset(); prev = sess[q]
            x = np.asarray(X[rr]); t0 = time.perf_counter(); f = idn.feature(x); Pq[q] = idn.step_feat(f); tt += time.perf_counter() - t0
            df_ = np.abs(f - Fc[rr]); fd = max(fd, float(df_.max())); fdn += int((df_ > 0).sum())
        Po = z["probs"].astype(np.float64); dP = np.abs(Pq - Po); K = idn.K
        pos = np.zeros(len(rows), int); prev = None; c_ = 0
        for q in range(len(rows)):
            if sess[q] != prev: prev = sess[q]; c_ = 0
            pos[q] = c_; c_ += 1
        m = pos >= T0; rq = (Pq[:, :K].max(1) >= hi); ro = (Po[:, :K].max(1) >= hi); same_dec = bool(np.array_equal(rq[m], ro[m]) and np.array_equal(Pq[m][rq[m], :K].argmax(1), Po[m][ro[m], :K].argmax(1)))
        ev = []
        for s in pd.unique(sess):                                                                 # seeding event per session (first window >= T0 with conf >= hi)
            ii = np.flatnonzero((sess == s) & m); a_ = ii[rq[ii]]; b_ = ii[ro[ii]]
            ev.append((int(pos[a_[0]]) if len(a_) else -1, int(Pq[a_[0], :K].argmax()) if len(a_) else -1) == (int(pos[b_[0]]) if len(b_) else -1, int(Po[b_[0], :K].argmax()) if len(b_) else -1))
        margin = float(np.abs(Po[m, :K].max(1) - hi).min())
        idn.save(XI.OUT.parent / "r" / "rc" / f"ident_tables_{ds}_{rn}.npz"); l2 = IdentStream.load(XI.OUT.parent / "r" / "rc" / f"ident_tables_{ds}_{rn}.npz"); l2.reset(); p0 = l2.step(np.asarray(X[rows[0]]))
        res = dict(ds=ds, round=rn, n_train=len(tr), n_test=len(rows), K=K, max_abs_dP=float(dP.max()), mean_abs_dP=float(dP.mean()), max_abs_dP_vs_f32=float(np.abs(Pq.astype(np.float32) - z["probs"]).max()),
                   top1_same=float((Pq.argmax(1) == Po.argmax(1)).mean()), routed_windows_hi=int(ro[m].sum()), routing_decisions_identical=same_dec, seed_events_identical=bool(all(ev)), n_sessions=len(ev),
                   min_margin_to_hi=margin, feat_max_abs_diff=fd, feat_n_diff=fdn, feat_n=int(Fc.shape[1] * len(rows)), ms_per_window=1000 * tt / len(rows), fit_seconds=tfit, table_MB=idn.table_bytes() / 1e6,
                   reload_ok=bool(np.allclose(p0, Pq[0], atol=0, rtol=0)), **{"tab_" + k: v for k, v in tabd.items()})
        out.append(res); print(json.dumps(res, indent=1), flush=True)
    return pd.DataFrame(out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--rounds", default="p1,p2"); ap.add_argument("--ds", default="proteus"); a = ap.parse_args()
    if a.cmd == "verify":
        D = verify(tuple(a.rounds.split(",")), a.ds)
        from pathlib import Path
        D.to_csv(Path(__file__).resolve().parent.parent / "results" / "xform" / "r" / "rc" / f"t4_verify_{a.ds}.csv", index=False)
