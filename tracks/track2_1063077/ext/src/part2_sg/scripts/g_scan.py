"""Branch G (docs/prereg/G_1117.md): cheap scan of NEW member families — signals / representations the R5a2 / S1 ensemble does not have.

Member = feature block of this file -> per-session standardisation (training: session statistics; test: causal running statistics of the windows
delivered so far with the training prior, n0 = 8, clip +-6) -> linear classifier (jm's xe1_conn.fit_clf: lr with C by GroupKFold(3) over training
participants, or slda). This is the member recipe of jm's S6 campaign (track2_jm/backbone/xs6_core.build_one), whose helpers are IMPORTED
READ-ONLY (alignment, causal EA, running standardisation, classifier, round sets, delivery orders); nothing is written in track2_jm.

Families (block grammar; band keys = xs6_feat.TDCB: bb 4-40, mu 8-13, be 13-30, th 4-8, lo 1-8, hi 30-45, a 8-30, w 1-45):
  rk-<band>-<m>-<dil>-<feat>   random-kernel (MiniRocket-type) features: the 84 fixed length-9 kernels (weights -1 / 2) at dilations
                               s = (1, 2, 4, 8) or l = (8, 16, 32, 56) on the m whitened principal components of the band signal; bias per
                               (component, kernel, dilation) = a low-discrepancy quantile of the training convolution outputs; feat p = PPV
                               (share of positive outputs), pm = PPV + MPV (mean of the positive part).
  sg-<band>-<path>-<m>-<lev>-<aug>   truncated path signature (levels 1..lev, Chen recursion) of the m whitened principal components (path x)
                               or of their log envelopes (path e), down-sampled to the band's Nyquist; aug t = time channel, ll = lead-lag
                               (x_t, x_{t-1}) + time. Level-k terms are scaled sign(s) |s|^(1/k).
  hc-<band>-<m>[-<reg|seg>]    Hermitian covariance of the analytic band signal of the m whitened principal components (in-phase AND quadrature
                               coupling), real embedding [[Re, -Im], [Im, Re]] -> tangent space at the training mean, unique entries of
                               log(H) = A + iB (upper A, strict upper B). reg = cen | par | fro | mot (PCA inside the region), seg = pre | post
                               (first / second 240 samples; feedback starts at sample 240).
  bc-<m>-<mode>                bicoherence (quadratic phase coupling) of the m principal components of the 1-45 Hz signal, 4 x 1 s Hann segments,
                               1 Hz bins: mode blk = mean bicoherence in 6 band-pair blocks (th / mu / be), fine = every 2-Hz pair 4-30 Hz.
Name = "<block>.<align>.<clf>[.ctl]"; align = ea | raw; clf = lr | slda; .ctl = chance-level control (training labels permuted inside each
training session, rng 606), the null of the proxy.

Outputs per (config, round): <out>/<config>/<order>/<round>.npz {probs (n, 3) float32, rows} for orders rec, win0-2, run0 (rows = jm's round
test rows = the rows of the base posteriors), <out>/<config>/<round>.json (solo per order, U / L, class recalls, train s, ms / window on one
thread, dims, C). Member dumps are identical for k0-k2 (deterministic, seed-free), as jm's classical members.
Optional --drop D: train on the round's training participants minus D of them (rng [717, round, D]; training-size ladder of the prereg).

  python scripts/g_scan.py --round p1 --cfgs rk-w-8-s-p.ea.lr,sg-mu-x-4-3-t.ea.lr [--out DIR] [--orders ...] [--drop 0] [--smoke]
"""
import sys
sys.dont_write_bytecode = True
import argparse, itertools, json, os, time
from pathlib import Path
import numpy as np, pandas as pd

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[1]; JMB = Path(os.environ.get("JM", __import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_jm'))) / "backbone"   # JM = root of the base pipeline (../src/train of the bundle)
sys.path.insert(0, str(JMB))
import xs6_core as X6, xs6_feat as F                                   # noqa: E402  (read-only imports)
E1 = X6.E1; B, C = X6.B, X6.C; xform = E1.xform
OUTD = Path(os.environ.get("G_SCAN_DIR", __import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/g_scan/d'))); ORDERS = ("rec", "win0", "win1", "win2", "run0"); CLIP = 6.0; FS = 120.0
DIL = {"s": (1, 2, 4, 8), "l": (8, 16, 32, 56)}; COMB = list(itertools.combinations(range(9), 3))
STRIDE = {"lo": 4, "th": 4, "mu": 3, "a": 2, "be": 2, "bb": 1, "w": 1, "hi": 1, "tb": 1, "lb": 2, "bg": 1}
REG = F.REG
BANDP = {"th": (4, 8), "mu": (8, 13), "be": (13, 30)}
_CH = None; SAVE_FZ = False


# ------------------------------------------------------------------------------------------------ helpers
def _vdc(i, b=2):
    q, d = 0.0, 1.0
    while i:
        d *= b; i, r = divmod(i, b); q += r / d
    return q


def analytic(X, lo, hi):
    n = X.shape[-1]; Fx = np.fft.rfft(X, axis=-1) * F._mask(n, lo, hi); full = np.zeros(X.shape[:-1] + (n,), complex); full[..., :Fx.shape[-1]] = 2 * Fx
    return np.fft.ifft(full, axis=-1)


def logm_spd(S):
    S = 0.5 * (S + np.swapaxes(S, -1, -2)); w, V = np.linalg.eigh(S); return (V * np.log(np.clip(w, 1e-10, None))[..., None, :]) @ np.swapaxes(V, -1, -2)


def reg_idx(reg):
    return np.asarray(F.region_idx(_CH, reg))                          # jm's region lists (xs6_feat.REG)


# ------------------------------------------------------------------------------------------------ family rk (random kernels)
def rk_conv(Y, dil):
    """Y (n, m, T) float32 -> (n, m, 84, T): MiniRocket kernels (-1 everywhere, +2 at 3 of 9 taps) at dilation dil, zero padding."""
    T = Y.shape[-1]; p = 4 * dil; Yp = np.pad(Y, ((0, 0), (0, 0), (p, p))); S = np.stack([Yp[..., i * dil:i * dil + T] for i in range(9)], 2)
    A = -S.sum(2); out = np.empty(Y.shape[:2] + (len(COMB), T), np.float32)
    for q, (a, b, c) in enumerate(COMB): out[:, :, q] = A + 3.0 * (S[:, :, a] + S[:, :, b] + S[:, :, c])
    return out


def fit_rk(Xtr, band, m, dil):
    Xb = F.bandpass(Xtr, *F.TDCB[band]); W = F._pca_w(Xb, m); rng = np.random.default_rng(0); sub = rng.choice(len(Xb), min(128, len(Xb)), replace=False)
    Y = np.einsum("dc,nct->ndt", W, Xb[sub]).astype(np.float32); bias = []
    for di, d in enumerate(DIL[dil]):
        Cv = rk_conv(Y, d); q = np.array([[_vdc(1 + (ci * 84 + k) * len(DIL[dil]) + di) for k in range(84)] for ci in range(Y.shape[1])])   # (m, 84)
        flat = np.moveaxis(Cv, (1, 2), (0, 1)).reshape(Y.shape[1], 84, -1); bias.append(np.array([[np.quantile(flat[ci, k], 0.1 + 0.8 * q[ci, k]) for k in range(84)] for ci in range(Y.shape[1])]))
    return dict(W=W, bias=np.stack(bias, -1).astype(np.float32))       # (m, 84, ndil)


def f_rk(X, aux, band, dil, feat):
    Y = np.einsum("dc,nct->ndt", aux["W"], F.bandpass(X, *F.TDCB[band])).astype(np.float32); out = []
    for di, d in enumerate(DIL[dil]):
        Cv = rk_conv(Y, d) - aux["bias"][None, :, :, di, None]; pos = Cv > 0; out.append(pos.mean(-1).reshape(len(X), -1))
        if feat == "pm": out.append((np.where(pos, Cv, 0).sum(-1) / np.maximum(pos.sum(-1), 1)).reshape(len(X), -1))
    return np.concatenate(out, 1)


# ------------------------------------------------------------------------------------------------ family sg (path signatures)
def signature(P, lev):
    """Same output as signature_ref, BIT-identical (27-stage timing fix, 11/18): the per-step Chen updates are formed for all steps at once and
    accumulated with np.cumsum (sequential add, the same order of additions as the loop), so no Python loop over the L - 1 path steps."""
    n, L, d = P.shape; D = np.diff(P, axis=1)                          # (n, L-1, d)
    S1c = np.cumsum(D, 1); S1p = np.concatenate([np.zeros((n, 1, d)), S1c[:, :-1]], 1)       # S1 before / after each step
    inc2 = S1p[:, :, :, None] * D[:, :, None, :] + D[:, :, :, None] * D[:, :, None, :] / 2
    S2c = np.cumsum(inc2, 1); S1, S2 = S1c[:, -1], S2c[:, -1]; out = [S1, np.sign(S2) * np.sqrt(np.abs(S2))]
    if lev >= 3:
        S2p = np.concatenate([np.zeros((n, 1, d, d)), S2c[:, :-1]], 1); dd = D[:, :, :, None] * D[:, :, None, :]
        inc3 = S2p[:, :, :, :, None] * D[:, :, None, None, :] + S1p[:, :, :, None, None] * dd[:, :, None, :, :] / 2 + dd[:, :, :, :, None] * D[:, :, None, None, :] / 6
        S3 = np.cumsum(inc3, 1)[:, -1]; out.append(np.sign(S3) * np.cbrt(np.abs(S3)))
    return np.concatenate([o.reshape(n, -1) for o in out], 1)


def signature_ref(P, lev):
    """P (n, L, d) path -> levels 1..lev of the signature of its piecewise-linear interpolation (Chen), each level-k term scaled sign |.|^(1/k).
    Reference (wave 1 / 9-job screen dumps were made with this loop)."""
    n, L, d = P.shape; D = np.diff(P, axis=1); S1 = np.zeros((n, d)); S2 = np.zeros((n, d, d)); S3 = np.zeros((n, d, d, d)) if lev >= 3 else None
    for t in range(L - 1):
        dx = D[:, t]
        if lev >= 3:
            dd = dx[:, :, None] * dx[:, None, :]
            S3 += S2[:, :, :, None] * dx[:, None, None, :] + S1[:, :, None, None] * dd[:, None, :, :] / 2 + dd[:, :, :, None] * dx[:, None, None, :] / 6
        S2 += S1[:, :, None] * dx[:, None, :] + dx[:, :, None] * dx[:, None, :] / 2; S1 += dx
    out = [S1, np.sign(S2) * np.sqrt(np.abs(S2))]
    if lev >= 3: out.append(np.sign(S3) * np.cbrt(np.abs(S3)))
    return np.concatenate([o.reshape(n, -1) for o in out], 1)


def fit_sg(Xtr, band, m):
    return dict(W=F._pca_w(F.bandpass(Xtr, *F.TDCB[band]), m))


def f_sg(X, aux, band, path, lev, aug):
    Y = np.einsum("dc,nct->ndt", aux["W"], F.bandpass(X, *F.TDCB[band]))
    if path == "e":
        Z = analytic(np.einsum("dc,nct->ndt", aux["W"], X), *F.TDCB[band]); Y = np.log(np.abs(Z) + 1e-3); Y = Y - Y.mean(-1, keepdims=True); st = 6
    else: st = STRIDE.get(band, 1)
    Y = Y[..., ::st]; L = Y.shape[-1]; tch = np.broadcast_to(np.linspace(0, 1, L), (len(Y), 1, L))
    if aug == "ll": Y = np.concatenate([Y[..., 1:], Y[..., :-1], tch[..., 1:]], 1)
    else: Y = np.concatenate([Y, tch], 1)
    return signature(np.moveaxis(Y, 1, 2), lev)


# ------------------------------------------------------------------------------------------------ family hc (Hermitian analytic covariance)
def _hc_cov(Z):
    Hc = Z @ np.conj(np.swapaxes(Z, -1, -2)) / Z.shape[-1]; R, I = Hc.real, Hc.imag
    return np.concatenate([np.concatenate([R, -I], -1), np.concatenate([I, R], -1)], -2)


def fit_hc(Xtr, band, m, sel):
    idx = reg_idx(sel) if sel in REG else np.arange(Xtr.shape[1]); m = min(m, len(idx)); W = F._pca_w(F.bandpass(Xtr[:, idx], *F.TDCB[band]), m)
    Rm = F.chunked(lambda x: _hc_cov(np.einsum("dc,nct->ndt", W, analytic(x[:, idx], *F.TDCB[band])))[:, None], Xtr).mean(0)[0]
    return dict(idx=idx, W=W, Rih=F._isqrt(Rm + 1e-8 * np.eye(len(Rm))), m=m)


def f_hc(X, aux, band, sel):
    Z = np.einsum("dc,nct->ndt", aux["W"], analytic(X[:, aux["idx"]], *F.TDCB[band]))
    if sel == "pre": Z = Z[..., :240]
    elif sel == "post": Z = Z[..., 240:]
    m = aux["m"]; Lg = logm_spd(aux["Rih"] @ _hc_cov(Z) @ aux["Rih"]); A, Bm = Lg[:, :m, :m], Lg[:, m:, :m]
    iu = np.triu_indices(m); ju = np.triu_indices(m, 1)
    return np.concatenate([A[:, iu[0], iu[1]] * np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0)), np.sqrt(2.0) * Bm[:, ju[0], ju[1]]], 1)


# ------------------------------------------------------------------------------------------------ family bc (bicoherence)
def fit_bc(Xtr, m):
    return dict(W=F._pca_w(F.bandpass(Xtr, 1, 45), m))


def f_bc(X, aux, mode):
    Y = np.einsum("dc,nct->ndt", aux["W"], F.bandpass(X, 1, 45)); seg = np.stack([Y[..., i * 120:(i + 1) * 120] for i in range(4)], 2) * np.hanning(120)
    Fx = np.fft.rfft(seg, axis=-1)                                     # (n, m, 4, 61), 1 Hz bins
    if mode == "blk":
        out = []
        for (b1, b2) in [("th", "th"), ("th", "mu"), ("mu", "mu"), ("mu", "be"), ("be", "be"), ("th", "be")]:
            vals = []
            for f1 in range(*BANDP[b1]):
                for f2 in range(*BANDP[b2]):
                    if f2 < f1 or f1 + f2 > 58: continue
                    a = Fx[..., f1] * Fx[..., f2]; c = Fx[..., f1 + f2]; Bs = (a * np.conj(c)).mean(-1)
                    vals.append(np.abs(Bs) / np.sqrt((np.abs(a) ** 2).mean(-1) * (np.abs(c) ** 2).mean(-1) + 1e-20))
            out.append(np.mean(vals, 0))
        return np.concatenate(out, 1)
    out = []
    for f1 in range(4, 31, 2):
        for f2 in range(f1, 31, 2):
            a = Fx[..., f1] * Fx[..., f2]; c = Fx[..., f1 + f2]; Bs = (a * np.conj(c)).mean(-1)
            out.append(np.abs(Bs) / np.sqrt((np.abs(a) ** 2).mean(-1) * (np.abs(c) ** 2).mean(-1) + 1e-20))
    return np.concatenate(out, 1)


# ------------------------------------------------------------------------------------------------ registry
def parse_block(b):
    """-> (fit(Xtr) -> aux, fn(X, aux) -> (n, d))."""
    q = b.split("-")
    if q[0] == "rk":
        band, m, dil, feat = q[1], int(q[2]), q[3], q[4]
        return (lambda Xtr: fit_rk(Xtr, band, m, dil)), (lambda X, aux: f_rk(X, aux, band, dil, feat))
    if q[0] == "sg":
        band, path, m, lev, aug = q[1], q[2], int(q[3]), int(q[4]), q[5]
        return (lambda Xtr: fit_sg(Xtr, band, m)), (lambda X, aux: f_sg(X, aux, band, path, lev, aug))
    if q[0] == "hc":
        band, m, sel = q[1], int(q[2]), (q[3] if len(q) > 3 else "all")
        return (lambda Xtr: fit_hc(Xtr, band, m, sel)), (lambda X, aux: f_hc(X, aux, band, sel))
    if q[0] == "bc":
        m, mode = int(q[1]), q[2]
        return (lambda Xtr: fit_bc(Xtr, m)), (lambda X, aux: f_bc(X, aux, mode))
    if q[0] in ("tdc", "tdr") or b.startswith(("ts", "bp9")):          # jm's existing blocks: only as label-free REPRESENTATIONS for the test-time family (--save-fz)
        X6._CH = list(_CH); fit, fn = X6.parse_block(b); mont = b.partition("~")[2]
        return fit, ((lambda X, aux: fn(X, F.montage(_CH, mont))) if mont else fn)
    raise KeyError(b)


def parse(name):
    p = name.split("."); assert p[1] in ("raw", "ea") and p[2] in ("lr", "slda"), name
    return dict(block=p[0], align=p[1], clf=p[2], ctl="ctl" in p[3:])


def chunked(fn, X, n=96):
    return np.concatenate([fn(np.asarray(X[i:i + n], dtype=np.float64)) for i in range(0, len(X), n)])


def cell_score(y, p, grp):
    return float(np.mean([C.balanced_accuracy(y[grp == g], p[grp == g]) for g in np.unique(grp)]))


# ------------------------------------------------------------------------------------------------ build
_TE = {}


def test_aligned(X, rows, rd, align, prior, o):
    """aligned test windows in delivery order o (causal EA per session, as the submission streams them), cached per (align, order)."""
    key = (align, o, rows[0], len(rows))
    if key not in _TE:
        out = np.empty((len(rows),) + X.shape[1:], np.float32)
        for s_ in pd.unique(rd["sess_te"]):
            i = np.flatnonzero(rd["sess_te"] == s_); i = i[X6.sess_perm(o, rd["code"][s_], rd["run_te"][i])]
            out[i] = E1.align_test(X[rows[i]], prior, align)
        _TE[key] = out
    return _TE[key]


_TR = {}


def build_one(name, rnd, X, M, ch, out, orders=ORDERS, drop=0):
    global _CH
    _CH = list(ch); cfg = parse(name); r = rnd["round"]; t0 = time.time(); rd = X6.round_data(M, rnd); tr, rows = rd["tr"], rd["rows"]
    if drop:
        subs = sorted(set(M.subject.values[tr])); rng = np.random.default_rng([717, int(r[1:]), drop]); gone = set(rng.choice(subs, drop, replace=False).tolist())
        tr = tr[~np.isin(M.subject.values[tr], list(gone))]
    sess = M.sess.values[tr]; y = M.y.values[tr].copy(); fit, fn = parse_block(cfg["block"])
    if cfg["ctl"]:
        rng = np.random.default_rng(606)
        for s_ in np.unique(sess): i = np.flatnonzero(sess == s_); y[i] = y[i][rng.permutation(len(i))]
    key = (cfg["align"], r, drop)
    if key not in _TR: _TR.clear(); _TR[key] = E1.align_train(X[tr], sess, cfg["align"])
    Xtr, prior = _TR[key]; aux = fit(Xtr.astype(np.float64)); Ftr = chunked(lambda x: fn(x, aux), Xtr); assert np.isfinite(Ftr).all(), name
    mu0, sd0 = Ftr.mean(0), Ftr.std(0) + 1e-6
    for s_ in np.unique(sess):
        i = sess == s_; Ftr[i] = np.clip((Ftr[i] - Ftr[i].mean(0)) / (Ftr[i].std(0) + 1e-6), -CLIP, CLIP)
    clf, info = E1.fit_clf(cfg["clf"], Ftr, y, M.subject.values[tr]); t1 = time.time()
    ytrue = M.y.values[rows]; grp = M.sess.values[rows] + "|" + M.context.values[rows]; U = set(rnd["U"]); isU = np.isin(M.subject.values[rows], list(U))
    res = dict(name=name, round=r, drop=drop, n_train_people=int(len(set(M.subject.values[tr]))), d=int(Ftr.shape[1]), train_s=round(t1 - t0, 1), **{k_: (float(v_) if isinstance(v_, (int, float, np.floating)) else v_) for k_, v_ in info.items()})
    Fraw = chunked(lambda x: fn(x, aux), X[rows]) if cfg["align"] == "raw" else None
    dname = name if not drop else f"{name}@n-{drop}"
    for o in orders:
        Xo = None if Fraw is not None else test_aligned(X, rows, rd, cfg["align"], prior, o); probs = np.empty((len(rows), 3), np.float32)
        Fo = Fraw if Fraw is not None else chunked(lambda x: fn(x, aux), Xo); Fz = np.empty(Fo.shape, np.float32) if SAVE_FZ else None
        for s_ in pd.unique(rd["sess_te"]):
            i = np.flatnonzero(rd["sess_te"] == s_); i = i[X6.sess_perm(o, rd["code"][s_], rd["run_te"][i])]
            Fs = np.clip(E1.stream_std(Fo[i].astype(np.float64), mu0, sd0), -CLIP, CLIP); probs[i] = clf.predict_proba(Fs)
            if SAVE_FZ: Fz[i] = Fs
        d = out / dname / o; d.mkdir(parents=True, exist_ok=True); tmp = d / f".{r}.{os.getpid()}.npz"; np.savez(tmp, probs=probs, rows=rows); os.replace(tmp, d / f"{r}.npz")
        if SAVE_FZ: np.save(d / f"{r}_fz.npy", Fz.astype(np.float16))  # causal standardised features (delivery-order dependent) for g_ttm.py
        p = probs.argmax(1); res[f"solo_{o}"] = 100 * cell_score(ytrue, p, grp); res[f"soloU_{o}"] = 100 * cell_score(ytrue[isU], p[isU], grp[isU])
        if (~isU).any(): res[f"soloL_{o}"] = 100 * cell_score(ytrue[~isU], p[~isU], grp[~isU])
        if o == "rec": res.update({f"rec{c}": float((p[ytrue == c] == c).mean()) for c in range(3)})
    xs = X[rows[:24]].astype(np.float64); fn(xs[:1], aux); t2 = time.perf_counter()
    for i in range(24): fn(xs[i:i + 1], aux)
    res["ms_window"] = round(1000 * (time.perf_counter() - t2) / 24, 2); res["total_s"] = round(time.time() - t0, 1)
    (out / dname / f"{r}.json").write_text(json.dumps(res)); return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--round", required=True); ap.add_argument("--cfgs", required=True); ap.add_argument("--out", default=str(OUTD))
    ap.add_argument("--orders", default=",".join(ORDERS)); ap.add_argument("--drop", type=int, default=0)
    ap.add_argument("--force", action="store_true"); ap.add_argument("--save-fz", action="store_true", help="also save the causal standardised test features")
    a = ap.parse_args(); global SAVE_FZ; SAVE_FZ = a.save_fz
    E1._limit(); out = Path(a.out); X, M, ch = B.load("proteus"); rnd = [r for r in C.rounds("proteus", "main") if r["round"] == a.round][0]
    names = [c for c in a.cfgs.split(",") if c]; rows = []
    for nm in names:
        dname = nm if not a.drop else f"{nm}@n-{a.drop}"
        if not a.force and (out / dname / f"{a.round}.json").exists(): print("skip", nm, flush=True); continue
        try:
            res = build_one(nm, rnd, X, M, ch, out, tuple(a.orders.split(",")), a.drop); rows.append(res)
            print(f"{nm} {a.round} d {res['d']} solo rec {res.get('solo_rec', float('nan')):.2f} win0 {res.get('solo_win0', float('nan')):.2f} "
                  f"train {res['train_s']}s total {res['total_s']}s {res['ms_window']} ms/w", flush=True)
        except Exception as e:                                         # one bad configuration must not stop the chunk
            import traceback; traceback.print_exc(); print("FAILED", nm, a.round, repr(e), flush=True)
    od = Path(os.environ.get("T2_OUTPUT_DIR", out)); od.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(od / f"g_scan_{a.round}_{os.getpid()}.csv", index=False); print("G_SCAN_DONE", a.round, len(rows), "of", len(names), flush=True)


if __name__ == "__main__":
    main()
