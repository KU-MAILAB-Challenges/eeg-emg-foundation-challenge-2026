"""K0 + G package (user 11/18 ~11:45; results/tables/k0g_package.md): fit of the four path-signature members of the G bundle gsgtop4
(docs/prereg/G_1117.md Amendment 1-3) with the recipe of scripts/g_scan.py (build_one: EA training alignment with full-session statistics,
fit_sg PCA, signature features with the bit-identical cumsum `signature`, per-session standardisation, jm's xe1_conn.fit_clf lr with C by
GroupKFold(3) over the training participants), imported READ-ONLY from scripts/g_scan.py; the fitted parameters are SAVED (g_scan does not save
them) as plain arrays for the package module (src/track2_lcm/pkg_lcm_sg.py -> lcm_sg.py), and the offline member posteriors are streamed exactly as
g_scan.build_one does (causal EA per session with the training prior, chunked features, xe1_conn.stream_std, clip 6, predict_proba, float32).

  --round all   training = ALL public windows (10 participants, 14 sessions, 2,655 windows) = the package fit; test stream = the same 14 sessions in
                recording order (session, run, start) -> offline reference of the package's member posteriors (check C2)
  --round p1    training = jm's round p1 training set (= the g_scan dumps used by the offline replay k0_p1); test = the round's test rows ->
                compared with the stored dumps <G_SCAN_DIR>/<cfg>/rec/p1.npz (must be equal) and used by the round package k0 p1 (check C2)
Outputs (--out DIR): lcm_sg_<i>.npz (W, mu0, sd0, coef, intercept, classes, C, cv), lcm_sg_prior.npz (R0), lcm_sg_config.json (package form),
offline_post.npz (probs (n, 4, 3) float32, rows, sess, run, start), fit.json (C, cv, dims, finite checks, timings, dump comparison).
C1 determinism = two runs of --round all into two folders, compared array by array (scripts/k0g_compare.py fitcmp).
  python -B scripts/k0g_fit.py --round all --out work/legacy/track2_local/k0g/fit_all_a"""
import sys
sys.dont_write_bytecode = True
import argparse, importlib.util, json, os, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = ["sg-w-x-4-3-t.ea.lr", "sg-w-x-6-3-t.ea.lr", "sg-th-x-8-2-t.ea.lr", "sg-w-x-8-2-t.ea.lr"]      # gsgtop4, the order of scripts/g_lfx_export.py
VOTE = 0.5


def load_gscan():
    spec = importlib.util.spec_from_file_location("g_scan", ROOT / "scripts/g_scan.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G); return G


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--round", required=True, choices=["all", "p1"]); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); assert not (out / "fit.json").exists(), f"{out} has a finished fit: choose a new folder"; out.mkdir(parents=True, exist_ok=True)
    G = load_gscan(); E1, X6, B, C = G.E1, G.X6, G.B, G.C; E1._limit(); t00 = time.time()
    X, M, ch = B.load("proteus"); G._CH = list(ch)
    if a.round == "all":
        tr = np.arange(len(M)); T = M.assign(row=np.arange(len(M))).sort_values(["sess", "run", "start"])
        rows = np.concatenate([g.row.values for _, g in T.groupby("sess", sort=True)])
    else:
        rnd = [r for r in C.rounds("proteus", "main") if r["round"] == a.round][0]; rd = X6.round_data(M, rnd); tr, rows = rd["tr"], rd["rows"]
    sess_tr = M.sess.values[tr]; y = M.y.values[tr].copy(); subj = M.subject.values[tr]; sess_te = M.sess.values[rows]
    rec = dict(round=a.round, n_train=int(len(tr)), n_train_people=int(len(set(subj))), n_train_sessions=int(len(set(sess_tr))), n_test=int(len(rows)),
               test_sessions=int(len(set(sess_te))), members=MEMBERS, vote=VOTE, recipe="scripts/g_scan.py build_one (imported)", python=sys.version.split()[0],
               numpy=np.__version__)
    import sklearn; rec["sklearn"] = sklearn.__version__
    Xtr, prior = E1.align_train(X[tr], sess_tr, "ea"); prior = np.asarray(prior, np.float64)
    np.savez(out / "lcm_sg_prior.npz", R0=prior); rec["prior_shape"] = list(prior.shape)
    # causal EA of the test stream, per session in recording order (g_scan.test_aligned with order rec), shared by the four members (same prior)
    Xo = np.empty((len(rows),) + X.shape[1:], np.float32)
    for s_ in pd.unique(sess_te):
        i = np.flatnonzero(sess_te == s_); Xo[i] = E1.align_test(X[rows[i]], prior, "ea")
    P = np.empty((len(rows), len(MEMBERS), 3), np.float32); cfg_m = []; rec["fits"] = {}
    for j, nm in enumerate(MEMBERS):
        t0 = time.time(); cf = G.parse(nm); assert cf["align"] == "ea" and cf["clf"] == "lr" and not cf["ctl"]; q = cf["block"].split("-")
        band, path, m, lev, aug = q[1], q[2], int(q[3]), int(q[4]), q[5]; assert path == "x" and aug == "t", nm
        fit, fn = G.parse_block(cf["block"]); aux = fit(Xtr.astype(np.float64)); Ftr = G.chunked(lambda x: fn(x, aux), Xtr); fin_tr = bool(np.isfinite(Ftr).all()); assert fin_tr, nm
        mu0, sd0 = Ftr.mean(0), Ftr.std(0) + 1e-6
        for s_ in np.unique(sess_tr):
            i = sess_tr == s_; Ftr[i] = np.clip((Ftr[i] - Ftr[i].mean(0)) / (Ftr[i].std(0) + 1e-6), -G.CLIP, G.CLIP)
        clf, info = E1.fit_clf("lr", Ftr, y, subj); assert list(clf.classes_) == [0, 1, 2], clf.classes_
        Fo = G.chunked(lambda x: fn(x, aux), Xo); fin_te = bool(np.isfinite(Fo).all()); assert fin_te, nm
        for s_ in pd.unique(sess_te):
            i = np.flatnonzero(sess_te == s_); Fs = np.clip(E1.stream_std(Fo[i].astype(np.float64), mu0, sd0), -G.CLIP, G.CLIP); P[i, j] = clf.predict_proba(Fs)
        lo, hi = G.F.TDCB[band]; f = f"lcm_sg_{j}.npz"
        np.savez(out / f, W=np.asarray(aux["W"], np.float64), mu0=mu0, sd0=sd0, coef=np.asarray(clf.coef_, np.float64), intercept=np.asarray(clf.intercept_, np.float64),
                 classes=np.asarray(clf.classes_), C=np.float64(info["C"]), cv=np.float64(info["cv"]))
        cfg_m.append(dict(name=nm, file=f, band=band, lo=float(lo), hi=float(hi), stride=int(G.STRIDE.get(band, 1)), lev=lev, m=m, d=int(Ftr.shape[1])))
        rec["fits"][nm] = dict(d=int(Ftr.shape[1]), C=float(info["C"]), cv=float(info["cv"]), finite_train=fin_tr, finite_test_stream=fin_te, n_iter=[int(v) for v in np.ravel(clf.n_iter_)], seconds=round(time.time() - t0, 1))
        print(nm, rec["fits"][nm], flush=True)
    np.savez(out / "offline_post.npz", probs=P, rows=rows, sess=sess_te.astype(str), run=M.run.values[rows], start=M.start.values[rows], truth=M.y.values[rows])
    (out / "lcm_sg_config.json").write_text(json.dumps(dict(members=cfg_m, vote=VOTE, n0=8, clip=float(G.CLIP), prior_file="lcm_sg_prior.npz",
                                                             group="gsgtop4", fit_round=a.round, builder="scripts/k0g_fit.py"), indent=1))
    if a.round != "all":                                                         # the stored g_scan dumps that the offline replay reads (via g_lfx_export)
        cmp = {}
        for j, nm in enumerate(MEMBERS):
            z = np.load(Path(os.environ.get("G_SCAN_DIR", __import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/g_scan/d'))) / nm / "rec" / f"{a.round}.npz")
            assert np.array_equal(z["rows"], rows), nm; cmp[nm] = dict(max_abs_diff=float(np.abs(z["probs"].astype(np.float64) - P[:, j].astype(np.float64)).max()), bitwise=bool(np.array_equal(z["probs"], P[:, j])))
        rec["vs_stored_dumps"] = cmp; print("vs stored dumps", cmp, flush=True)
    rec["seconds"] = round(time.time() - t00, 1); (out / "fit.json").write_text(json.dumps(rec, indent=1)); print("K0G_FIT_DONE", json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
