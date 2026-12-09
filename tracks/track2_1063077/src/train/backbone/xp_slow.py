"""Protocol-derived member family (2026-11-12): SIGNED SLOW POTENTIALS on top of v4a + p1a.

Why (docs/PROTOCOL_IDEAS_1112.md): in both interfaces the three tasks are tied to different screen positions (Graz arrow / bar
directions, BrainHero lanes), so the gaze during the task and the feedback differs per class and leaves signed slow potentials
(corneo-retinal dipole + sustained cortical potentials) that are consistent across participants (WORD: right frontal positive
in 9/10 participants; SUB: frontal-parietal negative before / positive after the feedback onset in 8-9/10). Every v4a member
is a power / covariance / spectrogram model except JMNet (which only leaks slow potentials through its 1-4 Hz Morlet kernels),
i.e. the SIGN of these potentials is hardly used. This script builds classical members on the signed time course.

Features of one window (C, 480) at 120 Hz:  bins of T/nb samples -> channel means -> (C, nb) signed values
  sl<nb>     all 41 channels x nb bins                       slg<nb>   12 derivations (lateral pairs, frontal - parietal) x nb bins
  + "d" suffix: the window mean of every channel removed (shape only);  + "m": the window mean only (C values)
Alignment raw | ea, per-session standardisation (training: session statistics; test: causal running statistics with the
training prior, n0 = 8) and classifier (lr | slda) exactly as xe1_conn / xform.classical_one.

  python xp_slow.py build --cfg a,b --rounds p1,p2,p3 --workers 6      members -> results/xform/e/sp_<name>/k<k>_<p>.npz
  python xp_slow.py solo  --cand a,b --part fast                        solo score, error correlation with the base
  python xp_slow.py score --cand a,b --part fast --votes 0.25,0.5,1     marginal delta on top of v4a + p1a (xe_eval)
  python xp_slow.py group --name g --members a,b
"""
import argparse, json, os, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import xe1_conn as E1                                               # noqa: E402  (alignment, classifiers, causal standardisation)
B, C = E1.B, E1.C
EDIR = E1.EDIR; OUT = EDIR / "sp"; MDIR = OUT / "models"; FDUMP = E1.FDUMP
PAIRS = [("F6", "F5"), ("FC6", "FC5"), ("C6", "C5"), ("TP8", "TP7"), ("F4", "F3"), ("FC4", "FC3"), ("C4", "C3"), ("CP4", "CP3"), ("P6", "P5")]
FRONT, BACK = ["AF3", "AF4"], ["P1", "P2", "Pz"]; FRONT2, BACK2 = ["F1", "F2", "Fz"], ["CP1", "CP2", "CPz"]
CH = [None]


def bins(X, nb): n, c, t = X.shape; return X.reshape(n, c, nb, t // nb).mean(-1)


def deriv(X):
    ch = CH[0]; ix = lambda n: ch.index(n); m = lambda L: X[:, [ix(n) for n in L]].mean(1)
    return np.stack([X[:, ix(a)] - X[:, ix(b)] for a, b in PAIRS] + [m(FRONT) - m(BACK), m(FRONT2) - m(BACK2), m(FRONT) - m(FRONT2)], 1)


def features(spec, X):
    """spec = dict(kind sl | slg, nb, mode '' | d | m | dm, seg (a, b) | None)."""
    X = X if spec.get("seg") is None else X[..., spec["seg"][0]:spec["seg"][1]]
    Z = bins(deriv(X) if spec["kind"] == "slg" else X, spec["nb"]); mode = spec.get("mode", ""); mu = Z.mean(-1, keepdims=True)
    if mode == "d": Z = Z - mu
    elif mode == "m": Z = mu
    elif mode == "dm": Z = np.concatenate([Z - mu, mu], -1)
    return Z.reshape(len(Z), -1)


def _c(kind, nb, align, clf, mode="", seg=None): return dict(spec=dict(kind=kind, nb=nb, mode=mode, seg=seg), align=align, clf=clf)


CFGS = {
    "sl8_raw":   _c("sl", 8, "raw", "lr"),   "sl8_ea":    _c("sl", 8, "ea", "lr"),   "sl16_raw": _c("sl", 16, "raw", "lr"),
    "sl4_raw":   _c("sl", 4, "raw", "lr"),   "sl8d_raw":  _c("sl", 8, "raw", "lr", "d"), "slm_raw": _c("sl", 8, "raw", "lr", "m"),
    "slg8_raw":  _c("slg", 8, "raw", "lr"),  "slg16_raw": _c("slg", 16, "raw", "lr"), "slg8_raw_slda": _c("slg", 8, "raw", "slda"),
    "sl8_raw_slda": _c("sl", 8, "raw", "slda"), "sl8_ea_slda": _c("sl", 8, "ea", "slda"),
    "sl8A_raw":  _c("sl", 4, "raw", "lr", "", (0, 240)), "sl8B_raw": _c("sl", 4, "raw", "lr", "", (240, 480)),
    # head members: the LR is exported as a linear head on the standardised features -> the member takes part in the session
    # adaptation (kind fbcnet: PHead only; kind xf: T3A + CProto + PHead)
    "sl8_raw_hp": dict(_c("sl", 8, "raw", "lr"), head="fbcnet"), "sl8_raw_hx": dict(_c("sl", 8, "raw", "lr"), head="xf"),
    "sl8_ea_hp":  dict(_c("sl", 8, "ea", "lr"), head="fbcnet"),
}


def build_one(name, rnd, X, M, ch, force=False):
    E1._limit(); CH[0] = list(ch); cfg = CFGS[name]; r = rnd["round"]; cdir = EDIR / f"sp_{name}"; outs = [cdir / f"k{k}_{r}.npz" for k in range(3)]
    mf = MDIR / f"{name}_{r}.pkl"
    if all(o.exists() for o in outs) and mf.exists() and not force: return dict(name=name, r=r, skipped=True)
    t0 = time.time(); tr, te, _ = C.round_sets(M, rnd); sess = M.sess.values[tr]; y = M.y.values[tr]
    Xa, prior = E1.align_train(X[tr], sess, cfg["align"]); Ftr = features(cfg["spec"], Xa.astype(np.float64)); mu0, sd0 = Ftr.mean(0), Ftr.std(0) + 1e-6
    for s_ in np.unique(sess):
        i = sess == s_; Ftr[i] = (Ftr[i] - Ftr[i].mean(0)) / (Ftr[i].std(0) + 1e-6)
    clf, info = E1.fit_clf(cfg["clf"], Ftr, y, M.subject.values[tr]); t1 = time.time()
    T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"]); probs = []
    Fall = []
    for s_, g in T.groupby("sess", sort=True):
        Xs = E1.align_test(X[g.row.values], prior, cfg["align"]).astype(np.float64)
        Fs = E1.stream_std(features(cfg["spec"], Xs), mu0, sd0); Fall.append(Fs); probs.append(clf.predict_proba(Fs))
    probs = np.concatenate(probs).astype(np.float32); rows = T.row.values; head = cfg.get("head")
    extra = dict(head_ids=np.array([0]), feat_0=np.concatenate(Fall).astype(np.float32), W_0=clf.coef_.astype(np.float32), b_0=clf.intercept_.astype(np.float32)) if head else {}
    assert np.array_equal(np.load(FDUMP / f"k0_{r}.npz")["rows"], rows), f"rows differ from fdump for {r}"
    cdir.mkdir(parents=True, exist_ok=True); MDIR.mkdir(parents=True, exist_ok=True)
    mf.write_bytes(pickle.dumps(dict(name=name, cfg=cfg, mu0=mu0, sd0=sd0, clf=clf, prior=prior, info=info, d=Ftr.shape[1])))
    for o in outs:
        tmp = o.with_name(o.name + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, probs=probs[:, None, :], rows=rows, names=np.array([f"sp:{name}"]), grp=np.array([f"sp_{name}"]), kinds=np.array([head or "xc"]), **extra); os.replace(tmp, o)
    Tm = M.iloc[rows].assign(y_true=M.y.values[rows], y_pred=probs.argmax(1)); rec = {f"rec{c}": float((Tm.y_pred[Tm.y_true == c] == c).mean()) for c in range(3)}
    cells = [C.balanced_accuracy(g.y_true.values, g.y_pred.values) for _, g in Tm.groupby(["sess", "context"])]
    return dict(name=name, r=r, d=int(Ftr.shape[1]), solo=float(np.mean(cells)), **rec, train_s=round(t1 - t0, 1), **info)


def build(names, rounds_, workers, force=False):
    from joblib import Parallel, delayed, parallel_backend
    X, M, ch = B.load("proteus"); R = [r for r in C.rounds("proteus", "main") if r["round"] in rounds_]
    assert not set(rounds_) - {"p1", "p2", "p3"} or os.environ.get("XP_ALLOW_HELD") == "1", "held-out rounds need XP_ALLOW_HELD=1 (coordinator only, after PREREG)"
    with parallel_backend("loky", inner_max_num_threads=1):
        out = Parallel(n_jobs=workers)(delayed(build_one)(n, r, X, M, ch, force) for n in names for r in R)
    D = pd.DataFrame(out); OUT.mkdir(parents=True, exist_ok=True); f = OUT / "build_log.csv"
    D.to_csv(f, mode="a", header=not f.exists(), index=False)
    with pd.option_context("display.width", 220): print(D.round(3).to_string(index=False))
    if "solo" in D: print(D.groupby("name")[["solo", "rec0", "rec1", "rec2"]].mean().round(3).to_string())
    return D


def group(name, members):
    cdir = EDIR / f"sp_{name}"; cdir.mkdir(parents=True, exist_ok=True)
    for f in sorted((EDIR / f"sp_{members[0]}").glob("k*_p*.npz")):
        zs = [np.load(EDIR / f"sp_{m}" / f.name) for m in members]; assert all(np.array_equal(z["rows"], zs[0]["rows"]) for z in zs)
        np.savez(cdir / f.name, probs=np.concatenate([z["probs"] for z in zs], 1), rows=zs[0]["rows"], names=np.concatenate([z["names"] for z in zs]),
                 grp=np.array([f"sp_{name}"] * len(members)), kinds=np.array(["xc"] * len(members)))
    (cdir / "members.json").write_text(json.dumps(members)); print(name, "<-", members)


def solo(cands, jobs):
    import xe_eval as E, xv4 as V
    rows = []
    for k, r in jobs:
        j = V.Job(k, r, feats=False, rie=True); base = E.base_pred(k, r); eb = (base != j.y).astype(float)
        for c in cands:
            z = np.load(EDIR / f"sp_{c}" / f"k{k}_{r}.npz"); assert np.array_equal(z["rows"], j.rows)
            p = z["probs"].mean(1).argmax(1); e = (p != j.y).astype(float); s = j.score(p)
            rows.append(dict(cand=c, k=k, r=r, solo=100 * s["s"], soloU=100 * s["U"], soloL=100 * s["L"], phi=float(np.corrcoef(e, eb)[0, 1]),
                             rescue=100 * float(((p == j.y) & (base != j.y)).mean()), base=100 * j.score(base)["s"]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "group", "score", "solo"])
    ap.add_argument("--cfg", default=""); ap.add_argument("--cand", default=""); ap.add_argument("--rounds", default="p1,p2,p3"); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default=""); ap.add_argument("--members", default=""); ap.add_argument("--part", default="fast"); ap.add_argument("--votes", default="0.25,0.5,1.0")
    ap.add_argument("--tag", default=""); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    names = [c for c in (a.cfg or a.cand).split(",") if c]
    if a.cmd == "build": build(names, a.rounds.split(","), a.workers, a.force)
    elif a.cmd == "group": group(a.name, a.members.split(","))
    else:
        import xe_eval as E
        assert a.part == "fast" or os.environ.get("XP_ALLOW_HELD") == "1", "held-out scoring needs XP_ALLOW_HELD=1 (after PREREG)"
        jobs = E.PARTS[a.part]; OUT.mkdir(parents=True, exist_ok=True); tag = a.tag or "+".join(names)
        if a.cmd == "solo":
            D = solo(names, jobs); D.to_csv(OUT / f"solo_{tag}_{a.part}.csv", index=False)
            with pd.option_context("display.width", 200): print(D.groupby("cand")[["solo", "soloU", "soloL", "phi", "rescue"]].mean().round(3).to_string())
        else:
            df = E.run(jobs, [f"sp_{c}" for c in names], tuple(float(v) for v in a.votes.split(",")), None, a.workers)
            df.to_csv(OUT / f"eval_{tag}_{a.part}.csv", index=False); S = E.summary(df); S.to_csv(OUT / f"summary_{tag}_{a.part}.csv", index=False)
            with pd.option_context("display.width", 240): print(S.round(3).to_string(index=False))
