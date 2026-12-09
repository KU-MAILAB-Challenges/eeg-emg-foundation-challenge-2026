"""S6 (fork MEM, 2026-11-15, docs/PLUS3_PLAN_1115.md T4): order-aware weak members for the third new-member search.

Member = feature block(s) of xs6_feat.py -> per-session standardisation (training: session statistics; test: running statistics
of the windows DELIVERED SO FAR with the training prior, n0 = 8, clipped at +-6; uniform, no recency) -> linear classifier.
EA members use the cumulative causal EA of the delivered windows (xform.fx_causal_ea). No dependence on temporal neighbours:
a member's output for a window depends only on the SET of windows delivered before it.

Delivery orders: rec | win<s> | run<s>, permutations exactly as xo_order.session_orders / xo_replay.order_index
(win: rng([1114, s, session code]); run: rng([2228, s, session code]) over the runs).
Dumps: results/xform/e/s6_<name>/k<k>_<r>.npz (rec) and results/xform/e/s6_<name>@<order>/k<k>_<r>.npz, always indexed by the
ORIGINAL rows (rows array identical to the fdump rows). Deterministic and seed-independent (same dump for k0..k2).

Name = "<block>[+<block>..].<align>.<clf>[.hp][.ctl]"   align = raw | ea, clf = lr | slda, .hp exports the linear head
(kind fbcnet -> personal head), .ctl = chance-level control (training labels permuted inside each session).

  python xs6_core.py build --cfg a,b [--rounds p1,p2,p3] [--orders rec,win0,win1,win2,run0] [--workers 20]
  python xs6_core.py group --name g --members a,b [--rounds ..]
  python xs6_core.py time  --cfg a,b
Coordinator: build_one(name, rnd, X, M, ch, orders) takes any round dict; set xs6_core.FDUMP to that round family's dump folder.
Only p1-p3 unless XS6_ALLOW_HELD=1 (coordinator, after a pre-registration).
"""
import argparse, hashlib, json, os, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import xe1_conn as E1                                               # noqa: E402  (alignment, classifiers, running standardisation)
import xs6_feat as F                                                # noqa: E402
B, C = E1.B, E1.C
EDIR = E1.EDIR; OUT = ROOT / "results" / "xform" / "s6"; MDIR = OUT / "models"; FDUMP = Path(os.environ.get("XV4_FD", str(E1.FDUMP)))
CLIP = 6.0; FASTR = ("p1", "p2", "p3"); ORDERS = ("rec", "win0", "win1", "win2", "run0")


def _allowed(rounds_): assert not set(rounds_) - set(FASTR) or os.environ.get("XS6_ALLOW_HELD") == "1", "only p1-p3 (held-out rounds: coordinator, XS6_ALLOW_HELD=1 after PREREG)"


def sess_perm(order, code, runs):
    """delivery order of the windows of one session, as positions into its recording-order list."""
    if order == "rec": return np.arange(len(runs))
    if order.startswith("win"): return np.random.default_rng([1114, int(order[3:]), code]).permutation(len(runs))
    if order.startswith("run"):
        pr = np.random.default_rng([2228, int(order[3:]), code]).permutation(np.unique(runs)); return np.concatenate([np.flatnonzero(runs == r) for r in pr])
    raise KeyError(order)


def edir(name, order): return EDIR / (name + ("" if order == "rec" else f"@{order}"))


# ------------------------------------------------------------------------------------------------ blocks
def parse_block(b):
    """-> (fit(Xtr) -> aux | None, fn(X, aux) -> (n, d))."""
    if b.startswith("tdr-"):
        _, reg, band, tau, p = b.split("-"); tau, p = int(tau), int(p)
        def fit(Xtr, reg=reg): i = F.region_idx(_CH, reg); return dict(i=i, **F.fit_tdc(Xtr[:, i], band, tau, p, len(i)))
        return fit, (lambda X, aux: F.f_tdc(X[:, aux["i"]], aux, band, tau, p))
    if b.startswith("tdcs"):
        q = b.split("-"); mode = q[0][4:]; band, tau, p, m = q[1], int(q[2]), int(q[3]), int(q[4]); assert mode in F.SEGS, b
        return (lambda Xtr: F.fit_tdc(Xtr, band, tau, p, m)), (lambda X, aux: F.f_tdcs(X, aux, band, tau, p, mode))
    if b.startswith("edc-"):
        _, tau, p, m = b.split("-"); tau, p, m = int(tau), int(p), int(m)
        return (lambda Xtr: F.fit_edc(Xtr, tau, p, m)), (lambda X, aux: F.f_edc(X, aux, tau, p))
    if b.startswith("tdc-"):
        _, band, tau, p, m = b.split("-"); tau, p, m = int(tau), int(p), int(m)
        return (lambda Xtr: F.fit_tdc(Xtr, band, tau, p, m)), (lambda X, aux: F.f_tdc(X, aux, band, tau, p))
    if b.startswith("ts"):
        q = b.split("-"); mode = q[0][2:]; m = int(q[1]); bands = F.TSB[1:] if "mb" in q[2:] else F.TSB; assert mode in F.SEGS, b
        return (lambda Xtr: F.fit_ts(Xtr, m, bands)), (lambda X, aux: F.f_ts(X, aux, mode, bands))
    feat, _, mont = b.partition("~"); assert feat in F.CH_FEATS, b; mont = mont or "none"
    def fn(X, aux, feat=feat, mont=mont): return F.CH_FEATS[feat](X if mont == "none" else np.einsum("dc,nct->ndt", aux, X))
    return (lambda Xtr: None), fn


def parse(name):
    p = name.split("."); assert p[1] in ("raw", "ea") and p[2] in ("lr", "slda"), name
    return dict(blocks=p[0].split("+"), align=p[1], clf=p[2], head="fbcnet" if "hp" in p[3:] else None, ctl="ctl" in p[3:])


_RD = {}; _CH = None


def round_data(M, rnd):
    key = (rnd["round"], tuple(rnd["U"]))
    if key not in _RD:
        tr, te, _ = C.round_sets(M, rnd); T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"]); code = {s: i for i, s in enumerate(sorted(M.sess.unique()))}
        rows = np.concatenate([g.row.values for _, g in T.groupby("sess", sort=True)])
        _RD[key] = dict(tr=tr, rows=rows, sess_te=M.sess.values[rows], run_te=M.run.values[rows], code=code, h=hashlib.md5(np.sort(tr).tobytes()).hexdigest()[:8])
    return _RD[key]


def feats(cfg, fns, auxs, X, ch):
    out = []
    for b, (_, fn), aux in zip(cfg["blocks"], fns, auxs):
        mont = b.partition("~")[2]; a = F.montage(ch, mont) if mont else aux
        out.append(F.chunked(lambda x: fn(x, a), X))
    return np.concatenate(out, 1)


def build_one(name, rnd, X, M, ch, orders=ORDERS, force=False):
    """train member `name` on round rnd; stream the test sessions in every delivery order; write the dumps for k0..k2."""
    global _CH
    E1._limit(); cfg = parse(name); r = rnd["round"]; tag = f"s6_{name}"; mf = MDIR / f"{name}_{r}.pkl"; _CH = list(ch)
    todo = [o for o in orders if force or not all((edir(tag, o) / f"k{k}_{r}.npz").exists() for k in range(3))]
    if not todo and mf.exists(): return dict(name=name, r=r, skipped=True)
    t0 = time.time(); rd = round_data(M, rnd); tr, rows = rd["tr"], rd["rows"]; sess = M.sess.values[tr]; y = M.y.values[tr].copy(); fns = [parse_block(b) for b in cfg["blocks"]]
    if cfg["ctl"]:
        rng = np.random.default_rng(606)
        for s_ in np.unique(sess): i = np.flatnonzero(sess == s_); y[i] = y[i][rng.permutation(len(i))]
    Xtr, prior = E1.align_train(X[tr], sess, cfg["align"]); Xtr = Xtr.astype(np.float64); auxs = [fit(Xtr) for fit, _ in fns]
    Ftr = feats(cfg, fns, auxs, Xtr, ch); del Xtr; assert np.isfinite(Ftr).all(), name; mu0, sd0 = Ftr.mean(0), Ftr.std(0) + 1e-6
    for s_ in np.unique(sess):
        i = sess == s_; Ftr[i] = np.clip((Ftr[i] - Ftr[i].mean(0)) / (Ftr[i].std(0) + 1e-6), -CLIP, CLIP)
    clf, info = E1.fit_clf(cfg["clf"], Ftr, y, M.subject.values[tr]); t1 = time.time(); W = np.asarray(clf.coef_, np.float32); b0 = np.asarray(clf.intercept_, np.float32)
    MDIR.mkdir(parents=True, exist_ok=True); mf.write_bytes(pickle.dumps(dict(name=name, cfg=cfg, mu0=mu0, sd0=sd0, W=W, b=b0, clf=clf, prior=prior, aux=auxs, info=info, d=Ftr.shape[1], clip=CLIP)))
    fd = FDUMP / f"k0_{r}.npz"
    if fd.exists(): assert np.array_equal(np.load(fd)["rows"], rows), f"rows differ from fdump for {r}"
    Fraw = feats(cfg, fns, auxs, X[rows], ch) if cfg["align"] == "raw" else None; out = dict(name=name, r=r, d=int(Ftr.shape[1]), **info)
    ytrue = M.y.values[rows]; grp = (M.sess.values[rows] + "|" + M.context.values[rows])
    for o in todo:
        probs = np.empty((len(rows), 3), np.float32); Fz = np.empty((len(rows), Ftr.shape[1]), np.float32)
        for s_ in pd.unique(rd["sess_te"]):
            i = np.flatnonzero(rd["sess_te"] == s_); i = i[sess_perm(o, rd["code"][s_], rd["run_te"][i])]
            Fs = Fraw[i] if Fraw is not None else feats(cfg, fns, auxs, E1.align_test(X[rows[i]], prior, cfg["align"]), ch)
            Fs = np.clip(E1.stream_std(Fs.astype(np.float64), mu0, sd0), -CLIP, CLIP); Fz[i] = Fs; probs[i] = clf.predict_proba(Fs)
        head = cfg["head"]; extra = dict(head_ids=np.array([0]), feat_0=Fz, W_0=W, b_0=b0) if head else {}
        d = edir(tag, o); d.mkdir(parents=True, exist_ok=True)
        for k in range(3):
            f = d / f"k{k}_{r}.npz"; tmp = f.with_name(f.name + f".{os.getpid()}.tmp.npz")
            np.savez(tmp, probs=probs[:, None, :], rows=rows, names=np.array([f"s6:{name}"]), grp=np.array([tag]), kinds=np.array([head or "xc"]), **extra); os.replace(tmp, f)
        pred = probs.argmax(1); out[f"solo_{o}"] = float(np.mean([C.balanced_accuracy(ytrue[grp == g], pred[grp == g]) for g in np.unique(grp)]))
        if o == "rec": out.update({f"rec{c}": float((pred[ytrue == c] == c).mean()) for c in range(3)})
    out.update(train_s=round(t1 - t0, 1), total_s=round(time.time() - t0, 1)); return out


def _par(tasks, workers):
    from joblib import Parallel, delayed, parallel_backend
    with parallel_backend("loky", inner_max_num_threads=1):
        return Parallel(n_jobs=max(1, min(workers, len(tasks))))(delayed(fn)(*a) for fn, a in tasks)


def _rounds(rounds_): _allowed(rounds_); return [r for r in C.rounds("proteus", "main") if r["round"] in rounds_]


def build(names, rounds_, orders, workers, force=False):
    X, M, ch = B.load("proteus"); R = _rounds(rounds_)
    D = pd.DataFrame(_par([(build_one, (n, r, X, M, ch, orders, force)) for n in names for r in R], workers)); OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "build_log.csv"; D.to_csv(f, mode="a", header=not f.exists(), index=False)
    cols = [c for c in ["d", "solo_rec", "solo_win0", "solo_win1", "solo_win2", "solo_run0", "rec0", "rec1", "rec2", "cv", "train_s", "total_s"] if c in D]
    if cols:
        with pd.option_context("display.width", 250, "display.max_rows", 500): print(D.groupby("name", sort=False)[cols].mean().round(3).to_string())
    return D


def group(name, members, rounds_=FASTR, orders=ORDERS):
    """multi-member candidate s6_<name> (the evaluator splits the vote equally); heads of head members are carried over."""
    _allowed(rounds_)
    for o in orders:
        cdir = edir(f"s6_{name}", o); cdir.mkdir(parents=True, exist_ok=True)
        for r in rounds_:
            for k in range(3):
                zs = [np.load(edir(f"s6_{m}", o) / f"k{k}_{r}.npz") for m in members]; assert all(np.array_equal(z["rows"], zs[0]["rows"]) for z in zs); extra = {}; hids = []
                for i, z in enumerate(zs):
                    if "head_ids" in z.files: hids.append(i); extra.update({f"feat_{i}": z["feat_0"], f"W_{i}": z["W_0"], f"b_{i}": z["b_0"]})
                if hids: extra["head_ids"] = np.array(hids)
                np.savez(cdir / f"k{k}_{r}.npz", probs=np.concatenate([z["probs"] for z in zs], 1), rows=zs[0]["rows"], names=np.concatenate([z["names"] for z in zs]),
                         grp=np.array([f"s6_{name}"] * len(members)), kinds=np.concatenate([z["kinds"] for z in zs]), **extra)
        (cdir / "members.json").write_text(json.dumps(members))
    print(name, "<-", members)


def timeit(names, r="p1", n=100):
    """ms / window of each member (feature blocks + alignment-free part; EA itself is shared with the existing members), 1 BLAS thread."""
    E1._limit(); X, M, ch = B.load("proteus"); out = {}
    for nm in names:
        m = pickle.loads((MDIR / f"{nm}_{r}.pkl").read_bytes()); cfg = m["cfg"]; fns = [parse_block(b) for b in cfg["blocks"]]; Xn = X[:n].astype(np.float64)
        def one(i):
            f = np.concatenate([fn(Xn[i:i + 1], F.montage(ch, b.partition("~")[2]) if b.partition("~")[2] else a) for b, (_, fn), a in zip(cfg["blocks"], fns, m["aux"])], 1)
            return np.clip((f - m["mu0"]) / m["sd0"], -CLIP, CLIP) @ m["W"].T + m["b"]
        one(0); t0 = time.perf_counter()
        for i in range(n): one(i)
        out[nm] = round(1000 * (time.perf_counter() - t0) / n, 2)
    print(json.dumps(out, indent=1)); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "group", "time"]); ap.add_argument("--cfg", default=""); ap.add_argument("--rounds", default="p1,p2,p3")
    ap.add_argument("--orders", default=",".join(ORDERS)); ap.add_argument("--workers", type=int, default=20); ap.add_argument("--name", default=""); ap.add_argument("--members", default="")
    ap.add_argument("--force", action="store_true"); a = ap.parse_args(); names = [c for c in a.cfg.split(",") if c]
    if a.cmd == "build": build(names, a.rounds.split(","), tuple(a.orders.split(",")), a.workers, a.force); print("BUILD_DONE", flush=True)
    elif a.cmd == "group": group(a.name, a.members.split(","), tuple(a.rounds.split(",")), tuple(a.orders.split(",")))
    else: timeit(names, a.rounds.split(",")[0])
