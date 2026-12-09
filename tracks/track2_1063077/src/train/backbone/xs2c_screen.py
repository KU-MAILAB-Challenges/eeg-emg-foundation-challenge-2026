"""S2 campaign, agent c (2026-11-14): wide screen of non-power / non-connectivity / non-slow-potential feature families as
weak classical members on top of B1 = v4a + p1a + sp_sl8_ea_hp (vote 0.25) + e1_grpC (vote 0.5).  docs/S2_CAMPAIGN_1114.md.

Member = feature blocks of xs2c_feat.py (numpy, one window at a time) -> per-session standardisation (training: session
statistics; test: causal running statistics with the training prior, n0 = 8, clipped at +-6) -> linear classifier (lr | slda),
exactly the recipe of xe1_conn.py / xp_slow.py.  Deterministic, seed-independent (dumps identical for k0..k2).

Config name = "<blocks>.<align>.<clf>[.hp]":  blocks = block names joined by "+", or "F-<family>" (all blocks of a family);
align = raw | ea (ocular blocks always read the unaligned channels); ".hp" exports the linear head (kind fbcnet -> PHead).
  e.g.  pac_mvl.raw.lr     F-cpx.ea.lr     blink+sacc.raw.slda     hjorth+pe.raw.lr.hp

  python xs2c_screen.py feat  --blocks all --aligns raw,ea --rounds p1,p2,p3 --workers 24     cache feature blocks
  python xs2c_screen.py build --cfg a,b --rounds p1,p2,p3 --workers 24      members -> results/xform/e/s2c_<name>/k<k>_<p>.npz
  python xs2c_screen.py solo  --cand a,b                                    solo score, error correlation with B1, rescue
  python xs2c_screen.py score --cand a,b --votes 0.1,0.25,0.5,1 --workers 24 --tag t    marginal delta on top of B1 (full replay)
  python xs2c_screen.py group --name g --members a,b                        multi-member candidate s2c_<g>
  python xs2c_screen.py time  --cand g                                      ms / window of a member or group (1 BLAS thread)
Coordinator: build_one(name, rnd, X, M, ch) takes any round dict (round, U, partition) and writes the dumps for k0..k2
(set xs2c_screen.FDUMP to the dump folder of that round family first, as xfresh._sp does).
Only p1-p3 are ever built / scored by this script unless XS2_ALLOW_HELD=1 (coordinator, after PREREG).
"""
import argparse, hashlib, json, os, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import xe1_conn as E1                                               # noqa: E402  (alignment, classifiers, causal standardisation)
import xs2c_feat as F                                               # noqa: E402
import xs2c_feat2  # noqa: E402,F401  (registers the second-wave blocks into F.BLOCKS / F.FITS / F.FAMILY)
B, C = E1.B, E1.C
EDIR = E1.EDIR; OUT = ROOT / "results" / "xform" / "s2" / "c"; FC = OUT / "fcache"; MDIR = OUT / "models"; PRED = OUT / "preds"; B1DIR = OUT / "_b1"
FDUMP = E1.FDUMP; CLIP = 6.0; FASTR = ("p1", "p2", "p3")
B1MIX = {"sp_sl8_ea_hp": 0.25, "e1_grpC": 0.5}


def parse(name):
    p = name.split("."); blocks = []
    for b in p[0].split("+"): blocks += F.FAMILY[b[2:]] if b.startswith("F-") else [b]
    assert all(b in F.BLOCKS for b in blocks), name; assert p[1] in ("raw", "ea", "rie") and p[2] in ("lr", "slda"), name
    return dict(blocks=blocks, align=p[1], clf=p[2], head="fbcnet" if "hp" in p[3:] else None)


def _allowed(rounds_): assert not set(rounds_) - set(FASTR) or os.environ.get("XS2_ALLOW_HELD") == "1", "only p1-p3 (held-out rounds: coordinator, XS2_ALLOW_HELD=1 after PREREG)"


# ------------------------------------------------------------------------------------------------ data of one round
_RD = {}; _AL = {}


def round_data(X, M, rnd, align=None):
    """train rows, test rows in stream order (sessions sorted, windows by run / start), hash of the training rows."""
    key = (rnd["round"], tuple(rnd["U"]))
    if key not in _RD:
        tr, te, _ = C.round_sets(M, rnd); T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"])
        rows = np.concatenate([g.row.values for _, g in T.groupby("sess", sort=True)])
        _RD[key] = dict(tr=tr, rows=rows, sess_te=M.sess.values[rows], h=hashlib.md5(np.sort(tr).tobytes()).hexdigest()[:8])
    return _RD[key]


def aligned(X, M, rnd, align):
    """aligned windows of every row (train: full-session statistics, test: causal stream with the training prior) + prior."""
    if align == "raw": return X, None
    key = (rnd["round"], tuple(rnd["U"]), align)
    if key not in _AL:
        rd = round_data(X, M, rnd); tr, rows = rd["tr"], rd["rows"]; Xal = np.empty_like(X); Xa, prior = E1.align_train(X[tr], M.sess.values[tr], align); Xal[tr] = Xa
        for s_ in pd.unique(rd["sess_te"]): i = rows[rd["sess_te"] == s_]; Xal[i] = E1.align_test(X[i], prior, align)
        _AL.clear(); _AL[key] = (Xal, prior)
    return _AL[key]


def _ckey(block, align, rnd, rd):
    if block in F.RAW_ONLY: align = "raw"
    return f"{block}__{align}__" + ("all" if align == "raw" and block not in F.FITS else f"{rnd['round']}-{rd['h']}")


def get_block(block, align, rnd, X, M, ch, cache=True):
    """(N, d) float32 features of every window for (block, alignment, round) + aux (training-fitted constants or None)."""
    al = "raw" if block in F.RAW_ONLY else align; rd = round_data(X, M, rnd)
    f = FC / (_ckey(block, al, rnd, rd) + ".npy"); fa = f.with_suffix(".aux.pkl")
    if cache and f.exists() and (block not in F.FITS or fa.exists()):
        return np.load(f), (pickle.loads(fa.read_bytes()) if block in F.FITS else None)
    aux = None
    Xal, _ = aligned(X, M, rnd, al)
    if block in F.FITS: aux = F.FITS[block](Xal[rd["tr"]].astype(np.float64), ch)
    out = F.compute([block], Xal, ch, Xraw=X, aux={block: aux})[block]
    assert np.isfinite(out).all(), f"non-finite features in {block}"
    if cache:
        FC.mkdir(parents=True, exist_ok=True); tmp = f.with_name(f.name + f".{os.getpid()}.tmp.npy"); np.save(tmp, out); os.replace(tmp, f)
        if aux is not None: fa.write_bytes(pickle.dumps(aux))
    return out, aux


def _feat_task(block, align, rnd, X, M, ch):
    E1._limit(); t0 = time.time(); o, _ = get_block(block, align, rnd, X, M, ch); return dict(block=block, align=align, r=rnd["round"], d=o.shape[1], s=round(time.time() - t0, 1))


# ------------------------------------------------------------------------------------------------ member
def std_stream(Fs, mu0, sd0): return np.clip(E1.stream_std(Fs, mu0, sd0), -CLIP, CLIP)


def build_one(name, rnd, X, M, ch, force=False, cache=True):
    """train member `name` on round rnd, stream its test windows causally, write the dumps for k0..k2 + a numpy model file."""
    E1._limit(); cfg = parse(name); r = rnd["round"]; cdir = EDIR / f"s2c_{name}"; outs = [cdir / f"k{k}_{r}.npz" for k in range(3)]; mf = MDIR / f"{name}_{r}.pkl"
    if all(o.exists() for o in outs) and mf.exists() and not force: return dict(name=name, r=r, skipped=True)
    t0 = time.time(); parts, aux = [], {}
    for b in cfg["blocks"]:
        f, a = get_block(b, cfg["align"], rnd, X, M, ch, cache); parts.append(f)
        if a is not None: aux[b] = a
    rd = round_data(X, M, rnd); tr, rows = rd["tr"], rd["rows"]; prior = None
    if cfg["align"] != "raw" and not all(b in F.RAW_ONLY for b in cfg["blocks"]): prior = E1.align_train(X[tr], M.sess.values[tr], cfg["align"])[1]
    Fall = np.concatenate(parts, 1).astype(np.float64); Ftr = Fall[tr]; sess = M.sess.values[tr]; y = M.y.values[tr]; mu0, sd0 = Ftr.mean(0), Ftr.std(0) + 1e-6
    for s_ in np.unique(sess):
        i = sess == s_; Ftr[i] = np.clip((Ftr[i] - Ftr[i].mean(0)) / (Ftr[i].std(0) + 1e-6), -CLIP, CLIP)
    clf, info = E1.fit_clf(cfg["clf"], Ftr, y, M.subject.values[tr]); t1 = time.time(); Fte, probs = [], []
    for s_ in pd.unique(rd["sess_te"]):
        Fs = std_stream(Fall[rows[rd["sess_te"] == s_]], mu0, sd0); Fte.append(Fs); probs.append(clf.predict_proba(Fs))
    probs = np.concatenate(probs).astype(np.float32); head = cfg["head"]
    W = np.asarray(clf.coef_, np.float32); b0 = np.asarray(clf.intercept_, np.float32)
    extra = dict(head_ids=np.array([0]), feat_0=np.concatenate(Fte).astype(np.float32), W_0=W, b_0=b0) if head else {}
    fd = FDUMP / f"k0_{r}.npz"
    if fd.exists(): assert np.array_equal(np.load(fd)["rows"], rows), f"rows differ from fdump for {r}"
    cdir.mkdir(parents=True, exist_ok=True); MDIR.mkdir(parents=True, exist_ok=True)
    mf.write_bytes(pickle.dumps(dict(name=name, cfg=cfg, mu0=mu0, sd0=sd0, W=W, b=b0, clf=clf, prior=prior, aux=aux, info=info, d=Ftr.shape[1], clip=CLIP)))
    for o in outs:
        tmp = o.with_name(o.name + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, probs=probs[:, None, :], rows=rows, names=np.array([f"s2c:{name}"]), grp=np.array([f"s2c_{name}"]), kinds=np.array([head or "xc"]), **extra); os.replace(tmp, o)
    Tm = M.iloc[rows].assign(y_true=M.y.values[rows], y_pred=probs.argmax(1)); rec = {f"rec{c}": float((Tm.y_pred[Tm.y_true == c] == c).mean()) for c in range(3)}
    cells = [C.balanced_accuracy(g.y_true.values, g.y_pred.values) for _, g in Tm.groupby(["sess", "context"])]
    return dict(name=name, r=r, d=int(Ftr.shape[1]), solo=float(np.mean(cells)), **rec, train_s=round(t1 - t0, 1), **info)


def _par(tasks, workers):
    from joblib import Parallel, delayed, parallel_backend
    with parallel_backend("loky", inner_max_num_threads=1):
        return Parallel(n_jobs=max(1, min(workers, len(tasks))))(delayed(fn)(*a) for fn, a in tasks)


def _rounds(rounds_): _allowed(rounds_); return [r for r in C.rounds("proteus", "main") if r["round"] in rounds_]


def feat(blocks, aligns, rounds_, workers):
    X, M, ch = B.load("proteus"); R = _rounds(rounds_); tasks = []; seen = set()
    for b in blocks:
        for al in aligns:
            for r in R:
                al2 = "raw" if b in F.RAW_ONLY else al; key = (b, al2, "all" if al2 == "raw" and b not in F.FITS else r["round"])
                if key in seen: continue
                seen.add(key); tasks.append((_feat_task, (b, al2, r, X, M, ch)))
    D = pd.DataFrame(_par(tasks, workers)); OUT.mkdir(parents=True, exist_ok=True); D.to_csv(OUT / "feat_log.csv", mode="a", header=not (OUT / "feat_log.csv").exists(), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500): print(D.to_string(index=False))


def build(names, rounds_, workers, force=False):
    X, M, ch = B.load("proteus"); R = _rounds(rounds_)
    D = pd.DataFrame(_par([(build_one, (n, r, X, M, ch, force)) for n in names for r in R], workers)); OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "build_log.csv"; D.to_csv(f, mode="a", header=not f.exists(), index=False)
    if "solo" in D:
        with pd.option_context("display.width", 220, "display.max_rows", 500): print(D.groupby("name", sort=False)[["d", "solo", "rec0", "rec1", "rec2", "cv", "train_s"]].mean().round(3).to_string())
    return D


def group(name, members, rounds_=FASTR):
    """multi-member candidate s2c_<name> (vote split equally by the evaluator); heads of head members are carried over."""
    _allowed(rounds_); cdir = EDIR / f"s2c_{name}"; cdir.mkdir(parents=True, exist_ok=True)
    for r in rounds_:
        for k in range(3):
            zs = [np.load(EDIR / f"s2c_{m}" / f"k{k}_{r}.npz") for m in members]; assert all(np.array_equal(z["rows"], zs[0]["rows"]) for z in zs)
            extra = {}; hids = []
            for i, z in enumerate(zs):
                if "head_ids" in z.files: hids.append(i); extra.update({f"feat_{i}": z["feat_0"], f"W_{i}": z["W_0"], f"b_{i}": z["b_0"]})
            if hids: extra["head_ids"] = np.array(hids)
            np.savez(cdir / f"k{k}_{r}.npz", probs=np.concatenate([z["probs"] for z in zs], 1), rows=zs[0]["rows"], names=np.concatenate([z["names"] for z in zs]),
                     grp=np.array([f"s2c_{name}"] * len(members)), kinds=np.concatenate([z["kinds"] for z in zs]), **extra)
    (cdir / "members.json").write_text(json.dumps(members)); print(name, "<-", members)


# ------------------------------------------------------------------------------------------------ B1, solo, marginal score
def _job_ext(k, r, cands):
    import xe_eval as E
    j = E.load_job(k, r); w0 = j.w.copy(); idx = {}
    for c in dict.fromkeys(list(B1MIX) + list(cands)):
        z = np.load(EDIR / c / f"k{k}_{r}.npz", allow_pickle=False); assert np.array_equal(z["rows"], j.rows), f"{c} k{k} {r}: rows differ"; idx[c] = E.extend(j, z, c)
    def weights(vd): return np.concatenate([w0] + [np.full(len(i), vd.get(c, 0.0) / len(i)) for c, i in idx.items()])
    return j, weights


def b1_pred(k, r, jw=None):
    """B1 predictions / posteriors of job (k, r), cached."""
    import xe_eval as E
    f = B1DIR / f"k{k}_{r}.npz"
    if f.exists(): z = np.load(f); return z["pred"].astype(int), z["post"]
    j, weights = jw or _job_ext(k, r, []); post = E.replay(j, weights(B1MIX)); pred = post.argmax(1); B1DIR.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + f".{os.getpid()}.tmp.npz"); np.savez(tmp, pred=pred.astype(np.int8), post=post.astype(np.float32)); os.replace(tmp, f); return pred, post


def _score_task(k, r, cands, votes, mixes=()):
    """per job: base (p1a) row, B1 row, one row per (candidate, vote) = B1 + candidate; mixes = extra fixed vote dicts on top of B1."""
    import xe_eval as E
    E._limit(); allc = list(cands) + [c for m in mixes for c in m]; j, weights = _job_ext(k, r, allc); b1, _ = b1_pred(k, r, (j, weights))
    rows = [dict(cand="base", vote=0.0, k=k, r=r, **E.detail(j, E.base_pred(k, r, j))), dict(cand="B1", vote=0.0, k=k, r=r, **E.detail(j, b1))]
    def one(tag, v, vd):
        d = PRED / tag; f = d / f"v{v}_k{k}_{r}.npy"                # finished replays are reused (resume after an interruption)
        if f.exists() and os.environ.get("XS2_REDO") != "1": pred = np.load(f).astype(int)
        else:
            pred = E.replay(j, weights({**B1MIX, **vd})).argmax(1); d.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f.name + f".{os.getpid()}.tmp.npy"); np.save(tmp, pred.astype(np.int8)); os.replace(tmp, f)
        rows.append(dict(cand=tag, vote=v, k=k, r=r, **E.detail(j, pred)))
    for c in cands:
        for v in votes: one(c, v, {c: v})
    for m in mixes: one("MIX_" + "+".join(f"{c}={v}" for c, v in m.items()), -1.0, m)
    return rows


def summary(df):
    """paired delta vs B1 (and vs the p1a base) per job; SE over the 3 seed-set means."""
    b = df[df.cand == "B1"].drop_duplicates(["k", "r"]).set_index(["k", "r"]); p = df[df.cand == "base"].drop_duplicates(["k", "r"]).set_index(["k", "r"]); out = []
    for (c, v), g in df[~df.cand.isin(["base"])].groupby(["cand", "vote"], sort=False):
        g = g.drop_duplicates(["k", "r"]).set_index(["k", "r"]); bb = b.loc[g.index]; d = 100 * (g.s - bb.s); dk = d.groupby(level=0).mean()
        out.append(dict(cand=c, vote=v, jobs=len(g), score=100 * g.s.mean(), dB1=d.mean(), se=dk.std(ddof=1) / np.sqrt(len(dk)) if len(dk) > 1 else np.nan,
                        wins=int((d > 1e-9).sum()), losses=int((d < -1e-9).sum()), dU=100 * (g.U - bb.U).mean(), dL=100 * (g.L - bb.L).mean(),
                        dMI=100 * (g.rMI - bb.rMI).mean(), dSUB=100 * (g.rSUB - bb.rSUB).mean(), dWORD=100 * (g.rWORD - bb.rWORD).mean(),
                        dP1A=100 * (g.s - p.loc[g.index].s).mean()))
    return pd.DataFrame(out)


def score(cands, votes, workers, tag, part="fast", mixes=()):
    import xe_eval as E
    assert part == "fast" or os.environ.get("XS2_ALLOW_HELD") == "1", "held-out scoring: coordinator only"
    jobs = E.PARTS[part]; chunks = [[c] for c in cands] if cands else [[]]   # one (candidate, job) per task: even load, the first candidates finish first
    tasks = [(_score_task, (k, r, ch_, votes, mixes if i == 0 else ())) for i, ch_ in enumerate(chunks) for k, r in jobs]
    df = pd.DataFrame(sum(_par(tasks, workers), [])); OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"eval_{tag}_{part}.csv", index=False); S = summary(df); S.to_csv(OUT / f"summary_{tag}_{part}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 1000, "display.max_colwidth", 60): print(S.round(3).to_string(index=False))
    return df


def solo(cands, part="fast"):
    """solo score, error correlation (phi) with B1 and with the p1a base, rescue = B1 wrong & member right (% of windows)."""
    import xe_eval as E, xv4 as V
    rows = []
    for k, r in E.PARTS[part]:
        j = V.Job(k, r, feats=False, rie=True); b1, post = b1_pred(k, r); eb = (b1 != j.y).astype(float); e0 = (E.base_pred(k, r) != j.y).astype(float); sb = j.score(b1)["s"]
        for c in cands:
            z = np.load(EDIR / f"s2c_{c}" / f"k{k}_{r}.npz"); assert np.array_equal(z["rows"], j.rows)
            pm = z["probs"].mean(1).astype(float); p = pm.argmax(1); e = (p != j.y).astype(float); s = j.score(p)
            prox = {f"prox{l}": 100 * (j.score((post + l * pm).argmax(1))["s"] - sb) for l in (0.02, 0.05)}   # cheap late-fusion proxy of the marginal delta (pre-filter only)
            rows.append(dict(cand=c, k=k, r=r, solo=100 * s["s"], soloU=100 * s["U"], soloL=100 * s["L"], rMI=100 * s["rMI"], rSUB=100 * s["rSUB"], rWORD=100 * s["rWORD"],
                             phi=float(np.corrcoef(e, eb)[0, 1]), phi_p1a=float(np.corrcoef(e, e0)[0, 1]),
                             rescue=100 * float(((p == j.y) & (b1 != j.y)).mean()), rescue_rate=100 * float((p == j.y)[b1 != j.y].mean()), b1=100 * sb, **prox))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ inference time
def timeit(members, r="p1", n=100):
    """ms / window of a list of members sharing one context (FFT / analytic signals computed once), BLAS 1 thread."""
    E1._limit(); X, M, ch = B.load("proteus"); ms = [pickle.loads((MDIR / f"{m}_{r}.pkl").read_bytes()) for m in members]; rnd = [x for x in C.rounds("proteus", "main") if x["round"] == r][0]
    al = {m["cfg"]["align"] for m in ms}; Xa = {a: aligned(X, M, rnd, a)[0][:n].astype(np.float64).copy() for a in al}; aux = {}
    for m in ms: aux.update(m["aux"])
    def run(i):
        ctx = {a: F.Ctx(Xa[a][i:i + 1], ch, X[i:i + 1], aux) for a in al}; out = []
        for m in ms:
            c = ctx[m["cfg"]["align"]]; f = np.concatenate([F.BLOCKS[b](c) for b in m["cfg"]["blocks"]], 1)
            z = np.clip((f - m["mu0"]) / m["sd0"], -CLIP, CLIP) @ m["W"].T + m["b"]; out.append(z)
        return out
    run(0); t0 = time.perf_counter()
    for i in range(n): run(i)
    ms_all = 1000 * (time.perf_counter() - t0) / n; per = {}
    for m in ms:
        t0 = time.perf_counter()
        for i in range(n):
            c = F.Ctx(Xa[m["cfg"]["align"]][i:i + 1], ch, X[i:i + 1], aux); np.concatenate([F.BLOCKS[b](c) for b in m["cfg"]["blocks"]], 1)
        per[m["name"]] = round(1000 * (time.perf_counter() - t0) / n, 2)
    print(f"group of {len(ms)} members, shared context: {ms_all:.2f} ms / window;  each member alone: {per}"); return ms_all, per


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["feat", "build", "group", "score", "solo", "time", "b1"])
    ap.add_argument("--cfg", default=""); ap.add_argument("--cand", default=""); ap.add_argument("--rounds", default="p1,p2,p3"); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--blocks", default="all"); ap.add_argument("--aligns", default="raw,ea"); ap.add_argument("--name", default=""); ap.add_argument("--members", default="")
    ap.add_argument("--part", default="fast"); ap.add_argument("--votes", default="0.1,0.25,0.5,1.0"); ap.add_argument("--tag", default=""); ap.add_argument("--mix", default="", help="extra fixed mixes on top of B1: a=0.1,b=0.2;c=0.3")
    ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    names = [c for c in (a.cfg or a.cand).split(",") if c]; tag = a.tag or "+".join(names)[:80]
    if a.cmd == "feat": feat(list(F.BLOCKS) if a.blocks == "all" else a.blocks.split(","), a.aligns.split(","), a.rounds.split(","), a.workers)
    elif a.cmd == "build": build(names, a.rounds.split(","), a.workers, a.force)
    elif a.cmd == "group": group(a.name, a.members.split(","), tuple(a.rounds.split(",")))
    elif a.cmd == "time": timeit(names or json.loads((EDIR / f"s2c_{a.name}" / "members.json").read_text()), a.rounds.split(",")[0])
    elif a.cmd == "b1": score([], (), a.workers, "B1")
    elif a.cmd == "solo":
        D = solo(names, a.part); OUT.mkdir(parents=True, exist_ok=True); D.to_csv(OUT / f"solo_{tag}_{a.part}.csv", index=False)
        with pd.option_context("display.width", 220, "display.max_rows", 1000): print(D.groupby("cand", sort=False)[["solo", "soloU", "soloL", "rMI", "rSUB", "rWORD", "phi", "phi_p1a", "rescue", "rescue_rate", "prox0.02", "prox0.05"]].mean().round(3).to_string())
    else:
        mixes = [{x.split("=")[0]: float(x.split("=")[1]) for x in m.split(",") if x} for m in a.mix.split(";") if m]
        score([f"s2c_{c}" for c in names], tuple(float(v) for v in a.votes.split(",")), a.workers, tag, a.part, mixes)
