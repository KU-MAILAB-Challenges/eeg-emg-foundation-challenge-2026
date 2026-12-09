"""E-campaign shared evaluator (2026-11-12): candidates on top of the CURRENT BEST = v4a + p1a (local 75.74 %).

Exact offline replay of the streaming model (fx4.py / final_pack4.py with design_p1a.json):
  merged member table (results/xform/fdump 65 EA + results/xform/fdump_rie 21 Riemannian [+ candidate members]),
  v4a weights (xp1_pers.v4a_weights = design.json) [+ each candidate group's vote split equally over its members],
  xp1_pers.FastV2AR (T3A -> CProto, bit-faithful to tta_core), then the remaining ops of tta_ops3.PIPELINES["p1a"]
  (PHead -> Ens -> SoftPrior) with the same code the streaming Adapter runs. Adding members changes every consensus the
  pipeline uses (T3A pseudo-labels, PHead targets), so the whole chain is replayed per candidate (no cached R).

Candidate dump (one file per job): results/xform/e/<cand>/k<k>_<p>.npz
  probs  (n, m, 3) or (n, m, 2, 3)   member class probabilities per window, causal stream order (reset per session),
                                     [plain, T3A] if 4-d (only the plain column is read by the pipeline)
  rows   (n,)                        must equal np.load(results/xform/fdump/k<k>_<p>.npz)["rows"] (checked)
  optional: names (m,), grp (m,), kinds (m,) in {xc, jmnet, xf, fbcnet, shallow}; head_ids (h,) = indices (0..m-1) of members
            with a linear head, and for each such i: feat_<i> (n, d) head-input features, W_<i> (3, d), b_<i> (3,) as in fdump.
  Members with heads take part in T3A (kinds jmnet/xf), CProto (jmnet/xf) and PHead (jmnet/xf/fbcnet) exactly like the
  existing members; members without heads are vote-only (like the classical members).
Scores: official metric; delta vs the base (= v4a + p1a, candidate vote 0) paired per job; SE over the 3 seed-set means.
Base check: vote 0 reproduces results/xform/p1pers/final_jobs.csv (D1 = p1a) job by job (python xe_eval.py check).

    python xe_eval.py check [--jobs fast|held|all]
    python xe_eval.py score --cand A[,B] [--votes 0.1,0.25,0.5,1] [--part fast|held|all] [--workers 8]
    python xe_eval.py combo --mix A=0.25,B=0.5 [--part ...]      several candidates together at fixed votes
Library use (E3/E4/E5): load_job(k, r) -> job; extend(job, z, tag); replay(job, w, post=POST, adapter=None) -> posteriors;
  detail(job, pred) -> dict of scores. Custom post-CProto ops: pass post=[(op_name, kwargs), ...] registered in tta_core.OPS.
Environment: CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1; <= 8 workers on the shared local machine.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed, parallel_backend

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import tta_core as T                                                # noqa: E402
import tta_ops  # noqa: F401,E402
import tta_ops3 as O                                                # noqa: E402
import xp1_pers as P1                                               # noqa: E402

EDIR = ROOT / "results" / "xform" / "e"; BASE = EDIR / "_base"
FAST, HELD, ALL = P1.FAST, P1.HELD, P1.ALL
PARTS = {"fast": FAST, "held": HELD, "all": ALL}
assert [n for n, _ in T.PIPELINES["p1a"][:2]] == ["T3A", "CProto"], "p1a must start with the v2a member-level head"
POST = T.PIPELINES["p1a"][2:]                                       # PHead -> Ens -> SoftPrior
D1 = "H[kinds=jmnet+xf+fbcnet,lam=0.1,every=1,label=ensR,target=hard,wconf=agrp,balance=sink,mix=0.25,warm=20,center=True]"


def load_job(k, r):
    """xp1_pers.load_job: merged 86-member job with v4a weights in job.w and the within-session position job.pos."""
    return P1.load_job(k, r)


def extend(j, z, tag):
    """append the candidate members of dump z to job j (in place); returns the indices of the new members."""
    M0 = j.mem.n; Pc = np.asarray(z["probs"], dtype=np.float64)
    if Pc.ndim == 3: Pc = np.repeat(Pc[:, :, None, :], 2, axis=2)
    assert Pc.shape[0] == j.n and Pc.shape[2:] == (2, 3), Pc.shape
    m = Pc.shape[1]; keys = set(z.keys()) if hasattr(z, "keys") else set(z.files)
    kinds = np.asarray(z["kinds"]).astype(str) if "kinds" in keys else np.array(["xc"] * m)
    hids = [int(i) for i in np.asarray(z["head_ids"]).ravel()] if "head_ids" in keys else []
    mask = np.array([kd in ("jmnet", "xf") and i in hids for i, kd in enumerate(kinds)], dtype=bool)
    names = np.asarray(z["names"]).astype(str) if "names" in keys else np.array([f"{tag}:{i}" for i in range(m)])
    grp = np.asarray(z["grp"]).astype(str) if "grp" in keys else np.array([tag] * m)
    j.P = np.concatenate([j.P, Pc], axis=1)
    j.S = np.concatenate([j.S, np.where(mask[None, :, None], Pc[:, :, 1, :], Pc[:, :, 0, :])], axis=1)
    mem = j.mem
    for a, v in (("names", names), ("grp", grp), ("dgrp", grp), ("kinds", kinds), ("src", np.array(["cand"] * m)), ("unit", names), ("set", np.array([tag] * m))):
        if hasattr(mem, a): setattr(mem, a, np.concatenate([np.asarray(getattr(mem, a)).astype(str), v.astype(str)]))
    mem.mask = np.concatenate([np.asarray(mem.mask, dtype=bool), mask]); mem.hid = list(mem.hid) + [M0 + i for i in hids]; mem.n += m
    for i in hids:
        j.Fz[M0 + i] = T.normalize(np.asarray(z[f"feat_{i}"], dtype=np.float64)); j.W0[M0 + i] = T.normalize(np.asarray(z[f"W_{i}"], dtype=np.float64))
    return np.arange(M0, M0 + m)


def replay(j, w, post=POST, adapter=None):
    """full replay (T3A -> CProto -> post ops) with weight vector w over all members of j -> final posteriors (n, 3).
    adapter: optional factory (job, w) -> object with reset() / step(t) and attributes R_last, Ep_last (default FastV2AR)."""
    w = np.asarray(w, dtype=np.float64); assert len(w) == j.mem.n, (len(w), j.mem.n)
    ad = (adapter or P1.FastV2AR)(j, w)
    info = dict(w=w, mask=j.mem.mask, kinds=j.mem.kinds, W0=j.W0, names=j.mem.names, grp=j.mem.dgrp)
    ops = [T.OPS[n](info, **kw) for n, kw in post]; heads = [i for i in j.mem.hid if w[i] != 0]
    Pm = j.P[:, :, 0, :]; E = np.empty((j.n, 3)); prev = None
    for t in range(j.n):
        if j.sess[t] != prev:
            ad.reset()
            for o in ops: o.reset()
            prev = j.sess[t]
        ad.step(t); S = T.State(Pm[t], {i: j.Fz[i][t] for i in heads}, j.pos[t]); S.R = ad.R_last.copy(); S.Ep = ad.Ep_last
        for o in ops: o.step(S)
        E[t] = S.E
    return E


def detail(j, pred): return P1.detail(j, np.asarray(pred))


def base_pred(k, r, j=None):
    """base = v4a + p1a predictions of job (k, r), cached in results/xform/e/_base/."""
    f = BASE / f"k{k}_{r}.npz"
    if f.exists(): return np.load(f)["pred"].astype(int)
    j = j or load_job(k, r); pred = replay(j, j.w).argmax(1); BASE.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + f".{os.getpid()}.tmp.npz"); np.savez(tmp, pred=pred.astype(np.int8)); os.replace(tmp, f); return pred


def _limit():
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)


def _score_task(k, r, cands, votes, mix=None):
    """per job: base row + one row per (candidate, vote) (or one combo row with the fixed votes in mix)."""
    _limit(); j = load_job(k, r); w0 = j.w.copy(); rows = [dict(cand="base", vote=0.0, k=k, r=r, **detail(j, base_pred(k, r, j)))]; idx = {}
    for c in cands:
        z = np.load(EDIR / c / f"k{k}_{r}.npz", allow_pickle=False)
        assert np.array_equal(z["rows"], j.rows), f"{c} k{k} {r}: rows differ from the fdump stream"
        idx[c] = extend(j, z, c)
    def weights(vd): return np.concatenate([w0] + [np.full(len(idx[c]), vd.get(c, 0.0) / len(idx[c])) for c in cands])
    if mix is not None:
        pred = replay(j, weights(mix)).argmax(1); rows.append(dict(cand="+".join(f"{c}={v}" for c, v in mix.items()), vote=-1.0, k=k, r=r, **detail(j, pred)))
    else:
        for c in cands:
            for v in votes:
                pred = replay(j, weights({c: v})).argmax(1); rows.append(dict(cand=c, vote=v, k=k, r=r, **detail(j, pred)))
    return rows


def run(jobs, cands, votes=(), mix=None, workers=8):
    with parallel_backend("loky", inner_max_num_threads=1):
        out = Parallel(n_jobs=min(workers, len(jobs)))(delayed(_score_task)(k, r, cands, votes, mix) for k, r in jobs)
    return pd.DataFrame(sum(out, []))


def summary(df):
    """paired delta vs the base rows of the same job; SE over the seed-set means."""
    b = df[df.cand == "base"].drop_duplicates(["k", "r"]).set_index(["k", "r"]); out = []
    for (c, v), g in df[df.cand != "base"].groupby(["cand", "vote"], sort=False):
        g = g.set_index(["k", "r"]); bb = b.loc[g.index]; d = 100 * (g.s - bb.s); dk = d.groupby(level=0).mean()
        out.append(dict(cand=c, vote=v, jobs=len(g), score=100 * g.s.mean(), base=100 * bb.s.mean(), delta=d.mean(),
                        se=dk.std(ddof=1) / np.sqrt(len(dk)) if len(dk) > 1 else np.nan, wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                        dU=100 * (g.U - bb.U).mean(), dL=100 * (g.L - bb.L).mean(), dMI=100 * (g.rMI - bb.rMI).mean(),
                        dSUB=100 * (g.rSUB - bb.rSUB).mean(), dWORD=100 * (g.rWORD - bb.rWORD).mean()))
    return pd.DataFrame(out)


def _check_task(k, r):
    _limit(); j = load_job(k, r); pred = base_pred(k, r, j); return dict(k=k, r=r, s=detail(j, pred)["s"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["check", "score", "combo"]); ap.add_argument("--cand", default="")
    ap.add_argument("--votes", default="0.1,0.25,0.5,1.0"); ap.add_argument("--mix", default=""); ap.add_argument("--part", default="fast", choices=list(PARTS))
    ap.add_argument("--jobs", default=None, help="explicit list, e.g. 0:p1,1:p2"); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    jobs = [(int(x.split(":")[0]), x.split(":")[1]) for x in a.jobs.split(",")] if a.jobs else PARTS[a.part]
    if a.stage == "check":
        ref = pd.read_csv(ROOT / "results" / "xform" / "p1pers" / "final_jobs.csv"); ref = ref[ref.cfg == D1].set_index(["k", "r"]).s
        with parallel_backend("loky", inner_max_num_threads=1):
            D = pd.DataFrame(Parallel(n_jobs=min(a.workers, len(jobs)))(delayed(_check_task)(k, r) for k, r in jobs))
        D["ref"] = [ref.loc[(k, r)] for k, r in zip(D.k, D.r)]; D["diff"] = D.s - D.ref
        print(D.to_string(index=False)); print(f"max |diff| = {D['diff'].abs().max():.2e} over {len(D)} jobs")
        raise SystemExit(0 if D["diff"].abs().max() < 1e-9 else 1)
    cands = [c for c in a.cand.split(",") if c] if a.stage == "score" else [x.split("=")[0] for x in a.mix.split(",") if x]
    mix = {x.split("=")[0]: float(x.split("=")[1]) for x in a.mix.split(",") if x} if a.stage == "combo" else None
    df = run(jobs, cands, tuple(float(v) for v in a.votes.split(",")), mix, a.workers)
    tag = "+".join(cands) if a.stage == "score" else "combo_" + "+".join(f"{c}{v}" for c, v in mix.items())
    out = EDIR / (cands[0] if len(cands) == 1 else "_combos"); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"eval_{tag}_{a.jobs and 'sub' or a.part}.csv", index=False)
    with pd.option_context("display.width", 220): print(summary(df).round(3).to_string(index=False))
