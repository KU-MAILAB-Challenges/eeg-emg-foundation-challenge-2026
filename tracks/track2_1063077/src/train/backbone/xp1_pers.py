"""p1pers (2026-11-11): label-free causal within-session personalisation on top of v4a (results/xform/v4/design.json, pipeline v2a).
Operators: backbone/tta_ops3.py (PHead personal kernel-ridge heads per member, PEns per-session member reliability weighting,
GCls one session classifier on concatenated features, Feedback for label="self"). This module = fast replay for the search + protocol.

Fast replay: v2a's member-level part (T3A -> CProto) does not depend on the new operators (their label sources are the plain / current-R
consensus, no feedback unless label="self"), so per job the post-CProto member matrix R_v2a (n, M, 3) is computed ONCE (xv4.FastV2A,
bit-faithful to tta_core) and cached; a candidate = the remaining ops ([PHead] -> PEns|Ens -> [GCls] -> SoftPrior [-> Feedback]) run
on the cached R with the SAME tta_ops3 code the streaming Adapter uses. `ref` checks fast == tta_core.Adapter(full pipeline).

Protocol (results/xform/p1pers/PREREG.md): fast mode = rounds p1-p3 x seed sets k0-k2 (9 jobs) for all choices; survivors (<= 2)
pre-registered; p4-p9 (18 jobs) scored once; all 27 reported. Score = official metric (mean over (session, context) cells of balanced
accuracy); delta vs v4a paired per job; SE over the 3 seed-set means.
    python xp1_pers.py cache [--jobs fast|all]      build the per-job base cache (and check argmax == stored v4a predictions)
    python xp1_pers.py ref                          fast replay == reference Adapter on 2 jobs (posteriors)
    python xp1_pers.py screen --stage A|B|C|D       fast-mode screening (writes results/xform/p1pers/screen_*.csv)
    python xp1_pers.py final                        pre-registered configs on p4-p9 and all 27
    python xp1_pers.py time                         ms per window of the personalisation layer and of the full reference adapter
Environment: CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1; <= 12 workers; numpy only, deterministic.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed, parallel_backend

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import tta_core as T                                                # noqa: E402
import tta_ops  # noqa: F401,E402
import tta_ops3 as O                                                # noqa: E402
import xv4 as X                                                     # noqa: E402

OUT = ROOT / "results" / "xform" / "p1pers"; CACHE = OUT / "cache"; V4CACHE = ROOT / "results" / "xform" / "v4" / "cache"
FAST = [(k, r) for k in range(3) for r in ("p1", "p2", "p3")]; HELD = [(k, r) for k in range(3) for r in ("p4", "p5", "p6", "p7", "p8", "p9")]; ALL = FAST + HELD
POSBINS = [(0, 10), (10, 30), (30, 60), (60, 120), (120, 400)]


def v4a_weights(mem): return X.design_to_weights(mem, X.load_designs()["designs"]["v4a"])


# ------------------------------------------------------------------------------------------------- base cache (R after CProto)
class FastV2AR(X.FastV2A):
    """xv4.FastV2A with the post-CProto member matrix exposed (self.R_last); numerics identical."""

    def step(self, t):
        j = self.j; P = j.P[t, :, 0, :]; W0 = j.W0; w = self.w; R = P.copy()
        Ep = (P * w[:, None]).sum(0) / self.wsum; c0 = int(Ep.argmax()); H0 = T.entropy(Ep)
        for i in self.t3a:
            z = j.Fz[i][t]; s = self.sup[i][c0]
            if len(s) < self.K: s.append((H0, z)); self.sums[i][c0] = self.sums[i][c0] + z
            else:
                jj = max(range(1, len(s)), key=lambda q: s[q][0])
                if H0 < s[jj][0]: self.sums[i][c0] = self.sums[i][c0] - s[jj][1] + z; s[jj] = (H0, z)
            mu = T.normalize(np.stack(self.sums[i])); R[i] = T.softmax(self.tau * mu @ z)
        n = self.nh; self.nh += 1
        for i in self.proto:
            z = j.Fz[i][t]; r = R[i]; self.Zbuf[i][n] = z; self.Lbuf[i][n] = r
            if n + 1 < self.warm: continue
            Lm = self.Lbuf[i][:n + 1]; A = T.sinkhorn(np.maximum(Lm, 1e-6)) * np.ones(n + 1)[:, None]
            mu = T.normalize(A.T @ self.Zbuf[i][:n + 1] + self.lam * W0[i]); q = mu @ z
            self.sp[i] += float(np.std(np.log(np.maximum(r, 1e-12)))); self.sq[i] += float(np.std(q))
            tau = self.sp[i] / max(self.sq[i], 1e-9); pp = T.softmax(min(tau, 1e4) * q); R[i] = self.mix * r + (1 - self.mix) * pp
        self.R_last = R; self.Ep_last = Ep
        E = (R * w[:, None]).sum(0) / self.wsum
        self.acc = self.acc + E; self.npr += 1; q = E / (self.acc / (self.n0 + self.npr)); return q / q.sum()


def load_job(k, r):
    j = X.Job(k, r, feats=True); j.w = v4a_weights(j.mem); j.pos = np.zeros(j.n, int); prev = None; c = 0
    for t in range(j.n):
        if j.sess[t] != prev: prev = j.sess[t]; c = 0
        j.pos[t] = c; c += 1
    return j


def build_cache(k, r):
    CACHE.mkdir(parents=True, exist_ok=True); f = CACHE / f"base_k{k}_{r}.npz"
    j = load_job(k, r); ad = FastV2AR(j, j.w); Rv = np.empty((j.n, j.mem.n, 3)); Ep = np.empty((j.n, 3)); qv = np.empty((j.n, 3)); prev = None
    for t in range(j.n):
        if j.sess[t] != prev: ad.reset(); prev = j.sess[t]
        qv[t] = ad.step(t); Rv[t] = ad.R_last; Ep[t] = ad.Ep_last
    ref = np.load(V4CACHE / f"{X.cfg_key(j.w, None)}_k{k}_{r}.npz")["pred"].astype(int)
    agree = float(np.mean(qv.argmax(1) == ref)); np.savez(f, Rv=Rv, Ep=Ep, qv=qv)
    return dict(k=k, r=r, s=100 * j.score(qv.argmax(1))["s"], agree_v4a=agree)


def get_cache(k, r):
    f = CACHE / f"base_k{k}_{r}.npz"
    if not f.exists(): build_cache(k, r)
    z = np.load(f); return dict(Rv=z["Rv"], Ep=z["Ep"], qv=z["qv"])


# ------------------------------------------------------------------------------------------------- configs
def spec_of(cfg):
    """cfg: dict(head=None|kw, rel=None|kw, gcls=None|kw, fb=bool) -> op spec AFTER CProto."""
    sp = []
    if cfg.get("head"): sp.append(("PHead", dict(cfg["head"])))
    sp.append(("PEns", {"rel": dict(cfg["rel"])} if cfg.get("rel") else {}))
    if cfg.get("gcls"): sp.append(("GCls", dict(cfg["gcls"])))
    sp.append(("SoftPrior", {"n0": 30.0}))
    if cfg.get("fb"): sp.append(("Feedback", {}))
    return sp


def cfg_name(cfg):
    def fmt(d): return ",".join(f"{a}={v if not isinstance(v, (tuple, list)) else '+'.join(map(str, v))}" for a, v in d.items())
    parts = []
    if cfg.get("head"): parts.append("H[" + fmt(cfg["head"]) + "]")
    if cfg.get("rel"): parts.append("R[" + fmt(cfg["rel"]) + "]")
    if cfg.get("gcls"): parts.append("G[" + fmt(cfg["gcls"]) + "]")
    if cfg.get("fb"): parts.append("FB")
    return "|".join(parts) if parts else "v4a"


def cfg_hash(cfg): return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def info_of(j):
    return dict(w=j.w, mask=j.mem.mask, kinds=j.mem.kinds, W0=j.W0, names=j.mem.names, grp=j.mem.dgrp)


# ------------------------------------------------------------------------------------------------- replay
def pers_replay(j, cache, cfg, timing=False):
    """run the post-CProto ops on the cached R_v2a; returns the final posteriors (n, 3) [and seconds spent in the ops]."""
    info = info_of(j); ops = [T.OPS[n](info, **kw) for n, kw in spec_of(cfg)]; heads = [i for i in j.mem.hid if j.w[i] != 0]
    Rv, Ep, P = cache["Rv"], cache["Ep"], j.P[:, :, 0, :]; E = np.empty((j.n, 3)); prev = None; tt = 0.0
    for t in range(j.n):
        if j.sess[t] != prev:
            for o in ops: o.reset()
            prev = j.sess[t]
        S = T.State(P[t], {i: j.Fz[i][t] for i in heads}, j.pos[t]); S.R = Rv[t].copy(); S.Ep = Ep[t]
        t0 = time.perf_counter()
        for o in ops: o.step(S)
        tt += time.perf_counter() - t0; E[t] = S.E
    return (E, tt) if timing else E


def ref_replay(j, cfg):
    info = info_of(j); ad = T.Adapter(info, O.V2A_HEAD + spec_of(cfg)); E = np.empty((j.n, 3)); prev = None; heads = list(j.mem.hid); t0 = time.perf_counter()
    for t in range(j.n):
        if j.sess[t] != prev: ad.reset(); prev = j.sess[t]
        E[t] = ad.step(j.P[t, :, 0, :], {i: j.Fz[i][t] for i in heads})
    return E, time.perf_counter() - t0


# ------------------------------------------------------------------------------------------------- scoring
def detail(j, pred):
    """per-job detail: official score, U/L, per-session accuracy, per-participant x U accuracy, position-bin accuracy (U / L)."""
    ok = (pred == j.y); d = dict(j.score(pred)); M = X.meta(); subj = M.subject.values[j.rows]
    sessU = {s: (s.split("_")[0] in j.U) for s in np.unique(j.sess)}
    for s in np.unique(j.sess): m = j.sess == s; d[f"acc:{s}:{'U' if sessU[s] else 'L'}"] = float(ok[m].mean())
    for a, b in POSBINS:
        for u in (True, False):
            m = (j.pos >= a) & (j.pos < b) & np.array([sessU[s] == u for s in j.sess])
            if m.any(): d[f"pos{a}-{b}:{'U' if u else 'L'}"] = float(ok[m].mean())
    d["acc"] = float(ok.mean()); return d


def _job_task(k, r, cfgs, keep_pred=False):
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)                                     # loky would otherwise hand every worker cpu_count // n_jobs BLAS threads
    j = load_job(k, r); cache = get_cache(k, r); rows = []; CACHE.mkdir(parents=True, exist_ok=True)
    for cfg in cfgs:
        h = cfg_hash(cfg); f = CACHE / f"pred_{h}_k{k}_{r}.npz"; pred = None
        if f.exists():
            try: pred = np.load(f)["pred"].astype(int)
            except Exception: pred = None
        if pred is None:
            E = cache["qv"] if cfg_name(cfg) == "v4a" else pers_replay(j, cache, cfg); pred = E.argmax(1)
            tmp = f.with_name(f.name + f".{os.getpid()}.tmp.npz"); np.savez(tmp, pred=pred.astype(np.int8)); os.replace(tmp, f)
        rows.append(dict(cfg=cfg_name(cfg), h=h, k=k, r=r, **detail(j, pred)))
    return rows


def run(cfgs, jobs, workers=9):
    """cfgs: list of cfg dicts (include {} = v4a). Returns the per-job table."""
    tasks = [(k, r) for k, r in jobs]
    with parallel_backend("loky", inner_max_num_threads=1):
        rows = sum(Parallel(n_jobs=min(workers, len(tasks)))(delayed(_job_task)(k, r, cfgs) for k, r in tasks), [])
    return pd.DataFrame(rows)


def summary(df, ref="v4a"):
    b = df[df.cfg == ref].set_index(["k", "r"]); out = []
    acc_cols = [c for c in df.columns if c.startswith("acc:")]; pos_cols = [c for c in df.columns if c.startswith("pos")]
    for n, g in df.groupby("cfg", sort=False):
        g = g.set_index(["k", "r"]); idx = g.index.intersection(b.index); g = g.loc[idx]; bb = b.loc[idx]; d = g.s - bb.s; dk = d.groupby(level=0).mean()
        row = dict(cfg=n, jobs=len(g), score=100 * g.s.mean(), delta=100 * d.mean(), se=100 * dk.std(ddof=1) / np.sqrt(len(dk)) if len(dk) > 1 else np.nan,
                   wins=int((d > 0).sum()), losses=int((d < 0).sum()), dU=100 * (g.U - bb.U).mean(), dL=100 * (g.L - bb.L).mean(),
                   dMI=100 * (g.rMI - bb.rMI).mean(), dSUB=100 * (g.rSUB - bb.rSUB).mean(), dWORD=100 * (g.rWORD - bb.rWORD).mean(), dacc=100 * (g.acc - bb.acc).mean())
        for c in pos_cols: row["d" + c] = 100 * (g[c] - bb[c]).mean()
        # per participant x U/L (mean over sessions and jobs of the accuracy delta)
        per = {}
        for c in acc_cols:
            _, s, u = c.split(":"); key = f"d{s.split('_')[0]}:{u}" if s.split("_")[0] not in ("P04", "P10") else f"d{s}:{u}"
            v = 100 * (g[c] - bb[c]).dropna()
            if len(v): per.setdefault(key, []).append(v.mean())
        for key, v in per.items(): row[key] = float(np.mean(v))
        out.append(row)
    return pd.DataFrame(out)


def show(S, cols=None):
    cols = cols or ["cfg", "jobs", "score", "delta", "se", "wins", "losses", "dU", "dL", "dacc"]
    with pd.option_context("display.width", 300, "display.max_colwidth", 120, "display.max_rows", 500): print(S[cols].round(3).to_string(index=False), flush=True)


# ------------------------------------------------------------------------------------------------- stages
def stage_cache(jobs, workers):
    rows = Parallel(n_jobs=min(workers, len(jobs)))(delayed(build_cache)(k, r) for k, r in jobs); D = pd.DataFrame(rows); print(D.to_string(index=False))
    print("mean", D.s.mean().round(4), "min agree with stored v4a preds", D.agree_v4a.min()); OUT.mkdir(parents=True, exist_ok=True); D.to_csv(OUT / "cache_check.csv", mode="a", index=False)


def stage_ref(cfgs=None):
    cfgs = cfgs or [dict(head=dict(lam=0.3, every=5, warm=20, mix=0.5), rel=dict(beta=1.0, label="ens"), gcls=dict(members=("jmnet",), vote=0.5)),
                    dict(head=dict(lam=0.3, every=3, warm=15, mix=0.5, label="self", wconf="agr:0.5"), fb=True)]
    for k, r in [(0, "p1"), (1, "p2")]:
        j = load_job(k, r); cache = get_cache(k, r)
        for cfg in cfgs:
            t0 = time.perf_counter(); E, tt = pers_replay(j, cache, cfg, timing=True); t1 = time.perf_counter() - t0; Er, tr = ref_replay(j, cfg)
            print(f"k{k} {r} {cfg_name(cfg)}: fast {100 * j.score(E.argmax(1))['s']:.3f} ({t1:.1f}s, ops {1000 * tt / j.n:.1f} ms/win) ref {100 * j.score(Er.argmax(1))['s']:.3f} "
                  f"({tr:.1f}s, {1000 * tr / j.n:.1f} ms/win) argmax agree {np.mean(E.argmax(1) == Er.argmax(1)):.4f} max|dE| {np.abs(E - Er).max():.2e}", flush=True)


def stage_time(cfgs, k=0, r="p1"):
    j = load_job(k, r); cache = get_cache(k, r); E0, t0 = pers_replay(j, cache, {}, timing=True); print(f"v4a tail (Ens+SoftPrior) {1000 * t0 / j.n:.2f} ms/win")
    Er, tr = ref_replay(j, {}); print(f"v4a full reference adapter {1000 * tr / j.n:.1f} ms/win ({j.mem.n} members in table, 53 active)")
    for cfg in cfgs:
        E, tt = pers_replay(j, cache, cfg, timing=True); Er, tr = ref_replay(j, cfg)
        print(f"{cfg_name(cfg)}: pers ops {1000 * tt / j.n:.1f} ms/win (extra {1000 * (tt - t0) / j.n:.1f}); full reference {1000 * tr / j.n:.1f} ms/win; score {100 * j.score(E.argmax(1))['s']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--workers", type=int, default=9); ap.add_argument("--jobs", default="fast"); ap.add_argument("--stageid", default="A")
    a = ap.parse_args(); jobs = {"fast": FAST, "held": HELD, "all": ALL}[a.jobs]
    if a.stage == "cache": stage_cache(jobs, a.workers)
    elif a.stage == "ref": stage_ref()
    elif a.stage == "time":
        import xp1_screen as SC; stage_time(SC.final_cfgs())
    elif a.stage == "screen":
        import xp1_screen as SC; SC.screen(a.stageid, a.workers)
    elif a.stage == "final":
        import xp1_screen as SC; SC.final(a.workers)
