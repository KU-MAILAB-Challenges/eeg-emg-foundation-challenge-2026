"""v4 ensemble design (2026-11-09): EA ensemble (results/xform/fdump, 65 members) + Riemannian-aligned member groups
(results/xform/fdump_rie, 21 members) replayed CPU-only through the v2a adaptation (tta_core / tta_ops PIPELINES["v2a"]).

Merge: the two dumps are concatenated member-wise (probs, head features, head rows); rie head ids are offset by 65. Rows
(stream order) must be identical. Weights: every DESIGN GROUP has a total vote that is split equally among its kept members
(the fxallx16 rule: full 1.0, A 0.3, B 0.15, pA 0.15, W 0.5, XD 0.75, XC 0.75). New design groups:
    R_FX (= R_fx + R_fxb + R_fxc, 12), R_spec2d (3), R_dgcnn (2), R_focal (2), R_XC (= R_ts + R_icoh, 2).
The v2a replay is the bit-faithful FastV2A of xablate.py generalised to the merged member table (members with weight 0 are
skipped, which is exact). Scores: official metric (mean over (session, context) cells of balanced accuracy).

Protocol (results/xform/v4/PREREG.md): designs are chosen on rounds p1-p6 (all 3 seed sets, 18 jobs) by coordinate ascent
over the new-group votes in {0, .25, .5, .75, 1} for a few EA skeletons; <= 2 designs are pre-registered, then p7-p9 are
scored once.
    python xv4.py check            merged replay with rie votes 0 == stored v2a replays (argmax) on every available job
    python xv4.py ref              merged replay vs tta_core reference Adapter on 2 jobs with non-zero rie votes
    python xv4.py search           coordinate ascent on the dev jobs (writes results/xform/v4/search_*.csv)
    python xv4.py final            score the pre-registered designs on dev / test / all 27 (+ secondaries)
Environment: CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1; <= 16 workers; numpy only, deterministic.
"""
import argparse, hashlib, json, os, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import tta_core as T                                                # noqa: E402  (registers tta_ops)
import tta_eval as EV                                               # noqa: E402

FD = Path(os.environ.get("XV4_FD", ROOT / "results" / "xform" / "fdump")); FR = Path(os.environ.get("XV4_FR", ROOT / "results" / "xform" / "fdump_rie"))
AUX = ROOT / "results" / "xform" / "tta_v3" / "cache"               # train-stream feature statistics of the EA heads (v3a secondary)
OUT = Path(os.environ.get("XV4_OUT", ROOT / "results" / "xform" / "v4")); CACHE = OUT / "cache"; REFP = ROOT / "results" / "xform" / "ablate" / "v2a_preds"
ROUNDS = [f"p{p}" for p in range(1, 10)]; JOBS = [(k, r) for k in range(3) for r in ROUNDS]
DEV = [(k, r) for k, r in JOBS if int(r[1:]) <= 6]; TEST = [(k, r) for k, r in JOBS if int(r[1:]) >= 7]
GW_EA = {"full": 1.0, "A": 0.3, "B": 0.15, "pA": 0.15, "W": 0.5, "XD": 0.75, "XC": 0.75}
RGRP = {"R_fx": "R_FX", "R_fxb": "R_FX", "R_fxc": "R_FX", "R_spec2d": "R_spec2d", "R_dgcnn": "R_dgcnn", "R_focal": "R_focal", "R_ts": "R_XC", "R_icoh": "R_XC"}
NEW = ["R_FX", "R_spec2d", "R_dgcnn", "R_focal", "R_XC"]; LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
N_EA = 65
_META = {}


def meta():
    if "M" not in _META: _META["M"] = EV.meta("proteus")
    return _META["M"]


def have_rie(k, r): return (FR / f"k{k}_{r}.npz").exists()


# ------------------------------------------------------------------------------------------------------------ members
class Members:
    """merged static member table: names, raw group, design group, unit (one training set / seed), kind, T3A mask, head ids."""

    def __init__(self, z, zr=None):
        nm = list(z["names"].astype(str)); g = list(z["grp"].astype(str)); kd = list(z["kinds"].astype(str)); mk = list(z["t3a_mask"].astype(bool))
        hid = z["head_ids"].tolist(); self.w_ea = z["w"].astype(np.float64); assert len(nm) == N_EA
        self.src = ["ea"] * N_EA; dg = list(g)
        if zr is not None:
            nr = list(zr["names"].astype(str)); gr = list(zr["grp"].astype(str)); kr = list(zr["kinds"].astype(str)); mr = list(zr["t3a_mask"].astype(bool))
            assert all(m == (kk in ("jmnet", "xf")) for m, kk in zip(mr, kr)), "rie t3a_mask must be the jmnet/xf kinds"
            nm += nr; g += gr; kd += kr; mk += mr; hid += [N_EA + i for i in zr["head_ids"].tolist()]; self.src += ["rie"] * len(nr); dg += [RGRP[x] for x in gr]
        self.names, self.grp, self.dgrp, self.kinds, self.mask = np.array(nm), np.array(g), np.array(dg), np.array(kd), np.array(mk)
        self.hid = hid; self.n = len(nm); self.src = np.array(self.src)
        setof = lambda s: s.split(":")[0]; self.set = np.array([setof(s) for s in nm])
        unit = []
        for i in range(self.n):
            s = self.set[i]
            if self.src[i] == "rie": unit.append(f"{self.grp[i]}:s{nm[i].split(':')[1][1:]}" if self.grp[i] in ("R_spec2d", "R_dgcnn", "R_focal") else self.grp[i])
            elif s in ("fxseg", "fxseg2"): unit.append(f"{s}-{g[i]}")
            elif s == "fxw": unit.append(nm[i].replace(":jmnet:view", ""))
            elif kd[i] in ("xf", "xc"): unit.append(nm[i].split(":")[1])
            else: unit.append(s)
        self.unit = np.array(unit); self.units = {u: [i for i in range(self.n) if self.unit[i] == u] for u in dict.fromkeys(unit)}

    def weights(self, keep, gw, override=None):
        """weight vector: design-group vote gw[g] split equally among kept members of g; override {member idx: weight} applied last."""
        kb = np.zeros(self.n, bool); kb[list(keep)] = True; w = np.zeros(self.n)
        for g_ in np.unique(self.dgrp):
            m = (self.dgrp == g_) & kb; v = gw.get(g_, 0.0)
            if m.any() and v > 0: w[m] = v / m.sum()
        if override:
            for i, v in override.items(): w[i] = v
        return w

    def ea_all(self): return [i for i in range(self.n) if self.src[i] == "ea"]
    def rie_all(self): return [i for i in range(self.n) if self.src[i] == "rie"]


# ------------------------------------------------------------------------------------------------------------ jobs
class Job:
    def __init__(self, k, r, feats=True, rie=None, raw=False):
        self.k, self.r = k, r; z = np.load(FD / f"k{k}_{r}.npz", allow_pickle=False)
        rie = have_rie(k, r) if rie is None else rie; zr = np.load(FR / f"k{k}_{r}.npz", allow_pickle=False) if rie else None
        self.mem = Members(z, zr); self.rows = z["rows"]; self.has_rie = zr is not None
        P = z["probs"].astype(np.float64)
        if zr is not None:
            assert np.array_equal(zr["rows"], self.rows), f"rie rows differ from fdump rows in k{k}_{r}"
            P = np.concatenate([P, zr["probs"].astype(np.float64)], axis=1)
        self.P = P; self.n = len(self.rows); self.U = set(z["U"].tolist())
        self.S = np.where(self.mem.mask[None, :, None], P[:, :, 1, :], P[:, :, 0, :])          # base-ensemble member columns
        M = meta(); Tm = M.loc[self.rows]; self.y = Tm.y.values.astype(int); self.subj = Tm.subject.values
        cell_key = (Tm.sess + "|" + Tm.context).values; self.cell_names, self.cell = np.unique(cell_key, return_inverse=True)
        self.ncell = len(self.cell_names); self.cell_U = np.array([c.split("_")[0] in self.U for c in self.cell_names])
        self.cnt = np.bincount(self.cell * 3 + self.y, minlength=self.ncell * 3).reshape(self.ncell, 3); self.sess = Tm.sess.values
        if feats:
            self.Fz, self.W0, self.Fraw, self.Wb = {}, {}, {}, {}
            for i in self.mem.hid:
                src, j = (z, i) if i < N_EA else (zr, i - N_EA); f = src[f"feat_{j}"].astype(np.float64)
                self.Fz[i] = T.normalize(f); self.W0[i] = T.normalize(src[f"W_{j}"].astype(np.float64))
                if raw and i < N_EA: self.Fraw[i] = f; self.Wb[i] = (src[f"W_{j}"].astype(np.float64), src[f"b_{j}"].astype(np.float64))
            if raw:                                                   # training-stream statistics for FeatAlign (EA heads only)
                a = np.load(AUX / f"aux_proteus_k{k}_{r}.npz"); self.tstat = {i: (a[f"mu_{i}"].astype(np.float64), a[f"sd_{i}"].astype(np.float64)) for i in self.mem.hid if i < N_EA and f"mu_{i}" in a}

    def ens(self, w): return (self.S * w[None, :, None]).sum(1) / w.sum()

    def recall(self, pred):
        c = np.bincount(self.cell * 3 + self.y, weights=(pred == self.y).astype(float), minlength=self.ncell * 3).reshape(self.ncell, 3)
        return c / np.maximum(self.cnt, 1)

    def score(self, pred):
        pred = np.asarray(pred); pred = pred.argmax(1) if pred.ndim == 2 else pred; R = self.recall(pred); ba = R.mean(1)
        return dict(s=ba.mean(), U=ba[self.cell_U].mean(), L=ba[~self.cell_U].mean() if (~self.cell_U).any() else np.nan, rMI=R[:, 0].mean(), rSUB=R[:, 1].mean(), rWORD=R[:, 2].mean())


# ------------------------------------------------------------------------------------------------------------ fast v2a
class FastV2A:
    """PIPELINES['v2a'] = T3A(label=ens) -> CProto(own, kinds=(jmnet, xf), cal=match, mix=.25) -> Ens -> SoftPrior(n0=30),
    bit-faithful (xablate.py check), on the merged member table. Optional FeatAlign(n0) front step (tta_ops2 v3a) on the EA
    linear heads (kinds fbcnet/jmnet/xf, not ':view' members) using the training-stream feature statistics."""

    def __init__(self, job, w, K=20, tau=10.0, mix=0.25, lam=1.0, warm=9, n0=30.0, Nmax=400, falign=None):
        self.j = job; m = job.mem; self.w = np.asarray(w, np.float64); self.wsum = self.w.sum()
        self.active = [i for i in m.hid if self.w[i] != 0]; self.t3a = [i for i in self.active if m.mask[i]]
        self.proto = [i for i in self.active if m.kinds[i] in ("jmnet", "xf")]
        self.K, self.tau, self.mix, self.lam, self.warm, self.n0 = K, tau, mix, lam, warm, n0
        self.Zbuf = {i: np.empty((Nmax, job.Fz[i].shape[1])) for i in self.proto}; self.Lbuf = {i: np.empty((Nmax, 3)) for i in self.proto}
        self.fa = falign
        if falign is not None:
            self.fa_ids = [i for i in self.active if i < N_EA and m.kinds[i] in ("fbcnet", "jmnet", "xf") and ":view" not in m.names[i] and i in job.tstat]

    def reset(self):
        W0 = self.j.W0
        self.sup = {i: [[(-1.0, W0[i][c])] for c in range(3)] for i in self.t3a}; self.sums = {i: [W0[i][c].copy() for c in range(3)] for i in self.t3a}
        self.nh = 0; self.sp = {i: 0.0 for i in self.proto}; self.sq = {i: 0.0 for i in self.proto}; self.acc = np.full(3, self.n0 / 3); self.npr = 0
        if self.fa is not None: self.fsum = {i: None for i in self.fa_ids}; self.fsq = {}; self.fn = 0

    def step(self, t):
        j = self.j; P = j.P[t, :, 0, :].copy() if self.fa is not None else j.P[t, :, 0, :]; W0 = j.W0; w = self.w
        if self.fa is not None:                                      # FeatAlign (v3a): causal per-feature standardisation of the raw head input
            self.fn += 1
            for i in self.fa_ids:
                f = j.Fraw[i][t]; mu, sd = j.tstat[i]
                if self.fsum[i] is None: self.fsum[i] = self.fa * mu + f; self.fsq[i] = self.fa * (sd ** 2 + mu ** 2) + f ** 2
                else: self.fsum[i] += f; self.fsq[i] += f ** 2
                N = self.fa + self.fn; m_ = self.fsum[i] / N; s_ = np.sqrt(np.maximum(self.fsq[i] / N - m_ ** 2, 1e-12)); f2 = (f - m_) / s_ * sd + mu
                Wm, b = j.Wb[i]; P[i] = T.softmax(Wm @ f2 + b)
        R = P.copy()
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
        E = (R * w[:, None]).sum(0) / self.wsum
        self.acc = self.acc + E; self.npr += 1; q = E / (self.acc / (self.n0 + self.npr)); return q / q.sum()


def replay(job, w, falign=None):
    ad = FastV2A(job, w, falign=falign); E = np.empty((job.n, 3)); prev = None
    for t in range(job.n):
        if job.sess[t] != prev: ad.reset(); prev = job.sess[t]
        E[t] = ad.step(t)
    return E


# ------------------------------------------------------------------------------------------------------------ designs
def ea_skeletons(mem):
    """EA member subsets (indices into the merged table) and their design-group votes. Every skeleton keeps all EA group votes;
    'prune' follows the ablation verdict (results/xform/ablate/REPORT.md section 6); 'noFX' / 'noFXW' hand the waveform-FX role
    to the Riemannian FX sets."""
    u = mem.units; ea = set(mem.ea_all())
    def pick(units): return sorted(set(sum([u[x] for x in units], [])) & ea)
    full = sorted(ea)
    fxbase = ["fx", "fxb", "fxc", "fxd", "fxe"]; wide = ["fxW1", "fxW2", "fxW3"]
    prune = pick(["fx", "fxb", "fxc", "fxW1", "fxW2", "fxw:2", "fxseg-A", "fxseg-B", "fxpA", "spec2d", "spec2d-s1", "spec2d-s2", "spec2d-s3", "cwt2d", "dgcnn", "dgcnn-s1", "ts_ss", "psd_ss", "icoh_ss"])
    S = {
        "full": (full, dict(GW_EA), {}),
        "prune": (prune, {**GW_EA, "W": 0.167}, {}),                                           # 37 members: FX 3 sets, wide 2, fxw 1 @ .167, seg 1 set, pA, spec2d 4, cwt2d 1, dgcnn 2, ts psd icoh
        "noFX": (sorted(ea - set(pick(fxbase))), dict(GW_EA), {}),                             # 45: EA FX base sets removed (R_FX takes the role)
        "prune_noFX": (sorted(set(prune) - set(pick(fxbase))), {**GW_EA, "W": 0.167}, {}),    # 25
        "noFXW": (sorted(ea - set(pick(fxbase + wide + ["fxs"]))), dict(GW_EA), {}),           # 32: no EA full-window waveform sets at all
        "none": ([], dict(GW_EA), {}),                                                         # Riemannian members only (orientation)
    }
    return S


def design_weights(mem, skel, new_gw, override=None):
    keep, gw, ov = skel; gw = {**gw, **new_gw}; keep = list(keep) + (mem.rie_all() if any(v > 0 for v in new_gw.values()) else [])
    return mem.weights(keep, gw, {**ov, **(override or {})})


def cfg_key(w, falign=None):
    src = FR.name if len(w) > N_EA else "ea"                        # the rie source dir is part of the key (real rie vs duplicate-EA control)
    return hashlib.sha1(np.round(np.asarray(w, np.float64), 8).tobytes() + f"|fa={falign}|src={src}".encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------------------ replay tasks
def _task(k, r, specs):
    """specs: list of (name, weight vector over the merged table (len 65 or 86), falign). Cached per config hash and job."""
    j = None; out = []; CACHE.mkdir(parents=True, exist_ok=True)
    for name, w, fa in specs:
        w = np.asarray(w, np.float64); f = CACHE / f"{cfg_key(w, fa)}_k{k}_{r}.npz"; pred = None
        if f.exists():
            try: pred = np.load(f)["pred"].astype(int)
            except Exception: pred = None
        if pred is None:
            if j is None: j = Job(k, r, feats=True, rie=len(w) > N_EA, raw=any(s[2] is not None for s in specs))
            assert len(w) == j.mem.n, f"weight length {len(w)} != members {j.mem.n} (k{k} {r})"
            E = replay(j, w, fa); pred = E.argmax(1); tmp = f.with_name(f.name + f".{os.getpid()}.tmp.npz"); np.savez(tmp, pred=pred.astype(np.int8)); os.replace(tmp, f)
        if j is None: j = Job(k, r, feats=False, rie=len(w) > N_EA)
        out.append(dict(cfg=name, k=k, r=r, members=int((w != 0).sum()), **j.score(pred)))
    return out


def run_configs(cfgs, jobs, workers=16, chunk=1):
    """cfgs: dict name -> (w, falign). Returns the per-job score table."""
    names = list(cfgs); specs = [(n, cfgs[n][0], cfgs[n][1]) for n in names]
    chunks = [specs[i:i + chunk] for i in range(0, len(specs), chunk)]
    tasks = [(k, r, ch) for ch in chunks for k, r in jobs]
    rows = sum(Parallel(n_jobs=min(workers, len(tasks)))(delayed(_task)(k, r, ch) for k, r, ch in tasks), [])
    return pd.DataFrame(rows)


def paired(df, ref, key="cfg"):
    b = df[df[key] == ref].set_index(["k", "r"]); out = []
    for n, g in df.groupby(key, sort=False):
        g = g.set_index(["k", "r"]); idx = g.index.intersection(b.index); g = g.loc[idx]; bb = b.loc[idx]; d = g.s - bb.s; dk = d.groupby(level=0).mean()
        out.append(dict(cfg=n, members=int(g.members.iloc[0]), jobs=len(g), score=100 * g.s.mean(), delta=100 * d.mean(),
                        se=100 * dk.std(ddof=1) / np.sqrt(len(dk)) if len(dk) > 1 else np.nan, wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                        U=100 * g.U.mean(), L=100 * g.L.mean(), dU=100 * (g.U - bb.U).mean(), dL=100 * (g.L - bb.L).mean(),
                        dMI=100 * (g.rMI - bb.rMI).mean(), dSUB=100 * (g.rSUB - bb.rSUB).mean(), dWORD=100 * (g.rWORD - bb.rWORD).mean()))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------------------ stages
def _check_job(k, r, merged):
    j = Job(k, r, feats=True, rie=merged); w = j.mem.weights(j.mem.ea_all(), GW_EA)
    assert np.allclose(w[:N_EA], j.mem.w_ea, atol=1e-9), "design-group weights != stored fdump weights"
    E = replay(j, w); ref = np.load(REFP / f"full_k{k}_{r}.npz")["pred"].astype(int)
    f = CACHE / f"{cfg_key(w, None)}_k{k}_{r}.npz"; CACHE.mkdir(parents=True, exist_ok=True); np.savez(f, pred=E.argmax(1).astype(np.int8))
    return dict(k=k, r=r, members=j.mem.n, rie=j.has_rie, s=100 * j.score(E.argmax(1))["s"], ref=100 * j.score(ref)["s"], agree=float(np.mean(E.argmax(1) == ref)))


def stage_check(workers, merged=False):
    """merged table (rie votes 0) must reproduce the stored v2a replays (ablate/v2a_preds/full_*) argmax-for-argmax.
    merged=True loads the rie dumps (where present) so the 86-member table with zero rie votes is what is checked."""
    jobs = [kr for kr in JOBS if not merged or have_rie(*kr)]
    rows = Parallel(n_jobs=min(workers, len(jobs)))(delayed(_check_job)(k, r, merged) for k, r in jobs)
    D = pd.DataFrame(rows); print(D.to_string(index=False)); print("mean v2a", D.s.mean().round(4), "ref", D.ref.mean().round(4), "min agree", D.agree.min(), "max |ds|", (D.s - D.ref).abs().max())
    OUT.mkdir(parents=True, exist_ok=True); D.to_csv(OUT / ("check_reproduce_merged.csv" if merged else "check_reproduce.csv"), index=False)


def stage_ref():
    """merged FastV2A vs the tta_core reference Adapter with non-zero rie votes (2 jobs with rie dumps)."""
    import tta_ops  # noqa: F401
    done = 0
    for k, r in JOBS:
        if not have_rie(k, r): continue
        j = Job(k, r, feats=True); m = j.mem; skel = ea_skeletons(m)["full"]; w = design_weights(m, skel, {"R_FX": 0.5, "R_spec2d": 0.5, "R_dgcnn": 0.25, "R_focal": 0.25, "R_XC": 0.5})
        t0 = time.time(); E = replay(j, w); t1 = time.time() - t0
        info = dict(w=w, mask=m.mask, kinds=m.kinds, W0=j.W0); ad = T.Adapter(info, "v2a"); Er = np.empty((j.n, 3)); prev = None; t0 = time.time()
        for t in range(j.n):
            if j.sess[t] != prev: ad.reset(); prev = j.sess[t]
            Er[t] = ad.step(j.P[t, :, 0, :], {i: j.Fz[i][t] for i in m.hid})
        print(f"k{k} {r}: members {m.n}, fast {100 * j.score(E.argmax(1))['s']:.3f} ({t1:.1f}s) ref {100 * j.score(Er.argmax(1))['s']:.3f} ({time.time() - t0:.1f}s), argmax agree {np.mean(E.argmax(1) == Er.argmax(1)):.4f}, max|dE| {np.abs(E - Er).max():.2e}")
        # rie groups alone and the base ensemble, for orientation
        for g_ in NEW:
            wg = m.weights(m.rie_all(), {g_: 1.0}); print(f"   {g_} alone (base): {100 * j.score(j.ens(wg).argmax(1))['s']:.2f}", end="")
        print(); done += 1
        if done >= 2: break


def dev_jobs(): return [kr for kr in DEV if have_rie(*kr)]


def stage_refv3():
    """FastV2A(falign=10) vs the tta_core reference pipeline 'v3a' (tta_ops2.FeatAlign(n0 10) + v2a) on one EA job."""
    import tta_ops2  # noqa: F401
    import tta_v3_eval as V3
    k, r = 1, "p5"; j = Job(k, r, feats=True, rie=False, raw=True); m = j.mem; w = m.weights(m.ea_all(), GW_EA)
    t0 = time.time(); E = replay(j, w, falign=10.0); t1 = time.time() - t0
    z = np.load(FD / f"k{k}_{r}.npz"); a = V3.aux(str(FD / f"k{k}_{r}.npz"), "proteus"); info = V3.load_info2(z, a); info["w"] = w
    ad = T.Adapter(info, "v3a"); Er = np.empty((j.n, 3)); prev = None; t0 = time.time()
    for t in range(j.n):
        if j.sess[t] != prev: ad.reset(); prev = j.sess[t]
        Z = {i: j.Fz[i][t] for i in m.hid}; Z.update({("raw", i): j.Fraw[i][t] for i in m.hid}); Er[t] = ad.step(j.P[t, :, 0, :], Z)
    print(f"k{k} {r}: v3a fast {100 * j.score(E.argmax(1))['s']:.3f} ({t1:.1f}s) ref {100 * j.score(Er.argmax(1))['s']:.3f} ({time.time() - t0:.1f}s), argmax agree {np.mean(E.argmax(1) == Er.argmax(1)):.4f}, max|dE| {np.abs(E - Er).max():.2e}")
    E0 = replay(j, w); print(f"   v2a {100 * j.score(E0.argmax(1))['s']:.3f}")


DUP = [("R_fx", [0, 1, 2, 3]), ("R_fxb", [4, 5, 6, 7]), ("R_fxc", [8, 9, 10, 11]), ("R_spec2d", [49, 50, 51]), ("R_dgcnn", [57, 58]), ("R_focal", [15, 19]), ("R_ts", [61]), ("R_icoh", [64])]


def stage_mkdup(out):
    """duplicate-EA control dumps: the 21 rie slots filled with copies of EA members of the same kind (fx/fxb/fxc sets, spec2d
    s0-s2, dgcnn s0-s1, the fxd/fxe KD students for R_focal, ts/icoh). Same votes to redundant copies = the 'more members' null."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for k, r in JOBS:
        z = np.load(FD / f"k{k}_{r}.npz"); nm = z["names"].astype(str); kd = z["kinds"].astype(str); hid = set(z["head_ids"].tolist())
        idx, names, grp, kinds = [], [], [], []
        for g, ii in DUP:
            for q, i in enumerate(ii):
                idx.append(i); grp.append(g); kinds.append(kd[i])
                names.append(f"{g}:{q}:{kd[i]}" if g.startswith("R_fx") else f"{g}:s{q}:{kd[i]}" if g in ("R_spec2d", "R_dgcnn", "R_focal") else f"{g}:{nm[i].split(':')[1]}:xc")
        mask = [kk in ("jmnet", "xf") for kk in kinds]; heads = [q for q, i in enumerate(idx) if i in hid]; extra = {}
        for q in heads: i = idx[q]; extra[f"feat_{q}"] = z[f"feat_{i}"]; extra[f"W_{q}"] = z[f"W_{i}"]; extra[f"b_{q}"] = z[f"b_{i}"]
        np.savez(out / f"k{k}_{r}.npz", probs=z["probs"][:, idx], rows=z["rows"], names=np.array(names), grp=np.array(grp), kinds=np.array(kinds), t3a_mask=np.array(mask), head_ids=np.array(heads), U=z["U"], **extra)
    print("wrote", out)


def coordinate_ascent(mem, skel_name, skel, start, jobs, ref_scores, workers, log, max_sweeps=3):
    """coordinate ascent over the new-group votes (LEVELS) maximising the mean paired delta vs v2a on `jobs`."""
    cur = dict(start); hist = []
    def ev(cands):
        cfgs = {f"{skel_name}|" + "|".join(f"{g_}={cands[n][g_]:g}" for g_ in NEW): (design_weights(mem, skel, cands[n]), None) for n in cands}
        df = run_configs(cfgs, jobs, workers); df = df.merge(ref_scores, on=["k", "r"], suffixes=("", "_ref")); df["d"] = 100 * (df.s - df.s_ref)
        return df
    for sweep in range(max_sweeps):
        changed = False
        for g_ in NEW:
            cands = {f"{g_}={v:g}": {**cur, g_: v} for v in LEVELS}
            df = ev(cands); S = df.groupby("cfg").agg(d=("d", "mean"), members=("members", "first")).reset_index()
            S["se"] = df.groupby("cfg").apply(lambda x: x.groupby("k").d.mean().std(ddof=1) / np.sqrt(x.k.nunique()) if x.k.nunique() > 1 else np.nan).values
            S["wins"] = df.groupby("cfg").d.apply(lambda d: int((d > 0).sum())).values
            val = lambda c: float(re.search(rf"{g_}=([0-9.]+)", c).group(1))
            best = S.loc[S.d.idxmax()]; v = val(best.cfg)
            for _, row in S.iterrows(): hist.append(dict(skeleton=skel_name, sweep=sweep, group=g_, value=val(row.cfg), cfg=row.cfg, members=row.members, dev_delta=row.d, se=row.se, wins=row.wins, jobs=len(jobs)))
            log(f"[{skel_name}] sweep {sweep} {g_}: " + " ".join(f"{val(c):g}:{d:+.3f}" for c, d in zip(S.cfg, S.d)) + f" -> {v:g} (cur {cur[g_]:g})")
            if v != cur[g_]: cur[g_] = v; changed = True
        if not changed: break
    return cur, pd.DataFrame(hist)


def stage_search(workers, skeletons="full,prune,noFX,prune_noFX,noFXW", max_sweeps=3):
    OUT.mkdir(parents=True, exist_ok=True); jobs = dev_jobs(); print(f"dev jobs with rie dumps: {len(jobs)} / {len(DEV)}: {jobs}")
    assert jobs, "no dev job has a rie dump yet"
    logf = open(OUT / "search_log.txt", "a"); log = lambda m: (print(m, flush=True), logf.write(time.strftime("%H:%M:%S ") + m + "\n"), logf.flush())
    log(f"=== search on {len(jobs)} dev jobs")
    j0 = Job(*jobs[0], feats=False); mem = j0.mem; SK = ea_skeletons(mem)
    # reference: v2a (EA full, rie votes 0)
    w_ref = design_weights(mem, SK["full"], {g_: 0.0 for g_ in NEW}); ref = run_configs({"v2a": (w_ref, None)}, jobs, workers)[["k", "r", "s", "U", "L"]]
    log(f"v2a dev mean {100 * ref.s.mean():.3f}")
    results = {}; hists = []
    zero = {g_: 0.0 for g_ in NEW}
    # A. new-group votes on the full EA skeleton
    best_full, H = coordinate_ascent(mem, "full", SK["full"], zero, jobs, ref, workers, log, max_sweeps=max_sweeps); hists.append(H); results["full"] = best_full
    # B. EA skeletons, one sweep each starting from A's votes (the FX vote is re-searched first)
    for sk in skeletons.split(","):
        if sk == "full": continue
        best, H = coordinate_ascent(mem, sk, SK[sk], best_full, jobs, ref, workers, log, max_sweeps=min(2, max_sweeps)); hists.append(H); results[sk] = best
    # also each skeleton WITHOUT rie members (does pruning alone help on dev?)
    cfgs = {f"{sk}|norie": (design_weights(mem, SK[sk], zero), None) for sk in SK if sk != "none"}
    cfgs.update({f"{sk}|best": (design_weights(mem, SK[sk], results[sk]), None) for sk in results})
    df = run_configs(cfgs, jobs, workers); df = pd.concat([df, run_configs({"v2a": (w_ref, None)}, jobs, workers)]); S = paired(df, "v2a")
    H = pd.concat(hists); H.to_csv(OUT / "search_hist.csv", index=False); S.to_csv(OUT / "search_summary.csv", index=False)
    json.dump(results, open(OUT / "search_best.json", "w"), indent=1)
    with pd.option_context("display.width", 250): log("\n" + S.round(3).to_string(index=False))
    return results, S


def load_designs():
    return json.load(open(OUT / "designs.json"))


def stage_control(workers):
    """duplicate-EA control: the pre-registered designs' votes handed to EA copies (XV4_FR = the mkdup dir) instead of the
    Riemannian members; all 27 jobs vs v2a. Separates 'alignment diversity' from 'more members with the same votes'."""
    assert "dup" in FR.name, "run with XV4_FR=<mkdup dir>"
    D = load_designs(); j0 = Job(0, "p1", feats=False); mem = j0.mem; SK = ea_skeletons(mem); zero = {g_: 0.0 for g_ in NEW}
    cfgs = {"v2a": (design_weights(mem, SK["full"], zero), None)}
    for name, d in D["designs"].items(): cfgs[f"dup:{name}"] = (design_to_weights(mem, d), None)
    df = run_configs(cfgs, JOBS, workers); df["part"] = df.r.map(lambda r: "dev" if int(r[1:]) <= 6 else "test"); out = []
    for part, sub in (("dev", df[df.part == "dev"]), ("test", df[df.part == "test"]), ("all27", df)):
        S = paired(sub, "v2a"); S.insert(0, "part", part); out.append(S)
    R = pd.concat(out); R.to_csv(OUT / "control_dup_summary.csv", index=False); df.to_csv(OUT / "control_dup_jobs.csv", index=False)
    with pd.option_context("display.width", 250): print(R.round(3).to_string(index=False))
    return R


def design_to_weights(mem, d):
    SK = ea_skeletons(mem); skel = SK[d["skeleton"]]; return design_weights(mem, skel, d["new_votes"])


def stage_final(workers, which="dev,test,all"):
    """score the pre-registered designs (results/xform/v4/designs.json) on dev / test / all 27 vs v2a; secondaries: v3a FeatAlign."""
    D = load_designs(); jobs = [kr for kr in JOBS if have_rie(*kr)]; assert len(jobs) == 27, f"only {len(jobs)} rie dumps"
    j0 = Job(0, "p1", feats=False); mem = j0.mem; SK = ea_skeletons(mem); zero = {g_: 0.0 for g_ in NEW}
    cfgs = {"v2a": (design_weights(mem, SK["full"], zero), None), "base": None}
    for name, d in D["designs"].items(): cfgs[name] = (design_to_weights(mem, d), None)
    for name, d in D.get("secondary", {}).items():
        base = D["designs"].get(d.get("design"), None)
        w = design_to_weights(mem, base) if base else design_weights(mem, SK[d["skeleton"]], d["new_votes"]); cfgs[name] = (w, d.get("falign"))
    for name, d in D.get("controls", {}).items(): cfgs[name] = (design_weights(mem, SK[d["skeleton"]], d["new_votes"], ), None)
    cfgs.pop("base")
    df = run_configs(cfgs, jobs, workers); df["part"] = df.r.map(lambda r: "dev" if int(r[1:]) <= 6 else "test")
    # base-ensemble (no adaptation) scores of the same weight vectors, for reference
    brows = []
    for k, r in jobs:
        j = Job(k, r, feats=False)
        for name, (w, fa) in cfgs.items():
            if fa is None: brows.append(dict(cfg=name, k=k, r=r, members=int((w != 0).sum()), **j.score(j.ens(w).argmax(1))))
    B = pd.DataFrame(brows); B["part"] = B.r.map(lambda r: "dev" if int(r[1:]) <= 6 else "test")
    out = []
    for part, sub in (("dev", df[df.part == "dev"]), ("test", df[df.part == "test"]), ("all27", df)):
        S = paired(sub, "v2a"); S.insert(0, "part", part); out.append(S)
    for part, sub in (("dev", B[B.part == "dev"]), ("test", B[B.part == "test"]), ("all27", B)):
        S = paired(sub, "v2a"); S.insert(0, "part", "base_" + part); out.append(S)
    R = pd.concat(out); df.to_csv(OUT / "final_jobs.csv", index=False); B.to_csv(OUT / "final_jobs_base.csv", index=False); R.to_csv(OUT / "final_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500): print(R.round(3).to_string(index=False))
    return R


def stage_roles(jobs_sel="dev"):
    """descriptive (base ensemble, no adaptation): for every new design group and its EA counterpart, the group-alone score,
    disagreement with and error correlation (phi) to the EA full ensemble, and the share of EA-ensemble errors the group gets right."""
    jobs = DEV if jobs_sel == "dev" else JOBS; J = {kr: Job(*kr, feats=False) for kr in jobs}; mem = J[jobs[0]].mem; u = mem.units
    groups = {"R_FX": [i for i in mem.rie_all() if mem.dgrp[i] == "R_FX"], "EA_FXbase": sum([u[x] for x in ("fx", "fxb", "fxc", "fxd", "fxe")], []),
              "R_spec2d": [i for i in mem.rie_all() if mem.dgrp[i] == "R_spec2d"], "EA_spec2d": sum([u[x] for x in ("spec2d", "spec2d-s1", "spec2d-s2", "spec2d-s3", "spec2d-s4")], []),
              "R_dgcnn": [i for i in mem.rie_all() if mem.dgrp[i] == "R_dgcnn"], "EA_dgcnn": sum([u[x] for x in ("dgcnn", "dgcnn-s1", "dgcnn-s2")], []),
              "R_focal": [i for i in mem.rie_all() if mem.dgrp[i] == "R_focal"], "EA_students(fx*:3)": [i for i in mem.ea_all() if mem.names[i].split(":")[1] == "3" and mem.set[i] in ("fx", "fxb", "fxc", "fxd", "fxe")],
              "R_XC": [i for i in mem.rie_all() if mem.dgrp[i] == "R_XC"], "EA_ts+icoh": u["ts_ss"] + u["icoh_ss"], "R_ts": u["R_ts"], "EA_ts": u["ts_ss"], "R_icoh": u["R_icoh"], "EA_icoh": u["icoh_ss"],
              "R_all": mem.rie_all()}
    w_ea = mem.weights(mem.ea_all(), GW_EA); rows = []
    for g, ii in groups.items():
        wg = np.zeros(mem.n); wg[ii] = 1.0; eG, eR, dis, sc, pr, pe = [], [], 0, [], 0, 0
        for kr, j in J.items():
            pG = j.ens(wg).argmax(1); pE = j.ens(w_ea).argmax(1); eG.append(pG != j.y); eR.append(pE != j.y); dis += (pG != pE).sum(); sc.append(j.score(pG)["s"])
        eG = np.concatenate(eG); eR = np.concatenate(eR); n = len(eG)
        rows.append(dict(group=g, members=len(ii), alone=100 * np.mean(sc), disagree=100 * dis / n, phi=np.corrcoef(eG, eR)[0, 1], right_when_EA_wrong=100 * (eR & ~eG).sum() / max(eR.sum(), 1), jobs=len(J)))
    R = pd.DataFrame(rows); R.to_csv(OUT / f"roles_{jobs_sel}.csv", index=False); print(R.round(3).to_string(index=False)); return R


def stage_design(name):
    """write results/xform/v4/design.json for the chosen pre-registered design (machine-readable, consumed by fx4.py / the packer):
    ea_members / rie_members = exact dump name strings kept, group_weights = TOTAL vote per EA raw group and per design group,
    pipeline = "v2a", plus an explicit per-member weight map "w" for a bit-level cross-check."""
    D = load_designs(); d = D["designs"][name]; j0 = Job(0, "p1", feats=False); mem = j0.mem; w = design_to_weights(mem, d)
    keep = np.where(w > 0)[0]; skel_gw = ea_skeletons(mem)[d["skeleton"]][1]; present = set(mem.dgrp[keep])
    gw = {g_: float(v) for g_, v in {**skel_gw, **d["new_votes"]}.items() if g_ in present and v > 0}      # nominal votes (exact)
    assert all(abs(gw[g_] - w[mem.dgrp == g_].sum()) < 1e-6 for g_ in gw)
    out = dict(name=name, skeleton=d["skeleton"], ea_members=[str(mem.names[i]) for i in keep if mem.src[i] == "ea"], rie_members=[str(mem.names[i]) for i in keep if mem.src[i] == "rie"],
               group_weights=gw, pipeline="v2a", w={str(mem.names[i]): round(float(w[i]), 8) for i in keep},
               note="group vote split equally among kept members of the group (design groups R_FX = R_fx+R_fxb+R_fxc, R_XC = R_ts+R_icoh); T3A mask = kinds jmnet/xf; v2a = tta_ops PIPELINES['v2a']")
    json.dump(out, open(OUT / "design.json", "w"), indent=1); print(json.dumps({k_: v for k_, v in out.items() if k_ != "w"}, indent=1)); print("members", len(keep), "total vote", round(float(w.sum()), 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--skeletons", default="full,prune,noFX,prune_noFX,noFXW"); ap.add_argument("--merged", action="store_true"); ap.add_argument("--max_sweeps", type=int, default=3); ap.add_argument("--out", default=None); ap.add_argument("--design", default=None); ap.add_argument("--jobs", default="dev")
    a = ap.parse_args()
    {"check": lambda: stage_check(a.workers, a.merged), "ref": lambda: stage_ref(), "refv3": lambda: stage_refv3(), "mkdup": lambda: stage_mkdup(a.out),
     "search": lambda: stage_search(a.workers, a.skeletons, a.max_sweeps), "final": lambda: stage_final(a.workers), "control": lambda: stage_control(a.workers), "design": lambda: stage_design(a.design), "roles": lambda: stage_roles(a.jobs)}[a.stage]()
