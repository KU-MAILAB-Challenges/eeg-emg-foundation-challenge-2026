"""lcm RawHead v2 (`rh2`, docs/prereg/S_1118.md §11) — ONE implementation, used by the offline replay (scripts/d1v2_replay.py) and shipped
in the sealed package as `lcm_rh2.py` (numpy only; no sklearn / scipy at inference).

An in-session head on raw-signal features, trained label-free on the hard Sinkhorn-balanced targets of the package's OWN member consensus, voting as
one vote-only member (kind "lf"). Per session (state reset by reset(); nothing crosses sessions):
  features of window t (fixed linear maps, rb_ops.raw_features arithmetic): covariance of the 4-40 Hz signal, log variance in 4-8 / 8-13 / 13-30 /
    30-45 Hz, 8 bin means of the < 4 Hz signal (mean-removed) -> tangent vector at the session's mean covariance + 492 values;
  model (refit after 20, 40, 60, ... windows on ALL windows of the session so far): whitening at the mean covariance, tangent space, prefix
    z-score, PCA 20 (exact SVD), shrinkage LDA (Ledoit-Wolf, least squares; sklearn LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    arithmetic), targets = argmax of the Sinkhorn-balanced teacher matrix;
  teacher L_t = w-weighted mean, right after the personal-head operator, of the member matrix S.R over members with kind != "xc" and w != 0,
    this head excluded (op step());
  output (pre(), BEFORE the adapter step of window t, from the model fitted on windows < t): q = softmax(tau lq), lq = LDA log posterior floored at
    -30, tau = (running sum of the classical members' log-posterior spread) / (running sum of std(lq)); reliability r = clip((a - 0.40) / 0.25, 0, 1),
    a = share of earlier windows (with q) where argmax q == argmax L; member posterior p = r q + (1 - r) / 3; uniform before the first fit;
  routing rule: from the first window at which the package routing fires (position >= T0 and identity posterior >= hi) the output is uniform for
    the rest of the session and the head stops computing (latched).
Maps file: lcm_rh2_maps.npz {Mc, Mb0..Mb3, Ms} (480 x 480 / 480 x 8 float64, built by scripts/d1v2_maps.py from scipy butter + sosfiltfilt)."""
import time
import numpy as np

_MAPS = {}


def load_maps(path):
    path = str(path)
    if path not in _MAPS:
        with np.load(path, allow_pickle=False) as z: m = {k: np.asarray(z[k], np.float64) for k in ("Mc", "Mb0", "Mb1", "Mb2", "Mb3", "Ms")}
        m["all"] = np.ascontiguousarray(np.concatenate([m["Mc"], m["Mb0"], m["Mb1"], m["Mb2"], m["Mb3"], m["Ms"]], 1)); _MAPS[path] = m
    return _MAPS[path]


def features(x, M):
    """x (C, T) float64 -> C (C, C), F (4 C + 8 C,) exactly as rb_ops.raw_features (sosfiltfilt as linear maps; one product with all maps)."""
    T = x.shape[-1]; Y = x @ M["all"]; Xc = Y[:, :T]; C = Xc @ Xc.T / T
    bp = np.concatenate([np.log(Y[:, (b + 1) * T:(b + 2) * T].var(-1) + 1e-12) for b in range(4)])
    B = Y[:, 5 * T:]; B = B - B.mean(-1, keepdims=True)
    return C, np.concatenate([bp, B.ravel()])


def tangent(Cs, Wm):
    M = Wm @ Cs @ Wm; w, v = np.linalg.eigh(M); Lg = (v * np.log(np.maximum(w, 1e-12))[..., None, :]) @ np.swapaxes(v, -1, -2)
    iu = np.triu_indices(Lg.shape[-1]); return Lg[:, iu[0], iu[1]] * np.where(iu[0] == iu[1], 1.0, np.sqrt(2))


def softmax(a):
    a = a - a.max(-1, keepdims=True); e = np.exp(a); return e / e.sum(-1, keepdims=True)


def sinkhorn(Q, iters=5):
    for _ in range(iters): Q = Q / Q.sum(0, keepdims=True); Q = Q / Q.sum(1, keepdims=True)
    return Q


def ledoit_wolf_cov(X):
    """sklearn.covariance.ledoit_wolf(X) (assume_centered False): shrunk covariance."""
    X = X - X.mean(0); n, p = X.shape; emp = X.T @ X / n
    if p == 1: return emp
    X2 = X ** 2; tr = X2.sum(0) / n; mu = tr.sum() / p
    beta_ = float((X2.T @ X2).sum()); delta_ = float(((X.T @ X) ** 2).sum()) / n ** 2
    beta = 1.0 / (p * n) * (beta_ / n - delta_); delta = (delta_ - 2.0 * mu * tr.sum() + p * mu ** 2) / p; beta = min(beta, delta)
    s = 0.0 if beta == 0 else beta / delta; out = (1.0 - s) * emp; out.flat[::p + 1] += s * mu; return out


class LDA:
    """sklearn LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto") fit / predict_log_proba."""
    def __init__(self, X, y):
        self.classes_, yi = np.unique(y, return_inverse=True); K = len(self.classes_); n = len(y)
        pri = np.bincount(yi, minlength=K) / n; means = np.stack([X[yi == c].mean(0) for c in range(K)])
        cov = 0.0
        for c in range(K):
            Xg = X[yi == c]; m = Xg.mean(0); sd = Xg.std(0); sd = np.where(sd == 0, 1.0, sd)       # StandardScaler (scale 1 for constant columns)
            s = ledoit_wolf_cov((Xg - m) / sd); cov = cov + pri[c] * (sd[:, None] * s * sd[None, :])
        coef = np.linalg.lstsq(cov, means.T, rcond=None)[0].T; icp = -0.5 * np.diag(means @ coef.T) + np.log(pri)
        if K == 2: coef = (coef[1] - coef[0])[None]; icp = np.array([icp[1] - icp[0]])
        self.coef, self.icp = coef, icp

    def predict_log_proba(self, X):
        d = X @ self.coef.T + self.icp
        if len(self.classes_) == 2: p1 = 1.0 / (1.0 + np.exp(-d[:, 0])); pr = np.stack([1 - p1, p1], 1)
        else: pr = softmax(d)
        pr = np.where(pr == 0.0, np.finfo(pr.dtype).smallest_normal, pr); return np.log(pr)


class RH2Mixin:
    """the head as an operator of jm's adapter (subclass with tta_core.Op; registered as "LcmRH2" by register()). kw: maps (path), slot (member
    index of the head; default the last member), every 20, warm 20, d 20, T0 10, hi 0.5, a0 0.40, a1 0.25."""

    def reset(self):
        g = self.kw.get; self.every, self.warm, self.d = int(g("every", 20)), int(g("warm", 20)), int(g("d", 20))
        self.T0, self.hi, self.a0, self.a1 = int(g("T0", 10)), float(g("hi", 0.5)), float(g("a0", 0.40)), float(g("a1", 0.25))
        self.M = load_maps(g("maps")); w = np.asarray(self.info["w"], np.float64); kinds = np.asarray(self.info["kinds"]).astype(str)
        self.slot = int(g("slot", len(w) - 1)); self.ids = [i for i in range(len(w)) if kinds[i] == "xc" and w[i] != 0]
        src = (kinds != "xc") & (w != 0); src[self.slot] = False; self.src = np.flatnonzero(src); self.wsrc = w[self.src]; self.wsum = float(self.wsrc.sum())
        self.C, self.F, self.L = [], [], []; self.model = None; self.t = 0; self.sp = 0.0; self.sq = 0.0; self.hit = 0; self.na = 0
        self.latched = False; self.active = False; self.lastL = None; self.n = 0; self.cur = None; self.q = None; self.p = np.full(3, 1 / 3); self.nfit = 0; self.tt = []
        self.log = None if not g("log") else []

    def pre(self, x, Pxc, routed):
        """window t, before the adapter step: x (C, T) raw window (float), Pxc (len(ids), 3) plain posteriors of the classical members,
        routed = the package routing fires at this window -> member posterior p (3,)."""
        self.n += 1
        if routed and self.n - 1 >= self.T0: self.latched = True
        if self.latched: self.active = False; self.cur = None; self.q = None; self.p = np.full(3, 1 / 3); return self.p
        self.active = True; t0 = time.perf_counter(); C, F = features(np.asarray(x, np.float64), self.M); self.cur = (C, F); q = None
        if self.model is not None and self.ids:
            Wm, mu, sd, mean, comp, lda = self.model; z = (np.concatenate([tangent(C[None], Wm), F[None]], 1) - mu) / sd
            lq = np.full(3, -30.0); lq[lda.classes_] = lda.predict_log_proba((z - mean) @ comp.T)[0]; lq = np.maximum(lq, -30.0)
            self.sp += float(np.mean([np.std(np.log(np.maximum(Pxc[k], 1e-12))) for k in range(len(self.ids))])); self.sq += float(np.std(lq))
            q = softmax(min(self.sp / max(self.sq, 1e-9), 1e4) * lq)
        self.q = q
        if q is None: self.p = np.full(3, 1 / 3)
        else: a = self.hit / self.na if self.na else 0.0; r = min(max((a - self.a0) / self.a1, 0.0), 1.0); self.p = r * q + (1 - r) / 3
        self.tt.append(time.perf_counter() - t0); return self.p

    def step(self, S):
        if self.latched or self.cur is None: return
        t0 = time.perf_counter(); L = (S.R[self.src] * self.wsrc[:, None]).sum(0) / self.wsum
        if self.q is not None: self.na += 1; self.hit += int(np.argmax(self.q) == np.argmax(L))
        if self.log is not None: self.log.append((self.q, L.copy(), self.p.copy()))
        self.lastL = L; C, F = self.cur; self.C.append(C); self.F.append(F); self.L.append(L); self.t += 1; self.cur = None
        if self.t >= self.warm and (self.t - self.warm) % self.every == 0:
            Y = sinkhorn(np.maximum(np.stack(self.L), 1e-6)).argmax(1)
            if len(np.unique(Y)) > 1:
                Cs = np.stack(self.C); ev, V = np.linalg.eigh(Cs.mean(0)); ev = np.maximum(ev, ev.max() * 1e-8); Wm = (V / np.sqrt(ev)) @ V.T
                X = np.concatenate([tangent(Cs, Wm), np.stack(self.F)], 1); mu = X.mean(0); sd = X.std(0) + 1e-9; Z = (X - mu) / sd
                k = min(self.d, len(Z) - 1); mean = Z.mean(0); _, _, Vt = np.linalg.svd(Z - mean, full_matrices=False); comp = Vt[:k]
                self.model = (Wm, mu, sd, mean, comp, LDA((Z - mean) @ comp.T, Y)); self.nfit += 1
        self.tt[-1] += time.perf_counter() - t0


def register(T):
    """tta_core module T -> registers T.OPS["LcmRH2"] and returns the class."""
    if "LcmRH2" not in T.OPS: T.OPS["LcmRH2"] = type("LcmRH2", (RH2Mixin, T.Op), {})
    return T.OPS["LcmRH2"]


def insert_after_phead(spec, kw):
    """spec [(op, kw)] -> the same with ("LcmRH2", kw) right after the personal-head operator (PHead / PHeadR / PHeadSeed / PHeadLatch)."""
    i = [n for n, (a, _) in enumerate(spec) if a.startswith("PHead")]; assert len(i) == 1, [a for a, _ in spec]
    return list(spec[:i[0] + 1]) + [("LcmRH2", dict(kw))] + list(spec[i[0] + 1:])
