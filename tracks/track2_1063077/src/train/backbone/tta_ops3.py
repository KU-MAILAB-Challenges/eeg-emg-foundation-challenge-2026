"""tta_ops3 (2026-11-11): label-free, causal, within-session PERSONALISATION operators on top of v4a (= PIPELINES["v2a"] on the
53-member design results/xform/v4/design.json). Registered into tta_core.OPS / PIPELINES on import. numpy only, deterministic,
every state reset per session, window t uses windows <= t only, no labels, no participant ids. Study: results/xform/p1pers/.

Shared numerics
  KRidge(dims, lam, center, Nmax)   causal kernel-ridge classifier in the DUAL (Gram, n x n) form on one or several L2-normalised
                                    feature blocks (kernel = mean of the blocks' linear kernels). add(zs) appends a window, fit(Y, c)
                                    solves  min_D sum_t c_t ||D phi(z_t) - (Y_t - ybar)||^2 + lam' ||D||^2  with phi = (weighted)
                                    centring, lam' = lam * mean diag of the centred Gram (scale-free), predict(zs) = ybar + k_c(z) alpha
                                    with the LAST fit (windows added after the fit are not used until the next fit).
  targets(Lm, target, balance)      pseudo-targets of a label-posterior history Lm (n, 3): balance "sink" = Sinkhorn-balanced soft
                                    assignment (as tta_ops.CProto), target "soft" = posteriors, "hard" = one-hot argmax.
  weights(Lm, agr, wconf)           per-window confidence weights: tta_ops.conf_weight modes (None, maxp, ent, top:q) plus
                                    "thr:x" = 1[max L >= x], "agr:x" = 1[weighted share of members voting with the consensus >= x],
                                    "agrw" = that share, "agrp" = share * maxp.
Label sources (all BEFORE the personalisation edits the current window, so there is no feedback unless label="self"):
  "ens"   plain weighted ensemble of P (= T3A consensus);  "ensR" weighted ensemble of the current R (after T3A / CProto);
  "ensRp" ensR with a SoftPrior-style running prior correction (n0 pseudo-counts) of its own;
  "self"  the pipeline's FINAL posterior of the previous windows (written back by the Feedback op through info["_fb"]) and ensRp
          for the current window.
Operators
  PHead(kinds, lam, every, label, target, wconf, balance, mix, warm, calr, center, Nmax, n0)     member level, after CProto:
          for every head member of the given kinds a personal kernel-ridge head is fitted on the session's own features with the
          consensus pseudo-targets, refitted every `every` windows from `warm` on; its scores q are temperature-matched to the
          member's own output (CProto cal="match": tau = calr * mean std_c log r / mean std_c q) and mixed:
          R_i <- mix * R_i + (1 - mix) * softmax(tau q).
  PEns(rel=None | dict(beta, n0, a0, mode, wconf, label, level))      replaces Ens: E = sum_i w_i m_i R_i / sum_i w_i m_i with per-
          session reliability multipliers m_i from the running (confidence-weighted) agreement a_i of member i's plain vote with the
          consensus: a_i = (n0 a0 + hits_i) / (n0 + n); mode "ratio": m_i = (a_i / abar)^beta, "logodds": m_i = (lo(a_i)/lo(abar))^beta
          with lo(a) = log(2a / (1 - a)) clipped; a0 = constant or "mean" (weighted mean of the current a); level "member" | "group"
          (info["grp"]: the hit rate is pooled inside the design group).
  GCls(members, lam, every, label, target, wconf, balance, vote, warm, calr, center, Nmax)      output level, after Ens: ONE
          session classifier on the concatenated features (summed kernel) of the selected head members (name substrings / kinds),
          temperature-matched to E, added as an extra vote: E <- (sum_w E + vote * p) / (sum_w + vote).
  Feedback()                        last op: writes S.E into info["_fb"] for label="self".
Pipelines: "p1_*" (see bottom) = T3A(ens) -> CProto(own, jmnet/xf, cal match, mix .25) -> [PHead] -> PEns|Ens -> [GCls] -> SoftPrior(30).
"""
import numpy as np
import tta_core as T
from tta_core import Op, softmax, sinkhorn
from tta_ops import conf_weight

LOG3 = float(np.log(3.0))


# ----------------------------------------------------------------------------------------------------- shared numerics
class KRidge:
    def __init__(self, dims, lam=0.3, center=True, Nmax=400):
        self.dims, self.lam, self.center, self.Nmax = list(dims), float(lam), bool(center), int(Nmax); self.nb = len(self.dims); self.reset()

    def reset(self):
        self.Z = [np.empty((self.Nmax, d)) for d in self.dims]; self.K = np.zeros((self.Nmax, self.Nmax)); self.n = 0; self.alpha = None

    def add(self, zs):
        n = self.n
        if n >= self.Nmax: return                                       # history full: stop adding (sessions are ~200 windows)
        k = np.zeros(n); kk = 0.0
        for b, z in enumerate(zs):
            if n: k += self.Z[b][:n] @ z
            self.Z[b][n] = z; kk += float(z @ z)
        self.K[n, :n] = k / self.nb; self.K[:n, n] = k / self.nb; self.K[n, n] = kk / self.nb; self.n = n + 1

    def fit(self, Y, c):
        n = self.n; c = np.asarray(c, np.float64)[:n]; cs = c.sum()
        if n == 0 or cs <= 0: self.alpha = None; return
        K = self.K[:n, :n]; Y = np.asarray(Y, np.float64)[:n]
        if self.center:
            p = c / cs; m = K @ p; mm = float(p @ m); Kc = K - m[:, None] - m[None, :] + mm; ybar = p @ Y
            self.p, self.m, self.mm = p, m, mm
        else: Kc = K; ybar = np.zeros(Y.shape[1])
        s = np.sqrt(c); G = Kc * s[:, None] * s[None, :]; lam = self.lam * max(float(np.mean(np.diag(Kc))), 1e-12)
        G[np.diag_indices(n)] += lam
        B = np.linalg.solve(G, s[:, None] * (Y - ybar)); self.alpha = s[:, None] * B; self.ybar = ybar; self.nfit = n

    def predict(self, zs):
        if self.alpha is None: return None
        n = self.nfit; k = np.zeros(n)
        for b, z in enumerate(zs): k += self.Z[b][:n] @ z
        k /= self.nb
        if self.center: k = k - self.m - float(self.p @ k) + self.mm
        return self.ybar + k @ self.alpha


def targets(Lm, target="soft", balance=None):
    A = sinkhorn(np.maximum(Lm, 1e-6)) if balance == "sink" else Lm
    if target == "hard": return np.eye(3)[A.argmax(1)]
    return A


def weights(Lm, agr, wconf):
    if wconf is None or wconf == "none": return np.ones(len(Lm))
    if wconf.startswith("thr:"): return (Lm.max(1) >= float(wconf[4:])).astype(np.float64)
    if wconf.startswith("agr:"): return (np.asarray(agr) >= float(wconf[4:])).astype(np.float64)
    if wconf == "agrw": return np.asarray(agr, np.float64)
    if wconf == "agrp": return np.asarray(agr, np.float64) * Lm.max(1)
    return conf_weight(Lm, wconf)


class _Labels:
    """label-source bookkeeping shared by PHead / GCls / PEns: history of consensus posteriors, agreement shares, prior correction."""

    def __init__(self, op, label, n0):
        self.op, self.label, self.n0 = op, label, n0; self.Lh = []; self.agr = []; self.acc = np.full(3, n0 / 3); self.n = 0

    def current(self, S):
        w = self.op.info["w"]
        if self.label == "ens": L = self.op.plain_ens(S)
        else: L = (S.R * w[:, None]).sum(0) / w.sum()
        if self.label in ("ensRp", "self"):
            self.acc = self.acc + L; self.n += 1; L = L / (self.acc / (self.n0 + self.n)); L = L / L.sum()
        c = int(L.argmax()); share = float(w[S.P.argmax(1) == c].sum() / w.sum())
        if self.label == "self" and self.Lh:                            # previous window's final posterior replaces its provisional label
            fb = self.op.info.get("_fb", {}).get("q")
            if fb is not None: self.Lh[-1] = np.asarray(fb, np.float64).copy()
        self.Lh.append(np.asarray(L, np.float64).copy()); self.agr.append(share); return L

    def matrix(self): return np.stack(self.Lh)


# ----------------------------------------------------------------------------------------------------- operators
class PHead(Op):
    def reset(self):
        g = self.kw.get
        self.lam, self.every, self.label, self.target, self.wconf, self.balance = g("lam", 0.3), g("every", 5), g("label", "ensR"), g("target", "soft"), g("wconf", None), g("balance", "sink")
        self.mix, self.warm, self.calr, self.center, self.Nmax, self.n0 = g("mix", 0.5), g("warm", 20), g("calr", 1.0), g("center", True), g("Nmax", 400), g("n0", 30.0)
        kinds = tuple(g("kinds", ("jmnet", "xf"))); w = self.info["w"]
        self.ids = [i for i in self.info["W0"] if self.info["kinds"][i] in kinds and w[i] != 0]
        self.kr = {i: KRidge([self.info["W0"][i].shape[1]], self.lam, self.center, self.Nmax) for i in self.ids}
        self.lab = _Labels(self, self.label, self.n0); self.t = 0; self.sp = {i: 0.0 for i in self.ids}; self.sq = {i: 0.0 for i in self.ids}

    def step(self, S):
        self.lab.current(S)
        for i in self.ids:                                              # predict with the model fitted on windows < t
            q = self.kr[i].predict([S.Z[i]])
            if q is None: continue
            r = S.R[i]; self.sp[i] += float(np.std(np.log(np.maximum(r, 1e-12)))); self.sq[i] += float(np.std(q))
            tau = self.calr * self.sp[i] / max(self.sq[i], 1e-9); S.R[i] = self.mix * r + (1 - self.mix) * softmax(min(tau, 1e4) * q)
        for i in self.ids: self.kr[i].add([S.Z[i]])
        self.t += 1
        if self.t >= self.warm and (self.t - self.warm) % self.every == 0:
            Lm = self.lab.matrix(); Y = targets(Lm, self.target, self.balance); c = weights(Lm, self.lab.agr, self.wconf)
            for i in self.ids: self.kr[i].fit(Y, c)


def _lo(a): a = np.clip(a, 0.05, 0.95); return np.log(2 * a / (1 - a))


class PEns(Op):
    def reset(self):
        self.rel = self.kw.get("rel", None); M = len(self.info["w"]); self.hits = np.zeros(M); self.cn = 0.0
        if self.rel:
            g = self.rel.get; self.beta, self.n0, self.a0, self.mode = g("beta", 1.0), g("n0", 20.0), g("a0", "mean"), g("mode", "ratio")
            self.wconf, self.level = g("wconf", None), g("level", "member"); self.lab = _Labels(self, g("label", "ens"), 30.0)
            grp = self.info.get("grp");
            self.gid = None if (self.level != "group" or grp is None) else np.unique(np.asarray(grp).astype(str), return_inverse=True)[1]

    def step(self, S):
        w = self.info["w"]
        if not self.rel: S.E = (S.R * w[:, None]).sum(0) / w.sum(); return
        L = self.lab.current(S); c = float(weights(L[None], [self.lab.agr[-1]], self.wconf)[0]); v = S.P.argmax(1) == int(L.argmax())
        self.hits += c * v; self.cn += c
        if self.cn <= 0: S.E = (S.R * w[:, None]).sum(0) / w.sum(); return
        act = w != 0; hits = self.hits
        if self.gid is not None:                                        # pool the hit rate inside design groups (weighted)
            hg = np.bincount(self.gid, weights=w * hits, minlength=self.gid.max() + 1) / np.maximum(np.bincount(self.gid, weights=w, minlength=self.gid.max() + 1), 1e-12); hits = hg[self.gid]
        araw = hits / self.cn; abar = float((w * araw).sum() / w.sum()); a0 = abar if self.a0 == "mean" else float(self.a0)
        a = (self.n0 * a0 + hits) / (self.n0 + self.cn); abar2 = float((w * a).sum() / w.sum())
        if self.mode == "logodds": m = (_lo(a) / max(_lo(np.array([abar2]))[0], 1e-6)) ** self.beta
        else: m = (a / max(abar2, 1e-6)) ** self.beta
        wt = np.where(act, w * m, 0.0); S.E = (S.R * wt[:, None]).sum(0) / wt.sum()


class GCls(Op):
    def reset(self):
        g = self.kw.get
        self.lam, self.every, self.label, self.target, self.wconf, self.balance = g("lam", 0.3), g("every", 5), g("label", "ensR"), g("target", "soft"), g("wconf", None), g("balance", "sink")
        self.vote, self.warm, self.calr, self.center, self.Nmax, self.n0 = g("vote", 0.5), g("warm", 20), g("calr", 1.0), g("center", True), g("Nmax", 400), g("n0", 30.0)
        sel = g("members", ("jmnet",)); names = self.info.get("names"); kinds = self.info["kinds"]; w = self.info["w"]
        self.ids = [i for i in self.info["W0"] if w[i] != 0 and (kinds[i] in sel or (names is not None and any(s in str(names[i]) for s in sel if s not in ("jmnet", "xf", "fbcnet"))))]
        self.kr = KRidge([self.info["W0"][i].shape[1] for i in self.ids], self.lam, self.center, self.Nmax)
        self.lab = _Labels(self, self.label, self.n0); self.t = 0; self.sp = 0.0; self.sq = 0.0

    def step(self, S):
        self.lab.current(S); zs = [S.Z[i] for i in self.ids]; q = self.kr.predict(zs)
        if q is not None:
            self.sp += float(np.std(np.log(np.maximum(S.E, 1e-12)))); self.sq += float(np.std(q)); tau = self.calr * self.sp / max(self.sq, 1e-9)
            p = softmax(min(tau, 1e4) * q); sw = float(self.info["w"].sum()); S.E = (sw * S.E + self.vote * p) / (sw + self.vote)
        self.kr.add(zs); self.t += 1
        if self.t >= self.warm and (self.t - self.warm) % self.every == 0:
            Lm = self.lab.matrix(); self.kr.fit(targets(Lm, self.target, self.balance), weights(Lm, self.lab.agr, self.wconf))


class Feedback(Op):
    def reset(self): self.info["_fb"] = {}
    def step(self, S): self.info["_fb"]["q"] = S.E.copy()


T.OPS.update({"PHead": PHead, "PEns": PEns, "GCls": GCls, "Feedback": Feedback})
V2A_HEAD = [("T3A", {"label": "ens"}), ("CProto", {"label": "own", "kinds": ("jmnet", "xf"), "cal": "match", "mix": 0.25})]
SP = [("SoftPrior", {"n0": 30.0})]
T.PIPELINES.update({
    "v2a_pens": V2A_HEAD + [("PEns", {})] + SP,                              # == v2a (PEns without rel == Ens)
    "p1_head": V2A_HEAD + [("PHead", {}), ("Ens", {})] + SP,
    "p1_rel": V2A_HEAD + [("PEns", {"rel": {"beta": 1.0}})] + SP,
    "p1_gcls": V2A_HEAD + [("Ens", {}), ("GCls", {})] + SP,
    # pre-registered 2026-11-11 08:56 UTC (results/xform/p1pers/PREREG.md): D1 = p1a (PHead-best), D2 = p1b (PHead-conservative)
    "p1a": V2A_HEAD + [("PHead", {"kinds": ("jmnet", "xf", "fbcnet"), "lam": 0.1, "every": 1, "label": "ensR", "target": "hard", "wconf": "agrp", "balance": "sink", "mix": 0.25, "warm": 20, "center": True}), ("Ens", {})] + SP,
    "p1b": V2A_HEAD + [("PHead", {"kinds": ("jmnet", "xf"), "lam": 0.3, "every": 5, "label": "ens", "target": "hard", "wconf": "agrp", "balance": "sink", "mix": 0.5, "warm": 20, "center": True}), ("Ens", {})] + SP,
})
