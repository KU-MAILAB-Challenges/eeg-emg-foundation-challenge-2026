"""tta_ops_ra (2026-11-12, R campaign / agent RA): adaptation operators for KNOWN-PARTICIPANT ROUTING on top of v4a + p1a.
Registered into tta_core.OPS on import. All operators are causal, label-free at test time, reset per session, numpy only. They read
  Z["ident"]            (S + 1,) identification posterior of the current window over info["ident_subj"] (+ "unseen", last entry)
  info["ident_subj"]    list of the S training participants (model-internal ids)
  info["seed"]          {i: dict(F (n_tr, d) L2-normalised training-stream head features, Y (n_tr, 3) one-hot true labels, subj (n_tr,))}
                        for the head members i with a training table (xe4_route.seed_tables)
  info["prior"]         xe345_common.session_prior (class-mean prototypes mu {i: (S_sess, 3, d)} per training session, subj (S_sess,))
  Z["expert"]           (S, 3) posteriors of the per-participant expert models for the current window (ExpertMix only)
Routing rule shared by all operators (tier rule of E4): window position t < T0 -> no routing; a = argmax_s p_t(s) over the training
participants, routed iff p_t(a) >= hi. Seed-once operators (PHeadR, T3AR, CProtoR) LATCH the first routed participant for the rest of the
session; per-window operators (PersPlain, ExpertMix) follow the current window. Never-routed sessions are bit-identical to the base ops.

PHeadR(... PHead kwargs ..., T0, hi, c_seed, nseed, every_seed, lam_seed, mix_seed, half, dc, dc_n0, beta, vote, xv, pre, rel)
    tta_ops3.PHead whose members with a training table get a SEEDED personal kernel-ridge head once the session is routed:
    history = [<= nseed class-balanced training windows of the routed participant (true one-hot labels, weight c_t)] +
              [the session's windows (pre=True: all windows so far, else only those after seeding) with the base pseudo-targets / weights].
      c_t        = c_seed * half / (half + m), m = session windows since seeding (half = 0: constant c_seed)
      lam_seed   ridge of the seeded heads (default lam);  every_seed = refit cadence of the seeded heads
      dc         DOMAIN-WISE centring (KRidgeD): the seed block is centred by its own mean, the session block (and the query) by the session
                 mean shrunk towards the seed mean with dc_n0 pseudo-windows -> removes the day-to-day mean shift of the features
      mix_seed   R_i <- mix_seed * R_i + (1 - mix_seed) * pers_i   (default = mix)
      beta       pers_i = beta * p_seeded_i + (1 - beta) * p_unseeded_i (the base p1a head keeps running alongside when beta < 1;
                 before its warm-up the member output R_i takes its place)
      vote       v > 0: the weighted mean V of the seeded heads' posteriors becomes an extra voter of the pseudo-label consensus of the
                 current window, L <- (1 - v) L + v V (used as target for ALL personal heads at later refits); "post": L <- the weighted
                 ensemble of the member outputs AFTER the personal heads of this window
      xv         > 0: the routed participant's expert posterior (Z["expert"]) joins the pseudo-label consensus, L <- (1 - xv) L + xv X_a
      stagger    True: the seeded heads are refitted in every_seed interleaved groups (one group per window) instead of all at once
      rel        > 0: release — when the latched participant's posterior falls below rel the seeded heads are dropped and the op continues
                 as the base PHead on the session's own history (for identifiers that can revoke a routing decision)
T3AR(... T3A kwargs ..., T0, hi, a)       T3A with the routed participant's class prototypes added to the class sums with weight a
                                          (a = equivalent number of support windows; never evicted)
CProtoR(... CProto kwargs ..., T0, hi, b) CProto whose anchor lam * W0_i becomes lam * W0_i + b * mu_i[participant]
PersPlain(T0, hi, g, calr)                FIRST op: plain member posteriors P_i <- (1 - g) P_i + g softmax(tau_i mu_i . z_i) (temperature-matched),
                                          so the personal prototypes also enter the plain consensus (T3A pseudo-labels, agreement shares)
ExpertMix(T0, hi, alpha)                  output level: E <- (1 - alpha) E + alpha X_a (X = Z["expert"]); place before or after SoftPrior
"""
import numpy as np
import tta_core as T
from tta_core import Op, normalize, softmax
from tta_ops import CProto
from tta_ops3 import PHead, KRidge, targets, weights


def route(S, info, T0, hi, t):
    """index (into info['ident_subj']) of the routed training participant for this window, or -1."""
    if t < T0: return -1
    p = np.asarray(S.Z["ident"], np.float64); n = len(info["ident_subj"]); a = int(p[:n].argmax())
    return a if p[a] >= hi else -1


def pers_mu(info, a):
    """{i: (3, d)} normalised class prototypes of training participant a (mean over that participant's training sessions)."""
    pr = info["prior"]; m = np.asarray(pr["subj"]) == info["ident_subj"][a]
    if not m.any(): return {}
    return {i: normalize(mu[m].sum(0)) for i, mu in pr["mu"].items()}


def seed_rows(subj, Y, s, nseed, bal=True):
    """row indices of participant s in a training table, at most nseed, class-balanced and evenly spaced in time."""
    m = np.flatnonzero(np.asarray(subj) == s)
    if len(m) <= nseed: return m
    if not bal: return m[np.linspace(0, len(m) - 1, nseed).astype(int)]
    y = np.asarray(Y)[m].argmax(1); out = []
    for c in range(3):
        mc = m[y == c]; k = min(len(mc), nseed // 3)
        if k: out.append(mc[np.linspace(0, len(mc) - 1, k).astype(int)])
    return np.sort(np.concatenate(out))


class KRidgeD(KRidge):
    """KRidge (one feature block) whose first ns rows are a SEED domain. dc=True: each domain is centred by its own mean — seed rows by the
    seed mean, session rows and the query by (n0 * seed mean + sum of session rows) / (n0 + m)."""

    def __init__(self, dims, lam=0.3, center=True, Nmax=400, ns=0, dc=False, n0=10.0):
        super().__init__(dims, lam, center, Nmax); self.ns, self.dc, self.n0 = int(ns), bool(dc), float(n0); self.dcfit = False

    def bulk(self, F):
        n = len(F); self.Z[0][:n] = F; self.K[:n, :n] = F @ F.T; self.n = n

    def fit(self, Y, c):
        n, ns = self.n, self.ns
        if not self.dc or n <= ns or ns == 0: self.dcfit = False; return KRidge.fit(self, Y, c)
        c = np.asarray(c, np.float64)[:n]; cs = c.sum()
        if cs <= 0: self.alpha = None; return
        K = self.K[:n, :n]; Y = np.asarray(Y, np.float64)[:n]; m = n - ns
        Pm = np.zeros((n, 2)); Pm[:ns, 0] = 1.0 / ns; Pm[:ns, 1] = self.n0 / (self.n0 + m) / ns; Pm[ns:, 1] = 1.0 / (self.n0 + m)
        M = K @ Pm; G2 = Pm.T @ M; d = np.zeros(n, int); d[ns:] = 1
        Md = M[:, d]; Kc = K - Md - Md.T + G2[d][:, d]; ybar = (c / cs) @ Y
        s = np.sqrt(c); G = Kc * s[:, None] * s[None, :]; lam = self.lam * max(float(np.mean(np.diag(Kc))), 1e-12); G[np.diag_indices(n)] += lam
        B = np.linalg.solve(G, s[:, None] * (Y - ybar)); self.alpha = s[:, None] * B; self.ybar = ybar; self.nfit = n
        self.dcfit = True; self.Pm = Pm; self.M1 = M[:, 1].copy(); self.g1 = G2[1][d]; self.d = d

    def predict(self, zs):
        if self.alpha is None: return None
        if not self.dcfit: return KRidge.predict(self, zs)
        n = self.nfit; k = self.Z[0][:n] @ zs[0]; kP = k @ self.Pm
        return self.ybar + (k - kP[self.d] - self.M1 + self.g1) @ self.alpha


class PHeadR(PHead):
    def reset(self):
        super().reset(); g = self.kw.get
        self.T0, self.hi = g("T0", 10), g("hi", 0.5)
        self.c_seed, self.nseed, self.every_seed = g("c_seed", 1.0), g("nseed", 200), g("every_seed", 5)
        self.lam_seed, self.mix_seed = g("lam_seed", self.lam), g("mix_seed", self.mix)
        self.half, self.dc, self.dc_n0, self.beta, self.vote, self.pre, self.rel = g("half", 0.0), g("dc", False), g("dc_n0", 10.0), g("beta", 1.0), g("vote", 0.0), g("pre", True), g("rel", 0.0)
        self.xv = g("xv", 0.0); self.stagger = g("stagger", False)
        seed = self.info.get("seed", {}); self.ids_seed = [i for i in self.ids if i in seed]
        self.seeded = False; self.released = False; self.krs = {}; self.a = -1; self.tseed = 0; self.t0 = 0; self.Ys = None

    # ------------------------------------------------------------------------------------------ seeding / release
    def _try_seed(self, S):
        a = route(S, self.info, self.T0, self.hi, self.t)
        if a < 0 or not self.ids_seed: return
        seed = self.info["seed"]; i0 = self.ids_seed[0]; m = seed_rows(seed[i0]["subj"], seed[i0]["Y"], self.info["ident_subj"][a], self.nseed)
        if len(m) == 0: return
        t = self.t; t0 = 0 if self.pre else t
        for i in self.ids_seed:
            kr = KRidgeD([self.info["W0"][i].shape[1]], self.lam_seed, self.center, self.Nmax + len(m), ns=len(m), dc=self.dc, n0=self.dc_n0)
            kr.bulk(np.asarray(seed[i]["F"])[m]); Zs = self.kr[i].Z[0]
            for u in range(t0, t): kr.add([Zs[u]])
            self.krs[i] = kr
        self.Ys = np.asarray(seed[i0]["Y"])[m].astype(np.float64); self.a = a; self.tseed = t; self.t0 = t0; self.seeded = True
        self.sps = {i: 0.0 for i in self.krs}; self.sqs = {i: 0.0 for i in self.krs}
        self._fit_seed()                                                # the seeded heads predict from this window on

    def _fit_seed(self, phase=None):
        """refit the seeded heads (phase = None: all; stagger: only the heads whose index q has q % every_seed == phase)."""
        Lm = self.lab.matrix() if self.lab.Lh else np.zeros((0, 3)); m = len(Lm) - self.tseed
        if len(Lm): Y = targets(Lm, self.target, self.balance); c = weights(Lm, self.lab.agr, self.wconf)
        else: Y = np.zeros((0, 3)); c = np.zeros(0)
        cseed = self.c_seed * (self.half / (self.half + m) if self.half > 0 else 1.0)
        Ys = np.concatenate([self.Ys, Y[self.t0:]]); cs = np.concatenate([np.full(len(self.Ys), float(cseed)), c[self.t0:]])
        for q, i in enumerate(self.krs):
            if phase is None or q % self.every_seed == phase: self.krs[i].fit(Ys, cs)

    def _release(self):
        """drop the seeded heads; the base heads resume on the session's own history (refit now so that the next predictions are current)."""
        self.krs = {}; self.seeded = False; self.released = True
        if self.t >= self.warm:
            Lm = self.lab.matrix(); Y = targets(Lm, self.target, self.balance); c = weights(Lm, self.lab.agr, self.wconf)
            for i in self.ids_seed: self.kr[i].fit(Y, c)

    # ------------------------------------------------------------------------------------------ step
    def step(self, S):
        if not self.seeded and not self.released and self.t >= self.T0: self._try_seed(S)
        if self.seeded and self.rel > 0 and float(np.asarray(S.Z["ident"])[self.a]) < self.rel: self._release()
        if not self.seeded: return PHead.step(self, S)                  # bit-identical to the base PHead
        L = self.lab.current(S); w = self.info["w"]; V = np.zeros(3); wv = 0.0; keep = self.beta < 1 or self.rel > 0
        for i in self.ids:
            r = S.R[i]; z = S.Z[i]; sd = i in self.krs; pb = None
            if not sd or self.beta < 1:
                qb = self.kr[i].predict([z])
                if qb is not None:
                    self.sp[i] += float(np.std(np.log(np.maximum(r, 1e-12)))); self.sq[i] += float(np.std(qb))
                    pb = softmax(min(self.calr * self.sp[i] / max(self.sq[i], 1e-9), 1e4) * qb)
            if not sd:
                if pb is not None: S.R[i] = self.mix * r + (1 - self.mix) * pb
                continue
            qs = self.krs[i].predict([z])
            if qs is None:
                if pb is not None: S.R[i] = self.mix * r + (1 - self.mix) * pb
                continue
            self.sps[i] += float(np.std(np.log(np.maximum(r, 1e-12)))); self.sqs[i] += float(np.std(qs))
            ps = softmax(min(self.calr * self.sps[i] / max(self.sqs[i], 1e-9), 1e4) * qs)
            pers = ps if self.beta >= 1 else self.beta * ps + (1 - self.beta) * (pb if pb is not None else r)
            S.R[i] = self.mix_seed * r + (1 - self.mix_seed) * pers; V += w[i] * ps; wv += w[i]
        if self.vote and wv > 0:
            Lv = (S.R * w[:, None]).sum(0) / w.sum() if self.vote == "post" else (1 - self.vote) * L + self.vote * V / wv
            self.lab.Lh[-1] = np.asarray(Lv, np.float64).copy(); self.lab.agr[-1] = float(w[S.P.argmax(1) == int(Lv.argmax())].sum() / w.sum())
        if self.xv > 0:                                                 # the routed participant's expert as an extra voter of the pseudo-label consensus
            Lv = (1 - self.xv) * self.lab.Lh[-1] + self.xv * np.asarray(S.Z["expert"], np.float64)[self.a]
            self.lab.Lh[-1] = Lv; self.lab.agr[-1] = float(w[S.P.argmax(1) == int(Lv.argmax())].sum() / w.sum())
        for i in self.ids:
            if i in self.krs: self.krs[i].add([S.Z[i]])
            if i not in self.krs or keep: self.kr[i].add([S.Z[i]])
        self.t += 1; Lm = None
        if self.t >= self.warm and (self.t - self.warm) % self.every == 0:
            Lm = self.lab.matrix(); Y = targets(Lm, self.target, self.balance); c = weights(Lm, self.lab.agr, self.wconf)
            for i in self.ids:
                if i not in self.krs or self.beta < 1: self.kr[i].fit(Y, c)
        if self.stagger: self._fit_seed((self.t - self.tseed) % self.every_seed)   # 1 / every_seed of the heads per window (same mean cost, flat peak)
        elif (self.t - self.tseed) % self.every_seed == 0: self._fit_seed()


class T3AR(T.T3A):
    def reset(self):
        super().reset(); g = self.kw.get; self.T0, self.hi, self.a = g("T0", 10), g("hi", 0.5), g("a", 5.0); self.t = 0; self.routed = False

    def step(self, S):
        if not self.routed and self.a > 0:
            s = route(S, self.info, self.T0, self.hi, self.t)
            if s >= 0:
                mu = pers_mu(self.info, s); self.routed = True
                for i in self.sup:
                    if i in mu:
                        for c in range(3): self.sums[i][c] = self.sums[i][c] + self.a * mu[i][c]
        self.t += 1; super().step(S)


class CProtoR(CProto):
    def __init__(self, info, **kw): self.info0 = info; super().__init__(info, **kw)

    def reset(self):
        self.info = self.info0; super().reset(); g = self.kw.get; self.T0, self.hi, self.b = g("T0", 10), g("hi", 0.5), g("b", 5.0); self.t = 0; self.routed = False

    def step(self, S):
        if not self.routed and self.b > 0:
            s = route(S, self.info0, self.T0, self.hi, self.t)
            if s >= 0:
                mu = pers_mu(self.info0, s); self.routed = True; W = dict(self.info0["W0"])
                for i in self.ids:
                    if i in mu: W[i] = W[i] + (self.b / self.lam) * mu[i]
                self.info = dict(self.info0); self.info["W0"] = W           # private anchor table for the rest of the session
        self.t += 1; super().step(S)


class PersPlain(Op):
    def reset(self):
        g = self.kw.get; self.T0, self.hi, self.g, self.calr = g("T0", 10), g("hi", 0.5), g("g", 0.3), g("calr", 1.0)
        self.t = 0; self.s = -1; self.mu = {}; self.sp = {}; self.sq = {}

    def step(self, S):
        t = self.t; self.t += 1
        if self.g <= 0: return
        a = route(S, self.info, self.T0, self.hi, t)
        if a < 0: return
        if a != self.s: self.mu = {i: m for i, m in pers_mu(self.info, a).items() if self.info["w"][i] != 0 and i in S.Z}; self.s = a
        P = np.array(S.P, dtype=np.float64, copy=True); g = self.g
        for i, mu in self.mu.items():
            r = P[i]; q = mu @ S.Z[i]
            self.sp[i] = self.sp.get(i, 0.0) + float(np.std(np.log(np.maximum(r, 1e-12)))); self.sq[i] = self.sq.get(i, 0.0) + float(np.std(q))
            P[i] = (1 - g) * r + g * softmax(min(self.calr * self.sp[i] / max(self.sq[i], 1e-9), 1e4) * q)
        S.P = P; S.R = P.copy(); S.Ep = None


class ExpertMix(Op):
    def reset(self):
        g = self.kw.get; self.T0, self.hi, self.alpha = g("T0", 10), g("hi", 0.5), g("alpha", 0.2); self.t = 0

    def step(self, S):
        t = self.t; self.t += 1
        if self.alpha <= 0: return
        a = route(S, self.info, self.T0, self.hi, t)
        if a < 0: return
        x = np.asarray(S.Z["expert"], np.float64)[a]; S.E = (1 - self.alpha) * S.E + self.alpha * x


T.OPS.update({"PHeadR": PHeadR, "T3AR": T3AR, "CProtoR": CProtoR, "PersPlain": PersPlain, "ExpertMix": ExpertMix})
