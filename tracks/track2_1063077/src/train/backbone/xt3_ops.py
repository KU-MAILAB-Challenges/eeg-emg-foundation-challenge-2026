"""xt3_ops (fork ADP, 2026-11-15): experimental operators for T3 / T2 / T6 of docs/PLUS3_PLAN_1115.md. Registered into tta_core.OPS on
import. Nothing here is used by any package; shared modules (tta_core, tta_ops, tta_ops3, xp1_pers) are imported, not edited.
Every operator is causal (window t uses the windows delivered before it in the same session), label-free and reset per session.
The only exception is the DIAGNOSTIC switch `oracle` of PHead2, which reads the true label from info["_y"] (set by the replay loop);
it exists to measure the head-room of the pseudo-labels and can never be part of a candidate.

PHead2 = tta_ops3.PHead (identical numerics with the default switches; checked by xt3_run.py check) plus
  oracle   None | "full" (true one-hot targets, weights 1) | "fullc" (true targets, usual weights) | "fix:f" (a fixed random fraction f of
           the WRONG hard pseudo-labels is corrected) | "flip:f" (fraction f of the CORRECT ones is flipped to a random wrong class) |
           "wzero" (weight 0 on wrong pseudo-labels = perfect confidence filter)
  relabel  None | dict(beta, every, rounds): after the usual fit, leave-one-out scores of every personal head on the delivered windows
           (closed form of the kernel ridge) -> temperature-matched posteriors, weighted mean over the heads = Lq; the label posterior
           becomes (1 - beta) * consensus + beta * Lq, targets / weights are recomputed and the heads are refitted (two-stage).
  prop     None | dict(k, a): label propagation of the consensus posteriors over a k-NN graph of the delivered windows (mean of the
           heads' linear kernels): F = (I - a S)^-1 L, S = D^-1/2 A D^-1/2, before the targets are formed.
  ramp     0 | n: the head share grows linearly from 0 to (1 - mix) over the n windows after `warm`.
  wpow     exponent on the confidence weights; wfloor: lower bound of the weights.
BalOut(mix, n0): output level; E <- current row of the Sinkhorn-balanced assignment of all final ensemble posteriors delivered so far.
"""
import numpy as np
import tta_core as T
from tta_core import Op, softmax, sinkhorn
import tta_ops3 as O3


class KRidge2(O3.KRidge):
    def fit(self, Y, c, loo=False):
        n = self.n; c = np.asarray(c, np.float64)[:n]; cs = c.sum(); self.loo = None
        if n == 0 or cs <= 0: self.alpha = None; return
        K = self.K[:n, :n]; Y = np.asarray(Y, np.float64)[:n]
        if self.center:
            p = c / cs; m = K @ p; mm = float(p @ m); Kc = K - m[:, None] - m[None, :] + mm; ybar = p @ Y
            self.p, self.m, self.mm = p, m, mm
        else: Kc = K; ybar = np.zeros(Y.shape[1])
        s = np.sqrt(c); G = Kc * s[:, None] * s[None, :]; lam = self.lam * max(float(np.mean(np.diag(Kc))), 1e-12)
        G[np.diag_indices(n)] += lam
        if not loo:
            B = np.linalg.solve(G, s[:, None] * (Y - ybar)); self.alpha = s[:, None] * B; self.ybar = ybar; self.nfit = n; return
        Gi = np.linalg.inv(G); B = Gi @ (s[:, None] * (Y - ybar)); self.alpha = s[:, None] * B; self.ybar = ybar; self.nfit = n
        F = ybar + Kc @ self.alpha; d = np.maximum(np.diag(Gi), 1e-12)          # in-sample fit; LOO: y_i - (B_i / Gi_ii) / s_i for weighted rows
        pos = s > 1e-9; L = F.copy(); L[pos] = Y[pos] - (B[pos] / d[pos, None]) / s[pos, None]; self.loo = L


class PHead2(Op):
    def reset(self):
        g = self.kw.get
        self.lam, self.every, self.label, self.target, self.wconf, self.balance = g("lam", 0.3), g("every", 5), g("label", "ensR"), g("target", "soft"), g("wconf", None), g("balance", "sink")
        self.mix, self.warm, self.calr, self.center, self.Nmax, self.n0 = g("mix", 0.5), g("warm", 20), g("calr", 1.0), g("center", True), g("Nmax", 400), g("n0", 30.0)
        self.oracle, self.relabel, self.prop, self.ramp, self.wpow, self.wfloor = g("oracle", None), g("relabel", None), g("prop", None), g("ramp", 0), g("wpow", 1.0), g("wfloor", 0.0)
        kinds = tuple(g("kinds", ("jmnet", "xf"))); w = self.info["w"]
        self.ids = [i for i in self.info["W0"] if self.info["kinds"][i] in kinds and w[i] != 0]
        self.kr = {i: KRidge2([self.info["W0"][i].shape[1]], self.lam, self.center, self.Nmax) for i in self.ids}
        self.lab = O3._Labels(self, self.label, self.n0); self.t = 0; self.sp = {i: 0.0 for i in self.ids}; self.sq = {i: 0.0 for i in self.ids}
        self.yh = []; self.u = []; self.rng = np.random.default_rng(g("oseed", 7)); self.Lq = None; self.diag = self.info.get("_diag")

    # ---- label edits
    def _oracle(self, Y, c):
        y = np.asarray(self.yh); n = len(y); hard = Y.argmax(1); wrong = hard != y; u = np.asarray(self.u); o = self.oracle; Y = Y.copy(); c = c.copy()
        if o == "full": return np.eye(3)[y], np.ones(n)
        if o == "fullc": return np.eye(3)[y], c
        if o == "wzero": c[wrong] = 0.0; return Y, c
        if o.startswith("fix:"): m = wrong & (u[:, 0] < float(o[4:])); Y[m] = np.eye(3)[y[m]]; return Y, c
        if o.startswith("flip:"):
            m = (~wrong) & (u[:, 0] < float(o[5:])); alt = (y + 1 + (u[:, 1] < 0.5)) % 3; Y[m] = np.eye(3)[alt[m]]; return Y, c
        raise ValueError(o)

    def _propagate(self, Lm):
        n = len(Lm); k = min(int(self.prop.get("k", 10)), n - 1); a = float(self.prop.get("a", 0.5))
        if k < 1: return Lm
        Kb = np.zeros((n, n))
        for i in self.ids: Kb += self.kr[i].K[:n, :n]
        Kb /= len(self.ids); Kb = Kb - Kb.mean(0, keepdims=True) - Kb.mean(1, keepdims=True) + Kb.mean()           # centred mean kernel
        np.fill_diagonal(Kb, -np.inf); nn = np.argpartition(-Kb, k - 1, axis=1)[:, :k]; A = np.zeros((n, n)); A[np.arange(n)[:, None], nn] = 1.0
        A = np.maximum(A, A.T); d = A.sum(1); S = A / np.sqrt(d[:, None] * d[None, :]); F = np.linalg.solve(np.eye(n) - a * S, Lm) * (1 - a)
        F = np.maximum(F, 1e-9); return F / F.sum(1, keepdims=True)

    def _w(self, Lm):
        c = O3.weights(Lm, self.lab.agr, self.wconf)
        if self.wpow != 1.0: c = c ** self.wpow
        if self.wfloor > 0: c = np.maximum(c, self.wfloor)
        return c

    def _relabel(self, Lm):
        """LOO posteriors of the fitted heads -> blended label posterior (n, 3)."""
        w = self.info["w"]; acc = np.zeros_like(Lm); ws = 0.0
        for i in self.ids:
            k = self.kr[i]
            if k.loo is None or self.sq[i] <= 0: continue
            tau = self.calr * self.sp[i] / max(self.sq[i], 1e-9); acc += w[i] * softmax(min(tau, 1e4) * k.loo); ws += w[i]
        if ws <= 0: return None
        self.Lloo = acc / ws; b = float(self.relabel.get("beta", 0.5)); L = (1 - b) * Lm + b * self.Lloo; return L / L.sum(1, keepdims=True)

    def _cw(self, Y, c):
        """confident-learning weights: down-weight windows whose target class gets a low leave-one-out posterior from the heads.
        cw = "p:<pow>" -> c * p_loo(target)^pow;  "agree:<floor>" -> c * (1 if LOO argmax == target else floor)."""
        cw = self.relabel.get("cw")
        if not cw: return c
        yy = Y.argmax(1); pl = self.Lloo[np.arange(len(yy)), yy]
        if cw.startswith("p:"): return c * pl ** float(cw[2:])
        if cw.startswith("agree:"): return c * np.where(self.Lloo.argmax(1) == yy, 1.0, float(cw[6:]))
        raise ValueError(cw)

    def step(self, S):
        self.lab.current(S)
        if self.oracle: self.yh.append(int(self.info["_y"])); self.u.append(self.rng.random(2))
        m = self.mix if not self.ramp else 1 - (1 - self.mix) * min(1.0, max(0, self.t - self.warm + 1) / float(self.ramp))
        for i in self.ids:                                              # predict with the model fitted on windows < t
            q = self.kr[i].predict([S.Z[i]])
            if q is None: continue
            r = S.R[i]; self.sp[i] += float(np.std(np.log(np.maximum(r, 1e-12)))); self.sq[i] += float(np.std(q))
            tau = self.calr * self.sp[i] / max(self.sq[i], 1e-9); S.R[i] = m * r + (1 - m) * softmax(min(tau, 1e4) * q)
        for i in self.ids: self.kr[i].add([S.Z[i]])
        self.t += 1
        if self.t >= self.warm and (self.t - self.warm) % self.every == 0:
            Lm = self.lab.matrix()
            if self.prop: Lm = self._propagate(Lm)
            rl = self.relabel is not None and (self.t - self.warm) % int(self.relabel.get("every", 1)) == 0
            if self.relabel is not None and not rl and self.Lq is not None: Lm = Lm.copy(); Lm[:len(self.Lq)] = self.Lq   # stale relabels for old windows
            Y = O3.targets(Lm, self.target, self.balance); c = self._w(Lm)
            if self.oracle: Y, c = self._oracle(Y, c)
            for i in self.ids: self.kr[i].fit(Y, c, loo=rl)
            if rl:
                nr = int(self.relabel.get("rounds", 1))
                for it in range(nr):
                    L2 = self._relabel(self.lab.matrix())
                    if L2 is None: break
                    self.Lq = L2; Y = O3.targets(L2, self.target, self.balance); c = self._cw(Y, self._w(L2)); last = it == nr - 1
                    for i in self.ids: self.kr[i].fit(Y, c, loo=not last)
            if self.diag is not None: self.diag["Y"] = Y.argmax(1).copy(); self.diag["c"] = np.asarray(c).copy(); self.diag["L"] = self.lab.matrix()


class BalOut(Op):
    def reset(self): self.mix, self.n0 = self.kw.get("mix", 0.0), self.kw.get("n0", 0.0); self.h = []

    def step(self, S):
        self.h.append(S.E.copy()); Q = np.maximum(np.stack(self.h), 1e-9)
        if self.n0 > 0: Q = np.concatenate([np.full((int(self.n0), 3), 1 / 3), Q])
        q = sinkhorn(Q, iters=10)[-1]; q = q / q.sum(); S.E = self.mix * S.E + (1 - self.mix) * q


T.OPS.update({"PHead2": PHead2, "BalOut": BalOut})
