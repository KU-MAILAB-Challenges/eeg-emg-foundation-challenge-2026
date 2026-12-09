"""tta_v3 operators (2026-11-09), registered into tta_core.OPS / PIPELINES on import. Causal, label-free, numpy, deterministic,
all state reset per session. Study: results/xform/tta_v3/REPORT.md. Evaluation: backbone/tta_v3_eval.py.

Extra static information (optional keys of `info`, provided by tta_v3_eval.load_info2 from the streamed TRAINING-session dumps
train_k<k>_<round>.npz; online they would be computed once per trained ensemble):
  temp  {i: T_i}            NLL-optimal temperature of member i's plain softmax on the streamed training windows (labels)
  vbias {i: (3,)}           per-class log-bias of member i fitted jointly with temp (vector scaling)
  tstat {i: (mu, sd)}       per-feature mean / sd of the RAW head-input feature of head member i on the streamed training windows
  Wb    {i: (W (3,d), b (3,))}  raw head weights
Raw (un-normalised) head-input features are passed in S.Z under the key ("raw", i) (tta_v3_eval does this; the online
StreamTTA would need the same one-line addition). Operators that need them skip members without the key.

Operators
  Temp(T=None, kinds=None, bias=False)      member-level calibration BEFORE everything else: P_i <- softmax((log P_i + b_i) / T_i),
                                            T_i = info["temp"][i] (T=None), info["temp_oracle"][i] (T="oracle", labels of the test dump:
                                            NON-DEPLOYABLE ceiling), a scalar, or {kind: T}; bias=True adds info["vbias"][i].
                                            Edits S.P and resets S.R = S.P (so T3A pseudo-labels, entropy ranking, the ensemble and the
                                            prior correction all see calibrated members).
  ConsTemp(grid, warm, n0, kinds)           LABEL-FREE causal temperature per member: pseudo-label = argmax of the plain weighted
                                            ensemble of the PREVIOUS windows' P; T_i(t) = argmin over the grid of the cumulative NLL of
                                            the past pseudo-labels + n0 * (log T)^2 (pull to 1). The current window is scaled with
                                            T_i(t) fitted on windows < t. Edits S.P / S.R as Temp.
  FeatAlign(n0, kinds, scale, upd_z, skip)  feature-level session alignment for linear heads: running per-feature mean (and sd) of the
                                            raw head-input feature over the session (windows <= t) with n0 pseudo-windows of the
                                            training-stream statistics tstat; f' = (f - m_t) / s_t * sd_tr + mu_tr (scale=False: shift
                                            only); P_i <- softmax(W f' + b); optionally S.Z[i] <- normalize(f') (upd_z). Members whose
                                            name contains a `skip` substring (default ":view": 3-view halfmask members, whose plain
                                            probability is not a function of the stored full-view feature) are left untouched.
  BlockQuota(B, gamma, soft, eps, sched, offset, learn, ...)  OUTPUT-level block-balanced decoding. The session is cut into blocks;
                                            inside a block of length Bk, at position j with class counts n (soft: sum of this op's own
                                            output posteriors; hard: argmax counts), the remaining-quota prior is
                                            pi_c ~ max(Bk/3 - n_c + eps, 0);  E <- E * (3 pi)^gamma, renormalised.
                                            Blocks: `sched` = explicit list of lengths from the session start (then B forever), else
                                            `offset` windows as a first block, then blocks of B. learn=True (block-length agnostic):
                                            hypotheses (B', phase) for B' in `cands`; each accumulates the chi-square imbalance of the
                                            soft counts over its completed blocks; after `min_blocks` completed blocks of the best
                                            hypothesis, its boundaries are used if its mean per-block chi-square is below `thr`,
                                            otherwise the prior is uniform (no effect). B=0 and learn=False: whole session = one block.
  GeoEns(beta)                              log-linear pooling in place of Ens: E ~ exp(beta * sum_i w_i log R_i / sum w)
  SlideQuota(W, gamma, eps)                 block-agnostic sliding-window balance prior over the last W outputs (= old "countprior with
                                            a sliding window", soft counts), as a reference for BlockQuota.
Pipelines: see bottom (v3 candidates).
"""
import numpy as np
import tta_core as T
from tta_core import Op, normalize, softmax

LOG3 = float(np.log(3.0))


def _logp(P):
    return np.log(np.maximum(P, 1e-12))


class Temp(Op):
    def reset(self):
        g = self.kw.get; self.T, self.kinds, self.bias = g("T", None), g("kinds", None), g("bias", False)
        M = len(self.info["w"]); kinds = self.info["kinds"]; t = np.ones(M)
        for i in range(M):
            if self.kinds is not None and kinds[i] not in self.kinds: continue
            if self.T is None: t[i] = self.info.get("temp", {}).get(i, 1.0)
            elif self.T == "oracle": t[i] = self.info.get("temp_oracle", {}).get(i, 1.0)          # fitted on the test dump with labels: ceiling only
            elif isinstance(self.T, dict): t[i] = self.T.get(kinds[i], 1.0)
            else: t[i] = float(self.T)
        self.t = t; self.b = np.zeros((M, 3))
        if self.bias:
            for i, b in self.info.get("vbias", {}).items():
                if self.kinds is None or kinds[i] in self.kinds: self.b[i] = b

    def step(self, S):
        S.P = softmax((_logp(S.P) + self.b) / self.t[:, None]); S.R = S.P.copy(); S.Ep = None


class ConsTemp(Op):
    def reset(self):
        g = self.kw.get; self.grid = np.asarray(g("grid", (0.5, 0.7, 1.0, 1.4, 2.0, 3.0))); self.warm, self.n0 = g("warm", 10), g("n0", 5.0)
        self.kinds = g("kinds", None); M = len(self.info["w"])
        self.sel = np.array([self.kinds is None or self.info["kinds"][i] in self.kinds for i in range(M)])
        self.nll = np.zeros((M, len(self.grid))); self.n = 0; self.pen = self.n0 * np.log(self.grid) ** 2

    def step(self, S):
        L0 = _logp(S.P)                                                   # unscaled member log-probabilities of this window
        if self.n >= self.warm:                                           # scale with the temperature fitted on windows < t
            j = (self.nll + self.pen[None]).argmin(1); t = np.where(self.sel, self.grid[j], 1.0)
            S.P = softmax(L0 / t[:, None]); S.R = S.P.copy(); S.Ep = None
        c = int(self.plain_ens(S).argmax())                               # consensus pseudo-label of this window
        for q, tq in enumerate(self.grid): self.nll[:, q] -= np.log(np.maximum(softmax(L0 / tq)[:, c], 1e-12))
        self.n += 1


class FeatAlign(Op):
    def reset(self):
        g = self.kw.get; self.n0, self.scale, self.upd_z = g("n0", 30.0), g("scale", True), g("upd_z", False)
        kinds = tuple(g("kinds", ("fbcnet", "jmnet", "xf"))); skip = g("skip", ":view"); names = self.info.get("names")
        self.ids = [i for i in self.info["W0"] if self.info["kinds"][i] in kinds and i in self.info.get("tstat", {}) and i in self.info.get("Wb", {})
                    and not (skip and names is not None and skip in str(names[i]))]
        self.sum = {i: None for i in self.ids}; self.sq = {i: None for i in self.ids}; self.n = 0

    def step(self, S):
        self.n += 1
        for i in self.ids:
            key = ("raw", i)
            if key not in S.Z: continue
            f = S.Z[key]; mu, sd = self.info["tstat"][i]
            if self.sum[i] is None: self.sum[i] = self.n0 * mu + f; self.sq[i] = self.n0 * (sd ** 2 + mu ** 2) + f ** 2
            else: self.sum[i] += f; self.sq[i] += f ** 2
            N = self.n0 + self.n; m = self.sum[i] / N
            if self.scale: s = np.sqrt(np.maximum(self.sq[i] / N - m ** 2, 1e-12)); f2 = (f - m) / s * sd + mu
            else: f2 = f - m + mu
            W, b = self.info["Wb"][i]; p = softmax(W @ f2 + b); S.P[i] = p; S.R[i] = p
            if self.upd_z: S.Z[i] = normalize(f2)
        S.Ep = None


def quota_prior(n, Bk, eps):
    rem = np.maximum(Bk / 3.0 - n + eps, 0.0); s = rem.sum()
    return rem / s if s > 0 else np.full(3, 1 / 3)


class BlockQuota(Op):
    def reset(self):
        g = self.kw.get; self.B, self.gamma, self.soft, self.eps = g("B", 30), g("gamma", 1.0), g("soft", True), g("eps", 0.5)
        self.sched, self.offset, self.learn = g("sched", None), g("offset", 0), g("learn", False)
        self.cands, self.min_blocks, self.thr = tuple(g("cands", tuple(range(24, 41)))), g("min_blocks", 2), g("thr", 1.0)
        self.t = 0; self.n = np.zeros(3); self.blk_start = 0; self.hist = []
        if self.learn:                                                   # hypotheses (B', phase): soft counts of the current block + chi2 of completed blocks
            self.hyp = [(Bc, ph) for Bc in self.cands for ph in range(Bc)]
            self.hn = np.zeros((len(self.hyp), 3)); self.hchi = np.zeros(len(self.hyp)); self.hk = np.zeros(len(self.hyp), int)
            self.hB = np.array([h[0] for h in self.hyp]); self.hph = np.array([h[1] for h in self.hyp])

    def _bounds_fixed(self, t):
        """(block start, block length) of window t for the fixed schedule."""
        if self.sched:
            a = 0
            for s in self.sched:
                if t < a + s: return a, s
                a += s
            B = self.B if self.B > 0 else 10 ** 9; return a + ((t - a) // B) * B, B
        if self.B <= 0: return 0, 10 ** 9
        if t < self.offset: return 0, self.offset
        return self.offset + ((t - self.offset) // self.B) * self.B, self.B

    def _bounds_learn(self, t):
        if t == 0: return None
        ok = self.hk >= self.min_blocks
        if not ok.any(): return None
        score = np.where(ok, self.hchi / np.maximum(self.hk, 1), np.inf); j = int(score.argmin())
        if score[j] > self.thr: return None
        Bc, ph = self.hyp[j]
        if t < ph: return 0, ph
        return ph + ((t - ph) // Bc) * Bc, Bc

    def step(self, S):
        t = self.t; bl = self._bounds_learn(t) if self.learn else self._bounds_fixed(t)
        if bl is not None:
            a, Bk = bl
            if a != self.blk_start or t == 0: self.blk_start = a; self.n = np.zeros(3)
            if a == self.blk_start and t > 0 and self.learn and len(self.hist) >= t - a:       # learn mode: rebuild counts for this block from history
                self.n = np.sum(self.hist[a:t], axis=0) if t > a else np.zeros(3)
            pi = quota_prior(self.n, Bk, self.eps); q = S.E * (3 * pi) ** self.gamma; S.E = q / q.sum()
        e = S.E if self.soft else np.eye(3)[int(S.E.argmax())]
        self.n = self.n + e
        if self.learn:
            self.hist.append(e); self.hn += e
            done = ((t + 1 - self.hph) % self.hB == 0) & (t + 1 > self.hph)                    # hypotheses whose block ends at t
            if done.any():
                exp = self.hB[done] / 3.0; self.hchi[done] += ((self.hn[done] - exp[:, None]) ** 2 / exp[:, None]).sum(1); self.hk[done] += 1; self.hn[done] = 0
        self.t += 1


class GeoEns(Op):
    """log-linear pooling instead of tta_core.Ens: E ~ exp(sum_i w_i log R_i / sum_i w_i) (optionally tempered by `beta`)."""
    def step(self, S):
        w = self.info["w"]; beta = self.kw.get("beta", 1.0); L = (_logp(S.R) * w[:, None]).sum(0) / w.sum(); S.E = softmax(beta * L)


class SlideQuota(Op):
    def reset(self):
        g = self.kw.get; self.W, self.gamma, self.eps = g("W", 30), g("gamma", 1.0), g("eps", 0.5); self.hist = []

    def step(self, S):
        if self.hist:
            n = np.sum(self.hist, axis=0); Bk = len(self.hist) + 1
            pi = quota_prior(n, Bk, self.eps); q = S.E * (3 * pi) ** self.gamma; S.E = q / q.sum()
        self.hist.append(S.E.copy())
        if len(self.hist) > self.W - 1: self.hist.pop(0)


T.OPS.update({"GeoEns": GeoEns, "Temp": Temp, "ConsTemp": ConsTemp, "FeatAlign": FeatAlign, "BlockQuota": BlockQuota, "SlideQuota": SlideQuota})

V2A = list(T.PIPELINES["v2a"])
T.PIPELINES.update({
    "v2a_sess": V2A + [("BlockQuota", {"B": 0})],
    "v2a_B30": V2A + [("BlockQuota", {"B": 30})],
    "v2a_learn": V2A + [("BlockQuota", {"learn": True})],
    # tta_v3 pre-registered candidates (results/xform/tta_v3/PREREG.md): causal feature-level session alignment of all linear heads
    # (except the 3-view halfmask members) with n0 pseudo-windows of the training-stream statistics, in front of v2a.
    "v3a": [("FeatAlign", {"n0": 10.0})] + V2A,
    "v3b": [("FeatAlign", {"n0": 5.0})] + V2A,
})
