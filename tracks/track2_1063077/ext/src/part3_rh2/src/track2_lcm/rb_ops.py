"""RB (user 추가 12-2, 2026-11-16): run-level balance for the streaming pseudo-label path. Label-free and causal.

RunSeg     causal run segmentation of one session from a per-window feature f (log variance per channel, 4-40 Hz):
           d_t = mean_c (f_t - m)^2 / (v (1 + 1/n)) against the running mean m (window 10) and pooled variance v of the current segment;
           a boundary is declared when two consecutive windows exceed theta (so it is known one window late; a single exceedance is an outlier).
           The run-level operators are ACTIVE only after a first closed segment of a plausible run length (lo..hi windows; runs are 30-36)
           and as long as every later segment stays inside lo..hi; otherwise the session falls back to the unchanged pipeline for good
           (fully permuted delivery has no runs: nothing is confirmed, or the open segment exceeds hi -> off).
           oracle=True: boundaries = the true run ids (DIAGNOSTIC ceiling of the mechanism, active from the first window).
PHeadRB    jm's PHead with the pseudo-targets of every CLOSED run replaced by a joint capacity-constrained assignment
           (each class gets ceil(n / 3) slots; Hungarian on -log consensus posterior); open run: jm's session-level Sinkhorn targets.
RunPrior   last operator: remaining-capacity prior of the open run on the output, E_k <- E_k ((N/3 + a - c_k) / mean)^gamma with the soft
           class counts c of the run so far (sampling without replacement from a balanced run).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


class RunSeg:
    def __init__(self, theta=3.0, w0=8, lo=26, hi=40, oracle=False):
        self.theta, self.w0, self.lo, self.hi, self.oracle = float(theta), int(w0), int(lo), int(hi), bool(oracle); self.reset()

    def reset(self):
        self.t = 0; self.start = 0; self.closed = []; self.confirmed = self.oracle; self.valid = True; self.buf = []; self.m = None; self.v = None; self.n = 0; self.pend = None
        self.prev_run = None; self.d = []; self.bounds = []

    @property
    def active(self): return self.confirmed and self.valid

    def _close(self, b):
        L = b - self.start; self.bounds.append(b)
        if self.oracle or self.lo <= L <= self.hi: self.closed.append((self.start, b)); self.confirmed = True
        else: self.valid = False
        self.start = b

    def _add(self, f):
        r = f - self.m; self.v = 0.95 * self.v + 0.05 * r * r * self.n / (self.n + 1); self.m = self.m + r / min(self.n + 1, 10); self.n += 1

    def step(self, f=None, run=None):
        t = self.t; self.t += 1
        if self.oracle:
            if self.prev_run is not None and run != self.prev_run: self._close(t)
            self.prev_run = run; return
        f = np.asarray(f, np.float64)
        if t < self.w0:
            self.buf.append(f); self.d.append(0.0)
            if t == self.w0 - 1: B = np.stack(self.buf); self.m = B.mean(0); self.v = B.var(0) + 1e-6; self.n = self.w0
            return
        d = float(np.mean((f - self.m) ** 2 / (self.v * (1 + 1 / self.n)))); self.d.append(d)
        if self.pend is not None:
            if d > self.theta: self._close(t - 1); self.m = (self.pend + f) / 2; self.n = 2          # confirmed: the run started at t - 1
            else: self._add(f)                                                                        # the previous window was an outlier
            self.pend = None
        elif d > self.theta: self.pend = f
        else: self._add(f)
        if t - self.start + 1 > self.hi: self.valid = False


def assign(L, slots=None):
    """joint assignment of n windows to 3 classes with at most `slots` windows per class (default ceil(n / 3)) -> class index (n,)."""
    n = len(L); s = int(np.ceil(n / 3)) if slots is None else int(slots); C = -np.log(np.maximum(L, 1e-6)); r, c = linear_sum_assignment(np.repeat(C, s, axis=1)); out = np.empty(n, int); out[r] = c // s
    return out


def register(T, O3):
    class PHeadRB(O3.PHead):
        def reset(self): super().reset(); self.cache = {}; self.Ylast = None; self.tgt = int(self.kw.get("tgt", 1))

        def step(self, S):
            self.lab.current(S)
            for i in self.ids:
                q = self.kr[i].predict([S.Z[i]])
                if q is None: continue
                r = S.R[i]; self.sp[i] += float(np.std(np.log(np.maximum(r, 1e-12)))); self.sq[i] += float(np.std(q))
                tau = self.calr * self.sp[i] / max(self.sq[i], 1e-9); S.R[i] = self.mix * r + (1 - self.mix) * O3.softmax(min(tau, 1e4) * q)
            for i in self.ids: self.kr[i].add([S.Z[i]])
            self.t += 1
            if self.t >= self.warm and (self.t - self.warm) % self.every == 0:
                Lm = self.lab.matrix(); Y = O3.targets(Lm, self.target, self.balance); c = O3.weights(Lm, self.lab.agr, self.wconf); seg = self.info.get("_seg")
                if self.tgt and seg is not None and seg.active:
                    for a, b in seg.closed:
                        if (a, b) not in self.cache: self.cache[(a, b)] = np.eye(3)[assign(Lm[a:b])]
                        Y[a:b] = self.cache[(a, b)]
                self.Ylast = Y
                for i in self.ids: self.kr[i].fit(Y, c)

    class RunPrior(T.Op):
        def reset(self): self.gamma, self.N, self.a = float(self.kw.get("gamma", 1.0)), float(self.kw.get("N", 36)), float(self.kw.get("a", 2.0)); self.hist = []; self.used = 0

        def step(self, S):
            seg = self.info.get("_seg")
            if self.gamma > 0 and seg is not None and seg.active:
                c = np.sum(self.hist[seg.start:], axis=0) if len(self.hist) > seg.start else np.zeros(3)
                cap = np.maximum(self.N / 3 + self.a - c, 1e-3); q = S.E * (cap / cap.mean()) ** self.gamma; S.E = q / q.sum(); self.used += 1
            self.hist.append(np.asarray(S.E, np.float64).copy())

    class WinPrior(T.Op):
        """Boundary-free RB (user 추가 19-2): last operator. Counts the PREDICTED classes (argmax of the delivered output) of the last n = min(t, W - 1)
        windows of the session (causal, no boundary, no run information) and pushes the current output towards balance:
        E_k <- E_k ((n + 1) / 3 + a - c_k)^gamma / mean, i.e. the remaining-capacity prior of RunPrior over a sliding window of W windows."""
        def reset(self): self.W, self.gamma, self.a = int(self.kw.get("W", 36)), float(self.kw.get("gamma", 1.0)), float(self.kw.get("a", 2.0)); self.hist = []; self.used = 0

        def step(self, S):
            n = min(len(self.hist), self.W - 1)
            if self.gamma > 0 and n > 0:
                c = np.bincount(self.hist[-n:], minlength=3).astype(float); cap = np.maximum((n + 1) / 3 + self.a - c, 1e-3)
                q = S.E * (cap / cap.mean()) ** self.gamma; S.E = q / q.sum(); self.used += 1
            self.hist.append(int(np.argmax(S.E)))

    class WinPrior2(T.Op):
        """WinPrior design 2 (user 추가 22-C): SOFT counts = sum of the PRE-adjustment posteriors of the previous n = min(t, W - 1) windows of the session
        (causal, no boundary, no run information; the history holds the posteriors BEFORE this operator, so its own adjustments do not feed back),
        slack a = W / 3, exponent gamma: E_k <- E_k ((n + 1) / 3 + a - c_k)^gamma / mean. Counts flipped decisions (`flips`) for the report."""
        def reset(self):
            self.W, self.gamma = int(self.kw.get("W", 36)), float(self.kw.get("gamma", 0.5)); self.a = float(self.kw.get("a", self.W / 3)); self.hist = []; self.used = 0
            self.flips = 0

        def step(self, S):
            e0 = np.asarray(S.E, np.float64).copy(); n = min(len(self.hist), self.W - 1)
            if self.gamma > 0 and n > 0:
                c = np.sum(self.hist[-n:], axis=0); cap = np.maximum((n + 1) / 3 + self.a - c, 1e-3)
                q = S.E * (cap / cap.mean()) ** self.gamma; S.E = q / q.sum(); self.used += 1; self.flips += int(np.argmax(S.E) != np.argmax(e0))
            self.hist.append(e0)

    T.OPS["PHeadRB"] = PHeadRB; T.OPS["RunPrior"] = RunPrior; T.OPS["WinPrior"] = WinPrior; T.OPS["WinPrior2"] = WinPrior2


# ----------------------------------------------------------------------------------------------- H1 (deep-analyst, 2026-11-16): RawHead
def raw_features(X):
    """per-window raw inputs of RawHead from windows X (n, 41, 480) at 120 Hz: covariance of the 4-40 Hz signal (n, 41, 41) and
    [log band power in 4 bands (164), 8 bin means of the < 4 Hz signal (328)] (n, 492). Nothing is normalised here."""
    from scipy.signal import butter, sosfiltfilt
    f = lambda lo, hi: sosfiltfilt(butter(4, hi, btype="low", fs=120, output="sos") if lo is None else butter(4, [lo, hi], btype="band", fs=120, output="sos"), X, axis=-1)
    Xc = f(4, 40); C = np.einsum("nct,ndt->ncd", Xc, Xc) / Xc.shape[-1]
    bp = np.concatenate([np.log(f(lo, hi).var(-1) + 1e-12) for lo, hi in ((4, 8), (8, 13), (13, 30), (30, 45))], 1)
    Xs = f(None, 4); B = Xs.reshape(Xs.shape[0], Xs.shape[1], 8, -1).mean(-1); B = B - B.mean(-1, keepdims=True)
    return C, np.concatenate([bp, B.reshape(len(X), -1)], 1)


def _tangent(Cs, Wm):
    M = Wm @ Cs @ Wm; w, v = np.linalg.eigh(M); Lg = (v * np.log(np.maximum(w, 1e-12))[..., None, :]) @ np.swapaxes(v, -1, -2)
    iu = np.triu_indices(Lg.shape[-1]); return Lg[:, iu[0], iu[1]] * np.where(iu[0] == iu[1], 1.0, np.sqrt(2))


def register_rawhead(T, O3):
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    class RawHead(T.Op):
        """In-session head on raw feature kinds (tangent covariance + band power + slow bins; prefix-normalised, PCA 20 + shrinkage LDA), fitted on
        the session-balanced hard targets of the consensus of all members EXCEPT the classical family (kind xc), refitted every `every` windows from
        `warm` on. Its temperature-matched posterior replaces a share 1 - mix of the output of every classical member. Label-free, causal."""
        def reset(self):
            g = self.kw.get; self.mix, self.every, self.warm, self.d = g("mix", 0.25), g("every", 5), g("warm", 20), g("d", 20)
            w = np.asarray(self.info["w"]); kinds = np.asarray(self.info["kinds"]).astype(str); self.ids = [i for i in range(len(w)) if kinds[i] == "xc" and w[i] != 0]
            self.src = (kinds != "xc") & (w != 0); self.C, self.F, self.L = [], [], []; self.model = None; self.t = 0; self.used = 0; self.sp = 0.0; self.sq = 0.0

        def step(self, S):
            C, F = self.info["_raw"]; w = np.asarray(self.info["w"]); L = (S.R[self.src] * w[self.src, None]).sum(0) / w[self.src].sum()
            if self.model is not None and self.ids:
                Wm, mu, sd, pca, lda = self.model; x = (np.concatenate([_tangent(C[None], Wm), F[None]], 1) - mu) / sd; lq = np.full(3, -30.0); lq[lda.classes_] = lda.predict_log_proba(pca.transform(x))[0]
                lq = np.maximum(lq, -30.0); self.sp += float(np.mean([np.std(np.log(np.maximum(S.R[i], 1e-12))) for i in self.ids])); self.sq += float(np.std(lq))
                q = O3.softmax(min(self.sp / max(self.sq, 1e-9), 1e4) * lq)
                for i in self.ids: S.R[i] = self.mix * S.R[i] + (1 - self.mix) * q
                self.used += 1
            self.C.append(np.asarray(C, np.float64)); self.F.append(np.asarray(F, np.float64)); self.L.append(L); self.t += 1
            if self.t >= self.warm and (self.t - self.warm) % self.every == 0:
                Y = O3.targets(np.stack(self.L), "hard", "sink").argmax(1)
                if len(np.unique(Y)) > 1:
                    Cs = np.stack(self.C); ev, V = np.linalg.eigh(Cs.mean(0)); ev = np.maximum(ev, ev.max() * 1e-8); Wm = (V / np.sqrt(ev)) @ V.T
                    X = np.concatenate([_tangent(Cs, Wm), np.stack(self.F)], 1); mu = X.mean(0); sd = X.std(0) + 1e-9; Z = (X - mu) / sd
                    pca = PCA(min(self.d, len(Z) - 1), random_state=0).fit(Z); lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(pca.transform(Z), Y); self.model = (Wm, mu, sd, pca, lda)

    T.OPS["RawHead"] = RawHead
