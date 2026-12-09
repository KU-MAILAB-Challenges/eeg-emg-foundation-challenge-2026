"""T1 (docs/prereg/T_1119.md §T1): RawHead-v2 variants for the replay, WITHOUT editing src/track2_lcm/pkg_lcm_rh2.py (D1 agent's module).
T1Mixin subclasses RH2Mixin; with the default settings ("id") its arithmetic is the module's line for line (identity-gated against the base tables).
Variant settings (VARIANTS): every (refit interval), teacher ("sink" = module; "q50" = fit only on the windows whose teacher confidence max L_t is
>= the median of the session so far; "bal" = class-balanced hard assignment, capacity ceil(n / 3) per class, greedy on the 50-iteration Sinkhorn
scores), kinds ("all" = module: tangent + band power + raw bins; "ts" tangent only; "bp" band power only; "raw" low-frequency bins only; "mh" = the
three single-kind heads fitted separately, log-posteriors averaged), scope ("unrouted" = module latch; "all" = never latch: the head also runs on
routed sessions; only for seed-free lines).
Use: install(T, RH, name) swaps T.OPS["LcmRH2"] for the variant class and returns the extra kw for RH.insert_after_phead (every / T0)."""
import time
import numpy as np

VARIANTS = {"id": {}, "a10": dict(every=10), "a5": dict(every=5), "cq50": dict(teacher="q50"), "cbal": dict(teacher="bal"),
            "dts": dict(kinds="ts"), "dbp": dict(kinds="bp"), "draw": dict(kinds="raw"), "dmh": dict(kinds="mh"), "eR": dict(scope="all")}


def make(RH, T):
    class T1(RH.RH2Mixin):
        def reset(self):
            super().reset(); g = self.kw.get; self.teacher, self.kinds = g("teacher", "sink"), g("kinds", "all"); self.models = None

        def _X(self, C_list, F_list, Wm, kind):
            nC = C_list[0].shape[0]; F = np.stack(F_list); tg = RH.tangent(np.stack(C_list), Wm)
            if kind == "all": return np.concatenate([tg, F], 1)
            if kind == "ts": return tg
            if kind == "bp": return F[:, :4 * nC]
            return F[:, 4 * nC:]                                               # raw low-frequency bins

        def pre(self, x, Pxc, routed):
            if self.kinds == "all": return super().pre(x, Pxc, routed)
            self.n += 1
            if routed and self.n - 1 >= self.T0: self.latched = True
            if self.latched: self.active = False; self.cur = None; self.q = None; self.p = np.full(3, 1 / 3); return self.p
            self.active = True; t0 = time.perf_counter(); C, F = RH.features(np.asarray(x, np.float64), self.M); self.cur = (C, F); q = None
            if self.models is not None and self.ids:
                lqs = []
                for kind, (Wm, mu, sd, mean, comp, lda) in self.models:
                    z = (self._X([C], [F], Wm, kind) - mu) / sd; lq = np.full(3, -30.0); lq[lda.classes_] = lda.predict_log_proba((z - mean) @ comp.T)[0]; lqs.append(np.maximum(lq, -30.0))
                lq = np.mean(lqs, 0)
                self.sp += float(np.mean([np.std(np.log(np.maximum(Pxc[k], 1e-12))) for k in range(len(self.ids))])); self.sq += float(np.std(lq))
                q = RH.softmax(min(self.sp / max(self.sq, 1e-9), 1e4) * lq)
            self.q = q
            if q is None: self.p = np.full(3, 1 / 3)
            else: a = self.hit / self.na if self.na else 0.0; r = min(max((a - self.a0) / self.a1, 0.0), 1.0); self.p = r * q + (1 - r) / 3
            self.tt.append(time.perf_counter() - t0); return self.p

        def _targets(self):
            Lm = np.maximum(np.stack(self.L), 1e-6); n = len(Lm); keep = np.arange(n)
            if self.teacher == "bal":
                Q = RH.sinkhorn(Lm, 50); cap = int(np.ceil(n / 3)); Y = np.full(n, -1); cnt = np.zeros(3, int)
                for f in np.argsort(-Q.ravel(), kind="stable"):
                    i, c = divmod(int(f), 3)
                    if Y[i] < 0 and cnt[c] < cap: Y[i] = c; cnt[c] += 1
                return Y, keep
            Y = RH.sinkhorn(Lm).argmax(1)
            if self.teacher == "q50":
                conf = np.stack(self.L).max(1); keep = np.flatnonzero(conf >= np.median(conf))
            return Y, keep

        def _fit(self, kind, Cs, Fs, Y):
            ev, V = np.linalg.eigh(np.stack(Cs).mean(0)); ev = np.maximum(ev, ev.max() * 1e-8); Wm = (V / np.sqrt(ev)) @ V.T
            X = self._X(Cs, Fs, Wm, kind); mu = X.mean(0); sd = X.std(0) + 1e-9; Z = (X - mu) / sd
            k = min(self.d, len(Z) - 1); mean = Z.mean(0); _, _, Vt = np.linalg.svd(Z - mean, full_matrices=False); comp = Vt[:k]
            return (Wm, mu, sd, mean, comp, RH.LDA((Z - mean) @ comp.T, Y))

        def step(self, S):
            if self.teacher == "sink" and self.kinds == "all": return super().step(S)
            if self.latched or self.cur is None: return
            t0 = time.perf_counter(); L = (S.R[self.src] * self.wsrc[:, None]).sum(0) / self.wsum
            if self.q is not None: self.na += 1; self.hit += int(np.argmax(self.q) == np.argmax(L))
            self.lastL = L; C, F = self.cur; self.C.append(C); self.F.append(F); self.L.append(L); self.t += 1; self.cur = None
            if self.t >= self.warm and (self.t - self.warm) % self.every == 0:
                Y, keep = self._targets(); Ys = Y[keep]
                if len(keep) >= 3 and len(np.unique(Ys)) > 1:
                    Cs = [self.C[i] for i in keep]; Fs = [self.F[i] for i in keep]
                    if self.kinds == "all": self.model = self._fit("all", Cs, Fs, Ys)
                    else: self.models = [(kd, self._fit(kd, Cs, Fs, Ys)) for kd in (("ts", "bp", "raw") if self.kinds == "mh" else (self.kinds,))]
                    self.nfit += 1
            self.tt[-1] += time.perf_counter() - t0
    return T1


def install(T, RH, name):
    """swap the registered head class for variant `name`; returns the extra insert kw."""
    v = VARIANTS[name]; T.OPS["LcmRH2"] = type("LcmRH2", (make(RH, T), T.Op), {})
    kw = {k: v[k] for k in ("every", "teacher", "kinds") if k in v}
    if v.get("scope") == "all": kw["T0"] = 10 ** 9
    return kw
