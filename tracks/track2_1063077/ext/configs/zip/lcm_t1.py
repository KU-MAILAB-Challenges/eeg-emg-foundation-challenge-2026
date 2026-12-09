"""RawHead v2 variant heads (shipped as `lcm_t1.py`; scripts/build_sprint_pkg.py, sprint 11/20). `make` below is scripts/t1_heads.py `make` of the team
repository COPIED VERBATIM (the class the scored replays used); `lcm_rh2.py` itself is unchanged.
prep(m, d, meta): reads `kinds` (default "all") from lcm_rh2_config.json. "all" -> nothing changes (lcm_rh2's own head class). Otherwise it does what
t1_heads.install does in the replay: lcm_rh2.register registers the variant class as tta_core.OPS["LcmRH2"], and lcm_rh2.insert_after_phead passes
`kinds` in the head operator's keywords. Must be called BEFORE lcm_rh2.wrap (submission.py: lcm_rh2.wrap(lcm_t1.prep(...), d, meta)); returns m unchanged.
kinds "bp" (this ZIP): the head's features are only the log variances of the 4 bands (4-8 / 8-13 / 13-30 / 30-45 Hz) per channel; everything else
(prefix z-score, PCA 20, shrinkage LDA, Sinkhorn consensus targets, temperature, agreement mix, routing latch) is the module's."""
import json, sys, time
from pathlib import Path
import numpy as np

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


def prep(m, d, meta):
    cfg = json.loads((Path(d) / "lcm_rh2_config.json").read_text()); kinds = str(cfg.get("kinds", "all"))
    if not cfg.get("enabled", True) or kinds == "all": return m
    assert kinds in ("ts", "bp", "raw", "mh"), kinds
    import lcm_rh2 as RH, tta_core as T
    if not hasattr(RH, "_lcm_t1_orig"): RH._lcm_t1_orig = (RH.register, RH.insert_after_phead)
    reg0, ins0 = RH._lcm_t1_orig
    cls = T.OPS.get("LcmRH2")
    if cls is None or getattr(cls, "_lcm_t1_kinds", None) != kinds:
        cls = type("LcmRH2", (make(RH, T), T.Op), {"_lcm_t1_kinds": kinds})
    T.OPS["LcmRH2"] = cls

    def register(T_):
        T_.OPS["LcmRH2"] = cls; return cls
    RH.register = register; RH.insert_after_phead = lambda spec, kw: ins0(spec, {**kw, "kinds": kinds})
    print("[lcm] RawHead v2 variant: kinds %s, every %s" % (kinds, cfg.get("every")), file=sys.stderr, flush=True)
    return m
