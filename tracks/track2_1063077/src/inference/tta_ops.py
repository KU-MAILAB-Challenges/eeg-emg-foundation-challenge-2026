"""tta_v2 operators and pipelines (2026-10-26), registered into tta_core.OPS / PIPELINES on import.
Every operator is causal (window t uses windows <= t of the same session), label-free, numpy only, deterministic, and
resets all state in reset(). See results/xform/tta_v2/REPORT.md for the study.

CProto(label, wconf, N, lam, tau, mix, warm, kinds, gate)
    Balanced session prototypes (as tta_core.BProto) with a selectable PSEUDO-LABEL SOURCE and CONFIDENCE WEIGHTS.
    State per head member i: history of normalised features Zh_i (last N windows); shared history of the label
    posterior Lh (last N). At window t, for every member with kind in `kinds`, once len >= warm:
        A  = sinkhorn(max(Lh, 1e-6))              (N, 3) balanced soft assignment (5 iterations)
        mu = normalize((c[:, None] * A)^T Zh_i + lam * W0_i)      rows = class prototypes
        r_i <- m * r_i + (1 - m) * softmax(tau * mu @ z_i)
    label = "own":  Lh = the member's own current output r_i (= BProto; separate history per member)
            "ens":  Lh = plain weighted ensemble of ALL members' plain softmax (same consensus as T3A(label="ens"))
            "ensR": Lh = weighted ensemble of the members' current R (after preceding member-level ops, before CProto;
                    CProto's own output is never fed back)
    wconf = None: c = 1;  "maxp": c_t = (max L_t - 1/3) / (2/3);  "ent": c_t = 1 - H(L_t)/log 3;
            "top:q": c_t = 1 for the fraction q of history windows with the lowest H(L_t), else 0
    gate = None, or dict(lo, hi, n0): m = 1 - (1 - mix) * g with g = clip((conf - lo) / (hi - lo), 0, 1), where conf is the
            running mean of max(plain ensemble posterior) over the session (with n0 pseudo-windows at value lo), i.e. the
            adaptation strength grows with the session-level confidence of the consensus.
    cal = None: fixed temperature tau.  "match": TEMPERATURE CALIBRATION per member — the prototype logits mu @ z have an
            across-class spread that depends on the member's feature geometry (fbcnet: ~0.002, so softmax(10 * mu @ z) is
            uniform and the mix only flattens the member). With cal="match", tau_i(t) = calr * sp_i / sq_i, where sp_i is the
            running mean (over the session, windows <= t) of std_c log r_i and sq_i the running mean of std_c (mu @ z)_c, i.e.
            the prototype posterior gets the same across-class sharpness as the member's own output (calr = 1), then is mixed.
MemberPrior(n0, gamma)
    tta_core.SoftPrior applied to every member's R before the ensemble (chain B's M3'): R_i <- R_i / pi_i^gamma, pi_i =
    running mean of R_i with n0/3 pseudo-counts per class.
"""
import numpy as np
import tta_core as T
from tta_core import Op, normalize, softmax, sinkhorn, entropy

LOG3 = float(np.log(3.0))


def conf_weight(L, mode):
    """confidence weights c (N,) of a label-posterior history L (N, 3)."""
    if mode is None or mode == "none": return np.ones(len(L))
    if mode == "maxp": return np.clip((L.max(1) - 1 / 3) / (2 / 3), 0, 1)
    H = -(L * np.log(np.maximum(L, 1e-12))).sum(1)
    if mode == "ent": return np.clip(1 - H / LOG3, 0, 1)
    if mode.startswith("top:"):
        q = float(mode[4:]); k = max(1, int(np.ceil(q * len(L)))); thr = np.sort(H)[k - 1]; return (H <= thr).astype(np.float64)
    raise ValueError(mode)


class CProto(Op):
    def reset(self):
        g = self.kw.get
        self.N, self.lam, self.tau, self.mix, self.warm = g("N", 300), g("lam", 1.0), g("tau", 10.0), g("mix", 0.5), g("warm", 9)
        self.label, self.wconf, self.gate = g("label", "ens"), g("wconf", None), g("gate", None)
        self.cal, self.calr = g("cal", None), g("calr", 1.0)
        kinds = tuple(g("kinds", ("fbcnet", "jmnet", "xf"))); self.ids = [i for i in self.info["W0"] if self.info["kinds"][i] in kinds]
        self.Zh = {i: [] for i in self.ids}; self.Lh = {i: [] for i in self.ids} if self.label == "own" else []
        self.csum, self.cn = 0.0, 0; self.sp = {i: 0.0 for i in self.ids}; self.sq = {i: 0.0 for i in self.ids}; self.sn = {i: 0 for i in self.ids}

    def _proto_post(self, i, r, q):
        """posterior of the prototype logits q = mu @ z (3,) for member i; cal="match" scales q to the sharpness of log r."""
        if self.cal is None: return softmax(self.tau * q)
        self.sp[i] += float(np.std(np.log(np.maximum(r, 1e-12)))); self.sq[i] += float(np.std(q)); self.sn[i] += 1
        tau = self.calr * self.sp[i] / max(self.sq[i], 1e-9); return softmax(min(tau, 1e4) * q)

    def _mix(self, S):
        if not self.gate: return self.mix
        lo, hi, n0 = self.gate.get("lo", 0.5), self.gate.get("hi", 0.7), self.gate.get("n0", 20)
        Ep = self.plain_ens(S); self.csum += float(Ep.max()); self.cn += 1
        conf = (n0 * lo + self.csum) / (n0 + self.cn); gg = float(np.clip((conf - lo) / (hi - lo), 0, 1))
        return 1 - (1 - self.mix) * gg

    def step(self, S):
        m = self._mix(S)
        if self.label == "ens": L = self.plain_ens(S)
        elif self.label == "ensR": w = self.info["w"]; L = (S.R * w[:, None]).sum(0) / w.sum()
        if self.label != "own":
            self.Lh.append(L.copy())
            if len(self.Lh) > self.N: self.Lh.pop(0)
            if len(self.Lh) >= self.warm: Lm = np.stack(self.Lh); A = sinkhorn(np.maximum(Lm, 1e-6)) * conf_weight(Lm, self.wconf)[:, None]
        for i in self.ids:
            z = S.Z[i]; r = S.R[i]; Zh = self.Zh[i]; Zh.append(z)
            if len(Zh) > self.N: Zh.pop(0)
            if self.label == "own":
                Lh = self.Lh[i]; Lh.append(r.copy())
                if len(Lh) > self.N: Lh.pop(0)
                if len(Lh) < self.warm: continue
                Lm = np.stack(Lh); A = sinkhorn(np.maximum(Lm, 1e-6)) * conf_weight(Lm, self.wconf)[:, None]
            elif len(self.Lh) < self.warm: continue
            mu = normalize(A.T @ np.stack(Zh) + self.lam * self.info["W0"][i])
            S.R[i] = m * r + (1 - m) * self._proto_post(i, r, mu @ z)


class MemberPrior(Op):
    def reset(self):
        self.n0, self.gamma = self.kw.get("n0", 20.0), self.kw.get("gamma", 1.0); self.acc = None; self.n = 0

    def step(self, S):
        if self.acc is None: self.acc = np.full_like(S.R, self.n0 / 3)
        self.acc = self.acc + S.R; self.n += 1; q = S.R / (self.acc / (self.n0 + self.n)) ** self.gamma; S.R = q / q.sum(1, keepdims=True)


T.OPS.update({"CProto": CProto, "MemberPrior": MemberPrior})
T.PIPELINES.update({
    # tta_v2 candidates (pre-registered 2026-10-26, results/xform/tta_v2/PREREG.md). Differences to chain A:
    #   prototypes only on the T3A members (jmnet + xf; the fbcnet prototype posterior is uniform and only flattened fbcnet),
    #   temperature-calibrated prototype posterior (cal="match"), SoftPrior n0 30 instead of 10. No source statistics needed.
    "v2a": [("T3A", {"label": "ens"}), ("CProto", {"label": "own", "kinds": ("jmnet", "xf"), "cal": "match", "mix": 0.25}), ("Ens", {}), ("SoftPrior", {"n0": 30.0})],
    "v2b": [("T3A", {"label": "ens"}), ("CProto", {"label": "own", "kinds": ("jmnet", "xf"), "cal": "match", "mix": 0.5}), ("Ens", {}), ("SoftPrior", {"n0": 30.0})],
})
