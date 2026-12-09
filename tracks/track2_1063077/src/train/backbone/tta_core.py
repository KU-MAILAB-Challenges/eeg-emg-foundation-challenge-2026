"""Test-time adaptation framework for the streaming ensemble (2026-10-26).

ONE implementation of every adaptation step, used both
  * offline: replaying the feature dumps (results/xform/fdump, `xform.py fdump`) -> `run_job` / `evaluate`, and
  * online: inside the official streaming model (`StreamTTA`, a fx.EnsStream subclass used by `fx3.py --rule tta:<name>`),
so an offline result is the streaming result by construction (only float16 feature storage differs).

Per window t of one session the adapter receives
  P  (M, 3)  plain softmax of every member (after causal EA + AdaBN),
  Z  {i: z}  L2-normalised head-input feature of every member i that has a linear head,
and returns the ensemble posterior (3,) whose argmax is the decision. All state lives in the operators and is reset per
session (`Adapter.reset`). Labels are never seen. Static per-member information (`info`):
  w (M,) ensemble weights, mask (M,) bool = T3A members, kinds (M,) str, W0 {i: (3, d)} normalised head rows,
  src {i: dict(cm=(3, d) normalised class means of the training features, mu=(d,), sd=(d,))} (optional, `xform.py fsrc`).

Operators (applied in order; member-level ones edit R (M, 3), initialised to P; `Ens` forms E; output ones edit E):
  T3A(label="own"|"ens", K, tau)          T3A (Iwasawa & Matsuo 2021) on mask members; "ens" = pseudo-label and entropy from
                                          the plain weighted ensemble (chain A step M1)
  BProto(N, lam, tau, mix, warm, kinds)   Sinkhorn-balanced session prototypes of head features (chain A step M2)
  Ens()                                   E = sum_i w_i R_i / sum w
  SoftPrior(n0, gamma)                    E <- E / pi^gamma, pi = running mean of E with n0/3 pseudo-counts (chain A step M3)
New operators: subclass Op (reset / step(S)), register in OPS, and compose with `make(spec)`.
"""
import numpy as np

EPS = 1e-12


def softmax(a):
    a = a - a.max(-1, keepdims=True); e = np.exp(a); return e / e.sum(-1, keepdims=True)


def normalize(v, axis=-1):
    return v / (np.linalg.norm(v, axis=axis, keepdims=True) + EPS)


def entropy(p):
    return float(-(p * np.log(np.maximum(p, EPS))).sum())


def sinkhorn(Q, iters=5):
    for _ in range(iters): Q = Q / Q.sum(0, keepdims=True); Q = Q / Q.sum(1, keepdims=True)
    return Q


class State:
    """What the operators see and edit for the current window."""
    __slots__ = ("P", "Z", "R", "E", "t", "Ep")

    def __init__(self, P, Z, t):
        self.P, self.Z, self.t = P, Z, t; self.R = P.copy(); self.E = None; self.Ep = None


class Op:
    def __init__(self, info, **kw): self.info = info; self.kw = kw; self.reset()
    def reset(self): pass
    def step(self, S): raise NotImplementedError

    def plain_ens(self, S):
        if S.Ep is None: w = self.info["w"]; S.Ep = (S.P * w[:, None]).sum(0) / w.sum()
        return S.Ep


class T3A(Op):
    def reset(self):
        self.K, self.tau, self.label = self.kw.get("K", 20), self.kw.get("tau", 10.0), self.kw.get("label", "own")
        self.sup = {i: [[(-1.0, self.info["W0"][i][c])] for c in range(3)] for i in self.info["W0"] if self.info["mask"][i]}
        self.sums = {i: [self.info["W0"][i][c].copy() for c in range(3)] for i in self.sup}

    def step(self, S):
        if self.label == "ens": Ep = self.plain_ens(S); c0, H0 = int(Ep.argmax()), entropy(Ep)
        for i, sup in self.sup.items():
            z = S.Z[i]
            if self.label == "ens": c, H = c0, H0
            else: c, H = int(S.P[i].argmax()), entropy(S.P[i])
            s = sup[c]
            if len(s) < self.K: s.append((H, z)); self.sums[i][c] = self.sums[i][c] + z
            else:
                j = max(range(1, len(s)), key=lambda q: s[q][0])
                if H < s[j][0]: self.sums[i][c] = self.sums[i][c] - s[j][1] + z; s[j] = (H, z)
            mu = normalize(np.stack(self.sums[i])); S.R[i] = softmax(self.tau * mu @ z)


class BProto(Op):
    def reset(self):
        g = self.kw.get
        self.N, self.lam, self.tau, self.mix, self.warm = g("N", 300), g("lam", 1.0), g("tau", 10.0), g("mix", 0.5), g("warm", 9)
        kinds = g("kinds", ("fbcnet", "jmnet", "xf")); self.ids = [i for i in self.info["W0"] if self.info["kinds"][i] in kinds]
        self.Zh = {i: [] for i in self.ids}; self.Rh = {i: [] for i in self.ids}

    def step(self, S):
        for i in self.ids:
            z = S.Z[i]; r = S.R[i]; Zh, Rh = self.Zh[i], self.Rh[i]
            Zh.append(z); Rh.append(r.copy())
            if len(Zh) > self.N: Zh.pop(0); Rh.pop(0)
            if len(Zh) >= self.warm:
                A = sinkhorn(np.maximum(np.stack(Rh), 1e-6)); mu = normalize(A.T @ np.stack(Zh) + self.lam * self.info["W0"][i])
                S.R[i] = self.mix * r + (1 - self.mix) * softmax(self.tau * mu @ z)


class Ens(Op):
    def step(self, S):
        w = self.info["w"]; S.E = (S.R * w[:, None]).sum(0) / w.sum()


class SoftPrior(Op):
    def reset(self):
        self.n0, self.gamma = self.kw.get("n0", 10.0), self.kw.get("gamma", 1.0); self.acc = np.full(3, self.n0 / 3); self.n = 0

    def step(self, S):
        self.acc = self.acc + S.E; self.n += 1; q = S.E / (self.acc / (self.n0 + self.n)) ** self.gamma; S.E = q / q.sum()


OPS = {"T3A": T3A, "BProto": BProto, "Ens": Ens, "SoftPrior": SoftPrior}
PIPELINES = {                                                       # named configurations (fx3.py --rule tta:<name>)
    "base": [("T3A", {"label": "own"}), ("Ens", {})],                # = fxallx16 (sel_t3a)
    "chainA": [("T3A", {"label": "ens"}), ("BProto", {}), ("Ens", {}), ("SoftPrior", {"n0": 10.0})],
}


class Adapter:
    def __init__(self, info, spec):
        spec = PIPELINES[spec] if isinstance(spec, str) else spec
        self.ops = [OPS[name](info, **kw) for name, kw in spec]

    def reset(self):
        for o in self.ops: o.reset()
        self.t = 0

    def step(self, P, Z):
        S = State(np.asarray(P, dtype=np.float64), Z, self.t); self.t += 1
        for o in self.ops: o.step(S)
        if S.E is None: raise ValueError("pipeline must contain an Ens step")
        return S.E


# ------------------------------------------------------------------------------------------------ offline replay
def load_info(z, src=None):
    """static info from a feature dump (np.load of results/xform/fdump/<job>.npz) and optional source stats."""
    hid = z["head_ids"].tolist()
    info = dict(w=z["w"].astype(np.float64), mask=z["t3a_mask"].astype(bool), kinds=z["kinds"].astype(str),
                W0={i: normalize(z[f"W_{i}"].astype(np.float64)) for i in hid})
    if src is not None: info["src"] = {i: dict(cm=src[f"cm_{i}"].astype(np.float64), mu=src[f"mu_{i}"].astype(np.float64), sd=src[f"sd_{i}"].astype(np.float64))
                                       for i in hid if f"cm_{i}" in src.files}
    return info


def run_job(path, spec, meta, src_path=None):
    """Replay one dump through an Adapter; returns (official score, per-window decisions, rows)."""
    z = np.load(path, allow_pickle=False); src = np.load(src_path) if src_path else None
    info = load_info(z, src); hid = z["head_ids"].tolist(); P = z["probs"][:, :, 0].astype(np.float64); rows = z["rows"]
    F = {i: normalize(z[f"feat_{i}"].astype(np.float64)) for i in hid}
    sess = meta.sess.values[rows]; ad = Adapter(info, spec); pred = np.empty(len(rows), int); prev = None
    for t in range(len(rows)):
        if sess[t] != prev: ad.reset(); prev = sess[t]
        pred[t] = int(ad.step(P[t], {i: F[i][t] for i in hid}).argmax())
    return official(meta, rows, pred), pred, rows


def official(meta, rows, pred):
    T = meta.loc[rows].assign(pred=pred); out = []
    for _, g in T.groupby(["sess", "context"]):
        y, p = g.y.values, g.pred.values; out.append(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))
    return float(np.mean(out))


try:                                                                # extra operators / pipelines (registered on import)
    import tta_ops  # noqa: F401
except ImportError:
    pass
