"""Label-free, causal, in-session adaptation operators for StreamModel (Phase 3).

Every operator keeps state only inside the StreamModel instance (cleared by reset_state), updates it from the
current window before predicting it, and never looks ahead. Shrinkage toward the no-adaptation solution handles the
first windows of a session: effective weight w_n = n / (n + k) for n windows seen (k = `warmup`).

Operators
* input_ea     — online Euclidean alignment: X -> R_n^{-1/2} X with R_n = running mean of per-window covariance
                 (after the front-end), shrunk toward identity. (He & Wu 2020; online variant as in Wimpff 2023.)
* feature_rc   — online feature re-centering: f -> f - m_n + m_train (m_n running mean of the session's features,
                 m_train stored from training). Applies to tangent vectors (TangentSpace) and REVE embeddings
                 (classical/foundation kinds) and to penultimate features of deep nets is NOT used; for deep nets use adabn.
* adabn        — adaptive BatchNorm: every BatchNorm layer's running mean/var are replaced by causal running
                 statistics of the session's activations (cumulative, shrunk toward the training statistics).
Each operator is parameterised by `warmup` k. Combinations: "input_ea+adabn".
"""
from __future__ import annotations
import numpy as np


class PriorBalance:
    """Online logit adjustment toward a uniform predicted-class distribution (sessions are class-balanced by design).

    p_bar_n = running mean of softmax probabilities, shrunk toward uniform with weight n/(n+k); the current window
    is scored with logits - alpha * log(p_bar_n * n_classes) (updated with the current window first; causal).
    """
    def __init__(self, n_classes=3, warmup=16, alpha=1.0):
        self.k = warmup; self.alpha = alpha; self.n = 0; self.sum = np.zeros(n_classes); self.n_classes = n_classes

    @staticmethod
    def _softmax(z):
        z = np.asarray(z, dtype=np.float64); z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)

    def update(self, logits):
        self.n += 1; self.sum += self._softmax(logits)[0]

    def apply(self, logits):
        w = self.n / (self.n + self.k)
        p_bar = w * (self.sum / max(self.n, 1)) + (1 - w) * (1.0 / self.n_classes)
        return np.asarray(logits, dtype=np.float64) - self.alpha * np.log(p_bar * self.n_classes)


class PriorBalanceController:
    """R12 (2026-10-15): online balanced-label controller. Sessions are class-balanced by design, so the share of each
    PREDICTED label should approach 1/K. Keeps per-class logit offsets b_c and, after every window, moves them against
    the running share of hard predictions: b_c -= eta * (share_c - 1/K) * w, w = n/(n+k) (warm-up). Label-free, causal,
    reset per session. Unlike PriorBalance (soft running mean, fixed alpha) the correction grows while a class keeps
    dominating — stronger adaptation exactly where the session is 'far' (collapsed), weaker where it is balanced."""
    def __init__(self, n_classes=3, warmup=16, eta=0.05, max_offset=2.0):
        self.K = n_classes; self.k = warmup; self.eta = eta; self.max_offset = max_offset
        self.n = 0; self.counts = np.zeros(n_classes); self.b = np.zeros(n_classes)

    def update(self, logits):
        # the share is measured on the CORRECTED prediction of the window (what the evaluator sees)
        z = np.asarray(logits, dtype=np.float64)[0] + self.b; c = int(z.argmax())
        self.n += 1; self.counts[c] += 1
        share = self.counts / self.n; w = self.n / (self.n + self.k)
        self.b = np.clip(self.b - self.eta * w * (share - 1.0 / self.K) * self.K, -self.max_offset, self.max_offset)
        self.b -= self.b.mean()

    def apply(self, logits):
        return np.asarray(logits, dtype=np.float64) + self.b


class PriorBalanceAdaptive(PriorBalance):
    """R12 variant: PriorBalance whose alpha grows with the label-free imbalance of the running soft shares:
    alpha_eff = alpha * (1 + beta * imbalance), imbalance = (max p_bar - 1/K) / (1 - 1/K) in [0, 1]."""
    def __init__(self, n_classes=3, warmup=16, beta=2.0, alpha=1.0):
        super().__init__(n_classes, warmup, alpha); self.beta = beta

    def apply(self, logits):
        w = self.n / (self.n + self.k)
        p_bar = w * (self.sum / max(self.n, 1)) + (1 - w) * (1.0 / self.n_classes)
        imb = (p_bar.max() - 1.0 / self.n_classes) / (1 - 1.0 / self.n_classes)
        return np.asarray(logits, dtype=np.float64) - self.alpha * (1 + self.beta * imb) * np.log(p_bar * self.n_classes)


class Tent:
    """One Adam step per window on the BatchNorm affine parameters, minimising the mean prediction entropy over a
    causal buffer of the last k windows (Wang et al. 2021 Tent; Wimpff 2023 for EEG). Only BN weight/bias change;
    all other parameters stay frozen. The step uses the current window and earlier ones only."""
    def __init__(self, net, warmup=16, lr=1e-3):
        import torch
        self.k = warmup; self.buffer = []
        self.params = []
        for m in net.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)) and m.affine:
                self.params += [m.weight, m.bias]
        for p in self.params:
            p.requires_grad_(True)
        self.opt = torch.optim.Adam(self.params, lr=lr) if self.params else None

    def step(self, net, X_tensor):
        import torch
        if self.opt is None:
            return
        self.buffer.append(X_tensor.detach()); self.buffer = self.buffer[-self.k:]
        net.eval()  # BN uses the (AdaBN-updated) running statistics; only affine params receive gradients
        xb = torch.cat(self.buffer, 0)
        with torch.enable_grad():
            logits = net(xb); p = torch.softmax(logits, -1)
            loss = -(p * torch.log(p.clamp_min(1e-9))).sum(-1).mean()
            self.opt.zero_grad(set_to_none=True); loss.backward(); self.opt.step()
        for p_ in self.params:
            p_.grad = None


class TTAShift:
    """Test-time augmentation: average class probabilities over circular time shifts of the window."""
    def __init__(self, shifts=(-12, 0, 12)):
        self.shifts = tuple(int(s) for s in shifts)


GATE_TRACE = []   # (n_seen, best participant, gate max, confidence) per window; evaluate.py dumps and clears it


class ParticipantMixture:
    """Unsupervised participant-expert mixture. `experts` = dict(participant -> (coef (3,D), intercept (3,))) of
    logistic heads on penultimate features; `means` = dict(participant -> (D,) training feature mean);
    `scale` = per-feature std (D,) used to standardise distances. Gate from the running session feature mean."""
    def __init__(self, experts, means, scale, warmup=16, lam=0.5, gated=False, beta=1.0):
        self.keys = sorted(experts); self.coef = np.stack([experts[k][0] for k in self.keys]); self.icpt = np.stack([experts[k][1] for k in self.keys])
        self.M = np.stack([means[k] for k in self.keys]) / scale; self.scale = scale; self.k = warmup; self.lam = lam; self.gated = gated; self.beta = beta
        d = ((self.M[:, None, :] - self.M[None, :, :]) ** 2).sum(-1); self.tau = float(np.median(d[np.triu_indices(len(self.keys), 1)])) if len(self.keys) > 1 else 1.0
        self.n = 0; self.sum = np.zeros(self.M.shape[1]); self.last_gate = None

    @staticmethod
    def _softmax(z):
        z = np.asarray(z, dtype=np.float64); z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)

    def update(self, feat):  # feat (1, D)
        self.n += 1; self.sum += np.asarray(feat[0], dtype=np.float64) / self.scale

    def apply(self, shared_logits, feat):
        m = self.sum / max(self.n, 1)
        d = ((self.M - m[None, :]) ** 2).sum(-1); g = self._softmax(-self.beta * d / max(self.tau, 1e-9))   # beta > 1 sharpens the gate (R6 round 2)
        w = self.n / (self.n + self.k); g = w * g + (1 - w) / len(self.keys); self.last_gate = g
        # confidence of the participant match: 0 = uniform gate (unknown participant), 1 = one participant certain
        P = len(self.keys); conf = float((g.max() - 1.0 / P) / (1.0 - 1.0 / P)) if P > 1 else 0.0
        lam = self.lam * conf if self.gated else self.lam                 # R6: scale the expert weight by the match confidence
        GATE_TRACE.append((self.n, self.keys[int(g.argmax())], round(float(g.max()), 4), round(conf, 4)))   # module-level: survives the per-session deepcopy
        f = np.asarray(feat, dtype=np.float64)                              # (1, D)
        expert_logits = np.einsum("pcd,bd->bpc", self.coef, f) + self.icpt[None]   # (1, P, 3)
        p_exp = (g[None, :, None] * self._softmax(expert_logits)).sum(1)   # (1, 3)
        p_shared = self._softmax(shared_logits)
        p = (1 - lam) * p_shared + lam * p_exp
        return np.log(np.maximum(p, 1e-9))


class SinkhornPrototypes:
    """Causal self-labelling with a balanced-class constraint over a buffer of recent windows, prototype EMA, and a
    nearest-prototype term added to the shared logits (see EXPERIMENT_LOG H1)."""
    def __init__(self, n_classes=3, warmup=16, beta=1.0, eps=0.1, iters=10, ema=0.9):
        self.nc, self.k, self.beta, self.eps, self.iters, self.ema = n_classes, warmup, beta, eps, iters, ema
        self.feats, self.probs = [], []; self.mu = None; self.scale = None; self.n = 0

    @staticmethod
    def _softmax(z):
        z = np.asarray(z, dtype=np.float64); z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)

    def _sinkhorn(self, P):
        """Balanced soft assignment: K = P^(1/eps) scaled so rows sum to 1 and columns to n/nc."""
        n = len(P); K = np.exp(np.log(np.maximum(P, 1e-12)) / self.eps); K = K / K.sum()
        r = np.ones(n) / n; c = np.ones(self.nc) / self.nc
        for _ in range(self.iters):
            K = K * (r / np.maximum(K.sum(1), 1e-12))[:, None]
            K = K * (c / np.maximum(K.sum(0), 1e-12))[None, :]
        return K / np.maximum(K.sum(1, keepdims=True), 1e-12)

    def update(self, feat, logits):
        f = np.asarray(feat[0], dtype=np.float64); p = self._softmax(logits)[0]
        self.feats.append(f); self.probs.append(p); self.feats = self.feats[-self.k:]; self.probs = self.probs[-self.k:]; self.n += 1
        F = np.stack(self.feats); P = np.stack(self.probs)
        if len(F) < 3:
            return
        self.scale = F.std(0) + 1e-6 if self.scale is None else 0.9 * self.scale + 0.1 * (F.std(0) + 1e-6)
        Q = self._sinkhorn(P)                                    # (n, nc)
        Fs = F / self.scale
        mu = (Q.T @ Fs) / np.maximum(Q.sum(0)[:, None], 1e-9)    # (nc, D)
        self.mu = mu if self.mu is None else self.ema * self.mu + (1 - self.ema) * mu

    def apply(self, logits, feat):
        if self.mu is None:
            return np.asarray(logits, dtype=np.float64)
        f = np.asarray(feat, dtype=np.float64) / self.scale
        d = ((f[:, None, :] - self.mu[None, :, :]) ** 2).sum(-1)      # (1, nc)
        dm = ((self.mu[:, None, :] - self.mu[None, :, :]) ** 2).sum(-1); tau = max(float(dm[np.triu_indices(self.nc, 1)].mean()), 1e-6)
        proto = np.log(self._softmax(-d / tau))
        w = self.n / (self.n + self.k)
        return np.log(self._softmax(logits)) + w * self.beta * proto


class SinkhornHeadTuning:
    """Balanced pseudo-label self-training of the classifier head only: one Adam step per window on `final_layer`
    with soft targets Q from Sinkhorn over the causal buffer (balanced marginals forbid the collapse that plain
    entropy minimisation produced). All other parameters frozen; AdaBN statistics unaffected."""
    def __init__(self, net, warmup=32, lr=1e-3, eps=0.1, iters=10, n_classes=3, bias_only=False):
        import torch
        self.k, self.eps, self.iters, self.nc = warmup, eps, iters, n_classes
        head = net.final_layer
        self.params = [p for n, p in head.named_parameters() if (not bias_only) or n.endswith("bias")]
        for p in self.params:
            p.requires_grad_(True)
        self.opt = torch.optim.Adam(self.params, lr=lr); self.buffer = []; self.n = 0
        self.sk = SinkhornPrototypes(n_classes, warmup, 0.0, eps, iters)

    def step(self, net, X_tensor):
        import torch
        self.buffer.append(X_tensor.detach()); self.buffer = self.buffer[-self.k:]; self.n += 1
        if len(self.buffer) < 8:
            return
        net.eval(); xb = torch.cat(self.buffer, 0)
        with torch.no_grad():
            P = torch.softmax(net(xb).float(), -1).cpu().numpy()
        Q = torch.as_tensor(self.sk._sinkhorn(P), dtype=torch.float32, device=X_tensor.device)
        with torch.enable_grad():
            logits = net(xb); loss = -(Q * torch.log_softmax(logits, -1)).sum(-1).mean()
            self.opt.zero_grad(set_to_none=True); loss.backward(); self.opt.step()
        for p in self.params:
            p.grad = None


class ParticipantBNInit:
    """After the first k windows of a session, re-initialise the BatchNorm running statistics from the training
    participant(s) whose signal signature (mean channel covariance after the front-end) is closest to the session's
    (soft weights softmax(-d^2/tau)); AdaBN keeps adapting from there. `bank` = dict(participant -> dict(sig=(C,C),
    bn={layer_name: (mean, var)})). Identity is never an input: only the session's own signal is used."""
    def __init__(self, net, bank, warmup=16, tau=None):
        import torch
        self.k = warmup; self.n = 0; self.sum = None; self.done = False
        self.keys = sorted(bank); self.sigs = np.stack([bank[p]["sig"] for p in self.keys]); self.bn = [bank[p]["bn"] for p in self.keys]
        d = ((self.sigs[:, None] - self.sigs[None, :]) ** 2).sum((-1, -2)); self.tau = tau or float(np.median(d[np.triu_indices(len(self.keys), 1)])) if len(self.keys) > 1 else 1.0
        self.layers = {n: m for n, m in net.named_modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)) and m.track_running_stats}
        self.last_weights = None

    def update(self, Xf, adabn=None):
        x = np.asarray(Xf[0], dtype=np.float64); C = x @ x.T / x.shape[1]
        self.sum = C if self.sum is None else self.sum + C; self.n += 1
        if self.done or self.n < self.k:
            return
        import torch
        sig = self.sum / self.n; d = ((self.sigs - sig[None]) ** 2).sum((-1, -2)); w = np.exp(-(d - d.min()) / max(self.tau, 1e-9)); w = w / w.sum(); self.last_weights = w
        for name, m in self.layers.items():
            mean = sum(float(wi) * self.bn[i][name][0] for i, wi in enumerate(w)); var = sum(float(wi) * self.bn[i][name][1] for i, wi in enumerate(w))
            if adabn is not None:
                # replace AdaBN's *training* anchor with the participant prior; its running sums keep accumulating
                for L in adabn.layers:
                    if L["module"] is m:
                        L["train_mean"] = mean.clone(); L["train_var"] = var.clone()
            else:
                m.running_mean.copy_(mean); m.running_var.copy_(var)
        self.done = True


class LAMEBuffer:
    """Causal variant of LAME (Boudiaf et al. 2022, re-implemented from the paper): the current window's probabilities
    are refined jointly with the last k windows' stored probabilities using a kNN affinity in (standardised)
    feature space: z_i <- q_i * exp(sum_j w_ij z_j) / norm, iterated. Earlier windows' outputs are *not* revised
    (their predictions were already emitted); only the current row is used."""
    def __init__(self, warmup=32, knn=5, iters=10):
        self.k, self.knn, self.iters = warmup, int(knn), iters; self.feats, self.probs = [], []; self.n = 0; self.scale = None

    @staticmethod
    def _softmax(z):
        z = np.asarray(z, dtype=np.float64); z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)

    def apply(self, logits, feat):
        q = self._softmax(logits)[0]; f = np.asarray(feat[0], dtype=np.float64)
        self.feats.append(f); self.probs.append(q); self.feats = self.feats[-self.k:]; self.probs = self.probs[-self.k:]; self.n += 1
        F = np.stack(self.feats); Q = np.stack(self.probs); n = len(F)
        if n < max(4, self.knn + 1):
            return np.log(np.maximum(q, 1e-9))[None]
        sd = F.std(0) + 1e-6; Fs = F / sd
        d = ((Fs[:, None, :] - Fs[None, :, :]) ** 2).sum(-1); np.fill_diagonal(d, np.inf)
        W = np.zeros((n, n))
        kn = min(self.knn, n - 1)
        idx = np.argpartition(d, kn, axis=1)[:, :kn]
        for i in range(n):
            W[i, idx[i]] = 1.0
        W = np.maximum(W, W.T)                         # symmetric kNN graph
        Z = Q.copy()
        for _ in range(self.iters):
            Z = Q * np.exp(W @ Z); Z = Z / np.maximum(Z.sum(1, keepdims=True), 1e-12)
        w = self.n / (self.n + self.k)
        p = (1 - w) * q + w * Z[-1]
        return np.log(np.maximum(p, 1e-9))[None]


class IABN:
    """NOTE-style instance-aware correction of BatchNorm statistics: for the current window, where its own channel
    statistics deviate from the running (AdaBN) statistics by more than alpha standard errors, the running statistics
    are pulled toward the instance statistics for this forward pass only (soft, per channel)."""
    def __init__(self, net, warmup=16, alpha=4.0):
        import torch
        self.alpha = alpha; self.layers = []
        for m in net.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)) and m.track_running_stats:
                self.layers.append(dict(module=m, hook=None, saved=None))
                self.layers[-1]["hook"] = m.register_forward_pre_hook(self._make_hook(self.layers[-1]))
        self.active = False

    def _make_hook(self, L):
        def hook(module, inputs):
            if not self.active:
                return
            import torch
            x = inputs[0].detach(); dims = [d for d in range(x.ndim) if d != 1]
            n = x.numel() / x.shape[1]
            mu, var = x.mean(dim=dims), x.var(dim=dims, unbiased=False)
            rm, rv = module.running_mean, module.running_var
            se_mu = torch.sqrt(rv / n + 1e-8); se_var = rv * torch.sqrt(torch.tensor(2.0 / max(n - 1, 1), device=rv.device)) + 1e-8
            dm = (mu - rm); dv = (var - rv)
            corr_m = torch.sign(dm) * torch.clamp(dm.abs() - self.alpha * se_mu, min=0.0)
            corr_v = torch.sign(dv) * torch.clamp(dv.abs() - self.alpha * se_var, min=0.0)
            L["saved"] = (rm.clone(), rv.clone())
            rm.add_(corr_m); rv.copy_(torch.clamp(rv + corr_v, min=1e-6))
        return hook

    def restore(self):
        for L in self.layers:
            if L["saved"] is not None:
                L["module"].running_mean.copy_(L["saved"][0]); L["module"].running_var.copy_(L["saved"][1]); L["saved"] = None

    def detach(self):
        for L in self.layers:
            if L["hook"] is not None:
                L["hook"].remove(); L["hook"] = None


def parse(adapt: str):
    adapt = (adapt or "none").strip()
    if adapt in ("", "none"):
        return []
    ops = []
    for token in adapt.split("+"):
        name, _, rest = token.partition(":")
        k, _, extra = rest.partition("@")   # e.g. prior_balance:16@0.5 -> k=16, alpha=0.5
        ops.append((name.strip(), int(k) if k else 16, float(extra) if extra else None))
    return ops


def _invsqrt(C):
    w, v = np.linalg.eigh(C)
    return (v * (1.0 / np.sqrt(np.maximum(w, 1e-10)))) @ v.T


class InputEA:
    """Online Euclidean alignment on the (front-end-processed) window."""
    def __init__(self, n_chans, warmup=16):
        self.k = warmup; self.n = 0; self.sum = np.zeros((n_chans, n_chans)); self.W = None

    def update(self, X):  # X: (1, C, T)
        x = np.asarray(X[0], dtype=np.float64)
        C = (x @ x.T) / x.shape[1]
        self.n += 1; self.sum += C
        R = self.sum / self.n
        w = self.n / (self.n + self.k)
        trace = np.trace(R) / R.shape[0]
        R_shrunk = w * R + (1 - w) * trace * np.eye(R.shape[0])  # identity-like (scaled) reference until enough windows
        self.W = _invsqrt(R_shrunk / trace) if self.k >= 0 else _invsqrt(R)

    def apply(self, X):
        return np.einsum("ij,bjt->bit", self.W, np.asarray(X, dtype=np.float64)).astype(np.float32)


class FeatureRecenter:
    """Shift session features toward the training mean using the running session mean."""
    def __init__(self, train_mean, warmup=16):
        self.m_train = np.asarray(train_mean, dtype=np.float64); self.k = warmup; self.n = 0; self.sum = np.zeros_like(self.m_train)

    def update(self, f):  # f: (1, D)
        self.n += 1; self.sum += np.asarray(f[0], dtype=np.float64)

    def apply(self, f):
        w = self.n / (self.n + self.k)
        m_sess = self.sum / max(self.n, 1)
        return np.asarray(f, dtype=np.float64) - w * (m_sess - self.m_train)


class AdaBN:
    """Causal running BatchNorm statistics, shrunk toward the training statistics for the first windows."""
    def __init__(self, net, warmup=16):
        import torch
        self.k = warmup; self.layers = []; self.n = 0
        for m in net.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)) and m.track_running_stats:
                self.layers.append(dict(module=m, train_mean=m.running_mean.detach().clone(), train_var=m.running_var.detach().clone(),
                                        sum=torch.zeros_like(m.running_mean), sumsq=torch.zeros_like(m.running_var), hook=None))
        self._collect = False
        for L in self.layers:
            L["hook"] = L["module"].register_forward_pre_hook(self._make_hook(L))

    def _make_hook(self, L):
        def hook(module, inputs):
            if not self._collect:
                return
            x = inputs[0].detach()
            dims = [d for d in range(x.ndim) if d != 1]
            L["sum"] += x.mean(dim=dims); L["sumsq"] += (x * x).mean(dim=dims)
        return hook

    def update(self, net, X_tensor):
        """One forward pass in eval mode to collect pre-BN activations of this window, then refresh the stats."""
        import torch
        self._collect = True
        with torch.inference_mode():
            net(X_tensor)
        self._collect = False
        self.n += 1
        w = self.n / (self.n + self.k)
        for L in self.layers:
            mean = L["sum"] / self.n; var = (L["sumsq"] / self.n - mean * mean).clamp_min(1e-8)
            L["module"].running_mean.copy_(w * mean + (1 - w) * L["train_mean"])
            L["module"].running_var.copy_(w * var + (1 - w) * L["train_var"])

    def detach(self):
        for L in self.layers:
            if L["hook"] is not None:
                L["hook"].remove(); L["hook"] = None


class SATEM:
    """Label-free, causal estimation of the per-session low-rank channel transform of a SAT-trained network
    (track2_lcm.sat.SATWrapper): posterior-weighted EM with a class-balance prior. Every `every` windows after `warm`
    windows, from the buffer of the last `buffer` front-end-normalised windows (past + current):
      E-step: responsibilities γ_tc = p_T(c | x_t) under the current transform (detached);
      M-step: `steps` Adam steps on (U, V) minimising  −mean_t Σ_c γ_tc log p_T(c | x_t)  − λ · H(mean_t p_T(· | x_t))
              + l2 · (‖U‖² + ‖V‖²)   (balance prior as a marginal-entropy term; no hard pseudo-labels, no assignment).
    The network's weights are frozen; only the 2·C·r transform parameters move; warm-started from the previous estimate.
    detach() removes the transform (per-session reset)."""
    def __init__(self, net, every=16, lam=1.0, l2=0.1, steps=20, buffer=96, warm=32, lr=0.02, rank=None):
        import torch
        self.net = net; self.every = int(every); self.lam = float(lam); self.l2 = float(l2); self.steps = int(steps); self.buffer_n = int(buffer); self.warm = int(warm); self.lr = float(lr)
        self.active = hasattr(net, "set_test_transform"); self.buffer = []; self.n = 0; self.U = None; self.V = None; self.n_updates = 0
        if self.active:
            C = int(net.n_chans); r = int(rank or net.rank); dev = next(net.parameters()).device
            g = torch.Generator(device="cpu").manual_seed(0)
            self.U = torch.zeros(C, r, device=dev); self.V = (torch.randn(C, r, generator=g) / C ** 0.5).to(dev)

    def update(self, net, X_tensor):
        import torch
        if not self.active:
            return
        self.buffer.append(X_tensor.detach()); self.buffer = self.buffer[-self.buffer_n:]; self.n += 1
        if self.n < self.warm or (self.n - self.warm) % self.every != 0:
            return
        xb = torch.cat(self.buffer, 0); net.eval()
        U = self.U.clone().requires_grad_(True); V = self.V.clone().requires_grad_(True); opt = torch.optim.Adam([U, V], lr=self.lr)
        with torch.no_grad():
            gamma = torch.softmax(net(xb, U=U, V=V).float(), -1)                       # E-step (current transform)
        with torch.enable_grad():
            for _ in range(self.steps):
                logp = torch.log_softmax(net(xb, U=U, V=V).float(), -1); pm = logp.exp().mean(0)
                loss = -(gamma * logp).sum(-1).mean() - self.lam * (-(pm * torch.log(pm.clamp_min(1e-9))).sum()) + self.l2 * (U.pow(2).sum() + V.pow(2).sum())
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        self.U, self.V = U.detach(), V.detach(); net.set_test_transform(self.U, self.V); self.n_updates += 1

    def detach(self):
        if self.active:
            self.net.set_test_transform(None, None)
