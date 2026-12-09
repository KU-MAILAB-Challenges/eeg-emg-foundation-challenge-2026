"""Deployable model wrapper: `predict(X)` on one (1, C, T) window + optional `reset_state()`.

Everything the submission will need lives here so it can be vendored into submission.py later: window-local
front-end, the network (braindecode) / classical / REVE-probe heads, and the hook points for label-free in-session
adaptation (Phase 3). No participant/session identity ever enters `predict`.
"""
from __future__ import annotations
import copy
import numpy as np

DEEP_MODELS = ("EEGNet", "FBCNet", "TCFormer", "CTNet", "ATCNet", "EEGConformer", "ShallowFBCSPNet", "Deep4Net", "EEGNeX", "REVEFT", "FBCNetSet", "TSMNet", "FBCNetRie", "FBCNetLF", "FBCNetSeq", "FBCNetSplit")
CLASSICAL_MODELS = ("TangentSpace", "FBTS")
FOUNDATION_MODELS = ("REVE", "CBraMod", "LaBraM")
FRONT_ENDS = ("none", "zscore_window", "scale_uv")


def front_end(X, kind: str):
    """Window-local transforms only. X: numpy (B, C, T) in microvolts."""
    X = np.asarray(X, dtype=np.float32)
    if kind == "none":
        return X
    if kind == "zscore_window":
        return ((X - X.mean(-1, keepdims=True)) / np.maximum(X.std(-1, keepdims=True), 1e-6)).astype(np.float32)
    if kind == "scale_uv":
        return (X / 50.0).astype(np.float32)  # typical EEG amplitude ~ tens of uV -> O(1)
    raise ValueError(f"unknown front_end {kind}")


class REVEClassifier:
    """Factory for a fine-tunable REVE: official-style input prep inside forward, mean-pooled linear head."""
    @staticmethod
    def build(n_chans, n_times, n_outputs=3, sfreq=120.0, ch_names=None):
        import torch, torch.nn as nn, torch.nn.functional as F
        from braindecode.models import REVE
        enc_n_times = max(round(n_times * 200 / sfreq), 1)
        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = REVE.from_pretrained("brain-bzh/reve-base", n_outputs=1, n_chans=n_chans, n_times=enc_n_times, sfreq=200, chs_info=None)
                names = [str(n).removeprefix("EEG ").split("-", 1)[0] for n in (ch_names or [])]
                if names:
                    self.encoder.default_pos = self.encoder.get_positions(names)
                self.enc_n_times = enc_n_times
                self.final_layer = nn.Linear(512, n_outputs)
            def forward(self, x):
                if x.shape[-1] != self.enc_n_times:
                    x = F.interpolate(x, size=self.enc_n_times, mode="linear", align_corners=False)
                mean = x.mean(dim=-1, keepdim=True); std = x.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
                x = ((x - mean) / std).clamp(-15.0, 15.0)
                out = self.encoder(x, return_features=True)
                f = out["features"] if isinstance(out, dict) else out
                if f.ndim == 4:
                    f = f.mean(dim=1)
                if f.ndim == 3:
                    f = f.mean(dim=1)
                return self.final_layer(f)
        return _Net()


class FBCNetSet:
    """FBCNet trunk + set-conditioned readout (Team Cogitat, BEETL 2021): the classifier sees [f ; relu(W_m m)] where
    m is the session's mean trunk feature. `m` is supplied through `set_stat` (training: per-session EMA with
    simulated partial availability; test: causal running mean, shrunk toward the stored global mean)."""
    @staticmethod
    def build(n_chans, n_times, n_outputs=3, sfreq=120.0, stat_dim=64, linear_stat=False, **fbc_kwargs):
        import torch, torch.nn as nn
        import braindecode.models as bd
        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.trunk = bd.FBCNet(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq, **fbc_kwargs)
                feat_dim = self.trunk.final_layer.in_features
                self.trunk.final_layer = nn.Identity()
                self.stat_proj = nn.Linear(feat_dim, stat_dim) if linear_stat else nn.Sequential(nn.Linear(feat_dim, stat_dim), nn.ReLU())
                self.final_layer = nn.Linear(feat_dim + stat_dim, n_outputs)
                self.register_buffer("global_stat", torch.zeros(feat_dim))
                self._stat = None
            def features(self, x):
                return self.trunk(x)
            def set_stat(self, stat):
                self._stat = None if stat is None else torch.as_tensor(stat, dtype=torch.float32, device=self.global_stat.device)
            def head(self, f, stat=None):
                if stat is None:
                    stat = self._stat if self._stat is not None else self.global_stat
                if stat.ndim == 1:
                    stat = stat[None].expand(f.shape[0], -1)
                return self.final_layer(torch.cat([f, self.stat_proj(stat)], dim=1))
            def forward(self, x):
                return self.head(self.features(x))
        return _Net()


def build_net(name: str, n_chans: int, n_times: int, n_outputs: int = 3, sfreq: float = 120.0, model_kwargs=None):
    import braindecode.models as bd
    if name not in DEEP_MODELS:
        raise ValueError(name)
    model_kwargs = dict(model_kwargs or {}); sat = model_kwargs.pop("sat", None)   # SAT wrapper config (track2_lcm.sat), never passed to the net
    if name == "FBCNetSet":
        return FBCNetSet.build(n_chans, n_times, n_outputs, sfreq, **(model_kwargs or {}))
    if name == "FBCNetRie":
        from .hybrid import FBCNetRie
        return FBCNetRie(n_chans=n_chans, n_times=n_times, n_outputs=n_outputs, sfreq=sfreq, **(model_kwargs or {}))
    if name == "FBCNetLF":
        from .lfbranch import FBCNetLF
        return FBCNetLF(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq, **model_kwargs)
    if name == "FBCNetSplit":
        from .lfbranch import FBCNetSplit
        return FBCNetSplit(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq, **model_kwargs)
    if name == "FBCNetSeq":
        from .lfbranch import FBCNetSeq
        return FBCNetSeq(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq, **model_kwargs)
    if name == "TSMNet":
        from .spdnet import TSMNetLite
        return TSMNetLite(n_chans=n_chans, n_times=n_times, n_outputs=n_outputs, **(model_kwargs or {}))
    if name == "REVEFT":
        return REVEClassifier.build(n_chans, n_times, n_outputs, sfreq, (model_kwargs or {}).get("ch_names"))
    cls = getattr(bd, name)
    kw = dict(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times)
    import inspect
    if "sfreq" in inspect.signature(cls).parameters:
        kw["sfreq"] = sfreq
    kw.update(model_kwargs or {})
    net = cls(**kw)
    if sat:
        from .sat import SATWrapper
        net = SATWrapper(net, n_chans, rank=int(sat.get("rank", 2)), sessions=sat.get("sessions", []), si_prob=float(sat.get("si_prob", 0.5)))
    return net


class StreamModel:
    """Holds a fitted predictor; `predict` accepts torch or numpy (B, C, T); returns numpy (B,) class ints."""

    def __init__(self, kind: str, name: str, front: str = "zscore_window", device: str = "cpu", n_chans: int = 41, n_times: int = 480,
                 sfreq: float = 120.0, ch_names=None, adapt: str = "none", channel_subset=None, model_kwargs=None, n_classes: int = 3):
        self.kind, self.name, self.front, self.device = kind, name, front, device
        self.n_classes = int(n_classes)
        self.model_kwargs = dict(model_kwargs or {})
        self.channel_subset = list(channel_subset) if channel_subset else None   # names kept from the 41-ch input
        self._subset_idx = None
        self.n_chans, self.n_times, self.sfreq, self.ch_names = n_chans, n_times, sfreq, list(ch_names) if ch_names is not None else None
        self.adapt = adapt
        self.net = None        # deep
        self.head = None       # classical / probe
        self.cov = None; self.ts = None
        self.encoder = None    # REVE
        self.train_feature_mean = None
        self.participant_experts = None
        self.participant_bn = None
        self._ops = {}
        self.reset_state()

    # ---- state ------------------------------------------------------------------
    def reset_state(self):
        from . import adaptation as A
        old = getattr(self, "_ops", None)
        if old:
            for op in old.values():
                if hasattr(op, "detach"):
                    op.detach()
        self.state = dict(n_seen=0)
        self._ops = {}
        if self.net is not None and hasattr(self.net, "set_test_transform"):
            self.net.set_test_transform(None, None)     # per-session reset of any label-free SAT transform (also after deepcopy)
        for name, k, extra in A.parse(getattr(self, "adapt", "none")):
            if name == "prior_balance":
                self._ops[name] = A.PriorBalance(self.n_classes, k, 1.0 if extra is None else extra)
            elif name == "input_ea":
                self._ops[name] = A.InputEA(self.n_chans, k)
            elif name == "feature_rc":
                if getattr(self, "train_feature_mean", None) is None:
                    raise ValueError("feature_rc needs train_feature_mean (stored at training time)")
                self._ops[name] = A.FeatureRecenter(self.train_feature_mean, k)
            elif name == "adabn":
                if self.net is None:
                    continue   # net not built yet (construction / loading); operators are rebuilt by the next reset_state()
                self._ops[name] = A.AdaBN(self.net, k)
            elif name == "tent":
                if self.net is None:
                    continue
                self._ops[name] = A.Tent(self.net, k, 1e-3 if extra is None else extra)
            elif name in ("satem", "satemw", "satems"):      # label-free SAT transform EM: k = re-estimation interval, @extra = balance weight λ; l2 by name (w 0.01 / default 0.1 / s 1.0)
                if self.net is None:
                    continue
                self._ops["satem"] = A.SATEM(self.net, k, 1.0 if extra is None else extra, l2={"satemw": 0.01, "satem": 0.1, "satems": 1.0}[name])
            elif name == "tta":
                self._ops[name] = A.TTAShift((-k, 0, k))
            elif name == "setstat":
                self._ops[name] = dict(k=k, n=0, sum=None)
            elif name == "spdbn":
                if self.net is None or not hasattr(self.net, "reset_adaptation"):
                    continue
                self.net.prior_k = k; self.net.reset_adaptation(True); self._ops[name] = dict(k=k)
            elif name in ("lame", "lamepb"):
                self._ops[name] = A.LAMEBuffer(k, 5 if extra is None else int(extra))
            elif name == "iabn":
                if self.net is None:
                    continue
                self._ops[name] = A.IABN(self.net, k, 4.0 if extra is None else extra)
            elif name == "sinkhorn":
                self._ops[name] = A.SinkhornPrototypes(self.n_classes, k, 1.0 if extra is None else extra)
            elif name in ("skft", "skftb"):
                if self.net is None:
                    continue
                self._ops["skft"] = A.SinkhornHeadTuning(self.net, k, 1e-3 if extra is None else extra, n_classes=self.n_classes, bias_only=(name == "skftb"))
            elif name == "bninit":
                bank = getattr(self, "participant_bn", None)
                if not bank or self.net is None:
                    continue
                self._ops[name] = A.ParticipantBNInit(self.net, bank, k)
            elif name in ("moe", "moeg", "moegs"):
                ex = getattr(self, "participant_experts", None)
                if not ex:
                    continue   # experts are attached later by evaluate.py; the next reset_state() builds the operator
                if name == "moegs":   # sharpened, confidence-gated: extra = beta (gate temperature divisor), lambda = 1 (expert weight = confidence)
                    self._ops["moe"] = A.ParticipantMixture(ex["heads"], ex["means"], ex["scale"], k, 1.0, gated=True, beta=8.0 if extra is None else extra)
                else:
                    self._ops["moe"] = A.ParticipantMixture(ex["heads"], ex["means"], ex["scale"], k, 0.5 if extra is None else extra, gated=(name == "moeg"))
            else:
                raise ValueError(f"unknown adaptation {name}")

    # ---- helpers ------------------------------------------------------------------
    def _np(self, X):
        if hasattr(X, "detach"):
            X = X.detach().cpu().numpy()
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            X = X[None]
        if self.channel_subset:
            if self._subset_idx is None:
                self._subset_idx = [self.ch_names.index(c) for c in self.channel_subset]
            if X.shape[1] == len(self.ch_names):
                X = X[:, self._subset_idx]
            elif X.shape[1] != len(self.channel_subset):
                raise ValueError(f"expected {len(self.ch_names)} or {len(self.channel_subset)} channels, got {X.shape[1]}")
        return X

    def _logits_deep(self, X):
        import torch
        self.net.eval()
        with torch.inference_mode():
            t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
            return self.net(t).float().cpu().numpy()

    def penultimate(self, X_tensor):
        """Penultimate features (input of final_layer) and logits for a torch batch, eval mode, no grad."""
        import torch
        store = {}
        head = self.net.final_layer
        target = next((m for m in head if isinstance(m, torch.nn.Linear)), head) if isinstance(head, torch.nn.Sequential) else head
        h = target.register_forward_pre_hook(lambda mod, inp: store.__setitem__("f", inp[0].reshape(inp[0].shape[0], -1)))
        try:
            with torch.inference_mode():
                logits = self.net(X_tensor)
        finally:
            h.remove()
        return store["f"].float().cpu().numpy(), logits.float().cpu().numpy()

    def collect_bn_stats(self, X, batch=128):
        """BatchNorm statistics of the frozen network over windows X (training-side; per participant)."""
        import torch
        X = self._np(X); self.net.eval(); sums = {}; sq = {}; n = 0
        layers = {name: m for name, m in self.net.named_modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)) and m.track_running_stats}
        hooks = []
        for name, m in layers.items():
            def hook(mod, inp, name=name):
                x = inp[0].detach(); dims = [d for d in range(x.ndim) if d != 1]
                sums[name] = sums.get(name, 0) + x.mean(dim=dims) * x.shape[0]; sq[name] = sq.get(name, 0) + (x * x).mean(dim=dims) * x.shape[0]
            hooks.append(m.register_forward_pre_hook(hook))
        try:
            for i in range(0, len(X), batch):
                t = torch.as_tensor(front_end(X[i:i + batch], self.front), dtype=torch.float32, device=self.device)
                with torch.inference_mode():
                    self.net(t)
                n += len(t)
        finally:
            for h in hooks:
                h.remove()
        return {name: ((sums[name] / n).clone(), ((sq[name] / n) - (sums[name] / n) ** 2).clamp_min(1e-8).clone()) for name in layers}

    def signature(self, X, batch=256):
        X = self._np(X); C = 0; n = 0
        for i in range(0, len(X), batch):
            xf = front_end(X[i:i + batch], self.front).astype(np.float64); C = C + np.einsum("bct,bdt->cd", xf, xf) / xf.shape[-1]; n += len(xf)
        return C / n

    def deep_features(self, X, batch=128):
        """Penultimate features of raw windows (front-end applied; no adaptation) — training-side use."""
        import torch
        X = self._np(X); self.net.eval(); out = []
        for i in range(0, len(X), batch):
            t = torch.as_tensor(front_end(X[i:i + batch], self.front), dtype=torch.float32, device=self.device)
            out.append(self.penultimate(t)[0])
        return np.concatenate(out)

    def _feats_reve(self, X):
        import torch, torch.nn.functional as F
        t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        if t.shape[-1] != self.encoder_n_times:
            t = F.interpolate(t, size=self.encoder_n_times, mode="linear", align_corners=False)
        mean = t.mean(dim=-1, keepdim=True); std = t.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        t = ((t - mean) / std).clamp(-15.0, 15.0)
        with torch.inference_mode():
            out = self.encoder(t, return_features=True)
        f = out["features"] if isinstance(out, dict) else out
        if f.ndim == 4:
            f = f.mean(dim=1)
        if f.ndim == 3:
            f = f.mean(dim=1)
        return f.float().cpu().numpy()

    # ---- scores -------------------------------------------------------------------
    def scores(self, X):
        """Class scores (B, 3) for a batch, no adaptation state update."""
        X = self._np(X)
        if self.kind == "deep":
            return self._logits_deep(front_end(X, self.front))
        if self.kind == "classical":
            cov = self.cov.transform(front_end(X, self.front).astype(np.float64))
            f = self.ts.transform(cov)
            return self.head.decision_function(f)
        if self.kind == "foundation":
            f = self._feats_reve(X) if self.name == "REVE" else self._feats_fm(X)
            return self.head.decision_function(f)
        raise ValueError(self.kind)

    def features(self, X, batch=64):
        """Head-input features (tangent vectors / REVE embeddings) without adaptation; training-side use only."""
        X = self._np(X); out = []
        for i in range(0, len(X), batch):
            xb = X[i:i + batch]
            if self.kind == "classical":
                out.append(self.ts.transform(self.cov.transform(front_end(xb, self.front).astype(np.float64))))
            elif self.kind == "foundation":
                out.append(self._feats_reve(xb) if self.name == "REVE" else self._feats_fm(xb))
            else:
                raise ValueError("features() is defined for classical/foundation kinds")
        return np.concatenate(out)

    def predict(self, X):
        X = self._np(X)
        if self._ops:
            if len(X) != 1:
                raise ValueError("adaptation operators are defined for one window at a time (B=1)")
            s = self._adaptive_scores(X)
        else:
            s = self.scores(X)
        if getattr(self, "record_scores", False):   # evaluate.py --save-scores for single models (same trace as ensembles)
            from . import ensemble as _E
            _E.SCORE_TRACE.append(np.asarray(s, dtype=np.float64).reshape(-1))
        self.state["n_seen"] += len(X)
        return s.argmax(1).astype(int)

    def _adaptive_scores(self, X):
        """Causal: every operator is updated with the current window before it is scored."""
        import torch
        Xf = front_end(X, self.front)
        ea = self._ops.get("input_ea")
        if ea is not None:
            ea.update(Xf); Xf = ea.apply(Xf)
        if self.kind == "deep":
            ab = self._ops.get("adabn"); te = self._ops.get("tent"); tta = self._ops.get("tta")
            t = torch.as_tensor(Xf, dtype=torch.float32, device=self.device)
            self.net.eval()
            if "spdbn" in self._ops and hasattr(self.net, "observe"):
                self.net.observe(t)          # Riemannian-branch reference: exactly one causal update per window
            sem = self._ops.get("satem")
            if sem is not None:
                sem.update(self.net, t)          # transform re-estimated from past + current windows before BN statistics and scoring
            if ab is not None:
                ab.update(self.net, t)
            ss = self._ops.get("setstat")
            if ss is not None and hasattr(self.net, "set_stat"):
                with torch.inference_mode():
                    f = self.net.features(t).float()[0]
                ss["n"] += 1; ss["sum"] = f.clone() if ss["sum"] is None else ss["sum"] + f
                w = ss["n"] / (ss["n"] + ss["k"])
                self.net.set_stat(w * (ss["sum"] / ss["n"]) + (1 - w) * self.net.global_stat)
            bi = self._ops.get("bninit")
            if bi is not None:
                bi.update(Xf, ab)
            if te is not None:
                te.step(self.net, t)
            skft = self._ops.get("skft")
            if skft is not None:
                skft.step(self.net, t)
            moe = self._ops.get("moe")
            ia = self._ops.get("iabn")
            if ia is not None:
                ia.active = True
            try:
                with torch.inference_mode():
                    if tta is not None:
                        probs = [torch.softmax(self.net(torch.roll(t, sh, dims=-1)).float(), -1) for sh in tta.shifts]
                        logits = torch.log(torch.stack(probs).mean(0).clamp_min(1e-9)).cpu().numpy()
                    else:
                        logits = self.net(t).float().cpu().numpy()
                sk = self._ops.get("sinkhorn"); lm = self._ops.get("lame"); lmp = self._ops.get("lamepb")
                if moe is not None or sk is not None or lm is not None or lmp is not None:
                    feat, _ = self.penultimate(t)
            finally:
                if ia is not None:
                    ia.active = False; ia.restore()
            if lm is not None:
                logits = lm.apply(logits, feat)
            if moe is not None:
                moe.update(feat); logits = moe.apply(logits, feat)
            if sk is not None:
                sk.update(feat, logits); logits = sk.apply(logits, feat)
        else:
            if self.kind == "classical":
                f = self.ts.transform(self.cov.transform(Xf.astype(np.float64)))
            else:
                f = (self._feats_reve if self.name == "REVE" else self._feats_fm)(Xf if ea is not None else X)
            rc = self._ops.get("feature_rc")
            if rc is not None:
                rc.update(f); f = rc.apply(f)
            logits = self.head.decision_function(f)
        pb = self._ops.get("prior_balance")
        if pb is not None:
            pb.update(logits); logits = pb.apply(logits)
        lmp = self._ops.get("lamepb")
        if lmp is not None and self.kind == "deep":
            logits = lmp.apply(logits, feat)
        return logits

    # ---- fitting (not used at inference) -----------------------------------------
    def fit_classical(self, X, y, session_ids=None):
        from pyriemann.estimation import Covariances
        from pyriemann.tangentspace import TangentSpace
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        Xf = front_end(X, self.front).astype(np.float64)
        if self.name == "FBTS":
            # R9: filter-bank log-Euclidean tangent space, per-session centring of the training features (test side:
            # feature_rc), per-feature scaling, multinomial logistic regression.
            from .fbts import FBLogCov, Scale
            from sklearn.linear_model import LogisticRegression
            mk = dict(self.model_kwargs or {})
            self.cov = FBLogCov(sfreq=self.sfreq, bands=mk.get("bands"), order=int(mk.get("order", 4)), shrink=float(mk.get("shrink", 0.05)))
            F = self.cov.transform(Xf)
            if session_ids is not None:
                for sid in np.unique(session_ids):
                    m = session_ids == sid; F[m] = F[m] - F[m].mean(0, keepdims=True)
            self.ts = Scale().fit(F); Fs = self.ts.transform(F)
            self.head = LogisticRegression(max_iter=5000, C=float(mk.get("C", 0.2))).fit(Fs, y)
            self.train_feature_mean = np.zeros(Fs.shape[1]) if session_ids is not None else Fs.mean(0)
            return self
        self.cov = Covariances(estimator="lwf"); C = self.cov.fit_transform(Xf)
        self.ts = TangentSpace(metric="riemann").fit(C)
        F = self.ts.transform(C)
        self.head = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(F, y)
        self.train_feature_mean = F.mean(0)
        return self

    def build_encoder(self):
        """Frozen pretrained encoder for the foundation probes (REVE / CBraMod / LaBraM)."""
        if self.name == "REVE":
            return self.build_reve()
        import glob, torch
        from pathlib import Path as pathlib_Path
        from .contracts import ROOT
        self.encoder_n_times = max(round(self.n_times * 200 / self.sfreq), 1)   # all three expect 200 Hz
        if self.name == "CBraMod":
            from braindecode.models import CBraMod
            d = sorted(glob.glob(str(ROOT / "data/pretrained/CBraMod/*/")))[0]
            self.encoder = CBraMod.from_pretrained(d, return_encoder_output=True).to(self.device)
        elif self.name == "LaBraM":
            from braindecode.models import Labram
            d = sorted(glob.glob(str(ROOT / "data/pretrained/LaBraM/*/")))[0]
            from safetensors.torch import load_file
            self._labram_names = [str(n).upper() for n in self.ch_names]
            # the checkpoint is built for 3000 samples (15 patches); slice its temporal position embedding to our 4 patches
            enc = Labram(n_outputs=0, n_chans=self.n_chans, n_times=self.encoder_n_times, chs_info=[dict(ch_name=n) for n in self._labram_names])
            sd = load_file(str(pathlib_Path(d) / "model.safetensors")); own = enc.state_dict()
            sd = {k: (v[:, :own[k].shape[1], :] if (k in own and own[k].shape != v.shape and k.endswith("temporal_embedding")) else v) for k, v in sd.items()}
            missing, unexpected = enc.load_state_dict(sd, strict=False)
            if missing or unexpected:
                raise ValueError(f"LaBraM weights mismatch: missing={missing[:3]} unexpected={unexpected[:3]}")
            self.encoder = enc.to(self.device)
        else:
            raise ValueError(self.name)
        self.encoder.eval(); self.encoder.requires_grad_(False)
        return self

    def _feats_fm(self, X):
        """CBraMod/LaBraM features: resample to 200 Hz, µV -> 0.1 mV units (x0.01, the braindecode/LaBraM convention), mean-pool."""
        import torch, torch.nn.functional as F
        t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        if t.shape[-1] != self.encoder_n_times:
            t = F.interpolate(t, size=self.encoder_n_times, mode="linear", align_corners=False)
        t = t * 0.01
        with torch.inference_mode():
            if self.name == "LaBraM":
                f = self.encoder(t, ch_names=self._labram_names)
            else:
                f = self.encoder(t)
        if (self.model_kwargs or {}).get("pool") == "flat":
            if f.ndim == 4:
                f = f.mean(dim=2)              # (B, C, D): average patches, keep channels
            return f.reshape(f.shape[0], -1).float().cpu().numpy()
        while f.ndim > 2:
            f = f.mean(dim=1)
        return f.float().cpu().numpy()

    def build_reve(self):
        import torch
        from braindecode.models import REVE
        self.encoder_n_times = max(round(self.n_times * 200 / self.sfreq), 1)
        self.encoder = REVE.from_pretrained("brain-bzh/reve-base", n_outputs=1, n_chans=self.n_chans, n_times=self.encoder_n_times, sfreq=200, chs_info=None).to(self.device)
        names = [str(n).removeprefix("EEG ").split("-", 1)[0] for n in self.ch_names]
        known = self.encoder._position_bank.mapping
        unknown = [n for n in names if n not in known]
        if unknown:
            raise ValueError(f"REVE cannot locate channels {unknown}")
        self.encoder.default_pos = self.encoder.get_positions(names)
        self.encoder.eval(); self.encoder.requires_grad_(False)
        return self

    def fit_reve_head(self, X, y, batch=64):
        from sklearn.linear_model import RidgeClassifier
        enc = self._feats_reve if self.name == "REVE" else self._feats_fm
        feats = np.concatenate([enc(self._np(X[i:i + batch])) for i in range(0, len(X), batch)])
        self.head = RidgeClassifier().fit(feats, y)
        self.train_feature_mean = feats.mean(0)
        return self

    # ---- (de)serialisation ------------------------------------------------------------
    def export(self):
        """Portable dict: config + weights (CPU). The submission rebuilds the model from this."""
        import pickle
        cfg = dict(kind=self.kind, name=self.name, front=self.front, n_chans=self.n_chans, n_times=self.n_times, sfreq=self.sfreq, ch_names=self.ch_names, adapt=self.adapt, channel_subset=self.channel_subset, model_kwargs=self.model_kwargs, n_classes=self.n_classes,
                   train_feature_mean=None if getattr(self, "train_feature_mean", None) is None else np.asarray(self.train_feature_mean).tolist())
        if self.kind == "deep":
            return dict(config=cfg, state_dict={k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()})
        if self.kind == "classical":
            return dict(config=cfg, pickled=pickle.dumps(dict(cov=self.cov, ts=self.ts, head=self.head)))
        if self.kind == "foundation":
            return dict(config=cfg, pickled=pickle.dumps(dict(head=self.head)))

    @classmethod
    def load(cls, blob, device="cpu"):
        import pickle
        cfg = dict(blob["config"]); tfm = cfg.pop("train_feature_mean", None); adapt = cfg.pop("adapt", "none")
        m = cls(device=device, adapt="none", **cfg)   # operators are built below, once the weights/feature mean exist
        m.train_feature_mean = None if tfm is None else np.asarray(tfm); m.adapt = adapt
        if m.kind == "deep":
            mk = dict(m.model_kwargs); mk.setdefault("ch_names", m.ch_names) if m.name == "REVEFT" else None
            m.net = build_net(m.name, m.n_chans, m.n_times, m.n_classes, m.sfreq, mk)
            m.net.load_state_dict(blob["state_dict"], strict=True); m.net.to(device).eval()
        elif m.kind == "classical":
            d = pickle.loads(blob["pickled"]); m.cov, m.ts, m.head = d["cov"], d["ts"], d["head"]
        elif m.kind == "foundation":
            m.build_encoder(); m.head = pickle.loads(blob["pickled"])["head"]
        m.reset_state()   # operators that need the net are built now
        return m

    # braindecode nets use parametrized modules that refuse pickling; pickle them through their state_dict so the
    # leakage hash (pickle) and plain checkpointing both work. The REVE encoder is rebuilt from the HF cache.
    def __getstate__(self):
        state = {k: v for k, v in self.__dict__.items() if k not in ("net", "encoder", "_ops")}
        if self.net is not None:
            # numpy arrays pickle to deterministic bytes (torch tensors do not), which the leakage hash relies on
            state["_net_state"] = {k: v.detach().cpu().numpy().copy() for k, v in self.net.state_dict().items()}
        state["_had_encoder"] = self.encoder is not None
        return dict(sorted(state.items()))  # deterministic bytes for hashing

    def __setstate__(self, state):
        net_state = state.pop("_net_state", None); had_encoder = state.pop("_had_encoder", False)
        self.__dict__.update(state); self.net = None; self.encoder = None; self._ops = {}
        if net_state is not None:
            mk = dict(getattr(self, "model_kwargs", None) or {}); mk.setdefault("ch_names", self.ch_names) if self.name == "REVEFT" else None
            self.net = build_net(self.name, self.n_chans, self.n_times, getattr(self, "n_classes", 3), self.sfreq, mk)
            import torch
            self.net.load_state_dict({k: torch.as_tensor(v) for k, v in net_state.items()}, strict=True); self.net.to(self.device).eval()
        if had_encoder:
            self.build_encoder()

    def __deepcopy__(self, memo):
        # The encoder (REVE) is frozen and read-only: share it across stream copies to save memory; everything else
        # is deep-copied so no state crosses sessions.
        new = cls = self.__class__.__new__(self.__class__)
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            if k == "encoder":
                setattr(new, k, v)
            elif k == "_ops":
                continue
            else:
                setattr(new, k, copy.deepcopy(v, memo))
        new._ops = {}
        new.reset_state()  # fresh operators bound to the copied net
        return new
