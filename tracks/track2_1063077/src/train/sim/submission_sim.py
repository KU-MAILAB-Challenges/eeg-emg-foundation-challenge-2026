"""Track 02 submission (simulator / candidate template): the deliverable `submission/submission.py`
(ShallowFBCSPNet + FBCNet seed ensemble with causal, label-free within-session Euclidean alignment and BatchNorm
re-estimation) plus an optional per-window input transform stored in weights.pt as `pre`:
  keep_ch  : channel names kept (e.g. without frontal channels), resolved against meta["ch_names"]
             (legacy `keep_idx` = indices is still accepted)
  t_slice  : [a, b) sample range of the 480-sample window (e.g. pre-feedback 1-3 s = [0, 240])
  hp_hz    : high-pass cut-off applied inside each window (zero-phase Butterworth, order 4)
With `pre` absent, behaviour is identical to submission/submission.py. All state is reset per session.
"""
import copy
import numpy as np
import torch
import torch.nn.functional as F
from braindecode.models import ShallowFBCSPNet, FBCNet, EEGNet

from benchmark_utils.base_solver import CompetSolver


def _inv_sqrt(R, eps=1e-6):
    w, V = torch.linalg.eigh(R)
    w = torch.clamp(w, min=eps * w.max())
    return (V * (1.0 / torch.sqrt(w))) @ V.T


class WindowTransform:
    """Stateless per-window transform; the same code runs at training time (sim/common.py imports it)."""

    def __init__(self, pre=None, sfreq=120.0, ch_names=None):
        pre = pre or {}
        self.keep_idx = pre.get("keep_idx")
        if pre.get("keep_ch") is not None:
            missing = [c for c in pre["keep_ch"] if c not in (ch_names or [])]
            if missing: raise ValueError(f"channels not in the input montage: {missing}")
            self.keep_idx = [ch_names.index(c) for c in pre["keep_ch"]]
        self.t_slice = pre.get("t_slice")
        self.hp_hz = pre.get("hp_hz")
        self.sos = None
        if self.hp_hz:
            from scipy.signal import butter
            self.sos = butter(4, self.hp_hz, "highpass", fs=sfreq, output="sos")

    def numpy(self, X):                                        # (..., C, T) numpy
        if self.keep_idx is not None: X = X[..., self.keep_idx, :]
        if self.t_slice is not None: X = X[..., self.t_slice[0]:self.t_slice[1]]
        if self.sos is not None:
            from scipy.signal import sosfiltfilt
            X = sosfiltfilt(self.sos, X, axis=-1).astype(np.float32)
        return np.ascontiguousarray(X, dtype=np.float32)

    def torch(self, x):                                        # (C, T) tensor
        if self.keep_idx is None and self.t_slice is None and self.sos is None:
            return x
        return torch.as_tensor(self.numpy(x.detach().cpu().numpy()), device=x.device)


class StreamEnsemble:
    """Causal per-session adaptation + probability-averaged ensemble (state reset by ``reset_state``)."""

    def __init__(self, nets, R0, device, n0=8, chunk=16, bn_momentum=0.05, pre=None, sfreq=120.0, ch_names=None, adapt="ea_adabn"):
        self.device = device
        self.adapt = adapt                       # "ea_adabn" (submission) | "none" (baselines: plain per-window prediction)
        self.nets0 = [n.to(device).eval() for n in nets]
        self.R0 = torch.as_tensor(R0, dtype=torch.float32, device=device)
        self.n0, self.chunk, self.bn_momentum = n0, chunk, bn_momentum
        self.tf = WindowTransform(pre, sfreq, ch_names)
        self.reset_state()

    def reset_state(self):
        self.acc = self.R0 * self.n0
        self.t = 0
        self.buf = []
        self.nets = [copy.deepcopy(n) for n in self.nets0]
        for n in self.nets:
            n.eval()
            if self.adapt == "none": continue
            for m in n.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.momentum = self.bn_momentum
                    m.train()

    def predict_proba(self, X):
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        out = []
        with torch.no_grad():
            for x in X:
                x = self.tf.torch(x)
                if self.adapt == "none":
                    out.append(torch.stack([n(x[None])[-1].softmax(-1) for n in self.nets]).mean(0)); continue
                xc = x - x.mean(-1, keepdim=True)
                self.acc = self.acc + xc @ xc.T / x.shape[-1]
                self.t += 1
                R = self.acc / (self.n0 + self.t)
                self.buf.append(_inv_sqrt(R) @ x)
                self.buf = self.buf[-self.chunk:]
                xb = torch.stack(self.buf)
                out.append(torch.stack([n(xb)[-1].softmax(-1) for n in self.nets]).mean(0))
        return torch.stack(out)

    def predict(self, X):
        return self.predict_proba(X).argmax(-1)


def _build(kind, n_chans, n_times, n_classes, ch_names=None):
    if kind == "shallow":
        return ShallowFBCSPNet(n_chans=n_chans, n_outputs=n_classes, n_times=n_times)
    if kind == "eegnet":
        return EEGNet(n_chans=n_chans, n_outputs=n_classes, n_times=n_times)
    return FBCNet(n_chans=n_chans, n_outputs=n_classes, n_times=n_times, sfreq=120)


class Solver(CompetSolver):

    name = "ShallowFBC-EA-AdaBN-Ensemble-sim"
    requirements = ["pip::braindecode"]

    def load_model(self, meta):
        ck = torch.load(meta["submission_dir"] / "weights.pt", map_location="cpu", weights_only=False)
        pre = ck.get("pre") or {}
        tf = WindowTransform(pre, meta.get("sfreq", 120.0), list(meta.get("ch_names") or []))
        n_chans = len(tf.keep_idx) if tf.keep_idx is not None else meta["n_chans"]
        n_times = (pre["t_slice"][1] - pre["t_slice"][0]) if pre.get("t_slice") is not None else meta["n_times"]
        nets = []
        kept = [list(meta.get("ch_names") or [])[i] for i in tf.keep_idx] if tf.keep_idx is not None else list(meta.get("ch_names") or [])
        for kind, sd in ck["nets"]:
            n = _build(kind, n_chans, n_times, meta["n_classes"], kept)
            n.load_state_dict(sd, strict=True)
            nets.append(n)
        return StreamEnsemble(nets, ck["R0"], meta["device"], n0=ck.get("n0", 8), chunk=ck.get("chunk", 16),
                              bn_momentum=ck.get("bn_momentum", 0.05), pre=pre, sfreq=meta.get("sfreq", 120.0),
                              ch_names=list(meta.get("ch_names") or []), adapt=ck.get("adapt", "ea_adabn"))
