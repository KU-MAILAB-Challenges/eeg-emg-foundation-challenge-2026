"""lcm path-signature vote members (branch G, docs/prereg/G_1117.md; bundle gsgtop4) — shipped as `lcm_sg.py` by scripts/build_k0g_package.py.

Four classical members, numpy only (no torch, no sklearn at inference), appended AFTER the LF6 members of lcm_lf.LFVote as VOTE-ONLY members
(kind "lf": no head, not in T3A / CProto / personal heads / identification), equal vote, total `vote` (0.5 -> 0.125 each). Per member and window
(the recipe of scripts/g_scan.py, the offline replay's members, reproduced operation by operation):
  1. causal Euclidean alignment of the delivered window with the running mean covariance of the session's windows so far (prior = the training
     mean covariance, weight 8 windows; jm's xform.fx_causal_ea arithmetic); shared by the four members (same prior);
  2. FFT band-pass (raised-cosine edges, 1 Hz), projection on the m whitened principal components of the training band signal, down-sampling
     (theta band: every 4th sample), a time channel linspace(0, 1) -> path of dimension m + 1;
  3. truncated path signature, levels 1..lev (Chen identity, cumulative sums), level-k terms scaled sign(s) |s|^(1/k);
  4. causal running standardisation of the features (running mean / variance of the session's windows so far with the training prior, weight 8),
     clip +-6;
  5. multinomial logistic regression (coefficients fitted offline on all public windows) -> softmax posterior, stored as float32 as the offline
     member dumps are.
State (EA sum, running sums, window count) lives on the member object, is copied by copy.deepcopy and cleared by reset_state(); nothing crosses
sessions. No labels, participant ids or metadata are used.
Config: lcm_sg_config.json {members: [{name, file, band, lo, hi, stride, lev, m}], vote, n0, clip}; weights lcm_sg_<i>.npz (W, mu0, sd0, coef,
intercept) + lcm_sg_prior.npz (R0), all plain arrays (np.load allow_pickle=False)."""
import json, types
from pathlib import Path
import numpy as np

_SG_LOG = None                                                               # check harness only: set to [] to record the (m, 3) posteriors per window


def _mask(n, lo, hi, tw=1.0, fs=120.0):
    f = np.fft.rfftfreq(n, 1 / fs); a = np.clip((f - (lo - tw / 2)) / tw, 0, 1); b = np.clip(((hi + tw / 2) - f) / tw, 0, 1)
    return np.sin(0.5 * np.pi * a) ** 2 * np.sin(0.5 * np.pi * b) ** 2


def bandpass(X, lo, hi):
    n = X.shape[-1]; return np.fft.irfft(np.fft.rfft(X, axis=-1) * _mask(n, lo, hi), n=n, axis=-1)


def signature(P, lev):
    """P (n, L, d) path -> levels 1..lev of the signature of its piecewise-linear interpolation (Chen; cumulative sums = sequential adds)."""
    n, L, d = P.shape; D = np.diff(P, axis=1)
    S1c = np.cumsum(D, 1); S1p = np.concatenate([np.zeros((n, 1, d)), S1c[:, :-1]], 1)
    inc2 = S1p[:, :, :, None] * D[:, :, None, :] + D[:, :, :, None] * D[:, :, None, :] / 2
    S2c = np.cumsum(inc2, 1); S1, S2 = S1c[:, -1], S2c[:, -1]; out = [S1, np.sign(S2) * np.sqrt(np.abs(S2))]
    if lev >= 3:
        S2p = np.concatenate([np.zeros((n, 1, d, d)), S2c[:, :-1]], 1); dd = D[:, :, :, None] * D[:, :, None, :]
        inc3 = S2p[:, :, :, :, None] * D[:, :, None, None, :] + S1p[:, :, :, None, None] * dd[:, :, None, :, :] / 2 + dd[:, :, :, :, None] * D[:, :, None, None, :] / 6
        S3 = np.cumsum(inc3, 1)[:, -1]; out.append(np.sign(S3) * np.cbrt(np.abs(S3)))
    return np.concatenate([o.reshape(n, -1) for o in out], 1)


def f_sg(Xb, W, stride, lev):
    """Xb (n, C, T) band-passed float64 -> (n, d) signature features of the time-augmented path of the m whitened components."""
    Y = np.einsum("dc,nct->ndt", W, Xb); Y = Y[..., ::stride]; L = Y.shape[-1]; tch = np.broadcast_to(np.linspace(0, 1, L), (len(Y), 1, L))
    return signature(np.moveaxis(np.concatenate([Y, tch], 1), 1, 2), lev)


def softmax_lr(Z, coef, intercept):
    """sklearn LogisticRegression.predict_proba (multinomial): decision = Z coef^T + intercept, row softmax."""
    S = Z @ coef.T + intercept; S = S - S.max(1, keepdims=True); np.exp(S, S); return S / S.sum(1, keepdims=True)


class SGMembers:
    """the path-signature members of one stream (one session at a time)."""
    def __init__(self, d, cfg):
        d = Path(d); self.cfg = cfg; self.n0 = int(cfg["n0"]); self.clip = float(cfg["clip"])
        with np.load(d / cfg["prior_file"], allow_pickle=False) as z: self.R0 = np.asarray(z["R0"], np.float64)
        self.m = []
        for e in cfg["members"]:
            with np.load(d / e["file"], allow_pickle=False) as z: a = {k: np.asarray(z[k]) for k in ("W", "mu0", "sd0", "coef", "intercept")}
            assert a["coef"].shape == (3, len(a["mu0"])) and a["W"].shape == (int(e["m"]), self.R0.shape[0]), (e["name"], a["coef"].shape, a["W"].shape)
            self.m.append(dict(e, **{k: v.astype(np.float64) for k, v in a.items()}))
        self.reset_state()

    def reset_state(self):
        self.t = 0; self.acc = None                                               # causal EA: window count, covariance sum (with the prior)
        self.s1 = [np.zeros(len(e["mu0"])) for e in self.m]; self.s2 = [np.zeros(len(e["mu0"])) for e in self.m]   # running standardisation sums

    def _ea(self, x):
        """xform.fx_causal_ea for the newest window: x (C, T) float64 -> aligned window, float32 (as the offline aligned test windows)."""
        if self.acc is None: self.acc = self.R0 * self.n0
        xc = x - x.mean(-1, keepdims=True); self.acc = self.acc + xc @ xc.T / x.shape[-1]
        w, V = np.linalg.eigh(self.acc / (self.n0 + self.t + 1)); w = np.clip(w, 1e-10 * w.max(), None)
        return ((V / np.sqrt(w)) @ V.T @ x).astype(np.float32)

    def step(self, x):
        """x (C, T) float32 raw window -> (members, 3) posteriors (float32 values, float64 array)."""
        xa = self._ea(np.asarray(x, dtype=np.float32).astype(np.float64)); self.t += 1
        X = np.asarray(xa[None], dtype=np.float64); bp = {}; out = []
        for j, e in enumerate(self.m):
            key = (float(e["lo"]), float(e["hi"]))
            if key not in bp: bp[key] = bandpass(X, *key)
            f = f_sg(bp[key], e["W"], int(e["stride"]), int(e["lev"]))[0]
            self.s1[j] = self.s1[j] + f; self.s2[j] = self.s2[j] + f ** 2; n = self.t; n0 = float(self.n0)
            mu = (n0 * e["mu0"] + self.s1[j]) / (n0 + n); v2 = (n0 * (e["sd0"] ** 2 + e["mu0"] ** 2) + self.s2[j]) / (n0 + n) - mu ** 2
            z = np.clip((f - mu) / np.sqrt(np.clip(v2, 1e-12, None)), -self.clip, self.clip)
            out.append(softmax_lr(z[None], e["coef"], e["intercept"])[0])
        return np.stack(out).astype(np.float32).astype(np.float64)


def _lf_sg(self):
    """LFVote._lf + the path-signature posteriors of the same window (appended after LF6)."""
    import lcm_lf
    x = self._x; P = lcm_lf.LFVote._lf(self)                                  # LF6 (consumes self._x)
    G = self.sg.step(x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x))
    if _SG_LOG is not None: _SG_LOG.append(G.copy())
    return np.concatenate([P, G], 0)


def _reset_sg(self):
    import lcm_lf
    lcm_lf.LFVote.reset_state(self); self.sg.reset_state()


def wrap(m, d, meta):
    """m = lcm_lf.wrap(...) (LFVote with LF6, bundle votes applied). Appends the members to the LF-extended member table (weights, T3A mask,
    kinds) and rebuilds jm's adapter from its own operator list on the extended table, as LFVote does for LF6. vote 0 -> weights 0."""
    import lcm_lf, tta_core as T
    cfg = json.loads((Path(d) / "lcm_sg_config.json").read_text()); n = len(cfg["members"])
    if not n: return m
    assert isinstance(m, lcm_lf.LFVote), type(m)
    fs = m.fs; info = dict(fs.info)
    info["w"] = np.concatenate([np.asarray(info["w"], dtype=np.float64), np.full(n, float(cfg["vote"]) / n)])
    info["mask"] = np.concatenate([np.asarray(info["mask"], dtype=bool), np.zeros(n, bool)])
    info["kinds"] = np.concatenate([np.asarray(info["kinds"]).astype(str), np.array(["lf"] * n)])
    front = fs.adapter
    while not isinstance(front, lcm_lf._LFFront): front = front.ad
    ad = front.ad; assert isinstance(ad, T.Adapter) and all(T.OPS[type(o).__name__] is type(o) for o in ad.ops), type(ad)
    front.ad = T.Adapter(info, [(type(o).__name__, dict(o.kw)) for o in ad.ops]); fs.info = info
    m.sg = SGMembers(d, cfg); m.sg_vote = float(cfg["vote"])
    m._lf = types.MethodType(_lf_sg, m); m.reset_state = types.MethodType(_reset_sg, m)
    m.reset_state(); return m
