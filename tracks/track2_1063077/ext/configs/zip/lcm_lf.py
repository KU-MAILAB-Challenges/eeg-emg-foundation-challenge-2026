"""lcm LF members (FBCNetLF, MemberLag with lagged AdaBN: code cut verbatim from submissions/sealed_a7/lcm_lf.py) + LFVote: the LF posteriors appended
as vote-only members in front of the adapter of jm's stream (scripts/build_board_b1_recipe.py)."""
import copy, json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _bandpass_fir(lo, hi, fs, n_taps=121):
    t = np.arange(n_taps) - (n_taps - 1) / 2; w = np.hamming(n_taps)
    def sinc_lp(fc): h = 2 * fc / fs * np.sinc(2 * fc / fs * t); return h
    h = sinc_lp(hi) - sinc_lp(lo); h = h * w; h = h / np.abs(np.fft.rfft(h, 4096)).max()
    return torch.as_tensor(h, dtype=torch.float32)


class FBCNetLF(nn.Module):
    def __init__(self, n_chans=41, n_outputs=3, n_times=480, sfreq=120.0, n_spat=8, n_temp=16, lf_lo=0.5, lf_hi=7.0, pool=8, signed=True, drop=0.25, fbcnet_kwargs=None, fusion="concat", lf_weight=0.3, lf_channels=None):
        """fusion: 'concat' (one head on [FBCNet, LF] features) or 'late' (separate heads; logits = (1-w) FBCNet + w LF, w = lf_weight);
        lf_channels: optional list of channel indices the LF branch sees (e.g. the frontal channels), default all."""
        super().__init__()
        from braindecode.models import FBCNet
        self.fusion, self.lf_weight = fusion, float(lf_weight); self.register_buffer("lf_idx", torch.as_tensor(list(lf_channels) if lf_channels is not None else list(range(n_chans)), dtype=torch.long))
        self.fbc = FBCNet(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq, **(fbcnet_kwargs or {}))
        self.n_fbc = self.fbc.final_layer.in_features; self.fbc.final_layer = nn.Identity()
        self.register_buffer("fir", _bandpass_fir(lf_lo, lf_hi, sfreq).view(1, 1, -1)); self.signed = signed; self.pool = pool
        self.spatial = nn.Conv1d(len(self.lf_idx), n_spat, 1, bias=False); self.bn0 = nn.BatchNorm1d(n_spat)
        self.temporal = nn.Sequential(nn.Conv1d(n_spat, n_temp, 9, padding=4), nn.BatchNorm1d(n_temp), nn.ELU(), nn.Conv1d(n_temp, n_temp, 9, padding=4), nn.BatchNorm1d(n_temp), nn.ELU())
        self.n_seg = 8; self.drop = nn.Dropout(drop); self.n_lf = n_temp * self.n_seg
        if fusion == "late":
            self.final_layer = nn.Linear(self.n_fbc, n_outputs); self.lf_head = nn.Linear(self.n_lf, n_outputs)
        else:
            self.final_layer = nn.Linear(self.n_fbc + self.n_lf, n_outputs)

    def lf_features(self, x):
        x = x[:, self.lf_idx]; B, C, T = x.shape; pad = self.fir.shape[-1] // 2
        xf = F.conv1d(x.reshape(B * C, 1, T), self.fir, padding=pad).reshape(B, C, T)          # 0.5–7 Hz, zero-phase-like (symmetric FIR)
        z = self.bn0(self.spatial(xf)); z = F.avg_pool1d(z, self.pool)                             # (B, n_spat, T/8) at 15 Hz
        if not self.signed: z = z.abs()
        z = self.temporal(z); z = F.adaptive_avg_pool1d(z, self.n_seg)                             # (B, n_temp, 8 segments of 0.5 s)
        return z.flatten(1)

    def forward(self, x):
        f_fbc = self.fbc(x); f_lf = self.lf_features(x)
        if self.fusion == "late":
            return (1 - self.lf_weight) * self.final_layer(self.drop(f_fbc)) + self.lf_weight * self.lf_head(self.drop(f_lf))
        return self.final_layer(self.drop(torch.cat([f_fbc, f_lf], 1)))






def _np(X):
    return X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)


def front_end(X):
    X = np.asarray(X, dtype=np.float32)
    return ((X - X.mean(-1, keepdims=True)) / np.maximum(X.std(-1, keepdims=True), 1e-6)).astype(np.float32)


class AdaBN:
    """Causal running BatchNorm statistics, shrunk toward the training statistics with weight n/(n+k)."""
    def __init__(self, net, warmup=16):
        self.k = warmup; self.n = 0; self.layers = []; self._collect = False
        for m in net.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)) and m.track_running_stats:
                L = dict(module=m, train_mean=m.running_mean.detach().clone(), train_var=m.running_var.detach().clone(),
                         sum=torch.zeros_like(m.running_mean), sumsq=torch.zeros_like(m.running_var))
                L["hook"] = m.register_forward_pre_hook(self._make_hook(L)); self.layers.append(L)

    def _make_hook(self, L):
        def hook(module, inputs):
            if self._collect:
                x = inputs[0].detach(); dims = [d for d in range(x.ndim) if d != 1]
                L["sum"] += x.mean(dim=dims); L["sumsq"] += (x * x).mean(dim=dims)
        return hook

    def update(self, net, t):
        self._collect = True
        with torch.inference_mode():
            net(t)
        self._collect = False
        self.n += 1; w = self.n / (self.n + self.k)
        for L in self.layers:
            mean = L["sum"] / self.n; var = (L["sumsq"] / self.n - mean * mean).clamp_min(1e-8)
            L["module"].running_mean.copy_(w * mean + (1 - w) * L["train_mean"]); L["module"].running_var.copy_(w * var + (1 - w) * L["train_var"])

    def detach(self):
        for L in self.layers:
            if L.get("hook") is not None:
                L["hook"].remove(); L["hook"] = None


class Member:
    def __init__(self, net, device, k_bn=16, shift=12):
        self.net = net.to(device).eval(); self.device = device; self.k_bn = k_bn; self.shifts = (-shift, 0, shift) if shift else (0,); self.ops = {}; self.reset_state()

    def reset_state(self):
        for op in self.ops.values():
            op.detach()
        self.ops = dict(adabn=AdaBN(self.net, self.k_bn))

    def __deepcopy__(self, memo):
        new = self.__class__.__new__(self.__class__); memo[id(self)] = new
        for k, v in self.__dict__.items():
            if k == "ops": continue
            setattr(new, k, copy.deepcopy(v, memo))
        new.ops = {}; new.reset_state(); return new

    def logits(self, Xf):
        t = torch.as_tensor(Xf, dtype=torch.float32, device=self.device); self.net.eval()
        self.ops["adabn"].update(self.net, t)
        with torch.inference_mode():
            probs = [torch.softmax(self.net(torch.roll(t, sh, dims=-1)).float(), -1) for sh in self.shifts]
            return torch.log(torch.stack(probs).mean(0).clamp_min(1e-9)).cpu().numpy()




class MemberLag(Member):
    """Iteration 12 (c): one forward per window — predict with the running statistics of windows 1..t-1 while the AdaBN hooks collect window t;
    then the same shrinkage update as AdaBN.update (n/(n+k) toward the training statistics). TTA off."""
    def logits(self, Xf):
        assert tuple(self.shifts) == (0,), "MemberLag requires TTA off"
        ad = self.ops["adabn"]; t = torch.as_tensor(Xf, dtype=torch.float32, device=self.device); self.net.eval(); ad._collect = True
        with torch.inference_mode():
            z = torch.softmax(self.net(t).float(), -1)
        ad._collect = False; ad.n += 1; w = ad.n / (ad.n + ad.k)
        for L in ad.layers:
            mean = L["sum"] / ad.n; var = (L["sumsq"] / ad.n - mean * mean).clamp_min(1e-8)
            L["module"].running_mean.copy_(w * mean + (1 - w) * L["train_mean"]); L["module"].running_var.copy_(w * var + (1 - w) * L["train_var"])
        return torch.log(z.clamp_min(1e-9)).cpu().numpy()




class _LFFront:
    """Front of jm's adapter (the place of final_lib._RouteAdapter): appends the LF posteriors of the newest window to the member posterior
    matrix P. Z (head features) and everything inside the adapter are jm's."""
    def __init__(self, stream, adapter): self.s, self.ad = stream, adapter
    def reset(self): self.ad.reset()
    def step(self, P, Z): return self.ad.step(np.concatenate([np.asarray(P, dtype=np.float64), self.s._lf()], 0), Z)


class LFVote:
    """jm's stream, unchanged (its own predict: raw-window bookkeeping, alignment buffers / buffer selection, member forwards, head features) + our
    LF members as VOTE-ONLY members: kind "lf", no head (not in W0 -> no T3A / CProto / personal head), weight w_lf / n each appended to jm's
    weights (jm's votes are not rescaled). The adapter is rebuilt from jm's own operator list on the extended member table."""
    def __init__(self, fs, members, w_lf):
        import tta_core as T
        n = len(members); info = dict(fs.info)
        info["w"] = np.concatenate([np.asarray(info["w"], dtype=np.float64), np.full(n, float(w_lf) / n)])
        info["mask"] = np.concatenate([np.asarray(info["mask"], dtype=bool), np.zeros(n, bool)])
        info["kinds"] = np.concatenate([np.asarray(info["kinds"]).astype(str), np.array(["lf"] * n)])
        hold, ad = None, fs.adapter
        while not isinstance(ad, T.Adapter): hold, ad = ad, ad.ad               # a front such as final_lib._RouteAdapter (routed builds; not used by B1)
        assert all(T.OPS[type(o).__name__] is type(o) for o in ad.ops)
        new = _LFFront(self, T.Adapter(info, [(type(o).__name__, dict(o.kw)) for o in ad.ops]))
        if hold is None: fs.adapter = new
        else: hold.ad = new
        fs.info = info; self.fs, self.members0, self.w_lf, self._x = fs, members, float(w_lf), None; self.reset_state()

    def reset_state(self):
        self.fs.reset_state(); self.members = [copy.deepcopy(m) for m in self.members0]
        for m in self.members: m.reset_state()

    def _lf(self):
        x, self._x = self._x, None                                               # exactly one adapter step per delivered window
        Xf = front_end(x[None].detach().cpu().numpy())
        return np.stack([np.exp(m.logits(Xf))[0] for m in self.members]).astype(np.float64)

    @torch.no_grad()
    def predict(self, X):
        out = []
        for x0 in torch.as_tensor(X, dtype=torch.float32, device=self.fs.dev):
            self._x = x0; out.append(self.fs.predict(x0[None]))                  # jm's own predict for this window
        return torch.cat(out)


def wrap(fs, d, meta):
    cfg = json.loads((Path(d) / "lcm_lf_config.json").read_text()); members = []
    if not cfg["n_members"]: return fs                                           # LF switched off: jm's unrouted stream as it is (check 2a)
    for i in range(cfg["n_members"]):
        net = FBCNetLF(n_chans=meta["n_chans"], n_outputs=meta["n_classes"], n_times=meta["n_times"], sfreq=meta.get("sfreq", 120.0), lf_channels=cfg["lf_idx"], **cfg["lf_kw"])
        net.load_state_dict(torch.load(Path(d) / f"lcm_lf_{i}.pt", map_location="cpu"), strict=True); members.append(MemberLag(net, meta["device"], cfg["k_bn"], 0))
    return LFVote(fs, members, cfg["w_lf"])



# ------------------------------------------------------------------------------------------------ relabel gate (scripts/build_r5a2_lf6_rlg_package.py)
import types as _types
_GATE_LOG = []                                                      # per delivered window: 1 = the session is on jm's (routed) pipeline, 0 = relabel / not yet


class _GateAdapter:
    """jm's adapter (as packaged) for sessions that jm's identity routing identifies; jm's relabel pipeline for the others. Per session both pipelines
    see every window until the routing first fires (window index >= T0 and posterior of the top training participant >= hi: tta_ops_ra.route, the
    condition of ExpertMix); from then on the session stays on jm's pipeline and the relabel pipeline is not stepped any more. Output before T0: jm's
    pipeline. mode "all" (diagnostic / timing only, not shipped): the relabel pipeline's output on every window."""
    def __init__(self, base, rl, T0, hi, mode):
        self.base, self.rl, self.T0, self.hi, self.mode = base, rl, int(T0), float(hi), mode; self.t = 0; self.routed = False

    def reset(self):
        self.base.reset(); self.rl.reset(); self.t = 0; self.routed = False

    def step(self, P, Z):
        import tta_ops_ra as RA
        t = self.t; self.t += 1; Eb = self.base.step(P, Z)
        if self.mode == "all":
            E = self.rl.step(P, Z); _GATE_LOG.append(0); return E
        if not self.routed and t >= self.T0 and "ident" in Z and RA.route(_types.SimpleNamespace(Z=Z), self.base.ops[0].info, self.T0, self.hi, t) >= 0: self.routed = True
        if self.routed: _GATE_LOG.append(1); return Eb
        Er = self.rl.step(P, Z); _GATE_LOG.append(0)
        return Eb if t < self.T0 else Er


def use_relabel_gate(model, cfg):
    import tta_core as T, xt3_ops  # noqa: F401  (xt3_ops: jm's file, registers PHead2)
    fs = model.fs if isinstance(model, LFVote) else model; holder, attr = fs, "adapter"; ad = fs.adapter
    while not isinstance(ad, T.Adapter): holder, attr, ad = ad, "ad", ad.ad
    spec = [(type(o).__name__, dict(o.kw)) for o in ad.ops]; assert [n for n, _ in spec] == ["T3A", "CProto", "PHead", "Ens", "SoftPrior", "ExpertMix"], spec
    rl = [(n, dict(kw)) for n, kw in spec]; rl[1][1]["lam"] = float(cfg["relabel"]["cproto_lam"])
    rl[2] = ("PHead2", {**rl[2][1], "relabel": dict(beta=float(cfg["relabel"]["beta"]), rounds=int(cfg["relabel"]["rounds"]))})
    em = dict(spec[5][1]); info = ad.ops[0].info
    setattr(holder, attr, _GateAdapter(ad, T.Adapter(info, rl), em["T0"], em["hi"], cfg["relabel_gate"]))
    print("[lcm] relabel gate: %s (relabel %s, CProto lam %s; T0 %s, hi %s)" % (cfg["relabel_gate"], cfg["relabel"], cfg["relabel"]["cproto_lam"], em["T0"], em["hi"]), file=sys.stderr, flush=True)
    fs.reset_state(); return model


_wrap_lf = wrap


def wrap(fs, d, meta):
    m = _wrap_lf(fs, d, meta); cfg = json.loads((Path(d) / "lcm_lf_config.json").read_text())
    if cfg.get("relabel_gate"):
        assert cfg["relabel_gate"] in ("unrouted", "all"), cfg["relabel_gate"]
        if isinstance(m, LFVote): m.reset_state()
        use_relabel_gate(m, cfg)
    return m



# ------------------------------------------------------------------------------------------------ P2 package additions (scripts/build_f2n_p2_package.py)
# (1) the relabel pipeline's personal-head operator is lcm_rlg_gpu.PHead2G (GPU form of xt3_ops.PHead2, same arithmetic, CPU fallback) when the
#     load-time self-test passes on the stream's CUDA device and config key relabel_gpu is true; otherwise jm's PHead2 exactly as in the F2n package;
# (2) config relabel_rounds (default 3 = F2n);  (3) config bundle_vote_factor (default 1.0 = F2n): multiplies the vote of the member groups E1, SP,
#     A1, C1 (member indices in config bundle_idx, checked against final_members.pt names at build time);  (4) config seed (default false). seed true
#     needs a seed-built member / route file and jm's R4 loader lines in final_lib.py (scripts/build_seed_packages.py steps 1-3; built for the seeded
#     packages by scripts/build_f2n_plus_package.py, and this ZIP by scripts/build_twin_packages.py, both with the relabel gate off);
#     the gate below already accepts jm's seeded personal head PHeadR (its routing keywords are dropped for the relabel pipeline, as P-G1a).
_P2_KEYS = ("relabel_gpu", "relabel_rounds", "bundle_vote_factor", "bundle_idx", "seed")


def use_relabel_gate(model, cfg):
    import tta_core as T, xt3_ops  # noqa: F401  (xt3_ops: jm's file, registers PHead2)
    fs = model.fs if isinstance(model, LFVote) else model; holder, attr = fs, "adapter"; ad = fs.adapter
    while not isinstance(ad, T.Adapter): holder, attr, ad = ad, "ad", ad.ad
    spec = [(type(o).__name__, dict(o.kw)) for o in ad.ops]
    assert [n for n, _ in spec] in (["T3A", "CProto", "PHead", "Ens", "SoftPrior", "ExpertMix"], ["T3A", "CProto", "PHeadR", "Ens", "SoftPrior", "ExpertMix"]), spec
    if bool(cfg.get("seed", False)) != (spec[2][0] == "PHeadR"):
        raise ValueError("lcm_lf_config seed = %s but the member pipeline has %s: a seed package needs the seed-built final_members.pt / final_route.pt and "
                         "jm's R4 loader lines in final_lib.py (scripts/build_seed_packages.py)" % (cfg.get("seed", False), spec[2][0]))
    rl = [(n, dict(kw)) for n, kw in spec]; rl[1][1]["lam"] = float(cfg["relabel"]["cproto_lam"])
    ph = {a: b for a, b in rl[2][1].items() if a not in ("T0", "hi", "c_seed", "every_seed", "vote", "stagger")}   # PHeadR -> the p1a PHead settings
    rounds = int(cfg.get("relabel_rounds", cfg["relabel"].get("rounds", 3)))
    gpu = bool(cfg.get("relabel_gpu", True))
    if gpu:
        import lcm_rlg_gpu as G
        gpu = G.enable(getattr(fs, "dev", "cpu"))
    rl[2] = ("PHead2G", {**ph, "relabel": dict(beta=float(cfg["relabel"]["beta"]), rounds=rounds), "gdev": str(fs.dev)}) if gpu else \
            ("PHead2", {**ph, "relabel": dict(beta=float(cfg["relabel"]["beta"]), rounds=rounds)})
    em = dict(spec[5][1]); info = ad.ops[0].info
    setattr(holder, attr, _GateAdapter(ad, T.Adapter(info, rl), em["T0"], em["hi"], cfg["relabel_gate"]))
    print("[lcm] relabel gate: %s (operator %s, beta %s, rounds %d, CProto lam %s; T0 %s, hi %s)" % (cfg["relabel_gate"], rl[2][0], cfg["relabel"]["beta"], rounds,
          cfg["relabel"]["cproto_lam"], em["T0"], em["hi"]), file=sys.stderr, flush=True)
    fs.reset_state(); return model


def _bundle_votes(m, cfg):
    """multiply the vote of the member groups in cfg["bundle_idx"] (E1, SP, A1, C1) by cfg["bundle_vote_factor"], in place in the weight vector that every
    adapter operator reads (info["w"] of the LF-extended stream; jm's main and relabel pipelines share it); factor 1.0 = no change."""
    f = float(cfg.get("bundle_vote_factor", 1.0))
    if f == 1.0: return m
    fs = m.fs if isinstance(m, LFVote) else m; w = fs.info["w"]; idx = sorted({int(i) for v in cfg["bundle_idx"].values() for i in v})
    w[idx] *= f; m.reset_state()
    print("[lcm] bundle vote factor %s on %d members (%s)" % (f, len(idx), ", ".join(sorted(cfg["bundle_idx"]))), file=sys.stderr, flush=True)
    return m


_wrap_rlg = wrap


def wrap(fs, d, meta):
    m = _wrap_rlg(fs, d, meta); cfg = json.loads((Path(d) / "lcm_lf_config.json").read_text())
    return _bundle_votes(m, cfg)


# ------------------------------------------------------------------------------------------------ WinPrior2 (code of scripts/build_wp2_package.py;
# installed by apply_winprior2 AFTER lcm_sg.wrap, called by submission.py; scripts/build_y_packages.py)
class _WP2Adapter:
    """WinPrior2 as the last operator on the final posterior of every window (arithmetic of track2_lcm rb_ops.WinPrior2): soft counts c = sum of the
    PRE-adjustment posteriors of the previous n = min(t, W - 1) windows of the session, slack a = W / 3,  E_k <- E_k ((n + 1) / 3 + a - c_k)^gamma / mean,
    renormalised. Causal, label-free, reset per session; the history holds the posteriors before this operator (no feedback). gamma 0 = off."""
    def __init__(self, inner, W, gamma):
        self.inner, self.W, self.gamma = inner, int(W), float(gamma); self.a = self.W / 3.0; self.hist = []

    def reset(self):
        self.inner.reset(); self.hist = []

    def step(self, P, Z):
        E = self.inner.step(P, Z); e0 = np.asarray(E, np.float64).copy(); n = min(len(self.hist), self.W - 1); out = E
        if self.gamma > 0 and n > 0:
            c = np.sum(self.hist[-n:], axis=0); cap = np.maximum((n + 1) / 3 + self.a - c, 1e-3)
            q = e0 * (cap / cap.mean()) ** self.gamma; out = q / q.sum()
        self.hist.append(e0)
        if len(self.hist) > self.W: del self.hist[0]
        return out


def use_winprior2(model, cfg):
    import tta_core as T
    fs = model.fs if isinstance(model, LFVote) else model; holder, attr, ad = fs, "adapter", fs.adapter
    stop = tuple(c for c in (T.Adapter, globals().get("_GateAdapter")) if c is not None)
    while not isinstance(ad, stop): holder, attr, ad = ad, "ad", ad.ad
    w = cfg["winprior2"]; setattr(holder, attr, _WP2Adapter(ad, w["W"], w["gamma"]))
    print("[lcm] WinPrior2 last operator: W %s, gamma %s (on %s)" % (w["W"], w["gamma"], type(ad).__name__), file=sys.stderr, flush=True)
    fs.reset_state(); return model


def apply_winprior2(m, d):
    """WinPrior2 as the last operator of the finished model (after lcm_sg.wrap); config winprior2 absent / null -> m unchanged."""
    cfg = json.loads((Path(d) / "lcm_lf_config.json").read_text())
    if cfg.get("winprior2"):
        m.reset_state(); use_winprior2(m, cfg); m.reset_state()
    return m
