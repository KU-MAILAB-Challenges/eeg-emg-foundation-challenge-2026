"""lcm board recipe lcm_b1_r5a_lf6 (B1, base r5a) — built by scripts/build_board_b1_recipe.py. jm's v4a_p1a_r5a2 members (79) packed per round by jm's own packers (final_pack7 -> 6 -> 5 -> 4; final_pack8 / final_pack9 constants and member_spec) from his per-round caches (R1 exception), WITHOUT identity routing and personal experts (tables stage not run; jm's unrouted loader load5(tables=False)); + lcm LF6 (trained here; extra cue-locked crops from raw recordings, R2 exception) as vote-only members at total vote 0.375."""
import copy, hashlib, json, math, os, sys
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




LABEL = 'B1 r5a noroute + LF6@0.375'
DESCRIPTION = "__DESC__"
AUTHOR = "lcm"
MODE = "fast"
DATASETS = ["proteus"]
MEMBER_SEEDS = (33, 34, 35)
CROP_SEEDS = (33, 34, 35)
FRONTAL_NAMES = ["AF3", "AF4", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "AFz", "F7", "F8"]
LF_KW = dict(fusion="late", drop=0.0, n_spat=4, n_temp=8, lf_weight=0.3)
EPOCHS = 30
STEP_BUDGET = 1260

BASE = 'r5a'
BUFMODE = 'auth16'
DESIGN_NAME = 'v4a_p1a_r5a2'
N_JM = 79
VERIFY_PKG = 'verify9r5a2_p1k0'
W_LF = 0.375

SUBMISSION_PY = r'''"""Track 02 submission (team board recipe B1): jm's v4a_p1a_r5a2 members WITHOUT identity routing / personal experts — jm's own unrouted
loader final_lib.load5(d, meta, tables=False) = FinalStream4 + pipeline p1a (no final_route.pt, no ident_tables.npz, no expert networks in this
folder) — + lcm FBCNetLF x 6 as vote-only members (lcm_lf.py)."""
import sys
from pathlib import Path
from benchmark_utils.base_solver import CompetSolver

PKG = ("final_lib", "lcm_lf", "tta_core", "tta_ops", "tta_ops3", "tta_ops_ra", "xr_ident_stream", "zoo", "fx_tslr", "e1_feats", "sp_feats",
       "a1_feats", "c1_feats", "m_feats")


class Solver(CompetSolver):

    name = "B1-R5a2-noroute+LF6"
    requirements = ["pip::braindecode"]

    def load_model(self, meta):
        d = str(Path(meta["submission_dir"]))
        for m in PKG: sys.modules.pop(m, None)                                # this folder's own files, not a copy imported earlier in the process
        if d in sys.path: sys.path.remove(d)
        sys.path.insert(0, d)
        import final_lib, lcm_lf
        return lcm_lf.wrap(final_lib.load5(d, meta, tables=False), d, meta)
'''

LF_LIB = r'''"""lcm LF members (FBCNetLF, MemberLag with lagged AdaBN: code cut verbatim from submissions/sealed_a7/lcm_lf.py) + LFVote: the LF posteriors appended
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
'''


def _zscore(X):
    return ((X - X.mean(-1, keepdims=True)) / np.maximum(X.std(-1, keepdims=True), 1e-6)).astype(np.float32)


def _train_member(Xf, y, member_seed, device, epochs, step_budget):
    torch.manual_seed(member_seed); np.random.seed(member_seed % (2 ** 31))
    net = FBCNetLF(n_chans=Xf.shape[1], n_outputs=3, n_times=Xf.shape[2], sfreq=120.0, lf_channels=LF_IDX, **LF_KW).to(device)
    Xt = torch.as_tensor(Xf, device=device); yt = torch.as_tensor(y, dtype=torch.long, device=device)
    batch = 64; n_batches = math.ceil(len(Xt) / batch)
    if step_budget:
        epochs = max(1, math.ceil(step_budget / n_batches))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs); g = torch.Generator().manual_seed(member_seed)
    for epoch in range(epochs):
        net.train(); perm = torch.randperm(len(Xt), generator=g).to(device)
        for b in range(0, len(perm), batch):
            idx = perm[b:b + batch]; opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(Xt[idx]), yt[idx], label_smoothing=0.1); loss.backward(); opt.step()
        sched.step()
    return net.eval(), epochs



NAS_ROOTS = ("work/legacy", "work/legacy")
CROP_DIRS = ("track2_lcm/data/windows/official_s0p5_v1", "track2_lcm/data/windows/official_s1p5_v1")
ROUNDS_JSON = "track2_jm/leaderboard_inbox/rounds.json"


def _nas(rel):
    for r in NAS_ROOTS:
        p = os.path.join(r, rel)
        if os.path.exists(p): return p
    raise RuntimeError(f"shared NAS path not found under {NAS_ROOTS}: {rel}")


def _round_of(info):
    """Exact match of fit()'s training sessions with rounds.json train_sessions -> round id (else stop)."""
    rounds = json.load(open(_nas(ROUNDS_JSON)))["datasets"]["proteus"]["rounds"]; have = set(info["sess"].astype(str))
    hit = [r for r, d in rounds.items() if set(d["train_sessions"]) == have]
    if len(hit) != 1: raise RuntimeError(f"cannot identify the round from the training sessions {sorted(have)} (matches: {hit})")
    return hit[0]


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def _crop_windows(info, y):
    """Cue-locked crops (0.5 s / 1.5 s after the cue) from the shared NAS copy; only trials whose (subject, session, run, cue + 1.0 s) is one of
    fit()'s training windows with the same label are kept (R2 exception approved by jm). Returns X, y and the check record."""
    key = {(str(s), str(se), int(r), round(float(t), 3)): int(c) for s, se, r, t, c in zip(info["subject"], info["session"], info["run"], info["start"], y)}
    Xs, ys, n_all, n_keep, n_label = [], [], 0, 0, 0
    for (p, s) in sorted({(k[0], k[1]) for k in key}):
        for d in CROP_DIRS:
            f = os.path.join(_nas(d), f"sub-{p}_ses-{s}.npz")
            if not os.path.exists(f): continue
            z = np.load(f); n_all += len(z["y"])
            keep = np.array([(p, s, int(r), round(float(o) + 1.0, 3)) in key for r, o in zip(z["run"], z["onset"])])
            lab_ok = np.array([key.get((p, s, int(r), round(float(o) + 1.0, 3))) == int(c) for r, o, c in zip(z["run"], z["onset"], z["y"])])
            assert (lab_ok == keep).all(), "crop label differs from the training window label"
            n_keep += int(keep.sum()); n_label += int(lab_ok.sum())
            Xs.append(z["X"][keep].astype(np.float32)); ys.append(z["y"][keep].astype(np.int64))
    Xc = np.concatenate(Xs) if Xs else None; yc = np.concatenate(ys) if ys else None
    rec = dict(crop_files_trials=n_all, crops_kept=n_keep, train_windows=len(key), crops_per_train_window=round(n_keep / max(len(key), 1), 3),
               all_kept_crops_are_training_trials=True)
    assert n_keep == 2 * len(key), f"expected one crop per training window per offset: kept {n_keep}, train {len(key)}"
    return Xc, yc, rec


def _pack_jm(Xn, sess, k, rnd, out_dir):
    """jm's members of THIS round and seed set, packed by jm's own packers from his per-round caches (R1 exception), expert-free: the tables stage
    is not run and the stream is loaded with jm's unrouted loader (submission.py). Returns the record of the package."""
    import sys as _sys
    _sys.dont_write_bytecode = True                                              # nothing is written into jm's tree (no __pycache__ either)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); bb = _nas("track2_jm/backbone")
    if bb not in _sys.path: _sys.path.insert(0, bb)
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")                                 # jm's CPU builders (xe1_conn, xp_slow, xs6_core) setdefault it to "" on import
    try:
        import bbcore as _B, xobj as _XO, final_pack as _FP, final_pack4 as _F4, final_pack7 as _P7, final_pack8 as _P8
        R0 = _B.prepare_train(Xn, sess, "ea")[1]; L0 = _XO.rie_train(Xn, sess, _F4.LAM)[1].numpy()
        keep = (_FP.train_R0, _F4.train_L0); _FP.train_R0 = lambda r: R0; _F4.train_L0 = lambda r: L0     # priors of fit()'s own training windows
        try: _P7.stage_pack(k, rnd, out_dir, 0.1)                                # R4 members (v4a + SP, E1, A1, C1); alpha only names the routed pipeline, unused here
        finally: _FP.train_R0, _F4.train_L0 = keep
        lib = out_dir / "final_lib.py"; t = lib.read_text(); assert t.count(_P8.LIB_OLD) == 1; t = t.replace(_P8.LIB_OLD, _P8.LIB_NEW)   # R4n text (final_pack8.stage_derive)
        ck = torch.load(out_dir / "final_members.pt", map_location="cpu", weights_only=False); D = ck["design"]
        assert len(ck["members"]) == 71 and D["name"] == "v4a_p1a_r4" and D["base_pipeline"] == "p1a" and str(ck["round"]) == rnd and int(ck["k"]) == k
        pipe = _P8.noseed_pipeline([(n, dict(kw)) for n, kw in ck["pipeline"]]); ck["pipeline"] = pipe
        D = dict(D, name="v4a_p1a_r4n", pipeline=pipe, route=dict(D["route"], seed=False))
        if BASE != "r4n":                                                        # bundle M: the member / text steps of final_pack9.stage_derive (+ stage_buf, stage_speed)
            import final_pack9 as _P9
            for n in _P9.MM:
                spec, align, prior = _P9.member_spec(n, rnd, ck["ch_names"])
                assert np.abs(np.asarray(ck["R0"], np.float64) - np.asarray(prior, np.float64)).max() < 1e-5 * np.abs(ck["R0"]).max(), f"s6:{n}: alignment prior differs from the package's"
                ck["members"].append(spec); ck["kinds"].append("xc"); ck["grp"].append(_P9.BUNDLE); ck["names"].append(f"s6:{n}"); ck["mask"].append(False); ck["w"].append(float(_P9.VOTE_M / len(_P9.MM))); ck["aligns"].append(align)
            D = dict(D, name=DESIGN_NAME, extra_members=list(D["extra_members"]) + [f"s6:{n}" for n in _P9.MM], extra_votes=dict(D["extra_votes"], M=_P9.VOTE_M))
            if BUFMODE != "b16": D["bufmode"] = BUFMODE
            _P9.write_feature_file(out_dir); mf = out_dir / "m_feats.py"; mf.write_text(mf.read_text().rstrip("\n") + "\n" + _P9.M_FEATS_ADD)
            t = t + _P9.NEW_CODE9 + (_P9.BUF_CODE if BUFMODE != "b16" else "") + _P9.SPEED_CODE
            torch.save(dict(bufmode=BUFMODE), out_dir / "final_bufmode.pt")
        ck["design"] = D; assert len(ck["members"]) == N_JM; torch.save(ck, out_dir / "final_members.pt"); lib.write_text(t)
    finally:
        if cvd is None: os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else: os.environ["CUDA_VISIBLE_DEVICES"] = cvd
    for f in ("final_route.pt", "ident_tables.npz"): assert not (out_dir / f).exists(), f
    grp = np.asarray(ck["grp"]).astype(str); w = np.asarray(ck["w"], np.float64); chk = None
    if (k, rnd) == (0, "p1"):                                                    # jm's verified package of the same job: same members, votes, priors, library text
        ref_dir = next((d for d in (os.path.join(r, "track2_jm/submission", VERIFY_PKG) for r in NAS_ROOTS) if os.path.exists(os.path.join(d, "final_members.pt"))), None)
        if ref_dir is not None:
            ref = torch.load(os.path.join(ref_dir, "final_members.pt"), map_location="cpu", weights_only=False)
            chk = dict(package=VERIFY_PKG, names_equal=bool(list(ref["names"]) == list(ck["names"])), w_maxdiff=float(np.abs(np.asarray(ref["w"], np.float64) - w).max()) if len(ref["w"]) == len(w) else None,
                       r0_maxdiff=float(np.abs(np.asarray(ref["R0"], np.float64) - np.asarray(ck["R0"], np.float64)).max()), l0_maxdiff=float(np.abs(np.asarray(ref["L0"], np.float64) - np.asarray(ck["L0"], np.float64)).max()),
                       final_lib_identical=bool(open(os.path.join(ref_dir, "final_lib.py")).read() == t), pipeline_equal=bool(json.dumps(ref["pipeline"], default=list) == json.dumps(ck["pipeline"], default=list)))
    return dict(base=BASE, design=D["name"], bufmode=BUFMODE, routing="off: final_lib.load5(tables=False); tables stage not run, no final_route.pt / ident_tables.npz / expert networks",
                jm_members=int(len(w)), jm_votes={g: round(float(w[grp == g].sum()), 6) for g in sorted(set(grp))}, jm_vote_total=round(float(w.sum()), 6), check_vs_jm_package=chk)


def fit(X, y, info, ch_names, sfreq, seed, device, out_dir):
    global LF_IDX
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); rnd = _round_of(info); k = int(seed)
    assert set(info["sess"].astype(str)) <= set(json.load(open(_nas(ROUNDS_JSON)))["datasets"]["proteus"]["rounds"][rnd]["train_sessions"])
    if str(device).startswith("cuda"): torch.zeros(1, device=device)             # CUDA is initialised before jm's CPU builders are imported
    Xn = np.asarray(X, dtype=np.float32); rec = _pack_jm(Xn, np.asarray(info["sess"]).astype(str), k, rnd, out_dir)
    LF_IDX = [i for i, c in enumerate(ch_names) if str(c) in FRONTAL_NAMES]
    Xf = _zscore(Xn); yy = np.asarray(y, dtype=np.int64); i = 0
    for ms in MEMBER_SEEDS:
        net, ep = _train_member(Xf, yy, k * 1000 + ms, device, EPOCHS, STEP_BUDGET)
        torch.save({kk: v.detach().cpu() for kk, v in net.state_dict().items()}, out_dir / f"lcm_lf_{i}.pt"); i += 1
    Xc, yc, crec = _crop_windows(info, yy); Xall = np.concatenate([Xf, _zscore(Xc)]); yall = np.concatenate([yy, yc])
    for ms in CROP_SEEDS:
        net, ep = _train_member(Xall, yall, k * 1000 + 100 + ms, device, EPOCHS, None)
        torch.save({kk: v.detach().cpu() for kk, v in net.state_dict().items()}, out_dir / f"lcm_lf_{i}.pt"); i += 1
    _write_runtime(out_dir, i, LF_IDX, W_LF)
    (out_dir / "fit_record.json").write_text(json.dumps(dict(round=rnd, seed_set=k, **rec, lf_members=i, w_lf=W_LF, crop_check=crec), indent=1))


def _write_runtime(out_dir, n_members, lf_idx, w_lf):
    """our inference files (written last: jm's packer writes its own submission.py first)."""
    out_dir = Path(out_dir); (out_dir / "lcm_lf.py").write_text(LF_LIB); (out_dir / "submission.py").write_text(SUBMISSION_PY)
    (out_dir / "lcm_lf_config.json").write_text(json.dumps(dict(n_members=int(n_members), lf_idx=list(lf_idx), lf_kw=LF_KW, k_bn=16, w_lf=float(w_lf)), indent=1))
