"""Input-transform campaign (user request 2026-10-21): BCI input representations other than the raw time series,
alone and as ensemble members.

Deep members (GPU; the transform is the first, fixed layer of the net, so the official streaming path is unchanged:
causal EA on the raw window -> transform -> CNN with AdaBN; trained exactly like the tech.py `ctrl` student: KD from the
cached FX trio, session batches, base augmentation, 3,000 steps):
  spec2d   STFT log-power image (0.5 s Hann, 2 Hz bins 2-46 Hz, hop 50 ms) per channel -> 2D CNN (channels = EEG channels)
  cwt2d    Morlet scalogram (16 log-spaced 2-45 Hz, sigma_t = min(5/(2 pi f), 0.25 s)), log magnitude -> same 2D CNN
  fccnn    functional connectivity images per band (PLV, amplitude-envelope correlation, imaginary coherency; 5 bands
           = 15 maps of 41 x 41) -> 2D CNN
  dgcnn    differential entropy (log band power, 5 bands x four 1 s segments) as node features + learnable adjacency,
           Chebyshev graph convolution (Song et al. 2018, DGCNN)
  deseq    DE time course (log band power in 0.5 s windows, 0.25 s hop) -> temporal 1D CNN
Classical members (CPU, deterministic: one result per round, stored as seed set 0): features of the EA-aligned window,
multinomial logistic regression (C chosen by grouped CV over the training participants), optional per-session feature
standardisation (`_ss`; training: per session, test: causal running mean/var with the training prior, n0 = 8):
  fblv (= DE up to a constant), psd (Welch log-PSD 2-45 Hz), fbcsp (one-vs-rest CSP per band, log-var), ts (filter-bank
  tangent space), plv, wpli, icoh, aec (connectivity per band, upper triangle)
Outputs: rows results/sim/proteus/xf_<v>__plain|t3a and xc_<v>; per-window probabilities results/fx_probs/xf_<v>_proteus_k<k>_<r>.npz
(probs (n, 1, 2, 3) = plain / T3A) and xc_<v>_proteus_<r>.npz (probs (n, 3)), rows in streaming order.
  python xform.py worker --variants spec2d,cwt2d --stage main --worker w     (claim queue results/sim/_xf_claims)
  python xform.py classical --variants fblv,plv_ss                           (CPU, all rounds)
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "scripts"))
import bbcore as B, tech, fx, dg
C = B.C
FS = 120.0; BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
PROBS = B.ROOT / "results" / "fx_probs"; CLAIMS = C.SIM / "_xf_claims"; NETCACHE = B.ROOT / "results" / "xform" / "cache"


# ------------------------------------------------------------------------------------------- differentiable transforms
def band_masks(T, smooth=1.0):
    """One-sided (analytic) FFT masks per band with a 1 Hz raised-cosine edge: (n_bands, T)."""
    f = torch.fft.fftfreq(T, 1 / FS); out = []
    for lo, hi in BANDS:
        m = torch.clamp(torch.minimum((f - lo) / smooth + 0.5, (hi - f) / smooth + 0.5), 0, 1)
        m = 0.5 - 0.5 * torch.cos(np.pi * m); m[f <= 0] = 0; out.append(2 * m)
    return torch.stack(out)


class Analytic(nn.Module):
    """x (B, C, T) -> complex analytic band signals (B, n_bands, C, T)."""
    def __init__(self, T=480):
        super().__init__(); self.register_buffer("m", band_masks(T))

    def forward(self, x):
        X = torch.fft.fft(x.float(), dim=-1)
        return torch.fft.ifft(X[:, None] * self.m[None, :, None, :], dim=-1)


class TF2D(nn.Module):
    """Shared 2D CNN over (channels-as-maps, freq, time) images."""
    def __init__(self, n_in, n_out=3):
        super().__init__()
        blk = lambda a, b, k, p: [nn.Conv2d(a, b, k, padding=p, bias=False), nn.BatchNorm2d(b), nn.ELU()]
        self.body = nn.Sequential(nn.BatchNorm2d(n_in), *blk(n_in, 32, 1, 0), *blk(32, 32, (3, 5), (1, 2)), nn.AvgPool2d((1, 3)),
                                  *blk(32, 64, 3, 1), nn.AvgPool2d((2, 3)), nn.Dropout(0.25), *blk(64, 64, 3, 1), nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten())
        self.drop = nn.Dropout(0.5); self.linear = nn.Linear(576, n_out)

    def forward_img(self, z):
        return self.linear(self.drop(self.body(z)))


class Spec2D(TF2D):
    def __init__(self, n_ch, n_t):
        super().__init__(n_ch); self.register_buffer("win", torch.hann_window(60))

    def image(self, x):
        Bn, Cn, T = x.shape
        S = torch.stft(x.reshape(Bn * Cn, T).float(), n_fft=60, hop_length=6, win_length=60, window=self.win, center=True, return_complex=True)
        return torch.log(S[:, 1:24].abs().pow(2) + 1e-4).reshape(Bn, Cn, 23, -1)

    def features(self, x): return self.body(self.image(x))
    def forward(self, x): return self.linear(self.drop(self.features(x)))


class CWT2D(TF2D):
    def __init__(self, n_ch, n_t, n_f=16):
        super().__init__(n_ch); fr = np.geomspace(2, 45, n_f); L = 90; t = (np.arange(-L, L + 1)) / FS; ks = []
        for f in fr:
            s = min(5 / (2 * np.pi * f), 0.25); g = np.exp(-t ** 2 / (2 * s ** 2)); g = g / g.sum()
            ks += [g * np.cos(2 * np.pi * f * t), g * np.sin(2 * np.pi * f * t)]
        self.register_buffer("k", torch.as_tensor(np.array(ks)[:, None, :], dtype=torch.float32)); self.n_f = n_f

    def image(self, x):
        Bn, Cn, T = x.shape
        y = F.conv1d(x.reshape(Bn * Cn, 1, T).float(), self.k, padding=self.k.shape[-1] // 2)       # (BC, 2F, T)
        mag = torch.sqrt(y[:, 0::2] ** 2 + y[:, 1::2] ** 2 + 1e-8)
        return torch.log(F.avg_pool1d(mag, 4) + 1e-3).reshape(Bn, Cn, self.n_f, -1)

    def features(self, x): return self.body(self.image(x))
    def forward(self, x): return self.linear(self.drop(self.features(x)))


def connectivity(z):
    """z complex (B, nb, C, T) -> PLV, AEC, iCoh (B, 3 * nb, C, C)."""
    a = z.abs() + 1e-6; u = z / a
    plv = (u @ u.conj().transpose(-1, -2) / z.shape[-1]).abs()
    e = a - a.mean(-1, keepdim=True); e = e / (e.pow(2).sum(-1, keepdim=True).sqrt() + 1e-6); aec = e @ e.transpose(-1, -2)
    S = z @ z.conj().transpose(-1, -2) / z.shape[-1]; p = S.diagonal(dim1=-2, dim2=-1).real
    icoh = S.imag / (torch.sqrt(p[..., :, None] * p[..., None, :]) + 1e-8)
    return torch.cat([plv, aec, icoh], 1)


class FCCNN(nn.Module):
    def __init__(self, n_ch, n_t):
        super().__init__(); self.an = Analytic(n_t)
        blk = lambda a, b: [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ELU()]
        self.body = nn.Sequential(nn.BatchNorm2d(15), *blk(15, 32), nn.AvgPool2d(2), *blk(32, 64), nn.AvgPool2d(2), nn.Dropout(0.25),
                                  *blk(64, 64), nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten())
        self.drop = nn.Dropout(0.5); self.linear = nn.Linear(576, 3)

    def features(self, x): return self.body(connectivity(self.an(x)))
    def forward(self, x): return self.linear(self.drop(self.features(x)))


def de_feats(z, seg, hop):
    """log band power (= DE up to a constant) of the real band signal in windows of `seg` samples, hop `hop`."""
    p = z.real.pow(2)                                                     # (B, nb, C, T)
    Bn, nb, Cn, T = p.shape
    q = F.avg_pool1d(p.reshape(Bn, nb * Cn, T), seg, hop)
    return torch.log(q + 1e-4).reshape(Bn, nb, Cn, -1)


class DGCNN(nn.Module):
    """Song et al. 2018: DE node features, learnable adjacency (ReLU), Chebyshev graph convolution (K = 3)."""
    def __init__(self, n_ch, n_t, hid=32, K=3):
        super().__init__(); self.an = Analytic(n_t); self.K = K; nf = len(BANDS) * 4
        self.A = nn.Parameter(torch.rand(n_ch, n_ch) * 0.1 + torch.eye(n_ch)); self.bn0 = nn.BatchNorm1d(n_ch * nf)
        self.th1 = nn.Parameter(torch.randn(K, nf, hid) / nf ** 0.5); self.th2 = nn.Parameter(torch.randn(K, hid, hid) / hid ** 0.5)
        self.bn1 = nn.BatchNorm1d(n_ch * hid); self.bn2 = nn.BatchNorm1d(n_ch * hid); self.drop = nn.Dropout(0.5); self.linear = nn.Linear(n_ch * hid, 3)
        self.nc, self.nf, self.hid = n_ch, nf, hid

    def cheb(self, h, th):
        A = F.relu(self.A); A = (A + A.T) / 2; d = A.sum(1).clamp_min(1e-6).rsqrt(); L = d[:, None] * A * d[None, :]
        Ts = [torch.eye(self.nc, device=h.device), L]
        while len(Ts) < self.K: Ts.append(2 * L @ Ts[-1] - Ts[-2])
        return sum(torch.einsum("ij,bjf,fg->big", Ts[k], h, th[k]) for k in range(self.K))

    def features(self, x):
        d = de_feats(self.an(x), x.shape[-1] // 4, x.shape[-1] // 4)        # four 1 s segments
        h = d.permute(0, 2, 1, 3).reshape(x.shape[0], self.nc, -1)   # (B, C, nb * 4)
        h = self.bn0(h.reshape(x.shape[0], -1)).reshape(x.shape[0], self.nc, self.nf)
        h = F.elu(self.bn1(self.cheb(h, self.th1).reshape(x.shape[0], -1))).reshape(x.shape[0], self.nc, self.hid)
        return F.elu(self.bn2(self.cheb(h, self.th2).reshape(x.shape[0], -1)))

    def forward(self, x): return self.linear(self.drop(self.features(x)))


class DESeq(nn.Module):
    def __init__(self, n_ch, n_t):
        super().__init__(); self.an = Analytic(n_t); n = n_ch * len(BANDS)
        blk = lambda a, b, k: [nn.Conv1d(a, b, k, padding=k // 2, bias=False), nn.BatchNorm1d(b), nn.ELU()]
        self.body = nn.Sequential(nn.BatchNorm1d(n), *blk(n, 64, 1), *blk(64, 64, 3), nn.Dropout(0.25), *blk(64, 64, 3), nn.AdaptiveAvgPool1d(8), nn.Flatten())
        self.drop = nn.Dropout(0.5); self.linear = nn.Linear(512, 3)

    def features(self, x):
        d = de_feats(self.an(x), 60, 30)                                     # (B, nb, C, 15)
        return self.body(d.reshape(x.shape[0], -1, d.shape[-1]))

    def forward(self, x): return self.linear(self.drop(self.features(x)))


DEEP = {"spec2d": Spec2D, "cwt2d": CWT2D, "fccnn": FCCNN, "dgcnn": DGCNN, "deseq": DESeq}


# ------------------------------------------------------------------------------------------- wave 2 (2026-10-26)
class SpecTx(nn.Module):
    """A4: STFT log-power frames as tokens (41 x 23 values per 50 ms frame, pooled to 150 ms) -> 2-layer transformer."""
    def __init__(self, n_ch, n_t, d=64):
        super().__init__(); self.register_buffer("win", torch.hann_window(60)); nf = n_ch * 23
        self.inp = nn.Sequential(nn.BatchNorm1d(nf), nn.Conv1d(nf, d, 1, bias=False), nn.BatchNorm1d(d), nn.ELU())
        self.pos = nn.Parameter(torch.zeros(1, 64, d))
        self.tx = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True), 2)
        self.drop = nn.Dropout(0.5); self.linear = nn.Linear(d, 3)

    def features(self, x):
        Bn, Cn, T = x.shape
        S = torch.stft(x.reshape(Bn * Cn, T).float(), n_fft=60, hop_length=6, win_length=60, window=self.win, center=True, return_complex=True)
        z = torch.log(S[:, 1:24].abs().pow(2) + 1e-4).reshape(Bn, Cn * 23, -1)
        z = F.avg_pool1d(z, 3); h = self.inp(z).transpose(1, 2)                 # (B, frames, d)
        return self.tx(h + self.pos[:, :h.shape[1]]).mean(1)

    def forward(self, x): return self.linear(self.drop(self.features(x)))


class SpecFB(nn.Module):
    """A4: FBCNet-style head on the spectrogram: per-frequency-bin spatial filters (depthwise over 23 bins x 8 filters)
    on the log-power image, then mean and log-std over four 1 s windows."""
    def __init__(self, n_ch, n_t, m=8):
        super().__init__(); self.register_buffer("win", torch.hann_window(60))
        self.bn0 = nn.BatchNorm2d(23); self.sp = nn.Conv2d(23, 23 * m, (n_ch, 1), groups=23, bias=False); self.bn1 = nn.BatchNorm2d(23 * m)
        self.drop = nn.Dropout(0.5); self.linear = nn.Linear(23 * m * 8, 3)

    def features(self, x):
        Bn, Cn, T = x.shape
        S = torch.stft(x.reshape(Bn * Cn, T).float(), n_fft=60, hop_length=6, win_length=60, window=self.win, center=True, return_complex=True)
        z = torch.log(S[:, 1:24].abs().pow(2) + 1e-4).reshape(Bn, Cn, 23, -1).transpose(1, 2)    # (B, F, C, T')
        h = F.elu(self.bn1(self.sp(self.bn0(z)))).squeeze(2)                                    # (B, F*m, T')
        w = h[..., : h.shape[-1] // 4 * 4].reshape(Bn, h.shape[1], 4, -1)
        return torch.cat([w.mean(-1), torch.log(w.std(-1) + 1e-3)], 1).flatten(1)

    def forward(self, x): return self.linear(self.drop(self.features(x)))


def _topo_matrix(grid=16, sigma=0.12):
    """Gaussian-RBF interpolation (41 channels -> grid x grid scalp map, azimuthal projection, zero outside the head)."""
    import json, mne
    ch = json.loads((B.ROOT / "results" / "analysis" / "ch_names.json").read_text())
    pos = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    P = np.array([pos[c] for c in ch]); P = P - P.mean(0); r = np.linalg.norm(P, axis=1, keepdims=True); P = P / r
    th = np.arccos(np.clip(P[:, 2], -1, 1)); ph = np.arctan2(P[:, 1], P[:, 0]); xy = np.stack([th * np.cos(ph), th * np.sin(ph)], 1)
    xy = xy / np.abs(xy).max() * 0.95
    g = np.linspace(-1, 1, grid); G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    W = np.exp(-((G[:, None] - xy[None]) ** 2).sum(-1) / (2 * sigma ** 2)); W = W / W.sum(1, keepdims=True)
    W[np.linalg.norm(G, axis=1) > 1.0] = 0
    return torch.as_tensor(W, dtype=torch.float32)


class Topo(nn.Module):
    """A5: scalp topography images: DE (log band power, 5 bands x four 1 s segments) interpolated onto a 16 x 16 head map
    -> 2D CNN (uses electrode neighbourhood, which no other member does)."""
    def __init__(self, n_ch, n_t):
        super().__init__(); self.an = Analytic(n_t); self.register_buffer("W", _topo_matrix())
        blk = lambda a, b: [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ELU()]
        self.body = nn.Sequential(nn.BatchNorm2d(20), *blk(20, 32), *blk(32, 32), nn.AvgPool2d(2), *blk(32, 64), nn.AvgPool2d(2), nn.Dropout(0.25),
                                  *blk(64, 64), nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten())
        self.drop = nn.Dropout(0.5); self.linear = nn.Linear(256, 3)

    def features(self, x):
        d = de_feats(self.an(x), x.shape[-1] // 4, x.shape[-1] // 4)              # (B, 5, C, 4)
        d = d.permute(0, 1, 3, 2).reshape(x.shape[0], 20, -1)                     # (B, 20, C)
        return self.body((d @ self.W.T).reshape(x.shape[0], 20, 16, 16))

    def forward(self, x): return self.linear(self.drop(self.features(x)))


class Dual(nn.Module):
    """A2: one model with two views: JMNet240 on the raw (EA) window + the spec2d branch on its spectrogram; features
    concatenated before one linear head (KD from the FX trio, as every member here)."""
    def __init__(self, n_ch, n_t):
        super().__init__(); import zoo
        self.jm = zoo.build("jmnet", dict(tech.ARCH), n_ch, n_t, None); self.sp = Spec2D(n_ch, n_t)
        self.drop = nn.Dropout(0.3); self.linear = nn.Linear(self.jm.linear.in_features + 576, 3)

    def features(self, x): return torch.cat([self.jm.features(x), self.sp.features(x)], 1)
    def forward(self, x): return self.linear(self.drop(self.features(x)))


def seg_cls(cls, a, b):
    """A3: the same transform member restricted to samples [a, b) of the window (A = cue+1-3 s, B = cue+3-5 s)."""
    class Seg(cls):
        def __init__(self, n_ch, n_t): super().__init__(n_ch, b - a)
        def features(self, x): return super().features(x[..., a:b])
        def forward(self, x): return self.linear(self.drop(self.features(x)))
    Seg.__name__ = f"{cls.__name__}_{a}_{b}"
    return Seg


DEEP.update({"spectx": SpecTx, "specfb": SpecFB, "topo": Topo, "dual": Dual})
for _m in ("spec2d", "cwt2d", "dgcnn"):
    DEEP[f"{_m}@A"] = seg_cls(DEEP[_m], 0, 240); DEEP[f"{_m}@B"] = seg_cls(DEEP[_m], 240, 480)
tech.NETS.update(DEEP)
for _k in DEEP: tech.TECHS[f"xf_{_k}"] = dict(model=_k)
XF12 = "spec2d,spec2d-s1,spec2d-s2,spec2d-s3,spec2d-s4,cwt2d,cwt2d-s1,cwt2d-s2,dgcnn,dgcnn-s1,dgcnn-s2,deseq".split(",")
XC4 = "ts_ss,psd_ss,fbcsp_ss,icoh_ss".split(",")
KDX = {"kdx": "wide2+halfmask", "kdxc": None}       # A1: JMNet students distilled from FX trio + A segments + the 12 transform members


def kdx_net(base):
    import zoo
    cfg = tech.cfg_of(KDX[base]) if KDX[base] else {}
    n = zoo.build("jmnet", {**tech.ARCH, **cfg.get("arch", {})}, 41, 480, None)
    return (tech.ViewNet(n) if cfg.get("halfmask") else n), cfg


def kdx_teachers(k, rnd, X, ch, Xt, device):
    """(1.0 FX trio + 0.3 A-segment members + 0.75 transform members) / 2.05, softmax at T = 2 on the training windows."""
    pa = tech.teacher_probs("fx+A", k, rnd, X, ch, Xt, device)
    nets, _ = load_members(k, rnd, XF12, [], device)
    with torch.no_grad():
        px = torch.cat([torch.stack([n(Xt[i:i + 256]).div(2.0).softmax(-1) for n in nets]).mean(0) for i in range(0, len(Xt), 256)])
    return (1.3 * pa + 0.75 * px) / 2.05


def run(v, k, rnd, data, device, log, ds="proteus"):
    X, M, ch = data; tr, te, _ = C.round_sets(M, rnd); base, _, sx = v.partition("-s"); cfg = dict(model=base)   # "<model>-s<n>": extra seed n
    if base in KDX: cfg = tech.cfg_of(KDX[base]) if KDX[base] else {}
    outs = {r: C.SIM / ds / f"xf_{v}__{r}" / f"screen_k{k}" / rnd["round"] for r in ("plain", "t3a")}
    pf = PROBS / f"xf_{v}_{ds}_k{k}_{rnd['round']}.npz"
    if pf.exists() and all((o / "summary.json").exists() for o in outs.values()): return
    claim = CLAIMS / f"{v}_k{k}_{rnd['round']}"
    try: claim.parent.mkdir(parents=True, exist_ok=True); claim.mkdir()
    except FileExistsError: return
    Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); t0 = time.time()
    Xt = torch.as_tensor(Xa, device=device)
    pt_all = kdx_teachers(k, rnd, X, ch, Xt, device) if base in KDX else tech.teacher_probs("fx", k, rnd, X, ch, Xt, device, ds); del Xt; torch.cuda.empty_cache()
    net = tech.train(cfg, Xa, M.y.values[tr].astype(np.int64), M.sess.values[tr], pt_all, 17000 + 100 * k + 1000 * int(sx or 0), device, ch)
    if cfg.get("halfmask"): net = tech.ViewNet(net).eval()
    NETCACHE.mkdir(parents=True, exist_ok=True); torch.save({kk: vv.cpu() for kk, vv in net.state_dict().items()}, NETCACHE / f"{v}_k{k}_{rnd['round']}.pt")
    ttrain = time.time() - t0
    for r, out in outs.items():
        model = fx.EnsStream([net], R0, device, "avg_t3a" if r == "t3a" else "avg")
        class S:
            def load_model(self, meta): return model
        official, P, dt = C.evaluate(B.HERE, X, M, ch, te, device, solver=S)
        out.mkdir(parents=True, exist_ok=True)
        s = C.write_result(out, P, rnd, official, dict(dataset=ds, recipe=out.parts[-3], tier="screen", seedset=int(k), n_train=int(len(tr)),
            n_test=int(len(te)), train_sec=round(ttrain, 1), eval_sec=round(dt, 1), ms_per_window=round(1000 * dt / len(te), 1),
            external=dict(label=f"입력 변환: {v} ({r})", author="xf", description=f"입력 변환 실험: {v}, KD 학생과 같은 학습, 추론 {r}")))
        log(f"xf_{v}__{r} k{k} {rnd['round']}: official {official:.4f} U {s['U_score']:.4f} L {s['L_score']}")
    T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"]); rec = fx.RecStream([net], R0, device, "dump"); P = []
    for s_, g in T.groupby("sess", sort=True):
        rec.reset_state()
        for r_ in g.row.values: P.append(rec.member_probs(torch.as_tensor(X[r_], device=device)))
    PROBS.mkdir(parents=True, exist_ok=True); np.savez_compressed(pf, probs=np.array(P, dtype=np.float32), rows=T.row.values)


# ------------------------------------------------------------------------------------------------ classical members
def np_analytic(X):
    m = band_masks(X.shape[-1]).numpy(); Z = np.fft.ifft(np.fft.fft(X, axis=-1)[:, None] * m[None, :, None, :], axis=-1)
    return Z                                                              # (n, nb, C, T)


def feat_classical(name, Xa, ctx):
    n, Cn, T = Xa.shape; iu = np.triu_indices(Cn, 1)
    if name == "fblv":
        Z = np_analytic(Xa); return np.log(Z.real.var(-1) + 1e-6).reshape(n, -1)
    if name == "psd":
        from scipy.signal import welch
        f, P = welch(Xa, fs=FS, nperseg=120, noverlap=60, axis=-1); k = (f >= 2) & (f <= 45); return np.log(P[..., k] + 1e-6).reshape(n, -1)
    if name == "fbcsp":
        Z = np_analytic(Xa).real; out = []
        for b in range(len(BANDS)):
            Y = np.einsum("fc,nct->nft", ctx["csp"][b], Z[:, b]); out.append(np.log(Y.var(-1) + 1e-6))
        return np.concatenate(out, 1)
    if name == "ts":
        import fx_tslr
        return fx_tslr.feats(Xa)
    Z = np_analytic(Xa); out = []
    for b in range(len(BANDS)):
        z = Z[:, b]
        if name == "plv":
            u = z / (np.abs(z) + 1e-9); M_ = np.abs(u @ u.conj().transpose(0, 2, 1)) / T
        elif name == "icoh":
            S = z @ z.conj().transpose(0, 2, 1) / T; p = np.real(np.einsum("nii->ni", S)); M_ = S.imag / np.sqrt(p[:, :, None] * p[:, None, :] + 1e-12)
        elif name == "wpli":
            Im = np.imag(z[:, :, None, :] * z[:, None, :, :].conj())     # (n, C, C, T)
            M_ = np.abs(Im.mean(-1)) / (np.abs(Im).mean(-1) + 1e-12)
        elif name == "aec":
            a = np.abs(z); a = a - a.mean(-1, keepdims=True); a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9); M_ = a @ a.transpose(0, 2, 1)
        out.append(M_[:, iu[0], iu[1]])
    return np.concatenate(out, 1)


def csp_filters(Xa, y, m=2):
    from scipy.linalg import eigh
    Z = np_analytic(Xa).real; W = []
    for b in range(len(BANDS)):
        Cv = np.einsum("nct,ndt->ncd", Z[:, b], Z[:, b]) / Z.shape[-1]; Ct = Cv.mean(0); fs = []
        for c in np.unique(y):
            w, V = eigh(Cv[y == c].mean(0), Ct + 1e-6 * np.trace(Ct) * np.eye(len(Ct))); fs += [V[:, :m].T, V[:, -m:].T]
        W.append(np.concatenate(fs))
    return W


def chunked(fn, X, n=48):
    return np.concatenate([fn(X[i:i + n]) for i in range(0, len(X), n)])


def classical_one(v, rnd, X, M):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    name, ss = v.replace("_ss", ""), v.endswith("_ss")
    pf = PROBS / f"xc_{v}_proteus_{rnd['round']}.npz"; out = C.SIM / "proteus" / f"xc_{v}" / "screen_k0" / rnd["round"]
    mf = NETCACHE / f"xc_{v}_{rnd['round']}.pkl"
    if pf.exists() and (out / "summary.json").exists() and mf.exists(): return
    t0 = time.time(); tr, te, _ = C.round_sets(M, rnd); Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); Xa = Xa.astype(np.float64)
    y = M.y.values[tr]; ctx = {"csp": csp_filters(Xa, y)} if name == "fbcsp" else {}
    Ftr = chunked(lambda Z: feat_classical(name, Z, ctx), Xa); mu0, sd0 = Ftr.mean(0), Ftr.std(0) + 1e-6
    sess = M.sess.values[tr]
    if ss:
        for s_ in np.unique(sess):
            i = sess == s_; Ftr[i] = (Ftr[i] - Ftr[i].mean(0)) / (Ftr[i].std(0) + 1e-6)
    else: Ftr = (Ftr - mu0) / sd0
    grp = M.subject.values[tr]; best = (-1, None)
    for Cc in (1e-3, 1e-2, 1e-1, 1.0):                                    # grouped CV over training participants
        sc = []
        for a_, b_ in GroupKFold(3).split(Ftr, y, grp):
            p = LogisticRegression(C=Cc, max_iter=3000, class_weight="balanced").fit(Ftr[a_], y[a_]).predict(Ftr[b_])
            sc.append(np.mean([(p[y[b_] == c] == c).mean() for c in np.unique(y[b_])]))
        if np.mean(sc) > best[0]: best = (np.mean(sc), Cc)
    clf = LogisticRegression(C=best[1], max_iter=3000, class_weight="balanced").fit(Ftr, y)
    import pickle; NETCACHE.mkdir(parents=True, exist_ok=True)
    mf.write_bytes(pickle.dumps(dict(name=name, ss=ss, ctx=ctx, mu0=mu0, sd0=sd0, clf=clf)))
    T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"]); probs = []; t1 = time.time()
    for s_, g in T.groupby("sess", sort=True):
        Xs = fx_causal_ea(X[g.row.values].astype(np.float64), R0); Fs = chunked(lambda Z: feat_classical(name, Z, ctx), Xs)
        if ss:                                                            # causal running standardisation, prior = training pool
            n0 = 8.0; cs = np.cumsum(Fs, 0); cs2 = np.cumsum(Fs ** 2, 0); t = np.arange(1, len(Fs) + 1)[:, None]
            m = (n0 * mu0 + cs) / (n0 + t); v2 = (n0 * (sd0 ** 2 + mu0 ** 2) + cs2) / (n0 + t) - m ** 2
            Fs = (Fs - m) / np.sqrt(np.clip(v2, 1e-12, None))
        else: Fs = (Fs - mu0) / sd0
        probs.append(clf.predict_proba(Fs))
    probs = np.concatenate(probs); rows = T.row.values; dt = time.time() - t1
    np.savez_compressed(pf, probs=probs.astype(np.float32), rows=rows)
    P = M.iloc[rows].assign(y_true=M.y.values[rows], y_pred=probs.argmax(1))[["subject", "session", "sess", "run", "start", "context", "y_true", "y_pred"]]
    cells = [C.balanced_accuracy(g.y_true.values, g.y_pred.values) for _, g in P.groupby(["sess", "context"])]
    out.mkdir(parents=True, exist_ok=True)
    s = C.write_result(out, P, rnd, float(np.mean(cells)), dict(dataset="proteus", recipe=f"xc_{v}", tier="screen", seedset=0, n_train=int(len(tr)), n_test=int(len(te)),
        train_sec=round(t1 - t0, 1), eval_sec=round(dt, 1), ms_per_window=round(1000 * dt / len(te), 1),
        external=dict(label=f"입력 변환(고전): {v}", author="xf", description=f"고전 특징 {name} + LR (C={best[1]}){', 세션별 표준화' if ss else ''}")))
    print(f"xc_{v} {rnd['round']}: official {s['official']:.4f} U {s['U_score']:.4f} L {s['L_score']} C={best[1]} ({time.time() - t0:.0f}s)", flush=True)


class ClassicalMember(nn.Module):
    """A fitted classical member as a streaming net for fx.EnsStream: features of the newest (EA-aligned) window, causal
    running standardisation (state lives in the module, so EnsStream's per-session deepcopy resets it), log-probabilities."""
    def __init__(self, pkl):
        super().__init__(); import pickle; self.m = pickle.loads(Path(pkl).read_bytes()); self.n, self.s1, self.s2 = 0, 0.0, 0.0

    def forward(self, xb):
        m = self.m; f = feat_classical(m["name"], xb[-1:].detach().double().cpu().numpy(), m["ctx"])[0]
        if m["ss"]:
            n0 = 8.0; self.n += 1; self.s1 = self.s1 + f; self.s2 = self.s2 + f ** 2
            mu = (n0 * m["mu0"] + self.s1) / (n0 + self.n); var = (n0 * (m["sd0"] ** 2 + m["mu0"] ** 2) + self.s2) / (n0 + self.n) - mu ** 2
            z = (f - mu) / np.sqrt(np.clip(var, 1e-12, None))
        else: z = (f - m["mu0"]) / m["sd0"]
        p = m["clf"].predict_proba(z[None])[0]
        return torch.log(torch.as_tensor(np.clip(p, 1e-8, None), dtype=torch.float32, device=xb.device)).expand(len(xb), 3)


def load_members(k, rnd, xf, xc, device):
    """Transform members of one job for fx3: deep nets from results/xform/cache (T3A on), classical wrappers (no T3A)."""
    nets, t3a = [], []
    for v in xf:
        n = kdx_net(v.partition("-s")[0])[0] if v.partition("-s")[0] in KDX else DEEP[v.partition("-s")[0]](41, 480); n.load_state_dict(torch.load(NETCACHE / f"{v}_k{k}_{rnd['round']}.pt", map_location="cpu")); nets.append(n.to(device).eval()); t3a.append(True)
    for v in xc:
        nets.append(ClassicalMember(NETCACHE / f"xc_{v}_{rnd['round']}.pkl")); t3a.append(False)
    return nets, t3a


FDUMP = B.ROOT / "results" / "xform" / "fdump"
FX_TAGS = "fx,fxb,fxc,fxd,fxe,fxW1,fxW2,fxW3,fxs,fxw,fxseg,fxseg2,fxpA".split(",")
GW16 = {"full": 1.0, "A": 0.3, "B": 0.15, "pA": 0.15, "W": 0.5, "XD": 0.75, "XC": 0.75}


def build_members(k, rnd, data, device, ds="proteus", tags=None, xf=None, xc=None, gw=None):
    """Members of the ensemble exactly as fx3.py builds them (FX caches of `tags`, then transform members)."""
    tags = FX_TAGS if tags is None else tags; xf = XF12 if xf is None else xf; xc = XC4 if xc is None else xc; gw = GW16 if gw is None else gw
    X, M, ch = data; nets, kinds, grp, names = [], [], [], []
    for t in tags:
        cf = fx.CACHE / f"{t}_{ds}_k{k}_{rnd['round']}.pt"; ck = torch.load(cf, map_location="cpu", weights_only=False); nets += fx.load_cache(cf, X, ch, device)
        kinds += [e[0] for e in ck]; names += [f"{t}:{i}:{e[0]}" + (":view" if len(e) >= 4 and isinstance(e[3], str) else f":seg{e[3][0]}" if len(e) >= 4 else "") for i, e in enumerate(ck)]
        grp += ["pA" if t == "fxpA" else "W" if t.startswith("fxw") else ("full" if len(e) < 4 or isinstance(e[3], str) else {0: "A", 240: "B"}.get(e[3][0], "other")) for e in ck]
    mask = [kd == "jmnet" for kd in kinds]
    if xf or xc:
        xn, xm = load_members(k, rnd, xf, xc, device); nets += xn; mask += xm; grp += ["XD" if t_ else "XC" for t_ in xm]
        kinds += ["xf"] * len(xf) + ["xc"] * len(xc); names += [f"xf:{v}" for v in xf] + [f"xc:{v}" for v in xc]
    n_ = {g: grp.count(g) for g in set(grp)}; w = np.array([gw.get(g, 0.0) / n_[g] for g in grp])
    return nets, kinds, grp, names, mask, w


def fdump(k, rnd, data, device, log, ds="proteus", tags=None, xf=None, xc=None, gw=None, outdir=None):
    """B-series input: every member of the ensemble (default fxallx16 = 49 FX + 12 deep transform + 4 classical) streamed
    exactly as fx3 does; per window and member the plain / T3A probabilities and, for members with a linear head, the
    head input feature (after AdaBN, i.e. what the head sees). Head weights are stored once. -> <outdir>/k<k>_<round>.npz"""
    X, M, ch = data; tr, te, _ = C.round_sets(M, rnd); outdir = outdir or FDUMP; out = outdir / f"k{k}_{rnd['round']}.npz"
    if out.exists(): return
    claim = CLAIMS / f"fdump_{outdir.name}_k{k}_{rnd['round']}" if outdir != FDUMP else CLAIMS / f"fdump_k{k}_{rnd['round']}"
    try: claim.parent.mkdir(parents=True, exist_ok=True); claim.mkdir()
    except FileExistsError: return
    t0 = time.time(); _, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea")
    nets, kinds, grp, names, mask, w = build_members(k, rnd, data, device, ds, tags, xf, xc, gw)
    rec = fx.RecStream(nets, R0, device, "dump"); heads = {}
    for i, n in enumerate(rec.nets0):
        h = fx.head_of(n)
        if h is not None: heads[i] = (h.weight.detach().float().cpu().numpy(), h.bias.detach().float().cpu().numpy() if h.bias is not None else np.zeros(3, np.float32))
    T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"]); P, Fz = [], {i: [] for i in heads}
    for s_, g in T.groupby("sess", sort=True):
        rec.reset_state()
        for r_ in g.row.values:
            P.append(rec.member_probs(torch.as_tensor(X[r_], device=device)))
            for i in heads: Fz[i].append(rec.feat[i]["f"].flatten().float().cpu().numpy().astype(np.float16))
    outdir.mkdir(parents=True, exist_ok=True)
    extra = {f"feat_{i}": np.stack(Fz[i]) for i in heads}
    extra.update({f"W_{i}": heads[i][0] for i in heads}); extra.update({f"b_{i}": heads[i][1] for i in heads})
    np.savez(out.with_suffix(".tmp.npz"), probs=np.array(P, dtype=np.float32), rows=T.row.values, names=np.array(names), grp=np.array(grp), kinds=np.array(kinds),
             t3a_mask=np.array(mask), w=w, head_ids=np.array(sorted(heads)), U=np.array(rnd["U"]), **extra)
    out.with_suffix(".tmp.npz").replace(out)
    log(f"fdump {ds} k{k} {rnd['round']}: {len(nets)} members, {len(heads)} heads, {len(P)} windows in {time.time() - t0:.0f}s")


def tdump(k, rnd, data, device, log, ds="proteus", tags=None, xf=None, xc=None, gw=None, outdir=None):
    """N1 input (2026-10-30): the round's TRAINING sessions streamed exactly like test sessions (causal EA with the training prior,
    AdaBN, reset per session) through every member; per window the plain / T3A probabilities and the head-input features
    (same keys as fdump) -> <outdir>/train_k<k>_<round>.npz. Lets personal heads be fit on features distributed like test features."""
    X, M, ch = data; tr, te, _ = C.round_sets(M, rnd); outdir = outdir or FDUMP; out = outdir / f"train_k{k}_{rnd['round']}.npz"
    if out.exists(): return
    claim = CLAIMS / f"tdump_{outdir.name}_k{k}_{rnd['round']}"
    try: claim.parent.mkdir(parents=True, exist_ok=True); claim.mkdir()
    except FileExistsError: return
    t0 = time.time(); _, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea")
    nets, kinds, grp, names, mask, w = build_members(k, rnd, data, device, ds, tags, xf, xc, gw)
    rec = fx.RecStream(nets, R0, device, "dump"); heads = [i for i, n in enumerate(rec.nets0) if fx.head_of(n) is not None]
    T = M.iloc[tr].assign(row=tr).sort_values(["sess", "run", "start"]); P, Fz = [], {i: [] for i in heads}
    for s_, g in T.groupby("sess", sort=True):
        rec.reset_state()
        for r_ in g.row.values:
            P.append(rec.member_probs(torch.as_tensor(X[r_], device=device)))
            for i in heads: Fz[i].append(rec.feat[i]["f"].flatten().float().cpu().numpy().astype(np.float16))
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".tmp.npz"), probs=np.array(P, dtype=np.float32), rows=T.row.values, names=np.array(names), head_ids=np.array(heads),
             **{f"feat_{i}": np.stack(Fz[i]) for i in heads})
    out.with_suffix(".tmp.npz").replace(out); log(f"tdump {ds} k{k} {rnd['round']}: {len(heads)} heads, {len(P)} training windows in {time.time() - t0:.0f}s")


@torch.no_grad()
def source_stats(nets, Xa, y, device):
    """Per head member, statistics of the head-input features on the (EA-aligned) TRAINING windows, model in eval mode:
    cm (3, d) normalised class means of the normalised features, mu / sd (d,) of the raw features. {i: dict}"""
    out = {}
    for i, n in enumerate(nets):
        h = fx.head_of(n)
        if h is None: continue
        box = []; hk = h.register_forward_hook(lambda m, a, o: box.append(a[0].detach().float()))
        f = n.net if type(n).__name__ == "ViewNet" else n; f.eval()                 # halfmask: full view only (fx and tech each define a ViewNet)
        for j in range(0, len(Xa), 256): f(torch.as_tensor(Xa[j:j + 256], device=device))
        hk.remove(); Fm = torch.cat(box).cpu().numpy().astype(np.float64); Zn = Fm / (np.linalg.norm(Fm, axis=1, keepdims=True) + 1e-12)
        cm = np.stack([Zn[y == c].mean(0) for c in range(3)]); cm = cm / (np.linalg.norm(cm, axis=1, keepdims=True) + 1e-12)
        out[i] = dict(cm=cm, mu=Fm.mean(0), sd=Fm.std(0) + 1e-6)
    return out


def fsrc(k, rnd, data, device, log, ds="proteus", tags=None, xf=None, xc=None, gw=None, outdir=None):
    """Source statistics for the members of a feature dump (same member order) -> <outdir>/src_k<k>_<round>.npz"""
    X, M, ch = data; tr, te, _ = C.round_sets(M, rnd); outdir = outdir or FDUMP; out = outdir / f"src_k{k}_{rnd['round']}.npz"
    if out.exists(): return
    claim = CLAIMS / f"fsrc_{outdir.name}_k{k}_{rnd['round']}"
    try: claim.parent.mkdir(parents=True, exist_ok=True); claim.mkdir()
    except FileExistsError: return
    t0 = time.time(); Xa, _ = B.prepare_train(X[tr], M.sess.values[tr], "ea")
    nets = build_members(k, rnd, data, device, ds, tags, xf, xc, gw)[0]
    st = source_stats(nets, Xa, M.y.values[tr].astype(int), device); outdir.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".tmp.npz"), **{f"{key}_{i}": v[key].astype(np.float32) for i, v in st.items() for key in ("cm", "mu", "sd")})
    out.with_suffix(".tmp.npz").replace(out); log(f"fsrc {ds} k{k} {rnd['round']}: {len(st)} heads in {time.time() - t0:.0f}s")


def fx_causal_ea(X, R0, n0=8):
    acc = R0 * n0; out = np.empty_like(X)
    for t, x in enumerate(X):
        xc = x - x.mean(-1, keepdims=True); acc = acc + xc @ xc.T / x.shape[-1]
        w, V = np.linalg.eigh(acc / (n0 + t + 1)); w = np.clip(w, 1e-10 * w.max(), None); out[t] = (V / np.sqrt(w)) @ V.T @ x
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--variants", default=",".join(DEEP))
    ap.add_argument("--stage", default="main"); ap.add_argument("--worker", default="0"); ap.add_argument("--jobs", type=int, default=9); ap.add_argument("--set", default="fxallx16"); ap.add_argument("--ds", default="proteus"); a = ap.parse_args()
    data = B.load("proteus")
    if a.cmd == "classical":
        from joblib import Parallel, delayed
        sys.path.insert(0, str(B.ROOT / "scripts"))
        X, M, ch = data
        Parallel(n_jobs=a.jobs)(delayed(classical_one)(v, r, X, M) for v in a.variants.split(",") for r in C.rounds("proteus", a.stage))
        raise SystemExit
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID": raise SystemExit("set CUDA_DEVICE_ORDER=PCI_BUS_ID")
    if a.ds != "proteus": data = B.load(a.ds)
    fast = {r["round"] for r in C.rounds(a.ds, "fast")}
    jobs = [(v, k, r) for r in C.rounds(a.ds, a.stage) for k in C.mode_seedsets(a.stage) for v in a.variants.split(",")]
    jobs.sort(key=lambda j: (j[2]["round"] not in fast, j[1]))
    logf = open(dg.LOGS / f"xf_w{a.worker}.log", "a"); log = lambda m: (logf.write(time.strftime("%H:%M:%S ") + m + "\n"), logf.flush())
    if a.cmd in ("fdump", "fsrc", "tdump"):                                   # --set fxallx16 (PROTEUS, default)
        SETS = {"fxallx16": dict(ds="proteus")}
        kw = SETS[a.set]; data = B.load(kw["ds"]) if kw["ds"] != "proteus" else data
        for k in C.mode_seedsets("main"):
            for r in C.rounds(kw["ds"], "main"):
                try: {"fdump": fdump, "fsrc": fsrc, "tdump": tdump}[a.cmd](k, r, data, "cuda", log, **kw)
                except Exception:
                    import traceback; log(f"ERROR {a.cmd} " + str((k, r["round"])) + "\n" + traceback.format_exc())
        raise SystemExit
    for j in jobs:
        try: run(*j, data, "cuda", log, a.ds)
        except Exception:
            import traceback; log("ERROR " + str(j) + "\n" + traceback.format_exc())
