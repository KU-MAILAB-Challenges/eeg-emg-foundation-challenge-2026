"""Inference code of the final submission, cut verbatim from bbcore.py, fx.py and xform.py (final_pack.py)."""


import copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import zoo
import tta_core as T


FS = 120.0; BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]


def _inv_sqrt(R, eps=1e-6):
    w, V = torch.linalg.eigh(R); w = torch.clamp(w, min=eps * w.max(-1, keepdim=True).values)
    return (V * (1.0 / torch.sqrt(w)).unsqueeze(-2)) @ V.transpose(-1, -2)


def set_adabn(net, on, momentum=0.05):
    net.eval()
    if on:
        for m in net.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm): m.momentum = momentum; m.train()
    return net


def head_of(net):
    for name in ("linear", "final_layer"):
        h = getattr(net, name, None)
        if h is not None and hasattr(h, "weight") and h.weight.dim() == 2: return h
    return None


class SegNet(nn.Module):
    """A member that sees only samples [a, b) of the 4 s window (segment models; EA / AdaBN / T3A unchanged)."""
    def __init__(self, net, a, b):
        super().__init__()
        self.net, self.a, self.b = net, a, b
        for name in ("linear", "final_layer"):                          # expose the head for T3A (head_of)
            if hasattr(net, name): setattr(self, name, getattr(net, name))

    def forward(self, x):
        return self.net(x[..., self.a:self.b])


class ViewNet(nn.Module):
    """halfmask models (tech.py): the newest window as full / A-only / B-only inside one AdaBN batch, mixed 1 : 0.3 : 0.15."""
    W = (1.0, 0.3, 0.15)
    def __init__(self, net):
        super().__init__(); self.net = net; self.linear = net.linear

    def forward(self, x):
        if self.training: return self.net(x)
        last = x[-1:]; a = last.clone(); a[..., 240:] = 0; b = last.clone(); b[..., :240] = 0
        out = self.net(torch.cat([a, b, x]))
        p = sum(w * o.softmax(-1) for w, o in zip(self.W, (out[-1], out[0], out[1]))) / sum(self.W)
        return torch.cat([out[2:-1], p.clamp_min(1e-8).log()[None]])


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


def np_analytic(X):
    m = band_masks(X.shape[-1]).numpy(); Z = np.fft.ifft(np.fft.fft(X, axis=-1)[:, None] * m[None, :, None, :], axis=-1)
    return Z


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

# ------------------------------------------------------------------------------------------------ new (final_pack.py)
DEEP = {"spec2d": Spec2D, "cwt2d": CWT2D, "dgcnn": DGCNN, "deseq": DESeq}


class ClassicalNP(nn.Module):
    """xform.ClassicalMember with the logistic regression applied in numpy (softmax(z @ coef.T + intercept), which is
    sklearn's multinomial predict_proba). State (causal running standardisation) lives in the module, so the per-session
    deepcopy resets it."""
    def __init__(self, m):
        super().__init__(); self.m = m; self.n, self.s1, self.s2 = 0, 0.0, 0.0

    def forward(self, xb):
        m = self.m; f = feat_classical(m["name"], xb[-1:].detach().double().cpu().numpy(), m["ctx"])[0]
        if m["ss"]:
            n0 = 8.0; self.n += 1; self.s1 = self.s1 + f; self.s2 = self.s2 + f ** 2
            mu = (n0 * m["mu0"] + self.s1) / (n0 + self.n); var = (n0 * (m["sd0"] ** 2 + m["mu0"] ** 2) + self.s2) / (n0 + self.n) - mu ** 2
            z = (f - mu) / np.sqrt(np.clip(var, 1e-12, None))
        else: z = (f - m["mu0"]) / m["sd0"]
        a = z @ m["coef"].T + m["intercept"]; a = a - a.max(); p = np.exp(a) / np.exp(a).sum()
        return torch.log(torch.as_tensor(np.clip(p, 1e-8, None), dtype=torch.float32, device=xb.device)).expand(len(xb), 3)


class FinalStream:
    """fx.EnsStream's front end (per session: causal Euclidean alignment with an n0 = 8 prior, AdaBN on a buffer of the
    last 16 aligned windows, head-input hooks) feeding tta_core.Adapter (pipeline v2a), as tta_stream.StreamTTA."""
    def __init__(self, nets, R0, device, info, spec, n0=8, chunk=16, perm=None):
        self.dev, self.n0, self.chunk = device, n0, chunk
        self.perm = None if perm is None else torch.as_tensor(perm, dtype=torch.long, device=device)   # input channel -> training order
        self.nets0 = [n.to(device).eval() for n in nets]; self.R0 = torch.as_tensor(R0, dtype=torch.float32, device=device)
        heads = {i: head_of(n) for i, n in enumerate(self.nets0)}
        info = dict(info, W0={i: T.normalize(h.weight.detach().double().cpu().numpy()) for i, h in heads.items() if h is not None})
        self.info = info; self.adapter = T.Adapter(info, spec); self.reset_state()

    def reset_state(self):
        self.acc, self.t, self.buf, self.nets, self.feat = self.R0 * self.n0, 0, [], [], []
        for n0 in self.nets0:
            n = set_adabn(copy.deepcopy(n0), True); h = head_of(n); box = {}
            if h is not None: h.register_forward_hook(lambda m, i, o, box=box: box.__setitem__("f", i[0][-1].detach()))
            self.nets.append(n); self.feat.append(box)
        self.adapter.reset()

    def _fwd(self, n, xb):
        try: return n(xb)[-1]
        except ValueError:
            set_adabn(n, False); o = n(xb)[-1]; set_adabn(n, True); return o

    @torch.no_grad()
    def predict(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
            if self.perm is not None: x = x[self.perm]
            xc = x - x.mean(-1, keepdim=True); self.acc = self.acc + xc @ xc.T / x.shape[-1]; self.t += 1
            self.buf = (self.buf + [_inv_sqrt(self.acc / (self.n0 + self.t)) @ x])[-self.chunk:]; xb = torch.stack(self.buf)
            P = torch.stack([self._fwd(n, xb).softmax(-1) for n in self.nets]).double().cpu().numpy()
            Z = {i: T.normalize(self.feat[i]["f"].flatten().double().cpu().numpy()) for i in self.info["W0"]}
            out.append(int(self.adapter.step(P, Z).argmax()))
        return torch.as_tensor(out, device=self.dev)


def build(spec, n_chans, n_times):
    kind = spec[0]
    if kind == "zoo":
        _, bb, arch, sd, wrap = spec
        n = zoo.build(bb, arch, n_chans, (wrap[1] - wrap[0]) if isinstance(wrap, tuple) else n_times, None); n.load_state_dict(sd)
        return SegNet(n, *wrap) if isinstance(wrap, tuple) else ViewNet(n) if wrap == "view" else n
    if kind == "xf":
        _, name, sd = spec; n = DEEP[name](n_chans, n_times); n.load_state_dict(sd); return n
    if kind == "xc": return ClassicalNP(spec[1])
    raise KeyError(kind)


def load(path, meta):
    import warnings
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if (meta.get("n_chans"), meta.get("n_times")) != (ck["n_chans"], ck["n_times"]):
        warnings.warn(f"meta reports {meta.get('n_chans')} x {meta.get('n_times')}; the members expect {ck['n_chans']} x {ck['n_times']} windows")
    perm, names, train = None, [str(c) for c in (meta.get("ch_names") or [])], list(ck.get("ch_names") or [])
    if names and train and names != train:
        if sorted(names) == sorted(train): perm = [names.index(c) for c in train]          # reorder the input to the training order
        else: warnings.warn("meta ch_names differ from the training montage; channels are used in the given order")
    nets = [build(s, ck["n_chans"], ck["n_times"]).eval() for s in ck["members"]]
    info = dict(w=np.asarray(ck["w"], dtype=np.float64), mask=np.asarray(ck["mask"], dtype=bool), kinds=np.asarray(ck["kinds"]).astype(str))
    return FinalStream(nets, ck["R0"], meta["device"], info, ck["pipeline"], n0=ck["n0"], chunk=ck["chunk"], perm=perm)



# ------------------------------------------------------------------------------------------------ verbatim from xobj.py
def _fn(R, f):
    w, V = torch.linalg.eigh(R); w = w.clamp_min(1e-10 * w.max(-1, keepdim=True).values)
    return (V * f(w).unsqueeze(-2)) @ V.transpose(-1, -2)


def shrunk_logcov(X, lam):
    """log of the shrunk covariance of each window: (1 - lam) C + lam tr(C)/n I. X (..., C, T) torch float64."""
    Xc = X - X.mean(-1, keepdim=True); Cv = Xc @ Xc.transpose(-1, -2) / X.shape[-1]; n = Cv.shape[-1]
    tr = Cv.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    return _fn((1 - lam) * Cv + lam * tr / n * torch.eye(n, dtype=Cv.dtype, device=Cv.device), torch.log)

# ------------------------------------------------------------------------------------------------ new (final_pack4.py)
import tta_ops3  # noqa: F401,E402  (registers the within-session personalisation pipelines p1a / p1b, 2026-11-11)

class FinalStream4(FinalStream):
    """FinalStream with per-member input alignment: "ea" members see the causal-EA buffer (FinalStream), "rie" members
    a second buffer re-centred by the causal log-Euclidean mean of shrunk window covariances (training prior L0, n0 = 8);
    both buffers hold the last 16 windows and every member runs AdaBN on its own buffer (= mix_stream.MixTTA)."""
    def __init__(self, nets, aligns, R0, L0, lam, device, info, spec, n0=8, chunk=16, perm=None):
        self.aligns, self.lam = list(aligns), lam
        self.L0 = None if L0 is None else torch.as_tensor(L0, dtype=torch.float64, device=device)
        super().__init__(nets, R0, device, info, spec, n0=n0, chunk=chunk, perm=perm)

    def reset_state(self):
        super().reset_state(); self.rbuf = []; self.lacc = None if self.L0 is None else self.L0 * self.n0

    @torch.no_grad()
    def predict(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
            if self.perm is not None: x = x[self.perm]
            xc = x - x.mean(-1, keepdim=True); self.acc = self.acc + xc @ xc.T / x.shape[-1]; self.t += 1
            self.buf = (self.buf + [_inv_sqrt(self.acc / (self.n0 + self.t)) @ x])[-self.chunk:]; xe = torch.stack(self.buf); xr = None
            if self.lacc is not None:
                self.lacc = self.lacc + shrunk_logcov(x.double()[None], self.lam)[0]
                self.rbuf = (self.rbuf + [_fn(_fn(self.lacc / (self.n0 + self.t), torch.exp), torch.rsqrt).float() @ x])[-self.chunk:]; xr = torch.stack(self.rbuf)
            P = torch.stack([self._fwd(n, xe if a == "ea" else xr).softmax(-1) for n, a in zip(self.nets, self.aligns)]).double().cpu().numpy()
            Z = {i: T.normalize(self.feat[i]["f"].flatten().double().cpu().numpy()) for i in self.info["W0"]}
            out.append(int(self.adapter.step(P, Z).argmax()))
        return torch.as_tensor(out, device=self.dev)


def load4(path, meta):
    import warnings
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if (meta.get("n_chans"), meta.get("n_times")) != (ck["n_chans"], ck["n_times"]):
        warnings.warn(f"meta reports {meta.get('n_chans')} x {meta.get('n_times')}; the members expect {ck['n_chans']} x {ck['n_times']} windows")
    perm, names, train = None, [str(c) for c in (meta.get("ch_names") or [])], list(ck.get("ch_names") or [])
    if names and train and names != train:
        if sorted(names) == sorted(train): perm = [names.index(c) for c in train]          # reorder the input to the training order
        else: warnings.warn("meta ch_names differ from the training montage; channels are used in the given order")
    nets = [build(s, ck["n_chans"], ck["n_times"]).eval() for s in ck["members"]]
    info = dict(w=np.asarray(ck["w"], dtype=np.float64), mask=np.asarray(ck["mask"], dtype=bool), kinds=np.asarray(ck["kinds"]).astype(str))
    return FinalStream4(nets, ck["aligns"], ck["R0"], ck["L0"], ck["lam"], meta["device"], info, ck["pipeline"], n0=ck["n0"], chunk=ck["chunk"], perm=perm)



# ------------------------------------------------------------------------------------------------ verbatim from fx.py
class EnsStream:
    def __init__(self, nets, R0, device, variant, n0=8, chunk=None, decay=None, t3a_mask=None, weights=None):
        self.t3a_mask = t3a_mask                                            # per member: apply T3A (None = all with a linear head)
        self.w = None if weights is None else torch.as_tensor(weights, dtype=torch.float32, device=device)   # member weights (None = equal)
        chunk = chunk or int(os.environ.get("FX_CHUNK", 16)); self.decay = decay or float(os.environ.get("FX_EA_DECAY", 1.0))
        self.nets0 = [n.to(device).eval() for n in nets]; self.dev, self.v, self.n0, self.chunk = device, variant, n0, chunk
        self.R0 = torch.as_tensor(R0, dtype=torch.float32, device=device); self.reset_state()

    def reset_state(self):
        self.acc, self.t, self.buf, self.hist, self.wsum = self.R0 * self.n0, 0, [], [], float(self.n0)
        self.nets, self.feat, self.sup = [], [], []
        for n0 in self.nets0:
            n = B.set_adabn(copy.deepcopy(n0), True); h = head_of(n); box = {}
            if h is not None: h.register_forward_hook(lambda m, i, o, box=box: box.__setitem__("f", i[0][-1].detach()))
            self.nets.append(n); self.feat.append(box)
            self.sup.append([[(-1.0, F.normalize(h.weight[c].detach().flatten(), dim=0))] for c in range(3)] if h is not None else None)
        self.zhist = [[] for _ in self.nets]; self.phist = [[] for _ in self.nets]

    def _fwd(self, n, xb):
        try: return n(xb)[-1]
        except ValueError:
            B.set_adabn(n, False); o = n(xb)[-1]; B.set_adabn(n, True); return o

    def _t3a(self, i, p):
        z = F.normalize(self.feat[i]["f"].flatten(), dim=0); yh = int(p.argmax()); ent = float(-(p * p.clamp_min(1e-12).log()).sum())
        s = self.sup[i][yh] + [(ent, z)]; s.sort(key=lambda e: e[0]); self.sup[i][yh] = s[:20]
        protos = torch.stack([F.normalize(torch.stack([v for _, v in self.sup[i][k]]).mean(0), dim=0) for k in range(3)])
        return torch.softmax(10 * protos @ z, -1)

    @torch.no_grad()
    def predict(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
            xc = x - x.mean(-1, keepdim=True); self.acc = self.acc + xc @ xc.T / x.shape[-1]; self.t += 1
            self.buf = (self.buf + [B._inv_sqrt(self.acc / (self.n0 + self.t)) @ x])[-self.chunk:]; xb = torch.stack(self.buf)
            ps = []
            members = range(len(self.nets)) if self.v != "stu_t3a" else [len(self.nets) - 1]
            for i in members:
                p = self._fwd(self.nets[i], xb).softmax(-1)
                if "t3a" in self.v and self.sup[i] is not None and (self.t3a_mask is None or self.t3a_mask[i]): p = self._t3a(i, p)
                if "pplf" in self.v and self.sup[i] is not None:      # balanced prototypes over the whole session history
                    z = F.normalize(self.feat[i]["f"].flatten(), dim=0); self.zhist[i].append(z); self.phist[i].append(p)
                    if len(self.zhist[i]) >= 9:
                        Z = torch.stack(self.zhist[i][-300:]); Q = torch.stack(self.phist[i][-300:]).clamp_min(1e-6)
                        for _ in range(5): Q = Q / Q.sum(0, keepdim=True); Q = Q / Q.sum(1, keepdim=True)
                        W0 = torch.stack([s_[0][1] for s_ in self.sup[i]])              # classifier-weight prototypes as prior
                        protos = F.normalize(Q.T @ Z + 3.0 * W0, dim=-1)
                        p = 0.5 * p + 0.5 * torch.softmax(10 * protos @ z, -1)
                ps.append(p)
            p = torch.stack(ps).mean(0) if self.w is None or len(ps) != len(self.w) else (torch.stack(ps) * self.w[:, None]).sum(0) / self.w.sum()
            self.hist.append(p)
            if self.v.endswith("bal") and len(self.hist) >= 9:
                Q = torch.stack(self.hist[-300:]).clamp_min(1e-6)
                for _ in range(5): Q = Q / Q.sum(0, keepdim=True); Q = Q / Q.sum(1, keepdim=True)
                p = Q[-1]
            out.append(int(p.argmax()))
        return torch.as_tensor(out)


class RecStream(EnsStream):
    """Records every member's causal probabilities (plain and T3A) per window, for offline fusion studies."""
    @torch.no_grad()
    def member_probs(self, x):
        xc = x - x.mean(-1, keepdim=True); self.t += 1                      # causal EA (decay < 1: exponential forgetting)
        self.acc = self.decay * self.acc + xc @ xc.T / x.shape[-1]; self.wsum = self.decay * self.wsum + 1.0
        self.buf = (self.buf + [B._inv_sqrt(self.acc / self.wsum) @ x])[-self.chunk:]; xb = torch.stack(self.buf); out = []
        shifts = [int(v) for v in os.environ.get("FX_TTA", "0").split(",")]       # test-time circular shifts (0 last)
        shifts = [v for v in shifts if v != 0] + [0]
        for i in range(len(self.nets)):
            p = torch.stack([self._fwd(self.nets[i], torch.roll(xb, v, -1)).softmax(-1) for v in shifts]).mean(0)
            out.append(torch.stack([p, self._t3a(i, p) if self.sup[i] is not None else p]))
        return torch.stack(out).cpu().numpy()

# ------------------------------------------------------------------------------------------------ new (final_pack5.py)
import os  # noqa: E402
import tta_ops_ra  # noqa: F401,E402  (registers PHeadR / ExpertMix: known-participant routing, 2026-11-13)
from xr_ident_stream import IdentStream  # noqa: E402


class B:
    """namespace the verbatim fx.EnsStream / fx.RecStream above expect (bbcore functions)."""
    _inv_sqrt = staticmethod(_inv_sqrt); set_adabn = staticmethod(set_adabn)


class _Static:
    """immutable routing tables and expert networks, shared by the per-stream copies the harness makes with copy.deepcopy."""
    def __init__(self, **kw): self.__dict__.update(kw)
    def __deepcopy__(self, memo): return self


class _Shared(dict):
    def __deepcopy__(self, memo): return self


class _RouteAdapter:
    """front of tta_core.Adapter: adds the identification posterior Z["ident"] and, for routed windows, the routed participant's
    expert posteriors Z["expert"] to the per-window inputs of the operators."""
    def __init__(self, stream, adapter): self.s, self.ad = stream, adapter
    def reset(self): self.ad.reset()

    def step(self, P, Z):
        Z = dict(Z); self.s._route(Z); return self.ad.step(P, Z)


class FinalStream5(FinalStream4):
    """FinalStream4 + known-participant routing (see README.md, "Known-participant routing"). Per window: raw-EEG identity
    (IdentStream) and model-feature identity (running mean of the table members' head features vs the training participants'
    means) -> rule "agree and gap >= g" -> Z["ident"]; when routed and alpha > 0 the routed participant's experts -> Z["expert"]."""
    def __init__(self, nets, aligns, R0, L0, lam, device, info, spec, static, ident, n0=8, chunk=16, perm=None):
        self.st, self.ident = static, ident; self.rt, self.raw, self.xs, self.fs, self.fq = 0, [], {}, {}, {}
        info = dict(info, ident_subj=list(static.subjects), seed=static.seed)
        super().__init__(nets, aligns, R0, L0, lam, device, info, spec, n0=n0, chunk=chunk, perm=perm)
        self.adapter = _RouteAdapter(self, self.adapter)

    def reset_state(self):
        super().reset_state(); self.ident.reset(); self.rt, self.raw, self.xs = 0, [], {}
        self.fs = {i: 0.0 for i in self.st.fid_ids}; self.fq = {i: 0.0 for i in self.st.fid_ids}

    def _expert(self, a):
        """mean T3A posterior (3,) of participant a's experts for the newest window; the experts are streamed from the first
        window of the session (fx.RecStream, as xpers.py), catching up on the stored raw windows when a is first needed."""
        if a not in self.xs: self.xs[a] = [RecStream(self.st.experts[a], self.R0, self.dev, "dump", n0=self.n0, chunk=self.chunk), 0]
        rec, done = self.xs[a]
        for u in range(done, len(self.raw)): p = rec.member_probs(self.raw[u])
        self.xs[a][1] = len(self.raw); return p[:, 1].astype(np.float64).mean(0)

    def _route(self, Z):
        st = self.st; K = len(st.subjects); t = self.rt; self.rt += 1; n = t + 1
        htop = int(self.ident.step(self.raw[-1].cpu().numpy())[:K].argmax())                    # raw-EEG identity (hg_near)
        dist = np.zeros(K); noise = 0.0
        for i, wi in zip(st.fid_ids, st.fid_w):                                                 # model-feature identity (xrb_sig FEAT)
            z = Z[i]; self.fs[i] = self.fs[i] + z; self.fq[i] += float(z @ z); zb = self.fs[i] / n; zz = float(zb @ zb)
            dist += wi * (zz - 2.0 * (st.fid_mu[i] @ zb) + st.fid_mu2[i]); noise += wi * max(self.fq[i] / n - zz, 0.0) * n / max(n - 1, 1) / n
        o = np.sort(dist); ftop = int(dist.argmin()); gap = float(np.clip((o[1] - o[0]) / max(o[1] - noise, 1e-6), 0.0, 1.5))   # xrb_id.fid_stats
        agree = htop == ftop; q = st.p_fire if (agree and gap >= st.gap) else st.p_hold if (agree and gap >= 0.5 * st.gap) else st.p_against
        Q = np.zeros(K + 1); Q[ftop] = q; Q[-1] = 1.0 - q; Z["ident"] = Q                         # xrb_route.encode
        if st.alpha > 0 and t >= st.T0 and q >= st.hi:                                           # = tta_ops_ra.route(): ExpertMix reads row ftop only
            X = np.full((K, 3), np.nan); X[ftop] = self._expert(ftop); Z["expert"] = X
        if st.log is not None: st.log.append((t, htop, ftop, gap, q))

    @torch.no_grad()
    def predict(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
            self.raw.append(x if self.perm is None else x[self.perm])                           # raw window, training channel order
            out.append(FinalStream4.predict(self, x[None]))
        return torch.cat(out)


def load5(d, meta, tables=True):
    """tables=False: the same members with the unrouted base pipeline (FinalStream4) — used by final_pack5.py to stream the
    training sessions when it builds the routing tables."""
    import warnings
    ck = torch.load(os.path.join(str(d), "final_members.pt"), map_location="cpu", weights_only=False)
    if (meta.get("n_chans"), meta.get("n_times")) != (ck["n_chans"], ck["n_times"]):
        warnings.warn(f"meta reports {meta.get('n_chans')} x {meta.get('n_times')}; the members expect {ck['n_chans']} x {ck['n_times']} windows")
    perm, names, train = None, [str(c) for c in (meta.get("ch_names") or [])], list(ck.get("ch_names") or [])
    if names and train and names != train:
        if sorted(names) == sorted(train): perm = [names.index(c) for c in train]          # reorder the input to the training order
        else: warnings.warn("meta ch_names differ from the training montage; channels are used in the given order")
    nets = [build(s, ck["n_chans"], ck["n_times"]).eval() for s in ck["members"]]; dev = meta["device"]
    info = dict(w=np.asarray(ck["w"], dtype=np.float64), mask=np.asarray(ck["mask"], dtype=bool), kinds=np.asarray(ck["kinds"]).astype(str))
    if not tables:
        return FinalStream4(nets, ck["aligns"], ck["R0"], ck["L0"], ck["lam"], dev, info, ck["design"]["base_pipeline"], n0=ck["n0"], chunk=ck["chunk"], perm=perm)
    rt = torch.load(os.path.join(str(d), "final_route.pt"), map_location="cpu", weights_only=False)
    Y = np.asarray(rt["seed_Y"], np.float64); subj = np.asarray(rt["seed_subj"]).astype(str)
    seed = _Shared({int(i): dict(F=T.normalize(np.asarray(F, np.float64)), Y=Y, subj=subj) for i, F in rt["seed_F"].items()})
    mu = {int(i): np.asarray(m, np.float64) for i, m in rt["fid_mu"].items()}
    experts = {int(a): [build(s, ck["n_chans"], ck["n_times"]).to(dev).eval() for s in specs] for a, specs in rt["experts"].items()}
    st = _Static(subjects=[str(s) for s in rt["subjects"]], fid_ids=[int(i) for i in rt["fid_ids"]], fid_w=np.asarray(rt["fid_w"], np.float64),
                 fid_mu=mu, fid_mu2={i: (m ** 2).sum(1) for i, m in mu.items()}, seed=seed, experts=experts, log=None, **rt["cfg"])
    ident = IdentStream.load(os.path.join(str(d), "ident_tables.npz")); assert ident.subjects == st.subjects, "identifier / table participants differ"
    assert st.alpha <= 0 or sorted(experts) == list(range(len(st.subjects))), "expert networks missing"
    return FinalStream5(nets, ck["aligns"], ck["R0"], ck["L0"], ck["lam"], dev, info, ck["pipeline"], st, ident, n0=ck["n0"], chunk=ck["chunk"], perm=perm)


# ------------------------------------------------------------------------------------------------ new (final_pack6.py)
import e1_feats, sp_feats  # noqa: E402  (verbatim feature code of xe1_conn.py / xp_slow.py)

_E1_CACHE = {}                                                      # (alignment, band set) -> (hash of the window, features); shared by the stream copies


class _StdNP(nn.Module):
    """causal running standardisation with the training prior (n0 = 8), state in the module (reset by the per-session deepcopy),
    as ClassicalNP / xe1_conn.stream_std."""
    def __init__(self, m):
        super().__init__(); self.m = m; self.n, self.s1, self.s2 = 0, 0.0, 0.0

    def _z(self, f):
        m = self.m; n0 = 8.0; self.n += 1; self.s1 = self.s1 + f; self.s2 = self.s2 + f ** 2
        mu = (n0 * m["mu0"] + self.s1) / (n0 + self.n); var = (n0 * (m["sd0"] ** 2 + m["mu0"] ** 2) + self.s2) / (n0 + self.n) - mu ** 2
        return (f - mu) / np.sqrt(np.clip(var, 1e-12, None))


def _wpli_feats(x, name, bs, align, dev):
    """wpli / dwpli features of ONE aligned window x (1, C, T): both estimators (formulas of e1_feats.conn_matrix) from one imaginary
    cross-spectrum tensor per band, torch float64 on the stream's device; cached so that the two members of the same input share it."""
    key = (align, bs); h = hash(x.tobytes()); c = _E1_CACHE.get(key)
    if c is None or c[0] != h:
        z = torch.as_tensor(e1_feats.analytic(x, e1_feats.BANDSETS[bs])[0], device=dev)       # (nb, C, T) complex128
        Im = (z[:, :, None, :] * z[:, None, :, :].conj()).imag; a = Im.abs()                   # (nb, C, C, T)
        s1 = Im.sum(-1); s2 = (Im ** 2).sum(-1); a1 = a.sum(-1); iu = np.triu_indices(x.shape[1], 1)
        W = (Im.mean(-1).abs() / (a.mean(-1) + 1e-12)).cpu().numpy(); D = ((s1 ** 2 - s2) / (a1 ** 2 - s2 + 1e-12)).cpu().numpy()
        c = (h, {"wpli": W[:, iu[0], iu[1]].reshape(-1), "dwpli": D[:, iu[0], iu[1]].reshape(-1)}); _E1_CACHE[key] = c
    return c[1][name]


class ConnNP(_StdNP):
    """connectivity member (xe1_conn.py): features of the newest aligned window -> causal standardisation -> numpy logistic
    regression; vote-only (no head)."""
    def forward(self, xb):
        m = self.m; x = xb[-1:].detach().double().cpu().numpy(); spec = m["feats"]
        if len(spec) == 1 and spec[0][0] in ("wpli", "dwpli") and spec[0][2] is None: f = _wpli_feats(x, spec[0][0], spec[0][1], m["align"], xb.device)
        else: f = e1_feats.features(spec, x)[0]
        z = self._z(f); a = z @ m["coef"].T + m["intercept"]; a = a - a.max(); p = np.exp(a) / np.exp(a).sum()
        return torch.log(torch.as_tensor(np.clip(p, 1e-8, None), dtype=torch.float32, device=xb.device)).expand(len(xb), 3)


class SlowNP(_StdNP):
    """signed slow-potential member (xp_slow.py): bin means of the newest EA-aligned window -> causal standardisation -> the
    logistic regression as a linear head (`linear`), so that the stream records its input as the member's head feature."""
    def __init__(self, m):
        super().__init__(m); sp_feats.CH[0] = list(m["ch"]); self.linear = nn.Linear(m["coef"].shape[1], 3).double()
        with torch.no_grad(): self.linear.weight.copy_(torch.as_tensor(m["coef"])); self.linear.bias.copy_(torch.as_tensor(m["intercept"]))

    def forward(self, xb):
        f = sp_feats.features(self.m["spec"], xb[-1:].detach().double().cpu().numpy())[0]; z = self._z(f)
        p = torch.softmax(self.linear(torch.as_tensor(z, dtype=torch.float64, device=xb.device)[None])[0], -1)
        return torch.log(p.clamp_min(1e-8)).float().expand(len(xb), 3)


_build5 = build


def build(spec, n_chans, n_times):
    if spec[0] == "e1": return ConnNP(spec[1])
    if spec[0] == "sp": return SlowNP(spec[1])
    return _build5(spec, n_chans, n_times)


# ------------------------------------------------------------------------------------------------ new (final_pack7.py)
import a1_feats, c1_feats  # noqa: E402  (verbatim transform / feature code of xs2a_core.py and xs2c_feat.py / xs2c_feat2.py)

_RAW7 = [None]                                                      # newest raw window (training channel order) for the unaligned-input member
_C1_AUX = {}                                                        # block name -> templates fitted on the training participants
_C1_CTX = {}                                                        # alignment -> (hash of the window, feature context shared by the C1 members)
_predict4 = FinalStream4.predict


def _predict7(self, X):
    """FinalStream4.predict, one window at a time, keeping the raw window for the member that reads the unaligned signal."""
    out = []
    for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
        _RAW7[0] = x if self.perm is None else x[self.perm]; out.append(_predict4(self, x[None]))
    return torch.cat(out)


FinalStream4.predict = _predict7


class SlowPathNP(nn.Module):
    """slow-path member of bundle A1 (xs2a_core.py; the per-window step is xs2a_stream.SlowStream.step): signed low-frequency values
    of the newest window (unaligned or EA) -> causal session standardisation / whitening with the training prior (n0 = 8) -> features
    (flattened values, or the spatial-filter x time-bin features of the bilinear nets) -> linear head (`linear`), so that the stream
    records its input as the member's head feature. State lives in the module (reset by the per-session copy)."""
    def __init__(self, m):
        super().__init__(); self.m = m; self.n = 0; self.cs = 0.0; self.cs2 = 0.0; self.cacc = None
        self.linear = nn.Linear(m["W"].shape[1], 3).double()
        with torch.no_grad(): self.linear.weight.copy_(torch.as_tensor(m["W"])); self.linear.bias.copy_(torch.as_tensor(m["b"]))

    def forward(self, xb):
        m = self.m; inp = m["inp"]; N0 = a1_feats.N0; mode = inp.get("std", "ft"); mu0 = m["mu0"]
        x = (_RAW7[0] if inp.get("align", "ea") == "raw" else xb[-1]).detach().cpu().numpy().astype(np.float32).astype(np.float64)
        z = a1_feats.transform(inp, x[None], m["ch"])[0]; self.n += 1; n = self.n; self.cs = self.cs + z; mu = (N0 * mu0 + self.cs) / (N0 + n)
        if mode.startswith("wh"):
            gam, pw = a1_feats._whpar(mode); tp = z.shape[-1]
            if self.cacc is None: self.cacc = N0 * (m["S0"] + mu0 @ mu0.T / tp)
            self.cacc = self.cacc + z @ z.T / tp; zs = a1_feats._isqrt(self.cacc / (N0 + n) - mu @ mu.T / tp, gam, pw) @ (z - mu)
        else:
            self.cs2 = self.cs2 + z ** 2; v2 = (N0 * (m["sd0"] ** 2 + mu0 ** 2) + self.cs2) / (N0 + n) - mu ** 2
            if mode == "ch": v2 = v2.mean(-1, keepdims=True)
            zs = (z - mu) / np.sqrt(np.clip(v2, 1e-12, None))
        clip = inp.get("clip")
        if clip: zs = np.clip(zs, -clip, clip)
        zs = zs.astype(np.float32)
        if m.get("sp") is not None:                                  # bilinear nets: spatial filters (F, C), then the mean of nb equal time bins
            f = np.concatenate([(Wk @ zs).reshape(len(Wk), m["nb"], -1).mean(-1).reshape(-1) for Wk in m["sp"]]).astype(np.float64)
        else: f = zs.reshape(-1).astype(np.float64)
        p = torch.softmax(self.linear(torch.as_tensor(f, dtype=torch.float64, device=xb.device)[None])[0], -1)
        return torch.log(p.clamp_min(1e-8)).float().expand(len(xb), 3)


class MapNP(_StdNP):
    """member of bundle C1 (xs2c_screen.py): feature blocks of the newest EA window (float32, as the scored dumps) -> causal
    standardisation with the training prior, clipped at +-6 -> numpy logistic regression; vote-only (no head). The members share
    one feature context per window (FFT, analytic band signals, field-power maps)."""
    def __init__(self, m):
        super().__init__(m); _C1_AUX.update(m["aux"])

    def forward(self, xb):
        m = self.m; x = xb[-1:].detach().double().cpu().numpy(); h = hash(x.tobytes()); c = _C1_CTX.get(m["align"])
        if c is None or c[0] != h: c = (h, c1_feats.Ctx(x, m["ch"], None, _C1_AUX)); _C1_CTX[m["align"]] = c
        f = np.concatenate([c1_feats.BLOCKS[b](c[1]) for b in m["blocks"]], 1)[0].astype(np.float32).astype(np.float64)
        z = np.clip(self._z(f), -m["clip"], m["clip"]); a = z @ m["coef"].T + m["intercept"]; a = a - a.max(); p = np.exp(a) / np.exp(a).sum()
        return torch.log(torch.as_tensor(np.clip(p, 1e-8, None), dtype=torch.float32, device=xb.device)).expand(len(xb), 3)


_build6 = build


def build(spec, n_chans, n_times):
    if spec[0] == "a1": return SlowPathNP(spec[1])
    if spec[0] == "c1": return MapNP(spec[1])
    return _build6(spec, n_chans, n_times)


# ------------------------------------------------------------------------------------------------ new (final_pack9.py: bundle M)
import m_feats  # noqa: E402  (verbatim feature code of xs6_feat.py)


class TdcNP(_StdNP):
    """member of bundle M (xs6_core.py): time-delay-covariance tangent features of the newest EA window (float32 window, float64
    features, as the scored dumps) -> causal standardisation with the training prior, clipped at +-6 -> numpy logistic regression;
    vote-only (no head)."""
    def forward(self, xb):
        m = self.m; x = xb[-1:].detach().cpu().numpy().astype(np.float64)
        f = np.concatenate([m_feats.block(b, x, a) for b, a in zip(m["blocks"], m["aux"])], 1)[0]
        z = np.clip(self._z(f), -m["clip"], m["clip"]); a = z @ m["coef"].T + m["intercept"]; a = a - a.max(); p = np.exp(a) / np.exp(a).sum()
        return torch.log(torch.as_tensor(np.clip(p, 1e-8, None), dtype=torch.float32, device=xb.device)).expand(len(xb), 3)


_build8 = build


def build(spec, n_chans, n_times):
    if spec[0] == "m1": return TdcNP(spec[1])
    return _build8(spec, n_chans, n_times)


# ------------------------------------------------------------------------------------------------ new (final_pack9.py: buffer selection)
def _hf_desc(x):
    """30-45 / 45-58 Hz log power per channel of one raw window (C, T) in the training channel order (xsh_core.JobNets.sim_feats "simh")."""
    xc = x - x.mean(-1, keepdim=True); Fq = torch.fft.rfft(xc * torch.hann_window(x.shape[-1], periodic=False, device=x.device), dim=-1).abs() ** 2
    fr = torch.fft.rfftfreq(x.shape[-1], 1 / 120.0).to(x.device)
    return torch.cat([torch.log(Fq[..., (fr >= a) & (fr < b)].mean(-1) + 1e-12) for a, b in ((30, 45), (45, 58))], -1).double().cpu().numpy()


class _BufSel:
    """which delivered windows share the batch-norm batch with the newest one (xsh_core.buffers, kinds "simh" and "auth"): causal,
    label-free, uses only the raw windows of the current session; reset with the session."""
    def __init__(self, mode, K):
        self.kind = mode.rstrip("0123456789"); self.K = int(K); self.F = np.empty((0, 0)); self.n = 0; self.rs = 0.0; self.rn = 0; self.sel = []
        assert self.kind in ("simh", "auth"), mode

    def step(self, x):
        f = _hf_desc(x); p = self.n; K = self.K
        if p == len(self.F):
            G = np.empty((max(64, 2 * p), len(f)))
            if p: G[:p] = self.F[:p]
            self.F = G
        self.F[p] = f; self.n = p + 1; prev = np.arange(p)[::-1]                    # delivered before p, latest first
        dist = ((self.F[prev] - f) ** 2).sum(1); sel = prev[np.argsort(dist, kind="stable")][:K - 1]
        if self.kind == "auth":
            if p >= 2 * K: self.rs += (dist.mean() - dist[:K - 1].mean()) / (dist.mean() - np.sort(dist)[:K - 1].mean() + 1e-9); self.rn += 1
            if self.rn >= 16 and self.rs / self.rn > 0.15: sel = prev[:K - 1]         # the stream looks chronological: the last K - 1 windows
        self.sel.append(sel); return sel


def _gather(hist, sel): return torch.stack([hist[int(i)] for i in sel[::-1]] + [hist[-1]])   # newest window last, as the b16 buffer


_reset4_9 = FinalStream4.reset_state


def _reset9(self):
    _reset4_9(self); m = getattr(self, "bufmode", "b16"); self._bsel = None if m == "b16" else _BufSel(m, self.chunk); self._he = []; self._hr = []


FinalStream4.reset_state = _reset9
_predict4_b16 = _predict4


@torch.no_grad()
def _predict4_sel(self, X):
    """FinalStream4.predict with the selected buffer (bufmode b16: the unchanged original)."""
    if getattr(self, "_bsel", None) is None: return _predict4_b16(self, X)
    out = []
    for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
        if self.perm is not None: x = x[self.perm]
        xc = x - x.mean(-1, keepdim=True); self.acc = self.acc + xc @ xc.T / x.shape[-1]; self.t += 1; sel = self._bsel.step(x)
        self._he.append(_inv_sqrt(self.acc / (self.n0 + self.t)) @ x); xe = _gather(self._he, sel); xr = None
        if self.lacc is not None:
            self.lacc = self.lacc + shrunk_logcov(x.double()[None], self.lam)[0]
            self._hr.append(_fn(_fn(self.lacc / (self.n0 + self.t), torch.exp), torch.rsqrt).float() @ x); xr = _gather(self._hr, sel)
        P = torch.stack([self._fwd(n, xe if a == "ea" else xr).softmax(-1) for n, a in zip(self.nets, self.aligns)]).double().cpu().numpy()
        Z = {i: T.normalize(self.feat[i]["f"].flatten().double().cpu().numpy()) for i in self.info["W0"]}
        out.append(int(self.adapter.step(P, Z).argmax()))
    return torch.as_tensor(out, device=self.dev)


_predict4 = _predict4_sel                                           # _predict7 (final_pack7) calls the module-level name
_member_probs_b16 = RecStream.member_probs


@torch.no_grad()
def _member_probs_sel(self, x, sel=None):
    """RecStream.member_probs with the selected buffer (sel = the main stream's selection for this window; None: the original)."""
    if sel is None: return _member_probs_b16(self, x)
    xc = x - x.mean(-1, keepdim=True); self.t += 1
    self.acc = self.decay * self.acc + xc @ xc.T / x.shape[-1]; self.wsum = self.decay * self.wsum + 1.0
    h = self.__dict__.setdefault("_h9", []); h.append(B._inv_sqrt(self.acc / self.wsum) @ x); xb = _gather(h, sel); out = []
    shifts = [int(v) for v in os.environ.get("FX_TTA", "0").split(",")]; shifts = [v for v in shifts if v != 0] + [0]
    for i in range(len(self.nets)):
        p = torch.stack([self._fwd(self.nets[i], torch.roll(xb, v, -1)).softmax(-1) for v in shifts]).mean(0)
        out.append(torch.stack([p, self._t3a(i, p) if self.sup[i] is not None else p]))
    return torch.stack(out).cpu().numpy()


RecStream.member_probs = _member_probs_sel
_expert_b16 = FinalStream5._expert


def _expert9(self, a):
    """FinalStream5._expert; the experts are streamed with the buffer selection of the main stream."""
    if getattr(self, "_bsel", None) is None: return _expert_b16(self, a)
    if a not in self.xs: self.xs[a] = [RecStream(self.st.experts[a], self.R0, self.dev, "dump", n0=self.n0, chunk=self.chunk), 0]
    rec, done = self.xs[a]
    for u in range(done, len(self.raw)): p = rec.member_probs(self.raw[u], self._bsel.sel[u])
    self.xs[a][1] = len(self.raw); return p[:, 1].astype(np.float64).mean(0)


FinalStream5._expert = _expert9
_load5_9 = load5


def load5(d, meta, tables=True):
    s = _load5_9(d, meta, tables); m = str(torch.load(os.path.join(str(d), "final_bufmode.pt"), map_location="cpu", weights_only=False)["bufmode"])
    assert m in ("b16", "simh16", "auth16"), m
    if m != "b16": s.bufmode = m; s.reset_state()
    return s


# ------------------------------------------------------------------------------------------------ new (final_pack9.py: bundle M, shared computation)
_M_SHARE = True                                                     # False: every member computes its own features (the first R5 builds)
_M_THREADS = 1                                                      # BLAS / LAPACK threads while the bundle's features are computed (0: leave as is)
_M_REG = {}                                                         # member name -> (blocks, aux), filled by build()
_M_CACHE = [None, None]                                             # (buffer tensor of the current window, {member name: features})
_M_TPC = [None]


def _m_all(xb):
    """features of ALL bundle-M members for the newest window, computed once: one FFT of the window, one band-passed signal per
    band (m_feats.Ctx), the members' small covariance / eigen-decompositions with the BLAS pools at _M_THREADS threads."""
    x = xb[-1:].detach().cpu().numpy().astype(np.float64); c = m_feats.Ctx(x); lim = None
    if _M_THREADS > 0:
        if _M_TPC[0] is None:
            try: import threadpoolctl; _M_TPC[0] = threadpoolctl.ThreadpoolController()
            except Exception: _M_TPC[0] = False                         # noqa: BLE001
        if _M_TPC[0]:
            try: lim = _M_TPC[0].limit(limits=_M_THREADS)
            except Exception: _M_TPC[0] = False                         # noqa: BLE001
    try: return {n: np.concatenate([m_feats.block_ctx(b, c, a) for b, a in zip(bl, au)], 1)[0] for n, (bl, au) in _M_REG.items()}
    finally:
        if lim is not None: lim.restore_original_limits()


_tdc_forward9 = TdcNP.forward


def _tdc_forward_shared(self, xb):
    m = self.m
    if not _M_SHARE or m["name"] not in _M_REG: return _tdc_forward9(self, xb)
    if _M_CACHE[0] is not xb: _M_CACHE[1] = _m_all(xb); _M_CACHE[0] = xb
    z = np.clip(self._z(_M_CACHE[1][m["name"]]), -m["clip"], m["clip"]); a = z @ m["coef"].T + m["intercept"]; a = a - a.max(); p = np.exp(a) / np.exp(a).sum()
    return torch.log(torch.as_tensor(np.clip(p, 1e-8, None), dtype=torch.float32, device=xb.device)).expand(len(xb), 3)


TdcNP.forward = _tdc_forward_shared
_build9s = build


def build(spec, n_chans, n_times):
    if spec[0] == "m1": _M_REG[spec[1]["name"]] = (list(spec[1]["blocks"]), spec[1]["aux"])
    return _build9s(spec, n_chans, n_times)


# ------------------------------------------------------------------------------------------------ S0 fast inference (final_fast.py)
# Appended to a package's final_lib.py by backbone/final_fast.py (2026-11-14). Nothing above this line is changed. The block only
# replaces HOW the same quantities are computed; final_lib.fast(model, meta) switches a loaded model to these paths and every path
# is switched on only after a self-test at load time (otherwise the original code keeps running).
import math as _math
import warnings as _warnings

_FAST_TOL = 1e-4                                                    # self-test: max |softmax difference| / relative head-feature difference


def _plain_fwd(n, xb):
    try: return n(xb)[-1]
    except ValueError:
        set_adabn(n, False); o = n(xb)[-1]; set_adabn(n, True); return o


# ---- JMNet members with the same architecture and the same input: one grouped network ---------------------------------------------
class _JMGroup:
    """K JMNet members (zoo.JMNet, plain or inside SegNet / ViewNet) as ONE network. Per window a JMNet runs ~245 small GPU
    operations and its time is the launch overhead of those operations, not their arithmetic; the group runs the same arithmetic
    with a fraction of the launches:
      * the Morlet kernels (a constant of the trained network that CWConv.forward rebuilt on every call) are built once per session,
      * the filter banks of all members and bands are ONE conv1d; its output is kept for the last `chunk` windows, so only the
        newest window is filtered (a buffered window never changes after it was aligned),
      * the first and second convolution of all members x bands are grouped convolutions, BatchNorm (batch statistics, AdaBN) runs
        over the concatenated channels, activations / pooling run on the concatenated tensor,
      * the squeeze-excitation MLPs, the global-branch convolution and the heads are still called per member (the member's own
        modules, so the head hooks see the features as before), because their batched forms round differently.
    Every operation is the one the separate networks perform, on the same numbers, at the same batch size."""

    def __init__(self, nets, chunk, gconv=True):
        self.gconv = bool(gconv)                                        # grouped convolutions once the buffer is full
        with torch.no_grad(): self._build(nets, chunk)

    def _build(self, nets, chunk):
        self.nets = list(nets); self.chunk = int(chunk); self.K = K = len(nets); n0 = nets[0]; name = type(n0).__name__
        self.kind = "view" if name == "ViewNet" else "seg" if name == "SegNet" else "plain"
        self.js = js = [getattr(n, "net", n) for n in nets]; j = js[0]; self.nb = nb = len(j.cwconv_list); self.nk = j.n_kernels; self.G = K * nb
        self.seg = (n0.a, n0.b) if self.kind == "seg" else None; self.W = tuple(n0.W) if self.kind == "view" else None
        cws = [cw for q in js for cw in q.cwconv_list]; c0 = cws[0]; ks = []
        assert all(type(q).__name__ == "JMNet" and len(q.cwconv_list) == nb and q.n_kernels == self.nk and isinstance(q.linear, nn.Linear) for q in js)
        assert all((not cw.analytic) and (cw.kernel_size, cw.omega, cw.rate) == (c0.kernel_size, c0.omega, c0.rate) for cw in cws)
        assert all(((n.a, n.b) if self.kind == "seg" else None) == self.seg for n in nets)
        for cw in cws:                                                  # the kernel exactly as CWConv.forward builds it
            M = cw.kernel_size; t = torch.arange(M, device=cw.a_.device, dtype=torch.float32) - (M - 1.0) / 2
            s = (cw.rate * cw.omega) / (torch.clamp(cw.a_, min=1e-7) * 2 * _math.pi); t = t / s
            env = torch.exp(-0.5 * t ** 2) * _math.pi ** (-0.25) * torch.sqrt(1 / s)
            ks.append((torch.cos(cw.omega * t) * env).view(-1, 1, M))
        self.wcw = torch.cat(ks); self.pad = (c0.kernel_size - 1) // 2
        self.blks = blks = [b for q in js for b in q.sstfb_list]; cat = torch.cat
        assert all(type(b).__name__ == "ConvBlock" for b in blks)

        def stage(seqs):                                                # (conv weight, bias, stride), (bn weight, bias, eps), slope, pool
            cv, bn, act, pool = [q[0] for q in seqs], [q[1] for q in seqs], seqs[0][2], seqs[0][3]
            assert all(isinstance(c, nn.Conv2d) and c.padding == (0, 0) and c.dilation == (1, 1) and c.groups == 1 and c.stride == cv[0].stride for c in cv)
            assert all(isinstance(b, nn.BatchNorm2d) and b.eps == bn[0].eps and b.training for b in bn)
            assert isinstance(act, nn.LeakyReLU) and isinstance(pool, nn.MaxPool2d) and pool.padding == 0 and pool.stride == pool.kernel_size
            return (cat([c.weight for c in cv]), cat([c.bias for c in cv]), cv[0].stride), (cat([b.weight for b in bn]), cat([b.bias for b in bn]), bn[0].eps), act.negative_slope, pool.kernel_size
        self.s0 = stage([b.Conv_0 for b in blks]); self.s1 = stage([b.Conv_1 for b in blks]); self.sg = stage([q.global_branch for q in js])
        ses = [q.global_se for q in js] + [b.chan_atten1 for b in blks] + [b.chan_atten2 for b in blks]
        assert all(len(m.mlp) == 3 and isinstance(m.mlp[1], nn.ReLU) for m in ses)
        self.se1 = [(b.chan_atten1.mlp[0], b.chan_atten1.mlp[2]) for b in blks]; self.se2 = [(b.chan_atten2.mlp[0], b.chan_atten2.mlp[2]) for b in blks]
        self.seg_ = [(q.global_se.mlp[0], q.global_se.mlp[2]) for q in js]
        self.ring = []; self.key = None; self.out = None; self.dead = False

    @staticmethod
    def _se(x, lins):
        """SEBlock.forward of every group: relu(m * x + x), m = sigmoid(mlp(mean over time))."""
        B = x.shape[0]; c = x.shape[1] // len(lins); m = x.mean((2, 3))
        h = torch.relu(torch.stack([l1(m[:, g * c:(g + 1) * c]) for g, (l1, l2) in enumerate(lins)], 1))
        m = torch.sigmoid(torch.stack([l2(h[:, g]) for g, (l1, l2) in enumerate(lins)], 1)).view(B, -1, 1, 1)
        return torch.relu(m * x + x)

    @staticmethod
    def _bnpool(x, st):
        return F.max_pool2d(F.leaky_relu(F.batch_norm(x, None, None, st[1][0], st[1][1], True, 0.0, st[1][2]), st[2]), st[3])

    def front(self, x):
        """x (B, C, T) aligned windows -> the filter-bank output of every member and band, (B, G * C, n_kernels, T')."""
        B, C, T = x.shape; y = F.conv1d(x.reshape(B * C, 1, T), self.wcw, padding=self.pad)
        return y.view(B, C, self.G, self.nk, -1).permute(0, 2, 1, 3, 4).reshape(B, self.G * C, self.nk, -1)

    def tail(self, y, grouped):
        """filter-bank outputs of the buffered windows (L, G * C, n_kernels, T') -> logits (K, L, 3); the head hooks see the features.
        grouped=False (buffer still filling): the two convolutions are called per member x band with the member's own modules,
        because the convolution library picks its algorithm (and with it the rounding) from the batch size; with the full buffer the
        grouped convolution returns the same bits as the separate ones (checked by the self-test at load)."""
        K, G, js = self.K, self.G, self.js; s0, s1, sg = self.s0, self.s1, self.sg; grouped = grouped and self.gconv
        if grouped: x = F.conv2d(y, s0[0][0], s0[0][1], stride=s0[0][2], groups=G)
        else: c = y.shape[1] // G; x = torch.cat([b.Conv_0[0](y[:, g * c:(g + 1) * c]) for g, b in enumerate(self.blks)], 1)
        low = self._se(self._bnpool(x, s0), self.se1)
        if grouped: x = F.conv2d(low, s1[0][0], s1[0][1], stride=s1[0][2], groups=G)
        else: c = low.shape[1] // G; x = torch.cat([b.Conv_1[0](low[:, g * c:(g + 1) * c]) for g, b in enumerate(self.blks)], 1)
        high = self._se(self._bnpool(x, s1), self.se2); c = low.shape[1] // K
        g = torch.cat([q.global_branch[0](low[:, k * c:(k + 1) * c]) for k, q in enumerate(js)], 1)
        g = self._se(self._bnpool(g, sg), self.seg_); ch = high.shape[1] // K; cg = g.shape[1] // K
        return torch.stack([q.linear(torch.cat([high[:, k * ch:(k + 1) * ch], g[:, k * cg:(k + 1) * cg]], 1).flatten(1)) for k, q in enumerate(js)])

    def _prep(self, x): return x if self.seg is None else x[..., self.seg[0]:self.seg[1]]

    def run(self, xb, memo):
        """outputs of the K members for the buffer xb, as FinalStream._fwd returns them for each: self.out (K, 3)."""
        last = self.key; L = xb.shape[0]; cont = False
        if last is not None and L > 1 and L == min(last.shape[0] + 1, self.chunk) and last.shape[1:] == xb.shape[1:]:
            mk = (id(xb), id(last)); hit = memo.get(mk)                 # is xb the previous buffer shifted by one window?
            if hit is None:
                if len(memo) > 8: memo.clear()
                hit = memo[mk] = (bool(torch.equal(xb[:-1], last[-(L - 1):])), xb, last)
            cont = hit[0]
        if not cont: self.ring = [] if L == 1 else list(self.front(self._prep(xb[:-1])).split(1))
        new = self._prep(xb[-1:])
        if self.kind == "view":                                         # ViewNet.forward (eval branch): [A-only, B-only, buffer]
            a = new.clone(); a[..., 240:] = 0; b = new.clone(); b[..., :240] = 0; y = self.front(torch.cat([a, b, new])); self.ring.append(y[2:])
            del self.ring[:-self.chunk]; out = self.tail(torch.cat([y[:2]] + self.ring), len(self.ring) == self.chunk)
            p = sum(w * o.softmax(-1) for w, o in zip(self.W, (out[:, -1], out[:, 0], out[:, 1]))) / sum(self.W); self.out = p.clamp_min(1e-8).log()
        else:
            self.ring.append(self.front(new)); del self.ring[:-self.chunk]; self.out = self.tail(torch.cat(self.ring), len(self.ring) == self.chunk)[:, -1]
        self.key = xb


def _jm_sig(n):
    j = getattr(n, "net", n); w = type(n).__name__
    if type(j).__name__ != "JMNet" or w not in ("JMNet", "SegNet", "ViewNet"): return None
    return (w, (n.a, n.b) if w == "SegNet" else None, tuple((k, tuple(v.shape)) for k, v in j.state_dict().items()), tuple(cw.kernel_size for cw in j.cwconv_list))


def _jm_groups(nets0, tags, n_chans, n_times, device, chunk, tol=_FAST_TOL):
    """groups of JMNet members (same wrapper, segment, architecture, tag = input alignment) whose grouped forward reproduces the
    separate forwards on random buffers (filling up to the real buffer length, then sliding) -> list of (member indices, max difference,
    grouped convolutions allowed). Bit-identical output is preferred: if the grouped convolutions change any bit, the group is tested again
    with per-member convolutions."""
    sig = {}
    for i, n in enumerate(nets0):
        s = _jm_sig(n)
        if s is not None: sig.setdefault((s, tags[i]), []).append(i)
    out = []; nwin = chunk + 2; X = torch.randn(nwin, n_chans, n_times, generator=torch.Generator().manual_seed(1234)).to(device)

    def trial(idx, gconv):
        sets = [[set_adabn(copy.deepcopy(nets0[i]), True) for i in idx] for _ in range(2)]; box = [[{} for _ in idx] for _ in range(2)]
        for ns, bs in zip(sets, box):
            for n, bx in zip(ns, bs): head_of(n).register_forward_hook(lambda m, i, o, bx=bx: bx.__setitem__("f", i[0][-1].detach()))
        g = _JMGroup(sets[1], chunk, gconv); memo = {}; buf = []; d = 0.0
        for t in range(nwin):
            buf = (buf + [X[t]])[-chunk:]; xb = torch.stack(buf)
            a = torch.stack([_plain_fwd(n, xb) for n in sets[0]]).softmax(-1); g.run(xb, memo); d = max(d, float((a - g.out.softmax(-1)).abs().max()))
            for b0, b1 in zip(*box): d = max(d, float((b0["f"] - b1["f"]).abs().max() / (b0["f"].abs().max() + 1e-12)))
        return d

    with torch.no_grad():
        for idx in sig.values():
            try:
                d = trial(idx, True); gconv = True
                if d != 0.0:                                            # grouped convolutions round differently here: per-member convolutions
                    d2 = trial(idx, False)
                    if d2 < d: d, gconv = d2, False
                if d <= tol: out.append((idx, d, gconv))
                else: _warnings.warn(f"fast inference: JMNet group {idx} differs by {d:.1e}; these members keep the original forward")
            except Exception as err:                                   # noqa: BLE001  (any failure = keep the original forward)
                _warnings.warn(f"fast inference: JMNet group {idx} keeps the original forward ({err!r})")
    return out


# ---- parameter-free front ends that several members apply to the same input: computed once ----------------------------------------
class _SharedCall:
    """fn(x) for a function without trainable state (FBCNet's FIR filter bank, the STFT / wavelet image): members of one class
    (identical filters and bit-identical outputs, checked at load) that get the same input tensor share one evaluation."""
    def __init__(self, fn, cache, tag): self.fn, self.cache, self.tag = fn, cache, tag

    def __call__(self, x):
        b = x._base if x._base is not None else x; key = (self.tag, id(b), tuple(x.shape), x.storage_offset(), x.stride())
        hit = self.cache.get(key)
        if hit is not None and hit[0] is b: return hit[1]
        v = self.fn(x)
        if len(self.cache) > 16: self.cache.clear()
        self.cache[key] = (b, v); return v


def _front_of(n):
    """(kind, owner module, attribute, tensors that define the function) of a member's shareable front end, or None."""
    j = getattr(n, "net", n); name = type(j).__name__
    if name == "FBCNet" and hasattr(j, "spectral_filtering"):
        sf = j.spectral_filtering; ps = [p for _, p in sorted(sf.named_parameters())] + [b for _, b in sorted(sf.named_buffers())]
        return None if any(p.requires_grad for p in ps) else ("fb", sf, "forward", ps)
    if name in ("Spec2D", "CWT2D"): return (name, j, "image", [b for k, b in sorted(j.named_buffers()) if k in ("win", "k")])
    return None


def _front_classes(nets0, n_chans, n_times, device):
    """per member: class id of its front end (None = not shared). Two members are in one class if the defining tensors are equal
    AND the two front ends return bit-identical outputs on a random buffer."""
    reps = []; out = []; X = torch.randn(3, n_chans, n_times, generator=torch.Generator().manual_seed(4321)).to(device)
    with torch.no_grad():
        for n in nets0:
            c = None
            try:
                f = _front_of(n)
                if f is not None:
                    x = X[..., n.a:n.b] if type(n).__name__ == "SegNet" else X; y = getattr(f[1], f[2])(x)
                    for ci, (kind, ps, xs, ys) in enumerate(reps):
                        same = kind == f[0] and len(ps) == len(f[3]) and all(p.shape == q.shape and torch.equal(p, q) for p, q in zip(ps, f[3]))
                        if same and (xs != tuple(x.shape) or torch.equal(ys, y)): c = ci; break
                    if c is None: reps.append((f[0], f[3], tuple(x.shape), y)); c = len(reps) - 1
            except Exception: c = None                                  # noqa: BLE001
            out.append(c)
    return out


def _cheb_cached(n):
    """DGCNN.cheb with the Chebyshev polynomials of the (fixed) learned adjacency built once per session, not twice per window."""
    with torch.no_grad():
        A = F.relu(n.A); A = (A + A.T) / 2; d = A.sum(1).clamp_min(1e-6).rsqrt(); L = d[:, None] * A * d[None, :]
        Ts = [torch.eye(n.nc, device=n.A.device), L]
        while len(Ts) < n.K: Ts.append(2 * L @ Ts[-1] - Ts[-2])
    return lambda h, th: sum(torch.einsum("ij,bjf,fg->big", Ts[k], h, th[k]) for k in range(n.K))


def _install(self, nets, groups, fronts, ident):
    """per-session set-up on the fresh member copies `nets`: grouped JMNets, shared front ends, cached constants."""
    self._jg = {}; self._fmemo = {}; self._fcache = {}; self._fident = ident
    for idx, _, gconv in groups or []:
        try:
            g = _JMGroup([nets[i] for i in idx], self.chunk, gconv)
            for k, i in enumerate(idx): self._jg[id(nets[i])] = (g, k)
        except Exception as err: _warnings.warn(f"fast inference: group {idx} not built ({err!r})")   # noqa: BLE001
    for n, c in zip(nets, fronts or []):
        j = getattr(n, "net", n)
        if c is not None: f = _front_of(n); setattr(f[1], f[2], _SharedCall(getattr(f[1], f[2]), self._fcache, c))
        if type(j).__name__ == "DGCNN" and hasattr(j, "cheb"): j.cheb = _cheb_cached(j)


def _group_fwd(self, n, xb, fwd0):
    e = getattr(self, "_jg", {}).get(id(n))
    if e is None or e[0].dead: return fwd0(self, n, xb)
    g, k = e
    if not (xb is g.key or (not self._fident and g.key is not None and g.key.shape == xb.shape and torch.equal(g.key, xb))):
        try: g.run(xb, self._fmemo)
        except Exception as err:                                       # noqa: BLE001  (original path from here on)
            g.dead = True; _warnings.warn(f"fast inference: a JMNet group fell back to the original forward ({err!r})"); return fwd0(self, n, xb)
    return g.out[k]


# ---- FinalStream ------------------------------------------------------------------------------------------------------------------
_FS_reset0, _FS_fwd0 = FinalStream.reset_state, FinalStream._fwd


def _FS_reset(self):
    _FS_reset0(self); fs = getattr(self, "_fast", None); self._jg = {}
    if fs:
        with torch.no_grad(): _install(self, self.nets, fs["groups"], fs["fronts"], True)
        self.feat = _FeatBoxes(self.feat)


def _FS_fwd(self, n, xb): return _group_fwd(self, n, xb, _FS_fwd0)


def _FS_deepcopy(self, memo):
    """the harness copies the loaded model for every session and then calls reset_state(), which rebuilds the per-session member
    copies from nets0. With the fast paths on, the copy therefore skips the per-session members (rebuilt anyway) and shares nets0
    (never modified after load); everything else is copied as before."""
    new = self.__class__.__new__(self.__class__); memo[id(self)] = new; lean = bool(getattr(self, "_fast", None))
    for k, v in self.__dict__.items():
        if lean and k in ("nets", "feat"): new.__dict__[k] = []
        elif lean and k in ("_jg", "_fmemo", "_fcache"): new.__dict__[k] = {}
        elif lean and k in ("nets0", "_fast"): new.__dict__[k] = v
        else: new.__dict__[k] = copy.deepcopy(v, memo)
    return new


# ---- experts (fx.EnsStream / RecStream of the routing package): the same grouping -------------------------------------------------
_FAST_X = {}                                                        # id(first expert network of a participant) -> dict(groups, fronts)
if "EnsStream" in globals():
    _ES_reset0, _ES_fwd0 = EnsStream.reset_state, EnsStream._fwd

    def _ES_reset(self):
        _ES_reset0(self); fs = _FAST_X.get(id(self.nets0[0])) if self.nets0 else None; self._jg = {}
        if fs and len(fs["fronts"]) == len(self.nets):
            with torch.no_grad(): _install(self, self.nets, fs["groups"], fs["fronts"], False)

    def _ES_fwd(self, n, xb): return _group_fwd(self, n, xb, _ES_fwd0)

    EnsStream.reset_state = _ES_reset; EnsStream._fwd = _ES_fwd


# ---- head features: one GPU -> CPU transfer per window ------------------------------------------------------------------------------
class _LazyFeat:
    """stands in for a head-input feature tensor in `feat[i]["f"].flatten().double().cpu().numpy()`: the features of ALL members are
    moved to the CPU in one transfer the first time one of them is read (same values: float32 -> float64 is exact on either side).
    Any other use falls through to the real tensor."""
    __slots__ = ("o", "i")
    def __init__(self, o, i): self.o, self.i = o, i
    def flatten(self): return self
    def double(self): return self
    def cpu(self): return self
    def detach(self): return self
    def numpy(self): return self.o.fetch(self.i)
    def __getattr__(self, k): return getattr(self.o.src[self.i]["f"], k)


class _Box:
    """read-only view of one head-hook box; ["f"] gives the lazy feature."""
    __slots__ = ("o", "i")
    def __init__(self, o, i): self.o, self.i = o, i
    def __getitem__(self, k): return _LazyFeat(self.o, self.i) if k == "f" else self.o.src[self.i][k]
    def __contains__(self, k): return k in self.o.src[self.i]
    def get(self, k, d=None): return self[k] if k in self else d


class _FeatBoxes(list):
    """the list `feat` of per-member boxes that the head hooks write to (box["f"] = feature tensor), read in one transfer per window."""
    def __init__(self, boxes):
        super().__init__(_Box(self, i) for i in range(len(boxes))); self.src = list(boxes); self.seen = {}; self.cache = {}

    def fetch(self, i):
        if self.seen.get(i) is not self.src[i]["f"]:                    # a new window: the hooks have stored new tensors
            ids = [j for j, b in enumerate(self.src) if "f" in b]; fl = [self.src[j]["f"].flatten() for j in ids]
            big = torch.cat(fl).double().cpu().numpy(); self.cache = {}; self.seen = {}; p = 0
            for j, f in zip(ids, fl): q = p + f.numel(); self.cache[j] = big[p:q]; self.seen[j] = self.src[j]["f"]; p = q
        return self.cache[i]


# ---- classical members (CPU) -------------------------------------------------------------------------------------------------------
_feat_classical0, _np_analytic0 = feat_classical, np_analytic
_AN_MASK, _AN_LAST = {}, []


def _np_analytic_fast(X):
    """np_analytic with the band masks built once (they depend on the window length only) and the result shared by the classical
    members that get the same window (same input values -> the same analytic signal; the cached array is only read)."""
    for Xc, Z in _AN_LAST:
        if Xc.shape == X.shape and np.array_equal(Xc, X): return Z
    m = _AN_MASK.get(X.shape[-1])
    if m is None: m = _AN_MASK[X.shape[-1]] = band_masks(X.shape[-1]).numpy()
    Z = np.fft.ifft(np.fft.fft(X, axis=-1)[:, None] * m[None, :, None, :], axis=-1)
    _AN_LAST.append((np.array(X, copy=True), Z)); del _AN_LAST[:-2]
    return Z


def _ts_feats(Xa):
    """fx_tslr.feats with the band covariance as a BLAS product (was np.einsum("nct,ndt->ncd")): same quantity, ~1e-16 relative."""
    import fx_tslr as _ft
    from scipy.signal import sosfiltfilt
    out = []
    for sos in _ft.SOS:
        Xf = np.ascontiguousarray(sosfiltfilt(sos, Xa, axis=-1)); Cv = Xf @ Xf.transpose(0, 2, 1) / Xf.shape[-1]
        n = Cv.shape[-1]; tr = np.trace(Cv, axis1=1, axis2=2)[:, None, None]
        Cv = 0.9 * Cv + 0.1 * tr / n * np.eye(n)
        w, V = np.linalg.eigh(Cv); L = (V * np.log(w)[:, None, :]) @ V.transpose(0, 2, 1)
        _ft.IU = _ft.IU or np.triu_indices(n); coef = np.where(_ft.IU[0] == _ft.IU[1], 1.0, np.sqrt(2))
        out.append(L[:, _ft.IU[0], _ft.IU[1]] * coef)
    return np.concatenate(out, 1)


def _feat_classical_fast(name, Xa, ctx):
    if name == "ts": return _ts_feats(Xa)
    if name == "fbcsp":                                                # was np.einsum("fc,nct->nft") per band
        Z = np.ascontiguousarray(np_analytic(Xa).real); out = []
        for b in range(len(BANDS)):
            Y = np.ascontiguousarray(ctx["csp"][b]) @ Z[:, b]; out.append(np.log(Y.var(-1) + 1e-6))
        return np.concatenate(out, 1)
    return _feat_classical0(name, Xa, ctx)


# ---- adapter operators (CPU): the same arithmetic without re-building the session history every window -----------------------------
class _Hist:
    """the last N rows of a session history as ONE contiguous array (replaces a python list that was np.stack-ed every window)."""
    __slots__ = ("N", "buf", "a", "n")
    def __init__(self, N, d): self.N = int(N); self.buf = np.empty((2 * self.N, d)); self.a = 0; self.n = 0

    def append(self, v):
        if self.a + self.n == len(self.buf): self.buf[:self.n] = self.buf[self.a:self.a + self.n]; self.a = 0
        self.buf[self.a + self.n] = v; self.n += 1
        if self.n > self.N: self.a += 1; self.n -= 1

    def view(self): return self.buf[self.a:self.a + self.n]


def _patch_ops():
    import tta_ops as _TO
    CP = _TO.CProto; cp_reset0, cp_step0 = CP.reset, CP.step

    def cp_reset(self):
        cp_reset0(self); self._zb = {}; self._lb = {}

    def cp_step(self, S):
        """tta_ops.CProto.step for label="own" (the only mode of v2a / p1a); other modes run the original code."""
        if self.label != "own": return cp_step0(self, S)
        m = self._mix(S)
        for i in self.ids:
            z = S.Z[i]; r = S.R[i]; zb = self._zb.get(i)
            if zb is None: zb = self._zb[i] = _Hist(self.N, len(z)); self._lb[i] = _Hist(self.N, 3)
            lb = self._lb[i]; zb.append(z); lb.append(r)
            if lb.n < self.warm: continue
            Lm = lb.view(); A = _TO.sinkhorn(np.maximum(Lm, 1e-6)) * _TO.conf_weight(Lm, self.wconf)[:, None]
            mu = _TO.normalize(A.T @ zb.view() + self.lam * self.info["W0"][i])
            S.R[i] = m * r + (1 - m) * self._proto_post(i, r, mu @ z)

    CP.reset, CP.step = cp_reset, cp_step
    try: import tta_ops3 as _T3
    except ImportError: return
    KR = _T3.KRidge; kr_reset0 = KR.reset

    def kr_reset(self): kr_reset0(self); self._kq = None

    def kr_predict(self, zs):
        """KRidge.predict; the raw kernel row is kept for add() of the same window (it was computed twice)."""
        if self.alpha is None: return None
        n = self.nfit; k = np.zeros(n)
        for b, z in enumerate(zs): k += self.Z[b][:n] @ z
        k /= self.nb; self._kq = (zs[0], n, k) if self.nb == 1 else None
        kc = k - self.m - float(self.p @ k) + self.mm if self.center else k
        return self.ybar + kc @ self.alpha

    def kr_add(self, zs):
        n = self.n
        if n >= self.Nmax: return
        q = self._kq; self._kq = None
        if q is not None and q[1] == n and len(zs) == 1 and q[0] is zs[0]:
            z = zs[0]; k = q[2]; self.Z[0][n] = z; kk = 0.0 + float(z @ z)
        else:
            k = np.zeros(n); kk = 0.0
            for b, z in enumerate(zs):
                if n: k += self.Z[b][:n] @ z
                self.Z[b][n] = z; kk += float(z @ z)
            k = k / self.nb
        self.K[n, :n] = k; self.K[:n, n] = k; self.K[n, n] = kk / self.nb; self.n = n + 1

    KR.reset, KR.predict, KR.add = kr_reset, kr_predict, kr_add


_FAST_THREADS = 0                                                   # > 0: cap the CPU thread pools at this number (see _limit_threads)
_FAST_TPL = []


def _limit_threads(k):
    """The CPU side of the stream is thousands of small BLAS / torch calls per window; thread pools larger than a few threads only add
    wake-up overhead to them (results/xform/s0/profile.md, thread scan). Lowers (never raises) the torch intra-op pool and, if
    threadpoolctl is installed, the BLAS / OpenMP pools to k threads. Returns what was changed."""
    done = []
    try:
        if torch.get_num_threads() > k: torch.set_num_threads(k); done.append("torch")
    except Exception: pass                                              # noqa: BLE001
    try:
        import threadpoolctl
        lim = {p["prefix"]: k for p in threadpoolctl.threadpool_info() if p.get("num_threads", 1) > k and p.get("prefix")}
        if lim: _FAST_TPL.append(threadpoolctl.threadpool_limits(limits=lim)); done += sorted(lim)
    except Exception: pass                                              # noqa: BLE001
    return done


def fast(model, meta=None, verbose=False):
    """switch a loaded stream model (final_lib.load* -> FinalStream*) to the fast paths. Returns the same object. Any failure
    leaves the original paths in place."""
    try:
        if not isinstance(model, FinalStream): return model
        thr = _limit_threads(_FAST_THREADS) if _FAST_THREADS > 0 else []
        T_ = int((meta or {}).get("n_times") or 480); C_ = int(model.R0.shape[0]); dev = model.dev
        al = list(getattr(model, "aligns", ["ea"] * len(model.nets0)))
        model._fast = dict(groups=_jm_groups(model.nets0, al, C_, T_, dev, model.chunk), fronts=_front_classes(model.nets0, C_, T_, dev))
        ex = getattr(getattr(model, "st", None), "experts", None); nx = 0
        if ex and "EnsStream" in globals():
            for a, nets in ex.items():
                gs = _jm_groups(nets, ["x"] * len(nets), C_, T_, dev, model.chunk); _FAST_X[id(nets[0])] = dict(groups=gs, fronts=_front_classes(nets, C_, T_, dev)); nx += sum(len(g[0]) for g in gs)
        if verbose:
            gs = model._fast["groups"]; fr = model._fast["fronts"]
            print(f"[fast] JMNet groups {[g[0] for g in gs]} (max self-test difference {max([g[1] for g in gs] or [0.0]):.1e}, grouped convolutions {[g[2] for g in gs]}); shared front ends: "
                  f"{sum(c is not None for c in fr)} members in {len(set(c for c in fr if c is not None))} classes; grouped expert networks: {nx}; thread pools capped: {thr}", flush=True)
        model.reset_state()
    except Exception as err:                                           # noqa: BLE001  (never break the submission)
        _warnings.warn(f"fast inference disabled: {err!r}"); model.__dict__.pop("_fast", None); model.reset_state()
    return model


FinalStream.reset_state = _FS_reset; FinalStream._fwd = _FS_fwd; FinalStream.__deepcopy__ = _FS_deepcopy
feat_classical = _feat_classical_fast; np_analytic = _np_analytic_fast; _patch_ops()


# ------------------------------------------------------------------------------------------------ fast inference: TF32 fallback (final_pack9.py)
# On GPUs where cuDNN runs convolutions in TF32 (10-bit mantissa; e.g. RTX 3090 with torch's default cudnn.allow_tf32 = True) the
# grouped JMNet path and the separate networks round differently (about 1e-3), the self-test of fast() rejects every group and the
# original forward keeps running. With cudnn.allow_tf32 = False (plain float32 convolutions) the two paths are bit-identical there.
# fast() therefore retries the self-test once with TF32 convolutions off and keeps that setting only if EVERY JMNet group then
# reproduces its separate networks exactly (difference 0); otherwise TF32 is switched back on and nothing changes.
_fast_tf0 = fast


def _jm_state(model):
    fs = getattr(model, "_fast", None) or {}; gs = fs.get("groups") or []
    return sum(len(g[0]) for g in gs), sum(_jm_sig(n) is not None for n in model.nets0), max([g[1] for g in gs] or [0.0])


def fast(model, meta=None, verbose=False):
    model = _fast_tf0(model, meta, verbose)
    try:
        if not isinstance(model, FinalStream) or not str(model.dev).startswith("cuda") or not torch.backends.cudnn.allow_tf32: return model
        n, tot, d = _jm_state(model)
        if n == tot: return model                                      # every JMNet member is already on the grouped path
        torch.backends.cudnn.allow_tf32 = False
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore"); model = _fast_tf0(model, meta, verbose)
        n2, tot2, d2 = _jm_state(model)
        if n2 == tot2 and d2 == 0.0: _warnings.warn(f"fast inference: grouped JMNet path enabled with cudnn.allow_tf32 = False ({n2} members, self-test difference 0)")
        else: torch.backends.cudnn.allow_tf32 = True; model = _fast_tf0(model, meta, verbose)
    except Exception as err:                                           # noqa: BLE001  (never break the submission)
        torch.backends.cudnn.allow_tf32 = True; _warnings.warn(f"fast inference: TF32 fallback skipped ({err!r})")
    return model
