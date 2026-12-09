"""Conditional generative models for EEG windows (DG campaign, 2026-10-16): flow matching and DDPM on a 1D U-Net.

Trained per (dataset, outer round) on that round's TRAINING windows only (no test participant is ever seen), in the
classifier's input space (per-session Euclidean-aligned windows, divided by one global scale). Conditioning:
class (3) and a soft participant mixture w (convex weights over the round's training participants), with
classifier-free-guidance dropout. Sampling with a mixture of two training participants creates "virtual participants".

  kinds: fm_mix (flow matching, class + participant mixture) | fm_cls (flow matching, class only)
         ddpm_mix (DDPM v-prediction, cosine schedule, DDIM sampling with x0 clipping, class + participant mixture)
"""
import math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


def temb(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None] * 1000 * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class Res(nn.Module):
    def __init__(self, cin, cout, cdim):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv1d(cin, cout, 5, padding=2)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv1d(cout, cout, 5, padding=2)
        self.film = nn.Linear(cdim, 2 * cout); self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, c):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.film(c).chunk(2, -1)
        h = self.n2(h) * (1 + s[..., None]) + b[..., None]
        return self.c2(F.silu(h)) + self.skip(x)


class UNet1D(nn.Module):
    def __init__(self, n_ch, n_sub, base=64, mults=(1, 2, 2), cdim=256):
        super().__init__()
        self.cdim, self.n_sub = cdim, n_sub
        self.t_mlp = nn.Sequential(nn.Linear(cdim, cdim), nn.SiLU(), nn.Linear(cdim, cdim))
        self.y_emb = nn.Embedding(4, cdim)                          # 3 classes + null
        self.s_emb = nn.Parameter(torch.randn(n_sub, cdim) * 0.02)   # participant embeddings (mixed by w)
        self.inp = nn.Conv1d(n_ch, base, 3, padding=1)
        chs = [base * m for m in mults]; self.down, self.up = nn.ModuleList(), nn.ModuleList(); c = base
        for co in chs:
            self.down.append(nn.ModuleList([Res(c, co, cdim), Res(co, co, cdim), nn.Conv1d(co, co, 4, stride=2, padding=1)])); c = co
        self.mid = nn.ModuleList([Res(c, c, cdim), Res(c, c, cdim)])
        for co in reversed(chs):
            self.up.append(nn.ModuleList([nn.ConvTranspose1d(c, co, 4, stride=2, padding=1), Res(2 * co, co, cdim), Res(co, co, cdim)])); c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv1d(c, n_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t, y, w):
        c = self.t_mlp(temb(t, self.cdim)) + self.y_emb(y) + w @ self.s_emb
        h = self.inp(x); skips = []
        for r1, r2, dn in self.down:
            h = r2(r1(h, c), c); skips.append(h); h = dn(h)
        for r in self.mid: h = r(h, c)
        for upc, r1, r2 in self.up:
            h = upc(h); h = r2(r1(torch.cat([h, skips.pop()], 1), c), c)
        return self.out(h)


class Gen:
    """kind in fm_mix | fm_cls | ddpm_mix."""

    def __init__(self, kind, n_ch, n_sub, device, T=480):
        self.kind, self.device, self.n_sub, self.clip = kind, device, n_sub, 6.0
        self.net = UNet1D(n_ch, n_sub).to(device)
        self.ema = UNet1D(n_ch, n_sub).to(device); self.ema.load_state_dict(self.net.state_dict()); self.ema.requires_grad_(False)
        if kind.startswith("ddpm"):
            s = 0.008; steps = torch.arange(1001, dtype=torch.float64) / 1000
            ab = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2; ab = ab / ab[0]
            self.abar = ab[1:].clamp(1e-5, 1).float().to(device)       # alpha-bar for t = 1..1000

    def cond(self, y, w, drop):
        y = y.clone(); w = w.clone()
        if self.kind == "fm_cls": w = torch.zeros_like(w)
        if drop > 0:
            m = torch.rand(len(y), device=y.device) < drop; y[m] = 3
            m2 = torch.rand(len(y), device=y.device) < drop; w[m2] = 0
        return y, w

    def loss(self, x1, y, w):
        y, w = self.cond(y, w, 0.1); B = len(x1)
        if self.kind.startswith("fm"):
            t = torch.sigmoid(torch.randn(B, device=x1.device))          # logit-normal time
            x0 = torch.randn_like(x1); xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
            return F.mse_loss(self.net(xt, t, y, w), x1 - x0)
        ti = torch.randint(0, 1000, (B,), device=x1.device); ab = self.abar[ti][:, None, None]
        eps = torch.randn_like(x1); xt = ab.sqrt() * x1 + (1 - ab).sqrt() * eps
        v = ab.sqrt() * eps - (1 - ab).sqrt() * x1                       # v-prediction (stable at low alpha-bar)
        return F.mse_loss(self.net(xt, ti.float() / 1000, y, w), v)

    @torch.no_grad()
    def sample(self, y, w, steps=50, cfg=1.5, T=480):
        net = self.ema.eval(); B = len(y); x = torch.randn(B, net.inp.in_channels, T, device=self.device)
        yn = torch.full_like(y, 3); wn = torch.zeros_like(w)
        if self.kind == "fm_cls": w = torch.zeros_like(w)
        def guided(xx, tt):
            a = net(xx, tt, y, w); b = net(xx, tt, yn, wn); return b + cfg * (a - b)
        if self.kind.startswith("fm"):
            for i in range(steps):
                t = torch.full((B,), i / steps, device=self.device); x = x + guided(x, t) / steps
            return x
        ts = torch.linspace(999, 0, steps, device=self.device).long()   # DDIM, eta = 0
        for i, ti in enumerate(ts):
            ab = self.abar[ti]; v = guided(x, torch.full((B,), float(ti) / 1000, device=self.device))
            x0 = (ab.sqrt() * x - (1 - ab).sqrt() * v).clamp(-self.clip, self.clip)
            eps = (1 - ab).sqrt() * x + ab.sqrt() * v
            ab_next = self.abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=self.device)
            x = ab_next.sqrt() * x0 + (1 - ab_next).sqrt() * eps
        return x


def train_and_sample(kind, X, y, subj, device, steps=15000, bs=64, n_syn_factor=2, seed=0, log=print):
    """X: (N, C, T) aligned windows; subj: integer participant index 0..S-1. Returns (X_syn, y_syn, w_syn, info)."""
    torch.manual_seed(seed); np.random.seed(seed)
    scale = float(X.std()); Xt = torch.as_tensor(X / scale, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, device=device); S = int(subj.max()) + 1
    Wt = F.one_hot(torch.as_tensor(subj, device=device), S).float()
    g = Gen(kind, X.shape[1], S, device); g.clip = float(np.quantile(np.abs(X / scale), 0.9995))   # data range in normalised units
    opt = torch.optim.AdamW(g.net.parameters(), lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500))
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, len(Xt), (bs,), device=device)
        loss = g.loss(Xt[idx], yt[idx], Wt[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(g.net.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            for pe, pn in zip(g.ema.parameters(), g.net.parameters()): pe.mul_(0.999).add_(pn, alpha=0.001)
        if step % 2000 == 0 or step == steps - 1: log(f"  gen {kind} step {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
    # sample: balanced classes; participant weights = random pair mixture (virtual participants)
    n = n_syn_factor * len(X); rng = np.random.default_rng(seed)
    ys = np.tile(np.arange(3), n // 3 + 1)[:n]; W = np.zeros((n, S), np.float32)
    for i in range(n):
        a, b = rng.choice(S, 2, replace=False); lam = rng.uniform(0, 1); W[i, a] += lam; W[i, b] += 1 - lam
    out = []
    for i in range(0, n, 256):
        out.append(g.sample(torch.as_tensor(ys[i:i + 256], device=device), torch.as_tensor(W[i:i + 256], device=device)).cpu().numpy())
    Xs = np.concatenate(out) * scale
    info = dict(kind=kind, steps=steps, n_real=int(len(X)), n_syn=int(n), scale=scale, train_sec=round(time.time() - t0, 1),
                params=int(sum(p.numel() for p in g.net.parameters())))
    return Xs.astype(np.float32), ys.astype(np.int64), W, info


def band_logpower(X, fs=120.0):
    """Mean log power in 5 bands per window (quality check: real vs synthetic)."""
    f = np.fft.rfftfreq(X.shape[-1], 1 / fs); P = np.abs(np.fft.rfft(X, axis=-1)) ** 2
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 55)]
    return np.stack([np.log(P[..., (f >= lo) & (f < hi)].mean(-1) + 1e-12).mean(-1) for lo, hi in bands], -1)
