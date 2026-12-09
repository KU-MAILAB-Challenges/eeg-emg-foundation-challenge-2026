"""EEG training augmentations for the Track 1 harness (jm, 2026-11-13). Hyper-parameters come from --hp keys with the prefix a_
(e.g. a_shift=6,a_tmask=18); the four recipe augmentations keep the recipe values unless overridden.
Order: segmix -> spatial (rot, chgain, sym) -> chdrop -> shift -> tmask -> spectral (ftsur, bstop) -> scale -> additive (noise, pink, drift).

  a_chdrop  p     channel dropout probability                        (recipe 0.1)
  a_shift   n     random time shift in [-n, n] samples, edge clamp   (recipe 3)
  a_scale   s     amplitude scale 1 +- s per window                  (recipe 0.2)
  a_noise   s     white Gaussian noise std                           (recipe 0.1)
  a_tmask   n     with prob 0.5 zero a contiguous span of U{n/3..n} samples
  a_segmix  p     with prob p replace the part after a random cut (20..100) by the same span of ANOTHER repetition of the same
                  (subject, image) (partner window supplied by the caller)
  a_ftsur   m     FT surrogate: random phase shift U(0, 2 pi m) per frequency, identical across channels
  a_bstop   p     with prob p zero a random 2-Hz band between 1 and 45 Hz
  a_rot     deg   sensor rotation: electrodes rotated by a random rotation of up to deg degrees and the signal re-interpolated
                  (Gaussian-RBF interpolation on the unit sphere; identity at 0 deg)
  a_chgain  s     per-channel gain exp(N(0, s)) (electrode contact)
  a_sym     p     with prob p swap left and right hemisphere channels
  a_pink    s     1/f noise of std s (per window)
  a_drift   s     linear drift + one slow sinusoid (0.3-2 Hz), amplitude s
  a_smooth  n     with prob 0.5 moving-average smoothing, odd width drawn from 3..n samples (NeuroBridge: temporal smoothing)
  a_warp    w     with prob 0.5 stretch the time axis about sample a_warp0 (default 0) by a factor U(1 - w, 1 + w) (latency scaling
                  between subjects; linear interpolation, edge clamp)                                   (2026-11-17, survey C)
  a_reref   p     with prob p re-reference the window to the mean of a random subset of channels (recording-reference variation)
"""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

SYM = {"1": "2", "3": "4", "5": "6", "7": "8", "9": "10"}


class Aug:
    def __init__(self, HP, ch_names, T, sfreq, dev, base):
        self.p = dict(base); self.p.update({k[2:]: float(v) for k, v in HP.items() if k.startswith("a_")})
        self.custom = any(k.startswith("a_") for k in HP); self.T, self.sf, self.dev = T, sfreq, dev
        C = len(ch_names)
        if self.p.get("rot", 0) > 0:
            pos = json.loads((Path(__file__).resolve().parent / "ch_pos.json").read_text())
            P = torch.tensor([pos[c] for c in ch_names], dtype=torch.float64); P = P / P.norm(dim=1, keepdim=True)
            g = torch.Generator().manual_seed(0); bank = []
            K0 = torch.exp(-torch.cdist(P, P) ** 2 / (2 * 0.35 ** 2)); K0i = torch.linalg.inv(K0 + 1e-8 * torch.eye(C, dtype=torch.float64))
            for _ in range(256):
                ax = torch.randn(3, generator=g, dtype=torch.float64); ax = ax / ax.norm()
                th = math.radians(self.p["rot"]) * float(torch.rand(1, generator=g))
                Kx = torch.tensor([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], dtype=torch.float64)
                Rm = torch.eye(3, dtype=torch.float64) + math.sin(th) * Kx + (1 - math.cos(th)) * (Kx @ Kx)
                Pr = P @ Rm.T
                bank.append(torch.exp(-torch.cdist(Pr, P) ** 2 / (2 * 0.35 ** 2)) @ K0i)
            self.rot_bank = torch.stack(bank).float().to(dev)
        if self.p.get("sym", 0) > 0:
            low = {c.lower(): i for i, c in enumerate(ch_names)}; perm = list(range(C))
            for i, c in enumerate(ch_names):
                d = "".join(ch for ch in c if ch.isdigit())
                if d:
                    o = c[: len(c) - len(d)] + (SYM.get(d) or {v: k for k, v in SYM.items()}[d])
                    if o.lower() in low: perm[i] = low[o.lower()]
            self.sym_perm = torch.tensor(perm, device=dev)

    def __call__(self, x, partner=None):
        p, dev = self.p, self.dev; B, C, T = x.shape
        if p.get("segmix", 0) > 0 and partner is not None:
            cut = torch.randint(20, 101, (B, 1, 1), device=dev); use = torch.rand(B, 1, 1, device=dev) < p["segmix"]
            x = torch.where(use & (torch.arange(T, device=dev)[None, None, :] >= cut), partner, x)
        if p.get("rot", 0) > 0:
            x = torch.bmm(self.rot_bank[torch.randint(len(self.rot_bank), (B,), device=dev)], x)
        if p.get("chgain", 0) > 0:
            x = x * torch.exp(p["chgain"] * torch.randn(B, C, 1, device=dev))
        if p.get("sym", 0) > 0:
            x = torch.where(torch.rand(B, 1, 1, device=dev) < p["sym"], x[:, self.sym_perm], x)
        if p.get("chdrop", 0) > 0:
            x = x * (torch.rand(B, C, 1, device=dev) > p["chdrop"]).float()
        if p.get("shift", 0) > 0:
            sh = torch.randint(-int(p["shift"]), int(p["shift"]) + 1, (B, 1, 1), device=dev)
            x = x.gather(2, (torch.arange(T, device=dev)[None, None, :] - sh).clamp(0, T - 1).expand(-1, C, -1))
        if p.get("reref", 0) > 0:
            m_ = (torch.rand(B, C, 1, device=dev) < torch.rand(B, 1, 1, device=dev)).float(); m_[:, :1] = 1.0
            x = torch.where(torch.rand(B, 1, 1, device=dev) < p["reref"], x - (x * m_).sum(1, keepdim=True) / m_.sum(1, keepdim=True), x)
        if p.get("warp", 0) > 0:
            t0 = p.get("warp0", 0.0); s_ = 1 + p["warp"] * (2 * torch.rand(B, 1, 1, device=dev) - 1); s_ = torch.where(torch.rand(B, 1, 1, device=dev) < 0.5, s_, torch.ones_like(s_))
            src = (t0 + (torch.arange(T, device=dev)[None, None, :] - t0) / s_).clamp(0, T - 1); i0 = src.floor().long().clamp(max=T - 2); fr_ = src - i0
            x = x.gather(2, i0.expand(-1, C, -1)) * (1 - fr_) + x.gather(2, (i0 + 1).expand(-1, C, -1)) * fr_
        if p.get("tmask", 0) > 0:
            n = int(p["tmask"]); ln = torch.randint(max(1, n // 3), n + 1, (B, 1, 1), device=dev)
            st = (torch.rand(B, 1, 1, device=dev) * (T - ln)).long(); t = torch.arange(T, device=dev)[None, None, :]
            on = (torch.rand(B, 1, 1, device=dev) < 0.5) & (t >= st) & (t < st + ln)
            x = x.masked_fill(on, 0.0)
        if p.get("ftsur", 0) > 0 or p.get("bstop", 0) > 0:
            f = torch.fft.rfft(x, dim=-1); nf = f.shape[-1]
            if p.get("ftsur", 0) > 0:
                phi = torch.rand(B, 1, nf, device=dev) * 2 * math.pi * p["ftsur"]; phi[..., 0] = 0
                f = f * torch.polar(torch.ones_like(phi), phi)
            if p.get("bstop", 0) > 0:
                f0 = torch.randint(1, 45, (B, 1, 1), device=dev); k = torch.arange(nf, device=dev)[None, None, :] * (self.sf / T)
                on = (torch.rand(B, 1, 1, device=dev) < p["bstop"]) & (k >= f0) & (k < f0 + 2)
                f = f.masked_fill(on, 0.0)
            x = torch.fft.irfft(f, n=T, dim=-1)
        if p.get("smooth", 0) > 0:
            k = 2 * int(torch.randint(1, max(1, int(p["smooth"]) // 2) + 1, (1,))) + 1
            xs = F.avg_pool1d(F.pad(x, (k // 2, k // 2), mode="replicate"), k, stride=1)
            x = torch.where(torch.rand(B, 1, 1, device=dev) < 0.5, xs, x)
        if p.get("scale", 0) > 0:
            x = x * (1 + p["scale"] * (2 * torch.rand(B, 1, 1, device=dev) - 1))
        if p.get("noise", 0) > 0:
            x = x + p["noise"] * torch.randn_like(x)
        if p.get("pink", 0) > 0:
            f = torch.fft.rfft(torch.randn_like(x), dim=-1); k = torch.arange(f.shape[-1], device=dev).float(); k[0] = float("inf")
            n_ = torch.fft.irfft(f / k.sqrt(), n=T, dim=-1); x = x + p["pink"] * n_ / n_.std(dim=-1, keepdim=True).clamp(min=1e-6)
        if p.get("drift", 0) > 0:
            t = torch.linspace(-0.5, 0.5, T, device=dev)[None, None, :]
            fr = 0.3 + 1.7 * torch.rand(B, 1, 1, device=dev); ph = 2 * math.pi * torch.rand(B, C, 1, device=dev)
            x = x + p["drift"] * (torch.randn(B, C, 1, device=dev) * 2 * t + torch.randn(B, C, 1, device=dev) * torch.sin(2 * math.pi * fr * t * (T / self.sf) + ph))
        return x
