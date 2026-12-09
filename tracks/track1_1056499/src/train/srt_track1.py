"""SRT (Cho et al.) ported to Track 1 (Jun-Mo Kim, 2026-11-10): any montage given by channel names, any sampling length, pure torch.

Source: SRT implementation in the team research code, adapted by Jun-Mo Kim. The reference variant uses d_model=128 with two convolutional maps.
Changes from the source:
  * channels / regions from the channel NAMES: 10-20 coordinates from MNE's standard_1020 montage (x, y; same as the
    source); the 17 functional regions of the source are kept by electrode name, regions without any of our channels are
    dropped (Alljoined's 32 Emotiv channels leave 13), a channel outside the 63-name list joins the nearest region.
  * time kernels = the source's fractions of the window (0.5, 0.25, ..., 1/64) of n_times samples (120 at 120 Hz).
  * GATConv (torch_geometric) -> plain-torch single-head GAT on the fully connected graph with self loops
    (same as nice_ga_c.py's GATChannels).
  * gate: 'full' = the source's Linear((C+R) * T -> 1024) -> ELU -> Linear(-> 6) -> softmax / learnable temperature;
          'lite' = the same on the time-averaged rows (C+R -> 64 -> 6), ~100x fewer parameters.
  * output: the source's (B, S_dim, 1, d_model) is flattened and fed to Proj_eeg(-> 1024) + Linear(-> n_outputs).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REGIONS = [["Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8"], ["F7", "F5", "F3"], ["F1", "F2", "FC1", "FCz", "FC2"],
           ["F4", "F6", "F8"], ["FT9", "FT7", "FC5", "FC3"], ["FC4", "FC6", "FT8", "FT10"], ["T7", "C5", "C3"],
           ["C1", "Cz", "C2"], ["C4", "C6", "T8"], ["TP9", "TP7", "CP5", "CP3"], ["CP1", "CPz", "CP2", "P1", "Pz", "P2"],
           ["CP4", "CP6", "TP8", "TP10"], ["P7", "P5", "P3"], ["P4", "P6", "P8"], ["PO7", "PO3"], ["POz", "O1", "Oz", "O2"],
           ["PO4", "PO8"]]
FRACS = (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625)


def montage_layout(ch_names):
    """(coords (C+R, 2) in cm*100 like the source, region member lists over channel indices)."""
    import mne
    pos = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    low = {k.lower(): v for k, v in pos.items()}
    xy = np.array([low[c.lower()][:2] for c in ch_names])
    idx = {c.lower(): i for i, c in enumerate(ch_names)}
    regions = [[idx[c.lower()] for c in r if c.lower() in idx] for r in REGIONS]
    member = {i for r in regions for i in r}
    keep = [r for r in regions if r]
    cent = np.array([xy[r].mean(0) for r in keep])
    for i in range(len(ch_names)):                       # a channel outside the 63-name list joins the nearest region
        if i not in member:
            keep[int(np.argmin(((cent - xy[i]) ** 2).sum(1)))].append(i)
    cent = np.array([xy[r].mean(0) for r in keep])
    return np.concatenate([xy, cent]) * 100, keep


def sincos_2d(d, coords):
    def one(dim, p):
        om = 1.0 / 10000 ** (np.arange(dim // 2) / (dim / 2.0))
        o = np.einsum("m,d->md", p.reshape(-1), om)
        return np.concatenate([np.sin(o), np.cos(o)], 1)
    pe = np.concatenate([one(d // 2, coords[:, 0]), one(d // 2, coords[:, 1])], 1)
    return np.concatenate([pe, np.zeros((1, d))])          # + the CLS token (zero position)


def attn_mask(C, regions):
    R = len(regions); N = C + R + 1
    m = torch.ones(N, N, dtype=torch.bool)                 # True = masked
    m[:C, :C] = False; m[C:C + R, C:C + R] = False
    for k, r in enumerate(regions):
        for j in r:
            m[C + k, j] = False; m[j, C + k] = False
    m[-1, :] = False; m[:, -1] = False
    return m


class GAT(nn.Module):
    """single-head GAT over all nodes (self loops included), features = last dim."""

    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d, bias=False)
        self.a_s = nn.Parameter(torch.empty(1, 1, d)); self.a_d = nn.Parameter(torch.empty(1, 1, d))
        self.bias = nn.Parameter(torch.zeros(d))
        nn.init.xavier_uniform_(self.lin.weight); nn.init.xavier_uniform_(self.a_s); nn.init.xavier_uniform_(self.a_d)

    def forward(self, x):                                  # (B, N, d)
        h = self.lin(x)
        e = F.leaky_relu((h * self.a_d).sum(-1)[:, :, None] + (h * self.a_s).sum(-1)[:, None, :], 0.2)
        return e.softmax(-1) @ h + self.bias


class DropPath(nn.Module):
    def __init__(self, p):
        super().__init__(); self.p = p

    def forward(self, x):
        if self.p == 0 or not self.training:
            return x
        keep = (torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), device=x.device) < 1 - self.p).to(x.dtype)
        return x / (1 - self.p) * keep


class Block(nn.Module):
    """the source's TransformerBlock (x = norm1(x); x += attn; x = norm2(x); x += mlp)."""

    def __init__(self, d, nhead, mlp_ratio, drop):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, nhead, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.dp = DropPath(drop)
        h = int(d * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, d), nn.Dropout(drop))

    def forward(self, x, mask):
        x = self.n1(x); x = x + self.dp(self.attn(x, x, x, attn_mask=mask)[0])
        x = self.n2(x); return x + self.dp(self.mlp(x))


class SRTTrunk(nn.Module):
    def __init__(self, ch_names, n_times, d_model=128, depth=6, nhead=8, mlp_ratio=4.0, drop=0.25, s_dim=40, gate="full"):
        super().__init__()
        coords, regions = montage_layout(ch_names)
        C, R = len(ch_names), len(regions); self.C, self.R, self.T = C, R, n_times
        self.register_buffer("pos", torch.from_numpy(sincos_2d(d_model, coords)).float())
        self.register_buffer("mask", attn_mask(C, regions))
        self.region_nodes = nn.Parameter(torch.randn(1, 1, R, n_times))
        self.cls = nn.Parameter(torch.randn(1, 1, d_model))
        half = d_model // 2
        self.branches = nn.ModuleList([nn.Sequential(nn.Conv2d(1, 2, (1, max(1, int(n_times * f)))), nn.ELU(),
                                                     nn.AdaptiveAvgPool2d((C + R, half))) for f in FRACS])
        self.bnorm = nn.LayerNorm(d_model)
        gin = (C + R) * n_times if gate == "full" else C + R
        gh = 1024 if gate == "full" else 64
        self.gate_kind = gate
        self.gate = nn.Sequential(nn.Linear(gin, gh), nn.ELU(), nn.Linear(gh, len(FRACS)))
        self.gate_temp = nn.Parameter(torch.tensor(1.0))
        self.blocks = nn.ModuleList([Block(d_model, nhead, mlp_ratio, drop) for _ in range(depth)])
        self.gat_ch, self.gat_rg = GAT(d_model), GAT(d_model)
        self.s_local = nn.Sequential(nn.Dropout(0.3), nn.Conv2d(1, s_dim, (C, 1)), nn.ELU(), nn.BatchNorm2d(s_dim))
        self.s_region = nn.Sequential(nn.Dropout(0.3), nn.Conv2d(1, s_dim, (R, 1)), nn.ELU(), nn.BatchNorm2d(s_dim))
        self.s_cls = nn.Sequential(nn.Conv2d(1, s_dim, (1, 1)), nn.ELU(), nn.BatchNorm2d(s_dim))
        self.s_global = nn.Sequential(nn.Conv2d(s_dim, s_dim, (3, 1)), nn.ELU(), nn.BatchNorm2d(s_dim))
        self.out_dim = s_dim * d_model

    def forward(self, x):                                  # (B, C, T)
        B = x.shape[0]
        x = torch.cat([x[:, None], self.region_nodes.expand(B, -1, -1, -1)], 2)          # (B, 1, C+R, T)
        g = x.reshape(B, -1) if self.gate_kind == "full" else x.mean(-1).reshape(B, -1)
        w = (self.gate(g) / self.gate_temp).softmax(-1)                                   # (B, 6)
        t = torch.stack([br(x).permute(0, 2, 1, 3).reshape(B, self.C + self.R, -1) for br in self.branches], 1)
        t = self.bnorm(t)                                                                 # (B, 6, C+R, d)
        h = (t * w[:, :, None, None]).sum(1) + self.pos[:-1]
        h = torch.cat([h, (self.cls + self.pos[-1:]).expand(B, -1, -1)], 1)                # (B, C+R+1, d)
        for blk in self.blocks:
            h = blk(h, self.mask)
        hc = self.gat_ch(h[:, :self.C]); hr = self.gat_rg(h[:, self.C:self.C + self.R])
        z = torch.cat([self.s_local(hc[:, None]), self.s_region(hr[:, None]), self.s_cls(h[:, None, -1:])], 2)
        return self.s_global(z).flatten(1)                                                # (B, s_dim * d)


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__(); self.fn = fn

    def forward(self, x):
        return x + self.fn(x)


class SRTNet(nn.Module):
    """trunk = SRT -> Proj_eeg(-> feat) ; main = Linear(feat -> n_outputs)."""

    def __init__(self, ch_names, n_times, n_outputs=1536, feat=1024, gate="full", drop=0.25):
        super().__init__()
        srt = SRTTrunk(ch_names, n_times, gate=gate, drop=drop)
        self.trunk = nn.Sequential(srt, nn.Linear(srt.out_dim, feat),
                                   ResidualAdd(nn.Sequential(nn.GELU(), nn.Linear(feat, feat), nn.Dropout(drop))),
                                   nn.LayerNorm(feat))
        self.main = nn.Linear(feat, n_outputs)

    def features(self, x):
        return self.trunk(x)

    def forward(self, x):
        return self.main(self.trunk(x))
