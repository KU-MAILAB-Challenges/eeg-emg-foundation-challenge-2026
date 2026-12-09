"""JM-Ens3 (jm, 2026-11-13) -- sealed-phase submission for Track 01 (EEG -> DINOv2-giant embedding, 32-channel Emotiv).

predict(X) = sum over three independently trained networks of the L2-normalised prediction:
  cogcap  CogCap expert encoder (transformer over time -> Linear(T, T) -> temporal/spatial conv -> projection)
  srt     SRT: multi-scale temporal conv tokens per electrode + region nodes -> masked transformer -> graph attention
  reve    REVE-base (brain-bzh/reve-base, fine-tuned end to end) -> flatten -> projection
All three were trained on the 20 public Alljoined-1.6M participants (stim_train windows) with multi-positive InfoNCE.

Self-contained on purpose (nothing is downloaded, no state is kept between predict calls):
  * the three architectures are defined below in plain torch -- REVE is re-implemented from braindecode 1.8.1 (same parameter
    names), so the result does not depend on the braindecode version of the worker or on the Hugging Face cache;
  * electrode coordinates / REVE positions of the training channels travel in config.json and in the weight files.

Channel handling.  The networks use the channel axis in the TRAINING order (config.json "ch_names").  Each predict call
puts the batch into that order:
  1. by NAME from meta["ch_names"] (case, spaces, 'EEG ' prefix and '-REF' suffix ignored);
  2. data check (statistics of the current batch only): the channel-by-channel correlation matrix and the mean evoked
     response of the batch, put in a candidate order, are compared with the training statistics (score 1 = same structure,
     ~0 = unrelated order).  If all names are known, the name order is used unless the order as given fits better by a
     wide margin (M_NAME);
  3. if some names are unknown, the name-matched channels stay fixed and the unknown columns are assigned to the
     remaining training channels by the same score (exhaustive for up to 8 unknown channels);
  4. only if there are no usable names at all and the given order looks unrelated, the order is recovered from the batch
     alone and used when it fits clearly (last resort).
Batches smaller than MIN_B windows skip the data check (name order if available, else the given order).
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark_utils.base_solver import CompetSolver

FEAT = 1024
SRC_SFREQ = 250.0
N_TIMES, SFREQ = 120, 120.0                   # the training window: 1 s at 120 Hz
MIN_B = 16                                    # smallest batch for the data check
TAU_LOW, TAU_SOLVE = 0.15, 0.35               # data check: below TAU_LOW an order looks unrelated; a blindly recovered order must reach TAU_SOLVE
M_NAME, M_SOLVE = 0.15, 0.20                  # the given order replaces the name order only if it fits better by M_NAME; a recovered order by M_SOLVE
CHUNK = 512                                   # forward chunk (windows)


# ============================================================================= member 1: CogCap
def sk(k, sfreq):
    """kernel length in samples at `sfreq` with the same duration as k samples at 250 Hz."""
    return max(1, int(round(k * sfreq / SRC_SFREQ)))


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return x + self.fn(x)


class ProjEEG(nn.Sequential):
    """Linear -> res(GELU, Linear, Dropout) -> LayerNorm."""

    def __init__(self, d_in, proj_dim=1024, drop=0.5):
        super().__init__(
            nn.Linear(d_in, proj_dim),
            ResidualAdd(nn.Sequential(nn.GELU(), nn.Linear(proj_dim, proj_dim), nn.Dropout(drop))),
            nn.LayerNorm(proj_dim),
        )


class TSConv(nn.Module):
    """temporal conv -> avg pool -> BN -> ELU -> spatial conv -> BN -> ELU -> dropout -> 1x1 conv."""

    def __init__(self, n_chans, sfreq=120.0, k=40, drop=0.5, m1=25, m2=51, s=5):
        super().__init__()
        m1, m2, s = sk(m1, sfreq), sk(m2, sfreq), sk(s, sfreq)
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, k, (1, m1), (1, 1)),
            nn.AvgPool2d((1, m2), (1, s)),
            nn.BatchNorm2d(k), nn.ELU(),
            nn.Conv2d(k, k, (n_chans, 1), (1, 1)),
            nn.BatchNorm2d(k), nn.ELU(),
            nn.Dropout(drop),
        )
        self.projection = nn.Conv2d(k, k, (1, 1), stride=(1, 1))

    def forward(self, x):
        return self.projection(self.tsconv(x))


def out_dim(module, shape):
    with torch.no_grad():
        return module(torch.zeros(*shape)).numel()


class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).float()[:, None]
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div[: (d_model + 1) // 2])
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("pe", pe[None])

    def forward(self, n):
        return self.pe[:, :n]


class CogCap(nn.Module):
    def __init__(self, n_chans, n_times, feat=1024, sfreq=120.0):
        super().__init__()
        self.pe = SinusoidalPE(n_chans)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=n_chans, nhead=1), num_layers=1,
                                        enable_nested_tensor=False)
        self.lin = nn.Linear(n_times, n_times)
        self.enc = TSConv(n_chans, sfreq, drop=0.1)
        self.proj = ProjEEG(out_dim(self.enc, (1, 1, n_chans, n_times)), feat, 0.1)

    def forward(self, x):                                  # (B, C, T)
        src = x.permute(2, 0, 1) + self.pe(x.shape[2]).transpose(0, 1)     # (T, B, C) + (T, 1, C)
        h = self.tf(src).permute(1, 2, 0)                                  # (B, C, T)
        h = self.lin(h)
        return self.proj(self.enc(h.unsqueeze(1)).flatten(1))


class CogCapNet(nn.Module):
    def __init__(self, n_chans, n_times, n_outputs=1536, feat=FEAT, sfreq=120.0):
        super().__init__()
        self.trunk = CogCap(n_chans, n_times, feat, sfreq)
        self.main = nn.Linear(feat, n_outputs)

    def forward(self, x):
        return self.main(self.trunk(x))


# ============================================================================= member 2: SRT
FRACS = (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625)


class GAT(nn.Module):
    """single-head graph attention over all nodes (self loops included)."""

    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d, bias=False)
        self.a_s = nn.Parameter(torch.zeros(1, 1, d)); self.a_d = nn.Parameter(torch.zeros(1, 1, d))
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x):                                  # (B, N, d)
        h = self.lin(x)
        e = F.leaky_relu((h * self.a_d).sum(-1)[:, :, None] + (h * self.a_s).sum(-1)[:, None, :], 0.2)
        return e.softmax(-1) @ h + self.bias


class Block(nn.Module):
    def __init__(self, d, nhead, mlp_ratio, drop):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, nhead, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        h = int(d * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, d), nn.Dropout(drop))

    def forward(self, x, mask):                            # inference: drop-path is the identity
        x = self.n1(x); x = x + self.attn(x, x, x, attn_mask=mask)[0]
        x = self.n2(x); return x + self.mlp(x)


class SRTTrunk(nn.Module):
    """C electrodes + R region nodes; the position encoding `pos` and the attention mask `mask` are buffers that come
    with the weights (they were built from the training channel names)."""

    def __init__(self, C, R, n_times, d_model=128, depth=6, nhead=8, mlp_ratio=4.0, drop=0.25, s_dim=40):
        super().__init__()
        self.C, self.R, self.T = C, R, n_times
        self.register_buffer("pos", torch.zeros(C + R + 1, d_model))
        self.register_buffer("mask", torch.zeros(C + R + 1, C + R + 1, dtype=torch.bool))
        self.region_nodes = nn.Parameter(torch.zeros(1, 1, R, n_times))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        half = d_model // 2
        self.branches = nn.ModuleList([nn.Sequential(nn.Conv2d(1, 2, (1, max(1, int(n_times * f)))), nn.ELU(),
                                                     nn.AdaptiveAvgPool2d((C + R, half))) for f in FRACS])
        self.bnorm = nn.LayerNorm(d_model)
        self.gate = nn.Sequential(nn.Linear((C + R) * n_times, 1024), nn.ELU(), nn.Linear(1024, len(FRACS)))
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
        w = (self.gate(x.reshape(B, -1)) / self.gate_temp).softmax(-1)                    # (B, 6)
        t = torch.stack([br(x).permute(0, 2, 1, 3).reshape(B, self.C + self.R, -1) for br in self.branches], 1)
        t = self.bnorm(t)                                                                 # (B, 6, C+R, d)
        h = (t * w[:, :, None, None]).sum(1) + self.pos[:-1]
        h = torch.cat([h, (self.cls + self.pos[-1:]).expand(B, -1, -1)], 1)                # (B, C+R+1, d)
        for blk in self.blocks:
            h = blk(h, self.mask)
        hc = self.gat_ch(h[:, :self.C]); hr = self.gat_rg(h[:, self.C:self.C + self.R])
        z = torch.cat([self.s_local(hc[:, None]), self.s_region(hr[:, None]), self.s_cls(h[:, None, -1:])], 2)
        return self.s_global(z).flatten(1)


class SRTNet(nn.Module):
    def __init__(self, C, R, n_times, n_outputs=1536, feat=FEAT, drop=0.25):
        super().__init__()
        srt = SRTTrunk(C, R, n_times, drop=drop)
        self.trunk = nn.Sequential(srt, nn.Linear(srt.out_dim, feat),
                                   ResidualAdd(nn.Sequential(nn.GELU(), nn.Linear(feat, feat), nn.Dropout(drop))),
                                   nn.LayerNorm(feat))
        self.main = nn.Linear(feat, n_outputs)

    def forward(self, x):
        return self.main(self.trunk(x))


# ============================================================================= member 3: REVE (re-implementation of braindecode 1.8.1 REVE, same parameter names)
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.type_as(x) * self.weight


class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return F.gelu(gates) * x


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(RMSNorm(dim), nn.Linear(dim, hidden_dim * 2, bias=False), GEGLU(), nn.Linear(hidden_dim, dim, bias=False))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, head_dim=64):
        super().__init__()
        inner = head_dim * heads
        self.heads = heads
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def forward(self, x):
        B, N, _ = x.shape
        q, k, v = self.to_qkv(self.norm(x)).chunk(3, dim=-1)
        q, k, v = (t.reshape(B, N, self.heads, -1).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.to_out(out.transpose(1, 2).reshape(B, N, -1))


class TransformerBackbone(nn.Module):
    def __init__(self, dim, depth, heads, head_dim, mlp_dim):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([Attention(dim, heads, head_dim), FeedForward(dim, mlp_dim)]) for _ in range(depth)])

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


def fourier_emb_4d(positions, dimension=512, freqs=4, increment_time=0.1, margin=0.4):
    """braindecode FourierEmb4D.forward: (B, N, 4) positions (x, y, z, patch index) -> (B, N, dimension)."""
    positions = positions.clone()
    positions[:, :, -1] *= increment_time
    batch_dims = list(positions.shape[:-1])
    fw = torch.arange(freqs).to(positions)
    fz = fw[:, None]; fy = fz[:, None]; fx = fy[:, None]
    width = 1 + 2 * margin
    positions = positions + margin
    p = [2 * math.pi * f / width for f in (fx, fy, fz, fw)]
    positions = positions[..., None, None, None, None, :]
    loc = positions[..., 0] * p[0] + positions[..., 1] * p[1] + positions[..., 2] * p[2] + positions[..., 3] * p[3]
    loc = loc.view(batch_dims + [-1])[..., : dimension // 2]
    return torch.cat([torch.cos(loc), torch.sin(loc)], dim=-1)


class ReveEncoder(nn.Module):
    """REVE-base encoder: one 200-sample patch per channel (window resampled to 200 samples) -> (B, C, 512)."""

    def __init__(self, n_chans, embed_dim=512, depth=22, heads=8, head_dim=64, mlp_dim_ratio=2.66, patch_size=200, patch_overlap=20):
        super().__init__()
        self.embed_dim, self.patch_size, self.patch_overlap = embed_dim, patch_size, patch_overlap
        self.to_patch_embedding = nn.Sequential(nn.Linear(patch_size, embed_dim))
        self.mlp4d = nn.Sequential(nn.Linear(4, embed_dim, bias=False), nn.GELU(), nn.LayerNorm(embed_dim))
        self.ln = nn.LayerNorm(embed_dim)
        self.transformer = TransformerBackbone(embed_dim, depth, heads, head_dim, int(embed_dim * mlp_dim_ratio))
        self.register_buffer("pos", torch.zeros(n_chans, 3))            # electrode coordinates of the training channels (REVE position bank)

    def forward(self, eeg):                                # (B, C, 200)
        patches = eeg.unfold(dimension=2, size=self.patch_size, step=self.patch_size - self.patch_overlap)
        B, C, P, _ = patches.shape
        pos = self.pos[None].expand(B, -1, -1)
        tv = torch.arange(P, device=pos.device).float().view(1, 1, P, 1).expand(B, C, P, 1)
        pos = torch.cat((pos.unsqueeze(2).repeat(1, 1, P, 1), tv), dim=-1).view(B, C * P, 4)
        pos_embed = self.ln(fourier_emb_4d(pos, self.embed_dim) + self.mlp4d(pos))
        x = self.to_patch_embedding(patches).reshape(B, C * P, self.embed_dim) + pos_embed
        return self.transformer(x)


class ReveTrunk(nn.Module):
    def __init__(self, n_chans, feat=FEAT, scale=0.22, drop=0.25):
        super().__init__()
        self.scale = scale
        self.enc = ReveEncoder(n_chans)
        self.head = nn.Sequential(nn.Linear(n_chans * 512, feat), ResidualAdd(nn.Sequential(nn.GELU(), nn.Linear(feat, feat), nn.Dropout(drop))),
                                  nn.LayerNorm(feat))

    def forward(self, x):
        x = F.interpolate(x, size=200, mode="linear", align_corners=False) * self.scale
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):    # as in training
            h = self.enc(x)
        return self.head(h.float().flatten(1))


class ReveNet(nn.Module):
    def __init__(self, n_chans, n_outputs=1536, feat=FEAT, scale=0.22):
        super().__init__()
        self.trunk = ReveTrunk(n_chans, feat, scale)
        self.main = nn.Linear(feat, n_outputs)

    def forward(self, x):
        return self.main(self.trunk(x))


# ============================================================================= channel order
def norm_name(n):
    n = str(n).strip().upper().replace(" ", "")
    if n.startswith("EEG"):
        n = n[3:]
    return n.split("-")[0].replace(".", "").replace("_", "")


def batch_stats(X):
    """X (B, C, T) -> channel correlation matrix (C, C) averaged over the batch, mean evoked response (C, T) with unit-norm rows."""
    xc = X - X.mean(-1, keepdim=True); xc = xc / xc.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    R = torch.einsum("bct,bdt->cd", xc, xc) / len(X)
    E = X.mean(0); E = E - E.mean(-1, keepdim=True); E = E / E.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return R, E


def _corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-9))


class ChannelOrder:
    """Decides, for one batch, which input column feeds each training channel (see the module docstring)."""

    def __init__(self, train_names, meta_names, n_in, R_ref, E_ref, device):
        self.C = len(train_names); self.n_in = n_in
        self.R = torch.as_tensor(R_ref, dtype=torch.float32, device=device); self.E = torch.as_tensor(E_ref, dtype=torch.float32, device=device)
        self.off = ~torch.eye(self.C, dtype=torch.bool, device=device)
        self.given = list(range(self.C)) if n_in == self.C else None
        col = {}
        for i, n in enumerate(meta_names or []):
            col.setdefault(norm_name(n), i)
        tn = [norm_name(n) for n in train_names]
        hit = [col.get(n) for n in tn]
        if len(set(tn)) != len(tn) or len({h for h in hit if h is not None}) != sum(h is not None for h in hit) or any(h is not None and h >= n_in for h in hit):
            hit = [None] * self.C                                           # ambiguous names: do not use them
        self.hit = hit
        self.named = list(hit) if all(h is not None for h in hit) else None
        self.n_named = sum(h is not None for h in hit)

    # ---- scores
    def score(self, R, E, p):
        """fit of the batch statistics in order p (list of input columns) to the training statistics; 1 = same, ~0 = unrelated."""
        p = torch.as_tensor(p, device=R.device)
        Rp, Ep = R[p][:, p], E[p]
        return 0.5 * _corr(Rp[self.off], self.R[self.off]) + 0.5 * float((Ep * self.E).sum(-1).mean())

    # ---- completion of a partial name match
    def complete(self, R, E):
        """name-matched channels are anchors; every unmatched training channel gets the free column whose correlation
        profile with the anchors (and evoked response) is closest to the training one (greedy, best pair first)."""
        anc_t = [i for i, h in enumerate(self.hit) if h is not None]; anc_c = [self.hit[i] for i in anc_t]
        free_t = [i for i, h in enumerate(self.hit) if h is None]; free_c = [c for c in range(self.n_in) if c not in set(anc_c)]
        if len(free_c) < len(free_t):
            return None
        if len(free_t) <= 8 and len(free_c) == len(free_t):                       # exhaustive: every assignment of the free columns
            import itertools
            perms = torch.as_tensor(list(itertools.permutations(range(len(free_t)))), device=R.device)
            P = torch.as_tensor([h if h is not None else 0 for h in self.hit], device=R.device)[None].repeat(len(perms), 1)
            P[:, torch.as_tensor(free_t, device=R.device)] = torch.as_tensor(free_c, device=R.device)[perms]
            J = self._objective(R, E); v = torch.cat([J(P[i:i + 4096]) for i in range(0, len(P), 4096)])
            return P[int(v.argmax())].tolist()
        if anc_t:
            a = self.R[free_t][:, anc_t]; b = R[free_c][:, anc_c]
            a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True)
            A = (a / a.norm(dim=1, keepdim=True).clamp(min=1e-6)) @ (b / b.norm(dim=1, keepdim=True).clamp(min=1e-6)).T
        else:
            A = torch.zeros(len(free_t), len(free_c), device=R.device)
        A = A + self.E[free_t] @ E[free_c].T
        p = list(self.hit)
        for _ in range(len(free_t)):
            k = int(A.argmax()); i, j = k // A.shape[1], k % A.shape[1]
            p[free_t[i]] = free_c[j]; A[i, :] = -1e9; A[:, j] = -1e9
        return p

    # ---- blind recovery
    def _objective(self, R, E):
        """J(P): score() of each row of P ((K, C) long tensor of input columns), computed in one go."""
        dev = R.device; off = self.off; C = self.C
        Rc = torch.zeros_like(self.R); Rc[off] = self.R[off] - self.R[off].mean(); Rc = Rc / Rc[off].norm().clamp(min=1e-9)
        r0 = R[off] - R[off].mean(); cR = 0.5 / float(r0.norm().clamp(min=1e-9)); mR = float(R[off].mean())
        M = self.E @ E.T; ar = torch.arange(C, device=dev)
        return lambda P: cR * ((R[P[:, :, None], P[:, None, :]] - mR) * Rc).sum((1, 2)) + 0.5 * M[ar, P].mean(1)

    def solve(self, R, E, p0, restarts=2):
        """order that maximises score(): steepest-ascent pairwise swaps from p0 (+ a few random restarts)."""
        C = self.C; dev = R.device; J = self._objective(R, E)
        ii, jj = torch.triu_indices(C, C, 1).to(dev); kk = torch.arange(len(ii), device=dev)
        g = torch.Generator().manual_seed(0)

        def climb(p):
            best = float(J(p[None]))
            for _ in range(200):
                P = p[None].repeat(len(ii), 1); P[kk, ii], P[kk, jj] = p[jj], p[ii]
                v = J(P); m = int(v.argmax())
                if float(v[m]) <= best + 1e-7:
                    break
                p, best = P[m], float(v[m])
            return p, best

        bp, bs = climb(torch.as_tensor(p0, device=dev))
        for _ in range(restarts):
            q = bp.clone()
            for _ in range(4):
                i, j = torch.randint(C, (2,), generator=g).tolist(); q[i], q[j] = q[j].clone(), q[i].clone()
            q, sq = climb(q)
            if sq > bs:
                bp, bs = q, sq
        return bp.tolist(), bs

    def greedy_start(self, R, E):
        prof = lambda Q: torch.sort(Q, dim=1).values                                # noqa: E731
        A = -torch.cdist(prof(self.R), prof(R)) + 2.0 * (self.E @ E.T); p = [0] * self.C
        for _ in range(self.C):
            k = int(A.argmax()); i, j = k // A.shape[1], k % A.shape[1]; p[i] = j; A[i, :] = -1e9; A[:, j] = -1e9
        return p

    # ---- decision
    def order(self, X):
        """list of input columns in training-channel order for this batch (None = the batch cannot be mapped)."""
        fallback = self.named or self.given
        if len(X) < MIN_B or (self.named is not None and self.given is None):      # too small for statistics, or names are the only candidate
            return fallback if fallback is not None else self._static_partial()
        R, E = batch_stats(X.float())
        if not (torch.isfinite(R).all() and torch.isfinite(E).all()):
            return fallback if fallback is not None else self._static_partial()
        if self.named is not None:                                                 # all names known: names win unless the given order fits far better
            if self.named == self.given:
                return self.named
            return self.given if self.score(R, E, self.given) > self.score(R, E, self.named) + M_NAME else self.named
        if self.n_named > 0:                                                       # some names known: they stay fixed, the rest is assigned from the data
            pc = self.complete(R, E)
            if pc is None:
                return self.given if self.given is not None else self._static_partial()
            if self.given is not None and all(h is None or h == i for i, h in enumerate(self.hit)):
                return pc if self.score(R, E, pc) > self.score(R, E, self.given) + M_NAME else self.given   # the given order agrees with every known name
            return pc
        if self.given is None:                                                     # no names and another channel count: best match from the data
            return self.greedy_start(R, E)
        sg = self.score(R, E, self.given)
        if sg >= TAU_LOW:
            return self.given
        p, s_ = self.solve(R, E, self.greedy_start(R, E))                          # no names and the given order looks unrelated: recover from the batch
        return p if s_ >= max(TAU_SOLVE, sg + M_SOLVE) else self.given

    def _static_partial(self):
        if self.n_named == 0:
            return None
        free_c = [c for c in range(self.n_in) if c not in {h for h in self.hit if h is not None}]
        p = list(self.hit); it = iter(free_c)
        for i, h in enumerate(p):
            if h is None:
                p[i] = next(it, 0)
        return p


# ============================================================================= ensemble
class Ens3:
    def __init__(self, meta):
        folder = Path(meta["submission_dir"]); self.device = torch.device(meta.get("device", "cpu"))
        cfg = json.loads((folder / "config.json").read_text())
        self.train_names = cfg["ch_names"]; C = len(self.train_names)
        ref = np.load(folder / "chan_ref.npz")
        n_in = int(meta.get("n_chans") or C)
        self.chan = ChannelOrder(self.train_names, meta.get("ch_names"), n_in, ref["R"], ref["E"], self.device)
        self.sfreq = float(meta.get("sfreq") or SFREQ)
        self.nets = []
        for tag in cfg["members"]:
            sd = torch.load(folder / f"weights_{tag}.pt", map_location="cpu", weights_only=True)
            kind = tag.rstrip("0123456789")                                       # reve2, reve3, ... = further REVE members
            if kind == "cogcap":
                net = CogCapNet(C, N_TIMES, 1536, FEAT, SFREQ)
            elif kind == "srt":
                net = SRTNet(C, int(sd["trunk.0.region_nodes"].shape[2]), N_TIMES, 1536)
            elif kind == "reve":
                net = ReveNet(C, 1536)
            else:
                raise ValueError(tag)
            net.load_state_dict(sd, strict=True)
            self.nets.append(net.to(self.device).eval())
        print(f"[JM-Ens3] members {cfg['members']} | device {self.device} | input channels {n_in} | names matched {self.chan.n_named}/{C}"
              f" | name order == given order: {self.chan.named == self.chan.given}", flush=True)

    def _prepare(self, X):
        X = torch.as_tensor(X).to(self.device, dtype=torch.float32)
        if X.ndim == 2:
            X = X[None]
        X = torch.nan_to_num(X, nan=0.0, posinf=20.0, neginf=-20.0)
        if X.shape[-1] != N_TIMES:                                                # other window length: same duration assumed -> resample
            X = F.interpolate(X, size=N_TIMES, mode="linear", align_corners=False)
        p = self.chan.order(X)
        if p is not None and p != list(range(X.shape[1])):
            X = X[:, torch.as_tensor(p, device=X.device)]
        elif p is None:                                                           # no usable information: first channels as given
            X = X[:, : len(self.train_names)]
        return X

    @torch.inference_mode()
    def predict(self, X):                                  # (B, C, T) -> (B, 1536); nothing is kept between calls
        X = self._prepare(X)
        out = []
        for i in range(0, len(X), CHUNK):
            x = X[i:i + CHUNK]
            out.append(sum(F.normalize(net(x).float(), dim=-1) for net in self.nets))
        return torch.nan_to_num(torch.cat(out))


class Solver(CompetSolver):

    name = "JM-Ens3"

    requirements = []

    def load_model(self, meta):
        return Ens3(meta)
