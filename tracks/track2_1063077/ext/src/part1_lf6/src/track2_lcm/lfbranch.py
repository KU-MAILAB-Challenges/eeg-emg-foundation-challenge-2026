"""FBCNetLF — FBCNet plus a signed low-frequency branch (domain-knowledge design D1, docs/DOMAIN_MAP.md §4).
Branch: fixed 0.5–7 Hz FIR band-pass (Hamming-windowed sinc, 1 s kernel, non-learnable) → learned spatial filters
(C → n_spat) with a BatchNorm → average pooling to 15 Hz (factor 8) → temporal conv (k = 9) + ELU → temporal conv
(k = 9) + ELU → average pooling over 8 segments of 0.5 s → flatten (n_spat2 × 8). The FBCNet trunk is braindecode's
FBCNet up to its flatten layer (1 152 features); both feature vectors are concatenated into `final_layer` (so the
existing hooks, AdaBN and the SAT wrapper keep working). Optional `signed=False` rectifies the branch (ablation D3)."""
import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


def _bandpass_fir(lo, hi, fs, n_taps=121):
    t = np.arange(n_taps) - (n_taps - 1) / 2; w = np.hamming(n_taps)
    def sinc_lp(fc): h = 2 * fc / fs * np.sinc(2 * fc / fs * t); return h
    h = sinc_lp(hi) - sinc_lp(lo); h = h * w; h = h / np.abs(np.fft.rfft(h, 4096)).max()
    return torch.as_tensor(h, dtype=torch.float32)


class FBCNetLF(nn.Module):
    def __init__(self, n_chans=41, n_outputs=3, n_times=480, sfreq=120.0, n_spat=8, n_temp=16, lf_lo=0.5, lf_hi=7.0, pool=8, signed=True, drop=0.25, fbcnet_kwargs=None, fusion="concat", lf_weight=0.3, lf_channels=None, null_lf=False, lf_seg_keep=None):
        """fusion: 'concat' (one head on [FBCNet, LF] features) or 'late' (separate heads; logits = (1-w) FBCNet + w LF, w = lf_weight);
        lf_channels: optional list of channel indices the LF branch sees (e.g. the frontal channels), default all."""
        super().__init__()
        from braindecode.models import FBCNet
        self.null_lf = bool(null_lf); self.fusion, self.lf_weight = fusion, float(lf_weight); self.register_buffer("lf_idx", torch.as_tensor(list(lf_channels) if lf_channels is not None else list(range(n_chans)), dtype=torch.long))
        self.fbc = FBCNet(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq, **(fbcnet_kwargs or {}))
        self.n_fbc = self.fbc.final_layer.in_features; self.fbc.final_layer = nn.Identity()
        self.register_buffer("fir", _bandpass_fir(lf_lo, lf_hi, sfreq).view(1, 1, -1)); self.signed = signed; self.pool = pool
        self.spatial = nn.Conv1d(len(self.lf_idx), n_spat, 1, bias=False); self.bn0 = nn.BatchNorm1d(n_spat)
        self.temporal = nn.Sequential(nn.Conv1d(n_spat, n_temp, 9, padding=4), nn.BatchNorm1d(n_temp), nn.ELU(), nn.Conv1d(n_temp, n_temp, 9, padding=4), nn.BatchNorm1d(n_temp), nn.ELU())
        self.n_seg = 8; self.drop = nn.Dropout(drop); self.n_lf = n_temp * self.n_seg
        m = torch.zeros(self.n_seg) if lf_seg_keep is not None else torch.ones(self.n_seg)
        if lf_seg_keep is not None:
            m[list(lf_seg_keep)] = 1.0          # LF-interval variants (user 2026-10-19): keep only these 0.5-s segments of the LF branch
        self.register_buffer("lf_seg_mask", m, persistent=False)   # not in state_dict: old checkpoints load unchanged
        if fusion == "late":
            self.final_layer = nn.Linear(self.n_fbc, n_outputs); self.lf_head = nn.Linear(self.n_lf, n_outputs)
        else:
            self.final_layer = nn.Linear(self.n_fbc + self.n_lf, n_outputs)

    def lf_features(self, x):
        x = x[:, self.lf_idx]; B, C, T = x.shape; pad = self.fir.shape[-1] // 2
        if getattr(self, "null_lf", False):
            x = torch.zeros_like(x)          # null-input control (reviewer 2026-10-16): same late-fusion head, no LF information
        xf = F.conv1d(x.reshape(B * C, 1, T), self.fir, padding=pad).reshape(B, C, T)          # 0.5–7 Hz, zero-phase-like (symmetric FIR)
        z = self.bn0(self.spatial(xf)); z = F.avg_pool1d(z, self.pool)                             # (B, n_spat, T/8) at 15 Hz
        if not self.signed: z = z.abs()
        z = self.temporal(z); z = F.adaptive_avg_pool1d(z, self.n_seg)                             # (B, n_temp, 8 segments of 0.5 s)
        if hasattr(self, "lf_seg_mask"): z = z * self.lf_seg_mask
        return z.flatten(1)

    def set_lf_mask(self, mask):
        self._lf_on = mask            # training only: rows with False use the FBCNet head alone (crop windows, regime mask)

    def forward(self, x):
        f_fbc = self.fbc(x); f_lf = self.lf_features(x)
        if self.fusion == "late":
            a = self.final_layer(self.drop(f_fbc)); out = (1 - self.lf_weight) * a + self.lf_weight * self.lf_head(self.drop(f_lf))
            m = getattr(self, "_lf_on", None)
            if self.training and m is not None and m.shape[0] == x.shape[0]:
                out = torch.where(m[:, None], out, a)
            return out
        return self.final_layer(self.drop(torch.cat([f_fbc, f_lf], 1)))


class FBCNetSeq(nn.Module):
    """Design D2 (docs/DOMAIN_MAP.md §4): FBCNet whose per-segment log-variances are treated as a SEQUENCE. The trunk is
    braindecode's FBCNet with `stride_factor` segments (default 8 × 0.5 s); its flattened (n_bands·n_spat × n_seg) output is
    reshaped to (channels, segments) and passed through a depthwise temporal convolution over the segments (k = 3) + ELU,
    then a learned soft weighting over segments (one softmax weight vector per channel) collapses the sequence back to
    n_bands·n_spat features for the linear head. Differs from `stride8` (same segments, flattened, negative) by modelling
    the pre-/post-feedback time course explicitly instead of giving the head 2 304 independent features."""
    def __init__(self, n_chans=41, n_outputs=3, n_times=480, sfreq=120.0, n_seg=8, fbcnet_kwargs=None):
        super().__init__()
        from braindecode.models import FBCNet
        self.fbc = FBCNet(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq, stride_factor=n_seg, **(fbcnet_kwargs or {}))
        n_flat = self.fbc.final_layer.in_features; self.fbc.final_layer = nn.Identity(); self.n_seg = n_seg; self.n_ch = n_flat // n_seg
        self.tconv = nn.Conv1d(self.n_ch, self.n_ch, 3, padding=1, groups=self.n_ch); self.act = nn.ELU(); self.bn = nn.BatchNorm1d(self.n_ch)
        self.seg_logits = nn.Parameter(torch.zeros(self.n_ch, n_seg)); self.final_layer = nn.Linear(2 * self.n_ch, n_outputs)

    def forward(self, x):
        f = self.fbc(x).view(x.shape[0], self.n_ch, self.n_seg)                  # (B, bands·spat, segments), log-variance sequence
        h = self.act(self.bn(self.tconv(f))); w = torch.softmax(self.seg_logits, -1)
        pooled = (h * w).sum(-1); mean = f.mean(-1)                              # learned segment weighting + plain mean (whole-window variance)
        return self.final_layer(torch.cat([pooled, mean], 1))


class FBCNetSplit(nn.Module):
    """Design D4 (docs/DOMAIN_MAP.md §4 (ii)): the pre-feedback half (cue +1..+3 s) and the feedback half (+3..+5 s) of the
    window are two different brain states (the map's strongest class contrasts sit right after feedback onset). Two FBCNet
    trunks, one per half (n_times = T/2 each), fused late by averaging their logits (weight `w_fb` on the feedback half).
    Differs from stride8 / D2 (finer variance segments inside ONE trunk) by giving each half its own spatial filters and head."""
    def __init__(self, n_chans=41, n_outputs=3, n_times=480, sfreq=120.0, w_fb=0.5, fbcnet_kwargs=None):
        super().__init__()
        from braindecode.models import FBCNet
        half = n_times // 2; self.half = half; self.w_fb = float(w_fb)
        self.pre = FBCNet(n_chans=n_chans, n_outputs=n_outputs, n_times=half, sfreq=sfreq, stride_factor=2, **(fbcnet_kwargs or {}))
        self.fb = FBCNet(n_chans=n_chans, n_outputs=n_outputs, n_times=half, sfreq=sfreq, stride_factor=2, **(fbcnet_kwargs or {}))
        self.final_layer = self.fb.final_layer          # hooks (penultimate features) attach to the feedback trunk's head

    def forward(self, x):
        return (1 - self.w_fb) * self.pre(x[..., :self.half]) + self.w_fb * self.fb(x[..., self.half:])
