"""New backbones for Track 1 (jm, 2026-11-13) -- structurally different from CogCap (transformer over TIME + TSConv),
SRT (spatial graph) and REVE (pretrained, one token per channel), to add ensemble members with decorrelated errors.
Every net: trunk(x (B, C, T)) -> 1024-d features; main: Linear(1024 -> n_outputs); features(x) = trunk(x).

  atms   ATM-S style (Li et al., NeurIPS 2024): each CHANNEL's whole time series is one token (Linear(T -> 250)) + learned
         channel embedding -> transformer across channels -> TSConv over (channel, embedding) -> Proj_eeg
  mlp    no convolution, no attention: flatten (C*T) -> wide residual MLP (exact latencies, no translation equivariance)
  tfc    time-frequency: complex STFT (n_fft 32, hop 4; real + imaginary parts keep the phase) -> frequency-specific
         temporal conv -> spatial conv over channels -> Proj_eeg
  conf   EEG-Conformer order (Song et al., 2022): TSConv patch embedding FIRST, then a 4-layer transformer over the
         time tokens, flatten head (CogCap does transformer -> conv)
  bmod   braindecode BrainModule = the dilated residual 'SimpleConv' of Defossez et al. 2023 / Benchetrit et al. ICLR 2024
         (MEG image decoding), 10 conv blocks, hidden 320
  steeg  STEEGFormer-base (braindecode/STEEGFormer-base, pretrained spatio-temporal transformer, 16-sample patches at
         200 Hz -> 384 tokens x 768): tokens -> Linear(768 -> 64) each -> flatten -> Linear -> Proj head; encoder in bf16,
         own learning rate (param_groups); hp fz = number of frozen bottom blocks (default 6 of 12; all 12 trainable needs > 24 GB at batch 256)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import cogcap_copy as cc

KINDS = ("atms", "mlp", "tfc", "conf", "bmod", "steeg", "s2d")


class S2D(nn.Module):
    """Spectrogram image -> 2-D CNN (jm, 2026-11-18; the 'transformed input' members of the Track 2 ensemble).  Complex STFT (n_fft 32, hop 4):
    per channel real, imaginary and log-power maps -> (3C, bins, frames) image; 1x1 conv mixes the channels (spatial filters), then residual
    3x3 convolutions over (frequency, time).  hp s2w = width (128), s2b = residual blocks (3), s2p = 0 drops the log-power maps."""

    def __init__(self, C, T, feat=1024, w=128, blocks=3, power=1, n_fft=32, hop=4, drop=0.5):
        super().__init__()
        self.n_fft, self.hop, self.power = n_fft, hop, power; nb_ = n_fft // 2 + 1; tt = torch.arange(n_fft).float()
        win = torch.hann_window(n_fft); f = torch.arange(nb_).float()[:, None] * tt[None, :] * (2 * torch.pi / n_fft)
        self.register_buffer("basis", torch.cat([torch.cos(f) * win, -torch.sin(f) * win]).T.contiguous(), persistent=False)
        ci = C * (3 if power else 2); frames = T // hop + 1
        blk = lambda: Res(nn.Sequential(nn.Conv2d(w, w, 3, padding=1), nn.BatchNorm2d(w), nn.ELU(), nn.Conv2d(w, w, 3, padding=1), nn.BatchNorm2d(w)))
        self.conv = nn.Sequential(nn.BatchNorm2d(ci), nn.Conv2d(ci, w, 1), nn.BatchNorm2d(w), nn.ELU(), *[nn.Sequential(blk(), nn.ELU()) for _ in range(blocks)],
                                  nn.AvgPool2d(2), nn.Dropout(drop), nn.Conv2d(w, 64, 1))
        self.proj = cc.ProjEEG(cc.out_dim(self.conv.eval(), (1, ci, nb_, frames)), feat); self.conv.train()

    def forward(self, x):
        h = F.pad(x.float(), (self.n_fft // 2, self.n_fft // 2), mode="reflect").unfold(2, self.n_fft, self.hop) @ self.basis      # (B, C, frames, 2 * bins)
        B, C, Fr, _ = h.shape; re, im = h.chunk(2, dim=-1); m = [re, im] + ([torch.log1p(re * re + im * im)] if self.power else [])
        return self.proj(self.conv(torch.cat(m, 1).transpose(2, 3)).flatten(1))                                                    # (B, 3C, bins, frames)


class Res(nn.Module):
    def __init__(self, fn):
        super().__init__(); self.fn = fn

    def forward(self, x):
        return x + self.fn(x)


class ATMS(nn.Module):
    def __init__(self, C, T, feat=1024, d=250, layers=1, heads=5, drop=0.25):
        super().__init__()
        self.emb = nn.Linear(T, d); self.chan = nn.Parameter(torch.randn(1, C, d) * 0.02)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=drop, batch_first=True), layers)
        self.enc = cc.TSConv(C, 250.0)
        self.proj = cc.ProjEEG(cc.out_dim(self.enc, (1, 1, C, d)), feat)

    def forward(self, x):
        return self.proj(self.enc(self.tf(self.emb(x) + self.chan).unsqueeze(1)).flatten(1))


class MLP(nn.Module):
    def __init__(self, C, T, feat=1024, width=2048, blocks=3, drop=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(0.1), nn.Linear(C * T, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(drop))
        self.blocks = nn.Sequential(*[Res(nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(drop))) for _ in range(blocks)])
        self.out = nn.Sequential(nn.Linear(width, feat), nn.LayerNorm(feat))

    def forward(self, x):
        return self.out(self.blocks(self.inp(x.flatten(1))))


class TFC(nn.Module):
    def __init__(self, C, T, feat=1024, k=64, n_fft=32, hop=4, drop=0.5):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop; nb_ = n_fft // 2 + 1; tt = torch.arange(n_fft).float()
        w = torch.hann_window(n_fft); f = torch.arange(nb_).float()[:, None] * tt[None, :] * (2 * torch.pi / n_fft)
        self.register_buffer("basis", torch.cat([torch.cos(f) * w, -torch.sin(f) * w]).T.contiguous(), persistent=False)       # (n_fft, 2 * bins): windowed DFT as a matmul
        nf = 2 * nb_; frames = (T + n_fft - n_fft) // hop + 1
        self.conv = nn.Sequential(nn.Conv2d(nf, k, (1, 5), padding=(0, 2)), nn.BatchNorm2d(k), nn.ELU(), nn.AvgPool2d((1, 2)),
                                  nn.Conv2d(k, k, (C, 1)), nn.BatchNorm2d(k), nn.ELU(), nn.Dropout(drop), nn.Conv2d(k, k, 1))
        self.proj = cc.ProjEEG(cc.out_dim(nn.Sequential(self.conv), (1, nf, C, frames)), feat)

    def forward(self, x):
        h = F.pad(x, (self.n_fft // 2, self.n_fft // 2), mode="reflect").unfold(2, self.n_fft, self.hop) @ self.basis      # (B, C, frames, 2 * bins)
        return self.proj(self.conv(h.permute(0, 3, 1, 2)).flatten(1))


class Conf(nn.Module):
    def __init__(self, C, T, feat=1024, k=64, layers=4, heads=8, drop=0.3):
        super().__init__()
        self.ts = cc.TSConv(C, 120.0, k=k)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(k, heads, 4 * k, dropout=drop, batch_first=True, norm_first=True), layers)
        self.ts.eval()
        with torch.no_grad(): n_tok = self._tok(torch.zeros(1, C, T)).shape[1]
        self.ts.train()
        self.pos = nn.Parameter(torch.randn(1, n_tok, k) * 0.02)
        self.proj = cc.ProjEEG(n_tok * k, feat)

    def _tok(self, x):
        h = self.ts(x.unsqueeze(1)); return h.reshape(h.shape[0], h.shape[1], -1).transpose(1, 2)                  # (B, tokens, k)

    def forward(self, x):
        return self.proj(self.tf(self._tok(x) + self.pos).flatten(1))


class BMod(nn.Module):
    def __init__(self, ch_names, T, feat=1024, drop=0.25):
        super().__init__()
        from braindecode.models import BrainModule
        self.enc = BrainModule(n_outputs=feat, n_chans=len(ch_names), chs_info=[{"ch_name": c} for c in ch_names], sfreq=120, n_times=T)
        self.post = nn.Sequential(Res(nn.Sequential(nn.GELU(), nn.Linear(feat, feat), nn.Dropout(drop))), nn.LayerNorm(feat))

    def forward(self, x):
        return self.post(self.enc(x))


class STEEG(nn.Module):
    def __init__(self, ch_names, T, feat=1024, scale=1.0, red=64, drop=0.25, fz=6):
        super().__init__()
        from braindecode.models import STEEGFormer
        self.enc = STEEGFormer.from_pretrained("braindecode/STEEGFormer-base", n_outputs=8, n_chans=len(ch_names), chs_info=[{"ch_name": c} for c in ch_names],
                                               sfreq=200, n_times=200)
        self.scale = scale
        for n_, p_ in self.enc.named_parameters():                                # fz: embeddings and the first fz encoder blocks stay frozen (no activations kept -> half the memory)
            if fz and (not n_.startswith("encoder.") and not n_.startswith("norm") or n_.startswith("encoder.") and int(n_.split(".")[1]) < fz): p_.requires_grad_(False)
        with torch.no_grad(): n_tok, d = self.enc(torch.zeros(1, len(ch_names), 200), return_features=True)["features"].shape[1:]
        self.red = nn.Linear(d, red)
        self.head = nn.Sequential(nn.Linear(n_tok * red, feat), Res(nn.Sequential(nn.GELU(), nn.Linear(feat, feat), nn.Dropout(drop))), nn.LayerNorm(feat))

    def forward(self, x):
        x = F.interpolate(x, size=200, mode="linear", align_corners=False) * self.scale
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            h = self.enc(x, return_features=True)["features"]
        return self.head(self.red(h.float()).flatten(1))


class Net(nn.Module):
    def __init__(self, kind, ch_names, n_times, n_outputs=1536, feat=1024, hp=None):
        super().__init__()
        hp = hp or {}; C = len(ch_names); self.kind = kind
        if kind == "atms": self.trunk = ATMS(C, n_times, feat, layers=int(hp.get("layers", 1)))
        elif kind == "mlp": self.trunk = MLP(C, n_times, feat, width=int(hp.get("width", 2048)), blocks=int(hp.get("blocks", 3)))
        elif kind == "tfc": self.trunk = TFC(C, n_times, feat)
        elif kind == "s2d": self.trunk = S2D(C, n_times, feat, w=int(hp.get("s2w", 128)), blocks=int(hp.get("s2b", 3)), power=int(hp.get("s2p", 1)))
        elif kind == "conf": self.trunk = Conf(C, n_times, feat, layers=int(hp.get("layers", 4)))
        elif kind == "bmod": self.trunk = BMod(ch_names, n_times, feat)
        elif kind == "steeg": self.trunk = STEEG(ch_names, n_times, feat, scale=float(hp.get("scale", 1.0)), fz=int(hp.get("fz", 6)))
        else: raise ValueError(kind)
        self.main = nn.Linear(feat, n_outputs)

    def features(self, x):
        return self.trunk(x)

    def forward(self, x):
        return self.main(self.trunk(x))

    def param_groups(self, lr_head, lr_enc):
        if self.kind != "steeg": return [{"params": [p for p in self.parameters() if p.requires_grad], "lr": lr_head}]
        enc = [p for p in self.trunk.enc.parameters() if p.requires_grad]
        rest = [p for n, p in self.named_parameters() if not n.startswith("trunk.enc.") and p.requires_grad]
        return [{"params": rest, "lr": lr_head}, {"params": enc, "lr": lr_enc}]
