"""EEG foundation-model backbones for Track 1 (jm, 2026-11-12): REVE (brain-bzh/reve-base, HF cache) and CBraMod (TUEG
weights folder). Both expect 200 Hz inputs in ~100 uV units: the 120-sample window is linearly resampled to 200 samples and
multiplied by `scale` (robust-scaled Alljoined windows have unit-ish variance; 0.22 as in track2 fm.py). Encoder runs
under bf16 autocast; `frozen=True` keeps it in eval mode without gradients (linear-probe style).
  REVE:    tokens = one 200-sample patch per channel -> last transformer layer (B, C, 512)
  CBraMod: encoder output (B, C, 1, 200) -> (B, C, 200)
head: flatten tokens -> Linear(-> feat 1024) -> ResidualAdd(GELU-Linear-Dropout) -> LayerNorm   (= Proj_eeg of the recipes)
trunk(x) -> 1024-d features; main: Linear(feat -> n_outputs). Parameter groups: .enc (encoder) / the rest (head).
"""
import glob
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

CBRAMOD_DIRS = [__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_lcm/data/pretrained/CBraMod'),
                __import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_lcm/data/pretrained/CBraMod'), os.path.expanduser("~/.cache/ku-mailab/CBraMod")]


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__(); self.fn = fn

    def forward(self, x):
        return x + self.fn(x)


class FMTrunk(nn.Module):
    def __init__(self, kind, ch_names, n_times, feat=1024, scale=0.22, frozen=False, drop=0.25, size="base"):
        super().__init__()
        self.kind, self.n_times, self.scale, self.frozen = kind, n_times, scale, frozen
        C = len(ch_names)
        if kind == "reve":
            from braindecode.models import REVE
            self.enc = REVE.from_pretrained(f"brain-bzh/reve-{size}", n_outputs=0, n_chans=C, chs_info=[{"ch_name": c} for c in ch_names],
                                            n_times=200, sfreq=200)
            tok = {"small": 512, "base": 512, "large": 1216}.get(size) or self.enc(torch.zeros(1, C, 200), return_output=True)[-1].shape[-1]   # token width of the checkpoint
        elif kind == "cbramod":
            from braindecode.models import CBraMod
            d = next((p for root in CBRAMOD_DIRS for p in glob.glob(root + "/*/") if os.path.isdir(p)), None)
            assert d, "CBraMod weights folder not found"
            self.enc = CBraMod.from_pretrained(d, return_encoder_output=True)
            tok = 200
        else:
            raise ValueError(kind)
        if frozen:
            for p in self.enc.parameters():
                p.requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(C * tok, feat), ResidualAdd(nn.Sequential(nn.GELU(), nn.Linear(feat, feat), nn.Dropout(drop))),
                                  nn.LayerNorm(feat))

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.enc.eval()
        return self

    def encode(self, x):
        x = F.interpolate(x, size=200, mode="linear", align_corners=False) * self.scale
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.kind == "reve":
                h = self.enc(x, return_output=True)[-1]                     # (B, C, 512)
            else:
                h = self.enc(x)                                            # (B, C, 1, 200)
                h = h.reshape(h.shape[0], h.shape[1], -1)
        return h.float()

    def forward(self, x):
        if self.frozen:
            with torch.no_grad():
                h = self.encode(x)
        else:
            h = self.encode(x)
        return self.head(h.flatten(1))


class FMNet(nn.Module):
    def __init__(self, kind, ch_names, n_times, n_outputs=1536, feat=1024, scale=0.22, frozen=False, size="base"):
        super().__init__()
        self.trunk = FMTrunk(kind, ch_names, n_times, feat, scale, frozen, size=size)
        self.main = nn.Linear(feat, n_outputs)

    def features(self, x):
        return self.trunk(x)

    def forward(self, x):
        return self.main(self.trunk(x))

    def param_groups(self, lr_head, lr_enc):
        enc = [p for p in self.trunk.enc.parameters() if p.requires_grad]
        rest = [p for n, p in self.named_parameters() if not n.startswith("trunk.enc.") and p.requires_grad]
        return [{"params": rest, "lr": lr_head}] + ([{"params": enc, "lr": lr_enc}] if enc else [])
