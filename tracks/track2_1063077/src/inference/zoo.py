"""Backbone zoo for the backbone comparison (2026-10-16): builders, default configs, and search spaces.

Every backbone gets
  * the SAME common training space (optimiser, schedule length, batch, regularisation, augmentation, input alignment),
    with a backbone-specific learning-rate / length range only where the family needs it (pretrained REVE);
  * its OWN architecture space (2-8 parameters, the ones its authors or braindecode expose);
  * a DEFAULT config = what the leaderboard already used for it, or the standard `base` training for new ones.
The default is enqueued as trial 0 of every study, so tuning can never select something worse on the inner split.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SFREQ = 120.0

# ------------------------------------------------------------------------------------------------ JMNet (WKN)
# Kim et al., ESWA 2024 (official proposed_model.py) with the 120 Hz fixes of sim/recipes_local/jmo_wkn_bands:
# sampling rate taken from sfreq (official hard-codes 250 Hz), classifier size from the input, SE tuple bug fixed.
JM_BANDS = {
    "paper": [[1, 9], [9, 17], [17, 25], [25, 33], [33, 41]],      # official len_freq [[0, 8], ..., [32, 40]]
    "analysis": [[1, 4], [4, 8], [8, 13], [13, 30], [30, 55]],     # TASK_SHIFT_ANALYSIS
    "equal55": [[1, 12], [12, 23], [23, 34], [34, 45], [45, 56]],  # equal width up to Nyquist margin
    "low3": [[1, 4], [4, 8], [8, 13]],                              # low-frequency only (most task information)
}


class CWConv(nn.Module):
    def __init__(self, freqs, kernel_size, sfreq, omega=5.15, analytic=False):
        super().__init__()
        self.kernel_size, self.omega, self.rate, self.analytic = kernel_size, omega, sfreq / 100.0, analytic
        self.a_ = nn.Parameter(torch.tensor([f / 100.0 for f in freqs], dtype=torch.float32).view(-1, 1))

    def forward(self, x):
        M = self.kernel_size
        t = torch.arange(M, device=x.device, dtype=x.dtype) - (M - 1.0) / 2
        s = (self.rate * self.omega) / (torch.clamp(self.a_, min=1e-7) * 2 * math.pi)
        t = t / s
        env = torch.exp(-0.5 * t ** 2) * math.pi ** (-0.25) * torch.sqrt(1 / s)
        re = F.conv1d(x, (torch.cos(self.omega * t) * env).view(-1, 1, M), padding=(M - 1) // 2)
        if not self.analytic: return re
        im = F.conv1d(x, (torch.sin(self.omega * t) * env).view(-1, 1, M), padding=(M - 1) // 2)
        return torch.sqrt(re ** 2 + im ** 2 + 1e-6)                     # JMNet v2: phase-invariant envelope (analytic Morlet)


class SEBlock(nn.Module):
    def __init__(self, c, reduction_ratio=4):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, max(1, c // reduction_ratio)), nn.ReLU(), nn.Linear(max(1, c // reduction_ratio), c))

    def forward(self, x):
        m = torch.sigmoid(self.mlp(x.mean((2, 3)))).view(x.shape[0], -1, 1, 1)
        return torch.relu(m * x + x), m


class ConvBlock(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, n_freq, k, pool1, drop):
        super().__init__()
        self.Conv_0 = nn.Sequential(nn.Conv2d(in_ch, mid_ch, (n_freq, k), stride=(1, 2)), nn.BatchNorm2d(mid_ch),
                                    nn.LeakyReLU(), nn.MaxPool2d((1, pool1)), nn.Dropout(drop))
        self.Conv_1 = nn.Sequential(nn.Conv2d(mid_ch, out_ch, (1, k), stride=(1, 2)), nn.BatchNorm2d(out_ch),
                                    nn.LeakyReLU(), nn.MaxPool2d((1, 4)), nn.Dropout(drop))
        self.chan_atten1, self.chan_atten2 = SEBlock(mid_ch), SEBlock(out_ch)

    def forward(self, x):
        low, _ = self.chan_atten1(self.Conv_0(x))
        high, _ = self.chan_atten2(self.Conv_1(low))
        return high, low


class CosineLinear(nn.Module):
    """Prototype / cosine classifier: logits = s * cos(f, w_c) (normalised features and class prototypes)."""

    def __init__(self, n_in, n_out, s=16.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, n_in) * 0.01); self.s = s; self.in_features = n_in

    def forward(self, f):
        return self.s * F.normalize(f, dim=-1) @ F.normalize(self.weight, dim=-1).T


class ConvBlockF(nn.Module):
    """JMNet v2 factorised SSTFB: spatial 1x1 (electrodes -> S) -> depthwise spectral (K x 1) -> depthwise temporal
    (1 x k, stride 2) -> pointwise S -> mid, then the original second stage. ~100x fewer parameters than Conv2d(E, mid, (K, k))."""

    def __init__(self, in_ch, mid_ch, out_ch, n_freq, k, pool1, drop, S=16):
        super().__init__()
        self.Conv_0 = nn.Sequential(nn.Conv2d(in_ch, S, 1), nn.Conv2d(S, S, (n_freq, 1), groups=S),
                                    nn.Conv2d(S, S, (1, k), stride=(1, 2), groups=S), nn.Conv2d(S, mid_ch, 1), nn.BatchNorm2d(mid_ch),
                                    nn.LeakyReLU(), nn.MaxPool2d((1, pool1)), nn.Dropout(drop))
        self.Conv_1 = nn.Sequential(nn.Conv2d(mid_ch, out_ch, (1, k), stride=(1, 2)), nn.BatchNorm2d(out_ch),
                                    nn.LeakyReLU(), nn.MaxPool2d((1, 4)), nn.Dropout(drop))
        self.chan_atten1, self.chan_atten2 = SEBlock(mid_ch), SEBlock(out_ch)

    def forward(self, x):
        low, _ = self.chan_atten1(self.Conv_0(x))
        high, _ = self.chan_atten2(self.Conv_1(low))
        return high, low


class JMNet(nn.Module):
    def __init__(self, n_chans, n_times, n_classes, bands="analysis", n_kernels=8, filter_size=120, C1=32, C2=64,
                 k=15, pool1=8, drop=0.25, sfreq=SFREQ, cos_head=False, factorized=False, analytic=False):
        super().__init__()
        bands = JM_BANDS[bands] if isinstance(bands, str) else bands
        self.n_kernels = n_kernels
        self.cwconv_list = nn.ModuleList(CWConv(np.linspace(lo, hi, n_kernels, endpoint=False).tolist(), filter_size, sfreq,
                                                analytic=analytic and lo >= 4) for lo, hi in bands)   # < 4 Hz stays signed (slow potentials)
        Block = ConvBlockF if factorized else ConvBlock
        self.sstfb_list = nn.ModuleList(Block(n_chans, C1, C2, n_kernels, k, pool1, drop) for _ in bands)
        self.global_branch = nn.Sequential(nn.Conv2d(C1 * len(bands), C2, (1, k), stride=(1, 2)), nn.BatchNorm2d(C2),
                                           nn.LeakyReLU(), nn.MaxPool2d((1, 4)), nn.Dropout(drop))
        self.global_se = SEBlock(C2, reduction_ratio=8)
        with torch.no_grad():
            n_feat = self.features(torch.zeros(2, n_chans, n_times)).shape[1]
        self.linear = CosineLinear(n_feat, n_classes) if cos_head else nn.Linear(n_feat, n_classes)

    def features(self, x):
        B, C, T = x.shape
        out = x.reshape(B * C, 1, T)
        lows, highs = [], []
        for cw, blk in zip(self.cwconv_list, self.sstfb_list):
            high, low = blk(cw(out).view(B, C, self.n_kernels, -1))
            lows.append(low); highs.append(high)
        g, _ = self.global_se(self.global_branch(torch.cat(lows, 1)))
        return torch.cat([torch.cat(highs, 1), g], 1).flatten(1)

    def forward(self, x):
        return self.linear(self.features(x))


# ------------------------------------------------------------------------------------------------ builders
def build(name, arch, n_chans, n_times, ch_names, n_classes=3):
    from braindecode import models as M
    a = dict(arch)
    kw = dict(n_chans=n_chans, n_outputs=n_classes, n_times=n_times)
    if name == "eegnet":
        return M.EEGNet(**kw, F1=a["F1"], D=a["D"], F2=a["F1"] * a["D"], kernel_length=a["kernel_length"], drop_prob=a["drop_prob"])
    if name == "shallow":
        return M.ShallowFBCSPNet(**kw, n_filters_time=a["n_filters"], n_filters_spat=a["n_filters"], filter_time_length=a["filter_time_length"],
                                 pool_time_length=a["pool_time_length"], pool_time_stride=a["pool_time_stride"], drop_prob=a["drop_prob"])
    if name == "deep4":
        n = a["n_filters"]
        return M.Deep4Net(**kw, n_filters_time=n, n_filters_spat=n, n_filters_2=2 * n, n_filters_3=4 * n, n_filters_4=8 * n,
                          filter_time_length=a["filter_length"], filter_length_2=a["filter_length"], filter_length_3=a["filter_length"],
                          filter_length_4=a["filter_length"], pool_time_length=a["pool"], pool_time_stride=a["pool"], drop_prob=a["drop_prob"])
    if name == "fbcnet":
        return M.FBCNet(**kw, sfreq=SFREQ, n_bands=a["n_bands"], n_filters_spat=a["n_filters_spat"], stride_factor=a["stride_factor"])
    if name == "conformer":
        return M.EEGConformer(**kw, n_filters_time=a["n_filters_time"], filter_time_length=a["filter_time_length"],
                              pool_time_length=a["pool_time_length"], pool_time_stride=a["pool_time_stride"], num_layers=a["num_layers"],
                              num_heads=a["num_heads"], drop_prob=a["drop_prob"], att_drop_prob=a["att_drop_prob"])
    if name == "atcnet":
        return M.ATCNet(n_chans=n_chans, n_outputs=n_classes, n_times=n_times, sfreq=SFREQ,
                        conv_block_kernel_length_1=a["kernel_length_1"], conv_block_pool_size_1=a["pool_1"], conv_block_pool_size_2=a["pool_2"],
                        n_windows=a["n_windows"], num_heads=a["num_heads"], tcn_depth=a["tcn_depth"], conv_block_dropout=a["conv_dropout"])
    if name == "jmnet":
        return JMNet(n_chans, n_times, n_classes, **a)
    if name == "reve":
        import common as C                                         # sim/common.py (REVE wrapper used by the leaderboard)
        return C.SUB.ReveWrap(n_classes, ch_names)
    raise KeyError(name)


# ------------------------------------------------------------------------------------------------ spaces
BACKBONES = ["eegnet", "shallow", "deep4", "fbcnet", "conformer", "atcnet", "jmnet", "reve"]
LABELS = {"eegnet": "EEGNet", "shallow": "ShallowFBCSPNet", "deep4": "Deep4Net", "fbcnet": "FBCNet", "conformer": "EEGConformer",
          "atcnet": "ATCNet", "jmnet": "JMNet (WKN)", "reve": "REVE (pretrained)"}

# standard `base` training expressed in epochs: 1,500 steps x 64 / 1,325 windows (PROTEUS round training set) = 72
BASE_TRAIN = dict(lr=1e-3, wd=0.05, epochs=72, bs=64, ls=0.1, aug=True, sessbatch=False, align="ea")

ARCH_DEFAULT = {
    "eegnet": dict(F1=8, D=2, kernel_length=64, drop_prob=0.25),
    "shallow": dict(n_filters=40, filter_time_length=25, pool_time_length=75, pool_time_stride=15, drop_prob=0.5),
    "deep4": dict(n_filters=25, filter_length=10, pool=3, drop_prob=0.5),
    "fbcnet": dict(n_bands=9, n_filters_spat=32, stride_factor=4),
    "conformer": dict(n_filters_time=40, filter_time_length=25, pool_time_length=75, pool_time_stride=15, num_layers=6, num_heads=10,
                      drop_prob=0.5, att_drop_prob=0.5),
    "atcnet": dict(kernel_length_1=64, pool_1=8, pool_2=7, n_windows=5, num_heads=2, tcn_depth=2, conv_dropout=0.3),
    "jmnet": dict(bands="analysis", n_kernels=8, filter_size=120, C1=32, C2=64, k=15, pool1=8, drop=0.25),
    "reve": dict(),
}
TRAIN_DEFAULT = {b: dict(BASE_TRAIN) for b in BACKBONES}
TRAIN_DEFAULT["fbcnet"]["aug"] = False                                   # as in `base`
TRAIN_DEFAULT["reve"] = dict(lr=1e-4, wd=0.05, epochs=15, bs=32, ls=0.1, aug=False, sessbatch=False, align="zscore")  # leaderboard REVE

LR_RANGE = {b: (1e-4, 5e-3) for b in BACKBONES}; LR_RANGE["reve"] = (1e-5, 1e-3)
EPOCH_RANGE = {b: (15, 250) for b in BACKBONES}; EPOCH_RANGE["reve"] = (3, 60)
BS_CHOICES = {b: [32, 64, 128] for b in BACKBONES}; BS_CHOICES["reve"] = [16, 32]


def suggest(trial, bb):
    """Common training space + the backbone's architecture space."""
    tr = dict(lr=trial.suggest_float("lr", *LR_RANGE[bb], log=True),
              wd=trial.suggest_float("wd", 1e-4, 1e-1, log=True),
              epochs=trial.suggest_int("epochs", *EPOCH_RANGE[bb], log=True),
              bs=trial.suggest_categorical("bs", BS_CHOICES[bb]),
              ls=trial.suggest_float("ls", 0.0, 0.2),
              aug=trial.suggest_categorical("aug", [False, True]),
              sessbatch=trial.suggest_categorical("sessbatch", [False, True]),
              align=trial.suggest_categorical("align", ["ea", "zscore"]))
    s = trial.suggest_categorical; f = trial.suggest_float
    if bb == "eegnet":
        ar = dict(F1=s("F1", [8, 16, 32]), D=s("D", [1, 2, 4]), kernel_length=s("kernel_length", [32, 64, 96]), drop_prob=f("drop_prob", 0.0, 0.6))
    elif bb == "shallow":
        ar = dict(n_filters=s("n_filters", [20, 40, 80]), filter_time_length=s("filter_time_length", [13, 25, 40]),
                  pool_time_length=s("pool_time_length", [30, 50, 75]), pool_time_stride=s("pool_time_stride", [8, 15]), drop_prob=f("drop_prob", 0.0, 0.6))
    elif bb == "deep4":
        ar = dict(n_filters=s("n_filters", [16, 25, 40]), filter_length=s("filter_length", [5, 10]), pool=s("pool", [2, 3]), drop_prob=f("drop_prob", 0.0, 0.6))
    elif bb == "fbcnet":
        ar = dict(n_bands=s("n_bands", [6, 9, 12]), n_filters_spat=s("n_filters_spat", [16, 32, 64]), stride_factor=s("stride_factor", [2, 4, 8]))
    elif bb == "conformer":
        ar = dict(n_filters_time=s("n_filters_time", [20, 40]), filter_time_length=s("filter_time_length", [13, 25]),
                  pool_time_length=s("pool_time_length", [37, 75]), pool_time_stride=s("pool_time_stride", [8, 15]),
                  num_layers=s("num_layers", [2, 4, 6]), num_heads=s("num_heads", [4, 5, 10]),
                  drop_prob=f("drop_prob", 0.0, 0.6), att_drop_prob=f("att_drop_prob", 0.0, 0.6))
    elif bb == "atcnet":
        ar = dict(kernel_length_1=s("kernel_length_1", [32, 64]), pool_1=s("pool_1", [4, 8]), pool_2=s("pool_2", [4, 7]),
                  n_windows=s("n_windows", [3, 5]), num_heads=s("num_heads", [2, 4]), tcn_depth=s("tcn_depth", [1, 2]),
                  conv_dropout=f("conv_dropout", 0.0, 0.5))
    elif bb == "jmnet":
        ar = dict(bands=s("bands", list(JM_BANDS)), n_kernels=s("n_kernels", [4, 8, 12]), filter_size=s("filter_size", [60, 90, 120, 180]),
                  C1=s("C1", [16, 32]), C2=s("C2", [32, 64]), k=s("k", [7, 15]), pool1=s("pool1", [4, 8]), drop=f("drop", 0.0, 0.5))
    else:
        ar = {}
    return tr, ar


def default_params(bb):
    """Optuna parameter dict for the default config (enqueued as trial 0)."""
    return {**TRAIN_DEFAULT[bb], **ARCH_DEFAULT[bb]}


def split_params(bb, params):
    tr_keys = set(BASE_TRAIN)
    return {k: v for k, v in params.items() if k in tr_keys}, {k: v for k, v in params.items() if k not in tr_keys}
