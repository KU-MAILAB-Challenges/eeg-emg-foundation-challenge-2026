"""Model definition and Solver: the main file of the submission zip.  train.py imports the model from here.

In the evaluation the delivered part of each recording is one stream: a fresh copy of the model (copy.deepcopy, then reset_state()) receives its windows one
at a time (B = 1) in chronological order.
The model uses only the current window, earlier windows of the same stream and the elapsed window count (no recording length, later
windows, timestamps or identifiers).
If predict receives B windows at once, they are the next B windows of the same stream and are handled one after the other.
The submission (class Model) pools eleven Nets (nine context heads, two window models) and one SeqMember, and turns the pooled
distribution into seconds once.

Terms: a window is 5 s of EEG (channels TP9, AF7, AF8, TP10; 640 samples).  The elapsed window count t is the number of windows that the
stream delivered before the current one.  A view is the input of a view encoder: the current window and the K − 1 windows before it.
The token h is the output of the encoder (160 values).  TP and AF are the channel pairs TP9 / TP10 and AF7 / AF8.
A member is one of the pooled models.  Reading a distribution means turning it into one answer in seconds (Net.seconds).

Net = encoder (Net.body) + head.  Without view, the encoder is EEGNeX on one window (4 channels, 640 samples).  Options (README section 9
describes those used in the submission):
 head mse  the last layer of EEGNeX gives the answer in seconds (NeuralBench baseline).
 head hlg  (HL-Gauss training targets) h -> logits of 121 bins (0, 5, ..., 600 s).  The answer is the median of p(bin | input) × reading weight (Net.seconds).  The
           reading weight of a bin is its metric weight divided by its mean training weight (loss weight; drawing weight in stages 0
           and 1).
 xread 1   the reading weights depend on the elapsed window count t: the reading table wtab has one row per t (0–299; larger t use
           the last row).  If bin k were the answer, the stream would have t + k + 1 windows (to within one); the metric weight follows
           from this assumed length.  The real length is not used (last bin: see train.exact_read).  In the submitted heads the correction table is already multiplied into wtab (README section 6).
 ctx M     context head on top of hlg: causal attention layers, each over the last M positions (the current one included; stacked
           layers reach further back), add a residual to the logits (0 at the start of training).  The input of the head for one
           window, the head token, is h, the elapsed window count (elapsed_feat) and the values that cml, spec, fine and sem append.
 cml 1     appends the running mean of a learned projection of h since the start of the stream.
 spec 1    appends 22 spectral values of the current window (spectral), standardised with the training windows (spec 2: also their
           running mean since the start of the stream; spec 3: also their mean over the first 12 windows of the stream; both only up
           to the current window).
 srob 1    the spectral values use, in each bin, the minimum over the live channels of a pair instead of the mean (noise on one
           channel or its loss then has less effect; not for AF7 − AF8).
 fine 1    appends 82 more spectral values: for each of TP and AF 39 relative log powers in 1-Hz bins (1–40 Hz) and the centroids of
           7–13 Hz (α) and 4–13 Hz (θα).  They show shapes that disappear in band sums, such as alpha slowing or a spindle peak.
 sem 1     (view encoder, spec 1) appends one slow eye movement (SEM) value from the unprocessed AF7 − AF8 of the 60-s view (sem_index; 0
           if it cannot be computed).
 ycap C    the bins of the context head are 0, 5, ..., C s (widen).  Reading adds the weighted mass above 600 s to the 600-s bin, so
           the answer stays within 0–600 s.
 gru n     n GRU layers instead of the attention layers of the context head.
 view K    view encoder (needs front): its input is the last K windows, the current one included, concatenated in time (K × 5 s; at
           the start of a stream the missing windows are copies of the first one).  Front end of each window: guard (input clean-up)
           -> linear detrending -> 35-Hz zero-phase low-pass inside the window (edges reflected) -> division by the IQR scale of the live
           channels -> clipping at ±20.  EEGNeX (4 channels, 640 K samples) follows; its last layer (1920 -> 160 for K = 12) gives h.  The spectral values still come from the current
           window alone.
 tdep D    D residual dilated convolutions (TDBlock, unrelated to the TD(λ) target) after block_4 of EEGNeX (32 Hz; dilations
           8 · 2^i, stochastic depth sd).
 coarse C  (view encoder, C ≥ K) a coarse branch inside the encoder (body.crs, Coarse) reads the slow waveform of the last C windows
           (4 Hz; window means and trends are kept) and adds its output to h (0 at the start of training).  For this branch a stream
           keeps only the coarse front-end output of the last C windows.
 arch A    (view encoder) another architecture instead of EEGNeX with its TDBlocks (ARCHS: contrawr, sparcnet, attnsleep, tcformer);
           the rest is the same.  attnsleep_ds8 (with view 96) is AttnSleep on the last 96 windows (8 min), low-pass filtered at 7 Hz
           and reduced to 16 Hz (Decim).
 guard 1   input clean-up also before the spectral values and the single-window encoder (the front end always applies it).
 front 2   scale per view (vnorm).   fro 1  FactorReadout.   dim, layers, heads  size of the context head (--hdim, --hlayers; heads 4).
Submission: all Nets have head hlg, guard 1, view 12 and front 1, with tdep 4 and sd 0.5 (EEGNeX) or arch; the nine heads also have
ctx 48, xread 1, spec 1, srob 1, fine 1, dim 128, layers 4 and heads 4.  Not used: mse, cml, spec 2 and 3, fine 2–4, sem, ycap, gru,
coarse, fro, front 2 and attnsleep_ds8.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrize import register_parametrization

from benchmark_utils.base_solver import CompetSolver

CAP, STEP = 600.0, 5.0
NB = int(CAP / STEP) + 1                        # centres of the 121 bins: 0, 5, ..., 600 s
EMB = 160                                       # size of the token h (one window: 8 filters × 20 time points before the last layer of EEGNeX)
TMAX = 300                                      # rows of the reading table: elapsed window counts 0 ... 299 (larger counts use the last row)
FIRST = 12                                      # spec 3: number of reference windows (the first minute of the stream)


def elapsed_feat(e):
    """Elapsed window count e (0 for the first window) -> one value log(1 + e) / log(301), shape (..., 1): 0 at e = 0, 1 at e = 300, above 1
    for larger e."""
    return torch.log1p(e.float()).unsqueeze(-1) / math.log(301.0)


BANDS = ((0.5, 2), (2, 4), (4, 8), (8, 12), (12, 15), (15, 30), (30, 45))
NSPEC = 2 * (len(BANDS) + 3) + 2                # per channel pair: 7 relative band powers, total power, centroid, line length; + eye movements (AF7 − AF8) and slow waves (AF − TP)
NFINE = 2 * (39 + 2)                            # fine: per pair 39 bins of 1 Hz (1–40 Hz) and 2 centroids
EHI = [lo for lo in range(40, 56) if not 48 <= lo < 52]   # fine 4: 1-Hz bins from 40 to 56 Hz without 48–52 Hz (50-Hz mains ± 2 Hz)
NFINES = {0: 0, 1: NFINE, 2: NFINE + 2 * 39, 3: NFINE + 2 * 39, 4: NFINE + 2 * len(EHI)}   # number of values added for each setting of fine
SEM_SEG, SEM_HOP = 2560, 1280                   # sem: 20-s Hann segments, 10-s hop (0.05-Hz bins)


def spectral(X, robust=False, fine=False):
    """Windows (N, 4, 640) -> spectral values (N, NSPEC + NFINES[fine]).  Welch power (four 2-s Hann segments, half overlap, 0.5-Hz bins),
    averaged within each channel pair (TP = TP9, TP10; AF = AF7, AF8).  Per pair: log power of each band relative to the total, log total
    power (0.5–45 Hz), centroid (1–40 Hz, ÷ 40) and log line length.  Then the log power of AF7 − AF8 at 0.2–1 Hz (horizontal eye movements)
    and the difference AF − TP of the slow waves (log power at 0.5–2 Hz).
    robust: power (in each bin) and line length are the minimum over the live channels of a pair (SD > 0.5 µV; not for AF7 − AF8) instead of the mean.  Noise
    only adds power, so when one channel is noisy or lost, the value of the other one remains (0 if both are lost).
    fine 1: adds, per pair, the log power in 39 bins of 1 Hz (1–40 Hz) relative to the total and the centroids of 7–13 Hz and 4–13 Hz
    (÷ 10).
    fine 2: fine 1 + coherence between the hemispheres (TP9–TP10 and AF7–AF8; 1-Hz bins, 1–40 Hz; Welch over the four segments; with robust
    0 for a pair with a lost channel).
    fine 3: fine 1 + SD of the log power in 1-Hz bins over the four segments (per pair; with robust the minimum over the live channels).
    fine 4: fine 1 + per pair the relative log power in 1-Hz bins from 40 to 56 Hz (the 12 bins of EHI, without 48–52 Hz)."""
    X = X.float()
    seg = X.unfold(-1, 256, 128)
    seg = seg - seg.mean(-1, keepdim=True)
    Fz = torch.fft.rfft(seg * torch.hann_window(256, device=X.device), dim=-1)                       # (N, 4, 4, 129)
    P = (Fz.abs() ** 2).mean(-2)                                                                     # (N, 4, 129)
    f = torch.arange(129, device=X.device) * 0.5
    band = lambda p, lo, hi: p[..., (f >= lo) & (f < hi)].sum(-1)
    if robust:
        dead = X.std(-1) <= 0.5                                                                      # (N, 4)
        P = P.masked_fill(dead.unsqueeze(-1), math.inf)
        LL = (X[..., 1:] - X[..., :-1]).abs().mean(-1).masked_fill(dead, math.inf)
    out, slow, extra = [], [], []
    for ch in ((0, 3), (1, 2)):
        if robust:
            p, ll = P[:, ch].amin(1).nan_to_num(posinf=0.0), LL[:, ch].amin(1).nan_to_num(posinf=0.0)
        else:
            p, ll = P[:, ch].mean(1), (X[:, ch, 1:] - X[:, ch, :-1]).abs().mean((-1, -2))
        tot = torch.log(band(p, 0.5, 45) + 1e-3)
        out += [torch.log(band(p, lo, hi) + 1e-3) - tot for lo, hi in BANDS]
        k = (f >= 1) & (f < 40)
        out += [tot, (p[:, k] * f[k]).sum(-1) / (p[:, k].sum(-1) + 1e-3) / 40.0, torch.log(ll + 1e-3)]
        slow.append(torch.log(band(p, 0.5, 2) + 1e-3))
        if fine:
            lo = torch.arange(1, 40, device=X.device)
            M = ((f.view(-1, 1) >= lo) & (f.view(-1, 1) < lo + 1)).to(p.dtype)             # (129, 39)
            extra += list((torch.log(p @ M + 1e-3) - tot.unsqueeze(-1)).unbind(-1))
            for lo, hi in ((7, 13), (4, 13)):
                k = (f >= lo) & (f < hi)
                extra.append((p[:, k] * f[k]).sum(-1) / (p[:, k].sum(-1) + 1e-3) / 10.0)
            if fine == 4:
                eh = torch.tensor(EHI, device=X.device)
                Mh = ((f.view(-1, 1) >= eh) & (f.view(-1, 1) < eh + 1)).to(p.dtype)          # (129, 12)
                extra += list((torch.log(p @ Mh + 1e-3) - tot.unsqueeze(-1)).unbind(-1))
    if fine in (2, 3):
        lo = torch.arange(1, 40, device=X.device)
        M = ((f.view(-1, 1) >= lo) & (f.view(-1, 1) < lo + 1)).to(P.dtype)                   # (129, 39)
        if fine == 2:
            for a_, b_ in ((0, 3), (1, 2)):
                C = (Fz[:, a_] * Fz[:, b_].conj()).mean(-2)                                    # (N, 129) cross-spectrum
                Pa, Pb = (Fz[:, a_].abs() ** 2).mean(-2), (Fz[:, b_].abs() ** 2).mean(-2)
                coh = ((C.real @ M) ** 2 + (C.imag @ M) ** 2) / ((Pa @ M) * (Pb @ M) + 1e-6)
                if robust:
                    coh = coh.masked_fill((dead[:, a_] | dead[:, b_]).unsqueeze(-1), 0.0)
                extra += list(coh.unbind(-1))
        else:
            V = torch.log((Fz.abs() ** 2) @ M + 1e-3).std(-2)                                  # (N, 4, 39)
            if robust:
                V = V.masked_fill(dead.unsqueeze(-1), math.inf)
            for ch in ((0, 3), (1, 2)):
                v = V[:, ch].amin(1).nan_to_num(posinf=0.0) if robust else V[:, ch].mean(1)
                extra += list(v.unbind(-1))
    e = X[:, 1] - X[:, 2]
    pe = torch.fft.rfft((e - e.mean(-1, keepdim=True)) * torch.hann_window(640, device=X.device), dim=-1).abs() ** 2
    out += [torch.log(pe[:, 1:6].mean(-1) + 1e-3), slow[1] - slow[0]]            # 0.2-Hz bins 1–5 = 0.2–1 Hz
    return torch.stack(out + extra, -1)


def sem_index(h, ok):
    """Slow eye movement (SEM) value: horizontal eye signal h (N, 640 K) (K windows concatenated), usable windows ok (N, K) -> (N,).
    Welch over those 20-s Hann segments (segment mean removed, 10-s hop; for even K the last one ends with the view) whose windows are all
    usable: log power at 0.1–0.5 Hz minus log power at 0.5–2 Hz.  NaN without such a segment (spec_feat sets it to 0 after
    standardisation)."""
    K = ok.shape[-1]
    w, s = SEM_SEG // 640, SEM_HOP // 640
    assert h.shape[-1] == 640 * K and K >= w and (K - w) % s == 0, (h.shape, K)
    seg = h.double().unfold(-1, SEM_SEG, SEM_HOP)                                  # (N, segments, 2560)
    use = ok.unfold(-1, w, s).all(-1).to(seg.dtype)                                # (N, segments)
    win = torch.hann_window(SEM_SEG, periodic=False, dtype=seg.dtype, device=h.device)
    P = (torch.fft.rfft((seg - seg.mean(-1, keepdim=True)) * win, dim=-1).abs() ** 2 * use.unsqueeze(-1)).sum(1) \
        / use.sum(1, keepdim=True)                                                 # no usable segment: 0 / 0 = NaN
    f = torch.fft.rfftfreq(SEM_SEG, 1 / 128.0, dtype=seg.dtype, device=h.device)
    band = lambda lo, hi: P[:, (f >= lo) & (f < hi)].sum(-1)  # noqa: E731
    return (torch.log(band(0.1, 0.5) + 1e-6) - torch.log(band(0.5, 2.0) + 1e-6)).float()


class Block(nn.Module):
    """Pre-LayerNorm attention and FFN.  Keys are only the last k positions (the current one included), with a bias for each attention head
    and relative distance."""

    def __init__(self, dim, heads, k):
        super().__init__()
        self.h, self.k = heads, k
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.o = nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.rel = nn.Parameter(torch.zeros(heads, k))      # distances 0 ... k − 1

    def attend(self, xq, xkv, dist):
        """xq (B, Lq, D), xkv (B, Lk, D), dist (Lq, Lk) = integer distance, query position − key position (masked outside 0 ... k − 1)."""
        B, Lq, D = xq.shape
        q = F.linear(self.n1(xq), self.qkv.weight[:D], self.qkv.bias[:D])
        kv = F.linear(self.n1(xkv), self.qkv.weight[D:], self.qkv.bias[D:])
        k, v = kv.chunk(2, -1)
        sh = lambda t: t.view(B, -1, self.h, D // self.h).transpose(1, 2)
        ok = (dist >= 0) & (dist < self.k)
        bias = self.rel[:, dist.clamp(0, self.k - 1)].masked_fill(~ok, float("-inf"))
        a = F.scaled_dot_product_attention(sh(q), sh(k), sh(v), attn_mask=bias.unsqueeze(0))
        x = xq + self.o(a.transpose(1, 2).reshape(B, Lq, D))
        return x + self.ff(self.n2(x))


def guard(X):
    """Input clean-up of each window: NaN and inf -> 0, the mean of each channel is removed, flat channels (SD ≤ 0.5 µV) -> 0 (the same as a
    lost channel)."""
    X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = X - X.mean(-1, keepdim=True)
    return X * (X.std(-1, keepdim=True) > 0.5)


def fir_lowpass(n=63, fc=35.0, fs=128.0):
    """Taps of a zero-phase low-pass filter (Hamming-windowed sinc, n symmetric taps, sum 1)."""
    m = torch.arange(n, dtype=torch.float64) - (n - 1) / 2
    h = torch.sinc(2 * fc / fs * m) * torch.hamming_window(n, periodic=False, dtype=torch.float64)
    return (h / h.sum()).float()


def iqr_scale(X):
    """(..., T) -> IQR / 1.349 along the last axis (linearly interpolated quartiles as in torch.quantile, but without its limit on the input
    size)."""
    S, T = X.sort(-1).values, X.shape[-1]

    def q(p):
        i = p * (T - 1)
        lo = int(math.floor(i))
        return S[..., lo] + (i - lo) * (S[..., min(lo + 1, T - 1)] - S[..., lo])
    return (q(0.75) - q(0.25)) / 1.349


class TDBlock(nn.Module):
    """Residual dilated temporal convolution of the view encoder (32 Hz, 32 feature maps): x + drop(ELU(BN(conv(x)))), drop = stochastic depth
    (Huang 2016; unrelated to the TD(λ) target): in training the branch of each sample is dropped with probability p and otherwise multiplied by 1 / (1 − p)."""

    def __init__(self, ch, k, dil, p):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, (1, k), dilation=(1, dil), padding="same", bias=False)
        self.bn = nn.BatchNorm2d(ch)
        self.p = p

    def forward(self, x):
        r = F.elu(self.bn(self.conv(x)))
        if self.training and self.p > 0:
            r = r * (torch.rand(len(x), 1, 1, 1, device=x.device) >= self.p).to(r.dtype) / (1 - self.p)
        return x + r


class FactorReadout(nn.Module):
    """Factorised last layer of the view encoder (8 filters × T time points, flattened -> EMB), 'what × where' for each output (Klindt et
    al. 2017): W[o, f, t] = w[o, f] · m[o, t].  Each row is limited to an L2 norm of 0.25, as in the last layer of EEGNeX; the flattened
    index is f · T + t."""

    def __init__(self, nf, nt, out, max_norm=0.25):
        super().__init__()
        self.max_norm = max_norm
        self.w = nn.Parameter(torch.empty(out, nf).uniform_(-1, 1) / math.sqrt(nf))
        self.m = nn.Parameter(torch.empty(out, nt).uniform_(-1, 1) / math.sqrt(nt))
        self.bias = nn.Parameter(torch.empty(out).uniform_(-1, 1) / math.sqrt(nf * nt))

    def forward(self, z):
        W = (self.w.unsqueeze(-1) * self.m.unsqueeze(1)).reshape(len(self.w), -1)
        return F.linear(z, W.renorm(2, 0, self.max_norm), self.bias)


class Coarse(nn.Module):
    """Coarse branch of the view encoder: a second time scale of the same input, like the small and large filters of DeepSleepNet.
    Coarse view (N, 4, 20 C) (cfront of each window, 4 Hz) -> per view: channel medians removed, division by one number (mean IQR / 1.349 of
    the live channels; amplitude changes inside the view stay), clipping at ±20 -> convolution (4 -> ch, 9 points) -> residual dilated
    convolutions (5 points, dilations 1 ... 32, receptive field ≈ 65 s) -> average pooling to nseg values -> linear layer (ch · nseg -> out,
    starts at 0)."""

    def __init__(self, out, ch=16, nseg=12):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv1d(4, ch, 9, padding=4, bias=False), nn.BatchNorm1d(ch), nn.ELU())
        self.convs = nn.ModuleList(nn.Conv1d(ch, ch, 5, dilation=d, padding="same", bias=False) for d in (1, 2, 4, 8, 16, 32))
        self.bns = nn.ModuleList(nn.BatchNorm1d(ch) for _ in self.convs)
        self.pool = nn.AdaptiveAvgPool1d(nseg)
        self.proj = nn.Linear(ch * nseg, out)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, Cv):
        Cv = Cv - Cv.median(-1, keepdim=True).values
        r = iqr_scale(Cv)
        live = r > 1e-6
        z = (r * live).sum(-1, keepdim=True) / live.sum(-1, keepdim=True).clamp(min=1)
        z = torch.where(live.any(-1, keepdim=True), z, torch.ones_like(z))
        x = self.inp((Cv / z.unsqueeze(-1)).clamp(-20.0, 20.0))
        for conv, bn in zip(self.convs, self.bns):
            x = x + F.elu(bn(conv(x)))
        return self.proj(self.pool(x).flatten(1))


def view_index(lens, k, device=None):
    """Concatenated sequences (lens = number of windows of each) -> the view of each window: the indices of the last k windows, itself
    included, oldest first (N, k).  At the start of a sequence its first window is repeated (as at the start of a stream)."""
    n = torch.as_tensor(list(lens))
    st = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
    v = torch.arange(int(n.sum())).view(-1, 1) - (k - 1) + torch.arange(k).view(1, -1)
    return torch.maximum(v, st.view(-1, 1)).to(device)


def stack_views(Fw, V):
    """Windows (M, 4, 640) and view indices (N, k) -> encoder input (N, 4, 640 k), concatenated in chronological order."""
    return Fw[V].permute(0, 2, 1, 3).reshape(len(V), Fw.shape[1], -1)


class MaxNormParametrize(nn.Module):
    """Limits the L2 norm of each row (slice along dim 0) to max_norm (ported from braindecode 1.8.1
    modules.parametrization.MaxNormParametrize, BSD-3).  It is a torch parametrisation: each time the weight is read, it is computed from
    the stored original (parametrizations.weight.original)."""

    def __init__(self, max_norm=1.0):
        super().__init__()
        self.max_norm = max_norm

    def forward(self, X):
        return X.renorm(p=2, dim=0, maxnorm=self.max_norm)


class Conv2dWithConstraint(nn.Conv2d):
    """2-D convolution with a max-norm constraint (ported from braindecode 1.8.1 modules.Conv2dWithConstraint, BSD-3): the default
    initialisation of nn.Conv2d is followed by Xavier uniform (random numbers are drawn twice, as in the original); the weight is
    parametrised with MaxNormParametrize."""

    def __init__(self, *args, max_norm=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm
        nn.init.xavier_uniform_(self.weight, gain=1)
        register_parametrization(self, "weight", MaxNormParametrize(self.max_norm))


class LinearWithConstraint(nn.Linear):
    """Linear layer with a max-norm constraint (ported from braindecode 1.8.1 modules.LinearWithConstraint, BSD-3): default initialisation
    of nn.Linear, then the weight is parametrised."""

    def __init__(self, *args, max_norm=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm
        register_parametrization(self, "weight", MaxNormParametrize(self.max_norm))


class Rearrange(nn.Module):
    """Replaces einops Rearrange in EEGNeX (block_1.0), only for the pattern "batch ch time -> batch 1 ch time".  einops 0.8.2 also makes
    the single call x.reshape(batch, 1, ch, time) for it (same values and strides); no parameters, same repr."""

    def __init__(self, pattern):
        super().__init__()
        assert pattern == "batch ch time -> batch 1 ch time", pattern
        self.pattern = pattern

    def __repr__(self):
        return f"{type(self).__name__}({self.pattern!r})"

    def forward(self, x):
        b, c, t = x.shape
        return x.reshape(b, 1, c, t)


class EEGNeX(nn.Module):
    """EEGNeX (Chen 2024), ported from braindecode 1.8.1 models.EEGNeX (BSD-3).  Layer names, Sequential indices, registration order and the
    random draws of the initialisation are the same, so the same seed gives the same values and a saved weights.pt loads with strict=True.
    The zip does not depend on the braindecode and einops of the submission image.
    block_1: (B, C, T) -> (B, 1, C, T) -> temporal convolution (1 × 64) -> BN; block_2: temporal convolution -> BN; block_3: depthwise
    convolution over the channels (C × 1, max-norm 1) -> BN -> ELU -> average pooling (1 × 4) -> dropout; block_4: temporal convolution with
    dilation 2 -> BN; block_5: the same with dilation 4 -> BN -> ELU -> average pooling (1 × 8) -> dropout -> flatten; final_layer: linear
    with max-norm 0.25.
    Left out: EEGModuleMixin (saved settings, Hub, torchinfo __str__, n_chans and n_times inferred from chs_info and sfreq, renaming in
    load_state_dict; EEGNeX has no names to rename)."""

    def __init__(self, n_chans, n_outputs, n_times, *, activation=nn.ELU, depth_multiplier=2, filter_1=8, filter_2=32,
                 drop_prob=0.5, kernel_block_1_2=64, kernel_block_4=16, dilation_block_4=2, avg_pool_block4=4,
                 kernel_block_5=16, dilation_block_5=4, avg_pool_block5=8, max_norm_conv=1.0, max_norm_linear=0.25):
        super().__init__()
        self.n_chans, self.n_outputs, self.n_times = n_chans, n_outputs, n_times
        self.max_norm_conv, self.max_norm_linear = max_norm_conv, max_norm_linear
        self.depth_multiplier = depth_multiplier
        self.filter_1 = filter_1
        self.filter_2 = filter_2
        self.filter_3 = self.filter_2 * self.depth_multiplier
        self.drop_prob = drop_prob
        self.activation = activation
        self.kernel_block_1_2 = (1, kernel_block_1_2)
        self.kernel_block_4 = (1, kernel_block_4)
        self.dilation_block_4 = (1, dilation_block_4)
        self.avg_pool_block4 = (1, avg_pool_block4)
        self.kernel_block_5 = (1, kernel_block_5)
        self.dilation_block_5 = (1, dilation_block_5)
        self.avg_pool_block5 = (1, avg_pool_block5)
        self.in_features = self._calculate_output_length()
        self.block_1 = nn.Sequential(
            Rearrange("batch ch time -> batch 1 ch time"),
            nn.Conv2d(in_channels=1, out_channels=self.filter_1, kernel_size=self.kernel_block_1_2, padding="same", bias=False),
            nn.BatchNorm2d(num_features=self.filter_1))
        self.block_2 = nn.Sequential(
            nn.Conv2d(in_channels=self.filter_1, out_channels=self.filter_2, kernel_size=self.kernel_block_1_2, padding="same",
                      bias=False),
            nn.BatchNorm2d(num_features=self.filter_2))
        self.block_3 = nn.Sequential(
            Conv2dWithConstraint(in_channels=self.filter_2, out_channels=self.filter_3, max_norm=max_norm_conv,
                                 kernel_size=(self.n_chans, 1), groups=self.filter_2, bias=False),
            nn.BatchNorm2d(num_features=self.filter_3),
            self.activation(),
            nn.AvgPool2d(kernel_size=self.avg_pool_block4, padding=(0, 1)),
            nn.Dropout(p=self.drop_prob))
        self.block_4 = nn.Sequential(
            nn.Conv2d(in_channels=self.filter_3, out_channels=self.filter_2, kernel_size=self.kernel_block_4,
                      dilation=self.dilation_block_4, padding="same", bias=False),
            nn.BatchNorm2d(num_features=self.filter_2))
        self.block_5 = nn.Sequential(
            nn.Conv2d(in_channels=self.filter_2, out_channels=self.filter_1, kernel_size=self.kernel_block_5,
                      dilation=self.dilation_block_5, padding="same", bias=False),
            nn.BatchNorm2d(num_features=self.filter_1),
            self.activation(),
            nn.AvgPool2d(kernel_size=self.avg_pool_block5, padding=(0, 1)),
            nn.Dropout(p=self.drop_prob),
            nn.Flatten())
        self.final_layer = LinearWithConstraint(in_features=self.in_features, out_features=self.n_outputs,
                                                max_norm=max_norm_linear)

    def forward(self, x):
        x = self.block_1(x)
        x = self.block_2(x)
        x = self.block_3(x)
        x = self.block_4(x)
        x = self.block_5(x)
        return self.final_layer(x)

    def _calculate_output_length(self):
        """Number of inputs of final_layer: filter_1 × the time length after the two average poolings (stride = kernel, one point of padding
        on each side), calculated as in the original."""
        p4, p5 = self.avg_pool_block4[1], self.avg_pool_block5[1]
        T3 = math.floor((self.n_times + 2 * 1 - p4) / p4) + 1
        T5 = math.floor((T3 + 2 * 1 - p5) / p5) + 1
        return self.filter_1 * T5

    def load_state_dict(self, state_dict, *args, **kwargs):
        """As EEGModuleMixin.load_state_dict in the original: there are no names to map, so the entries are passed on in order in a new dict
        (without _metadata).  Used only when the encoder itself is loaded; Net.load_state_dict does not call this method of its
        submodules."""
        return super().load_state_dict(dict(state_dict.items()), *args, **kwargs)


class ResBlock2d(nn.Module):
    """Residual block of ContraWR (same layers and names as braindecode 1.8.1 contrawr._ResBlock)."""

    def __init__(self, c_in, c_out, drop=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.relu = nn.ELU()
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.downsample = nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride=2, padding=1), nn.BatchNorm2d(c_out))
        self.dropout = nn.Dropout(drop)

    def forward(self, x):
        out = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        return self.dropout(self.maxpool(out + self.downsample(x)))


class ContraWR(nn.Module):
    """ContraWR encoder (Yang 2023): STFT magnitude of each channel (1-s rectangular segments, hop of 6 samples) -> four 2-D residual convolution blocks
    -> mean -> ELU -> linear.  Ported from braindecode 1.8.1 with its default settings (it is in the zip, so it does not depend on the
    braindecode version of the submission image)."""

    def __init__(self, n_out):
        super().__init__()
        ch = (4, 32, 64, 128, 256)
        self.convs = nn.ModuleList(ResBlock2d(a, b) for a, b in zip(ch, ch[1:]))
        self.activation_layer = nn.ELU()
        self.final_layer = nn.Linear(ch[-1], n_out)

    def forward(self, x):
        B, C, T = x.shape
        z = torch.stft(x.reshape(B * C, T), 128, hop_length=6, win_length=128, window=torch.ones(128, device=x.device),
                       normalized=True, center=True, onesided=True, return_complex=True)
        x = z.view(B, C, *z.shape[-2:]).abs()
        for conv in self.convs:
            x = conv(x)
        return self.final_layer(self.activation_layer(x.mean((2, 3))))


class DenseLayer(nn.Sequential):
    """Dense layer of SPaRCNet (ported from braindecode 1.8.1 sparcnet._DenseLayer, BSD-3; same layer names and order): BN -> ELU -> 1-point
    convolution (bottleneck 16 × growth 16 = 256) -> BN -> ELU -> 3-point convolution (growth 16) -> functional dropout -> concatenated
    after the input."""

    def __init__(self, in_channels, growth_rate=16, bottleneck_size=16, drop_prob=0.5):
        super().__init__()
        self.add_module("norm1", nn.BatchNorm1d(in_channels))
        self.add_module("elu1", nn.ELU())
        self.add_module("conv1", nn.Conv1d(in_channels, bottleneck_size * growth_rate, kernel_size=1, stride=1, bias=True))
        self.add_module("norm2", nn.BatchNorm1d(bottleneck_size * growth_rate))
        self.add_module("elu2", nn.ELU())
        self.add_module("conv2", nn.Conv1d(bottleneck_size * growth_rate, growth_rate, kernel_size=3, stride=1, padding=1,
                                           bias=True))
        self.drop_prob = drop_prob

    def forward(self, x):
        out = x
        for layer in self:
            out = layer(out)
        out = F.dropout(out, p=self.drop_prob, training=self.training)
        return torch.cat([x, out], dim=1)


class DenseBlock(nn.Sequential):
    """Dense block of SPaRCNet (ported from braindecode 1.8.1 sparcnet._DenseBlock, BSD-3): dense layers denselayer1 to
    denselayer<num_layers>."""

    def __init__(self, num_layers, in_channels, growth_rate=16, bottleneck_size=16, drop_prob=0.5):
        super().__init__()
        for i in range(num_layers):
            self.add_module(f"denselayer{i + 1}", DenseLayer(in_channels + i * growth_rate, growth_rate, bottleneck_size,
                                                             drop_prob))


class TransitionLayer(nn.Sequential):
    """Transition layer of SPaRCNet (ported from braindecode 1.8.1 sparcnet._TransitionLayer, BSD-3): BN -> ELU -> 1-point convolution ->
    2-point average pooling."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.add_module("norm", nn.BatchNorm1d(in_channels))
        self.add_module("elu", nn.ELU())
        self.add_module("conv", nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, bias=True))
        self.add_module("pool", nn.AvgPool1d(kernel_size=2, stride=2))


class SPARCNet(nn.Module):
    """SPaRCNet encoder (Jing 2023, a 1-D DenseNet), ported from braindecode 1.8.1 SPARCNet(n_chans, n_outputs, n_times) with its default
    settings (BSD-3; same layer names, registration order and _init_weights, so the same seed gives the same initial values).
    First convolution (7 points, stride 2, 2^(floor(log2 n_chans) + 1) feature maps) -> BN, ELU -> max pooling -> dense block + transition layer,
    floor(log2(n_times // 4)) times (10 times for 7680 samples) -> mean, ELU -> linear."""

    def __init__(self, n_chans, n_outputs, n_times, block_layers=4, growth_rate=16, bottleneck_size=16, drop_prob=0.5):
        super().__init__()
        out_channels = 2 ** (math.floor(math.log2(n_chans)) + 1)
        self.encoder = nn.Sequential()
        self.encoder.add_module("conv0", nn.Conv1d(n_chans, out_channels, kernel_size=7, stride=2, padding=3, bias=True))
        self.encoder.add_module("norm0", nn.BatchNorm1d(out_channels))
        self.encoder.add_module("act_layer", nn.ELU())
        self.encoder.add_module("pool0", nn.MaxPool1d(kernel_size=3, stride=2, padding=1))
        n = out_channels
        for i in range(math.floor(math.log2(n_times // 4))):
            self.encoder.add_module("denseblock%d" % (i + 1), DenseBlock(block_layers, n, growth_rate, bottleneck_size,
                                                                         drop_prob))
            n = n + block_layers * growth_rate
            self.encoder.add_module("transition%d" % (i + 1), TransitionLayer(n, n // 2))
            n = n // 2
        self.adaptative_pool = nn.AdaptiveAvgPool1d(1)
        self.activation_layer = nn.ELU()
        self.flatten_layer = nn.Flatten()
        self.final_layer = nn.Linear(n, n_outputs)
        self._init_weights()

    def _init_weights(self):
        """As in the original: Kaiming normal for convolutions, weight 1 and bias 0 for BN, bias 0 for linear layers (their weights keep the
        default initialisation)."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight.data)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.bias.data.zero_()

    def forward(self, X):
        emb = self.encoder(X)
        emb = self.adaptative_pool(emb)
        emb = self.activation_layer(emb)
        emb = self.flatten_layer(emb)
        return self.final_layer(emb)


def twin(make, src):
    """Builds another module with make(), restores the CPU random state and copies the values of src into the module: the same values and
    the same random sequence as copy.deepcopy(src) (AttnSleep in braindecode duplicates its attention convolutions and TCE layers with
    deepcopy)."""
    with torch.random.fork_rng(devices=[]):
        m = make()
    m.load_state_dict(src.state_dict())
    return m


class CausalConv1d(nn.Conv1d):
    """Causal 1-D convolution (ported from braindecode 1.8.1 modules.CausalConv1d, BSD-3): padding of (k − 1) d points on both sides; the
    last (k − 1) d output points are dropped."""

    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, dilation=dilation,
                         padding=(kernel_size - 1) * dilation)

    def forward(self, X):
        out = F.conv1d(X, self.weight, self.bias, stride=self.stride, padding=self.padding, dilation=self.dilation,
                       groups=self.groups)
        return out[..., : -self.padding[0]]


class SELayer(nn.Module):
    """Squeeze-and-excitation of AttnSleep (ported from braindecode 1.8.1 attn_sleep._SELayer, BSD-3): mean over time -> linear (÷ 16) ->
    ReLU -> linear -> sigmoid factor."""

    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(nn.Linear(channel, channel // reduction, bias=False), nn.ReLU(),
                                nn.Linear(channel // reduction, channel, bias=False), nn.Sigmoid())

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)


class SEBasicBlock(nn.Module):
    """Residual block of the AFR part of AttnSleep (ported from braindecode 1.8.1 attn_sleep._SEBasicBlock, BSD-3).  As in the original, the
    third argument of conv1 = Conv1d(inplanes, planes, stride) is kernel_size (= 1), and features is a Sequential of the same layers (two
    names for each in the state dict)."""

    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, reduction=16):
        super().__init__()
        self.conv1 = nn.Conv1d(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(planes, planes, 1)
        self.bn2 = nn.BatchNorm1d(planes)
        self.se = SELayer(planes, reduction)
        self.downsample = downsample
        self.stride = stride
        self.features = nn.Sequential(self.conv1, self.bn1, self.relu, self.conv2, self.bn2, self.se)

    def forward(self, x):
        residual = x
        out = self.features(x)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class MRCNN(nn.Module):
    """Multi-resolution convolutions of AttnSleep (ported from braindecode 1.8.1 attn_sleep._MRCNN, BSD-3): a branch with small filters (50
    points, stride 6) and a branch with large filters (400 points, stride 50) -> concatenated along time -> dropout -> AFR (residual block
    with squeeze-and-excitation, 128 -> after_reduced_cnn_size feature maps).  Both branches use the same GELU module, as in the
    original."""

    def __init__(self, after_reduced_cnn_size, kernel_size=7):
        super().__init__()
        drate = 0.5
        self.GELU = nn.GELU()
        self.features1 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=50, stride=6, bias=False, padding=24), nn.BatchNorm1d(64), self.GELU,
            nn.MaxPool1d(kernel_size=8, stride=2, padding=4), nn.Dropout(drate),
            nn.Conv1d(64, 128, kernel_size=8, stride=1, bias=False, padding=4), nn.BatchNorm1d(128), self.GELU,
            nn.Conv1d(128, 128, kernel_size=8, stride=1, bias=False, padding=4), nn.BatchNorm1d(128), self.GELU,
            nn.MaxPool1d(kernel_size=4, stride=4, padding=2))
        self.features2 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=400, stride=50, bias=False, padding=200), nn.BatchNorm1d(64), self.GELU,
            nn.MaxPool1d(kernel_size=4, stride=2, padding=2), nn.Dropout(drate),
            nn.Conv1d(64, 128, kernel_size=kernel_size, stride=1, bias=False, padding=3), nn.BatchNorm1d(128), self.GELU,
            nn.Conv1d(128, 128, kernel_size=kernel_size, stride=1, bias=False, padding=3), nn.BatchNorm1d(128), self.GELU,
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1))
        self.dropout = nn.Dropout(drate)
        self.inplanes = 128
        self.AFR = self._make_layer(SEBasicBlock, after_reduced_cnn_size, 1)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes * block.expansion))
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x1 = self.features1(x)
        x2 = self.features2(x)
        x_concat = torch.cat((x1, x2), dim=2)
        x_concat = self.dropout(x_concat)
        return self.AFR(x_concat)


def sleep_attention(query, key, value):
    """Dot-product attention of AttnSleep (ported from braindecode 1.8.1 attn_sleep._attention, BSD-3) -> (output, attention weights)."""
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    p_attn = F.softmax(scores, dim=-1)
    return torch.matmul(p_attn, value), p_attn


class MultiHeadedAttention(nn.Module):
    """Multi-head attention of AttnSleep (ported from braindecode 1.8.1 attn_sleep._MultiHeadedAttention, BSD-3).  The tokens are the AFR
    feature maps, and each attention head sees d_model / h time points.  Only keys and values go through causal convolutions (convs[1] and
    convs[2]; convs[0] is not used in the original either, so it has no gradient).  Dropout is applied to the attention weights before they
    multiply the values.
    The original also stores the attention weights in self.attn in every forward pass.  This is left out because nothing reads them and
    deepcopy fails after a forward pass with gradients (outputs and random sequence are the same)."""

    def __init__(self, h, d_model, after_reduced_cnn_size, dropout=0.1):
        super().__init__()
        assert isinstance(h, int) and h > 0 and d_model % h == 0, (h, d_model)
        self.d_per_head = d_model // h
        self.h = h
        self.attn = torch.empty(0)
        conv = lambda: CausalConv1d(after_reduced_cnn_size, after_reduced_cnn_size, 7)  # noqa: E731
        base = conv()                               # original: three deep copies of one layer (equal values)
        self.convs = nn.ModuleList([base, twin(conv, base), twin(conv, base)])
        self.linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value):
        nbatches = query.size(0)
        query = query.view(nbatches, -1, self.h, self.d_per_head).transpose(1, 2)
        key = self.convs[1](key).view(nbatches, -1, self.h, self.d_per_head).transpose(1, 2)
        value = self.convs[2](value).view(nbatches, -1, self.h, self.d_per_head).transpose(1, 2)
        _, attn_weights = sleep_attention(query, key, value)
        attn = self.dropout(attn_weights)
        x = torch.matmul(attn, value)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_per_head)
        return self.linear(x)


class ResidualLayerNormAttn(nn.Module):
    """Residual connection of AttnSleep (ported from braindecode 1.8.1 attn_sleep._ResidualLayerNormAttn, BSD-3):
    x + dropout(attn(LN(x), key, value))."""

    def __init__(self, size, dropout, fn_attn):
        super().__init__()
        self.norm = nn.LayerNorm(size, eps=1e-6)
        self.dropout = nn.Dropout(dropout)
        self.fn_attn = fn_attn

    def forward(self, x, key, value):
        x_norm = self.norm(x)
        out = self.fn_attn(x_norm, key, value)
        return x + self.dropout(out)


class ResidualLayerNormFF(nn.Module):
    """Residual connection of AttnSleep (ported from braindecode 1.8.1 attn_sleep._ResidualLayerNormFF, BSD-3): x + dropout(ff(LN(x)))."""

    def __init__(self, size, dropout, fn_ff):
        super().__init__()
        self.norm = nn.LayerNorm(size, eps=1e-6)
        self.dropout = nn.Dropout(dropout)
        self.fn_ff = fn_ff

    def forward(self, x):
        x_norm = self.norm(x)
        out = self.fn_ff(x_norm)
        return x + self.dropout(out)


class PositionwiseFeedForward(nn.Module):
    """FFN of AttnSleep (ported from braindecode 1.8.1 attn_sleep._PositionwiseFeedForward, BSD-3): linear -> ReLU -> dropout -> linear."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activate = nn.ReLU()

    def forward(self, x):
        return self.w_2(self.dropout(self.activate(self.w_1(x))))


class EncoderLayer(nn.Module):
    """TCE layer of AttnSleep (ported from braindecode 1.8.1 attn_sleep._EncoderLayer, BSD-3): the query is a causal convolution of the
    input; key and value are the input.  self_attn and feed_forward are the same modules as in the residual layers (two names in the state
    dict, as in the original)."""

    def __init__(self, size, self_attn, feed_forward, after_reduced_cnn_size, dropout):
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.residual_self_attn = ResidualLayerNormAttn(size=size, dropout=dropout, fn_attn=self_attn)
        self.residual_ff = ResidualLayerNormFF(size=size, dropout=dropout, fn_ff=feed_forward)
        self.conv = CausalConv1d(after_reduced_cnn_size, after_reduced_cnn_size, 7, dilation=1)

    def forward(self, x_in):
        query = self.conv(x_in)
        x = self.residual_self_attn(query, x_in, x_in)
        return self.residual_ff(x)


class TCE(nn.Module):
    """Temporal context encoder (TCE) of AttnSleep (ported from braindecode 1.8.1 attn_sleep._TCE, BSD-3): layers with the same initial
    values -> LayerNorm."""

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(layers[0].size, eps=1e-6)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class AttnSleep(nn.Module):
    """AttnSleep (Eldele 2021) as an encoder of one channel, ported from braindecode 1.8.1 AttnSleep(n_chans=1, n_outputs, n_times,
    sfreq=128, d_model=201, n_attn_heads=3) with its other default settings (BSD-3; same layer names, registration order and random draws,
    so the same seed gives the same initial values).
    MRCNN (kernel 7 for 128 Hz) -> two TCE layers -> flatten -> linear (the path for return_feats=False).  d_model must be the output length
    of the MRCNN.  As in the original, this length is measured with a zero input in eval mode, and any other value raises ValueError (7680
    samples give 161 + 40 = 201 time points, so without Decim only a view of 12 windows works).
    Left out: EEGModuleMixin (saved settings, renaming of fc to final_layer), configuration warnings, and storing self.attn in forward."""

    def __init__(self, n_outputs, n_times, sfreq=128, n_tce=2, d_model=201, d_ff=120, n_attn_heads=3, drop_prob=0.1,
                 after_reduced_cnn_size=30):
        super().__init__()
        mrcnn = MRCNN(after_reduced_cnn_size, 6 if sfreq == 125 else 7)
        feature_length = self._feature_length(mrcnn, n_times)
        if feature_length != d_model:
            raise ValueError(f"d_model is {d_model} but the feature extractor returns {feature_length} time steps for an "
                             f"input of {n_times} samples at {sfreq} Hz.")
        make = lambda: EncoderLayer(d_model, MultiHeadedAttention(n_attn_heads, d_model, after_reduced_cnn_size),  # noqa: E731
                                    PositionwiseFeedForward(d_model, d_ff, drop_prob), after_reduced_cnn_size, drop_prob)
        layer = make()                              # original: n_tce deep copies of one layer (equal values)
        tce = TCE([layer] + [twin(make, layer) for _ in range(n_tce - 1)])
        self.feature_extractor = nn.Sequential(mrcnn, tce)
        self.len_last_layer = feature_length * after_reduced_cnn_size
        self.return_feats = False
        self.final_layer = nn.Linear(self.len_last_layer, n_outputs)

    @staticmethod
    def _feature_length(mrcnn, n_times):
        training_states = [(module, module.training) for module in mrcnn.modules()]
        mrcnn.eval()
        try:
            with torch.no_grad():
                out = mrcnn(torch.zeros(1, 1, n_times))
        finally:
            for module, was_training in training_states:
                module.training = was_training
        return out.shape[-1]

    def forward(self, x):
        encoded_features = self.feature_extractor(x)
        encoded_features = encoded_features.contiguous().view(encoded_features.shape[0], -1)
        return self.final_layer(encoded_features)


class PerChan(nn.Module):
    """The same single-channel encoder f for each channel; the four outputs are concatenated and go through a linear layer (4 EMB ->
    EMB)."""

    def __init__(self, f):
        super().__init__()
        self.f = f
        self.p = nn.Linear(4 * EMB, EMB)

    def forward(self, x):
        B, C, T = x.shape
        return self.p(self.f(x.reshape(B * C, 1, T)).reshape(B, -1))


class Conv1dWithConstraint(nn.Conv1d):
    """1-D convolution with a max-norm constraint (ported from braindecode 1.8.1 modules.Conv1dWithConstraint, BSD-3): default
    initialisation of nn.Conv1d (not followed by Xavier as in the 2-D version); the weight is parametrised with MaxNormParametrize
    (parametrizations.weight.original)."""

    def __init__(self, *args, max_norm=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm
        register_parametrization(self, "weight", MaxNormParametrize(self.max_norm))


class GroupCausalConv1d(nn.Conv1d):
    """Causal 1-D convolution (ported from braindecode 1.8.1 modules.CausalConv1d, BSD-3) that, like the original, passes other arguments
    (such as groups) on to nn.Conv1d; the CausalConv1d above, for AttnSleep, does not take them.  Padding of (k − 1) d points on both sides;
    the last (k − 1) d output points are dropped."""

    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, **kwargs):
        if "padding" in kwargs:
            raise ValueError("The padding parameter is controlled internally by "
                             f"{type(self).__name__} class. You should not try to override this parameter.")
        super().__init__(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, dilation=dilation,
                         padding=(kernel_size - 1) * dilation, **kwargs)

    def forward(self, X):
        out = F.conv1d(X, self.weight, self.bias, stride=self.stride, padding=self.padding, dilation=self.dilation,
                       groups=self.groups)
        return out[..., : -self.padding[0]]


class DropPath(nn.Module):
    """Drops the branch of single samples = stochastic depth (ported from braindecode 1.8.1 modules.DropPath and functional.drop_path,
    BSD-3; original code from VISSL and timm).  Only in training, each sample is multiplied by Bernoulli(1 − p) / (1 − p), drawn as float32
    and converted to the dtype of x.  With p = 0 or in eval mode x is returned unchanged.  The choice depends only on Python values
    (drop_prob, training): no tensor values, host synchronisation or device copies."""

    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        probabilities = torch.full(shape, keep_prob, dtype=torch.float32, device=x.device)
        random_tensor = torch.bernoulli(probabilities).to(dtype=x.dtype)
        if keep_prob > 0.0:                         # scale_by_keep=True in the original
            random_tensor = random_tensor / keep_prob
        return x * random_tensor

    def extra_repr(self):
        return f"p={self.drop_prob}"


class TCRearrange(nn.Module):
    """Replaces einops Rearrange in TCFormer, only for its three patterns, with the torch calls that einops 0.8.2 makes for them (same
    values and strides, no parameters).  "batch nchans time -> batch 1 nchans time" = reshape (b, 1, c, t);
    "batch feat time -> batch time feat" and "batch time feat -> batch feat time" = permute (0, 2, 1) (a tensor view, no copy)."""

    SWAP = ("batch feat time -> batch time feat", "batch time feat -> batch feat time")

    def __init__(self, pattern):
        super().__init__()
        assert pattern in self.SWAP or pattern == "batch nchans time -> batch 1 nchans time", pattern
        self.pattern = pattern

    def __repr__(self):
        return f"{type(self).__name__}({self.pattern!r})"

    def forward(self, x):
        if self.pattern in self.SWAP:
            return x.permute(0, 2, 1)
        b, c, t = x.shape
        return x.reshape(b, 1, c, t)


def rope_cache(head_dim, seq_len, device=None, dtype=None):
    """Rotary position table of TCFormer (same as braindecode 1.8.1 tcformer._build_rotary_cache): (cos, sin), each (seq_len, head_dim),
    with the angles in float32.  arange builds the table directly on the device of the tokens (no copy from the host and no synchronisation,
    so the kernels are the same in a CUDA graph)."""
    theta = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    seq_idx = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(seq_idx, theta)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos(), emb.sin()
    if dtype is not None:
        cos, sin = cos.to(dtype), sin.to(dtype)
    return cos, sin


def rope_apply(query, key, cos, sin):
    """Applies the rotary positions (same as tcformer._apply_rope): q · cos + rotate(q) · sin.  As a comment in the original says, the table
    is laid out in halves but the rotation works on neighbouring pairs; this is kept on purpose.  rotate stacks (−odd, even) along a new
    last axis and flattens it (einops "... half two -> ... (half two)" = reshape)."""

    def rotate(tensor):
        even = tensor[..., 0::2]
        odd = tensor[..., 1::2]
        pairs = torch.stack((-odd, even), dim=-1)
        return pairs.reshape(*pairs.shape[:-2], pairs.shape[-2] * pairs.shape[-1])

    query_rotated = (query * cos) + (rotate(query) * sin)
    key_rotated = (key * cos) + (rotate(key) * sin)
    return query_rotated, key_rotated


class GroupedQueryAttention(nn.Module):
    """Grouped-query self-attention with RoPE (ported from braindecode 1.8.1 tcformer._GroupedQueryAttention): the q_heads query heads share
    kv_heads key-value groups.  The einops patterns are written as the torch calls of einops 0.8.2: query (b, s, (h d)) -> reshape, permute
    -> (b, h, s, d); keys and values (b, s, (h 2 d)) -> (2, b, h, s, d) (in each group the first d values are the key, the last d the
    value).  Each group is repeated for its query heads (unsqueeze -> expand -> reshape: groups outside, repeats inside);
    softmax(q kᵀ · d^−½) -> dropout -> values -> (b, s, (h d)) -> linear."""

    def __init__(self, d_model, q_heads, kv_heads, drop_prob=0.4):
        super().__init__()
        assert d_model % q_heads == 0, "d_model must be divisible by q_heads"
        assert q_heads % kv_heads == 0, "q_heads must be a multiple of kv_heads"
        self.n_query_heads = q_heads
        self.n_kv_heads = kv_heads
        self.head_dim = d_model // q_heads
        assert self.head_dim % 2 == 0, "head_dim (d_model // q_heads) must be even for rotary embeddings"
        self.scale = self.head_dim ** -0.5
        self.query_proj = nn.Linear(d_model, d_model, bias=False)
        self.key_value_proj = nn.Linear(d_model, 2 * kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(drop_prob)

    def forward(self, x, cos, sin):
        b, seq_len = x.shape[0], x.shape[1]
        h, g, d = self.n_query_heads, self.n_kv_heads, self.head_dim
        query = self.query_proj(x).reshape(b, seq_len, h, d).permute(0, 2, 1, 3)
        key, value = self.key_value_proj(x).reshape(b, seq_len, g, 2, d).permute(3, 0, 2, 1, 4)
        groups_per_kv = h // g                      # number of query heads that share one key-value group
        key = key.unsqueeze(2).expand(-1, -1, groups_per_kv, -1, -1).reshape(b, g * groups_per_kv, seq_len, d)
        value = value.unsqueeze(2).expand(-1, -1, groups_per_kv, -1, -1).reshape(b, g * groups_per_kv, seq_len, d)
        query, key = rope_apply(query, key, cos[:seq_len], sin[:seq_len])
        key_t = key.permute(0, 1, 3, 2)
        attention = ((query @ key_t) * self.scale).softmax(dim=-1)
        attention = self.drop(attention)
        context = (attention @ value).permute(0, 2, 1, 3)
        context = context.reshape(b, seq_len, h * d)
        return self.out_proj(context)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm encoder block (ported from tcformer._TransformerBlock): x + DropPath(GQA(LN(x))), then x + DropPath(MLP(LN(x))); MLP =
    linear (× mlp_ratio) -> GELU -> linear -> dropout.  Both residual connections use the same DropPath, as in the original (it has no
    state)."""

    def __init__(self, d_model, q_heads, kv_heads, mlp_ratio=2, drop_prob=0.4, drop_path_rate=0.0, activation=nn.GELU):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = GroupedQueryAttention(d_model, q_heads, kv_heads, drop_prob)
        self.drop_path = DropPath(drop_path_rate)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, mlp_ratio * d_model), activation(), nn.Linear(mlp_ratio * d_model, d_model),
                                 nn.Dropout(drop_prob))

    def forward(self, x, cos, sin):
        x = x + self.drop_path(self.attn(self.norm1(x), cos, sin))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class ChannelGroupAttention(nn.Module):
    """Squeeze-and-excitation for each group (ported from tcformer._ChannelGroupAttention): average pooling (1 × 1) -> grouped 1 × 1
    convolution (÷ reduction) -> ReLU -> grouped 1 × 1 convolution (one gate per group) -> sigmoid -> multiplied with all feature maps of
    the group (the three einops patterns are written as three reshapes)."""

    def __init__(self, in_channels, num_groups, reduction=4):
        super().__init__()
        assert in_channels % num_groups == 0
        self.in_channels = in_channels
        self.num_groups = num_groups
        self.group_size = in_channels // num_groups
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.att_fc1 = nn.Conv2d(in_channels, in_channels // reduction, 1, groups=num_groups, bias=False)
        self.att_fc2 = nn.Conv2d(in_channels // reduction, num_groups, 1, groups=num_groups, bias=False)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        descriptor = self.pool(x)
        gate = self.sigmoid(self.att_fc2(self.relu(self.att_fc1(descriptor))))
        b, _, hh, ww = x.shape
        grouped = x.reshape(b, self.num_groups, x.shape[1] // self.num_groups, hh, ww)
        gate = gate.reshape(gate.shape[0], gate.shape[1], 1, gate.shape[2], gate.shape[3])
        out = grouped * gate
        return out.reshape(out.shape[0], out.shape[1] * out.shape[2], out.shape[3], out.shape[4])


class MultiKernelConvBlock(nn.Module):
    """Convolutional stem of TCFormer (ported from tcformer._MultiKernelConvBlock): (b, C, T) -> (b, 1, C, T) -> temporal convolutions with
    kernels (20, 32, 64), 32 filters each (even k: zero padding of k/2 − 1 on the left and k/2 on the right; only BN, no activation),
    concatenated -> depthwise convolution over the channels (C × 1, × 2) -> BN -> ELU -> average pooling (1 × 8) -> dropout -> grouped 1 × 1
    reduction (192 -> 48, one group per kernel) -> BN -> grouped temporal convolution (1 × 16, 'same') -> BN -> ELU -> x + group SE(x) ->
    average pooling (1 × 7) -> dropout -> (b, 48, tokens) (137 tokens for 7680 samples)."""

    def __init__(self, n_chans, temp_kernel_lengths, n_filters_time, depth_multiplier, pool_length_1, pool_length_2,
                 temp_kernel_length_2, drop_prob, group_dim, se_reduction, activation):
        super().__init__()
        n_groups = len(temp_kernel_lengths)
        self.d_model = group_dim * n_groups
        self.rearrange = TCRearrange("batch nchans time -> batch 1 nchans time")
        self.temporal_convs = nn.ModuleList([
            nn.Sequential(nn.ConstantPad2d((k // 2 - 1, k // 2, 0, 0) if k % 2 == 0 else (k // 2, k // 2, 0, 0), 0),
                          nn.Conv2d(1, n_filters_time, (1, k), bias=False), nn.BatchNorm2d(n_filters_time))
            for k in temp_kernel_lengths])
        in_dw = n_filters_time * n_groups
        f2 = in_dw * depth_multiplier
        self.channel_dw_conv = nn.Sequential(nn.Conv2d(in_dw, f2, (n_chans, 1), bias=False, groups=in_dw), nn.BatchNorm2d(f2),
                                             activation())
        self.pool1 = nn.AvgPool2d((1, pool_length_1))
        self.drop1 = nn.Dropout(drop_prob)
        self.use_channel_reduction = self.d_model != f2
        if self.use_channel_reduction:
            self.channel_reduction = nn.Sequential(nn.Conv2d(f2, self.d_model, (1, 1), bias=False, groups=n_groups),
                                                   nn.BatchNorm2d(self.d_model))
        self.temporal_conv_2 = nn.Sequential(
            nn.Conv2d(self.d_model, self.d_model, (1, temp_kernel_length_2), padding="same", bias=False, groups=n_groups),
            nn.BatchNorm2d(self.d_model), activation())
        self.use_group_attn = n_groups > 1
        if self.use_group_attn:
            self.group_attn = ChannelGroupAttention(self.d_model, n_groups, se_reduction)
        self.pool2 = nn.AvgPool2d((1, pool_length_2))
        self.drop2 = nn.Dropout(drop_prob)

    def forward(self, x):
        x = self.rearrange(x)
        x = torch.cat([conv(x) for conv in self.temporal_convs], dim=1)
        x = self.channel_dw_conv(x)
        x = self.drop1(self.pool1(x))
        if self.use_channel_reduction:
            x = self.channel_reduction(x)
        x = self.temporal_conv_2(x)
        if self.use_group_attn:
            x = x + self.group_attn(x)
        x = self.drop2(self.pool2(x))
        b, f, one, t = x.shape                      # einops "batch feat 1 time -> batch feat time" = reshape
        assert one == 1, x.shape
        return x.reshape(b, f, t)


class TCNResidualBlock(nn.Module):
    """Residual block of the TCN in TCFormer (ported from tcformer._TCNResidualBlock): (grouped dilated causal convolution -> BN -> ELU ->
    dropout) twice -> ELU(x + branch)."""

    def __init__(self, n_filters, kernel_length, dilation, n_groups, drop_prob, activation):
        super().__init__()
        self.conv1 = GroupCausalConv1d(n_filters, n_filters, kernel_length, dilation=dilation, groups=n_groups)
        self.bn1 = nn.BatchNorm1d(n_filters)
        self.act1 = activation()
        self.drop1 = nn.Dropout(drop_prob)
        self.conv2 = GroupCausalConv1d(n_filters, n_filters, kernel_length, dilation=dilation, groups=n_groups)
        self.bn2 = nn.BatchNorm1d(n_filters)
        self.act2 = activation()
        self.drop2 = nn.Dropout(drop_prob)
        self.act3 = activation()

    def forward(self, x):
        out = self.drop1(self.act1(self.bn1(self.conv1(x))))
        out = self.drop2(self.act2(self.bn2(self.conv2(out))))
        return self.act3(x + out)


class TCN(nn.Module):
    """TCN of TCFormer (ported from tcformer._TCN): depth residual blocks with dilations 1, 2, 4, ..."""

    def __init__(self, depth, kernel_length, n_filters, n_groups, drop_prob, activation):
        super().__init__()
        self.blocks = nn.ModuleList([TCNResidualBlock(n_filters, kernel_length, 2 ** i, n_groups, drop_prob, activation)
                                     for i in range(depth)])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


class ClassificationHead(nn.Module):
    """Output layer of TCFormer (ported from tcformer._ClassificationHead): grouped 1-point convolution (max-norm, n_outputs values per
    group) -> mean over the groups."""

    def __init__(self, d_features, n_groups, n_outputs, max_norm=0.25):
        super().__init__()
        self.n_groups = n_groups
        self.n_outputs = n_outputs
        self.conv = Conv1dWithConstraint(d_features, n_outputs * n_groups, kernel_size=1, groups=n_groups, max_norm=max_norm)

    def forward(self, x):
        x = self.conv(x).squeeze(-1)
        return x.view(x.size(0), self.n_groups, self.n_outputs).mean(dim=1)


class TCFormer(nn.Module):
    """TCFormer (Altaheri 2025), ported from braindecode 1.8.1 models.TCFormer(n_outputs, n_chans) with its default settings (braindecode is
    BSD-3; the header of braindecode's tcformer.py says 'License: MIT', original code by H. Altaheri).  Layer names, Sequential indices, registration
    order and the random draws of the final apply(_init_weights) are the same, so the same seed gives the same values and a saved weights.pt
    loads with strict=True.  The zip does not depend on the braindecode and einops of the submission image.
    Convolutional stem (b, 48, 137) -> 1 × 1 mixing, BN, SiLU -> tokens (b, 137, 48) -> two grouped-query transformer layers (RoPE; DropPath
    0 and 0.25) -> reduction (48 -> 16) -> concatenated with the features of the stem (64 = 4 groups) -> grouped TCN with two blocks (kernel
    4; dilations 1 and 2; causal) -> last time step -> grouped output layer (max-norm 0.25, mean over the 4 groups).
    Left out: EEGModuleMixin (saved settings, Hub, chs_info, n_times, input_window_seconds, sfreq).  No layer of TCFormer uses these values:
    the number of tokens follows from the input length in forward, and each forward pass builds the RoPE table for that number."""

    def __init__(self, n_outputs, n_chans, n_filters_time=32, temp_kernel_lengths=(20, 32, 64), depth_multiplier=2,
                 pool_length_1=8, pool_length_2=7, temp_kernel_length_2=16, group_dim=16, se_reduction=4,
                 n_transformer_layers=2, q_heads=4, kv_heads=2, mlp_ratio=2, drop_path_max=0.25, tcn_depth=2,
                 tcn_kernel_length=4, classifier_max_norm=0.25, drop_prob_conv=0.4, drop_prob_trans=0.4, drop_prob_tcn=0.3,
                 activation=nn.ELU, activation_ffn=nn.GELU):
        super().__init__()
        self.n_outputs, self.n_chans = n_outputs, n_chans
        n_groups = len(temp_kernel_lengths)
        d_model = group_dim * n_groups
        d_fused = group_dim * (n_groups + 1)
        self.conv_block = MultiKernelConvBlock(self.n_chans, temp_kernel_lengths, n_filters_time, depth_multiplier,
                                               pool_length_1, pool_length_2, temp_kernel_length_2, drop_prob_conv, group_dim,
                                               se_reduction, activation)
        self.mix = nn.Sequential(nn.Conv1d(d_model, d_model, 1, bias=False), nn.BatchNorm1d(d_model), nn.SiLU())
        self.to_tokens = TCRearrange("batch feat time -> batch time feat")
        drop_rates = torch.linspace(0, 1, n_transformer_layers) ** 2 * drop_path_max
        self.transformer = nn.ModuleList([TransformerBlock(d_model, q_heads, kv_heads, mlp_ratio, drop_prob_trans,
                                                           float(drop_rates[i]), activation_ffn)
                                          for i in range(n_transformer_layers)])
        self.head_dim = d_model // q_heads          # each forward pass builds the RoPE table for the actual number of tokens
        self.reduce = nn.Sequential(TCRearrange("batch time feat -> batch feat time"),
                                    nn.Conv1d(d_model, group_dim, 1, bias=False), nn.BatchNorm1d(group_dim), nn.SiLU())
        self.tcn = TCN(tcn_depth, tcn_kernel_length, d_fused, n_groups + 1, drop_prob_tcn, activation)
        self.final_layer = ClassificationHead(d_fused, n_groups + 1, self.n_outputs, classifier_max_norm)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        """As in the original (apply visits submodules first): Xavier uniform for the weights of convolutions and linear layers (max-norm
        layer: for its stored original), bias 0."""
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            params = getattr(module, "parametrizations", None)
            if params is not None and "weight" in params:
                nn.init.xavier_uniform_(params.weight.original)
            elif isinstance(getattr(module, "weight", None), nn.Parameter):
                nn.init.xavier_uniform_(module.weight)
            if getattr(module, "bias", None) is not None:
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x):
        conv_features = self.conv_block(x)                         # (b, d_model, tokens)
        tokens = self.to_tokens(self.mix(conv_features))           # (b, tokens, d_model)
        seq_len = tokens.shape[1]
        cos, sin = rope_cache(self.head_dim, seq_len, device=tokens.device, dtype=tokens.dtype)
        for block in self.transformer:
            tokens = block(tokens, cos, sin)
        transformer_features = self.reduce(tokens)                 # (b, group_dim, tokens)
        fused = torch.cat((conv_features, transformer_features), dim=1)
        decoded = self.tcn(fused)
        last_step = decoded[:, :, -1:]
        return self.final_layer(last_step)

    def load_state_dict(self, state_dict, *args, **kwargs):
        """As EEGModuleMixin.load_state_dict in the original: there are no names to map, so the entries are passed on in order in a new dict
        (without _metadata).  Used only when the encoder itself is loaded; Net.load_state_dict does not call this method of its
        submodules."""
        return super().load_state_dict(dict(state_dict.items()), *args, **kwargs)


ARCHS = {"contrawr": lambda n, t: ContraWR(n),   # other view encoders: name -> function (number of outputs, number of samples 640 K) -> encoder
         "sparcnet": lambda n, t: SPARCNet(4, n, t),
         "attnsleep": lambda n, t: PerChan(AttnSleep(n, t))}
ARCHS["tcformer"] = lambda n, t: TCFormer(n, 4)  # the number of samples does not change the TCFormer layers (token count and RoPE table: forward)


class Decim(nn.Module):
    """Encoder for long views at a lower sampling rate (arch <encoder>_ds<q>): the input (B, 4, 640 K) is low-pass filtered with a
    zero-phase FIR filter (cut-off 0.875 × the new Nyquist frequency, 129 taps = 1 s), every q-th sample is kept, and (B, 4, 640 K / q) goes
    into the inner encoder.  With view = 12 q the inner encoder gets 7680 samples, as for 60 s at 128 Hz (ds8: a view of 96 windows = the
    last 8 minutes, at 16 Hz, below 7 Hz).  The view is only the last K windows, the current one included (no later windows)."""

    def __init__(self, body, q):
        super().__init__()
        self.body, self.q = body, int(q)
        self.register_buffer("lp", fir_lowpass(129, 0.875 * 64.0 / q).view(1, 1, -1), persistent=False)

    def forward(self, x):
        B, C, T = x.shape
        n = self.lp.shape[-1] // 2
        y = F.conv1d(F.pad(x.reshape(B * C, 1, T), (n, n), mode="reflect"), self.lp, stride=self.q)
        return self.body(y.view(B, C, -1))


ARCHS["attnsleep_ds8"] = lambda n, t: Decim(ARCHS["attnsleep"](n, t // 8), 8)   # for long views (with view 96)


class Net(nn.Module):
    def __init__(self, head="hlg", ctx=0, cml=0, guard=0, xread=0, spec=0, srob=0, fine=0, dim=64, layers=2, heads=4,
                 view=0, front=0, tdep=0, sd=0.0, fro=0, ycap=0.0, sem=0, coarse=0, arch="", gru=0):
        super().__init__()
        self.cfg = dict(head=head, ctx=ctx, cml=cml, guard=guard, xread=xread, spec=spec, srob=srob, fine=fine, dim=dim,
                        layers=layers, heads=heads, view=view, front=front, tdep=tdep, sd=sd, fro=fro)
        assert spec or not fine, "fine needs spec"
        assert not view or (head == "hlg" and front and not cml), "a view encoder needs head hlg and front (without cml)"
        assert not (front or tdep or fro) or view, "front, tdep and fro need a view encoder"
        if ycap:                                    # bins of the context head: 0 ... ycap s (in cfg only if it is set)
            self.cfg["ycap"] = ycap
        assert not ycap or (ycap > CAP and ycap % STEP == 0 and head == "hlg" and ctx and xread), \
            "ycap must be above 600 s and a multiple of 5, and needs an hlg context head and xread"
        self.nbx = int(ycap / STEP) + 1 if ycap else NB
        if sem:                                     # one SEM value after the spectral values (in cfg only if it is set)
            self.cfg["sem"] = sem
        assert not sem or (view and spec == 1 and ctx and view >= SEM_SEG // 640
                           and (view - SEM_SEG // 640) % (SEM_HOP // 640) == 0), \
            "sem needs a view encoder (K ≥ 4, even), spec 1 and a context head"
        if coarse:                                  # coarse branch of the view encoder (in cfg only if it is set)
            self.cfg["coarse"] = coarse
        assert not coarse or (view and coarse >= view), "coarse needs a view encoder (C ≥ K)"
        if arch:                                    # another architecture for the view encoder (in cfg only if it is set)
            self.cfg["arch"] = arch
        assert not arch or (view and not (tdep or fro or coarse)), "arch needs a view encoder (without tdep, fro, coarse)"
        if gru:                                     # context head: this many GRU layers instead of attention blocks (in cfg only if it is set)
            self.cfg["gru"] = gru
        assert not gru or ctx, "gru needs a context head"
        self.ns = NSPEC + NFINES[int(fine)] + (1 if sem else 0)
        if view:                                    # the last layer gives the token h (EEGNeX with 12 windows: 1920 -> 160)
            self.body = ARCHS[arch](EMB, 640 * view) if arch else EEGNeX(n_chans=4, n_outputs=EMB, n_times=640 * view)
            for i in range(tdep):
                self.body.block_4.append(TDBlock(32, 16, 8 * 2 ** i, sd))
            self.register_buffer("fir", fir_lowpass(), persistent=False)
            if fro:                                 # 1920 -> 160 as w (8) × m (240) for each output
                nin = self.body.final_layer.in_features
                assert nin == 8 * 20 * view, nin
                self.body.final_layer = FactorReadout(8, 20 * view, EMB)
            if coarse:                              # part of the encoder (body.crs), so it is frozen and in eval mode with it in stage 2
                self.body.crs = Coarse(EMB)
        else:
            self.body = EEGNeX(n_chans=4, n_outputs=1, n_times=640)
        if head == "mse":
            return
        if not view:
            self.body.final_layer = nn.Identity()
        self.out = nn.Linear(EMB, NB)
        self.register_buffer("wread", torch.ones(NB))       # reading weights (set from the training recordings)
        if xread:
            self.register_buffer("wtab", torch.ones(TMAX, self.nbx))   # reading table: one row per elapsed window count t (with ycap: nbx bins)
        if spec:
            assert ctx, "spec needs a context head (the spectral values are appended to its tokens)"
            self.register_buffer("fmu", torch.zeros(self.ns))   # standardisation (set from the training windows)
            self.register_buffer("fsd", torch.ones(self.ns))
        if ctx:
            self.inp = nn.Linear(EMB + 1 + (dim if cml else 0) + self.ns * (1 + (spec >= 2)), dim)
            if cml:
                self.g = nn.Sequential(nn.Linear(EMB, dim), nn.GELU(), nn.Linear(dim, dim))
            if gru:
                self.gru = nn.GRU(dim, dim, num_layers=gru, batch_first=True)
            else:
                self.blocks = nn.ModuleList(Block(dim, heads, ctx) for _ in range(layers))
            self.cout = nn.Linear(dim, self.nbx)
            nn.init.zeros_(self.cout.weight)
            nn.init.zeros_(self.cout.bias)

    # ---- Training and batch prediction (by stream) ----
    def logits(self, X, lens=None):
        """X (N, 4, 640) = the concatenated windows of several streams in chronological order (view, context and elapsed count start at the
        first window given), lens = number of windows of each.  Without ctx, lens is not needed (with view, no lens means one stream).  -> logits (N, 121) (mse: seconds
        (N, 1))."""
        if self.cfg["view"]:
            lens = lens or [len(X)]
            V = view_index(lens, self.cfg["view"], X.device)
            C = self.cfg.get("coarse", 0)
            h = self.tokens(self.front(X), V, Cw=self.cfront(X) if C else None,
                            Vc=view_index(lens, C, X.device) if C else None)
            return self.head_logits(h, lens, self.spec_feat(self.prep(X), self.sem_feat(X, V) if self.cfg.get("sem") else None)
                                    if self.cfg["spec"] else None)
        xp = self.prep(X)
        h = self.body(xp)
        if self.cfg["head"] == "mse":
            return h
        return self.head_logits(h, lens, self.spec_feat(xp) if self.cfg["spec"] else None)

    def spec_feat(self, xp, sem=None):
        """Windows after the guard -> standardised spectral values, clipped at ±5, because the log power of a lost channel pair falls to its
        floor.
        sem (N,) (with sem 1) is added after them and standardised in the same way; NaN (no usable segment: the first 3 windows of a stream,
        or a lost AF channel) becomes 0 (= the training median)."""
        s = spectral(xp, self.cfg["srob"], self.cfg["fine"])
        if sem is None:
            return ((s - self.fmu) / self.fsd).clamp(-5.0, 5.0)
        s = torch.cat([s, sem.to(s.dtype).unsqueeze(-1)], -1)
        return ((s - self.fmu) / self.fsd).clamp(-5.0, 5.0).nan_to_num(nan=0.0)

    def sem_feat(self, X, V, chunk=1024):
        """Windows (M, 4, 640) (unprocessed, NaN -> 0) and view indices V (N, K) -> SEM value of each view (N,) (sem_index).  The horizontal
        eye signal is AF7 − AF8.  A window is usable if AF7 and AF8 both have SD > 0.5 µV and it is not a repeated slot at the start of the
        view (these are left out, like the empty slots before the start of a stream)."""
        A = torch.nan_to_num(X[:, 1:3].float(), nan=0.0, posinf=0.0, neginf=0.0)
        h, live = A[:, 0] - A[:, 1], (A.std(-1) > 0.5).all(-1)
        out = []
        for i in range(0, len(V), chunk):
            v = V[i:i + chunk]
            ok = live[v] & torch.cat([v[:, :-1] != v[:, 1:], torch.ones_like(v[:, :1], dtype=torch.bool)], -1)
            out.append(sem_index(h[v].reshape(len(v), -1), ok))
        return torch.cat(out)

    def sem_step(self, x, st):
        """Streaming: next window x (1, 4, 640) -> SEM value (1,).  st keeps the horizontal eye signal of the last K windows and whether
        each is usable (at the start 0 and not usable)."""
        K = self.cfg["view"]
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        hb = torch.cat([st["hbuf"][1:] if "hbuf" in st else x.new_zeros(K - 1, 640), x[:, 1] - x[:, 2]])
        lb = torch.cat([st["lbuf"][1:] if "lbuf" in st else torch.zeros(K - 1, dtype=torch.bool, device=x.device),
                        (x[:, 1:3].std(-1) > 0.5).all(-1)])
        st["hbuf"], st["lbuf"] = hb, lb
        return sem_index(hb.reshape(1, -1), lb.view(1, -1))

    def widen(self, z):
        """Window logits (..., 121) -> (..., nbx): with ycap the logit of the 600-s bin is spread evenly over the m bins 600 ... ycap
        (z − log m keeps the softmax mass, so with a context residual of 0 the probabilities below 600 s do not change).  Without ycap z is
        returned unchanged."""
        m = self.nbx - NB + 1
        if m == 1:
            return z
        return torch.cat([z[..., :NB - 1], (z[..., NB - 1:] - math.log(m)).expand(*z.shape[:-1], m)], -1)

    def head_logits(self, h, lens=None, s=None, z0=None):
        """Tokens h (N, EMB) and, with spec, spectral values s (N, ns) -> logits (N, 121).  In each sequence (lens = number of windows of
        each) the elapsed window count starts at 0.  Stage 2 calls it directly with the tokens of the frozen encoder.  z0 = window logits
        from outside (cross-fitting: from an encoder that did not see the recording); default out(h)."""
        z = self.out(h) if z0 is None else z0
        if not self.cfg["ctx"]:
            return z
        R, L = len(lens), max(lens)
        pos = torch.cat([torch.arange(n, device=h.device) for n in lens])
        row = torch.repeat_interleave(torch.arange(R, device=h.device), torch.as_tensor(lens, device=h.device))
        tok = [h, elapsed_feat(pos)]
        if self.cfg["cml"]:
            gh = self.g(h)
            g = gh.new_zeros(R, L, self.cfg["dim"])
            g[row, pos] = gh
            g = g.cumsum(1) / torch.arange(1, L + 1, device=h.device).view(1, L, 1)
            tok.append(g[row, pos])
        if self.cfg["spec"]:
            tok.append(s)
            if self.cfg["spec"] >= 2:
                S = s.new_zeros(R, L, self.ns)
                S[row, pos] = s
                j = torch.arange(L, device=h.device)
                if self.cfg["spec"] == 3:
                    j = j.clamp(max=FIRST - 1)
                tok.append((S.cumsum(1)[:, j] / (j + 1).view(1, -1, 1))[row, pos])
        x = h.new_zeros(R, L, self.cfg["dim"])
        x[row, pos] = self.inp(torch.cat(tok, -1))
        if self.cfg.get("gru"):                     # the GRU is causal, so zero padding at the end does not change earlier outputs
            return self.widen(z) + self.cout(self.gru(x)[0][row, pos])
        ar = torch.arange(L, device=h.device)
        dist = ar.view(L, 1) - ar.view(1, L)
        for blk in self.blocks:
            x = blk.attend(x, x, dist)
        return self.widen(z) + self.cout(x[row, pos])

    def prep(self, X):
        return guard(X) if self.cfg["guard"] else X

    def front(self, X):
        """Front end of the view encoder, for each window (N, 4, 640): guard, linear detrending, 35-Hz zero-phase low-pass inside the window, division by one
        number (the mean IQR / 1.349 of the live channels, those where it is above 1e-6; the ratios between channels stay) and clipping at
        ±20.
        front 2 (scale per view) stops after the low-pass; vnorm then divides and clips each view right before the encoder."""
        X = guard(X.float())
        t = torch.arange(X.shape[-1], device=X.device, dtype=X.dtype) - (X.shape[-1] - 1) / 2
        X = X - (X * t).sum(-1, keepdim=True) / (t * t).sum() * t        # the guard has already removed the mean
        n = len(self.fir) // 2
        X = F.conv1d(F.pad(X.reshape(-1, 1, X.shape[-1]), (n, n), mode="reflect"), self.fir.view(1, 1, -1)).view(X.shape)
        if self.cfg["front"] == 2:
            return X
        r = iqr_scale(X)
        live = r > 1e-6
        z = (r * live).sum(-1, keepdim=True) / live.sum(-1, keepdim=True).clamp(min=1)
        z = torch.where(live.any(-1, keepdim=True), z, torch.ones_like(z))
        return (X / z.unsqueeze(-1)).clamp(-20.0, 20.0)

    def vnorm(self, Xv):
        """Encoder input (N, 4, 640 K): with front 2 each view is divided by one number and clipped at ±20 (front 1: unchanged).  The number
        is the median over the K windows of the window scale of front 1 (mean IQR / 1.349 of the live channels; windows without a live
        channel are left out; 1 if there is none at all).  Amplitude changes between the windows of a view stay; scale differences between
        people and nights are removed."""
        if self.cfg["front"] != 2:
            return Xv
        N = len(Xv)
        r = iqr_scale(Xv.reshape(N, 4, -1, 640))                    # (N, 4, K)
        live = r > 1e-6
        z = (r * live).sum(1) / live.sum(1).clamp(min=1)            # (N, K)
        z = torch.where(live.any(1), z, torch.full_like(z, float("nan")))
        Z = z.nanmedian(-1).values
        Z = torch.where(torch.isnan(Z), torch.ones_like(Z), Z)
        return (Xv / Z.view(N, 1, 1)).clamp(-20.0, 20.0)

    def cfront(self, X):
        """Front end of the coarse branch: windows (N, 4, 640) -> (N, 4, 20): NaN and inf -> 0, flat channels (SD ≤ 0.5 µV) -> 0, means over
        32 points (0.25 s); window mean and trend stay."""
        X = torch.nan_to_num(X.float(), nan=0.0, posinf=0.0, neginf=0.0)
        return F.avg_pool1d(X * (X.std(-1, keepdim=True) > 0.5), 32)

    def embed(self, Xv, Cv=None):
        """Encoder input (N, 4, 640 K) (and coarse view (N, 4, 20 C)) -> token h (N, EMB) = encoder output (+ coarse branch)."""
        h = self.body(self.vnorm(Xv))
        return h + self.body.crs(Cv) if self.cfg.get("coarse") else h

    def tokens(self, Fw, V, chunk=256, Cw=None, Vc=None):
        """Windows after the front end Fw (M, 4, 640) and view indices V (N, K) (with coarse: coarse windows Cw (M, 4, 20) and their view
        indices Vc (N, C)) -> tokens h (N, EMB), computed for chunk views at a time."""
        if not self.cfg.get("coarse"):
            return torch.cat([self.body(self.vnorm(stack_views(Fw, V[i:i + chunk]))) for i in range(0, len(V), chunk)])
        return torch.cat([self.embed(stack_views(Fw, V[i:i + chunk]), stack_views(Cw, Vc[i:i + chunk]))
                          for i in range(0, len(V), chunk)])

    def seconds(self, z, e=None):
        """Logits (N, 121; with ycap nbx) and elapsed window counts e (N,) -> seconds: the median of p × reading weight, with linear
        interpolation in the bin (as if its mass were spread evenly), clipped to 0–600 s.  Without xread, e is not used."""
        if self.cfg["head"] == "mse":
            return z.squeeze(-1).clamp(0.0, CAP)
        w = self.wtab[e.clamp(max=TMAX - 1)] if self.cfg["xread"] else self.wread
        q = torch.softmax(z.double(), -1) * w.double()
        if q.shape[-1] > NB:                        # ycap: the weighted mass above 600 s goes into the 600-s bin (the metric clips labels at 600 s)
            q = torch.cat([q[:, :NB - 1], q[:, NB - 1:].sum(-1, keepdim=True)], -1)
        c = q.cumsum(-1) / q.sum(-1, keepdim=True)
        k = torch.searchsorted(c, torch.full_like(c[:, :1], 0.5)).clamp(max=NB - 1)
        c0 = torch.where(k > 0, c.gather(-1, (k - 1).clamp(min=0)), torch.zeros_like(k, dtype=c.dtype))
        frac = (0.5 - c0) / (c.gather(-1, k) - c0).clamp(min=1e-12)
        s = (k.double() - 0.5 + frac) * STEP
        return s.squeeze(-1).clamp(0.0, CAP).float()

    # ---- Streaming (one window at a time) ----
    def step(self, x, st, raw=False, sh=None):
        """x (1, 4, 640) = the next window, st = state dict (empty at the start) -> seconds (1,).  With raw: (logits (1, nbx), elapsed
        window count e (1,)); Model pools the log posteriors of the members and reads the pool once.
        st keeps n (elapsed window count), buf (last K windows after the front end; not if the token comes from sh) and cache (last k
        inputs of each attention layer); unused options add hbuf, lbuf, cbuf, gsum, ssum and hx.
        sh (sharing of an encoder): a new empty dict for each forward pass that Model gives to the members with the same encoder.  If an earlier member
        has stored its token h and spectral values s there, they are used, and the front end, the encoder and the spectral values are not
        computed again (Model groups only members with the same cfg, encoder weights and spectral standardisation, so the same input and the
        same operations give the same values).  sh = None: no sharing."""
        if self.cfg["head"] == "mse":
            return self.seconds(self.body(self.prep(x)))
        n = st.get("n", 0)
        e = torch.tensor([n], device=x.device)
        got = sh is not None and "h" in sh
        if got:
            h = sh["h"]
        else:
            xp = self.prep(x)
            if self.cfg["view"]:                    # the last K windows after the front end (at the start the first window is repeated)
                f = self.front(x)
                buf = f.expand(self.cfg["view"], -1, -1) if "buf" not in st else torch.cat([st["buf"][1:], f])
                st["buf"] = buf
                Cv = None
                if self.cfg.get("coarse"):          # coarse branch: the last C windows after cfront (at the start the first is repeated)
                    c = self.cfront(x)
                    cb = c.expand(self.cfg["coarse"], -1, -1) if "cbuf" not in st else torch.cat([st["cbuf"][1:], c])
                    st["cbuf"] = cb
                    Cv = cb.permute(1, 0, 2).reshape(1, 4, -1)
                h = self.embed(buf.permute(1, 0, 2).reshape(1, 4, -1), Cv)
            else:
                h = self.body(xp)
            if sh is not None:
                sh["h"] = h
        z = self.out(h)
        if self.cfg["ctx"]:
            tok = [h, elapsed_feat(e)]
            if self.cfg["cml"]:
                st["gsum"] = st.get("gsum", 0) + self.g(h)
                tok.append(st["gsum"] / (n + 1))
            if self.cfg["spec"]:
                if got:
                    s = sh["s"]
                else:
                    s = self.spec_feat(xp, self.sem_step(x, st) if self.cfg.get("sem") else None)
                    if sh is not None:
                        sh["s"] = s
                tok.append(s)
                if self.cfg["spec"] >= 2:
                    if self.cfg["spec"] == 2 or n < FIRST:
                        st["ssum"] = st.get("ssum", 0) + s
                    tok.append(st["ssum"] / (n + 1 if self.cfg["spec"] == 2 else min(n + 1, FIRST)))
            xq = self.inp(torch.cat(tok, -1)).unsqueeze(1)          # (1, 1, D)
            if self.cfg.get("gru"):
                xq, st["hx"] = self.gru(xq, st.get("hx"))
            else:
                cache = st.setdefault("cache", [None] * len(self.blocks))
                for i, blk in enumerate(self.blocks):
                    kv = xq if cache[i] is None else torch.cat([cache[i], xq], 1)[:, -blk.k:]
                    cache[i] = kv
                    dist = torch.arange(kv.shape[1] - 1, -1, -1, device=x.device).view(1, -1)
                    xq = blk.attend(xq, kv, dist)
            z = self.widen(z) + self.cout(xq[:, 0])
        st["n"] = n + 1
        return (z, e) if raw else self.seconds(z, e)

    # ---- Static streaming (for the CUDA graph): same values as step up to float32 rounding, fixed shapes, no host synchronisation ----
    # State S = static_init(device): buf (view, 4, 640), cache (1, k, dim) per block, n (1,) long; all start at 0 (plus constants).
    # Python branches in static_step depend only on cfg, raw and the sharing of encoders (the same for every window), never on tensor
    # values.  There is no .item(), no boolean-mask indexing (it calls nonzero, which synchronises), no torch.tensor(Python value) and
    # no CPU tensor.  So each window runs the same kernels on the same addresses, and one CUDA graph can be captured and replayed.

    def static_ok(self):
        """Whether static_step reproduces step for this cfg: hlg, view encoder, front 1, spec 0 or 1 (any fine, see static_spec), no coarse
        branch, cml, sem, gru or ycap, and no context head or one made of attention Blocks.  (The encoder architecture, tdep, fro, guard,
        xread and srob do not matter: the encoder is called as in step, with the same input, and the rest is reproduced below.)"""
        c = self.cfg
        return bool(c["head"] == "hlg" and c["view"] > 0 and c["front"] == 1 and not c.get("coarse") and not c["cml"]
                    and not c.get("sem") and not c.get("gru") and self.nbx == NB and c["spec"] in (0, 1)
                    and (not c["ctx"] or (len(getattr(self, "blocks", ())) > 0
                                          and all(isinstance(b, Block) for b in self.blocks))))

    def static_init(self, device):
        """Static state (0) and constants (attention distances; bin indices and Hann windows of the spectral values).  Called once per
        recording, outside the graph."""
        c = self.cfg
        S = {"buf": torch.zeros(c["view"], 4, 640, device=device),
             "cache": [torch.zeros(1, b.k, c["dim"], device=device) for b in self.blocks] if c["ctx"] else [],
             "n": torch.zeros(1, dtype=torch.long, device=device)}
        if c["ctx"]:                                # distance k − 1 − j of key slot j (0 = oldest, k − 1 = current)
            S["dk"] = [torch.arange(b.k - 1, -1, -1, device=device) for b in self.blocks]
        if c["spec"]:                               # index tensors on the device for the boolean masks and channel tuples of spectral (same bins)
            f = torch.arange(129) * 0.5             # same values as f in spectral (multiples of 0.5 are exact in float32, so the masks are the same)
            ix = lambda lo, hi: torch.nonzero((f >= lo) & (f < hi)).view(-1).to(device)  # noqa: E731
            S["spec"] = {"hw": torch.hann_window(256, device=device), "he": torch.hann_window(640, device=device),
                         "tot": ix(0.5, 45), "slow": ix(0.5, 2), "bands": [ix(lo, hi) for lo, hi in BANDS],
                         "k": ix(1, 40), "fk": (torch.arange(129, device=device) * 0.5)[ix(1, 40)],
                         "ch": [torch.tensor(ch, device=device) for ch in ((0, 3), (1, 2))]}
            if c["fine"]:                           # as for fine in spectral, on the same device: 1-Hz bin matrix and bin indices of the centroids
                fd, lo = torch.arange(129, device=device) * 0.5, torch.arange(1, 40, device=device)
                S["spec"]["M"] = ((fd.view(-1, 1) >= lo) & (fd.view(-1, 1) < lo + 1)).to(torch.float32)   # (129, 39)
                S["spec"]["cen"] = [(ix(lo_, hi_), fd[ix(lo_, hi_)]) for lo_, hi_ in ((7, 13), (4, 13))]
                if c["fine"] == 4:                  # as for fine 4 in spectral: matrix of the 40–56 Hz bins
                    eh = torch.tensor(EHI, device=device)
                    S["spec"]["Mh"] = ((fd.view(-1, 1) >= eh) & (fd.view(-1, 1) < eh + 1)).to(torch.float32)
        return S

    def static_zero(self, S):
        """Sets the static state back to its start value (0), which undoes the warm-up runs before the graph is captured.  The constants
        stay."""
        S["buf"].zero_()
        for t in S["cache"]:
            t.zero_()
        S["n"].zero_()

    def static_spec(self, xp, S):
        """Same values as spec_feat(xp) (without sem; fine 0–4).  It follows spectral line by line, with two changes.  p[..., boolean mask]
        becomes p[..., indices of the same bins]: boolean indexing gets these indices from nonzero and then runs the same index kernel, so
        values, order and shape are the same and only the host synchronisation of nonzero is gone.  P[:, (0, 3)] (Python tuple -> CPU index
        tensor -> copy to the device) becomes P[:, index tensor on the device] (same index kernel).  static_init builds the Hann windows
        (same torch.hann_window calls, same device) and the bin matrices."""
        K = S["spec"]
        X = xp.float()
        seg = X.unfold(-1, 256, 128)
        seg = seg - seg.mean(-1, keepdim=True)
        Fz = torch.fft.rfft(seg * K["hw"], dim=-1)                                                       # (1, 4, 4, 129)
        P = (Fz.abs() ** 2).mean(-2)                                                                     # (1, 4, 129)
        band = lambda p, i: p[..., i].sum(-1)  # noqa: E731
        robust = self.cfg["srob"]
        if robust:
            dead = X.std(-1) <= 0.5
            P = P.masked_fill(dead.unsqueeze(-1), math.inf)
            LL = (X[..., 1:] - X[..., :-1]).abs().mean(-1).masked_fill(dead, math.inf)
        out, slow, extra = [], [], []
        for ch in K["ch"]:
            if robust:
                p, ll = P[:, ch].amin(1).nan_to_num(posinf=0.0), LL[:, ch].amin(1).nan_to_num(posinf=0.0)
            else:
                p, ll = P[:, ch].mean(1), (X[:, ch, 1:] - X[:, ch, :-1]).abs().mean((-1, -2))
            tot = torch.log(band(p, K["tot"]) + 1e-3)
            out += [torch.log(band(p, i) + 1e-3) - tot for i in K["bands"]]
            k = K["k"]
            out += [tot, (p[:, k] * K["fk"]).sum(-1) / (p[:, k].sum(-1) + 1e-3) / 40.0, torch.log(ll + 1e-3)]
            slow.append(torch.log(band(p, K["slow"]) + 1e-3))
            if self.cfg["fine"]:                    # same order as for fine in spectral (per pair 39 bins of 1 Hz, then the α and θα centroids)
                extra += list((torch.log(p @ K["M"] + 1e-3) - tot.unsqueeze(-1)).unbind(-1))
                for i, fi in K["cen"]:
                    extra.append((p[:, i] * fi).sum(-1) / (p[:, i].sum(-1) + 1e-3) / 10.0)
                if self.cfg["fine"] == 4:
                    extra += list((torch.log(p @ K["Mh"] + 1e-3) - tot.unsqueeze(-1)).unbind(-1))
        if self.cfg["fine"] in (2, 3):              # same formulas and order as for fine 2 and 3 in spectral
            M = K["M"]
            if self.cfg["fine"] == 2:
                for a_, b_ in ((0, 3), (1, 2)):     # Python integer indices (same select as in spectral, no host synchronisation)
                    C = (Fz[:, a_] * Fz[:, b_].conj()).mean(-2)
                    Pa, Pb = (Fz[:, a_].abs() ** 2).mean(-2), (Fz[:, b_].abs() ** 2).mean(-2)
                    coh = ((C.real @ M) ** 2 + (C.imag @ M) ** 2) / ((Pa @ M) * (Pb @ M) + 1e-6)
                    if robust:
                        coh = coh.masked_fill((dead[:, a_] | dead[:, b_]).unsqueeze(-1), 0.0)
                    extra += list(coh.unbind(-1))
            else:
                V = torch.log((Fz.abs() ** 2) @ M + 1e-3).std(-2)
                if robust:
                    V = V.masked_fill(dead.unsqueeze(-1), math.inf)
                for ch in K["ch"]:
                    v = V[:, ch].amin(1).nan_to_num(posinf=0.0) if robust else V[:, ch].mean(1)
                    extra += list(v.unbind(-1))
        e = X[:, 1] - X[:, 2]
        pe = torch.fft.rfft((e - e.mean(-1, keepdim=True)) * K["he"], dim=-1).abs() ** 2
        out += [torch.log(pe[:, 1:6].mean(-1) + 1e-3), slow[1] - slow[0]]
        return ((torch.stack(out + extra, -1) - self.fmu) / self.fsd).clamp(-5.0, 5.0)

    def static_step(self, x, S, raw=False, sh=None):
        """Same values as step(x, st) up to float32 rounding (for a cfg with static_ok), with fixed shapes and without host synchronisation:
        x (1, 4, 640) and static state S -> seconds (1,).  With raw: (logits, copy of the elapsed window count), as in step.  sh: as in step
        (sharing of an encoder; None = no sharing)."""
        c, n = self.cfg, S["n"]                     # n = elapsed window count (1,), long (value, dtype and shape of e = torch.tensor([n]) in step)
        got = sh is not None and "h" in sh
        if got:                                     # token of an earlier member (same encoder, same input); this member's buf is not used (stays 0)
            h = sh["h"]
        else:
            xp = self.prep(x)                       # same call as in step (guard, or x unchanged)
            f = self.front(x)                       # same call as in step (no parameters; only device operations: arange, sort, integer indices, where)
            buf = torch.where((n == 0).view(1, 1, 1), f.expand(c["view"], -1, -1), torch.cat([S["buf"][1:], f]))
            S["buf"].copy_(buf)                     # n = 0: first window repeated (step without 'buf'); else the previous K − 1 windows + the current one
            h = self.embed(buf.permute(1, 0, 2).reshape(1, 4, -1))  # where only selects values: the encoder input is bit-identical to step -> same h
            if sh is not None:
                sh["h"] = h
        z = self.out(h)
        if c["ctx"]:
            tok = [h, elapsed_feat(n)]
            if c["spec"]:
                if got:
                    s = sh["s"]
                else:
                    s = self.static_spec(xp, S)
                    if sh is not None:
                        sh["s"] = s
                tok.append(s)
            xq = self.inp(torch.cat(tok, -1)).unsqueeze(1)          # (1, 1, D): the same head token as in step
            for i, blk in enumerate(self.blocks):
                # FIFO of fixed length k with the inputs of layer i (oldest first, current one last).  The zeros at the start move out one slot
                # per window: while n + 1 < k, the first k − n − 1 slots are 0, and the rest are the same tokens in the same order as kv in step
                # (the last min(n + 1, k) inputs of layer i).
                kv = torch.cat([S["cache"][i][:, 1:], xq], 1)
                S["cache"][i].copy_(kv)             # kv is a new tensor (cat), so reading and writing do not overlap
                d = S["dk"][i]
                # The slot at distance d = k − 1 − j holds a real token only if d ≤ n (in step the distances are L − 1 ... 0, L = min(n + 1, k)).
                # The other slots get dist = −1, and the mask of the unchanged Block.attend (bias −inf outside 0 ≤ dist < k) removes them: their
                # softmax weight is exactly 0 (the current token at distance 0 is always there, so the row maximum is finite and there is no NaN),
                # and v is finite for zero slots (LayerNorm(0) = β), so 0 × v = 0.  LayerNorm and qkv work on each token separately, so q, k, v and
                # bias of the real slots are the same as in step.  Only the order of additions differs, in the matrix products and the softmax,
                # because their length is different (float32 rounding).
                xq = blk.attend(xq, kv, d.masked_fill(d > n, -1).view(1, -1))
            z = self.widen(z) + self.cout(xq[:, 0])
        if raw:                                     # pooling: logits and elapsed window count (a copy, because add_ below changes n in place)
            e = n.clone()
            S["n"].add_(1)
            return z, e
        s = self.seconds(z, n)                      # same call as seconds(z, e) in step (xread: wtab[n.clamp(max=TMAX − 1)], indexed on the device)
        S["n"].add_(1)                              # as st["n"] = n + 1 in step (all reads of n above come earlier in the same CUDA stream)
        return s


SEQ_BANDS = ((0.6, 4), (4, 8), (8, 12), (12, 16), (16, 30), (30, 45))


def seq_measure(X):
    """Measures of the sequence member: windows X (B, 4, 640) in µV -> (B, 40) (NaN where lost channels make a value impossible; live
    here: IQR after detrending above 1e-3 µV; guard is not applied).  Mean and
    linear trend removed -> Hann -> |rfft|² -> band means.  For each channel pair TP (TP9, TP10) and AF (AF7, AF8): 6 log band powers
    (δ θ α σ β γ), 6 relative powers, 4 ratios (θ−α, δ−β, σ−θ, α−δ; differences of log powers) and the log total power = 17 × 2; then the
    slow AF band (0.2–0.6 Hz), two line lengths, two left-right differences and the number of live channels."""
    x = torch.nan_to_num(X.float(), nan=0.0, posinf=0.0, neginf=0.0)
    fq = torch.arange(321, device=x.device) * 0.2
    tt = torch.arange(640, dtype=torch.float32, device=x.device) - 319.5
    x = x - x.mean(-1, keepdim=True)
    x = x - (x * tt).sum(-1, keepdim=True) / (tt * tt).sum() * tt
    q = torch.quantile(x, torch.tensor([0.25, 0.75], device=x.device), dim=-1)
    alive = (q[1] - q[0]) > 1e-3
    ll = (x[..., 1:] - x[..., :-1]).abs().mean(-1)
    S = torch.fft.rfft(x * torch.hann_window(640, periodic=False, device=x.device), dim=-1).abs() ** 2
    P = torch.stack([S[..., (fq >= lo) & (fq < hi)].mean(-1) for lo, hi in SEQ_BANDS]
                    + [S[..., (fq >= 0.2) & (fq < 0.6)].mean(-1)], -1)                     # (B, 4, 7)
    nan = torch.full_like(ll, float("nan"))
    lp = torch.where(alive.unsqueeze(-1), torch.log(P + 1e-6), nan.unsqueeze(-1))
    lll = torch.where(alive, torch.log(ll + 1e-6), nan)

    def nmean(v, ok):                               # mean over the live channels (NaN if there are none): v (B, 2, ...), ok (B, 2)
        m = ok.view(*ok.shape, *([1] * (v.dim() - 2)))
        s = torch.where(m, v, torch.zeros_like(v)).sum(1) / ok.sum(1).clamp(min=1).view(-1, *([1] * (v.dim() - 2)))
        return torch.where(ok.any(1).view(-1, *([1] * (v.dim() - 2))), s, torch.full_like(s, float("nan")))
    cols = []
    for idx in ([0, 3], [1, 2]):
        ok = alive[:, idx]
        pv = nmean(lp[:, idx], ok)                                                      # (B, 7)
        tv = torch.log(nmean(P[:, idx, :6].sum(-1), ok) + 1e-6)                         # (B,)
        cols += [pv[:, j] for j in range(6)] + [pv[:, j] - tv for j in range(6)]
        cols += [pv[:, 1] - pv[:, 2], pv[:, 0] - pv[:, 4], pv[:, 3] - pv[:, 1], pv[:, 2] - pv[:, 0], tv]
    af = nmean(lp[:, [1, 2]], alive[:, [1, 2]])
    cols += [af[:, 6], nmean(lll[:, [0, 3]], alive[:, [0, 3]]), nmean(lll[:, [1, 2]], alive[:, [1, 2]]),
             lp[:, 0, 2] - lp[:, 3, 2], lp[:, 1, 0] - lp[:, 2, 0], alive.sum(1).float()]
    return torch.stack(cols, 1)



# ---- EEG pathway of the signal network of GSSC (Greifswald Sleep Stage Classifier; Hanna & Flöel 2023, Front. Neuroinform.
# 10.3389/fninf.2023.1086634; https://github.com/jshanna100/gssc; GNU AGPL-3.0): the same layers, rebuilt as standard torch layers
# (weights: "gssc" in weights.pt; gssc_port.py prints the largest output difference from the original network).  Each
# 30-s segment is classified on its own; no recurrent layer is built.  This part and its weights are under AGPL-3.0:
# see LICENSE_GSSC.txt and NOTICE_GSSC.txt in the zip.
GSSC_C = 0.5                                        # input scale, chosen on PSG by the AUC for W against N1 (gsscfeat_gpu.py)


# Residual block: shortcut(x) + net(x).
class _GRes(nn.Module):
    def __init__(self, net, shortcut):
        super().__init__()
        self.net, self.shortcut = net, shortcut

    def forward(self, x):
        return self.shortcut(x) + self.net(x)


# Bottleneck block: only calls net.
class _GBott(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)


# Builds a torch module from the nested GSSC layer list.
def _gbuild(s):
    t = s[0]
    if t == "seq":
        q = nn.Sequential()
        for name, c in s[1]:
            q.add_module(name, _gbuild(c))
        return q
    if t == "res":
        return _GRes(_gbuild(s[1]), _gbuild(s[2]))
    if t == "bott":
        return _GBott(_gbuild(s[1]))
    if t == "conv":
        return nn.Conv1d(s[1], s[2], s[3], stride=s[4], padding=s[5], bias=s[6])
    if t == "gn":
        return nn.GroupNorm(s[1], s[2], eps=s[3])
    if t == "lrelu":
        return nn.LeakyReLU(s[1])
    if t == "avg":
        return nn.AvgPool1d(s[1], stride=s[2], padding=s[3], ceil_mode=s[4], count_include_pad=s[5])
    if t == "id":
        return nn.Identity()
    if t == "lsm":
        return nn.LogSoftmax(dim=s[1])
    raise ValueError(t)


class GsscEEG(nn.Module):
    """Same computation as GSSC ResSleep.forward({'eeg': x})[:, :, 0]: sig -> (B, −1, 1) -> mix -> dec ->
    log probabilities (B, 5) of W, N1, N2, N3 and REM."""

    def __init__(self, spec):
        super().__init__()
        self.sig, self.mix, self.dec = _gbuild(spec["sig"]), _gbuild(spec["mix"]), _gbuild(spec["dec"])

    def forward(self, x):
        r = self.sig(x)
        return self.dec(self.mix(r.reshape(len(r), -1, 1)))[:, :, 0]


def gssc_prep(x):
    """x (B, 3840) = the last 30 s (6 windows) of a derivation (−TP9 or −TP10) in µV, not rescaled -> GSSC input (B, 1, 2560): mean and
    linear trend removed -> 0.3–30 Hz (rfft, cosine transitions) -> 2560 points (85.33 Hz) -> divided by the IQR / 1.349 of the 30 s (0 if
    that is at most 1e-3) and multiplied by GSSC_C.  Same formulas as for the training features (gsscfeat_gpu.py)."""
    dev = x.device
    fq = torch.arange(1921, device=dev) / 30.0
    gain = torch.ones(1921, device=dev)
    gain = torch.where(fq < 0.3, 0.5 - 0.5 * torch.cos(torch.pi * fq / 0.3), gain)
    gain = torch.where(fq > 30.0, 0.5 + 0.5 * torch.cos(torch.pi * (fq - 30.0).clamp(max=7.5) / 7.5), gain)
    tt = torch.arange(3840, device=dev, dtype=torch.float32) - 1919.5
    x = x.float()
    x = x - x.mean(-1, keepdim=True)
    x = x - (x * tt).sum(-1, keepdim=True) / (tt * tt).sum() * tt
    x = torch.fft.irfft((torch.fft.rfft(x, dim=-1) * gain)[:, :1281], n=2560, dim=-1) * (2560 / 3840)
    q = torch.quantile(x, torch.tensor([0.25, 0.75], device=dev), dim=-1)
    sd = ((q[1] - q[0]) / 1.349).unsqueeze(-1)
    x = torch.where(sd > 1e-3, x / sd.clamp(min=1e-3), torch.zeros_like(x))
    return (x * GSSC_C).unsqueeze(1)


def gssc_derivs(X):
    """Windows X (B, 4, 640) in µV -> the two GSSC derivations (B, 2, 640): −TP9 and −TP10 (the channels are referenced to Fpz, so these are
    Fpz − TP9 and Fpz − TP10); NaN and inf -> 0."""
    return torch.nan_to_num(-X[:, [0, 3]].float(), nan=0.0, posinf=0.0, neginf=0.0)


def gssc_feats_rec(g, X, chunk=256):
    """Windows X (L, 4, 640) of one recording (chronological, from the start of the stream) -> stage probabilities (L, 5), the mean over the
    two derivations.  The 30 s of window t are the windows t − 5 ... t (at the start the first window is repeated, as in streaming)."""
    D = gssc_derivs(X)                                                   # (L, 2, 640)
    L = len(D)
    w = (torch.arange(L, device=D.device).view(-1, 1) + torch.arange(-5, 1, device=D.device).view(1, -1)).clamp(min=0)
    out = []
    for i in range(0, L, chunk):
        seg = D[w[i:i + chunk]]                                          # (b, 6, 2, 640)
        seg = seg.permute(0, 2, 1, 3).reshape(-1, 3840)                   # (b · 2, 3840)
        lp = g(gssc_prep(seg)).view(-1, 2, 5)
        out.append(0.5 * lp.exp().sum(1))
    return torch.cat(out)


class SeqMember(nn.Module):
    """Sequence member: a separate model (in the style of Dynamic-DeepHit).  Input for each window: the din values of measure (40
    measures and, in the submission, 5 GSSC stage probabilities) and the elapsed window count.  All din values are standardised with the
    median and IQR / 1.349 of the Muse training windows; missing values become 0; then clipping at ±5.
    Two-layer GRU from the start of the stream + attention over its earlier hidden states (the query is the current input) -> log posterior
    over 121 bins.  Its training windows are weighted by 1 / (training windows in their metric range), counted separately for Muse and PSG.
    It shares no encoder with the window models and context heads."""

    def __init__(self, din=40, dh=128):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(din + 1, dh), nn.GELU())
        self.rnn = nn.GRU(dh, dh, num_layers=2, batch_first=True, dropout=0.2)
        self.q, self.k = nn.Linear(dh, dh), nn.Linear(dh, dh)
        self.out = nn.Sequential(nn.Linear(3 * dh, 2 * dh), nn.GELU(), nn.Dropout(0.2), nn.Linear(2 * dh, NB))
        self.nxt = nn.Linear(dh, din)               # auxiliary output in training (values of the next window); not used at inference
        self.register_buffer("med", torch.zeros(din))
        self.register_buffer("sc", torch.ones(din))
        self.reset()

    def standardize(self, m):
        return torch.nan_to_num((m - self.med) / self.sc, nan=0.0).clamp(-5.0, 5.0)

    def forward(self, z, el, mask):
        """Batch of whole sequences (checks, and fold predictions with train_seq_g.py --fold 0–4, which are not in the job list; training uses
        train_seq_g.forward_train, the same computation):
        standardised values z (B, L, din), elapsed window counts el (B, L), mask (B, L) -> logits (B, L, 121)."""
        e = self.emb(torch.cat([z, (torch.log1p(el) / math.log(301.0)).unsqueeze(-1)], -1))
        h, _ = self.rnn(e)
        L = z.shape[1]
        s = torch.einsum("bld,bmd->blm", self.q(e), self.k(h)) / math.sqrt(h.shape[-1])
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=z.device), diagonal=-1).unsqueeze(0) & mask.unsqueeze(1)
        a = torch.softmax(s.masked_fill(~causal, -1e9), -1) * causal.any(-1, keepdim=True)
        return self.out(torch.cat([torch.einsum("blm,bmd->bld", a, h), e, h], -1))

    def measure(self, x):
        """Streaming: window x (1, 4, 640) -> (1, din): the 40 measures and, if gssc is set, the 5 GSSC stage probabilities of the last 30 s
        (at the start of the stream its first window is repeated; in training, the first five windows after a front cut used the real
        earlier windows)."""
        m = seq_measure(x)
        if getattr(self, "gssc", None) is not None:
            d = gssc_derivs(x)                                            # (1, 2, 640)
            self._gb = [d] * 6 if self._gb is None else self._gb[1:] + [d]
            seg = torch.cat(self._gb, -1)[0]                              # (2, 3840)
            m = torch.cat([m, 0.5 * self.gssc(gssc_prep(seg)).exp().sum(0, keepdim=True)], -1)
        return m

    def measure_rec(self, X):
        """Batch version (not used at inference; reference for the checks): one recording X (L, 4, 640) -> (L, din), the same values as measure called for each
        window."""
        m = seq_measure(X)
        if getattr(self, "gssc", None) is not None:
            m = torch.cat([m, gssc_feats_rec(self.gssc, X)], -1)
        return m

    # Clears the stream state: GRU state _h, all earlier GRU outputs _past, elapsed window count _n and the last six windows of −TP9 and
    # −TP10 (_gb).
    def reset(self):
        self._h, self._past, self._n, self._gb = None, [], 0, None
        if self.med.is_cuda:                        # the evaluation deep-copies the model for each recording: put the copied cuDNN GRU weights
            self.rnn.flatten_parameters()           # into one block again (same values; otherwise every step collects them again, with a warning)

    def step(self, x):
        """Streaming: next window x (1, 4, 640) -> log posterior (121,), the log-softmax of the forward logits at this position."""
        z = self.standardize(self.measure(x))
        el = torch.full((1,), float(self._n), device=z.device)
        e = self.emb(torch.cat([z, (torch.log1p(el) / math.log(301.0)).unsqueeze(-1)], -1))
        o, self._h = self.rnn(e.unsqueeze(1), self._h)
        h = o[:, 0]
        if self._past:
            K = torch.cat(self._past)
            c = torch.softmax(self.q(e) @ self.k(K).T / math.sqrt(h.shape[-1]), -1) @ K
        else:
            c = torch.zeros_like(h)
        self._past.append(h)
        self._n += 1
        return torch.log_softmax(self.out(torch.cat([c, e, h], -1)), -1)[0]


def share_groups(nets):
    """Sharing of encoders: for each member i the index of the earlier member whose token and spectral values it uses (its own index if
    there is none).  Two members are grouped if their cfg is identical, both are static_ok (view encoder without coarse branch, cml and sem,
    so for a given input the token h and the spectral values s depend only on cfg, the encoder weights and the standardisation fmu, fsd),
    and all tensors of the encoder (parameters and buffers) and fmu and fsd are bit-identical.  A member that does not meet these conditions
    computes everything itself."""
    def same(a, b):
        if a.cfg != b.cfg or not (a.static_ok() and b.static_ok()):
            return False
        sa, sb = a.state_dict(), b.state_dict()
        keys = [k for k in sa if k.startswith("body.") or k in ("fmu", "fsd")]
        return len(keys) > 0 and all(k in sb and sa[k].shape == sb[k].shape and torch.equal(sa[k], sb[k]) for k in keys) \
            and all(k in sa for k in sb if k.startswith("body.") or k in ("fmu", "fsd"))
    g = list(range(len(nets)))
    for i in range(len(nets)):
        for j in range(i):
            if g[j] == j and same(nets[i], nets[j]):
                g[i] = j
                break
    return g


class Model:
    """Interface for the evaluation: predict(X) takes X (B, 4, 640) in µV, the next B windows of the same stream, and returns (B,)
    seconds.  weights.pt may contain:
    - "members": several networks (Net).  For each window their answers p in seconds are combined by the mean of log(p + 5), weighted with
      "w" if it is given (a single answer is used as it is).  Not used in the submission, which has "pool".
    - "pool": "log" (submit.py --pool): a log opinion pool instead of combining seconds.  For each window the weighted sum of the members'
      log posteriors (log_softmax of the logits, float64; the weights sum to 1, so this is a geometric mean of the distributions) is read
      once, with seconds of the first member that has a reading table (wtab[elapsed window count]).  step and the graph use the same
      formula.
    - "seq" (submit.py --seq): adds the sequence members (SeqMember) to the pool.  Their log posteriors are added with their weights (the
      weights of all members together sum to 1), then the sum is read in the same way.  The graph ends with the weighted sum of the Net
      members; the sequence members (the number of their earlier hidden states grows with each window, so the shapes are not fixed) and the
      reading run eagerly after it.
    - "share": True (submit.py --share): members with the same encoder compute the front end, the encoder and the spectral values only once
      (share_groups; same values).
    - "graph": True (submit.py --graph): if the device is CUDA and all members are static_ok, the first predict of each recording (copy)
      captures static_step of all members as one CUDA graph, which is replayed for every window (same values as step up to float32
      rounding).  If a capture fails once, the whole process uses step from that copy on (one warning).  In all other cases step is used.
    - "gssc": layer list and weights of GsscEEG."""

    WARM = 3                                       # warm-up runs before a capture (set up cuBLAS, cuDNN and cuFFT in the CUDA stream of the capture)
    # _side: one CUDA stream per device for the captures, shared by all copies.  torch keeps a cuBLAS workspace for each pair (handle,
    # CUDA stream) and does not free it; with a new CUDA stream for each recording, such workspaces would pile up for all 32 CUDA
    # streams of PyTorch's stream pool.  A CUDA stream holds no values or state.
    _side = {}                                      # CUDA stream for the captures, per device
    _off = False                                    # process flag: after one failed capture, later copies go straight to step

    def __init__(self, meta):
        self.device = meta["device"]
        if str(self.device).startswith("cuda"):   # true fp32 as in train.py: TF32 convolutions (default on Ampere) off, to match the stored GPU predictions (pred.npz)
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        if str(self.device) == "cpu":   # much slower with more threads than the CPU share of the container
            torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        ck = torch.load(meta["submission_dir"] / "weights.pt", map_location="cpu", weights_only=True)
        self.nets = []
        for c in ck["members"] if "members" in ck else [ck]:
            net = Net(**c["cfg"])
            net.load_state_dict(c["state"])
            self.nets.append(net.to(self.device).eval())
        n = len(self.nets)
        self.grp = share_groups(self.nets) if ck.get("share") else None      # sharing of encoders (submit.py --share)
        self.w = torch.tensor(ck.get("w", [1.0] * n), dtype=torch.float64, device=self.device)
        self.w = self.w / self.w.sum()
        self.graph = bool(ck.get("graph", False)) and torch.device(self.device).type == "cuda" \
            and all(net.static_ok() for net in self.nets)
        self.pool = ck.get("pool")
        if self.pool:
            assert self.pool == "log" and n > 1, "pool must be log and needs at least two members"
            assert all(net.cfg["head"] == "hlg" and net.nbx == NB for net in self.nets), "pool needs hlg members with 121 bins"
            self.ri = next(i for i, net in enumerate(self.nets) if net.cfg["xread"])     # reading member: the first one with a reading table
            assert all(torch.equal(net.wtab, self.nets[self.ri].wtab) for net in self.nets if net.cfg["xread"]), \
                "the reading tables (wtab) of the members differ"
        self.seq = []                               # sequence members (empty if there are none)
        g = None
        if "gssc" in ck:                            # EEG pathway of GSSC (AGPL-3.0), used by all sequence members of this copy
            g = GsscEEG(ck["gssc"]["spec"])
            g.load_state_dict(ck["gssc"]["state"])
            g = g.to(self.device).eval()
        for c in ck.get("seq", []):
            m = SeqMember(int(c["din"]))
            m.load_state_dict(c["state"])
            if c.get("gssc"):
                assert g is not None and int(c["din"]) == 45, "a sequence member with GSSC needs din 45 and gssc in weights.pt"
                m.gssc = g
            self.seq.append(m.to(self.device).eval())
        if self.seq:
            assert self.pool == "log", "sequence members need pool = log"
            wn = torch.tensor(ck.get("w", [1.0] * n), dtype=torch.float64, device=self.device)
            ws = torch.tensor([float(c["w"]) for c in ck["seq"]], dtype=torch.float64, device=self.device)
            self.w, self.ws = wn / (wn.sum() + ws.sum()), ws / (wn.sum() + ws.sum())
        self.reset_state()

    # Clears all state: st of each Net, each SeqMember, and the CUDA graph with its static tensors (_gs).
    def reset_state(self):
        self.st = [{} for _ in self.nets]
        for m in getattr(self, "seq", []):
            m.reset()
        self._gs = None                             # the CUDA graph and static tensors are dropped; the next predict captures a new graph

    def __deepcopy__(self, memo):
        """The evaluation makes a copy.deepcopy of this model for each recording.  All instance attributes are copied as in the default
        deepcopy, except the CUDA graph and its static tensors (_gs), which are left out (without _gs it is exactly the default).  The class
        attributes _side and _off are shared by all copies and hold no recording data.  In graph mode, a
        copy made after a capture captures a new graph in its first predict, from the start of its stream (the evaluation calls
        reset_state on each copy first)."""
        import copy
        new = object.__new__(type(self))
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            setattr(new, k, None if k == "_gs" else copy.deepcopy(v, memo))
        return new

    def _pool(self, zs):
        """Pooling: (logits (1, 121), elapsed window count e (1,)) of each member -> weighted sum of the log_softmax (float64) (1, 121) ->
        seconds of the reading member (softmax normalises again; wtab[e]; linear interpolation in the bin) -> seconds (1,), float32."""
        lp = self.w @ torch.stack([torch.log_softmax(z.double(), -1)[0] for z, _ in zs])
        return self.nets[self.ri].seconds(lp.unsqueeze(0), zs[self.ri][1])

    def _pool_seq(self, lp, e, x):
        """With sequence members: weighted sum lp (121,) of the log posteriors of the Net members (float64), elapsed window count e (1,) and
        current window x (1, 4, 640) -> the weighted log posteriors of the sequence members are added and the sum is read in the same way ->
        seconds (1,)."""
        for m, w in zip(self.seq, self.ws):
            lp = lp + w * m.step(x).double()
        return self.nets[self.ri].seconds(lp.unsqueeze(0), e)

    def _sh(self):
        """For each forward pass: one new empty dict per group of members with the same encoder, given to all of them (the first member stores its token and
        spectral values, the later ones use them).  Without sharing: None for each member (it computes everything itself)."""
        g = getattr(self, "grp", None)
        if not g:
            return [None] * len(self.nets)
        d = [{} for _ in g]
        return [d[j] for j in g]

    def step(self, x):
        sh = self._sh()
        if getattr(self, "pool", None) and getattr(self, "seq", None):
            zs = [net.step(x, st, raw=True, sh=s_) for net, st, s_ in zip(self.nets, self.st, sh)]
            lp = self.w @ torch.stack([torch.log_softmax(z.double(), -1)[0] for z, _ in zs])
            return self._pool_seq(lp, zs[self.ri][1], x)
        if getattr(self, "pool", None):
            return self._pool([net.step(x, st, raw=True, sh=s_) for net, st, s_ in zip(self.nets, self.st, sh)])
        p = [net.step(x, st, sh=s_) for net, st, s_ in zip(self.nets, self.st, sh)]
        if len(p) == 1:
            return p[0]
        return ((self.w @ torch.stack([torch.log(q.double() + 5) for q in p])).exp() - 5).clamp(0, CAP).float()

    def _graph_fwd(self, gx, S):
        """Everything in the graph: the nan_to_num of predict -> static_step of each member -> the same combination as in step (with
        sequence members only the weighted sum of the Net log posteriors, and the elapsed window count)."""
        x = torch.nan_to_num(gx, nan=0.0, posinf=0.0, neginf=0.0)
        sh = self._sh()
        if getattr(self, "pool", None) and getattr(self, "seq", None):   # with seq: only the weighted sum of the Net log posteriors, and the elapsed count
            zs = [net.static_step(x, s, raw=True, sh=s_) for net, s, s_ in zip(self.nets, S, sh)]
            return self.w @ torch.stack([torch.log_softmax(z.double(), -1)[0] for z, _ in zs]), zs[self.ri][1]
        if getattr(self, "pool", None):             # pooling (same formula as in step)
            return self._pool([net.static_step(x, s, raw=True, sh=s_) for net, s, s_ in zip(self.nets, S, sh)])
        p = [net.static_step(x, s, sh=s_) for net, s, s_ in zip(self.nets, S, sh)]
        if len(p) == 1:
            return p[0]
        return ((self.w @ torch.stack([torch.log(q.double() + 5) for q in p])).exp() - 5).clamp(0, CAP).float()

    def _graph_build(self):
        """In the first predict of each recording (copy): static input (1, 4, 640) and static state of each member -> WARM warm-up runs of
        all Net members on a zero input (no EEG data) in a separate CUDA stream -> static state back to 0 -> unused GPU memory released
        (empty_cache) -> capture of one CUDA graph in the same CUDA
        stream (no kernels run during the capture, so the first replay starts from state 0 = the start of the stream).
        GPU memory: the evaluation frees the previous copy before it makes a new one (the kit's streaming.predict_streams: current = None).  The graph of
        that copy is then gone and no graph uses its private memory pool any more, but the memory stays in PyTorch's GPU memory cache (only
        empty_cache or a lack of memory returns it).  torch.cuda.empty_cache() right before the capture (after the warm-up, outside the captured part)
        returns it together with the temporary blocks of the warm-up, so only one graph memory pool exists at a time, for any number of
        recordings (torch.cuda.graph also does this for each capture).  The copies do not share a graph memory pool, because this is safe only if the graphs are replayed in the
        order of their capture (replaying the graph of an old copy after a new capture overwrites the memory of the new graph).
        Capture mode thread_local: calls in other threads (such as cudaHostAlloc in the pin_memory thread of a DataLoader) do not disturb
        this capture.  With global, such calls are forbidden during the capture, so the other thread would raise an error or the capture
        would become invalid.  Forbidden calls in this thread (such as a synchronisation) still raise an error.
        If it fails: (a) the device is synchronised, so that the memory of the static tensors is reused only when the remaining work in the
        separate CUDA stream is finished; (b) the eager step only reads the parameters and buffers of the members, and in eval mode no forward
        in this file changes or rebinds them, so what the failed capture leaves (static tensors, memory allocated during the capture) is dropped
        here and step reads the original storage; (c) the process flag Model._off is set, so later copies do not try to capture again (there
        is only this one warning)."""
        import warnings
        if Model._off:
            self.graph = False
            return False
        dev = torch.device(self.device)
        try:
            with torch.cuda.device(dev):
                gx = torch.zeros(1, 4, 640, device=dev)
                S = [net.static_init(dev) for net in self.nets]
                side = Model._side.get(torch.cuda.current_device())
                if side is None:
                    side = Model._side[torch.cuda.current_device()] = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(side):
                    for _ in range(self.WARM):
                        self._graph_fwd(gx, S)
                    for net, s in zip(self.nets, S):
                        net.static_zero(s)
                    torch.cuda.empty_cache()
                    g = torch.cuda.CUDAGraph()
                    g.capture_begin(capture_error_mode="thread_local")
                    try:
                        y = self._graph_fwd(gx, S)
                    finally:
                        g.capture_end()
                torch.cuda.current_stream(dev).wait_stream(side)
        except Exception as err:                    # noqa: BLE001 (any failure: continue with eager execution)
            Model._off = True
            self.graph = False
            try:
                torch.cuda.synchronize(dev)
            except Exception:                       # noqa: BLE001
                pass
            try:                                    # eager execution also continues where warnings are turned into errors
                warnings.warn(f"The CUDA graph could not be captured, so this process uses step: {err!r}"
                              + (f" (← {err.__context__!r})" if err.__context__ is not None else ""))
            except Exception:                       # noqa: BLE001
                pass
            return False
        self._gs = {"x": gx, "S": S, "g": g, "y": y}
        return True

    def _graph_run(self, x):
        """One window (1, 4, 640): copied into the static input (from the CPU or another dtype to float32 on the device) -> graph replayed
        -> copy of the output (with sequence members followed by _pool_seq) -> seconds (1,)."""
        gs = self._gs
        gs["x"].copy_(x)
        gs["g"].replay()
        if getattr(self, "seq", None):              # graph output (sum of Net log posteriors, elapsed count); sequence members and reading run eagerly
            xs = torch.nan_to_num(gs["x"], nan=0.0, posinf=0.0, neginf=0.0)
            return self._pool_seq(gs["y"][0].clone(), gs["y"][1].clone(), xs)
        return gs["y"].clone()

    @torch.inference_mode()
    def predict(self, X):
        if getattr(self, "graph", False) and (getattr(self, "_gs", None) is not None or self._graph_build()):
            y = torch.cat([self._graph_run(x) for x in X.split(1)])
        else:
            X = torch.nan_to_num(X.to(self.device, torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
            y = torch.cat([self.step(x) for x in X.split(1)])
        return y


class Solver(CompetSolver):
    # name is only a label (the model is the ensemble described above); this file does not import braindecode.
    name = "EEGNeX-sleep-onset"
    requirements = ["pip::braindecode"]

    def load_model(self, meta):
        return Model(meta)
