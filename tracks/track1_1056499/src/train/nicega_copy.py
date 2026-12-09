"""NICE-GA-C — NICE-GA encoder with ZCA input whitening, repetition averaging (K = 4) and CLIP auxiliary heads.

Port of yebin's sealed-CV recipe "C" (research/track1_exp/train_aux.py --arch lit:nice_ga --innorm zca --repavg 4
--aux clipcls:8/16/24/32,patch:10/18/28 --aug chdrop:0.1,shift:3,scale:0.2,noise:0.1 --tau 0.03; cv_C_f0..f4, 20-subject
subject-agg top-5 27.0 %) into the official solver contract. Self-contained: it is also the Codabench ``submission.py``.

Model (archs_lit.NICEGA + train_aux.Model): InNorm(zca) -> NICE-GA -> Linear(1024, n_outputs).
  InNorm zca: fixed channel whitening x <- W x with W = C^-1/2 (eigenvalues clamped at 1e-3 x mean) of the channel
    covariance of 50,000 random training windows (each window centred over time), estimated in fit() and stored as a
    buffer, i.e. shipped with the weights; no test-time statistics.
  NICE-GA: ResidualAdd(GAT over the fully connected channel graph -> Dropout 0.3) -> TSConv (NICE PatchEmbedding, kernels
    rescaled 250 -> 120 Hz: 25 -> 12, pool 51 -> 24, stride 5 -> 2, 40 maps, dropout 0.5) -> Proj_eeg(-> 1024, drop 0.5).
Training (values of exp_aux/cv_C_f0/result.json; the official loader is iterated ONCE and the train split kept in memory
as fp16, then epochs run from memory with batch 1024 -- the loader's batch size is not used):
  multi-positive InfoNCE (windows of the same image in the batch are positives; image identity = identical target
  vectors), fixed temperature 0.03 (logit scale clamped at 100); AdamW lr 3e-4, wd 1e-2; OneCycleLR(max_lr 3e-4, pct_start
  0.05) over 12 epochs x (n // 1024) steps; augmentation per float32 batch: channel dropout 0.1, time shift +-3 (edge
  clamp), amplitude scale 1 +- 0.2, Gaussian noise 0.1.
  repavg K: every training window is replaced by the mean of k ~ U{1..K} windows of the same (subject, image) group
    (itself + k-1 drawn with replacement) before augmentation. Test windows are used as they are.
  CLIP auxiliary heads (training only, dropped from the submission): Linear(1024 -> D) per target with its own learnable
    temperature (init 1/0.07); loss = InfoNCE(main) + 1.0 x mean_k InfoNCE(aux_k). Targets, z-scored over the 16,540
    training images (train_aux.build_aux): CLIP ViT-H/14 CLS of blocks 8/16/24/32 (1280 each) and PCA-64 patch tokens of
    blocks 10/18/28 (257 x 64 = 16,448 each), read from the precomputed arrays TVSD_DIR/CLIP_blocks/eegtrain_blocks.npy
    (16540, 32, 1280) and TVSD_DIR/CLIP_patches/patch64_L{L}_eegtrain.npy (16540, 257, 64). These files hold the 16,540
    training images only (rows = THINGS-EEG2 train image order = Alljoined stimuli/N.jpg); each unique target vector is
    mapped to its row by nearest neighbour against DINO_DIR/dino_mean_L26.npy rows 0..16539 (the official target layer;
    exact for all 16,540 images, see dino_rows_from_targets). No test-image feature is ever read.
  Seed = ``Solver.seed`` (default 0; the local leaderboard wrapper sets it to its seed set).
Epoch selection (the old runs selected on data the loader does not hand over; mode ``auto`` picks by montage):
  trials   (63-channel THINGS-EEG2): 1000 images drawn with RandomState(0) from the sorted unique images; 20 % of their
           trials (RandomState(0)) are held out as validation, gallery = those 1000 images, metric = trial top-5.
  subjects (32-channel Alljoined; old --fold k held out 2 subjects and selected on their stim_test trials, subject-agg
           top-5): subjects are the ``info["subject_id"]`` codes of the official loader (rank of the subject among the
           study's string-sorted subject names, 0..19 for Alljoined-1.6M: /1 -> 0, /10 -> 1, ..., /2 -> 11, /20 -> 12,
           ..., /9 -> 19); the 2 present codes cyclically preceding the smallest absent code (absent = the round's
           test subjects; code 0 wraps to 19; all present -> the 2 largest codes) are held out from training; their
           trials of 200 images (RandomState(0) draw from their sorted unique images) are the validation queries,
           gallery = those 200 images, metric = subject-agg top-5 (mean of raw predictions per (subject, image),
           L2-normalise, cosine). Deviation: these are training images (seen through the other subjects) with about 4
           instead of about 81 repetitions, and the "preceding" rule runs on the loader's codes, not subject numbers.
The best epoch's weights (strict > on the validation metric) are the model that ``save_model`` writes.

Inference: ``predict(X)`` -> (B, n_outputs), stateless across calls, no test-time statistics.
"""

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CompetSolver = object  # analysis copy: no benchopt
to_numpy = None  # analysis copy

# ----------------------------------------------------------------------------- variant
NAME = "NICE-GA-C"
ARCH, INNORM = "nice_ga", "zca"          # nice_ga (archs_lit.NICEGA) | nice (train_aux.Trunk); zca | ""
REPAVG = 4                                # K of the repetition averaging (0/1 = off)
AGG_K, AGG_W = 0, 0.5                     # > 1: batch = anchors x K same-(subject, image) windows + group-mean InfoNCE
AUX = (("clipcls", (8, 16, 24, 32)), ("patch", (10, 18, 28)))   # CLIP auxiliary targets (() = none)

TVSD_DIR = Path(os.environ.get("TVSD_DIR", "work/tvsd"))
DINO_DIR = Path(os.environ.get("COGCAP_DINO_DIR", __import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track1/arrays/dino_layers')))
N_TRAIN_IMAGES = 16540

EPOCHS, BATCH, LR, WD, TAU, LAM, FEAT, WIDTH, DROP = 12, 1024, 3e-4, 1e-2, 0.03, 1.0, 1024, 64, 0.5
AUG = dict(chdrop=0.1, shift=3, scale=0.2, noise=0.1)
ZCA_WINDOWS = 50000
VAL_IMAGES_TRIALS, VAL_FRACTION = 1000, 0.2
VAL_SUBJECTS, VAL_GALLERY_SUBJECTS = 2, 200
EVAL_BS = 1024
SRC_SFREQ = 250.0


# ----------------------------------------------------------------------------- model  (MODEL-BEGIN)
class InNorm(nn.Module):
    """Input normalisation in front of the encoder (train_aux.InNorm); zca = fixed whitening matrix buffer W."""

    def __init__(self, kind, n_chans):
        super().__init__()
        self.kinds = [k for k in kind.split("+") if k]
        self.register_buffer("W", torch.eye(n_chans))

    @staticmethod
    def _inv_sqrt(C):
        lam, U = torch.linalg.eigh(C)
        lam = lam.clamp(min=1e-3 * lam.mean())
        return U @ torch.diag(lam.rsqrt()) @ U.T

    def forward(self, x):
        for k in self.kinds:
            if k == "inst":
                x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-5)
            elif k == "car":
                x = x - x.mean(1, keepdim=True)
            elif k == "zca":
                x = torch.einsum("cd,bdt->bct", self.W, x)
            else:
                raise ValueError(k)
        return x


class Trunk(nn.Module):
    """train_aux.Trunk (--arch nice): NICE-style temporal-spatial conv encoder, widened, + residual MLP projector."""

    def __init__(self, n_chans, n_times, width=64, feat=1024, drop=0.5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, width, (1, 13), padding=(0, 6)),
            nn.AvgPool2d((1, 9), (1, 3)),
            nn.BatchNorm2d(width), nn.ELU(),
            nn.Conv2d(width, width * 2, (n_chans, 1)),
            nn.BatchNorm2d(width * 2), nn.ELU(),
            nn.Dropout(drop),
            nn.Conv2d(width * 2, width, (1, 1)),
        )
        with torch.no_grad():
            d = self.conv(torch.zeros(1, 1, n_chans, n_times)).numel()
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(d, feat))
        self.res = nn.Sequential(nn.GELU(), nn.Linear(feat, feat), nn.Dropout(drop))
        self.norm = nn.LayerNorm(feat)

    def forward(self, x):
        h = self.proj(self.conv(x.unsqueeze(1)))
        return self.norm(h + self.res(h))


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
    """Proj_eeg of NICE: Linear -> res(GELU, Linear, Dropout) -> LayerNorm."""

    def __init__(self, d_in, proj_dim=1024, drop=0.5):
        super().__init__(
            nn.Linear(d_in, proj_dim),
            ResidualAdd(nn.Sequential(nn.GELU(), nn.Linear(proj_dim, proj_dim), nn.Dropout(drop))),
            nn.LayerNorm(proj_dim),
        )


class TSConv(nn.Module):
    """NICE PatchEmbedding: temporal conv -> avg pool -> BN -> ELU -> spatial conv -> BN -> ELU -> dropout -> 1x1 conv."""

    def __init__(self, n_chans, sfreq=120.0, k=40, drop=0.5, m1=25, m2=51, s=5, scale=True, emb=None):
        super().__init__()
        if scale:
            m1, m2, s = sk(m1, sfreq), sk(m2, sfreq), sk(s, sfreq)
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, k, (1, m1), (1, 1)),
            nn.AvgPool2d((1, m2), (1, s)),
            nn.BatchNorm2d(k), nn.ELU(),
            nn.Conv2d(k, k, (n_chans, 1), (1, 1)),
            nn.BatchNorm2d(k), nn.ELU(),
            nn.Dropout(drop),
        )
        self.projection = nn.Conv2d(k, emb or k, (1, 1), stride=(1, 1))

    def forward(self, x):
        return self.projection(self.tsconv(x))


def out_dim(module, shape):
    with torch.no_grad():
        return module(torch.zeros(*shape)).numel()


class NICE(nn.Module):
    """nice_stand.py: Enc_eeg = PatchEmbedding(40) + FlattenHead ; Proj_eeg(-> feat, drop 0.5)."""

    def __init__(self, n_chans, n_times, feat, sfreq=120.0, scale=True, drop=0.5):
        super().__init__()
        self.enc = TSConv(n_chans, sfreq, drop=drop, scale=scale)
        self.proj = ProjEEG(out_dim(self.enc, (1, 1, n_chans, n_times)), feat, drop)

    def forward(self, x):
        return self.proj(self.enc(x.unsqueeze(1)).flatten(1))


class GATChannels(nn.Module):
    """torch_geometric GATConv(in=T, out=T, heads=1) on the fully connected channel graph with self loops, in plain torch
    (NICE-EEG spatial_modules.EEG_GAT): alpha_ij = softmax_j LeakyReLU(a_src.Wx_i + a_dst.Wx_j), out_i = sum_j alpha_ij Wx_j + b."""

    def __init__(self, n_times):
        super().__init__()
        self.lin = nn.Linear(n_times, n_times, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, 1, n_times))
        self.att_dst = nn.Parameter(torch.empty(1, 1, n_times))
        self.bias = nn.Parameter(torch.zeros(n_times))
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x):                                  # (B, C, T)
        h = self.lin(x)
        a_s, a_d = (h * self.att_src).sum(-1), (h * self.att_dst).sum(-1)      # (B, C)
        e = F.leaky_relu(a_d[:, :, None] + a_s[:, None, :], 0.2)              # (B, C_target, C_source)
        alpha = e.softmax(-1)
        return alpha @ h + self.bias


class NICEGA(NICE):
    """NICE-GA: ResidualAdd(EEG_GAT -> Dropout(0.3)) in front of TSConv."""

    def __init__(self, n_chans, n_times, feat, sfreq=120.0, drop=0.5):
        super().__init__(n_chans, n_times, feat, sfreq, drop=drop)
        self.ga = ResidualAdd(nn.Sequential(GATChannels(n_times), nn.Dropout(0.3)))

    def forward(self, x):
        return self.proj(self.enc(self.ga(x).unsqueeze(1)).flatten(1))


class NiceNet(nn.Module):
    """[InNorm] -> trunk (feat-d feature) -> main head Linear(feat -> n_outputs)."""

    def __init__(self, n_chans, n_times, n_outputs=1536, arch="nice_ga", innorm="zca", feat=FEAT, width=WIDTH, drop=DROP, sfreq=120.0):
        super().__init__()
        self.innorm = InNorm(innorm, n_chans) if innorm else None
        if arch == "nice_ga":
            self.trunk = NICEGA(n_chans, n_times, feat, sfreq)
        elif arch == "nice":
            self.trunk = Trunk(n_chans, n_times, width=width, feat=feat, drop=drop)
        else:
            raise ValueError(arch)
        self.main = nn.Linear(feat, n_outputs)

    def features(self, x):
        if self.innorm is not None:
            x = self.innorm(x)
        return self.trunk(x)

    def forward(self, x):
        return self.main(self.features(x))
# ----------------------------------------------------------------------------- (MODEL-END)


# ----------------------------------------------------------------------------- loss / augmentation / scoring
def info_nce(pred, target, img, scale):
    """Multi-positive InfoNCE: windows of the same image are positives (train_aux.info_nce)."""
    logits = F.normalize(pred, dim=-1) @ F.normalize(target, dim=-1).T * scale.exp().clamp(max=100)
    pos = (img[:, None] == img[None, :]).float()
    lse_all = torch.logsumexp(logits, dim=1)
    lse_pos = torch.logsumexp(logits.masked_fill(pos == 0, float("-inf")), dim=1)
    return (lse_all - lse_pos).mean()


def apply_aug(xb, dev):
    B_ = len(xb)
    xb = xb * (torch.rand(B_, xb.shape[1], 1, device=dev) > AUG["chdrop"]).float()
    sh = torch.randint(-int(AUG["shift"]), int(AUG["shift"]) + 1, (B_, 1, 1), device=dev)
    t_idx = (torch.arange(xb.shape[2], device=dev)[None, None, :] - sh).clamp(0, xb.shape[2] - 1)
    xb = xb.gather(2, t_idx.expand(-1, xb.shape[1], -1))
    xb = xb * (1 + AUG["scale"] * (2 * torch.rand(B_, 1, 1, device=dev) - 1))
    xb = xb + AUG["noise"] * torch.randn_like(xb)
    return xb


@torch.no_grad()
def retrieval_scores(net, X, subj, img, gallery):
    """trial top-1/5 and subject-aggregated top-1/5 (mean of raw predictions per (subject, image), then normalise)."""
    net.eval()
    preds = torch.cat([net(X[i:i + EVAL_BS].to(gallery.device).float()) for i in range(0, len(X), EVAL_BS)])
    net.train()
    G = F.normalize(gallery, dim=-1)
    S = F.normalize(preds, dim=-1) @ G.T
    key = subj * 100000 + img
    uk, inv = torch.unique(key, return_inverse=True)
    sums = torch.zeros(len(uk), preds.shape[1], device=preds.device).index_add_(0, inv, preds)
    cnt = torch.zeros(len(uk), device=preds.device).index_add_(0, inv, torch.ones_like(inv, dtype=torch.float))
    Sa = F.normalize(sums / cnt[:, None], dim=-1) @ G.T
    uk_img = uk % 100000
    return dict(top5_trial=S.topk(5, dim=1).indices.eq(img[:, None]).any(1).float().mean().item(),
                top1_trial=S.argmax(1).eq(img).float().mean().item(),
                top5_agg=Sa.topk(5, dim=1).indices.eq(uk_img[:, None]).any(1).float().mean().item(),
                top1_agg=Sa.argmax(1).eq(uk_img).float().mean().item(), n_queries=int(len(uk)))


# ----------------------------------------------------------------------------- validation split / auxiliary targets
def preceding_subjects(present, n_hold, n_total=20):
    """`n_hold` present subject codes (0-based) cyclically preceding the smallest absent code (skipping absent ones)."""
    present = set(int(s) for s in present); n_total = max(n_total, max(present) + 1)
    absent = [k for k in range(n_total) if k not in present]
    k, out = (min(absent) if absent else n_total) - 1, []
    while len(out) < n_hold:
        k = n_total - 1 if k < 0 else k
        if k in present and k not in out:
            out.append(k)
        k -= 1
    return out, absent


def dino_rows_from_targets(uniq_targets):
    """Image row (0..16539) of every unique target vector: nearest row of dino_mean_L26 (= the official target layer)
    among the training-image rows. Verified exact for all 16,540 images of both studies (best cos >= 0.998, runner-up
    <= 0.996). Only rows < N_TRAIN_IMAGES are read."""
    L = np.load(DINO_DIR / "dino_mean_L26.npy", mmap_mode="r")
    ref = F.normalize(torch.from_numpy(np.asarray(L[:N_TRAIN_IMAGES]).astype(np.float32)), dim=-1)
    q = F.normalize(torch.as_tensor(uniq_targets, dtype=torch.float32), dim=-1)
    rows, worst_best, worst_margin = [], 1.0, 1.0
    for i in range(0, len(q), 2048):
        top = (q[i:i + 2048] @ ref.T).topk(2, dim=1)
        rows.append(top.indices[:, 0]); worst_best = min(worst_best, float(top.values[:, 0].min()))
        worst_margin = min(worst_margin, float((top.values[:, 0] - top.values[:, 1]).min()))
    rows = torch.cat(rows).numpy().astype(np.int64)
    assert worst_best > 0.99 and worst_margin > 0.002, f"target -> image matching is ambiguous ({worst_best:.4f}, {worst_margin:.4f})"
    assert len(np.unique(rows)) == len(rows), "two targets matched the same image row"
    return rows


def zscore_rows(t):
    t = t.float()
    return (t - t.mean(0, keepdim=True)) / (t.std(0, keepdim=True) + 1e-6)


def load_aux_targets(uniq_targets, dev):
    """[(name, (m, D) fp16 tensor on dev)] in unique-target order: CLIP block CLS / PCA-64 patch tokens of the training
    images (train_aux.build_aux), z-scored over the training images; only training-image rows exist in these files."""
    rows = dino_rows_from_targets(uniq_targets)
    out = []
    for kind, layers in AUX:
        if kind == "clipcls":
            blocks = np.load(TVSD_DIR / "CLIP_blocks" / "eegtrain_blocks.npy")           # (16540, 32, 1280) fp16, sequential read
            assert blocks.shape[0] == N_TRAIN_IMAGES and rows.max() < N_TRAIN_IMAGES
            for L in layers:
                t = torch.from_numpy(np.ascontiguousarray(blocks[rows, int(L) - 1]).astype(np.float32))
                out.append((f"clipcls{L}", zscore_rows(t).half().to(dev)))
            del blocks
        elif kind == "patch":
            for L in layers:
                a = np.load(TVSD_DIR / "CLIP_patches" / f"patch64_L{L}_eegtrain.npy")    # (16540, 257, 64) fp16
                assert a.shape[0] == N_TRAIN_IMAGES and rows.max() < N_TRAIN_IMAGES
                t = torch.from_numpy(np.ascontiguousarray(a[rows]).reshape(len(rows), -1).astype(np.float32))
                out.append((f"patch{L}", zscore_rows(t).half().to(dev)))
                del a, t
        else:
            raise ValueError(kind)
    return out


# ----------------------------------------------------------------------------- the model object (fit / predict)
class NiceClip:
    """Torch embedding model (``fit``/``predict``) that owns its device."""

    def __init__(self, n_chans, n_times, n_outputs, device, sfreq=120.0, seed=0, val_mode="auto"):
        self.device = torch.device(device)
        self.n_chans, self.n_times, self.n_outputs, self.sfreq, self.seed = n_chans, n_times, n_outputs, float(sfreq), int(seed)
        self.val_mode = ("subjects" if n_chans == 32 else "trials") if val_mode == "auto" else val_mode
        self.net = NiceNet(n_chans, n_times, n_outputs, ARCH, INNORM, FEAT, WIDTH, DROP, self.sfreq).to(self.device)
        self.log = {}

    def _collect(self, train_loader):
        """One pass over the loader: X -> fp16 CPU, y -> unique target rows + per-window image index, subject ids."""
        Xs, ys, ss, t0 = [], [], [], time.time()
        for X, y, info in train_loader:
            Xs.append(X.detach().to("cpu", torch.float16)); ys.append(to_numpy(y).astype(np.float32))
            sid = info.get("subject_id", info.get("record_id"))
            ss.append(to_numpy(sid).reshape(-1).astype(np.int64) if sid is not None else np.zeros(len(X), np.int64))
        X = torch.cat(Xs); Y = np.concatenate(ys); subj = np.concatenate(ss)
        uniq, img = np.unique(Y, axis=0, return_inverse=True); img = img.reshape(-1).astype(np.int64)
        print(f"[{NAME}] collected {len(X)} windows ({len(np.unique(subj))} subjects, {len(uniq)} images) in {time.time() - t0:.0f}s", flush=True)
        return X, uniq.astype(np.float32), img, subj

    def _split(self, img, subj):
        rs = np.random.RandomState(0)
        if self.val_mode == "subjects":
            val_s, absent = preceding_subjects(np.unique(subj), VAL_SUBJECTS)
            va_all = np.flatnonzero(np.isin(subj, val_s)); tr = np.flatnonzero(~np.isin(subj, val_s))
            gal = np.sort(np.unique(img[va_all])); gal = np.sort(gal[rs.permutation(len(gal))[:VAL_GALLERY_SUBJECTS]])
            va = va_all[np.isin(img[va_all], gal)]
            note = dict(val_mode="subjects", val_subjects=[int(s) for s in val_s], absent_subjects=[int(s) for s in absent],
                        train_subjects=[int(s) for s in np.unique(subj[tr])], gallery=int(len(gal)))
            return tr, va, gal, "top5_agg", note
        gal = np.sort(np.unique(img)); gal = np.sort(gal[rs.permutation(len(gal))[:VAL_IMAGES_TRIALS]])
        cand = np.flatnonzero(np.isin(img, gal))
        va = np.sort(cand[rs.rand(len(cand)) < VAL_FRACTION]); tr = np.setdiff1d(np.arange(len(img)), va)
        return tr, va, gal, "top5_trial", dict(val_mode="trials", val_images=int(len(gal)), val_fraction=VAL_FRACTION)

    def fit(self, train_loader):
        t0 = time.time(); dev = self.device
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        X, uniq, img, subj = self._collect(train_loader)
        tr, va, gal, sel_key, note = self._split(img, subj)
        assert len(tr) and len(va) and not np.intersect1d(tr, va).size
        tg = torch.from_numpy(uniq).to(dev)
        Xva = X[torch.from_numpy(va)]
        va_img = torch.from_numpy(np.searchsorted(gal, img[va])).to(dev); va_sub = torch.from_numpy(subj[va]).to(dev)
        gallery = tg[torch.from_numpy(gal).to(dev)]
        tr_t = torch.from_numpy(tr); y_tr = torch.from_numpy(img[tr]).to(dev); n = len(tr)
        print(f"[{NAME}] train {n} windows, val {len(va)} windows, gallery {len(gal)}, select on {sel_key} | {note}", flush=True)
        net = self.net
        if INNORM and "zca" in INNORM:                     # fixed whitening from 50k random training windows (train_aux)
            with torch.no_grad():
                sub = X[tr_t[torch.randperm(n)[:ZCA_WINDOWS]]].to(dev).float()
                subc = sub - sub.mean(-1, keepdim=True)
                Cm = torch.einsum("bct,bdt->cd", subc, subc) / (subc.shape[0] * subc.shape[2])
                net.innorm.W.copy_(InNorm._inv_sqrt(Cm))
                del sub, subc
        if REPAVG > 1 or AGG_K > 1:                        # (subject, image) groups of the training rows (positions in tr)
            grp = torch.from_numpy(subj[tr] * 20000 + img[tr])
            _, ginv, gcnt = torch.unique(grp, return_inverse=True, return_counts=True)
            gorder = torch.argsort(ginv); gstart = torch.cumsum(gcnt, 0) - gcnt
        aux = load_aux_targets(uniq, dev) if AUX else []
        if aux:
            print(f"[{NAME}] aux heads: {[(nm, tuple(t.shape)) for nm, t in aux]}", flush=True)
        aux_heads = nn.ModuleList([nn.Linear(FEAT, t.shape[1]) for _, t in aux]).to(dev)
        logit_scale = nn.Parameter(torch.full((1 + len(aux),), float(np.log(1 / 0.07)), device=dev))
        params = list(net.parameters()) + list(aux_heads.parameters()) + [logit_scale]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
        steps = EPOCHS * (n // BATCH)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
        s_fixed = torch.tensor(float(np.log(1 / TAU)), device=dev)
        C_, T_ = X.shape[1], X.shape[2]
        hist, best, best_sd = [], (-1.0, 0), None
        net.train(); aux_heads.train()
        for ep in range(EPOCHS):
            t1, tot, totaux = time.time(), 0.0, 0.0
            perm = torch.randperm(n)
            for i in range(n // BATCH):
                if AGG_K > 1:                              # anchors + K-1 windows of the same (subject, image) group
                    anc = perm[i * (BATCH // AGG_K):(i + 1) * (BATCH // AGG_K)]
                    g_ = ginv[anc]
                    mem = gorder[gstart[g_][:, None] + (torch.rand(len(anc), AGG_K) * gcnt[g_][:, None]).long()]
                    mem[:, 0] = anc
                    idx = mem.reshape(-1)
                else:
                    idx = perm[i * BATCH:(i + 1) * BATCH]
                if REPAVG > 1:                             # mean of k ~ U{1..K} windows of the group (itself + k-1 drawn)
                    K = REPAVG; g_ = ginv[idx]
                    k = torch.randint(1, K + 1, (len(idx), 1))
                    mem = gstart[g_][:, None] + (torch.rand(len(idx), K) * gcnt[g_][:, None]).long()
                    w = (torch.arange(K)[None, :] < k).float()
                    xs = X[tr_t[gorder[mem.reshape(-1)]]].reshape(len(idx), K, C_, T_)
                    xs[:, 0] = X[tr_t[idx]]
                    xb = ((xs.float() * w[:, :, None, None]).sum(1) / k[:, :, None]).to(dev)
                else:
                    xb = X[tr_t[idx]].to(dev, non_blocking=True).float()
                xb = apply_aug(xb, dev)
                ib = y_tr[idx.to(dev)]
                f = net.features(xb); pm = net.main(f)
                loss = info_nce(pm, tg[ib], ib, s_fixed)
                if AGG_K > 1:                              # group mean of the normalised predictions -> InfoNCE
                    Gq = len(pm) // AGG_K
                    pagg = F.normalize(pm, dim=-1).view(Gq, AGG_K, -1).mean(1)
                    ia = ib.view(Gq, AGG_K)[:, 0]
                    loss = (1 - AGG_W) * loss + AGG_W * info_nce(pagg, tg[ia], ia, s_fixed)
                la = torch.zeros((), device=dev)
                if aux:
                    la = sum(info_nce(h(f), t[ib].float(), ib, logit_scale[kk + 1])
                             for kk, (h, (_, t)) in enumerate(zip(aux_heads, aux))) / len(aux)
                opt.zero_grad(set_to_none=True)
                (loss + LAM * la).backward()
                opt.step(); sched.step()
                tot += loss.item(); totaux += la.item()
            r = retrieval_scores(net, Xva, va_sub, va_img, gallery)
            hist.append(dict(epoch=ep + 1, loss=tot / (n // BATCH), aux_loss=totaux / (n // BATCH), val=r, sec=round(time.time() - t1, 1)))
            print(f"[{NAME}] ep {ep + 1}/{EPOCHS} loss {hist[-1]['loss']:.3f} aux {hist[-1]['aux_loss']:.3f} | val top5_trial "
                  f"{r['top5_trial']:.4f} top5_agg {r['top5_agg']:.4f} top1_trial {r['top1_trial']:.4f} ({time.time() - t1:.0f}s)", flush=True)
            if r[sel_key] > best[0]:
                best = (r[sel_key], ep + 1); best_sd = {k_: v.detach().cpu().clone() for k_, v in net.state_dict().items()}
        net.load_state_dict(best_sd); net.eval()
        self.log = dict(solver=NAME, seed=self.seed, note=note, select_on=sel_key, best_epoch=best[1], best_val=best[0],
                        n_train=int(n), n_val=int(len(va)), arch=ARCH, innorm=INNORM, repavg=REPAVG, agg_k=AGG_K, agg_w=AGG_W,
                        aux=[nm for nm, _ in aux], epochs=EPOCHS, batch=BATCH, lr=LR, wd=WD, tau=TAU, aug=AUG, history=hist,
                        minutes=round((time.time() - t0) / 60, 2))
        print(f"[{NAME}] done: best epoch {best[1]} ({sel_key} {best[0]:.4f}) in {(time.time() - t0) / 60:.1f} min", flush=True)
        return self

    @torch.no_grad()
    def predict(self, X):
        self.net.eval()
        X = torch.as_tensor(X, dtype=torch.float32).to(self.device)
        return self.net(X)  # (B, D)


# ----------------------------------------------------------------------------- solver / submission
class Solver(CompetSolver):

    name = NAME

    requirements = []
    seed = 0                     # training seed (the local leaderboard wrapper sets Solver.seed = its seed set)
    val_mode = "auto"            # "trials" | "subjects" | "auto" (subjects for the 32-channel Alljoined montage)

    def load_model(self, meta):
        model = NiceClip(n_chans=meta["n_chans"], n_times=meta["n_times"], n_outputs=meta["n_outputs"],
                         device=self.device, sfreq=meta.get("sfreq", 120.0), seed=self.seed, val_mode=self.val_mode)
        weights = Path(meta["submission_dir"]) / "weights.pt"
        if weights.exists() and self.train_loader is None:
            print(f"[loading] {weights} into {self.name}")
            model.net.load_state_dict(torch.load(weights, map_location=self.device))
            model.net.eval()
        return model

    def fit(self, model, train_loader):
        model.fit(train_loader)

    def save_model(self, model, path):
        path = Path(path)
        torch.save({k: v.detach().cpu() for k, v in model.net.state_dict().items()}, path / "weights.pt")
        (path / "train_log.json").write_text(json.dumps(model.log, indent=1))
