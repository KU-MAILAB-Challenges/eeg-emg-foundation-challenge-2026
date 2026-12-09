"""CogCap — CognitionCapturer EEG encoder trained with a multi-positive InfoNCE retrieval loss.

Port of yebin's research runs W_Xcog (THINGS-EEG2 warm-up, trial top-5 21.4 %) / cv_Xcog_f* (Alljoined sealed-phase
proxy) from research/track1_exp/train_aux.py (--arch lit:cogcap --aug chdrop:0.1,shift:3,scale:0.2,noise:0.1 --tau 0.03)
into the official solver contract. This file is self-contained: it is also the Codabench ``submission.py``.

Model (archs_lit.CogCap + the main head of train_aux.Model; Zhang et al., AAAI 2025 expert encoder):
  sinusoidal PE over time + nn.TransformerEncoderLayer(d_model = C, nhead = 1) attending across time steps
  -> Linear(T, T) (the official subject_wise_linear[0], shared) -> TSConv (NICE PatchEmbedding, kernels rescaled from
  250 Hz to 120 Hz: 25 -> 12, pool 51 -> 24, stride 5 -> 2; dropout 0.1) -> Proj_eeg(-> 1024, drop 0.1)
  -> Linear(1024, n_outputs). No input normalisation.
Training (values of exp_aux/W_Xcog/result.json):
  the official loader is iterated ONCE and the train split is materialised as fp16 tensors (like eegnet_clip_fast.py /
  Mean-Ridge); the epochs then run from memory with batch 1024 (the loader's batch size is not used). Multi-positive
  InfoNCE (windows of the same image in the batch are positives; image identity = identical target vectors), fixed
  temperature 0.03 (logit scale 1/0.03 clamped at 100); AdamW lr 3e-4, weight decay 1e-2; OneCycleLR(max_lr 3e-4,
  pct_start 0.05) over 12 epochs x (n // 1024) steps; augmentation on each float32 batch: channel dropout p 0.1, time
  shift +-3 samples (edge clamp), amplitude scale 1 +- 0.2, Gaussian noise 0.1. The learnable logit_scale of the old
  Model is kept in the optimiser (unused by the loss at fixed temperature). Seed = ``Solver.seed`` (default 0, the
  old runs' seed; the local leaderboard wrapper sets it to its seed set).
Epoch selection (the old runs selected on data the loader does not hand over, so a validation set is carved out of
the train split; mode ``auto`` picks by montage):
  trials   (63-channel THINGS-EEG2; old --warmup selected on the official val split, 1000 images, trial top-5):
           1000 images drawn with RandomState(0) from the sorted unique images; 20 % of their trials (RandomState(0))
           are held out as validation (about 8k windows, like the old 8.1k), gallery = those 1000 images, metric = trial
           top-5. Everything else trains (about 1.5 % fewer windows than the old run).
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

AUX_LAYERS = ()                      # DINOv2-giant hidden-state layers used as auxiliary targets (none in this solver)
# Precomputed DINOv2-giant token means of hidden_states[L] of the 16,740 THINGS-EEG2 / Alljoined-1.6M images
# (research/track1_exp/extract_dino_layers.py; rows 0..16539 = the 16,540 training images, 16540.. = the 200 test
# images). Only used when AUX_LAYERS is non-empty, and only the training-image rows are ever read (memmap).
DINO_DIR = Path(os.environ.get("COGCAP_DINO_DIR", __import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track1/arrays/dino_layers')))
N_TRAIN_IMAGES = 16540

EPOCHS, BATCH, LR, WD, TAU, LAM, FEAT = 12, 1024, 3e-4, 1e-2, 0.03, 1.0, 1024
AUG = dict(chdrop=0.1, shift=3, scale=0.2, noise=0.1)
VAL_IMAGES_TRIALS, VAL_FRACTION = 1000, 0.2    # 'trials' mode: images for epoch selection, held-out share of their trials
VAL_SUBJECTS, VAL_GALLERY_SUBJECTS = 2, 200    # 'subjects' mode: held-out subjects and their gallery size
EVAL_BS = 1024
SRC_SFREQ = 250.0                              # sampling rate the official CogCap kernel sizes were written for


# ----------------------------------------------------------------------------- model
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
    """Proj_eeg of NICE / ATM / CogCap: Linear -> res(GELU, Linear, Dropout) -> LayerNorm."""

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


class SinusoidalPE(nn.Module):
    """Fixed sin/cos positional encoding over the token index."""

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
    """CognitionCapturer expert encoder: (B, C, T) -> (B, feat)."""

    def __init__(self, n_chans, n_times, feat=1024, sfreq=120.0):
        super().__init__()
        self.pe = SinusoidalPE(n_chans)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=n_chans, nhead=1), num_layers=1,
                                        enable_nested_tensor=False)
        self.lin = nn.Linear(n_times, n_times)
        self.enc = TSConv(n_chans, sfreq, drop=0.1)
        self.proj = ProjEEG(out_dim(self.enc, (1, 1, n_chans, n_times)), feat, 0.1)

    def forward(self, x):                                  # (B, C, T)
        if getattr(self, "notf", False):                                   # notf (yebin's ablation): no positional encoding / transformer layer
            return self.proj(self.enc(self.lin(x).unsqueeze(1)).flatten(1))
        src = x.permute(2, 0, 1) + self.pe(x.shape[2]).transpose(0, 1)     # (T, B, C) + (T, 1, C)
        h = self.tf(src).permute(1, 2, 0)                                  # (B, C, T)
        h = self.lin(h)
        return self.proj(self.enc(h.unsqueeze(1)).flatten(1))


class CogCapNet(nn.Module):
    """trunk (CogCap, 1024-d feature) + main head Linear(1024 -> n_outputs)."""

    def __init__(self, n_chans, n_times, n_outputs=1536, feat=FEAT, sfreq=120.0):
        super().__init__()
        self.trunk = CogCap(n_chans, n_times, feat, sfreq)
        self.main = nn.Linear(feat, n_outputs)

    def features(self, x):
        return self.trunk(x)

    def forward(self, x):
        return self.main(self.trunk(x))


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


# ----------------------------------------------------------------------------- validation split helpers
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


def load_aux_targets(uniq_targets, dev):
    """[(name, (m, 1536) fp16 tensor on dev)]: z-scored (over the training images) DINOv2-giant token means of
    hidden_states[L] for L in AUX_LAYERS, in unique-target order; only training-image rows are read."""
    rows = dino_rows_from_targets(uniq_targets)
    srt = np.sort(rows); pos = np.searchsorted(srt, rows)
    out = []
    for L in AUX_LAYERS:
        a = np.load(DINO_DIR / f"dino_mean_L{L}.npy", mmap_mode="r")
        assert srt.max() < N_TRAIN_IMAGES
        t = torch.from_numpy(np.asarray(a[srt]).astype(np.float32))
        t = (t - t.mean(0, keepdim=True)) / (t.std(0, keepdim=True) + 1e-6)   # train_aux.zscore_rows
        out.append((f"dmean{L}", t[torch.from_numpy(pos)].half().to(dev)))
    return out


# ----------------------------------------------------------------------------- the model object (fit / predict)
class CogCapClip:
    """Torch embedding model (``fit``/``predict``) that owns its device."""

    def __init__(self, n_chans, n_times, n_outputs, device, sfreq=120.0, seed=0, val_mode="auto"):
        self.device = torch.device(device)
        self.n_chans, self.n_times, self.n_outputs, self.sfreq, self.seed = n_chans, n_times, n_outputs, float(sfreq), int(seed)
        self.val_mode = ("subjects" if n_chans == 32 else "trials") if val_mode == "auto" else val_mode
        self.net = CogCapNet(n_chans, n_times, n_outputs, FEAT, self.sfreq).to(self.device)
        self.log = {}

    # --- data -------------------------------------------------------------------------------------------------------
    def _collect(self, train_loader):
        """One pass over the loader: X -> fp16 CPU, y -> unique target rows + per-window image index, subject ids."""
        Xs, ys, ss, t0 = [], [], [], time.time()
        for X, y, info in train_loader:
            Xs.append(X.detach().to("cpu", torch.float16)); ys.append(to_numpy(y).astype(np.float32))
            sid = info.get("subject_id", info.get("record_id"))
            ss.append(to_numpy(sid).reshape(-1).astype(np.int64) if sid is not None else np.zeros(len(X), np.int64))
        X = torch.cat(Xs); Y = np.concatenate(ys); subj = np.concatenate(ss)
        uniq, img = np.unique(Y, axis=0, return_inverse=True); img = img.reshape(-1).astype(np.int64)
        print(f"[{Solver.name}] collected {len(X)} windows ({len(np.unique(subj))} subjects, {len(uniq)} images) in {time.time() - t0:.0f}s", flush=True)
        return X, uniq.astype(np.float32), img, subj

    def _split(self, img, subj):
        """Training rows, validation rows, validation gallery (image indices) and the selection metric (see docstring)."""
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

    # --- training ---------------------------------------------------------------------------------------------------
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
        print(f"[{Solver.name}] train {n} windows, val {len(va)} windows, gallery {len(gal)}, select on {sel_key} | {note}", flush=True)
        aux = load_aux_targets(uniq, dev) if AUX_LAYERS else []
        if aux:
            print(f"[{Solver.name}] aux heads: {[(nm, tuple(t.shape)) for nm, t in aux]}", flush=True)
        net = self.net
        aux_heads = nn.ModuleList([nn.Linear(FEAT, t.shape[1]) for _, t in aux]).to(dev)
        logit_scale = nn.Parameter(torch.full((1 + len(aux),), float(np.log(1 / 0.07)), device=dev))
        params = list(net.parameters()) + list(aux_heads.parameters()) + [logit_scale]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * (n // BATCH), pct_start=0.05)
        s_fixed = torch.tensor(float(np.log(1 / TAU)), device=dev)
        hist, best, best_sd = [], (-1.0, 0), None
        net.train(); aux_heads.train()
        for ep in range(EPOCHS):
            t1, tot, totaux = time.time(), 0.0, 0.0
            perm = torch.randperm(n)
            for i in range(n // BATCH):
                idx = perm[i * BATCH:(i + 1) * BATCH]
                xb = apply_aug(X[tr_t[idx]].to(dev, non_blocking=True).float(), dev)
                ib = y_tr[idx.to(dev)]
                f = net.features(xb); pm = net.main(f)
                loss = info_nce(pm, tg[ib], ib, s_fixed)
                la = torch.zeros((), device=dev)
                if aux:
                    la = sum(info_nce(h(f), t[ib].float(), ib, logit_scale[k + 1])
                             for k, (h, (_, t)) in enumerate(zip(aux_heads, aux))) / len(aux)
                opt.zero_grad(set_to_none=True)
                (loss + LAM * la).backward()
                opt.step(); sched.step()
                tot += loss.item(); totaux += la.item()
            r = retrieval_scores(net, Xva, va_sub, va_img, gallery)
            hist.append(dict(epoch=ep + 1, loss=tot / (n // BATCH), aux_loss=totaux / (n // BATCH), val=r, sec=round(time.time() - t1, 1)))
            print(f"[{Solver.name}] ep {ep + 1}/{EPOCHS} loss {hist[-1]['loss']:.3f} aux {hist[-1]['aux_loss']:.3f} | val top5_trial "
                  f"{r['top5_trial']:.4f} top5_agg {r['top5_agg']:.4f} top1_trial {r['top1_trial']:.4f} ({time.time() - t1:.0f}s)", flush=True)
            if r[sel_key] > best[0]:
                best = (r[sel_key], ep + 1); best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_sd); net.eval()
        self.log = dict(solver=Solver.name, seed=self.seed, note=note, select_on=sel_key, best_epoch=best[1], best_val=best[0],
                        n_train=int(n), n_val=int(len(va)), aux_layers=list(AUX_LAYERS), epochs=EPOCHS, batch=BATCH, lr=LR, wd=WD,
                        tau=TAU, aug=AUG, history=hist, minutes=round((time.time() - t0) / 60, 2))
        print(f"[{Solver.name}] done: best epoch {best[1]} ({sel_key} {best[0]:.4f}) in {(time.time() - t0) / 60:.1f} min", flush=True)
        return self

    @torch.no_grad()
    def predict(self, X):
        self.net.eval()
        X = torch.as_tensor(X, dtype=torch.float32).to(self.device)
        return self.net(X)  # (B, D)


# ----------------------------------------------------------------------------- solver / submission
class Solver(CompetSolver):

    name = "CogCap"

    requirements = []            # torch only (provided by the benchmark environment)
    seed = 0                     # training seed (the local leaderboard wrapper sets Solver.seed = its seed set)
    val_mode = "auto"            # "trials" | "subjects" | "auto" (subjects for the 32-channel Alljoined montage)

    def load_model(self, meta):
        model = CogCapClip(n_chans=meta["n_chans"], n_times=meta["n_times"], n_outputs=meta["n_outputs"],
                           device=self.device, sfreq=meta.get("sfreq", 120.0), seed=self.seed, val_mode=self.val_mode)
        # Shipped weights are loaded in inference-only runs (the platform's); a training run starts from scratch.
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
