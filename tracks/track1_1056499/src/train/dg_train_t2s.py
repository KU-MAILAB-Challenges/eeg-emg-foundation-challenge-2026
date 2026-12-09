"""Subject domain-generalisation experiments for Track 1 (Alljoined-1.6M, leaderboard rounds a1-a5).

Train on the round's 16 training subjects (all stim_train windows), 12 epochs OneCycle, then score with the official
rule (mean of raw predictions per (subject, image) -> L2 -> cosine top-5 vs the 200 stim_test images):
  NN  the round's 4 NEW subjects (the leaderboard cell)          SN  the 16 training subjects' stim_test (new images)
  gap = SN - NN (subject-generalisation gap); trial = single-window top-5 of NN.
Every run also scores a SWA model (uniform weight average over the 2nd half of training, BN statistics re-estimated).

Backbones: cogcap (official CogCap recipe) | nicega (NICE-GA + fixed ZCA + repetition averaging K=4, i.e. NICE-GA-C
without the CLIP auxiliary heads) | srt (SRT port in srt_track1.py, MNE 10-20 positions; hp gate=full|lite, lr)
| reve / cbramod (fm_track1.py: pretrained EEG foundation encoders, 120->200 Hz resample x scale, bf16; hp frozen=0|1,
  scale (0.22), lr (head, 3e-4), lr_enc (5e-5)).
  agg       (method) batch = anchors x K windows of the same (subject, image); loss = (1-w) InfoNCE(all windows)
            + w InfoNCE(mean of the K normalised predictions) [yebin agg3]; hp K (3), w (0.5); sd (0) adds NEAR-style
            self-distillation: sd * (1 - cos(pred_i, detached group-mean prediction)).  rep=<lam> (any method) adds the
            same-subject push-apart penalty.
Methods (--method, combine with '+'; hyper-parameters via --hp key=value,...):
  base      nothing extra
  mixstyle  MixStyle on a feature map: per-sample (feature, channel) mean/std over time mixed with a random partner from
            another subject, lam ~ Beta(a, a); hp: p (0.5), a (0.1), layer (early|late)
  dsu       DSU: per-sample statistics perturbed with Gaussian noise of the batch std of the statistics; hp: p, layer
  recolor   covariance re-colouring of the input: x <- C_t^1/2 C_s^-1/2 x (s = own subject, t = random other training
            subject; channel covariances from training data), blended by alpha ~ U(0, amax); hp: p (0.5), amax (1)
  offset    mean-ERP offset: x <- x + beta (m_t - m_s), m = subject mean ERP over all its windows; hp: p (0.5), bmax (2)
  xsubj     cross-subject repetition averaging: x <- mean of x and k-1 windows of the SAME image from any training
            subject, k ~ U{2..K}; hp: p (0.5), K (4), keep (0; 1 = windows not selected keep the incoming input, i.e.
            nicega's within-subject repetition average, instead of the raw single window)
  gdro      GroupDRO over subjects (exponentiated-gradient weights q); hp: eta (0.01)
  vrex      V-REx: mean subject risk + lam * variance of subject risks (after 1 epoch); hp: lam (10)
  coral     DomainBed CORAL on the 1024-d trunk feature, mean over subject pairs; hp: lam (1)
  sam       SAM (sharpness-aware minimisation, the flat-minima family of SAGM CVPR'23 / DISAM ICLR'24); hp: rho (0.05)
  swad      SWAD-lite: OneCycle until 60 % of the steps, then constant LR; the 'swa' result averages that last 40 %
  ddrop     DomainDrop (ICCV'23): a subject classifier on the time-averaged late conv feature (40 ch, detached) marks
            the most subject-discriminative channels (|dCE/df|); the top r fraction is zeroed with prob p; hp: r (0.2), p
  sublayer  train-only subject layer (NEED NeurIPS'25 / MindCross AAAI'26 pattern): x <- A_s x + c_s, A_s init I,
            reg mu (|A_s - I|^2 + |c_s|^2); test uses the mean A and c; hp: mu (0.01)
  eecon     EEG-EEG soft-positive contrast (jm, 2026-11-10). Batch = P anchors + for each anchor one window of the
            SAME subject & image (other repetition) + one window of the same image from ANOTHER subject (3P rows; the main
            EEG->image multi-positive InfoNCE runs on all rows). Added loss lam * soft-label InfoNCE between the rows'
            L2-normalised predictions (temperature tau): target weight 1 for same subject & image, w for other subject &
            same image (w = 0: those pairs are left out of the denominator, i.e. neutral), 0 otherwise.
            hp: lam (0.1), w (0.3; may be > 1), ws (1 = weight of same subject & image; 0 = neutral, i.e. cross-subject-only
            positives), tau (0.1), P (512). lam = 0 is the sampler-only control.
            rep (0): + rep * [mean cos(same subject, different image) - mean cos(other subject, different image)] on the
            normalised predictions, i.e. push a subject's embeddings of different images apart (subject offset).
  softimg   EEG->image soft labels from image-image similarity (jm, 2026-11-10): per-window loss
            (1 - alpha) * multi-positive InfoNCE + alpha * CE(q, softmax(logits)), q = softmax over the batch targets of
            cos(t_i - mu, t_j - mu) / stau (mu = mean training target). hp: alpha (0.3), stau (0.1).
  mseaux    + lam * |(p - batch mean p) - (t - mu)|^2 / E per window (jm, 2026-11-10): regression on the image-specific
            (mean-removed) part of the target; E = mean energy of the centred training targets, so the term starts at 1.
            hp: lam (0.1), only (0; 1 = MSE alone, no InfoNCE).
offset hp bfix: fixed beta (1 = full template swap) instead of U(0, bmax).

v2 additions (dg_train_v2.py; everything above unchanged):
  vsubj     virtual subjects: a FIXED finite set of V random lead-field-like channel mixings per training subject,
            M_{s,v} = diag(exp(gam*N)) (I + sig*N/sqrt(C)); each window is routed through one of its subject's V clones
            (identity with prob p0). Unlike recolor (continuous per-sample mixing -> invariance) this multiplies the number
            of identifiable subjects (16 -> 16*V) so the net learns to identify-and-compensate more 'heads';
            hp: V (4), sig (0.3), gam (0.2), p0 (0.2), tta (0: at test average net over the identity + tta fixed mixings)
  nullproj  subject-bias null space: per-training-subject mean prediction over train windows -> centred -> top-k left
            singular vectors U; test = (I - U U^T) applied to predictions AND gallery (fixed linear map, stateless).
            hp: k (8), train (0 | 1 = also train with projected InfoNCE from epoch 1, U re-estimated every epoch, so the
            net learns to dump subject-specific variation into the k 'free' directions). Writes diagnostics:
            final_noproj (same weights, no projection), NN_oracle (oracle per-subject centring), capt (fraction of the
            NEW subjects' bias energy inside span(U)).
  pwea      per-window shrinkage Euclidean alignment (stateless): each window is whitened by
            R = (n0 * R0 + C_x) / (n0 + 1), R0 = mean training-window covariance, C_x = the window's own covariance; hp: n0
  mlaux     auxiliary InfoNCE heads (Linear from the trunk features, training only) on DINOv2-giant intermediate layers
            10/20/30/40 of the training images, z-scored over the training images; hp: kind = cls|mean, mlw (1.0)
  psched    (hp, with eecon) batch-size curriculum: eecon anchors per step by equal epoch stages, e.g. psched=128-256-512-1024;
            steps per epoch = n // (2 P) so every epoch sees the same number of anchors (control P=512 -> n // 1024)
  mmd       multi-kernel (RBF) MMD between each training subject's L2-normalised predictions and the rest of the batch
            (SVTL/SAMGA-style source-subject distribution matching); hp: lam (0.3), annealed in over the first 20 % of steps
  sfuse     training-only aux head on a LEARNED softmax fusion of DINOv2 intermediate-layer targets (10/20/30/40, kind=cls|mean,
            z-scored) [SAMGA-style target fusion as auxiliary signal only; retrieval stays in the official space]; hp: mlw (0.5)
  sres      training-only per-subject residual added to the trunk features before the heads, with subject dropout p (0.5);
            at test time the residual is zero (SAMGA subject residual + dropout)
  EEG augmentation (any method): --hp a_<name>=<value> keys, see eeg_aug.py (a_shift, a_chdrop, a_scale, a_noise, a_tmask,
            a_segmix, a_ftsur, a_bstop, a_rot, a_chgain, a_sym, a_pink, a_drift); without a_ keys the recipe's apply_aug is used.
  image views (any method): --hp views=<v1.v2..>,vmode=A|B|C[,vp=0.5][,vw=0.5]: training targets from AUGMENTED training images
            (imgv_<view>.npy = DINOv2-g L26 token mean of the blurred / low-res / grey ... image, img_views.py). A: the view
            replaces the target; B: each sample uses the original target with prob vp, else a random view; C: training-only
            aux head per view (InfoNCE, weight vw). The test gallery is always the official (un-augmented) target.
  evaltta=1 (any method): also score with time-shift test-time augmentation (mean prediction over shifts {-1,0,1}, {-2..2},
            {-4,-2,0,2,4} samples; stateless) -> result keys final_tta1 / final_tta2 / final_tta4.
  zca       fixed ZCA input whitening for cogcap (same as nicega's innorm; 50k train windows), a stateless input map.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cogcap_copy as cc  # noqa: E402
import nicega_copy as ng  # noqa: E402
import srt_track1 as srt  # noqa: E402
import fm_track1 as fm  # noqa: E402
import eeg_aug  # noqa: E402
import nb_track1 as nb  # noqa: E402
import sr_lib  # noqa: E402

ROUNDS = {"a1": [6, 9, 14, 20], "a2": [5, 11, 17, 18], "a3": [3, 10, 13, 19], "a4": [2, 8, 15, 16], "a5": [1, 4, 7, 12], "all": []}   # all = final model: every public subject trains, nothing held out
NTR_IMG = 16540

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--backbone", default="cogcap", choices=["cogcap", "nicega", "srt", "reve", "cbramod"] + list(nb.KINDS))
ap.add_argument("--method", default="base")
ap.add_argument("--hp", default="")
ap.add_argument("--round", default="a1")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--out", default=str(HERE / "results"))
ap.add_argument("--tag", default="")
ap.add_argument("--extra", default="", help="things2 = add the THINGS-EEG2 train+val subjects (32 matching channels)")
ap.add_argument("--save_preds", type=int, default=0, help="1 = save the new subjects' raw test predictions (final weights, fp16)")
ap.add_argument("--smoke", type=int, default=0, help="debug: steps per epoch")
ap.add_argument("--holdout", type=int, default=0, help="sealed-sim protocol: N training concepts (10 images each, fixed seed 2026) are removed from training and become unseen-image queries of the new subjects (natural ~4 repetitions); results -> results_ho/")
ap.add_argument("--bs", type=int, default=1024, help="batch size (1024 = the recipe; smaller only for smoke tests)")
ap.add_argument("--save_model", default="", help="folder: save the final weights + channel names + reference predictions of fixed test windows (for the submission equivalence check)")
a = ap.parse_args()
HP = {k: float(v) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v for k, v in
      (kv.split("=") for kv in a.hp.split(",") if kv)}
METHODS = set(a.method.split("+"))
name = f"{a.backbone}{'+' + a.extra if a.extra else ''}__{a.method}{'__' + a.hp.replace('=', '').replace(',', '_') if a.hp else ''}{a.tag}__{a.round}_s{a.seed}"
if a.holdout and a.out == str(HERE / "results"): a.out = str(HERE / "results_ho")
PRED_DIR = Path(a.out).parent / ("preds_ho" if a.holdout else "preds")
Path(a.out).mkdir(parents=True, exist_ok=True)
out_json = Path(a.out) / f"{name}.json"
if out_json.exists():
    print("exists:", out_json); sys.exit(0)
dev = torch.device("cuda")
torch.manual_seed(a.seed); np.random.seed(a.seed)
rng = np.random.RandomState(a.seed)
t0 = time.time()


def log(m):
    print(f"[{name} {time.time() - t0:6.0f}s] {m}", flush=True)


def hp(k, d):
    return HP.get(k, d)


# ------------------------------------------------------------------ data
D = Path(a.data)
mtr = pd.concat([pd.read_csv(D / "meta_train.csv", usecols=["subject", "img"]), pd.read_csv(D / "meta_val.csv", usecols=["subject", "img"])], ignore_index=True)
mte = pd.read_csv(D / "meta_test.csv", usecols=["subject", "img"])
s_tr = mtr.subject.str.split("/").str[-1].astype(int).values; s_te = mte.subject.str.split("/").str[-1].astype(int).values
test_subj = ROUNDS[a.round]; train_subj = [s for s in range(1, 21) if s not in test_subj]
if hp("nsub", 0): train_subj = sorted(int(s) for s in np.random.RandomState(2026).permutation(train_subj)[:int(hp("nsub", 0))])   # subject-count curve: fixed random subset of the training subjects
xa, xb_ = np.load(D / "X_train.npy", mmap_mode="r"), np.load(D / "X_val.npy", mmap_mode="r")
HO_IMG = np.zeros(0, np.int64)                                                 # held-out training images (sealed-sim protocol)
if a.holdout:
    assert (D / "gallery_extra.npy").exists(), "sealed-sim protocol needs gallery_extra.npy (things_gallery.py) in the data dir"
    HO_IMG = np.flatnonzero(np.isin(np.load(D / "img_concept.npy"), np.random.RandomState(2026).permutation(1654)[:a.holdout]))
rows = np.flatnonzero(np.isin(s_tr, train_subj) & ~np.isin(mtr.img.values, HO_IMG))
ra, rb = rows[rows < len(xa)], rows[rows >= len(xa)] - len(xa)
X = torch.from_numpy(np.concatenate([np.asarray(xa[ra]), np.asarray(xb_[rb])]))          # fp16 CPU
subj = s_tr[rows]; img = mtr.img.values[rows]
n, C_, T_ = X.shape
tg_all = torch.from_numpy(np.load(D / "targets_dinov2.npy")).float()
uimg, yi = np.unique(img, return_inverse=True); yi = yi.reshape(-1)
tg = tg_all[uimg].to(dev); y_t = torch.from_numpy(yi).to(dev)
DOMS = list(train_subj)
N_AJ = n                                                                       # rows [0, N_AJ) = Alljoined, [N_AJ, n) = THINGS-EEG2
if a.extra == "things2":                                                       # extra subjects 101..110 (other lab/device); dg_train_t2.py options (jm, 2026-11-15):
    #   t2lag=k     delay the THINGS-EEG2 windows by k samples (t2_diag.py: image-specific responses match Alljoined best at +5..6 samples)
    #   t2map=full|reref   apply the fitted device map things2_map_<round>.npz (t2_align.py; fitted without the round's test subjects / held-out images)
    #   t2car=1     common average reference of the THINGS-EEG2 windows only (use hp car=1 to re-reference BOTH datasets and the test input)
    #   t2scale=1   per-channel amplitude match to the Alljoined training windows (after lag / map / car)
    #   t2avg=1     repetition-averaged THINGS-EEG2 windows (one per subject and image)
    #   t2only=1    train on THINGS-EEG2 only (device-transfer test); t2evalall=1 (default) then scores all 20 Alljoined subjects in one run
    #   t2f=f       batch = B Alljoined windows + B f / (1 - f) THINGS-EEG2 windows (an epoch = one pass over Alljoined); default = proportional mixing
    #   t2pair=1    (with t2f) the THINGS-EEG2 rows show the SAME images as the first Alljoined rows of the batch; t2ee=lam adds lam * EEG-EEG contrast across subjects (same image)
    #   t2pre=E     the first E epochs train on THINGS-EEG2 only (t2premix=1: on both), then optimiser and OneCycle restart on Alljoined only (lr = ftlr, default lr)
    #   t2ad=1      learnable 32x32 spatial map + per-channel offset on the THINGS-EEG2 rows (identity init; trained with the model)
    me = np.load(D / "things2_meta.npz"); ke_ = ~np.isin(me["img"], HO_IMG)
    Xe = torch.from_numpy(np.load(D / "things2_X32.npy")[ke_]); se_, ie_ = me["subject"][ke_], me["img"][ke_]
    assert not np.isin(ie_, HO_IMG).any() and len(Xe) == len(se_)
    lag_ = int(hp("t2lag", 0)); W_ = None; ar_ = torch.arange(T_)
    if "t2map" in HP:
        mz_ = np.load(D / f"things2_map_{a.round}.npz"); W_ = torch.from_numpy(mz_["W_" + str(HP["t2map"])]).float(); lag_ = int(mz_["lag"]) if "t2lag" not in HP else lag_
    if lag_ or W_ is not None or hp("t2car", 0):
        for i_ in range(0, len(Xe), 50000):
            x_ = Xe[i_:i_ + 50000].float()
            if lag_: x_ = x_[:, :, (ar_ - lag_).clamp(0, T_ - 1)]
            if hp("t2car", 0): x_ = x_ - x_.mean(1, keepdim=True)
            if W_ is not None: x_ = torch.einsum("cd,ndt->nct", W_, x_)
            Xe[i_:i_ + 50000] = x_.half()
    if hp("t2avg", 0):
        ku_, ki_ = np.unique(se_.astype(np.int64) * 20000 + ie_, return_inverse=True); ki_ = torch.from_numpy(ki_.reshape(-1))
        Sm_ = torch.zeros(len(ku_), C_, T_).index_add_(0, ki_, Xe.float()); Sm_ /= torch.zeros(len(ku_)).index_add_(0, ki_, torch.ones(len(ki_)))[:, None, None]
        Xe = Sm_.half(); se_, ie_ = (ku_ // 20000).astype(se_.dtype), (ku_ % 20000).astype(ie_.dtype); del Sm_
    if hp("t2scale", 0):
        ra_ = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:20000]; re_ = torch.randperm(len(Xe), generator=torch.Generator().manual_seed(0))[:20000]
        xa_ = X[ra_].float(); xe_ = Xe[re_].float()
        if hp("car", 0): xa_ = xa_ - xa_.mean(1, keepdim=True); xe_ = xe_ - xe_.mean(1, keepdim=True)
        rt_ = (xa_.std(dim=(0, 2)) / xe_.std(dim=(0, 2)).clamp(min=1e-6)) ** hp("t2scale", 1.0)
        for i_ in range(0, len(Xe), 50000): Xe[i_:i_ + 50000] = (Xe[i_:i_ + 50000].float() * rt_[None, :, None]).clamp(-20, 20).half()
        print("things2 per-channel gain: min %.2f median %.2f max %.2f" % (float(rt_.min()), float(rt_.median()), float(rt_.max())), flush=True)
    print(f"things2: {len(Xe)} windows after removing the held-out images | lag {lag_} | map {HP.get('t2map', '-')} | std {float(Xe[:20000].float().std()):.3f} (alljoined {float(X[:20000].float().std()):.3f})", flush=True)
    if hp("t2only", 0):
        X = Xe; subj = se_.copy(); img = ie_.copy(); DOMS = sorted(np.unique(se_).tolist()); N_AJ = 0
        if hp("t2evalall", 1): test_subj, train_subj = list(range(1, 21)), [1, 2]   # the model never saw Alljoined: score U / S / T on all 20 Alljoined subjects ('V' and 'SN' = subjects 1, 2 only, placeholders)
    else:
        X = torch.cat([X, Xe]); subj = np.concatenate([subj, se_]); img = np.concatenate([img, ie_]); DOMS += sorted(np.unique(se_).tolist())
    del Xe
    n = len(X)
    uimg, yi = np.unique(img, return_inverse=True); yi = yi.reshape(-1)
    tg = tg_all[uimg].to(dev); y_t = torch.from_numpy(yi).to(dev)
PW = None
if "pw" in HP and not a.extra:                                                 # protocol-aware trial weights: the first / last image of an RSVP sequence and the image right after a removed marker (oddball, gap) decode worse (diag_protocol.py) -> loss weight pw (0 = not used as a query)
    mp = pd.concat([pd.read_csv(D / "meta_train.csv", usecols=["subject", "record", "onset"]), pd.read_csv(D / "meta_val.csv", usecols=["subject", "record", "onset"])], ignore_index=True)
    mp["row"] = np.arange(len(mp)); mp = mp.sort_values(["subject", "record", "onset"]); g_ = mp.groupby(["subject", "record"], sort=False).onset
    dp_, dn_ = g_.diff(), -g_.diff(-1); bad_ = (dp_.isna() | (dp_ >= 0.3) | dn_.isna() | (dn_ >= 1.5)).values
    w_ = np.ones(len(mp), np.float32); w_[mp.row.values[bad_]] = hp("pw", 0.0); PW = torch.from_numpy(w_[rows]).to(dev)
    print(f"protocol weights: {float((PW != 1).float().mean()) * 100:.1f} % of the training windows get weight {hp('pw', 0.0)}", flush=True)
T_MU = tg.mean(0, keepdim=True)
CMASK = torch.from_numpy(np.load(D / "img_concept.npy")[uimg].astype(np.int64)).to(dev) if hp("cmask", 0) and not a.extra else None
if METHODS & {"mlaux", "sfuse"}:                                                # DINOv2-giant layers 10/20/30/40, training images only
    TA = torch.from_numpy(np.asarray(np.load(D / f"dino_aux_{hp('kind', 'cls')}.npy", mmap_mode="r")[:, uimg], dtype=np.float32))
    TA = ((TA - TA.mean(1, keepdim=True)) / TA.std(1, keepdim=True).clamp(min=1e-6)).to(dev)
TC_E = ((tg - T_MU) ** 2).sum(1).mean()
VT, VMODE = None, str(hp("vmode", "B"))
if "views" in HP:                                                              # augmented-image targets of the training images
    assert not a.extra and int(uimg.max()) < NTR_IMG
    VT = torch.stack([torch.from_numpy(np.load(D / f"imgv_{v}.npy", mmap_mode="r")[uimg].astype(np.float32)) for v in str(HP["views"]).split(".")]).to(dev)
sidx = {s: i for i, s in enumerate(DOMS)}; sb_all = torch.from_numpy(np.array([sidx[s] for s in subj])).to(dev)
Xte = np.load(D / "X_test.npy", mmap_mode="r")
log(f"train subjects {train_subj} + extra {DOMS[len(train_subj):]} -> {n} windows; methods {sorted(METHODS)} hp {HP}")
log("windows per training subject: " + " ".join(f"{s_}:{int((subj == s_).sum())}" for s_ in DOMS) + f" | training images {len(uimg)}")


def groups(keys):
    """sorted order, start and count of each group of `keys` (torch long)."""
    k = torch.from_numpy(keys)
    _, inv, cnt = torch.unique(k, return_inverse=True, return_counts=True)
    return inv, torch.argsort(inv), torch.cumsum(cnt, 0) - cnt, cnt


# (subject, image) groups for repetition averaging; image groups for xsubj
g_si = groups(subj.astype(np.int64) * 20000 + img)
g_im = groups(img.astype(np.int64)) if METHODS & {"xsubj", "eecon"} else None
subj_t = torch.from_numpy(subj.astype(np.int64))


def eecon_batch(anc):
    """anchors + same-subject/same-image partner + other-subject/same-image partner (falls back to the anchor)."""
    ar = torch.arange(len(anc))
    c1 = draw(g_si, anc, 4); ok1 = c1 != anc[:, None]
    p1 = torch.where(ok1.any(1), c1[ar, ok1.float().argmax(1)], anc)
    c2 = draw(g_im, anc, 8); ok2 = subj_t[c2] != subj_t[anc][:, None]
    p2 = torch.where(ok2.any(1), c2[ar, ok2.float().argmax(1)], p1)
    return torch.cat([anc, p1, p2])


def ee_loss(pr, ib, sb, w, tau, ws=1.0):
    z = F.normalize(pr, dim=-1); S = z @ z.T / tau
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    si = ib[:, None] == ib[None, :]; ss = sb[:, None] == sb[None, :]
    W = ws * (si & ss & ~eye).float() + w * (si & ~ss).float()
    S = S.masked_fill(eye | (si & (W == 0)), float("-inf"))                     # self and zero-weight same-image pairs: neutral
    rows = W.sum(1) > 0
    q = W[rows] / W[rows].sum(1, keepdim=True)
    logp = S[rows].log_softmax(1)
    return -(q * logp.masked_fill(~torch.isfinite(logp), 0.0)).sum(1).mean()


def rep_pen(pr, ib, sb):
    """mean cos of same-subject different-image pairs minus that of other-subject different-image pairs."""
    z = F.normalize(pr, dim=-1); C = z @ z.T
    si = ib[:, None] == ib[None, :]; ss = sb[:, None] == sb[None, :]
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    m1, m2 = ss & ~si & ~eye, ~ss & ~si
    return C[m1].mean() - C[m2].mean() if m1.any() and m2.any() else torch.zeros((), device=z.device)


def soft_vec(pr, tgb, scale, stau):
    tn = F.normalize(tgb - T_MU, dim=-1); q = torch.softmax(tn @ tn.T / stau, dim=1)
    lg = F.normalize(pr, dim=-1) @ F.normalize(tgb, dim=-1).T * scale.exp().clamp(max=100)
    return -(q * torch.log_softmax(lg, dim=1)).sum(1)


def draw(g, idx, K):
    inv, order, start, cnt = g
    gi = inv[idx]
    return order[start[gi][:, None] + (torch.rand(len(idx), K) * cnt[gi][:, None]).long()]


# subject statistics for recolor / offset (from 4,000 random windows per subject)
if METHODS & {"recolor", "offset"}:
    M_rec, mean_erp = [], []
    for s in DOMS:
        r = np.flatnonzero(subj == s); r = rng.choice(r, min(4000, len(r)), replace=False)
        xs = X[torch.from_numpy(r)].double()
        mean_erp.append(xs.mean(0))
        xc = xs - xs.mean(-1, keepdim=True)
        Cm = torch.einsum("bct,bdt->cd", xc, xc) / (xc.shape[0] * xc.shape[2])
        lam, U = torch.linalg.eigh(Cm); lam = lam.clamp(min=1e-3 * lam.mean())
        M_rec.append((U @ torch.diag(lam.sqrt()) @ U.T, U @ torch.diag(lam.rsqrt()) @ U.T))
    mean_erp = torch.stack(mean_erp).float().to(dev)                                # (16, C, T)
    SQ = torch.stack([m[0] for m in M_rec]).float().to(dev); ISQ = torch.stack([m[1] for m in M_rec]).float().to(dev)


if "vsubj" in METHODS:                                                          # fixed virtual-subject mixings
    V = int(hp("V", 4)); gen = torch.Generator().manual_seed(a.seed + 1234)
    Gm = torch.randn(len(DOMS), V, C_, C_, generator=gen) * hp("sig", 0.3) / math.sqrt(C_)
    gain = torch.exp(torch.randn(len(DOMS), V, C_, 1, generator=gen) * hp("gam", 0.2))
    VM = (gain * (torch.eye(C_)[None, None] + Gm)).to(dev)                     # (S, V, C, C)
    VM_tta = VM.reshape(-1, C_, C_)[torch.randperm(len(DOMS) * V, generator=gen)[: int(hp("tta", 0))]]


def input_dg(xb, sb, idx):
    B = len(xb)
    if "vsubj" in METHODS:
        v = torch.randint(0, VM.shape[1], (B,), device=dev)
        M = VM[sb, v]; keep = (torch.rand(B, device=dev) < hp("p0", 0.2))[:, None, None]
        xb = torch.bmm(torch.where(keep, torch.eye(C_, device=dev)[None], M), xb)
    if "xsubj" in METHODS:
        K = int(hp("K", 4)); p = hp("p", 0.5)
        mem = draw(g_im, idx.cpu(), K)                                          # same image, any training subject
        k = torch.randint(2, K + 1, (B, 1)); k[torch.rand(B) > p] = 1
        w = (torch.arange(K)[None, :] < k).float(); mem[:, 0] = idx.cpu()
        xs = X[mem.reshape(-1)].reshape(B, K, C_, T_).to(dev).float()
        xa = (xs * w.to(dev)[:, :, None, None]).sum(1) / k.to(dev)[:, :, None]
        if hp("keep", 0):                                                       # keep the incoming (e.g. repavg) input
            xb = torch.where((k > 1).to(dev)[:, :, None], xa, xb)               # for the windows not selected
        else:
            xb = xa
    if "recolor" in METHODS:
        p, amax = hp("p", 0.5), hp("amax", 1.0)
        t = (sb + torch.randint(1, len(DOMS), (B,), device=dev)) % len(DOMS)
        M = SQ[t] @ ISQ[sb]                                                     # (B, C, C)
        al = (torch.rand(B, device=dev) * amax * (torch.rand(B, device=dev) < p).float())[:, None, None]
        Mb = (1 - al) * torch.eye(C_, device=dev) + al * M
        xb = torch.bmm(Mb, xb)
    if "offset" in METHODS:
        p, bmax = hp("p", 0.5), hp("bmax", 2.0)
        t = (sb + torch.randint(1, len(DOMS), (B,), device=dev)) % len(DOMS)
        mag = torch.full((B,), hp("bfix", 0.0), device=dev) if "bfix" in HP else torch.rand(B, device=dev) * bmax
        be = (mag * (torch.rand(B, device=dev) < p).float())[:, None, None]
        xb = xb + be * (mean_erp[t] - mean_erp[sb])
    return xb


# ------------------------------------------------------------------ model
if a.backbone == "cogcap":
    net = cc.CogCapNet(C_, T_, 1536).to(dev); fmod = net.trunk.enc.tsconv
    repavg, lr = 0, hp("lr", 3e-4)
    if hp("notf", 0): net.trunk.notf = True                                     # notf=1: CogCap without positional encoding + transformer layer
elif a.backbone in ("reve", "cbramod"):
    CH = json.loads((D / "info.json").read_text())["ch_names"]
    net = fm.FMNet(a.backbone, CH, T_, 1536, scale=hp("scale", 0.22), frozen=bool(hp("frozen", 0))).to(dev); fmod = None
    repavg, lr = 0, hp("lr", 3e-4)
elif a.backbone in nb.KINDS:                                                    # new backbones (nb_track1.py)
    CH = json.loads((D / "info.json").read_text())["ch_names"]
    net = nb.Net(a.backbone, CH, T_, 1536, hp=HP).to(dev); fmod = None
    repavg, lr = 0, hp("lr", 3e-4)
elif a.backbone == "srt":                                                       # SRT (srt_track1.py); hp gate=full|lite
    CH = json.loads((D / "info.json").read_text())["ch_names"]
    net = srt.SRTNet(CH, T_, 1536, gate=hp("gate", "full")).to(dev); fmod = None
    repavg, lr = 0, hp("lr", 3e-4)
else:
    net = ng.NiceNet(C_, T_, 1536, "nice_ga", "zca").to(dev); fmod = net.trunk.enc.tsconv
    repavg, lr = 4, 3e-4
    with torch.no_grad():                                                       # fixed ZCA from 50k training windows
        sub = X[torch.randperm(n)[:50000]].to(dev).float(); sub = sub - sub.mean(-1, keepdim=True)
        Cm = torch.einsum("bct,bdt->cd", sub, sub) / (sub.shape[0] * sub.shape[2])
        net.innorm.W.copy_(ng.InNorm._inv_sqrt(Cm)); del sub

repavg = int(hp("repavg", repavg))                                             # hp override (e.g. repavg=4 for cogcap)
PEERS = []                                                                     # co-distillation (hp peer=srt or peer=srt+reve): peers train jointly on the same batches, every net also learns from the others' similarity distributions
for pk_ in [p_ for p_ in str(hp("peer", "")).split("+") if p_]:
    CHp = json.loads((D / "info.json").read_text())["ch_names"]
    pn_ = (srt.SRTNet(CHp, T_, 1536, gate="full") if pk_ == "srt" else cc.CogCapNet(C_, T_, 1536) if pk_ == "cogcap"
           else fm.FMNet(pk_, CHp, T_, 1536, scale=0.22) if pk_ in ("reve", "cbramod") else nb.Net(pk_, CHp, T_, 1536, hp=HP))
    PEERS.append((pk_, pn_.to(dev)))
PRE = lambda x: x                                                              # noqa: E731  stateless input map
if hp("car", 0):                                                               # common average reference (reference-invariant input)
    PRE = lambda x: x - x.mean(1, keepdim=True)                                 # noqa: E731
if "zca" in METHODS and a.backbone == "cogcap":
    with torch.no_grad():                                                       # covariance on CPU (chunked)
        rz = torch.randperm(n)[:50000]; Cz = torch.zeros(C_, C_, dtype=torch.float64)
        for i in range(0, len(rz), 5000):
            sub = X[rz[i:i + 5000]].double(); sub = sub - sub.mean(-1, keepdim=True)
            Cz += torch.einsum("bct,bdt->cd", sub, sub)
        W_zca = ng.InNorm._inv_sqrt(Cz / (len(rz) * T_)).float().to(dev); del sub
    PRE = lambda x: torch.einsum("cd,bdt->bct", W_zca, x)                       # noqa: E731
if "pwea" in METHODS:                                                           # per-window shrinkage EA (stateless input map)
    with torch.no_grad():
        rz = torch.randperm(n)[:50000]; Cz = torch.zeros(C_, C_, dtype=torch.float64)
        for i in range(0, len(rz), 5000):
            sub = X[rz[i:i + 5000]].double(); sub = sub - sub.mean(-1, keepdim=True)
            Cz += torch.einsum("bct,bdt->cd", sub, sub)
        R0_ea = (Cz / (len(rz) * T_)).float().to(dev); del sub
    N0_EA = float(hp("n0", 8.0))

    def PRE(x):                                                                 # noqa: F811
        xc = x - x.mean(-1, keepdim=True)
        R = (N0_EA * R0_ea + torch.einsum("bct,bdt->bcd", xc, xc) / x.shape[-1]) / (N0_EA + 1)
        w, V = torch.linalg.eigh(R)
        w = w.clamp(min=1e-6 * w.amax(-1, keepdim=True))
        return torch.einsum("bcd,bdt->bct", (V * w.rsqrt()[:, None, :]) @ V.transpose(1, 2), x)
if any(k_ in HP for k_ in ("rebase", "lp", "t0", "t1")):                           # stateless per-epoch input maps suggested by the recording protocol
    _P0 = PRE; _tt = torch.arange(T_, device=dev) / 120.0 - 0.2                 #   window = -0.2 .. +0.8 s around image onset
    _keep = ((_tt >= hp("t0", -1.0) - 1e-6) & (_tt <= hp("t1", 9.0) + 1e-6)).float()
    _lpm = (torch.arange(T_ // 2 + 1, device=dev) * (120.0 / T_) <= hp("lp", 1e9)).float()

    def PRE(x):                                                                 # noqa: F811
        x = _P0(x)
        if hp("rebase", 0): x = x - x.mean(-1, keepdim=True)                    # rebase=1: whole-epoch mean instead of the pre-stimulus baseline (which holds the previous image's response)
        if "lp" in HP: x = torch.fft.irfft(torch.fft.rfft(x, dim=-1) * _lpm, n=T_, dim=-1)   # lp=45: the headset passes 0.2-45 Hz only
        return x * _keep                                                        # t0 / t1 (s): samples outside are zeroed (neighbouring images' responses)
PROJ = {"P": None, "U": None}                                                  # nullproj state (training / evaluation)


TTA_SH = {"s": None}                                                           # time-shift TTA (evaltta)


@torch.no_grad()
def fwd(x, tta=False):
    """raw model output of a float window batch on dev, with the stateless test-time maps (zca, vsubj tta)."""
    if tta and "vsubj" in METHODS and len(VM_tta):
        o = net(PRE(x))
        for M in VM_tta:
            o = o + net(PRE(torch.einsum("cd,bdt->bct", M, x)))
        return o / (len(VM_tta) + 1)
    if TTA_SH["s"]:
        T__ = x.shape[2]; ar = torch.arange(T__, device=x.device)
        return sum(net(PRE(x[:, :, (ar - s_).clamp(0, T__ - 1)])) for s_ in TTA_SH["s"]) / len(TTA_SH["s"])
    return net(PRE(x))


@torch.no_grad()
def make_proj(k, per=1500):
    """(I - U U^T, U): U = top-k left singular vectors of the centred per-training-subject mean predictions (train windows)."""
    was = net.training; net.eval(); r_ = np.random.RandomState(a.seed + 7); mus = []
    for s in DOMS:
        r = r_.choice(np.flatnonzero(subj == s), per, replace=False)
        mus.append(torch.cat([fwd(X[torch.from_numpy(r[i:i + 512])].to(dev).float()) for i in range(0, per, 512)]).mean(0))
    net.train(was)
    Dm = torch.stack(mus); Dm = Dm - Dm.mean(0, keepdim=True)
    U = torch.linalg.svd(Dm.T, full_matrices=False)[0][:, :k]                   # (1536, k)
    return torch.eye(U.shape[0], device=dev) - U @ U.T, U


# feature-statistics hooks (training only); 'early' = after the temporal conv block (B, 40, C, T'), 'late' = after the
# spatial conv block (B, 40, 1, T')
CUR_SB = {"sb": None, "off": False}
if METHODS & {"mixstyle", "dsu"}:
    layer = hp("layer", "early"); target = fmod[3] if layer == "early" else fmod[6]

    def stat_hook(mod, inp, out):
        if not net.training or CUR_SB["off"] or torch.rand(1).item() > hp("p", 0.5):
            return out
        mu = out.mean(-1, keepdim=True); sig = (out.var(-1, keepdim=True) + 1e-6).sqrt()
        z = (out - mu) / sig
        if "mixstyle" in METHODS:
            sb = CUR_SB["sb"]; B = out.shape[0]
            perm = torch.randperm(B, device=out.device)
            same = sb[perm] == sb                                               # re-draw partners of the same subject once
            perm[same] = torch.randperm(B, device=out.device)[: int(same.sum())]
            lam = torch.distributions.Beta(hp("a", 0.1), hp("a", 0.1)).sample((B, 1, 1, 1)).to(out.device)
            mu2 = lam * mu + (1 - lam) * mu[perm].detach(); sig2 = lam * sig + (1 - lam) * sig[perm].detach()
        else:                                                                    # DSU
            smu = mu.std(0, keepdim=True).detach(); ssig = sig.std(0, keepdim=True).detach()
            mu2 = mu + torch.randn_like(mu) * smu; sig2 = sig + torch.randn_like(sig) * ssig
        return z * sig2 + mu2
    target.register_forward_hook(stat_hook)


if "ddrop" in METHODS:
    disc = nn.Linear(40, len(DOMS)).to(dev); opt_d = torch.optim.Adam(disc.parameters(), 1e-3)

    def ddrop_hook(mod, inp, out):
        if not net.training or CUR_SB["off"]:
            return out
        with torch.enable_grad():
            fd = out.mean((2, 3)).detach().requires_grad_(True)
            ce = F.cross_entropy(disc(fd), CUR_SB["sb"]); opt_d.zero_grad(); ce.backward(); opt_d.step()
        CUR_SB["dacc"] = 0.0
        if torch.rand(1).item() > hp("p", 0.5):
            return out
        imp = fd.grad.abs().mean(0); k = max(1, int(hp("r", 0.2) * len(imp)))
        mask = torch.ones(len(imp), device=out.device); mask[imp.topk(k).indices] = 0
        return out * mask[None, :, None, None] * (len(imp) / (len(imp) - k))
    fmod[6].register_forward_hook(ddrop_hook)
if "sublayer" in METHODS:
    A_s = nn.Parameter(torch.eye(C_, device=dev).repeat(len(DOMS), 1, 1)); c_s = nn.Parameter(torch.zeros(len(DOMS), C_, 1, device=dev))


UNNORM = bool(hp("unnorm", 0))                                                 # unnorm=1: NeuralBench ClipLoss form -- prediction NOT normalised, no temperature (the output norm is a learned per-window scale = weight in the official raw-mean aggregation)
TGN = F.normalize(tg, dim=-1) if hp("allneg", 0) else None                      # allneg=1: candidates = ALL training images instead of the batch
TCN = F.normalize(tg - T_MU, dim=-1) if hp("allneg", 0) and hp("nmask", 0) > 0 else None   # nmask=0.4: other images whose centred-target cosine with the positive exceeds it are dropped from the denominator


def info_nce_vec(pred, target, ib, scale, bank=False):
    p_ = pred / hp("utau", 1.0) if UNNORM else F.normalize(pred, dim=-1) * scale.exp().clamp(max=100)   # utau: temperature of the un-normalised form (norm stays free = confidence)
    if bank and TGN is not None:                                                # main loss only: cross-entropy over all training images
        logits = p_ @ TGN.T
        if TCN is not None:
            nb = (TCN[ib] @ TCN.T) > hp("nmask", 0); nb[torch.arange(len(ib), device=ib.device), ib] = False
            logits = logits.masked_fill(nb, float("-inf"))
        return F.cross_entropy(logits, ib, reduction="none")
    logits = p_ @ F.normalize(target, dim=-1).T
    pos = ib[:, None] == ib[None, :]
    if CMASK is not None:                                                       # cmask=1: other images of the same concept are not negatives
        logits = logits.masked_fill((CMASK[ib][:, None] == CMASK[ib][None, :]) & ~pos, float("-inf"))
    return torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~pos, float("-inf")), 1)


def subject_risks(lv, sb):
    S = len(DOMS)
    tot = torch.zeros(S, device=dev).index_add_(0, sb, lv); cnt = torch.zeros(S, device=dev).index_add_(0, sb, torch.ones_like(lv))
    m = cnt > 0
    return tot[m] / cnt[m], m


def mmd_pen(z, sb, sigmas=(0.05, 0.1, 0.2, 0.5)):
    """multi-kernel RBF MMD^2 (one subject vs the rest of the batch), averaged over the subjects present; z = L2-normalised preds."""
    D = torch.cdist(z, z) ** 2
    K = sum(torch.exp(-D / (2 * s_ * s_)) for s_ in sigmas) / len(sigmas)
    out = []
    for s_ in torch.unique(sb):
        m = sb == s_
        if m.sum() < 8 or (~m).sum() < 8:
            continue
        out.append(K[m][:, m].mean() + K[~m][:, ~m].mean() - 2 * K[m][:, ~m].mean())
    return torch.stack(out).mean() if out else torch.zeros((), device=z.device)


def coral_pen(f, sb):
    pens, stats = [], []
    for s in torch.unique(sb):
        fs = f[sb == s]
        if len(fs) < 4:
            continue
        mu = fs.mean(0, keepdim=True); c = (fs - mu).T @ (fs - mu) / (len(fs) - 1)
        stats.append((mu, c))
    for i in range(len(stats)):
        for j in range(i + 1, len(stats)):
            pens.append((stats[i][0] - stats[j][0]).pow(2).mean() + (stats[i][1] - stats[j][1]).pow(2).mean())
    return torch.stack(pens).mean() if pens else torch.zeros((), device=dev)


# ------------------------------------------------------------------ training
B = a.bs
PS = [int(float(v)) for v in str(hp("psched", "")).split("-") if v] if "psched" in HP else None


def P_of(ep):                                                                   # eecon anchors per step in epoch ep
    return PS[min(ep * len(PS) // a.epochs, len(PS) - 1)] if PS else int(hp("P", 512))


T2F, T2PRE = hp("t2f", 0.0), int(hp("t2pre", 0))
BX = int(round(B * T2F / (1 - T2F))) if T2F else 0                              # extra THINGS-EEG2 rows per step
g_t2im = groups(img[N_AJ:].astype(np.int64)) if (hp("t2pair", 0) and T2F) else None
if g_t2im is not None:                                                           # image id -> one THINGS-EEG2 row (relative); every Alljoined training image is also in THINGS-EEG2
    T2REP = torch.full((int(img.max()) + 1,), -1, dtype=torch.long); T2REP[torch.from_numpy(img[N_AJ:].astype(np.int64))] = torch.arange(n - N_AJ)
    assert (T2REP[torch.from_numpy(np.unique(img[:N_AJ]).astype(np.int64))] >= 0).all()


def pool_of(ep):                                                                # row range the epoch's batches are drawn from
    if T2PRE: return ((0, n) if hp("t2premix", 0) else (N_AJ, n)) if ep < T2PRE else (0, N_AJ)
    return (0, N_AJ) if T2F else (0, n)


def spe_of(ep):
    lo_, hi_ = pool_of(ep)
    return a.smoke or ((hi_ - lo_) // (2 * P_of(ep)) if PS else (hi_ - lo_) // B)


total = sum(spe_of(e) for e in range(T2PRE, a.epochs)) if T2PRE else sum(spe_of(e) for e in range(a.epochs))
total_pre = sum(spe_of(e) for e in range(T2PRE))
A_T2 = nn.Parameter(torch.eye(C_, device=dev)) if hp("t2ad", 0) else None; c_T2 = nn.Parameter(torch.zeros(C_, 1, device=dev)) if hp("t2ad", 0) else None
AUX = nn.ModuleList([nn.Linear(net.main.in_features, TA.shape[-1]) for _ in range(len(TA))]).to(dev) if "mlaux" in METHODS else None
FUSE = nn.ModuleDict({"head": nn.Linear(net.main.in_features, TA.shape[-1])}).to(dev) if "sfuse" in METHODS else None
if FUSE is not None:
    FUSE.logits = nn.Parameter(torch.zeros(len(TA), device=dev))                 # learned layer-fusion weights (softmax)
SRES = nn.Embedding(len(DOMS), net.main.in_features).to(dev) if "sres" in METHODS else None
if SRES is not None:
    nn.init.zeros_(SRES.weight)
VAUX = nn.ModuleList([nn.Linear(net.main.in_features, VT.shape[-1]) for _ in range(len(VT))]).to(dev) if (VT is not None and VMODE == "C") else None
EXTRA = (list(FUSE.parameters()) if FUSE is not None else []) + (list(SRES.parameters()) if SRES is not None else []) + (list(VAUX.parameters()) if VAUX is not None else [])
AUGF = eeg_aug.Aug(HP, json.loads((D / "info.json").read_text())["ch_names"], T_, 120.0, dev, cc.AUG)
if hasattr(net, "param_groups"):
    groups_ = net.param_groups(lr, hp("lr_enc", 1e-4 if a.backbone == "steeg" else 5e-5))
    if AUX is not None:
        groups_[0]["params"] += list(AUX.parameters())
    groups_[0]["params"] += EXTRA
else:
    groups_ = [{"params": list(net.parameters()) + (list(AUX.parameters()) if AUX is not None else []) + EXTRA}]
for _, pn_ in PEERS:
    groups_ += pn_.param_groups(3e-4, hp("lr_enc", 1e-4)) if hasattr(pn_, "param_groups") else [{"params": list(pn_.parameters()), "lr": 3e-4}]
if "sublayer" in METHODS:
    groups_.append({"params": [A_s, c_s], "weight_decay": 0.0})
if A_T2 is not None:
    groups_.append({"params": [A_T2, c_T2], "weight_decay": 0.0})
opt = torch.optim.AdamW(groups_, lr=lr, weight_decay=hp("wd", 1e-2))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g.get("lr", lr) for g in groups_], total_steps=total_pre if T2PRE else total, pct_start=hp("pct", 0.05))
scale = torch.tensor(float(np.log(1 / hp("temp", 0.03))), device=dev)                # temp: InfoNCE temperature (recipe 0.03)
q = torch.ones(len(DOMS), device=dev) / len(DOMS)
swa, swa_n, swa_start = None, 0, (int(0.6 * total) if "swad" in METHODS else int(hp("swastart", 0.5) * total))
step = 0; hist = []; NRM = {"m": 0.0, "s": 0.0}                              # output norm (mean, sd over the batch) of the last logged step
net.train()
for _, pn_ in PEERS: pn_.train()
for ep in range(a.epochs):
    lo_p, hi_p = pool_of(ep); perm = lo_p + torch.randperm(hi_p - lo_p); te, tl, tp = time.time(), 0.0, 0.0
    if T2PRE and ep == T2PRE:                                                   # fine-tuning stage: fresh optimiser and schedule, Alljoined only
        fs_ = hp("ftlr", lr) / lr
        for g_ in groups_: g_.pop("initial_lr", None); g_.pop("max_lr", None); g_.pop("min_lr", None)
        opt = torch.optim.AdamW([{"params": g_["params"], "lr": g_.get("lr", lr) * fs_, **({"weight_decay": g_["weight_decay"]} if "weight_decay" in g_ else {})} for g_ in groups_], lr=lr * fs_, weight_decay=hp("wd", 1e-2))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g_["lr"] for g_ in opt.param_groups], total_steps=total, pct_start=hp("pct", 0.05)); step = 0
        log(f"fine-tuning stage: {a.epochs - T2PRE} epochs on Alljoined, peak lr x {fs_:g}")
    if "nullproj" in METHODS and hp("train", 0) and ep >= 1:
        PROJ["P"], _ = make_proj(int(hp("k", 8)))
    spe_e = spe_of(ep)
    for i in range(spe_e):
        if "eecon" in METHODS:
            Pa = P_of(ep); idx = eecon_batch(perm[i * Pa:(i + 1) * Pa])
        elif "agg" in METHODS:                                               # anchors x K same-(subject, image) windows
            Ka = int(hp("K", 3)); anc = perm[i * (B // Ka):(i + 1) * (B // Ka)]
            mem = draw(g_si, anc, Ka); mem[:, 0] = anc; idx = mem.reshape(-1)
        else:
            idx = perm[i * B:(i + 1) * B]
        if BX and not (T2PRE and ep < T2PRE):
            if g_t2im is not None:                                               # THINGS-EEG2 windows of the same images as the first Alljoined rows
                idx = torch.cat([idx, N_AJ + draw(g_t2im, T2REP[torch.from_numpy(img[idx[:BX].numpy()].astype(np.int64))], 1)[:, 0]])
            else:
                idx = torch.cat([idx, torch.randint(N_AJ, n, (BX,))])
        Bc = len(idx)
        if repavg > 1:
            k = torch.randint(1, repavg + 1, (Bc, 1)); mem = draw(g_si, idx, repavg); mem[:, 0] = idx
            w = (torch.arange(repavg)[None, :] < k).float()
            xb = ((X[mem.reshape(-1)].reshape(Bc, repavg, C_, T_).float() * w[:, :, None, None]).sum(1) / k[:, :, None]).to(dev)
        else:
            xb = X[idx].to(dev, non_blocking=True).float()
        idx_d = idx.to(dev); ib = y_t[idx_d]; sb = sb_all[idx_d]
        if METHODS & {"xsubj", "recolor", "offset", "vsubj"}:
            xb = input_dg(xb, sb, idx)
        if AUGF.custom:
            xpart = X[draw(g_si, idx, 1)[:, 0]].to(dev, non_blocking=True).float() if AUGF.p.get("segmix", 0) > 0 else None
            xb = AUGF(xb, xpart)
        else:
            xb = cc.apply_aug(xb, dev)
        CUR_SB["sb"] = sb
        if A_T2 is not None:                                                     # learnable device map on the THINGS-EEG2 rows
            m_ = (idx_d >= N_AJ)[:, None, None]; xb = torch.where(m_, torch.einsum("cd,bdt->bct", A_T2, xb) + c_T2, xb)
        if "sublayer" in METHODS:
            xb = torch.bmm(A_s[sb], xb) + c_s[sb]
        xb = PRE(xb)

        def compute(first=True):
            f = net.features(xb) if a.backbone == "nicega" else net.trunk(xb)
            if SRES is not None:                                                 # training-only subject residual with subject dropout
                keep = (torch.rand(len(sb), 1, device=dev) > hp("p", 0.5)).float()
                f = f + keep * SRES(sb)
            pr, tgb = net.main(f), tg[ib]
            if i % 50 == 0: NRM["m"], NRM["s"] = float(pr.detach().norm(dim=1).mean()), float(pr.detach().norm(dim=1).std())
            if VT is not None and VMODE in ("A", "B"):                           # augmented-image target per sample
                tv = VT[torch.randint(len(VT), (len(ib),), device=dev), ib]
                tgb = tv if VMODE == "A" else torch.where(torch.rand(len(ib), 1, device=dev) < hp("vp", 0.5), tgb, tv)
            if PROJ["P"] is not None:                                            # nullproj train=1: projected InfoNCE
                pr, tgb = pr @ PROJ["P"], tgb @ PROJ["P"]
            lv = info_nce_vec(pr, tgb, ib, scale, bank=VT is None and PROJ["P"] is None)
            if "softimg" in METHODS:
                al = hp("alpha", 0.3); lv = (1 - al) * lv + al * soft_vec(pr, tgb, scale, hp("stau", 0.1))
            if "mseaux" in METHODS:
                mse = (((pr if hp("raw", 0) else pr - pr.mean(0, keepdim=True)) - (tgb - T_MU)) ** 2).sum(1) / TC_E
                lv = mse if hp("only", 0) else lv + hp("lam", 0.1) * mse
            pen = torch.zeros((), device=dev)
            if "gdro" in METHODS:
                r, m = subject_risks(lv, sb)
                if first:
                    with torch.no_grad():
                        q[m] = q[m] * torch.exp(hp("eta", 0.01) * r.detach()); q.div_(q.sum())
                loss = (q[m] / q[m].sum() * r).sum()
            elif "vrex" in METHODS:
                r, _ = subject_risks(lv, sb)
                pen = r.var() * (hp("lam", 10.0) if ep >= 1 else 0.0)
                loss = r.mean() + pen
            else:
                loss = lv.mean() if PW is None else (lv * PW[idx_d]).sum() / PW[idx_d].sum()
            if "coral" in METHODS:
                pen = hp("lam", 1.0) * coral_pen(f, sb); loss = loss + pen
            if "eecon" in METHODS and hp("lam", 0.1) > 0:
                pen = hp("lam", 0.1) * ee_loss(pr, ib, sb, hp("w", 0.3), hp("tau", 0.1), hp("ws", 1.0)); loss = loss + pen
            if hp("t2ee", 0) > 0:                                            # EEG-EEG contrast between different subjects' predictions of the same image (Alljoined <-> THINGS-EEG2 pairs when t2pair=1)
                pe2_ = hp("t2ee", 0) * ee_loss(pr, ib, sb, 1.0, hp("tau", 0.1), 0.0); pen = pen + pe2_; loss = loss + pe2_
            if hp("rep", 0) > 0:                                             # same-subject push-apart (any method)
                pr_ = hp("rep", 0) * rep_pen(pr, ib, sb); pen = pen + pr_; loss = loss + pr_
            if "agg" in METHODS:
                Ka = int(hp("K", 3)); zn = (pr if hp("aggraw", 0) else F.normalize(pr, dim=-1)).view(-1, Ka, pr.shape[1]); ia = ib.view(-1, Ka)[:, 0]   # aggraw=1: RAW mean (the official aggregation; the norm can act as a learned trial weight)
                zm = zn.mean(1)
                la = info_nce_vec(zm, tgb.view(-1, Ka, tgb.shape[1])[:, 0], ia, scale).mean(); w_ = hp("w", 0.5)
                loss = (1 - w_) * loss + w_ * la
                if hp("sd", 0) > 0:
                    sdl = hp("sd", 0) * (1 - (zn * F.normalize(zm, dim=-1).detach()[:, None, :]).sum(-1)).mean()
                    pen = pen + sdl; loss = loss + sdl
            if AUX is not None:
                pa = hp("mlw", 1.0) * torch.stack([info_nce_vec(h(f), TA[k][ib], ib, scale).mean() for k, h in enumerate(AUX)]).mean()
                pen = pen + pa; loss = loss + pa
            if VAUX is not None:                                                 # image-view aux heads (training only)
                pv = hp("vw", 0.5) * torch.stack([info_nce_vec(h(f), VT[k][ib], ib, scale).mean() for k, h in enumerate(VAUX)]).mean()
                pen = pen + pv; loss = loss + pv
            if FUSE is not None:                                                 # fused intermediate-layer target (learned weights)
                wts = torch.softmax(FUSE.logits, 0)
                tf = (wts[:, None, None] * TA[:, ib]).sum(0)
                pf = hp("mlw", 0.5) * info_nce_vec(FUSE["head"](f), tf, ib, scale).mean()
                pen = pen + pf; loss = loss + pf
            if "mmd" in METHODS:
                ramp = min(1.0, step / max(1, int(0.2 * total)))
                pm_ = hp("lam", 0.3) * ramp * mmd_pen(F.normalize(pr, dim=-1), sb); pen = pen + pm_; loss = loss + pm_
            if "sublayer" in METHODS:
                pen = hp("mu", 0.01) * ((A_s - torch.eye(C_, device=dev)).pow(2).sum((1, 2)).mean() + c_s.pow(2).sum((1, 2)).mean())
                loss = loss + pen
            if PEERS:                                                            # every net: own InfoNCE (+ push) + KL to the other nets' (kdm=peer) or the ensemble's (kdm=ens) batch-similarity distribution at temperature kt
                tn_ = F.normalize(tgb, dim=-1).T; kt_ = hp("kt", 0.05); lg = [F.normalize(pr, dim=-1) @ tn_ / kt_]
                own_ = hp("own", 1.0); loss = own_ * loss; zs_ = F.normalize(pr, dim=-1)      # own: weight of each net's own loss (0 = trained only through the ensemble loss)
                for _, pn_ in PEERS:
                    p2 = pn_(xb); loss = loss + own_ * info_nce_vec(p2, tgb, ib, scale).mean()
                    if hp("rep", 0) > 0: loss = loss + own_ * hp("rep", 0) * rep_pen(p2, ib, sb)
                    lg.append(F.normalize(p2, dim=-1) @ tn_ / kt_); zs_ = zs_ + F.normalize(p2, dim=-1)
                if hp("ensw", 0) > 0:                                            # ensw: InfoNCE of the submitted ensemble (sum of the nets' L2-normalised predictions) -> members can specialise
                    pe_ = hp("ensw", 0) * info_nce_vec(zs_, tgb, ib, scale).mean(); pen = pen + pe_; loss = loss + pe_
                lp_ = [F.log_softmax(l_, 1) for l_ in lg]
                if hp("kdm", "peer") == "ens": tgt = [torch.stack(lg).mean(0).detach().softmax(1)] * len(lg)
                else: tgt = [torch.stack([lp_[j_].exp() for j_ in range(len(lg)) if j_ != i_]).mean(0).detach() for i_ in range(len(lg))]
                kd_ = sum((t_ * (t_.clamp(min=1e-12).log() - l_)).sum(1).mean() for t_, l_ in zip(tgt, lp_))
                kd_ = hp("kd", 1.0) * min(1.0, step / max(1, int(hp("kdwarm", 0.1) * total))) * kd_
                pen = pen + kd_; loss = loss + kd_
            return loss, lv, pen
        opt.zero_grad(set_to_none=True)
        loss, lv, pen = compute()
        loss.backward()
        if "sam" in METHODS:
            ps = [p_ for p_ in net.parameters() if p_.grad is not None]
            with torch.no_grad():
                gn = torch.norm(torch.stack([p_.grad.norm() for p_ in ps])) + 1e-12
                eps = [hp("rho", 0.05) * p_.grad / gn for p_ in ps]
                for p_, e_ in zip(ps, eps):
                    p_.add_(e_)
            opt.zero_grad(set_to_none=True)
            loss2, _, _ = compute(first=False); loss2.backward()
            with torch.no_grad():
                for p_, e_ in zip(ps, eps):
                    p_.sub_(e_)
        if hp("gclip", 0) > 0: torch.nn.utils.clip_grad_norm_([p_ for g_ in groups_ for p_ in g_["params"]], hp("gclip", 0))
        opt.step()
        if not ("swad" in METHODS and step >= int(0.6 * total)):
            sched.step()
        step += 1
        tl += lv.mean().item() if i % 50 == 0 else 0; tp += float(pen) if i % 50 == 0 else 0
        if step > swa_start and step % 100 == 0:
            sd = {k_: v.detach().float().clone() for k_, v in net.state_dict().items()}
            if swa is None:
                swa = sd
            else:
                for k_ in swa:
                    if swa[k_].is_floating_point():
                        swa[k_] += (sd[k_] - swa[k_]) / (swa_n + 1)
            swa_n += 1
    if A_T2 is not None: log(f"   device map: diag mean {float(A_T2.detach().diag().mean()):.3f} off-diag abs mean {float((A_T2.detach() - torch.diag(A_T2.detach().diag())).abs().mean()):.4f} offset abs {float(c_T2.detach().abs().mean()):.4f}")
    log(f"ep {ep + 1}/{a.epochs} loss {tl / math.ceil(spe_e / 50):.3f} pen {tp / math.ceil(spe_e / 50):.4f} P {P_of(ep) if "eecon" in METHODS else B} norm {NRM['m']:.1f}+-{NRM['s']:.1f} ({time.time() - te:.0f}s)")
    if ep + 1 >= hp("stop", 1e9): break                                         # stop=N: stop after epoch N, the OneCycle schedule still spans --epochs


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def predict(Xn, P=None, tta=False):
    net.eval()
    out = []
    EB = 512 if (a.backbone in ("reve", "cbramod", "steeg") or any(k_ in ("reve", "cbramod", "steeg") for k_, _ in PEERS)) else min(2048, max(1024, 2 * a.bs))   # FM attention kernels fail at large eval batches on 3090
    for i in range(0, len(Xn), EB):
        x = torch.from_numpy(np.asarray(Xn[i:i + EB], dtype=np.float32)).to(dev)
        if "sublayer" in METHODS:
            x = torch.einsum("cd,bdt->bct", A_s.mean(0), x) + c_s.mean(0)
        o = fwd(x, tta)
        out.append((o @ P if P is not None else o).float().cpu())
    return torch.cat(out)


Gn = F.normalize(tg_all[NTR_IMG:NTR_IMG + 200], dim=-1).to(dev)


def score(rows_, P=None, tta=False, U=None, projgal=False):
    Pr = predict(Xte[rows_] if len(rows_) < 200000 else np.asarray(Xte[rows_]), P, tta)
    # the official scorer compares with the RAW gallery; projecting the gallery too is a diagnostic only (not submittable)
    G = F.normalize(Gn @ P, dim=-1) if (projgal and P is not None) else Gn
    s, g = s_te[rows_], mte.img.values[rows_] - NTR_IMG
    key = torch.from_numpy(s.astype(np.int64) * 1000 + g); uk, inv = torch.unique(key, return_inverse=True)
    Q = torch.zeros(len(uk), Pr.shape[1]).index_add_(0, inv, Pr)
    hit = (F.normalize(Q.to(dev), dim=-1) @ G.T).topk(5, 1).indices.eq((uk % 1000).to(dev)[:, None]).any(1).cpu().numpy()
    th = torch.cat([(F.normalize(Pr[i:i + 8192].to(dev), dim=-1) @ G.T).topk(5, 1).indices.eq(torch.from_numpy(g[i:i + 8192]).to(dev)[:, None]).any(1).cpu()
                    for i in range(0, len(Pr), 8192)]).numpy()
    us = (uk // 1000).numpy()
    # diagnostics: oracle per-subject centring of Q (upper bound of bias removal) and, if U is given, the fraction of each
    # subject's mean-prediction deviation (from the mean over the subjects scored here) that lies in span(U)
    Qd = Q.to(dev); us_t = torch.from_numpy(us).to(dev); usu = torch.unique(us_t)
    mu_s = torch.stack([Qd[us_t == x].mean(0) for x in usu])
    Qc = Qd - mu_s[torch.searchsorted(usu, us_t)]
    hit_o = (F.normalize(Qc, dim=-1) @ G.T).topk(5, 1).indices.eq((uk % 1000).to(dev)[:, None]).any(1).cpu().numpy()
    dia = {"oracle": {int(x): float(hit_o[us == x].mean()) for x in np.unique(us)}}
    if U is not None:
        dv = mu_s - mu_s.mean(0, keepdim=True)
        dia["capt"] = {int(x): float((dv[i] @ U).pow(2).sum() / dv[i].pow(2).sum().clamp(min=1e-12)) for i, x in enumerate(usu.tolist())}
    return {int(x): float(hit[us == x].mean()) for x in np.unique(us)}, {int(x): float(th[s == x].mean()) for x in np.unique(s)}, dia


G_ALL = F.normalize(tg_all, dim=-1).to(dev)                                    # sealed-like gallery: all 16,740 public images


def sealed_like(rows_, P=None, tta=False):
    """leaderboard sealedlike.py (2) unseen: new subjects' stim_test windows, (subject, image) repetitions split into disjoint
    random 4-chunks (SL4) or all averaged (SLall), top-5 against all 16,740 public images (chance 0.03 %)."""
    Pr = predict(Xte[rows_], P, tta).to(dev)
    s, gi = s_te[rows_], mte.img.values[rows_]
    uk, inv = np.unique(s.astype(np.int64) * 100000 + gi, return_inverse=True); inv = inv.reshape(-1)
    rng = np.random.default_rng(1050 + int(a.round[1:])); perm = rng.permutation(len(inv)); order = perm[np.argsort(inv[perm], kind="stable")]
    first = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]; cnt = np.diff(np.r_[first, len(order)])
    pos = np.empty(len(inv), np.int64); pos[order] = np.arange(len(order)) - np.repeat(first, cnt)
    out = {}
    for k in (4, 0):                                                            # 0 = all repetitions
        full = np.ones(len(inv), bool) if k == 0 else pos < (cnt[inv] // k) * k
        uq, cinv = np.unique(inv.astype(np.int64)[full] * 1000 + (0 if k == 0 else pos[full] // k), return_inverse=True)
        gq = uk[uq // 1000]; t = torch.from_numpy(gq % 100000).to(dev)
        Q = torch.zeros(len(uq), Pr.shape[1], device=dev).index_add_(0, torch.from_numpy(cinv.reshape(-1)).to(dev), Pr[torch.from_numpy(np.flatnonzero(full)).to(dev)])
        hit = torch.cat([(F.normalize(Q[i:i + 4096], dim=-1) @ G_ALL.T).topk(5, 1).indices.eq(t[i:i + 4096, None]).any(1)
                         for i in range(0, len(Q), 4096)]).cpu().numpy()
        sq = gq // 100000
        out["SL4" if k else "SLall"] = {int(x): float(hit[sq == x].mean()) for x in np.unique(sq)}
    return out


def evaluate(P=None, tta=False, U=None, projgal=False):
    nn_sa, nn_tr, dia = score(np.flatnonzero(np.isin(s_te, test_subj)), P, tta, U, projgal)
    sl = sealed_like(np.flatnonzero(np.isin(s_te, test_subj)), P, tta)
    sn_sa, _, _ = score(np.flatnonzero(np.isin(s_te, train_subj)), P, tta, U, projgal)
    return dict(NN=nn_sa, NN_trial=nn_tr, SN=sn_sa, NN_mean=float(np.mean(list(nn_sa.values()))),
                SN_mean=float(np.mean(list(sn_sa.values()))), NN_trial_mean=float(np.mean(list(nn_tr.values()))),
                NN_oracle=float(np.mean(list(dia["oracle"].values()))), **({"capt": dia["capt"]} if U is not None else {}),
                **sl, **{k_ + "_mean": float(np.mean(list(v_.values()))) for k_, v_ in sl.items()})


def evaluate_all(tag_):
    """'<tag_>' = the method's test-time contract; extra keys = same weights under other (diagnostic) contracts.
    (nullproj takes precedence over vsubj tta when both are on.)"""
    if "nullproj" in METHODS:
        P, U = make_proj(int(hp("k", 8)))
        out = {tag_: evaluate(P), tag_ + "_projgal": evaluate(P, projgal=True),     # tag_ = submittable (raw gallery)
               tag_ + "_noproj": evaluate(None, False, U)}                        # capt is measured on the UNprojected preds
    elif "vsubj" in METHODS and len(VM_tta):
        out = {tag_: evaluate(tta=True), tag_ + "_notta": evaluate()}
    else:
        out = {tag_: evaluate()}
    if hp("evaltta", 0) and tag_ == "final":
        for nm_, sh_ in (("tta1", (-1, 0, 1)), ("tta2", (-2, -1, 0, 1, 2)), ("tta4", (-4, -2, 0, 2, 4))):
            TTA_SH["s"] = sh_; out[f"{tag_}_{nm_}"] = evaluate(); TTA_SH["s"] = None
    return out


def sealed_sim():
    """Sealed-sim protocol (--holdout).  Query sets (each query = mean prediction of k repetitions of one (subject, image)):
      U  NEW subjects x HELD-OUT training images (unseen subject + unseen image, natural ~4 repetitions)   <- the sealed analogue
      S  NEW subjects x 2,000 TRAINED images (unseen subject, image seen in training)
      V  TRAINING subjects x 500 held-out images (seen subject, unseen image; the subject gap in this regime)
      T  NEW subjects x 200 stim_test images (~81 repetitions cut into k-chunks)
    Galleries: A = all rows of G (16,740 public + never-shown THINGS images); Uq = unseen images only (held-out + stim_test + never-shown);
    H = the 2,000 held-out images only (for U: gallery = exactly the set of targets, as in the sealed phase)."""
    G = sr_lib.load_gallery(D, dev); mU = torch.ones(len(G), dtype=torch.bool, device=dev)
    trained = np.setdiff1d(np.arange(NTR_IMG), HO_IMG); mU[torch.from_numpy(trained).to(dev)] = False
    mH = torch.zeros(len(G), dtype=torch.bool, device=dev); mH[torch.from_numpy(HO_IMG).to(dev)] = True      # H = the held-out images only
    masks = {"A": None, "Uq": mU, "H": mH}; seed_ = 1050 + int(a.round[1:]); im_tr = mtr.img.values; out = {}; keep = {}
    s_img = np.random.RandomState(7).choice(trained, 2000, replace=False); v_img = HO_IMG[np.random.RandomState(7).permutation(len(HO_IMG))[:500]]
    for nm_, r_ in (("U", np.flatnonzero(np.isin(s_tr, test_subj) & np.isin(im_tr, HO_IMG))),
                    ("S", np.flatnonzero(np.isin(s_tr, test_subj) & np.isin(im_tr, s_img))),
                    ("V", np.flatnonzero(np.isin(s_tr, train_subj) & np.isin(im_tr, v_img)))):
        Xq = np.concatenate([np.asarray(xa[r_[r_ < len(xa)]]), np.asarray(xb_[r_[r_ >= len(xa)] - len(xa)])])
        Pq = predict(Xq); out[nm_] = sr_lib.sr_scores(Pq, s_tr[r_], im_tr[r_], G, masks, (1, 2, 3, 4), seed_)
        if nm_ == "U": keep["U"] = dict(subj=s_tr[r_].astype(np.int16), img=im_tr[r_].astype(np.int32), P=Pq.half())
    r_ = np.flatnonzero(np.isin(s_te, test_subj)); Pq = predict(Xte[r_])
    out["T"] = sr_lib.sr_scores(Pq, s_te[r_], mte.img.values[r_], G, masks, (2, 3), seed_)
    kk, cc, gq = sr_lib.chunks(s_te[r_].astype(np.int64) * 100000 + mte.img.values[r_], 8, seed_)
    k8 = np.sort(kk[np.r_[True, gq[1:] != gq[:-1]][cc]])                          # saved: 8 repetitions per (subject, image)
    keep["T"] = dict(subj=s_te[r_][k8].astype(np.int16), img=mte.img.values[r_][k8].astype(np.int32), P=Pq[torch.from_numpy(k8)].half())
    return out, keep


def load_swa():
    """replace the weights by the average of the checkpoints collected every 100 steps after swa_start, then re-estimate BN statistics."""
    net.load_state_dict({k_: v.to(net.state_dict()[k_].dtype) for k_, v in swa.items()})
    net.train(); CUR_SB["off"] = True                                           # re-estimate BN statistics (no DG hooks)
    for m_ in net.modules():
        if isinstance(m_, nn.modules.batchnorm._BatchNorm):
            m_.reset_running_stats(); m_.momentum = None
    with torch.no_grad():
        p2 = torch.randperm(n)
        for i in range(20 if a.smoke else 200):
            xb = X[p2[i * B:(i + 1) * B]].to(dev).float()
            net(PRE(xb))
    net.eval()


if a.save_model:                                                              # final weights for the sealed submission (+ what the submission needs to rebuild the net and to prove it reproduces these predictions)
    sm_ = Path(a.save_model); sm_.mkdir(parents=True, exist_ok=True); net.eval()
    rr_ = np.sort(np.random.RandomState(0).choice(len(Xte), 4096, replace=False))
    ck_ = dict(state={k_: v.detach().cpu() for k_, v in net.state_dict().items()}, backbone=a.backbone, hp=HP, args=vars(a), name=name,
               ch_names=json.loads((D / "info.json").read_text())["ch_names"], train_subjects=train_subj, n_windows=int(n), n_images=int(len(uimg)),
               windows_per_subject={int(s_): int((subj == s_).sum()) for s_ in DOMS}, ref_rows=rr_, ref_pred=predict(Xte[rr_]).float())
    if a.backbone == "reve": ck_["reve_pos"] = net.trunk.enc.default_pos.detach().cpu().float()
    torch.save(ck_, sm_ / f"{name}.pt"); log(f"saved model -> {sm_ / (name + '.pt')}")
if a.round == "all":                                                           # no unseen subject: report the training subjects' stim_test (unseen images, 200-way, all repetitions) and stop
    sn_sa, sn_tr, _ = score(np.flatnonzero(np.isin(s_te, train_subj)))
    log(f"final(all subjects): SN {np.mean(list(sn_sa.values())) * 100:.1f} trial {np.mean(list(sn_tr.values())) * 100:.2f}")
    out_json.write_text(json.dumps(dict(name=name, args=vars(a), hp=HP, train_subjects=train_subj, test_subjects=[], n_windows=int(n), n_images=int(len(uimg)),
                                        windows_per_subject={int(s_): int((subj == s_).sum()) for s_ in DOMS}, minutes=round((time.time() - t0) / 60, 1),
                                        final=dict(SN=sn_sa, SN_mean=float(np.mean(list(sn_sa.values()))), SN_trial=sn_tr)), indent=1))
    log("done"); sys.exit(0)
if swa is not None and hp("swafinal", 0):                                      # swafinal=1: 'final' (and the sealed-sim scores) = the weight-averaged model
    load_swa(); swa = None
res = evaluate_all("final")
if a.holdout:
    res["final"]["SR"], keep_ = sealed_sim()
    u_ = res["final"]["SR"]["U"]["A"]; log("sealed-sim U/A top-5 %: " + " ".join(f"k{k_} {np.mean([v[0] for v in u_[k_].values()]) * 100:.3f}" for k_ in u_))
    if a.save_preds:
        PRED_DIR.mkdir(exist_ok=True); torch.save(keep_, PRED_DIR / f"{name}.pt")
elif a.save_preds:                                                              # for post-hoc ensembles (final weights)
    rows_nn = np.flatnonzero(np.isin(s_te, test_subj))
    PRED_DIR.mkdir(exist_ok=True)
    torch.save(dict(rows=rows_nn, P=predict(Xte[rows_nn]).half()), PRED_DIR / f"{name}.pt")
if swa is not None:
    load_swa()
    res.update(evaluate_all("swa"))
for k_, r in res.items():
    log(f"{k_}: NN {r['NN_mean'] * 100:.1f} SN {r['SN_mean'] * 100:.1f} gap {(r['SN_mean'] - r['NN_mean']) * 100:.1f} trial {r['NN_trial_mean'] * 100:.2f} oracleNN {r['NN_oracle'] * 100:.1f} SL4 {r['SL4_mean'] * 100:.2f} SLall {r['SLall_mean'] * 100:.2f}" + (f" capt {np.mean(list(r['capt'].values())):.2f}" if 'capt' in r else ""))
out_json.write_text(json.dumps(dict(name=name, args=vars(a), hp=HP, train_subjects=train_subj, test_subjects=test_subj,
                                    minutes=round((time.time() - t0) / 60, 1), **res), indent=1))
if a.holdout:                                                                  # every co-distilled peer alone: own result file and predictions (name <peer>__<method>__<hp>_of<main>__<round>_s<seed>)
    for pk_, pn_ in PEERS:
        net = pn_; name2 = f"{pk_}__{name.split('__', 1)[1].rsplit('__', 1)[0]}_of{a.backbone}__{a.round}_s{a.seed}"
        sr2, keep2 = sealed_sim()
        u_ = sr2["U"]["A"]; log(f"peer {pk_} sealed-sim U/A top-5 %: " + " ".join(f"k{k_} {np.mean([v[0] for v in u_[k_].values()]) * 100:.3f}" for k_ in u_))
        if a.save_preds: torch.save(keep2, PRED_DIR / f"{name2}.pt")
        (Path(a.out) / f"{name2}.json").write_text(json.dumps(dict(name=name2, args=vars(a), hp=HP, train_subjects=train_subj, test_subjects=test_subj, final=dict(SR=sr2)), indent=1))
log("done")
