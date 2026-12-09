
---

# Additions to the R5a2 package in this ZIP (LF6 vote members, relabel gate) — declaration

Everything above this line is the description of the R5a2 package, which this ZIP contains unchanged (all of its files except `submission.py` are
byte-identical). The sections below describe what was added on top of it and complete the data / method declaration. Where a statement above says
that the package contains no component described below, the statement below takes precedence for this ZIP.

## A. LF6 vote members (`lcm_lf.py`, `lcm_lf_config.json`, `lcm_lf_0.pt` … `lcm_lf_5.pt`)
- Six `FBCNetLF` networks. `FBCNetLF` = the braindecode `FBCNet` backbone (architecture only, no pretrained weights) plus a low-frequency branch:
  0.5–7 Hz FIR band-pass (121 taps, sign kept) on 16 frontal channels, a 1x1 spatial convolution to 4 maps, average pooling to 15 Hz, two temporal
  convolutions (8 maps) and the mean over 8 half-second segments. The two branches have separate linear heads; logits = 0.7 FBCNet + 0.3 low-frequency.
- Input: the raw delivered window after a per-window, per-channel z-score (no alignment). Per session each network keeps causal batch-norm
  statistics: window t is classified with the statistics of windows 1..t-1 of the current session, shrunk toward the training statistics with weight
  n / (n + 16). No labels, participant ids or metadata are used. All state is reset at each session (`reset_state`).
- Use: their six posteriors are appended to the ensemble's member posteriors as VOTE-ONLY members (0.0625 each = 0.375 in total, next to the
  ensemble's own total vote of 7.35). They are not part of T3A, the prototype step, the personal heads or the participant identification. With the LF
  vote set to 0 the package returns the R5a2 decisions exactly (checked on the 14 public sessions, 2,655 windows: 0 decisions differ).
- Training (offline, public data only): `python -m track2_lcm.train --model FBCNetLF --fold ALL --seed {33,34,35} --val-participants 0 --epochs 30
  --patience 0 --model-kwargs '{"fusion": "late", "drop": 0.0, "n_spat": 4, "n_temp": 8, "lf_weight": 0.3, "lf_channels": [31, 30, 32, 33, 34, 35,
  29, 28, 27, 36, 37, 38, 39, 26, 25, 24]}'` for members 0–2, and the same command with `--crop-data official_s0p5_v1,official_s1p5_v1` for members
  3–5 (seeds 33, 34, 35). AdamW 1e-3, weight decay 1e-4, cosine schedule, label smoothing 0.1, effective batch 64 (micro-batch 32 x 2 accumulation
  steps, `T2_MICRO_BATCH=32`, `T2_EFFECTIVE_BATCH=64`), per-window z-score, no augmentation, deterministic settings on; torch 2.11.0+cu126,
  braindecode 1.8.1, one RTX 3090. Training time: 111 / 109 / 129 s (members 0–2) and 322 / 238 / 334 s (members 3–5), 1,242 s in total.
  With the micro-batch pinned to 32 a retraining with the same seed reproduces the weights bit for bit.
- **Declared additional training input (own preprocessing of the same public recordings, not external data):** members 3–5 are trained on the
  official windows plus two extra cue-locked crops of every public training trial, cut from the public raw recordings with the official preprocessing
  at cue + 0.5 s and cue + 1.5 s (2 x 2,655 = 5,310 extra windows; same trials, same labels). No other member uses them.

## B. Relabel gate (`xt3_ops.py`, gate code in `lcm_lf.py`, keys `relabel_gate` / `relabel` in `lcm_lf_config.json`)
- For sessions that the known-participant routing does NOT identify, the adaptation pipeline is replaced by the same pipeline with the relabel
  operator (`xt3_ops.PHead2`): after the usual fit of the personal heads (kernel ridge on the delivered windows of the current session), the
  leave-one-out posteriors of the heads on those windows are computed in closed form; the pseudo-label posterior of every delivered window becomes
  0.5 x the ensemble consensus + 0.5 x the heads' leave-one-out posterior, the targets are recomputed and the heads are refitted (3 rounds). The
  prototype step uses lam 3.0. Pseudo-labels come only from the model's own outputs on the delivered windows of the current session; no true label
  is used.
- Gate rule: per session both pipelines see every window until the routing first identifies the session (window index >= 10 and posterior of the
  top public participant >= 0.5). From that window on the session stays on the routed pipeline and the relabel pipeline is no longer stepped. A
  session that is never identified uses the relabel pipeline's output from window 10 on. Causal, label-free, reset per session.

## C. Data and method declaration
- Data: all models were trained only on the public PROTEUS release (NEMAR nm000290 v1.0.0; 10 participants, 14 sessions, 2,655 official windows),
  plus the two extra cue-locked crops of the same public trials described in A (three LF members). **No external dataset. No pretrained weights or
  foundation models.**
- Model: the 79-member ensemble on two causal alignments (Euclidean, log-Euclidean) described above + 6 FBCNetLF vote-only members (total vote 0.375).
- Evaluation-time adaptation: causal, from the delivered windows of the current session only (alignment, AdaBN, T3A, personal heads, relabel gate);
  no true label of an evaluation window is ever available or used; everything is reset per session; nothing crosses sessions.
- Known-participant routing: the session is compared with per-participant statistics of the 10 public participants; a routed session adds 4
  participant-specific networks trained offline on public data (weight 0.1).
- Compute: about 3.2 GPU-hours on RTX 3090-class GPUs for all training stages (ensemble members 8,526 s, personal experts 1,610 s, LF6 1,242 s).
