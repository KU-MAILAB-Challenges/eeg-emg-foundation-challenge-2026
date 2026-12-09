# Track 02 final submission — v4 two-alignment ensemble (79 members) + label-free test-time adaptation + known-participant routing to personal experts, no stored training examples (r5a)

> **This ZIP = the R5a2 package described below + LF6 vote members + member-group votes x 1.5 + four path-signature vote members (total vote 0.75) + seeded personal heads (section B) + WinPrior2 as the last operator (section H; W = 144) + one RawHead v2 vote member (section I; band-power features only, section K) + 원기옥 additions (section W) + jm's relabel gate on the full member table (section J).** The R5a2 files are unchanged except `final_lib.py` (two loader lines), `final_members.pt` (personal-head pipeline entry), `final_route.pt` (seed tables added), all three for the seeding step (section B), `submission.py` (loader line and Solver name).
> Where the text below says that no training window, training feature or training label is stored in the package or used at evaluation time (title, step 6,
> "This build (R4n)", Files), or that `tta_ops_ra.PHeadR` is not part of the pipeline, section B at the end takes precedence for this ZIP: labelled head features of
> public training windows ARE stored in `final_route.pt` and ARE used for sessions identified as a public participant.
> The additions and the complete data / method declaration are at the end of this file ("Additions to the R5a2 package in this ZIP").

## Origin and authorship of the members (team statement)
- **The R5a2 ensemble in this ZIP is the work of team member jm** (KU_MAILAB): all 79 ensemble members (the EA and Riemannian networks, the transform and classical members, and the member groups E1 / SP / A1 / C1 / M of items 7–9 of the method description), the known-participant identification and the personal experts of the routing, the test-time adaptation (T3A, prototypes, personal heads) and the inference code. jm designed, trained and packaged them (jm's package `PROTEUS_final_v4a_p1a_r5a2_fast.zip`, sha256 `f84b60c955c99abb230c8f066f8761f7a563a90ea49fa0b54a89ef53bdc03dad`); its files are used unchanged: `final_bufmode.pt`, `ident_tables.npz`, `tta_core.py`, `tta_ops.py`, `tta_ops3.py`, `tta_ops_ra.py`, `zoo.py`, `xr_ident_stream.py`, `fx_tslr.py`, `a1_feats.py`, `c1_feats.py`, `e1_feats.py`, `m_feats.py`, `sp_feats.py`, and the description of the method, training and validation above the line "Additions to the R5a2 package".
- `final_lib.py`, `final_members.pt` and `final_route.pt` are jm's R5a2 files with jm's seeding step of his earlier builds R2–R4 put back (section B): the two loader lines of `final_lib.load5` and the personal-head pipeline entry (`PHeadR` with its settings) are taken verbatim from jm's package `PROTEUS_final_v4a_p1a_r4_fast.zip`; the seed tables in `final_route.pt` were computed with jm's table code (final_pack5 / final_pack7 `tables`) from the members of this package. The seeded personal head (`tta_ops_ra.PHeadR`) and the seed-table design are jm's work.
- The personal bundle-M classifiers (`pm_mix.py`, `final_pm.pt`) are jm's work, used unchanged (section W).
- jm's relabel operator `xt3_ops.py` (jm's file, unchanged) and the relabel-gate rule are jm's work; the GPU form `lcm_rlg_gpu.py` and the loader `lcm_gate.py` that installs the gate on the full member table are lcm's (section J). The band-power RawHead v2 variant `lcm_t1.py` is lcm's (section K).
- Added on top by team member lcm (section I: the RawHead v2 vote member `lcm_rh2.py`, `lcm_rh2_config.json`, `lcm_rh2_maps.npz`; sections A, B, D, E, H below): putting jm's seeding step back into the R5a2 files (section B), WinPrior2 (`_WP2Adapter`, `use_winprior2`, `apply_winprior2` in `lcm_lf.py`, section H), the six LF6 vote members (`lcm_lf.py`, `lcm_lf_config.json`, `lcm_lf_0.pt` … `lcm_lf_5.pt`), the member-group vote factor, the four path-signature vote members (`lcm_sg.py`, `lcm_sg_config.json`, `lcm_sg_*.npz`), the loader line and Solver name of `submission.py`, and the declaration sections.

## Method (inference, per session, causal and label-free)
1. **Two causal input alignments**, both updated with every incoming window of the session:
   - *Euclidean (EA)*: the window is whitened with the running mean covariance of the session's windows so far
     (prior = mean training covariance, weight of 8 windows).
   - *Riemannian (log-Euclidean, shrinkage 0.3)*: each window's covariance is shrunk, C → 0.7 C + 0.3 tr(C)/n I, and
     mapped by the matrix logarithm; the window is re-centred by the inverse square root of exp(running mean of the
     logs) (prior = mean training log-covariance, weight of 8 windows).
2. **AdaBN**: every network re-estimates its BatchNorm statistics on a buffer of its own alignment's last 16 windows.
3. **53 members** produce class probabilities:
   - 32 on EA input: 3 wide JMNet "halfmask" students (JMNet = learnable Morlet filter bank, Kim et al. 2024);
     12 segment models (braindecode ShallowFBCSPNet, FBCNet, JMNet on cue+1–3 s or cue+3–5 s only); 1 privileged
     distillation student; 12 transform members (STFT log-power image → 2D CNN ×5, Morlet scalogram → 2D CNN ×3,
     differential-entropy graph network DGCNN ×3, DE time course → 1D CNN ×1); 4 classical members (filter-bank tangent
     space, Welch log-PSD, filter-bank CSP log-variance, imaginary coherence; numpy logistic regression).
   - 21 on Riemannian input: 3 sets of {Shallow, FBCNet, JMNet, distilled JMNet student} trained with participant-domain
     generalisation (Fourier-amplitude mixing, MixStyle); STFT 2D CNN ×3; DGCNN ×2; JMNet students with focal loss ×2;
     tangent-space and imaginary-coherence classical members.
4. **Test-time adaptation "v2a"** (`tta_core.py`, `tta_ops.py`), within the session only:
   T3A prototypes for the JMNet-family and transform members with pseudo-labels from the plain ensemble consensus →
   Sinkhorn-balanced session prototypes with a temperature matched to each member's own sharpness (mixed 25 %) →
   group-weighted average (EA: wide students 0.5, cue+1–3 s 0.3, cue+3–5 s 0.15, privileged student 0.15, transform
   0.75, classical 0.75; Riemannian: CNN sets 0.5, STFT 0.25, DGCNN 0.25, focal students 0.25, classical 0.25; each
   group's vote split equally among its members) → soft class-prior correction (running mean of the session's
   posteriors, 30 pseudo-counts).
5. **Personal heads** (pipeline `p1a`, `tta_ops3.py`), within the session only: from the 21st window on, every head
   member (jmnet, transform and FBCNet) refits (every window) a kernel-ridge classifier on its own normalised head features of
   the session's windows so far (ridge 0.1, pulled toward the trained classifier). Targets = the argmax of the
   adapted ensemble consensus after Sinkhorn class balancing; windows weighted by member agreement x confidence.
   The member's output becomes original / personal = 25 % / 75 % before the group-weighted average and prior correction.
6. **Known-participant routing** (`final_lib.FinalStream5`, `tta_ops_ra.py`, `xr_ident_stream.py`), within the session only and
   without labels or metadata: from the session's windows so far the model estimates whether the wearer is one of the 10
   training participants, in two independent spaces — (a) raw EEG: log-correlation matrix of the 7–13 Hz band, PCA,
   Gaussian model of the running session mean against each training participant (plus an "unseen" class); (b) model
   features: distance of the running mean of the members' head features (EA members and five Riemannian JMNet
   students) to each training participant's mean feature, with a noise-corrected relative gap between the nearest and
   the second nearest. The session is **routed** from the
   first window (index ≥ 10) where both spaces name the same participant and the gap is ≥ 0.2; otherwise nothing changes
   and the output is identical to the unrouted model. For a routed session:
   - the personal heads of step 5 are NOT changed: routed or not, they are fitted only from the current session's
     delivered windows with consensus pseudo-labels. No training window, training feature or training label is stored
     in this package or used at evaluation time (the earlier builds R2–R4 seeded the personal heads with labelled
     training windows; that step is removed here, `tta_ops_ra.PHeadR` is not part of the pipeline);
   - *personal experts*: 4 networks per training participant (3 JMNet students and 1 STFT 2D CNN of the ensemble's
     training run, each fine-tuned on that participant's windows with distillation to the general teachers) are run on
     the session from its first window (causal EA, AdaBN, T3A); their mean posterior is mixed into the final output
     with weight 0.1.
7. **Members that see what the power / covariance members do not** (`final_lib.SlowNP`, `final_lib.ConnNP`, `sp_feats.py`,
   `e1_feats.py`), numpy / torch feature code + logistic regression, causal per-session standardisation as the classical members:
   - *signed slow potentials* (1 member, vote 0.25): the mean of every channel of the EA-aligned window in 8 half-second
     bins (41 × 8 signed values). Its logistic regression is a linear head, so the member also gets a personal head
     (step 5); it is not used for the identification.
   - *connectivity* (7 members, total vote 0.5): imaginary coherence of cue+1–3 s and of cue+3–5 s (5 bands), imaginary
     coherence in 9 finer bands (EA and Riemannian input), weighted and debiased weighted phase-lag index (5 bands),
     lagged coherence (Riemannian input); upper triangles of the 41 × 41 matrices.
8. **Second group of members with information the power / covariance members do not have** (pre-registered held-out test,
   2026-11-14; `final_lib.SlowPathNP`, `final_lib.MapNP`, `a1_feats.py`, `c1_feats.py`), causal per-session statistics as above:
   - *slow path, whitened* (2 members, vote 0.25 each, both with a linear head -> personal heads of step 5;
     not used for the identification): (a) the 41 x 8 half-second bin means of the unaligned window after removing the
     running session mean and whitening with the running session covariance of the slow values (shrinkage 0.2), logistic
     regression; (b) the EA window low-passed at 8 Hz (20 Hz sampling), standardised with one running scale per channel, read by
     5 bilinear nets (8 spatial filters x 8 time bins) whose averaged logits are one linear head on 320 features.
   - *instantaneous-map and envelope dynamics* (8 vote-only members, total vote 1.0): for every sample the scalp map is assigned
     to the closest of k templates fitted on the training participants (real maps in 2-20 Hz with k = 4 and 6, beta-band maps
     with k = 4 and 6, complex alpha-band maps with k = 8) and the window is described by occupancy, occurrence rate, match
     quality, transitions and the post - pre feedback change; three more members describe band envelopes (pre / post feedback
     slopes, autocorrelation, distribution shape). Logistic regression on the standardised features (clipped at +-6).
9. **Third group of members: time-delay covariance** (pre-registered held-round test under shuffled delivery, 2026-11-15;
   `final_lib.TdcNP`, `m_feats.py`; 8 vote-only members, total vote 1.0), causal per-session statistics as above: the EA window is
   band-passed (4-30, 4-40, 1-45 or 8-30 Hz) and reduced either to the parietal channels (4 members) or to the 8 whitened principal
   components of the band signal (4 members); the covariance of that signal stacked with 1-5 lagged copies (lag 1-2 samples) is
   computed for the whole window (parietal members) or for each quarter of the window (principal-component members) and mapped to
   the tangent space at the training mean. Logistic regression on the standardised features (clipped at +-6). The output of these
   members depends only on the set of windows delivered so far, not on their order.
All state is reset at each session (`reset_state`); no labels, participant ids or metadata are used.

## Training (offline)
- Data: the public PROTEUS release only (all 10 participants, all 14 sessions; the official 41-channel, 120 Hz,
  cue+1–5 s windows). **No external data, no pretrained models.**
- Per-session alignment of the member's kind (EA, or log-Euclidean re-centring with the session's mean log-covariance);
  augmentation (amplitude scaling, circular time shift, channel dropout, noise); AdamW 1e-3 / weight decay 0.05,
  OneCycle, 3,000 steps, batch 64, label smoothing 0.1; students: 0.5 CE + 0.5 × 4 × KL to the teachers' T = 2
  probabilities (teachers: EA Shallow/FBCNet/JMNet sets), session mini-batches.
- Code: `backbone/final_train.py` (exact functions and seeds of our validation rounds, full training set; step `rie` =
  `backbone/xmix.py` Riemannian groups), `backbone/final_pack4.py`, `backbone/final_pack5.py`, `backbone/final_pack6.py`, `backbone/final_pack7.py`, `backbone/final_pack8.py`, `backbone/final_pack9.py` (build this folder; step-9 members = `backbone/xs6_core.py`, `backbone/xs6_feat.py`; step-8 members = `backbone/xs2a_core.py`,
  `backbone/xs2c_screen.py`, `backbone/xs2c_feat.py`, `backbone/xs2c_feat2.py`; step-7 members =
  `backbone/xp_slow.py`, `backbone/xe1_conn.py`; routing tables = the training sessions streamed through
  the packaged members), `backbone/final_experts.py` (per-participant experts = `xpers.py`: 800–1,500 fine-tuning steps from the
  ensemble's students, KD to the general teachers). Compute ≈ 2.5 GPU-hours.

## Validation and verification
- Design chosen on validation rounds p1–p6 and pre-registered before scoring rounds p7–p9 once (9 rounds × 3 seed sets;
  held-out participants + later sessions): 75.74 % cell-mean balanced accuracy for the 53-member ensemble with personal
  heads (streamed, 27 jobs). Known-participant routing with personal experts (candidate R2 of a second pre-registration,
  scored once on rounds p4–p9 by replaying the streaming operators): +0.55 ± 0.03 (16 / 18 jobs better); all 27 jobs 76.35 %.
  The public data hold only 4 later sessions of known participants (P04, P10), so the size of that gain on the sealed test
  is uncertain.
- Step-7 members: candidates found on the original rounds and then confirmed on six FRESH validation rounds (new participant
  splits, 18 jobs, pre-registered, scored once, on the unrouted model): slow-potential member +0.46 ± 0.06 (14 / 18 jobs
  better), connectivity members +0.34 ± 0.13 (13 / 18), both together +0.76 ± 0.16 (15 / 18). Together with routing, replayed on the
  27 jobs of the original rounds: 77.06 % = +0.72 ± 0.07 over R2 (23 / 27 jobs better). Those rounds
  had been used to find the members, so this last number only shows that the gain is kept under routing.
- Step-8 members: 2 + 8 members chosen on rounds p1–p3 only (two separate searches), then pre-registered and scored once
  on 36 held-out jobs (rounds p4–p9 and the six fresh rounds, unrouted model, on top of the step-7 members): +0.91 ± 0.05
  (30 / 36 jobs better; slow-path pair alone +0.44, map / envelope group alone +0.33; a control group of 8 chance-level
  members −0.20). Together with routing and seeded personal heads (the earlier build R4), replayed on the 27 jobs of the original rounds: 77.95 % = +0.89 ± 0.07
  over the build without them (22 / 27 jobs better) and +1.60 over R2 (26 / 27). Rounds p1–p3 of that replay were the
  selection rounds of these members, so it only shows that the gain is kept under routing.
- The same packer applied to one of our validation rounds (k0 p1; members, experts and routing tables built without the
  held-out participants) reproduces the offline replay of the seeded design (R4) exactly through the official streaming evaluation
  (`benchmark_utils.streaming.predict_streams`): 74.0970 % = 74.0970 %, 0 of 1,330 window predictions different, the same
  sessions routed. The new members' streamed probabilities agree with the scored ones (mean difference below 0.001; largest
  0.04 for a member that counts map assignments, whose own decisions agree on 99.8 % of the windows; the differences come
  from the alignment being computed in single precision on the GPU).
- **This build (R4n)** = the build described above with the seeding of the personal heads removed (see step 6), so that
  evaluation-time adaptation uses the current session's unlabelled windows only. Replayed on the 27 jobs of the original
  rounds: 77.85 % (the seeded build 77.95 %, difference −0.10 ± 0.06; rounds p4–p9 −0.03 ± 0.07). The same derivation applied to the round package of one validation round (k0 p1) reproduces the offline replay of this design through the official streaming evaluation (`benchmark_utils.streaming.predict_streams`): 74.0926 % = 74.0926 %, 0 of 1,330 window predictions different, the same sessions routed.
- **This build (R5m)** = R4n + the 8 time-delay-covariance members of step 9 (bundle vote 1.0). Held rounds p4-p9 (18 jobs), every member
  and the adaptation streamed in shuffled delivery order, routing not included: 74.07 -> 75.24 % (+1.17 +- 0.09, 18 of 18 jobs up);
  run-level shuffle +0.97, recording order +0.59.
- **Batch-norm buffer (this build: `auth16`)**: the batch that the member networks normalise over holds the newest window and the 15
  already-delivered windows of the session whose 30-45 / 45-58 Hz log power per channel (raw window) is closest to the newest
  window's (`final_lib._BufSel`). If the delivery order looks chronological — the last 15 delivered windows are on average clearly
  closer to the newest one than a random delivered window (session-cumulative index > 0.15 over at least 16 windows, first
  evaluated at the 33rd window) — the last 15 delivered windows are used instead, as in the earlier builds. Causal, label-free,
  reset at every session; the personal experts use the same selection.
- **Speed (this build)**: the eight time-delay-covariance members of step 9 share one FFT of the window and one band-passed signal per
  band, and their small matrix decompositions run with one BLAS thread (`final_lib._m_all`, `m_feats.Ctx`). Same arithmetic, same decisions.

## Files
`submission.py` (Solver) · `final_lib.py` (inference code, cut verbatim from the validated sources) · `zoo.py` (JMNet and
backbone builders) · `tta_core.py`, `tta_ops.py`, `tta_ops3.py`, `tta_ops_ra.py` (adaptation; of `tta_ops_ra.py` only `route` and `ExpertMix` are used) ·
`xr_ident_stream.py` + `ident_tables.npz` (raw-EEG participant identifier) · `fx_tslr.py` (tangent-space features) · `sp_feats.py`, `e1_feats.py` (step-7 features) · `a1_feats.py`, `c1_feats.py` (step-8 features) · `m_feats.py` (step-9 features) ·
`final_members.pt` (weights of the 79 members, ensemble weights, alignment priors) · `final_route.pt` (training participants' mean
head features — one vector per participant and member, no labels —, weights of the 40 personal experts).

## Inference speed (added by backbone/final_fast.py; predictions unchanged)
The last block of `final_lib.py` ("S0 fast inference") changes only HOW the quantities described above are computed:
- JMNet members with the same architecture and the same input run as one grouped network (Morlet kernels built once per session,
  one filter-bank convolution for all members and bands with its output kept for the buffered windows, grouped convolutions and
  BatchNorm over the concatenated channels);
- parameter-free front ends (FBCNet's FIR filter bank, the STFT / wavelet images, the analytic band signals of the classical
  members) are computed once per input instead of once per member;
- the session histories of the adaptation operators are kept in arrays instead of being re-stacked for every window, and the
  per-session copy of the model skips the member copies that `reset_state()` rebuilds anyway.
No hyper-parameter, member, refit schedule or decision rule is changed. At load time `final_lib.fast()` compares every grouped path
with the original forward on random buffers and keeps the original code wherever the two differ. Check on the round package (k0 p1,
official streaming path, results/xform/s0): identical decisions on all 1,330 windows, bit-identical ensemble posteriors, about 40 %
less time per window; loading takes 6-9 s longer (the self-test).
- At load, if the grouped JMNet path fails its self-test because the GPU runs convolutions in TF32, `final_lib.fast()` retries with
  `torch.backends.cudnn.allow_tf32 = False` and keeps that setting only when every group then reproduces its separate networks exactly.


---

# Additions to the R5a2 package in this ZIP (LF6 vote members, seeded personal heads, member-group votes, path-signature vote members, WinPrior2, RawHead v2 vote member) + 원기옥 additions (section W) + relabel gate (section J) + RawHead v2 on band-power features (section K) — declaration

Everything above this line (below the note at the top) is the description of the R5a2 package, which this ZIP contains (all of its files except `submission.py`, `final_lib.py`, `final_members.pt`, `final_route.pt` (seeding step, section B) are
byte-identical; `lcm_lf.py` additionally carries switches that are OFF or neutral in this ZIP except the member-group vote factor, `seed` (true) and `winprior2`). The sections below describe what was added on top of it and complete the data / method declaration. Where a statement above says
that the package contains no component described below, the statement below takes precedence for this ZIP.

## A. LF6 vote members (`lcm_lf.py`, `lcm_lf_config.json`, `lcm_lf_0.pt` … `lcm_lf_5.pt`)
- Six `FBCNetLF` networks. `FBCNetLF` = the braindecode `FBCNet` backbone (architecture only, no pretrained weights) plus a low-frequency branch:
  0.5–7 Hz FIR band-pass (121 taps, sign kept) on 16 frontal channels, a 1x1 spatial convolution to 4 maps, average pooling to 15 Hz, two temporal
  convolutions (8 maps) and the mean over 8 half-second segments. The two branches have separate linear heads; logits = 0.7 FBCNet + 0.3 low-frequency.
- Input: the raw delivered window after a per-window, per-channel z-score (no alignment). Per session each network keeps causal batch-norm
  statistics: window t is classified with the statistics of windows 1..t-1 of the current session, shrunk toward the training statistics with weight
  n / (n + 16). No labels, participant ids or metadata are used. All state is reset at each session (`reset_state`).
- Use: their six posteriors are appended to the ensemble's member posteriors as VOTE-ONLY members (0.0833333 each = 0.5 in total; the R5a2-only LF6 build used 0.375, next to the
  ensemble's own total vote of 8.475 = 7.35 with the member-group votes of section D x 1.5). They are not part of T3A, the prototype step, the personal heads or the participant identification. With the LF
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

## B. Seeded personal heads (`tta_ops_ra.PHeadR`; seed tables in `final_route.pt`)
- This ZIP re-enables the seeding step of the earlier builds R2–R4, which the R5a2 description above (step 6, "This build (R4n)") says was removed.
  The description of that step in those builds applies here: for a routed session,
   - *seeded personal heads*: up to 200 class-balanced training windows of that participant (head features with their
     true labels, stored in `final_route.pt`) are added to the kernel-ridge history of the personal heads of step 5,
     which then use the adapted ensemble output after the personal heads as pseudo-labels;
- What is stored (`final_route.pt`, in addition to the per-participant mean head features and the 40 personal experts): head features of PUBLIC
  training windows with their TRUE LABELS — `seed_F` (L2-normalised head-input features, float16, of 32 members with a linear head: the 29 members
  of the model-feature identity and `sp:sl8_ea_hp`, `s2a:L_sl8_raw_wh2`, `s2a:N_bil_c`; computed with jm's table code (final_pack5 / final_pack7 `tables`) by streaming the public training sessions through the
  members of this package with its own buffer mode (auth16)), `seed_Y` (one-hot true class), `seed_subj` (participant), `seed_rows` (window index), `seed_names`:
  1,908 windows = at most 200 class-balanced windows per public participant (P01 190, P02 189, P03 189, P04 198, P05 190, P06 187, P07 189, P08 189, P09 189, P10 198; per class 635 / 638 / 635).
  The file list of those builds described this state as: `final_route.pt` (training participants' mean head features, seed windows' head features and labels, weights of the 40 personal experts).
- When it is used: only in a session that the known-participant routing identifies as one of the 10 public participants, and only from the first
  window at which it does (window index ≥ 10 and posterior of the top public participant ≥ 0.5). At that window the stored windows of that
  participant enter the kernel-ridge history of the session's personal heads (weight 1; all seeded heads are fitted at that window, then each window refits one fifth of them in turn, so every seeded head is refit every 5 windows); from then on the pseudo-labels
  of the session's windows are the adapted ensemble output after the personal heads. Before that window, and in every session that is never
  identified, the seed tables are not used.
- No label of an evaluation window is used. The stored labels are those of public training windows of the public participants.
- Files that differ from the R5a2 package for this step: `final_lib.py` (two loader lines of `load5`, as in the R2–R4 builds), `final_members.pt`
  (pipeline entry `PHead` -> `PHeadR` with T0 10, hi 0.5, c_seed 1.0, every_seed 5, vote "post", stagger; all member weights unchanged),
  `final_route.pt` (the R5a2 file + the seed tables computed from this package's members). `tta_ops_ra.py` is unchanged; `PHeadR` in it IS part of this pipeline.

## D. Member-group votes (`bundle_vote_factor` in `lcm_lf_config.json`)
- The votes of four member groups of the ensemble are multiplied by 1.5: connectivity (E1, 7 members, 0.5 -> 0.75), signed slow potentials (SP, 1, 0.25 -> 0.375), whitened slow path (A1, 2, 0.5 -> 0.75) and instantaneous-map / envelope dynamics (C1, 8, 1.0 -> 1.5) (items 7–8 of the method). Every other vote, member and operator is unchanged; this is a change of four numbers, no training.
- The relabel-gate code in `lcm_lf.py` is switched off (`relabel_gate` false) and is not installed. `seed` is true: the seeded personal heads of section B are used.

## E. Path-signature vote members (`lcm_sg.py`, `lcm_sg_config.json`, `lcm_sg_0.npz` … `lcm_sg_3.npz`, `lcm_sg_prior.npz`)
- Four classical members, numpy only. Per window, causally within the session: (1) Euclidean alignment of the delivered window with the running mean covariance of the session's windows so far (prior = the mean training covariance, weight 8 windows; the same arithmetic as the ensemble's EA input); (2) FFT band-pass, projection on the m whitened principal components of the training band signal, plus a time channel (0 → 1 over the window) = a time-augmented path; (3) the truncated **path signature** of that path (iterated integrals of the piecewise-linear path, levels 1 to 2 or 3; level-k terms scaled sign(s)|s|^(1/k)); (4) causal running standardisation of the features (running mean / variance of the session's windows so far with the training prior, weight 8), clipped at ±6; (5) multinomial logistic regression → class posterior.
- Members: `sg-w-x-4-3-t`: 1–45 Hz, 4 components, levels 1–3, 155 features; `sg-w-x-6-3-t`: 1–45 Hz, 6 components, levels 1–3, 399 features; `sg-th-x-8-2-t`: 4–8 Hz, 8 components, levels 1–2, every 4th sample, 90 features; `sg-w-x-8-2-t`: 1–45 Hz, 8 components, levels 1–2, 90 features.
- Use: their posteriors are appended after LF6 as VOTE-ONLY members, equal vote 0.1875 each = 0.75 in total. They are not part of T3A, the prototype step, the personal heads or the participant identification. With their vote set to 0 the package returns the decisions of the same ZIP without them exactly (checked on the 14 public sessions).
- State (window count, alignment covariance sum, running feature sums) lives on the member object, is reset at each session (`reset_state`) and never crosses sessions. No labels, participant ids or metadata are used; the time channel is the sample index inside the window.
- Training (offline, public data only, deterministic, no random seed): `python scripts/k0g_fit.py --round all` = the recipe of the team's member scan (`scripts/g_scan.py`): all 2,655 public windows (10 participants, 14 sessions), EA per session with full-session statistics, PCA on the training band signal, per-session feature standardisation, logistic regression (class-balanced, C chosen from {0.001, 0.01, 0.1, 1} by 3-fold cross-validation grouped by participant: 0.001, 0.001, 0.01, 0.001). numpy 2.5.2, scikit-learn 1.9.1 (training only); fit time 54 s on one CPU core. Two independent fits give identical coefficients.
- Selection (declared): the four members are the top four of a pre-registered scan of new member families on the team's local rounds (public data, leave-participants-out), bundled with equal votes.

## H. WinPrior2 (`_WP2Adapter` in `lcm_lf.py`; `winprior2` in `lcm_lf_config.json`)
- **This ZIP: W = 144 (γ = 0.5 unchanged; `lcm_lf_config.json` `winprior2`): the soft class counts run over the last 144 windows of a session (slack a = 48). Same operator code as with W 36; only the number differs. W was chosen on the team's local leave-participants-out rounds (public data only). The order-risk numbers stated below were measured at W 36.**
- The last operator on the final class posterior of every window (after the adapted ensemble, the routing, LF6, the path-signature votes and the RawHead v2 vote): soft counts c = sum of the final posteriors BEFORE this operator of the previous n = min(t, W − 1) windows of the session (W = 144 in this ZIP), slack a = W / 3, E_k ← E_k ((n + 1) / 3 + a − c_k)^γ / mean, renormalised (γ = 0.5). It moves the decisions of a session slightly toward equal class counts over its last W windows (a prior that the three tasks occur about equally often within a session). Causal and label-free: it uses only the session's own past posteriors; its history holds the posteriors before the operator, so nothing feeds back; reset at every session; nothing crosses sessions. No training; W and γ are fixed numbers. Installed after the path-signature members by `lcm_lf.apply_winprior2` (called in `submission.py`). With γ = 0 the package returns the decisions without it exactly. Cost: well below 0.1 ms per window.
- Order risk (measured, stated truthfully): WinPrior2 assumes that the windows of a session arrive in their recorded order, so that the last W windows mix the three tasks. On the team's local leave-participants-out rounds (unrouted R5a2 + LF6 frame, 9 jobs x 3 seed sets, W 36, γ 0.5; results/tables/rb_wp2_all.md) it gave +0.32 points in recording order and +0.43 with whole runs shuffled, but **−0.10 when all windows of a session are fully shuffled** (2 of 10 unseen participants up). It loses under a full shuffle. The official description delivers chronological windows in BIDS run order.

## I. RawHead v2 vote member (`lcm_rh2.py`, `lcm_rh2_config.json`, `lcm_rh2_maps.npz`)
- **This ZIP: band-power features only (section K) and refit every 20 windows; where this section differs, section K takes precedence.**
- What it is: ONE vote-only member (kind "lf", vote 0.5, appended after the path-signature members): an in-session classifier on raw-signal features of the delivered window (covariance of the 4–40 Hz signal mapped to the tangent space at the session's mean covariance; log variance in 4–8 / 8–13 / 13–30 / 30–45 Hz; 8 time-bin means of the < 4 Hz signal), prefix z-scored, PCA to 20 dimensions (exact SVD) and a shrinkage linear discriminant (Ledoit–Wolf, least squares). The zero-phase Butterworth filters are applied as fixed 480 × 480 linear maps (`lcm_rh2_maps.npz`, computed from scipy `butter` + `sosfiltfilt` of the unit impulses; no fitted numbers).
- How it is trained: NOT offline — nothing in this member was fitted on any data before evaluation. Within each session it is refitted after 20, 40, 60, … windows on all windows of the session so far, with LABEL-FREE targets: the class of each window in the Sinkhorn-balanced (equal class shares) consensus of the ensemble's own non-classical members, read right after the personal-head step of the adapter (this member excluded). Its output for a window comes from the model fitted on EARLIER windows only; its temperature is matched to the classical members' posterior spread, and it is mixed with the uniform posterior by its running agreement with the consensus on earlier windows (weight clip((a − 0.40) / 0.25, 0, 1)). Uniform before the first fit.
- Routing: from the first window at which the known-participant routing fires (window ≥ 10 and identity posterior ≥ 0.5, the rule of `ExpertMix`), the member is uniform for the rest of the session and stops computing.
- Data: the delivered windows of the current session only; no labels, participant ids or metadata; all state is reset per session (copy.deepcopy + reset_state); nothing crosses sessions. numpy only.
- History cap: a refit uses at most the last 240 windows of the session (240 is above every public session length, 186–199 windows, so it changes nothing there; it only bounds the cost of a refit in a longer session).
- Robustness: any error inside this member gives the uniform posterior for that window (or keeps its previous model); it can never stop the submission. If the member cannot be installed at load time, the ZIP runs without it.
- Cost: measured in this package on the local round test stream (1 CPU thread): about 6.5–6.7 ms per window while it computes (mean; most windows ≈ 4.5 ms, a refit window more); it computes on unrouted sessions and on routed sessions only until the routing fires.
- Shipped `lcm_rh2.py` = src/track2_lcm/pkg_lcm_rh2.py + src/track2_lcm/pkg_lcm_rh2_wrap.py of the team repository at commit eea15447 (frozen copy), sha256 `c41625bf945cb621cbc338ac4a1ab267b538a6997ad4862508eaf9d4668ef8e2`.

## J. Relabel gate on the full member table (`lcm_gate.py`, `lcm_gate_config.json`, `xt3_ops.py`, `lcm_rlg_gpu.py`)
- jm's relabel gate (as in jm's / our earlier F2n and P2 packages): for sessions that the known-participant routing does NOT identify, the adaptation pipeline is replaced by the same pipeline with jm's relabel operator (`xt3_ops.PHead2`, jm's file): after the usual fit of the personal heads, the leave-one-out posteriors of the heads on the delivered windows are computed in closed form; the pseudo-label posterior of every delivered window becomes 0.5 x the ensemble consensus + 0.5 x the heads' leave-one-out posterior, the targets are recomputed and the heads refitted (3 rounds); the prototype step uses lam 3.0. Pseudo-labels come only from the model's own outputs on the delivered windows of the current session; no true label is used.
- Gate rule: per session both pipelines see every window until the routing first identifies the session (window index >= 10 and posterior of the top public participant >= 0.5); from that window on the session stays on the routed pipeline and the relabel pipeline is no longer stepped. A session that is never identified uses the relabel pipeline's output from window 10 on. Causal, label-free, reset per session.
- Here the gate is installed by `lcm_gate.py` AFTER all vote-only members are added, so both pipelines see every member (the ensemble, LF6, the path-signature members and the RawHead v2 member). The RawHead v2 member's in-session classifier (sections I and K) learns from the relabel pipeline's consensus; it is uniform from the first identified window on, as in section I.
- GPU form of the relabel operator (`lcm_rlg_gpu.PHead2G`, a subclass of `xt3_ops.PHead2`): the kernel-ridge fits of one fit step are solved together in one batched float64 call on the GPU; same arithmetic, self-test at load (1e-9), any GPU error -> the CPU operator for that fit (after three, for the run). This ZIP: `relabel_gpu` true.

## K. RawHead v2 on band-power features (`lcm_t1.py`; `kinds` in `lcm_rh2_config.json`)
- In this ZIP the RawHead v2 member of section I uses ONLY the band-power part of its features: the log variances in 4–8 / 8–13 / 13–30 / 30–45 Hz of every channel (`kinds` "bp"). The covariance tangent-space features and the < 4 Hz time-bin means of section I are not used. Everything else is as described in section I: prefix z-score, PCA to 20 dimensions, shrinkage LDA, label-free Sinkhorn-balanced consensus targets, temperature matching, agreement mix, uniform from the first routed window on, refit after 20, 40, 60, … windows (`every` 20).
- Code: `lcm_t1.py` (lcm) holds the head class for this setting and, at load time (before `lcm_rh2.wrap`), registers it in place of `lcm_rh2.py`'s class; `lcm_rh2.py` is unchanged. With `kinds` "all" (or absent) `lcm_t1.py` changes nothing.
- Selection (declared): chosen among pre-registered RawHead v2 variants on the team's local leave-participants-out rounds (public data only).

## W. 원기옥 additions (`lcm_wgk.py`, `lcm_wgk_config.json`, `pm_mix.py`, `final_pm.pt`; each piece has its own switch)
- Personal bundle-M classifiers (PMo; jm's work: `pm_mix.py` and `final_pm.pt` are jm's files, used unchanged): for every public participant, each of the 8
  bundle-M members (time-delay-covariance features -> logistic regression) has a second logistic regression fitted offline on that participant's own public
  windows (coefficients only; no training window or label is stored). On every window on which the known-participant routing routes the session
  (window index >= 10 and identification posterior >= 0.5), the final posterior (after WinPrior2) becomes (1 - w) E + w x the mean of the routed
  participant's 8 personal classifiers, w = 0.2. Sessions that are never routed are untouched. Switch `pmo` (enabled, w).
- One more path-signature vote member (`sgw43`): the posterior of the path-signature member `sg-w-x-4-3-t.ea.lr` of section E counted once more as a
  vote-only member with vote 0.125. No extra computation and no new fitted part. Switch `sgw43` (enabled, vote).
- LF6 total vote 0.5 (section A; `lcm_lf_config.json` `w_lf`) and the RawHead v2 member refitted every 20 windows (sections I and K; `lcm_rh2_config.json` `every`).
- Not included: the delayed first fit of the personal heads on identified sessions (D3) — it is not defined for the seeded personal heads of this build
  (switch `d3` off).
- All switches off restores the source build's configuration files exactly (code paths of the pieces are skipped).

## C. Data and method declaration
- Data: all models were trained only on the public PROTEUS release (NEMAR nm000290 v1.0.0; 10 participants, 14 sessions, 2,655 official windows),
  plus the two extra cue-locked crops of the same public trials described in A (three LF members). **No external dataset. No pretrained weights or
  foundation models.**
- Model: the 79-member ensemble on two causal alignments (Euclidean, log-Euclidean) described above + 6 FBCNetLF vote-only members (total vote 0.5); member-group votes of E1 / SP / A1 / C1 x 1.5 (section D); + 4 path-signature vote-only members (total vote 0.75, section E); + 1 RawHead v2 vote-only member (vote 0.5, section I; fitted within each session on label-free consensus targets, nothing fitted offline); seeded personal heads (section B); WinPrior2 last operator (section H; W = 144); jm's relabel gate on never-identified sessions (section J); RawHead v2 on band-power features (section K).
- Evaluation-time adaptation: causal (alignment, AdaBN, T3A, personal heads), from the delivered windows of the current session, with one
  addition: for sessions identified as a public participant, up to 200 class-balanced PUBLIC training windows of that participant (head features with
  their true labels, stored in the package) are added to the kernel-ridge history of the personal heads (section B). No label of any evaluation
  window is used; all session state is reset per session; no evaluation data crosses sessions.
- Known-participant routing: the session is compared with per-participant statistics of the 10 public participants; a routed session adds 4
  participant-specific networks trained offline on public data (weight 0.1) and seeds the personal heads (section B).
- Compute: about 3.2 GPU-hours on RTX 3090-class GPUs for all training stages (ensemble members 8,526 s, personal experts 1,610 s, LF6 1,242 s); path-signature members 54 s on one CPU core. Inference: the four path-signature members add about 4 ms per window on one CPU core (numpy; signature sums computed as matrix products), about +1–1.5 min over a sealed set of about 20,000 windows.
- Stored training-derived data: the seed tables of section B (head features and true labels of 1,908 public training windows, 32 heads); no external data; no pretrained weights or foundation models.

## F. File manifest (sha256 of every other file of this ZIP)

| file | bytes | sha256 |
|---|---|---|
| `RECEIPT_lcm_lf6.json` | 8,482 | `617dab148799172d4306e291e6b8bc1dced943da3e930fe368f5a17fddede6de` |
| `a1_feats.py` | 2,085 | `828f2df2f9e8a8046b85f5e944eca172ee13613fdca8eae833eedef600a6da90` |
| `c1_feats.py` | 7,428 | `027121acbf0b5a6fc7b985db4bed496f0a31345ae7dd9e5bc69f5c4c992c789f` |
| `e1_feats.py` | 4,803 | `59eebc7d6c5f6a40cb612cc310a12edf19c1a1795fcad1999f31d4b28ae67c45` |
| `final_bufmode.pt` | 1,297 | `b99cd1f5eefe8872cc43f592c0f0d939ed88eb85ed1852828f0e6426b2e363a8` |
| `final_lib.py` | 80,324 | `c58c8fd4f46644931f9742df66ee9a7918c9817c1ef1c57dbe6f972836f74a10` |
| `final_members.pt` | 103,994,681 | `3c15e7ba2d9683739d93f555cd5b0ee9bef1ef367d7d94f47f8cdd43cf01645e` |
| `final_pm.pt` | 1,473,395 | `2f91a6bbd23ea9980e062ccb3f06b89559f2b82c5a3353a2ed690c3a5eccb096` |
| `final_route.pt` | 274,774,703 | `8cfac1a7d25e2ea3bc01a1967a4117ee46ad47b03736074694a0f92af2449536` |
| `fx_tslr.py` | 834 | `8cd685b724f2a26e5484e82381d59bba13f6ce8583a20f40b9a7ca128a52c969` |
| `ident_tables.npz` | 1,893,378 | `f3103efb2248b18126210f23cb83238a293bba14c70c71437075e67a4200ac2e` |
| `lcm_gate.py` | 4,659 | `a91cacdd5d52d6d7b11bf7d0b20caade820ee6d8247e02ad01247eb88a0fa9a9` |
| `lcm_gate_config.json` | 187 | `f608c66505b02f919bc17e90d86d5fdb0531922393a334e975f5d504c6ad7a59` |
| `lcm_lf.py` | 20,238 | `a79faa7d98585827a5e0dc12f480f29abf621ddff13b24e69fa83823994a591a` |
| `lcm_lf_0.pt` | 95,932 | `f6342e1c9d2c39388f28522b0ae2e0acb5676ece3b7de35fe975c0ac78d8a49c` |
| `lcm_lf_1.pt` | 95,932 | `9b06c6bc549b8e32cf50365589202a8cb679e0625e8b077c8a129039ddb7b5d8` |
| `lcm_lf_2.pt` | 95,932 | `ca4dae1168365359c4a95b8fe2563d0f7ecfebe4165ac108df856b1e0b86ee73` |
| `lcm_lf_3.pt` | 95,932 | `6382697e951ec5e65692204be4d2dee18f791730457b3e415a23f40a9f50c0d8` |
| `lcm_lf_4.pt` | 95,932 | `10f4cb8b050b05cbc1f634eeba69e3cb02ad38061d8cb0a57fdf1a07ab429913` |
| `lcm_lf_5.pt` | 95,932 | `ad015bc2fe3c2d62331fd5473032c6f1cf3935dfa991130644b34afba57e5744` |
| `lcm_lf_config.json` | 1,014 | `d75a43a74a90a18c498eee05bbc4f9b9be3114973aea53f955833a7de8de8d0d` |
| `lcm_rh2.py` | 15,172 | `c41625bf945cb621cbc338ac4a1ab267b538a6997ad4862508eaf9d4668ef8e2` |
| `lcm_rh2_config.json` | 219 | `b0c5b5ec31a3c9db71cf29974d37d3b3e24d052c31120a8ff41010a1edc48669` |
| `lcm_rh2_maps.npz` | 9,248,166 | `d8fb04e1977f6c6f51361e9b6f371e53ab7febd521da496738ecedeb31923f9a` |
| `lcm_rlg_gpu.py` | 8,781 | `e8141399ffd967f9da525967200a4e6060cc4483f451076d1f11af41507cf767` |
| `lcm_sg.py` | 10,204 | `46484a45554a243528ecb1c1497f3f765056029960bcc27aa45dd69847bc9fec` |
| `lcm_sg_0.npz` | 9,514 | `1ffb5fdbb62a993532b61adce3ce1f343cb418e0fcc284d981455b6419c046e1` |
| `lcm_sg_1.npz` | 19,930 | `c012d73b12e5b1a7f93fd75aed96ffe53304fd6a25e824577fc0adfa4c976dbd` |
| `lcm_sg_2.npz` | 8,226 | `252af424a601e14cea6ebbf4110dfd5ca2d53109d1627108eebf709c166e907a` |
| `lcm_sg_3.npz` | 8,226 | `3bec10f3589622dc415c09ee5fc2d7963c9467d67907546a366b1fb2cb718361` |
| `lcm_sg_config.json` | 832 | `3a3a9c7ef0669e31523f1f1dda319b873a2b6b0dfe87e2fc3bcb49deebf2dcbe` |
| `lcm_sg_prior.npz` | 13,706 | `fc52bf4c2da31efda9d909da26efa5b32d16f151d769a11eb2e323e68304b6fa` |
| `lcm_t1.py` | 6,177 | `f207e54af988ff82425ae9910cd87c805eaff83a454c9eeb35cbce798e78bf6d` |
| `lcm_wgk.py` | 3,531 | `c13c4a796384d76795e28c4e7e8b3ffd8c0baf83b147118cb385da4dc3b04dca` |
| `lcm_wgk_config.json` | 249 | `e30d31aa066267a6c6143d6b6ac56cf06b7bb835959aeb1b3d33aac5dd840cf5` |
| `m_feats.py` | 3,362 | `a5a9d8c786b6917e757cbb44490741bec42e96a8d9465633ec872e2b92a0599a` |
| `pm_mix.py` | 3,260 | `4792e7ed1c83add04b18b58821b62576efb873aa852374f1aa22f10693b4b18c` |
| `sp_feats.py` | 1,162 | `62cb8585f65a86251e48a82e316edb298aba411438f043a3deb5c54eb4f4e855` |
| `submission.py` | 1,235 | `2fc5838420085cfbdc6380b98bbf7d8239f79076c7f2d9c608f5fee14fd9249c` |
| `tta_core.py` | 8,024 | `c5b895a3de4574ea10b787533be193f77d0237e8ec7e4e4f8edb703b4eb3c556` |
| `tta_ops.py` | 7,174 | `abc9715db85a95d47374e00fb4e9d8ba1a4353327f6a571bfcb833164f6554ad` |
| `tta_ops3.py` | 14,235 | `16dcef196a8ea0657177df14b38d6508f19f363d6ea8e18b8e80a9722a51ac4b` |
| `tta_ops_ra.py` | 16,574 | `e8cf211f58af1ab98e223e0e2bfdbd0f8520109cb146823eaf55f181233b9334` |
| `xr_ident_stream.py` | 18,336 | `e1868dff2eb540319aec026b16b37c9221473fa834295bf642b5815214d47df0` |
| `xt3_ops.py` | 9,674 | `c144ab468327f9a44f9cf9d047b4f5e28aa15d1ed104b5a8dafd2fab0cdac182` |
| `zoo.py` | 14,521 | `451daf55ad19c099076e789b64c3197d59def7bdc4f9be48327be2782246ff22` |
