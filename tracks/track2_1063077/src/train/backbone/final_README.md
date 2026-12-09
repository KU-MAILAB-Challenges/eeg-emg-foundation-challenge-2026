# Track 02 final submission — FX65 ensemble + label-free test-time adaptation (v2a)

## Method (inference, per session, causal and label-free)
1. **Causal Euclidean alignment**: each incoming window is whitened with the running covariance of the session's windows
   so far (prior = mean training covariance, weight of 8 windows).
2. **AdaBN**: every network re-estimates its BatchNorm statistics on a buffer of the last 16 aligned windows (momentum 0.05).
3. **65 members** produce class probabilities:
   - 49 time-domain CNNs (braindecode ShallowFBCSPNet, FBCNet; JMNet = learnable Morlet filter bank, Kim et al. 2024):
     5 sets of {Shallow, FBCNet, JMNet} teachers trained with participant-domain generalisation (Fourier-amplitude mixing,
     MixStyle) + a JMNet student distilled from them; 3 sets with wider JMNet and a "halfmask" student; a student distilled
     from 9 teachers; 3 wide halfmask students; 12 segment models (cue+1–3 s or +3–5 s only); 1 privileged-distillation
     student (sees cue+1–3 s, taught by full-window teachers).
   - 12 transform members: STFT log-power image → 2D CNN (×5), Morlet scalogram → 2D CNN (×3), differential-entropy node
     features + learnable-adjacency Chebyshev graph convolution (DGCNN, ×3), DE time course → 1D CNN (×1); the transform is
     a fixed first layer, so steps 1–2 apply unchanged.
   - 4 classical members: filter-bank tangent space, Welch log-PSD, filter-bank CSP log-variance, imaginary coherence;
     per-session causal feature standardisation; multinomial logistic regression (applied with numpy).
4. **Test-time adaptation "v2a"** (`tta_core.py`, `tta_ops.py`), within the session only:
   T3A prototypes for the JMNet-family and transform members with pseudo-labels from the plain ensemble consensus →
   Sinkhorn-balanced session prototypes with a temperature matched to each member's own sharpness (mixed 25 %) →
   group-weighted average (full-window 1, cue+1–3 s 0.3, cue+3–5 s 0.15, privileged student 0.15, wide students 0.5,
   transform 0.75, classical 0.75) → soft class-prior correction (running mean of the session's posteriors, 30 pseudo-counts).
All state is reset at each session (`reset_state`); no labels, participant ids or metadata are used.

## Training (offline)
- Data: the public PROTEUS release only (all 10 participants, all 14 sessions; the official 41-channel, 120 Hz,
  cue+1–5 s windows). **No external data, no pretrained models.**
- Per-session Euclidean alignment; augmentation (amplitude scaling, circular time shift, channel dropout, noise);
  AdamW 1e-3 / weight decay 0.05, OneCycle, 3,000 steps, batch 64, label smoothing 0.1; students: 0.5 CE + 0.5 × 4 × KL to
  the teachers' T = 2 probabilities, session mini-batches.
- Code: `backbone/final_train.py` (re-runs the exact functions and seeds used on our validation rounds with the full
  training set), `backbone/final_pack.py` (builds this folder). Compute: ≈ 1.5 GPU-hours on RTX 3090 / A6000-class GPUs.

## Verification
The same packer applied to one of our validation rounds (models trained without the held-out participants) reproduces
the validation result exactly through the official streaming evaluation (`benchmark_utils.streaming.predict_streams`):
70.4998 % = 70.4998 %, 0 of 1,330 window predictions different. Validation (9 rounds × 3 seed sets, held-out
participants + later sessions): 73.56 % cell-mean balanced accuracy.

## Files
`submission.py` (Solver) · `final_lib.py` (inference code, cut verbatim from the validated sources) · `zoo.py` (JMNet and
backbone builders) · `tta_core.py`, `tta_ops.py` (adaptation) · `fx_tslr.py` (tangent-space features) ·
`final_members.pt` (weights of the 65 members, ensemble weights, alignment prior).
