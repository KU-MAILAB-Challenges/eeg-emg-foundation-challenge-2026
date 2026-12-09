# Track 02 final submission — v4: two-alignment ensemble (53 members) + label-free test-time adaptation (v2a)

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
{PERS}All state is reset at each session (`reset_state`); no labels, participant ids or metadata are used.

## Training (offline)
- Data: the public PROTEUS release only (all 10 participants, all 14 sessions; the official 41-channel, 120 Hz,
  cue+1–5 s windows). **No external data, no pretrained models.**
- Per-session alignment of the member's kind (EA, or log-Euclidean re-centring with the session's mean log-covariance);
  augmentation (amplitude scaling, circular time shift, channel dropout, noise); AdamW 1e-3 / weight decay 0.05,
  OneCycle, 3,000 steps, batch 64, label smoothing 0.1; students: 0.5 CE + 0.5 × 4 × KL to the teachers' T = 2
  probabilities (teachers: EA Shallow/FBCNet/JMNet sets), session mini-batches.
- Code: `backbone/final_train.py` (exact functions and seeds of our validation rounds, full training set; step `rie` =
  `backbone/xmix.py` Riemannian groups), `backbone/final_pack4.py` (builds this folder). Compute ≈ 2 GPU-hours.

## Validation and verification
- Design chosen on validation rounds p1–p6 and pre-registered before scoring rounds p7–p9 once (9 rounds × 3 seed sets;
  held-out participants + later sessions): {VALID}
- {VERIFY}

## Files
`submission.py` (Solver) · `final_lib.py` (inference code, cut verbatim from the validated sources) · `zoo.py` (JMNet and
backbone builders) · `tta_core.py`, `tta_ops.py`, `tta_ops3.py` (adaptation) · `fx_tslr.py` (tangent-space features) ·
`final_members.pt` (weights of the 53 members, ensemble weights, alignment priors).
