# Track 1 · EEG-to-Image Retrieval

**Award-certificate rank: 5th.** The [sealed leaderboard](https://neural-interfaces26.github.io/leaderboard.html) reports **0.001368** subject-aggregated top-5 accuracy for the team’s `jmokim` entry. On the public Alljoined stimulus split, the submitted model scored **51.8%** top-5 in the [local audit](#reproduction-check-2026-11-28).

Submission **1056499** · `jm_ens6t2_20261115.zip` (SHA-256 `47a7e73418ed48dd5501c5cb22da62699d4f26949ce1076c9fe0c82f964d44f5`)

## Method

[![Track 1 method. Six EEG encoders learn the DINOv2 image space with contrastive alignment and a same-participant push-apart penalty. THINGS-EEG2 is aligned to Alljoined before training.](figures/eeg-image-method.png)](figures/eeg-image-method.png)

- **MAILAB’s SRT encoder.** The [Track 1 implementation](src/train/srt_track1.py) adapts the Semantic Region-aware Transformer from [SeeEEG (ICCV Workshops 2025)](https://doi.org/10.1109/ICCVW69036.2025.00506). It groups the 32 Alljoined electrodes into 13 regions and projects electrode- and region-level features into the 1,536-dimensional DINOv2 image space.
- **Cross-device training and contrastive alignment.** We combine Alljoined-1.6M (20 participants) and device-aligned THINGS-EEG2 (10 participants). Multi-positive InfoNCE aligns EEG with the corresponding image embedding. The push-apart penalty discourages excess similarity among embeddings of different images from the same participant.
- **Six encoders at inference.** One CogCap, one SRT and four pretrained REVE variants each encode a 32-channel, 120-sample window. Their L2-normalised outputs are summed with equal weights and used to rank candidate images by cosine similarity.

## Folder layout

| Path | Contents |
|---|---|
| `src/data_prep/` | `dump_arrays.py` (official epochs and DINOv2 targets from the kit's NeuralBench loader), `prep_things2.py` (THINGS-EEG2: 32 channels by name, image index), `t2_align.py` (fit of the device map) |
| `src/train/` | `dg_train_t2s.py` (training entry point, one run = one member) and the modules it imports |
| `src/submission/` | `build_final.py` (packaging), `submission.py` (byte-identical to the file in the submitted ZIP), `test_submission.py`, `replay_official.sh` |
| `configs/` | `commands.sh` (all commands in order), `final_jobs_as_run.txt` (job lines as run on 2026-11-15), `build.json` and `config.json` (hyper-parameters and seeds stored in the checkpoints / ZIP), `splits.json` |
| `artifacts/` (audit only) | Original device map and support table, excluded from this copy |
| `environment/` | Pinned training and inference environments |
| `manifest.csv` | Datasets, splits, pretrained model, artifacts and checkpoints with versions, links, licences and checksums |

## Data

1. Alljoined-1.6M (`Xu2025Alljoined`): all 20 participants, `stim_train` only (NeuralBench train + val splits,
   1,335,616 epochs, 16,540 images).
2. THINGS-EEG2 (`Gifford2022Large`): train + val splits of 10 participants (668,400 epochs of the same 16,540 images),
   the 32 channels shared with Alljoined, selected by name.

Both are read only through the competition kit, so preprocessing is the official NeuralBench image-task pipeline.
`stim_test` of Alljoined is used only for local checks; the test split of THINGS-EEG2 is never read.
Targets are the DINOv2-giant embeddings supplied by the kit; we compute no targets.

## Commands

The original device map and concept-index array are excluded from this review copy. Obtain the matching concept-index table privately and set `IMG_CONCEPT`. Set `THINGS2_MAP` to the original map for the submitted setup, or omit it to refit. The audit measured a lower score after refitting; see the table below. The runnable entry point is `configs/commands.sh`.


Run the command script from this folder after setting up the [training environment](environment/README.md) and using the kit to download both studies. The individual steps below document what the script does.

```bash
export KIT=/path/to/2026-competition
export ARR=/path/to/arrays                 # Preprocessed arrays, about 40 GB
export DATA=/path/to/data                  # Training data folder
export MODELS=/path/to/models              # Output checkpoint folder
export IMG_CONCEPT=/path/to/img_concept.npy
# Optional: use the original audit map. Leave unset to refit.
# export THINGS2_MAP=/path/to/things2_map_all.npz
bash configs/commands.sh
```

### 1. Data preparation

```bash
# official epochs and DINOv2 targets of both studies, as the kit's NeuralBench loader yields them
python src/data_prep/dump_arrays.py xu2025alljoined $ARR
python src/data_prep/dump_arrays.py gifford2022large $ARR

# training data folder = Alljoined arrays + THINGS-EEG2 (32 channels, train + val) + device map
mkdir -p $DATA
for f in X_train.npy X_val.npy X_test.npy meta_train.csv meta_val.csv meta_test.csv targets_dinov2.npy info.json; do ln -s $ARR/xu2025alljoined/$f $DATA/$f; done
cp "${IMG_CONCEPT:?}" "$DATA/img_concept.npy"
python src/data_prep/prep_things2.py $DATA      # writes things2_X32.npy, things2_meta.npz
if [[ -n "${THINGS2_MAP:-}" ]]; then cp "$THINGS2_MAP" "$DATA/things2_map_all.npz"; else python src/data_prep/t2_align.py "$DATA" all; fi
```

The device map was fitted with `python src/data_prep/t2_align.py $DATA all`. Use the original audit map for the submitted setup; see "Reproduction check" for what a refit changes.

### 2. Training (one command per member, seed 0, all participants)

```bash
T2=t2map=reref,t2scale=1
COMMON="--data $DATA --method base --extra things2 --round all --seed 0 --out $MODELS/../results_final --save_model $MODELS"
cd src/train
python dg_train_t2s.py --backbone cogcap --hp rep=3,$T2 --epochs 12 --bs 1024 $COMMON
python dg_train_t2s.py --backbone srt --hp rep=3,gate=full,$T2 --epochs 12 --bs 1024 $COMMON
python dg_train_t2s.py --backbone reve --hp rep=3,lr_enc=0.0001,$T2 --epochs 6 --bs 512 $COMMON
python dg_train_t2s.py --backbone reve --hp rep=3,lr_enc=0.0002,$T2 --epochs 6 --bs 512 $COMMON
python dg_train_t2s.py --backbone reve --hp rep=3,lr_enc=0.0003,$T2 --epochs 6 --bs 512 $COMMON
python dg_train_t2s.py --backbone reve --hp rep=3,lr_enc=0.0001,unnorm=1,$T2 --epochs 6 --bs 512 $COMMON
cd ../..
```

The shipped solver loads every entry in its configuration. The historical `JM-Ens3` string in the submission file is preserved for byte-level comparison. The submitted composition was the six members above.

The first run of a REVE member downloads `brain-bzh/reve-base` from Hugging Face.

### 3. Rebuilding and checking the submission

```bash
python src/submission/build_final.py --models $MODELS --data $DATA --out build --name jm_ens6t2 \
  --members "cogcap=cogcap+things2__base__rep3_t2*,srt=srt+things2__*,reve=reve+things2__base__rep3_lr_enc0.0001_t2*,reve2=reve+things2__base__rep3_lr_enc0.0002_*,reve3=reve+things2__base__rep3_lr_enc0.0003_*,reve4=reve+things2__base__rep3_lr_enc0.0001_unnorm1_*"
python src/submission/test_submission.py --zip build/jm_ens6t2.zip --ref build/ref.pt --data $DATA --official $KIT/benchmark_utils/metrics.py --trust-local-artifacts
# optional, official benchopt replay:
# PYB=<bin folder of the inference environment> bash src/submission/replay_official.sh build/jm_ens6t2.zip 0
```

`build/jm_ens6t2.zip` is the rebuilt submission; `test_submission.py` runs 27 checks and prints the official
`top5_acc_subject_agg` on the public `stim_test` split. The check executes code from the ZIP and the official metrics file and loads the reference checkpoint. Use artifacts you built or obtained from a trusted source.

### Members

All members: multi-positive InfoNCE (temperature 0.03) + 3 x same-participant push-apart penalty (`rep=3`), AdamW
(weight decay 0.01), OneCycleLR (5 % warm-up), no early stopping, last-epoch weights, seed 0. Augmentation on every window:
channel dropout 0.1, shift +-3 samples, amplitude 1 +- 0.2, Gaussian noise 0.1. THINGS-EEG2 windows are passed through the
device map and mixed proportionally (`t2map=reref,t2scale=1`).

| Tag in the ZIP | Backbone | Options (`--hp`) | Epochs | Batch | Peak learning rate | Initialisation |
|---|---|---|---|---|---|---|
| `cogcap` | CogCap (4.8 M) | `rep=3` | 12 | 1024 | 3e-4 | random |
| `srt` | SRT (14.6 M) | `rep=3,gate=full` | 12 | 1024 | 3e-4 | random |
| `reve` | REVE-base (88.6 M) | `rep=3,lr_enc=0.0001` | 6 | 512 | head 3e-4, encoder 1e-4 | `brain-bzh/reve-base`, fully fine-tuned |
| `reve2` | REVE-base | `rep=3,lr_enc=0.0002` | 6 | 512 | head 3e-4, encoder 2e-4 | same |
| `reve3` | REVE-base | `rep=3,lr_enc=0.0003` | 6 | 512 | head 3e-4, encoder 3e-4 | same |
| `reve4` | REVE-base | `rep=3,lr_enc=0.0001,unnorm=1` (prediction not normalised in the loss, no temperature) | 6 | 512 | head 3e-4, encoder 1e-4 | same |

### Device map (calibration artifact)

`t2_align.py` fits, on image-averaged responses of the shared training images, a lag (6 samples) and a matrix
W = diag(g)(I - 1 r^T) that re-references and rescales THINGS-EEG2 to Alljoined. It is applied to THINGS-EEG2 training windows
only; nothing of it is used at inference. 200 THINGS concepts (seed 2026) are left out of the fit for its own checks.

## Hardware and runtime

Original runs and the reproduction: two NVIDIA L40 (46 GB), three jobs per GPU, Intel Xeon Gold 6426Y, Ubuntu 22.04.

| Step | Time | Memory |
|---|---|---|
| `t2_align.py` | about 1 min | CPU |
| CogCap, 12 epochs | about 1 h | about 28 GB RAM per job (epochs held in RAM as float16) |
| SRT, 12 epochs | about 2.2 h | same |
| REVE, 6 epochs | 1.2 h alone on a GPU, 2.0 to 2.5 h when three jobs share one GPU | same; two jobs used about 16 GB GPU memory together |
| All six members on two L40 | about 3.5 h wall clock | |
| `build_final.py` + `test_submission.py` | about 20 min on one RTX 3090 | |

`dump_arrays.py` took 13 min (Alljoined) and 9 min (THINGS-EEG2) with the kit's preprocessing cache already built, 12 CPU workers,
no GPU; `prep_things2.py` about 5 min. Their output is about 30 GB.

## Reproduction check (2026-11-28)

Data preparation: `dump_arrays.py` (both studies) and `prep_things2.py` were rerun from this folder on 2026-11-29, starting
from the kit's preprocessing cache. All 18 array and metadata files and both THINGS-EEG2 files are sha256-identical to the
files the submitted models were trained on.

Training and packaging: we copied `src/` to an empty folder on the training server and reran the pipeline on those arrays.
Logs are available on request.
"Top-5" is the official `top5_acc_subject_agg` on the public `stim_test` split (20 participants x 200 images); these participants
are part of the training set, so the number is a consistency check, not a generalisation estimate.

Run A uses the submitted device map from the original audit package. Run B refits the map with `t2_align.py`.

| | Submitted | Run A (submitted map) | Run B (refitted map) |
|---|---|---|---|
| Ensemble ZIP, top-5 | 0.518 | 0.517 | 0.5055 |
| Ensemble ZIP, top-1 | 0.226 | 0.225 | 0.220 |
| `test_submission.py` checks | 27/27 | 27/27 | 27/27 |
| CogCap, top-5 % | 40.0 | 40.1 | 39.8 |
| SRT, top-5 % | 37.3 | 37.0 | 37.0 |
| REVE 1e-4, top-5 % | 49.7 | 49.7 | 50.1 |
| REVE 2e-4, top-5 % | 52.8 | 52.8 | 52.8 |
| REVE 3e-4, top-5 % | 53.1 | 53.1 | 52.4 |
| REVE 1e-4 `unnorm=1`, top-5 % | 52.6 | 52.6 | 30.5 |

- Run A: the four REVE checkpoints are bit-identical to the submitted ones (all 149 weight tensors). CogCap differs slightly
  (mean cosine of its reference predictions with the submitted model 0.9995). SRT differs more (0.942) at the same score;
  these two are not bit-deterministic on GPU.
- Run B: the refitted map has the same lag and a re-reference matrix that differs by about 2 % (relative Frobenius norm),
  because that matrix is fitted by 3,000 Adam steps on a poorly conditioned objective. Five members are unaffected. Member
  `reve4` (un-normalised loss) is sensitive to it: it barely learns in its first epoch and ends lower. A second run B of `reve4`
  gave the same log, so this is not run-to-run noise. In further first-epoch checks (2026-11-30) with maps refitted under
  different CPU thread counts, `reve4` failed in this way for 2 of 5 maps on the L40 and for 0 of 6 on an RTX 4090; with the
  submitted map it trained normally on both (52.6 % and 51.7 %).
- Set `THINGS2_MAP` to use the submitted map. The public-data refit remains available when this variable is unset.

## Notes

- Code state: `dg_train_t2s.py` is md5-identical to the copy that ran the six jobs (`110d3f0bb74bf6b2a6cc915bd3d123fe`).
  `eeg_aug.py` and `nb_track1.py` were edited after the final runs; run A shows that the current files still reproduce the
  submitted REVE weights exactly. `t2_align.py` is the version dated before the map was fitted.
- Paths: `KIT`, `ARR` and `PYB` are read from the environment. Legacy experimental options under `src/train/` use local defaults and are outside the final recipe.
- The training script contains many options from our experiments; only those in the table above were used.
- `configs/final_jobs_as_run.txt` also lists a seventh run (`unnorm=1,utau=4` CogCap) that is not part of the submitted
  ensemble.
- Bit-identical REVE weights were obtained on the same server and environment as the original runs; other hardware or
  library versions were not tested.
- Model selection used five validation rounds (`configs/splits.json`, options `--round a1..a5 --holdout 200`); those models
  are not part of the submission.
