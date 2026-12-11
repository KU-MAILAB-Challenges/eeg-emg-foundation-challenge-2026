# Track 1 · EEG-to-Image Retrieval

**5th on the award certificate** · **0.001368** subject-aggregated top-5 on the sealed leaderboard · submission **1056499**

## Task and data

Rank candidate images from a single 32-channel Alljoined-1.6M EEG epoch. The sealed evaluation holds out both participants and images. Our training also uses THINGS-EEG2.

<a href="https://neural-interfaces26.github.io/tracks.html#track-1"><img src="figures/official-task.png" width="760" alt="Organizer diagram showing a single EEG epoch, the candidate image gallery and top-5 retrieval."></a>

[Official task and animation](https://neural-interfaces26.github.io/tracks.html#track-1) · [Alljoined-1.6M](https://nemar.org/dataset/nm000134) · [THINGS-EEG2](https://nemar.org/dataset/nm000232)

## Method

<a href="figures/eeg-image-method.png"><img src="figures/eeg-image-method.png" width="760" alt="Award presentation overview showing device alignment, the six EEG encoders, the training objective and top-5 retrieval."></a>

- **Training.** Align THINGS-EEG2 to the 32-channel Alljoined montage and train each encoder against DINOv2 image embeddings. The loss discourages embeddings of different images from clustering by participant.
- **Retrieval.** Normalize and sum embeddings from CogCap, MAILAB’s SRT and four REVE models, then rank images by cosine similarity. [SRT implementation](src/train/srt_track1.py) · [SeeEEG paper](https://doi.org/10.1109/ICCVW69036.2025.00506)

## Commands

Set up the [training environment](environment/README.md) and use the competition kit to obtain Alljoined-1.6M and THINGS-EEG2. Run from this folder.

```bash
export KIT=/path/to/2026-competition
export ARR=/path/to/preprocessed-arrays
export DATA=/path/to/training-data
export MODELS=/path/to/checkpoints
export IMG_CONCEPT=/path/to/img_concept.npy
bash configs/commands.sh
```

Obtain the Alljoined concept-index file for `IMG_CONCEPT`. To reproduce the submitted calibration, set `THINGS2_MAP` to the original device map. Leaving it unset refits the map from the training data.

The [run script](configs/commands.sh) prepares the data, trains all six encoders and writes `build/jm_ens6t2.zip`. It also tests that ZIP on the public stimulus split. Dependencies, split versions and checksums are in the [manifest](manifest.csv).

## Reproduction check (2026-11-28)

On the public Alljoined stimulus split, the submitted model scored **51.8%** top-5. The audit obtained **51.7%** with the submitted device map and **50.55%** with a refitted map. This split holds out images from the same participants. [Original audit record](https://github.com/KU-MAILAB-Challenges/eeg-emg-foundation-challenge-2026/blob/b3f64c621f13b86c0f43b27986ee44f0efc383a0/tracks/track1_1056499/README.md#reproduction-check-2026-11-28)
