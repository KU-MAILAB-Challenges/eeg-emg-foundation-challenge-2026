# Track 2 · Cross-Session BCI Decoding

**13th on the award certificate** · **0.839** cell-mean balanced accuracy on the sealed leaderboard · submission **1063077**

## Task and data

Decode three cued commands from four-second PROTEUS EEG windows: motor imagery, mental subtraction and word generation. The evaluation covers later sessions and new participants.

<a href="https://neural-interfaces26.github.io/tracks.html#track-2"><img src="figures/official-task.png" width="760" alt="Organizer diagram showing PROTEUS EEG from a later session and the three BCI commands."></a>

[Official task and animation](https://neural-interfaces26.github.io/tracks.html#track-2) · [PROTEUS](https://nemar.org/dataset/nm000290)

## Method

<a href="figures/bci-method.png"><img src="figures/bci-method.png" width="760" alt="Award presentation overview showing the paired alignment paths, weighted ensemble, session adaptation and participant-aware routing."></a>

- **Align and decode.** Classifiers on Euclidean and log-Euclidean alignment paths vote across model families. MAILAB’s JMNet contributes to both paths. [JMNet architecture](figures/jmnet-backbone.png) · [Paper](https://doi.org/10.1016/j.eswa.2024.123975)
- **Adapt and route.** The ensemble updates on incoming EEG without evaluation labels. Recognized participants receive a mix of the general ensemble and their personal experts. Public-training features and labels initialize their session heads. [Submitted data and method declaration](ext/configs/zip/README_package.md#c-data-and-method-declaration)

## Commands

Prepare the [base environment](environment/README.md), the [extension environment](ext/environment/README.md) and public [PROTEUS](https://nemar.org/dataset/nm000290). Place the competition kit at `src/train/2026-competition` on commit `442edcd`. The NeuralBench config points `DATA_DIR`, `CACHE_DIR` and `SAVE_DIR` to the data, cache and results directories under `src/train`.

From this track folder, run the base stage followed by the extension.

```bash
cd src/train
export NEURALBENCH_CONFIG=/absolute/path/to/neuralbench-config.json
export CUDA_VISIBLE_DEVICES=0
PY=/absolute/path/to/base-env/bin/python bash ../../configs/commands.sh

export W=/absolute/path/to/extension-work
export DATA=/absolute/path/to/proteus-bids
PY=/absolute/path/to/extension-env/bin/python bash ../../ext/configs/commands.sh
```

The [base script](configs/commands.sh) builds the window cache and trains and packages the main ensemble. The [extension](ext/README.md) builds the extra voters and support tables, then writes `PROTEUS_wgkh1s_rlg_dbp_w144_jm.zip` under `W`.

## Verify

Use the [file map](configs/file_map.csv) for submission checksums and the [manifest](manifest.csv) for dataset and checkpoint provenance. [Replay the packaged solver](src/train/scripts/codabench_replay.sh) using the kit’s prepared warm-up data. [Original audit record](https://github.com/KU-MAILAB-Challenges/eeg-emg-foundation-challenge-2026/blob/b3f64c621f13b86c0f43b27986ee44f0efc383a0/tracks/track2_1063077/README.md#4-how-to-verify)
