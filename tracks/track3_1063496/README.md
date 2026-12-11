# Track 3 · Sleep Onset Prediction

**12th on the award certificate** · **32.07 s** sealed seen/unseen macro weighted binned mean absolute error (W-bMAE) · submission **1063496**

## Task and data

Predict the seconds remaining to the first N2 sleep epoch as five-second chunks of four-channel Muse EEG arrive. The evaluation uses new nights from seen and unseen participants.

<a href="https://neural-interfaces26.github.io/tracks.html#track-3"><img src="figures/official-task.png" width="760" alt="Organizer diagram showing wearable Muse EEG and time to the first N2 sleep epoch."></a>

[Official task and animation](https://neural-interfaces26.github.io/tracks.html#track-3) · [Interaxon 2026 Muse](https://nemar.org/dataset/nm000287)

## Method

<a href="figures/sleep-onset-method.png"><img src="figures/sleep-onset-method.png" width="760" alt="Award presentation overview showing PSG-to-Muse transfer, three temporal scales and probabilistic time-to-N2 prediction."></a>

- **Transfer.** Pretrain EEG encoders on PhysioNet 2018 and HMC polysomnography mapped to Muse-like channels. Fine-tune them on Muse EEG and train causal context heads.
- **Ensemble.** Combine two models for the last minute, nine heads for longer context and one GRU for the observed stream.
- **Readout.** Pool their time-to-N2 distributions, apply the calibration fitted on public data and return a weighted median. [Member configuration](configs/ensemble.json) · [Streaming solver](src/submission.py)

## Rebuilding the submission

From this track folder, set up the environment, the pinned competition kit and the GSSC dependency.

```bash
conda create -n t3 python=3.12.14 pip -y
conda activate t3
python -m pip install -r environment/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126

export T3_ROOT=/absolute/path/to/track3-work
mkdir -p "$T3_ROOT/ext"
git clone https://github.com/neural-interfaces26/2026-competition "$T3_ROOT/competition"
git -C "$T3_ROOT/competition" checkout 2b53aec91c111f8b5423b6674f096c48cc1a99af
python -m pip download gssc==0.0.9 --no-deps -d "$T3_ROOT/ext"
unzip -q "$T3_ROOT/ext/gssc-0.0.9-py3-none-any.whl" -d "$T3_ROOT/ext/gssc"
source environment/env.sh
cd "$T3_ROOT"
```

Prepare [Muse v1.0.0](https://nemar.org/dataset/nm000287) in the kit and build the Muse and PSG caches.

```bash
python -m pip install nemar-py==0.3.3
(cd competition && benchopt prepare tracks/sleep_onset -d Interaxon2026Muse)
python "$T3_SRC/data.py"
python "$T3_SRC/data.py" psg
python "$T3_SRC/data.py" psgstage
```

Run the [job list](configs/jobs_all.txt) on the available GPUs. It trains the encoders, context heads and sequence model, fits the correction table from out-of-fold predictions and builds `submissions/c16_pdl.zip`.

```bash
python "$T3_SRC/gpu_queue.py" "$T3_SRC/../configs/jobs_all.txt" --gpus 0
```

Set `--gpus` to the desired device IDs from `nvidia-smi`. The full audit used about 26 RTX 3090 GPU-hours. The [manifest](manifest.csv) lists data sources and artifact checksums. [Original audit and optional checkpoint rebuild](https://github.com/KU-MAILAB-Challenges/eeg-emg-foundation-challenge-2026/blob/b3f64c621f13b86c0f43b27986ee44f0efc383a0/tracks/track3_1063496/README.md#35-optional-rebuild-with-the-original-audit-checkpoints)
