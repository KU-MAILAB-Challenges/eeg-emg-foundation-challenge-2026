# Environments

| File | What it is |
|---|---|
| `requirements_train_frozen.txt` | `pip freeze` of the conda environment `ni26_track2` used for all base-pipeline training, packaging and local checks (Python 3.12.15, torch 2.14.1+cu126, CUDA 12.6 wheels, cuDNN 9.10.2, Ubuntu 22.04.3, NVIDIA driver 580.82.07), taken 2026-11-30 |
| `gpu_info_training_server.txt` | GPUs of the main training server (RTX 4090; two L40 were also used; one retraining ran on an RTX 3090) |

Key packages: torch 2.14.1+cu126, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, pyriemann 0.12, braindecode 1.8.1, mne 1.13.2,
neuralbench / neuralset 0.4.0, benchopt 1.10.0, pandas 3.0.6. Competition kit: `neural-interfaces26/2026-competition`, commit `442edcd`.

Inference: the ZIP imports `numpy`, `scipy`, `torch`, `braindecode` and the kit's `benchmark_utils`. On Codabench it ran in the
organisers' container; local replays (`src/train/scripts/codabench_replay.sh`) ran the kit's ingestion and scoring programs in the
training environment above. The official-image replays of the submitted ZIP were run (image `lionelyneuro/neural-compet:v3`,
as recorded in the notes; to be confirmed in the part).
