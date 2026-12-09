# Environments of the extension parts

## Training / fitting / packaging (all extension parts)
- Conda env `eeg_challenge_track2_nb04` (created 2026-10-14 as a clone with the NeuralBench 0.4.0 stack; path `work/legacy/conda_envs/eeg_challenge_track2_nb04`).
- `versions.txt`: Python 3.13.3, torch 2.11.0+cu126, CUDA 12.6, cuDNN 91002 (9.10.2), numpy 2.5.2, scipy 1.18.1, scikit-learn 1.9.1; NVIDIA driver 535.183.01.
- `pip_freeze_eeg_challenge_track2_nb04.txt` (`pip freeze --all`, 229 lines), `conda_explicit_eeg_challenge_track2_nb04.txt` (`conda list --explicit`). Taken 2026-11-30.
- The LF6 job provenance (2026-10-19) records torch 2.11.0+cu126, braindecode 1.8.1, numpy 2.5.2, sklearn 1.9.1 (`configs/jobs_lf6/*/provenance.json`) — equal to today.
  For the other parts the library versions at run time are not recorded; every re-run with today's environment reproduced the files bit for bit.
- GPUs: `nvidia-smi-L.txt` (8 × NVIDIA GeForce RTX 3090 24 GB). GPU work of the extension parts: LF6 training and the seed tables (RTX 3090). Everything else ran on CPU.
- CPU: `cpu.txt` (2 × Intel Xeon Gold 6226R, 64 logical CPUs). OS Linux 5.4.0-216 (glibc 2.31).
- The window sets were built with the same env (manifests record NeuralBench 0.4.0, torch 2.11.0+cu126, Python 3.13.3).

## Inference
- Official worker image `lionelyneuro/neural-compet:v3`, digest `sha256:4bf19b50dca0eccbfcb72db63a06a006630ac7b9e1680adc0cf5e1697cae6484`,
  local image id `sha256:3c2620c3…1358` (`inference_image_inspect.txt`). Used for a local check of the submitted ZIP.
- Inside the image: Python 3.12.15, torch 2.14.1+cu130, CUDA 13.0, cuDNN 92400 (`versions_inference_image.txt`); `pip_freeze_inference_image_neural-compet_v3.txt`
  (taken 2026-11-30 with `docker run --rm --network none … pip freeze --all`).
