# Third-party sources

The track manifests record source versions, roles and checksums. Follow the terms at the pinned sources.

| Source | Where used | Release review |
| --- | --- | --- |
| CogCap / CognitionCapturer | Track 1 CogCap member | Confirm the exact upstream files and revision for `cogcap_copy.py` and the copied submission definitions. Check any NICE and ATM code carried through this lineage. |
| SRT and NICE | Track 1 SRT member and experimental references | Confirm original repositories, revisions and license for each derived file. The audit names the architectures but does not establish permissions for every file. |
| [REVE-base](https://huggingface.co/brain-bzh/reve-base), [REVE positions](https://huggingface.co/brain-bzh/reve-positions) | Track 1 initialization and montage | Follow REVE Responsible Use License v1.0 and get weights and positions from upstream. Check code and model terms separately. |
| [DINOv2](https://huggingface.co/facebook/dinov2-giant) | Track 1 image targets supplied through the kit | Keep target arrays out of the release. |
| [Competition kit](https://github.com/neural-interfaces26/2026-competition), NeuralBench and Braindecode | Data loading, official scoring, neural network blocks | Preserve pinned manifests. Review copied functions and notices, including the TCFormer header mentioned in the Track 3 manifest. |
| [GSSC 0.0.9](https://pypi.org/project/gssc/0.0.9/) | Track 3 sleep-stage features and inference | Upstream identifies AGPL-3.0. Preserve `LICENSE_GSSC.txt` and `NOTICE_GSSC.txt`. Review the embedded model code with the lab before choosing release scope and project license. |
| [Alljoined-1.6M](https://doi.org/10.82901/nemar.nm000134), [THINGS-EEG2](https://osf.io/3jk45/), [PROTEUS](https://doi.org/10.82901/nemar.nm000290), [Muse](https://nemar.org/dataexplorer/detail?dataset_id=nm000287) and external PSG datasets | Training and calibration | Retrieve from original providers. No EEG samples, images, raw participant/window metadata, model weights or derived array files are included. Track 3 external data details are in its manifest. |

Track 2 preserves pseudonymous PROTEUS BIDS paths and split configuration for evaluation. Confirm redistribution of that file separately before making the repository public.
