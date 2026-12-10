# EEG/EMG Foundation Challenge 2026

<img src="https://raw.githubusercontent.com/KU-MAILAB-Challenges/.github/main/profile/assets/challenge-results-2026.svg" width="1080" alt="NeurIPS 2026 Brain and Body Workshop. KU_MAILAB won Yneuro’s Best all-round performance award. The team placed 5th in EEG-to-Image, 13th in BCI Decoding, and 12th in Sleep Onset Detection.">

[Official challenge](https://neural-interfaces26.github.io/) · [Tracks and data](https://neural-interfaces26.github.io/tracks) · [Awards](https://neural-interfaces26.github.io/prizes) · [Competition kit](https://github.com/neural-interfaces26/2026-competition) · [2025 team repository](https://github.com/KU-MAILAB-Challenges/eeg-foundation-challenge-2025)

## Results and methods

| Track | Rank | Team approach | Recorded score |
| --- | :---: | --- | --- |
| [**01 · EEG-to-Image**](tracks/track1_1056499/) · 1056499 | **5th** | One CogCap, one SRT and four REVE models predict DINOv2 image embeddings. Trained on about 2.0M windows using Alljoined-1.6M, auxiliary THINGS-EEG2, and a cross-device alignment map. | **0.518** top-5, public stimulus split |
| [**02 · BCI Decoding**](tracks/track2_1063077/) · 1063077 | **13th** | A 79-member base ensemble with two causal alignments, label-free session adaptation and participant-specific experts. The extension adds FBCNetLF, path-signature features, RawHead v2 and a relabel gate. | **75.74%** cell-mean balanced accuracy, local replay |
| [**03 · Sleep Onset Detection**](tracks/track3_1063496/) · 1063496 | **12th** | Twelve models estimate time to first N2 sleep from streaming Muse EEG. The ensemble combines nine distribution heads, two window models and one sequence model. | **32.07** weighted balanced MAE, sealed evaluation |

The ranks are recorded in the organizer-issued winner’s certificate. The recorded scores come from three evaluation settings. Track 1’s public stimulus score and Track 2’s local replay score are shown alongside the sealed Track 3 result with their split labels.

## Run or audit the code

Each track has its own source, configurations, environment requirements and a manifest. **The repository contains no EEG recordings or model checkpoints.** The original training and audit records are documented with the track instructions.

| Track | Run instructions | What you need |
| --- | --- | --- |
| **01** | [Setup and training](tracks/track1_1056499/README.md#commands) · [Command script](tracks/track1_1056499/configs/commands.sh) · [Manifest](tracks/track1_1056499/manifest.csv) | Alljoined-1.6M, THINGS-EEG2 and the original concept-index table. Set the original device map to match the submission path, or refit it and expect measured differences. |
| **02** | [Setup and training](tracks/track2_1063077/README.md#2-commands) · [Base commands](tracks/track2_1063077/configs/commands.sh) · [Extension commands](tracks/track2_1063077/ext/configs/commands.sh) | PROTEUS BIDS, the pinned kit and the two documented environments. Build the base before the extension. |
| **03** | [Setup and training](tracks/track3_1063496/README.md#3-rebuilding-the-submission) · [Job list](tracks/track3_1063496/configs/jobs_all.txt) · [Manifest](tracks/track3_1063496/manifest.csv) | Muse and the specified PSG data, the pinned kit and the GSSC dependency. Regenerate the correction table as part of training. |

This weight-free release has been checked for Python and Bash syntax and configuration parsing. Synthetic CPU checks also exercised the CogCap encoder, Track 2 posterior operations, and a sleep-onset model. The end-to-end training and sealed evaluations have not been repeated from this checkout.

## Challenge organizers and sponsors

<img src="https://raw.githubusercontent.com/KU-MAILAB-Challenges/.github/main/profile/assets/2026-partners.svg" width="1000" alt="Challenge hosts: Yneuro, Inria and UC San Diego. EEG track prize sponsors: Alljoined, Meta FAIR Brain &amp; AI and Muse.">

[Organizers](https://neural-interfaces26.github.io/organizers) · [Prize sponsors](https://neural-interfaces26.github.io/prizes) · [Brain and Body Workshop](https://brainbodyfm-workshop.github.io/)

## Team

**Jun-Mo Kim · WooHyuk Choi · Yebin Choi · Chang-Min Lee · Nayun Kim · Doeun Choi**

## Citation and third-party sources

Cite [Neural Interfaces 2026](https://neural-interfaces26.github.io/) and the data and model sources listed in each track manifest. See the [third-party notes](docs/third-party.md) for versions and terms.
