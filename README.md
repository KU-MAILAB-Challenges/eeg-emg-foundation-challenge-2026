# EEG/EMG Foundation Challenge 2026

<picture>
<source media="(max-width: 640px)" srcset="assets/challenge-hero-mobile.webp">
<img src="assets/challenge-hero.webp" width="1080" alt="Award winner at the NeurIPS 2026 Brain and Body Workshop. KU_MAILAB won Yneuro’s US$2,000 Best all-round performance award. Award-certificate ranks: 5th in EEG-to-Image Retrieval, 13th in Cross-Session BCI Decoding, and 12th in Sleep Onset Prediction.">
</picture>

**KU_MAILAB won Yneuro’s US$2,000 Best all-round performance award**, which recognizes combined performance across tracks. The EEG/EMG challenge at the **NeurIPS 2026 Foundation Models for the Brain and Body workshop** spans four tracks and a **US$20,000 prize pool**. [Official challenge](https://neural-interfaces26.github.io/) · [Prize program](https://neural-interfaces26.github.io/prizes.html) · [Workshop](https://brainbodyfm-workshop.github.io/)

<picture>
<source media="(max-width: 640px)" srcset="assets/challenge-partners-mobile.webp">
<img src="assets/challenge-partners.webp" width="1080" alt="Challenge hosts: Yneuro, Inria and UC San Diego. Track prize sponsors: Alljoined for EEG-to-image, Meta FAIR Brain and AI for BCI decoding, Muse for sleep onset and Meta Reality Labs for EMG-to-pose.">
</picture>

Yneuro, Inria and UC San Diego hosted the challenge. The track prize sponsors were Alljoined, Meta FAIR Brain & AI, Muse and Meta Reality Labs. [Challenge organizers](https://neural-interfaces26.github.io/organizers.html) · [Track sponsors and prizes](https://neural-interfaces26.github.io/prizes.html)

## Results

| Track | Award-certificate rank | Sealed leaderboard score |
| --- | :---: | --- |
| [EEG-to-Image Retrieval](tracks/track1_1056499/) | **5th** | **0.001368** subject-aggregated top-5 accuracy |
| [Cross-Session BCI Decoding](tracks/track2_1063077/) | **13th** | **0.839** cell-mean balanced accuracy |
| [Sleep Onset Prediction](tracks/track3_1063496/) | **12th** | **32.07 s** seen/unseen macro W-bMAE |

Team ranks follow the organizer-issued award certificate. The public board lists entries by participant and includes the Track 1 result under `jmokim`. The track READMEs report public-split and local validation scores. [Sealed leaderboard scores](https://github.com/neural-interfaces26/neural-interfaces26.github.io/blob/5655fa5a159fa269ef9944440ccd34c825208c71/exports/leaderboard/leaderboard.csv)

## Methods and lab contributions

### Track 1 · EEG-to-Image with SRT

We adapted MAILAB’s **Semantic Region-aware Transformer (SRT)** from [SeeEEG (ICCV Workshops 2025)](https://doi.org/10.1109/ICCVW69036.2025.00506) to the 32-channel Alljoined montage. SRT, CogCap and four REVE models learn to align EEG with DINOv2 image embeddings using device-aligned THINGS-EEG2 as additional training data. A same-participant push-apart penalty discourages clustering by participant.

[Method figure](tracks/track1_1056499/README.md#method) &emsp; [SRT implementation](tracks/track1_1056499/src/train/srt_track1.py) &emsp; [Audit results by encoder](tracks/track1_1056499/README.md#reproduction-check-2026-11-28)

### Track 2 · BCI Decoding with JMNet

**JMNet** uses a learnable Morlet filter bank and local and global convolutional branches from [Kim et al. (Expert Systems with Applications, 2024)](https://doi.org/10.1016/j.eswa.2024.123975). JMNet contributes to both causal alignment paths and supplies three of the four expert models for each recognized participant. The ensemble adapts online to incoming PROTEUS windows without evaluation labels.

[Method and JMNet figure](tracks/track2_1063077/README.md#method) &emsp; [JMNet implementation](tracks/track2_1063077/src/train/backbone/zoo.py#L102) &emsp; [Audit checks](tracks/track2_1063077/README.md#4-how-to-verify)

### Track 3 · Sleep Onset Prediction

We pretrained on public polysomnography (PSG) recordings mapped to Muse-like channels and fine-tuned on wearable EEG. Twelve models cover the last minute, several minutes of context and the full observed stream. Every five seconds the system pools and calibrates the time-to-first-N2 distributions and reports a weighted median.

[Method figure](tracks/track3_1063496/README.md#1-method) &emsp; [Training and packaging](tracks/track3_1063496/README.md#3-rebuilding-the-submission)

## Run or audit the code

Each track has its own source, configurations, environment requirements and a manifest. Obtain the EEG recordings and checkpoints separately, and use trusted local artifacts for replay. [Official tracks and data](https://neural-interfaces26.github.io/tracks.html) · [Competition kit](https://github.com/neural-interfaces26/2026-competition)

| Track | Run instructions | What you need |
| --- | --- | --- |
| **01** | [Setup and training](tracks/track1_1056499/README.md#commands)<br>[Command script](tracks/track1_1056499/configs/commands.sh)<br>[Manifest](tracks/track1_1056499/manifest.csv) | Alljoined-1.6M, THINGS-EEG2 and the original concept-index table. Set the original device map to match the submission path, or refit it and expect measured differences. |
| **02** | [Setup and training](tracks/track2_1063077/README.md#2-commands)<br>[Base commands](tracks/track2_1063077/configs/commands.sh)<br>[Extension commands](tracks/track2_1063077/ext/configs/commands.sh) | PROTEUS BIDS, the pinned kit and the two documented environments. Build the base before the extension. |
| **03** | [Setup and training](tracks/track3_1063496/README.md#3-rebuilding-the-submission)<br>[Job list](tracks/track3_1063496/configs/jobs_all.txt)<br>[Manifest](tracks/track3_1063496/manifest.csv) | Muse and the specified PSG data, the pinned kit and the GSSC dependency. Regenerate the correction table as part of training. |

This checkout has been checked for Python and Bash syntax and configuration parsing. Synthetic CPU checks also exercised the CogCap encoder, Track 2 posterior operations, and a sleep-onset model. The end-to-end training and sealed evaluations have not been repeated from this checkout.

## Team

[Jun-&#8288;Mo&nbsp;Kim](https://www.linkedin.com/in/jun-mo-kim-2b7163202/)&nbsp;(team&nbsp;lead)&emsp;[WooHyuk&nbsp;Choi](https://www.linkedin.com/in/woohyeok-choi-91b725285/)&emsp;[Yebin&nbsp;Choi](https://www.linkedin.com/in/yebin-choi-51601b30a/)&emsp;[Chang-&#8288;Min&nbsp;Lee](https://www.linkedin.com/in/changmin-lee-brightjade/)&emsp;[Nayun&nbsp;Kim](https://www.linkedin.com/in/nayun-kim-nk/)&emsp;[Doeun&nbsp;Choi](https://www.linkedin.com/in/choidoeun/)

## Citation and third-party sources

Cite [Neural Interfaces 2026](https://neural-interfaces26.github.io/) and the data and model sources listed in each track manifest. See the [third-party notes](docs/third-party.md) for versions and terms.

[2025 team repository](https://github.com/KU-MAILAB-Challenges/eeg-foundation-challenge-2025)
