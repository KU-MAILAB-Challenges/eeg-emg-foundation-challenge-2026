# EEG/EMG Foundation Challenge 2026

## Award winner · Best all-round performance

**KU_MAILAB won Yneuro’s US$2,000 cross-track award** and placed in the **top 6% in each of the three EEG tracks**. [Award criteria](https://neural-interfaces26.github.io/prizes.html) · [NeurIPS 2026 workshop · Foundation Models for the Brain and Body](https://brainbodyfm-workshop.github.io/)

<picture>
<source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/KU-MAILAB-Challenges/.github/main/profile/assets/challenge-highlights-2026-mobile.svg">
<img src="https://raw.githubusercontent.com/KU-MAILAB-Challenges/.github/main/profile/assets/challenge-highlights-2026.svg" width="1080" alt="NeurIPS 2026 Foundation Models for the Brain and Body workshop. KU_MAILAB won Yneuro’s US$2,000 Best all-round performance award. The team placed in the top 3.0% in EEG-to-Image (5 of 168 teams), top 4.3% in BCI Decoding (13 of 299), and top 5.8% in Sleep Onset Detection (12 of 206).">
</picture>

We adapted two MAILAB models for the challenge, **SRT** for EEG-to-image retrieval and **JMNet** for cross-session BCI decoding. Our third entry predicted sleep onset from wearable EEG.

[Official&nbsp;challenge](https://neural-interfaces26.github.io/)&emsp;[Tracks&nbsp;and&nbsp;data](https://neural-interfaces26.github.io/tracks)&emsp;[Awards](https://neural-interfaces26.github.io/prizes)&emsp;[Competition&nbsp;kit](https://github.com/neural-interfaces26/2026-competition)&emsp;[2025&nbsp;team&nbsp;repository](https://github.com/KU-MAILAB-Challenges/eeg-foundation-challenge-2025)

## Results

| Track | Team standing | Measured performance |
| --- | :---: | --- |
| [EEG-to-Image](tracks/track1_1056499/) | **Top 3.0%** (5/168) | **51.8%** top-5 retrieval accuracy on the public stimulus split |
| [BCI Decoding](tracks/track2_1063077/) | **Top 4.3%** (13/299) | **75.74%** cell-mean balanced accuracy in local validation of the 53-member ensemble with personal heads |
| [Sleep Onset Detection](tracks/track3_1063496/) | **Top 5.8%** (12/206) | **32.07 s** weighted binned mean absolute error on the sealed evaluation |

The organizer’s award certificate records the team ranks. The [sealed leaderboard](https://neural-interfaces26.github.io/leaderboard.html) supplies the team counts, with each team counted once per track and the Track 1 entry under `jmokim` grouped with KU_MAILAB. Percentages are rank divided by the number of ranked teams. The scores in the table describe different evaluation settings.

## Methods and lab contributions

### Track 1 · EEG-to-Image with SRT

The **Semantic Region-aware Transformer (SRT)** from [SeeEEG (ICCV Workshops 2025)](https://doi.org/10.1109/ICCVW69036.2025.00506) combines electrode- and region-level representations. We adapted its regional grouping to the 32-channel Alljoined montage and trained it to predict DINOv2 image embeddings, using device-aligned THINGS-EEG2 as auxiliary training data. The submission pools the normalized predictions of six equally weighted encoders (one SRT, one CogCap and four REVE variants).

[SRT implementation](tracks/track1_1056499/src/train/srt_track1.py) &emsp; [Audit results by encoder](tracks/track1_1056499/README.md#reproduction-check-2026-11-28)

### Track 2 · BCI Decoding with JMNet

**JMNet** uses a learnable Morlet filter bank and local and global convolutional branches from [Kim et al. (Expert Systems with Applications, 2024)](https://doi.org/10.1016/j.eswa.2024.123975). We used JMNet variants on both causal alignment paths (Euclidean and log-Euclidean) of the 79-member base ensemble. JMNet also supplied three of the four personalized expert models trained for each training participant. At inference, the pipeline adapts to incoming PROTEUS windows without labels and routes recognized participants to their experts.

[JMNet implementation](tracks/track2_1063077/src/train/backbone/zoo.py#L102) &emsp; [Pipeline and audit checks](tracks/track2_1063077/README.md#4-how-to-verify)

### Track 3 · Sleep Onset Detection

We pretrained on public PSG recordings with Muse-like channels and fine-tuned on wearable Muse EEG. Twelve models capture local EEG state, several minutes of context, or the full observed stream. Every five seconds the system pools and calibrates the time-to-first-N2 distributions, then reports their weighted median.

[Training and inference](tracks/track3_1063496/README.md#1-method)

## Run or audit the code

Each track has its own source, configurations, environment requirements and a manifest. **The repository contains no EEG recordings or model checkpoints.** The original training and audit records are documented with the track instructions. Use trusted local checkpoints and submission packages for replay.

| Track | Run instructions | What you need |
| --- | --- | --- |
| **01** | [Setup and training](tracks/track1_1056499/README.md#commands)<br>[Command script](tracks/track1_1056499/configs/commands.sh)<br>[Manifest](tracks/track1_1056499/manifest.csv) | Alljoined-1.6M, THINGS-EEG2 and the original concept-index table. Set the original device map to match the submission path, or refit it and expect measured differences. |
| **02** | [Setup and training](tracks/track2_1063077/README.md#2-commands)<br>[Base commands](tracks/track2_1063077/configs/commands.sh)<br>[Extension commands](tracks/track2_1063077/ext/configs/commands.sh) | PROTEUS BIDS, the pinned kit and the two documented environments. Build the base before the extension. |
| **03** | [Setup and training](tracks/track3_1063496/README.md#3-rebuilding-the-submission)<br>[Job list](tracks/track3_1063496/configs/jobs_all.txt)<br>[Manifest](tracks/track3_1063496/manifest.csv) | Muse and the specified PSG data, the pinned kit and the GSSC dependency. Regenerate the correction table as part of training. |

This checkout has been checked for Python and Bash syntax and configuration parsing. Synthetic CPU checks also exercised the CogCap encoder, Track 2 posterior operations, and a sleep-onset model. The end-to-end training and sealed evaluations have not been repeated from this checkout.

## Challenge organizers and sponsors

<img src="https://raw.githubusercontent.com/KU-MAILAB-Challenges/.github/main/profile/assets/2026-partners.svg" width="1000" alt="Challenge hosts: Yneuro, Inria and UC San Diego. EEG track prize sponsors: Alljoined, Meta FAIR Brain &amp; AI and Muse.">

[Organizers](https://neural-interfaces26.github.io/organizers)&emsp;[Prize&nbsp;sponsors](https://neural-interfaces26.github.io/prizes)&emsp;[Brain&nbsp;and&nbsp;Body&nbsp;Workshop](https://brainbodyfm-workshop.github.io/)

## Team

[Jun-&#8288;Mo&nbsp;Kim](https://www.linkedin.com/in/jun-mo-kim-2b7163202/)&nbsp;(team&nbsp;lead)&emsp;[WooHyuk&nbsp;Choi](https://www.linkedin.com/in/woohyeok-choi-91b725285/)&emsp;[Yebin&nbsp;Choi](https://www.linkedin.com/in/yebin-choi-51601b30a/)&emsp;[Chang-&#8288;Min&nbsp;Lee](https://www.linkedin.com/in/changmin-lee-brightjade/)&emsp;[Nayun&nbsp;Kim](https://www.linkedin.com/in/nayun-kim-nk/)&emsp;[Doeun&nbsp;Choi](https://www.linkedin.com/in/choidoeun/)

## Citation and third-party sources

Cite [Neural Interfaces 2026](https://neural-interfaces26.github.io/) and the data and model sources listed in each track manifest. See the [third-party notes](docs/third-party.md) for versions and terms.
