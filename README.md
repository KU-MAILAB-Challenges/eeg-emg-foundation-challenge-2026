# EEG/EMG Foundation Challenge 2026

<picture>
<source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/KU-MAILAB-Challenges/.github/main/profile/assets/challenge-standings-2026-mobile.svg">
<img src="https://raw.githubusercontent.com/KU-MAILAB-Challenges/.github/main/profile/assets/challenge-standings-2026.svg" width="1080" alt="NeurIPS 2026 Brain and Body Workshop. KU_MAILAB won Yneuro’s Best all-round performance award. The team placed in the top 3.0% in EEG-to-Image (5 of 168 teams), top 4.3% in BCI Decoding (13 of 299), and top 5.8% in Sleep Onset Detection (12 of 206).">
</picture>

**Yneuro’s Best all-round performance award.** KU_MAILAB placed in the **top 6% in each of the three EEG tracks**.

We entered the three EEG tracks. The tasks were retrieving viewed images from Alljoined EEG, decoding three mental commands across PROTEUS recording sessions, and predicting the time to N2 sleep from wearable Muse EEG.

[Official&nbsp;challenge](https://neural-interfaces26.github.io/)&emsp;[Tracks&nbsp;and&nbsp;data](https://neural-interfaces26.github.io/tracks)&emsp;[Awards](https://neural-interfaces26.github.io/prizes)&emsp;[Competition&nbsp;kit](https://github.com/neural-interfaces26/2026-competition)&emsp;[2025&nbsp;team&nbsp;repository](https://github.com/KU-MAILAB-Challenges/eeg-foundation-challenge-2025)

## Results

| Track | Team standing | Measured performance |
| --- | :---: | --- |
| [EEG-to-Image](tracks/track1_1056499/) | **Top 3.0%** (5/168) | **51.8%** top-5 retrieval accuracy on the public stimulus split |
| [BCI Decoding](tracks/track2_1063077/) | **Top 4.3%** (13/299) | **75.74%** cell-mean balanced accuracy in local validation of the 53-member ensemble with personal heads |
| [Sleep Onset Detection](tracks/track3_1063496/) | **Top 5.8%** (12/206) | **32.07 s** weighted binned mean absolute error on the sealed evaluation |

The organizer’s award certificate records the team ranks. The [sealed leaderboard](https://neural-interfaces26.github.io/leaderboard.html) supplies the team counts, with each team counted once per track and the Track 1 entry under `jmokim` grouped with KU_MAILAB. Percentages are rank divided by the number of ranked teams. The three scores above use the evaluation settings shown in the table.

## Methods

<picture>
<source media="(max-width: 640px)" srcset="https://github.com/KU-MAILAB-Challenges/eeg-emg-foundation-challenge-2026/raw/main/docs/assets/method-overview-mobile.svg">
<img src="docs/assets/method-overview.svg" width="860" alt="Three EEG decoding pipelines. Track 1 aligns a six-encoder ensemble to image embeddings. Track 2 uses causal alignment and personal experts to decode commands. Track 3 adapts public PSG models to Muse, then pools distributions to predict time to N2.">
</picture>

- **Track 1 · EEG-to-Image.** We mapped auxiliary THINGS-EEG2 training windows into the Alljoined device space, then trained six EEG encoders (CogCap, SRT and four REVE variants) to predict DINOv2 image embeddings. The ensemble ranks candidate images from one EEG window. The audit rebuild with the original map reached **51.7% top-5** on the same public split. [Method and checks](tracks/track1_1056499/README.md#reproduction-check-2026-11-28)
- **Track 2 · BCI Decoding.** We used two causal alignment methods and label-free session adaptation on PROTEUS. A 79-member base ensemble combines general models with routing to participant-specific experts. The final package adds FBCNetLF, path-signature, RawHead v2 and relabel-gate components. The audit rebuild matched **99.96% of the submitted model’s decisions** on public training windows. [Pipeline and checks](tracks/track2_1063077/README.md#4-how-to-verify)
- **Track 3 · Sleep Onset Detection.** We pretrained on public PSG recordings with Muse-like channels and fine-tuned on wearable Muse EEG. Twelve models use 60-second windows, context heads on frozen encoders, or the full observed stream. Every five seconds the ensemble pools and calibrates time-to-first-N2 distributions, then takes their weighted median. [Training and inference](tracks/track3_1063496/README.md#1-method)

## Run or audit the code

Each track has its own source, configurations, environment requirements and a manifest. **The repository contains no EEG recordings or model checkpoints.** The original training and audit records are documented with the track instructions.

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
