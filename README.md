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

[Challenge organizers](https://neural-interfaces26.github.io/organizers.html) · [Track sponsors and prizes](https://neural-interfaces26.github.io/prizes.html)

## Results

| Track | Award-certificate rank | Sealed leaderboard score |
| --- | :---: | --- |
| [EEG-to-Image Retrieval](tracks/track1_1056499/) | **5th** | **0.001368** subject-aggregated top-5 accuracy |
| [Cross-Session BCI Decoding](tracks/track2_1063077/) | **13th** | **0.839** cell-mean balanced accuracy |
| [Sleep Onset Prediction](tracks/track3_1063496/) | **12th** | **32.07 s** seen/unseen macro W-bMAE |

The award certificate gives the team ranks. The organizer’s sealed export lists the Track 1 score under `jmokim`. [Sealed leaderboard scores](https://github.com/neural-interfaces26/neural-interfaces26.github.io/blob/5655fa5a159fa269ef9944440ccd34c825208c71/exports/leaderboard/leaderboard.csv)

## Tracks and methods

### Track 1 · EEG-to-Image Retrieval

Rank unseen images from EEG. Our ensemble combines MAILAB’s **SRT**, CogCap and four REVE encoders trained in the DINOv2 embedding space. [Track README](tracks/track1_1056499/) · [Official task illustration](https://neural-interfaces26.github.io/tracks.html#track-1)

<a href="tracks/track1_1056499/figures/eeg-image-method.png"><img src="tracks/track1_1056499/figures/eeg-image-method.png" width="760" alt="KU_MAILAB Track 1 method. Six EEG encoders, including SRT, align Alljoined and THINGS-EEG2 trials with DINOv2 image embeddings. Inference combines the six normalized outputs for image retrieval."></a>

### Track 2 · Cross-Session BCI Decoding

Decode three mental commands from PROTEUS EEG across sessions. The ensemble includes MAILAB’s **JMNet**, adapts online and adds personal experts for recognized participants. [Track README](tracks/track2_1063077/) · [Official task illustration](https://neural-interfaces26.github.io/tracks.html#track-2)

<a href="tracks/track2_1063077/figures/bci-method.png"><img src="tracks/track2_1063077/figures/bci-method.png" width="760" alt="Award presentation overview showing the paired alignment paths, weighted ensemble, session adaptation and participant-aware routing."></a>

### Track 3 · Sleep Onset Prediction

Estimate the time to first N2 sleep from wearable EEG. Our ensemble transfers from laboratory recordings to Muse and combines predictions across three time scales. [Track README](tracks/track3_1063496/) · [Official task illustration](https://neural-interfaces26.github.io/tracks.html#track-3)

<a href="tracks/track3_1063496/figures/sleep-onset-method.png"><img src="tracks/track3_1063496/figures/sleep-onset-method.png" width="760" alt="KU_MAILAB Track 3 method. Encoders pretrained on public polysomnography transfer to Muse EEG. Models using different spans of EEG predict time-to-N2 distributions, which are pooled to produce a weighted median."></a>

## Rebuild the submissions

Follow the track instructions to prepare the datasets, train the models and build the submission packages. Obtain the datasets and any original checkpoints separately. [Track 1 commands](tracks/track1_1056499/README.md#commands) · [Track 2 commands](tracks/track2_1063077/README.md#commands) · [Track 3 commands](tracks/track3_1063496/README.md#rebuilding-the-submission) · [Competition kit](https://github.com/neural-interfaces26/2026-competition)

## Team

[Jun-&#8288;Mo&nbsp;Kim](https://www.linkedin.com/in/jun-mo-kim-2b7163202/)&nbsp;(team&nbsp;lead)&emsp;[WooHyuk&nbsp;Choi](https://www.linkedin.com/in/woohyeok-choi-91b725285/)&emsp;[Yebin&nbsp;Choi](https://www.linkedin.com/in/yebin-choi-51601b30a/)&emsp;[Chang-&#8288;Min&nbsp;Lee](https://www.linkedin.com/in/changmin-lee-brightjade/)&emsp;[Nayun&nbsp;Kim](https://www.linkedin.com/in/nayun-kim-nk/)&emsp;[Doeun&nbsp;Choi](https://www.linkedin.com/in/choidoeun/)

## References

[Official challenge](https://neural-interfaces26.github.io/) · [Tracks, data and task illustrations](https://neural-interfaces26.github.io/tracks.html) · [Competition kit](https://github.com/neural-interfaces26/2026-competition)

| Track | Datasets | Method references |
| --- | --- | --- |
| EEG-to-Image | [Alljoined-1.6M](https://nemar.org/dataset/nm000134), [THINGS-EEG2](https://nemar.org/dataset/nm000232) | [SeeEEG (SRT)](https://doi.org/10.1109/ICCVW69036.2025.00506), [CognitionCapturer (CogCap)](https://doi.org/10.1609/aaai.v39i13.33587), [REVE](https://proceedings.neurips.cc/paper_files/paper/2025/hash/20a917f77773ac0fa8bea2bdd6606b66-Abstract-Conference.html), [DINOv2](https://arxiv.org/abs/2304.07193) |
| Cross-Session BCI | [PROTEUS](https://nemar.org/dataset/nm000290) | [Kim et al. (JMNet)](https://doi.org/10.1016/j.eswa.2024.123975) |
| Sleep Onset | [Muse](https://nemar.org/dataset/nm000287), [PhysioNet 2018](https://physionet.org/content/challenge-2018/1.0.0/), [HMC Sleep Staging](https://physionet.org/content/hmc-sleep-staging/1.1/) | [AttnSleep](https://doi.org/10.1109/TNSRE.2021.3076234), [EEGNeX](https://braindecode.org/2.0/generated/braindecode.models.EEGNeX.html), [track manifest](tracks/track3_1063496/manifest.csv) |

[Third-party versions and terms](docs/third-party.md)

[2025 team repository](https://github.com/KU-MAILAB-Challenges/eeg-foundation-challenge-2025)
