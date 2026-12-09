# KU_MAILAB · EEG/EMG Foundation Challenge 2026

**Best all-round performance** · Yneuro cross-track team award  
**NeurIPS 2026 Competition Track** · Brain and Body Workshop

[Official challenge](https://neural-interfaces26.github.io/) · [Tracks](https://neural-interfaces26.github.io/tracks.html) · [Awards](https://neural-interfaces26.github.io/awards.html) · [Competition kit](https://github.com/neural-interfaces26/2026-competition) · [2025 private team entry](https://github.com/KU-MAILAB-Challenges/eeg-foundation-challenge-2025)

The team entered all three EEG tracks. The official awards page lists **Alljoined**, **Meta Brain & AI**, and **Muse** as their respective prize sponsors. **Yneuro** sponsored the cross-track award.

<p align="center"><img src="assets/ku-mailab-award.svg" width="900" alt="KU_MAILAB won the cross-track award and placed 5th, 13th, and 12th across the three EEG tracks."></p>

<details>
<summary>Official challenge task illustrations</summary>

<p align="center">
  <a href="https://neural-interfaces26.github.io/tracks"><img src="https://neural-interfaces26.github.io/assets/img/figures/eeg-to-img.png" width="300" alt="Official challenge illustration of image retrieval from EEG."></a>
  <a href="https://neural-interfaces26.github.io/tracks"><img src="https://neural-interfaces26.github.io/assets/img/figures/bci-track.png" width="300" alt="Official challenge illustration of EEG command decoding across sessions."></a>
</p>

</details>

## Results

| Track | Evaluation task and public data | Rank | Submission | Recorded score |
| --- | --- | ---: | ---: | --- |
| 1 · EEG-to-Image | Image retrieval from EEG. Alljoined-1.6M, with THINGS-EEG2 as additional training data. | **5th** | 1056499 | 0.518 top-5 on the public stimulus test |
| 2 · BCI Decoding | Decode motor imagery, mental subtraction and word generation across sessions or participants. PROTEUS. | **13th** | 1063077 | 75.74% cell-mean balanced accuracy, local replay |
| 3 · Sleep Onset Detection | Estimate time to first N2 sleep from streaming EEG. Muse Sleep-Onset EEG. | **12th** | 1063496 | 32.07 weighted balanced MAE, sealed evaluation |

Ranks and the cross-track award are documented in the organizer-issued winner’s certificate. The score column uses three distinct evaluation splits. The winner’s certificate records the ranks, while the track audit documents the numerical scores and their settings.

## Methods

- **Track 1.** One CogCap, one SRT and four REVE members map EEG to the competition’s DINOv2 image embedding space. Inference pools L2-normalized predictions. A device-alignment map is used for extra training data from THINGS-EEG2.
- **Track 2.** A 79-member base ensemble uses two causal alignment pipelines, label-free session adaptation, routing, and participant-specific experts. The extension adds FBCNetLF, path-signature features, RawHead v2, and a relabel gate.
- **Track 3.** Twelve models estimate a distribution over time remaining until sleep onset. The ensemble combines nine distribution heads, two window models and one sequence model, with metric-aware readout and calibration.

## Code preparation

The private code review covers training, configuration and run instructions for all three tracks. Data and weights are excluded. Workshop material will be linked after team review.

## Team

Jun-Mo Kim · WooHyuk Choi · Yebin Choi · Chang-Min Lee

<!-- Team review: confirm and add the two remaining contributors and their preferred name spellings. -->
<!-- Team review: add the 2025 repository link and workshop materials after approval. -->

## Citation

Cite [Neural Interfaces 2026](https://neural-interfaces26.github.io/) and the original data and models listed in each track’s manifest. Cite this repository for the team implementation once a release version is available.


