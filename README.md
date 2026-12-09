# KU_MAILAB · EEG/EMG Foundation Challenge 2026

**Best all-round performance** · Yneuro cross-track team award  
**NeurIPS 2026 Competition Track** · Brain and Body Workshop

[Official challenge](https://neural-interfaces26.github.io/) · [Tracks](https://neural-interfaces26.github.io/tracks.html) · [Awards](https://neural-interfaces26.github.io/awards.html) · [Competition kit](https://github.com/neural-interfaces26/2026-competition) · [2025 team repository](https://github.com/KU-MAILAB-Challenges/eeg-foundation-challenge-2025)

The team entered all three EEG tracks. The official awards page lists **Alljoined**, **Meta Brain & AI**, and **Muse** as their respective prize sponsors. **Yneuro** sponsored the cross-track award.

<p align="center">
  <a href="https://neural-interfaces26.github.io/tracks.html"><img src="assets/ku-mailab-award.svg" alt="KU_MAILAB ranked fifth in EEG-to-image, thirteenth in BCI decoding and twelfth in sleep onset." width="900"></a>
</p>

## Results

| Track | Evaluation task and public data | Rank | Submission | Recorded score |
| --- | --- | ---: | ---: | --- |
| [1 · EEG-to-Image](tracks/track1_1056499/) | Image retrieval from EEG. Alljoined-1.6M, with THINGS-EEG2 as additional training data. | **5th** | 1056499 | 0.518 top-5 on the public stimulus test |
| [2 · BCI Decoding](tracks/track2_1063077/) | Decode motor imagery, mental subtraction and word generation across sessions or participants. PROTEUS. | **13th** | 1063077 | 75.74% cell-mean balanced accuracy, local replay |
| [3 · Sleep Onset Detection](tracks/track3_1063496/) | Estimate time to first N2 sleep from streaming EEG. Muse Sleep-Onset EEG. | **12th** | 1063496 | 32.07 weighted balanced MAE, sealed evaluation |

Ranks and the cross-track award are documented in the organizer-issued winner’s certificate. The score column uses three distinct evaluation splits. The winner’s certificate records the ranks, while the track audit documents the numerical scores and their settings.

## Methods

- **Track 1.** One CogCap, one SRT and four REVE members map EEG to the competition’s DINOv2 image embedding space. Inference pools L2-normalized predictions. A device-alignment map is used for extra training data from THINGS-EEG2.
- **Track 2.** A 79-member base ensemble uses two causal alignment pipelines, label-free session adaptation, routing, and participant-specific experts. The extension adds FBCNetLF, path-signature features, RawHead v2, and a relabel gate.
- **Track 3.** Twelve models estimate a distribution over time remaining until sleep onset. The ensemble combines nine distribution heads, two window models and one sequence model, with metric-aware readout and calibration.

## Reproduction and limitations

**Data and weights are excluded.** Retrieve datasets and third-party initializations from their original sources under their applicable terms, then retrain with the code and settings. Original checkpoints, outputs and numerical data-derived artifacts stay out of this repository. Each track includes an environment specification, run instructions and an input manifest.

| Start here | Notes |
| --- | --- |
| [Track 1 commands](tracks/track1_1056499/configs/commands.sh) | The original device map and concept table were excluded. A refit needs the concept-index table and is sensitive for one REVE member. See the [audit notes](tracks/track1_1056499/README.md). |
| [Track 2 base commands](tracks/track2_1063077/configs/commands.sh), then [extension commands](tracks/track2_1063077/ext/configs/commands.sh) | Generate the public windows, train the base and extensions, and rebuild the support tables and submission ZIP. |
| [Track 3 run instructions](tracks/track3_1063496/README.md) | Prepare public data, train the ensemble, generate the correction table, and build the submission. |

The per-track READMEs preserve the original audit observations. The portable review copy has been syntax-checked. The full training and submission replays have not been repeated for this copy.

## Team

Jun-Mo Kim · WooHyuk Choi · Yebin Choi · Chang-Min Lee

<!-- Team review: confirm and add the two remaining contributors and their preferred name spellings. -->
<!-- Team review: add the 2025 repository link and workshop materials after approval. -->

## Citation

Cite [Neural Interfaces 2026](https://neural-interfaces26.github.io/) and the original data and models listed in each track’s manifest. Cite this repository for the team implementation once a release version is available. See [third-party sources](docs/third-party.md).
