# EEG/EMG Foundation Challenge 2026

**KU_MAILAB · Korea University MAI Lab · NeurIPS 2026 Competition Track**

<p align="center">
  <a href="https://neural-interfaces26.github.io/prizes"><img src="assets/ku-mailab-award.svg" width="760" alt="Best all-round performance, Yneuro cross-track team award. KU_MAILAB ranked 5th in EEG-to-Image, 13th in BCI Decoding, and 12th in Sleep Onset Detection."></a>
</p>

KU_MAILAB won **Yneuro’s Best all-round performance** cross-track team award and competed in all three EEG tracks. The award and ranks are recorded in the organizer-issued winner’s certificate.

[Official challenge](https://neural-interfaces26.github.io/) · [Tracks and data](https://neural-interfaces26.github.io/tracks) · [Awards](https://neural-interfaces26.github.io/prizes) · [Competition kit](https://github.com/neural-interfaces26/2026-competition) · [2025 team repository](https://github.com/KU-MAILAB-Challenges/eeg-foundation-challenge-2025)

## Results and methods

| Track | Rank | Team approach | Recorded score |
| --- | :---: | --- | --- |
| [**01 · EEG-to-Image**](tracks/track1_1056499/) · 1056499 | **5th** | One CogCap, one SRT and four REVE models predict DINOv2 image embeddings. Trained on about 2.0M windows using Alljoined-1.6M, auxiliary THINGS-EEG2, and a cross-device alignment map. | **0.518** top-5, public stimulus split |
| [**02 · BCI Decoding**](tracks/track2_1063077/) · 1063077 | **13th** | A 79-member base ensemble with two causal alignments, label-free session adaptation and participant-specific experts. The extension adds FBCNetLF, path-signature features, RawHead v2 and a relabel gate. | **75.74%** cell-mean balanced accuracy, local replay |
| [**03 · Sleep Onset Detection**](tracks/track3_1063496/) · 1063496 | **12th** | Twelve models estimate time to first N2 sleep from streaming Muse EEG. The ensemble combines nine distribution heads, two window models and one sequence model. | **32.07** weighted balanced MAE, sealed evaluation |

The recorded scores come from three evaluation settings. Track 1’s public stimulus score and Track 2’s local replay score are shown alongside the sealed Track 3 result with their split labels.

## Run or audit the code

Each track has its own source, configurations, environment requirements and a manifest. **The repository contains no EEG recordings or model checkpoints.** The original training and audit records are documented with the track instructions.

| Track | Run instructions | What you need |
| --- | --- | --- |
| **01** | [Setup and training](tracks/track1_1056499/README.md#commands) · [Command script](tracks/track1_1056499/configs/commands.sh) · [Manifest](tracks/track1_1056499/manifest.csv) | Alljoined-1.6M, THINGS-EEG2 and the original concept-index table. Set the original device map to match the submission path, or refit it and expect measured differences. |
| **02** | [Setup and training](tracks/track2_1063077/README.md#2-commands) · [Base commands](tracks/track2_1063077/configs/commands.sh) · [Extension commands](tracks/track2_1063077/ext/configs/commands.sh) | PROTEUS BIDS, the pinned kit and the two documented environments. Build the base before the extension. |
| **03** | [Setup and training](tracks/track3_1063496/README.md#3-rebuilding-the-submission) · [Job list](tracks/track3_1063496/configs/jobs_all.txt) · [Manifest](tracks/track3_1063496/manifest.csv) | Muse and the specified PSG data, the pinned kit and the GSSC dependency. Regenerate the correction table as part of training. |

This weight-free release has been checked for Python and Bash syntax and configuration parsing. Synthetic CPU checks also exercised the CogCap encoder, Track 2 posterior operations, and a sleep-onset model. The end-to-end training and sealed evaluations have not been repeated from this checkout.

<details>
<summary><strong>Official challenge artwork, hosts and prize sponsors</strong></summary>

<a href="https://neural-interfaces26.github.io/"><img src="https://neural-interfaces26.github.io/assets/img/brand/hero-trophy.webp" width="550" alt="Official EEG/EMG Foundation Challenge 2026 artwork"></a>

**Challenge hosts** · [Yneuro, Inria, and UC San Diego](https://neural-interfaces26.github.io/organizers)

**EEG track prize sponsors** · [Alljoined, Meta FAIR Brain & AI, and Muse](https://neural-interfaces26.github.io/prizes)

</details>

## Team

**Jun-Mo Kim · WooHyuk Choi · Yebin Choi · Chang-Min Lee · Nayun Kim · Doeun Choi**

## Citation and third-party sources

Cite [Neural Interfaces 2026](https://neural-interfaces26.github.io/) and the data and model sources listed in each track manifest. See the [third-party notes](docs/third-party.md) for versions and terms.
