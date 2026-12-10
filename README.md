# EEG/EMG Foundation Challenge 2026

<picture>
<source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/KU-MAILAB-Challenges/.github/main/profile/assets/challenge-standings-2026-mobile.svg">
<img src="https://raw.githubusercontent.com/KU-MAILAB-Challenges/.github/main/profile/assets/challenge-standings-2026.svg" width="1080" alt="NeurIPS 2026 Brain and Body Workshop. KU_MAILAB won Yneuro’s Best all-round performance award. The team placed in the top 3.0% in EEG-to-Image (5 of 168 teams), top 4.3% in BCI Decoding (13 of 299), and top 5.8% in Sleep Onset Detection (12 of 206).">
</picture>

**Yneuro’s Best all-round performance award.** KU_MAILAB placed in the **top 6% in each of the three EEG tracks**.

We entered the three EEG tracks. The tasks were retrieving viewed images from Alljoined EEG, decoding three mental commands across PROTEUS recording sessions, and predicting the time to N2 sleep from wearable Muse EEG.

[Official challenge](https://neural-interfaces26.github.io/) · [Tracks and data](https://neural-interfaces26.github.io/tracks) · [Awards](https://neural-interfaces26.github.io/prizes) · [Competition kit](https://github.com/neural-interfaces26/2026-competition) · [2025 team repository](https://github.com/KU-MAILAB-Challenges/eeg-foundation-challenge-2025)

## Results and methods

| Track | Team standing | Team approach | Recorded score |
| --- | :---: | --- | --- |
| [**01 · EEG-to-Image**](tracks/track1_1056499/) · 1056499 | **Top 3.0%** (5/168) | One CogCap, one SRT and four REVE models predict DINOv2 image embeddings. Trained on about 2.0M windows using Alljoined-1.6M, auxiliary THINGS-EEG2, and a cross-device alignment map. | **0.518** top-5 accuracy on the public stimulus split |
| [**02 · BCI Decoding**](tracks/track2_1063077/) · 1063077 | **Top 4.3%** (13/299) | A 79-member base ensemble with two causal alignments, label-free session adaptation and participant-specific experts. The extension adds FBCNetLF, path-signature features, RawHead v2 and a relabel gate. | **75.74%** cell-mean balanced accuracy, local validation of the 53-member ensemble with personal heads |
| [**03 · Sleep Onset Detection**](tracks/track3_1063496/) · 1063496 | **Top 5.8%** (12/206) | Twelve models estimate time to first N2 sleep from streaming Muse EEG. The ensemble combines nine distribution heads, two window models and one sequence model. | **32.07** weighted binned MAE (s), sealed evaluation |

The organizer’s award certificate records the team ranks shown above. The score column labels its evaluation split or model. The [sealed leaderboard](https://neural-interfaces26.github.io/leaderboard.html) supplies the team counts, with each team counted once per track and the Track 1 entry under `jmokim` grouped with KU_MAILAB. Top percentages are team rank divided by the number of ranked teams.

## Run or audit the code

Each track has its own source, configurations, environment requirements and a manifest. **The repository contains no EEG recordings or model checkpoints.** The original training and audit records are documented with the track instructions.

| Track | Run instructions | What you need |
| --- | --- | --- |
| **01** | [Setup and training](tracks/track1_1056499/README.md#commands) · [Command script](tracks/track1_1056499/configs/commands.sh) · [Manifest](tracks/track1_1056499/manifest.csv) | Alljoined-1.6M, THINGS-EEG2 and the original concept-index table. Set the original device map to match the submission path, or refit it and expect measured differences. |
| **02** | [Setup and training](tracks/track2_1063077/README.md#2-commands) · [Base commands](tracks/track2_1063077/configs/commands.sh) · [Extension commands](tracks/track2_1063077/ext/configs/commands.sh) | PROTEUS BIDS, the pinned kit and the two documented environments. Build the base before the extension. |
| **03** | [Setup and training](tracks/track3_1063496/README.md#3-rebuilding-the-submission) · [Job list](tracks/track3_1063496/configs/jobs_all.txt) · [Manifest](tracks/track3_1063496/manifest.csv) | Muse and the specified PSG data, the pinned kit and the GSSC dependency. Regenerate the correction table as part of training. |

This checkout has been checked for Python and Bash syntax and configuration parsing. Synthetic CPU checks also exercised the CogCap encoder, Track 2 posterior operations, and a sleep-onset model. The end-to-end training and sealed evaluations have not been repeated from this checkout.

## Challenge organizers and sponsors

<img src="https://raw.githubusercontent.com/KU-MAILAB-Challenges/.github/main/profile/assets/2026-partners.svg" width="1000" alt="Challenge hosts: Yneuro, Inria and UC San Diego. EEG track prize sponsors: Alljoined, Meta FAIR Brain &amp; AI and Muse.">

[Organizers](https://neural-interfaces26.github.io/organizers) · [Prize sponsors](https://neural-interfaces26.github.io/prizes) · [Brain and Body Workshop](https://brainbodyfm-workshop.github.io/)

## Team

[Jun-Mo Kim](https://www.linkedin.com/in/jun-mo-kim-2b7163202/) (team lead) · [WooHyuk Choi](https://www.linkedin.com/in/woohyeok-choi-91b725285/) · [Yebin Choi](https://www.linkedin.com/in/yebin-choi-51601b30a/) · [Chang-Min Lee](https://www.linkedin.com/in/changmin-lee-brightjade/) · [Nayun Kim](https://www.linkedin.com/in/nayun-kim-nk/) · [Doeun Choi](https://www.linkedin.com/in/choidoeun/)

For research or collaboration inquiries, [email Chang-Min Lee](mailto:lbrightjade@korea.ac.kr).

## Citation and third-party sources

Cite [Neural Interfaces 2026](https://neural-interfaces26.github.io/) and the data and model sources listed in each track manifest. See the [third-party notes](docs/third-party.md) for versions and terms.
