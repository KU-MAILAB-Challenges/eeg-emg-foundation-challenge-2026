# Track 2 · Cross-Session BCI Decoding

**Award-certificate rank: 13th.** The [sealed leaderboard export](https://github.com/neural-interfaces26/neural-interfaces26.github.io/blob/5655fa5a159fa269ef9944440ccd34c825208c71/exports/leaderboard/leaderboard.csv) reports **0.839** cell-mean balanced accuracy. The 53-member base configuration with personal heads scored **75.74%** in [local validation](ext/configs/zip/README_package.md#validation-and-verification).

Submission **1063077** · `PROTEUS_wgkh1s_rlg_dbp_w144_jm.zip` (324,868,054 bytes, SHA-256 `325c554357ea6b163819d718f7a8c878b40c08f566c2c4a7ee104025dc342d04`)

## Method

The task is to classify motor imagery, mental subtraction or word generation from four-second, 41-channel PROTEUS EEG windows across participants and sessions.

[![JMNet backbone. A learnable Morlet wavelet filter bank feeds local and global feature branches, which are fused to predict one of three EEG classes.](figures/jmnet-backbone.png)](figures/jmnet-backbone.png)

*Architecture adapted in the award presentation from [Kim et al., Expert Systems with Applications, 2024](https://doi.org/10.1016/j.eswa.2024.123975).*

- **JMNet on both alignment paths.** The [MAILAB backbone](src/train/backbone/zoo.py#L102) uses learnable Morlet filters and local and global spatio-spectral-temporal branches. JMNet variants contribute to the 79-member base ensemble on both Euclidean and log-Euclidean alignment paths. The [final extension](ext/README.md) adds six FBCNetLF votes, four path-signature votes and one RawHead v2 vote.
- **Online session adaptation.** Alignment and batch normalization update as EEG windows arrive. The ensemble’s predictions provide pseudo-labels to update prototypes and session heads.
- **Participant-aware routing.** When the stream matches a participant from public training data, the final system mixes in four participant-specific experts, three of them JMNet variants, and seeds session heads from stored public-training features and labels. Other sessions use the general ensemble with online adaptation and consensus relabelling. The [submitted system’s data and method declaration](ext/configs/zip/README_package.md#c-data-and-method-declaration) gives the exact rules.

The main folder holds the base pipeline. `ext/` contains the added models, routing support tables and final assembly. [`configs/file_map.csv`](configs/file_map.csv) maps the submitted files to their producing scripts.

## 1. Prerequisites

- Hardware: one GPU with 24 GB (original runs: RTX 4090 and L40; one process per GPU), 8 or more CPU cores, 64 GB RAM.
- Software: `environment/requirements_train_frozen.txt` (Python 3.12.15, torch 2.14.1+cu126); see `environment/README.md`.
- Competition kit `neural-interfaces26/2026-competition`, commit `442edcd`, placed at `src/train/2026-competition`.
- Data: public PROTEUS release (NEMAR nm000290 v1.0.0, CC-BY-4.0), downloaded through the kit to
  `src/train/data/Dreyer2026Proteus/download/nm000290`; `NEURALBENCH_CONFIG` points at a JSON file whose `DATA_DIR`, `CACHE_DIR`
  and `SAVE_DIR` are `src/train/data`, `src/train/cache` and `src/train/results`. No other dataset and no pretrained
  weights are used; every network starts from random initialisation (the personal experts start from our own ensemble members).
- Working root: `ROOT = src/train` (`backbone/`, `sim/`, `scripts/`, `results/` with the small configuration files the code reads).
  The code writes to `ROOT/results`, `ROOT/submission`, `ROOT/deliverables`.

## 2. Commands

`configs/commands.sh` contains every command in order. To run everything:

```bash
cd src/train
export NEURALBENCH_CONFIG=/absolute/path/to/neuralbench-config.json
export CUDA_VISIBLE_DEVICES=0
PY=/absolute/path/to/base-env/bin/python bash ../../configs/commands.sh

export W=/absolute/path/to/extension-work
export DATA=/absolute/path/to/proteus-bids
PY=/absolute/path/to/extension-env/bin/python bash ../../ext/configs/commands.sh
```

The [base](environment/README.md) and [extension](ext/environment/README.md) folders record their respective environments. Use absolute paths for inputs and work folders because the scripts change directories.

Summary of the steps:

| # | Step | Command (in `src/train/backbone`, `--round all`) | Output | Time |
|---|---|---|---|---|
| 0 | Official windows | `src/data_prep/analyze_proteus.py ROOT` | `results/analysis/windows_X.npy`, `windows_meta.csv`, `ch_names.json` | CPU, minutes |
| 1 | Members on EA-aligned windows | `final_train.py --steps fx` ... (stage 1: `fx fxb fxc fxd fxe fxseg fxseg2 xc`; stage 2: `fxs fxpA fxW1 fxW2 fxW3 fxw xf:*`) | `results/fx_cache/*_proteus_k0_all.pt`, `results/xform/cache/*_k0_all.pt`, `xc_*_all.pkl` | 30 s to 24 min per step |
| 2 | Members on log-Euclidean re-centred windows | `final_train.py --steps rie` | `results/xform/cache_rie/k0_all/` | 1,329 s |
| 3 | Member groups SP + E1, A1 + C1, M | `final_pack6.py train`, `final_pack7.py train`, `final_pack9.py train` | `results/xform/s1/models`, `s4/models`, `s7/models` | CPU, minutes each |
| 4 | Personal experts (4 variants x 10 participants) | `final_experts.py --round all` | `results/xform/pers_nets/*_k0_all.pt` | 1,610 s |
| 5 | Assembly incl. identifier tables and routing/support tables | `final_pack7.py pack`, `tables`; `final_pack8.py derive`; `final_pack9.py derive`, `buf --mode auth16`, `speed` | package folder | `tables`: about 10 min on 1 GPU |
| 6 | Speed patch and ZIP of the base package | `final_fast.py copy`, `final_pack9.py tf`, `final_fast.py zip` | `PROTEUS_final_v4a_p1a_r5a2_fast.zip` | CPU |
| 7 | Personal classifiers of member group M | `xg4_pack.py train` | `final_pm.pt`, `pm_mix.py` | CPU, minutes |
| 8 | Extension members, support tables of the final package, final assembly | `ext/README.md` parts 1 to 7 (`ext/configs/commands.sh`) | remaining files of the ZIP, the submitted ZIP | see `ext/README.md` |

Order: 2 and 4 need stage 1 of step 1; 5 needs 1 to 4; 6 needs 5; 7 needs the group-M models of step 3 and the package of step 6; 8 needs 6 and 7.
Total: about 2.8 GPU-hours (members 8,526 s, experts 1,610 s) plus under one CPU-hour.

Seeds: seed set `k = 0` throughout. Per-step offsets are in `final_train.FX_STEPS` (`fx` 0, `fxb` 50000, `fxc` 70000, `fxd` 110000,
`fxe` 130000, `fxseg` 190000, `fxseg2` 230000, `fxs` 90000, `fxpA` 250000; `fxW1-3` 0 / 1000 / 2000; transform members 17000 + 1000 s);
experts 31000 + 100 k + 7 j (`xpers.py`). Logistic-regression members and personal classifiers have no random state.

Routing/support tables (step 5, stage `tables`): the public training sessions are streamed through the packaged members; the tables
hold per participant and member the mean head feature, and up to 200 class-balanced training windows per participant (head
features and labels; 1,908 rows, 32 heads) used by the personal heads of a session identified as that participant.

## 3. Expected outputs and checksums

`configs/file_map.csv` lists every file of the submitted ZIP with sha256, producing script, inputs, seeds and determinism.
`manifest.csv` lists the dataset, splits and the sha256 of the trained checkpoints that enter the assembly (outputs of steps 1 to 4).

- Same bytes on re-run: all code files, `ident_tables.npz`, `final_bufmode.pt`, `final_pm.pt`, the logistic-regression members.
- Different bytes on re-run (GPU / cuDNN dependent), same accuracy: the network members and experts, hence `final_members.pt` and
  `final_route.pt`.
- In the submitted ZIP every tensor of `final_members.pt` equals the base package of step 6 (only the `design` / `pipeline`
  entries differ), and `final_route.pt` equals it in all keys of the base package; 21 further files are byte-identical to it or
  to the output of step 7 (column `byte_identical_to_base_package`).
- Extension files and final assembly: with the original intermediate files, `ext/src/part7_packaging/assemble_final.py` reproduces
  all 47 files of the ZIP byte for byte (`ext/README.md` section 4; training bit identity holds on RTX 3090 with micro-batch 32).
- `RECEIPT_lcm_lf6.json` of the ZIP carries a few fields that later builders did not update (list: `ext/README.md`,
  last section); the configuration files of the ZIP are the values in force.

## 4. How to verify

1. Per-file sha256 against `configs/file_map.csv` for the deterministic files.
2. Speed patch: `final_fastcheck.py run <folder> --round p1 --k 0 --tag <t>` on the original and the patched folder, then
   `final_verify9.py pair --tags a,b --round p1 --k 0`. Expected: identical decisions and bit-identical posteriors on all 1,330
   windows of validation round p1 (official streaming path of the kit).
3. Round package against offline scoring (validation round p1, seed set 0, official streaming path): 74.0218 % balanced
   accuracy for the base package with member group M, 0 decisions different from the offline replay.
4. Additions switched off: with the personal-classifier ratio set to 0 the package gives the same decisions as its base on all
   2,655 public windows (`xg4_order.py <folder> --tag <t> --all --orders rec`).
5. Complete re-run from this bundle (2026-11-30, one GPU, environment of `environment/`): `configs/commands.sh` (steps 0 to 7, 2 h 15 min)
   and `ext/configs/commands.sh` (step 8) ran without error. Step 0 gives the window arrays with the sha256 of `manifest.csv`. The
   retrained networks differ in bytes from the originals (30 of the 71 checkpoints of `manifest.csv`, the non-network ones, are identical).
   Streamed over the 2,655 public windows on the kit's official streaming path (`xg4_order.py <package folder> --tag <t> --all --orders rec`),
   the re-built submission gives the same decision as the submitted one on 99.96 % of the windows (the re-built base package: 100 %).
   These windows are the training data, so the comparison shows agreement of the two builds, not accuracy.
6. With the original intermediate files, steps 5 to 7 and `ext/src/part7_packaging/assemble_final.py` reproduce the files of the ZIP byte for byte.
7. `src/train/scripts/codabench_replay.sh <zip> <work dir> <gpu>` runs the kit's ingestion and scoring programs on a ZIP; it needs the
   kit's warm-up data prepared first (`benchopt prepare`, see the kit's README).

The participant-identification step was additionally checked on the public Scherer 2015 dataset (not used for training).

## Folder layout

`configs/` commands, file map, validation rounds (`splits.json`), ensemble design, member lists, the JSON files of the ZIP ·
`src/data_prep`, `src/train` (pipeline), `src/inference` (Python files of the ZIP written by the base pipeline, byte-identical), `src/packaging`
(pointer to the packers, original build chains) · `environment/` · `manifest.csv` · `ext/` (extension components, same structure).
