# Track 02 submission 1063077 — extension components

This folder holds the code, configuration and commands for the files of the submitted ZIP that the base pipeline (`../src/train`)
does not produce: six FBCNetLF members (part 1), path-signature members (part 2), RawHead v2 with its band-power variant (part 3),
the relabel gate (part 4), the assembly switches (part 5), the support tables of the final package (part 6) and the assembly of
the ZIP (part 7). `../configs/file_map.csv` lists every file of the ZIP with its sha256 and the part that produces it.

## 1. Folder layout

| Path | Contents |
|---|---|
| `src/partN/` | source files of each part, in the layout the commands expect; `src/SOURCES.tsv`: file, sha256, git commit, role |
| `configs/commands.sh` | all commands in order |
| `configs/jobs_lf6/`, `configs/jobs_other/` | job specifications, seeds and provenance of the six LF6 trainings, the signature fit and the support-table run |
| `configs/data/` | checksums of the window sets and the split file |
| `configs/zip/` | static files of the ZIP: JSON configuration files, `lcm_lf.py`, `lcm_t1.py`, the package README |
| `configs/packaging/` | `PACKAGING_CHAIN.md` (every builder step with command and input / output sha256), `members_lib_diff.md` (changes to `final_members.pt` and `final_lib.py`) |
| `environment/` | pinned training environment (pip freeze, conda list, versions, GPU, CPU) and the official inference image |
| `manifest.csv` | data, splits, pretrained weights (none), every artifact with sha256, producing script and inputs |

## 2. Data, environment, hardware

- Data: only the public PROTEUS release, NEMAR nm000290 v1.0.0, DOI [10.82901/nemar.nm000290](https://doi.org/10.82901/nemar.nm000290), CC-BY-4.0.
  10 participants, 14 sessions, 2,655 trials, read through NeuralBench 0.4.0 `eeg/_motor_imagery_stream` (41 channels, 120 Hz). Official window = cue + 1 s
  to cue + 5 s (`official_v1`). Part 1 also uses two cue-locked crops of the same trials (cue + 0.5 s and cue + 1.5 s, 4 s long). No other dataset and no
  pretrained weights. All parts are fitted on all 14 sessions.
- Environment: conda env `eeg_challenge_track2_nb04` (Python 3.13.3, torch 2.11.0+cu126, CUDA 12.6, cuDNN 9.10.2), pinned in `environment/`.
- Hardware: NVIDIA RTX 3090 24 GB (one GPU per job), 2 × Intel Xeon Gold 6226R, 502 GB RAM.
- Runtime: part 1 windows and crops about 2 min CPU, training 109–334 s per member on one GPU (six members); part 2 54 s CPU; part 3 2.3 s CPU;
  part 6 2,023 s on one GPU; part 7 about 1 min CPU per builder step. Total about 1 GPU-hour.

## 3. Commands (in order; the same as a script: `configs/commands.sh`)

Conventions: `B` = this folder (`…/ext`); `PY` = Python of the training env; `W` = a writable work folder. The code of each part is used from `B/src/partN/`;
because the scripts write next to their code (`ROOT/data`, `ROOT/results`), each part folder is first copied to `W` (`cp -r $B/src/partN $W/partN`) and run there.
`DATA` = the PROTEUS BIDS release; `JM` = root of the base pipeline (`../src/train` with the competition kit linked in and `results/analysis` built by step 0 of `../configs/commands.sh`);
parts 2, 3 and 6 read the base code and the window arrays from there (environment variable `JM`, set by `configs/commands.sh`).

### Part 1 — LF6 (FBCNetLF × 3 + FBCNetLF with crops × 3) — code `src/part1_lf6/` (@00d69c4a; crops code identical @37722a4a)
1. Windows and crops (CPU, 4 threads; crops originally 2026-10-15 13:20–13:21 KST, ~70 s), in `$W/part1_lf6` with `data/raw/proteus_nm000290` → `$DATA`:
   `for st in 0.5 1.5; do OMP_NUM_THREADS=4 PYTHONPATH=src:. $PY -m track2_lcm.official_windows --build --cpus 4 --start $st; done`
   → `data/windows/official_s0p5_v1`, `official_s1p5_v1` (file sha256 in `configs/data/windows_*_manifest.json`). The official window set
   `official_v1` was built on 2026-10-14 16:32 KST by the scheduler job `proteus_official_windows_v1` with `$PY -m track2_lcm.official_windows --build --cpus 8`
   (CPU, 8 threads, no `--start`).
2. Training (one RTX 3090 per member; originally 2026-10-19 14:45–14:51 KST, 109–334 s), in `$W/part1_lf6` with `data/windows/` holding the three window sets,
   environment as set by the job scheduler (`src/part1_lf6/src/track2_lcm/scheduler.py` `launch()`):
   `PYTHONPATH=src:. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 T2_MICRO_BATCH=32 T2_EFFECTIVE_BATCH=64 T2_OUTPUT_DIR=<out_i> $PY -m track2_lcm.train --model FBCNetLF --fold ALL --seed S --val-participants 0 --epochs 30 --patience 0 --no-leakage-check --model-kwargs '{"fusion": "late", "drop": 0.0, "n_spat": 4, "n_temp": 8, "lf_weight": 0.3, "lf_channels": [31, 30, 32, 33, 34, 35, 29, 28, 27, 36, 37, 38, 39, 26, 25, 24]}'`
   for S = 33, 34, 35 (members 0, 1, 2) and the same plus `--crop-data official_s0p5_v1,official_s1p5_v1` for S = 33, 34, 35 (members 3, 4, 5).
   **`T2_MICRO_BATCH=32` is required**: with micro-batch 16 the result differs at the level of a new seed (rehearsal 2026-10-20).
   Determinism in code: `train.deterministic(seed)` (torch / numpy seed, `use_deterministic_algorithms`, cuDNN benchmark off, TF32 off).
   Expected: `model.pt` sha256 = `configs/jobs_lf6/<job>/provenance.json` `model_sha256`.
3. Export (CPU), the statement of `scripts/build_fx_zip.py` L303 (@9ae526f9), with the code of `src/part1_lf6`:
   `PYTHONPATH=src:. $PY -c "import sys,torch; from track2_lcm.stream_model import StreamModel; torch.save(StreamModel.load(torch.load(sys.argv[1], weights_only=False), device='cpu').net.state_dict(), sys.argv[2])" <out_i>/model.pt weights_<i>.pt`
   then copy `weights_<i>.pt` to `lcm_lf_<i>.pt` (order: lf s33, s34, s35, lfc s33, s34, s35). **The file must be written as `weights_<i>.pt`**: `torch.save`
   names the archive's root folder after the file stem, so writing `lcm_lf_<i>.pt` directly gives the same tensors but different bytes (checked).
4. `lcm_lf.py` / `lcm_lf_config.json` are written by the packaging chain (part 7): base text `recipes_board/lcm_b1_r5a_lf6/recipe.py` `LF_LIB` (step 1), relabel-gate
   and P2 blocks (F2n / P2 builders), comment fix + WinPrior2 code (`build_y_packages.py` L142, L149). Configuration values and where they were fixed:
   member-group vote factor 1.5 (`build_k0g_package.py` L25 `FACTOR = 1.5`);
   LF total vote 0.5 (`build_wgk_package.py` L63/L85 `--lf-vote` default 0.5); WinPrior2 W 36 γ 0.5 (`build_y_packages.py --wp2 36,0.5`), changed to W 144 by `build_sprint_pkg.py --which rlgw144`.

### Part 2 — path-signature members (`lcm_sg*`) — code `src/part2_sg/` (@c2061a5d)
CPU, 1 thread (originally 2026-11-18 11:54:47–11:55:48 KST, fit 53.9 s), in `$W/part2_sg`:
`PYTHONPATH=src:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 CUDA_VISIBLE_DEVICES= $PY -B scripts/k0g_fit.py --round all --out <fit>`
→ `lcm_sg_0…3.npz`, `lcm_sg_prior.npz`, `lcm_sg_config.json` (vote 0.5). Members `sg-w-x-4-3-t.ea.lr`, `sg-w-x-6-3-t.ea.lr`, `sg-th-x-8-2-t.ea.lr`, `sg-w-x-8-2-t.ea.lr`
(group gsgtop4). No random state (PCA by eigh, lbfgs logistic regression, GroupKFold without shuffle). The ZIP's
`lcm_sg_config.json` = that config with `"vote": 0.75` (`build_y_packages.py --g-vote 0.75`; `json.dumps(dict(c, vote=0.75), indent=1)`).
Inputs read in place : the base public-window cache `$JM/results/analysis/windows_X.npy` (0b83d61a…), `windows_meta.csv` (0dfb2d09…),
`ch_names.json` (62ea4acb…), and the base code (`$JM/backbone`, `$JM/sim/common.py`, competition kit `benchmark_utils`);
the same files are in the base part of this bundle (`../src/train`), and the fit run against them gives the same output files. `k0g_check.py fitcmp` compares two fits; its `child` / `pair` subcommands need
`scripts/s_r5a2_lf6_check.py` (a GPU check outside the fit, not included). The `sgw43` block (vote 0.125) is configured in part 5.

### Part 3 — RawHead v2 and the band-power variant (T1 dbp) — code `src/part3_rh2/`
- Maps (CPU, 1 thread; originally 2026-11-19 03:34 KST, 2.3 s), in `$W/part3_rh2`: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -B scripts/d1v2_maps.py --out <maps>`.
  The map values have no data input (Butterworth `sosfiltfilt` of the 480 × 480 identity); the script then checks the features on 40 of the base public windows
  (`work/legacy/track2_local/data/jm_results/analysis/windows_X.npy`, same sha256 as the base file; the check fails without it, the maps are written before).
- `lcm_rh2.py` = `src/track2_lcm/pkg_lcm_rh2.py` (@24d09f83) + `pkg_lcm_rh2_wrap.py` (@eea15447), text concatenation (`build_d1_packages.py` L102).
- `lcm_t1.py` = header + `scripts/t1_heads.py` (@bcdea89a) `make` verbatim + loader `prep` (`build_sprint_pkg.py` `t1_source()`).
- `lcm_rh2_config.json` = base config with `every` 20, `kinds` "bp", `t1_variant` "dbp" (`build_sprint_pkg.py` L170-175).

### Part 4 — relabel gate — code `src/part4_gate/`
`lcm_gate.py` = `pkg_lcm_gate.py` (@2de70c6f); `lcm_rlg_gpu.py` = `pkg_lcm_rlg_gpu.py` (@4bcfe781); `xt3_ops.py` = the `backbone/xt3_ops.py` (c144ab46…), carried from
the F2n / P2 packages and copied by `build_sprint_pkg.py` L89 (hash asserted L85). `lcm_gate.py` imports `xt3_ops` (registers `PHead2`); `lcm_rlg_gpu.py`
subclasses `KRidge2` / `PHead2` and falls back to the CPU fit. `lcm_gate_config.json`: relabel_gate "unrouted", beta 0.5, rounds 3, cproto_lam 3.0 (the
`rl_b50_r3_cp3`), relabel_gpu true (GPU vs CPU relabel: 0 of 37,611 decisions differ).

### Part 5 — assembly switches (`lcm_wgk*`) — code `src/part5_wgk/`
`lcm_wgk.py` = `pkg_lcm_wgk.py` (@872b6999). `lcm_wgk_config.json` is written by `build_wgk_package.py` (@4433959e) L82-83: sgw43 enabled, vote 0.125; pmo enabled,
w 0.2 (`pm_mix.py` 4792e7ed… / `final_pm.pt` 2f91a6bb… from step 7 of the base pipeline); d3 disabled.

### Part 6 — support tables in `final_route.pt` — code `src/part6_route/`
1. Tables (one RTX 3090, 2 threads; originally 2026-11-17 18:29–19:02 KST, 2,023 s): folder = every member of the base R5a2 ZIP (f84b60c9…) except `final_route.pt`,
   `ident_tables.npz`, `README.md` (`scripts/seed_tables_r5a2.py prep` L39-53); in that folder
   `env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 $PY -B $JM/backbone/final_pack7.py tables --round all --k 0 --out . --alpha 0 --feats ./feats.npz`
   (the base code run unchanged, as `seed_tables_r5a2.py run` L59-62 does). So `seed_F` was computed with the base R5a2 members (buffer mode auth16) on the 2,655 public windows.
   The same code is in the base pipeline of this bundle (`../src/train/backbone/final_pack7.py`).
2. Assembly (CPU): `scripts/build_f2n_plus_package.py --bundle 1.5 --name r5a2_lf6_seed_p2_b15` (@4bcfe781; base package and R4 ZIP paths fixed in L22-24) merges the
   seed keys into the base R5a2 route file and writes `final_route.pt` (8cfac1a7…), `final_lib.py`, `final_members.pt` (functions of `build_seed_packages.py` @362b90b6).
`seed_Y`, `seed_rows`, `seed_names`, `seed_subj` equal the base R4 package; `seed_F` differs from R4 in 31 of 32 heads because R4 used R4 members and R5a2 members were used here.

### Part 7 — assembly of the ZIP — code `src/part7_packaging/`
`src/part7_packaging/assemble_final.py` builds the submission folder and the ZIP in one step from the base package and the R4 package (steps 5 and 6 of
the base pipeline), the personal classifiers (step 7) and the outputs of parts 1 to 6:
`$PY src/part7_packaging/assemble_final.py --base $JM/submission/final_v4a_p1a_r5a2_fast --r4 $JM/submission/final_v4a_p1a_r4 --seedtab $W/seedtab/final_route.pt --ext $W --pm $JM/results/xform/next/g4/pm_final.pt --out <folder> --zip <file.zip>`
It sets the pipeline entries of `final_members.pt` and the two loader lines of `final_lib.py` to those of the R4 package (`configs/packaging/members_lib_diff.md`),
adds the support tables to `final_route.pt`, and copies the static files of the package (`configs/zip/`, `../src/inference/`). With the original
intermediate files it reproduces all 47 files of the ZIP byte for byte (the ZIP container itself differs by its file timestamps). The submission itself was built by a chain of seven builder scripts
(`configs/packaging/PACKAGING_CHAIN.md`; they use a fixed package root); `assemble_final.py` performs their net effect.

## 4. Expected results

All commands were re-run on 2026-11-30 and compared by sha256 with the files of the submitted ZIP:

| Part | Files | Result |
|---|---|---|
| 1 | `lcm_lf_0…5.pt`, window sets and crops, `lcm_lf.py`, `lcm_lf_config.json` | identical |
| 2 | `lcm_sg_0…3.npz`, `lcm_sg_prior.npz`, `lcm_sg.py`, `lcm_sg_config.json` | identical |
| 3 | `lcm_rh2_maps.npz`, `lcm_rh2.py`, `lcm_rh2_config.json`, `lcm_t1.py` | identical |
| 4, 5 | `lcm_gate.py`, `lcm_gate_config.json`, `lcm_rlg_gpu.py`, `lcm_wgk.py`, `lcm_wgk_config.json` | identical |
| 6 | support tables of `final_route.pt` | identical (all 32 heads bit-equal) |
| 7 | the ZIP | `assemble_final.py`: all 47 files identical |

Bit identity holds on RTX 3090 GPUs with the pinned environment, micro-batch 32 / effective batch 64 and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. On other GPU
models or library versions the GPU steps (part 1 training, part 6 tables) give members and tables of the same construction whose bytes may differ.

## 5. Notes

- The original builder scripts of parts 6 and 7 read and write a fixed package root; they are included for reference, and `assemble_final.py` replaces them.
- `RECEIPT_lcm_lf6.json` of the ZIP carries fields that later builders did not update; the configuration files of the ZIP are the values in force:
  `unchanged_jm_files` still lists `final_lib.py`, `final_members.pt`, `final_route.pt`, `README.md`; `lcm_lf_py.source` is the hash before the last patch;
  `sg.vote` 0.5 and the `lcm_sg_config.json` hash are the fit values (shipped vote 0.75); `rh2_every` 10 (shipped 20); `relabel_gate: false` refers to the
  old gate inside `lcm_lf.py` (`lcm_gate.py` is enabled).
