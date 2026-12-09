# Track 03 (sleep onset): method description and audit bundle

This folder describes our final submission `c16_pdl_ready.zip` (sealed W-bMAE 32.07) and contains the code, configurations and instructions to reproduce it. Section 1 explains the method; the other sections give the details.

## 1. Method
### Idea

Every five seconds the model has to say how long it will take until the first N2 epoch. The EEG rarely allows one exact answer: similar drowsy EEG can be followed by N2 after one minute or after ten. We therefore answer in two steps.

1. **Estimate a distribution.** Each of twelve models (the members) gives a probability distribution over the time left until N2, on 121 bins of 5 s from 0 s to "600 s or more". The logarithms of the twelve distributions are averaged with fixed weights, which gives one distribution.
2. **Choose the answer for the metric.** W-bMAE is a weighted absolute error, so the best single answer is a weighted median of the distribution. The reading table gives every bin its weight in the metric and takes the training loss weights out. The correction table rescales the distribution; its multipliers are fitted so that, in each range of elapsed time, the pool's average matches a statistical prior observed in the training data (section 6).

At each window:

```
last 60 s --> EEGNeX, SPaRCNet, TCFormer --> 9 context heads ---------------+
              (the heads also use 104 spectral values of the window,        |
               the elapsed window count and the earlier windows)            |
last 60 s --> ContraWR, AttnSleep (the two window models) ------------------+
45 values per window and the elapsed window count --> GRU ------------------+
(40 EEG measures, 5 sleep-stage probabilities)                              |
                                                                            v
                weighted mean of the twelve log distributions = one distribution
                                                                            v
                                            x reading table x correction table
                                                                            v
                                            weighted median = answer in seconds
```

### Members

Falling asleep shows on several time scales, so the members look back over different spans of the stream.

| Members (run names) | Pool weight | Role |
|---|---|---|
| Context heads, basic version: `pdnex`, `pdsp`, `pdtc` | 0.35 each | up to about 16 minutes of history on top of a 60-s encoder (`nex` EEGNeX, `sp` SPaRCNet, `tc` TCFormer) |
| Context heads, deferred re-weighting: `imdrwnex`, `imdrwsp`, `imdrwtc` | 0.35 each | another emphasis: no loss weights for 20 epochs, loss weights only in the last 10 (Cao et al. 2019) |
| Context heads, late entry: `lt5nex`, `lt5sp`, `lt5tc` | 0.30 each | practice with short streams, which occur when the opening minutes are missing: half of the training streams are only the last 1–3 minutes before N2 |
| Window models: `wwd8cw` (ContraWR), `wwd8at` (AttnSleep) | 1.0 each | the current state only: 60 s of EEG, without the elapsed count as input; stronger weight decay |
| Sequence member: `seqgd` | 0.5 | a separate view of the whole stream: a GRU on simple measures and the sleep-stage probabilities of the public network GSSC, without any of the encoders |

Run names are internal labels: `nex`, `sp`, `tc`, `cw` and `at` stand for the encoder, and `c16` for this ensemble.

### Training

| Step | What is trained | Data | Runs |
|---|---|---|---|
| Stage 0 | five 60-s networks, one per encoder; 10 epochs | public PSG before first N2 | 5 |
| Stage 1 (window stage) | the same networks, continued; 12 epochs | Muse | 5 × (5 folds + final) |
| Stage 2 | nine context heads on three frozen stage-1 networks; 30 epochs | Muse, plus 12 PSG sequences per step | 9 × (5 folds + final) |
| Sequence member | the GRU; 30 epochs, on CPU | Muse and PSG | 1 |
| Correction table | fitted on the out-of-fold predictions of the fold models, then written into the nine final heads (section 6) | Muse | – |

The final runs (`_all`) are trained on all 540 public Muse recordings; they are the ones in the zip. The fold runs (`_f0` … `_f4`) are needed for the correction table.

Reasons for these steps:

- **PSG pretraining (stage 0).** There are only 540 Muse recordings, from 203 people. Laboratory recordings can be used for the same task: from 1,144 public PSG nights we take the part before first N2, four derivations that resemble the Muse channels, and the same label. The encoders learn the task there and continue on Muse in stage 1.
- **Time-stretching (stage 1).** People pass through the same states at different speeds. Half of the 60-s training views are taken at a random speed between 0.5 and 2: their twelve 5-s pieces lie further apart or closer together (the signal itself is not resampled), and the time left is divided by that speed.
- **Context heads on frozen networks (stage 2).** One minute of EEG does not show what came before it. A head is a causal attention network with one token per window: the 160 outputs of the encoder, 104 spectral values of the window and the elapsed window count. Its output is added to the 121 logits of the stage-1 network and is zero at the start of training. The head thus begins with the 60-s prediction and learns a correction from the earlier windows, the spectral values and the elapsed count. The stage-1 networks stay frozen.
- **PSG in stage 2.** For the same reason as in stage 0, every step also has 12 PSG sequences. Their lengths are drawn from those of the Muse streams, so that the elapsed count relates to the time left in the same way as in Muse.
- **TD target (stage 2).** Below the cap of 600 s, the time left falls by 5 s, or one bin, from one window to the next. The head's own prediction for the next window, moved up by one bin, is therefore also a target for the current window. The TD(λ) target (Maystre & Russo 2022) mixes such predictions with the label, so that the predictions along a stream agree with each other. It is used only in training.
- **Front cuts.** The opening minutes of the sealed recordings are not delivered (announcement of 16 November). The heads and the sequence member are therefore trained on streams that start a random 1–6 minutes into the recording, with the elapsed count starting at 0 there.
- **Signal problems.** Home recordings contain lost contacts and movement. The encoder input is detrended, low-pass filtered and scaled robustly. While the networks are trained, each view or stream gets a synthetic corruption with probability 0.5 (lost or flat channel, gain change with noise, movement); the sequence member is trained without them.
- **Correction table.** In cross-validation the pool's average distribution differs from the label frequencies, and the difference depends on the elapsed time. The table corrects this with multipliers fitted to a statistical prior observed in the training data: the label frequencies in each range of elapsed time (section 6).

## 2. Files

| Path | Content |
|---|---|
| `src/` | all code (table below) |
| `configs/jobs_all.txt` | all steps after data preparation: 109 commands with all arguments, in dependency order |
| `configs/ensemble.json` | members, pool weights, packing flags, seeds |
| `environment/requirements.txt` | pinned Python packages |
| `environment/env.sh` | environment variables for the commands below |
| `manifest.csv` | datasets, splits, third-party models and code; our caches, checkpoints, exported GSSC weights, correction table, the submitted zip and the checkpoint folder. The column `sha256` gives the checksum of every checkpoint, of the exported GSSC weights, of the correction table and of the submitted zip; their paths in the column `file` are relative to `track03_artifacts/` |

The original audit package included a 1.9 GB `track03_artifacts/` directory. This repository keeps the source, configurations and artifact checksums. Use section 3.4 to retrain and regenerate the tables. The optional checkpoint-based rebuild in section 3.5 requires access to the original audit artifacts.

| Step | Files in `src/`, in the order they are used |
|---|---|
| Data and splits | `data.py` |
| Model and streaming inference | `submission.py` (the code of the submitted file; also imported by training) |
| Training of the networks | `train.py` (stages 0–2), `arch_pretrain.py` (starts stage 0 of the four encoders other than EEGNeX), `eval.py` (scores at the end of each run) |
| Sequence member | `gsscfeat_gpu.py` (GSSC probabilities), `meas.py` (feature table), `train_seq_g.py` (training) |
| Correction table | `ps_dumpc_gpu.py` (out-of-fold predictions), `rd_prior_fit_pool.py` (fit), `mk_mx.py` (writes the table into copies of the nine heads) |
| Zip | `gssc_port.py` (exports the GSSC weights), `submit.py` (packs the zip and checks it with the official streaming evaluation), `LICENSE_GSSC.txt` and `NOTICE_GSSC.txt` (as in the zip) |
| Running all jobs | `gpu_queue.py` (runs `jobs_all.txt` on several GPUs) |

## 3. Rebuilding the submission

### 3.1 Environment

Run all commands in bash; start in this folder.

```bash
conda create -n t3 python=3.12.14 pip -y && conda activate t3
pip install -r environment/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

`requirements.txt` lists the packages of the environment we used (torch 2.14.0+cu126, numpy 2.5.2, neuralbench 0.4.0, …), except `mamba_ssm`, which no script needs.

### 3.2 Work root

All outputs go to one work root, kept apart from the code:

```bash
export T3_ROOT=/path/to/work_root
git clone https://github.com/neural-interfaces26/2026-competition $T3_ROOT/competition
git -C $T3_ROOT/competition checkout 2b53aec91c111f8b5423b6674f096c48cc1a99af
pip download gssc==0.0.9 --no-deps -d $T3_ROOT/ext && unzip -q $T3_ROOT/ext/gssc-0.0.9-py3-none-any.whl -d $T3_ROOT/ext/gssc
source environment/env.sh      # in this folder: sets T3_SRC and PYTHONPATH, 4 threads per process; creates runs/ work/ submissions/
cd $T3_ROOT                    # the commands below are run from the work root
```

In a new shell, activate the environment, export `T3_ROOT` and source `env.sh` again. Disk space: 1.1 GB for the raw Muse data, about 4.6 GB for the caches and the downloaded PSG parts, and about 2 GB for the outputs of the whole pipeline; for 3.5, the original audit artifact directory needs 1.9 GB.

### 3.3 Data preparation (CPU)

The Muse dataset (NEMAR nm000287, version 1.0.0) must be in `$T3_ROOT/competition/tracks/sleep_onset/data/neural_compet/Interaxon2026Muse`. We used a copy of the dataset folder (`dataset_description.json`, `participants.tsv`, `sub-001`, …). The kit can also download it to this folder (1.1 GB):

```bash
pip install nemar-py==0.3.3 && (cd competition && benchopt prepare tracks/sleep_onset -d Interaxon2026Muse)
```

Then build the three caches:

```bash
python $T3_SRC/data.py            # data/muse.npz       540 recordings, 80,975 windows (official kit pipeline, no filtering)
python $T3_SRC/data.py psg        # data/psg.npz        1,144 nights, 271,908 windows (range requests to PhysioNet's open-data bucket)
python $T3_SRC/data.py psgstage   # data/psg_stage.npz  sleep stage of each PSG window (needed by gsscfeat_gpu.py)
```

### 3.4 Training, correction table and zip

```bash
python $T3_SRC/gpu_queue.py $T3_SRC/../configs/jobs_all.txt --gpus 0,1,2,3,4,5,6,7
```

This runs all 109 commands and writes `$T3_ROOT/submissions/c16_pdl.zip` (we submitted ours under the name `c16_pdl_ready.zip`). The queue starts a command when the files it needs exist: one job per GPU with at least 8,000 MiB of free memory (`--floor`) and up to two CPU jobs, all with the work root as working directory. `--gpus` takes card numbers as in `nvidia-smi`; a preset `CUDA_VISIBLE_DEVICES` does not limit the queue. Logs are in `runs/logs/`. Finished jobs are skipped when the queue is started again; first stop any of its jobs that are still running. `{SRC}` in the job list stands for `$T3_SRC`. The commands can also be run by hand in the order of the file. The training arguments are those of our original runs. One command of each kind:

```bash
# stage 0: PSG pretraining
python $T3_SRC/train.py --fold -1 --name viewpsg --psg pre --aug 1 --guard 1 --view 12 --front 1 --tdep 4 --sd 0.5 --rstart 0.5 --epochs 10 --gpu 0
python $T3_SRC/arch_pretrain.py --arch sparcnet --fold -1 --name archsparcnetp --psg pre --aug 1 --guard 1 --view 12 --front 1 --rstart 0.5 --epochs 10 --gpu 0
# stage 1: window stage on Muse (--fold 0..4 or all)
python $T3_SRC/train.py --fold all --name viewwinvw --aug 1 --guard 1 --view 12 --front 1 --tdep 4 --sd 0.5 --rstart 0.5 --epochs 12 --init runs/viewpsg_psg --vwarp 0.5 --gpu 0
python $T3_SRC/train.py --arch contrawr --fold all --seed 0 --name wwd8cw --aug 1 --guard 1 --view 12 --front 1 --rstart 0.5 --epochs 12 --vwarp 0.5 --wd 0.8 --init runs/archcontrawrp_psg --gpu 0
# stage 2: context heads (imdrw adds --drw 20, lt5 adds --plate 0.5,12,36)
python $T3_SRC/train.py --fold all --seed 0 --name pdnex --tdep 4 --sd 0.5 --aug 1 --guard 1 --view 12 --front 1 --ctx 48 --freeze 1 --crop 1 --gain 1 --psg mix --xread 1 --spec 1 --srob 1 --warp 0 --td 0.97 --hdim 128 --hlayers 4 --epochs 30 --fine 1 --pdrop 1,6 --init runs/viewwinvw --gpu 0
# sequence member
python $T3_SRC/gsscfeat_gpu.py --fold 0 --name gsscfeat --gpu 0 && python $T3_SRC/meas.py
python $T3_SRC/train_seq_g.py --fold all --name seqgd --pdrop 1,6 --gssc 1
# correction table and zip
python $T3_SRC/ps_dumpc_gpu.py --fold 0 --name psc --runs pdnex,pdsp,pdtc,imdrwnex,imdrwsp,imdrwtc,lt5nex,lt5sp,lt5tc,wwd8cw,wwd8at --C 24,36,48,60,72 --gpu 0
python $T3_SRC/rd_prior_fit_pool.py --out c16 --mem pdnex:0.35,pdsp:0.35,pdtc:0.35,imdrwnex:0.35,imdrwsp:0.35,imdrwtc:0.35,lt5nex:0.3,lt5sp:0.3,lt5tc:0.3,wwd8cw:1,wwd8at:1
python $T3_SRC/mk_mx.py --src runs/pdnex_all --pd runs/pdnex_all --table work/tables/rd_prior_final_c16.npz --dst runs/pdnexc16_all --name mkc16pdnex --gpu 0
python $T3_SRC/gssc_port.py
python $T3_SRC/submit.py --graph --pool --share --as c16_pdl --w 0.35,0.35,0.35,0.35,0.35,0.35,0.3,0.3,0.3,1,1 --seq runs/seqgd_all/seq.pt:0.5 runs/pdnexc16_all runs/pdspc16_all runs/pdtcc16_all runs/imdrwnexc16_all runs/imdrwspc16_all runs/imdrwtcc16_all runs/lt5nexc16_all runs/lt5spc16_all runs/lt5tcc16_all runs/wwd8cw_all runs/wwd8at_all
```

To train only the models in the zip (7.9 GPU-hours), run these jobs of the list by hand, in file order: the five stage-0 jobs, the 14 network jobs `*_all` and the jobs of the sequence member (`gsscfeat`, `meas`, `seqgd_all`). This shorter route also requires the original correction table. If you have the audit artifacts, copy `work/tables/rd_prior_final_c16.npz` from that directory to `$T3_ROOT/work/tables/`. Otherwise run the full job list to fit the table from out-of-fold predictions. Then run the nine `mkc16*` jobs, `gssc_port` and `zip_c16`.

Flags of `submit.py`: `--pool` averages the members' log posteriors with the weights `--w` and reads the pooled posterior once; `--share` computes an encoder shared by several members only once; `--graph` replays the per-window computation of a stream as a CUDA graph when run on a GPU (same values up to float32 rounding); `--seq file:weight` adds the sequence member to the pool.

The last line of a network training log, `[done] … W-bMAE val … · test … · MACRO …`, gives the score on unseen participants, on seen participants and their mean, on complete recordings (stage 0: of the official split). Runs with `--fold all` train on every public recording, so their scores are in-sample.

### 3.5 Optional rebuild with the original audit checkpoints

With access to the original audit artifact directory, set `T3_AUDIT_ARTIFACTS` to its absolute path. Use a new work root to protect existing runs. After 3.1, 3.2 and the Muse part of 3.3 (`data/muse.npz`):

```bash
cp -a "${T3_AUDIT_ARTIFACTS:?Set the original audit artifact path}/." "$T3_ROOT/"  # runs/, work/ and submitted zip
cd $T3_ROOT && mkdir stored && mv runs/*c16_all stored/                     # mk_mx.py does not overwrite existing heads
grep -E '^(table_c16|mkc16|gssc_port|zip_c16)' $T3_SRC/../configs/jobs_all.txt | cut -d'|' -f4- | sed "s#{SRC}#$T3_SRC#" > rebuild.sh
bash -e rebuild.sh                                                          # writes submissions/c16_pdl.zip
unzip -oq submissions/c16_pdl.zip weights.pt -d rebuilt && unzip -oq c16_pdl_ready.zip weights.pt -d submitted
cmp rebuilt/weights.pt submitted/weights.pt && echo identical               # weights.pt of the rebuilt zip and of the submitted zip
```

The 12 commands in `rebuild.sh` also run without a GPU (30–45 minutes per `mkc16*` job with 4 CPU threads). The last one packs the zip and runs the official streaming check (about two hours on CPU). Do not start the queue in this work root: it would train everything again and overwrite the checkpoints.

In the original audit, the rebuilt `weights.pt` matched the one in the submitted zip byte for byte. It holds all weights of the submission: the nine heads with the correction table written in, the two window models, the sequence member and the GSSC weights. Only the comments, docstrings and messages of `submission.py` differ, so the zip as a whole differs.

## 4. Hardware and runtime

We used 8 × NVIDIA GeForce RTX 3090 (24 GB, driver 535.183.01), 2 × Intel Xeon Gold 6226R (64 threads in total), 502 GB RAM, Ubuntu 20.04, Python 3.12.14 and PyTorch 2.14.0 with CUDA 12.6, with one job per GPU and 4 CPU threads per job. Most jobs used 4–8 GB of GPU memory; the highest sampled value was 18 GiB.

Runtime, measured in a complete re-run of the pipeline on these eight GPUs:

| Step | Jobs | GPU-hours | Longest job |
|---|---|---|---|
| Sequence member (GSSC features on GPU; feature table, training and export of the GSSC weights on CPU) | 4 | 0.1 | 11 min |
| Stage 0, PSG pretraining | 5 | 3.5 | 63 min |
| Stage 1, window stage on Muse | 30 | 6.3 | 24 min |
| Stage 2, context heads | 54 | 15.5 | 37 min |
| Out-of-fold predictions for the correction table | 5 | 0.4 | 6 min |
| Correction table (CPU) and writing it into the nine heads | 10 | 0.2 | 3 min |
| Packing and official streaming check of the zip (CPU) | 1 | – | 110 min |
| Total | 109 | 26.0 | |

The re-run took about 5.7 hours of wall-clock time; the last 1.8 hours are the CPU check of the zip. Of the 26.0 GPU-hours, 7.9 are the 19 runs that lead to the weights in the zip (5 pretraining runs, 5 window-stage runs, 9 heads) and 17.8 are the 70 fold models and their 5 prediction jobs, which the correction table needs. The remaining 0.3 are the GSSC features and writing the table into the heads.

Compute estimate (rule 4), for one run of the pipeline from training to the checked zip: 26.0 GPU-hours on RTX 3090 cards plus about 2 hours of CPU jobs with 4 threads.

Data preparation: the Muse cache takes 2 minutes on CPU. The PSG cache downloads the pre-N2 segments of 1,145 records with 16 parallel requests (one record has no usable segment, so 1,144 nights remain); the time depends on the connection.

Inference takes about 83 ms per window on an RTX 3090.

## 5. Configuration and seeds

- Every network run uses seed 0 (`--seed 0`, or the default of `train.py`), which sets the PyTorch and NumPy generators. The sequence member uses 100 × `--seed` + the fold number, and `--fold all` counts as 9, so its final run uses seed 9.
- Cross-validation split (`data.split`): participants are dealt into five groups with seed 20261026, and the held-out night of a seen participant is chosen with seed 20261027.
- No early stopping or checkpoint selection: every run trains for a fixed number of epochs, and its last weights are used.
- Optimiser: AdamW, one-cycle schedule (10 % warm-up, cosine), gradient clipping 1.0, fp32. Stages 0 and 1: batches of 64 views, peak learning rate 1e-4, weight decay 0.05 (0.8 for the two window models in stage 1). Stage 2: one step is 12 Muse streams plus 12 PSG sequences, head learning rate 1e-3, weight decay 0.05, stage-1 network frozen. Sequence member: 30 epochs, peak learning rate 1e-3, weight decay 0.05, 12 Muse streams and 12 PSG nights per step, CPU.
- The Muse training streams of stage 2, and all training streams of the sequence member (its GSSC values are computed on the uncut recordings), start S whole minutes after the recording's first window, S uniform on {1, …, 6} (`--pdrop 1,6`), and run to first N2. For the `lt5*` heads a stream is, with probability 0.5, only the last 12–36 windows before first N2 (`--plate 0.5,12,36`). A PSG sequence of stage 2 is the last L windows before first N2 of a random night with at least L windows, with L drawn from the lengths of these Muse streams.
- The announcement of 16 November gives no number of minutes; the 1–6 minutes in training and the 2–6 minutes in the fit of the correction table are our choice.
- All arguments are in `configs/jobs_all.txt`. Options that are not given keep their defaults in `train.py`; section 9 describes the options used.

## 6. Targets, tables and calibration

There is no routing: every member runs on every window of every stream, with the same weights.

### Training targets

- Label: seconds to first N2 clipped to [0, 600] (the official target), on 121 bins of 5 s; the last bin means "600 s or more". The soft target is HL-Gauss (a Gaussian with σ = 0.75 bins integrated over the bins; Farebrother et al. 2024), trained with cross-entropy.
- Context heads (`--td 0.97`, `td_target` in `train.py`): the TD(λ) target, built in each training step from the head's own predictions for the later windows of the training stream, each shifted by its distance in bins, and mixed with the label.
- Stage 1 (`--vwarp 0.5`, `vwarp_batch` in `train.py`): with probability 0.5 a 60-s view is read at a random speed r ~ logU(0.5, 2), and its target becomes the time to first N2 divided by r, clipped to [0, 600].
- Sequence member: the same cross-entropy plus 0.1 × a loss for predicting the 45 values of the next window (as in Dynamic-DeepHit).
- Two training targets use the output of a network: the TD target uses the head's own predictions, and five of the 45 values above are GSSC probabilities. The label for the time left always comes from the sleep-stage annotation.

### Loss weights

Windows are weighted by 1 / (number of training windows in their metric range: [0, 40), [40, 90), [90, 300), [300, 600] s), because otherwise the many windows far from N2 would dominate. Stages 0 and 1 do this by drawing the views, with replacement, with probability proportional to these weights; stage 2 and the sequence member put the weight on each window's loss. The `imdrw*` heads train without these weights for the first 20 epochs (`--drw 20`). PSG windows use the Muse counts in stage 2 and their own counts in the sequence member. Because of the weights, the members give the rare ranges near N2 too much probability; the reading table takes this out at inference, and the fit of the correction table takes it out separately.

### Reading table `wtab` (300 × 121, stored in every head checkpoint)

W-bMAE averages the error inside each of the four ranges of a recording and then weights the ranges 10 / 5 / 3 / 1. How much one window counts therefore depends on its range and on how many windows the stream has in that range. Suppose the true time left at elapsed window count t is bin k. Then the stream has t + k + 1 windows, and the metric definition gives the weight of one window in the range of bin k. For example, 3 minutes into a stream (t = 35), an answer of 20 s implies 40 windows. Eight of them are in the range 0–40 s and the weights of the non-empty ranges add up to 10 + 5 + 3 = 18, so one of these windows counts 10 / (8 × 18) = 0.069. An answer of 450 s implies 126 windows, 66 of them in the range 300–600 s, and one of these counts 1 / (66 × 19) = 0.0008. Each candidate implies its own stream length; the real length is not used.

The table holds this weight for every t and k, divided by the average training weight of bin k. For the last bin the time left is not known, so the weight is averaged over the complete training recordings that are long enough (if there is none, the shortest possible stream, t + 121 windows, is used). `exact_read` in `train.py` computes the table from the metric definition and the training labels when a head is trained (`--xread 1`). The answer is the weighted median of the pooled distribution, interpolated within its bin and clipped to 0–600 s.

### Correction table (5 × 9, `work/tables/rd_prior_final_c16.npz`)

One multiplier per (elapsed bucket, label group), multiplied into the reading weights and fitted on the public Muse recordings. Elapsed buckets: 0–1, 1–3, 3–6, 6–12 and more than 12 minutes since the first delivered window. Label groups: 0–20, 20–40, 40–65, 65–90, 90–150, 150–300, 300–450, 450–595 s and "600 s or more".

Fit (`ps_dumpc_gpu.py`, `rd_prior_fit_pool.py`): the fold models of the eleven network members predict the recordings held out from their training, as streams whose first 24, 36, 48, 60 or 72 windows (2–6 min) are removed and whose elapsed count restarts at 0. This gives 3,252 streams from 538 of the 540 recordings (two are not longer than the shortest cut; 153 nights are held out in two folds), each predicted by models that did not train on that recording. The members' log posteriors are pooled with the weights of section 1, and the loss weights are taken out by multiplying with the number of training windows of each metric range. Then, for each elapsed bucket, the multipliers are updated 60 times so that the average posterior of the bucket gives each label group the frequency it has there (counted in windows, with 0.5 added to each count; the multiplier of the first group is fixed at 1). The multipliers depend on these label frequencies and on the pool's average probabilities. The sequence member has no fold models and is not part of the fit; in the zip the same table is applied to the pool of all twelve members.

The 5 × 9 table is regenerated locally and its fitted values are excluded from this copy. The table is the same for every stream; the elapsed count only selects its row. Its multipliers fit the pool to a statistical prior of the time left until sleep onset (first N2): the label frequencies observed in the shortened training streams in each range of elapsed time. `rd_prior_fit_pool.py` also prints the cross-validated W-bMAE of the pool of the eleven members, without the correction table and with correction tables fitted without the scored fold.

`mk_mx.py` writes `wtab` × table into copies of the nine head checkpoints (`runs/<head>c16_all`). The pool is read once, with the table of the first head; the code checks that the nine tables are identical.

### Other derived values

- Standardisation, stored in the checkpoints: from the Muse training windows of each run, the median and IQR / 1.349 of the 104 spectral values of the head tokens and of the 45 values of the sequence member (in its training, PSG windows use their own statistics); also the running batch-norm statistics of the encoders.
- Spectral values (104, `spectral` in `submission.py`): for each channel pair (TP9/TP10 and AF7/AF8; minimum over the live channels at each frequency and for the line length, `--srob 1`), the log power in 7 bands and in 39 bands of 1 Hz relative to the total, the log total power, three spectral centroids and the log line length; plus the log power of AF7 − AF8 at 0.2–1 Hz (horizontal eye movements) and the difference in log power at 0.5–2 Hz between the two pairs.
- Measures of the sequence member (40, `seq_measure` in `submission.py`): for each channel pair (averaged over the live channels), the log power in 6 bands, the same relative to the total, 4 ratios and the log total power; plus slow frontal power (0.2–0.6 Hz), two line lengths, two left–right differences and the number of live channels.
- PSG amplitude: `data.load_psg` multiplies each PSG channel by one constant per dataset so that its median window SD equals that of Muse (HMC 0.621 / 0.218 / 0.240 / 0.758 and PhysioNet 2018 0.787 / 0.456 / 0.232 / 0.816 for TP9 / AF7 / AF8 / TP10). The Muse reference, `MUSE_SD` in `data.py`, is the median window SD of 20,000 windows of the official training split; the calculation is in the comment above it. The PSG derivations that stand in for the Muse channels are described in the comment above `PSG` in `data.py` and computed in `_psg_one`.
- GSSC input scale: the sequence member gets five sleep-stage probabilities per window from the frozen GSSC network, computed from the last 30 s of the derivations −TP9 and −TP10 (the two results are averaged). The input scale c = 0.5 was chosen among {0.5, 0.75, 1.0} as the value with the highest AUC of P(wake) for wake against N1 on public PSG pre-N2 segments (`gsscfeat_gpu.py`); it is `GSSC_C` in `submission.py`.
- Ensemble weights: fixed numbers in the packing command, chosen by hand after comparing the scores of candidate ensembles.

## 7. Data and pretrained weights

Details are in `manifest.csv`.

- Public pretrained weights: none for initialisation. All five encoders start from random weights, and stage 0 is our own pretraining on the two PSG datasets below. The only third-party weights in the submission are those of GSSC 0.0.9 (Greifswald Sleep Stage Classifier, Hanna & Flöel 2023, AGPL-3.0; `sig_net_v1.pt` from the PyPI wheel). Only its EEG pathway is used, frozen, as a feature extractor for the sequence member (pool weight 0.5 of 5.5). Its weights are inside `weights.pt` (key `gssc`), and its licence and notice files are in the zip. According to its paper it was built on 3,314 nights from four NSRR datasets (SHHS2, CFS, NCHSDB, WSC), 2,652 of them used for training and the rest for validation and testing. We used the published weights only, not those datasets.
- Muse sleep-onset EEG (NEMAR nm000287, v1.0.0, CC BY-NC-SA 4.0): all 540 public recordings. Cross-validation is by participant (`data.split`): in fold k the validation part holds every night of one fifth of the participants (unseen people) and the test part one night of each multi-night participant of the next fifth (seen people, new night), which mirror the two halves of the sealed score. The final models train on all 540 recordings.
- HMC sleep staging database v1.1 (PhysioNet, CC BY 4.0), 151 nights, and the PhysioNet/CinC Challenge 2018 training set v1.0.0 (ODC-By 1.0), 993 nights. From each night we use only the segment before the first N2 epoch (at most 1,500 s, the range of the Muse segments), labelled with the seconds to first N2, with four derivations chosen to resemble the Muse channels. They are used for stage 0, mixed into stage 2, and for the sequence member.
- The encoders are re-implementations of the braindecode 1.8.1 classes EEGNeX, SPaRCNet, TCFormer, ContraWR and AttnSleep (no weights taken), placed behind our own front end (per-window detrending, 35 Hz low-pass, robust scaling). EEGNeX has four additional dilated convolution blocks (`--tdep 4`), and AttnSleep is applied to each channel separately and merged by a linear layer.

## 8. What the model uses at inference

For each window: the current window, earlier windows of the same stream, and the number of windows received so far in the stream. It does not use the real stream length, later windows, identifiers, timestamps, or data or state from another stream.

- Look-back: the encoders see the last 12 windows (60 s), and GSSC sees the last 30 s. The four attention layers of a head reach back over up to 189 tokens; with the 60-s view of the oldest token this makes up to 200 windows (about 17 minutes). The sequence member keeps a GRU state and attends over its earlier hidden states of the same stream.
- `reset_state()`, which the official streaming evaluation calls for every stream, clears the state. Only a CUDA stream handle and a flag for a failed graph capture are shared between streams; neither contains data.
- The elapsed window count t is an input of the head tokens and of the sequence member, as log(1 + t) / log(301). It also selects the row of the reading table, into which the correction table is already multiplied. The two window models do not receive it.
- At the start of a stream the missing part of the 60-s view and of the 30-s GSSC input is filled by repeating the first delivered window, and attention positions that do not exist yet are masked.

## 9. Options of `train.py` and `train_seq_g.py` used in the commands

| Option | Used in | Meaning |
|---|---|---|
| `--fold` | all | `-1` with `--psg pre`: PSG only (stage 0); `0`–`4`: cross-validation fold; `all`: all 540 Muse recordings. The run folder is `runs/<name>_psg`, `_f0` … `_f4` or `_all` |
| `--init runs/x` | stages 1, 2 | start from `runs/x/weights.pt`; if that file does not exist, from the run of the same fold (`runs/x_f0` … `runs/x_all`) |
| `--arch` | four encoders | `sparcnet`, `tcformer`, `contrawr`, `attnsleep` (default: EEGNeX) |
| `--psg pre`, `--psg mix` | stage 0, stage 2 | train on the PSG windows only; add 12 PSG sequences to every head step |
| `--view 12` | all | encoder input is the last 12 windows (60 s) |
| `--front 1` | all | front end of the encoders, per window: NaN / inf set to 0, channel mean removed, flat channels set to 0; then linear detrend, 35 Hz low-pass, robust scaling, clip at ±20 |
| `--guard 1` | all | the same clean-up (NaN / inf, channel mean, flat channels) also before the spectral values of the head tokens; no effect in stages 0 and 1 |
| `--aug 1` | all | with probability 0.5, one synthetic corruption from a random window to the end (dropped channel, flat value, gain change with noise and mains line, motion bumps) |
| `--tdep 4 --sd 0.5` | EEGNeX runs | four additional dilated convolution blocks with stochastic depth 0.5 |
| `--rstart 0.5` | stages 0, 1 | with probability 0.5 the history inside a view is shortened to 0–11 windows, so that the repeated windows at the start of a recording do not become a sign of "far from N2" |
| `--vwarp 0.5` | stage 1 | time-stretched views with rescaled target (section 6) |
| `--wd 0.8` | window models, stage 1 | AdamW weight decay (default 0.05) |
| `--ctx 48 --hdim 128 --hlayers 4`, `--freeze 1` | stage 2 | context head of four attention layers of width 128, each over the last 48 positions, on a frozen stage-1 network |
| `--crop 1 --pdrop 1,6` | stage 2 (`--pdrop` also for the sequence member) | front cuts of the training streams (section 5); at least the last 12 windows are kept |
| `--plate 0.5,12,36` | `lt5*` | late entry (section 5) |
| `--drw 20` | `imdrw*` | no loss weights during the first 20 epochs |
| `--gain 1` | stage 2 | random gain per stream and channel, log-uniform between 0.5 and 2 |
| `--spec 1 --srob 1 --fine 1` | stage 2 | 104 spectral values of the current window in each head token |
| `--td 0.97`, `--xread 1` | stage 2 | TD(λ) target; reading table `wtab` (section 6) |
| `--gssc 1` | sequence member | adds the five GSSC probabilities to the 40 measures |

`--warp 0` has no effect; it is the only value of this option that `train.py` accepts. `--name`, `--seed`, `--epochs` and `--gpu` are the run name, the seed, the number of epochs and the CUDA device index (always 0, because the queue selects the card).
