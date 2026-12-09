#!/bin/bash
# Track 02, submission 1063077 — commands of the base pipeline, in dependency order, as they were run.
# Layout expected (ROOT = src/train):  ROOT/backbone  ROOT/sim  ROOT/scripts  ROOT/2026-competition (kit, commit 442edcd)
#                                      ROOT/data  ROOT/results  ROOT/submission  ROOT/deliverables
# Environment: environment/requirements_train_frozen.txt; NEURALBENCH_CONFIG pointing at ROOT/data, ROOT/cache, ROOT/results.
ROOT=${ROOT:-$(cd "$(dirname "$0")/../src/train" && pwd)}; PY=${PY:-python}
export PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2
set -e

# 0. data: official windows of the kit's NeuralBench stream task -> results/analysis/{windows_X.npy,windows_meta.csv,ch_names.json}
$PY ../data_prep/analyze_proteus.py $ROOT                      # run from src/train; needs the kit and the downloaded dataset nm000290

cd $ROOT/backbone; mkdir -p $ROOT/results/dg/logs $ROOT/submission $ROOT/deliverables       # log and output folders
# 1. ensemble members on EA-aligned windows, all 14 public sessions (pseudo-round "all", seed set k = 0)
#    stage 1 (independent; one process per GPU)
for s in fx fxb fxc fxd fxe fxseg fxseg2; do $PY -W ignore final_train.py --round all --steps $s --worker $s; done
CUDA_VISIBLE_DEVICES="" $PY -W ignore final_train.py --round all --steps xc --worker cpu
#    stage 2 (needs fx, fxb, fxc, fxseg of stage 1: teachers)
$PY -W ignore final_train.py --round all --steps fxs,xf:spec2d,xf:spec2d-s1,xf:spec2d-s2 --worker L20
$PY -W ignore final_train.py --round all --steps fxpA,xf:spec2d-s3,xf:spec2d-s4,xf:cwt2d --worker L21
$PY -W ignore final_train.py --round all --steps xf:cwt2d-s1,xf:cwt2d-s2,xf:dgcnn,xf:dgcnn-s1 --worker L22
$PY -W ignore final_train.py --round all --steps xf:dgcnn-s2,xf:deseq --worker L23
for s in fxW1 fxW2 fxW3 fxw; do $PY -W ignore final_train.py --round all --steps $s --worker $s; done
# 2. members on log-Euclidean re-centred windows (needs stage-1 fx teachers)
$PY -W ignore final_train.py --round all --steps rie --worker rieall
# 3. member groups SP + E1, A1 + C1, M (CPU; logistic regressions and 5 small bilinear nets)
CUDA_VISIBLE_DEVICES="" $PY -W ignore final_pack6.py train --round all --workers 8
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 $PY -W ignore final_pack7.py train --round all --k 0 --workers 10
CUDA_VISIBLE_DEVICES="" $PY -W ignore final_pack9.py train --round all --workers 8
# 4. personal experts (4 variants x 10 participants), fine-tuned from the ensemble's students
$PY final_experts.py --round all --k 0 --variants pC,pBb,pBc,pBs

# 5. assembly: members + identification + routing/support tables + experts (R4), then the derived builds
F=$ROOT/submission/final_v4a_p1a_r4
CUDA_VISIBLE_DEVICES="" $PY -W ignore final_pack7.py pack --round all --k 0 --alpha 0.1 --out $F
$PY -W ignore final_pack7.py tables --round all --k 0 --alpha 0.1 --out $F --feats $ROOT/results/xform/s4/feats_r4_k0_all.npz     # GPU: routing/support tables
$PY final_pack8.py derive --src $F --out $ROOT/submission/final_v4a_p1a_r4n
$PY final_pack9.py derive --src $ROOT/submission/final_v4a_p1a_r4n --out $ROOT/submission/final_v4a_p1a_r5m --round all --k 0  # + member group M
$PY final_pack9.py buf    --src $ROOT/submission/final_v4a_p1a_r5m --out $ROOT/submission/final_v4a_p1a_r5a --mode auth16 --name r5a
CUDA_VISIBLE_DEVICES="" $PY -W ignore final_pack9.py speed --src $ROOT/submission/final_v4a_p1a_r5a --out $ROOT/submission/final_v4a_p1a_r5a2 --name r5a2
# 6. speed patch (same predictions) and ZIP of the R5a2 base package
$PY final_fast.py copy $ROOT/submission/final_v4a_p1a_r5a2 $ROOT/submission/final_v4a_p1a_r5a2_fast
CUDA_VISIBLE_DEVICES="" $PY -W ignore final_pack9.py tf --out $ROOT/submission/final_v4a_p1a_r5a2_fast
$PY final_fast.py zip $ROOT/submission/final_v4a_p1a_r5a2_fast $ROOT/deliverables/PROTEUS_final_v4a_p1a_r5a2_fast.zip

# 7. personal classifiers of member group M (final_pm.pt, pm_mix.py)
mkdir -p $ROOT/results/xform/next/g4
$PY xg4_pack.py train                                    # -> results/xform/next/g4/pm_final.pt (= final_pm.pt of the ZIP); reads the step-6 package for a consistency check

# 8. verification of a package folder / ZIP (see README "Checking a rebuilt package")
#    $PY -W ignore final_fastcheck.py run <folder> --round p1 --k 0 --tag <tag>;  $PY -W ignore final_verify9.py pair --tags a,b --round p1 --k 0
#    bash ../scripts/codabench_replay.sh <zip> <work dir> <gpu>

# 9. extension components (LF6, path-signature members, RawHead v2, relabel gate, support tables of the final package, final assembly
#    of PROTEUS_wgkh1s_rlg_dbp_w144_jm.zip): ext/configs/commands.sh, described in ext/README.md parts 1 to 7
