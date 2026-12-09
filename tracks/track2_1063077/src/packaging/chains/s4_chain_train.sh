#!/bin/bash
# S4 step 2: member models of A1 / C1 for round p1 (comparison with the dump builds' models) and for the pseudo-round "all"
cd ${KU_LEGACY_ROOT:-./work/legacy}/track2_jm/backbone; D=../results/xform/s4; PY=work/legacy/anaconda3/envs/ni26_track2/bin/python
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
$PY -W ignore final_pack7.py train --round p1 --k 0 --workers 10 > $D/log_train_p1.txt 2>&1 || { echo TRAIN_P1_FAILED; exit 1; }
$PY -W ignore final_pack7.py train --round all --k 0 --workers 10 > $D/log_train_all.txt 2>&1 || { echo TRAIN_ALL_FAILED; exit 1; }
echo CHAIN_DONE
