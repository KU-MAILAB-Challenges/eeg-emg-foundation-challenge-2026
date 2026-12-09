#!/bin/bash
# FINAL build of R4 (round "all": every public session of the 10 participants) -> ZIP; patched copy (S0) -> ZIP; original vs patched on the p1 streams
R=$HOME/ARPA/EEG_Challenge_2026/track2_jm; PY=$HOME/anaconda3/envs/ni26_track2/bin/python; D=$R/results/xform/s4; cd $R/backbone
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
F=$R/submission/final_v4a_p1a_r4; Z=$R/deliverables/PROTEUS_final_v4a_p1a_r4.zip; FF=${F}_fast; ZF=$R/deliverables/PROTEUS_final_v4a_p1a_r4_fast.zip
[ -e $Z ] || [ -e $ZF ] && { echo ZIP_EXISTS; exit 1; }
CUDA_VISIBLE_DEVICES="" $PY -W ignore final_pack7.py pack --round all --k 0 --alpha 0.1 --out $F || { echo PACK_FAILED; exit 1; }
g=$(bash gpu_pick.sh 4,5); echo "GPU $g"; [ -n "$g" ] || { echo NO_GPU; exit 1; }
CUDA_VISIBLE_DEVICES=$g $PY -W ignore final_pack7.py tables --round all --k 0 --alpha 0.1 --out $F --feats $D/feats_r4_k0_all.npz || { echo TABLES_FAILED; exit 1; }
$PY -W ignore final_pack7.py zip --out $F --zip $Z || { echo ZIP_FAILED; exit 1; }
$PY final_fast.py copy $F $FF || { echo COPY_FAILED; exit 1; }
$PY final_fast.py zip $FF $ZF || { echo ZIPF_FAILED; exit 1; }
CUDA_VISIBLE_DEVICES=$g $PY -W ignore final_fastcheck.py run $F --round p1 --k 0 --tag final_r4_orig || { echo RUN_ORIG_FAILED; exit 1; }
CUDA_VISIBLE_DEVICES=$g $PY -W ignore final_fastcheck.py run $FF --round p1 --k 0 --tag final_r4_fast || { echo RUN_FAST_FAILED; exit 1; }
$PY -W ignore final_fastcheck.py cmp --tags final_r4_orig,final_r4_fast --round p1 --k 0
md5sum $Z $ZF; ls -l $Z $ZF; echo CHAIN_DONE
