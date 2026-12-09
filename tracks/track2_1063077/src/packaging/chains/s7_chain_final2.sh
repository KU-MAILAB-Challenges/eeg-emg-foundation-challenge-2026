#!/bin/bash
# FINAL package <n>2 (n = r5m | r5s | r5a): speed stage from the unpatched folder submission/final_v4a_p1a_<n> -> patched copy -> TF32 fallback ->
# original vs patched on the p1 streams (official path, posteriors) -> inventory -> ZIP.     bash chain_final2.sh <n> <allowed gpus>
R=$HOME/ARPA/EEG_Challenge_2026/track2_jm; PY=$HOME/anaconda3/envs/ni26_track2/bin/python; D=$R/results/xform/s7; cd $R/backbone; N=${1}2
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
F=$R/submission/final_v4a_p1a_$N; FF=${F}_fast; ZF=$R/deliverables/PROTEUS_final_v4a_p1a_${N}_fast.zip
[ -d $F ] || CUDA_VISIBLE_DEVICES="" $PY -W ignore final_pack9.py speed --src $R/submission/final_v4a_p1a_$1 --out $F --name $N || { echo SPEED_FAILED; exit 1; }
if [ ! -d $FF ]; then
  $PY final_fast.py copy $F $FF || { echo COPY_FAILED; exit 1; }
  mkdir -p $D/tmpzip; [ -f $D/tmpzip/PROTEUS_final_v4a_p1a_${N}n_fast.zip ] || $PY final_fast.py zip $FF $D/tmpzip/PROTEUS_final_v4a_p1a_${N}n_fast.zip   # without the TF32 fallback (timing only)
  CUDA_VISIBLE_DEVICES="" $PY -W ignore final_pack9.py tf --out $FF || { echo TF_FAILED; exit 1; }
fi
g=$(bash gpu_pick.sh ${2:-4,5}); echo "GPU $g on $(hostname) $(date -u +%T)"; [ -n "$g" ] || { echo NO_GPU; exit 1; }
CUDA_VISIBLE_DEVICES=$g $PY -W ignore final_fastcheck.py run $F --round p1 --k 0 --tag final_${N}_orig || { echo RUN_ORIG_FAILED; exit 1; }
CUDA_VISIBLE_DEVICES=$g $PY final_fastcheck.py run $FF --round p1 --k 0 --tag final_${N}_fast || { echo RUN_FAST_FAILED; exit 1; }
CUDA_VISIBLE_DEVICES="" $PY -W ignore final_verify9.py pair --tags final_${N}_orig,final_${N}_fast --round p1 --k 0
CUDA_VISIBLE_DEVICES="" $PY -W ignore final_verify9.py pair --tags final_${1}_fast,final_${N}_fast --round p1 --k 0
CUDA_VISIBLE_DEVICES="" $PY -W ignore final_pack9.py inventory --out $FF --json $D/inventory_${N}_fast.json | tail -6 || { echo INVENTORY_FAILED; exit 1; }
[ -f $ZF ] || $PY final_fast.py zip $FF $ZF; md5sum $ZF; ls -l $ZF
echo CHAIN_DONE
