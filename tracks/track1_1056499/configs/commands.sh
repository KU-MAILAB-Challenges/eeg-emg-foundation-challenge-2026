#!/bin/bash
# Commands that rebuild submission 1056499 (jm_ens6t2_20261115.zip). Run from track1_1056499/.
set -euo pipefail
: "${KIT:?Set KIT to the competition kit checkout}"
: "${ARR:?Set ARR to the array output directory}"
: "${DATA:?Set DATA to the training data directory}"
: "${MODELS:?Set MODELS to the checkpoint output directory}"
: "${IMG_CONCEPT:?Set IMG_CONCEPT to the Alljoined target-index table}"
export KIT ARR DATA MODELS
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4

# The training subprocess changes directory. Resolve the input and output roots first.
absolute() { python -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$1"; }
KIT=$(absolute "$KIT")
ARR=$(absolute "$ARR")
DATA=$(absolute "$DATA")
MODELS=$(absolute "$MODELS")

python src/data_prep/dump_arrays.py xu2025alljoined "$ARR"
python src/data_prep/dump_arrays.py gifford2022large "$ARR"

mkdir -p "$DATA" "$MODELS"
for f in X_train.npy X_val.npy X_test.npy meta_train.csv meta_val.csv meta_test.csv targets_dinov2.npy info.json; do
  ln -sfn "$ARR/xu2025alljoined/$f" "$DATA/$f"
done
cp "$IMG_CONCEPT" "$DATA/img_concept.npy"
python src/data_prep/prep_things2.py "$DATA"
if [[ -n "${THINGS2_MAP:-}" ]]; then
  cp "$THINGS2_MAP" "$DATA/things2_map_all.npz"
else
  python src/data_prep/t2_align.py "$DATA" all
fi

# 3. the six members (all 20 Alljoined participants + THINGS-EEG2, seed 0). The first HF download of brain-bzh/reve-base needs network.
T2=t2map=reref,t2scale=1
COMMON=(--data "$DATA" --method base --extra things2 --round all --seed 0 --out "$MODELS/../results_final" --save_model "$MODELS")
cd src/train
python dg_train_t2s.py --backbone cogcap --hp rep=3,$T2 --epochs 12 --bs 1024 "${COMMON[@]}"
python dg_train_t2s.py --backbone srt --hp rep=3,gate=full,$T2 --epochs 12 --bs 1024 "${COMMON[@]}"
python dg_train_t2s.py --backbone reve --hp rep=3,lr_enc=0.0001,$T2 --epochs 6 --bs 512 "${COMMON[@]}"
python dg_train_t2s.py --backbone reve --hp rep=3,lr_enc=0.0002,$T2 --epochs 6 --bs 512 "${COMMON[@]}"
python dg_train_t2s.py --backbone reve --hp rep=3,lr_enc=0.0003,$T2 --epochs 6 --bs 512 "${COMMON[@]}"
python dg_train_t2s.py --backbone reve --hp rep=3,lr_enc=0.0001,unnorm=1,$T2 --epochs 6 --bs 512 "${COMMON[@]}"
cd ../..

# 4. submission ZIP, checks on the public split, official benchopt replay
python src/submission/build_final.py --models "$MODELS" --data "$DATA" --out build --name jm_ens6t2 \
  --members "cogcap=cogcap+things2__base__rep3_t2*,srt=srt+things2__*,reve=reve+things2__base__rep3_lr_enc0.0001_t2*,reve2=reve+things2__base__rep3_lr_enc0.0002_*,reve3=reve+things2__base__rep3_lr_enc0.0003_*,reve4=reve+things2__base__rep3_lr_enc0.0001_unnorm1_*"
python src/submission/test_submission.py --zip build/jm_ens6t2.zip --ref build/ref.pt --data "$DATA" --official "$KIT/benchmark_utils/metrics.py" --trust-local-artifacts
# PYB=<bin folder of the inference environment> bash src/submission/replay_official.sh build/jm_ens6t2.zip 0
