#!/usr/bin/env bash
# Local contract check with the official benchopt benchmark on the real warm-up study (no download: reuses
# data/neuralbench through BENCHOPT_DATA_HOME). Usage: bash scripts/check_submission.sh submissions/<name>
set -eu
SUB=$(readlink -f "$1")
REPO=${KU_LEGACY_ROOT:-./work/legacy}/track2_lcm
OFFICIAL=work/legacy/official/2026-competition
export BENCHOPT_DATA_HOME=work/legacy/benchopt_data
mkdir -p "$BENCHOPT_DATA_HOME"
[ -e "$BENCHOPT_DATA_HOME/neural_compet" ] || ln -s "$REPO/data/neuralbench" "$BENCHOPT_DATA_HOME/neural_compet"
export PATH=work/legacy/conda_envs/eeg_challenge_track2_nb04/bin:$PATH
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 LOKY_MAX_CPU_COUNT=8
cd "$OFFICIAL"
COMPET_SUBMISSION_DIR="$SUB" benchopt run tracks/bci_decoding -d "BCI[study=dreyer2026proteus,subset=full]" \
  -s "$SUB/submission.py" -r 1 --no-cache --no-plot --no-html --no-display --output "check_$(basename "$SUB")" 2>&1 | tail -25
ls -t tracks/bci_decoding/outputs/check_$(basename "$SUB")*.parquet | head -1
