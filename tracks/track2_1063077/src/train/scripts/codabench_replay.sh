# Replay a submission ZIP through the official Codabench ingestion + scoring programs
# (warm-up phase config, submission extracted read-only as on the worker).
# usage: bash scripts/codabench_replay.sh <zip> <workdir> [gpu]   -> prints "SCORES {...}"
set -e
ZIP=$(realpath "$1"); W=$2; GPU=${3:-}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); PY=${PY:-python}      # ROOT = src/train; the competition kit is at ROOT/2026-competition
C=$ROOT/2026-competition
[ -d "$W" ] && chmod -R u+w "$W" && rm -rf "$W"
mkdir -p "$W/sub" "$W/out" "$W/score" "$W/tmp"
unzip -q "$ZIP" -d "$W/sub"; chmod -R a-w "$W/sub"
export CUDA_VISIBLE_DEVICES=$GPU
export TMPDIR="$W/tmp"      # ingestion copies the benchmark into a tempdir
$PY $C/codabench/ingestion_program/ingestion.py --submission-dir "$W/sub" --output-dir "$W/out" \
   --input-data $C/codabench/phases/warmup/bci_decoding
$PY $C/codabench/scoring_program/scoring.py --prediction-dir "$W/out" --output-dir "$W/score"
echo "SCORES $(cat $W/score/scores.json)"
