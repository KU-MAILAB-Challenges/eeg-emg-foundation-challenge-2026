#!/usr/bin/env bash
# (k0g copy of scripts/platform_like_check.sh: work dir and JSON under work/legacy/track2_local/k0g; nothing else changed)
# Platform-like constraint check for a submission ZIP (user rule 2026-10-15: every ZIP must pass before it becomes a
# submission candidate). Runs the organizers' ingestion + scoring programs in the official worker image under
# constraints a Codabench worker may impose: non-root user, unwritable HOME, no network, read-only submission folder and
# data, and TWO consecutive ingestion runs in the same container (residue of the first run). Writes
# results/submission_checks/platform_like/<zip-stem>.json  {passed, cause, score, seconds, log}.
#
#   bash scripts/platform_like_check.sh submissions/<name>.zip [cpus]
set -u
# SHORT variant (user 11/19 ~19:35, minimal C5 of 원기옥 1): work/legacy/docker_replay/input_data_short = the official phase files with the test loader
# cut to the first $SHORT_STREAMS (default 2) streams (benchmark/objective.py _short_loader): load, format and output contract only; JSON <name>_short.json.
SHORT_STREAMS=${SHORT_STREAMS:-2}
# user 11/19 ~15:00: every container 1 thread per library, --cpus <= 2 (a spec asking for more is capped)
TH="-e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 -e TORCH_NUM_THREADS=1"
ZIP=$(readlink -f "$1"); CPUS=${2:-2}; [ "$CPUS" -gt 2 ] 2>/dev/null && CPUS=2; NAME=$(basename "$ZIP" .zip)
# optional 3rd arg (user 11/19 ~18:55, GPU relabel gate): "auto" = the GPU the scheduler gave this job (CUDA_VISIBLE_DEVICES) | a GPU uuid / index; empty = as before
GPU=${3:-}; [ "$GPU" = "auto" ] && GPU=${CUDA_VISIBLE_DEVICES%%,*}; GPUARG=""; [ -n "$GPU" ] && GPUARG="--gpus device=$GPU"
REPO=${KU_LEGACY_ROOT:-./work/legacy}/track2_lcm; W=work/legacy/track2_local/k0g/plc; DATA=$REPO/data; IMG=lionelyneuro/neural-compet:v3
OUT=work/legacy/track2_local/k0g/platform_like; mkdir -p "$OUT" "$W"
SUB=$W/subshort_$NAME; mkdir -p "$SUB"; (cd "$SUB" && unzip -qo "$ZIP"); chmod -R a+rX "$SUB"
RUN=$W/runshort_$NAME; mkdir -p "$RUN/out" "$RUN/score"; chmod 777 "$RUN/out" "$RUN/score"
mkdir -p "$RUN/home"; chmod 777 "$RUN/home"
T0=$(date +%s)
# condition A: non-root, private writable HOME, no network, read-only submission + data, two consecutive runs
docker run --rm --name "plcs_$NAME" $GPUARG --user 1000:1000 --network none --cpus "$CPUS" $TH -e SHORT_STREAMS=$SHORT_STREAMS -e HOME=/home/worker \
  -v "${KU_LEGACY_ROOT:-$PWD/work/legacy}/docker_replay/input_data_short:/app/input_data:ro" -v "$SUB":/app/ingested_program:ro -v "$RUN/out":/app/output -v "$RUN/home":/home/worker -v "$DATA":/app/data:ro \
  --entrypoint bash "$IMG" -c 'echo "== run 1 (uid $(id -u), HOME=$HOME, writable: $( [ -w "$HOME" ] && echo yes || echo no ))"; python3 /compet/ingestion_program/ingestion.py; echo "run1 exit $?"; echo "== run 2 (same container)"; python3 /compet/ingestion_program/ingestion.py; echo "run2 exit $?"' > "$RUN/ingest.log" 2>&1
T1=$(date +%s)
# condition B: unwritable HOME (environment probe; fails for every ZIP while neuralset creates ~/.cache/neuralset at import)
docker run --rm --name "plcsB_$NAME" $GPUARG --user 1000:1000 --network none --cpus "$CPUS" $TH -e SHORT_STREAMS=$SHORT_STREAMS -e HOME=/nonexistent \
  -v "${KU_LEGACY_ROOT:-$PWD/work/legacy}/docker_replay/input_data_short:/app/input_data:ro" -v "$SUB":/app/ingested_program:ro -v "$RUN/out":/app/output -v "$DATA":/app/data:ro \
  --entrypoint bash "$IMG" -c 'timeout 600 python3 /compet/ingestion_program/ingestion.py; echo "runB exit $?"' > "$RUN/ingestB.log" 2>&1
EB=$(grep -o "runB exit [0-9]*" "$RUN/ingestB.log" | awk '{print $3}'); CAUSEB=$(grep -m1 -E "Error|Permission" "$RUN/ingestB.log" | cut -c1-120)
docker run --rm --name "plcs_score_$NAME" --user root --cpus "$CPUS" $TH -v "$RUN/out":/app/input/res -v "$RUN/score":/app/output "$IMG" python3 /compet/scoring_program/scoring.py > "$RUN/score.log" 2>&1
E1=$(grep -o "run1 exit [0-9]*" "$RUN/ingest.log" | awk '{print $3}'); E2=$(grep -o "run2 exit [0-9]*" "$RUN/ingest.log" | awk '{print $3}')
SCORE=$(python3 -c "import json;print(json.load(open('$RUN/score/scores.json'))['balanced_accuracy_cell_mean'])" 2>/dev/null)
CAUSE=$(grep -m1 -E "Error|Traceback|Permission|No such file|Killed" "$RUN/ingest.log" | cut -c1-200)
PASSED=false; [ "${E1:-1}" = "0" ] && [ "${E2:-1}" = "0" ] && [ -n "$SCORE" ] && PASSED=true
python3 - <<PY
import json, hashlib, time
json.dump(dict(zip="$ZIP", sha256=hashlib.sha256(open("$ZIP","rb").read()).hexdigest(), passed=("$PASSED" == "true"), run1_exit="${E1:-}", run2_exit="${E2:-}", score=${SCORE:-None} if "${SCORE:-}" else None, seconds=$((T1-T0)), cause="""$CAUSE""", constraints="A: uid 1000, private writable HOME, --network none, submission+data read-only, 2 runs per container, $CPUS cpus / 1 thread, gpu ${GPU:-none}", env_probe_unwritable_home=dict(exit="${EB:-}", cause="""$CAUSEB"""), image="$IMG", log="$RUN/ingest.log", checked_at=time.strftime("%Y-%m-%d %H:%M:%S")), open("$OUT/${NAME}_short.json", "w"), indent=1)
print(json.dumps(dict(name="$NAME", passed=("$PASSED" == "true"), run1="${E1:-}", run2="${E2:-}", score="${SCORE:-}", seconds=$((T1-T0)), cause="""$CAUSE"""), ensure_ascii=False))
PY
