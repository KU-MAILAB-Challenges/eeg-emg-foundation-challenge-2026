#!/usr/bin/env bash
# Environment of the audit bundle.  Usage:  export T3_ROOT=/path/to/work_root ; source environment/env.sh
#   T3_ROOT = work root: data/ (caches built by src/data.py), runs/ (checkpoints, logs), work/ (dumps, tables, features),
#             submissions/, competition/ (official starter kit), ext/gssc/ (unpacked gssc-0.0.9 wheel).
#   T3_SRC  = this bundle's src/ directory.  Activate the Python environment first.
: "${T3_ROOT:?set T3_ROOT to the work root first}"
export T3_SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../src" && pwd)"
export PYTHONPATH="$T3_SRC:$T3_ROOT/competition"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export HDF5_USE_FILE_LOCKING=FALSE
mkdir -p "$T3_ROOT/runs/logs" "$T3_ROOT/work/psc" "$T3_ROOT/work/tables" "$T3_ROOT/work/features" "$T3_ROOT/submissions"
