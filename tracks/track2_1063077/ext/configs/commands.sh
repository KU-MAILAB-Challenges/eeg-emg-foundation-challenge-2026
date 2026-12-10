#!/usr/bin/env bash
# Re-run commands of the extension parts of submission 1063077 (as originally run; ../README.md), using this bundle's src/partN/.
# The scripts write next to their code, so each part folder is copied to the work folder W first and run there (the bundle itself is only read).
#   B    = this folder (ext/)                   W    = writable work folder
#   PY   = Python of the training env (../environment/)
#   DATA = PROTEUS BIDS release nm000290 v1.0.0 (https://doi.org/10.82901/nemar.nm000290, CC-BY-4.0)
#   JM   = root of the base pipeline: ../src/train of the bundle with the competition kit linked in and results/analysis built (step 0 of ../configs/commands.sh)
#   GPU  = index of one RTX 3090 (bit identity was established on RTX 3090 / torch 2.11.0+cu126 / cuDNN 91002 only)
# Expected sha256 of every output: ../manifest.csv and the notes below.
set -eu
B=${B:-$(cd "$(dirname "$0")/.." && pwd)}; W=${W:?set W to a writable work folder}; PY=${PY:-python}
DATA=${DATA:?set DATA to the PROTEUS BIDS root}; JM=${JM:-$(cd "$B/../src/train" && pwd)}; export JM; GPU=${GPU:-0}
mkdir -p "$W"

# ---- Part 1: LF6 ----------------------------------------------------------------------------------------------------------------
cp -r "$B/src/part1_lf6" "$W/part1_lf6"; P1=$W/part1_lf6; mkdir -p "$P1/data/raw"; ln -sfn "$DATA" "$P1/data/raw/proteus_nm000290"
# 1a official_v1 (CPU, 8 threads): recorded scheduler command of 2026-10-14 (job proteus_official_windows_v1)
( cd "$P1" && OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 PYTHONPATH=src:. $PY -m track2_lcm.official_windows --build --cpus 8 )
#    crops: recorded command (2026-10-15 13:20 KST)
( cd "$P1" && for st in 0.5 1.5; do OMP_NUM_THREADS=4 PYTHONPATH=src:. $PY -m track2_lcm.official_windows --build --cpus 4 --start $st; done )
# 1b training, one RTX 3090 per member (2026-10-19, 109-334 s each). T2_MICRO_BATCH=32 / T2_EFFECTIVE_BATCH=64 are required for bit identity.
MK='{"fusion": "late", "drop": 0.0, "n_spat": 4, "n_temp": 8, "lf_weight": 0.3, "lf_channels": [31, 30, 32, 33, 34, 35, 29, 28, 27, 36, 37, 38, 39, 26, 25, 24]}'
i=0
for crop in "" "--crop-data official_s0p5_v1,official_s1p5_v1"; do for S in 33 34 35; do
  ( cd "$P1" && env PYTHONPATH=src:. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
      T2_MICRO_BATCH=32 T2_EFFECTIVE_BATCH=64 T2_OUTPUT_DIR="$W/lf6_out_$i" CUDA_VISIBLE_DEVICES=$GPU \
      $PY -m track2_lcm.train --model FBCNetLF --fold ALL --seed $S --val-participants 0 --epochs 30 --patience 0 --no-leakage-check --model-kwargs "$MK" $crop )
  i=$((i+1)); done; done
# expected model.pt sha256: configs/jobs_lf6/<job>/provenance.json model_sha256 (order lf s33, s34, s35, lfc s33, s34, s35)
# 1c export (build_fx_zip.py L303 @9ae526f9). Write weights_<i>.pt (torch.save names the archive root after the file stem), then copy to lcm_lf_<i>.pt.
mkdir -p "$W/lf6_export"
for i in 0 1 2 3 4 5; do
  ( cd "$P1" && CUDA_VISIBLE_DEVICES= PYTHONPATH=src:. $PY -c "import sys,torch; from track2_lcm.stream_model import StreamModel; torch.save(StreamModel.load(torch.load(sys.argv[1], weights_only=False), device='cpu').net.state_dict(), sys.argv[2])" \
      "$W/lf6_out_$i/model.pt" "$W/lf6_export/weights_$i.pt" )
  cp "$W/lf6_export/weights_$i.pt" "$W/lcm_lf_$i.pt"
done
# expected: lcm_lf_0..5.pt = ZIP (f6342e1c…, 9b06c6bc…, ca4dae11…, 6382697e…, 10f4cb8b…, ad015bc2…)

# ---- Part 2: path-signature members + prior (CPU, 1 thread; 2026-11-18, fit 53.9 s). Reads $JM/results/analysis and the code in $JM/backbone.
cp -r "$B/src/part2_sg" "$W/part2_sg"
( cd "$W/part2_sg" && PYTHONPATH=src:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  LOKY_MAX_CPU_COUNT=1 CUDA_VISIBLE_DEVICES= $PY -B scripts/k0g_fit.py --round all --out "$W/sg_fit" )
$PY -c "import json,sys;c=json.load(open(sys.argv[1]));open(sys.argv[2],'w').write(json.dumps(dict(c,vote=0.75),indent=1))" "$W/sg_fit/lcm_sg_config.json" "$W/lcm_sg_config.json"
# expected: sg_fit/lcm_sg_0..3.npz, lcm_sg_prior.npz = ZIP; sg_fit/lcm_sg_config.json f41919da…; W/lcm_sg_config.json = ZIP 3a3a9c7e…

# ---- Part 3: RawHead v2 maps (CPU, 1 thread; 2026-11-19 03:34 KST, 2.3 s); the built-in check reads 40 of the base public windows (path in d1v2_maps.py L14)
cp -r "$B/src/part3_rh2" "$W/part3_rh2"
( cd "$W/part3_rh2" && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -B scripts/d1v2_maps.py --out "$W/lcm_rh2_maps.npz" )
cat "$W/part3_rh2/src/track2_lcm/pkg_lcm_rh2.py" "$W/part3_rh2/src/track2_lcm/pkg_lcm_rh2_wrap.py" > "$W/lcm_rh2.py"
# expected: lcm_rh2_maps.npz d8fb04e1…, lcm_rh2.py c41625bf…

# ---- Parts 4, 5: byte copies of sources (expected sha256: ../configs/file_map.csv of the bundle)
cp "$B/src/part4_gate/src/track2_lcm/pkg_lcm_gate.py" "$W/lcm_gate.py"; cp "$B/src/part4_gate/src/track2_lcm/pkg_lcm_rlg_gpu.py" "$W/lcm_rlg_gpu.py"
cp "$B/src/part5_wgk/src/track2_lcm/pkg_lcm_wgk.py" "$W/lcm_wgk.py"

# ---- Part 6: support tables (one RTX 3090, 2 threads; 2026-11-17, 2,023 s), the base code run unchanged on a folder made from the base R5a2 ZIP
R5A2=${R5A2:-$JM/deliverables/PROTEUS_final_v4a_p1a_r5a2_fast.zip}; T=$W/seedtab; mkdir -p "$T"     # R5A2 = output of step 6 of the base pipeline
"$PY" - "$R5A2" "$T" <<'PYTHON'
import shutil
import stat
import sys
from pathlib import Path
from zipfile import ZipFile

source, target = map(Path, sys.argv[1:])
if target.is_symlink():
    raise ValueError("The seed-table work directory must not be a symlink.")

skip = {"final_route.pt", "ident_tables.npz", "README.md"}
with ZipFile(source) as package:
    names = set()
    for entry in package.infolist():
        name = entry.filename
        kind = stat.S_IFMT(entry.external_attr >> 16)
        if (
            name in ("", ".", "..")
            or "/" in name
            or "\\" in name
            or ":" in name
            or name in names
            or kind not in (0, stat.S_IFREG)
            or (target / name).is_symlink()
        ):
            raise ValueError(f"Unsupported base package entry: {name!r}")
        names.add(name)
    for name in sorted(names - skip):
        with package.open(name) as incoming, (target / name).open("wb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
PYTHON
( cd "$T" && env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=$GPU $PY -B "$JM/backbone/final_pack7.py" tables --round all --k 0 --out "$T" --alpha 0 --feats "$T/feats.npz" )
# expected: seedtab/final_route.pt 20e4da0b…; its seed_* keys = the ZIP's final_route.pt seed_* (seed_F bit-equal)

# ---- Part 7: assembly of the submission folder and ZIP in one step (same result as the builder chain of configs/packaging/PACKAGING_CHAIN.md)
#      inputs: base package and R4 package (steps 5 and 6 of the base pipeline), personal classifiers (step 7), outputs of parts 1 to 6 in $W
PYTHONNOUSERSITE=1 $PY "$B/src/part7_packaging/assemble_final.py" --base "$JM/submission/final_v4a_p1a_r5a2_fast" --r4 "$JM/submission/final_v4a_p1a_r4" \
  --seedtab "$T/final_route.pt" --ext "$W" --pm "$JM/results/xform/next/g4/pm_final.pt" --out "$W/PROTEUS_wgkh1s_rlg_dbp_w144_jm" --zip "$W/PROTEUS_wgkh1s_rlg_dbp_w144_jm.zip"
# expected with the original intermediate files: all 47 files identical to those of the submission (the ZIP container differs by its file timestamps)
echo "done: $W"
