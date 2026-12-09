#!/bin/bash
# replay_official.sh ZIP GPU [DATASET] -- run a submission ZIP through the official benchopt path (ingestion style) on public Alljoined-1.6M.
# DATASET default = the official one; 'ImagePerm[study=xu2025alljoined,subset=full,perm_seed=1,shuffle_windows=True]' = shuffled windows + permuted channels.
ZIP=$(readlink -f "$1"); GPU=$2; DS=${3:-"Image[study=xu2025alljoined,subset=full]"}
KIT=${KIT:?set KIT to a checkout of the competition kit}
TAG=$(basename "$ZIP" .zip)_$(echo "$DS" | md5sum | cut -c1-6); W=$(dirname "$ZIP")/replay_$TAG; rm -rf "$W"; mkdir -p "$W/sub" && unzip -q "$ZIP" -d "$W/sub" || exit 1
PYB=${PYB:?set PYB to the bin folder of the inference environment}
cd "$KIT" && env -u VIRTUAL_ENV PATH=$PYB:/usr/bin:/bin PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 COMPET_SUBMISSION_DIR="$W/sub" BENCHOPT_DEBUG=true \
  $PYB/python -m benchopt run tracks/image_decoding -d "$DS" -s "$W/sub/submission.py" -r 1 --no-cache --no-plot --no-html --no-display --output "replay_$TAG" > "$W/replay.log" 2>&1
echo "exit $?" >> "$W/replay.log"
$PYB/python - <<P
import pandas as pd, glob, json
f = sorted(glob.glob("$KIT/tracks/image_decoding/outputs/replay_$TAG*.parquet"))
if f:
    d = pd.read_parquet(f[-1]); r = {}
    for c in d.columns:
        if c.startswith("objective_"):
            try: r[c] = float(d[c].iloc[0])
            except (TypeError, ValueError): r[c] = str(d[c].iloc[0])
    r["dataset"] = "$DS"; open("$W/result.json", "w").write(json.dumps(r, indent=1)); print(json.dumps(r))
else:
    print("NO RESULT; see $W/replay.log")
P
