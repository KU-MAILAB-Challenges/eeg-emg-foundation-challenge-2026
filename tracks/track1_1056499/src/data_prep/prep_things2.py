"""Extra training subjects from THINGS-EEG2 (official train + val splits only; its test split is never read).
Keeps the 32 Alljoined-1.6M channels (by name, Alljoined order) and maps each THINGS-EEG2 training image to the
Alljoined image index by nearest DINOv2 target (asserted near-exact). Writes things2_X32.npy (fp16) + things2_meta.npz."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__import__("os").environ["ARR"])  # output folder of dump_arrays.py
OUT = Path(sys.argv[1])
aj, g2 = SRC / "xu2025alljoined", SRC / "gifford2022large"
ch_a = json.load(open(aj / "info.json"))["ch_names"]; ch_g = json.load(open(g2 / "info.json"))["ch_names"]
sel = np.array([ch_g.index(c) for c in ch_a])
ta = np.load(aj / "targets_dinov2.npy")[:16540].astype(np.float64); tg = np.load(g2 / "targets_dinov2.npy")[:16540].astype(np.float64)
ta /= np.linalg.norm(ta, axis=1, keepdims=True); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
S = tg @ ta.T; best = S.argmax(1); top2 = np.sort(S, 1)[:, -2:]
print(f"image match: min best cos {top2[:, 1].min():.4f}, max runner-up {top2[:, 0].max():.4f}, unique {len(np.unique(best))}")
assert top2[:, 1].min() > 0.99 and len(np.unique(best)) == 16540
Xs, subj, img = [], [], []
for sp in ["train", "val"]:
    m = pd.read_csv(g2 / f"meta_{sp}.csv", usecols=["subject", "img"])
    assert m.img.max() < 16540
    X = np.load(g2 / f"X_{sp}.npy", mmap_mode="r")
    for i in range(0, len(X), 50000):
        Xs.append(np.asarray(X[i:i + 50000])[:, sel, :].astype(np.float16))
    subj.append(100 + m.subject.str.split("/").str[-1].astype(int).values); img.append(best[m.img.values])
    print(sp, len(m), flush=True)
OUT.mkdir(parents=True, exist_ok=True)
np.save(OUT / "things2_X32.npy", np.concatenate(Xs))
np.savez(OUT / "things2_meta.npz", subject=np.concatenate(subj), img=np.concatenate(img))
print("saved", OUT)
