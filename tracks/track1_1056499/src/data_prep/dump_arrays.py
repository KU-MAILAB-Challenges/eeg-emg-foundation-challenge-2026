"""Dump a Track 1 study, preprocessed exactly as the competition does, to arrays.

Runs the kit's NeuralBench loader (benchmark_utils.nb_task.load_task) once and
writes, per neuralbench split (train / val / test):
  X_<split>.npy     (N, C, T) float16   EEG windows, -0.2..0.8 s, 120 Hz
  meta_<split>.csv  one row per window: subject, filepath, label, record, onset
and once per study:
  targets_dinov2.npy (n_img, 1536) float32  DINOv2-giant target of each image
  images.csv        filepath of each target row
  info.json         ch_names, sfreq, n_chans, n_times

Usage:
  python dump_arrays.py xu2025alljoined work/legacy/track1/arrays
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# KIT: checkout of the competition kit (2026-competition)
KIT = Path(__import__("os").environ["KIT"])  # checkout of the competition kit
sys.path.insert(0, str(KIT))
from benchmark_utils.nb_task import load_task  # noqa: E402

OVERLAYS = {"gifford2022large": None, "grootswagers2022human": "grootswagers2022human",
            "xu2024alljoined": "xu2024alljoined", "xu2025alljoined": "xu2025alljoined"}


def main(study, out_root, num_workers=12, batch_size=512):
    data_dir = KIT / "tracks/image_decoding/data/neural_compet"
    out = Path(out_root) / study
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # Same overrides as tracks/image_decoding/datasets/image_studies.py
    loaders, meta = load_task(
        "eeg", "image", data_dir=data_dir, dataset=OVERLAYS[study], device="cpu",
        batch_size=batch_size, seed=0, num_workers=0,
        overrides={"target.infra.cluster": None,
                   "target.infra.folder": str(data_dir / "cache"),
                   "target.infra.permissions": None},
    )
    print(f"[dump] loaders ready in {time.time() - t0:.0f}s; meta: n_chans={meta['n_chans']} "
          f"n_times={meta['n_times']} sfreq={meta['sfreq']}", flush=True)
    json.dump({k: meta[k] for k in ("ch_names", "sfreq", "n_chans", "n_times")},
              open(out / "info.json", "w"), indent=1)

    img_index, targets = {}, []
    for split in ("train", "val", "test"):
        ds = loaders[split].loader.dataset          # _NBWindows (order = ds.index)
        segs = ds.seg_ds.segments
        n = len(ds)
        rows = []
        for i in range(n):
            seg = segs[int(ds.index[i])]
            tr = seg.trigger.to_dict()
            rows.append({"subject": str(tr.get("subject")), "filepath": str(tr.get("filepath")),
                         "label": str(tr.get("label")), "record": int(ds.record_id[int(ds.index[i])]),
                         "onset": float(ds.onset[int(ds.index[i])])})
        df = pd.DataFrame(rows)
        # Deterministic, unshuffled pass over this split's windows.
        dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False,
                                         num_workers=num_workers, persistent_workers=False)
        X = None
        img_col = np.empty(n, dtype=np.int64)
        k, t1 = 0, time.time()
        for X_b, y_b, _info in dl:
            b = len(X_b)
            if X is None:
                X = np.lib.format.open_memmap(out / f"X_{split}.npy", mode="w+", dtype=np.float16,
                                              shape=(n,) + tuple(X_b.shape[1:]))
            X[k:k + b] = X_b.numpy().astype(np.float16)
            for j in range(b):
                fp = df.filepath.iat[k + j]
                if fp not in img_index:
                    img_index[fp] = len(targets)
                    targets.append(y_b[j].numpy().astype(np.float32))
                img_col[k + j] = img_index[fp]
            k += b
            if (k // b) % 200 == 0:
                print(f"[dump] {split}: {k}/{n} windows ({time.time() - t1:.0f}s)", flush=True)
        X.flush()
        df["img"] = img_col
        df.to_csv(out / f"meta_{split}.csv", index=False)
        print(f"[dump] {split}: {n} windows written in {time.time() - t1:.0f}s", flush=True)

    np.save(out / "targets_dinov2.npy", np.stack(targets))
    pd.DataFrame({"filepath": list(img_index)}).to_csv(out / "images.csv", index_label="img")
    print(f"[dump] done: {len(targets)} images, total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
