"""Build the sealed-phase submission folder + ZIP from the three final checkpoints written by dg_train.py --round all --save_model.

  python build_final.py --models <dir with cogcap__*.pt srt__*.pt reve__*.pt> --data <cache dir> --out <build dir> [--name jm_ens3]

Writes <out>/sub/{submission.py, config.json, chan_ref.npz, weights_cogcap.pt, weights_srt.pt, weights_reve.pt}, <out>/<name>.zip
(all files at the ZIP root) and <out>/ref.pt (reference predictions of the training harness for the equivalence test; not in the ZIP).
Refuses to build unless every checkpoint was trained on all 20 public participants and all 16,540 training images.
"""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--members", default="cogcap=cogcap__*,srt=srt__*,reve=reve__*", help="tag=checkpoint glob, comma separated; tags reve2, reve3, ... are further REVE members")
ap.add_argument("--name", default="jm_ens3"); ap.add_argument("--allow_smoke", type=int, default=0)
a = ap.parse_args()
M, D, O = Path(a.models), Path(a.data), Path(a.out); S = O / "sub"; S.mkdir(parents=True, exist_ok=True)
info = json.loads((D / "info.json").read_text()); CH = info["ch_names"]
n_rows = sum(len(pd.read_csv(D / f, usecols=["img"])) for f in ("meta_train.csv", "meta_val.csv"))
GLOB = dict(kv.split("=") for kv in a.members.split(",")); members, ref, prov = list(GLOB), {}, {}
for tag in members:
    kind = tag.rstrip("0123456789"); f = sorted(M.glob(GLOB[tag] + ".pt")); assert len(f) == 1, f"{tag}: expected one checkpoint in {M}, found {[x.name for x in f]}"
    ck = torch.load(f[0], map_location="cpu", weights_only=False)
    assert ck["backbone"] == kind and ck["ch_names"] == CH
    assert ck["train_subjects"] == list(range(1, 21)), f"{tag}: training subjects {ck['train_subjects']}"
    wps = ck["windows_per_subject"]; aj = {k: v for k, v in wps.items() if k <= 20}; ext = {k: v for k, v in wps.items() if k > 20}   # external training subjects (ids > 100: THINGS-EEG2 = 101..110), declared in build.json
    assert sorted(aj) == list(range(1, 21)) and min(aj.values()) > 60000
    assert ck["n_images"] == 16540 and sum(aj.values()) == n_rows and ck["n_windows"] == n_rows + sum(ext.values()), f"{tag}: {ck['n_windows']} windows / {ck['n_images']} images (data has {n_rows})"
    assert ck["args"]["holdout"] == 0 and ck["args"]["round"] == "all"
    assert (ck["args"]["extra"] == "things2" and sorted(ext) == list(range(101, 111))) or (not ck["args"]["extra"] and not ext), f"{tag}: external data {ck['args']['extra']} {sorted(ext)}"
    assert a.allow_smoke or not ck["args"]["smoke"], f"{tag}: smoke checkpoint"
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()}
    if kind == "reve":
        sd = {k: v for k, v in sd.items() if ".final_layer." not in k}        # braindecode's unused output layer (n_outputs = 0)
        assert tuple(ck["reve_pos"].shape) == (len(CH), 3)
        sd["trunk.enc.pos"] = ck["reve_pos"].float()
    assert all(torch.isfinite(v).all() for v in sd.values() if v.is_floating_point()), f"{tag}: non-finite weights"
    torch.save(sd, S / f"weights_{tag}.pt")
    ref[tag] = dict(rows=np.asarray(ck["ref_rows"]), pred=ck["ref_pred"].float())
    prov[tag] = dict(checkpoint=f[0].name, hp=ck["hp"], epochs=ck["args"]["epochs"], batch=ck["args"]["bs"], seed=ck["args"]["seed"],
                     train_subjects=ck["train_subjects"], n_windows=ck["n_windows"], n_images=ck["n_images"], external_data=ck["args"]["extra"] or "", external_windows=sum(ext.values()),
                     windows_per_subject={str(k): v for k, v in ck["windows_per_subject"].items()})
    print(f"{tag}: {f[0].name} | subjects {len(ck['train_subjects'])} | windows {ck['n_windows']} | images {ck['n_images']} | params {sum(v.numel() for v in sd.values()) / 1e6:.1f} M")
assert all((ref[t]["rows"] == ref["cogcap"]["rows"]).all() for t in members)

# training statistics for the channel-order data check: 60,000 random training windows (all 20 participants)
xa, xb = np.load(D / "X_train.npy", mmap_mode="r"), np.load(D / "X_val.npy", mmap_mode="r")
rng = np.random.default_rng(0); R = torch.zeros(len(CH), len(CH), dtype=torch.float64); E = torch.zeros(len(CH), xa.shape[2], dtype=torch.float64); nref = 0
for arr, k in ((xa, 48000), (xb, 12000)):
    for i in np.array_split(np.sort(rng.choice(len(arr), k, replace=False)), 12):
        X = torch.from_numpy(np.asarray(arr[i], dtype=np.float32)).double()
        xc = X - X.mean(-1, keepdim=True); xc = xc / xc.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        R += torch.einsum("bct,bdt->cd", xc, xc); E += X.sum(0); nref += len(X)
R = (R / nref).float(); E = E / nref; E = E - E.mean(-1, keepdim=True); E = (E / E.norm(dim=-1, keepdim=True)).float()
np.savez(S / "chan_ref.npz", R=R.numpy(), E=E.numpy())
(S / "config.json").write_text(json.dumps(dict(ch_names=CH, members=members, sfreq=info["sfreq"], n_times=info["n_times"], provenance=prov), indent=1))
shutil.copyfile(HERE / "submission.py", S / "submission.py")
torch.save(ref, O / "ref.pt")
z = O / f"{a.name}.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(S.iterdir()):
        if p.is_file(): zf.write(p, p.name)
h = hashlib.md5(z.read_bytes()).hexdigest()
print(f"ZIP {z} | {z.stat().st_size / 1e6:.1f} MB | md5 {h} | files {[i.filename for i in zipfile.ZipFile(z).infolist()]}")
(O / "build.json").write_text(json.dumps(dict(zip=str(z), md5=h, size=z.stat().st_size, provenance=prov), indent=1))
