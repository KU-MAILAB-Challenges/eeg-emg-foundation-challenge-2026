"""Writes the correction table into a copy of one head checkpoint.

    python mk_mx.py --src runs/pdnex_all --pd runs/pdnex_all --table work/tables/rd_prior_final_c16.npz --dst runs/pdnexc16_all --gpu 0

The reading table of the copy is the reading table of the basic head with the same encoder (--pd: pdnex, pdsp or pdtc) times the correction table, divided by its
maximum, so that all heads end up with the same table.  If the reading table of --src differs from that of --pd, the difference moves into the
output bias of the copy; it must not depend on the elapsed count (for the nine heads of the submission it is zero).
Check: the log posteriors of four streams (first 3 minutes removed) are those of the source head plus that difference.
Output: weights.pt and pred.npz (predictions of the copy for all Muse windows)."""
import argparse
import os
import sys

import numpy as np
import torch

REPO = os.environ["T3_ROOT"]                    # work root
M16 = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--pd", required=True)
ap.add_argument("--table", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--name", default="mkmx")       # not used
ap.add_argument("--gpu", type=int, default=0)
a = ap.parse_args()
sys.argv = sys.argv[:1]
os.chdir(REPO)
sys.path[:0] = [M16]
import data  # noqa: E402
from submission import Net  # noqa: E402
from train import predict  # noqa: E402

dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
assert not os.path.exists(f"{a.dst}/weights.pt"), f"already exists: {a.dst}"
ck = torch.load(f"{a.src}/weights.pt", map_location="cpu", weights_only=True)
ckp = torch.load(f"{a.pd}/weights.pt", map_location="cpu", weights_only=True)
ws, wp = ck["state"]["wtab"].double().numpy(), ckp["state"]["wtab"].double().numpy()
R = np.log(ws) - np.log(wp)
R = R - R[:, -1:]
dev_t = np.abs(R - R[0]).max()
assert dev_t < 1e-3, f"the difference depends on the elapsed count: {dev_t}"
OFF = R[0]
with np.load(a.table) as z:
    r, kc, edges = z["r"].astype(np.float64), z["kc"], z["edges"]
eb = np.searchsorted(edges, np.arange(len(wp)), side="right")
new = wp * r[eb][:, kc]
new = new / new.max()
st = dict(ck["state"])
st["cout.bias"] = st["cout.bias"] + torch.from_numpy(OFF).float()
st["wtab"] = torch.from_numpy(new).float()
print(f"[mk_mx] {a.src} -> {a.dst} · difference OFF (one bin of 0-40 / 40-90 / 90-300 / 300-600 s) {OFF[0]:+.3f} / {OFF[10]:+.3f} / {OFF[30]:+.3f} / {OFF[100]:+.3f} · largest change with the elapsed count {dev_t:.1e}", flush=True)
net, net0 = Net(**ck["cfg"]).to(dev), Net(**ck["cfg"]).to(dev)
net.load_state_dict(st)
net0.load_state_dict(ck["state"])
net.eval()
net0.eval()
d = data.load()
recs = np.unique(d["rec"])[:4]
seqs = [np.flatnonzero(d["rec"] == q)[36:] for q in recs]
x = torch.nan_to_num(torch.from_numpy(d["X"][np.concatenate(seqs)]).to(dev), nan=0.0, posinf=0.0, neginf=0.0)
with torch.inference_mode():
    l1 = torch.log_softmax(net.logits(x, [len(s) for s in seqs]).double(), -1)
    l0 = torch.log_softmax(net0.logits(x, [len(s) for s in seqs]).double() + torch.from_numpy(OFF).to(dev), -1)
err = float((l1 - l0).abs().max())
print(f"[mk_mx] check · windows {len(x)} · largest difference of the log posteriors, copy - (source + OFF): {err:.2e}", flush=True)
assert err < 1e-3
with np.load(f"{a.src}/pred.npz") as z:
    old, fold = z["pred"], int(z["fold"])
with torch.inference_mode():
    p = predict(net, d["X"], d["rec"], dev)
print(f"[mk_mx] predictions of the copy · windows {len(p)} · mean absolute difference from the source's pred.npz {np.abs(p - old).mean():.3f} s", flush=True)
os.makedirs(a.dst, exist_ok=True)
np.savez(f"{a.dst}/pred.npz", pred=p.astype(np.float32), fold=fold)
torch.save({**ck, "state": {k: v.cpu() for k, v in net.state_dict().items()}}, f"{a.dst}/weights.pt.tmp")
os.replace(f"{a.dst}/weights.pt.tmp", f"{a.dst}/weights.pt")
print(f"[done] {a.dst}", flush=True)
