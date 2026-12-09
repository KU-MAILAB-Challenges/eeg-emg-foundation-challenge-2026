"""Out-of-fold predictions for the correction table.

    python ps_dumpc_gpu.py --fold 0 --name psc --runs pdnex,pdsp,... --C 24,36,48,60,72 --gpu 0

For every run in --runs, the model of fold --fold reads its held-out recordings (validation and test part) as streams without their first
C windows: the elapsed count starts at 0 with the first remaining window, and the missing part of the first views is filled by repeating
that window.  Output: work/psc/<run>_f<fold>_c<C>.npz (ev = window numbers, lp = log posterior as float16, e = elapsed count)."""
import argparse
import os
import sys
import time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

REPO = os.environ["T3_ROOT"]                    # work root
SP = REPO + "/work"
ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--runs", required=True)
ap.add_argument("--C", required=True)                  # numbers of windows removed at the start of every stream
ap.add_argument("--minkeep", type=int, default=1)       # a recording is kept only if at least this many windows remain after the cut
ap.add_argument("--name", default="psd")               # not used
ap.add_argument("--gpu", type=int, default=0)
a = ap.parse_args()
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data                                       # noqa: E402
from submission import Net                        # noqa: E402
_tok = Net.tokens
Net.tokens = lambda self, Fw, V, chunk=32, Cw=None, Vc=None: _tok(self, Fw, V, 32, Cw, Vc)   # encoder in chunks of 32 views (same values, less GPU memory)

dev = torch.device(f"cuda:{a.gpu}" if a.gpu >= 0 else "cpu")
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
t0 = time.time()
d = data.load()
k = a.fold
recs = np.flatnonzero(data.split(d, data.score_fold(k)) != "train")
REC = d["rec"]
idx_of = {int(r): np.flatnonzero(REC == r) for r in recs}
for run in a.runs.split(","):
    if all(os.path.exists(f"{SP}/psc/{run}_f{k}_c{C}.npz") for C in [int(s) for s in a.C.split(",")]):
        continue
    ck = torch.load(f"{REPO}/runs/{run}_f{k}/weights.pt", map_location=dev, weights_only=True)
    net = Net(**ck["cfg"]).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    for C in [int(s) for s in a.C.split(",")]:
        f = f"{SP}/psc/{run}_f{k}_c{C}.npz"
        if os.path.exists(f):
            continue
        seqs = []
        for r in recs:
            ix = idx_of[int(r)]
            if len(ix) - C >= a.minkeep:
                seqs.append(ix[C:])
        EV, LP, E = [], [], []
        def run_part(part):
            """Group of recordings -> log posteriors.  If GPU memory runs out, the group is halved and tried again (same values, because every recording is processed on its own)."""
            j = np.concatenate(part)
            try:
                x = torch.nan_to_num(torch.from_numpy(d["X"][j]).to(dev), nan=0.0, posinf=0.0, neginf=0.0)
                return torch.log_softmax(net.logits(x, [len(s) for s in part]).float(), -1).cpu().numpy().astype(np.float16)
            except torch.OutOfMemoryError:
                if len(part) == 1:
                    raise
                torch.cuda.empty_cache()
                h = len(part) // 2
                return np.concatenate([run_part(part[:h]), run_part(part[h:])])

        with torch.no_grad():
            for i in range(0, len(seqs), 4):
                part = seqs[i:i + 4]
                LP.append(run_part(part))
                EV.append(np.concatenate(part))
                E.append(np.concatenate([np.arange(len(s)) for s in part]))
        np.savez(f + ".tmp.npz", ev=np.concatenate(EV), lp=np.concatenate(LP), e=np.concatenate(E))
        os.replace(f + ".tmp.npz", f)
        print(f"[psc] {run}_f{k} first {C} windows removed (at least {a.minkeep} left) · recordings {len(seqs)}/{len(recs)} · windows {sum(len(s) for s in seqs)} · {time.time() - t0:.0f} s", flush=True)
print("[done]", flush=True)
