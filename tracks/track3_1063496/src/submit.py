"""Packs the submission zip and checks it.

    python submit.py --graph --pool --share --as c16_pdl --w 0.35,... --seq runs/seqgd_all/seq.pt:0.5 runs/pdnexc16_all runs/pdspc16_all ...

The zip holds submission.py, weights.pt and the licence and notice of GSSC.  The flags are explained in README section 3.4.
The packed zip is unpacked, loaded in a new process on CPU (so without the CUDA graph of --graph) and run through the official streaming evaluation
(benchmark_utils.streaming.predict_streams: a fresh copy and reset_state() per recording, one window at a time).  It is kept only if
 1. the streamed predictions agree within 0.05 s with a reference computed in batches (pool_ref), and each network member agrees within
    0.05 s with its stored pred.npz; recordings: the held-out ones, or for --fold all those of the official validation and test split;
 2. the first 12 of these recordings, with a lost channel, a flat channel or movement (eval.corrupt), give finite values between 0 and 600."""
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(os.environ["T3_ROOT"])                  # work root
CAND = Path(__file__).resolve().parent              # this folder: its submission.py goes into the zip
TOL = 0.05
GSSC_PT = REPO / "work/gssc_eeg.pt"                    # EEG pathway of GSSC, exported by gssc_port.py (AGPL-3.0)
GSSC_LIC = CAND / "LICENSE_GSSC.txt"                # licence text, next to this file
GSSC_FILES = ["LICENSE_GSSC.txt", "NOTICE_GSSC.txt"]
GSSC_NOTICE = """This submission includes a port of the EEG pathway of GSSC (Greifswald Sleep Stage Classifier, version 0.0.9;
J. Hanna & A. Floel, "An accessible and versatile deep learning-based sleep stage classifier", Frontiers in Neuroinformatics 17 (2023),
doi:10.3389/fninf.2023.1086634; https://github.com/jshanna100/gssc). The GSSC network weights (key "gssc" in weights.pt) and the
layer structure (re-expressed with standard PyTorch layers in submission.py: _GRes, _GBott, _gbuild, GsscEEG, gssc_prep) are
licensed under the GNU Affero General Public License v3.0 (see LICENSE_GSSC.txt). The complete corresponding source of this
submission (submission.py) is included in this archive. GSSC was trained by its authors on National Sleep Research Resource (NSRR)
datasets (e.g. SHHS, CFS, NCH Sleep DataBank, Wisconsin Sleep Cohort). Use here: per 5-s window, stage probabilities of the past
30 s (derivations -TP9 and -TP10) are inputs to one ensemble member (an independent recurrent sequence model).
"""


def readout(lp, w, step=5.0, cap=600.0):
    """Same formula as Net.seconds in submission.py, in numpy float64: log posterior lp (n, 121), reading weights w (n, 121) -> seconds (n,)."""
    q = np.exp(lp - lp.max(-1, keepdims=True)) * w
    c = np.cumsum(q, -1) / q.sum(-1, keepdims=True)
    k = np.minimum((c < 0.5).sum(-1), lp.shape[-1] - 1)              # searchsorted(c, 0.5), left side
    c0 = np.where(k > 0, np.take_along_axis(c, np.maximum(k - 1, 0)[:, None], -1)[:, 0], 0.0)
    ck = np.take_along_axis(c, k[:, None], -1)[:, 0]
    frac = (0.5 - c0) / np.maximum(ck - c0, 1e-12)
    return np.clip((k - 0.5 + frac) * step, 0.0, cap)


def pool_ref(model, X, rec, P, w, dev="cpu", seq_w=None, seq_measure=None):
    """Reference for the pooled prediction, computed in batches (X, rec: the windows of each recording in chronological order).
    For every member of the zip's Model: logits in the same batches as train.predict; the member's seconds (Net.seconds) are compared with
    P[m] (the same windows of its pred.npz); the weighted sum of the log posteriors (float64) is read with wtab[elapsed window count].
    Returns (reference in seconds (n,), largest difference of a member)."""
    import torch
    st = np.r_[0, np.flatnonzero(np.diff(rec)) + 1]
    e = np.arange(len(rec)) - np.repeat(st, np.diff(np.r_[st, len(rec)]))           # elapsed window count
    W = np.asarray(w if w is not None else [1.0] * len(model.nets), np.float64)
    WS = np.asarray(seq_w if seq_w else [], np.float64)                 # weights of the sequence members (all weights together sum to 1)
    W, WS = W / (W.sum() + WS.sum()), WS / (W.sum() + WS.sum())
    put = lambda j: torch.nan_to_num(torch.from_numpy(X[j]).to(dev), nan=0.0, posinf=0.0, neginf=0.0)  # noqa: E731
    lp, worst = np.zeros((len(X), 121)), 0.0
    with torch.inference_mode():
        for m, (net, p) in enumerate(zip(model.nets, P)):
            if not net.cfg["ctx"] and not net.cfg["view"]:
                groups = [np.arange(i, min(i + 1024, len(X))) for i in range(0, len(X), 1024)]
                lens = [None] * len(groups)
            else:
                rs = np.unique(rec)
                groups = [np.flatnonzero(np.isin(rec, rs[i:i + 16])) for i in range(0, len(rs), 16)]
                lens = [np.bincount(rec[j])[rs[i:i + 16]].tolist() for i, j in zip(range(0, len(rs), 16), groups)]
            for j, ln in zip(groups, lens):
                z = net.logits(put(j)) if ln is None else net.logits(put(j), ln)
                s = net.seconds(z, torch.from_numpy(e[j]).to(dev)).cpu().numpy()
                worst = max(worst, float(np.abs(s - p[j]).max()))
                lp[j] += W[m] * torch.log_softmax(z.double(), -1).cpu().numpy()
        for m, ws in zip(getattr(model, "seq", []), WS):                # sequence member: one batched forward pass per recording (computed separately from the streaming step)
            for r in np.unique(rec):
                j = np.flatnonzero(rec == r)
                z = m.standardize(m.measure_rec(put(j)) if hasattr(m, "measure_rec") else seq_measure(put(j))).unsqueeze(0)
                zz = m(z, torch.arange(len(j), device=dev).float().unsqueeze(0), torch.ones(1, len(j), dtype=torch.bool, device=dev))
                lp[j] += ws * torch.log_softmax(zz[0].double(), -1).cpu().numpy()
    wt = model.nets[model.ri].wtab.double().cpu().numpy()
    return readout(lp, wt[np.minimum(e, len(wt) - 1)]), worst


def pack(runs, path, w=None, graph=False, pool=False, seq=None, share=False):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(CAND / "submission.py", "submission.py")
        assert not seq or (pool and len(runs) > 1), "a sequence member needs --pool and at least two runs"
        assert not pool or len(runs) > 1, "--pool needs at least two runs"
        if len(runs) == 1 and not graph:
            z.write(Path(runs[0]) / "weights.pt", "weights.pt")
            return
        import torch
        with tempfile.TemporaryDirectory(dir=Path(path).parent) as tmp:
            ck = {"members": [torch.load(Path(r) / "weights.pt", map_location="cpu", weights_only=True) for r in runs]}
            if w:
                ck["w"] = w
            if graph:                   # used by Model only on CUDA and if every member is static_ok (otherwise as without the flag)
                ck["graph"] = True
            if pool:                    # pool the members' log posteriors
                ck["pool"] = "log"
            if share:                   # an encoder shared by several members is computed once
                ck["share"] = True
            if seq:                     # sequence member: (checkpoint written by train_seq_g.py, pool weight) -> state of SeqMember with its standardisation values
                ck["seq"] = []
                for f, ws in seq:
                    s = torch.load(f, map_location="cpu", weights_only=True)
                    ck["seq"].append({"din": int(s["din"]), "w": float(ws), "gssc": bool(s.get("gssc", False)),
                                      "state": {**s["state"], "med": s["med"].float(), "sc": s["sc"].float()}})
                if any(c["gssc"] for c in ck["seq"]):   # weights and layer list of the GSSC EEG pathway (AGPL-3.0), with the licence and notice files
                    g = torch.load(GSSC_PT, map_location="cpu", weights_only=True)
                    ck["gssc"] = {"spec": g["spec"], "state": g["state"]}
                    z.writestr("LICENSE_GSSC.txt", GSSC_LIC.read_text())
                    z.writestr("NOTICE_GSSC.txt", GSSC_NOTICE)
            torch.save(ck, Path(tmp) / "weights.pt")
            z.write(Path(tmp) / "weights.pt", "weights.pt")


def check(zip_path, runs):
    with tempfile.TemporaryDirectory(dir=zip_path.parent) as tmp:
        with zipfile.ZipFile(zip_path) as z:
            names = sorted(z.namelist())
            assert names in (["submission.py", "weights.pt"], sorted(["submission.py", "weights.pt", *GSSC_FILES])), names
            z.extractall(tmp)
        r = subprocess.run([sys.executable, "-I", "-W", "ignore", __file__, "--check", tmp, *map(str, runs)],
                           env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "T3_ROOT": os.environ["T3_ROOT"],
                                "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
    assert r.returncode == 0, "check failed"


def _check(sub_dir, *runs):
    import torch
    sys.path[:0] = [sub_dir, str(REPO / "competition")]
    from submission import Solver                       # must load without any other file of ours
    import submission as _sub
    from benchmark_utils.streaming import predict_streams
    meta = dict(n_chans=4, n_times=640, sfreq=128.0, n_outputs=1, device="cpu",
                ch_names=["TP9", "AF7", "AF8", "TP10"], submission_dir=Path(sub_dir))
    model = Solver.__new__(Solver).load_model(meta)

    sys.path.append(str(CAND))
    import data
    import eval as board
    d = data.load()
    P, F = [], set()
    for run in runs:
        with np.load(Path(run) / "pred.npz") as z:
            P.append(z["pred"])
            F.add(int(z["fold"]))
    assert len(F) == 1, F
    fold = F.pop()
    ck = torch.load(Path(sub_dir) / "weights.pt", map_location="cpu", weights_only=True)
    w = ck.get("w") if len(P) > 1 else None
    ref = P[0] if len(P) == 1 else np.exp(np.average([np.log(p.astype(np.float64) + 5) for p in P], 0, w)) - 5
    recs = np.flatnonzero(data.split(d, data.score_fold(fold)) != "train")
    idx = np.concatenate([np.flatnonzero(d["rec"] == r) for r in recs])
    worst = None
    if ck.get("pool"):                  # reference: weighted sum of the members' batched log posteriors, read with the reading table (each member is also compared with its pred.npz)
        ref = np.zeros(len(d["rec"]))
        ref[idx], worst = pool_ref(model, d["X"][idx], d["rec"][idx], [p[idx] for p in P], w,
                                   seq_w=[c["w"] for c in ck.get("seq", [])], seq_measure=getattr(_sub, "seq_measure", None))

    def loader(X, rec):
        """Batches (X, y, info) as the official test loader gives them: recording by recording, in chronological order."""
        for r in np.unique(rec):
            j = np.flatnonzero(rec == r)
            for s in range(0, len(j), 64):
                jj = j[s:s + 64]
                yield (torch.from_numpy(X[jj]), torch.zeros(len(jj)),
                       {"stream_id": np.full(len(jj), r), "record_id": np.full(len(jj), r),
                        "onset": (jj - j[0]) * 5.0})

    _, p, _ = predict_streams(model, loader(d["X"][idx], d["rec"][idx]))
    diff = float(np.abs(p.reshape(-1) - ref[idx]).max())
    few = np.isin(d["rec"][idx], recs[:12])
    ok = True
    for k in ("drop", "flat", "motion"):
        Xc = board.corrupt(d["X"][idx][few], d["rec"][idx][few], k)
        _, pc, _ = predict_streams(model, loader(Xc, d["rec"][idx][few]))
        ok &= bool(np.isfinite(pc).all() and (pc >= 0).all() and (pc <= 600).all())
    print(f"[check] recordings {len(recs)} · windows {len(idx)} · largest difference between streamed and reference predictions {diff:.4f} s "
          f"· corrupted streams finite and within 0-600: {ok}"
          + (f" · pooled (reference = weighted sum of batched log posteriors · largest difference of a member from its pred.npz {worst:.4f} s)" if worst is not None else "")
          + (f" · sequence members {len(ck['seq'])} (weights {[c['w'] for c in ck['seq']]} · in the reference through a batched forward pass)" if ck.get("seq") else ""))
    sys.exit(0 if diff < TOL and ok and (worst is None or worst < TOL) else 1)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        _check(sys.argv[2], *sys.argv[3:])
    else:
        name = None
        runs = sys.argv[1:]
        graph = "--graph" in runs       # may appear anywhere in the arguments
        pool = "--pool" in runs         # may appear anywhere in the arguments
        share = "--share" in runs       # may appear anywhere in the arguments
        runs = [r for r in runs if r not in ("--graph", "--pool", "--share")]
        seq = []
        while "--seq" in runs:          # --seq <checkpoint.pt>:<weight>, may be given several times
            i = runs.index("--seq")
            f, ws = runs[i + 1].rsplit(":", 1)
            seq.append((f, float(ws)))
            runs = runs[:i] + runs[i + 2:]
        if runs[0] == "--as":
            name, runs = runs[1], runs[2:]
        w = None
        if runs[0] == "--w":
            w, runs = [float(x) for x in runs[1].split(",")], runs[2:]
            assert len(w) == len(runs), "--w needs one weight per run"
        assert len(runs) == 1 or name, "several runs need --as <name>"
        out = REPO / "submissions" / f"{name or Path(runs[0]).name}.zip"
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_suffix(".tmp.zip")
        pack(runs, tmp, w, graph, pool, seq, share)
        try:
            check(tmp, runs)
        except AssertionError:
            tmp.unlink()
            raise
        tmp.replace(out)
        print(f"[submit] {out} · {out.stat().st_size / 1e3:.0f} kB · check passed")
