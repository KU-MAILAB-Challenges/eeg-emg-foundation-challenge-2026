"""Checks of the built submission ZIP on public data (no benchopt needed; the official replay is replay_official.sh).

  python test_submission.py --zip <zip> --ref <ref.pt> --data <cache dir> --official <metrics.py> --trust-local-artifacts

The ZIP is extracted into a fresh folder and loaded through the same entry point the worker uses (Solver().load_model(meta) ->
model.predict(X)); a stub replaces benchmark_utils.base_solver so that nothing but the ZIP content is imported.
 T1 equivalence     each member and the ensemble reproduce the training harness's predictions on 4,096 fixed test windows
 T2 channel order   channels + names shuffled / names in other spellings / no names / 8 names unknown -> same predictions
 T3 false alarms    data check never leaves the right order: all test participants, batch 16 / 64 / 256, also after re-referencing and scaling
 T4 robustness      batch 1 / 7 / 1000, float64 input, NaN / inf input, window length 144
 T5 score           official metric on the public test split (20 participants x 200 images) computed from predict() in shuffled batches of 64
 T6 speed           windows / s at batch 64
"""
import argparse
import importlib.util
import json
import stat
import sys
import tempfile
import time
import types
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--zip", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--official", required=True, help="path to benchmark_utils/metrics.py of the competition kit")
ap.add_argument("--quick", type=int, default=0)
ap.add_argument("--trust-local-artifacts", action="store_true",
                help="Confirm that the submission ZIP, reference checkpoint and metrics code are trusted")
a = ap.parse_args()
if not a.trust_local_artifacts:
    ap.error("Only run this check with a trusted ZIP, checkpoint and metrics file. Confirm with --trust-local-artifacts.")
dev = "cuda" if torch.cuda.is_available() else "cpu"
D = Path(a.data); OK = []


def check(name, ok, msg):
    OK.append((name, bool(ok))); print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}", flush=True)


def extract_package(package_path, work):
    with zipfile.ZipFile(package_path) as package:
        names = set()
        for entry in package.infolist():
            name = entry.filename
            kind = stat.S_IFMT(entry.external_attr >> 16)
            if (name in ("", ".", "..") or "/" in name or "\\" in name or ":" in name
                    or name in names or kind not in (0, stat.S_IFREG)):
                raise ValueError(f"Unsupported submission ZIP entry: {name!r}")
            names.add(name)
        if sorted(name for name in names if name.endswith(".py")) != ["submission.py"]:
            raise ValueError("The archive must contain only one Python file, submission.py.")
        package.extractall(work)
        return sorted(names)


# ---- load exactly like the worker: only the ZIP content + a stub of the base class
work_directory = tempfile.TemporaryDirectory(prefix="jm_sub_")
work = Path(work_directory.name)
names_in_zip = extract_package(a.zip, work)
check("T0 zip layout", True, f"{names_in_zip}")
bu = types.ModuleType("benchmark_utils"); bs = types.ModuleType("benchmark_utils.base_solver")


class CompetSolver:                                                             # stub: the worker's base class only calls load_model(meta)
    requirements = []


bs.CompetSolver = CompetSolver; bu.base_solver = bs; sys.modules["benchmark_utils"] = bu; sys.modules["benchmark_utils.base_solver"] = bs
spec = importlib.util.spec_from_file_location("submission", work / "submission.py"); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
info = json.loads((D / "info.json").read_text()); CH = info["ch_names"]


def load(ch_names=CH, n_chans=32):
    meta = dict(sfreq=120.0, ch_names=ch_names, chs_info=None if ch_names is None else [{"ch_name": c} for c in ch_names], n_chans=n_chans, n_times=120,
                n_outputs=1536, device=dev, submission_dir=work)
    return sub.Solver().load_model(meta)


model = load()
Xte = np.load(D / "X_test.npy", mmap_mode="r"); mte = pd.read_csv(D / "meta_test.csv", usecols=["subject", "img"])
s_te = mte.subject.str.split("/").str[-1].astype(int).values; img_te = mte.img.values
ref = torch.load(a.ref, map_location="cpu", weights_only=False); rows = ref["cogcap"]["rows"]
Xr = torch.from_numpy(np.asarray(Xte[rows], dtype=np.float32)).to(dev)

# ---- T1 equivalence with the training harness
ens_ref = sum(F.normalize(ref[t]["pred"], dim=-1) for t in ref)
with torch.inference_mode():
    for tag, net in zip(ref, model.nets):
        p = torch.cat([net(Xr[i:i + 512]).float().cpu() for i in range(0, len(Xr), 512)]); r = ref[tag]["pred"]
        cs = F.cosine_similarity(p, r, dim=-1); rel = float((p - r).norm() / r.norm())
        # REVE runs in bfloat16 (as in training): a few windows (< 1 %) are rounding-sensitive (cos 0.95..0.9995 even between batch sizes of the SAME code;
        # t1_outlier_diag.py, 2026-11-15, THINGS-EEG2-mix models) -> REVE criterion = mean and the share of windows, not the single worst window
        frac = float((cs > 0.9995).float().mean()); ok = (cs.mean() > 0.9999 and frac > 0.99 and cs.min() > 0.9) if tag.startswith("reve") else cs.min() > 0.9999
        check(f"T1 member {tag}", ok, f"cos(submission, harness) min {cs.min():.6f} mean {cs.mean():.6f}; windows with cos > 0.9995: {frac * 100:.2f} %; relative L2 error {rel:.2e}")
P0 = model.predict(Xr).cpu()
cs = F.cosine_similarity(P0, ens_ref, dim=-1)
check("T1 ensemble", cs.min() > 0.99 and cs.mean() > 0.9999 and float((cs > 0.9995).float().mean()) > 0.99 and tuple(P0.shape) == (len(rows), 1536), f"shape {tuple(P0.shape)}; cos min {cs.min():.6f} mean {cs.mean():.6f}; windows with cos > 0.9995: {float((cs > 0.9995).float().mean()) * 100:.2f} %")


def same(P, Q, tol=0.9999):
    c = F.cosine_similarity(P, Q, dim=-1); return float(c.min()), float((c > tol).float().mean())


def run_batches(m, X, B=64):
    return torch.cat([m.predict(X[i:i + B]).cpu() for i in range(0, len(X), B)])


Pb = run_batches(model, Xr)                                                    # batches of 64 = the worker's default
c, fr = same(Pb, P0, 0.9995); check("T2 batch 64 == one call", fr > 0.99 and c > 0.99, f"cos min {c:.6f} (REVE runs in bfloat16 as in training: rounding depends on the batch size)")
g = torch.Generator().manual_seed(1)
# ---- T2 channel order
for nm, perm in (("random order", torch.randperm(32, generator=g)), ("alphabetical", torch.as_tensor(np.argsort([c_.lower() for c_ in CH]))), ("reversed", torch.arange(31, -1, -1))):
    m2 = load([CH[i] for i in perm.tolist()]); c, fr = same(run_batches(m2, Xr[:, perm.to(dev)]), Pb)
    check(f"T2 names+data in {nm}", fr == 1.0, f"cos min {c:.6f}; identical windows {fr * 100:.1f} %")
perm = torch.randperm(32, generator=g)
m2 = load([f"EEG {CH[i].upper()}-REF" for i in perm.tolist()]); c, fr = same(run_batches(m2, Xr[:, perm.to(dev)]), Pb)
check("T2 other spelling ('EEG CZ-REF')", fr == 1.0, f"cos min {c:.6f}; identical {fr * 100:.1f} %")
m2 = load(None); c, fr = same(run_batches(m2, Xr), Pb); check("T2 no names, training order", fr == 1.0, f"cos min {c:.6f}; identical {fr * 100:.1f} %")
m2 = load([f"ch{i}" for i in range(32)]); c, fr = same(run_batches(m2, Xr), Pb); check("T2 unknown names, training order", fr == 1.0, f"cos min {c:.6f}; identical {fr * 100:.1f} %")
m2 = load(None); c, fr = same(run_batches(m2, Xr[:, perm.to(dev)]), Pb)
print(f"[INFO] T2 no names + shuffled data (blind recovery, last resort): identical windows {fr * 100:.1f} % (cos min {c:.4f})", flush=True)
m2 = load(list(CH)); c, fr = same(run_batches(m2, Xr[:, perm.to(dev)]), Pb)                     # names say 'training order' but the data are shuffled -> names are wrong
print(f"[INFO] T2 WRONG names (say training order, data shuffled): identical windows {fr * 100:.1f} % (cos min {c:.4f})", flush=True)
alt = dict(zip(["FCz", "AFz", "F5", "F1", "CP3", "CP4", "F2", "F6"], ["F7", "F3", "PO9", "O9", "O10", "PO10", "F4", "F8"]))   # the paper appendix's labels of 8 electrodes
m2 = load([alt.get(c_, c_) for c_ in CH]); c, fr = same(run_batches(m2, Xr), Pb); check("T2 8 names unknown, training order", fr == 1.0, f"cos min {c:.6f}; identical {fr * 100:.1f} %")
m2 = load([alt.get(CH[i], CH[i]) for i in perm.tolist()]); c, fr = same(run_batches(m2, Xr[:, perm.to(dev)]), Pb)
print(f"[INFO] T2 8 names unknown + shuffled (8 channels assigned from the batch statistics; not always exact): identical windows {fr * 100:.1f} % (cos min {c:.4f})", flush=True)
m2 = load([CH[i] for i in perm.tolist()] + ["AUX1", "AUX2"], n_chans=34); Xx = torch.cat([Xr[:, perm.to(dev)], torch.randn(len(Xr), 2, 120, device=dev)], 1)
c, fr = same(run_batches(m2, Xx), Pb); check("T2 34 input channels (2 extra), shuffled", fr == 1.0, f"cos min {c:.6f}; identical {fr * 100:.1f} %")

# ---- T3 data check: decisions between the right order and a wrong (random) one, per batch
co = model.chan; rng = np.random.default_rng(0); subs = np.unique(s_te); idn = list(range(32)); tot = [0, 0, 0]; lo = 9.0
tf = {"as is": lambda x: x, "average reference": lambda x: x - x.mean(1, keepdim=True), "Cz reference": lambda x: x - x[:, :1], "Oz reference": lambda x: x - x[:, 18:19],
      "x0.3": lambda x: x * 0.3, "x3": lambda x: x * 3, "noise 0.5": lambda x: x + 0.5 * torch.randn_like(x)}
for B in (16, 64, 256):
    for nm, f in tf.items():
        st_, sw_, e1, e2, n = [], [], 0, 0, 0
        for it in range(200 if not a.quick else 30):
            pool = np.arange(len(Xte)) if it % 2 == 0 else np.flatnonzero(s_te == subs[it % len(subs)])      # mixed participants / one participant only
            x = f(torch.from_numpy(np.asarray(Xte[np.sort(rng.choice(pool, B, replace=False))], dtype=np.float32)).to(dev))
            R, E = sub.batch_stats(x); s1 = co.score(R, E, idn); s2 = co.score(R, E, list(rng.permutation(32)))
            st_.append(s1); sw_.append(s2); e1 += s2 > s1 + sub.M_NAME; e2 += not (s1 > s2 + sub.M_NAME); n += 1
        tot[0] += e1; tot[1] += e2; tot[2] += n; lo = min(lo, min(st_))
        print(f"   batch {B:3d} {nm:18s} right order: min {min(st_):.3f} mean {np.mean(st_):.3f} | wrong order: mean {np.mean(sw_):.3f} max {max(sw_):.3f} | names right but overridden {e1}/{n} | names wrong and not corrected {e2}/{n}", flush=True)
check("T3 right names never overridden", tot[0] == 0, f"{tot[0]}/{tot[2]} batches; lowest right-order score {lo:.3f}")
print(f"[INFO] T3 wrong names not corrected by the data check: {tot[1]}/{tot[2]} batches ({tot[1] / tot[2] * 100:.2f} %)", flush=True)
perm = torch.randperm(32, generator=g)
m2 = load([CH[i] for i in perm.tolist()]); c, fr = same(run_batches(m2, Xr), Pb)                 # names claim another order, the data are in training order
check("T3 misleading names, data in training order", fr > 0.99, f"cos min {c:.6f}; identical {fr * 100:.1f} %")

# ---- T4 robustness
for B in (1, 7, 1000):
    c, fr = same(run_batches(model, Xr[:2000], B), P0[:2000], 0.9995); check(f"T4 batch {B}", fr > 0.99 and c > 0.99, f"cos min {c:.6f}; windows with cos > 0.9995: {fr * 100:.2f} %")
c, fr = same(model.predict(Xr[:256].double().cpu()).cpu(), P0[:256]); check("T4 float64 CPU input", fr == 1.0, f"cos min {c:.6f}")
xn = Xr[:256].clone(); xn[::4, 5, 10:20] = float("nan"); xn[1::4, 7, :] = float("inf"); pn = model.predict(xn).cpu()
check("T4 NaN / inf input -> finite output", torch.isfinite(pn).all(), f"finite {bool(torch.isfinite(pn).all())}; untouched windows identical {same(pn[2::4], P0[:256][2::4])[1] * 100:.0f} %")
x144 = F.interpolate(Xr[:256], size=144, mode="linear", align_corners=False); p144 = model.predict(x144).cpu()
check("T4 window length 144 runs", tuple(p144.shape) == (256, 1536), f"shape {tuple(p144.shape)}; mean cos to the 120-sample prediction {F.cosine_similarity(p144, P0[:256]).mean():.3f}")
st = [(k, v) for net in model.nets for k, v in net.state_dict().items()]; h0 = sum(float(v.double().abs().sum()) for _, v in st if v.is_floating_point())
model.predict(Xr[:512]); h1 = sum(float(v.double().abs().sum()) for net in model.nets for _, v in net.state_dict().items() if v.is_floating_point())
check("T4 no state kept between calls", h0 == h1 and not any(net.training for net in model.nets), f"buffers unchanged {h0 == h1}; eval mode {not any(net.training for net in model.nets)}")

# ---- T6 speed
torch.cuda.synchronize() if dev == "cuda" else None; t0 = time.time(); nb = 100
for i in range(nb): model.predict(Xr[(i * 64) % 4000:(i * 64) % 4000 + 64])
torch.cuda.synchronize() if dev == "cuda" else None; wps = nb * 64 / (time.time() - t0)
print(f"[INFO] T6 speed at batch 64 on {torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'}: {wps:.0f} windows/s -> 1,000,000 windows in {1e6 / wps / 60:.1f} min", flush=True)

# ---- T5 official metric on the public test split, shuffled batches of 64 mixing participants
if not a.quick:
    spec2 = importlib.util.spec_from_file_location("official_metrics", a.official); om = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(om)
    perm = np.random.default_rng(5).permutation(len(Xte)); P = np.zeros((len(Xte), 1536), np.float32); t0 = time.time()
    for i in range(0, len(perm), 6400):
        idx = np.sort(perm[i:i + 6400]); xb = torch.from_numpy(np.asarray(Xte[idx], dtype=np.float32)).to(dev); sh = torch.randperm(len(idx))
        P[idx[sh.numpy()]] = run_batches(model, xb[sh.to(dev)]).numpy()
    tg = np.load(D / "targets_dinov2.npy"); y = tg[img_te]
    cand, tidx = np.unique(y, axis=0, return_inverse=True); nrm = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)   # noqa: E731
    keys, psa = om.group_means(P, np.stack([s_te, tidx.reshape(-1)], axis=1)); ssa = nrm(psa) @ nrm(cand).T
    res = dict(top5_acc_subject_agg=float(om.topk_accuracy(ssa, keys[:, 1], k=5)), top1_acc_subject_agg=float(om.topk_accuracy(ssa, keys[:, 1], k=1)), n_candidates=int(len(cand)), n_windows=int(len(P)),
               n_queries=int(len(psa)), seconds=round(time.time() - t0, 1))
    sc = np.concatenate([(torch.from_numpy(nrm(P[i:i + 20000])).to(dev) @ torch.from_numpy(nrm(cand)).to(dev).T).topk(5, 1).indices.eq(torch.from_numpy(tidx.reshape(-1)[i:i + 20000]).to(dev)[:, None]).any(1).cpu().numpy() for i in range(0, len(P), 20000)])
    res["top5_acc"] = float(sc.mean())
    check("T5 public test split score", res["top5_acc_subject_agg"] > 0.3, json.dumps(res))
    Path(a.zip).with_suffix(".public_score.json").write_text(json.dumps(res, indent=1))
bad = [n for n, ok in OK if not ok]
print(f"\n{len(OK) - len(bad)}/{len(OK)} checks passed" + (f" | FAILED: {bad}" if bad else ""))
sys.exit(1 if bad else 0)
