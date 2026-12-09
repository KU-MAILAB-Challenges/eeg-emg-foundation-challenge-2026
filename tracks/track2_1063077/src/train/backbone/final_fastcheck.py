"""S0 (2026-11-14, docs/WIN_PLAN_1114.md): profiling and exactness check of a submission package through the OFFICIAL streaming path.

  run  <folder> --round p1 --k 0 --tag T [--profile]   the folder through sim/common (load_solver -> benchmark_utils.streaming.
                                                       predict_streams: deepcopy + reset_state per session, one window per call), as
                                                       final_verify5.py stream, and additionally the ensemble POSTERIOR of every window
                                                       (output of tta_core.Adapter.step) -> results/xform/s0/run_<T>_k<k>_<r>.npz
                                                       (rows, y_true, y_pred, post (n, 3), official, ms, load_sec[, prof json])
                                                       --cpu-input: the loader hands CPU tensors (as the official data loader does)
                                                       --profile: exclusive wall time per component (torch.cuda.synchronize around
                                                       every timed block, so the absolute total is a little slower than an unprofiled run)
  cmp  --tags A,B --round p1 --k 0                     decisions that differ, max |posterior difference|, scores, ms per window
  table --tag T --round p1 --k 0                       the profile of a run as a markdown table (ms per window, share)
Only sim/ and the package folder are on the path (clean process), like the harness.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; OUT = ROOT / "results" / "xform" / "s0"


class Prof:
    """exclusive timers: the time of a nested timed call is charged to the innermost category only."""
    def __init__(self, sync): self.acc = {}; self.cnt = {}; self.stack = []; self.sync = sync

    def wrap(self, fn, cat):
        P = self

        def inner(*a, **kw):
            c = cat(*a, **kw) if callable(cat) else cat
            P.sync(); t0 = time.perf_counter(); P.stack.append(0.0)
            try: return fn(*a, **kw)
            finally:
                P.sync(); dt = time.perf_counter() - t0; child = P.stack.pop()
                P.acc[c] = P.acc.get(c, 0.0) + dt - child; P.cnt[c] = P.cnt.get(c, 0) + 1
                if P.stack: P.stack[-1] += dt
        return inner


def stage_run(folder, rnd_name, k, tag, profile, cpu_input=False):
    import torch
    sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != HERE]; sys.path.insert(0, str(ROOT / "sim"))
    import common as C
    X, M, ch = C.load_dataset("proteus"); rnd = next(r for r in C.rounds("proteus", "main") if r["round"] == rnd_name); tr, te, _ = C.round_sets(M, rnd)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; folder = Path(folder).resolve()
    meta = dict(submission_dir=folder, device=dev, n_chans=X.shape[1], n_times=X.shape[2], sfreq=120.0, ch_names=ch, chs_info=None, n_classes=3)
    t0 = time.time(); model = C.load_solver(folder)().load_model(meta); tload = time.time() - t0
    import final_lib as FL, tta_core as T                           # the package's own modules (imported by load_model)
    post = []; step0 = T.Adapter.step

    def step(self, P, Z):
        E = step0(self, P, Z); post.append(np.array(E, dtype=np.float64, copy=True)); return E
    T.Adapter.step = step
    prof = None
    if profile:
        sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None); prof = Prof(sync); W = prof.wrap
        fam = {}
        for i, n in enumerate(model.nets0):
            inner = getattr(n, "net", n); nm = type(inner).__name__
            if type(n).__name__ in ("SegNet", "ViewNet"): nm = f"{nm}/{type(n).__name__}"
            fam[i] = f"fwd {nm} [{model.aligns[i]}]"
        print("members per family:", json.dumps({f: sum(v == f for v in fam.values()) for f in sorted(set(fam.values()))}), flush=True)

        def fcat(self, n, xb):
            if self.nets is not None and len(self.nets) == len(fam):
                for i, m in enumerate(self.nets):
                    if m is n: return fam[i]
            return "fwd expert (RecStream)"
        FL.FinalStream._fwd = W(FL.FinalStream._fwd, fcat)
        if hasattr(FL, "EnsStream"): FL.EnsStream._fwd = W(FL.EnsStream._fwd, "fwd expert (RecStream)"); FL.EnsStream._t3a = W(FL.EnsStream._t3a, "expert T3A"); FL.EnsStream.reset_state = W(FL.EnsStream.reset_state, "expert stream set-up (deepcopy of 4 nets)")
        FL._inv_sqrt = W(FL._inv_sqrt, "align EA (eigh 41x41, float32)"); FL.B._inv_sqrt = staticmethod(W(FL.B.__dict__["_inv_sqrt"].__func__, "expert EA (eigh)"))
        FL.shrunk_logcov = W(FL.shrunk_logcov, "align rie: window log-cov (eigh, float64)"); FL._fn = W(FL._fn, "align rie: mean exp / rsqrt (2 eigh, float64)")
        seen = set()
        for name, cls in T.OPS.items():
            if "step" in cls.__dict__ and cls not in seen: cls.step = W(cls.step, f"op {cls.__name__}"); seen.add(cls)
        import tta_ops3, tta_ops_ra
        tta_ops3.KRidge.fit = W(tta_ops3.KRidge.fit, "PHead: KRidge.fit (solve)"); tta_ops3.KRidge.predict = W(tta_ops3.KRidge.predict, "PHead: KRidge.predict")
        tta_ops3.KRidge.add = W(tta_ops3.KRidge.add, "PHead: KRidge.add")
        tta_ops_ra.KRidgeD.fit = W(tta_ops_ra.KRidgeD.fit, "PHeadR: KRidgeD.fit (solve)"); tta_ops_ra.KRidgeD.predict = W(tta_ops_ra.KRidgeD.predict, "PHeadR: KRidgeD.predict")
        tta_ops_ra.KRidgeD.bulk = W(tta_ops_ra.KRidgeD.bulk, "PHeadR: seed bulk")
        tta_ops3._Labels.matrix = W(tta_ops3._Labels.matrix, "PHead: label matrix"); tta_ops3.targets = W(tta_ops3.targets, "PHead: targets (sinkhorn)"); tta_ops_ra.targets = tta_ops3.targets
        tta_ops3.weights = W(tta_ops3.weights, "PHead: weights"); tta_ops_ra.weights = tta_ops3.weights
        cls5 = type(model)
        if hasattr(cls5, "_route"): cls5._route = W(cls5._route, "route: feature identity"); cls5._expert = W(cls5._expert, "route: expert glue")
        if hasattr(model, "ident"): type(model.ident).step = W(type(model.ident).step, "route: raw-EEG identifier")
        FL.FinalStream4.predict = W(FL.FinalStream4.predict, "predict glue (stack, softmax, GPU->CPU transfers, feature normalisation)")
        cls5.reset_state = W(cls5.reset_state, "per stream: reset_state (deepcopy of nets, hooks)")
        import benchmark_utils.streaming as S
        S.fresh_model = W(S.fresh_model, "per stream: deepcopy of the model")
        if hasattr(C, "predict_streams") and C.predict_streams.__module__ != S.__name__: pass
    log = getattr(getattr(model, "st", None), "log", "none")
    if log != "none": model.st.log = []
    if dev == "cuda": torch.cuda.synchronize()
    t0 = time.time(); y_true, y_pred, info = C.predict_streams(model, C.stream_loader(X, M, te, "cpu" if cpu_input else dev))
    if dev == "cuda": torch.cuda.synchronize()
    dt = time.time() - t0
    y_true, y_pred = y_true.reshape(-1), y_pred.reshape(-1); cells = np.stack([info["stream_id"], info["context_id"]], 1)
    official = float(C.group_scores(C.balanced_accuracy, y_true, y_pred, cells).mean()); n = len(y_pred); assert len(post) == n, (len(post), n)
    pj = "" if prof is None else json.dumps(dict(acc=prof.acc, cnt=prof.cnt, total=dt, n=n, streams=int(len(np.unique(info["stream_id"])))))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"run_{tag}_k{k}_{rnd_name}.npz", rows=info["row"], y_true=y_true, y_pred=y_pred, post=np.stack(post), official=official, ms=1000 * dt / n, load_sec=tload, prof=pj)
    print(json.dumps(dict(tag=tag, folder=str(folder), round=rnd_name, k=k, official=round(official, 6), n=n, ms_per_window=round(1000 * dt / n, 2), load_sec=round(tload, 1), total_sec=round(dt, 1), profile=bool(profile))), flush=True)


def stage_cmp(tags, rnd_name, k):
    Z = [np.load(OUT / f"run_{t}_k{k}_{rnd_name}.npz", allow_pickle=False) for t in tags]; a = Z[0]
    for t, b in zip(tags[1:], Z[1:]):
        assert np.array_equal(a["rows"], b["rows"]); d = np.abs(a["post"] - b["post"])
        print(json.dumps(dict(ref=tags[0], tag=t, n=int(len(a["rows"])), decisions_differ=int((a["y_pred"] != b["y_pred"]).sum()), post_max_abs_diff=float(d.max()), post_mean_abs_diff=float(d.mean()),
                              bit_identical=bool(np.array_equal(a["post"], b["post"])), official_ref=round(float(a["official"]), 6), official=round(float(b["official"]), 6),
                              ms_ref=round(float(a["ms"]), 2), ms=round(float(b["ms"]), 2))))


def stage_table(tag, rnd_name, k):
    z = np.load(OUT / f"run_{tag}_k{k}_{rnd_name}.npz", allow_pickle=False); p = json.loads(str(z["prof"])); n = p["n"]; tot = p["total"]
    rows = sorted(p["acc"].items(), key=lambda e: -e[1]); timed = sum(p["acc"].values())
    print(f"| component | calls | ms / window | share |\n|---|---|---|---|")
    for c, s in rows: print(f"| {c} | {p['cnt'][c]} | {1000 * s / n:.2f} | {100 * s / tot:.1f} % |")
    print(f"| (untimed: loader, harness) | | {1000 * (tot - timed) / n:.2f} | {100 * (tot - timed) / tot:.1f} % |")
    print(f"| **total** ({n} windows, {p['streams']} sessions) | | **{1000 * tot / n:.2f}** | 100 % |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("arg", nargs="?"); ap.add_argument("--round", default="p1"); ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--tag", default="orig"); ap.add_argument("--tags", default="orig,fast"); ap.add_argument("--profile", action="store_true"); ap.add_argument("--cpu-input", action="store_true"); a = ap.parse_args()
    if a.stage == "run": stage_run(a.arg, a.round, a.k, a.tag, a.profile, a.cpu_input)
    elif a.stage == "cmp": stage_cmp(a.tags.split(","), a.round, a.k)
    elif a.stage == "table": stage_table(a.tag, a.round, a.k)
