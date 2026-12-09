"""Task O (2026-11-14): does the score of a submission package depend on the ORDER in which a session's windows are delivered?
The organizers state that the sealed evaluation does not deliver the windows in recording order. A round package (default k0 p1)
is run through the OFFICIAL streaming path (sim/common: load_solver -> benchmark_utils.streaming.predict_streams, deepcopy +
reset_state per session, one window per call) with several delivery orders; the model only ever sees X, so only the order changes.

  rec      recording order (sess, run, start) = sim/common.stream_loader; must reproduce the package's known score
  win<s>   random permutation of ALL windows of a session (seed s; the same permutation for every package)
  run<s>   the session's runs in random order, windows inside a run in time order

    python xo_order.py <folder> --tag r4 [--round p1 --k 0] [--orders rec,win0,win1,win2,win3,win4,run0,run1,run2]
-> results/xform/order/<tag>_k<k>_<round>.npz (rows / y / pred / stream position / routing log per order), summary_<tag>_k<k>_<round>.csv
(clean process: only sim/ and the folder on the path)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; OUT = ROOT / "results" / "xform" / "next" / "g4" / "dyn"
CLS = ("MI", "SUB", "WORD")


def session_orders(M, te, order):
    """list of (sess, rows in delivery order, record ids, onsets) for one delivery order. Permutations depend only on (seed, session)."""
    T = M.iloc[te].assign(row_i=te).sort_values(["sess", "run", "start"], kind="mergesort"); code = {s: i for i, s in enumerate(sorted(M.sess.unique()))}; out = []
    for s, g in T.groupby("sess", sort=True):
        rows = g.row_i.values; rec = code[s] * 100 + g.run.values.astype(int); on = g.start.values.astype(float)
        if order.startswith("win"):
            p = np.random.default_rng([1114, int(order[3:]), code[s]]).permutation(len(rows)); rows = rows[p]
            rec = np.full(len(rows), code[s] * 100); on = np.arange(len(rows), dtype=float)       # one pseudo-recording: passes the harness's order check
        elif order.startswith("run"):
            runs = np.unique(g.run.values); pr = np.random.default_rng([2228, int(order[3:]), code[s]]).permutation(runs)
            i = np.concatenate([np.flatnonzero(g.run.values == r) for r in pr]); rows, rec, on = rows[i], rec[i], on[i]
        else: assert order == "rec", order
        out.append((s, code[s], rows, rec, on))
    return out


def loader(X, M, so, device, ctx_code):
    import torch
    for s, sc, rows, rec, on in so:
        for r, rc, o in zip(rows, rec, on):
            info = dict(stream_id=np.array([sc]), record_id=np.array([rc]), onset=np.array([o]), context_id=np.array([ctx_code[M.context.values[r]]]), row=np.array([r]))
            yield torch.as_tensor(X[r][None], device=device), torch.as_tensor([int(M.y.values[r])]), info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--tag", required=True); ap.add_argument("--round", default="p1"); ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--orders", default="rec,win0,win1,win2,win3,win4,run0,run1,run2"); ap.add_argument("--all", action="store_true", help="LFV: stream ALL public windows (training data of a final package: sanity check only)")
    ap.add_argument("--chunk", type=int, default=0, help="diagnosis: length of the AdaBN buffer (package default 16)"); ap.add_argument("--adabn", type=int, default=1, help="diagnosis: 0 = batch norm in eval mode (training statistics)")
    a = ap.parse_args()
    import pandas as pd, torch
    sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != HERE]; sys.path.insert(0, str(ROOT / "sim"))
    import common as C
    X, M, ch = C.load_dataset("proteus"); rnd = next(r for r in C.rounds("proteus", "main") if r["round"] == a.round); tr, te, _ = C.round_sets(M, rnd)
    if a.all: te = np.arange(len(M)); rnd = dict(rnd, U=[])
    dev = "cuda" if torch.cuda.is_available() else "cpu"; folder = Path(a.folder).resolve(); ctx_code = {c: i for i, c in enumerate(sorted(M.context.unique()))}
    meta = dict(submission_dir=folder, device=dev, n_chans=X.shape[1], n_times=X.shape[2], sfreq=120.0, ch_names=ch, chs_info=None, n_classes=3)
    t0 = time.time(); model = C.load_solver(folder)().load_model(meta); print(f"loaded {folder.name} on {dev} in {time.time() - t0:.0f} s", flush=True)
    if a.chunk: assert hasattr(model, "chunk"); print(f"AdaBN buffer {model.chunk} -> {a.chunk}", flush=True); model.chunk = a.chunk
    if not a.adabn:
        FL = sys.modules["final_lib"]; _orig = FL.set_adabn; FL.set_adabn = lambda net, on, momentum=0.05: _orig(net, False); model.reset_state(); print("AdaBN off (batch norm in eval mode)", flush=True)
    st = getattr(getattr(model, "fs", model), "st", None); has_log = getattr(st, "log", "none") != "none"; subs = list(getattr(st, "subjects", [])); T0 = getattr(st, "T0", 10); hi = getattr(st, "hi", 0.5)
    OUT.mkdir(parents=True, exist_ok=True); f_npz = OUT / f"{a.tag}_k{a.k}_{a.round}.npz"; f_csv = OUT / f"summary_{a.tag}_k{a.k}_{a.round}.csv"
    keep = dict(np.load(f_npz, allow_pickle=False)) if f_npz.exists() else {}; S = pd.read_csv(f_csv).to_dict("records") if f_csv.exists() else []
    for order in a.orders.split(","):
        if any(r["order"] == order for r in S): print(f"{order}: already done", flush=True); continue
        so = session_orders(M, te, order)
        if has_log: st.log = []                                  # shared by the per-stream copies
        t0 = time.time(); y_true, y_pred, info = C.predict_streams(model, loader(X, M, so, dev, ctx_code)); dt = time.time() - t0
        y_true, y_pred = y_true.reshape(-1), y_pred.reshape(-1); rows = info["row"]; assert np.array_equal(rows, np.concatenate([x[2] for x in so])) and np.array_equal(M.y.values[rows], y_true)
        official = float(C.group_scores(C.balanced_accuracy, y_true, y_pred, np.stack([info["stream_id"], info["context_id"]], 1)).mean())
        P = M.iloc[rows].assign(y_true=y_true, y_pred=y_pred, pos=np.concatenate([np.arange(len(x[2])) for x in so]))
        cells = C.cell_table(P, {s_: ("U" if s_ in rnd["U"] else "L") for s_ in P.subject.unique()}); assert abs(cells.bacc.mean() - official) < 1e-12
        rec = dict(tag=a.tag, order=order, official=100 * official, U=100 * cells[cells.role == "U"].bacc.mean(), L=100 * cells[cells.role == "L"].bacc.mean(), acc=100 * float((y_true == y_pred).mean()))
        for c, nm in enumerate(CLS): rec["r" + nm] = 100 * float(np.mean([(g.y_pred.values[g.y_true.values == c] == c).mean() for _, g in P.groupby(["sess", "context"])]))
        for lo, hi_ in ((0, 20), (20, 60), (60, 120), (120, 400)): m = (P.pos.values >= lo) & (P.pos.values < hi_); rec[f"acc_pos{lo}-{hi_}"] = 100 * float((y_true[m] == y_pred[m]).mean())
        for s_, g in P.groupby("sess"): rec["acc:" + s_] = 100 * float((g.y_true.values == g.y_pred.values).mean())
        keep.update({f"rows_{order}": rows, f"y_{order}": y_true, f"pred_{order}": y_pred, f"pos_{order}": P.pos.values})
        if has_log:
            L = np.array(st.log); assert len(L) == len(rows); keep[f"log_{order}"] = L; fire = (L[:, 0] >= T0) & (L[:, 4] >= hi); ev = {}
            for s_, g in P.assign(i=np.arange(len(P))).groupby("sess"):
                f = g.i.values[fire[g.i.values]]
                if len(f): ev[s_] = (int(L[f[0], 0]), subs[int(L[f[0], 2])] if subs else int(L[f[0], 2]))
            rec["n_routed"] = len(ev); rec["routed"] = json.dumps(ev)
        rec["ms"] = 1000 * dt / len(rows); S.append(rec); pd.DataFrame(S).to_csv(f_csv, index=False); np.savez(f_npz, **keep)
        print(json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in rec.items() if not k_.startswith("acc:")}), flush=True)
    pm = getattr(st, "pm", None); print("PM", json.dumps(dict(n_mix=pm["n_mix"], stale=pm["stale"], w=pm["w"]) if pm else None), flush=True); print("ORDER_DONE", a.tag, flush=True)
