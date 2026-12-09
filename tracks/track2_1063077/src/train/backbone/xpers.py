"""P2 of the personal-decoder study (2026-10-29): per-participant "experts" = the round's general JMNet KD student (fx
cache member 3) fine-tuned on ONE training participant's windows (that participant's training session only; KD to the
FX trio as in tech.train, so general knowledge is kept), then streamed (causal EA + AdaBN, plain and T3A) over EVERY
test window of the round, so oracle routing (L sessions -> their own participant's expert) and mis-routing (U sessions ->
some expert) can both be evaluated offline.
variants: pA = 300 steps, max lr 1e-4 (gentle);  pB = 800 steps, max lr 3e-4 (strong)
output: results/xform/pers/<variant>_k<k>_<round>.npz  probs (n_test, n_subjects, 2, 3) [plain, T3A], rows (stream order),
        subjects (training participants, column order)
  python xpers.py --variants pA,pB --worker w
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import bbcore as B, fx, tech, dg
C = B.C
OUT = B.ROOT / "results" / "xform" / "pers"; CLAIMS = C.SIM / "_pers_claims"
VAR = {"pA": dict(steps=300, _max_lr=1e-4), "pB": dict(steps=800, _max_lr=3e-4),
       "pC": dict(steps=1500, _max_lr=1e-3),                                            # stronger personalisation
       "pBb": dict(steps=800, _max_lr=3e-4, src=("fxb", 3)), "pBc": dict(steps=800, _max_lr=3e-4, src=("fxc", 3)),   # other students
       "pBs": dict(steps=800, _max_lr=3e-4, src=("xf", "spec2d"))}                     # spectrogram transform member


def run(v, k, rnd, data, device, log, ds="proteus"):
    X, M, ch = data; tr, te, _ = C.round_sets(M, rnd); out = OUT / f"{v}_k{k}_{rnd['round']}.npz"      # rounds p* (PROTEUS)
    if out.exists(): return
    claim = CLAIMS / out.stem
    try: claim.parent.mkdir(parents=True, exist_ok=True); claim.mkdir()
    except FileExistsError: return
    t0 = time.time(); Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); y = M.y.values[tr].astype(np.int64); sess = M.sess.values[tr]
    subj = M.subject.values[tr]; S = sorted(set(subj))
    src = VAR[v].get("src", ("fx", 3))
    if src[0] == "xf":
        import xform  # noqa: F401  (registers the transform nets in tech.NETS)
        init = torch.load(xform.NETCACHE / f"{src[1]}_k{k}_{rnd['round']}.pt", map_location="cpu")
    else:
        base = fx.load_cache(fx.CACHE / f"{src[0]}_{ds}_k{k}_{rnd['round']}.pt", X, ch, device)[src[1]]
        init = {kk: vv.detach().cpu().clone() for kk, vv in base.state_dict().items()}; del base
    pt_all = tech.teacher_probs("fx", k, rnd, X, ch, torch.as_tensor(Xa, device=device), device, ds); torch.cuda.empty_cache()
    T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"]); P = np.zeros((len(T), len(S), 2, 3), np.float32)
    for j, s in enumerate(S):
        ix = np.flatnonzero(subj == s); cfg = {kk: vv for kk, vv in VAR[v].items() if kk != "src"}; cfg["_init_state"] = init
        if src[0] == "xf": cfg["model"] = src[1]
        net = tech.train(cfg, Xa[ix], y[ix], sess[ix], pt_all[torch.as_tensor(ix, device=pt_all.device)], 31000 + 100 * k + 7 * j, device, ch)
        rec = fx.RecStream([net], R0, device, "dump"); n = 0
        for _, g in T.groupby("sess", sort=True):
            rec.reset_state()
            for r_ in g.row.values: P[n, j] = rec.member_probs(torch.as_tensor(X[r_], device=device))[0]; n += 1
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, probs=P, rows=T.row.values, subjects=np.array(S))
    log(f"{v} k{k} {rnd['round']}: {len(S)} experts in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--variants", default="pA,pB"); ap.add_argument("--worker", default="0"); ap.add_argument("--ds", default="proteus"); a = ap.parse_args()
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID": raise SystemExit("set CUDA_DEVICE_ORDER=PCI_BUS_ID")
    data = B.load(a.ds); logf = open(dg.LOGS / f"pers_w{a.worker}.log", "a")
    log = lambda m: (logf.write(time.strftime("%H:%M:%S ") + m + "\n"), logf.flush())
    for v in a.variants.split(","):
        for k in C.mode_seedsets("main"):
            for r in C.rounds(a.ds, "main"):
                try: run(v, k, r, data, "cuda", log, a.ds)
                except Exception:
                    import traceback; log(f"ERROR {v} k{k} {r['round']}\n" + traceback.format_exc())
