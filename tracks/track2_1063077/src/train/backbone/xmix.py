"""v4 design, step 1 (2026-11-09): Riemannian-aligned member groups to join the EA ensemble (fxallx16 + v2a).
Alignment = shrinkage log-Euclidean re-centering (xobj.rie_train / RieStream, shrinkage 0.3): training per session,
test causal running log-Euclidean mean with the training prior (n0 8). Seeds = those of the EA counterparts.
groups per job (all with rie3 input):
  R_fx, R_fxb, R_fxc   FX sets (Shallow, FBCNet, JMNet240, KD student) — recipes / seeds of fx, fxb, fxc
  R_spec2d (3 seeds), R_dgcnn (2 seeds)   transform members, tech.train KD recipe (teachers = EA FX trio on EA input)
  R_focal (2 seeds)    JMNet KD student with focal loss gamma 2
  R_ts, R_icoh         classical members (features of the rie3-aligned window, per-session standardisation, LR)
Output per job: results/xform/fdump_rie/k<k>_<round>.npz with the keys of xform.fdump (probs (n, M, 2, 3), rows, names,
grp, kinds, t3a_mask, head_ids, feat_i, W_i, b_i) so it can be concatenated member-wise with results/xform/fdump; nets are
cached in results/xform/cache_rie/<k>_<round>/<group>.pt (classical: .pkl).
  python xmix.py --worker w
"""
import argparse, os, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import bbcore as B, fx, tech, xform, xobj, zoo, sm, dg
C = B.C
LAM = 0.3; OUT = B.ROOT / "results" / "xform" / "fdump_rie"; NC = B.ROOT / "results" / "xform" / "cache_rie"; CLAIMS = C.SIM / "_xmix_claims"
FXS = {"R_fx": (0, ""), "R_fxb": (50000, ""), "R_fxc": (70000, "c")}
ARCHS = [("shallow", zoo.ARCH_DEFAULT["shallow"]), ("fbcnet", zoo.ARCH_DEFAULT["fbcnet"]), ("jmnet", {**zoo.ARCH_DEFAULT["jmnet"], "filter_size": 240}),
         ("jmnet", {**sm.ARCH, "cos_head": False, "factorized": False, "analytic": False})]
XFS = [("R_spec2d", "spec2d", s) for s in range(3)] + [("R_dgcnn", "dgcnn", s) for s in range(2)] + [("R_focal", None, s) for s in range(2)]
XCS = ["ts_ss", "icoh_ss"]


def fit_classical(v, Xr, M, tr):
    """xform.classical_one's fit on rie-aligned windows (C by grouped CV over training participants)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    name, ss = v.replace("_ss", ""), v.endswith("_ss"); Xr = Xr.astype(np.float64); y = M.y.values[tr]
    ctx = {"csp": xform.csp_filters(Xr, y)} if name == "fbcsp" else {}
    F_ = xform.chunked(lambda Z: xform.feat_classical(name, Z, ctx), Xr); mu0, sd0 = F_.mean(0), F_.std(0) + 1e-6; sess = M.sess.values[tr]
    if ss:
        for s_ in np.unique(sess):
            i = sess == s_; F_[i] = (F_[i] - F_[i].mean(0)) / (F_[i].std(0) + 1e-6)
    else: F_ = (F_ - mu0) / sd0
    grp = M.subject.values[tr]; best = (-1, None)
    for Cc in (1e-3, 1e-2, 1e-1, 1.0):
        sc = []
        for a_, b_ in GroupKFold(3).split(F_, y, grp):
            p = LogisticRegression(C=Cc, max_iter=3000, class_weight="balanced").fit(F_[a_], y[a_]).predict(F_[b_])
            sc.append(np.mean([(p[y[b_] == c] == c).mean() for c in np.unique(y[b_])]))
        if np.mean(sc) > best[0]: best = (np.mean(sc), Cc)
    clf = LogisticRegression(C=best[1], max_iter=3000, class_weight="balanced").fit(F_, y)
    return dict(name=name, ss=ss, ctx=ctx, mu0=mu0, sd0=sd0, clf=clf)


def build(k, rnd, data, device, log):
    """train (or load) every rie group of the job; returns nets, names, grp, kinds, mask, L0."""
    X, M, ch = data; tr, te, _ = C.round_sets(M, rnd); d = NC / f"k{k}_{rnd['round']}"; d.mkdir(parents=True, exist_ok=True)
    Xr, L0 = xobj.rie_train(X[tr], M.sess.values[tr], LAM); y = M.y.values[tr].astype(np.int64); sess = M.sess.values[tr]
    dom = pd.factorize(M.subject.values[tr])[0]; nets, names, grp, kinds = [], [], [], []
    for g, (off, fset) in FXS.items():
        f = d / f"{g}.pt"
        if g == "R_fx" and not f.exists():                                # the rie3 fx set already trained by xrie.py
            src = fx.CACHE / f"fxrie_rie3_proteus_k{k}_{rnd['round']}.pt"
            if src.exists(): torch.save(torch.load(src, map_location="cpu", weights_only=False), f)
        if not f.exists():
            t0 = time.time(); os.environ["FX_SET"] = fset
            ns = fx.train_members(Xr, y, dom, sess, ch, 11000 + 100 * k + off, device); os.environ["FX_SET"] = ""
            torch.save([(bb, ar, {kk: vv.cpu() for kk, vv in n.state_dict().items()}) for (bb, ar), n in zip(ARCHS, ns)], f)
            log(f"{g} k{k} {rnd['round']} trained in {time.time() - t0:.0f}s")
        nets += fx.load_cache(f, X, ch, device); names += [f"{g}:{i}:{a[0]}" for i, a in enumerate(ARCHS)]; grp += [g] * 4; kinds += [a[0] for a in ARCHS]
    pt_all = None
    for g, model, s in XFS:
        f = d / f"{g}_s{s}.pt"; cfg = {"model": model} if model else {"focal": 2.0}
        if not f.exists():
            if pt_all is None:
                Xe, _ = B.prepare_train(X[tr], sess, "ea"); pt_all = tech.teacher_probs("fx", k, rnd, X, ch, torch.as_tensor(Xe, device=device), device); torch.cuda.empty_cache()
            t0 = time.time(); seed = 17000 + 100 * k + 1000 * s + (500 if model is None else 0)
            net = tech.train(cfg, Xr, y, sess, pt_all, seed, device, ch); torch.save({kk: vv.cpu() for kk, vv in net.state_dict().items()}, f)
            log(f"{g}_s{s} k{k} {rnd['round']} trained in {time.time() - t0:.0f}s")
        if model: n = xform.DEEP[model](X.shape[1], X.shape[2])
        else: n = zoo.build("jmnet", dict(tech.ARCH), X.shape[1], X.shape[2], ch)
        n.load_state_dict(torch.load(f, map_location="cpu")); nets.append(n.to(device).eval())
        names.append(f"{g}:s{s}:{'xf' if model else 'jmnet'}"); grp.append(g); kinds.append("xf" if model else "jmnet")
    for v in XCS:
        f = d / f"R_{v}.pkl"
        if not f.exists(): f.write_bytes(pickle.dumps(fit_classical(v, Xr, M, tr)))
        nets.append(xform.ClassicalMember(f)); names.append(f"R_{v.split('_')[0]}:{v}:xc"); grp.append(f"R_{v.split('_')[0]}"); kinds.append("xc")
    mask = [kd in ("jmnet", "xf") for kd in kinds]
    return nets, names, grp, kinds, mask, L0


def dump(k, rnd, data, device, log):
    X, M, ch = data; tr, te, _ = C.round_sets(M, rnd); out = OUT / f"k{k}_{rnd['round']}.npz"
    if out.exists(): return
    claim = CLAIMS / f"k{k}_{rnd['round']}"
    try: claim.parent.mkdir(parents=True, exist_ok=True); claim.mkdir()
    except FileExistsError: return
    t0 = time.time(); nets, names, grp, kinds, mask, L0 = build(k, rnd, data, device, log)
    rec = xobj.RieStream(nets, L0, device, "dump", LAM); heads = {}
    for i, n in enumerate(rec.nets0):
        h = fx.head_of(n)
        if h is not None: heads[i] = (h.weight.detach().float().cpu().numpy(), h.bias.detach().float().cpu().numpy() if h.bias is not None else np.zeros(3, np.float32))
    T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"]); P, Fz = [], {i: [] for i in heads}
    for _, g in T.groupby("sess", sort=True):
        rec.reset_state()
        for r_ in g.row.values:
            P.append(rec.member_probs(torch.as_tensor(X[r_], device=device)))
            for i in heads: Fz[i].append(rec.feat[i]["f"].flatten().float().cpu().numpy().astype(np.float16))
    OUT.mkdir(parents=True, exist_ok=True)
    extra = {f"feat_{i}": np.stack(Fz[i]) for i in heads}; extra.update({f"W_{i}": heads[i][0] for i in heads}); extra.update({f"b_{i}": heads[i][1] for i in heads})
    np.savez(out.with_suffix(".tmp.npz"), probs=np.array(P, dtype=np.float32), rows=T.row.values, names=np.array(names), grp=np.array(grp), kinds=np.array(kinds),
             t3a_mask=np.array(mask), head_ids=np.array(sorted(heads)), U=np.array(rnd["U"]), L0=np.asarray(L0), **extra)
    out.with_suffix(".tmp.npz").replace(out); log(f"fdump_rie k{k} {rnd['round']}: {len(nets)} members, {len(heads)} heads in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", default="0"); a = ap.parse_args()
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID": raise SystemExit("set CUDA_DEVICE_ORDER=PCI_BUS_ID")
    data = B.load("proteus"); logf = open(dg.LOGS / f"xmix_w{a.worker}.log", "a")
    log = lambda m: (logf.write(time.strftime("%H:%M:%S ") + m + "\n"), logf.flush())
    for k in C.mode_seedsets("main"):
        for r in C.rounds("proteus", "main"):
            try: dump(k, r, data, "cuda", log)
            except Exception:
                import traceback; log(f"ERROR k{k} {r['round']}\n" + traceback.format_exc())
