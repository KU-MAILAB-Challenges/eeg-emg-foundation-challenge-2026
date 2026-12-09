"""Q4 + Q6 (2026-11-09): training objectives and alignment for the most common member, the JMNet240 KD student (tech.py
`ctrl` recipe: KD from the round's FX trio, session batches, base augmentation, 3,000 steps, seed 17000 + 100 k).
  ctrl    the recipe itself (re-run here so that its per-window probabilities are dumped like the variants)
  ls03    label smoothing 0.3 (calibration-friendly; T3A / v2a use the posteriors)
  focal2  focal loss gamma 2 on the CE part
  supcon  + 0.1 x supervised contrastive loss on the head-input features (same-class positives)
  cos     cosine (prototype) head, scale 16
  rie1/3  Riemannian (log-Euclidean) re-centering with shrinkage 0.1 / 0.3 of every window covariance, instead of EA:
          training = per-session log-Euclidean mean; test = causal running log-Euclidean mean with the training prior (n0 8)
rows results/sim/proteus/xo_<v>__{plain,t3a}; probabilities results/fx_probs/xo_<v>_proteus_k<k>_<round>.npz (n,1,2,3)
  python xobj.py --variants ctrl,ls03,focal2,supcon,cos,rie1,rie3 --worker w
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import bbcore as B, fx, tech, dg
C = B.C
CLAIMS = C.SIM / "_xobj_claims"; PROBS = B.ROOT / "results" / "fx_probs"
VARS = {"ctrl": {}, "ls03": {"ls": 0.3}, "focal2": {"focal": 2.0}, "supcon": {"supcon": 0.1}, "cos": {"arch": {"cos_head": True}},
        "rie1": {"_rie": 0.1}, "rie3": {"_rie": 0.3}}


def _fn(R, f):
    w, V = torch.linalg.eigh(R); w = w.clamp_min(1e-10 * w.max(-1, keepdim=True).values)
    return (V * f(w).unsqueeze(-2)) @ V.transpose(-1, -2)


def shrunk_logcov(X, lam):
    """log of the shrunk covariance of each window: (1 - lam) C + lam tr(C)/n I. X (..., C, T) torch float64."""
    Xc = X - X.mean(-1, keepdim=True); Cv = Xc @ Xc.transpose(-1, -2) / X.shape[-1]; n = Cv.shape[-1]
    tr = Cv.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    return _fn((1 - lam) * Cv + lam * tr / n * torch.eye(n, dtype=Cv.dtype, device=Cv.device), torch.log)


def rie_train(X, groups, lam):
    Xt = torch.as_tensor(X, dtype=torch.float64); L = shrunk_logcov(Xt, lam); out = torch.empty_like(Xt)
    for g in np.unique(groups):
        m = torch.as_tensor(groups == g); out[m] = _fn(_fn(L[m].mean(0), torch.exp), torch.rsqrt) @ Xt[m]
    return out.float().numpy(), L.mean(0)                                  # aligned windows, prior log-mean


class RieStream(fx.EnsStream):
    """fx.EnsStream with the causal EA replaced by a causal log-Euclidean (shrunk) mean."""
    def __init__(self, nets, L0, device, variant, lam, n0=8):
        self.L0, self.lam = torch.as_tensor(L0, dtype=torch.float64, device=device), lam
        super().__init__(nets, np.eye(L0.shape[0]), device, variant, n0=n0)

    def reset_state(self):
        super().reset_state(); self.lacc = self.L0 * self.n0

    def _align(self, x):
        self.lacc = self.lacc + shrunk_logcov(x.double()[None], self.lam)[0]; self.t += 1
        return (_fn(_fn(self.lacc / (self.n0 + self.t), torch.exp), torch.rsqrt).float() @ x)

    @torch.no_grad()
    def predict(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
            self.buf = (self.buf + [self._align(x)])[-self.chunk:]; xb = torch.stack(self.buf); ps = []
            for i in range(len(self.nets)):
                p = self._fwd(self.nets[i], xb).softmax(-1)
                if "t3a" in self.v and self.sup[i] is not None: p = self._t3a(i, p)
                ps.append(p)
            out.append(int(torch.stack(ps).mean(0).argmax()))
        return torch.as_tensor(out)

    @torch.no_grad()
    def member_probs(self, x):
        self.buf = (self.buf + [self._align(x)])[-self.chunk:]; xb = torch.stack(self.buf); out = []
        for i in range(len(self.nets)):
            p = self._fwd(self.nets[i], xb).softmax(-1); out.append(torch.stack([p, self._t3a(i, p) if self.sup[i] is not None else p]))
        return torch.stack(out).cpu().numpy()


class RieRec(RieStream):
    pass


def run(v, k, rnd, data, device, log):
    X, M, ch = data; tr, te, _ = C.round_sets(M, rnd); cfg = dict(VARS[v]); lam = cfg.pop("_rie", None)
    outs = {r: C.SIM / "proteus" / f"xo_{v}__{r}" / f"screen_k{k}" / rnd["round"] for r in ("plain", "t3a")}
    pf = PROBS / f"xo_{v}_proteus_k{k}_{rnd['round']}.npz"
    if pf.exists() and all((o / "summary.json").exists() for o in outs.values()): return
    claim = CLAIMS / f"{v}_k{k}_{rnd['round']}"
    try: claim.parent.mkdir(parents=True, exist_ok=True); claim.mkdir()
    except FileExistsError: return
    t0 = time.time(); Xe, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea")
    pt_all = tech.teacher_probs("fx", k, rnd, X, ch, torch.as_tensor(Xe, device=device), device); torch.cuda.empty_cache()   # teachers see EA input
    if lam is not None: Xa, L0 = rie_train(X[tr], M.sess.values[tr], lam)
    else: Xa = Xe
    net = tech.train(cfg, Xa, M.y.values[tr].astype(np.int64), M.sess.values[tr], pt_all, 17000 + 100 * k, device, ch)
    mk = (lambda rule: RieStream([net], L0, device, rule, lam)) if lam is not None else (lambda rule: fx.EnsStream([net], R0, device, rule))
    for r, out in outs.items():
        model = mk("avg_t3a" if r == "t3a" else "avg")
        class S:
            def load_model(self, meta): return model
        official, P, dt = C.evaluate(B.HERE, X, M, ch, te, device, solver=S)
        out.mkdir(parents=True, exist_ok=True)
        s = C.write_result(out, P, rnd, official, dict(dataset="proteus", recipe=out.parts[-3], tier="screen", seedset=int(k), n_train=int(len(tr)),
            n_test=int(len(te)), train_sec=round(time.time() - t0, 1), eval_sec=round(dt, 1), ms_per_window=round(1000 * dt / len(te), 1),
            external=dict(label=f"학습 목적/정렬: {v} ({r})", author="xobj", description=f"JMNet KD 학생 ctrl 레시피 + {v}; 추론 {r}")))
        log(f"xo_{v}__{r} k{k} {rnd['round']}: official {official:.4f} U {s['U_score']:.4f} L {s['L_score']}")
    T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"]); rec = mk("dump") if lam is not None else fx.RecStream([net], R0, device, "dump"); P = []
    for _, g in T.groupby("sess", sort=True):
        rec.reset_state()
        for r_ in g.row.values: P.append(rec.member_probs(torch.as_tensor(X[r_], device=device)))
    PROBS.mkdir(parents=True, exist_ok=True); np.savez_compressed(pf, probs=np.array(P, dtype=np.float32), rows=T.row.values)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--variants", default=",".join(VARS)); ap.add_argument("--worker", default="0"); a = ap.parse_args()
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID": raise SystemExit("set CUDA_DEVICE_ORDER=PCI_BUS_ID")
    data = B.load("proteus"); logf = open(dg.LOGS / f"xobj_w{a.worker}.log", "a")
    log = lambda m: (logf.write(time.strftime("%H:%M:%S ") + m + "\n"), logf.flush())
    for k in C.mode_seedsets("main"):
        for r in C.rounds("proteus", "main"):
            for v in a.variants.split(","):
                try: run(v, k, r, data, "cuda", log)
                except Exception:
                    import traceback; log(f"ERROR {v} k{k} {r['round']}\n" + traceback.format_exc())
