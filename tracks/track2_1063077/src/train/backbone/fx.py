"""Push for >= 70 % (user request 2026-10-17 15:10, until 23:30). Best ingredients combined, evaluated on the fixed
leaderboard rounds (main mode first on PROTEUS).
members (per round, trained once):
  T1 Shallow   FAM + MixStyle, 3,000 steps     T2 FBCNet  MixStyle, 3,000 steps     T3 JMNet(L=240) FAM, 3,000 steps
  S  JMNet(L=240) student: KD from T1-T3 + session batches + 3,000 steps
  (variant "x2": every member twice with different seeds)
inference variants (causal, label-free, per session; same weights):
  avg          average of member probabilities (each member: causal EA + AdaBN)
  avg_t3a      members with a linear head use T3A prototype probabilities (Shallow stays plain)
  avg_bal      avg, then class-balanced decision: Sinkhorn over the session's history of ensemble probabilities
               (uniform class marginal, as in the protocol) and the newest row's argmax
  avg_t3a_bal  both
  stu_t3a      the student alone with T3A (single-model reference)
results: results/sim/<ds>/fx[_x2]_<variant>/screen_k<k>/<round>/
  python fx.py worker --worker i --n-workers n [--stage main] [--x2] [--datasets proteus]
  python fx.py train --tag fxb --seed-off 50000 ...   extra member set, cached only
  python fx.py dump --tags fx,fxb ...                  member probabilities -> results/fx_probs/ (offline fusion)
"""
import argparse, copy, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import bbcore as B, zoo, dg, sm
C = B.C
VARIANTS = ["avg", "avg_t3a", "avg_bal", "avg_t3a_bal", "stu_t3a", "avg_pplf_bal", "avg_selt3a"]
if os.environ.get("FX_VARIANTS"): VARIANTS = os.environ["FX_VARIANTS"].split(",")
CACHE = B.ROOT / "results" / "fx_cache"           # trained members per job, so new inference variants need no retraining


def head_of(net):
    for name in ("linear", "final_layer"):
        h = getattr(net, name, None)
        if h is not None and hasattr(h, "weight") and h.weight.dim() == 2: return h
    return None


class EnsStream:
    def __init__(self, nets, R0, device, variant, n0=8, chunk=None, decay=None, t3a_mask=None, weights=None):
        self.t3a_mask = t3a_mask                                            # per member: apply T3A (None = all with a linear head)
        self.w = None if weights is None else torch.as_tensor(weights, dtype=torch.float32, device=device)   # member weights (None = equal)
        chunk = chunk or int(os.environ.get("FX_CHUNK", 16)); self.decay = decay or float(os.environ.get("FX_EA_DECAY", 1.0))
        self.nets0 = [n.to(device).eval() for n in nets]; self.dev, self.v, self.n0, self.chunk = device, variant, n0, chunk
        self.R0 = torch.as_tensor(R0, dtype=torch.float32, device=device); self.reset_state()

    def reset_state(self):
        self.acc, self.t, self.buf, self.hist, self.wsum = self.R0 * self.n0, 0, [], [], float(self.n0)
        self.nets, self.feat, self.sup = [], [], []
        for n0 in self.nets0:
            n = B.set_adabn(copy.deepcopy(n0), True); h = head_of(n); box = {}
            if h is not None: h.register_forward_hook(lambda m, i, o, box=box: box.__setitem__("f", i[0][-1].detach()))
            self.nets.append(n); self.feat.append(box)
            self.sup.append([[(-1.0, F.normalize(h.weight[c].detach().flatten(), dim=0))] for c in range(3)] if h is not None else None)
        self.zhist = [[] for _ in self.nets]; self.phist = [[] for _ in self.nets]

    def _fwd(self, n, xb):
        try: return n(xb)[-1]
        except ValueError:
            B.set_adabn(n, False); o = n(xb)[-1]; B.set_adabn(n, True); return o

    def _t3a(self, i, p):
        z = F.normalize(self.feat[i]["f"].flatten(), dim=0); yh = int(p.argmax()); ent = float(-(p * p.clamp_min(1e-12).log()).sum())
        s = self.sup[i][yh] + [(ent, z)]; s.sort(key=lambda e: e[0]); self.sup[i][yh] = s[:20]
        protos = torch.stack([F.normalize(torch.stack([v for _, v in self.sup[i][k]]).mean(0), dim=0) for k in range(3)])
        return torch.softmax(10 * protos @ z, -1)

    @torch.no_grad()
    def predict(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
            xc = x - x.mean(-1, keepdim=True); self.acc = self.acc + xc @ xc.T / x.shape[-1]; self.t += 1
            self.buf = (self.buf + [B._inv_sqrt(self.acc / (self.n0 + self.t)) @ x])[-self.chunk:]; xb = torch.stack(self.buf)
            ps = []
            members = range(len(self.nets)) if self.v != "stu_t3a" else [len(self.nets) - 1]
            for i in members:
                p = self._fwd(self.nets[i], xb).softmax(-1)
                if "t3a" in self.v and self.sup[i] is not None and (self.t3a_mask is None or self.t3a_mask[i]): p = self._t3a(i, p)
                if "pplf" in self.v and self.sup[i] is not None:      # balanced prototypes over the whole session history
                    z = F.normalize(self.feat[i]["f"].flatten(), dim=0); self.zhist[i].append(z); self.phist[i].append(p)
                    if len(self.zhist[i]) >= 9:
                        Z = torch.stack(self.zhist[i][-300:]); Q = torch.stack(self.phist[i][-300:]).clamp_min(1e-6)
                        for _ in range(5): Q = Q / Q.sum(0, keepdim=True); Q = Q / Q.sum(1, keepdim=True)
                        W0 = torch.stack([s_[0][1] for s_ in self.sup[i]])              # classifier-weight prototypes as prior
                        protos = F.normalize(Q.T @ Z + 3.0 * W0, dim=-1)
                        p = 0.5 * p + 0.5 * torch.softmax(10 * protos @ z, -1)
                ps.append(p)
            p = torch.stack(ps).mean(0) if self.w is None or len(ps) != len(self.w) else (torch.stack(ps) * self.w[:, None]).sum(0) / self.w.sum()
            self.hist.append(p)
            if self.v.endswith("bal") and len(self.hist) >= 9:
                Q = torch.stack(self.hist[-300:]).clamp_min(1e-6)
                for _ in range(5): Q = Q / Q.sum(0, keepdim=True); Q = Q / Q.sum(1, keepdim=True)
                p = Q[-1]
            out.append(int(p.argmax()))
        return torch.as_tensor(out)


class RecStream(EnsStream):
    """Records every member's causal probabilities (plain and T3A) per window, for offline fusion studies."""
    @torch.no_grad()
    def member_probs(self, x):
        xc = x - x.mean(-1, keepdim=True); self.t += 1                      # causal EA (decay < 1: exponential forgetting)
        self.acc = self.decay * self.acc + xc @ xc.T / x.shape[-1]; self.wsum = self.decay * self.wsum + 1.0
        self.buf = (self.buf + [B._inv_sqrt(self.acc / self.wsum) @ x])[-self.chunk:]; xb = torch.stack(self.buf); out = []
        shifts = [int(v) for v in os.environ.get("FX_TTA", "0").split(",")]       # test-time circular shifts (0 last)
        shifts = [v for v in shifts if v != 0] + [0]
        for i in range(len(self.nets)):
            p = torch.stack([self._fwd(self.nets[i], torch.roll(xb, v, -1)).softmax(-1) for v in shifts]).mean(0)
            out.append(torch.stack([p, self._t3a(i, p) if self.sup[i] is not None else p]))
        return torch.stack(out).cpu().numpy()                             # (members, 2, 3)


class SegNet(nn.Module):
    """A member that sees only samples [a, b) of the 4 s window (segment models; EA / AdaBN / T3A unchanged)."""
    def __init__(self, net, a, b):
        super().__init__()
        self.net, self.a, self.b = net, a, b
        for name in ("linear", "final_layer"):                          # expose the head for T3A (head_of)
            if hasattr(net, name): setattr(self, name, getattr(net, name))

    def forward(self, x):
        return self.net(x[..., self.a:self.b])


class ViewNet(nn.Module):
    """halfmask models (tech.py): the newest window as full / A-only / B-only inside one AdaBN batch, mixed 1 : 0.3 : 0.15."""
    W = (1.0, 0.3, 0.15)
    def __init__(self, net):
        super().__init__(); self.net = net; self.linear = net.linear

    def forward(self, x):
        if self.training: return self.net(x)
        last = x[-1:]; a = last.clone(); a[..., 240:] = 0; b = last.clone(); b[..., :240] = 0
        out = self.net(torch.cat([a, b, x]))
        p = sum(w * o.softmax(-1) for w, o in zip(self.W, (out[-1], out[0], out[1]))) / sum(self.W)
        return torch.cat([out[2:-1], p.clamp_min(1e-8).log()[None]])


SEGS = {"A": (0, 240), "B": (240, 480)}                                  # cue +1..+3 s (pre-feedback), +3..+5 s (feedback)


def load_cache(cf, X, ch, device):
    ck = torch.load(cf, map_location="cpu", weights_only=False); nets = []
    for e in ck:
        bb, arch, sd = e[:3]; seg = e[3] if len(e) > 3 else None; view = seg == "view"; seg = None if view else seg
        n = zoo.build(bb, arch, X.shape[1], (seg[1] - seg[0]) if seg else X.shape[2], ch); n.load_state_dict(sd)
        nets.append((SegNet(n, *seg) if seg else ViewNet(n) if view else n).to(device).eval())
    return nets


def train_seg(ds, k, rnd, data, device, log, tag, seed_off):
    """Segment members: for A (pre-feedback) and B (feedback): Shallow FAM+MS, FBCNet MS, JMNet240 FAM (pool1 = 4), 3k steps."""
    X, M, ch = data[ds]; tr, te, _ = C.round_sets(M, rnd); cf = CACHE / f"{tag}_{ds}_k{k}_{rnd['round']}.pt"
    if cf.exists(): return
    try: (CACHE / "claims").mkdir(parents=True, exist_ok=True); (CACHE / "claims" / cf.stem).mkdir()
    except FileExistsError: return
    Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); dom = pd.factorize(M.subject.values[tr])[0]; t0 = time.time()
    y = M.y.values[tr].astype(np.int64); st = int(os.environ.get("FX_STEPS", 3000)); seed = 11000 + 100 * k + seed_off; out = []
    segs = SEGS
    if os.environ.get("FX_SEGS"):                                        # e.g. "C:0:360,D:120:480"
        segs = {s_.split(":")[0]: (int(s_.split(":")[1]), int(s_.split(":")[2])) for s_ in os.environ["FX_SEGS"].split(",")}
    for si, (sname, (a, b)) in enumerate(segs.items()):
        Xs = np.ascontiguousarray(Xa[..., a:b]); jm_arch = {**zoo.ARCH_DEFAULT["jmnet"], "filter_size": 240, "pool1": max(2, round(8 * (b - a) / 480))}
        for j, (bb, meth, ar) in enumerate([("shallow", "fam_ms", zoo.ARCH_DEFAULT["shallow"]), ("fbcnet", "mixstyle", zoo.ARCH_DEFAULT["fbcnet"]),
                                            ("jmnet", "fam", jm_arch)]):
            n = dg.train(bb, meth, Xs, y, dom, seed + 10 * si + j + 1, device, ch=ch, steps=st, arch=ar if bb == "jmnet" else None)
            out.append((bb, ar, {kk: vv.cpu() for kk, vv in n.state_dict().items()}, (a, b)))
    CACHE.mkdir(parents=True, exist_ok=True); torch.save(out, cf)
    log(f"trained {tag} {ds} k{k} {rnd['round']} in {time.time() - t0:.0f}s")


def dump(ds, k, rnd, data, device, log, tags):
    """Per-window member probabilities for every cached member set of this job -> results/fx_probs/<ds>_k<k>_<round>.npz"""
    X, M, ch = data[ds]; tr, te, _ = C.round_sets(M, rnd); out = B.ROOT / "results" / "fx_probs" / f"{'+'.join(tags)}_{ds}_k{k}_{rnd['round']}.npz"
    sfx = os.environ.get("FX_DUMP_SUFFIX", "")                         # e.g. "-d95": fx-d95_proteus_k0_p1.npz
    if sfx: out = out.with_name(out.name.replace(f"_{ds}_", f"{sfx}_{ds}_", 1))
    if out.exists(): return
    cfs = [CACHE / f"{t}_{ds}_k{k}_{rnd['round']}.pt" for t in tags]
    if not all(c.exists() for c in cfs): return
    _, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); nets = sum([load_cache(c, X, ch, device) for c in cfs], [])
    T = M.iloc[te].assign(row=te).sort_values(["sess", "run", "start"]); model = RecStream(nets, R0, device, "dump"); P = []
    for s, g in T.groupby("sess", sort=True):
        model.reset_state()
        for r in g.row.values: P.append(model.member_probs(torch.as_tensor(X[r], device=device)))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, probs=np.array(P, dtype=np.float32), rows=T.row.values, tags=np.array(tags), U=np.array(rnd["U"]))
    log(f"dump {ds} k{k} {rnd['round']}: {np.array(P).shape}")


def train_members(Xa, y, dom, sess, ch, seed, device, x2=False):
    reps = 2 if x2 else 1; teachers, members = [], []; st = int(os.environ.get("FX_STEPS", 3000))
    for r in range(reps):
        rec = {"c": ("mixstyle", "fam_ms", "mixstyle"), "d": ("fam", "fam", "fam_ms")}.get(os.environ.get("FX_SET", ""), ("fam_ms", "mixstyle", "fam"))   # sets c, d: other DG recipes
        ts = [dg.train("shallow", rec[0], Xa, y, dom, seed + 10 * r + 1, device, ch=ch, steps=st),
              dg.train("fbcnet", rec[1], Xa, y, dom, seed + 10 * r + 2, device, ch=ch, steps=st),
              dg.train("jmnet", rec[2], Xa, y, dom, seed + 10 * r + 3, device, ch=ch, steps=st, arch=dict(filter_size=240))]
        teachers += ts
    for r in range(reps):
        stu = sm.sm_train("kd+sb+3k", Xa, y, dom, sess, seed + 10 * r + 4, device, ch, teacher=[t.eval() for t in teachers[3 * r:3 * r + 3]])
        members.append(stu)
    return teachers + members                                        # student(s) last


def train_only(ds, k, rnd, data, device, log, tag, seed_off):
    """Extra member set with other seeds, cached only (no leaderboard rows): results/fx_cache/<tag>_<ds>_k<k>_<round>.pt"""
    X, M, ch = data[ds]; tr, te, _ = C.round_sets(M, rnd); cf = CACHE / f"{tag}_{ds}_k{k}_{rnd['round']}.pt"
    if cf.exists(): return
    try: (CACHE / "claims").mkdir(parents=True, exist_ok=True); (CACHE / "claims" / cf.stem).mkdir()     # one trainer per job
    except FileExistsError: return
    Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); dom = pd.factorize(M.subject.values[tr])[0]; t0 = time.time()
    nets = train_members(Xa, M.y.values[tr].astype(np.int64), dom, M.sess.values[tr], ch, 11000 + 100 * k + seed_off, device)
    archs = [("shallow", zoo.ARCH_DEFAULT["shallow"]), ("fbcnet", zoo.ARCH_DEFAULT["fbcnet"]), ("jmnet", {**zoo.ARCH_DEFAULT["jmnet"], "filter_size": 240}),
             ("jmnet", {**sm.ARCH, "cos_head": False, "factorized": False, "analytic": False})]
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save([(bb, ar, {kk: vv.cpu() for kk, vv in n.state_dict().items()}) for (bb, ar), n in zip(archs, nets)], cf)
    log(f"trained {tag} {ds} k{k} {rnd['round']} in {time.time() - t0:.0f}s")


def student_only(ds, k, rnd, data, device, log, tag, seed_off, teacher_tags):
    """One KD student (kd+sb+3k) taught by the teachers (non-student members) of all `teacher_tags` caches."""
    X, M, ch = data[ds]; tr, te, _ = C.round_sets(M, rnd); cf = CACHE / f"{tag}_{ds}_k{k}_{rnd['round']}.pt"
    cfs = [CACHE / f"{t}_{ds}_k{k}_{rnd['round']}.pt" for t in teacher_tags]
    if cf.exists() or not all(c.exists() for c in cfs): return
    try: (CACHE / "claims").mkdir(parents=True, exist_ok=True); (CACHE / "claims" / cf.stem).mkdir()
    except FileExistsError: return
    teachers = [n for c in cfs for i, n in enumerate(load_cache(c, X, ch, device)) if i % 4 != 3]
    Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); dom = pd.factorize(M.subject.values[tr])[0]; t0 = time.time()
    stu = sm.sm_train("kd+sb+3k", Xa, M.y.values[tr].astype(np.int64), dom, M.sess.values[tr], 11000 + 100 * k + seed_off + 4, device, ch, teacher=teachers)
    torch.save([("jmnet", {**sm.ARCH, "cos_head": False, "factorized": False, "analytic": False}, {kk: vv.cpu() for kk, vv in stu.state_dict().items()})], cf)
    log(f"trained {tag} {ds} k{k} {rnd['round']} ({len(teachers)} teachers) in {time.time() - t0:.0f}s")


def priv_student(ds, k, rnd, data, device, log, tag, seed_off, teacher_tags, seg=(0, 240)):
    """Privileged-information distillation (LUPI / generalized distillation, Lopez-Paz et al. 2016): teachers see the full
    4 s window (incl. the feedback period), the JMNet240 student sees only `seg` (default A = pre-feedback cue +1..+3 s).
    Teacher targets = mean softmax(T = 2) of the non-student members of `teacher_tags` on the clean full window.
    Loss = 0.5 CE (LS 0.1, class-weighted) + 0.5 * 4 * KL; session mini-batches, `base` augmentation on the crop, 3k steps."""
    X, M, ch = data[ds]; tr, te, _ = C.round_sets(M, rnd); cf = CACHE / f"{tag}_{ds}_k{k}_{rnd['round']}.pt"
    cfs = [CACHE / f"{t}_{ds}_k{k}_{rnd['round']}.pt" for t in teacher_tags]
    if cf.exists() or not all(c.exists() for c in cfs): return
    try: (CACHE / "claims").mkdir(parents=True, exist_ok=True); (CACHE / "claims" / cf.stem).mkdir()
    except FileExistsError: return
    Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); t0 = time.time(); y = M.y.values[tr].astype(np.int64)
    teachers = [n for c in cfs for i, n in enumerate(load_cache(c, X, ch, device)) if i % 4 != 3]
    Xt = torch.as_tensor(Xa, device=device); yt = torch.as_tensor(y, device=device)
    with torch.no_grad():
        pt_all = torch.cat([torch.stack([tn(Xt[i:i + 256]).div(2.0).softmax(-1) for tn in teachers]).mean(0) for i in range(0, len(Xt), 256)])
    del teachers; torch.cuda.empty_cache()
    seed = 11000 + 100 * k + seed_off; torch.manual_seed(seed); np.random.seed(seed); a, b = seg
    arch = {**sm.ARCH, "cos_head": False, "factorized": False, "analytic": False, "pool1": max(2, round(8 * (b - a) / 480))}
    net = zoo.build("jmnet", arch, X.shape[1], b - a, ch).to(device); steps = int(os.environ.get("FX_STEPS", 3000))
    cnt = torch.bincount(yt, minlength=3).float(); wcls = cnt.sum() / (3 * cnt.clamp(min=1))
    freq = [p for n, p in net.named_parameters() if n.endswith("a_")]; rest = [p for n, p in net.named_parameters() if not n.endswith("a_")]
    opt = torch.optim.AdamW([dict(params=rest), dict(params=freq, weight_decay=0.0)], lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    gen = torch.Generator(device=device).manual_seed(seed); cg = torch.Generator().manual_seed(seed); sess = M.sess.values[tr]
    sess_ids = [torch.as_tensor(np.flatnonzero(sess == s_), device=device) for s_ in np.unique(sess)]
    for step in range(steps):
        ix = sess_ids[int(torch.randint(0, len(sess_ids), (1,), generator=cg))]
        bi = ix[torch.randint(0, len(ix), (min(64, len(ix)),), generator=cg).to(device)]
        xb = C.augment(Xt[bi, :, a:b].contiguous(), gen); net.train(); opt.zero_grad(set_to_none=True); logits = net(xb)
        loss = 0.5 * F.cross_entropy(logits, yt[bi], weight=wcls, label_smoothing=0.1) + \
               0.5 * 4.0 * F.kl_div(F.log_softmax(logits / 2.0, -1), pt_all[bi], reduction="batchmean")
        loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    torch.save([("jmnet", arch, {kk: vv.cpu() for kk, vv in net.state_dict().items()}, (a, b))], cf)
    log(f"trained {tag} {ds} k{k} {rnd['round']} seg {seg} in {time.time() - t0:.0f}s")


def run(ds, k, rnd, data, device, log, x2):
    X, M, ch = data[ds]; tr, te, _ = C.round_sets(M, rnd); pre = "fx_x2" if x2 else "fx"
    outs = {v: C.SIM / ds / f"{pre}_{v}" / f"screen_k{k}" / rnd["round"] for v in VARIANTS}
    if all((o / "summary.json").exists() for o in outs.values()): return
    Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); dom = pd.factorize(M.subject.values[tr])[0]
    t0 = time.time(); cf = CACHE / f"{pre}_{ds}_k{k}_{rnd['round']}.pt"
    if cf.exists():
        ck = torch.load(cf, map_location="cpu", weights_only=False); nets = []
        for bb, arch, sd in ck:
            n = zoo.build(bb, arch, X.shape[1], X.shape[2], ch); n.load_state_dict(sd); nets.append(n.to(device).eval())
    else:
        nets = train_members(Xa, M.y.values[tr].astype(np.int64), dom, M.sess.values[tr], ch, 11000 + 100 * k, device, x2)
        archs = [("shallow", zoo.ARCH_DEFAULT["shallow"]), ("fbcnet", zoo.ARCH_DEFAULT["fbcnet"]), ("jmnet", {**zoo.ARCH_DEFAULT["jmnet"], "filter_size": 240})] * (2 if x2 else 1) \
                + [("jmnet", {**sm.ARCH, "cos_head": False, "factorized": False, "analytic": False})] * (2 if x2 else 1)
        CACHE.mkdir(parents=True, exist_ok=True)
        torch.save([(bb, ar, {kk: vv.cpu() for kk, vv in n.state_dict().items()}) for (bb, ar), n in zip(archs, nets)], cf)
    for v, out in outs.items():
        if (out / "summary.json").exists(): continue
        nets_v = nets if v != "stu_t3a" else nets[-1:]
        mask = [i % 4 >= 2 for i in range(len(nets_v))] if v == "avg_selt3a" and not x2 else None    # T3A on JMNet240 + student only
        model = EnsStream(nets_v, R0, device, v.replace("selt3a", "t3a"), t3a_mask=mask)
        class S:
            def load_model(self, meta): return model
        official, P, dt = C.evaluate(B.HERE, X, M, ch, te, device, solver=S)
        out.mkdir(parents=True, exist_ok=True)
        s = C.write_result(out, P, rnd, official, dict(dataset=ds, recipe=out.parts[-3], tier="screen", seedset=int(k), n_train=int(len(tr)),
            n_test=int(len(te)), train_sec=round(time.time() - t0, 1), eval_sec=round(dt, 1), ms_per_window=round(1000 * dt / len(te), 1),
            external=dict(label=f"FX{' x2' if x2 else ''}: {v}", author="fx",
                          description=f"70% 도전: Shallow(FAM+MS)+FBCNet(MS)+JMNet240(FAM) 3k + KD student{' (x2 seeds)' if x2 else ''}; 추론 {v}")))
        log(f"{ds} {pre}_{v} k{k} {rnd['round']}: official {official:.4f} U {s['U_score']:.4f} L {s['L_score']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--worker", type=int, default=0); ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--stage", default="main"); ap.add_argument("--x2", action="store_true"); ap.add_argument("--datasets", default="proteus")
    ap.add_argument("--tag", default="fxb"); ap.add_argument("--seed-off", type=int, default=50000); ap.add_argument("--tags", default="fx,fxb")
    a = ap.parse_args()
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID": raise SystemExit("set CUDA_DEVICE_ORDER=PCI_BUS_ID")
    data = {ds: B.load(ds) for ds in a.datasets.split(",")}
    jobs = [(ds, k, r) for k in C.mode_seedsets(a.stage) for ds in a.datasets.split(",") for r in C.rounds(ds, a.stage)]
    logf = open(dg.LOGS / f"fx_{a.cmd}_w{a.worker}{'_x2' if a.x2 else ''}.log", "a")
    log = lambda m: (logf.write(time.strftime("%H:%M:%S ") + m + "\n"), logf.flush())
    for i, j in enumerate(jobs):
        if i % a.n_workers == a.worker:
            try:
                if a.cmd == "worker": run(*j, data, "cuda", log, a.x2)
                elif a.cmd == "train": train_only(*j, data, "cuda", log, a.tag, a.seed_off)
                elif a.cmd == "dump": dump(*j, data, "cuda", log, a.tags.split(","))
                elif a.cmd == "pstudent":
                    sg = tuple(int(v) for v in (os.environ.get("FX_PSEG") or "0:240").split(":"))
                    priv_student(*j, data, "cuda", log, a.tag, a.seed_off, a.tags.split(","), sg)
                elif a.cmd == "seg": train_seg(*j, data, "cuda", log, a.tag, a.seed_off)
                elif a.cmd == "student": student_only(*j, data, "cuda", log, a.tag, a.seed_off, a.tags.split(","))
            except Exception:
                import traceback; log("ERROR " + str(j) + "\n" + traceback.format_exc())
