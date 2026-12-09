"""Single-model technique campaign (user request 2026-10-18: improvements from the model / training technique itself,
not only from ensembling). Base = the FX student: JMNet240, KD (T = 2, 0.5 CE + 0.5 KL) from cached teachers,
session mini-batches, `base` augmentation, AdamW 1e-3, OneCycle, LS 0.1, 3,000 steps; evaluation = official streaming
(causal EA + AdaBN), inference rules `plain` and `t3a`. Teacher soft labels are computed once per job on the clean
training windows (results/fx_cache, so no teacher is retrained).
variants (TECHS):
  ctrl      the base itself (paired control for every variant)
  halfmask  train: each window has its pre-feedback half (A) or feedback half (B) zeroed with p = 0.25 each;
            test: one model, three views (full, A only, B only) in one AdaBN batch, probabilities mixed 1 : 0.3 : 0.15
  kdA       teachers = FX trio + pre-feedback segment members (fxseg A), group weights 1 : 0.3
  kdbig     teacher = the best ensemble (fxsegw: 34 members, group weights full 1, A 0.3, B 0.15, A-student 0.15)
  mixup     input mixup inside the session batch (Beta(0.4, 0.4)), mixed CE and mixed teacher targets
  6k        6,000 steps
  wide      JMNet C1 = 64, C2 = 128
rows: results/sim/proteus/tc_<variant>__<rule>/screen_k<k>/<round>/
  python tech.py worker --variants a,b [--stage fast|main]      (shared claim queue results/sim/_tc_claims)
"""
import argparse, copy, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import bbcore as B, zoo, dg, sm, fx
C = B.C
ARCH = {**sm.ARCH, "cos_head": False, "factorized": False, "analytic": False}
TECHS = {"ctrl": {}, "halfmask": dict(halfmask=True), "kdA": dict(teachers="fx+A"), "kdbig": dict(teachers="best"),
         "dsu": dict(dsu=True), "randconv": dict(randconv=True), "moe": dict(moe=True), "soup": dict(soup=4), "tsm": dict(model="tsm"),
         "realcrop": dict(realcrop=0.5), "realcrop25": dict(realcrop=0.25),     # real time-shift crops from the training extra data
         "restaux": dict(restaux=0.3),                                            # rest-vs-task auxiliary head on the training sessions' rest runs
         "mixup": dict(mixup=0.4), "6k": dict(steps=6000), "wide": dict(arch=dict(C1=64, C2=128)), "wide2": dict(arch=dict(C1=96, C2=192)),
         "halfmask+kdA": dict(halfmask=True, teachers="fx+A")}
RULES = ["plain", "t3a"]
CLAIMS = C.SIM / "_tc_claims"
VIEW_W = (1.0, 0.3, 0.15)                                             # full, A only, B only


class ViewNet(nn.Module):
    """Test-time views inside ONE model: the newest window as full / A-only / B-only, appended to the AdaBN batch."""
    def __init__(self, net):
        super().__init__(); self.net = net; self.linear = net.linear

    def forward(self, x):
        if self.training: return self.net(x)
        last = x[-1:]; a = last.clone(); a[..., 240:] = 0; b = last.clone(); b[..., :240] = 0
        out = self.net(torch.cat([a, b, x]))                          # full newest window last -> T3A hook sees its features
        p = sum(w * o.softmax(-1) for w, o in zip(VIEW_W, (out[-1], out[0], out[1]))) / sum(VIEW_W)
        return torch.cat([out[2:-1], p.clamp_min(1e-8).log()[None]])


def teacher_probs(kind, k, rnd, X, ch, Xt, device, ds="proteus"):
    tag = lambda t: fx.CACHE / f"{t}_{ds}_k{k}_{rnd['round']}.pt"
    groups = []                                                        # (weight, [nets])
    if kind in ("fx", "fx+A"): groups.append((1.0, fx.load_cache(tag("fx"), X, ch, device)[:3]))
    if kind == "fx+A": groups.append((0.3, fx.load_cache(tag("fxseg"), X, ch, device)[:3]))
    if kind == "best":
        full = sum([fx.load_cache(tag(t), X, ch, device) for t in ("fx", "fxb", "fxc", "fxd", "fxe", "fxs")], [])
        sg = fx.load_cache(tag("fxseg"), X, ch, device) + fx.load_cache(tag("fxseg2"), X, ch, device)
        groups += [(1.0, full), (0.3, [n for n in sg if n.a == 0]), (0.15, [n for n in sg if n.a == 240]),
                   (0.15, fx.load_cache(tag("fxpA"), X, ch, device))]
    with torch.no_grad():
        out = 0
        for w, nets in groups:
            g = torch.cat([torch.stack([n(Xt[i:i + 256]).div(2.0).softmax(-1) for n in nets]).mean(0) for i in range(0, len(Xt), 256)])
            out = out + w * g
    return out / sum(w for w, _ in groups)


# ---------------- 2026-10-18 literature-based methods (see docs/PUSH75.md) ----------------
def dsu_hook(mod, inp, out):
    """DSU (Li et al., ICLR 2022): feature statistics as uncertain Gaussians -> resample per-instance mean / std."""
    if not mod.training or float(torch.rand(1)) > 0.5: return out
    mu = out.mean((2, 3), keepdim=True); sig = (out.var((2, 3), keepdim=True) + 1e-6).sqrt()
    smu = (mu.var(0, keepdim=True) + 1e-6).sqrt(); ssig = (sig.var(0, keepdim=True) + 1e-6).sqrt()
    return (out - mu) / sig * (sig + torch.randn_like(sig) * ssig) + (mu + torch.randn_like(mu) * smu)


def randconv(x, gen):
    """RandConv (Xu et al., ICLR 2021) for EEG: random temporal kernel (shared by channels) + random spatial mixing,
    rescaled to the input std and mixed with the input (alpha ~ U(0, 1)); applied to half of the batches."""
    if float(torch.rand(1, generator=gen, device=x.device)) > 0.5: return x
    B_, C_, T_ = x.shape; k = int([1, 3, 5, 7, 9, 11, 15][int(torch.randint(0, 7, (1,), generator=gen, device=x.device))])
    w = torch.randn(1, 1, k, generator=gen, device=x.device) / k ** 0.5
    y = F.conv1d(x.reshape(B_ * C_, 1, T_), w, padding=k // 2).reshape(B_, C_, T_)
    S = torch.eye(C_, device=x.device) + 0.15 * torch.randn(C_, C_, generator=gen, device=x.device) / C_ ** 0.5
    y = torch.einsum("cd,bdt->bct", S, y); y = y * (x.std((1, 2), keepdim=True) / y.std((1, 2), keepdim=True).clamp_min(1e-6))
    a = torch.rand(B_, 1, 1, generator=gen, device=x.device); return a * x + (1 - a) * y


class MoEHead(nn.Module):
    """Mixture-of-experts classifier (cosine router, dense softmax gating; after GMoE, ICLR 2023): different experts
    can hold different task->signal mappings (participants with atypical mappings)."""
    def __init__(self, d, n_exp=4, tau=0.1):
        super().__init__()
        self.experts = nn.ModuleList(nn.Linear(d, 3) for _ in range(n_exp)); self.router = nn.Parameter(torch.randn(n_exp, d) * 0.02); self.tau = tau

    def forward(self, f):
        g = torch.softmax(F.normalize(f, dim=-1) @ F.normalize(self.router, dim=-1).T / self.tau, -1)
        return sum(g[:, i:i + 1] * e(f) for i, e in enumerate(self.experts))


class TSMNet(nn.Module):
    """TSMNet-lite (after Kobler et al., NeurIPS 2022): learned temporal filter bank -> per-band spatial projection
    (41 -> d) -> covariance (SPD) -> log map -> session-specific re-centering and re-scaling in the log-Euclidean
    tangent space using the statistics of the current batch (training: one session per batch; test: the stream
    buffer, i.e. causal, as AdaBN) -> upper triangle -> linear. Log-Euclidean mean instead of the Riemannian one."""
    def __init__(self, n_ch, n_t, n_bands=6, d=16, k=33):
        super().__init__()
        self.temp = nn.Conv2d(1, n_bands, (1, k), padding=(0, k // 2), bias=False)
        self.spat = nn.Parameter(torch.randn(n_bands, d, n_ch) / n_ch ** 0.5)
        iu = torch.triu_indices(d, d); self.register_buffer("iu0", iu[0]); self.register_buffer("iu1", iu[1])
        self.scale = nn.Parameter(torch.ones(1)); self.drop = nn.Dropout(0.3); self.linear = nn.Linear(n_bands * d * (d + 1) // 2, 3); self.d = d

    def features(self, x):
        z = self.temp(x.unsqueeze(1))                                       # (B, F, C, T)
        y = torch.einsum("fdc,bfct->bfdt", self.spat, z)
        cov = y @ y.transpose(-1, -2) / y.shape[-1] + 1e-4 * torch.eye(self.d, device=x.device)
        w, V = torch.linalg.eigh(cov.float()); L = (V * torch.log(w.clamp_min(1e-6)).unsqueeze(-2)) @ V.transpose(-1, -2)
        L = L - L.mean(0, keepdim=True)                                     # session re-centering (batch = one session / stream buffer)
        L = L / (L.pow(2).sum((-1, -2), keepdim=True).mean(0, keepdim=True).sqrt() + 1e-6) * self.scale   # session re-scaling
        off = torch.where(self.iu0 == self.iu1, 1.0, 2 ** 0.5)
        return (L[..., self.iu0, self.iu1] * off).flatten(1)

    def forward(self, x):
        return self.linear(self.drop(self.features(x)))


NETS = {"tsm": TSMNet}                                                # model registry (xform.py adds input-transform nets)


def train(cfg, Xa, y, sess, pt_all, seed, device, ch):
    steps = cfg.get("steps", int(os.environ.get("TC_STEPS", 3000))); torch.manual_seed(seed); np.random.seed(seed)
    n_main = len(Xa)
    net = (NETS[cfg["model"]](Xa.shape[1], Xa.shape[2]) if cfg.get("model") in NETS else zoo.build("jmnet", {**ARCH, **cfg.get("arch", {})}, Xa.shape[1], Xa.shape[2], ch)).to(device)
    if cfg.get("moe"): net.linear = MoEHead(net.linear.in_features).to(device)
    if cfg.get("dsu"):
        for m_ in net.modules():
            if isinstance(m_, zoo.ConvBlock): m_.Conv_0.register_forward_hook(dsu_hook)
    if cfg.get("_init_state") is not None: net.load_state_dict(cfg["_init_state"])
    Xt, yt = torch.as_tensor(Xa, device=device), torch.as_tensor(y, device=device)
    Xx = torch.as_tensor(cfg["_Xext"], device=device) if cfg.get("_Xext") is not None else None; pad_n = cfg.get("_pad", 0)
    Xr = torch.as_tensor(cfg["_Xrest"], device=device) if cfg.get("_Xrest") is not None else None
    rhead = nn.Linear(net.linear.in_features, 2).to(device) if Xr is not None else None
    cnt = torch.bincount(yt, minlength=3).float(); wcls = cnt.sum() / (3 * cnt.clamp(min=1))
    ext = []
    aux = nn.ModuleList(nn.Linear(net.linear.in_features, e["n_cls"]) for e in ext).to(device)
    pe = np.sqrt([e["n"] for e in ext]); pe = pe / pe.sum() if len(ext) else pe; rng = np.random.default_rng(seed)
    freq = [p for n, p in net.named_parameters() if n.endswith("a_")]; rest = [p for n, p in net.named_parameters() if not n.endswith("a_")]
    head = [p for n, p in net.named_parameters() if n.startswith("linear.")] + list(aux.parameters()) + (list(rhead.parameters()) if rhead is not None else [])
    rest = [p for p in rest if all(p is not h for h in head)]
    lr_enc = cfg.get("lr_enc", cfg.get("_max_lr", 1e-3))                # lower encoder lr for pretrained inits / soup continuations
    opt = torch.optim.AdamW([dict(params=rest, lr=lr_enc), dict(params=freq, weight_decay=0.0, lr=lr_enc), dict(params=head, lr=1e-3)], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr_enc, lr_enc, cfg.get("_max_lr", 1e-3)], total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    gen = torch.Generator(device=device).manual_seed(seed); cg = torch.Generator().manual_seed(seed)
    sess_ids = [torch.as_tensor(np.flatnonzero(sess == s_), device=device) for s_ in np.unique(sess)]
    is_extra = [bool(ix_[0] >= n_main) for ix_ in sess_ids]; main_ids = [i for i, e in enumerate(is_extra) if not e]; ext_ids = [i for i, e in enumerate(is_extra) if e]
    for step in range(steps):
        pool = ext_ids if ext_ids and float(torch.rand(1, generator=cg)) < cfg.get("extra_p", 0.3) else main_ids
        ix = sess_ids[pool[int(torch.randint(0, len(pool), (1,), generator=cg))]]
        bi = ix[torch.randint(0, len(ix), (min(64, len(ix)),), generator=cg).to(device)]
        if Xx is not None and bool((bi < len(Xx)).all()):                 # real time-shift crop
            off = torch.randint(0, 2 * pad_n + 1, (len(bi),), generator=gen, device=device)
            idx = (off[:, None] + torch.arange(Xt.shape[-1], device=device)[None, :])[:, None, :].expand(-1, Xt.shape[1], -1)
            x0 = torch.gather(Xx[bi], 2, idx)
        else: x0 = Xt[bi]
        xb = C.augment(x0, gen); yb = F.one_hot(yt[bi], 3).float(); pt = pt_all[bi]
        if cfg.get("randconv"): xb = randconv(xb, gen)
        if cfg.get("halfmask"):
            u = torch.rand(len(xb), device=device, generator=gen)
            xb = xb.clone(); xb[u < 0.25, :, 240:] = 0; xb[(u >= 0.25) & (u < 0.5), :, :240] = 0
        if cfg.get("mixup"):
            lam = float(np.random.beta(cfg["mixup"], cfg["mixup"])); perm = torch.randperm(len(xb), generator=cg).to(device)
            xb = lam * xb + (1 - lam) * xb[perm]; yb = lam * yb + (1 - lam) * yb[perm]; pt = lam * pt + (1 - lam) * pt[perm]
        net.train(); opt.zero_grad(set_to_none=True)
        if rhead is not None:                                             # rest-vs-task auxiliary loss (shared features)
            f_ = net.features(xb); logits = net.linear(f_)
            xr = C.augment(Xr[torch.randint(0, len(Xr), (32,), generator=gen, device=device)], gen)
            fz = torch.cat([f_, net.features(xr)]); tz = torch.cat([torch.zeros(len(f_)), torch.ones(32)]).long().to(device)
            raux = F.cross_entropy(rhead(fz), tz)
        elif cfg.get("supcon"): f_ = net.features(xb); logits = net.linear(f_); raux = None
        else: logits = net(xb); raux = None
        ls_ = cfg.get("ls", 0.1); ys = yb * (1 - ls_) + ls_ / 3           # label smoothing (default 0.1), class-weighted
        ce = -(ys * F.log_softmax(logits, -1)).sum(-1) * (yb @ wcls)
        if cfg.get("focal"):                                              # focal loss (Lin et al. 2017): (1 - p_true)^gamma
            ce = ce * (1 - (F.softmax(logits, -1) * yb).sum(-1)).clamp_min(0).pow(cfg["focal"]).detach()
        loss = 0.5 * ce.mean() + 0.5 * 4.0 * F.kl_div(F.log_softmax(logits / 2.0, -1), pt, reduction="batchmean")
        if cfg.get("supcon"):                                             # supervised contrastive (Khosla et al. 2020), same-class positives
            z_ = F.normalize(f_, dim=-1); sim = z_ @ z_.T / 0.1; lab = yb.argmax(-1); eye = torch.eye(len(z_), device=z_.device, dtype=torch.bool)
            pos = (lab[:, None] == lab[None, :]) & ~eye; logp = sim.masked_fill(eye, -1e9).log_softmax(-1)
            loss = loss + cfg["supcon"] * (-(logp * pos).sum(-1) / pos.sum(-1).clamp_min(1)).mean()
        if raux is not None: loss = loss + cfg["restaux"] * raux
        loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    return net.eval()


def cfg_of(v):
    """A variant name is either a TECHS key or a '+'-combination of keys (dicts merged, 'arch' merged too)."""
    if v in TECHS: return TECHS[v]
    cfg = {}
    for t in v.split("+"):
        for kk, vv in TECHS[t].items(): cfg[kk] = {**cfg.get(kk, {}), **vv} if isinstance(vv, dict) else vv
    return cfg


def train_soup(cfg, Xa, y, sess, pt_all, seed, device, ch):
    """Model soup / DiWA (Wortsman et al. ICML 2022; Rame et al. NeurIPS 2022): one shared run for half the steps, then
    n independent continuations (other seeds, max lr 5e-4) from that point; returns (weight average, continuations).
    BatchNorm running statistics are averaged as well (AdaBN re-estimates them per stream anyway)."""
    n = cfg["soup"]; half = cfg.get("steps", int(os.environ.get("TC_STEPS", 3000))) // 2
    base = train({**cfg, "steps": half}, Xa, y, sess, pt_all, seed, device, ch)
    st0 = {kk: vv.detach().clone() for kk, vv in base.state_dict().items()}; members = []
    for i in range(n):
        members.append(train({**cfg, "steps": half, "_init_state": st0, "_max_lr": 5e-4}, Xa, y, sess, pt_all, seed + 101 * (i + 1), device, ch))
    soup = copy.deepcopy(members[0]); sd = soup.state_dict()
    for kk in sd:
        if sd[kk].dtype.is_floating_point: sd[kk] = torch.stack([m_.state_dict()[kk] for m_ in members]).mean(0)
    soup.load_state_dict(sd); return soup.eval(), members


def extended_windows(X, M, tr, pad):
    """Training windows extended by `pad` s on both sides (cue + 1 - pad .. cue + 5 + pad), taken from the leaderboard's
    training-only extra data (sim/extra_data.py, training sessions only) and aligned with the SAME per-session EA
    matrices as the official windows. Rows follow `tr`; a trial whose extended window leaves its run is edge-padded."""
    sys.path.insert(0, str(B.ROOT / "sim")); import extra_data as XD
    ex = XD.TrainExtra(set(M.sess.values[tr])); Xe, ye, ie = ex.epochs(1.0 - pad, 5.0 + pad); p = int(round(pad * 120))
    key = {(r.sess, int(r.run), round(float(r.start), 3)): i for i, r in enumerate(ie.itertuples())}
    Xo = X[tr]; out = np.empty((len(tr), Xo.shape[1], Xo.shape[2] + 2 * p), np.float32); miss = 0
    for j, (s_, r_, st_) in enumerate(zip(M.sess.values[tr], M.run.values[tr], M.start.values[tr])):
        i = key.get((s_, int(r_), round(float(st_), 3)))
        if i is None: out[j] = np.pad(Xo[j], ((0, 0), (p, p)), mode="edge"); miss += 1
        else: out[j] = Xe[i]
    Xc = Xo - Xo.mean(-1, keepdims=True); covs = np.einsum("nct,ndt->ncd", Xc, Xc) / Xo.shape[-1]; sess = M.sess.values[tr]
    for g in np.unique(sess):
        m = sess == g; out[m] = np.einsum("cd,ndt->nct", C.inv_sqrt(covs[m].mean(0)), out[m])
    return out, p, miss


def rest_windows(X, M, tr):
    """Non-overlapping 4 s windows of the resting-state runs (eyes open + closed) of the round's training sessions
    (training-only extra data), skipping the first 2 s, aligned with each session's EA matrix of the official windows."""
    sys.path.insert(0, str(B.ROOT / "sim")); import extra_data as XD
    ex = XD.TrainExtra(set(M.sess.values[tr])); Xo = X[tr]; sess = M.sess.values[tr]; out = []
    Xc = Xo - Xo.mean(-1, keepdims=True); covs = np.einsum("nct,ndt->ncd", Xc, Xc) / Xo.shape[-1]
    for g in np.unique(sess):
        W = C.inv_sqrt(covs[sess == g].mean(0))
        for x in ex.rest(g).values():
            n = (x.shape[1] - 240) // 480
            if n > 0: out.append(np.einsum("cd,ndt->nct", W, np.stack([x[:, 240 + 480 * i: 240 + 480 * (i + 1)] for i in range(n)])))
    return np.concatenate(out).astype(np.float32)


def run(v, k, rnd, data, device, log):
    X, M, ch = data; tr, te, _ = C.round_sets(M, rnd); cfg = cfg_of(v)
    outs = {r: C.SIM / "proteus" / f"tc_{v}__{r}" / f"screen_k{k}" / rnd["round"] for r in RULES}
    if all((o / "summary.json").exists() for o in outs.values()): return
    claim = CLAIMS / f"{v}_k{k}_{rnd['round']}"
    try: claim.parent.mkdir(parents=True, exist_ok=True); claim.mkdir()
    except FileExistsError: return
    Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); t0 = time.time()
    pt_all = teacher_probs(cfg.get("teachers", "fx"), k, rnd, X, ch, torch.as_tensor(Xa, device=device), device); torch.cuda.empty_cache()
    if cfg.get("realcrop"):
        Xext, pad_n, miss = extended_windows(X, M, tr, cfg["realcrop"]); cfg = {**cfg, "_Xext": Xext, "_pad": pad_n}
        log(f"realcrop: extended windows {Xext.shape}, edge-padded {miss}")
    if cfg.get("restaux"):
        Xr = rest_windows(X, M, tr); cfg = {**cfg, "_Xrest": Xr}; log(f"restaux: {len(Xr)} rest windows")
    members = None
    if cfg.get("soup"): net, members = train_soup(cfg, Xa, M.y.values[tr].astype(np.int64), M.sess.values[tr], pt_all, 17000 + 100 * k, device, ch)
    else: net = train(cfg, Xa, M.y.values[tr].astype(np.int64), M.sess.values[tr], pt_all, 17000 + 100 * k, device, ch)
    if cfg.get("halfmask"):
        net = ViewNet(net).eval(); members = [ViewNet(m_).eval() for m_ in members] if members else None
    if members:                                                          # same continuations as an ensemble (soup vs ensemble)
        outs.update({f"ens_{r}": C.SIM / "proteus" / f"tc_{v}ens__{r}" / f"screen_k{k}" / rnd["round"] for r in RULES})
    for r, out in outs.items():
        ns = members if r.startswith("ens_") else [net]; r = r.replace("ens_", "")
        model = fx.EnsStream(ns, R0, device, "avg_t3a" if r == "t3a" else "avg")
        class S:
            def load_model(self, meta): return model
        official, P, dt = C.evaluate(B.HERE, X, M, ch, te, device, solver=S)
        out.mkdir(parents=True, exist_ok=True)
        s = C.write_result(out, P, rnd, official, dict(dataset="proteus", recipe=out.parts[-3], tier="screen", seedset=int(k), n_train=int(len(tr)),
            n_test=int(len(te)), train_sec=round(time.time() - t0, 1), eval_sec=round(dt, 1), ms_per_window=round(1000 * dt / len(te), 1),
            external=dict(label=f"단일 기법: {out.parts[-3][3:]}", author="tc", description=f"단일 모델 기법 실험(JMNet240 KD 학생 기반): {v}, 추론 {r}")))
        log(f"{out.parts[-3]} k{k} {rnd['round']}: official {official:.4f} U {s['U_score']:.4f} L {s['L_score']}")


def cache_members(v, k, rnd, data, device, log, tag, n_seeds=3):
    """Train n_seeds models of variant v for this job and save them as results/fx_cache/<tag>_proteus_k<k>_<round>.pt
    (halfmask models are stored with the marker 'view' -> fx.load_cache wraps them in ViewNet)."""
    X, M, ch = data; tr, te, _ = C.round_sets(M, rnd); cfg = cfg_of(v); cf = fx.CACHE / f"{tag}_proteus_k{k}_{rnd['round']}.pt"
    if cf.exists(): return
    try: (fx.CACHE / "claims").mkdir(parents=True, exist_ok=True); (fx.CACHE / "claims" / cf.stem).mkdir()
    except FileExistsError: return
    Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); t0 = time.time()
    pt_all = teacher_probs(cfg.get("teachers", "fx"), k, rnd, X, ch, torch.as_tensor(Xa, device=device), device); out = []
    arch = {**ARCH, **cfg.get("arch", {})}
    for i in range(n_seeds):
        net = train(cfg, Xa, M.y.values[tr].astype(np.int64), M.sess.values[tr], pt_all, 21000 + 100 * k + 10 * i, device, ch)
        out.append(("jmnet", arch, {kk: vv.cpu() for kk, vv in net.state_dict().items()}) + (("view",) if cfg.get("halfmask") else ()))
    torch.save(out, cf); log(f"cached {tag} ({v} x{n_seeds}) k{k} {rnd['round']} in {time.time() - t0:.0f}s")


def train_wset(k, rnd, data, device, log, tag, seed_off, student="wide2+halfmask+kdA", jm_arch=None):
    """An FX member set rebuilt with the improved JMNet (2026-10-18): teachers Shallow FAM+MS, FBCNet MS, JMNet240 FAM
    with wider convolutions (C1 96, C2 192 = 'wide2'), plus the best single-model student (default wide2 + halfmask + kdA,
    KD from the cached FX trio + pre-feedback segment members). Saved like fx.py sets (student marked 'view')."""
    X, M, ch = data; tr, te, _ = C.round_sets(M, rnd); cf = fx.CACHE / f"{tag}_proteus_k{k}_{rnd['round']}.pt"
    if cf.exists(): return
    try: (fx.CACHE / "claims").mkdir(parents=True, exist_ok=True); (fx.CACHE / "claims" / cf.stem).mkdir()
    except FileExistsError: return
    Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea"); dom = pd.factorize(M.subject.values[tr])[0]; y = M.y.values[tr].astype(np.int64)
    seed = 25000 + 100 * k + seed_off; t0 = time.time(); jm = {**zoo.ARCH_DEFAULT["jmnet"], "filter_size": 240, **(jm_arch or dict(C1=96, C2=192))}
    nets = [("shallow", zoo.ARCH_DEFAULT["shallow"], dg.train("shallow", "fam_ms", Xa, y, dom, seed + 1, device, ch=ch, steps=3000)),
            ("fbcnet", zoo.ARCH_DEFAULT["fbcnet"], dg.train("fbcnet", "mixstyle", Xa, y, dom, seed + 2, device, ch=ch, steps=3000)),
            ("jmnet", jm, dg.train("jmnet", "fam", Xa, y, dom, seed + 3, device, ch=ch, steps=3000, arch=jm))]
    cfg = cfg_of(student); pt_all = teacher_probs(cfg.get("teachers", "fx"), k, rnd, X, ch, torch.as_tensor(Xa, device=device), device)
    stu = train(cfg, Xa, y, M.sess.values[tr], pt_all, seed + 4, device, ch)
    out = [(bb, ar, {kk: vv.cpu() for kk, vv in n.state_dict().items()}) for bb, ar, n in nets]
    out.append(("jmnet", {**ARCH, **cfg.get("arch", {})}, {kk: vv.cpu() for kk, vv in stu.state_dict().items()}) + (("view",) if cfg.get("halfmask") else ()))
    torch.save(out, cf); log(f"cached {tag} set k{k} {rnd['round']} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--variants", default=",".join(TECHS))
    ap.add_argument("--stage", default="fast"); ap.add_argument("--worker", default="0"); ap.add_argument("--tag", default="fxw")
    ap.add_argument("--n-seeds", type=int, default=3); ap.add_argument("--seed-off", type=int, default=0); a = ap.parse_args()
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID": raise SystemExit("set CUDA_DEVICE_ORDER=PCI_BUS_ID")
    data = B.load("proteus"); fast = {r["round"] for r in C.rounds("proteus", "fast")}
    jobs = [(v, k, r) for r in C.rounds("proteus", a.stage) for k in C.mode_seedsets(a.stage) for v in a.variants.split(",")]
    jobs.sort(key=lambda j: j[2]["round"] not in fast)               # fast-mode rounds first
    logf = open(dg.LOGS / f"tc_w{a.worker}.log", "a"); log = lambda m: (logf.write(time.strftime("%H:%M:%S ") + m + "\n"), logf.flush())
    for j in jobs:
        if f"tc_{j[0]}" in sm.abandoned(): continue                   # stopped by the early-stop rule (results/dg/abandon.txt)
        try:
            if a.cmd == "worker": run(*j, data, "cuda", log)
            elif a.cmd == "cache": cache_members(*j, data, "cuda", log, a.tag, a.n_seeds)
            elif a.cmd == "wset": train_wset(j[1], j[2], data, "cuda", log, a.tag, a.seed_off, student=j[0])
        except Exception:
            import traceback; log("ERROR " + str(j) + "\n" + traceback.format_exc())
