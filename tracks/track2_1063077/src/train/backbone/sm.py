"""Single-model campaign (user request 2026-10-17 01:30 KST, ~13 h): improve ONE decoder with methods that would
stand in a paper, not by adding decoders. Backbone: JMNet with the 2 s wavelet kernel (L = 240, best single JMNet).

Training configuration = "+"-joined flags on top of the leaderboard pipeline (per-session EA, `base` augmentation,
AdamW 1e-3 / wd 0.05, OneCycle, class-weighted CE + LS 0.1, 1,500 steps, bs 64):
  fam       Fourier-amplitude mixing between participants (DG stage winner on PROTEUS)
  ms        input MixStyle between participants
  sam       Sharpness-Aware Minimisation (Foret et al., ICLR 2021), rho 0.05
  supcon    + 0.1 x supervised contrastive loss, positives = same class from ANOTHER participant (tau 0.1)
  cos       cosine / prototype classifier head (scale 16)
  kd        distillation from a 3-backbone teacher ensemble (Shallow FAM+MS, FBCNet MixStyle, JMNet FAM), T 2, 50:50
  mldg      first-order MLDG meta-learning over participants (Li et al., AAAI 2018), beta 1
  ftsurr    Fourier-transform surrogate (random phase, magnitude 0.5), p 0.5
  tmask     smooth time mask (0.5 s), p 0.5
  fshift    frequency shift U(-1, 1) Hz (analytic signal), p 0.5
  segrec    same-class segment recombination across trials/participants (4 segments), p 0.5
  randaug   two random ops per batch from {fam, ms, ftsurr, tmask, fshift, segrec}
  le        log-Euclidean (Riemannian) alignment instead of arithmetic EA (train and causal test)
  3k        3,000 steps            sb   session mini-batches
Inference variants (causal, label-free, state reset per session; on the same weights):
  plain | pb (prior balance) | t3a (T3A prototype classifier, Iwasawa & Matsuo NeurIPS 2021) | t3a_pb |
  ppl (class-balanced prototype pseudo-labels: Sinkhorn-balanced assignment over the last 48 windows) |
  lame (LAME, Boudiaf et al. CVPR 2022: Laplacian-regularised outputs over the last 32 windows)
results: results/sim/<ds>/sm_<flags>__<infer>/screen_k<k>/<round>/
  python sm.py worker --tag T [--stage fast|main] [--trains a,b,...]
"""
import argparse, copy, json, os, shutil, socket, sys, tempfile, time, traceback
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bbcore as B, zoo, dg
C = B.C

ARCH = dict(zoo.ARCH_DEFAULT["jmnet"], filter_size=240)
TRAINS = ["erm", "fam", "sam", "supcon", "cos", "kd", "mldg", "ftsurr", "tmask", "fshift", "segrec", "randaug", "le",
          "fam+sam", "fam+cos", "fam+supcon", "sb+3k"]
INFER_ALL = ["plain", "pb", "t3a", "t3a_pb", "ppl", "lame"]
INFER_ON = {"erm", "fam", "cos", "fam+cos", "kd", "sb+3k", "kd+sb+3k", "kd+fam", "randaug+sb+3k", "proto", "proto+cos", "ema", "proto+ema",
            "kd+ema+sb+3k", "kdx+sb+3k", "kdx+fam", "kds+sb+3k", "kd1+sb+3k", "fz", "an", "fz+an", "fz+sb+3k", "fz+an+sb+3k"}   # trainings that get every inference variant
TRAINS_B = ["kd", "sb+3k", "kd+sb+3k", "kd+fam", "sam01", "randaug+sb+3k"]   # stage B (after the fast screen, 2026-10-17 04:00)
# stage D: episodic prototype meta-learning (ProtoNet-style: support participants -> prototypes -> query participant)
#          and Mean-Teacher self-ensembling (EMA teacher, consistency between two augmented views)
TRAINS_D = ["proto", "proto+cos", "ema", "proto+ema"]
TRAINS_E = ["kd+ema+sb+3k", "kdx+sb+3k", "kdx+fam"]            # stage E: KD + Mean Teacher; stronger teacher (members trained 3,000 steps)
TRAINS_F = ["kds+sb+3k", "kd1+sb+3k"]
TRAINS_V2 = ["fz", "an", "fz+an", "fz+sb+3k", "fz+an+sb+3k"]                 # JMNet v2 (Fable proposal A, B)                           # stage F (ablation): teacher = 3 JMNets (no backbone diversity) / 1 JMNet (born-again)
CLAIMS = dg.CLAIMS; LOGS = dg.LOGS; ERR = dg.DG / "errors"


# ------------------------------------------------------------------------------------------------ alignment
def _eig_fn(R, fn):
    w, V = torch.linalg.eigh(R); w = w.clamp_min(1e-8 * w.max(-1, keepdim=True).values)
    return (V * fn(w).unsqueeze(-2)) @ V.transpose(-1, -2)


def covs_of(X):
    Xc = X - X.mean(-1, keepdim=True); return Xc @ Xc.transpose(-1, -2) / X.shape[-1]


def align_train(X, groups, mode):
    """mode ea | le. Returns aligned X (np) and R0 (prior reference for the causal test-time estimate)."""
    if mode == "ea": return B.prepare_train(X, groups, "ea")
    Xt = torch.as_tensor(X, dtype=torch.float64); Ct = covs_of(Xt); L = _eig_fn(Ct, torch.log)
    out = torch.empty_like(Xt)
    for g in np.unique(groups):
        m = torch.as_tensor(groups == g); R = _eig_fn(L[m].mean(0), torch.exp)
        out[m] = _eig_fn(R, lambda w: w.rsqrt()) @ Xt[m]
    return out.float().numpy(), _eig_fn(L.mean(0), torch.exp).numpy()


# ------------------------------------------------------------------------------------------------ augmentations
def ftsurr(x, gen, p=0.5, mag=0.5):
    m = torch.rand(len(x), 1, 1, generator=gen, device=x.device) < p
    Fx = torch.fft.rfft(x, dim=-1); ph = 2 * np.pi * mag * torch.rand(len(x), 1, Fx.shape[-1], generator=gen, device=x.device)
    ph[..., 0] = 0
    return torch.where(m, torch.fft.irfft(Fx * torch.exp(1j * ph), n=x.shape[-1], dim=-1), x)


def tmask(x, gen, p=0.5, L=60, ramp=6):
    B_, T = len(x), x.shape[-1]; t = torch.arange(T, device=x.device)[None]
    s = torch.randint(0, T - L, (B_, 1), generator=gen, device=x.device)
    w = ((t - s) / ramp).clamp(0, 1) * ((s + L - t) / ramp).clamp(0, 1)          # 1 inside the mask, ramps at the edges
    m = (torch.rand(B_, 1, generator=gen, device=x.device) < p).float()
    return x * (1 - m * w)[:, None, :]


def fshift(x, gen, p=0.5, fmax=1.0, fs=120.0):
    T = x.shape[-1]; Fx = torch.fft.fft(x, dim=-1); h = torch.zeros(T, device=x.device); h[0] = 1; h[1:(T + 1) // 2] = 2
    if T % 2 == 0: h[T // 2] = 1
    an = torch.fft.ifft(Fx * h, dim=-1)
    df = (torch.rand(len(x), 1, 1, generator=gen, device=x.device) * 2 - 1) * fmax
    sh = (an * torch.exp(2j * np.pi * df * torch.arange(T, device=x.device) / fs)).real
    m = torch.rand(len(x), 1, 1, generator=gen, device=x.device) < p
    return torch.where(m, sh, x)


def segrec(x, y, gen, p=0.5, nseg=4):
    out = x.clone(); T = x.shape[-1]; L = T // nseg
    sel = torch.rand(len(x), generator=gen, device=x.device) < p
    for c in range(3):
        idx = torch.nonzero((y == c) & sel).flatten(); pool = torch.nonzero(y == c).flatten()
        if len(idx) == 0 or len(pool) < 2: continue
        for s in range(nseg):
            src = pool[torch.randint(0, len(pool), (len(idx),), generator=gen, device=x.device)]
            out[idx, :, s * L:(s + 1) * L] = x[src, :, s * L:(s + 1) * L]
    return out


def apply_aug(flags, xb, yb, db, gen, cg):
    ops = []
    if "randaug" in flags:
        pool = ["fam", "ms", "ftsurr", "tmask", "fshift", "segrec"]
        ops = [pool[i] for i in torch.randperm(len(pool), generator=cg)[:2].tolist()]
    ops += [o for o in ("fam", "ms", "ftsurr", "tmask", "fshift", "segrec") if o in flags]
    for o in ops:
        if o == "fam": xb = dg.fam(xb, db, gen)
        elif o == "ms": xb = dg.mixstyle(xb, db, gen)
        elif o == "ftsurr": xb = ftsurr(xb, gen)
        elif o == "tmask": xb = tmask(xb, gen)
        elif o == "fshift": xb = fshift(xb, gen)
        elif o == "segrec": xb = segrec(xb, yb, gen)
    return xb


# ------------------------------------------------------------------------------------------------ losses
def supcon(f, y, d, tau=0.1):
    z = F.normalize(f, dim=-1); sim = z @ z.T / tau
    eye = torch.eye(len(z), device=z.device, dtype=torch.bool)
    pos = (y[:, None] == y[None]) & (d[:, None] != d[None]) & ~eye
    logp = sim - torch.logsumexp(sim.masked_fill(eye, -1e9), 1, keepdim=True)
    has = pos.any(1)
    if not has.any(): return sim.sum() * 0
    return -((logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()


# ------------------------------------------------------------------------------------------------ training
def build(flags, n_ch, n_t, ch):
    return zoo.build("jmnet", {**ARCH, "cos_head": "cos" in flags, "factorized": "fz" in flags, "analytic": "an" in flags}, n_ch, n_t, ch)


def sm_train(cfg, X, y, dom, sess, seed, device, ch, teacher=None):
    flags = set(cfg.split("+")); steps = int(os.environ.get("SM_STEPS", 0)) or (3000 if "3k" in flags else 1500)
    torch.manual_seed(seed); np.random.seed(seed)
    net = build(flags, X.shape[1], X.shape[2], ch).to(device); store = {}
    net.linear.register_forward_hook(lambda m, i, o: store.__setitem__("f", i[0]))
    Xt, yt, dt = (torch.as_tensor(a, device=device) for a in (X, y, dom))
    cnt = torch.bincount(yt, minlength=3).float(); wcls = cnt.sum() / (3 * cnt.clamp(min=1))
    freq = [p for n, p in net.named_parameters() if n.endswith("a_")]; rest = [p for n, p in net.named_parameters() if not n.endswith("a_")]
    groups = [dict(params=rest), dict(params=freq, weight_decay=0.0)]; params = rest + freq
    opt = torch.optim.AdamW(groups, lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    gen = torch.Generator(device=device).manual_seed(seed); cg = torch.Generator().manual_seed(seed)
    nd = int(dom.max()) + 1; by_dom = [torch.as_tensor(np.flatnonzero(dom == d), device=device) for d in range(nd)]
    sess_ids = [torch.as_tensor(np.flatnonzero(sess == s), device=device) for s in np.unique(sess)]
    perm, pos = None, 0

    ema = copy.deepcopy(net).eval() if "ema" in flags else None
    if ema is not None:
        for p_ in ema.parameters(): p_.requires_grad_(False)

    def loss_of(model, xb, yb, db):
        logits = model(xb); f = store["f"]
        loss = F.cross_entropy(logits, yb, weight=wcls, label_smoothing=0.1)
        if "supcon" in flags: loss = loss + 0.1 * supcon(f, yb, db)
        if "proto" in flags:                                    # episode: one held-out participant is the query
            doms = torch.unique(db); q_d = doms[int(torch.randint(0, len(doms), (1,), generator=cg))]
            qm, sm_ = db == q_d, db != q_d
            if qm.any() and all(((yb == c) & sm_).any() for c in range(3)):
                z = F.normalize(f, dim=-1)
                protos = F.normalize(torch.stack([z[(yb == c) & sm_].mean(0) for c in range(3)]), dim=-1)
                loss = loss + 0.5 * F.cross_entropy(16 * z[qm] @ protos.T, yb[qm])
        if ema is not None:                                      # consistency with the EMA teacher on another augmented view
            with torch.no_grad():
                ema.train(); [m.eval() for m in ema.modules() if isinstance(m, nn.Dropout)]
                pt = ema(C.augment(xb, gen)).softmax(-1)
            loss = loss + 1.0 * F.mse_loss(logits.softmax(-1), pt)
        if teacher is not None:
            with torch.no_grad(): pt = torch.stack([tn(xb).div(2.0).softmax(-1) for tn in teacher]).mean(0)
            kd = F.kl_div(F.log_softmax(logits / 2.0, -1), pt, reduction="batchmean") * 4.0
            loss = 0.5 * loss + 0.5 * kd
        return loss

    for step in range(steps):
        if "mldg" in flags or "proto" in flags:
            per = max(2, 64 // nd); bi = torch.cat([ix[torch.randint(0, len(ix), (per,), generator=cg).to(device)] for ix in by_dom])
        elif "sb" in flags:
            ix = sess_ids[int(torch.randint(0, len(sess_ids), (1,), generator=cg))]; bi = ix[torch.randint(0, len(ix), (min(64, len(ix)),), generator=cg).to(device)]
        else:
            if perm is None or pos + 64 > len(Xt): perm, pos = torch.randperm(len(Xt), generator=cg).to(device), 0
            bi = perm[pos:pos + 64]; pos += 64
        xb, yb, db = Xt[bi], yt[bi], dt[bi]
        xb = apply_aug(flags, xb, yb, db, gen, cg); xb = C.augment(xb, gen)
        net.train(); opt.zero_grad(set_to_none=True)
        if "sam" in flags or "sam01" in flags:
            loss_of(net, xb, yb, db).backward()
            with torch.no_grad():
                gn = torch.norm(torch.stack([p.grad.norm() for p in params if p.grad is not None])) + 1e-12
                eps = {p: (0.01 if "sam01" in flags else 0.05) * p.grad / gn for p in params if p.grad is not None}
                for p, e in eps.items(): p.add_(e)
            opt.zero_grad(set_to_none=True); loss_of(net, xb, yb, db).backward()
            with torch.no_grad():
                for p, e in eps.items(): p.sub_(e)
        elif "mldg" in flags:
            doms = torch.unique(db); te_d = doms[torch.randperm(len(doms), generator=cg)[:max(1, len(doms) // 3)].to(device)]
            mte = torch.isin(db, te_d); mtr = ~mte
            loss_of(net, xb[mtr], yb[mtr], db[mtr]).backward()
            g_tr = [p.grad.detach().clone() if p.grad is not None else None for p in params]
            fast = copy.deepcopy(net); fparams = [p for n, p in fast.named_parameters() if not n.endswith("a_")] + \
                                                 [p for n, p in fast.named_parameters() if n.endswith("a_")]
            fast.linear.register_forward_hook(lambda m, i, o: store.__setitem__("f", i[0]))
            with torch.no_grad():
                for fp, g in zip(fparams, g_tr):
                    if g is not None: fp.sub_(sched.get_last_lr()[0] * 10 * g)
            fast.zero_grad(set_to_none=True); loss_of(fast, xb[mte], yb[mte], db[mte]).backward()
            for p, fp in zip(params, fparams):
                if fp.grad is not None: p.grad = (p.grad if p.grad is not None else 0) + fp.grad.detach()
            del fast
        else:
            loss_of(net, xb, yb, db).backward()
        nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if ema is not None:
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), net.parameters()): pe.mul_(0.99).add_(pn.detach(), alpha=0.01)
                for be, bn_ in zip(ema.buffers(), net.buffers()): be.copy_(bn_)
    return (ema if ema is not None else net).eval()


def train_teacher(X, y, dom, seed, device, ch, steps=None, kind="mixed"):
    nets = []
    spec = {"mixed": [("shallow", "fam_ms", {}), ("fbcnet", "mixstyle", {}), ("jmnet", "fam", dict(arch=dict(filter_size=240)))],
            "jm3": [("jmnet", "fam", dict(arch=dict(filter_size=240)))] * 3,
            "jm1": [("jmnet", "fam", dict(arch=dict(filter_size=240)))]}[kind]
    for i, (bb, m, opt) in enumerate(spec):
        nets.append(dg.train(bb, m, X, y, dom, seed + 50 + i, device, ch=ch, arch=opt.get("arch"), steps=steps).eval())
    return nets


# ------------------------------------------------------------------------------------------------ streaming model with test-time variants
SUBMISSION_PY = r'''
import copy, json, sys, numpy as np, torch, torch.nn.functional as F
from benchmark_utils.base_solver import CompetSolver
sys.path.insert(0, "@BBDIR@")
import zoo, bbcore, sm


class Model:
    def __init__(self, net, R0, device, align, infer, n0=8, chunk=16):
        self.net0, self.device, self.align, self.infer, self.n0, self.chunk = net.to(device).eval(), device, align, infer, n0, chunk
        self.R0 = torch.as_tensor(R0, dtype=torch.float64, device=device)
        self.L0 = sm._eig_fn(self.R0, torch.log)
        W = self.net0.linear.weight.detach().double(); self.W0 = F.normalize(W, dim=-1)
        self.reset_state()

    def reset_state(self):
        self.t = 0; self.acc = self.R0 * self.n0 if self.align == "ea" else self.L0 * self.n0
        self.buf, self.feats, self.probs = [], [], []
        self.net = bbcore.set_adabn(copy.deepcopy(self.net0), True); self.f = {}
        self.net.linear.register_forward_hook(lambda m, i, o: self.f.__setitem__("f", i[0]))
        self.sup = [[(-1.0, self.W0[c])] for c in range(3)]               # T3A supports start from the classifier weights
        self.pb_n, self.pb_sum = 0, np.zeros(3)

    def _pb(self, logp):
        p = np.exp(logp - logp.max()); p /= p.sum(); self.pb_n += 1; self.pb_sum += p
        w = self.pb_n / (self.pb_n + 16); prior = w * self.pb_sum / self.pb_n + (1 - w) / 3
        return logp - np.log(prior * 3)

    @torch.no_grad()
    def predict(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float64, device=self.device):
            c = sm.covs_of(x); self.t += 1
            if self.align == "ea":
                self.acc = self.acc + c; R = self.acc / (self.n0 + self.t); a = sm._eig_fn(R, lambda w: w.rsqrt()) @ x
            else:
                self.acc = self.acc + sm._eig_fn(c, torch.log); R = sm._eig_fn(self.acc / (self.n0 + self.t), torch.exp)
                a = sm._eig_fn(R, lambda w: w.rsqrt()) @ x
            self.buf = (self.buf + [a.float()])[-self.chunk:]; xb = torch.stack(self.buf)
            try: logits = self.net(xb)[-1]
            except ValueError:
                bbcore.set_adabn(self.net, False); logits = self.net(xb)[-1]; bbcore.set_adabn(self.net, True)
            z = F.normalize(self.f["f"][-1].double(), dim=-1); p = logits.double().softmax(-1)
            inf = self.infer
            if inf in ("plain", "pb"):
                lp = torch.log(p).cpu().numpy()
            elif inf in ("t3a", "t3a_pb"):
                yh = int(p.argmax()); ent = float(-(p * p.clamp_min(1e-12).log()).sum())
                s = self.sup[yh] + [(ent, z)]; s.sort(key=lambda e: e[0]); self.sup[yh] = s[:20]
                protos = torch.stack([F.normalize(torch.stack([v for _, v in self.sup[k]]).mean(0), dim=-1) for k in range(3)])
                lp = torch.log_softmax(10 * protos @ z, -1).cpu().numpy()
            elif inf == "ppl":
                self.feats = (self.feats + [z])[-48:]; self.probs = (self.probs + [p])[-48:]
                if self.t <= 16: lp = torch.log(p).cpu().numpy()
                else:
                    Z = torch.stack(self.feats); Q = torch.stack(self.probs)
                    for _ in range(3):                                      # Sinkhorn: uniform class marginal
                        Q = Q / Q.sum(0, keepdim=True) / 3; Q = Q / Q.sum(1, keepdim=True)
                    protos = F.normalize(Q.T @ Z, dim=-1)
                    lp = torch.log(0.5 * p + 0.5 * torch.softmax(10 * protos @ z, -1)).cpu().numpy()
            elif inf == "lame":
                self.feats = (self.feats + [z])[-32:]; self.probs = (self.probs + [p])[-32:]
                Z = torch.stack(self.feats); P0 = torch.stack(self.probs); n = len(Z)
                if n < 4: lp = torch.log(p).cpu().numpy()
                else:
                    S = Z @ Z.T; S.fill_diagonal_(-1); k = min(5, n - 1)
                    Wk = torch.zeros_like(S).scatter_(1, S.topk(k, 1).indices, 1.0); Wk = (Wk + Wk.T) / 2
                    Q = P0.clone()
                    for _ in range(10): Q = P0 * torch.exp(Wk @ Q); Q = Q / Q.sum(1, keepdim=True)
                    lp = torch.log(Q[-1].clamp_min(1e-12)).cpu().numpy()
            if inf.endswith("pb"): lp = self._pb(lp)
            out.append(int(np.argmax(lp)))
        return torch.as_tensor(out)


class Solver(CompetSolver):
    name = "single-model-campaign"

    def load_model(self, meta):
        v = json.loads((meta["submission_dir"] / "variant.json").read_text())
        ck = torch.load(v["weights"], map_location="cpu", weights_only=False)
        net = zoo.build("jmnet", ck["arch"], meta["n_chans"], meta["n_times"], list(meta["ch_names"])); net.load_state_dict(ck["state"])
        return Model(net, ck["R0"], meta["device"], ck["align"], v["infer"])
'''


def rec(train, infer): return f"sm_{train.replace('+', '_')}" + ("" if infer == "plain" else f"__{infer}")


def out_dir(ds, train, infer, k, rnd): return dg.SIM_OUT / ds / rec(train, infer) / f"screen_k{k}" / rnd


def run_job(train, ds, k, rnd_name, data, device, log, tmp_root):
    X, M, ch = data[ds]; rnd = dg.round_obj(ds, rnd_name); tr, te, _ = C.round_sets(M, rnd)
    flags = set(train.split("+")); align = "le" if "le" in flags else "ea"
    Xa, R0 = align_train(X[tr], M.sess.values[tr], align)
    subs = sorted(set(M.subject.values[tr])); dom = np.array([subs.index(s) for s in M.subject.values[tr]])
    y = M.y.values[tr].astype(np.int64); seed = 9000 + k; t0 = time.time()
    kd_on = bool(flags & {"kd", "kdx", "kds", "kd1"})
    teacher = train_teacher(Xa, y, dom, seed, device, ch, steps=3000 if "kdx" in flags else None,
                            kind="jm3" if "kds" in flags else "jm1" if "kd1" in flags else "mixed") if kd_on else None
    net = sm_train(train, Xa, y, dom, M.sess.values[tr], seed, device, ch, teacher=teacher); del teacher
    work = Path(tmp_root) / f"sm_{ds}_{train}_k{k}_{rnd_name}"; work.mkdir(parents=True, exist_ok=True)
    wpath = work / "weights.pt"
    torch.save(dict(state={kk: vv.cpu() for kk, vv in net.state_dict().items()}, arch={**ARCH, "cos_head": "cos" in flags, "factorized": "fz" in flags, "analytic": "an" in flags},
                    R0=np.asarray(R0, dtype=np.float64), align=align), wpath)
    train_sec = time.time() - t0
    for infer in (INFER_ALL if train in INFER_ON else ["plain"]):
        out = out_dir(ds, train, infer, k, rnd_name)
        if (out / "summary.json").exists(): continue
        sub = work / infer; sub.mkdir(exist_ok=True)
        (sub / "submission.py").write_text(SUBMISSION_PY.replace("@BBDIR@", str(HERE)))
        (sub / "variant.json").write_text(json.dumps(dict(weights=str(wpath), infer=infer)))
        official, P, dt = C.evaluate(sub, X, M, ch, te, device, solver=C.load_solver(sub))
        if out.exists(): shutil.rmtree(out)
        out.mkdir(parents=True)
        s = C.write_result(out, P, rnd, official, dict(
            dataset=ds, recipe=rec(train, infer), tier="screen", seedset=int(k), n_train=int(len(tr)), n_test=int(len(te)),
            train_sec=round(train_sec, 1), eval_sec=round(dt, 1), ms_per_window=round(1000 * dt / len(te), 1),
            external=dict(label=f"단일 JMNet: {train}" + ("" if infer == "plain" else f" · {infer}"), author="sm",
                          description=f"단일 모델 캠페인: JMNet(L=240) 1개, 학습 {train}, 추론 {infer} (EA·증강·AdaBN 공통)"),
            config=dict(train=train, infer=infer, align=align, arch=ARCH)))
        log(f"sm {ds} {train} {infer} k{k} {rnd_name}: official {official:.4f} U {s['U_score']:.4f} L {s['L_score']}")
    shutil.rmtree(work, ignore_errors=True)


def jobs(stage, trains):
    rounds = {ds: [r["round"] for r in C.rounds(ds, stage)] for ds in ("proteus",)}
    return [(t, ds, k, r) for k in C.mode_seedsets(stage) for ds in ("proteus",) for r in rounds[ds] for t in trains]


def jdone(j):
    t, ds, k, r = j
    return all((out_dir(ds, t, i, k, r) / "summary.json").exists() for i in (INFER_ALL if t in INFER_ON else ["plain"]))


def jid(j): return "sm__" + "__".join(map(str, j)).replace("+", "_")


def abandoned():
    """Configurations stopped early by backbone/early_stop.py (results/dg/abandon.txt, one train config per line)."""
    f = dg.DG / "abandon.txt"
    return set(f.read_text().split()) if f.exists() else set()


def worker(a):
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID": raise SystemExit("set CUDA_DEVICE_ORDER=PCI_BUS_ID")
    for d in (CLAIMS, LOGS, ERR): d.mkdir(parents=True, exist_ok=True)
    logf = open(LOGS / f"sm_{a.tag}.log", "a")
    def log(m): logf.write(time.strftime("%m-%d %H:%M:%S ") + m + "\n"); logf.flush()
    data = {ds: B.load(ds, a.data) for ds in ("proteus",)}
    log(f"start gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} stage={a.stage} trains={a.trains}")
    while True:
        todo = [j for j in jobs(a.stage, a.trains.split(",")) if not jdone(j)]
        if not todo: log("no work left"); return
        took = False
        for j in todo:
            if (ERR / f"{jid(j)}.txt").exists() or j[0] in abandoned(): continue
            d = CLAIMS / jid(j)
            try: d.mkdir(parents=True); (d / "who").write_text(f"{socket.gethostname()} {os.getpid()}")
            except FileExistsError: continue
            took = True
            try: run_job(*j, data, "cuda", log, a.tmp)
            except torch.OutOfMemoryError:
                log(f"OOM {jid(j)} -> released"); shutil.rmtree(d, ignore_errors=True); torch.cuda.empty_cache(); time.sleep(300)
            except Exception:
                log(f"ERROR {jid(j)}\n{traceback.format_exc()}"); (ERR / f"{jid(j)}.txt").write_text(traceback.format_exc())
            break
        if not took: time.sleep(60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--tag", required=True)
    ap.add_argument("--stage", default="fast"); ap.add_argument("--trains", default=",".join(TRAINS))
    ap.add_argument("--data", default=str(B.ROOT / "results")); ap.add_argument("--tmp", help="Use this work directory instead of a private temporary directory")
    a = ap.parse_args()
    if a.cmd == "worker":
        if a.tmp is None:
            with tempfile.TemporaryDirectory(prefix="sm-") as work:
                a.tmp = work
                worker(a)
        else:
            worker(a)
