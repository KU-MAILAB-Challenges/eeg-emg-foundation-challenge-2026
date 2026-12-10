"""Domain-generalisation campaign for NEW participants (user request 2026-10-16 evening, ~24 h, autonomous).

Everything except the DG ingredient is the leaderboard pipeline: per-session EA input, `base` augmentation,
AdamW 1e-3 / wd 0.05, OneCycle, class-weighted CE + label smoothing 0.1, 1,500 steps, bs 64, single model,
causal EA + AdaBN at test, official streaming evaluation on the fixed leaderboard rounds.
Domain = training participant (each contributes only its first session to a round's training set).

methods
  erm       random mini-batches (control = the current recipe)
  erm_bal   participant-balanced mini-batches (control for the methods below that need them)
  coral     + CORAL (mean + covariance of penultimate features, all participant pairs)      [balanced]
  mmd       + multi-bandwidth Gaussian MMD between participants                            [balanced]
  dann      + participant-adversarial head with gradient reversal (lambda_max 0.1, ramp)   [balanced]
  groupdro  worst-participant reweighting (eta 0.01)                                       [balanced]
  vrex      + variance of participant risks (beta 1 -> 10 after 25 % of steps)             [balanced]
  irm       + IRMv1 penalty (1 -> 10 after 25 %)                                           [balanced]
  mixstyle  input channel-statistics mixing between participants (p 0.5, Beta(0.1, 0.1))
  fam       Fourier-amplitude mixing between participants, phase kept (p 0.5, lambda U(0, 0.5))
  swa       stochastic weight averaging over the last 25 % of steps
  gen_<kind>   real + synthetic 50:50 per batch; synthetic from gen.py (<kind> = fm_mix | fm_cls | ddpm_mix), trained per round
  tstr_<kind>  synthetic only (generator quality check: train on synthetic, test on real)
results: results/sim/<ds>/dg_<bb>_<method>/screen_k<k>/<round>/      queue/claims: results/dg/
  python dg.py worker --tag NAME [--stage fast|main] [--bbs jmnet] [--methods ...]
"""
import argparse, copy, json, os, re, shutil, socket, sys, tempfile, time, traceback
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bbcore as B, zoo, gen as G
C = B.C

DG = Path(os.environ.get("DG_ROOT", str(B.ROOT / "results" / "dg"))); CLAIMS = DG / "claims"; GEN = DG / "gen"; LOGS = DG / "logs"
SIM_OUT = Path(os.environ.get("DG_SIM", str(C.SIM)))          # results/sim (leaderboard); override only for tests
BAL = {"erm_bal", "coral", "mmd", "dann", "groupdro", "vrex", "irm"}
METHODS = ["erm", "erm_bal", "coral", "mmd", "dann", "groupdro", "vrex", "irm", "mixstyle", "fam", "swa",
           "gen_fm_mix", "gen_fm_cls", "gen_ddpm_mix", "tstr_fm_mix"]
METHODS_B = ["ls045", "swa_ls", "mixstyle_feat"]       # added after the literature survey (results/dg_survey/SURVEY.md)
METHODS_C = ["gen_fm_mix_r20", "gen_fm_mix_r10", "fam_p1", "fam_l1"]   # stage 2: synthetic share 20 / 10 %, FAM always / lambda U(0, 1)
METHODS_D = ["fam_ms"]                                                 # stage 3: FAM + input MixStyle
# stage 4: do the single-model gains survive ensembling?  (backbone "ens", one member per backbone, seeds differ per member)
ENS = {"ens2_erm": [("shallow", "erm"), ("fbcnet", "erm")],
       "ens2_dg": [("shallow", "fam_ms"), ("fbcnet", "mixstyle")],
       "ens3_erm": [("shallow", "erm"), ("fbcnet", "erm"), ("jmnet", "erm")],
       "ens3_dg": [("shallow", "fam_ms"), ("fbcnet", "mixstyle"), ("jmnet", "fam")],
       # stage 5: 3,000 steps for every member, JMNet with the 2 s wavelet kernel (L = 240, +1.0 on PROTEUS)
       "ens3x_erm": [("shallow", "erm", dict(steps=3000)), ("fbcnet", "erm", dict(steps=3000)), ("jmnet", "erm", dict(steps=3000, arch=dict(filter_size=240)))],
       "ens3x_dg": [("shallow", "fam_ms", dict(steps=3000)), ("fbcnet", "mixstyle", dict(steps=3000)), ("jmnet", "fam", dict(steps=3000, arch=dict(filter_size=240)))]}
ENS_SUBMISSION_PY = r'''
import copy, sys, torch
from benchmark_utils.base_solver import CompetSolver
sys.path.insert(0, "@BBDIR@")
import zoo, bbcore


class Model:                            # causal EA + AdaBN (chunk 16) per member, probabilities averaged
    def __init__(self, nets, R0, device, n0=8, chunk=16):
        self.nets0 = [n.to(device).eval() for n in nets]; self.device, self.n0, self.chunk = device, n0, chunk
        self.R0 = torch.as_tensor(R0, dtype=torch.float32, device=device); self.reset_state()

    def reset_state(self):
        self.acc, self.t, self.buf = self.R0 * self.n0, 0, []
        self.nets = [bbcore.set_adabn(copy.deepcopy(n), True) for n in self.nets0]

    def _fwd(self, net, xb):
        try: return net(xb)[-1]
        except ValueError:
            bbcore.set_adabn(net, False); o = net(xb)[-1]; bbcore.set_adabn(net, True); return o

    @torch.no_grad()
    def predict(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float32, device=self.device):
            xc = x - x.mean(-1, keepdim=True); self.acc = self.acc + xc @ xc.T / x.shape[-1]; self.t += 1
            self.buf = (self.buf + [bbcore._inv_sqrt(self.acc / (self.n0 + self.t)) @ x])[-self.chunk:]
            xb = torch.stack(self.buf)
            out.append(torch.stack([self._fwd(n, xb).softmax(-1) for n in self.nets]).mean(0).argmax(-1))
        return torch.stack(out)


class Solver(CompetSolver):
    name = "dg-ensemble"

    def load_model(self, meta):
        ck = torch.load(meta["submission_dir"] / "weights.pt", map_location="cpu", weights_only=False)
        nets = []
        for bb, arch, sd in ck["members"]:
            n = zoo.build(bb, arch, meta["n_chans"], meta["n_times"], list(meta["ch_names"])); n.load_state_dict(sd); nets.append(n)
        return Model(nets, ck["R0"], meta["device"])
'''


def gen_kind(method):
    """gen_fm_mix_r20 -> fm_mix ; tstr_fm_mix -> fm_mix"""
    return re.sub(r"_r\d+$", "", method.split("_", 1)[1])


def syn_share(method):
    m = re.search(r"_r(\d+)$", method); return int(m.group(1)) / 100 if m else 0.5
GEN_KINDS = ["fm_mix", "fm_cls", "ddpm_mix"]
LABEL = dict(erm="ERM", erm_bal="ERM 균형배치", coral="CORAL", mmd="MMD", dann="DANN", groupdro="GroupDRO", vrex="V-REx", irm="IRM",
             mixstyle="MixStyle(입력)", fam="Fourier 진폭 혼합", swa="SWA", gen_fm_mix="FM 생성 증강(가상 참여자)",
             gen_fm_cls="FM 생성 증강(클래스만)", gen_ddpm_mix="DDPM 생성 증강(가상 참여자)", tstr_fm_mix="FM 합성만(TSTR)",
             ls045="label smoothing 0.45", swa_ls="SWA + LS 0.45", mixstyle_feat="MixStyle(wavelet 층 뒤)",
             gen_fm_mix_r20="FM 생성 증강 20%", gen_fm_mix_r10="FM 생성 증강 10%", fam_p1="Fourier 진폭 혼합(항상)", fam_l1="Fourier 진폭 혼합(λ 0–1)",
             fam_ms="FAM + MixStyle", ens2_erm="Shallow+FBCNet (ERM)", ens2_dg="Shallow+FBCNet (DG)",
             ens3_erm="Shallow+FBCNet+JMNet (ERM)", ens3_dg="Shallow+FBCNet+JMNet (DG)",
             ens3x_erm="S+F+J240 3k (ERM)", ens3x_dg="S+F+J240 3k (DG)")
STEPS, BS = int(os.environ.get("DG_STEPS", 1500)), 64


# ------------------------------------------------------------------------------------------------ DG pieces
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None


def coral_pen(fs):
    pen, n = 0.0, 0
    for i in range(len(fs)):
        for j in range(i + 1, len(fs)):
            a, b = fs[i], fs[j]
            ca = torch.cov(a.T) if len(a) > 1 else torch.zeros(a.shape[1], a.shape[1], device=a.device)
            cb = torch.cov(b.T) if len(b) > 1 else torch.zeros_like(ca)
            pen = pen + (a.mean(0) - b.mean(0)).pow(2).mean() + (ca - cb).pow(2).mean(); n += 1
    return pen / max(n, 1)


def mmd_pen(fs, gammas=(0.001, 0.01, 0.1, 1, 10, 100, 1000)):
    def k(x, y):
        d = torch.cdist(x, y).pow(2); return sum(torch.exp(-g * d) for g in gammas) / len(gammas)
    pen, n = 0.0, 0
    for i in range(len(fs)):
        for j in range(i + 1, len(fs)):
            a, b = fs[i], fs[j]; pen = pen + k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean(); n += 1
    return pen / max(n, 1)


def partner(dom, gen):
    """Index of a random partner from a DIFFERENT participant for every sample (falls back to any sample)."""
    n = len(dom); p = torch.randint(0, n, (n,), generator=gen, device=dom.device)
    for _ in range(3):
        same = dom[p] == dom
        if not same.any(): break
        p[same] = torch.randint(0, n, (int(same.sum()),), generator=gen, device=dom.device)
    return p


def mixstyle(x, dom, gen, p=0.5):
    if torch.rand(1, generator=gen, device=x.device).item() > p: return x
    mu, sd = x.mean(-1, keepdim=True), x.std(-1, keepdim=True) + 1e-6
    j = partner(dom, gen); lam = torch.distributions.Beta(0.1, 0.1).sample((len(x), 1, 1)).to(x.device)
    return (x - mu) / sd * (lam * sd + (1 - lam) * sd[j]) + (lam * mu + (1 - lam) * mu[j])


def fam(x, dom, gen, p=0.5, lmax=0.5):
    if torch.rand(1, generator=gen, device=x.device).item() > p: return x
    Fx = torch.fft.rfft(x, dim=-1); A, ph = Fx.abs(), torch.angle(Fx)
    j = partner(dom, gen); lam = torch.rand(len(x), 1, 1, generator=gen, device=x.device) * lmax
    return torch.fft.irfft(((1 - lam) * A + lam * A[j]) * torch.exp(1j * ph), n=x.shape[-1], dim=-1)


# ------------------------------------------------------------------------------------------------ training
def train(bb, method, X, y, dom, seed, device, syn=None, ch=None, steps=None, arch=None):
    torch.manual_seed(seed); np.random.seed(seed)
    STEPS = steps or globals()["STEPS"]
    ar = {**zoo.ARCH_DEFAULT[bb], **(arch or {})}; net = zoo.build(bb, ar, X.shape[1], X.shape[2], ch).to(device)
    lins = [m for m in net.modules() if isinstance(m, nn.Linear)]; store = {}       # penultimate features (not needed by input-level methods)
    lin = lins[-1] if lins else None
    if lin is not None: lin.register_forward_hook(lambda m, i, o: store.__setitem__("f", i[0]))
    nd = int(dom.max()) + 1
    disc = nn.Sequential(nn.Linear(lin.in_features, 128), nn.ReLU(), nn.Linear(128, nd)).to(device) if method == "dann" else None
    Xt, yt, dt = (torch.as_tensor(a, device=device) for a in (X, y, dom))
    if syn is not None: Xs, ys = torch.as_tensor(syn[0], device=device), torch.as_tensor(syn[1], device=device)
    cnt = torch.bincount(yt, minlength=3).float(); wcls = cnt.sum() / (3 * cnt.clamp(min=1))
    freq = [p for n, p in net.named_parameters() if n.endswith("a_")]; rest = [p for n, p in net.named_parameters() if not n.endswith("a_")]
    groups = [dict(params=rest + (list(disc.parameters()) if disc else []))] + ([dict(params=freq, weight_decay=0.0)] if freq else [])
    opt = torch.optim.AdamW(groups, lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=STEPS, pct_start=0.1, anneal_strategy="cos")
    gen = torch.Generator(device=device).manual_seed(seed); cg = torch.Generator().manual_seed(seed)
    q = torch.ones(nd, device=device) / nd
    swa = torch.optim.swa_utils.AveragedModel(net) if method in ("swa", "swa_ls") else None   # parameters only
    ls = 0.45 if method in ("ls045", "swa_ls") else 0.1
    ctx = {}
    if method == "mixstyle_feat":                                 # MixStyle on every CWConv output (B*C, K, T), training only
        def ms_hook(mod, inp, out):
            if not mod.training or "dom" not in ctx or torch.rand(1, generator=gen, device=out.device).item() > 0.5: return out
            Bn = len(ctx["dom"]); o = out.view(Bn, -1, out.shape[-1])
            mu, sd = o.mean(-1, keepdim=True), o.std(-1, keepdim=True) + 1e-6
            j = partner(ctx["dom"], gen); lam = torch.distributions.Beta(0.1, 0.1).sample((Bn, 1, 1)).to(out.device)
            return ((o - mu) / sd * (lam * sd + (1 - lam) * sd[j]) + (lam * mu + (1 - lam) * mu[j])).view_as(out)
        for m in net.modules():
            if type(m).__name__ == "CWConv": m.register_forward_hook(ms_hook)
    by_dom = [torch.as_tensor(np.flatnonzero(dom == d), device=device) for d in range(nd)]
    perm, pos = None, 0
    for step in range(STEPS):
        if method in BAL:                                           # participant-balanced batch
            per = max(2, BS // nd)
            bi = torch.cat([ix[torch.randint(0, len(ix), (per,), generator=cg).to(device)] for ix in by_dom])
        else:
            if perm is None or pos + BS > len(Xt): perm, pos = torch.randperm(len(Xt), generator=cg).to(device), 0
            bi = perm[pos:pos + BS]; pos += BS
        xb, yb, db = Xt[bi], yt[bi], dt[bi]
        if method in ("mixstyle", "fam_ms"): xb = mixstyle(xb, db, gen)
        if method in ("fam", "fam_ms"): xb = fam(xb, db, gen)
        if method == "fam_p1": xb = fam(xb, db, gen, p=1.0)
        if method == "fam_l1": xb = fam(xb, db, gen, lmax=1.0)
        if syn is not None:
            share = syn_share(method); n_syn = BS if method.startswith("tstr") else max(1, round(len(xb) * share / (1 - share)))
            si = torch.randint(0, len(Xs), (n_syn,), generator=cg).to(device)
            if method.startswith("tstr"): xb, yb, db = Xs[si], ys[si], torch.zeros_like(ys[si])
            else: xb, yb, db = torch.cat([xb, Xs[si]]), torch.cat([yb, ys[si]]), torch.cat([db, torch.full_like(ys[si], -1)])
        xb = C.augment(xb, gen); ctx["dom"] = db
        net.train(); opt.zero_grad(set_to_none=True)
        logits = net(xb); f = store["f"].flatten(1) if "f" in store else None
        ce = F.cross_entropy(logits, yb, weight=wcls, label_smoothing=ls, reduction="none")
        frac = step / STEPS
        if method in ("coral", "mmd", "groupdro", "vrex", "irm", "dann"):
            doms = [d for d in range(nd) if (db == d).any()]
            Ld = torch.stack([ce[db == d].mean() for d in doms])
            if method == "coral": loss = ce.mean() + 1.0 * coral_pen([f[db == d] for d in doms])
            elif method == "mmd": loss = ce.mean() + 1.0 * mmd_pen([f[db == d] for d in doms])
            elif method == "groupdro":
                with torch.no_grad(): q[doms] *= torch.exp(0.01 * Ld); q /= q.sum()
                loss = (q[doms] * Ld).sum() / q[doms].sum()
            elif method == "vrex": loss = Ld.mean() + (1.0 if frac < 0.25 else 10.0) * Ld.var()
            elif method == "irm":
                pen = 0.0
                for d in doms:
                    m = db == d; s = torch.ones(1, device=device, requires_grad=True)
                    ld = F.cross_entropy(logits[m] * s, yb[m], weight=wcls)
                    g, = torch.autograd.grad(ld, s, create_graph=True); pen = pen + g.pow(2).sum()
                loss = ce.mean() + (1.0 if frac < 0.25 else 10.0) * pen / len(doms)
            else:                                                   # dann
                lam = 0.1 * (2 / (1 + np.exp(-10 * frac)) - 1)
                m = db >= 0; loss = ce.mean() + F.cross_entropy(disc(GRL.apply(f[m], lam)), db[m])
        else:
            loss = ce.mean()
        loss.backward(); nn.utils.clip_grad_norm_([p for g_ in groups for p in g_["params"]], 1.0); opt.step(); sched.step()
        if swa is not None and frac >= 0.75 and step % 5 == 0: swa.update_parameters(net)
    ctx.clear()
    if swa is not None:                                            # BN buffers from the final model (AdaBN re-estimates them anyway)
        with torch.no_grad():
            for bs_, bn_ in zip(swa.module.buffers(), net.buffers()): bs_.copy_(bn_)
        net = swa.module
    return net.eval()


# ------------------------------------------------------------------------------------------------ jobs
def round_obj(ds, name): return next(r for r in C.rounds(ds, "main") if r["round"] == name)


def gen_path(kind, ds, rnd): return GEN / kind / ds / f"{rnd}.npz"


def run_gen(kind, ds, rnd_name, data, device, log, steps=15000):
    X, M, ch = data[ds]; rnd = round_obj(ds, rnd_name); tr, _, _ = C.round_sets(M, rnd)
    Xa, _ = B.prepare_train(X[tr], M.sess.values[tr], "ea")
    subs = sorted(set(M.subject.values[tr])); s_idx = np.array([subs.index(s) for s in M.subject.values[tr]])
    Xs, ys, W, info = G.train_and_sample(kind, Xa, M.y.values[tr].astype(np.int64), s_idx, device, steps=steps, seed=sum(map(ord, rnd_name)), log=log)
    bp_r, bp_s = G.band_logpower(Xa).mean(0), G.band_logpower(Xs).mean(0)
    info.update(subjects=subs, band_logpower_real=bp_r.round(3).tolist(), band_logpower_syn=bp_s.round(3).tolist(),
                std_real=float(Xa.std()), std_syn=float(Xs.std()))
    p = gen_path(kind, ds, rnd_name); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz"); np.savez_compressed(tmp, X=Xs.astype(np.float16), y=ys, W=W); tmp.replace(p)
    p.with_suffix(".json").write_text(json.dumps(info, indent=1))
    log(f"gen {kind} {ds} {rnd_name}: {info['n_syn']} windows, {info['train_sec']} s, logP real {bp_r.round(2).tolist()} syn {bp_s.round(2).tolist()}")


def out_dir(ds, bb, method, k, rnd): return SIM_OUT / ds / f"dg_{bb}_{method}" / f"screen_k{k}" / rnd


def run_cls(ds, bb, method, k, rnd_name, data, device, log, tmp_root):
    X, M, ch = data[ds]; rnd = round_obj(ds, rnd_name); tr, te, _ = C.round_sets(M, rnd)
    Xa, R0 = B.prepare_train(X[tr], M.sess.values[tr], "ea")
    subs = sorted(set(M.subject.values[tr])); dom = np.array([subs.index(s) for s in M.subject.values[tr]])
    syn = None
    if method.startswith(("gen_", "tstr_")):
        z = np.load(gen_path(gen_kind(method), ds, rnd_name)); syn = (z["X"].astype(np.float32), z["y"])
    t0 = time.time(); sub = Path(tmp_root) / f"{ds}_{bb}_{method}_k{k}_{rnd_name}"
    if bb == "ens":
        members = []
        for i, spec in enumerate(ENS[method]):
            mbb, mm, opt = (spec + ({},))[:3]
            n_ = train(mbb, mm, Xa, M.y.values[tr].astype(np.int64), dom, 7000 + k + 100 * i, device, ch=ch,
                       steps=opt.get("steps"), arch=opt.get("arch"))
            members.append((mbb, {**zoo.ARCH_DEFAULT[mbb], **opt.get("arch", {})}, {kk: vv.cpu() for kk, vv in n_.state_dict().items()})); del n_
        sub.mkdir(parents=True, exist_ok=True)
        torch.save(dict(members=members, R0=np.asarray(R0, dtype=np.float32)), sub / "weights.pt")
        (sub / "submission.py").write_text(ENS_SUBMISSION_PY.replace("@BBDIR@", str(HERE)))
    else:
        net = train(bb, method, Xa, M.y.values[tr].astype(np.int64), dom, 7000 + k, device, syn=syn, ch=ch)
        B.write_submission(sub, bb, zoo.ARCH_DEFAULT[bb], net, R0, "ea", True, ch)
    t1 = time.time()
    official, P, dt = C.evaluate(sub, X, M, ch, te, device, solver=C.load_solver(sub))
    out = out_dir(ds, bb, method, k, rnd_name)
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)
    s = C.write_result(out, P, rnd, official, dict(
        dataset=ds, recipe=f"dg_{bb}_{method}", tier="screen", seedset=int(k), n_train=int(len(tr)), n_test=int(len(te)),
        train_sec=round(t1 - t0, 1), eval_sec=round(dt, 1), ms_per_window=round(1000 * dt / len(te), 1),
        external=dict(label=(f"DG 앙상블: {LABEL[method]}" if bb == "ens" else f"DG {zoo.LABELS[bb].split(' ')[0]}: {LABEL[method]}"), author="dg",
                      description=(f"DG 캠페인 앙상블: " + " + ".join(f"{zoo.LABELS[s_[0]]}({LABEL[s_[1]]})" for s_ in ENS[method]) if bb == "ens"
                                   else f"DG 캠페인: {zoo.LABELS[bb]} 단일 모델, {LABEL[method]}") + ", EA·증강·1,500 step·인과 EA+AdaBN 공통"),
        config=dict(method=method, bb=bb, steps=STEPS)))
    shutil.rmtree(sub, ignore_errors=True)
    log(f"cls {ds} {bb} {method} k{k} {rnd_name}: official {official:.4f} U {s['U_score']:.4f} L {s['L_score']}")


def job_list(stage, bbs, methods):
    rounds = {ds: [r["round"] for r in C.rounds(ds, stage)] for ds in ("proteus",)}
    jobs = [("gen", kind, ds, r) for r_i in range(len(rounds["proteus"])) for ds in ("proteus",)
            for kind in GEN_KINDS if any(m.startswith(("gen_", "tstr_")) and gen_kind(m) == kind for m in methods) for r in [rounds[ds][r_i]]]
    for bb in bbs:
        for k in C.mode_seedsets(stage):
            for ds in ("proteus",):
                for r in rounds[ds]:
                    for m in methods: jobs.append(("cls", bb, m, ds, k, r))
    return jobs


def job_id(j): return "__".join(map(str, j))


def done(j):
    if j[0] == "gen": return gen_path(j[1], j[2], j[3]).exists()
    _, bb, m, ds, k, r = j; return (out_dir(ds, bb, m, k, r) / "summary.json").exists()


def ready(j):
    if j[0] == "gen": return True
    m = j[2]
    return not m.startswith(("gen_", "tstr_")) or gen_path(gen_kind(m), j[3], j[5]).exists()


def claim(j, stale_h=3.0):
    d = CLAIMS / job_id(j)
    try:
        d.mkdir(parents=True); (d / "who").write_text(f"{socket.gethostname()} {os.getpid()} {time.time()}"); return True
    except FileExistsError:
        try:
            if time.time() - (d / "who").stat().st_mtime > stale_h * 3600:
                shutil.rmtree(d, ignore_errors=True); return claim(j, stale_h)
        except FileNotFoundError: pass
        return False


def worker(a):
    for d in (CLAIMS, GEN, LOGS): d.mkdir(parents=True, exist_ok=True)
    logf = open(LOGS / f"worker_{a.tag}.log", "a")
    def log(m): logf.write(time.strftime("%m-%d %H:%M:%S ") + m + "\n"); logf.flush()
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID": raise SystemExit("set CUDA_DEVICE_ORDER=PCI_BUS_ID (GPU numbers must match nvidia-smi)")
    data = {ds: B.load(ds, a.data) for ds in ("proteus",)}
    log(f"start host={socket.gethostname()} gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} stage={a.stage} bbs={a.bbs} methods={a.methods}")
    tmp_root = Path(a.tmp); tmp_root.mkdir(parents=True, exist_ok=True)
    while True:
        jobs = [j for j in job_list(a.stage, a.bbs.split(","), a.methods.split(",")) if not done(j)]
        if a.only_gen: jobs = [j for j in jobs if j[0] == "gen"]
        if a.no_gen: jobs = [j for j in jobs if j[0] != "gen"]
        if not jobs: log("no work left"); return
        took = False
        for j in jobs:
            if not ready(j) or (DG / "errors" / f"{job_id(j)}.txt").exists(): continue
            if not claim(j): continue
            took = True
            try:
                if j[0] == "gen": run_gen(j[1], j[2], j[3], data, "cuda", log, steps=a.gen_steps)
                else: run_cls(j[3], j[1], j[2], j[4], j[5], data, "cuda", log, tmp_root)
            except torch.OutOfMemoryError:                          # shared GPU is full: give the job back and wait
                log(f"OOM {job_id(j)} -> released, sleeping 5 min"); shutil.rmtree(CLAIMS / job_id(j), ignore_errors=True)
                torch.cuda.empty_cache(); time.sleep(300)
            except Exception:
                log(f"ERROR {job_id(j)}\n{traceback.format_exc()}")
                (DG / "errors").mkdir(exist_ok=True); (DG / "errors" / f"{job_id(j)}.txt").write_text(traceback.format_exc())
            break
        if not took: time.sleep(60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--tag", required=True)
    ap.add_argument("--stage", default="fast"); ap.add_argument("--bbs", default="jmnet"); ap.add_argument("--methods", default=",".join(METHODS + METHODS_B))
    ap.add_argument("--data", default=str(B.ROOT / "results")); ap.add_argument("--tmp", help="Use this work directory instead of a private temporary directory")
    ap.add_argument("--gen-steps", type=int, default=15000); ap.add_argument("--only-gen", action="store_true"); ap.add_argument("--no-gen", action="store_true")
    a = ap.parse_args()
    if a.cmd == "worker":
        if a.tmp is None:
            with tempfile.TemporaryDirectory(prefix="dg-") as work:
                a.tmp = work
                worker(a)
        else:
            worker(a)
