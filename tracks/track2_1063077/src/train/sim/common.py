"""Local mock-sealed simulator: data, rounds, recipes, training, packaging and official-path evaluation.

A round splits the participants of a dataset into
  U (new-participant role)      : excluded from training; every session is tested
  R (represented-participant role): only the FIRST session is used for training; later sessions are tested
which mirrors the sealed phase (public early sessions -> later sessions of the same people + unseen people).
Evaluation goes through the official code: benchmark_utils.streaming.predict_streams (deepcopy + reset per
session, one window at a time in recording order) and benchmark_utils.metrics.group_scores over
participant x session x context cells -- exactly objective.evaluate_result.
Training reproduces exp_improve.train_net / train_final.py (AdamW 1e-3, wd 0.05, OneCycle, CE + class weights +
label smoothing 0.1, grad clip 1, batch 64, 1500 steps, per-session EA, Shallow with augmentation, FBCNet without).
"""
import copy, importlib.util, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "2026-competition"))
from benchmark_utils.streaming import predict_streams          # noqa: E402
from benchmark_utils.metrics import balanced_accuracy, group_scores   # noqa: E402

SIM = ROOT / "results" / "sim"
SUBMISSION = ROOT / "sim" / "submission_sim.py"
_spec = importlib.util.spec_from_file_location("submission_sim", SUBMISSION)
SUB = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(SUB)

FRONTAL = {"proteus": ["AF3", "AF4", "F5", "F3", "F1", "Fz", "F2", "F4", "F6"],
           "proteus_ica": ["AF3", "AF4", "F5", "F3", "F1", "Fz", "F2", "F4", "F6"]}


# ----------------------------------------------------------------------------------------------- data
def load_dataset(name):
    d = ROOT / "results" / {"proteus": "analysis", "proteus_ica": "proteus_ica"}[name]
    X = np.load(d / "windows_X.npy").astype(np.float32)
    M = pd.read_csv(d / "windows_meta.csv")
    M["sess"] = M.subject + "_s" + M.session.astype(str)
    M["context"] = M.iface.astype(str)
    ch = json.loads((d / "ch_names.json").read_text())
    return X, M, ch


def rounds(name, mode="main"):
    """Fixed rounds of a dataset; mode 'fast' keeps the subset listed in sim/leaderboard.yaml."""
    allr = json.loads((SIM / "splits.json").read_text())[name.split("_")[0]]
    import yaml
    keep = (yaml.safe_load((ROOT / "sim" / "leaderboard.yaml").read_text())["modes"][mode]).get(name.split("_")[0])
    return [r for r in allr if keep is None or r["round"] in keep]


def mode_seedsets(mode):
    import yaml
    return list(yaml.safe_load((ROOT / "sim" / "leaderboard.yaml").read_text())["modes"][mode]["seedsets"])


def round_sets(M, rnd):
    """Train / test row indices of a round, plus which test sessions are U (new) or L (later session of R)."""
    U = set(rnd["U"]); first = M.groupby("subject").session.transform("min")
    train = np.flatnonzero(~M.subject.isin(U) & (M.session == first))
    test = np.flatnonzero(M.subject.isin(U) | (M.session != first))
    role = np.where(M.subject.isin(U), "U", "L")
    return train, test, role


# ----------------------------------------------------------------------------------------------- recipes
def recipe(name, dataset, ch):
    """Candidate = ensemble members + per-window input transform. Returns dict(members, pre)."""
    base = [("shallow", dict(aug=True)), ("fbcnet", dict(aug=False))]
    nf = [c for c in ch if c not in FRONTAL[dataset]]
    table = {
        "base": dict(members=base, pre={}),
        "no_frontal": dict(members=base, pre=dict(keep_ch=nf)),
        "hp4": dict(members=base, pre=dict(hp_hz=4.0)),
        "no_frontal_hp4": dict(members=base, pre=dict(keep_ch=nf, hp_hz=4.0)),
        "prefb": dict(members=base, pre=dict(t_slice=[0, 240])),
        # wave 2 candidates
        "fbc_aug": dict(members=[("shallow", dict(aug=True)), ("fbcnet", dict(aug=True))], pre={}),
        "sessbatch": dict(members=[("shallow", dict(aug=True, sessbatch=True)), ("fbcnet", dict(aug=False, sessbatch=True))], pre={}),
        "sessaug": dict(members=[("shallow", dict(aug=True, sessaug=True)), ("fbcnet", dict(aug=False, sessaug=True))], pre={}),
        "st750": dict(members=[("shallow", dict(aug=True, steps=750)), ("fbcnet", dict(aug=False, steps=750))], pre={}),
        "st3000": dict(members=[("shallow", dict(aug=True, steps=3000)), ("fbcnet", dict(aug=False, steps=3000))], pre={}),
        # fixed baselines (official-style: no within-session adaptation)
        "eegnet": dict(members=[("eegnet", dict(aug=False))], pre={}, adapt="none"),
        # wave 3
        "st5000": dict(members=[("shallow", dict(aug=True, steps=5000)), ("fbcnet", dict(aug=False, steps=5000))], pre={}),
        "sessbatch_st3000": dict(members=[("shallow", dict(aug=True, sessbatch=True, steps=3000)),
                                          ("fbcnet", dict(aug=False, sessbatch=True, steps=3000))], pre={}),
    }
    return table[name]


def seeds(tier, seedset):
    return [seedset] if tier == "screen" else list(range(5 * seedset, 5 * seedset + 5))


# ----------------------------------------------------------------------------------------------- training
def augment(x, gen):
    """Same as exp_improve.augment: amplitude scale, circular time shift, channel dropout, noise."""
    B, C, T = x.shape
    x = x * torch.empty(B, 1, 1, device=x.device).uniform_(0.8, 1.25, generator=gen)
    shift = torch.randint(-24, 25, (B,), device=x.device, generator=gen)
    idx = (torch.arange(T, device=x.device)[None, :] - shift[:, None]) % T
    x = torch.gather(x, 2, idx[:, None, :].expand(B, C, T))
    x = x * (torch.rand(B, C, 1, device=x.device, generator=gen) > 0.1).float()
    return x + 0.05 * x.std(dim=(1, 2), keepdim=True) * torch.randn(x.shape, device=x.device, generator=gen)


def session_augment(x, gen):
    """'New session' augmentation (candidate `sessaug`): perturbs what changes between recording days while the task
    pattern stays -- per-channel gain (contact impedance), a small random spatial mixing (electrode shift / volume
    conduction), a common-mode term (reference) and the broadband noise level. Applied per sample after EA."""
    B, C, T = x.shape
    gain = torch.exp(0.15 * torch.randn(B, C, 1, device=x.device, generator=gen))
    mix = torch.eye(C, device=x.device) + 0.05 * torch.randn(B, C, C, device=x.device, generator=gen) / C ** 0.5
    x = torch.bmm(mix, x * gain)
    x = x + 0.1 * torch.randn(B, 1, 1, device=x.device, generator=gen) * x.mean(1, keepdim=True)
    return x + torch.rand(B, 1, 1, device=x.device, generator=gen) * 0.1 * x.std(dim=(1, 2), keepdim=True) * torch.randn(x.shape, device=x.device, generator=gen)


def inv_sqrt(R, eps=1e-6):
    w, V = np.linalg.eigh(R); w = np.clip(w, eps * w.max(), None)
    return (V * (1.0 / np.sqrt(w))) @ V.T


def ea_train(X, groups):
    """Per-group Euclidean alignment; returns aligned X and the pooled prior covariance (test-time n0 prior)."""
    Xc = X - X.mean(-1, keepdims=True); covs = np.einsum("nct,ndt->ncd", Xc, Xc) / X.shape[-1]
    out = np.empty_like(X)
    for g in np.unique(groups):
        m = groups == g; out[m] = np.einsum("cd,ndt->nct", inv_sqrt(covs[m].mean(0)), X[m])
    return out, covs.mean(0)


def train_net(kind, Xtr, ytr, opts, seed, device, steps=1500, lr=1e-3, bs=64, sess=None, ch_names=None):
    """opts: aug, sessaug, sessbatch (bool), steps, lr, bs. Defaults reproduce exp_improve."""
    steps = opts.get("steps", steps); lr = opts.get("lr", lr); bs = opts.get("bs", bs)
    torch.manual_seed(seed); np.random.seed(seed)
    net = SUB._build(kind, Xtr.shape[1], Xtr.shape[2], 3, ch_names).to(device)
    gen = torch.Generator(device=device).manual_seed(seed); cpu_gen = torch.Generator().manual_seed(seed)
    Xt = torch.as_tensor(Xtr, device=device); yt = torch.as_tensor(ytr, device=device)
    cnt = torch.bincount(yt, minlength=3).float(); w = cnt.sum() / (3 * cnt.clamp(min=1))
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    step = 0
    while step < steps:
        if opts.get("sessbatch"):                       # every mini-batch from one training session (as in exp_improve)
            keys = np.unique(sess); batches = []
            for kk in keys[np.random.permutation(len(keys))]:
                ii = np.flatnonzero(sess == kk); ii = ii[torch.randperm(len(ii), generator=cpu_gen).numpy()]
                batches += [torch.as_tensor(ii[j:j + bs], device=device) for j in range(0, len(ii) - bs + 1, bs)]
            batches = [batches[j] for j in torch.randperm(len(batches), generator=cpu_gen).tolist()]
        else:
            perm = torch.randperm(len(Xt), generator=cpu_gen).to(device)
            batches = [perm[b:b + bs] for b in range(0, len(perm) - bs + 1, bs)]
        for bi in batches:
            xb, yb = Xt[bi], yt[bi]
            if opts.get("aug"): xb = augment(xb, gen)
            if opts.get("sessaug"): xb = session_augment(xb, gen)
            net.train(); opt.zero_grad(set_to_none=True)
            loss = lossf(net(xb), yb); loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); step += 1
            if step >= steps: break
    return net.eval()


def train_candidate(X, M, train_idx, rec, seed_list, device, ch):
    tf = SUB.WindowTransform(rec["pre"], ch_names=ch)
    Xtr = tf.numpy(X[train_idx]); ytr = M.y.values[train_idx].astype(np.int64)
    adapt = rec.get("adapt", "ea_adabn")
    if adapt == "none":                      # baselines: raw windows, no alignment
        Xa, R0 = Xtr, np.eye(Xtr.shape[1])
    else:
        Xa, R0 = ea_train(Xtr, M.sess.values[train_idx])
    kept = [ch[i] for i in tf.keep_idx] if tf.keep_idx is not None else list(ch)
    nets = []
    for kind, opts in rec["members"]:
        for s in seed_list:
            net = train_net(kind, Xa, ytr, opts, s, device, sess=M.sess.values[train_idx], ch_names=kept)
            nets.append((kind, {k: v.cpu() for k, v in net.state_dict().items()}))
    return dict(nets=nets, R0=torch.as_tensor(R0, dtype=torch.float32), n0=8, chunk=16, bn_momentum=0.05, pre=rec["pre"], adapt=adapt)


# ----------------------------------------------------------------------------------------------- evaluation
def stream_loader(X, M, test_idx, device):
    """Official ordering: session after session, runs by number, windows by onset; one window per batch."""
    T = M.iloc[test_idx].assign(row_i=test_idx).sort_values(["sess", "run", "start"])
    sess_code = {s: i for i, s in enumerate(sorted(M.sess.unique()))}
    ctx_code = {c: i for i, c in enumerate(sorted(M.context.unique()))}
    for r in T.itertuples():
        info = dict(stream_id=np.array([sess_code[r.sess]]), record_id=np.array([sess_code[r.sess] * 100 + int(r.run)]),
                    onset=np.array([float(r.start)]), context_id=np.array([ctx_code[r.context]]), row=np.array([r.row_i]))
        yield torch.as_tensor(X[r.row_i][None], device=device), torch.as_tensor([int(r.y)]), info


def load_solver(folder):
    """Import <folder>/submission.py (any Codabench-format submission) under a unique module name."""
    path = Path(folder) / "submission.py"
    if not path.is_file(): raise FileNotFoundError(f"no submission.py in {folder}")
    spec = importlib.util.spec_from_file_location(f"sub_{abs(hash(str(path.resolve())))}_{time.time_ns()}", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    if not hasattr(mod, "Solver"): raise AttributeError("submission.py has no `class Solver`")
    return mod.Solver


def evaluate(folder, X, M, ch, test_idx, device, solver=None):
    """Official-path evaluation of a submission folder. solver=None -> sim/submission_sim.py (built-in recipes);
    pass load_solver(folder) to run the folder's own submission.py (external recipes and ZIPs)."""
    meta = dict(submission_dir=Path(folder), device=device, n_chans=X.shape[1], n_times=X.shape[2], sfreq=120.0,
                ch_names=ch, chs_info=None, n_classes=3)
    Solver = solver or SUB.Solver
    try:
        model = Solver().load_model(meta)
    except TypeError:
        model = Solver.load_model(None, meta)
    t0 = time.time()
    y_true, y_pred, info = predict_streams(model, stream_loader(X, M, test_idx, device))
    dt = time.time() - t0
    y_true, y_pred = y_true.reshape(-1), y_pred.reshape(-1)
    cells = np.stack([info["stream_id"], info["context_id"]], 1)
    official = float(group_scores(balanced_accuracy, y_true, y_pred, cells).mean())   # == objective.evaluate_result
    P = M.iloc[info["row"]].assign(y_pred=y_pred, y_true=y_true)
    assert (P.y.values == y_true).all()
    return official, P[["subject", "session", "sess", "run", "start", "context", "y_true", "y_pred"]], dt


def cell_table(P, role_of_subject):
    """Per-cell balanced accuracy with role (U = new participant, L = later session of a represented one)."""
    rows = []
    for (s, c), g in P.groupby(["sess", "context"]):
        rows.append(dict(sess=s, subject=g.subject.iloc[0], context=c, role=role_of_subject[g.subject.iloc[0]],
                         bacc=balanced_accuracy(g.y_true.values, g.y_pred.values), n=len(g)))
    return pd.DataFrame(rows)


def write_result(out, P, rnd, official, meta_fields):
    """Store preds.csv, cells.csv, summary.json for one evaluated round (same schema for every track)."""
    role = {s: ("U" if s in rnd["U"] else "L") for s in P.subject.unique()}
    cells = cell_table(P, role)
    P.to_csv(out / "preds.csv", index=False); cells.to_csv(out / "cells.csv", index=False)
    summ = dict(meta_fields, round=rnd["round"], U=rnd["U"], official=official,
                U_score=float(cells[cells.role == "U"].bacc.mean()),
                L_score=float(cells[cells.role == "L"].bacc.mean()) if (cells.role == "L").any() else None)
    assert abs(official - cells.bacc.mean()) < 1e-9
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    return summ
