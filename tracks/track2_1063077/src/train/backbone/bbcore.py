"""Backbone comparison core: nested inner splits, training, inner (tuning) evaluation, outer (official) evaluation.

Protocol (2026-10-16)
  outer : the leaderboard's 9 fixed rounds per dataset (sim/splits.json). Training = first sessions of the non-U
          participants; test = U participants (all sessions) + later sessions of the others; scored by the official path.
  inner : hyper-parameters are chosen INSIDE each outer round's training data only (nested; outer test data are never
          seen by the search). Two inner folds; each holds out 2 training participants entirely (pseudo-U) and the last
          third (by time, per interface) of every other participant's windows (pseudo-L, a later block of the same
          participant). Inner score = (mean pseudo-U cell bacc + mean pseudo-L cell bacc) / 2, averaged over the folds.
Training length is searched in EPOCHS and converted to steps with the size of the set actually trained on, so the
selected length carries over from the inner training set to the (larger) outer training set.
"""
import copy, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "sim")); sys.path.insert(0, str(HERE))
import common as C          # noqa: E402  (leaderboard simulator: rounds, augment, ea_train, evaluate, write_result)
import zoo                  # noqa: E402
from benchmark_utils.metrics import balanced_accuracy   # noqa: E402

DATA = {"proteus": "analysis"}


def load(ds, data_root=None):
    d = Path(data_root) / DATA[ds] if data_root else ROOT / "results" / DATA[ds]
    X = np.load(d / "windows_X.npy").astype(np.float32)
    M = pd.read_csv(d / "windows_meta.csv")
    M["sess"] = M.subject + "_s" + M.session.astype(str); M["context"] = M.iface.astype(str)
    return X, M, json.loads((d / "ch_names.json").read_text())


# ------------------------------------------------------------------------------------------------ inner splits
def inner_folds(M, train_idx, round_name, n_folds=2, n_hold=2):
    """Returns [(inner_train_idx, streams)] ; streams = list of (role, cell_key, idx in time order)."""
    T = M.iloc[train_idx].assign(row_i=train_idx)
    subs = sorted(T.subject.unique())
    rng = np.random.default_rng(sum(map(ord, round_name)))           # deterministic per round
    order = list(rng.permutation(subs))
    folds = []
    for f in range(n_folds):
        hold = set(order[(f * n_hold) % len(order):(f * n_hold) % len(order) + n_hold])
        tr, streams = [], []
        for s, g in T.groupby("subject"):
            g = g.sort_values(["run", "start"])
            if s in hold:                                                     # pseudo-U: whole session, one stream
                streams.append(("U", s, g.row_i.values))
                continue
            lat = []
            for iface, gi in g.groupby("iface"):                              # pseudo-L: last third per interface
                n_l = max(1, int(round(len(gi) / 3)))
                tr += list(gi.row_i.values[:-n_l]); lat += list(gi.row_i.values[-n_l:])
            lat = g[g.row_i.isin(lat)].sort_values(["run", "start"]).row_i.values
            streams.append(("L", s, lat))
        folds.append((np.array(sorted(tr)), streams))
    return folds


# ------------------------------------------------------------------------------------------------ input alignment
def zscore(X):
    return (X - X.mean(-1, keepdims=True)) / (X.std(-1, keepdims=True) + 1e-6)


def prepare_train(X, groups, align):
    if align == "ea":
        Xa, R0 = C.ea_train(X, groups); return Xa.astype(np.float32), R0
    return zscore(X).astype(np.float32), np.eye(X.shape[1])


# ------------------------------------------------------------------------------------------------ training
def train(bb, tr, ar, X, y, sess, ch, seed, device):
    """tr: lr, wd, epochs, bs, ls, aug, sessbatch, align. X already aligned. Returns net (eval mode)."""
    torch.manual_seed(seed); np.random.seed(seed)
    net = zoo.build(bb, ar, X.shape[1], X.shape[2], ch).to(device)
    bs = int(tr["bs"]); steps = int(np.clip(round(tr["epochs"] * len(X) / bs), 50, 8000))
    Xt = torch.as_tensor(X, device=device); yt = torch.as_tensor(y, device=device)
    cnt = torch.bincount(yt, minlength=3).float()
    lossf = nn.CrossEntropyLoss(weight=cnt.sum() / (3 * cnt.clamp(min=1)), label_smoothing=float(tr["ls"]))
    freq = [p for n, p in net.named_parameters() if p.requires_grad and n.endswith("a_")]
    rest = [p for n, p in net.named_parameters() if p.requires_grad and not n.endswith("a_")]
    groups = [dict(params=rest)] + ([dict(params=freq, weight_decay=0.0)] if freq else [])
    opt = torch.optim.AdamW(groups, lr=tr["lr"], weight_decay=tr["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tr["lr"], total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    gen = torch.Generator(device=device).manual_seed(seed); cpu_gen = torch.Generator().manual_seed(seed)
    params = rest + freq; step = 0
    while step < steps:
        if tr["sessbatch"]:
            batches = []
            for kk in np.unique(sess)[torch.randperm(len(np.unique(sess)), generator=cpu_gen).numpy()]:
                ii = np.flatnonzero(sess == kk); ii = ii[torch.randperm(len(ii), generator=cpu_gen).numpy()]
                batches += [torch.as_tensor(ii[j:j + bs], device=device) for j in range(0, len(ii) - bs + 1, bs)]
                if len(ii) < bs: batches.append(torch.as_tensor(ii, device=device))   # tiny session: one short batch
            batches = [batches[j] for j in torch.randperm(len(batches), generator=cpu_gen).tolist()]
        else:
            perm = torch.randperm(len(Xt), generator=cpu_gen).to(device)
            batches = [perm[b:b + bs] for b in range(0, max(1, len(perm) - bs + 1), bs)]
        for bi in batches:
            if len(bi) < 2: continue
            xb = Xt[bi]
            if tr["aug"]: xb = C.augment(xb, gen)
            net.train(); opt.zero_grad(set_to_none=True)
            lossf(net(xb), yt[bi]).backward()
            nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); step += 1
            if step >= steps: break
    return net.eval(), steps


# ------------------------------------------------------------------------------------------------ streaming model
def _inv_sqrt(R, eps=1e-6):
    w, V = torch.linalg.eigh(R); w = torch.clamp(w, min=eps * w.max(-1, keepdim=True).values)
    return (V * (1.0 / torch.sqrt(w)).unsqueeze(-2)) @ V.transpose(-1, -2)


def set_adabn(net, on, momentum=0.05):
    net.eval()
    if on:
        for m in net.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm): m.momentum = momentum; m.train()
    return net


@torch.no_grad()
def stream_predict(net0, Xs, R0, align, adabn, device, n0=8, chunk=16):
    """Exact equivalent of the submission's per-window streaming (one session), vectorised where it is exact.
    Causal EA: R_t = (n0 R0 + sum_{i<=t} cov_i) / (n0 + t). AdaBN: BatchNorm in train mode on the last <=16 windows
    (batch statistics of that chunk), output of the newest window. Returns probabilities (n, 3)."""
    X = torch.as_tensor(Xs, dtype=torch.float32, device=device)
    if align == "ea":
        Xc = X - X.mean(-1, keepdim=True)
        covs = Xc @ Xc.transpose(1, 2) / X.shape[-1]
        acc = n0 * torch.as_tensor(R0, dtype=torch.float32, device=device) + torch.cumsum(covs, 0)
        R = acc / (n0 + torch.arange(1, len(X) + 1, device=device, dtype=torch.float32)).view(-1, 1, 1)
        A = _inv_sqrt(R) @ X
    else:
        A = (X - X.mean(-1, keepdim=True)) / (X.std(-1, keepdim=True) + 1e-6)
    if not adabn:
        net = set_adabn(net0, False)
        return torch.cat([net(A[i:i + 256]).softmax(-1) for i in range(0, len(A), 256)])
    net = set_adabn(copy.deepcopy(net0), True)
    out = []
    for t in range(len(A)):
        xb = A[max(0, t - chunk + 1):t + 1]
        try:
            out.append(net(xb)[-1].softmax(-1))
        except ValueError:                                    # batch of 1 through a BatchNorm1d -> use running stats
            set_adabn(net, False); out.append(net(xb)[-1].softmax(-1)); set_adabn(net, True)
    return torch.stack(out)


def inner_score(probs_by_stream, M, streams):
    u, l = [], []
    for (role, s, idx), p in zip(streams, probs_by_stream):
        yhat = p.argmax(-1).cpu().numpy(); g = M.iloc[idx]
        for iface, gi in g.groupby("iface"):                  # cell = participant x interface (x session)
            m = g.index.get_indexer(gi.index)
            (u if role == "U" else l).append(balanced_accuracy(gi.y.values, yhat[m]))
    return 0.5 * (np.mean(u) + np.mean(l)), float(np.mean(u)), float(np.mean(l))


# ------------------------------------------------------------------------------------------------ submission (outer)
SUBMISSION_PY = r'''
import copy, sys, torch
from benchmark_utils.base_solver import CompetSolver
sys.path.insert(0, "@BBDIR@")
import zoo, bbcore


class Model:
    """Per-window streaming: causal EA (prior R0, n0) or per-window z-score, optional BatchNorm re-estimation on the
    last `chunk` windows. State is reset per session. Same arithmetic as bbcore.stream_predict (used for tuning)."""

    def __init__(self, net, R0, align, adabn, device, n0=8, chunk=16):
        self.net0, self.align, self.adabn, self.device, self.n0, self.chunk = net.to(device).eval(), align, adabn, device, n0, chunk
        self.R0 = torch.as_tensor(R0, dtype=torch.float32, device=device)
        self.reset_state()

    def reset_state(self):
        self.acc, self.t, self.buf = self.R0 * self.n0, 0, []
        self.net = bbcore.set_adabn(copy.deepcopy(self.net0), self.adabn)

    @torch.no_grad()
    def predict(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float32, device=self.device):
            if self.align == "ea":
                xc = x - x.mean(-1, keepdim=True)
                self.acc = self.acc + xc @ xc.T / x.shape[-1]; self.t += 1
                a = bbcore._inv_sqrt(self.acc / (self.n0 + self.t)) @ x
            else:
                a = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)
            if not self.adabn:
                out.append(self.net(a[None])[-1].argmax(-1)); continue
            self.buf = (self.buf + [a])[-self.chunk:]
            xb = torch.stack(self.buf)
            try:
                p = self.net(xb)[-1]
            except ValueError:
                bbcore.set_adabn(self.net, False); p = self.net(xb)[-1]; bbcore.set_adabn(self.net, True)
            out.append(p.argmax(-1))
        return torch.stack(out)


class Solver(CompetSolver):
    name = "backbone-comparison"

    def load_model(self, meta):
        ck = torch.load(meta["submission_dir"] / "weights.pt", map_location="cpu", weights_only=False)
        net = zoo.build(ck["bb"], ck["arch"], meta["n_chans"], meta["n_times"], list(meta.get("ch_names") or ck["ch"]))
        net.load_state_dict(ck["state"], strict=True)
        return Model(net, ck["R0"], ck["align"], ck["adabn"], meta["device"])
'''


def write_submission(out, bb, ar, net, R0, align, adabn, ch):
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(bb=bb, arch=ar, state={k: v.cpu() for k, v in net.state_dict().items()}, R0=np.asarray(R0, dtype=np.float32),
                    align=align, adabn=bool(adabn), ch=list(ch)), out / "weights.pt")
    (out / "submission.py").write_text(SUBMISSION_PY.replace("@BBDIR@", str(HERE)))
