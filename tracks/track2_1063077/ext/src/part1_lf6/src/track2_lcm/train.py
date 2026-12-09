"""Queue job entrypoint: fit one model on one frozen fold, evaluate it with the streaming protocol, save everything.

    python -m track2_lcm.train --model EEGNet --fold U_P01 --seed 33

Reads official windows (data/windows/official_v1), the frozen folds (eval/splits), T2_* env from the scheduler
(T2_OUTPUT_DIR, T2_MICRO_BATCH, T2_EFFECTIVE_BATCH). Writes predictions.csv, metrics.json (official-style scores
recomputed from the table), model.pt, provenance.json, resources.json into T2_OUTPUT_DIR. Exit 75 on CUDA OOM.
"""
from __future__ import annotations
import argparse, json, math, os, resource, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from .contracts import ROOT, sha256
from .atomic import atomic_json
from .official_windows import load_manifest, load_session, OUT as WINDOWS
from .stream_model import StreamModel, build_net, DEEP_MODELS, CLASSICAL_MODELS, FOUNDATION_MODELS
from eval.splits import load_splits
from eval.streaming import SessionStreamLoader, predict_streams, predictions_table
from eval.metrics import score_table
from eval import leakage, PROTOCOL_VERSION

EXIT_OOM = 75


def deterministic(seed):
    import torch
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed); np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def find_fold(splits, name):
    if name == "ALL":
        ps = splits["participants"]
        return dict(fold="ALL", protocol="ALL", fit=[dict(participant=p, session=s) for p in ps for s in ps[p]], eval=[])
    for f in splits["U"] + splits["S"] + [splits["WARMUP_SUBMISSION"]]:
        if f["fold"] == name:
            return f
    raise ValueError(f"unknown fold {name}")


WINDOWS_DIR = WINDOWS   # overridden by --windows (interpretation sets such as official_eogreg_v1)


def session_dict(participant, session):
    z = load_session(participant, session, WINDOWS_DIR)
    records = []
    for run in sorted(set(z["run"].tolist())):
        m = z["run"] == run
        records.append(dict(run=int(run), interface=str(z["interface"][m][0]), X=z["X"][m], y=z["y"][m], onset=z["onset"][m]))
    return dict(participant=participant, session=session, records=records)


def session_align(sessions, front):
    """Train-side Euclidean alignment: whiten every session's (front-end processed) windows with that session's
    mean covariance (uses all windows of the session — training data only). Returns new session dicts with the
    aligned arrays; the model's front-end must then be skipped for these arrays."""
    from .stream_model import front_end
    from .adaptation import _invsqrt
    out = []
    for s in sessions:
        Xf = [front_end(r["X"], front).astype(np.float64) for r in s["records"]]
        allx = np.concatenate(Xf)
        R = np.mean([x @ x.T / x.shape[1] for x in allx], axis=0)
        W = _invsqrt(R / (np.trace(R) / R.shape[0]))
        recs = [dict(r, X=np.einsum("ij,bjt->bit", W, x).astype(np.float32)) for r, x in zip(s["records"], Xf)]
        out.append(dict(s, records=recs))
    return out


_KD = None   # R5 per-window teacher probabilities aligned with the training stack (module-level: provenance stays JSON)
_BG = None   # R4 background-mixing pool (module-level: provenance stays JSON)
_IS_CROP = None   # regime-masked FBCNetLF: per-training-window crop flag (set in main)


def stack(sessions):
    X = np.concatenate([r["X"] for s in sessions for r in s["records"]])
    y = np.concatenate([r["y"] for s in sessions for r in s["records"]])
    meta = pd.DataFrame([dict(participant=s["participant"], session=s["session"], context=r["interface"], crop=s.get("crop") is not None) for s in sessions for r in s["records"] for _ in range(len(r["y"]))])
    return X, y, meta


def choose_validation(fit_refs, eval_refs, seed, k):
    """Hold out k fit participants (all their fit sessions) for epoch selection. Never a participant under evaluation."""
    eval_p = {r["participant"] for r in eval_refs}
    cands = sorted({r["participant"] for r in fit_refs} - eval_p)
    if k <= 0 or len(cands) < k + 2:
        return []
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.permutation(cands)[:k].tolist())
    return [r for r in fit_refs if r["participant"] in chosen]


def cell_ba(model, X, y, meta, batch=256):
    if model.net is not None and hasattr(model.net, "set_stat"):
        import torch
        from .stream_model import front_end
        pred = np.empty(len(y), dtype=int); keys = (meta["participant"] + "/" + meta["session"]).to_numpy()
        model.net.eval()
        for sid in np.unique(keys):
            idx = np.flatnonzero(keys == sid); feats = []
            with torch.inference_mode():
                for i in range(0, len(idx), batch):
                    feats.append(model.net.features(torch.as_tensor(front_end(X[idx[i:i + batch]], model.front), dtype=torch.float32, device=model.device)).float())
                F_ = torch.cat(feats); stat = F_.mean(0)
                pred[idx] = torch.cat([model.net.head(F_[i:i + batch], stat) for i in range(0, len(F_), batch)]).argmax(1).cpu().numpy()
        t = meta.copy(); t["truth"] = y; t["prediction"] = pred
        return score_table(t)["cell_mean"], pred
    pred = np.concatenate([model.scores(X[i:i + batch]).argmax(1) for i in range(0, len(X), batch)])
    t = meta.copy(); t["truth"] = y; t["prediction"] = pred
    return score_table(t)["cell_mean"], pred


def augment_batch(xb, kind, g):
    """Window-local, label-preserving augmentation on a (B, C, T) torch batch."""
    import torch
    if kind == "none":
        return xb
    B, C, T = xb.shape
    if kind in ("shift_scale", "shift_scale_chdrop"):
        shifts = torch.randint(-30, 31, (B,), generator=g).tolist()          # ±0.25 s at 120 Hz, circular
        xb = torch.stack([torch.roll(xb[i], shifts[i], dims=-1) for i in range(B)])
        scale = (0.8 + 0.45 * torch.rand(B, 1, 1, generator=g)).to(xb.device)
        xb = xb * scale
    if kind == "shift_scale_chdrop":
        keep = (torch.rand(B, C, 1, generator=g) > 0.1).to(xb.dtype).to(xb.device)
        xb = xb * keep
    return xb


class _GRL(object):
    @staticmethod
    def apply(x, lam):
        import torch
        class F_(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp):
                return inp.view_as(inp)
            @staticmethod
            def backward(ctx, g):
                return -lam * g
        return F_.apply(x)


def _penultimate_hook(net):
    """Capture the input of the classifier head (braindecode nets expose `final_layer`)."""
    import torch
    store = {}
    head = net.final_layer
    if isinstance(head, torch.nn.Sequential):
        target = next((m for m in head if isinstance(m, torch.nn.Linear)), head)
    else:
        target = head
    def hook(module, inputs):
        store["feat"] = inputs[0].reshape(inputs[0].shape[0], -1)
    return target.register_forward_pre_hook(hook), store


def pretrain(model, args, log, channel_subset=None):
    """Pretrain the network on auxiliary windows with their own class head, then keep everything but the head."""
    import copy, json, torch
    from .official_windows import load_session as _ls
    xdir = ROOT / "data/windows" / args.pretrain_data; man = json.loads((xdir / "manifest.json").read_text())
    names = [str(c) for c in man["channel_names"]]; n_cls = int(man.get("n_classes", 3))
    Xs, ys = [], []
    for f in man["files"]:
        z = _ls(f["participant"], f["session"], xdir)
        X = z["X"]
        if channel_subset is not None:
            X = X[:, [names.index(c) for c in channel_subset]]
        elif names != list(model.ch_names):
            X = X[:, [names.index(c) for c in model.ch_names]]
        Xs.append(X); ys.append(z["y"])
    X = np.concatenate(Xs); y = np.concatenate(ys).astype(int)
    log(f"pretrain on {args.pretrain_data}: {len(man['files'])} sessions / {len(X)} windows / {n_cls} classes, {args.pretrain_epochs} epochs")
    pre_net = build_net(args.model, model.n_chans, model.n_times, n_cls, model.sfreq, dict(model.model_kwargs))
    holder = copy.copy(model); holder.net = pre_net
    pre_args = copy.copy(args); pre_args.epochs = args.pretrain_epochs; pre_args.patience = 0; pre_args.lr = args.pretrain_lr; pre_args.dann = 0.0; pre_args.batch_by_session = False; pre_args.augment = "none"; pre_args.avg_top_k = 0
    info = train_deep(holder, X, y, None, pre_args, log)
    src = pre_net.state_dict(); dst = model.net.state_dict(); copied = []
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape and not k.startswith("final_layer"):
            dst[k] = v.clone(); copied.append(k)
    model.net.load_state_dict(dst)
    log(f"transferred {len(copied)}/{len(dst)} tensors (head re-initialised)")
    if getattr(args, "freeze_transferred", False):
        frozen = 0
        for name, par in model.net.named_parameters():
            if name in copied and not name.startswith("final_layer") and "temporal" not in name:
                par.requires_grad_(False); frozen += 1
        log(f"froze {frozen} transferred parameter tensors (filter-bank / spatial stage)")
    return dict(source=args.pretrain_data, n_windows=int(len(X)), n_classes=n_cls, epochs=args.pretrain_epochs, transferred=len(copied), history=info["history"][-3:])


def train_deep(model, Xtr, ytr, val, args, log, session_ids=None, domain_ids=None, aux=None):
    import torch, torch.nn.functional as F
    from .stream_model import front_end
    micro = int(os.environ.get("T2_MICRO_BATCH", args.batch)); effective = int(os.environ.get("T2_EFFECTIVE_BATCH", args.batch))
    accum = max(1, effective // micro)
    net = model.net.to(model.device)
    dann = float(getattr(args, "dann", 0.0) or 0.0); dom_head = None; hook = None
    if dann > 0:
        hook, store = _penultimate_hook(net)
        with torch.no_grad():
            net.eval(); net(torch.as_tensor(front_end(Xtr[:2], model.front), device=model.device))
        n_dom = int(np.max(domain_ids)) + 1
        dom_head = torch.nn.Linear(store["feat"].shape[1], n_dom).to(model.device)
        log(f"DANN: lambda={dann} domains={n_dom} feat_dim={store['feat'].shape[1]}")
    aux_head = None
    if aux is not None:
        AX, Ay, a_cls = aux
        if hook is None:
            hook, store = _penultimate_hook(net)
            with torch.no_grad():
                net.eval(); net(torch.as_tensor(front_end(Xtr[:2], model.front), device=model.device))
        aux_head = torch.nn.Linear(store["feat"].shape[1], a_cls).to(model.device)
        AXf = front_end(AX, model.front); a_g = torch.Generator().manual_seed(args.seed + 1)
        log(f"joint training with {len(AX)} auxiliary windows / {a_cls} classes, weight {args.aux_weight}")
    setnet = hasattr(net, "set_stat")
    if setnet:
        if session_ids is None or not getattr(args, "batch_by_session", False):
            raise SystemExit("FBCNetSet needs --batch-by-session (per-session statistics)")
        sess_mean = {}; glob_mean = None; k_stat = int(getattr(args, "stat_k", 16)); stat_rng = np.random.default_rng(args.seed + 7)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad] + (list(dom_head.parameters()) if dom_head is not None else []) + (list(aux_head.parameters()) if aux_head is not None else []), lr=args.lr, weight_decay=args.wd)
    swa_tail = int(getattr(args, "swa_tail", 0) or 0); swa_avg = swa_tail > 0 and not getattr(args, "swa_no_avg", False); swa_state, swa_n = None, 0
    if swa_tail > 0:   # rank-3 (synthesis iter6): cosine to swa_lr over the first epochs, then a constant-LR tail (dense weight averaging if swa_avg)
        ratio = float(args.swa_lr) / float(args.lr); n_cos = max(1, args.epochs - swa_tail)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (ratio + (1 - ratio) * 0.5 * (1 + math.cos(math.pi * e / n_cos))) if e < n_cos else ratio)
        log(f"SWA tail: cosine {args.lr} -> {args.swa_lr} over {n_cos} epochs, constant for {swa_tail}; dense averaging {'on' if swa_avg else 'off (schedule control)'}")
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    Xf = front_end(Xtr, model.front); g = torch.Generator().manual_seed(args.seed)
    history, best, best_state, best_epoch, since_best = [], -1.0, None, 0, 0
    gdro_q = None   # group-DRO weights (C3)
    topk = int(getattr(args, "avg_top_k", 0) or 0); pool = []   # (score, epoch, state) for checkpoint averaging
    for epoch in range(1, args.epochs + 1):
        t0 = time.time(); net.train(); loss_sum = 0.0; n = 0
        if getattr(args, "batch_by_session", False) and session_ids is not None:
            # every micro-batch comes from a single session (per-session BN statistics during training)
            batches = []
            for sid in np.unique(session_ids):
                members = np.flatnonzero(session_ids == sid); members = members[torch.randperm(len(members), generator=g).numpy()]
                batches += [members[i:i + micro] for i in range(0, len(members), micro)]
            order = torch.randperm(len(batches), generator=g).numpy(); batches = [batches[i] for i in order]
        elif float(getattr(args, "group_dro", -1.0)) >= 0 and domain_ids is not None:
            # C3: group-balanced batches (equal draw per training participant), same number of steps per epoch as ERM
            groups = [np.flatnonzero(domain_ids == gg) for gg in np.unique(domain_ids)]; per = max(1, micro // len(groups))
            n_steps = int(np.ceil(len(Xf) / micro)); batches = []
            for _ in range(n_steps):
                batches.append(np.concatenate([gi[torch.randint(0, len(gi), (per,), generator=g).numpy()] for gi in groups]))
        else:
            perm = torch.randperm(len(Xf), generator=g).numpy(); batches = [perm[i:i + micro] for i in range(0, len(perm), micro)]
        opt.zero_grad(set_to_none=True)
        for step, idx in enumerate(batches):
            if _BG is not None and domain_ids is not None:   # R4: mix another training participant's rest into raw windows, then the front end
                xr = np.asarray(Xtr[idx], dtype=np.float32).copy(); rg = _BG["rng"]; keys = list(_BG["pool"])
                for j, i in enumerate(idx):
                    if rg.random() >= _BG["p"]: continue
                    others = [k for k in keys if k != domain_ids[i]]
                    if not others: continue
                    seg = _BG["pool"][others[rg.integers(len(others))]]; seg = seg[rg.integers(len(seg))]
                    a = rg.uniform(0.0, _BG["alpha"]) * float(np.sqrt((xr[j] ** 2).mean())) / max(float(np.sqrt((seg ** 2).mean())), 1e-6)
                    xr[j] = xr[j] + a * seg
                xb = torch.as_tensor(front_end(xr, model.front), device=model.device)
            else:
                xb = torch.as_tensor(Xf[idx], device=model.device)
            yb = torch.as_tensor(ytr[idx], dtype=torch.long, device=model.device)
            xb = augment_batch(xb, getattr(args, "augment", "none"), g)
            if hasattr(net, "current_session"):
                net.current_session = str(session_ids[idx[0]]) if session_ids is not None else "all"
            if _IS_CROP is not None and hasattr(net, "set_lf_mask"):
                net.set_lf_mask(torch.as_tensor(~_IS_CROP[idx], device=model.device))
            if hasattr(net, "set_batch_sessions"):
                net.set_batch_sessions(session_ids[idx] if session_ids is not None else None)
            if setnet:
                f = net.features(xb); fd = f.detach().mean(0)
                sid = str(session_ids[idx[0]])
                sess_mean[sid] = fd if sid not in sess_mean else 0.8 * sess_mean[sid] + 0.2 * fd
                glob_mean = fd if glob_mean is None else 0.98 * glob_mean + 0.02 * fd
                net.global_stat.copy_(glob_mean)
                n_seen = int(stat_rng.integers(1, 48)); w = n_seen / (n_seen + k_stat)          # simulate causal availability
                stat = w * sess_mean[sid] + (1 - w) * glob_mean
                logits_b = net.head(f, stat)
            else:
                logits_b = net(xb)
            if float(getattr(args, "group_dro", -1.0)) >= 0 and domain_ids is not None:
                # C3 group DRO (Sagawa et al. 2020): groups = training participants; exponentiated-gradient group weights
                ce = F.cross_entropy(logits_b, yb, label_smoothing=args.label_smoothing, reduction="none")
                gb = torch.as_tensor(domain_ids[idx], dtype=torch.long, device=ce.device)
                if gdro_q is None:
                    gdro_q = torch.ones(int(np.max(domain_ids)) + 1, device=ce.device) / (int(np.max(domain_ids)) + 1)
                present = torch.unique(gb); gl = torch.stack([ce[gb == g].mean() for g in present])
                with torch.no_grad():
                    gdro_q[present] = gdro_q[present] * torch.exp(float(args.group_dro) * gl.detach()); gdro_q /= gdro_q.sum()
                w = gdro_q[present] / gdro_q[present].sum(); loss = (w * gl).sum()
            else:
                loss = F.cross_entropy(logits_b, yb, label_smoothing=args.label_smoothing)
                if _KD is not None:   # R5: 0.5 hard CE (label smoothing as the baseline) + 0.5 KL(teacher || student), T = 1
                    tq = torch.as_tensor(_KD[idx], device=logits_b.device)
                    kl = (tq * (torch.log(tq.clamp_min(1e-8)) - F.log_softmax(logits_b.float(), -1))).sum(-1).mean()
                    loss = 0.5 * loss + 0.5 * kl
            if dom_head is not None:
                db = torch.as_tensor(domain_ids[idx], dtype=torch.long, device=model.device)
                loss = loss + F.cross_entropy(dom_head(_GRL.apply(store["feat"], dann)), db)
            if aux_head is not None:
                aidx = torch.randint(0, len(AXf), (len(idx),), generator=a_g).numpy()
                net(torch.as_tensor(AXf[aidx], device=model.device))          # fills store["feat"] with aux features
                loss = loss + args.aux_weight * F.cross_entropy(aux_head(store["feat"]), torch.as_tensor(Ay[aidx], dtype=torch.long, device=model.device))
            loss = loss / accum
            loss.backward(); loss_sum += float(loss) * accum * len(idx); n += len(idx)
            if (step + 1) % accum == 0:
                opt.step(); opt.zero_grad(set_to_none=True)
                if swa_avg and epoch > args.epochs - swa_tail:   # dense (per-step) running average of the parameters over the constant-LR tail
                    with torch.no_grad():
                        if swa_state is None:
                            swa_state = {k: v.detach().clone() for k, v in net.named_parameters()}; swa_n = 1
                        else:
                            swa_n += 1
                            for k, v in net.named_parameters():
                                swa_state[k].mul_((swa_n - 1) / swa_n).add_(v.detach(), alpha=1.0 / swa_n)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        rec = dict(epoch=epoch, train_loss=loss_sum / max(n, 1), seconds=time.time() - t0)
        if gdro_q is not None:
            rec["group_q"] = [round(float(v), 4) for v in gdro_q.detach().cpu()]
        if val is not None:
            score, _ = cell_ba(model, *val)
            rec["val_cell_ba"] = score
            if topk:
                pool.append((score, epoch, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})); pool = sorted(pool, key=lambda t: -t[0])[:topk]
            if score > best:
                best, best_epoch, since_best = score, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                since_best += 1
        history.append(rec); log(json.dumps(rec))
        if val is not None and args.patience and since_best >= args.patience:
            log(f"early stop at epoch {epoch} (best {best_epoch})"); break
    if swa_tail > 0 and (swa_state is not None or not swa_avg):   # both arms: shuffled BN recompute (reviewer 2026-10-18), averaged weights in arm A only
        with torch.no_grad():
            if swa_avg:
                for k, v in net.named_parameters():
                    v.copy_(swa_state[k])
            bns = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
            for m in bns:
                m.reset_running_stats(); m.momentum = None          # cumulative average over one pass of the training windows
            net.train()
            bn_perm = torch.randperm(len(Xf), generator=torch.Generator().manual_seed(args.seed + 11)).numpy()   # shuffled, as in training batches
            for i in range(0, len(Xf), micro):
                net(torch.as_tensor(Xf[bn_perm[i:i + micro]], device=model.device))
            for m in bns:
                m.momentum = 0.1
        net.eval(); best_state = None; best_epoch = len(history)
        log(f"SWA tail: {'averaged ' + str(swa_n) + ' optimiser steps of the last ' + str(swa_tail) + ' epochs' if swa_avg else 'final weights (schedule control)'}; BatchNorm statistics recomputed (shuffled) on {len(Xf)} training windows")
    if topk and pool:
        avg = {}
        for k in pool[0][2]:
            vals = [st[k] for _, _, st in pool]
            avg[k] = (sum(v.float() for v in vals) / len(vals)).to(vals[0].dtype) if vals[0].is_floating_point() else vals[0]
        net.load_state_dict(avg); log(f"averaged top-{len(pool)} checkpoints: epochs {[e for _, e, _ in pool]}")
    elif best_state is not None:
        net.load_state_dict(best_state)
    else:
        best_epoch = len(history)
    if hook is not None:
        hook.remove()
    net.eval()
    return dict(history=history, selected_epoch=best_epoch, best_val_cell_ba=best if val is not None else None, micro_batch=micro, effective_batch=effective, accumulation=accum)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--fold", required=True); ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--front", default=None); ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-4); ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--val-participants", type=int, default=2)
    ap.add_argument("--adapt", default="none"); ap.add_argument("--device", default="auto"); ap.add_argument("--no-leakage-check", action="store_true")
    ap.add_argument("--train-align", default="none", choices=["none", "session_ea"], help="session_ea: whiten each fit/validation session with its own mean covariance (pair with --adapt input_ea:k)")
    ap.add_argument("--augment", default="none", choices=["none", "shift_scale", "shift_scale_chdrop"])
    ap.add_argument("--model-kwargs", default="{}", help="JSON of extra constructor kwargs for the braindecode model")
    ap.add_argument("--channels", default="all", help="'all' (41) or a comma list / preset 'common19' (PROTEUS ∩ Scherer)")
    ap.add_argument("--extra-data", default="none", help="auxiliary training windows, e.g. scherer_v1 (fit only, never validation/eval)")
    ap.add_argument("--crop-data", default="none", help="comma-separated window dirs with other cue offsets for the fit sessions (R7 cropped training), e.g. official_s0p5_v1,official_s1p5_v1")
    ap.add_argument("--fold-json", default=None, help="explicit fold file {fold, protocol, fit:[{participant,session}], eval:[...]} (team-dashboard rounds); overrides --fold")
    ap.add_argument("--batch-by-session", action="store_true", help="each training micro-batch is drawn from one session")
    ap.add_argument("--dann", type=float, default=0.0, help="gradient-reversal participant classifier weight (0 = off)")
    ap.add_argument("--distill", default="none", help="R5: teacher spec 'tagA:s33-38,tagB:s33-38' (in-fold saved members); T = 1, loss 0.5 CE + 0.5 KL")
    ap.add_argument("--distill-crop-teachers", default="", help="R5: comma list of teacher tags also used on crop windows (others: official windows only)")
    ap.add_argument("--bg-mix", default="none", help="R4: windows dir of resting-state segments (e.g. rest_oe_v1); training windows get another training participant's rest added in µV before the front end")
    ap.add_argument("--bg-p", type=float, default=0.5); ap.add_argument("--bg-alpha", type=float, default=0.5, help="max ratio of background RMS to window RMS (uniform 0..alpha)")
    ap.add_argument("--swa-tail", type=int, default=0, help="rank 3 (iter6): last N epochs at constant --swa-lr with dense per-step weight averaging + BN recompute")
    ap.add_argument("--swa-lr", type=float, default=2e-4); ap.add_argument("--swa-no-avg", action="store_true", help="schedule control: same LR schedule, final weights (no averaging)")
    ap.add_argument("--avg-top-k", type=int, default=0, help="average the weights of the k best inner-validation epochs (0 = best epoch only)")
    ap.add_argument("--pretrain-data", default="none", help="windows dir under data/windows used to pretrain the network (e.g. stieger_v1, 4-class head); the head is re-initialised before PROTEUS training")
    ap.add_argument("--pretrain-epochs", type=int, default=15); ap.add_argument("--pretrain-lr", type=float, default=1e-3)
    ap.add_argument("--aux-data", default="none", help="joint multi-task training: auxiliary windows dir with its own class head on the shared trunk (e.g. stieger_v2)")
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--stat-k", type=int, default=16, help="FBCNetSet: shrinkage constant for the session statistic")
    ap.add_argument("--regime-mask", action="store_true", help="FBCNetLF + --crop-data: crop windows update the FBCNet trunk/head only; the LF branch sees official cue+1 s windows")
    ap.add_argument("--group-dro", type=float, default=-1.0, help="C3: group-DRO step size eta over training participants (-1 = off; 0 = group-balanced ERM control with the same sampler; >0 = DRO)")
    ap.add_argument("--windows", default="official_v1", help="windows directory under data/windows (interpretation sets only; the default is the official set)")
    ap.add_argument("--sat", default="none", help="lowrank:r[:si_prob] — speaker-adaptive training: per-training-session low-rank channel transform I + U Vᵀ, identity (SI mode) with probability si_prob per example")
    ap.add_argument("--freeze-transferred", action="store_true", help="after --pretrain-data: freeze every transferred tensor except temporal/final layers")
    args = ap.parse_args(argv)
    import torch
    out = Path(os.environ.get("T2_OUTPUT_DIR") or ROOT / "results/dev" / f"{args.model}_{args.fold}_s{args.seed}"); out.mkdir(parents=True, exist_ok=True)
    logf = (out / "train.log").open("a")
    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    deterministic(args.seed)
    kind = "deep" if args.model in DEEP_MODELS else "classical" if args.model in CLASSICAL_MODELS else "foundation" if args.model in FOUNDATION_MODELS else None
    if kind is None:
        raise SystemExit(f"unknown model {args.model}")
    front = args.front or ("zscore_window" if kind == "deep" else "none")
    global WINDOWS_DIR
    if getattr(args, "windows", "official_v1") != "official_v1":
        WINDOWS_DIR = ROOT / "data/windows" / args.windows
    manifest = load_manifest(WINDOWS_DIR); splits = load_splits()
    if getattr(args, "fold_json", None):
        # explicit fold file (team-dashboard cross-evaluation on the teammate's mock-sealed rounds): {fold, protocol, fit, eval}
        fold = json.loads(Path(args.fold_json).read_text()); args.fold = fold["fold"]
        assert not ({(r["participant"], r["session"]) for r in fold["fit"]} & {(r["participant"], r["session"]) for r in fold["eval"]}), "fit/eval overlap"
    else:
        fold = find_fold(splits, args.fold)
    all_names = list(manifest["channel_names"])
    if args.channels == "all":
        channel_subset = None
    elif args.channels == "common19":
        sch = json.loads((ROOT / "data/windows/scherer_v1/manifest.json").read_text())["channel_names"]
        channel_subset = [c for c in all_names if c in sch]
    else:
        channel_subset = args.channels.split(",")
    def subset(sessions):
        if channel_subset is None:
            return sessions
        return [dict(s, records=[dict(r, X=np.asarray(r["X"])[:, [r.get("_names", all_names).index(c) for c in channel_subset]]) for r in s["records"]]) for s in sessions]
    val_refs = choose_validation(fold["fit"], fold["eval"], args.seed, args.val_participants if kind == "deep" else 0)
    val_keys = {(r["participant"], r["session"]) for r in val_refs}
    fit_sessions = [session_dict(r["participant"], r["session"]) for r in fold["fit"] if (r["participant"], r["session"]) not in val_keys]
    val_sessions = [session_dict(r["participant"], r["session"]) for r in val_refs]
    eval_sessions = [session_dict(r["participant"], r["session"]) for r in fold["eval"]]
    extra_sessions = []
    if args.extra_data != "none":
        from .official_windows import load_session as _ls
        xdir = ROOT / "data/windows" / args.extra_data; xman = json.loads((xdir / "manifest.json").read_text())
        same_montage = [str(c) for c in xman["channel_names"]] == all_names
        if channel_subset is None and not same_montage:
            raise SystemExit("--extra-data requires --channels common19 (channel sets differ) unless the extra windows carry the PROTEUS montage (e.g. scherer41_v1)")
        for f in xman["files"]:
            z = _ls(f["participant"], f["session"], xdir)
            names = [str(c) for c in z["channel_names"]]; sel = list(range(len(names))) if same_montage and channel_subset is None else [names.index(c) for c in channel_subset]
            recs = [dict(run=int(run), interface="Scherer", X=z["X"][z["run"] == run][:, sel], y=z["y"][z["run"] == run], onset=z["onset"][z["run"] == run]) for run in sorted(set(z["run"].tolist()))]
            extra_sessions.append(dict(participant="X_" + f["participant"], session=f["session"], records=recs))
    crop_sessions = []
    if getattr(args, "crop_data", "none") != "none":
        # R7 cropped training: the same fit sessions cut at other offsets after the cue (data/windows/official_s<start>_v1,
        # built with the official pipeline). Validation and evaluation sessions keep the official 1-s window only.
        from .official_windows import load_session as _ls
        fit_keys = [(s_["participant"], s_["session"]) for s_ in fit_sessions]
        for cname in args.crop_data.split(","):
            cdir = ROOT / "data/windows" / cname.strip(); cman = json.loads((cdir / "manifest.json").read_text())
            assert [str(c) for c in cman["channel_names"]] == all_names, f"{cname}: channel order differs"
            for (pid, sid) in fit_keys:
                z = _ls(pid, sid, cdir)
                recs = [dict(run=int(run), interface=str(z["interface"][z["run"] == run][0]), X=z["X"][z["run"] == run], y=z["y"][z["run"] == run], onset=z["onset"][z["run"] == run]) for run in sorted(set(z["run"].tolist()))]
                crop_sessions.append(dict(participant=pid, session=sid, records=recs, crop=cname.strip()))
        log(f"cropped training: +{sum(len(r['y']) for s_ in crop_sessions for r in s_['records'])} windows from {args.crop_data} for {len(fit_keys)} fit sessions")
    fit_sessions = subset(fit_sessions) + subset(crop_sessions) + extra_sessions; val_sessions = subset(val_sessions)
    if args.train_align == "session_ea":
        fit_sessions_tr = session_align(fit_sessions, front); val_sessions_tr = session_align(val_sessions, front)
    else:
        fit_sessions_tr, val_sessions_tr = fit_sessions, val_sessions
    aux = None
    if args.aux_data != "none":
        from .official_windows import load_session as _ls
        adir = ROOT / "data/windows" / args.aux_data; aman = json.loads((adir / "manifest.json").read_text()); anames = [str(c) for c in aman["channel_names"]]
        sel = [anames.index(c) for c in (channel_subset or list(manifest["channel_names"]))]
        AX = np.concatenate([_ls(f["participant"], f["session"], adir)["X"][:, sel] for f in aman["files"]]); Ay = np.concatenate([_ls(f["participant"], f["session"], adir)["y"] for f in aman["files"]]).astype(int)
        aux = (AX, Ay, int(aman.get("n_classes", 3)))
    Xtr, ytr, meta_tr = stack(fit_sessions_tr)
    global _IS_CROP
    _IS_CROP = meta_tr["crop"].to_numpy().astype(bool) if getattr(args, "regime_mask", False) else None   # regime mask (kept off args: provenance is JSON)
    session_ids = (meta_tr["participant"] + "/" + meta_tr["session"]).to_numpy()
    domain_ids = pd.factorize(meta_tr["participant"], sort=True)[0]
    global _BG
    _BG = None
    if getattr(args, "bg_mix", "none") != "none":   # R4 pool: resting-state segments of the fold's TRAINING participants only (kept off args: provenance is JSON)
        assert channel_subset is None, "bg mixing assumes the full 41-channel montage"
        bdir = ROOT / "data/windows" / args.bg_mix; bman = json.loads((bdir / "manifest.json").read_text()); uniq = list(pd.factorize(meta_tr["participant"], sort=True)[1])
        assert [str(c) for c in bman["channel_names"]] == [str(c) for c in manifest["channel_names"]], "rest pool channel order differs"
        pool = {}
        for f in bman["files"]:
            if f["participant"] in uniq:
                pool.setdefault(uniq.index(f["participant"]), []).append(np.load(bdir / f["file"])["X"].astype(np.float32))
        pool = {k: np.concatenate(v) for k, v in pool.items()}
        _BG = dict(pool=pool, p=float(args.bg_p), alpha=float(args.bg_alpha), rng=np.random.default_rng(args.seed + 101))
        log(f"R4 background mixing: pool {sum(len(v) for v in pool.values())} rest segments from {len(pool)} training participants ({args.bg_mix}); p {args.bg_p}, alpha ≤ {args.bg_alpha}")
    global _KD
    _KD = None
    if getattr(args, "distill", "none") != "none":   # R5 in-job teacher pass (reviewer 2026-10-19: same array, fold assertion, crop rule, T = 1)
        import glob as _glob, hashlib as _hl
        from .stream_model import StreamModel as _SM, front_end as _fe
        crop_flag = meta_tr["crop"].to_numpy().astype(bool); crop_tags = [t for t in args.distill_crop_teachers.split(",") if t]
        Xf_t = _fe(Xtr, "zscore_window"); sums = np.zeros((len(Xtr), 3)); cnt = np.zeros(len(Xtr)); used = []
        for item in args.distill.split(","):
            tag, rng_ = item.split(":"); lo, hi = map(int, rng_.lstrip("s").split("-"))
            for sd in range(lo, hi + 1):
                ck = _glob.glob(str(ROOT / f"results/jobs/{tag}_{args.fold}_s{sd}__*/model.pt")); assert len(ck) == 1, (tag, sd, ck)
                prov = json.loads((Path(ck[0]).parent / "provenance.json").read_text())
                t_fit = {str(q) for q, _ in prov["fit_sessions"]} | {str(q) for q, _ in prov.get("validation_sessions", [])}
                s_eval = {str(r["participant"]) for r in fold["eval"]}
                assert prov["args"]["fold"] == args.fold and not (t_fit & s_eval), f"teacher {ck[0]} saw the evaluation participant"
                tm = _SM.load(torch.load(ck[0], weights_only=False), device=device); tm.net.eval()
                sel = np.ones(len(Xtr), bool) if tag in crop_tags else ~crop_flag
                idx_ = np.flatnonzero(sel)
                with torch.no_grad():
                    for i0 in range(0, len(idx_), 256):
                        ii = idx_[i0:i0 + 256]; pr = torch.softmax(tm.net(torch.as_tensor(Xf_t[ii], device=device)).float(), -1).cpu().numpy()
                        sums[ii] += pr; cnt[ii] += 1
                used.append(dict(tag=tag, seed=sd, sha256=_hl.sha256(Path(ck[0]).read_bytes()).hexdigest()[:16]))
        assert (cnt > 0).all(), "a training window has no teacher"
        soft = sums / cnt[:, None]; _KD = soft.astype(np.float32)
        acc_o = (soft[~crop_flag].argmax(1) == ytr[~crop_flag]).mean(); acc_c = (soft[crop_flag].argmax(1) == ytr[crop_flag]).mean() if crop_flag.any() else float("nan")
        log(f"R5 distillation: {len(used)} teachers {sorted({u['tag'] for u in used})}; teacher in-sample acc official {acc_o:.3f} / crop {acc_c:.3f}; mean max-prob {soft.max(1).mean():.3f}; T = 1, 0.5 CE + 0.5 KL")
        log("R5 teachers: " + json.dumps(used))
    val = stack(val_sessions_tr) if val_sessions_tr else None
    log(f"model={args.model} kind={kind} fold={args.fold} seed={args.seed} device={device} front={front} fit={len(fit_sessions)} sessions/{len(Xtr)} windows val={len(val_sessions)} sessions eval={len(eval_sessions)} sessions")
    model = StreamModel(kind, args.model, front=front, device=device, n_chans=Xtr.shape[1], n_times=Xtr.shape[2], sfreq=float(manifest["config"].get("neuro.frequency", 120.0).split(".")[0]) if isinstance(manifest["config"].get("neuro.frequency"), str) else 120.0, ch_names=manifest["channel_names"], adapt="none", channel_subset=channel_subset, model_kwargs=json.loads(args.model_kwargs))   # adaptation is switched on after fitting
    t0 = time.time(); fit_info = {}
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    try:
        if kind == "deep":
            mk = dict(model.model_kwargs); mk.setdefault("ch_names", model.ch_names) if args.model == "REVEFT" else None
            if getattr(args, "sat", "none") != "none":        # SAT: per-training-session low-rank channel transform (track2_lcm.sat)
                parts = args.sat.split(":"); mk["sat"] = dict(kind=parts[0], rank=int(parts[1]) if len(parts) > 1 else 2, si_prob=float(parts[2]) if len(parts) > 2 else 0.5, sessions=sorted(set(map(str, session_ids))))
                model.model_kwargs["sat"] = dict(mk["sat"]); log(f"SAT {mk['sat']['kind']} rank {mk['sat']['rank']} si_prob {mk['sat']['si_prob']} over {len(mk['sat']['sessions'])} training sessions")
            model.net = build_net(args.model, model.n_chans, model.n_times, model.n_classes, model.sfreq, mk)
            if args.pretrain_data != "none":
                fit_info["pretrain"] = pretrain(model, args, log, channel_subset)
            if args.train_align == "session_ea":
                model.front = "none"          # arrays are already front-ended + aligned
            fit_info = train_deep(model, Xtr, ytr, val, args, log, session_ids=session_ids, domain_ids=domain_ids, aux=aux)
            model.front = front
        elif kind == "classical":
            model.fit_classical(Xtr, ytr, session_ids=session_ids if args.model == "FBTS" else None)
        else:
            model.build_encoder(); model.fit_reve_head(Xtr, ytr)
        if val is not None and kind != "deep":
            fit_info["val_cell_ba"], _ = cell_ba(model, *val)
    except torch.cuda.OutOfMemoryError as err:
        log(f"CUDA out of memory: {err}"); sys.exit(EXIT_OOM)
    fit_seconds = time.time() - t0
    result = dict(fold=fold["fold"], fold_protocol=fold["protocol"], model=args.model, seed=args.seed, adapt=args.adapt)
    model.adapt = args.adapt; model.reset_state()
    if eval_sessions:
        loader = SessionStreamLoader(eval_sessions, as_torch=True, device=device)
        y_true, y_pred, info = predict_streams(model, loader)
        table = predictions_table(loader, y_true, y_pred)
        table.to_csv(out / "predictions.csv", index=False)
        scores = score_table(pd.read_csv(out / "predictions.csv", dtype={"participant": str, "session": str, "context": str}))
        result.update(scores)
        log(f"EVAL cell_mean={scores['cell_mean']:.4f} session_mean={scores['session_mean']:.4f} pooled={scores['pooled_balanced_accuracy']:.4f} per_participant={scores['per_participant']}")
        if not args.no_leakage_check:
            chk = leakage.run_all(model, eval_sessions[:2], as_torch=True, device=device)
            result["leakage"] = chk; log(f"LEAKAGE passed={chk['passed']}")
    result["fit"] = fit_info
    atomic_json(out / "metrics.json", result)
    torch.save(model.export(), out / "model.pt")
    prov = dict(protocol_version=PROTOCOL_VERSION, windows_manifest_sha256=sha256(WINDOWS / "manifest.json"), splits_sha256=splits["sha256"],
                fit_sessions=[(s["participant"], s["session"]) for s in fit_sessions], validation_sessions=[(s["participant"], s["session"]) for s in val_sessions],
                eval_sessions=[(s["participant"], s["session"]) for s in eval_sessions], args=vars(args), front=front, device=device, train_align=args.train_align,
                channel_subset=channel_subset, extra_sessions=[(s["participant"], s["session"]) for s in extra_sessions],
                git_commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True).stdout.strip(),
                job=dict(name=os.environ.get("T2_JOB_NAME"), config_hash=os.environ.get("T2_CONFIG_HASH"), attempt=os.environ.get("T2_ATTEMPT")),
                versions={m: __import__(m).__version__ for m in ("torch", "braindecode", "numpy", "sklearn")}, model_sha256=sha256(out / "model.pt"))
    atomic_json(out / "provenance.json", prov)
    atomic_json(out / "resources.json", dict(fit_seconds=fit_seconds, total_seconds=time.time() - t0, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                            peak_gpu_bytes=int(torch.cuda.max_memory_allocated()) if device.startswith("cuda") else 0))
    log("JOB_COMPLETE")


if __name__ == "__main__":
    main()
