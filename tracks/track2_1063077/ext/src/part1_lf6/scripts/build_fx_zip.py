"""Build Codabench submissions with jm's FX ensemble (user 2026-10-19): one self-contained submission.py =
  vendored jm zoo (JMNet + braindecode builders; external/jm_snapshot/backbone/zoo.py) + jm's FX streaming arithmetic (causal EA, AdaBN on a
  16-window chunk, T3A on JMNet-family members only, equal-weight average; external/jm_snapshot/backbone/fx.py EnsStream) [+ our lcm members
  (FBCNetLF, AdaBN 16, TTA off) averaged 50:50 with the FX probability, then prior balance 16 — our TeamModel].
Variants: fx_lf (team) and fx_only. Sources of FX members: a jm per-round cache (validation) or our trained external/fx_members/<split>.
  python scripts/build_fx_zip.py --name warmup_fx5_lf6 --fx-split warmup --lcm-jobs <6 job dirs> --r0-split warmup
  python scripts/build_fx_zip.py --name val_fx_k0p5 --fx-cache <dir with fx*.pt> --round-k 0 --round p5 --variant fx_only     (validation)
Segment members (R6): cache entries (bb, arch, sd, (a, b)) are wrapped in FXSegNet (jm SegNet); only segment A (0, 240) is kept (tags fxseg / fxsegA)."""
import argparse, hashlib, importlib.util, json, shutil, sys, zipfile
from pathlib import Path
import numpy as np, torch
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]; SNAP = ROOT / "external/jm_snapshot"; SUB = ROOT / "submissions"
TEAM_SRC = ROOT / "recipes_local/lcm_team16_lf3c3_pb/submission_notta.py"
FX5 = ("fx", "fxb", "fxc", "fxd", "fxe", "fxs")

FX_CODE = r'''
# ================= jm FX ensemble (vendored from track2_jm/backbone/fx.py EnsStream + bbcore helpers; arithmetic unchanged) =================
def _fx_inv_sqrt(R, eps=1e-6):
    w, V = torch.linalg.eigh(R); w = torch.clamp(w, min=eps * w.max(-1, keepdim=True).values)
    return (V * (1.0 / torch.sqrt(w)).unsqueeze(-2)) @ V.transpose(-1, -2)


def _fx_set_adabn(net, on, momentum=0.05):
    net.eval()
    if on:
        for m in net.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm): m.momentum = momentum; m.train()
    return net


def _fx_head_of(net):
    for name in ("linear", "final_layer"):
        h = getattr(net, name, None)
        if h is not None and hasattr(h, "weight") and h.weight.dim() == 2: return h
    return None


class FXSegNet(nn.Module):
    """Segment member (jm fx.py SegNet, unchanged): sees only samples [a, b) of the window; head exposed for T3A."""
    def __init__(self, net, a, b):
        super().__init__()
        self.net, self.a, self.b = net, a, b
        for name in ("linear", "final_layer"):
            if hasattr(net, name): setattr(self, name, getattr(net, name))

    def forward(self, x):
        return self.net(x[..., self.a:self.b])


class FXStream:
    """Causal per-session EA (n0 = 8 prior windows of the training reference R0) + AdaBN on the last 16 aligned windows per member,
    T3A prototype probabilities on JMNet-family members (t3a_mask), equal-weight probability average."""
    def __init__(self, nets, R0, device, t3a_mask, n0=8, chunk=16):
        self.t3a_mask = list(t3a_mask); self.nets0 = [n.to(device).eval() for n in nets]; self.dev, self.n0, self.chunk = device, n0, chunk
        self.R0 = torch.as_tensor(R0, dtype=torch.float32, device=device); self.reset_state()

    def reset_state(self):
        self.acc, self.t, self.buf = self.R0 * self.n0, 0, []
        self.nets, self.feat, self.sup = [], [], []
        for n0 in self.nets0:
            n = _fx_set_adabn(copy.deepcopy(n0), True); h = _fx_head_of(n); box = {}
            if h is not None: h.register_forward_hook(lambda m, i, o, box=box: box.__setitem__("f", i[0][-1].detach()))
            self.nets.append(n); self.feat.append(box)
            self.sup.append([[(-1.0, F.normalize(h.weight[c].detach().flatten(), dim=0))] for c in range(3)] if h is not None else None)

    def __deepcopy__(self, memo):
        new = self.__class__.__new__(self.__class__); memo[id(self)] = new
        new.t3a_mask, new.nets0, new.dev, new.n0, new.chunk, new.R0 = self.t3a_mask, self.nets0, self.dev, self.n0, self.chunk, self.R0
        new.reset_state(); return new

    def _fwd(self, n, xb):
        try: return n(xb)[-1]
        except ValueError:
            _fx_set_adabn(n, False); o = n(xb)[-1]; _fx_set_adabn(n, True); return o

    def _t3a(self, i, p):
        z = F.normalize(self.feat[i]["f"].flatten(), dim=0); yh = int(p.argmax()); ent = float(-(p * p.clamp_min(1e-12).log()).sum())
        s = self.sup[i][yh] + [(ent, z)]; s.sort(key=lambda e: e[0]); self.sup[i][yh] = s[:20]
        protos = torch.stack([F.normalize(torch.stack([v for _, v in self.sup[i][k]]).mean(0), dim=0) for k in range(3)])
        return torch.softmax(10 * protos @ z, -1)

    @torch.no_grad()
    def predict_proba(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
            xc = x - x.mean(-1, keepdim=True); self.acc = self.acc + xc @ xc.T / x.shape[-1]; self.t += 1
            self.buf = (self.buf + [_fx_inv_sqrt(self.acc / (self.n0 + self.t)) @ x])[-self.chunk:]; xb = torch.stack(self.buf); ps = []
            for i in range(len(self.nets)):
                p = self._fwd(self.nets[i], xb).softmax(-1)
                if self.sup[i] is not None and self.t3a_mask[i]: p = self._t3a(i, p)
                ps.append(p)
            out.append(torch.stack(ps).mean(0))
        return torch.stack(out)

    def predict(self, X):
        return self.predict_proba(X).argmax(-1).cpu().numpy().astype(int)
'''

FX_GRAPH_CODE = r'''

class FXStreamG(FXStream):
    """12 (f): same arithmetic as FXStream; once the 16-window buffer is full, each net's chunk forward is a captured CUDA graph (per session).
    BatchNorm buffers are saved before and restored after the warm-up pass so that the running statistics follow eager mode exactly."""
    _said = False

    def reset_state(self):
        super().reset_state(); self.graphs = None; self.use_graphs = torch.cuda.is_available() and str(self.dev).startswith("cuda")

    def __deepcopy__(self, memo):
        new = FXStream.__deepcopy__(self, memo); return new

    def _bn_state(self, n):
        return [(m, m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone()) for m in n.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.running_mean is not None]

    def _capture(self, xb):
        graphs = []
        for i, n in enumerate(self.nets):
            saved = self._bn_state(n); static = xb.clone(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                n(static)                                                    # warm-up (cuDNN workspaces), state restored below
            torch.cuda.current_stream().wait_stream(s)
            for m, rm, rv, nb in saved: m.running_mean.copy_(rm); m.running_var.copy_(rv); m.num_batches_tracked.copy_(nb)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = n(static)
            for m, rm, rv, nb in saved: m.running_mean.copy_(rm); m.running_var.copy_(rv); m.num_batches_tracked.copy_(nb)
            graphs.append((g, static, out))
        return graphs

    @torch.no_grad()
    def predict_proba(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
            xc = x - x.mean(-1, keepdim=True); self.acc = self.acc + xc @ xc.T / x.shape[-1]; self.t += 1
            self.buf = (self.buf + [_fx_inv_sqrt(self.acc / (self.n0 + self.t)) @ x])[-self.chunk:]; xb = torch.stack(self.buf); ps = []
            if self.use_graphs and self.graphs is None and len(self.buf) == self.chunk:
                try:
                    self.graphs = self._capture(xb)
                    if not FXStreamG._said: print("[lcm-fx] CUDA graphs captured (%d nets)" % len(self.graphs), file=sys.stderr, flush=True); FXStreamG._said = True
                except Exception as e:
                    self.use_graphs = False; self.graphs = None; print("[lcm-fx] CUDA graph capture failed, eager fallback: %r" % (e,), file=sys.stderr, flush=True)
            for i in range(len(self.nets)):
                if self.graphs is not None:
                    g, static, o = self.graphs[i]; static.copy_(xb); g.replay(); p = o[-1].softmax(-1)
                else:
                    p = self._fwd(self.nets[i], xb).softmax(-1)
                if self.sup[i] is not None and self.t3a_mask[i]: p = self._t3a(i, p)
                ps.append(p)
            out.append(torch.stack(ps).mean(0))
        return torch.stack(out)
'''

SOLVER = r'''

class Solver(CompetSolver):
    name = "lcm-fx-team"

    def load_model(self, meta):
        d = meta["submission_dir"]; cfg = json.loads((d / "config.json").read_text())
        fxw = torch.load(d / "weights_fx.pt", map_location="cpu", weights_only=False); nets = []
        for e in fxw["nets"]:
            bb, arch, sd = e[:3]; seg = tuple(e[3]) if len(e) > 3 and e[3] is not None else None
            n_in = (seg[1] - seg[0]) if seg else meta["n_times"]
            assert fxw.get("n_in") is None or fxw["n_in"][len(nets)] == n_in, ("segment width mismatch", len(nets), seg)   # FBCNet would load a wrong-width state dict silently
            n = build(bb, arch, meta["n_chans"], n_in, meta.get("ch_names"), meta["n_classes"]); n.load_state_dict(sd, strict=True)
            nets.append(FXSegNet(n, *seg) if seg else n)
        stream = (FXStreamG if cfg.get("cuda_graphs") else FXStream)(nets, fxw["R0"], meta["device"], fxw["t3a_mask"], fxw.get("n0", 8), fxw.get("chunk", 16))
        if cfg["variant"] == "fx_only":
            return stream
        members = []
        for i in range(cfg["n_members"]):
            net = FBCNetLF(n_chans=meta["n_chans"], n_outputs=meta["n_classes"], n_times=meta["n_times"], sfreq=meta.get("sfreq", 120.0), lf_channels=cfg["lf_idx"], **cfg["lf_kw"])
            net.load_state_dict(torch.load(d / f"weights_{i}.pt", map_location="cpu"), strict=True)
            members.append((MemberLag if cfg.get("lf_lagged") else Member)(net, meta["device"], cfg["k_bn"], 0))   # TTA off
        if cfg.get("class_alpha"):
            m = TeamModelCA(stream, members, cfg["k_pb"], cfg["class_alpha"])
            return StressModel(m, cfg["stress"]) if cfg.get("stress") else m
        return TeamModel(stream, members, cfg["k_pb"])


class MemberLag(Member):
    """Iteration 12 (c): one forward per window — predict with the running statistics of windows 1..t-1 while the AdaBN hooks collect window t;
    then the same shrinkage update as AdaBN.update (n/(n+k) toward the training statistics). TTA off."""
    def logits(self, Xf):
        assert tuple(self.shifts) == (0,), "MemberLag requires TTA off"
        ad = self.ops["adabn"]; t = torch.as_tensor(Xf, dtype=torch.float32, device=self.device); self.net.eval(); ad._collect = True
        with torch.inference_mode():
            z = torch.softmax(self.net(t).float(), -1)
        ad._collect = False; ad.n += 1; w = ad.n / (ad.n + ad.k)
        for L in ad.layers:
            mean = L["sum"] / ad.n; var = (L["sumsq"] / ad.n - mean * mean).clamp_min(1e-8)
            L["module"].running_mean.copy_(w * mean + (1 - w) * L["train_mean"]); L["module"].running_var.copy_(w * var + (1 - w) * L["train_var"])
        return torch.log(z.clamp_min(1e-9)).cpu().numpy()


class StressModel:
    """B42 load-test wrapper (user-approved 2026-10-20): the real model predicts every window once and its output is returned unchanged; a shadow
    copy (own per-session state, own CUDA graphs) re-runs the same window so that the total number of model calls is `factor` × the number of
    windows (deterministic schedule: floor(factor) − 1 extra calls per window plus one more on a fraction (factor mod 1) of the windows). The shadow's
    outputs are discarded → predictions are identical to the unwrapped model; the run time is that of factor × the windows."""
    def __init__(self, real, factor):
        self.real, self.factor = real, float(factor); self.shadow = copy.deepcopy(real); self.n = 0

    def reset_state(self):
        self.real.reset_state(); self.shadow.reset_state(); self.n = 0

    def __deepcopy__(self, memo):
        new = StressModel.__new__(StressModel); memo[id(self)] = new
        new.real, new.shadow, new.factor, new.n = copy.deepcopy(self.real, memo), copy.deepcopy(self.shadow, memo), self.factor, 0; return new

    def predict(self, X):
        out = self.real.predict(X); self.n += 1
        extra = int(self.factor) - 1 + (1 if (self.n * (self.factor % 1.0)) % 1.0 < (self.factor % 1.0) else 0)
        for _ in range(extra):
            self.shadow.predict(X)
        return out


class TeamModelCA(TeamModel):
    """Class-specific fusion (Iteration 11 c): p_c = (1 - a_c) p_FX,c + a_c p_lcm,c, renormalised, then prior balance."""
    def __init__(self, stream, members, k_pb=16, alpha=(0.5, 0.5, 0.5)):
        self.alpha = np.asarray(alpha, dtype=np.float64)[None]; super().__init__(stream, members, k_pb)

    def __deepcopy__(self, memo):
        new = TeamModel.__deepcopy__(self, memo); new.alpha = self.alpha; return new

    def predict(self, X):
        p_fx = self.stream.predict_proba(X).detach().cpu().numpy(); Xf = front_end(_np(X)); p_us = np.mean([np.exp(m.logits(Xf)) for m in self.members], axis=0)
        P = (1 - self.alpha) * p_fx + self.alpha * p_us; P = P / P.sum(1, keepdims=True)
        z = np.log(np.maximum(P, 1e-9)); self.pb.update(z); z = self.pb.apply(z)
        return z.argmax(1).astype(int)
'''


def lines_between(text, start_pat, end_pat):
    L = text.splitlines(); i = next(k for k, l in enumerate(L) if l.startswith(start_pat)); j = next(k for k, l in enumerate(L) if k > i and l.startswith(end_pat))
    return "\n".join(L[i:j])


def submission_source():
    zoo = (SNAP / "backbone/zoo.py").read_text()
    zoo_part = lines_between(zoo, "SFREQ = ", "# ------------------------------------------------------------------------------------------------ spaces")
    zoo_part = zoo_part.replace('    if name == "reve":\n        import common as C                                         # sim/common.py (REVE wrapper used by the leaderboard)\n        return C.SUB.ReveWrap(n_classes, ch_names)\n', "")
    assert "import common" not in zoo_part
    team = TEAM_SRC.read_text()
    ours_lf = lines_between(team, "def _bandpass_fir", "def _inv_sqrt")
    ours_rest = lines_between(team, "class PriorBalance", "def _build")
    head = '"""lcm FX submission: jm FX ensemble (vendored) [+ lcm FBCNetLF members, 50:50, prior balance]. Built by scripts/build_fx_zip.py."""\n'
    imports = "import copy, json, math, sys\nimport numpy as np\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom benchmark_utils.base_solver import CompetSolver\n\n"
    return head + imports + "# ================= jm zoo (vendored from track2_jm/backbone/zoo.py) =================\n" + zoo_part + "\n\n" + FX_CODE + FX_GRAPH_CODE + \
        "\n\n# ================= lcm members (from our team submission) =================\n" + ours_lf + "\n\n" + ours_rest + SOLVER


def r0_for(X_train, sess):
    sys.path.insert(0, str(SNAP / "backbone")); import bbcore as B
    return B.prepare_train(np.asarray(X_train, dtype=np.float32), np.asarray(sess), "ea")[1]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--variant", default="fx_lf", choices=["fx_lf", "fx_only"])
    ap.add_argument("--fx-split", default=None); ap.add_argument("--fx-cache", default=None); ap.add_argument("--round-k", type=int, default=None); ap.add_argument("--round", default=None)
    ap.add_argument("--lcm-jobs", nargs="*", default=[]); ap.add_argument("--lcm-round-dir", default=None); ap.add_argument("--r0-split", default=None); ap.add_argument("--fx-tags", default=",".join(FX5)); ap.add_argument("--class-alpha", default=None, help="e.g. 0.5,0.25,0.25 (MI, SUB, WORD)"); ap.add_argument("--lf-lagged", action="store_true", help="12 (c) one-pass AdaBN in the LF members"); ap.add_argument("--cuda-graphs", action="store_true", help="12 (f) CUDA graphs for the FX chunk forwards"); ap.add_argument("--stress", type=float, default=0.0, help="B42 load-test factor (predictions unchanged)")
    a = ap.parse_args(); out = SUB / a.name; out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SNAP / "backbone")); import fx as FXM
    spec = importlib.util.spec_from_file_location("rl", ROOT / "scripts/recipe_local.py"); RL = importlib.util.module_from_spec(spec); spec.loader.exec_module(RL)
    if a.fx_split:
        cfs = [ROOT / "external/fx_members" / a.fx_split / f"{t}.pt" for t in a.fx_tags.split(",")]
    else:
        cfs = [Path(a.fx_cache) / f"{t}_proteus_k{a.round_k}_{a.round}.pt" for t in a.fx_tags.split(",")]
    nets = []
    for c in cfs:
        for e in torch.load(c, map_location="cpu", weights_only=False):
            seg = tuple(int(v) for v in e[3]) if len(e) > 3 and e[3] is not None and e[3] != "view" else None
            assert not (len(e) > 3 and e[3] == "view"), "halfmask (view) members are not supported"
            if seg is not None and seg != (0, 240): continue                 # segment A only (R6); jm's B members are known to hurt
            nets.append((e[0], e[1], e[2], seg))
    t3a_mask = [n[0] == "jmnet" for n in nets]; n_in = [(n[3][1] - n[3][0]) if n[3] else 480 for n in nets]
    if a.r0_split:                                                   # training split of the members (EA reference)
        sys.path.insert(0, str(ROOT / "src")); from track2_lcm.official_windows import load_manifest, load_session
        ex = {"warmup": {"P04", "P09"}, "all14": set(), "srow": set()}[a.r0_split]; X, S = [], []
        for f in load_manifest()["files"]:
            if f["participant"] in ex: continue
            if a.r0_split == "srow" and str(f["session"]) != "1": continue
            z = load_session(f["participant"], f["session"]); X.append(z["X"]); S += [f"{f['participant']}_s{f['session']}"] * len(z["y"])
        R0 = r0_for(np.concatenate(X), S)
    else:
        X, M, ch = RL.load_dataset("proteus"); rnd = RL.rounds("proteus")[a.round]; tr, te = RL.round_sets(M, rnd); R0 = r0_for(np.asarray(X[tr]), M.sess.values[tr])
    torch.save(dict(nets=nets, t3a_mask=t3a_mask, n_in=n_in, R0=torch.as_tensor(R0, dtype=torch.float32), n0=8, chunk=16), out / "weights_fx.pt")
    files = ["submission.py", "config.json", "weights_fx.pt"]; cfg = dict(variant=a.variant)
    if a.variant == "fx_lf":
        if a.lcm_round_dir:                                           # members of a local jm-protocol round (validation)
            src = Path(a.lcm_round_dir); ck = torch.load(src / "weights.pt", map_location="cpu", weights_only=False); n = ck["n_members"]
            for i in range(n): shutil.copy(src / f"weights_{i}.pt", out / f"weights_{i}.pt"); files.append(f"weights_{i}.pt")
            cfg.update(n_members=n, lf_idx=ck["lf_idx"], lf_kw=ck["lf_kw"], k_bn=ck["k_bn"], k_pb=ck["k_pb"])
        else:                                                         # our trained jobs (results/jobs/<job>/model.pt)
            from track2_lcm.stream_model import StreamModel
            mk = None
            for i, j in enumerate(a.lcm_jobs):
                m = StreamModel.load(torch.load(Path(j) / "model.pt", weights_only=False), device="cpu"); torch.save(m.net.state_dict(), out / f"weights_{i}.pt"); files.append(f"weights_{i}.pt")
                kw = dict(m.model_kwargs); mk = mk or kw
            lf_idx = mk.pop("lf_channels"); cfg.update(n_members=len(a.lcm_jobs), lf_idx=lf_idx, lf_kw=mk, k_bn=16, k_pb=16)
    cfg.update(lf_lagged=True) if a.lf_lagged else None
    cfg.update(cuda_graphs=True) if a.cuda_graphs else None
    cfg.update(stress=a.stress) if a.stress else None
    cfg.update(class_alpha=[float(v) for v in a.class_alpha.split(",")]) if a.class_alpha else None; (out / "config.json").write_text(json.dumps(cfg, indent=1)); (out / "submission.py").write_text(submission_source())
    zp = SUB / f"{a.name}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files: z.write(out / f, arcname=f)
    rec = dict(name=a.name, variant=a.variant, fx_sources=[str(c.relative_to(ROOT)) if str(c).startswith(str(ROOT)) else str(c) for c in cfs], fx_members=len(nets),
               t3a_members=int(sum(t3a_mask)), segment_members=int(sum(n[3] is not None for n in nets)), lcm_jobs=a.lcm_jobs or None, lcm_round_dir=a.lcm_round_dir, r0=("split " + a.r0_split) if a.r0_split else f"round k{a.round_k} {a.round}",
               files={f: sha(out / f) for f in files}, zip_sha256=sha(zp), provenance="FX members " + (f"external/fx_members/{a.fx_split} (see <tag>.json)" if a.fx_split else "jm per-round cache"))
    (out / "RECEIPT.json").write_text(json.dumps(rec, indent=1)); print(json.dumps(rec)[:600])


if __name__ == "__main__":
    main()
