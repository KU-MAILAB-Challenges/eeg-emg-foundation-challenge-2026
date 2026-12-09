"""Package the best model (fxallx16 + TTA v2a) as a Codabench Track 02 submission folder / ZIP (2026-10-26).

  python final_pack.py --round all --out ../submission/final_v2a [--zip ../deliverables/PROTEUS_final_v2a.zip]
  python final_pack.py --round p1 --k 0 --out /tmp/x          (a leaderboard job: used to verify the package exactly
                                                               reproduces the streamed leaderboard result)
The inference code is not re-typed: every class / function the streaming model needs is cut verbatim (AST source
segments) from the files that produced the leaderboard results (bbcore.py, fx.py, xform.py, scripts/fx_tslr.py) into
final_lib.py; zoo.py, tta_core.py and tta_ops.py are copied unchanged. Only two pieces are new: the classical members'
logistic regression is applied with numpy (coef / intercept instead of an sklearn pickle, so no sklearn version
dependency), and FinalStream = fx.EnsStream's causal EA + AdaBN front end + tta_stream.StreamTTA's adapter call.
Members (65, in fx3.py order): FX caches fx fxb fxc fxd fxe fxW1 fxW2 fxW3 fxs fxw fxseg fxseg2 fxpA, 12 deep transform
members, 4 classical members; group weights full 1, A 0.3, B 0.15, pA 0.15, W 0.5, XD 0.75, XC 0.75; TTA pipeline v2a.
"""
import argparse, ast, pickle, shutil, sys, textwrap, zipfile
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
FX_CACHE = ROOT / "results" / "fx_cache"; NETCACHE = ROOT / "results" / "xform" / "cache"
TAGS = "fx,fxb,fxc,fxd,fxe,fxW1,fxW2,fxW3,fxs,fxw,fxseg,fxseg2,fxpA".split(",")
XF12 = "spec2d,spec2d-s1,spec2d-s2,spec2d-s3,spec2d-s4,cwt2d,cwt2d-s1,cwt2d-s2,dgcnn,dgcnn-s1,dgcnn-s2,deseq".split(",")
XC4 = "ts_ss,psd_ss,fbcsp_ss,icoh_ss".split(",")
GW = {"full": 1.0, "A": 0.3, "B": 0.15, "pA": 0.15, "W": 0.5, "XD": 0.75, "XC": 0.75}
PIPELINE = "v2a"


def segments(path, names):
    src = Path(path).read_text(); tree = ast.parse(src); out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            seg = ast.get_source_segment(src, node)
            deco = "".join("@" + ast.get_source_segment(src, d) + "\n" for d in node.decorator_list)
            out[node.name] = deco + seg
    missing = set(names) - set(out)
    if missing: raise KeyError(f"{path}: {missing}")
    return [out[n] for n in names]


NEW_CODE = '''

# ------------------------------------------------------------------------------------------------ new (final_pack.py)
DEEP = {"spec2d": Spec2D, "cwt2d": CWT2D, "dgcnn": DGCNN, "deseq": DESeq}


class ClassicalNP(nn.Module):
    """xform.ClassicalMember with the logistic regression applied in numpy (softmax(z @ coef.T + intercept), which is
    sklearn's multinomial predict_proba). State (causal running standardisation) lives in the module, so the per-session
    deepcopy resets it."""
    def __init__(self, m):
        super().__init__(); self.m = m; self.n, self.s1, self.s2 = 0, 0.0, 0.0

    def forward(self, xb):
        m = self.m; f = feat_classical(m["name"], xb[-1:].detach().double().cpu().numpy(), m["ctx"])[0]
        if m["ss"]:
            n0 = 8.0; self.n += 1; self.s1 = self.s1 + f; self.s2 = self.s2 + f ** 2
            mu = (n0 * m["mu0"] + self.s1) / (n0 + self.n); var = (n0 * (m["sd0"] ** 2 + m["mu0"] ** 2) + self.s2) / (n0 + self.n) - mu ** 2
            z = (f - mu) / np.sqrt(np.clip(var, 1e-12, None))
        else: z = (f - m["mu0"]) / m["sd0"]
        a = z @ m["coef"].T + m["intercept"]; a = a - a.max(); p = np.exp(a) / np.exp(a).sum()
        return torch.log(torch.as_tensor(np.clip(p, 1e-8, None), dtype=torch.float32, device=xb.device)).expand(len(xb), 3)


class FinalStream:
    """fx.EnsStream's front end (per session: causal Euclidean alignment with an n0 = 8 prior, AdaBN on a buffer of the
    last 16 aligned windows, head-input hooks) feeding tta_core.Adapter (pipeline v2a), as tta_stream.StreamTTA."""
    def __init__(self, nets, R0, device, info, spec, n0=8, chunk=16, perm=None):
        self.dev, self.n0, self.chunk = device, n0, chunk
        self.perm = None if perm is None else torch.as_tensor(perm, dtype=torch.long, device=device)   # input channel -> training order
        self.nets0 = [n.to(device).eval() for n in nets]; self.R0 = torch.as_tensor(R0, dtype=torch.float32, device=device)
        heads = {i: head_of(n) for i, n in enumerate(self.nets0)}
        info = dict(info, W0={i: T.normalize(h.weight.detach().double().cpu().numpy()) for i, h in heads.items() if h is not None})
        self.info = info; self.adapter = T.Adapter(info, spec); self.reset_state()

    def reset_state(self):
        self.acc, self.t, self.buf, self.nets, self.feat = self.R0 * self.n0, 0, [], [], []
        for n0 in self.nets0:
            n = set_adabn(copy.deepcopy(n0), True); h = head_of(n); box = {}
            if h is not None: h.register_forward_hook(lambda m, i, o, box=box: box.__setitem__("f", i[0][-1].detach()))
            self.nets.append(n); self.feat.append(box)
        self.adapter.reset()

    def _fwd(self, n, xb):
        try: return n(xb)[-1]
        except ValueError:
            set_adabn(n, False); o = n(xb)[-1]; set_adabn(n, True); return o

    @torch.no_grad()
    def predict(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
            if self.perm is not None: x = x[self.perm]
            xc = x - x.mean(-1, keepdim=True); self.acc = self.acc + xc @ xc.T / x.shape[-1]; self.t += 1
            self.buf = (self.buf + [_inv_sqrt(self.acc / (self.n0 + self.t)) @ x])[-self.chunk:]; xb = torch.stack(self.buf)
            P = torch.stack([self._fwd(n, xb).softmax(-1) for n in self.nets]).double().cpu().numpy()
            Z = {i: T.normalize(self.feat[i]["f"].flatten().double().cpu().numpy()) for i in self.info["W0"]}
            out.append(int(self.adapter.step(P, Z).argmax()))
        return torch.as_tensor(out, device=self.dev)


def build(spec, n_chans, n_times):
    kind = spec[0]
    if kind == "zoo":
        _, bb, arch, sd, wrap = spec
        n = zoo.build(bb, arch, n_chans, (wrap[1] - wrap[0]) if isinstance(wrap, tuple) else n_times, None); n.load_state_dict(sd)
        return SegNet(n, *wrap) if isinstance(wrap, tuple) else ViewNet(n) if wrap == "view" else n
    if kind == "xf":
        _, name, sd = spec; n = DEEP[name](n_chans, n_times); n.load_state_dict(sd); return n
    if kind == "xc": return ClassicalNP(spec[1])
    raise KeyError(kind)


def load(path, meta):
    import warnings
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if (meta.get("n_chans"), meta.get("n_times")) != (ck["n_chans"], ck["n_times"]):
        warnings.warn(f"meta reports {meta.get('n_chans')} x {meta.get('n_times')}; the members expect {ck['n_chans']} x {ck['n_times']} windows")
    perm, names, train = None, [str(c) for c in (meta.get("ch_names") or [])], list(ck.get("ch_names") or [])
    if names and train and names != train:
        if sorted(names) == sorted(train): perm = [names.index(c) for c in train]          # reorder the input to the training order
        else: warnings.warn("meta ch_names differ from the training montage; channels are used in the given order")
    nets = [build(s, ck["n_chans"], ck["n_times"]).eval() for s in ck["members"]]
    info = dict(w=np.asarray(ck["w"], dtype=np.float64), mask=np.asarray(ck["mask"], dtype=bool), kinds=np.asarray(ck["kinds"]).astype(str))
    return FinalStream(nets, ck["R0"], meta["device"], info, ck["pipeline"], n0=ck["n0"], chunk=ck["chunk"], perm=perm)
'''

SUBMISSION = '''"""Track 02 final submission: 65-member ensemble with causal, label-free per-session adaptation (see README.md).
Inference only; all members were trained offline (backbone/final_train.py) on all public PROTEUS sessions."""
import sys
from pathlib import Path
from benchmark_utils.base_solver import CompetSolver


class Solver(CompetSolver):

    name = "FX65-TTAv2a"
    requirements = ["pip::braindecode"]

    def load_model(self, meta):
        d = Path(meta["submission_dir"])
        if str(d) not in sys.path: sys.path.insert(0, str(d))
        import final_lib
        return final_lib.load(d / "final_members.pt", meta)
'''


DATA_LINE = {
    "all": "- Data: the public PROTEUS release only (all 10 participants, all 14 sessions; the official 41-channel, 120 Hz,\n  cue+1–5 s windows). **No external data, no pretrained models.**",
    "wu": "- Data (warm-up build): the public PROTEUS release WITHOUT the warm-up test participants P04 and P09 (official split\n  `test`), i.e. the 8 participants of the `train` and `val` splits, all their sessions (1,900 official 41-channel,\n  120 Hz, cue+1–5 s windows). **No external data, no pretrained models.**"}


def make_lib(out, rnd="all"):
    out.mkdir(parents=True, exist_ok=True)
    for f in ("zoo.py", "tta_core.py", "tta_ops.py"): shutil.copy(HERE / f, out / f)
    parts = ['"""Inference code of the final submission, cut verbatim from bbcore.py, fx.py and xform.py (final_pack.py)."""',
             "import copy\nimport numpy as np, torch, torch.nn as nn, torch.nn.functional as F\nimport zoo\nimport tta_core as T",
             "FS = 120.0; BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]"]
    parts += segments(HERE / "bbcore.py", ["_inv_sqrt", "set_adabn"])
    parts += segments(HERE / "fx.py", ["head_of", "SegNet", "ViewNet"])
    parts += segments(HERE / "xform.py", ["band_masks", "Analytic", "TF2D", "Spec2D", "CWT2D", "de_feats", "DGCNN", "DESeq", "np_analytic", "feat_classical"])
    (out / "final_lib.py").write_text("\n\n\n".join(parts) + NEW_CODE)
    ts = segments(ROOT / "scripts" / "fx_tslr.py", ["feats"])
    (out / "fx_tslr.py").write_text('"""filter-bank tangent-space features (verbatim from scripts/fx_tslr.py)."""\nimport numpy as np\n'
                                    "from scipy.signal import butter, sosfiltfilt\nBANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]; FS = 120.0\n"
                                    'SOS = [butter(4, b, btype="band", fs=FS, output="sos") for b in BANDS]\nIU = None\n\n\n' + ts[0] + "\n")
    (out / "submission.py").write_text(SUBMISSION)
    txt = (HERE / "final_README.md").read_text(); key = DATA_LINE["all"]
    assert key in txt, "README data line changed"
    (out / "README.md").write_text(txt.replace(key, DATA_LINE.get(rnd, key)))


def members(k, rnd):
    specs, kinds, grp, names = [], [], [], []
    for t in TAGS:
        ck = torch.load(FX_CACHE / f"{t}_proteus_k{k}_{rnd}.pt", map_location="cpu", weights_only=False)
        for i, e in enumerate(ck):
            wrap = (e[3] if len(e) > 3 else None); wrap = tuple(wrap) if isinstance(wrap, (tuple, list)) else wrap
            specs.append(("zoo", e[0], dict(e[1]), e[2], wrap)); kinds.append(e[0]); names.append(f"{t}:{i}:{e[0]}")
            grp.append("pA" if t == "fxpA" else "W" if t.startswith("fxw") else ("full" if not isinstance(wrap, tuple) else {0: "A", 240: "B"}.get(wrap[0], "other")))
    mask = [kd == "jmnet" for kd in kinds]
    for v in XF12:
        sd = torch.load(NETCACHE / f"{v}_k{k}_{rnd}.pt", map_location="cpu"); specs.append(("xf", v.partition("-s")[0], sd))
        kinds.append("xf"); grp.append("XD"); mask.append(True); names.append(f"xf:{v}")
    for v in XC4:
        m = pickle.loads((NETCACHE / f"xc_{v}_{rnd}.pkl").read_bytes()); clf = m["clf"]
        assert list(clf.classes_) == [0, 1, 2]
        z = np.random.default_rng(0).normal(size=(5, clf.coef_.shape[1])); a = z @ clf.coef_.T + clf.intercept_
        assert np.allclose(np.exp(a) / np.exp(a).sum(1, keepdims=True), clf.predict_proba(z), atol=1e-10)   # numpy == sklearn
        specs.append(("xc", dict(name=m["name"], ss=m["ss"], ctx=m["ctx"], mu0=m["mu0"], sd0=m["sd0"], coef=clf.coef_.copy(), intercept=clf.intercept_.copy())))
        kinds.append("xc"); grp.append("XC"); mask.append(False); names.append(f"xc:{v}")
    n_ = {g: grp.count(g) for g in set(grp)}; w = [GW[g] / n_[g] for g in grp]
    return specs, kinds, grp, names, mask, w


def pack(k, rnd, out, R0):
    make_lib(out, rnd); specs, kinds, grp, names, mask, w = members(k, rnd)
    torch.save(dict(members=specs, kinds=kinds, grp=grp, names=names, mask=mask, w=w, R0=np.asarray(R0, dtype=np.float32), n0=8, chunk=16,
                    pipeline=PIPELINE, n_chans=41, n_times=480, round=rnd, k=k,
                    ch_names=__import__("json").loads((ROOT / "results" / "analysis" / "ch_names.json").read_text())), out / "final_members.pt")
    return len(specs), {g: grp.count(g) for g in sorted(set(grp))}


def train_R0(rnd):
    """prior covariance of the causal EA = mean covariance of the training windows (bbcore.prepare_train)."""
    sys.path.insert(0, str(HERE)); import bbcore as B, final_train  # noqa: F401  (final_train patches round 'all')
    X, M, ch = B.load("proteus"); C = B.C
    r = {"round": rnd, "U": []} if rnd in ("all", "wu") else next(x for x in C.rounds("proteus", "main") if x["round"] == rnd)
    tr, _, _ = C.round_sets(M, r); return B.prepare_train(X[tr], M.sess.values[tr], "ea")[1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--round", default="all"); ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--out", required=True); ap.add_argument("--zip", default=None); a = ap.parse_args()
    out = Path(a.out); n, g = pack(a.k, a.round, out, train_R0(a.round)); print(f"packed {n} members {g} -> {out}")
    if a.zip:
        z = Path(a.zip); z.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
            for p in sorted(out.iterdir()):
                if p.is_file() and p.suffix in (".py", ".pt", ".md"): f.write(p, p.name)
        print(f"zip {z} ({z.stat().st_size / 1e6:.1f} MB)")
