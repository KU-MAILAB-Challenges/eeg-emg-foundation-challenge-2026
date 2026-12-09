"""Package "R4" = R3 (final_pack6.py: v4a + p1a + routing R2 + E1 + SP) + the two S2 bundles adopted by the pre-registered held-out
test (results/xform/s2/final/PREREG.md, docs/WIN_PLAN_1114.md S2) as a Codabench Track 02 submission (2026-11-14).
Extends final_pack6.py without changing it.

  A1  `s2a_G1c` (xs2a_core.py), bundle vote 0.5 = 0.25 each, both with a LINEAR HEAD (kind fbcnet -> personal heads PHead and, in
      routed sessions, the seeded personal heads; NOT part of the model-feature identity, which stays R2's):
        L_sl8_raw_wh2  unaligned window -> 41 channels x 8 half-second bin means -> causal session mean removal + spatial whitening
                       of the slow values (session covariance, shrinkage 0.2, training prior n0 = 8) -> logistic regression
        N_bil_c        EA window -> 8 Hz low-pass, 20 Hz -> causal standardisation (one scale per channel), clip +-8 -> 5 bilinear nets
                       (8 spatial filters x 8 time bins), exported as ONE linear head on the 320 concatenated features
  C1  `s2c_gW8` (xs2c_screen.py / xs2c_feat*.py), bundle vote 1.0 = 0.125 each, vote-only (kind xc): microstate-type occupancy
      statistics (vq_mid_4, vqt_mid_6, msb6, vqc_alpha_8, vq_beta_4) and band-envelope dynamics (env_slope, env_acf, env_stat) of the
      EA window -> causal standardisation, clip +-6 -> logistic regression.
Votes are the registered ones; nothing is tuned here.

Member models: for a leaderboard round the model files written by the dump builds (results/xform/s2/{a,c}/models) are used as they
are and the re-training here is only compared with them (`train --round p1`); for "all" the same training code is run on every
public session (the training half of xs2a_core.prep / build_member and xs2c_screen.build_one, line by line).
Inference code: transform / whitening of A1 and the feature blocks of C1 are cut verbatim (AST segments) into a1_feats.py and
c1_feats.py; the streaming step of A1 follows xs2a_stream.SlowStream.step; classifiers are applied in numpy / as a linear layer.
The 8 C1 members share one feature context (FFT, analytic signals) per window, as xs2c_screen.timeit does.

  python final_pack7.py train  --round all|p1 [--workers 10]                     member models -> results/xform/s4/models/
  python final_pack7.py pack   --round all --out ../submission/final_v4a_p1a_r4 [--alpha 0.1] [--k 0]
  python final_pack7.py tables --round all --out ../submission/final_v4a_p1a_r4 [--k 0] [--feats f.npz]      (GPU)
  python final_pack7.py zip    --out ../submission/final_v4a_p1a_r4 --zip ../deliverables/PROTEUS_final_v4a_p1a_r4.zip
"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import final_pack5 as P5, final_pack6 as P6                         # noqa: E402
S4 = ROOT / "results" / "xform" / "s4"; MODELS = S4 / "models"; S2A = ROOT / "results" / "xform" / "s2" / "a" / "models"; S2C = ROOT / "results" / "xform" / "s2" / "c" / "models"
A1M = ["L_sl8_raw_wh2", "N_bil_c"]; C1M = json.loads((ROOT / "results" / "xform" / "e" / "s2c_gW8" / "members.json").read_text()); VOTE = {"A1": 0.5, "C1": 1.0}

NEW_CODE7 = '''

# ------------------------------------------------------------------------------------------------ new (final_pack7.py)
import a1_feats, c1_feats  # noqa: E402  (verbatim transform / feature code of xs2a_core.py and xs2c_feat.py / xs2c_feat2.py)

_RAW7 = [None]                                                      # newest raw window (training channel order) for the unaligned-input member
_C1_AUX = {}                                                        # block name -> templates fitted on the training participants
_C1_CTX = {}                                                        # alignment -> (hash of the window, feature context shared by the C1 members)
_predict4 = FinalStream4.predict


def _predict7(self, X):
    """FinalStream4.predict, one window at a time, keeping the raw window for the member that reads the unaligned signal."""
    out = []
    for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
        _RAW7[0] = x if self.perm is None else x[self.perm]; out.append(_predict4(self, x[None]))
    return torch.cat(out)


FinalStream4.predict = _predict7


class SlowPathNP(nn.Module):
    """slow-path member of bundle A1 (xs2a_core.py; the per-window step is xs2a_stream.SlowStream.step): signed low-frequency values
    of the newest window (unaligned or EA) -> causal session standardisation / whitening with the training prior (n0 = 8) -> features
    (flattened values, or the spatial-filter x time-bin features of the bilinear nets) -> linear head (`linear`), so that the stream
    records its input as the member's head feature. State lives in the module (reset by the per-session copy)."""
    def __init__(self, m):
        super().__init__(); self.m = m; self.n = 0; self.cs = 0.0; self.cs2 = 0.0; self.cacc = None
        self.linear = nn.Linear(m["W"].shape[1], 3).double()
        with torch.no_grad(): self.linear.weight.copy_(torch.as_tensor(m["W"])); self.linear.bias.copy_(torch.as_tensor(m["b"]))

    def forward(self, xb):
        m = self.m; inp = m["inp"]; N0 = a1_feats.N0; mode = inp.get("std", "ft"); mu0 = m["mu0"]
        x = (_RAW7[0] if inp.get("align", "ea") == "raw" else xb[-1]).detach().cpu().numpy().astype(np.float32).astype(np.float64)
        z = a1_feats.transform(inp, x[None], m["ch"])[0]; self.n += 1; n = self.n; self.cs = self.cs + z; mu = (N0 * mu0 + self.cs) / (N0 + n)
        if mode.startswith("wh"):
            gam, pw = a1_feats._whpar(mode); tp = z.shape[-1]
            if self.cacc is None: self.cacc = N0 * (m["S0"] + mu0 @ mu0.T / tp)
            self.cacc = self.cacc + z @ z.T / tp; zs = a1_feats._isqrt(self.cacc / (N0 + n) - mu @ mu.T / tp, gam, pw) @ (z - mu)
        else:
            self.cs2 = self.cs2 + z ** 2; v2 = (N0 * (m["sd0"] ** 2 + mu0 ** 2) + self.cs2) / (N0 + n) - mu ** 2
            if mode == "ch": v2 = v2.mean(-1, keepdims=True)
            zs = (z - mu) / np.sqrt(np.clip(v2, 1e-12, None))
        clip = inp.get("clip")
        if clip: zs = np.clip(zs, -clip, clip)
        zs = zs.astype(np.float32)
        if m.get("sp") is not None:                                  # bilinear nets: spatial filters (F, C), then the mean of nb equal time bins
            f = np.concatenate([(Wk @ zs).reshape(len(Wk), m["nb"], -1).mean(-1).reshape(-1) for Wk in m["sp"]]).astype(np.float64)
        else: f = zs.reshape(-1).astype(np.float64)
        p = torch.softmax(self.linear(torch.as_tensor(f, dtype=torch.float64, device=xb.device)[None])[0], -1)
        return torch.log(p.clamp_min(1e-8)).float().expand(len(xb), 3)


class MapNP(_StdNP):
    """member of bundle C1 (xs2c_screen.py): feature blocks of the newest EA window (float32, as the scored dumps) -> causal
    standardisation with the training prior, clipped at +-6 -> numpy logistic regression; vote-only (no head). The members share
    one feature context per window (FFT, analytic band signals, field-power maps)."""
    def __init__(self, m):
        super().__init__(m); _C1_AUX.update(m["aux"])

    def forward(self, xb):
        m = self.m; x = xb[-1:].detach().double().cpu().numpy(); h = hash(x.tobytes()); c = _C1_CTX.get(m["align"])
        if c is None or c[0] != h: c = (h, c1_feats.Ctx(x, m["ch"], None, _C1_AUX)); _C1_CTX[m["align"]] = c
        f = np.concatenate([c1_feats.BLOCKS[b](c[1]) for b in m["blocks"]], 1)[0].astype(np.float32).astype(np.float64)
        z = np.clip(self._z(f), -m["clip"], m["clip"]); a = z @ m["coef"].T + m["intercept"]; a = a - a.max(); p = np.exp(a) / np.exp(a).sum()
        return torch.log(torch.as_tensor(np.clip(p, 1e-8, None), dtype=torch.float32, device=xb.device)).expand(len(xb), 3)


_build6 = build


def build(spec, n_chans, n_times):
    if spec[0] == "a1": return SlowPathNP(spec[1])
    if spec[0] == "c1": return MapNP(spec[1])
    return _build6(spec, n_chans, n_times)
'''

README_NEW7 = """8. **Second group of members with information the power / covariance members do not have** (pre-registered held-out test,
   2026-11-14; `final_lib.SlowPathNP`, `final_lib.MapNP`, `a1_feats.py`, `c1_feats.py`), causal per-session statistics as above:
   - *slow path, whitened* (2 members, vote 0.25 each, both with a linear head -> personal heads of step 5 and seeded heads of
     step 6; not used for the identification): (a) the 41 x 8 half-second bin means of the unaligned window after removing the
     running session mean and whitening with the running session covariance of the slow values (shrinkage 0.2), logistic
     regression; (b) the EA window low-passed at 8 Hz (20 Hz sampling), standardised with one running scale per channel, read by
     5 bilinear nets (8 spatial filters x 8 time bins) whose averaged logits are one linear head on 320 features.
   - *instantaneous-map and envelope dynamics* (8 vote-only members, total vote 1.0): for every sample the scalp map is assigned
     to the closest of k templates fitted on the training participants (real maps in 2-20 Hz with k = 4 and 6, beta-band maps
     with k = 4 and 6, complex alpha-band maps with k = 8) and the window is described by occupancy, occurrence rate, match
     quality, transitions and the post - pre feedback change; three more members describe band envelopes (pre / post feedback
     slopes, autocorrelation, distribution shape). Logistic regression on the standardised features (clipped at +-6).
"""


# ------------------------------------------------------------------------------------------------- member models
def _round(C, rnd_name):
    return {"round": rnd_name, "U": [], "partition": 0} if rnd_name in ("all", "wu") else next(r for r in C.rounds("proteus", "main") if r["round"] == rnd_name)


def train_a1(name, rnd_name, k=0):
    """training half of xs2a_core.prep + build_member (same functions) for any round incl. the pseudo-round 'all'; the model file has
    the format of the dump builds (xs2a_core.build_member(save_model=True))."""
    import torch, bbcore as B, final_train, xs2a_core as K, xs2a_cfgs as CF  # noqa: F401  (final_train patches C.round_sets: 'all')
    torch.set_num_threads(1); K.E1._limit(); X, M, ch = B.load("proteus"); C = B.C; rnd = _round(C, rnd_name); cfg = CF.CFGS[name]; spec = cfg["inp"]
    tr, _, _ = C.round_sets(M, rnd); sess = M.sess.values[tr]; align = spec.get("align", "ea"); mode = spec.get("std", "ft")
    Xa, prior = K.E1.align_train(X[tr], sess, align); Ztr, st = K.std_train(K.transform(spec, Xa, ch), sess, mode); clip = spec.get("clip")
    if clip: Ztr = np.clip(Ztr, -clip, clip)
    D = dict(Ztr=Ztr.astype(np.float32), y=M.y.values[tr].astype(int), sess=sess, subj=M.subject.values[tr], iface=M.iface.values[tr], Zte=Ztr[:8].astype(np.float32), prior=prior, st=st)
    if cfg["model"] == "lin": _, _, W, b, info = K.fit_lin(cfg, D); nets = None
    else: _, _, W, b, nets = K.fit_net(cfg, D, k, "cpu"); info = {}
    extra = {}
    if nets is not None:
        for i, net in enumerate(nets): extra.update({f"net{i}:{kk}": v.detach().cpu().numpy() for kk, v in net.state_dict().items()})
    if len(st) > 2: extra["S0"] = st[2]
    MODELS.mkdir(parents=True, exist_ok=True); f = MODELS / f"a1_{name}_k{k}_{rnd_name}.npz"
    np.savez(f, cfg=json.dumps(cfg), W=W, b=b, prior=prior if prior is not None else np.zeros(0), mu0=st[0], sd0=st[1], ch=np.array(ch), n_train=len(tr), **extra)
    msg = f"a1:{name} k{k} {rnd_name}: n {len(tr)}, d {W.shape[1]}, {info}"; old = S2A / f"{name}_k{k}_{rnd_name}.npz"
    if old.exists():                                                 # a leaderboard round: the dump build's own model
        o = np.load(old, allow_pickle=False); z = np.load(f, allow_pickle=False); keys = [q for q in o.files if q not in ("cfg", "ch")]
        msg += " | vs the dump model: " + ", ".join(f"max |d {q}| {np.abs(np.asarray(o[q], np.float64) - np.asarray(z[q], np.float64)).max() if o[q].size else 0.0:.2e}" for q in keys if not q.startswith("net")) + \
               (f", nets max |d| {max(np.abs(o[q] - z[q]).max() for q in keys if q.startswith('net')):.2e}" if nets is not None else "")
    return msg


def train_c1(name, rnd_name):
    """training half of xs2c_screen.build_one (alignment, template fits, feature blocks, per-session standardisation, classifier)
    for any round incl. 'all'; the model pickle has the format of the dump builds."""
    import bbcore as B, final_train, xe1_conn as E1, xs2c_screen as S, xs2c_feat as F  # noqa: F401
    E1._limit(); X, M, ch = B.load("proteus"); C = B.C; rnd = _round(C, rnd_name); cfg = S.parse(name); assert cfg["align"] == "ea" and not cfg["head"] and not set(cfg["blocks"]) & F.RAW_ONLY
    tr, _, _ = C.round_sets(M, rnd); sess = M.sess.values[tr]; y = M.y.values[tr]; Xa, prior = E1.align_train(X[tr], sess, cfg["align"]); Xa = Xa.astype(X.dtype); parts, aux = [], {}
    for b in cfg["blocks"]:
        a = F.FITS[b](Xa.astype(np.float64), ch) if b in F.FITS else None
        parts.append(F.compute([b], Xa, ch, Xraw=X[tr], aux={b: a})[b])
        if a is not None: aux[b] = a
    Ftr = np.concatenate(parts, 1).astype(np.float64); mu0, sd0 = Ftr.mean(0), Ftr.std(0) + 1e-6
    for s_ in np.unique(sess):
        i = sess == s_; Ftr[i] = np.clip((Ftr[i] - Ftr[i].mean(0)) / (Ftr[i].std(0) + 1e-6), -S.CLIP, S.CLIP)
    clf, info = E1.fit_clf(cfg["clf"], Ftr, y, M.subject.values[tr])
    m = dict(name=name, cfg=cfg, mu0=mu0, sd0=sd0, W=np.asarray(clf.coef_, np.float32), b=np.asarray(clf.intercept_, np.float32), clf=clf, prior=prior, aux=aux, info=info, d=Ftr.shape[1], clip=S.CLIP, n_train=int(len(tr)))
    MODELS.mkdir(parents=True, exist_ok=True); (MODELS / f"c1_{name}_{rnd_name}.pkl").write_bytes(pickle.dumps(m))
    msg = f"c1:{name} {rnd_name}: n {len(tr)}, d {Ftr.shape[1]}, {info}"; old = S2C / f"{name}_{rnd_name}.pkl"
    if old.exists():
        o = pickle.loads(old.read_bytes()); dT = max([np.abs(o["aux"][b]["T"] - aux[b]["T"]).max() for b in aux] or [0.0])
        msg += (f" | vs the dump model: max |d coef| {np.abs(o['clf'].coef_ - clf.coef_).max():.2e}, max |d mu0| {np.abs(o['mu0'] - mu0).max():.2e}, max |d sd0| {np.abs(o['sd0'] - sd0).max():.2e}, "
                f"max |d templates| {dT:.2e}, max |d prior| {np.abs(np.asarray(o['prior']) - np.asarray(prior)).max():.2e}")
    return msg


def member_spec(kind, name, rnd_name, k, ch):
    """spec for final_lib.build: the dump build's model for a leaderboard round, results/xform/s4/models for 'all'."""
    fin = rnd_name in ("all", "wu")
    if kind == "a1":
        kk = 0 if name == "L_sl8_raw_wh2" else k                      # the linear member is seed-independent (the dump builds keep one model per round)
        z = np.load((MODELS / f"a1_{name}_k{kk}_{rnd_name}.npz") if fin else (S2A / f"{name}_k{kk}_{rnd_name}.npz"), allow_pickle=False); cfg = json.loads(str(z["cfg"])); inp = cfg["inp"]
        assert [str(c) for c in z["ch"]] == list(ch) and cfg.get("kind", "fbcnet") == "fbcnet" and not cfg.get("dct") and inp.get("deriv", "all") == "all"
        d = dict(name=name, inp=inp, ch=list(ch), mu0=z["mu0"].astype(np.float64), sd0=z["sd0"].astype(np.float64), W=z["W"].astype(np.float64), b=z["b"].astype(np.float64), sp=None)
        if "S0" in z.files: d["S0"] = z["S0"].astype(np.float64)
        if cfg["model"] == "net":
            assert cfg["arch"] == "bil"; sp = []; i = 0
            while f"net{i}:head.weight" in z.files: sp.append(z[f"net{i}:feat.sp.weight"][:, :, 0].astype(np.float32)); i += 1
            ns = len(sp); Wc = np.concatenate([z[f"net{i}:head.weight"] / ns for i in range(ns)], 1); bc = np.sum([z[f"net{i}:head.bias"] / ns for i in range(ns)], 0)
            assert np.abs(Wc - z["W"]).max() < 1e-6 and np.abs(bc - z["b"]).max() < 1e-6 and z["mu0"].shape[1] % cfg.get("nb", 8) == 0   # the exported head = the nets' logit average
            d["sp"] = sp; d["nb"] = int(cfg.get("nb", 8))
        pr = z["prior"]; return ("a1", d), "ea", (np.asarray(pr) if pr.size else None)
    m = pickle.loads(((MODELS / f"c1_{name}_{rnd_name}.pkl") if fin else (S2C / f"{name}_{rnd_name}.pkl")).read_bytes()); clf = m["clf"]; cfg = m["cfg"]
    assert list(clf.classes_) == [0, 1, 2] and cfg["clf"] == "lr" and cfg["align"] == "ea" and not cfg["head"]
    q = np.random.default_rng(0).normal(size=(5, clf.coef_.shape[1])); a = q @ clf.coef_.T + clf.intercept_
    assert np.allclose(np.exp(a) / np.exp(a).sum(1, keepdims=True), clf.predict_proba(q), atol=1e-10)   # numpy == sklearn
    d = dict(name=name, align="ea", blocks=list(cfg["blocks"]), ch=list(ch), mu0=np.asarray(m["mu0"], np.float64), sd0=np.asarray(m["sd0"], np.float64), coef=clf.coef_.astype(np.float64).copy(),
             intercept=clf.intercept_.astype(np.float64).copy(), aux=m["aux"], clip=float(m["clip"]))
    return ("c1", d), "ea", np.asarray(m["prior"])


def write_feature_files(out):
    import final_pack as FP, xs2a_core as K, xs2c_feat as F
    segs = FP.segments(HERE / "xs2a_core.py", ["lowdec_op", "transform", "_isqrt", "_whpar"])
    (out / "a1_feats.py").write_text('"""signed slow-path transform and whitening of the A1 members (functions verbatim from backbone/xs2a_core.py)."""\nimport numpy as np\nimport sp_feats as SP\n'
                                     f"FS = {K.FS!r}; N0 = {K.N0!r}\n_OPS = {{}}\n\n\n" + "\n\n\n".join(segs) + "\n")
    s1 = FP.segments(HERE / "xs2c_feat.py", ["bandmask", "Ctx", "seg", "moments", "flat", "block", "env_stat", "env_slope", "env_acf", "_gfp", "_ms_feats"])
    s2 = FP.segments(HERE / "xs2c_feat2.py", ["_vq_maps", "_vq_sim", "_vq_feats"]); blocks = sorted({b for n in C1M for b in n.split(".")[0].split("+")})
    reg = []
    for b in blocks:
        if b.startswith("env_"): continue                             # registered by the @block decorator
        if b.startswith("ms"): reg.append(f'BLOCKS["{b}"] = (lambda c, n="{b}": _ms_feats(c, c.aux[n]))')
        else: assert b.split("_")[0] in ("vq", "vqt", "vqc"), b; reg.append(f'BLOCKS["{b}"] = (lambda c, n="{b}", mode="{"t" if b.startswith("vqt_") else ""}": _vq_feats(c, c.aux[n], mode))')
    (out / "c1_feats.py").write_text('"""feature blocks of the C1 members (functions verbatim from backbone/xs2c_feat.py and xs2c_feat2.py; block registrations as there)."""\nimport numpy as np\n'
                                     f"FS = {F.FS!r}\nEDGE = {F.EDGE!r}\nBANDS = {F.BANDS!r}\nB5 = {F.B5!r}\nEPS = {F.EPS!r}\n_MASK = {{}}\nBLOCKS = {{}}\n\n\n" + "\n\n\n".join(s1 + s2) + "\n\n\n" + "\n".join(reg) + "\n")
    return blocks


def stage_pack(k, rnd, out, alpha):
    import torch
    P6.stage_pack(k, rnd, out, alpha, True); ck = torch.load(out / "final_members.pt", map_location="cpu", weights_only=False); nb = int(ck["design"]["n_base"]); n3 = len(ck["members"])
    assert nb == 53 and n3 == 61 and not any(n.startswith(("s2a:", "s2c:")) for n in ck["names"])
    new = [("a1", n, "s2a_G1c", f"s2a:{n}", "fbcnet", VOTE["A1"] / len(A1M)) for n in A1M] + [("c1", n, "s2c_gW8", f"s2c:{n}", "xc", VOTE["C1"] / len(C1M)) for n in C1M]
    for kind, n, g, nm, kd, w in new:
        spec, align, prior = member_spec(kind, n, rnd, k, ck["ch_names"])
        if prior is not None: assert np.abs(np.asarray(ck["R0"], np.float64) - np.asarray(prior, np.float64)).max() < 1e-5 * np.abs(ck["R0"]).max(), f"{nm}: alignment prior differs from the package's"
        ck["members"].append(spec); ck["kinds"].append(kd); ck["grp"].append(g); ck["names"].append(nm); ck["mask"].append(False); ck["w"].append(float(w)); ck["aligns"].append(align)
    ck["design"] = dict(ck["design"], name="v4a_p1a_r4", extra_members=list(ck["design"]["extra_members"]) + [x[3] for x in new], extra_votes=dict(ck["design"]["extra_votes"], **VOTE))
    torch.save(ck, out / "final_members.pt"); blocks = write_feature_files(out)
    lib = out / "final_lib.py"; lib.write_text(lib.read_text() + NEW_CODE7)
    sub = out / "submission.py"; t = sub.read_text(); assert 'name = "FXv4-p1a-R3"' in t; sub.write_text(t.replace('name = "FXv4-p1a-R3"', 'name = "FXv4-p1a-R4"'))
    write_readme(out); print(f"R4 members: {len(ck['members'])} = {n3} + {[x[3] for x in new]} (C1 blocks {blocks}) -> {out}")


def write_readme(out):
    f = out / "README.md"; txt = f.read_text(); nf = S4 / "README_notes_r4.json"; N = json.loads(nf.read_text()) if nf.exists() else {}
    rep = {"(61 members) + label-free test-time adaptation + known-participant routing with personal experts (R3)":
           "(71 members) + label-free test-time adaptation + known-participant routing with personal experts (R4)",
           "All state is reset at each session (`reset_state`); no labels, participant ids or metadata are used.":
           README_NEW7 + "All state is reset at each session (`reset_state`); no labels, participant ids or metadata are used.",
           "`backbone/final_pack6.py` (build this folder;": "`backbone/final_pack6.py`, `backbone/final_pack7.py` (build this folder; step-8 members = `backbone/xs2a_core.py`,\n  `backbone/xs2c_screen.py`, `backbone/xs2c_feat.py`, `backbone/xs2c_feat2.py`;",
           "(step-7 features) ·": "(step-7 features) · `a1_feats.py`, `c1_feats.py` (step-8 features) ·",
           "`final_members.pt` (weights of the 61 members,": "`final_members.pt` (weights of the 71 members,"}
    for a, b in rep.items(): assert a in txt, f"README template changed: {a[:70]}"; txt = txt.replace(a, b)
    if N:
        a = txt.index("## Validation and verification"); b = txt.index("## Files"); txt = txt[:a] + "## Validation and verification\n" + N["text"].rstrip() + "\n\n" + txt[b:]
    f.write_text(txt)


def stage_tables(k, rnd, out, alpha, feats):
    """final_pack5's own table stage (training sessions streamed through the packaged members), then: the model-feature identity keeps
    R2's member set and weights; the seed tables also hold the SP head and the two A1 heads."""
    import torch
    ck = torch.load(out / "final_members.pt", map_location="cpu", weights_only=False); nb = int(ck["design"]["n_base"]); w = np.asarray(ck["w"], np.float64)
    P5.stage_tables(k, rnd, out, alpha, feats); rt = torch.load(out / "final_route.pt", map_location="cpu", weights_only=False)
    ids = [int(i) for i in rt["fid_ids"]]; fid = [i for i in ids if i < nb]; extra = [i for i in ids if i >= nb]
    assert [ck["names"][i] for i in extra] == [f"sp:{P6.SP}"] + [f"s2a:{n}" for n in A1M] and sorted(rt["seed_F"]) == ids, (extra, sorted(rt["seed_F"]))
    rt["fid_ids"] = fid; rt["fid_w"] = w[fid] / w[fid].sum(); rt["fid_mu"] = {i: rt["fid_mu"][i] for i in fid}; rt["names"] = [ck["names"][i] for i in fid]; rt["seed_names"] = [ck["names"][i] for i in ids]
    torch.save(rt, out / "final_route.pt")
    print(f"tables7: identity over {len(fid)} members (R2's set), seeded heads {len(ids)} (+ {[ck['names'][i] for i in extra]}); final_route.pt {(out / 'final_route.pt').stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["train", "pack", "tables", "zip", "readme"]); ap.add_argument("--round", default="all"); ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--out", default=None); ap.add_argument("--alpha", type=float, default=0.1); ap.add_argument("--zip", default=None)
    ap.add_argument("--feats", default=None); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    out = Path(a.out).resolve() if a.out else None
    if a.stage == "train":
        from joblib import Parallel, delayed, parallel_backend
        todo = [delayed(train_a1)(n, a.round, a.k) for n in A1M] + [delayed(train_c1)(n, a.round) for n in C1M]
        with parallel_backend("loky", inner_max_num_threads=1):
            for msg in Parallel(n_jobs=min(a.workers, len(todo)))(todo): print(msg, flush=True)
    elif a.stage == "pack": stage_pack(a.k, a.round, out, a.alpha)
    elif a.stage == "tables": stage_tables(a.k, a.round, out, a.alpha, a.feats)
    elif a.stage == "readme": P5.write_readme(out, a.round, a.alpha); P6.write_readme(out, True); write_readme(out)
    else:
        for f in ("sp_feats.py", "e1_feats.py", "a1_feats.py", "c1_feats.py"): assert (out / f).is_file(), f
        P5.stage_zip(out, a.zip)
