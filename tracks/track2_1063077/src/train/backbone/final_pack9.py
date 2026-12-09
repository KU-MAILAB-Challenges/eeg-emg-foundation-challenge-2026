"""Packages "R5" (2026-11-15, fork PKG; docs/R5_PACKAGE_1115.md) = R4n (final_pack8.py) + what passed the pre-registered held-round
test under SHUFFLED delivery (results/xform/shuf/PREREG_R5.md, REPORT.md section 4). Extends final_pack7/8 without changing them.

  M  bundle `s6_gPQ8` (xs6_core.py / xs6_feat.py; members in results/xform/e/s6_gPQ8/members.json): 8 time-delay-covariance members,
     bundle vote 1.0 = 0.125 each, vote-only (kind xc): EA window -> band-pass -> spatial reduction (the parietal channels, or the 8
     whitened principal components of the band signal) -> covariance of the signal stacked with its lagged copies (whole window, or
     the 4 quarters) -> tangent space at the training mean -> causal standardisation (training prior n0 = 8, clip +-6) -> logistic
     regression. A member's output depends only on the SET of windows delivered before it, not on their order.
  bufmode  which already-delivered windows share the batch-norm batch with the newest one (final_members.pt: ck["bufmode"])
     b16     the last 15 delivered windows (every earlier package; the code path of R4n is not touched)
     simh16  the 15 delivered windows nearest in the 30-45 / 45-58 Hz log power per channel of the RAW window (xsh_core.buffers "simh")
     auth16  simh16, but the last 15 delivered windows once the delivery order looks chronological: causal session-cumulative mean of
             rho = (d_all - d_last15) / (d_all - d_nearest15) > 0.15 with >= 16 values (first value at the 33rd window) (xsh_core "auth")
     The buffered windows keep the alignment matrix of their arrival, as before. The personal experts use the same selection.

Folders are DERIVED: `derive` copies an UNPATCHED R4n folder and adds M; `buf` copies an unpatched R5m folder, appends the buffer block
and sets bufmode. The speed patch is applied afterwards (final_fast.py copy), as for R4 / R4n.

  python final_pack9.py train     --round all|p1 [--workers 8]                          member models -> results/xform/s7/models/
  python final_pack9.py derive    --src ../submission/final_v4a_p1a_r4n --out ../submission/final_v4a_p1a_r5m --round all [--k 0]
  python final_pack9.py buf       --src <unpatched folder> --out <folder> --mode b16|simh16|auth16 [--name r5s]
  python final_pack9.py inventory --out <folder> [--json f.json]                        (final_pack8.stage_inventory)
"""
import argparse, json, pickle, shutil, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
S7 = ROOT / "results" / "xform" / "s7"; MODELS = S7 / "models"; S6M = ROOT / "results" / "xform" / "s6" / "models"
BUNDLE = "s6_gPQ8"; MM = json.loads((ROOT / "results" / "xform" / "e" / BUNDLE / "members.json").read_text()); VOTE_M = 1.0

NEW_CODE9 = '''

# ------------------------------------------------------------------------------------------------ new (final_pack9.py: bundle M)
import m_feats  # noqa: E402  (verbatim feature code of xs6_feat.py)


class TdcNP(_StdNP):
    """member of bundle M (xs6_core.py): time-delay-covariance tangent features of the newest EA window (float32 window, float64
    features, as the scored dumps) -> causal standardisation with the training prior, clipped at +-6 -> numpy logistic regression;
    vote-only (no head)."""
    def forward(self, xb):
        m = self.m; x = xb[-1:].detach().cpu().numpy().astype(np.float64)
        f = np.concatenate([m_feats.block(b, x, a) for b, a in zip(m["blocks"], m["aux"])], 1)[0]
        z = np.clip(self._z(f), -m["clip"], m["clip"]); a = z @ m["coef"].T + m["intercept"]; a = a - a.max(); p = np.exp(a) / np.exp(a).sum()
        return torch.log(torch.as_tensor(np.clip(p, 1e-8, None), dtype=torch.float32, device=xb.device)).expand(len(xb), 3)


_build8 = build


def build(spec, n_chans, n_times):
    if spec[0] == "m1": return TdcNP(spec[1])
    return _build8(spec, n_chans, n_times)
'''

BUF_MARK = "# ------------------------------------------------------------------------------------------------ new (final_pack9.py: buffer selection)"
BUF_CODE = '''

''' + BUF_MARK + '''
def _hf_desc(x):
    """30-45 / 45-58 Hz log power per channel of one raw window (C, T) in the training channel order (xsh_core.JobNets.sim_feats "simh")."""
    xc = x - x.mean(-1, keepdim=True); Fq = torch.fft.rfft(xc * torch.hann_window(x.shape[-1], periodic=False, device=x.device), dim=-1).abs() ** 2
    fr = torch.fft.rfftfreq(x.shape[-1], 1 / 120.0).to(x.device)
    return torch.cat([torch.log(Fq[..., (fr >= a) & (fr < b)].mean(-1) + 1e-12) for a, b in ((30, 45), (45, 58))], -1).double().cpu().numpy()


class _BufSel:
    """which delivered windows share the batch-norm batch with the newest one (xsh_core.buffers, kinds "simh" and "auth"): causal,
    label-free, uses only the raw windows of the current session; reset with the session."""
    def __init__(self, mode, K):
        self.kind = mode.rstrip("0123456789"); self.K = int(K); self.F = np.empty((0, 0)); self.n = 0; self.rs = 0.0; self.rn = 0; self.sel = []
        assert self.kind in ("simh", "auth"), mode

    def step(self, x):
        f = _hf_desc(x); p = self.n; K = self.K
        if p == len(self.F):
            G = np.empty((max(64, 2 * p), len(f)))
            if p: G[:p] = self.F[:p]
            self.F = G
        self.F[p] = f; self.n = p + 1; prev = np.arange(p)[::-1]                    # delivered before p, latest first
        dist = ((self.F[prev] - f) ** 2).sum(1); sel = prev[np.argsort(dist, kind="stable")][:K - 1]
        if self.kind == "auth":
            if p >= 2 * K: self.rs += (dist.mean() - dist[:K - 1].mean()) / (dist.mean() - np.sort(dist)[:K - 1].mean() + 1e-9); self.rn += 1
            if self.rn >= 16 and self.rs / self.rn > 0.15: sel = prev[:K - 1]         # the stream looks chronological: the last K - 1 windows
        self.sel.append(sel); return sel


def _gather(hist, sel): return torch.stack([hist[int(i)] for i in sel[::-1]] + [hist[-1]])   # newest window last, as the b16 buffer


_reset4_9 = FinalStream4.reset_state


def _reset9(self):
    _reset4_9(self); m = getattr(self, "bufmode", "b16"); self._bsel = None if m == "b16" else _BufSel(m, self.chunk); self._he = []; self._hr = []


FinalStream4.reset_state = _reset9
_predict4_b16 = _predict4


@torch.no_grad()
def _predict4_sel(self, X):
    """FinalStream4.predict with the selected buffer (bufmode b16: the unchanged original)."""
    if getattr(self, "_bsel", None) is None: return _predict4_b16(self, X)
    out = []
    for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
        if self.perm is not None: x = x[self.perm]
        xc = x - x.mean(-1, keepdim=True); self.acc = self.acc + xc @ xc.T / x.shape[-1]; self.t += 1; sel = self._bsel.step(x)
        self._he.append(_inv_sqrt(self.acc / (self.n0 + self.t)) @ x); xe = _gather(self._he, sel); xr = None
        if self.lacc is not None:
            self.lacc = self.lacc + shrunk_logcov(x.double()[None], self.lam)[0]
            self._hr.append(_fn(_fn(self.lacc / (self.n0 + self.t), torch.exp), torch.rsqrt).float() @ x); xr = _gather(self._hr, sel)
        P = torch.stack([self._fwd(n, xe if a == "ea" else xr).softmax(-1) for n, a in zip(self.nets, self.aligns)]).double().cpu().numpy()
        Z = {i: T.normalize(self.feat[i]["f"].flatten().double().cpu().numpy()) for i in self.info["W0"]}
        out.append(int(self.adapter.step(P, Z).argmax()))
    return torch.as_tensor(out, device=self.dev)


_predict4 = _predict4_sel                                           # _predict7 (final_pack7) calls the module-level name
_member_probs_b16 = RecStream.member_probs


@torch.no_grad()
def _member_probs_sel(self, x, sel=None):
    """RecStream.member_probs with the selected buffer (sel = the main stream's selection for this window; None: the original)."""
    if sel is None: return _member_probs_b16(self, x)
    xc = x - x.mean(-1, keepdim=True); self.t += 1
    self.acc = self.decay * self.acc + xc @ xc.T / x.shape[-1]; self.wsum = self.decay * self.wsum + 1.0
    h = self.__dict__.setdefault("_h9", []); h.append(B._inv_sqrt(self.acc / self.wsum) @ x); xb = _gather(h, sel); out = []
    shifts = [int(v) for v in os.environ.get("FX_TTA", "0").split(",")]; shifts = [v for v in shifts if v != 0] + [0]
    for i in range(len(self.nets)):
        p = torch.stack([self._fwd(self.nets[i], torch.roll(xb, v, -1)).softmax(-1) for v in shifts]).mean(0)
        out.append(torch.stack([p, self._t3a(i, p) if self.sup[i] is not None else p]))
    return torch.stack(out).cpu().numpy()


RecStream.member_probs = _member_probs_sel
_expert_b16 = FinalStream5._expert


def _expert9(self, a):
    """FinalStream5._expert; the experts are streamed with the buffer selection of the main stream."""
    if getattr(self, "_bsel", None) is None: return _expert_b16(self, a)
    if a not in self.xs: self.xs[a] = [RecStream(self.st.experts[a], self.R0, self.dev, "dump", n0=self.n0, chunk=self.chunk), 0]
    rec, done = self.xs[a]
    for u in range(done, len(self.raw)): p = rec.member_probs(self.raw[u], self._bsel.sel[u])
    self.xs[a][1] = len(self.raw); return p[:, 1].astype(np.float64).mean(0)


FinalStream5._expert = _expert9
_load5_9 = load5


def load5(d, meta, tables=True):
    s = _load5_9(d, meta, tables); m = str(torch.load(os.path.join(str(d), "final_bufmode.pt"), map_location="cpu", weights_only=False)["bufmode"])
    assert m in ("b16", "simh16", "auth16"), m
    if m != "b16": s.bufmode = m; s.reset_state()
    return s
'''

README_M = """9. **Third group of members: time-delay covariance** (pre-registered held-round test under shuffled delivery, 2026-11-15;
   `final_lib.TdcNP`, `m_feats.py`; 8 vote-only members, total vote 1.0), causal per-session statistics as above: the EA window is
   band-passed (4-30, 4-40, 1-45 or 8-30 Hz) and reduced either to the parietal channels (4 members) or to the 8 whitened principal
   components of the band signal (4 members); the covariance of that signal stacked with 1-5 lagged copies (lag 1-2 samples) is
   computed for the whole window (parietal members) or for each quarter of the window (principal-component members) and mapped to
   the tangent space at the training mean. Logistic regression on the standardised features (clipped at +-6). The output of these
   members depends only on the set of windows delivered so far, not on their order.
"""
README_BUF = {
    "b16": "",
    "simh16": """- **Batch-norm buffer (this build: `simh16`)**: the batch that the member networks normalise over holds the newest window and the 15
  already-delivered windows of the session whose 30-45 / 45-58 Hz log power per channel (raw window) is closest to the newest
  window's, instead of the last 15 delivered windows (`final_lib._BufSel`). Causal, label-free, reset at every session; the personal
  experts use the same selection. Reason: the evaluation stream does not follow recording order, and the most recent windows are
  then no longer the windows recorded closest in time.
""",
    "auth16": """- **Batch-norm buffer (this build: `auth16`)**: the batch that the member networks normalise over holds the newest window and the 15
  already-delivered windows of the session whose 30-45 / 45-58 Hz log power per channel (raw window) is closest to the newest
  window's (`final_lib._BufSel`). If the delivery order looks chronological — the last 15 delivered windows are on average clearly
  closer to the newest one than a random delivered window (session-cumulative index > 0.15 over at least 16 windows, first
  evaluated at the 33rd window) — the last 15 delivered windows are used instead, as in the earlier builds. Causal, label-free,
  reset at every session; the personal experts use the same selection.
""",
}


# ------------------------------------------------------------------------------------------------- member models
def train_m(name, rnd_name):
    """training half of xs6_core.build_one (same functions, line by line) for a leaderboard round or the pseudo-round 'all';
    the model pickle has the format of the dump builds."""
    import bbcore as B, final_train, xs6_core as K, xs6_feat as F  # noqa: F401  (final_train patches C.round_sets: 'all')
    import final_pack7 as P7
    E1 = K.E1; E1._limit(); X, M, ch = B.load("proteus"); C = B.C; rnd = P7._round(C, rnd_name); cfg = K.parse(name); assert cfg["align"] == "ea" and not cfg["head"] and not cfg["ctl"]
    K._CH = list(ch); tr, _, _ = C.round_sets(M, rnd); sess = M.sess.values[tr]; y = M.y.values[tr].copy(); fns = [K.parse_block(b) for b in cfg["blocks"]]
    Xtr, prior = E1.align_train(X[tr], sess, cfg["align"]); Xtr = Xtr.astype(np.float64); auxs = [fit(Xtr) for fit, _ in fns]
    Ftr = K.feats(cfg, fns, auxs, Xtr, ch); del Xtr; assert np.isfinite(Ftr).all(), name; mu0, sd0 = Ftr.mean(0), Ftr.std(0) + 1e-6
    for s_ in np.unique(sess):
        i = sess == s_; Ftr[i] = np.clip((Ftr[i] - Ftr[i].mean(0)) / (Ftr[i].std(0) + 1e-6), -K.CLIP, K.CLIP)
    clf, info = E1.fit_clf(cfg["clf"], Ftr, y, M.subject.values[tr]); W = np.asarray(clf.coef_, np.float32); b0 = np.asarray(clf.intercept_, np.float32)
    m = dict(name=name, cfg=cfg, mu0=mu0, sd0=sd0, W=W, b=b0, clf=clf, prior=prior, aux=auxs, info=info, d=Ftr.shape[1], clip=K.CLIP, n_train=int(len(tr)))
    MODELS.mkdir(parents=True, exist_ok=True); (MODELS / f"m_{name}_{rnd_name}.pkl").write_bytes(pickle.dumps(m))
    msg = f"m:{name} {rnd_name}: n {len(tr)}, d {Ftr.shape[1]}, {info}"; old = S6M / f"{name}_{rnd_name}.pkl"
    if old.exists():
        o = pickle.loads(old.read_bytes()); da = max(np.abs(np.asarray(a[q], np.float64) - np.asarray(b[q], np.float64)).max() for a, b in zip(o["aux"], auxs) for q in a)
        msg += (f" | vs the dump model: max |d coef| {np.abs(o['clf'].coef_ - clf.coef_).max():.2e}, max |d mu0| {np.abs(o['mu0'] - mu0).max():.2e}, max |d sd0| {np.abs(o['sd0'] - sd0).max():.2e}, "
                f"max |d aux| {da:.2e}, max |d prior| {np.abs(np.asarray(o['prior']) - np.asarray(prior)).max():.2e}")
    return msg


def member_spec(name, rnd_name, ch):
    """spec for final_lib.build: the dump build's model for a leaderboard round, results/xform/s7/models for 'all'."""
    import xs6_core as K
    fin = rnd_name in ("all", "wu"); m = pickle.loads(((MODELS / f"m_{name}_{rnd_name}.pkl") if fin else (S6M / f"{name}_{rnd_name}.pkl")).read_bytes()); clf = m["clf"]; cfg = m["cfg"]
    assert list(clf.classes_) == [0, 1, 2] and cfg["clf"] == "lr" and cfg["align"] == "ea" and not cfg["head"] and not cfg["ctl"] and float(m["clip"]) == K.CLIP
    q = np.random.default_rng(0).normal(size=(5, clf.coef_.shape[1])); a = q @ clf.coef_.T + clf.intercept_
    assert np.allclose(np.exp(a) / np.exp(a).sum(1, keepdims=True), clf.predict_proba(q), atol=1e-10)   # numpy == sklearn
    aux = [{k: np.asarray(v) for k, v in a_.items()} for a_ in m["aux"]]
    for b, a_ in zip(cfg["blocks"], aux):
        if b.startswith("tdr-"): assert "i" in a_ and len(a_["i"]) == a_["W"].shape[1], b
    d = dict(name=name, align="ea", blocks=list(cfg["blocks"]), ch=list(ch), mu0=np.asarray(m["mu0"], np.float64), sd0=np.asarray(m["sd0"], np.float64), coef=clf.coef_.astype(np.float64).copy(),
             intercept=clf.intercept_.astype(np.float64).copy(), aux=aux, clip=float(m["clip"]))
    return ("m1", d), "ea", np.asarray(m["prior"])


def write_feature_file(out):
    import final_pack as FP, xs6_feat as F
    segs = FP.segments(HERE / "xs6_feat.py", ["_mask", "bandpass", "tangent", "tdc_cov", "f_tdc", "f_tdcs"])
    disp = '''def block(name, X, aux):
    """feature block of xs6_core.parse_block: tdr-<region>-<band>-<tau>-<p> (regional, channel indices aux["i"]) or
    tdcs<mode>-<band>-<tau>-<p>-<m> (segments of the window); X float64 (n, C, T) EA windows -> (n, d)."""
    q = name.split("-")
    if name.startswith("tdr-"): return f_tdc(X[:, aux["i"]], aux, q[2], int(q[3]), int(q[4]))
    assert name.startswith("tdcs") and q[0][4:] in SEGS, name
    return f_tdcs(X, aux, q[1], int(q[2]), int(q[3]), q[0][4:])
'''
    for n in MM:
        for b in n.split(".")[0].split("+"): assert b.startswith(("tdr-", "tdcs")), b
    (out / "m_feats.py").write_text('"""time-delay-covariance features of the bundle-M members (functions verbatim from backbone/xs6_feat.py; `block` = the two\nbranches of xs6_core.parse_block that the members use)."""\nimport numpy as np\n'
                                    f"FS = {F.FS!r}\nTDCB = {F.TDCB!r}\nSEGS = {F.SEGS!r}\nEPS = {F.EPS!r}\n\n\n" + "\n\n\n".join(segs) + "\n\n\n" + disp)


def stage_derive(src, out, rnd, k):
    import torch
    src, out = Path(src).resolve(), Path(out).resolve(); assert src.is_dir() and not out.exists(), "src must exist, out must not"
    assert "final_lib.fast(" not in (src / "submission.py").read_text() and "final_pack9" not in (src / "final_lib.py").read_text(), "derive from an UNPATCHED R4n folder"
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("__pycache__"))
    ck = torch.load(out / "final_members.pt", map_location="cpu", weights_only=False); n0 = len(ck["members"])
    assert ck["design"]["name"] == "v4a_p1a_r4n" and n0 == 71 and str(ck["round"]) == rnd and int(ck["k"]) == k and not any(n.startswith("s6:") for n in ck["names"]), (ck["design"]["name"], n0, ck["round"], ck["k"])
    for n in MM:
        spec, align, prior = member_spec(n, rnd, ck["ch_names"])
        assert np.abs(np.asarray(ck["R0"], np.float64) - np.asarray(prior, np.float64)).max() < 1e-5 * np.abs(ck["R0"]).max(), f"s6:{n}: alignment prior differs from the package's"
        ck["members"].append(spec); ck["kinds"].append("xc"); ck["grp"].append(BUNDLE); ck["names"].append(f"s6:{n}"); ck["mask"].append(False); ck["w"].append(float(VOTE_M / len(MM))); ck["aligns"].append(align)
    ck["design"] = dict(ck["design"], name="v4a_p1a_r5m", extra_members=list(ck["design"]["extra_members"]) + [f"s6:{n}" for n in MM], extra_votes=dict(ck["design"]["extra_votes"], M=VOTE_M))
    torch.save(ck, out / "final_members.pt"); torch.save(dict(bufmode="b16"), out / "final_bufmode.pt"); write_feature_file(out)
    lib = out / "final_lib.py"; lib.write_text(lib.read_text() + NEW_CODE9)
    sub = out / "submission.py"; t = sub.read_text(); assert t.count('name = "FXv4-p1a-R4n"') == 1; sub.write_text(t.replace('name = "FXv4-p1a-R4n"', 'name = "FXv4-p1a-R5m"'))
    rd = out / "README.md"; t = rd.read_text()
    rep = {"(71 members) + label-free": "(79 members) + label-free", "no stored training examples (R4n)": "no stored training examples (R5m)",
           "All state is reset at each session (`reset_state`); no labels, participant ids or metadata are used.": README_M + "All state is reset at each session (`reset_state`); no labels, participant ids or metadata are used.",
           "`a1_feats.py`, `c1_feats.py` (step-8 features)": "`a1_feats.py`, `c1_feats.py` (step-8 features) · `m_feats.py` (step-9 features)",
           "`final_members.pt` (weights of the 71 members,": "`final_members.pt` (weights of the 79 members,",
           "`backbone/final_pack7.py` (build this folder;": "`backbone/final_pack7.py`, `backbone/final_pack8.py`, `backbone/final_pack9.py` (build this folder; step-9 members = `backbone/xs6_core.py`, `backbone/xs6_feat.py`;"}
    for a, b in rep.items(): assert t.count(a) == 1, f"README template changed: {a[:60]!r}"; t = t.replace(a, b)
    a = "\n## Files"; assert t.count(a) == 1
    t = t.replace(a, "- **This build (R5m)** = R4n + the 8 time-delay-covariance members of step 9 (bundle vote 1.0). Held rounds p4-p9 (18 jobs), every member\n"
                     "  and the adaptation streamed in shuffled delivery order, routing not included: 74.07 -> 75.24 % (+1.17 +- 0.09, 18 of 18 jobs up);\n"
                     "  run-level shuffle +0.97, recording order +0.59.\n" + a)
    rd.write_text(t); print(f"R5m: {src.name} -> {out}; members {n0} -> {len(ck['members'])} (+ {[f's6:{n}' for n in MM]}), vote {VOTE_M}")


def stage_buf(src, out, mode, name):
    import torch
    src, out = Path(src).resolve(), Path(out).resolve(); assert src.is_dir() and not out.exists() and mode in README_BUF, "src must exist, out must not"
    lib0 = (src / "final_lib.py").read_text(); assert "final_lib.fast(" not in (src / "submission.py").read_text() and BUF_MARK not in lib0, "src must be unpatched and without the buffer block"
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("__pycache__")); assert "_predict4 = FinalStream4.predict" in lib0 and "def load5(" in lib0
    (out / "final_lib.py").write_text(lib0 + BUF_CODE); torch.save(dict(bufmode=mode), out / "final_bufmode.pt")
    ck = torch.load(out / "final_members.pt", map_location="cpu", weights_only=False); old = ck["design"]["name"]
    if name:
        ck["design"] = dict(ck["design"], name=f"v4a_p1a_{name}", bufmode=mode); torch.save(ck, out / "final_members.pt")
        sub = out / "submission.py"; t = sub.read_text(); a = 'name = "FXv4-p1a-R5m"'
        if t.count(a) == 1: sub.write_text(t.replace(a, f'name = "FXv4-p1a-{name.upper()[:1] + name[1:]}"'))
    rd = out / "README.md"
    if rd.is_file() and README_BUF[mode]:
        t = rd.read_text(); a = "\n## Files"; assert t.count(a) == 1; rd.write_text(t.replace(a, README_BUF[mode] + a).replace("no stored training examples (R5m)", f"no stored training examples ({name or 'R5'})"))
    print(f"buffer block: {src.name} ({old}) -> {out}, bufmode {mode}")


# ------------------------------------------------------------------------------------------------- speed (2026-11-15, coordinator follow-up)
SPEED_MARK = "# ------------------------------------------------------------------------------------------------ new (final_pack9.py: bundle M, shared computation)"
SPEED_CODE = '''

''' + SPEED_MARK + '''
_M_SHARE = True                                                     # False: every member computes its own features (the first R5 builds)
_M_THREADS = 1                                                      # BLAS / LAPACK threads while the bundle's features are computed (0: leave as is)
_M_REG = {}                                                         # member name -> (blocks, aux), filled by build()
_M_CACHE = [None, None]                                             # (buffer tensor of the current window, {member name: features})
_M_TPC = [None]


def _m_all(xb):
    """features of ALL bundle-M members for the newest window, computed once: one FFT of the window, one band-passed signal per
    band (m_feats.Ctx), the members' small covariance / eigen-decompositions with the BLAS pools at _M_THREADS threads."""
    x = xb[-1:].detach().cpu().numpy().astype(np.float64); c = m_feats.Ctx(x); lim = None
    if _M_THREADS > 0:
        if _M_TPC[0] is None:
            try: import threadpoolctl; _M_TPC[0] = threadpoolctl.ThreadpoolController()
            except Exception: _M_TPC[0] = False                         # noqa: BLE001
        if _M_TPC[0]:
            try: lim = _M_TPC[0].limit(limits=_M_THREADS)
            except Exception: _M_TPC[0] = False                         # noqa: BLE001
    try: return {n: np.concatenate([m_feats.block_ctx(b, c, a) for b, a in zip(bl, au)], 1)[0] for n, (bl, au) in _M_REG.items()}
    finally:
        if lim is not None: lim.restore_original_limits()


_tdc_forward9 = TdcNP.forward


def _tdc_forward_shared(self, xb):
    m = self.m
    if not _M_SHARE or m["name"] not in _M_REG: return _tdc_forward9(self, xb)
    if _M_CACHE[0] is not xb: _M_CACHE[1] = _m_all(xb); _M_CACHE[0] = xb
    z = np.clip(self._z(_M_CACHE[1][m["name"]]), -m["clip"], m["clip"]); a = z @ m["coef"].T + m["intercept"]; a = a - a.max(); p = np.exp(a) / np.exp(a).sum()
    return torch.log(torch.as_tensor(np.clip(p, 1e-8, None), dtype=torch.float32, device=xb.device)).expand(len(xb), 3)


TdcNP.forward = _tdc_forward_shared
_build9s = build


def build(spec, n_chans, n_times):
    if spec[0] == "m1": _M_REG[spec[1]["name"]] = (list(spec[1]["blocks"]), spec[1]["aux"])
    return _build9s(spec, n_chans, n_times)
'''
M_FEATS_ADD = '''

# ---- shared computation for all members of the bundle (final_pack9.py speed stage): the same arithmetic as bandpass / f_tdc / f_tdcs
_MASKS = {}


class Ctx:
    """one window (1, C, T) float64: its FFT once, each band-passed signal once."""
    def __init__(self, X): self.X = X; self.n = X.shape[-1]; self.F = np.fft.rfft(X, axis=-1); self.bp = {}

    def band(self, b):
        if b not in self.bp:
            k = (self.n, b)
            if k not in _MASKS: _MASKS[k] = _mask(self.n, *TDCB[b])
            self.bp[b] = np.fft.irfft(self.F * _MASKS[k], n=self.n, axis=-1)
        return self.bp[b]


def block_ctx(name, c, aux):
    """block(name, c.X, aux) from the shared context."""
    q = name.split("-")
    if name.startswith("tdr-"): return tangent(tdc_cov(aux["W"] @ c.band(q[2])[:, aux["i"]], int(q[3]), int(q[4])), aux["Rih"])
    mode = q[0][4:]; assert name.startswith("tdcs") and mode in SEGS, name
    Y = aux["W"] @ c.band(q[1]); t = [tangent(tdc_cov(Y[..., s:e], int(q[2]), int(q[3])), aux["Rih"]) for s, e in SEGS[mode]]
    return t[1] - t[0] if mode == "diff" else np.concatenate(t, 1)
'''
README_SPEED = ("- **Speed (this build)**: the eight time-delay-covariance members of step 9 share one FFT of the window and one band-passed signal per\n"
                "  band, and their small matrix decompositions run with one BLAS thread (`final_lib._m_all`, `m_feats.Ctx`). Same arithmetic, same decisions.\n")


def stage_speed(src, out, name):
    """copy of an UNPATCHED R5 folder with the shared computation of bundle M (decisions must not change); name e.g. r5m2."""
    import re, torch
    src, out = Path(src).resolve(), Path(out).resolve(); assert src.is_dir() and not out.exists(), "src must exist, out must not"
    lib0 = (src / "final_lib.py").read_text(); mf = (src / "m_feats.py").read_text()
    assert "final_lib.fast(" not in (src / "submission.py").read_text() and SPEED_MARK not in lib0 and "class TdcNP" in lib0 and "class Ctx" not in mf, "src: unpatched R5 folder without the speed block"
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("__pycache__")); (out / "final_lib.py").write_text(lib0 + SPEED_CODE); (out / "m_feats.py").write_text(mf.rstrip("\n") + "\n" + M_FEATS_ADD)
    ck = torch.load(out / "final_members.pt", map_location="cpu", weights_only=False); old = ck["design"]["name"]; ck["design"] = dict(ck["design"], name=f"v4a_p1a_{name}"); torch.save(ck, out / "final_members.pt")
    sub = out / "submission.py"; t2, n = re.subn(r'name = "FXv4-p1a-R5[msa]"', f'name = "FXv4-p1a-{name.upper()[:1] + name[1:]}"', sub.read_text()); assert n == 1; sub.write_text(t2)
    rd = out / "README.md"; t = rd.read_text(); a = "\n## Files"; assert t.count(a) == 1; rd.write_text(t.replace(a, README_SPEED + a))
    print(f"speed block: {src.name} ({old}) -> {out} (v4a_p1a_{name})")


# ------------------------------------------------------------------------------------------------- TF32 fallback of the speed patch (2026-11-15)
TF_MARK = "# ------------------------------------------------------------------------------------------------ fast inference: TF32 fallback (final_pack9.py)"
TF_CODE = '''

''' + TF_MARK + '''
# On GPUs where cuDNN runs convolutions in TF32 (10-bit mantissa; e.g. RTX 3090 with torch's default cudnn.allow_tf32 = True) the
# grouped JMNet path and the separate networks round differently (about 1e-3), the self-test of fast() rejects every group and the
# original forward keeps running. With cudnn.allow_tf32 = False (plain float32 convolutions) the two paths are bit-identical there.
# fast() therefore retries the self-test once with TF32 convolutions off and keeps that setting only if EVERY JMNet group then
# reproduces its separate networks exactly (difference 0); otherwise TF32 is switched back on and nothing changes.
_fast_tf0 = fast


def _jm_state(model):
    fs = getattr(model, "_fast", None) or {}; gs = fs.get("groups") or []
    return sum(len(g[0]) for g in gs), sum(_jm_sig(n) is not None for n in model.nets0), max([g[1] for g in gs] or [0.0])


def fast(model, meta=None, verbose=False):
    model = _fast_tf0(model, meta, verbose)
    try:
        if not isinstance(model, FinalStream) or not str(model.dev).startswith("cuda") or not torch.backends.cudnn.allow_tf32: return model
        n, tot, d = _jm_state(model)
        if n == tot: return model                                      # every JMNet member is already on the grouped path
        torch.backends.cudnn.allow_tf32 = False
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore"); model = _fast_tf0(model, meta, verbose)
        n2, tot2, d2 = _jm_state(model)
        if n2 == tot2 and d2 == 0.0: _warnings.warn(f"fast inference: grouped JMNet path enabled with cudnn.allow_tf32 = False ({n2} members, self-test difference 0)")
        else: torch.backends.cudnn.allow_tf32 = True; model = _fast_tf0(model, meta, verbose)
    except Exception as err:                                           # noqa: BLE001  (never break the submission)
        torch.backends.cudnn.allow_tf32 = True; _warnings.warn(f"fast inference: TF32 fallback skipped ({err!r})")
    return model
'''
README_TF = ("- At load, if the grouped JMNet path fails its self-test because the GPU runs convolutions in TF32, `final_lib.fast()` retries with\n"
             "  `torch.backends.cudnn.allow_tf32 = False` and keeps that setting only when every group then reproduces its separate networks exactly.\n")


def stage_tf(out):
    """append the TF32 fallback to an ALREADY PATCHED folder (after final_fast.py copy / apply)."""
    out = Path(out).resolve(); lib = out / "final_lib.py"; t = lib.read_text()
    assert "final_lib.fast(" in (out / "submission.py").read_text() and "def fast(model, meta=None, verbose=False):" in t and TF_MARK not in t, "apply final_fast.py first (once)"
    lib.write_text(t.rstrip("\n") + "\n" + TF_CODE); rd = out / "README.md"
    if rd.is_file(): rd.write_text(rd.read_text().rstrip("\n") + "\n" + README_TF)
    print(f"TF32 fallback appended: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["train", "derive", "buf", "inventory", "speed", "tf"]); ap.add_argument("--round", default="all"); ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--src", default=None); ap.add_argument("--out", default=None); ap.add_argument("--mode", default="b16"); ap.add_argument("--name", default="")
    ap.add_argument("--json", default=None); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    if a.stage == "train":
        from joblib import Parallel, delayed, parallel_backend
        with parallel_backend("loky", inner_max_num_threads=1):
            for msg in Parallel(n_jobs=min(a.workers, len(MM)))(delayed(train_m)(n, a.round) for n in MM): print(msg, flush=True)
    elif a.stage == "derive": stage_derive(a.src, a.out, a.round, a.k)
    elif a.stage == "buf": stage_buf(a.src, a.out, a.mode, a.name)
    elif a.stage == "speed": stage_speed(a.src, a.out, a.name)
    elif a.stage == "tf": stage_tf(a.out)
    else:
        import final_pack8 as P8
        P8.stage_inventory(a.out, a.json)
