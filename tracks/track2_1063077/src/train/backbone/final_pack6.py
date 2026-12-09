"""Package "R3" = R2 (v4a + p1a + known-participant routing with experts, final_pack5.py) + the member candidates confirmed on the
fresh validation rounds (docs/FRESH_ROUNDS_1113.md, docs/WIN_PLAN_1114.md S1) as a Codabench Track 02 submission (2026-11-14).
Extends final_pack5.py without changing it.

  SP   signed slow-potential member `sl8_ea_hp` (xp_slow.py): 41 channels x 8 half-second bin means of the EA-aligned window, causal
       per-session standardisation, logistic regression exported as a LINEAR HEAD (kind fbcnet) -> vote 0.25, takes part in the
       personal heads (PHead) and, in routed sessions, in the seeded personal heads (its training-stream head features are in the
       seed tables); it is NOT part of the model-feature identity (identification is exactly R2's).
  E1   7 connectivity members `e1_grpC` (xe1_conn.py): icohA_ea, icohB_ea, icohf_ea, icohf_rie, dwpli_ea, wpli_ea, lagcoh_rie;
       vote-only (kind xc), total vote 0.5 split equally.                                               (--e1 0: SP only = "R3s")
Votes are the registered ones (results/xform/fresh/PREREG.md); nothing is tuned here.

The members are trained with the functions that produced the scored dumps (xe1_conn / xp_slow: align_train, features, per-session
standardisation, fit_clf); for a leaderboard round the model pickles written by those dump builds are used as they are and the
re-training is only compared with them (stage `train --round p1`). Feature code is cut verbatim (AST segments) into e1_feats.py and
sp_feats.py; the classifier is applied in numpy as final_pack.ClassicalNP does. One deviation for speed, verified at member level
(final_verify6.py members): the wpli and dwpli members share one imaginary cross-spectrum tensor computed with torch on the stream's
device (same formulas as xe1_conn.conn_matrix).

  python final_pack6.py train  --round all|p1 [--workers 8]                      member models -> results/xform/s1/models/
  python final_pack6.py pack   --round all --out ../submission/final_v4a_p1a_r3 [--e1 1] [--alpha 0.1] [--k 0]
  python final_pack6.py tables --round all --out ../submission/final_v4a_p1a_r3 [--k 0] [--feats f.npz]      (GPU)
  python final_pack6.py zip    --out ../submission/final_v4a_p1a_r3 --zip ../deliverables/PROTEUS_final_v4a_p1a_r3.zip
"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import final_pack5 as P5                                            # noqa: E402
S1 = ROOT / "results" / "xform" / "s1"; MODELS = S1 / "models"
E1C = ["icohA_ea", "icohB_ea", "icohf_ea", "icohf_rie", "dwpli_ea", "wpli_ea", "lagcoh_rie"]; SP = "sl8_ea_hp"; VOTE = {"E1": 0.5, "SP": 0.25}

NEW_CODE6 = '''

# ------------------------------------------------------------------------------------------------ new (final_pack6.py)
import e1_feats, sp_feats  # noqa: E402  (verbatim feature code of xe1_conn.py / xp_slow.py)

_E1_CACHE = {}                                                      # (alignment, band set) -> (hash of the window, features); shared by the stream copies


class _StdNP(nn.Module):
    """causal running standardisation with the training prior (n0 = 8), state in the module (reset by the per-session deepcopy),
    as ClassicalNP / xe1_conn.stream_std."""
    def __init__(self, m):
        super().__init__(); self.m = m; self.n, self.s1, self.s2 = 0, 0.0, 0.0

    def _z(self, f):
        m = self.m; n0 = 8.0; self.n += 1; self.s1 = self.s1 + f; self.s2 = self.s2 + f ** 2
        mu = (n0 * m["mu0"] + self.s1) / (n0 + self.n); var = (n0 * (m["sd0"] ** 2 + m["mu0"] ** 2) + self.s2) / (n0 + self.n) - mu ** 2
        return (f - mu) / np.sqrt(np.clip(var, 1e-12, None))


def _wpli_feats(x, name, bs, align, dev):
    """wpli / dwpli features of ONE aligned window x (1, C, T): both estimators (formulas of e1_feats.conn_matrix) from one imaginary
    cross-spectrum tensor per band, torch float64 on the stream's device; cached so that the two members of the same input share it."""
    key = (align, bs); h = hash(x.tobytes()); c = _E1_CACHE.get(key)
    if c is None or c[0] != h:
        z = torch.as_tensor(e1_feats.analytic(x, e1_feats.BANDSETS[bs])[0], device=dev)       # (nb, C, T) complex128
        Im = (z[:, :, None, :] * z[:, None, :, :].conj()).imag; a = Im.abs()                   # (nb, C, C, T)
        s1 = Im.sum(-1); s2 = (Im ** 2).sum(-1); a1 = a.sum(-1); iu = np.triu_indices(x.shape[1], 1)
        W = (Im.mean(-1).abs() / (a.mean(-1) + 1e-12)).cpu().numpy(); D = ((s1 ** 2 - s2) / (a1 ** 2 - s2 + 1e-12)).cpu().numpy()
        c = (h, {"wpli": W[:, iu[0], iu[1]].reshape(-1), "dwpli": D[:, iu[0], iu[1]].reshape(-1)}); _E1_CACHE[key] = c
    return c[1][name]


class ConnNP(_StdNP):
    """connectivity member (xe1_conn.py): features of the newest aligned window -> causal standardisation -> numpy logistic
    regression; vote-only (no head)."""
    def forward(self, xb):
        m = self.m; x = xb[-1:].detach().double().cpu().numpy(); spec = m["feats"]
        if len(spec) == 1 and spec[0][0] in ("wpli", "dwpli") and spec[0][2] is None: f = _wpli_feats(x, spec[0][0], spec[0][1], m["align"], xb.device)
        else: f = e1_feats.features(spec, x)[0]
        z = self._z(f); a = z @ m["coef"].T + m["intercept"]; a = a - a.max(); p = np.exp(a) / np.exp(a).sum()
        return torch.log(torch.as_tensor(np.clip(p, 1e-8, None), dtype=torch.float32, device=xb.device)).expand(len(xb), 3)


class SlowNP(_StdNP):
    """signed slow-potential member (xp_slow.py): bin means of the newest EA-aligned window -> causal standardisation -> the
    logistic regression as a linear head (`linear`), so that the stream records its input as the member's head feature."""
    def __init__(self, m):
        super().__init__(m); sp_feats.CH[0] = list(m["ch"]); self.linear = nn.Linear(m["coef"].shape[1], 3).double()
        with torch.no_grad(): self.linear.weight.copy_(torch.as_tensor(m["coef"])); self.linear.bias.copy_(torch.as_tensor(m["intercept"]))

    def forward(self, xb):
        f = sp_feats.features(self.m["spec"], xb[-1:].detach().double().cpu().numpy())[0]; z = self._z(f)
        p = torch.softmax(self.linear(torch.as_tensor(z, dtype=torch.float64, device=xb.device)[None])[0], -1)
        return torch.log(p.clamp_min(1e-8)).float().expand(len(xb), 3)


_build5 = build


def build(spec, n_chans, n_times):
    if spec[0] == "e1": return ConnNP(spec[1])
    if spec[0] == "sp": return SlowNP(spec[1])
    return _build5(spec, n_chans, n_times)
'''

README_NEW = """7. **Members that see what the power / covariance members do not** (`final_lib.SlowNP`, `final_lib.ConnNP`, `sp_feats.py`,
   `e1_feats.py`), numpy / torch feature code + logistic regression, causal per-session standardisation as the classical members:
   - *signed slow potentials* (1 member, vote 0.25): the mean of every channel of the EA-aligned window in 8 half-second
     bins (41 × 8 signed values). Its logistic regression is a linear head, so the member also gets a personal head
     (step 5) and, in routed sessions, a seeded personal head (step 6); it is not used for the identification.{E1}
"""
README_E1 = """
   - *connectivity* (7 members, total vote 0.5): imaginary coherence of cue+1–3 s and of cue+3–5 s (5 bands), imaginary
     coherence in 9 finer bands (EA and Riemannian input), weighted and debiased weighted phase-lag index (5 bands),
     lagged coherence (Riemannian input); upper triangles of the 41 × 41 matrices."""


# ------------------------------------------------------------------------------------------------- member models
def train_one(kind, name, rnd_name):
    """the training part of xe1_conn.build_one / xp_slow.build_one, line by line, for any round (incl. the pseudo-round 'all')."""
    import bbcore as B, final_train, xe1_conn as E1, xp_slow as SPM  # noqa: F401  (final_train patches C.round_sets: 'all')
    E1._limit(); X, M, ch = B.load("proteus"); C = B.C
    rnd = {"round": rnd_name, "U": [], "partition": 0} if rnd_name in ("all", "wu") else next(r for r in C.rounds("proteus", "main") if r["round"] == rnd_name)
    tr, _, _ = C.round_sets(M, rnd); sess = M.sess.values[tr]; y = M.y.values[tr]; cfg = (E1.CFGS if kind == "e1" else SPM.CFGS)[name]
    Xa, prior = E1.align_train(X[tr], sess, cfg["align"]); Xa = Xa.astype(np.float64)
    if kind == "e1": Ftr = E1.chunked(lambda Z: E1.features(cfg["feats"], Z), Xa)
    else: SPM.CH[0] = list(ch); Ftr = SPM.features(cfg["spec"], Xa)
    mu0, sd0 = Ftr.mean(0), Ftr.std(0) + 1e-6
    for s_ in np.unique(sess):
        i = sess == s_; Ftr[i] = (Ftr[i] - Ftr[i].mean(0)) / (Ftr[i].std(0) + 1e-6)
    clf, info = E1.fit_clf(cfg["clf"], Ftr, y, M.subject.values[tr])
    m = dict(name=name, cfg=cfg, mu0=mu0, sd0=sd0, clf=clf, prior=prior, info=info, d=Ftr.shape[1], n_train=int(len(tr)), subjects=sorted(set(M.subject.values[tr])))
    MODELS.mkdir(parents=True, exist_ok=True); (MODELS / f"{kind}_{name}_{rnd_name}.pkl").write_bytes(pickle.dumps(m))
    msg = f"{kind}:{name} {rnd_name}: n {len(tr)}, d {Ftr.shape[1]}, {info}"
    old = dump_model(kind, name, rnd_name)
    if old.exists():                                                 # a leaderboard round: the dump build's own model
        o = pickle.loads(old.read_bytes()); msg += (f" | vs the dump model: max |d coef| {np.abs(o['clf'].coef_ - clf.coef_).max():.2e}, max |d mu0| {np.abs(o['mu0'] - mu0).max():.2e}, "
                                                    f"max |d sd0| {np.abs(o['sd0'] - sd0).max():.2e}, max |d prior| {np.abs(np.asarray(o['prior']) - np.asarray(prior)).max():.2e}")
    return msg


def dump_model(kind, name, rnd_name):
    import xe1_conn as E1
    return (E1.MDIR if kind == "e1" else E1.EDIR / "sp" / "models") / f"{name}_{rnd_name}.pkl"


def member_spec(kind, name, rnd_name, ch):
    """spec for final_lib.build: the dump build's model for a leaderboard round, results/xform/s1/models for 'all'."""
    f = dump_model(kind, name, rnd_name) if rnd_name not in ("all", "wu") else MODELS / f"{kind}_{name}_{rnd_name}.pkl"
    m = pickle.loads(f.read_bytes()); clf = m["clf"]; cfg = m["cfg"]; assert list(clf.classes_) == [0, 1, 2] and cfg["clf"] == "lr"
    z = np.random.default_rng(0).normal(size=(5, clf.coef_.shape[1])); a = z @ clf.coef_.T + clf.intercept_
    assert np.allclose(np.exp(a) / np.exp(a).sum(1, keepdims=True), clf.predict_proba(z), atol=1e-10)   # numpy == sklearn
    d = dict(name=name, align=cfg["align"], mu0=np.asarray(m["mu0"], np.float64), sd0=np.asarray(m["sd0"], np.float64), coef=clf.coef_.astype(np.float64).copy(), intercept=clf.intercept_.astype(np.float64).copy())
    if kind == "e1": d["feats"] = [tuple(f_) for f_ in cfg["feats"]]
    else: d["spec"] = dict(cfg["spec"]); d["ch"] = list(ch); assert cfg.get("head") == "fbcnet"
    return (kind, d), cfg["align"], np.asarray(m["prior"])


def write_feature_files(out):
    import final_pack as FP, xe1_conn as E1, xp_slow as SPM
    segs = FP.segments(HERE / "xe1_conn.py", ["band_masks_np", "analytic", "_cross", "conn_matrix", "psi_feats", "features"])
    (out / "e1_feats.py").write_text('"""connectivity features of the E1 members (functions verbatim from backbone/xe1_conn.py)."""\nimport numpy as np\n'
                                     f"FS = {E1.FS!r}\nBANDSETS = {E1.BANDSETS!r}\n_MASKS = {{}}\n\n\n" + "\n\n\n".join(segs) + "\n")
    segs = FP.segments(HERE / "xp_slow.py", ["bins", "deriv", "features"])
    (out / "sp_feats.py").write_text('"""signed slow-potential features (functions verbatim from backbone/xp_slow.py)."""\nimport numpy as np\n'
                                     f"PAIRS = {SPM.PAIRS!r}\nFRONT, BACK = {SPM.FRONT!r}, {SPM.BACK!r}; FRONT2, BACK2 = {SPM.FRONT2!r}, {SPM.BACK2!r}\nCH = [None]\n\n\n" + "\n\n\n".join(segs) + "\n")


def stage_pack(k, rnd, out, alpha, e1):
    import torch
    P5.stage_pack(k, rnd, out, alpha); ck = torch.load(out / "final_members.pt", map_location="cpu", weights_only=False); nb = len(ck["members"])
    assert nb == 53 and "sp:" not in "".join(ck["names"]); new = [("e1", n, "e1_grpC", f"e1:{n}", "xc", VOTE["E1"] / len(E1C)) for n in E1C] if e1 else []
    new.append(("sp", SP, f"sp_{SP}", f"sp:{SP}", "fbcnet", VOTE["SP"]))
    for kind, n, g, nm, kd, w in new:
        spec, align, prior = member_spec(kind, n, rnd, ck["ch_names"]); ref = ck["R0"] if align == "ea" else ck["L0"]
        assert np.abs(np.asarray(ref, np.float64) - np.asarray(prior, np.float64)).max() < 1e-5 * np.abs(ref).max(), f"{nm}: alignment prior differs from the package's"
        ck["members"].append(spec); ck["kinds"].append(kd); ck["grp"].append(g); ck["names"].append(nm); ck["mask"].append(False); ck["w"].append(float(w)); ck["aligns"].append(align)
    name = "v4a_p1a_r3" if e1 else "v4a_p1a_r3s"
    ck["design"] = dict(ck["design"], name=name, n_base=nb, extra_members=[x[3] for x in new], extra_votes=dict(SP=VOTE["SP"], **({"E1": VOTE["E1"]} if e1 else {})))
    torch.save(ck, out / "final_members.pt"); write_feature_files(out)
    lib = out / "final_lib.py"; lib.write_text(lib.read_text() + NEW_CODE6)
    sub = out / "submission.py"; t = sub.read_text(); assert 'name = "FXv4-p1a-R2"' in t; sub.write_text(t.replace('name = "FXv4-p1a-R2"', f'name = "FXv4-p1a-{"R3" if e1 else "R3s"}"'))
    write_readme(out, e1); print(f"R3 members: {len(ck['members'])} = {nb} + {[x[3] for x in new]} -> {out}")


def write_readme(out, e1):
    f = out / "README.md"; txt = f.read_text(); N = json.loads((S1 / f"README_notes_{'r3' if e1 else 'r3s'}.json").read_text()) if (S1 / f"README_notes_{'r3' if e1 else 'r3s'}.json").exists() else {}
    n = 61 if e1 else 54
    rep = {"(53 members) + label-free test-time adaptation + known-participant routing with personal experts (R2)":
           f"({n} members) + label-free test-time adaptation + known-participant routing with personal experts ({'R3' if e1 else 'R3s'})",
           "All state is reset at each session (`reset_state`); no labels, participant ids or metadata are used.":
           README_NEW.replace("{E1}", README_E1 if e1 else "") + "All state is reset at each session (`reset_state`); no labels, participant ids or metadata are used.",
           "`backbone/final_pack4.py`, `backbone/final_pack5.py` (build this folder;": "`backbone/final_pack4.py`, `backbone/final_pack5.py`, `backbone/final_pack6.py` (build this folder; step-7 members =\n  `backbone/xp_slow.py`" + (", `backbone/xe1_conn.py`" if e1 else "") + ";",
           "`fx_tslr.py` (tangent-space features) ·": "`fx_tslr.py` (tangent-space features) · `sp_feats.py`" + (", `e1_feats.py`" if e1 else "") + " (step-7 features) ·",
           "`final_members.pt` (weights of the 53 members,": f"`final_members.pt` (weights of the {n} members,"}
    for a, b in rep.items(): assert a in txt, f"README template changed: {a[:60]}"; txt = txt.replace(a, b)
    if N:
        a = txt.index("## Validation and verification"); b = txt.index("## Files"); txt = txt[:a] + "## Validation and verification\n" + N["text"].rstrip() + "\n\n" + txt[b:]
    f.write_text(txt)


def stage_tables(k, rnd, out, alpha, feats):
    """final_pack5's own table stage (training sessions streamed through the packaged members), then: the model-feature identity
    keeps R2's member set and weights; only the seed tables also hold the SP head."""
    import torch
    ck = torch.load(out / "final_members.pt", map_location="cpu", weights_only=False); nb = int(ck["design"]["n_base"]); w = np.asarray(ck["w"], np.float64)
    P5.stage_tables(k, rnd, out, alpha, feats); rt = torch.load(out / "final_route.pt", map_location="cpu", weights_only=False)
    ids = [int(i) for i in rt["fid_ids"]]; fid = [i for i in ids if i < nb]; extra = [i for i in ids if i >= nb]
    assert [ck["names"][i] for i in extra] == [f"sp:{SP}"] and sorted(rt["seed_F"]) == ids, (extra, sorted(rt["seed_F"]))
    rt["fid_ids"] = fid; rt["fid_w"] = w[fid] / w[fid].sum(); rt["fid_mu"] = {i: rt["fid_mu"][i] for i in fid}; rt["names"] = [ck["names"][i] for i in fid]; rt["seed_names"] = [ck["names"][i] for i in ids]
    torch.save(rt, out / "final_route.pt")
    print(f"tables6: identity over {len(fid)} members (R2's set), seeded heads {len(ids)} (+ {[ck['names'][i] for i in extra]}); final_route.pt {(out / 'final_route.pt').stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["train", "pack", "tables", "zip", "readme"]); ap.add_argument("--round", default="all"); ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--out", default=None); ap.add_argument("--alpha", type=float, default=0.1); ap.add_argument("--e1", type=int, default=1); ap.add_argument("--zip", default=None)
    ap.add_argument("--feats", default=None); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    out = Path(a.out).resolve() if a.out else None
    if a.stage == "train":
        from joblib import Parallel, delayed, parallel_backend
        todo = [("e1", n) for n in E1C] + [("sp", SP)]
        with parallel_backend("loky", inner_max_num_threads=1):
            for msg in Parallel(n_jobs=min(a.workers, len(todo)))(delayed(train_one)(kd, n, a.round) for kd, n in todo): print(msg, flush=True)
    elif a.stage == "pack": stage_pack(a.k, a.round, out, a.alpha, bool(a.e1))
    elif a.stage == "tables": stage_tables(a.k, a.round, out, a.alpha, a.feats)
    elif a.stage == "readme": P5.write_readme(out, a.round, a.alpha); write_readme(out, bool(a.e1))
    else:
        for f in ("sp_feats.py", "e1_feats.py"): assert (out / f).is_file(), f
        P5.stage_zip(out, a.zip)
