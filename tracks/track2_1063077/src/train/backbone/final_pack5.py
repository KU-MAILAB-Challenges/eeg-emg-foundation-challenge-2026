"""Package v4a + p1a + KNOWN-PARTICIPANT ROUTING (pre-registered candidates R1 / R2 of results/xform/r/final/PREREG.md) as a
Codabench Track 02 submission (2026-11-13). Extends final_pack4.py without changing it.

  R1 = identification rule "A+g0.2" x adaptation "Rposts"   (seeded personal heads, tta_ops_ra.PHeadR)
  R2 = R1 + ExpertMix(alpha 0.1) of the per-participant experts pC, pBb, pBc, pBs (final_experts.py)        <- --alpha 0.1

What the package adds to final_v4a_p1a (members, alignments, T3A -> CProto and the label-free personal heads are unchanged):
  identification (causal, label-free, per session), both computed from the session's windows so far:
      raw-EEG identity      xr_ident_stream.IdentStream (= the offline hg_near posterior), tables ident_tables.npz
      model-feature identity distance of the running mean of every table member's L2-normalised head feature to each training
                            participant's mean TRAINING-STREAM feature (xrb_sig FEAT), noise-corrected relative gap (xrb_id.fid_stats)
      rule A+g0.2           the two top-1 participants agree and gap >= 0.2 -> posterior 0.9 on that participant (0.4 when the gap is
                            only >= 0.1, else 0.1), exactly the encoding of xrb_route.build_post; routed = window index >= 10 and >= 0.5
  seeding                   tta_ops_ra.PHeadR (c_seed 1, every_seed 5, vote "post", stagger): <= 200 class-balanced training windows of
                            the identified participant (true labels) enter the session's personal kernel-ridge heads
  experts (alpha > 0)       the identified participant's 4 fine-tuned networks, each streamed from the first window of the session
                            exactly as xpers.py streamed them (fx.RecStream: causal EA, AdaBN, per-member T3A; cut verbatim from fx.py),
                            lazily: the raw windows of the session are kept and the experts are caught up when the participant is
                            first identified. Output E <- 0.9 E + 0.1 mean(expert T3A posteriors) after the prior correction.
Training-stream tables (seed rows, participant means) are computed by streaming the round's TRAINING sessions through the packaged
members themselves (stage `tables`, the package's own code), so they are distributed exactly like the features seen at test time.

  python final_pack5.py pack   --round all --out ../submission/final_v4a_p1a_r2 [--alpha 0.1] [--k 0]
  python final_pack5.py tables --round all --out ../submission/final_v4a_p1a_r2 [--alpha 0.1] [--k 0] [--feats f.npz]   (GPU)
  python final_pack5.py zip    --out ../submission/final_v4a_p1a_r2 --zip ../deliverables/PROTEUS_final_v4a_p1a_r2.zip
  (--round p1 --k 0: a leaderboard round, to check the package against the offline replay with final_verify5.py)
"""
import argparse, json, shutil, sys, zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
DESIGN = ROOT / "results" / "xform" / "v4" / "design_p1a.json"; PERS_NETS = ROOT / "results" / "xform" / "pers_nets"
EXPERTS = ("pC", "pBb", "pBc", "pBs"); T0, HI, GAP, NSEED = 10, 0.5, 0.2, 200
RIE5 = ("R_fx:3:jmnet", "R_fxb:3:jmnet", "R_fxc:3:jmnet", "R_focal:s0:jmnet", "R_focal:s1:jmnet")   # the Riemannian heads with a training stream (xgen_tdump_rie.IDS)

NEW_CODE5 = '''

# ------------------------------------------------------------------------------------------------ new (final_pack5.py)
import os  # noqa: E402
import tta_ops_ra  # noqa: F401,E402  (registers PHeadR / ExpertMix: known-participant routing, 2026-11-13)
from xr_ident_stream import IdentStream  # noqa: E402


class B:
    """namespace the verbatim fx.EnsStream / fx.RecStream above expect (bbcore functions)."""
    _inv_sqrt = staticmethod(_inv_sqrt); set_adabn = staticmethod(set_adabn)


class _Static:
    """immutable routing tables and expert networks, shared by the per-stream copies the harness makes with copy.deepcopy."""
    def __init__(self, **kw): self.__dict__.update(kw)
    def __deepcopy__(self, memo): return self


class _Shared(dict):
    def __deepcopy__(self, memo): return self


class _RouteAdapter:
    """front of tta_core.Adapter: adds the identification posterior Z["ident"] and, for routed windows, the routed participant's
    expert posteriors Z["expert"] to the per-window inputs of the operators."""
    def __init__(self, stream, adapter): self.s, self.ad = stream, adapter
    def reset(self): self.ad.reset()

    def step(self, P, Z):
        Z = dict(Z); self.s._route(Z); return self.ad.step(P, Z)


class FinalStream5(FinalStream4):
    """FinalStream4 + known-participant routing (see README.md, "Known-participant routing"). Per window: raw-EEG identity
    (IdentStream) and model-feature identity (running mean of the table members' head features vs the training participants'
    means) -> rule "agree and gap >= g" -> Z["ident"]; when routed and alpha > 0 the routed participant's experts -> Z["expert"]."""
    def __init__(self, nets, aligns, R0, L0, lam, device, info, spec, static, ident, n0=8, chunk=16, perm=None):
        self.st, self.ident = static, ident; self.rt, self.raw, self.xs, self.fs, self.fq = 0, [], {}, {}, {}
        info = dict(info, ident_subj=list(static.subjects), seed=static.seed)
        super().__init__(nets, aligns, R0, L0, lam, device, info, spec, n0=n0, chunk=chunk, perm=perm)
        self.adapter = _RouteAdapter(self, self.adapter)

    def reset_state(self):
        super().reset_state(); self.ident.reset(); self.rt, self.raw, self.xs = 0, [], {}
        self.fs = {i: 0.0 for i in self.st.fid_ids}; self.fq = {i: 0.0 for i in self.st.fid_ids}

    def _expert(self, a):
        """mean T3A posterior (3,) of participant a's experts for the newest window; the experts are streamed from the first
        window of the session (fx.RecStream, as xpers.py), catching up on the stored raw windows when a is first needed."""
        if a not in self.xs: self.xs[a] = [RecStream(self.st.experts[a], self.R0, self.dev, "dump", n0=self.n0, chunk=self.chunk), 0]
        rec, done = self.xs[a]
        for u in range(done, len(self.raw)): p = rec.member_probs(self.raw[u])
        self.xs[a][1] = len(self.raw); return p[:, 1].astype(np.float64).mean(0)

    def _route(self, Z):
        st = self.st; K = len(st.subjects); t = self.rt; self.rt += 1; n = t + 1
        htop = int(self.ident.step(self.raw[-1].cpu().numpy())[:K].argmax())                    # raw-EEG identity (hg_near)
        dist = np.zeros(K); noise = 0.0
        for i, wi in zip(st.fid_ids, st.fid_w):                                                 # model-feature identity (xrb_sig FEAT)
            z = Z[i]; self.fs[i] = self.fs[i] + z; self.fq[i] += float(z @ z); zb = self.fs[i] / n; zz = float(zb @ zb)
            dist += wi * (zz - 2.0 * (st.fid_mu[i] @ zb) + st.fid_mu2[i]); noise += wi * max(self.fq[i] / n - zz, 0.0) * n / max(n - 1, 1) / n
        o = np.sort(dist); ftop = int(dist.argmin()); gap = float(np.clip((o[1] - o[0]) / max(o[1] - noise, 1e-6), 0.0, 1.5))   # xrb_id.fid_stats
        agree = htop == ftop; q = st.p_fire if (agree and gap >= st.gap) else st.p_hold if (agree and gap >= 0.5 * st.gap) else st.p_against
        Q = np.zeros(K + 1); Q[ftop] = q; Q[-1] = 1.0 - q; Z["ident"] = Q                         # xrb_route.encode
        if st.alpha > 0 and t >= st.T0 and q >= st.hi:                                           # = tta_ops_ra.route(): ExpertMix reads row ftop only
            X = np.full((K, 3), np.nan); X[ftop] = self._expert(ftop); Z["expert"] = X
        if st.log is not None: st.log.append((t, htop, ftop, gap, q))

    @torch.no_grad()
    def predict(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
            self.raw.append(x if self.perm is None else x[self.perm])                           # raw window, training channel order
            out.append(FinalStream4.predict(self, x[None]))
        return torch.cat(out)


def load5(d, meta, tables=True):
    """tables=False: the same members with the unrouted base pipeline (FinalStream4) — used by final_pack5.py to stream the
    training sessions when it builds the routing tables."""
    import warnings
    ck = torch.load(os.path.join(str(d), "final_members.pt"), map_location="cpu", weights_only=False)
    if (meta.get("n_chans"), meta.get("n_times")) != (ck["n_chans"], ck["n_times"]):
        warnings.warn(f"meta reports {meta.get('n_chans')} x {meta.get('n_times')}; the members expect {ck['n_chans']} x {ck['n_times']} windows")
    perm, names, train = None, [str(c) for c in (meta.get("ch_names") or [])], list(ck.get("ch_names") or [])
    if names and train and names != train:
        if sorted(names) == sorted(train): perm = [names.index(c) for c in train]          # reorder the input to the training order
        else: warnings.warn("meta ch_names differ from the training montage; channels are used in the given order")
    nets = [build(s, ck["n_chans"], ck["n_times"]).eval() for s in ck["members"]]; dev = meta["device"]
    info = dict(w=np.asarray(ck["w"], dtype=np.float64), mask=np.asarray(ck["mask"], dtype=bool), kinds=np.asarray(ck["kinds"]).astype(str))
    if not tables:
        return FinalStream4(nets, ck["aligns"], ck["R0"], ck["L0"], ck["lam"], dev, info, ck["design"]["base_pipeline"], n0=ck["n0"], chunk=ck["chunk"], perm=perm)
    rt = torch.load(os.path.join(str(d), "final_route.pt"), map_location="cpu", weights_only=False)
    Y = np.asarray(rt["seed_Y"], np.float64); subj = np.asarray(rt["seed_subj"]).astype(str)
    seed = _Shared({int(i): dict(F=T.normalize(np.asarray(F, np.float64)), Y=Y, subj=subj) for i, F in rt["seed_F"].items()})
    mu = {int(i): np.asarray(m, np.float64) for i, m in rt["fid_mu"].items()}
    experts = {int(a): [build(s, ck["n_chans"], ck["n_times"]).to(dev).eval() for s in specs] for a, specs in rt["experts"].items()}
    st = _Static(subjects=[str(s) for s in rt["subjects"]], fid_ids=[int(i) for i in rt["fid_ids"]], fid_w=np.asarray(rt["fid_w"], np.float64),
                 fid_mu=mu, fid_mu2={i: (m ** 2).sum(1) for i, m in mu.items()}, seed=seed, experts=experts, log=None, **rt["cfg"])
    ident = IdentStream.load(os.path.join(str(d), "ident_tables.npz")); assert ident.subjects == st.subjects, "identifier / table participants differ"
    assert st.alpha <= 0 or sorted(experts) == list(range(len(st.subjects))), "expert networks missing"
    return FinalStream5(nets, ck["aligns"], ck["R0"], ck["L0"], ck["lam"], dev, info, ck["pipeline"], st, ident, n0=ck["n0"], chunk=ck["chunk"], perm=perm)
'''

README_ROUTE = """6. **Known-participant routing** (`final_lib.FinalStream5`, `tta_ops_ra.py`, `xr_ident_stream.py`), within the session only and
   without labels or metadata: from the session's windows so far the model estimates whether the wearer is one of the 10
   training participants, in two independent spaces — (a) raw EEG: log-correlation matrix of the 7–13 Hz band, PCA,
   Gaussian model of the running session mean against each training participant (plus an "unseen" class); (b) model
   features: distance of the running mean of the members' head features (EA members and five Riemannian JMNet
   students) to each training participant's mean feature, with a noise-corrected relative gap between the nearest and
   the second nearest. The session is **routed** from the
   first window (index ≥ 10) where both spaces name the same participant and the gap is ≥ 0.2; otherwise nothing changes
   and the output is identical to the unrouted model. For a routed session:
   - *seeded personal heads*: up to 200 class-balanced training windows of that participant (head features with their
     true labels, stored in `final_route.pt`) are added to the kernel-ridge history of the personal heads of step 5,
     which then use the adapted ensemble output after the personal heads as pseudo-labels;
   - *personal experts*{EXPERT}
"""
README_EXPERT_ON = """: 4 networks per training participant (3 JMNet students and 1 STFT 2D CNN of the ensemble's
     training run, each fine-tuned on that participant's windows with distillation to the general teachers) are run on
     the session from its first window (causal EA, AdaBN, T3A); their mean posterior is mixed into the final output
     with weight 0.1."""
README_EXPERT_OFF = ": not used in this build."


# ------------------------------------------------------------------------------------------------- pack (backbone imports)
def route_spec(alpha):
    """p1a with PHead -> PHeadR(Rposts) and, for alpha > 0, ExpertMix after SoftPrior (= xra_route.spec_of(NAMED['Rposts' / 'RpostsX10']))."""
    sys.path.insert(0, str(HERE)); import tta_core as T, tta_ops3  # noqa: F401
    p = [(n, dict(kw)) for n, kw in T.PIPELINES["p1a"]]; assert [n for n, _ in p] == ["T3A", "CProto", "PHead", "Ens", "SoftPrior"], p
    r = dict(T0=T0, hi=HI); p[2] = ("PHeadR", {**p[2][1], **r, "c_seed": 1.0, "every_seed": 5, "vote": "post", "stagger": True})
    if alpha > 0: p.append(("ExpertMix", {**r, "alpha": float(alpha)}))
    return p


def stage_pack(k, rnd, out, alpha):
    sys.path.insert(0, str(HERE)); import final_pack as FP, final_pack4 as FP4
    design = json.loads(DESIGN.read_text()); assert design["pipeline"] == "p1a"
    design = dict(design, name=f"v4a_p1a_{'r2' if alpha > 0 else 'r1'}", base_pipeline="p1a", pipeline=route_spec(alpha), route=dict(alpha=float(alpha), gap=GAP, T0=T0, hi=HI))
    n, g = FP4.pack4(k, rnd, out, FP.train_R0(rnd), FP4.train_L0(rnd), design)
    for f in ("tta_ops_ra.py", "xr_ident_stream.py"): shutil.copy(HERE / f, out / f)
    lib = out / "final_lib.py"; segs = FP.segments(HERE / "fx.py", ["EnsStream", "RecStream"])
    lib.write_text(lib.read_text() + "\n\n\n# ------------------------------------------------------------------------------------------------ verbatim from fx.py\n"
                   + "\n\n\n".join(segs) + NEW_CODE5)
    (out / "submission.py").write_text(FP4.SUBMISSION4.replace('name = "FXv4-TTAv2a"', f'name = "FXv4-p1a-{"R2" if alpha > 0 else "R1"}"').replace("final_lib.load4(d / \"final_members.pt\", meta)", "final_lib.load5(d, meta)")
                                       .replace("with causal, label-free per-session adaptation", "with causal, label-free per-session adaptation and known-participant routing"))
    assert "load5(d, meta)" in (out / "submission.py").read_text()
    write_readme(out, rnd, alpha); print(f"packed {n} members {g} -> {out}")


def write_readme(out, rnd, alpha):
    sys.path.insert(0, str(HERE)); import final_pack as FP, final_pack4 as FP4
    txt = (HERE / "final_README4.md").read_text(); key = FP.DATA_LINE["all"]; assert key in txt
    note = ROOT / "results" / "xform" / "r2pack" / f"README_notes_{'r2' if alpha > 0 else 'r1'}.json"; N = json.loads(note.read_text()) if note.exists() else {}
    rep = {"# Track 02 final submission — v4: two-alignment ensemble (53 members) + label-free test-time adaptation (v2a)":
           "# Track 02 final submission — v4 two-alignment ensemble (53 members) + label-free test-time adaptation + known-participant routing"
           + (" with personal experts (R2)" if alpha > 0 else " (R1)"),
           "{PERS}": FP4.readme_pers("p1a") + README_ROUTE.replace("{EXPERT}", README_EXPERT_ON if alpha > 0 else README_EXPERT_OFF),
           key: FP.DATA_LINE.get(rnd, key),
           "{VALID}": N.get("valid", "see FINAL_MODEL.md."), "{VERIFY}": N.get("verify", "Round-package verification: see FINAL_MODEL.md."),
           "`backbone/final_pack4.py` (builds this folder). Compute ≈ 2 GPU-hours.":
           "`backbone/final_pack4.py`, `backbone/final_pack5.py` (build this folder; routing tables = the training sessions streamed through\n  the packaged members)"
           + (", `backbone/final_experts.py` (per-participant experts = `xpers.py`: 800–1,500 fine-tuning steps from the\n  ensemble's students, KD to the general teachers)" if alpha > 0 else "") + ". Compute ≈ 2.5 GPU-hours.",
           "`tta_core.py`, `tta_ops.py`, `tta_ops3.py` (adaptation)": "`tta_core.py`, `tta_ops.py`, `tta_ops3.py`, `tta_ops_ra.py` (adaptation, routed personal heads, expert mixing) ·\n`xr_ident_stream.py` + `ident_tables.npz` (raw-EEG participant identifier)",
           "`final_members.pt` (weights of the 53 members, ensemble weights, alignment priors).":
           "`final_members.pt` (weights of the 53 members, ensemble weights, alignment priors) · `final_route.pt` (training participants' mean\nhead features, seed windows' head features and labels" + (", weights of the 40 personal experts" if alpha > 0 else "") + ")."}
    for a, b in rep.items(): assert a in txt, f"README template changed: {a[:50]}"; txt = txt.replace(a, b)
    (out / "README.md").write_text(txt)


# ------------------------------------------------------------------------------------------------- tables (package code only)
def stage_tables(k, rnd_name, out, alpha, feats=None):
    import pandas as pd, torch
    sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != HERE]; sys.path.insert(0, str(ROOT / "sim")); sys.path.insert(0, str(out))
    import common as SC, final_lib as FL, tta_ops_ra as RA
    from xr_ident_stream import IdentStream
    assert Path(FL.__file__).resolve().parent == Path(out).resolve() and Path(RA.__file__).resolve().parent == Path(out).resolve()
    X, M, ch = SC.load_dataset("proteus"); dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = np.arange(len(M)) if rnd_name == "all" else SC.round_sets(M, next(r for r in SC.rounds("proteus", "main") if r["round"] == rnd_name))[0]
    Tm = M.iloc[tr].assign(row=tr).sort_values(["sess", "run", "start"], kind="mergesort"); rows = Tm.row.values
    sess = Tm.sess.values.astype(str); subj = Tm.subject.values.astype(str); y = Tm.y.values.astype(int); pos = Tm.groupby("sess").cumcount().values
    subs = sorted(set(subj)); K = len(subs); print(f"round {rnd_name}: {len(rows)} training windows, {len(set(sess))} sessions, {K} participants {subs}", flush=True)
    meta = dict(submission_dir=Path(out), device=dev, n_chans=X.shape[1], n_times=X.shape[2], sfreq=120.0, ch_names=ch, chs_info=None, n_classes=3)
    model = FL.load5(out, meta, tables=False); ck = torch.load(Path(out) / "final_members.pt", map_location="cpu", weights_only=False)
    names = list(ck["names"]); aligns = list(ck["aligns"]); w = np.asarray(ck["w"], np.float64)
    ids = [i for i in sorted(model.info["W0"]) if w[i] != 0 and (aligns[i] == "ea" or names[i] in RIE5)]

    class Rec:                                                          # records the head features the operators see
        def __init__(s, ad): s.ad, s.Z = ad, []
        def reset(s): s.ad.reset()
        def step(s, P, Z): s.Z.append({i: Z[i].astype(np.float32) for i in ids}); return s.ad.step(P, Z)

    rec = Rec(model.adapter); model.adapter = rec; import time; t0 = time.time()
    for s_ in pd.unique(sess):
        model.reset_state(); model.predict(np.asarray(X[rows[sess == s_]])); print(f"  streamed {s_} ({len(rec.Z)} windows, {time.time() - t0:.0f}s)", flush=True)
    assert len(rec.Z) == len(rows)
    F = {i: FL.T.normalize(np.stack([z[i] for z in rec.Z]).astype(np.float64)) for i in ids}; Y = np.eye(3)[y]
    m = np.sort(np.concatenate([RA.seed_rows(subj, Y, s, NSEED) for s in subs]))
    for s in subs: assert np.array_equal(RA.seed_rows(subj[m], Y[m], s, NSEED), np.flatnonzero(subj[m] == s)), "seed rows are not stable under the reduction"
    idn = IdentStream().fit(np.asarray(X[rows]), subj, pos); idn.save(Path(out) / "ident_tables.npz"); assert idn.subjects == subs
    experts = {}
    if alpha > 0:
        for v in EXPERTS:
            e = torch.load(PERS_NETS / f"{v}_k{k}_{rnd_name}.pt", map_location="cpu", weights_only=False); assert e["subjects"] == subs, (v, e["subjects"])
            for a, sp in enumerate(e["specs"]): experts.setdefault(a, []).append(sp)
    route = dict(subjects=subs, fid_ids=ids, fid_w=w[ids] / w[ids].sum(), fid_mu={i: np.stack([F[i][subj == s].mean(0) for s in subs]) for i in ids},
                 seed_F={i: F[i][m].astype(np.float16) for i in ids}, seed_Y=Y[m].astype(np.float32), seed_subj=subj[m], seed_rows=rows[m], experts=experts,
                 names=[names[i] for i in ids], n_train=len(rows), round=rnd_name, k=k,
                 cfg=dict(alpha=float(alpha), gap=GAP, T0=T0, hi=HI, p_fire=0.9, p_hold=0.4, p_against=0.1))
    torch.save(route, Path(out) / "final_route.pt")
    if feats: np.savez_compressed(feats, rows=rows, ids=np.array(ids), names=np.array([names[i] for i in ids]), **{f"feat_{i}": F[i].astype(np.float32) for i in ids})
    d = sum(F[i].shape[1] for i in ids); nx = sum(len(v) for v in experts.values())
    print(f"tables: {len(ids)} members ({d} dims), seed rows {len(m)} ({ {s: int((subj[m] == s).sum()) for s in subs} }), identifier nu {idn.nu:.3f} c {idn.c:.3f}, experts {nx}; "
          f"final_route.pt {(Path(out) / 'final_route.pt').stat().st_size / 1e6:.1f} MB, ident_tables.npz {(Path(out) / 'ident_tables.npz').stat().st_size / 1e6:.1f} MB", flush=True)


def stage_zip(out, zf):
    z = Path(zf); z.parent.mkdir(parents=True, exist_ok=True); out = Path(out)
    for f in ("final_members.pt", "final_route.pt", "ident_tables.npz", "final_lib.py", "submission.py", "tta_ops_ra.py", "xr_ident_stream.py"): assert (out / f).is_file(), f
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix in (".py", ".pt", ".md", ".npz"): f.write(p, p.name)
    print(f"zip {z} ({z.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["pack", "tables", "zip", "readme"]); ap.add_argument("--round", default="all"); ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--out", required=True); ap.add_argument("--alpha", type=float, default=0.1); ap.add_argument("--zip", default=None); ap.add_argument("--feats", default=None); a = ap.parse_args()
    out = Path(a.out).resolve()
    if a.stage == "pack": stage_pack(a.k, a.round, out, a.alpha)
    elif a.stage == "tables": stage_tables(a.k, a.round, out, a.alpha, a.feats)
    elif a.stage == "readme": write_readme(out, a.round, a.alpha)
    else: stage_zip(out, a.zip)
