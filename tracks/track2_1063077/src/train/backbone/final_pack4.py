"""Package the v4 model (EA ensemble members of fxallx16 + shrinkage-Riemannian member groups, TTA v2a) as a Codabench
Track 02 submission (2026-11-09). Extends final_pack.py without changing it: the EA part (code, members, numpy LR) is
final_pack's; new are the Riemannian members (results/xform/cache_rie/k<k>_<round>/, trained by xmix.build) and
FinalStream4 = FinalStream with a second, causal log-Euclidean (shrinkage 0.3) re-centring front end, as
mix_stream.MixTTA (the streaming model of the fx4.py leaderboard rows). The design (members, group votes, pipeline) is
read from results/xform/v4/design.json.
  python final_pack4.py --design ../results/xform/v4/design.json --round all --out ../submission/final_v4 [--zip ...]
  python final_pack4.py --design ... --round p8 --k 0 --out <dir>    (a leaderboard job, to check the package against fx4)
"""
import argparse, json, pickle, shutil, sys, zipfile
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import final_pack as FP
RIE_CACHE = ROOT / "results" / "xform" / "cache_rie"; LAM = 0.3; PIPE = []   # PIPE[0] = design pipeline name (set in pack4)
RGRP = {"R_fx": "R_FX", "R_fxb": "R_FX", "R_fxc": "R_FX", "R_ts": "R_XC", "R_icoh": "R_XC"}     # as fx4.py / xv4.py
RFX = ("R_fx", "R_fxb", "R_fxc"); RXF = [("R_spec2d", "spec2d", s) for s in range(3)] + [("R_dgcnn", "dgcnn", s) for s in range(2)] + [("R_focal", None, s) for s in range(2)]
RXC = ["ts_ss", "icoh_ss"]
VERIFY_TXT = ("The same packer applied to one of our validation rounds (models trained without the held-out participants)\n"
              "  reproduces the streamed validation result exactly through the official streaming evaluation\n"
              "  (`benchmark_utils.streaming.predict_streams`): {v} = {v}, 0 of 1,330 window predictions different.")
VERIFY_AT = {"v2a": "72.2511 %", "p1a": "73.0026 %", "p1b": "72.3901 %"}                # round k0 p1 (verify_submission.py), filled after each check
VERIFY = VERIFY_TXT.format(v=VERIFY_AT["v2a"])

NEW_CODE4 = '''

# ------------------------------------------------------------------------------------------------ new (final_pack4.py)
import tta_ops3  # noqa: F401,E402  (registers the within-session personalisation pipelines p1a / p1b, 2026-11-11)

class FinalStream4(FinalStream):
    """FinalStream with per-member input alignment: "ea" members see the causal-EA buffer (FinalStream), "rie" members
    a second buffer re-centred by the causal log-Euclidean mean of shrunk window covariances (training prior L0, n0 = 8);
    both buffers hold the last 16 windows and every member runs AdaBN on its own buffer (= mix_stream.MixTTA)."""
    def __init__(self, nets, aligns, R0, L0, lam, device, info, spec, n0=8, chunk=16, perm=None):
        self.aligns, self.lam = list(aligns), lam
        self.L0 = None if L0 is None else torch.as_tensor(L0, dtype=torch.float64, device=device)
        super().__init__(nets, R0, device, info, spec, n0=n0, chunk=chunk, perm=perm)

    def reset_state(self):
        super().reset_state(); self.rbuf = []; self.lacc = None if self.L0 is None else self.L0 * self.n0

    @torch.no_grad()
    def predict(self, X):
        out = []
        for x in torch.as_tensor(X, dtype=torch.float32, device=self.dev):
            if self.perm is not None: x = x[self.perm]
            xc = x - x.mean(-1, keepdim=True); self.acc = self.acc + xc @ xc.T / x.shape[-1]; self.t += 1
            self.buf = (self.buf + [_inv_sqrt(self.acc / (self.n0 + self.t)) @ x])[-self.chunk:]; xe = torch.stack(self.buf); xr = None
            if self.lacc is not None:
                self.lacc = self.lacc + shrunk_logcov(x.double()[None], self.lam)[0]
                self.rbuf = (self.rbuf + [_fn(_fn(self.lacc / (self.n0 + self.t), torch.exp), torch.rsqrt).float() @ x])[-self.chunk:]; xr = torch.stack(self.rbuf)
            P = torch.stack([self._fwd(n, xe if a == "ea" else xr).softmax(-1) for n, a in zip(self.nets, self.aligns)]).double().cpu().numpy()
            Z = {i: T.normalize(self.feat[i]["f"].flatten().double().cpu().numpy()) for i in self.info["W0"]}
            out.append(int(self.adapter.step(P, Z).argmax()))
        return torch.as_tensor(out, device=self.dev)


def load4(path, meta):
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
    return FinalStream4(nets, ck["aligns"], ck["R0"], ck["L0"], ck["lam"], meta["device"], info, ck["pipeline"], n0=ck["n0"], chunk=ck["chunk"], perm=perm)
'''

SUBMISSION4 = FP.SUBMISSION.replace("65-member ensemble with causal, label-free per-session adaptation",
                                    "v4 ensemble (EA + Riemannian-aligned members) with causal, label-free per-session adaptation") \
                           .replace('name = "FX65-TTAv2a"', 'name = "FXv4-TTAv2a"').replace("final_lib.load(", "final_lib.load4(")


PERS = {"p1a": ("PHead", "jmnet, transform and FBCNet", "0.1", "every window", "25 % / 75 %"),
        "p1b": ("PHead", "jmnet and transform", "0.3", "every 5 windows", "50 % / 50 %")}
VALID = {"v2a": "75.05 % cell-mean balanced accuracy vs 73.56 % for the 65-member EA\n  ensemble with the same adaptation (+1.48 ± 0.15, better in 26 of 27 jobs; pre-registered rounds +1.82 ± 0.28, 9 / 9).",
         "p1a": "75.74 % cell-mean balanced accuracy (v4 ensemble + personal heads p1a) vs 75.05 % without\n  the personal heads; on the pre-registered held-out rounds p4–p9 +0.49 ± 0.06 (13 / 18 jobs better).",
         "p1b": "75.64 % cell-mean balanced accuracy (v4 ensemble + personal heads p1b) vs 75.05 % without\n  the personal heads; on the pre-registered held-out rounds p4–p9 +0.47 ± 0.07 (17 / 18 jobs better)."}


def readme_pers(pipeline):
    if pipeline not in PERS: return ""
    _, kinds, lam, every, mix = PERS[pipeline]
    return ("5. **Personal heads** (pipeline `%s`, `tta_ops3.py`), within the session only: from the 21st window on, every head\n"
            "   member (%s) refits (%s) a kernel-ridge classifier on its own normalised head features of\n"
            "   the session's windows so far (ridge %s, pulled toward the trained classifier). Targets = the argmax of the\n"
            "   adapted ensemble consensus after Sinkhorn class balancing; windows weighted by member agreement x confidence.\n"
            "   The member's output becomes original / personal = %s before the group-weighted average and prior correction.\n"
            % (pipeline, kinds, every, lam, mix))


def make_lib4(out, rnd):
    FP.make_lib(out, rnd); lib = out / "final_lib.py"; shutil.copy(HERE / "tta_ops3.py", out / "tta_ops3.py")
    segs = FP.segments(HERE / "xobj.py", ["_fn", "shrunk_logcov"])
    lib.write_text(lib.read_text() + "\n\n\n# ------------------------------------------------------------------------------------------------ verbatim from xobj.py\n"
                   + "\n\n\n".join(segs) + NEW_CODE4)
    (out / "submission.py").write_text(SUBMISSION4)
    txt = (HERE / "final_README4.md").read_text(); key = FP.DATA_LINE["all"]; assert key in txt, "README data line changed"
    pl = PIPE[0] if PIPE else "v2a"
    (out / "README.md").write_text(txt.replace(key, FP.DATA_LINE.get(rnd, key)).replace("{VERIFY}", VERIFY_TXT.format(v=VERIFY_AT[pl]) if pl in VERIFY_AT else "Round-package verification: see FINAL_MODEL.md.")
                                   .replace("{PERS}", readme_pers(pl)).replace("{VALID}", VALID.get(pl, VALID["v2a"])))


def dump_name(name, spec):
    """final_pack member name -> the xform.fdump name (zoo members carry their wrap: ':view' / ':seg<start>')."""
    if spec[0] != "zoo" or spec[4] is None: return name
    return name + (":view" if spec[4] == "view" else f":seg{spec[4][0]}")


def rie_members(k, rnd):
    import tech                                                     # tech.ARCH = the focal students' JMNet
    d = RIE_CACHE / f"k{k}_{rnd}"; specs, kinds, grp, names = [], [], [], []
    for g in RFX:
        for i, (bb, ar, sd) in enumerate(torch.load(d / f"{g}.pt", map_location="cpu", weights_only=False)):
            specs.append(("zoo", bb, dict(ar), sd, None)); kinds.append(bb); grp.append(g); names.append(f"{g}:{i}:{bb}")
    for g, model, s in RXF:
        sd = torch.load(d / f"{g}_s{s}.pt", map_location="cpu")
        specs.append(("xf", model, sd) if model else ("zoo", "jmnet", dict(tech.ARCH), sd, None))
        kinds.append("xf" if model else "jmnet"); grp.append(g); names.append(f"{g}:s{s}:{'xf' if model else 'jmnet'}")
    for v in RXC:
        m = pickle.loads((d / f"R_{v}.pkl").read_bytes()); clf = m["clf"]; assert list(clf.classes_) == [0, 1, 2]
        z = np.random.default_rng(0).normal(size=(5, clf.coef_.shape[1])); a = z @ clf.coef_.T + clf.intercept_
        assert np.allclose(np.exp(a) / np.exp(a).sum(1, keepdims=True), clf.predict_proba(z), atol=1e-10)
        specs.append(("xc", dict(name=m["name"], ss=m["ss"], ctx=m["ctx"], mu0=m["mu0"], sd0=m["sd0"], coef=clf.coef_.copy(), intercept=clf.intercept_.copy())))
        g = f"R_{v.split('_')[0]}"; kinds.append("xc"); grp.append(g); names.append(f"{g}:{v}:xc")
    mask = [kd in ("jmnet", "xf") for kd in kinds]
    return specs, kinds, grp, names, mask


def members4(k, rnd, design):
    """EA members (final_pack order) then Riemannian ones (xmix order), filtered by the design; weights as fx4.assemble."""
    es, ek, eg, en, em, _ = FP.members(k, rnd); en = [dump_name(n, s) for n, s in zip(en, es)]
    rows = [(s, kd, g, n, m, "ea") for s, kd, g, n, m in zip(es, ek, eg, en, em)]
    if design.get("rie_members"): rows += [(s, kd, g, n, m, "rie") for s, kd, g, n, m in zip(*rie_members(k, rnd))]
    keep = set(design["ea_members"]) | set(design.get("rie_members", [])); sel = [r for r in rows if r[3] in keep]
    missing = keep - {r[3] for r in sel}
    if missing: raise KeyError(f"design members not found: {sorted(missing)[:5]}")
    dgrp = [RGRP.get(r[2], r[2]) if r[5] == "rie" else r[2] for r in sel]; cnt = {g: dgrp.count(g) for g in set(dgrp)}
    w = [design["group_weights"].get(g, 0.0) / cnt[g] for g in dgrp]
    if "w" in design: w = [float(design["w"][r[3]]) for r in sel]
    return [r[0] for r in sel], [r[1] for r in sel], dgrp, [r[3] for r in sel], [r[4] for r in sel], w, [r[5] for r in sel]


def train_L0(rnd):
    """prior of the causal log-Euclidean mean = mean log shrunk covariance of the training windows (xobj.rie_train)."""
    import bbcore as B, final_train, xobj  # noqa: F401  (final_train patches the pseudo-rounds)
    X, M, ch = B.load("proteus"); C = B.C
    r = {"round": rnd, "U": []} if rnd in ("all", "wu") else next(x for x in C.rounds("proteus", "main") if x["round"] == rnd)
    tr, _, _ = C.round_sets(M, r); return xobj.rie_train(X[tr], M.sess.values[tr], LAM)[1].numpy()


def pack4(k, rnd, out, R0, L0, design):
    PIPE[:] = [design.get("pipeline", "v2a") if isinstance(design.get("pipeline", "v2a"), str) else "custom"]; make_lib4(out, rnd); specs, kinds, grp, names, mask, w, aligns = members4(k, rnd, design)
    spec = design.get("pipeline", "v2a"); spec = spec if isinstance(spec, str) else [list(s) for s in spec]
    torch.save(dict(members=specs, kinds=kinds, grp=grp, names=names, mask=mask, w=w, aligns=aligns, R0=np.asarray(R0, dtype=np.float32),
                    L0=None if "rie" not in aligns else np.asarray(L0, dtype=np.float64), lam=LAM, n0=8, chunk=16, pipeline=spec, n_chans=41, n_times=480,
                    round=rnd, k=k, design=design, ch_names=json.loads((ROOT / "results" / "analysis" / "ch_names.json").read_text())), out / "final_members.pt")
    return len(specs), {g: grp.count(g) for g in sorted(set(grp))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--design", required=True); ap.add_argument("--round", default="all"); ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--out", required=True); ap.add_argument("--zip", default=None); a = ap.parse_args()
    design = json.loads(Path(a.design).read_text()); out = Path(a.out)
    n, g = pack4(a.k, a.round, out, FP.train_R0(a.round), train_L0(a.round) if design.get("rie_members") else None, design); print(f"packed {n} members {g} -> {out}")
    if a.zip:
        z = Path(a.zip); z.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
            for p in sorted(out.iterdir()):
                if p.is_file() and p.suffix in (".py", ".pt", ".md"): f.write(p, p.name)
        print(f"zip {z} ({z.stat().st_size / 1e6:.1f} MB)")
