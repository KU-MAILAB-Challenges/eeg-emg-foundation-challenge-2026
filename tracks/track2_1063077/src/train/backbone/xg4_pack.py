"""Fork G4 (2026-11-18): FINAL packages "F2n + PMo" (personal bundle-M classifiers mixed at 0.2 on routed windows). Nothing is uploaded.
  bases   submission/g4_src/f2n  = track2_lcm/submissions/_FINAL_GenkiDama/PROTEUS_r5a2_lf6_rlg_r2.zip (uploaded F2n, sha256 1dad4aa5...)
          submission/g4_src/p2   = lcm's PROTEUS_r5a2_lf6_rlg_p2.zip (F2n with the exact GPU relabel operator, sha256 8b6911a5...)   both copied, never modified
  train   PMo for all 10 participants on all 14 public sessions: per bundle-M member, the features / per-session standardisation of final_pack9.train_m
          ('all' model), one LogisticRegression per participant on that participant's own windows (C of the member, class_weight balanced) -> results/xform/next/g4/pm_final.pt
  build   submission/final_f2n_pmo, submission/final_f2n_p2_pmo (+ pm_mix.py, final_pm.pt; submission.py loader line / Solver name; README section) and the
          w = 0 check folders results/xform/next/g4/check/{f2n_w0,p2_w0}
  zip     deliverables/PROTEUS_final_f2n_pmo.zip, PROTEUS_final_f2n_p2_pmo.zip (refuses to overwrite)        check   static gates
    python xg4_pack.py train|build|zip|check
"""
import hashlib, json, os, pickle, shutil, sys, zipfile
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; G4 = ROOT / "results/xform/next/g4"; SRC = ROOT / "submission/g4_src"; MODELS = ROOT / "results/xform/s7/models"
VAR = {"f2n": ("final_f2n_pmo", "FXv4-p1a-R5a2+LF6+RLG", "FXv4-p1a-R5a2+LF6+RLG+PM"), "p2": ("final_f2n_p2_pmo", "FXv4-p1a-R5a2+LF6+RLG-P2", "FXv4-p1a-R5a2+LF6+RLG-P2+PM")}
W_PM = 0.2

PM_MIX = '''"""Personal bundle-M classifiers ("PMo") for known participants — added to the F2n package (backbone/xg4_pack.py, 2026-11-18).
For every public participant, each of the 8 bundle-M members (time-delay-covariance features -> logistic regression, m_feats.py / final_lib.TdcNP)
has a second logistic regression trained on that participant's own public windows only (same features, same standardisation; final_pm.pt holds
only these coefficient matrices). On a window where the participant identification routes the session to a participant (exactly the windows on
which the expert posteriors are mixed in: position >= T0 and identification posterior >= hi), the final posterior becomes
    E <- (1 - w) E + w * mean over the 8 members of softmax(z_m @ coef_m[a].T + intercept_m[a]),     w = 0.2
where z_m is the member's own standardised, clipped feature vector of the current window (already computed for the general classifier) and a
is the routed participant. Sessions that are never routed are untouched. With w = 0 the package returns the base decisions exactly.
"""
import os
import numpy as np, torch
import final_lib as FL

_z0 = FL._StdNP._z
_route0 = FL.FinalStream5._route


def _z_keep(self, f):
    z = _z0(self, f); self._zraw = z; return z


def _pm_nets(self):
    v = self.__dict__.get("_pm_cache")
    if v is None or v[0] is not self.nets:
        by = {n.m["name"]: n for n in self.nets if isinstance(n, FL.TdcNP)}; v = (self.nets, [by.get(q) for q in self.st.pm["names"]]); self.__dict__["_pm_cache"] = v
    return v[1]


def _route_pm(self, Z):
    _route0(self, Z); pm = getattr(self.st, "pm", None)
    if pm is None or "expert" not in Z: return
    a = int(np.asarray(Z["ident"])[:len(self.st.subjects)].argmax()); acc = np.zeros(3)
    for q, n in zip(pm["names"], _pm_nets(self)):
        if n is None or getattr(n, "_zraw", None) is None or n.n != self.rt: pm["stale"] += 1; return        # feature of the current window not available: no mix
        z = np.clip(n._zraw, -n.m["clip"], n.m["clip"]); s = z @ pm["coef"][q][a].T + pm["intercept"][q][a]; s = s - s.max(); p = np.exp(s); acc += p / p.sum()
    Z["pm"] = acc / len(pm["names"])


def _step_pm(self, P, Z):
    Z = dict(Z); self.s._route(Z); E = self.ad.step(P, Z)
    if "pm" in Z:
        pm = self.s.st.pm; pm["n_mix"] += 1; E = (1.0 - pm["w"]) * np.asarray(E, np.float64) + pm["w"] * Z["pm"]
    return E


def install(model, d):
    pm = torch.load(os.path.join(str(d), "final_pm.pt"), map_location="cpu", weights_only=False); fs = getattr(model, "fs", model); st = fs.st
    assert [str(s) for s in pm["subjects"]] == list(st.subjects), "personal classifiers / routing tables: participants differ"
    have = {n.m["name"]: n for n in fs.nets if isinstance(n, FL.TdcNP)}; assert all(q in have and pm["coef"][q].shape[2] == have[q].m["coef"].shape[1] for q in pm["names"]), "bundle-M members missing"
    st.pm = dict(w=float(pm["w"]), names=[str(q) for q in pm["names"]], coef={q: np.asarray(v, np.float64) for q, v in pm["coef"].items()},
                 intercept={q: np.asarray(v, np.float64) for q, v in pm["intercept"].items()}, n_mix=0, stale=0)
    FL._StdNP._z = _z_keep; FL.FinalStream5._route = _route_pm; FL._RouteAdapter.step = _step_pm
    return model
'''

README_ADD = """
## Personal bundle-M classifiers for known participants (added 2026-11-18; `pm_mix.py`, `final_pm.pt`)

For each of the 10 public participants, every one of the 8 bundle-M members (time-delay-covariance tangent features -> logistic regression)
has a second logistic regression that was trained on that participant's own public windows only (same features, same per-session
standardisation, same regularisation constant as the member's general classifier, class weights balanced). `final_pm.pt` holds only these
coefficient matrices (10 participants x 8 members x 3 classes x feature dimension) - no training windows, no labels.
At inference, on the windows where the participant identification routes the session (the same windows on which the expert posteriors
are mixed in), the final posterior is `E <- 0.8 E + 0.2 * mean of the 8 personal classifiers' posteriors` for the routed participant. The
personal classifiers read the member's already computed feature vector of the current window, so no additional feature computation is
needed. Sessions that are never routed (the relabel-gate sessions) are not changed. With the mixing weight set to 0 the package returns
the decisions of the base package exactly. Local evidence: held-out rounds, 18 jobs, mean of recording order and run-shuffled order
+0.28 +- 0.04 balanced-accuracy points (known-participant cells +0.90, unseen participants unchanged).
"""


def sha(p, algo="sha256"):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def train_one(name):
    import numpy as np, torch
    from sklearn.linear_model import LogisticRegression
    import bbcore as B, final_train, xs6_core as K  # noqa: F401
    import final_pack7 as P7
    E1 = K.E1; E1._limit(); X, M, ch = B.load("proteus"); C = B.C; rnd = P7._round(C, "all"); m = pickle.loads((MODELS / f"m_{name}_all.pkl").read_bytes()); cfg = m["cfg"]; K._CH = list(ch)
    tr, _, _ = C.round_sets(M, rnd); sess = M.sess.values[tr]; y = M.y.values[tr].copy(); subj = M.subject.values[tr].astype(str); fns = [K.parse_block(b) for b in cfg["blocks"]]
    Xtr, prior = E1.align_train(X[tr], sess, cfg["align"]); Ftr = K.feats(cfg, fns, m["aux"], Xtr.astype(np.float64), ch); del Xtr
    dmu = float(np.abs(Ftr.mean(0) - m["mu0"]).max()); dsd = float(np.abs(Ftr.std(0) + 1e-6 - m["sd0"]).max()); assert dmu < 1e-8 and dsd < 1e-8, (name, dmu, dsd)
    for s_ in np.unique(sess):
        i = sess == s_; Ftr[i] = np.clip((Ftr[i] - Ftr[i].mean(0)) / (Ftr[i].std(0) + 1e-6), -K.CLIP, K.CLIP)
    g = LogisticRegression(C=m["info"]["C"], max_iter=3000, class_weight="balanced").fit(Ftr, y); dg = float(np.abs(g.coef_ - m["clf"].coef_).max())    # the general classifier, refitted (check)
    S = sorted(set(subj)); coef, b, tra = [], [], {}
    for s in S:
        o = subj == s; c = LogisticRegression(C=m["info"]["C"], max_iter=3000, class_weight="balanced").fit(Ftr[o], y[o]); assert list(c.classes_) == [0, 1, 2]
        coef.append(c.coef_.astype(np.float64)); b.append(c.intercept_.astype(np.float64)); tra[s] = (int(o.sum()), int(len(set(sess[o]))), float((c.predict(Ftr[o]) == y[o]).mean()))
    return name, S, np.stack(coef), np.stack(b), dict(C=float(m["info"]["C"]), d=int(Ftr.shape[1]), n=int(len(tr)), dmu=dmu, dsd=dsd, d_general_coef=dg, per_subject=tra)


def stage_train():
    import numpy as np, torch
    from joblib import Parallel, delayed
    sys.path.insert(0, str(HERE)); names = json.loads((ROOT / "results/xform/e/s6_gPQ8/members.json").read_text())
    res = Parallel(n_jobs=8)(delayed(train_one)(n) for n in names); S = res[0][1]; assert all(r[1] == S for r in res)
    ck = torch.load(ROOT / "submission/final_v4a_p1a_r5a2_fast" / "final_members.pt", map_location="cpu", weights_only=False); spec = {s[1]["name"]: s[1] for s in ck["members"] if s[0] == "m1"}; assert sorted(spec) == sorted(names)
    rt = torch.load(ROOT / "submission/final_v4a_p1a_r5a2_fast" / "final_route.pt", map_location="cpu", weights_only=False); assert [str(s) for s in rt["subjects"]] == S, (rt["subjects"], S)
    for n, _, c, b, info in res:
        mm = pickle.loads((MODELS / f"m_{n}_all.pkl").read_bytes()); assert np.array_equal(spec[n]["coef"], mm["clf"].coef_.astype(np.float64)) and np.array_equal(spec[n]["mu0"], np.asarray(mm["mu0"], np.float64)), n
        assert c.shape == (len(S), 3, spec[n]["coef"].shape[1]); print(n, json.dumps(info), flush=True)
    out = dict(w=W_PM, subjects=S, names=names, coef={r[0]: r[2].astype(np.float32) for r in res}, intercept={r[0]: r[3].astype(np.float32) for r in res})
    torch.save(out, G4 / "pm_final.pt"); (G4 / "pm_final_record.json").write_text(json.dumps({r[0]: r[4] for r in res}, indent=1)); print("TRAIN_DONE", sha(G4 / "pm_final.pt"), (G4 / "pm_final.pt").stat().st_size)


def stage_build():
    import torch
    pm = torch.load(G4 / "pm_final.pt", map_location="cpu", weights_only=False)
    for v, (dst, n0, n1) in VAR.items():
        src = SRC / v; out = ROOT / "submission" / dst; assert not out.exists(), out; shutil.copytree(src, out)
        t = (out / "submission.py").read_text(); a = "        import final_lib, lcm_lf\n        return lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta)"
        assert t.count(a) == 1 and t.count(f'name = "{n0}"') == 1
        t = t.replace(a, "        import final_lib, lcm_lf, pm_mix\n        return pm_mix.install(lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta), d)").replace(f'name = "{n0}"', f'name = "{n1}"')
        (out / "submission.py").write_text(t); (out / "pm_mix.py").write_text(PM_MIX); shutil.copy(G4 / "pm_final.pt", out / "final_pm.pt"); (out / "README.md").write_text((out / "README.md").read_text().rstrip("\n") + "\n" + README_ADD)
        chk = G4 / "check" / f"{v}_w0"; chk.mkdir(parents=True, exist_ok=True)
        for f in out.iterdir():
            if f.name != "final_pm.pt" and not (chk / f.name).exists(): os.symlink(f, chk / f.name)
        torch.save(dict(pm, w=0.0), chk / "final_pm.pt"); print("built", out, len(list(out.iterdir())), "files")


def stage_zip():
    for v, (dst, _, _) in VAR.items():
        out = ROOT / "submission" / dst; zf = ROOT / "deliverables" / f"PROTEUS_{dst}.zip"; assert not zf.exists(), zf
        with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in sorted(out.iterdir()):
                assert f.is_file() and f.name != "__pycache__", f; z.write(f, f.name)
        print(zf, zf.stat().st_size, "md5", sha(zf, "md5"), "sha256", sha(zf))


def stage_check():
    import torch
    rec = {}
    for v, (dst, _, n1) in VAR.items():
        out = ROOT / "submission" / dst; zf = ROOT / "deliverables" / f"PROTEUS_{dst}.zip"; src = SRC / v; r = {}
        same = [f.name for f in src.iterdir() if sha(f) == sha(out / f.name)]; r["base_files"] = len(list(src.iterdir())); r["identical_to_base"] = len(same); r["changed"] = sorted(set(f.name for f in src.iterdir()) - set(same)); r["added"] = sorted(set(f.name for f in out.iterdir()) - set(f.name for f in src.iterdir()))
        rt = torch.load(out / "final_route.pt", map_location="cpu", weights_only=False); r["route_keys"] = sorted(rt); r["seed_keys"] = [k for k in rt if k.startswith("seed")]
        pm = torch.load(out / "final_pm.pt", map_location="cpu", weights_only=False); r["pm_keys"] = sorted(pm); r["pm_w"] = pm["w"]; r["pm_arrays"] = {q: list(c.shape) for q, c in pm["coef"].items()}; r["pm_bytes"] = (out / "final_pm.pt").stat().st_size
        cfg = json.loads((out / "lcm_lf_config.json").read_text()); r["lcm_seed"] = cfg.get("seed", None); r["relabel_gpu"] = cfg.get("relabel_gpu", None)
        with zipfile.ZipFile(zf) as z:
            r["zip_test"] = z.testzip(); nl = z.namelist(); r["zip_files"] = len(nl); r["zip_top_level_only"] = all("/" not in n for n in nl); r["zip_has_submission"] = "submission.py" in nl
            r["zip_equals_folder"] = sorted(nl) == sorted(f.name for f in out.iterdir()) and all(hashlib.sha256(z.read(n)).hexdigest() == sha(out / n) for n in nl)
        r["zip_bytes"] = zf.stat().st_size; r["md5"] = sha(zf, "md5"); r["sha256"] = sha(zf); r["solver"] = n1 if f'name = "{n1}"' in (out / "submission.py").read_text() else "?"; rec[v] = r
    (G4 / "static_check.json").write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    {"train": stage_train, "build": stage_build, "zip": stage_zip, "check": stage_check}[sys.argv[1]]()
