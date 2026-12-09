"""Package "R4n" = R4 (final_pack7.py) WITHOUT the routing seed (2026-11-14, task N; docs/R4N_PACKAGE_1114.md).

R4n is the build variant without the support tables. R2 / R3 / R4
store <= 200 labelled training windows per participant (head features + true labels, `final_route.pt`: seed_F / seed_Y) and put
them into the kernel-ridge history of the personal heads of a routed session (tta_ops_ra.PHeadR). R4n removes that:

  identification      unchanged (raw-EEG identifier `ident_tables.npz`; model-feature identity = per-participant MEAN head features)
  personal heads      plain p1a (tta_ops3.PHead: the current session's windows + consensus pseudo-labels only), routed or not
  personal experts    unchanged (ExpertMix alpha 0.1; networks trained offline on public data)
  = offline config V1 of backbone/xc2_seed.py = xra_route.spec_of(NAMED["X10"])  (results/xform/c2: 77.850 vs R4 77.949 on 27 jobs)

Nothing is retrained and no member / table is recomputed: the folder is DERIVED from an existing, unpatched R4 folder built by
final_pack7.py (which is not touched): copy -> pipeline PHeadR -> PHead -> seed arrays deleted from final_route.pt -> loader line
of final_lib.py -> name / README. The speed patch is applied afterwards with final_fast.py (copy / zip), as for R4.

  python final_pack8.py derive    --src ../submission/final_v4a_p1a_r4 --out ../submission/final_v4a_p1a_r4n
  python final_pack8.py note      --out <folder> --note "<verification sentence>"                 README paragraph of this build
  python final_pack8.py inventory --out ../submission/final_v4a_p1a_r4n_fast [--json f.json]     every array of the data files
"""
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; S5 = ROOT / "results" / "xform" / "s5"
SEED_KEYS = ("seed_F", "seed_Y", "seed_subj", "seed_rows", "seed_names")
ROUTE_KW = ("T0", "hi", "c_seed", "every_seed", "vote", "stagger")       # what final_pack5.route_spec added to PHead

LIB_OLD = '''    Y = np.asarray(rt["seed_Y"], np.float64); subj = np.asarray(rt["seed_subj"]).astype(str)
    seed = _Shared({int(i): dict(F=T.normalize(np.asarray(F, np.float64)), Y=Y, subj=subj) for i, F in rt["seed_F"].items()})
'''
LIB_NEW = '''    assert not any(k.startswith("seed") for k in rt), "R4n: final_route.pt must not hold training examples"
    seed = _Shared({})                                                  # R4n (final_pack8.py): no stored training windows / labels; personal heads = plain PHead
'''
README_REP = {
    "known-participant routing with personal experts (R4)": "known-participant routing to personal experts, no stored training examples (R4n)",
    """   and the output is identical to the unrouted model. For a routed session:
   - *seeded personal heads*: up to 200 class-balanced training windows of that participant (head features with their
     true labels, stored in `final_route.pt`) are added to the kernel-ridge history of the personal heads of step 5,
     which then use the adapted ensemble output after the personal heads as pseudo-labels;
   - *personal experts*:""":
    """   and the output is identical to the unrouted model. For a routed session:
   - the personal heads of step 5 are NOT changed: routed or not, they are fitted only from the current session's
     delivered windows with consensus pseudo-labels. No training window, training feature or training label is stored
     in this package or used at evaluation time (the earlier builds R2–R4 seeded the personal heads with labelled
     training windows; that step is removed here, `tta_ops_ra.PHeadR` is not part of the pipeline);
   - *personal experts*:""",
    "(step 5) and, in routed sessions, a seeded personal head (step 6); it is not used for the identification.": "(step 5); it is not used for the identification.",
    "both with a linear head -> personal heads of step 5 and seeded heads of\n     step 6; not used for the identification)": "both with a linear head -> personal heads of step 5;\n     not used for the identification)",
    "`tta_ops_ra.py` (adaptation, routed personal heads, expert mixing)": "`tta_ops_ra.py` (adaptation; of `tta_ops_ra.py` only `route` and `ExpertMix` are used)",
    "`final_route.pt` (training participants' mean\nhead features, seed windows' head features and labels, weights of the 40 personal experts).":
    "`final_route.pt` (training participants' mean\nhead features — one vector per participant and member, no labels —, weights of the 40 personal experts).",
}
README_NOTE = """- **This build (R4n)** = the build described above with the seeding of the personal heads removed (see step 6), so that
  evaluation-time adaptation uses the current session's unlabelled windows only. Replayed on the 27 jobs of the original
  rounds: 77.85 % (the seeded build 77.95 %, difference −0.10 ± 0.06; rounds p4–p9 −0.03 ± 0.07). {VERIFY}
"""


def noseed_pipeline(pipe):
    """the routed pipeline with PHeadR(seed kwargs) -> plain PHead (the p1a kwargs), everything else unchanged."""
    sys.path.insert(0, str(HERE)); import tta_core as T, tta_ops3  # noqa: F401
    p1a = dict(dict((n, kw) for n, kw in T.PIPELINES["p1a"])["PHead"]); out = []
    for n, kw in pipe:
        if n == "PHeadR":
            kw2 = {a: b for a, b in kw.items() if a not in ROUTE_KW}; assert kw2 == p1a, (kw2, p1a); out.append(["PHead", kw2])
        else: out.append([n, dict(kw)])
    assert [n for n, _ in out] == ["T3A", "CProto", "PHead", "Ens", "SoftPrior", "ExpertMix"], out
    return out


def stage_derive(src, out, verify_note=""):
    import torch
    src, out = Path(src).resolve(), Path(out).resolve(); assert src.is_dir() and not out.exists(), "src must exist, out must not"
    assert "final_lib.fast(" not in (src / "submission.py").read_text(), "derive from the UNPATCHED folder (apply final_fast.py afterwards)"
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("__pycache__"))
    ck = torch.load(out / "final_members.pt", map_location="cpu", weights_only=False); assert ck["design"]["name"] == "v4a_p1a_r4", ck["design"]["name"]
    old = [(n, dict(kw)) for n, kw in ck["pipeline"]]; new = noseed_pipeline(old); ck["pipeline"] = new
    ck["design"] = dict(ck["design"], name="v4a_p1a_r4n", pipeline=new, route=dict(ck["design"]["route"], seed=False))
    torch.save(ck, out / "final_members.pt")
    rt = torch.load(out / "final_route.pt", map_location="cpu", weights_only=False); n0 = (out / "final_route.pt").stat().st_size
    drop = [k for k in rt if k.startswith("seed")]; assert set(drop) <= set(SEED_KEYS) and "seed_F" in drop and "seed_Y" in drop, drop
    for k in drop: del rt[k]
    rt["cfg"] = dict(rt["cfg"]); torch.save(rt, out / "final_route.pt")
    lib = out / "final_lib.py"; t = lib.read_text(); assert t.count(LIB_OLD) == 1; lib.write_text(t.replace(LIB_OLD, LIB_NEW))
    sub = out / "submission.py"; t = sub.read_text(); assert t.count('name = "FXv4-p1a-R4"') == 1; sub.write_text(t.replace('name = "FXv4-p1a-R4"', 'name = "FXv4-p1a-R4n"'))
    rd = out / "README.md"; t = rd.read_text()
    for a, b in README_REP.items(): assert t.count(a) == 1, f"README template changed: {a[:60]!r}"; t = t.replace(a, b)
    a = "\n## Files"; assert t.count(a) == 1; t = t.replace(a, README_NOTE.replace("{VERIFY}", verify_note).rstrip("\n") + "\n" + a)
    assert "seeded" not in t.replace("seeded the personal heads", "").replace("seeded build", "") and "seed windows" not in t, "README still describes seeding"
    rd.write_text(t)
    print(f"R4n: {src.name} -> {out}; pipeline {[n for n, _ in new]}; dropped from final_route.pt {drop}: {n0 / 1e6:.1f} -> {(out / 'final_route.pt').stat().st_size / 1e6:.1f} MB")


def _walk(o, path, out, depth=0):
    """every numpy array / torch tensor reachable from o -> (path, shape, dtype); network specs (state dicts) are summarised."""
    import torch
    if isinstance(o, torch.Tensor): out.append((path, tuple(o.shape), str(o.dtype).replace("torch.", "")))
    elif isinstance(o, np.ndarray): out.append((path, tuple(o.shape), str(o.dtype)))
    elif isinstance(o, dict):
        for k, v in o.items(): _walk(v, f"{path}[{k!r}]", out, depth + 1)
    elif isinstance(o, (list, tuple)) and len(o) and not all(isinstance(x, (str, int, float, bool, type(None))) for x in o):
        for i, v in enumerate(o): _walk(v, f"{path}[{i}]", out, depth + 1)
    elif hasattr(o, "shape") and hasattr(o, "dtype") and not np.isscalar(o):
        try: out.append((path, tuple(o.shape), str(o.dtype)))
        except Exception: pass                                           # noqa: BLE001


def stage_inventory(out, jf=None):
    """lists every array of final_route.pt and ident_tables.npz, and for final_members.pt every array that is not a network weight;
    flags arrays whose first dimension equals the number of training windows or of seed rows (none may remain)."""
    import torch, pandas as pd
    out = Path(out).resolve(); rt = torch.load(out / "final_route.pt", map_location="cpu", weights_only=False); K = len(rt["subjects"]); ntr = int(rt["n_train"])
    M = pd.read_csv(ROOT / "results" / "analysis" / "windows_meta.csv"); nall = len(M); res = dict(folder=out.name, subjects=K, n_train=ntr, files={})
    print(f"{out.name}: {K} participants {list(rt['subjects'])}, training windows of this build {ntr} (public data {nall} windows)")
    print("\nfinal_route.pt")
    rows = []
    for k, v in rt.items():
        if k == "experts":
            arr = []; _walk(v, "experts", arr); nnet = sum(len(x) for x in v.values()); big = max((int(np.prod(s)) for _, s, _ in arr), default=0)
            first = sorted({s[0] for _, s, _ in arr if len(s)}); rows.append(("experts", f"{len(v)} participants x {nnet // len(v)} networks", f"{len(arr)} weight tensors, {sum(int(np.prod(s)) for _, s, _ in arr) / 1e6:.2f} M values",
                                                                                 "trained network weights (per participant)")); res["expert_first_dims"] = first; continue
        if isinstance(v, dict) and k != "cfg":
            arr = []; _walk(v, k, arr); shp = sorted({s for _, s, _ in arr}); rows.append((k, f"dict of {len(v)} arrays", f"shapes {shp[:4]}{' ...' if len(shp) > 4 else ''}", ""))
        elif hasattr(v, "shape"): rows.append((k, type(v).__name__, str(tuple(v.shape)), ""))
        else: rows.append((k, type(v).__name__, str(v) if len(str(v)) < 90 else str(v)[:87] + "...", ""))
    note = {"subjects": "participant ids of the training set (model-internal)", "fid_ids": "member indices used for the model-feature identity", "fid_w": "their weights",
            "fid_mu": "per member: (participants, feature dim) MEAN head feature of each training participant — no labels, one row per participant",
            "names": "member names", "n_train": "count", "round": "", "k": "", "cfg": "routing constants"}
    for k, a, b, c in rows: print(f"  {k:10s} {a:34s} {b:60s} {c or note.get(k, '')}")
    res["files"]["final_route.pt"] = [dict(key=k, type=a, shape=b, note=c or note.get(k, "")) for k, a, b, c in rows]
    assert not any(k.startswith("seed") for k in rt), "seed arrays present"
    for i, m in rt["fid_mu"].items(): assert m.shape[0] == K, (i, m.shape)
    z = np.load(out / "ident_tables.npz", allow_pickle=False); print("\nident_tables.npz"); res["files"]["ident_tables.npz"] = []
    for k in z.files:
        s = z[k].shape; per = "per participant" if (len(s) and s[0] == K) else ("scalar / constant" if z[k].size <= 8 else "shared (all training participants)")
        print(f"  {k:12s} {str(s):22s} {str(z[k].dtype):10s} {per}"); res["files"]["ident_tables.npz"].append(dict(key=k, shape=list(s), dtype=str(z[k].dtype), note=per))
    ck = torch.load(out / "final_members.pt", map_location="cpu", weights_only=False); arr = []
    for k, v in ck.items():
        if k != "members": _walk(v, k, arr)
    print("\nfinal_members.pt (outside the member specs)"); res["files"]["final_members.pt"] = []
    for p, s, d in arr: print(f"  {p:40s} {str(s):16s} {d}"); res["files"]["final_members.pt"].append(dict(key=p, shape=list(s), dtype=d))
    marr = []; _walk(ck["members"], "members", marr); allarr = arr + marr; ea = []; _walk(rt, "route", ea); allarr += ea + [(k, z[k].shape, str(z[k].dtype)) for k in z.files]
    sus = [(p, s) for p, s, _ in allarr if len(s) and s[0] in (ntr, nall) and ntr > 100]
    # label-like arrays: integer / one-hot arrays with one row per window
    print(f"\nmember specs: {len(marr)} arrays (network weights, classifier weights, standardisation priors, templates); "
          f"largest first dimension {max((s[0] for _, s, _ in marr if len(s)), default=0)}")
    print(f"arrays with one row per training window ({ntr}) or per public window ({nall}) in the three data files: {len(sus)} {sus[:6]}")
    lab = []; big = sorted([(s[0], p, s) for p, s, _ in marr if len(s)], reverse=True)[:6]

    def scan(o, path):                                                   # label-like arrays: >= 100 entries, every value in {0, 1, 2} (class ids / one-hot rows)
        if isinstance(o, torch.Tensor): o = o.detach().cpu().numpy()
        if isinstance(o, np.ndarray):
            if o.dtype.kind in "iufb" and o.size >= 100 and (o.ndim == 1 or (o.ndim == 2 and o.shape[1] == 3)) and np.isin(o, (0, 1, 2)).all():
                if o.ndim == 2: ok = bool((o.sum(1) == 1).all())             # one-hot rows
                else: _, cnt = np.unique(o, return_counts=True); ok = len(cnt) > 1 and cnt.min() >= 0.05 * o.size   # class ids (not e.g. a filter's [1, 0, 0, ...])
                if ok: lab.append((path, tuple(o.shape)))
        elif isinstance(o, dict):
            for k, v in o.items(): scan(v, f"{path}[{k!r}]")
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o): scan(v, f"{path}[{i}]")

    scan(ck, "members.pt"); scan(rt, "route.pt"); scan({k: z[k] for k in z.files}, "ident")
    print(f"largest first dimensions among the member-spec arrays: {[(n, p.split('[')[-1][:40], s) for n, p, s in big]}")
    print(f"label-like arrays (>= 100 values, all in {{0, 1, 2}}; vector with every value >= 5 % of the entries, or (n, 3) one-hot rows): {len(lab)} {lab[:6]}")
    res.update(per_window_arrays=[p for p, _ in sus], label_like_arrays=[p for p, _ in lab], largest_member_arrays=[dict(first_dim=n, path=p, shape=list(s)) for n, p, s in big],
               n_arrays=len(allarr), files_in_folder=sorted(p.name for p in out.iterdir() if p.is_file()))
    print("data files in the folder:", [p.name for p in sorted(out.iterdir()) if p.is_file() and p.suffix in (".pt", ".npz")])
    if jf: Path(jf).parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(jf, "w"), indent=1, default=str)
    assert not sus and not lab, "a per-window table or a label array remains"


def stage_note(out, note):
    """put the verification sentence into the R4n paragraph of <out>/README.md (replaces an earlier one)."""
    rd = Path(out) / "README.md"; t = rd.read_text(); key = "rounds p4–p9 −0.03 ± 0.07)."; i = t.index(key) + len(key); j = t.index("\n## Files")
    rd.write_text(t[:i] + (" " + note.strip() if note.strip() else "") + "\n" + t[j:]); print("README note:", note.strip()[:100])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["derive", "inventory", "note"]); ap.add_argument("--src", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None); ap.add_argument("--note", default=""); a = ap.parse_args()
    if a.stage == "derive": stage_derive(a.src, a.out, a.note)
    elif a.stage == "note": stage_note(a.out, a.note)
    else: stage_inventory(a.out, a.json)
