"""Seed tables from R5a2 member features under auth16 (user 11/17 ~18:20, F2n+ pre-registration lever b). Nothing is written under track2_jm.
jm's own table code path is run unchanged: `python <jm>/backbone/final_pack7.py tables --round R --k K --out <OUR folder> --alpha 0 --feats <OUR file>`
(= final_pack5.stage_tables: the round's training sessions streamed through the packaged members with the package's own final_lib (load5(tables=False) ->
FinalStream4; in an R5 folder final_pack9's load5 wrapper then applies the folder's final_bufmode.pt), head features of every member with a head recorded,
<= 200 class-balanced rows per participant by tta_ops_ra.seed_rows; final_pack7 then adds the SP / A1 heads to the seed set). --alpha 0 only skips loading
the 40 expert specs into the scratch final_route.pt; it does not touch the seed tables. The output folder is ours; jm's tree is only read (no bytecode).

  prep        folders under work/legacy/track2_local/seed_tables/<variant>/ (code files copied, weights copied from jm's ZIPs / round packages):
                r4_all            R4 ZIP (reproduction check of the shipped R4 tables)
                r5a2_auth16_all   R5a2 ZIP, final_bufmode auth16  -> THE tables for F2n+
                r5a2_b16_all      R5a2 ZIP with jm's R5m2 final_bufmode.pt (b16): isolates the buffer effect (control)
                r4_k0p1           jm submission/verify7r4_p1k0_fast (round reproduction check)
                r5a2_auth16_k0p1  jm submission/verify9r5a2_p1k0_fast (round tables, the only R5a2 round package jm has)
  run --variant V        (GPU, queue)   jm's command above in that folder
  compare                (CPU)          checks -> results/tables/seed_tables_r5a2.md section "Checks" data (json) + the F2n+ route file
                work/legacy/track2_local/seed_tables/final_route_r5a2_auth16_seed.pt = the R5a2 ZIP's final_route.pt + the five seed keys of r5a2_auth16_all
  python scripts/seed_tables_r5a2.py prep | run --variant r5a2_auth16_all | compare"""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, json, os, shutil, subprocess, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; JM = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_jm')); D = JM / "deliverables"; ST = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/seed_tables'))
Z = {"r4": (D / "PROTEUS_final_v4a_p1a_r4_fast.zip", "095e5aa35049ffbd997f02957492e8103c40ff14bbe59d4cd9a39a709882a86b"), "r5a2": (D / "PROTEUS_final_v4a_p1a_r5a2_fast.zip", "f84b60c955c99abb230c8f066f8761f7a563a90ea49fa0b54a89ef53bdc03dad"),
     "r5m2": (D / "PROTEUS_final_v4a_p1a_r5m2_fast.zip", "e8dbe606c6f761f8bf213d55d33c850a9fe8986194f70bd38940f4a33e16bb72")}
VAR = {"r4_all": ("all", 0), "r5a2_auth16_all": ("all", 0), "r5a2_b16_all": ("all", 0), "r4_k0p1": ("p1", 0), "r5a2_auth16_k0p1": ("p1", 0)}
ROUNDPK = {"r4_k0p1": JM / "submission/verify7r4_p1k0_fast", "r5a2_auth16_k0p1": JM / "submission/verify9r5a2_p1k0_fast"}
SEED_KEYS = ("seed_F", "seed_Y", "seed_subj", "seed_rows", "seed_names")


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def prep():
    ST.mkdir(parents=True, exist_ok=True); rec = {}
    for k, (z, sha) in Z.items(): assert digest(z) == sha, z
    for v in VAR:
        out = ST / v; assert not out.exists(), f"{out} exists: choose a new name"; out.mkdir()
        if v in ROUNDPK:
            src = ROUNDPK[v]
            for p in sorted(src.iterdir()):
                if p.is_file() and p.name not in ("final_route.pt", "ident_tables.npz", "README.md"): shutil.copy(p, out / p.name)
        else:
            with zipfile.ZipFile(Z["r4" if v.startswith("r4") else "r5a2"][0]) as zz:
                for n in zz.namelist():
                    if n not in ("final_route.pt", "ident_tables.npz", "README.md"): (out / n).write_bytes(zz.read(n))
            if v == "r5a2_b16_all":
                with zipfile.ZipFile(Z["r5m2"][0]) as zz: (out / "final_bufmode.pt").write_bytes(zz.read("final_bufmode.pt"))
        rec[v] = {p.name: digest(p) for p in sorted(out.iterdir()) if p.suffix in (".pt", ".py")}
    (ST / "PREP.json").write_text(json.dumps(rec, indent=1)); print(json.dumps({v: sorted(r) for v, r in rec.items()}, indent=1))


def run(v):
    rnd, k = VAR[v]; out = ST / v; assert (out / "final_lib.py").is_file() and not (out / "final_route.pt").exists(), "fresh prepared folder expected"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1"); env.pop("PYTHONPATH", None)
    cmd = [sys.executable, "-B", str(JM / "backbone/final_pack7.py"), "tables", "--round", rnd, "--k", str(k), "--out", str(out), "--alpha", "0", "--feats", str(out / "feats.npz")]
    print("RUN", " ".join(cmd), flush=True); r = subprocess.run(cmd, cwd=str(out), env=env)
    if r.returncode: raise SystemExit(f"jm tables stage failed ({r.returncode})")
    print("SEED_TABLES_DONE", v, digest(out / "final_route.pt"), flush=True)


def _cos(A, B):
    A = np.asarray(A, np.float64); B = np.asarray(B, np.float64); A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12); B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12); return (A * B).sum(1)


def cmp_seed(a, b):
    """seed tables a vs b: same rows / labels / participants / head names? per-head cosine of the features (rows aligned)."""
    ra, rb = np.asarray(a["seed_rows"]), np.asarray(b["seed_rows"]); same_rows = bool(np.array_equal(ra, rb))
    out = dict(rows_equal=same_rows, labels_equal=bool(same_rows and np.array_equal(np.asarray(a["seed_Y"]), np.asarray(b["seed_Y"]))), subj_equal=bool(same_rows and [str(x) for x in a["seed_subj"]] == [str(x) for x in b["seed_subj"]]),
               heads_equal=sorted(int(i) for i in a["seed_F"]) == sorted(int(i) for i in b["seed_F"]), names_equal=list(a.get("seed_names", [])) == list(b.get("seed_names", [])), n_rows=int(len(ra)), n_heads=len(a["seed_F"]))
    if same_rows and out["heads_equal"]:
        cs = {int(i): _cos(a["seed_F"][i], b["seed_F"][i]) for i in a["seed_F"]}; allc = np.stack(list(cs.values()))
        out.update(min_cosine=float(allc.min()), mean_cosine=float(allc.mean()), rows_min_cos_below_0p999=int((allc.min(0) < 0.999).sum()), rows_min_cos_below_0p99=int((allc.min(0) < 0.99).sum()),
                   bit_equal_heads=int(sum(np.array_equal(np.asarray(a["seed_F"][i]), np.asarray(b["seed_F"][i])) for i in a["seed_F"])), per_row_min_cos=allc.min(0))
    return out


def compare():
    import torch, pandas as pd
    ld = lambda p: torch.load(p, map_location="cpu", weights_only=False); res = {}
    with zipfile.ZipFile(Z["r4"][0]) as zz: (ST / "_ref_r4_route.pt").write_bytes(zz.read("final_route.pt"))
    with zipfile.ZipFile(Z["r5a2"][0]) as zz: (ST / "_ref_r5a2_route.pt").write_bytes(zz.read("final_route.pt"))
    R4 = ld(ST / "_ref_r4_route.pt"); R5 = ld(ST / "_ref_r5a2_route.pt"); R4r = ld(ROUNDPK["r4_k0p1"] / "final_route.pt")
    T = {v: ld(ST / v / "final_route.pt") for v in VAR if (ST / v / "final_route.pt").exists()}
    M = pd.read_csv(JM / "results/analysis/windows_meta.csv"); M["sess"] = M.subject + "_s" + M.session.astype(str)
    pos = M.sort_values(["sess", "run", "start"], kind="mergesort").groupby("sess").cumcount().reindex(M.index).values   # position of each public window in its session's recording-order stream
    pairs = [("r4_all", R4, "shipped R4 ZIP tables (reproduction)"), ("r4_k0p1", R4r, "jm verify7r4_p1k0_fast tables (round reproduction)"), ("r5a2_auth16_all", R4, "R4 tables (what P-G1a shipped)"),
             ("r5a2_b16_all", R4, "R4 tables (same buffer; R4 vs R5a2 member file)"), ("r5a2_auth16_all", "r5a2_b16_all", "the b16 control (buffer effect only)"), ("r5a2_auth16_k0p1", R4r, "round R4 tables")]
    for v, ref, what in pairs:
        if v not in T or (isinstance(ref, str) and ref not in T): continue
        c = cmp_seed(T[v], T[ref] if isinstance(ref, str) else ref); pr = c.pop("per_row_min_cos", None)
        if pr is not None:
            p_ = pos[np.asarray(T[v]["seed_rows"])]; c["rows_pos_lt_48"] = int((p_ < 48).sum()); c["min_cos_pos_lt_48"] = float(pr[p_ < 48].min()) if (p_ < 48).any() else None
            c["min_cos_pos_ge_48"] = float(pr[p_ >= 48].min()) if (p_ >= 48).any() else None; c["rows_below_0p999_pos_ge_48"] = int(((pr < 0.999) & (p_ >= 48)).sum())
        res[f"{v} vs {ref if isinstance(ref, str) else what}"] = dict(what=what, **c)
    if "r5a2_auth16_all" in T:
        new = T["r5a2_auth16_all"]; c = cmp_seed(new, R4); assert c["rows_equal"] and c["labels_equal"] and c["subj_equal"] and c["heads_equal"] and c["names_equal"], c
        assert [str(x) for x in new["seed_names"]] == [str(x) for x in R4["seed_names"]]
        out = dict(R5); out.update({k: new[k] for k in SEED_KEYS}); f = ST / "final_route_r5a2_auth16_seed.pt"; torch.save(out, f); back = ld(f)
        sys.path.insert(0, str(ROOT / "scripts")); import importlib.util as iu
        spec = iu.spec_from_file_location("bsp", ROOT / "scripts/build_seed_packages.py"); B = iu.module_from_spec(spec); spec.loader.exec_module(B)
        d = [q for k in R5 for q in B.diff_leaves(R5[k], back[k], k)] + [q for k in SEED_KEYS for q in B.diff_leaves(new[k], back[k], k)]; assert not d and set(back) == set(R5) | set(SEED_KEYS), d[:5]
        res["route_file"] = dict(path=str(f), sha256=digest(f), bytes=f.stat().st_size, keys=list(back), note="R5a2 ZIP final_route.pt (all keys unchanged, asserted) + seed_F / seed_Y / seed_subj / seed_rows / seed_names of r5a2_auth16_all")
    if "r5a2_auth16_k0p1" in T:
        R5r = ld(ROUNDPK["r5a2_auth16_k0p1"] / "final_route.pt"); new = T["r5a2_auth16_k0p1"]; out = dict(R5r); out.update({k: new[k] for k in SEED_KEYS}); f = ST / "round_k0_p1_final_route_r5a2_auth16_seed.pt"; torch.save(out, f)
        res["round_route_file"] = dict(path=str(f), sha256=digest(f), base=str(ROUNDPK["r5a2_auth16_k0p1"] / "final_route.pt"))
    res["fid_mu_note"] = {v: (float(max(np.abs(np.asarray(T[v]["fid_mu"][i]) - np.asarray(R5["fid_mu"][i])).max() for i in R5["fid_mu"])) if v.endswith("_all") and set(R5["fid_mu"]) <= set(T[v]["fid_mu"]) else None) for v in T}
    (ST / "compare.json").write_text(json.dumps(res, indent=1, default=str)); print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["prep", "run", "compare"]); ap.add_argument("--variant"); a = ap.parse_args()
    prep() if a.mode == "prep" else run(a.variant) if a.mode == "run" else compare()
