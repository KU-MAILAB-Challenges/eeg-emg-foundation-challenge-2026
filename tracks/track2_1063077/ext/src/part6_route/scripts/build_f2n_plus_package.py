"""F2n+ package (user 11/17 ~18:37, docs/EXPERIMENT_LOG.md "USER DECISION 11/17 ~18:37 KST"): R5a2 + auth16 + routing + LF6 + seed (seed tables from R5a2
member features under auth16) [+ bundles E1/SP/A1/C1 x factor], NO relabel gate. Code base = the F2n + P2 package r5a2_lf6_rlg_p2 (its lcm_lf.py with the
P2 block: relabel_gate false -> gate code not installed, bundle_vote_factor switch). Seed = the inverse of jm's R4 -> R4n derivation, as the P-G1a builder
(scripts/build_seed_packages.py, functions imported): (1) final_lib.py: the two R4n loader lines -> jm's R4 / R2 lines (patch_lib, text of the R4 ZIP asserted);
(2) final_members.pt: pipeline entry PHead -> PHeadR + ROUTE_KW and the design record (seeded_members with the R4 ZIP's member file; every other leaf
equal, check_members); (3) final_route.pt: the R5a2 route file + the five seed keys of --route (check_route: common keys equal leaf by leaf, seed heads =
members of the same index and name). Nothing is written under track2_jm; no existing package is edited.

  --route   the route file with the seed keys (default work/legacy/track2_local/seed_tables/final_route_r5a2_auth16_seed.pt from scripts/seed_tables_r5a2.py
            compare). Only the five seed keys are taken from it; every other key of it must equal the R5a2 route file (asserted).
  --bundle  bundle_vote_factor shipped in lcm_lf_config.json (1.5 if lever a passes, else 1.0)
  --out     output root (default work/legacy/track2_local/packages/r5as_lf6_b<factor>); --name the folder / ZIP stem
  --tables-label  text for README / RECEIPT on how the seed tables were made (default: R5a2 auth16 wording)
Dry run of the build path (before the R5a2 tables exist): --route <P-G1a final_route.pt (R4 tables)> --out <scratch> --tables-label r4.
check/ (symlinks): seed_off (seed_F = {}), route_off (p_fire = p_hold = p_against), bvf10 / bvf15 (the other bundle factor).
Manifest: results/tables/f2n_plus_package.md.     python scripts/build_f2n_plus_package.py --bundle 1.5"""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, importlib.util, json, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; PK = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages')); BASE = PK / "r5a2_lf6_rlg_p2/r5a2_lf6_rlg_p2"
BASE_ZIP = PK / "r5a2_lf6_rlg_p2/PROTEUS_r5a2_lf6_rlg_p2.zip"; R4ZIP = PK / "r5as_lf6_rlg/src/PROTEUS_final_v4a_p1a_r4_fast.zip"
ADDENDUM = PK / "r5as_lf6_rlg/src/README_addendum_common.md"; DEFAULT_ROUTE = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/seed_tables/final_route_r5a2_auth16_seed.pt'))
DROP = ("xt3_ops.py", "lcm_rlg_gpu.py")                                    # relabel-gate files: not used without the gate
OLD_TAB = ("computed for the R4 build by streaming the public\n  training sessions through its members — the first 71 members of this package, identical weights — with the batch-norm buffer of that build, the\n"
           "  last 15 windows)")
OLD_FILE = "`final_route.pt` (the R4 build's file = the R5a2 file + the seed tables)"
TAB_TXT = {"r5a2": ("computed with jm's table code (final_pack5 / final_pack7 `tables`) by streaming the public training sessions through the\n  members of this package "
                    "with its own buffer mode (auth16))", "`final_route.pt` (the R5a2 file + the seed tables computed from this package's members)"),
           "r4": (OLD_TAB, OLD_FILE)}


def B():
    spec = importlib.util.spec_from_file_location("bsp", ROOT / "scripts/build_seed_packages.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument("--route", default=str(DEFAULT_ROUTE)); ap.add_argument("--bundle", type=float, required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--name", default=None); ap.add_argument("--tables-label", default="r5a2", choices=list(TAB_TXT)); a = ap.parse_args()
    S = B(); ld = lambda p: torch.load(p, map_location="cpu", weights_only=False); f = float(a.bundle); tag = f"b{f:g}".replace(".", "")
    name = a.name or f"r5as_lf6_{tag}"; out = Path(a.out) if a.out else PK / name; pk = out / name; zf = out / f"PROTEUS_{name}.zip"
    assert not out.exists(), f"{out} exists: choose a new folder"; route = Path(a.route); assert route.is_file(), f"seed route file missing: {route}"
    assert S.digest(R4ZIP) == S.JMZ["r4"][1], "R4 ZIP"
    with zipfile.ZipFile(BASE_ZIP) as z:
        for n in z.namelist(): assert z.read(n) == (BASE / n).read_bytes(), f"P2 folder differs from its ZIP: {n}"
    pk.mkdir(parents=True); (out / "src").mkdir()
    with zipfile.ZipFile(BASE_ZIP) as z:
        for n in z.namelist():
            if n not in DROP: (pk / n).write_bytes(z.read(n))
    with zipfile.ZipFile(R4ZIP) as z:
        for n in ("final_members.pt", "final_lib.py", "README.md"): (out / "src" / f"r4_{n}").write_bytes(z.read(n))
    # ---- seed: (1) final_lib.py
    lib, lib_changes = S.patch_lib((BASE / "final_lib.py").read_text(), (out / "src/r4_final_lib.py").read_text()); (pk / "final_lib.py").write_text(lib)
    # ---- (2) final_members.pt
    ck = ld(BASE / "final_members.pt"); ck4 = ld(out / "src/r4_final_members.pt"); new, mem_rec = S.seeded_members(ck, ck4); torch.save(new, pk / "final_members.pt"); S.check_members(pk / "final_members.pt", ck)
    # ---- (3) final_route.pt = the R5a2 file + the five seed keys of --route
    rt = ld(BASE / "final_route.pt"); src = ld(route); assert set(S.SEED_KEYS) <= set(src), sorted(src)
    common = [k for k in src if k not in S.SEED_KEYS]; d = [x for k in common for x in S.diff_leaves(rt[k], src[k], k)] if set(common) <= set(rt) else ["keys"]; assert not d, ("route file is not the R5a2 file + seed keys", d[:5])
    rt_new = dict(rt); rt_new.update({k: src[k] for k in S.SEED_KEYS}); seed_rec = S.check_route(rt, rt_new, ck); torch.save(rt_new, pk / "final_route.pt")
    back = ld(pk / "final_route.pt"); assert not [x for k in rt_new for x in S.diff_leaves(rt_new[k], back[k], k)]
    # ---- config / submission / README / receipt
    cfg = json.loads((BASE / "lcm_lf_config.json").read_text()); cfg.update(relabel_gate=False, seed=True, bundle_vote_factor=f); (pk / "lcm_lf_config.json").write_text(json.dumps(cfg, indent=1))
    solver = "FXv4-p1a-R5a2s+LF6" + (f"+B{f:g}" if f != 1.0 else ""); t = (pk / "submission.py").read_text(); s0 = 'name = "FXv4-p1a-R5a2+LF6+RLG-P2"'; assert t.count(s0) == 1
    (pk / "submission.py").write_text(t.replace(s0, f'name = "{solver}"'))
    jm_readme = (PK / "r5as_lf6_rlg/jm_r5a2/README.md").read_text(); readme = S.build_readme(jm_readme, ADDENDUM.read_text(), (out / "src/r4_README.md").read_text(), seed_rec, False)
    for o, n_ in zip((OLD_TAB, OLD_FILE), TAB_TXT[a.tables_label]): assert readme.count(o) == 1, o[:60]; readme = readme.replace(o, n_)
    if f != 1.0:
        for o, n_ in (("two points: LF6 vote members, seeded personal heads — see the end of this file (sections A–D)", "three points: LF6 vote members, seeded personal heads, member-group votes — see the end of this file (sections A–E)"),):
            assert readme.count(o) == 1, o; readme = readme.replace(o, n_)
        bi = cfg["bundle_idx"]; readme += (f"\n## E. Member-group votes (`bundle_vote_factor` in `lcm_lf_config.json`)\n- The votes of four member groups of the ensemble are multiplied by {f:g}: "
                                           f"connectivity (E1, {len(bi['E1'])} members, 0.5 -> {0.5 * f:g}), slow potentials (SP, {len(bi['SP'])}, 0.25 -> {0.25 * f:g}), A1 ({len(bi['A1'])}, 0.5 -> {0.5 * f:g}) "
                                           f"and C1 ({len(bi['C1'])}, 1.0 -> {f:g}); every other vote is unchanged. Nothing else changes.\n")
    (pk / "README.md").write_text(readme); old = json.loads((pk / "RECEIPT_lcm_lf6.json").read_text())
    rec = dict(built=time.strftime("%Y-%m-%d %H:%M:%S %z"), builder="scripts/build_f2n_plus_package.py", code_base=dict(package=str(BASE), zip_sha256=S.digest(BASE_ZIP)), solver=solver,
               seed=dict(on=True, route_source=str(route), route_source_sha256=S.digest(route), tables=a.tables_label, **seed_rec), final_lib_changes=lib_changes, members=mem_rec,
               relabel_gate=False, bundle_vote_factor=f, dropped_files=list(DROP), lf=dict((k, old[k]) for k in ("lf_weights_sha256", "lf_vote_total", "lf_members") if k in old),
               jm_r5a2_zip=old.get("jm_source_zip_sha256"), r4_zip_sha256=S.JMZ["r4"][1])
    (pk / "RECEIPT_lcm_lf6.json").write_text(json.dumps(rec, indent=1, default=str))
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pk.iterdir()):
            if p.is_file(): z.write(p, p.name)
    # ---- check folders
    C = out / "check"; vd = out / "src/variants"; vd.mkdir(); pa = float(rt_new["cfg"]["p_against"])
    torch.save(dict(rt_new, seed_F={}), vd / "final_route_seed_off.pt"); torch.save(dict(rt_new, cfg=dict(rt_new["cfg"], p_fire=pa, p_hold=pa)), vd / "final_route_route_off.pt")
    for t_, fn in (("seed_off", "final_route_seed_off.pt"), ("route_off", "final_route_route_off.pt")): S.link_copy(pk, C / t_, {"final_route.pt"}); (C / t_ / "final_route.pt").symlink_to(vd / fn)
    other = 1.0 if f != 1.0 else 1.5; t_ = f"bvf{other:g}".replace(".", ""); S.link_copy(pk, C / t_, {"lcm_lf_config.json"}); (C / t_ / "lcm_lf_config.json").write_text(json.dumps({**cfg, "bundle_vote_factor": other}, indent=1))
    rows = [(p.name, p.stat().st_size, S.digest(p)) for p in sorted(pk.iterdir()) if p.is_file()]; key = f"## {name} — manifest (scripts/build_f2n_plus_package.py)"
    M = [key, "", f"- Folder `{pk}`; Solver `{solver}`; seed ON (tables: {a.tables_label}, route source `{route}` sha256 `{S.digest(route)}`); relabel gate OFF; bundle_vote_factor {f:g}",
         f"- ZIP `{zf}` — {zf.stat().st_size:,} bytes, sha256 `{S.digest(zf)}`", f"- Seed: {seed_rec['seed_rows']} rows, {seed_rec['seed_heads']} heads, per participant {dict((str(k_), v_) for k_, v_ in seed_rec['seed_rows_per_participant'].items())}",
         f"- Check folders `{C}`: " + ", ".join(sorted(p.name for p in C.iterdir())), "", "| file | bytes | sha256 |", "|---|---|---|"] + [f"| `{n}` | {s:,} | `{h}` |" for n, s, h in rows]
    tab = ROOT / "results/tables/f2n_plus_package.md"; old_t = tab.read_text() if tab.exists() else "# F2n+ packages (scripts/build_f2n_plus_package.py)\n"
    if key in old_t:
        i = old_t.index(key); j = old_t.find("\n## ", i + 1); old_t = old_t[:i].rstrip("\n") + ("\n\n" + old_t[j + 1:] if j > 0 else "")
    tab.write_text(old_t.rstrip("\n") + "\n\n" + "\n".join(M) + "\n"); print("\n".join(M[:6]))


if __name__ == "__main__":
    main()
